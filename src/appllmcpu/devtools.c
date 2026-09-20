/* devtools.c - the inspection and diagnostic modes; see devtools.h. They look at what the public API hides - the GGUF
 * index, the model's layers and tokenizer, a few kernels - through libllmcpu's internal headers, and print to standard
 * output what the C++ tools printed, line for line. */

#include "devtools.h"

#include "app.h"
#include "models.h"

#include "gguf.h"
#include "model.h"
#include "nn_ops.h"
#include "runtime.h"
#include "tokenizer.h"

#include "libdesktop/base.h"
#include "libdesktop/sys/file.h"
#include "libdesktop/sys/time.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* ---- Printing --------------------------------------------------------------------------------------------------- */

/* s up to its first NUL, as printf's %s prints a C string. */
static dd_string app_cut(dd_string s)
{
	const uint8_t* nul = s.len != 0 ? (const uint8_t*)memchr(s.p, 0, s.len) : NULL;
	return nul != NULL ? dd_string_make(s.p, (size_t)(nul - s.p)) : s;
}

/* s, cut at a NUL, then spaces to width bytes: printf's "%-Ns". */
static void app_out_padded(app_ui* ui, dd_string s, size_t width)
{
	static const char spaces[] = "                                                                ";
	const dd_string cut = app_cut(s);
	size_t pad = cut.len < width ? width - cut.len : 0;
	app_out(ui, cut);
	while (pad > 0)
	{
		const size_t n = pad < sizeof spaces - 1 ? pad : sizeof spaces - 1;
		app_out(ui, dd_string_make((const uint8_t*)spaces, n));
		pad -= n;
	}
}

static void app_out_padded_cstr(app_ui* ui, const char* s, size_t width)
{
	app_out_padded(ui, dd_string_cstr(s), width);
}

/* The name of a ggml type code: "F32", "Q8_0", or "?(N)" for one this build does not know, in storage. */
static dd_string app_type_name(uint32_t type, dd_slice_u8 storage)
{
	return llmcpu_gguf_ggml_type_name(type, storage);
}

/* ---- A GGUF file, indexed --------------------------------------------------------------------------------------- */

/* Each tensor's layout, and the totals of their elements and bytes: checked once, when the file is opened, so the
 * devtools never print a total for a file whose sizes cannot be told. */
typedef struct app_gguf_sizes
{
	const llmcpu_gguf_layout* layouts; /* one per tensor, in the scratch arena */
	uint64_t elements;
	uint64_t bytes;
} app_gguf_sizes;

/* A GGUF file mapped and indexed in place: the index refers to the mapping, its records in the scratch arena. */
typedef struct app_gguf_file
{
	sys_mapping file;
	llmcpu_gguf index;
	app_gguf_sizes sizes;
} app_gguf_file;

/* Sizes every tensor of g into scratch. A tensor whose layout is refused, or a total that does not fit in 64 bits, is an
 * error: the sizes are never summed short. */
static dd_status app_gguf_size(dd_arena* scratch, const llmcpu_gguf* g, app_gguf_sizes* out, dd_error* error)
{
	llmcpu_gguf_layout* layouts = NULL;
	uint64_t elements = 0;
	uint64_t bytes = 0;
	if (g->tensors.len != 0)
	{
		layouts = (llmcpu_gguf_layout*)dd_arena_array(scratch, g->tensors.len, sizeof *layouts,
		                                              _Alignof(llmcpu_gguf_layout));
		if (layouts == NULL)
		{
			return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("no memory to size the tensors"));
		}
	}
	for (size_t i = 0; i < g->tensors.len; ++i)
	{
		const dd_status status = llmcpu_gguf_tensor_layout(&g->tensors.p[i], &layouts[i], error);
		if (status != DD_OK)
		{
			return status;
		}
		if (layouts[i].elements > UINT64_MAX - elements || layouts[i].bytes > UINT64_MAX - bytes)
		{
			return dd_fail(error, DD_TOO_LARGE, (dd_string)DD_STR("the tensors' sizes do not add up in 64 bits"));
		}
		elements += layouts[i].elements;
		bytes += layouts[i].bytes;
	}
	out->layouts = layouts;
	out->elements = elements;
	out->bytes = bytes;
	return DD_OK;
}

/* Maps path and indexes it, the records in a->scratch, which the caller restores once it has closed the file. False,
 * with nothing held, after reporting why. */
static bool app_gguf_open(app_state* a, dd_string path, app_gguf_file* out)
{
	app_message why;
	dd_error error;
	size_t bytes = 0;
	memset(out, 0, sizeof *out);
	memset(&error, 0, sizeof error);
	if (app_map_file(path, &out->file, &why) != DD_OK)
	{
		app_error(&a->ui, why.text);
		return false;
	}
	dd_status status = llmcpu_gguf_measure(out->file.view, &bytes, &error);
	if (status == DD_OK)
	{
		status = llmcpu_gguf_parse(out->file.view, &a->scratch, &out->index, &error);
	}
	if (status == DD_OK)
	{
		status = app_gguf_size(&a->scratch, &out->index, &out->sizes, &error);
	}
	if (status != DD_OK)
	{
		app_error_status(&a->ui, status, &error);
		sys_unmap(&out->file);
		return false;
	}
	return true;
}

/* ---- --gguf-info ------------------------------------------------------------------------------------------------ */

static void app_print_scalar(app_ui* ui, const llmcpu_gguf_value* v)
{
	enum
	{
		APP_SHOWN_CHARS = 96 /* long strings, chat templates above all, are cut for readability */
	};
	char text[64];
	text[0] = '\0';
	if (v->type == LLMCPU_GGUF_TYPE_UINT8 || v->type == LLMCPU_GGUF_TYPE_UINT16 || v->type == LLMCPU_GGUF_TYPE_UINT32 ||
	    v->type == LLMCPU_GGUF_TYPE_UINT64)
	{
		(void)snprintf(text, sizeof text, "%" PRIu64, v->u64);
	}
	else if (v->type == LLMCPU_GGUF_TYPE_INT8 || v->type == LLMCPU_GGUF_TYPE_INT16 ||
	         v->type == LLMCPU_GGUF_TYPE_INT32 || v->type == LLMCPU_GGUF_TYPE_INT64)
	{
		(void)snprintf(text, sizeof text, "%" PRId64, v->i64);
	}
	else if (v->type == LLMCPU_GGUF_TYPE_FLOAT32 || v->type == LLMCPU_GGUF_TYPE_FLOAT64)
	{
		(void)snprintf(text, sizeof text, "%g", v->f64);
	}
	else if (v->type == LLMCPU_GGUF_TYPE_BOOL)
	{
		(void)snprintf(text, sizeof text, "%s", v->u64 != 0 ? "true" : "false");
	}
	else if (v->type == LLMCPU_GGUF_TYPE_STRING)
	{
		const dd_string cut = app_cut(v->str);
		app_out_cstr(ui, "\"");
		if (v->str.len <= APP_SHOWN_CHARS)
		{
			app_out(ui, cut);
			app_out_cstr(ui, "\"");
		}
		else
		{
			app_out(ui, dd_string_make(cut.p, cut.len < APP_SHOWN_CHARS ? cut.len : APP_SHOWN_CHARS));
			(void)snprintf(text, sizeof text, "...\" (%zu chars)", v->str.len);
		}
	}
	app_out_cstr(ui, text);
}

static void app_print_value(app_ui* ui, const llmcpu_gguf_value* v)
{
	static const char* const names[] = {"u8",   "i8",     "u16",   "i16", "u32", "i32", "f32",
	                                    "bool", "string", "array", "u64", "i64", "f64"};
	char text[96];
	if (v->type != LLMCPU_GGUF_TYPE_ARRAY)
	{
		app_print_scalar(ui, v);
		return;
	}
	const char* element = v->arr.type <= LLMCPU_GGUF_TYPE_FLOAT64 ? names[v->arr.type] : "?";
	(void)snprintf(text, sizeof text, "array<%s>[%zu]", element, v->arr.len);
	app_out_cstr(ui, text);
	const size_t shown = v->arr.len < 4 ? v->arr.len : 4;
	if (shown > 0 && v->arr.type != LLMCPU_GGUF_TYPE_ARRAY)
	{
		app_out_cstr(ui, " = { ");
		for (size_t i = 0; i < shown; ++i)
		{
			const llmcpu_gguf_value item = llmcpu_gguf_array_at(v->arr, i);
			if (i != 0)
			{
				app_out_cstr(ui, ", ");
			}
			app_print_scalar(ui, &item);
		}
		if (v->arr.len > shown)
		{
			app_out_cstr(ui, ", ...");
		}
		app_out_cstr(ui, " }");
	}
}

static int app_gguf_info_of(app_ui* ui, const app_gguf_file* f)
{
	const llmcpu_gguf* g = &f->index;
	char line[256];
	uint8_t type_storage[32];
	(void)snprintf(line, sizeof line,
	               "gguf: version=%" PRIu32 ", kv=%" PRIu64 ", tensors=%" PRIu64 ", alignment=%" PRIu64
	               ", data_offset=0x%" PRIx64 "\n",
	               g->version, (uint64_t)g->kv.len, (uint64_t)g->tensors.len, g->alignment, g->data_offset);
	app_out_cstr(ui, line);

	(void)snprintf(line, sizeof line, "\n--- metadata (%zu entries) ---\n", g->kv.len);
	app_out_cstr(ui, line);
	for (size_t i = 0; i < g->kv.len; ++i)
	{
		app_out_cstr(ui, "  ");
		app_out(ui, app_cut(g->kv.p[i].key));
		app_out_cstr(ui, " = ");
		app_print_value(ui, &g->kv.p[i].value);
		app_out_cstr(ui, "\n");
	}

	(void)snprintf(line, sizeof line, "\n--- tensors (%zu) ---\n", g->tensors.len);
	app_out_cstr(ui, line);
	(void)snprintf(line, sizeof line, "  %-48s %-8s %-28s %16s\n", "name", "type", "shape", "offset");
	app_out_cstr(ui, line);
	for (size_t i = 0; i < g->tensors.len; ++i)
	{
		const llmcpu_gguf_tensor* t = &g->tensors.p[i];
		char shape[128];
		size_t at = 0;
		shape[at++] = '[';
		for (uint32_t d = 0; d < t->n_dims && d < 4; ++d)
		{
			if (d != 0)
			{
				shape[at++] = ',';
				shape[at++] = ' ';
			}
			const int n = snprintf(shape + at, sizeof shape - at, "%" PRIu64, t->ne[d]);
			at += n > 0 ? (size_t)n : 0;
		}
		(void)snprintf(shape + at, sizeof shape - at, "]");
		app_out_cstr(ui, "  ");
		app_out_padded(ui, t->name, 48);
		app_out_cstr(ui, " ");
		app_out_padded(ui, app_type_name(t->ggml_type, dd_slice_u8_make(type_storage, sizeof type_storage)), 8);
		app_out_cstr(ui, " ");
		app_out_padded_cstr(ui, shape, 28);
		(void)snprintf(line, sizeof line, " 0x%14" PRIx64 "\n", t->offset);
		app_out_cstr(ui, line);
	}
	(void)snprintf(line, sizeof line, "\n  total elements across all tensors: %" PRIu64 "\n", f->sizes.elements);
	app_out_cstr(ui, line);
	return 0;
}

static int app_gguf_info(app_state* a, dd_string path)
{
	app_gguf_file f;
	const dd_arena_mark mark = dd_arena_save(&a->scratch);
	int rc = 1;
	if (app_gguf_open(a, path, &f))
	{
		rc = app_gguf_info_of(&a->ui, &f);
		sys_unmap(&f.file);
	}
	dd_arena_restore(&a->scratch, mark);
	return rc;
}

/* ---- --gguf-stats ----------------------------------------------------------------------------------------------- */

float app_element_to_f32(uint32_t ggml_type, dd_view_u8 element)
{
	float v = NAN;
	if (ggml_type == LLMCPU_GGML_F32 && element.len >= 4)
	{
		memcpy(&v, element.p, 4);
	}
	else if ((ggml_type == LLMCPU_GGML_F16 || ggml_type == LLMCPU_GGML_BF16) && element.len >= 2)
	{
		const uint16_t h = (uint16_t)(element.p[0] | (uint16_t)(element.p[1] << 8));
		if (ggml_type == LLMCPU_GGML_BF16)
		{
			const uint32_t u = (uint32_t)h << 16;
			memcpy(&v, &u, 4);
			return v;
		}
		const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
		const uint32_t exponent = ((uint32_t)h >> 10) & 0x1fu;
		const uint32_t mantissa = (uint32_t)h & 0x3ffu;
		if (exponent == 0)
		{
			v = ldexpf((float)mantissa, -24); /* a subnormal, or zero */
			return sign != 0 ? -v : v;
		}
		const uint32_t u = exponent == 31 ? (sign | 0x7f800000u | (mantissa << 13))
		                                  : (sign | ((exponent + 112) << 23) | (mantissa << 13));
		memcpy(&v, &u, 4);
	}
	return v;
}

static bool app_is_scalar_type(uint32_t type)
{
	return type == LLMCPU_GGML_F32 || type == LLMCPU_GGML_F16 || type == LLMCPU_GGML_BF16;
}

/* One tensor's line: its statistics, or why it has none. False when its bytes do not lie inside the file. */
static bool app_stats_for_tensor(app_ui* ui, const llmcpu_gguf* g, size_t index, uint64_t n)
{
	const llmcpu_gguf_tensor* t = &g->tensors.p[index];
	uint8_t type_storage[32];
	char text[160];
	app_out_cstr(ui, "  ");
	app_out_padded(ui, t->name, 48);
	app_out_cstr(ui, " ");
	app_out_padded(ui, app_type_name(t->ggml_type, dd_slice_u8_make(type_storage, sizeof type_storage)), 6);
	(void)snprintf(text, sizeof text, " n=%-12" PRIu64, n);
	app_out_cstr(ui, text);
	if (!app_is_scalar_type(t->ggml_type))
	{
		app_out_cstr(ui, "  (no scalar decode for this type)\n");
		return true;
	}
	const dd_view_u8 data = llmcpu_gguf_tensor_data(g, index);
	if (data.p == NULL)
	{
		app_out_cstr(ui, "  (no data)\n");
		return false;
	}
	const size_t width = t->ggml_type == LLMCPU_GGML_F32 ? 4 : 2;
	const uint64_t held = (uint64_t)(data.len / width);
	double sum = 0.0;
	double sum_sq = 0.0;
	float lo = INFINITY;
	float hi = -INFINITY;
	uint64_t nan_count = 0;
	for (uint64_t i = 0; i < n && i < held; ++i)
	{
		const float v = app_element_to_f32(t->ggml_type, dd_view_u8_make(data.p + (size_t)i * width, width));
		if (isnan(v))
		{
			++nan_count;
			continue;
		}
		lo = v < lo ? v : lo;
		hi = hi < v ? v : hi;
		sum += (double)v;
		sum_sq += (double)v * (double)v;
	}
	const double mean = n != 0 ? sum / (double)n : 0.0;
	const double var = n != 0 ? (sum_sq / (double)n) - mean * mean : 0.0;
	(void)snprintf(text, sizeof text, "  min=%+.4g max=%+.4g mean=%+.4g rms=%.4g", (double)lo, (double)hi, mean,
	               sqrt(var > 0 ? var : 0.0));
	app_out_cstr(ui, text);
	if (nan_count != 0)
	{
		(void)snprintf(text, sizeof text, " nan=%" PRIu64, nan_count);
		app_out_cstr(ui, text);
	}
	const uint64_t shown = n < 6 ? n : 6;
	app_out_cstr(ui, "  first=[");
	for (uint64_t i = 0; i < shown && i < held; ++i)
	{
		const float v = app_element_to_f32(t->ggml_type, dd_view_u8_make(data.p + (size_t)i * width, width));
		(void)snprintf(text, sizeof text, "%s%+.4g", i != 0 ? ", " : "", (double)v);
		app_out_cstr(ui, text);
	}
	app_out_cstr(ui, shown < n ? ", ...]\n" : "]\n");
	return true;
}

static bool app_contains(dd_string s, dd_string needle)
{
	if (needle.len == 0)
	{
		return true;
	}
	for (size_t at = 0; at + needle.len <= s.len; ++at)
	{
		if (memcmp(s.p + at, needle.p, needle.len) == 0)
		{
			return true;
		}
	}
	return false;
}

static int app_gguf_stats_of(app_ui* ui, const app_gguf_file* f, dd_string path, dd_string needle)
{
	const llmcpu_gguf* g = &f->index;
	app_message text;
	int32_t matched = 0;
	int32_t unreadable = 0;
	(void)snprintf(text.text, sizeof text.text, "gguf: '%.*s' mapped %" PRIu64 " bytes, %" PRIu64 " tensors\n",
	               app_len(app_cut(path)), app_ptr(path), (uint64_t)f->file.view.len, (uint64_t)g->tensors.len);
	app_out_cstr(ui, text.text);
	if (needle.len != 0)
	{
		(void)snprintf(text.text, sizeof text.text, "gguf: filter = substring '%.*s'\n", app_len(app_cut(needle)),
		               app_ptr(needle));
		app_out_cstr(ui, text.text);
	}
	app_out_cstr(ui, "\n");
	for (size_t i = 0; i < g->tensors.len; ++i)
	{
		if (needle.len != 0 && !app_contains(g->tensors.p[i].name, needle))
		{
			continue;
		}
		/* A tensor whose bytes lie outside the file is a failed check. */
		if (!app_stats_for_tensor(ui, g, i, f->sizes.layouts[i].elements))
		{
			++unreadable;
		}
		++matched;
	}
	if (matched == 0)
	{
		app_out_cstr(ui, "(no tensors matched)\n");
	}
	if (unreadable != 0)
	{
		(void)snprintf(text.text, sizeof text.text, "%" PRId32 " tensor(s) in '%.*s' have no data inside the file",
		               unreadable, app_len(app_cut(path)), app_ptr(path));
		app_error(ui, text.text);
		return 1;
	}
	return 0;
}

static int app_gguf_stats(app_state* a, dd_string path, dd_string needle)
{
	app_gguf_file f;
	const dd_arena_mark mark = dd_arena_save(&a->scratch);
	int rc = 1;
	if (app_gguf_open(a, path, &f))
	{
		rc = app_gguf_stats_of(&a->ui, &f, path, needle);
		sys_unmap(&f.file);
	}
	dd_arena_restore(&a->scratch, mark);
	return rc;
}

/* ---- --inspect-model -------------------------------------------------------------------------------------------- */

dd_string app_tensor_name_pattern(dd_string name, dd_slice_u8 out)
{
	size_t at = 0;
	bool after_digit = false;
	LD_CHECK(out.len >= name.len);
	for (size_t i = 0; i < name.len; ++i)
	{
		const bool digit = name.p[i] >= '0' && name.p[i] <= '9';
		if (!digit)
		{
			out.p[at++] = name.p[i];
		}
		else if (!after_digit)
		{
			out.p[at++] = '*';
		}
		after_digit = digit;
	}
	return dd_string_make(out.p, at);
}

/* The architectures model.c's detect_arch() loads, in step with it and with its refusal's list. */
bool app_architecture_supported(dd_string architecture)
{
	static const dd_string supported[] = {DD_STR("gemma4"),          DD_STR("gemma3"),
	                                      DD_STR("llama"),           DD_STR("qwen2"),
	                                      DD_STR("qwen3"),           DD_STR("qwen35"),
	                                      DD_STR("gemma-embedding"), DD_STR("gemma-embedding2"),
	                                      DD_STR("gemma4-assistant")};
	for (size_t i = 0; i < sizeof supported / sizeof supported[0]; ++i)
	{
		if (dd_string_eq(architecture, supported[i]))
		{
			return true;
		}
	}
	return false;
}

/* The string value of key, or fallback when the file has none: printed as a C string is. */
static dd_string app_kv_string(const llmcpu_gguf* g, const char* key, const char* fallback)
{
	const llmcpu_gguf_value* v = llmcpu_gguf_find_kv(g, dd_string_cstr(key));
	return v != NULL && v->type == LLMCPU_GGUF_TYPE_STRING ? app_cut(v->str) : dd_string_cstr(fallback);
}

/* The value of key as a number's text, into *out; false when the file has no such key. */
static bool app_kv_number(const llmcpu_gguf* g, dd_string key, app_short_text* out)
{
	const llmcpu_gguf_value* v = llmcpu_gguf_find_kv(g, key);
	if (v == NULL)
	{
		return false;
	}
	if (v->type == LLMCPU_GGUF_TYPE_FLOAT32 || v->type == LLMCPU_GGUF_TYPE_FLOAT64)
	{
		(void)snprintf(out->text, sizeof out->text, "%.6g", v->f64);
	}
	else if (v->type == LLMCPU_GGUF_TYPE_INT8 || v->type == LLMCPU_GGUF_TYPE_INT16 ||
	         v->type == LLMCPU_GGUF_TYPE_INT32 || v->type == LLMCPU_GGUF_TYPE_INT64)
	{
		(void)snprintf(out->text, sizeof out->text, "%" PRId64, v->i64);
	}
	else if (v->type == LLMCPU_GGUF_TYPE_ARRAY)
	{
		(void)snprintf(out->text, sizeof out->text, "array[%zu]", v->arr.len);
	}
	else
	{
		(void)snprintf(out->text, sizeof out->text, "%" PRIu64, v->u64);
	}
	return true;
}

/* A ggml type and the tensors of it. */
typedef struct app_type_tally
{
	uint32_t type;
	uint64_t count;
	uint64_t bytes;
} app_type_tally;

/* A tensor name pattern and the tensors that share it. */
typedef struct app_pattern_tally
{
	dd_string pattern;
	uint64_t count;
} app_pattern_tally;

/* A digest aimed at "would llmcpu load this, and if not, why?". It reads only the header, the metadata and the tensor
 * table. */
static int app_inspect_of(app_state* a, const app_gguf_file* f, dd_string path)
{
	const llmcpu_gguf* g = &f->index;
	static const char* const suffixes[] = {"context_length",
	                                       "embedding_length",
	                                       "block_count",
	                                       "attention.head_count",
	                                       "attention.head_count_kv",
	                                       "attention.key_length",
	                                       "feed_forward_length",
	                                       "rope.dimension_count",
	                                       "rope.freq_base",
	                                       "attention.layer_norm_rms_epsilon",
	                                       "expert_count"};
	app_ui* ui = &a->ui;
	app_message text;
	uint8_t type_storage[32];
	(void)snprintf(text.text, sizeof text.text, "file:         %.*s\n", app_len(app_cut(path)), app_ptr(path));
	app_out_cstr(ui, text.text);
	(void)snprintf(text.text, sizeof text.text,
	               "gguf:         v%" PRIu32 ", %" PRIu64 " KVs, %" PRIu64 " tensors, alignment=%" PRIu64 "\n",
	               g->version, (uint64_t)g->kv.len, (uint64_t)g->tensors.len, g->alignment);
	app_out_cstr(ui, text.text);
	const dd_string arch = app_kv_string(g, "general.architecture", "(missing)");
	const dd_string name = app_kv_string(g, "general.name", "(none)");
	app_out_cstr(ui, "architecture: ");
	app_out(ui, arch);
	app_out_cstr(ui, "\nname:         ");
	app_out(ui, name);
	app_out_cstr(ui, "\n");
	const llmcpu_gguf_value* vocab = llmcpu_gguf_find_kv(g, (dd_string)DD_STR("tokenizer.ggml.tokens"));
	if (vocab != NULL && vocab->type == LLMCPU_GGUF_TYPE_ARRAY)
	{
		const dd_string model = app_kv_string(g, "tokenizer.ggml.model", "?");
		(void)snprintf(text.text, sizeof text.text, "vocab:        %zu tokens (%.*s)\n", vocab->arr.len, app_len(model),
		               app_ptr(model));
		app_out_cstr(ui, text.text);
	}
	for (size_t i = 0; i < sizeof suffixes / sizeof suffixes[0]; ++i)
	{
		char key[256];
		app_short_text value;
		(void)snprintf(key, sizeof key, "%.*s.%s", app_len(arch), app_ptr(arch), suffixes[i]);
		if (app_kv_number(g, dd_string_cstr(key), &value))
		{
			app_out_cstr(ui, "  ");
			app_out_padded_cstr(ui, key, 44);
			app_out_cstr(ui, " = ");
			app_out_cstr(ui, value.text);
			app_out_cstr(ui, "\n");
		}
	}

	/* The types, and the name patterns, in the order they first appear. */
	app_type_tally* types = (app_type_tally*)dd_arena_array(&a->scratch, g->tensors.len, sizeof(app_type_tally),
	                                                        _Alignof(app_type_tally));
	app_pattern_tally* patterns = (app_pattern_tally*)dd_arena_array(&a->scratch, g->tensors.len,
	                                                                 sizeof(app_pattern_tally),
	                                                                 _Alignof(app_pattern_tally));
	if (g->tensors.len != 0 && (types == NULL || patterns == NULL))
	{
		app_error(ui, "no memory to tally the tensors");
		return 1;
	}
	size_t n_types = 0;
	size_t n_patterns = 0;
	for (size_t i = 0; i < g->tensors.len; ++i)
	{
		const llmcpu_gguf_tensor* t = &g->tensors.p[i];
		const uint64_t bytes = f->sizes.layouts[i].bytes;
		size_t k = 0;
		while (k < n_types && types[k].type != t->ggml_type)
		{
			++k;
		}
		if (k == n_types)
		{
			types[n_types].type = t->ggml_type;
			types[n_types].count = 0;
			types[n_types].bytes = 0;
			++n_types;
		}
		types[k].count += 1;
		types[k].bytes += bytes;

		const dd_string tensor_name = app_cut(t->name);
		uint8_t* storage = (uint8_t*)dd_arena_alloc_uninit(&a->scratch, tensor_name.len + 1, 1);
		if (storage == NULL)
		{
			app_error(ui, "no memory to tally the tensors");
			return 1;
		}
		const dd_string pattern = app_tensor_name_pattern(tensor_name, dd_slice_u8_make(storage, tensor_name.len + 1));
		size_t p = 0;
		while (p < n_patterns && !dd_string_eq(patterns[p].pattern, pattern))
		{
			++p;
		}
		if (p == n_patterns)
		{
			patterns[n_patterns].pattern = pattern;
			patterns[n_patterns].count = 0;
			++n_patterns;
		}
		patterns[p].count += 1;
	}
	const app_short_text total = app_format_bytes(f->sizes.bytes);
	(void)snprintf(text.text, sizeof text.text, "\ntensor types (%zu unique, %s total):\n", n_types, total.text);
	app_out_cstr(ui, text.text);
	bool types_ok = true;
	for (size_t k = 0; k < n_types; ++k)
	{
		const app_short_text bytes = app_format_bytes(types[k].bytes);
		app_out_cstr(ui, "  ");
		app_out_padded(ui, app_type_name(types[k].type, dd_slice_u8_make(type_storage, sizeof type_storage)), 10);
		(void)snprintf(text.text, sizeof text.text, " %6" PRIu64 " tensors  %10s\n", types[k].count, bytes.text);
		app_out_cstr(ui, text.text);
		types_ok = types_ok && (app_is_scalar_type(types[k].type) || llmcpu_quant_block_elems(types[k].type) > 0);
	}
	(void)snprintf(text.text, sizeof text.text, "\ntensor name patterns (%zu unique):\n", n_patterns);
	app_out_cstr(ui, text.text);
	for (size_t p = 0; p < n_patterns; ++p)
	{
		(void)snprintf(text.text, sizeof text.text, "  %4" PRIu64 "  ", patterns[p].count);
		app_out_cstr(ui, text.text);
		app_out(ui, patterns[p].pattern);
		app_out_cstr(ui, "\n");
	}

	app_out_cstr(ui, "\nllmcpu compatibility:\n");
	app_out_cstr(ui, app_architecture_supported(arch)
	                     ? "  architecture supported: yes\n"
	                     : "  architecture supported: no  (llmcpu runs gemma3, gemma4, llama, qwen2, qwen3, qwen35, "
	                       "gemma-embedding, gemma-embedding2 and gemma4-assistant drafters)\n");
	app_out_cstr(ui, types_ok ? "  tensor types supported: yes\n"
	                          : "  tensor types supported: no  (llmcpu reads "
	                            "F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K; see above)\n");
	return 0;
}

static int app_inspect_model(app_state* a, dd_string path)
{
	app_gguf_file f;
	const dd_arena_mark mark = dd_arena_save(&a->scratch);
	int rc = 1;
	if (app_gguf_open(a, path, &f))
	{
		rc = app_inspect_of(a, &f, path);
		sys_unmap(&f.file);
	}
	dd_arena_restore(&a->scratch, mark);
	return rc;
}

static int app_inspect_all(app_state* a)
{
	dd_view_string models = {NULL, 0};
	int rc = 0;
	const dd_arena_mark mark = dd_arena_save(&a->scratch);
	if (app_find_models(a, &a->scratch, &models) != DD_OK || models.len == 0)
	{
		app_error(&a->ui, "no .gguf models found");
		rc = 1;
	}
	for (size_t i = 0; rc == 0 && i < models.len; ++i)
	{
		app_out_cstr(&a->ui, "\n========== ");
		app_out(&a->ui, models.p[i]);
		app_out_cstr(&a->ui, " ==========\n");
		(void)app_inspect_model(a, models.p[i]); /* a file that cannot be read says why, and the next is inspected */
	}
	dd_arena_restore(&a->scratch, mark);
	return rc;
}

/* ---- The model diagnostics -------------------------------------------------------------------------------------- */

static void app_print_stats(app_ui* ui, const char* tag, dd_view_f32 values)
{
	char text[256];
	float lo = INFINITY;
	float hi = -INFINITY;
	double sum = 0.0;
	double sum2 = 0.0;
	for (size_t i = 0; i < values.len; ++i)
	{
		const float v = values.p[i];
		lo = v < lo ? v : lo;
		hi = hi < v ? v : hi;
		sum += (double)v;
		sum2 += (double)v * (double)v;
	}
	const double mean = values.len != 0 ? sum / (double)values.len : 0.0;
	const double rms = values.len != 0 ? sqrt(sum2 / (double)values.len) : 0.0;
	(void)snprintf(text, sizeof text, "  %-26s n=%-6zu min=%+.4g max=%+.4g mean=%+.4g rms=%.4g\n", tag, values.len,
	               (double)lo, (double)hi, mean, rms);
	app_out_cstr(ui, text);
}

/* A token's text as the vocabulary spells it, or "?". */
static dd_string app_token_label(const llmcpu_model* m, llmcpu_token token)
{
	const dd_string s = llmcpu_token_text(m, token);
	return s.p != NULL ? app_cut(s) : (dd_string)DD_STR("?");
}

/* "  [  3] id=42      'token'": a token's line. */
static void app_print_token(app_ui* ui, const llmcpu_model* m, size_t index, llmcpu_token token)
{
	char text[64];
	(void)snprintf(text, sizeof text, "  [%3zu] id=%-7" PRId32 " '", index, token);
	app_out_cstr(ui, text);
	app_out(ui, app_token_label(m, token));
	app_out_cstr(ui, "'\n");
}

/* Reads a token id, below n_vocab; false after reporting why. */
static bool app_parse_token(app_ui* ui, dd_string text, int32_t n_vocab, llmcpu_token* out)
{
	int64_t v = 0;
	if (!app_parse_i64(text, &v) || v < 0 || v >= n_vocab)
	{
		app_message message;
		(void)snprintf(message.text, sizeof message.text, "'%.*s' is not a token id (the vocabulary has %" PRId32 ")",
		               app_len(app_cut(text)), app_ptr(text), n_vocab);
		app_error(ui, message.text);
		return false;
	}
	*out = (llmcpu_token)v;
	return true;
}

/* Reads a count, from 0 to INT32_MAX; false after reporting why. */
static bool app_parse_count(app_ui* ui, dd_string text, const char* what, int32_t* out)
{
	int64_t v = 0;
	if (!app_parse_i64(text, &v) || v < 0 || v > INT32_MAX)
	{
		app_message message;
		(void)snprintf(message.text, sizeof message.text, "invalid %s '%.*s'", what, app_len(app_cut(text)),
		               app_ptr(text));
		app_error(ui, message.text);
		return false;
	}
	*out = (int32_t)v;
	return true;
}

/* The five likeliest next tokens: the first of equal logits first. */
static void app_print_top5(app_ui* ui, const llmcpu_model* m, dd_view_f32 logits)
{
	enum
	{
		APP_TOP = 5
	};
	size_t best[APP_TOP] = {0};
	size_t kept = 0;
	char text[96];
	for (size_t i = 0; i < logits.len; ++i)
	{
		size_t at = kept;
		while (at > 0 && logits.p[best[at - 1]] < logits.p[i])
		{
			--at;
		}
		if (at >= APP_TOP)
		{
			continue;
		}
		if (kept < APP_TOP)
		{
			++kept;
		}
		for (size_t j = kept - 1; j > at; --j)
		{
			best[j] = best[j - 1];
		}
		best[at] = i;
	}
	app_out_cstr(ui, "\ntop 5 next tokens:\n");
	for (size_t k = 0; k < kept; ++k)
	{
		const llmcpu_token token = (llmcpu_token)best[k];
		(void)snprintf(text, sizeof text, "  [%zu]  id=%-7" PRId32 " logit=%+8.4f  token='", k, token,
		               (double)logits.p[best[k]]);
		app_out_cstr(ui, text);
		app_out(ui, app_token_label(m, token));
		app_out_cstr(ui, "'\n");
	}
}

static const char* app_chat_format_name(llmcpu_chat_format chat)
{
	switch (chat)
	{
	case LLMCPU_CHAT_GEMMA: return "gemma";
	case LLMCPU_CHAT_GEMMA4: return "gemma4";
	case LLMCPU_CHAT_LLAMA3: return "llama3";
	case LLMCPU_CHAT_CHATML: return "chatml";
	case LLMCPU_CHAT_NONE: return "none";
	}
	return "none";
}

static const char* app_weights_text(llmcpu_weight_format weights)
{
	switch (weights)
	{
	case LLMCPU_WEIGHTS_Q4: return "Q4";
	case LLMCPU_WEIGHTS_BF16: return "BF16";
	case LLMCPU_WEIGHTS_Q8_0: return "Q8_0";
	}
	return "Q8_0";
}

static const char* app_present(const void* tensor)
{
	return tensor != NULL ? "ok" : "absent";
}

enum
{
	APP_LAYER_TENSORS = 20
};

static const char* const app_layer_tensor_names[] = {"attn_norm",
                                                     "ffn_norm",
                                                     "post_attention_norm",
                                                     "post_ffw_norm",
                                                     "post_norm",
                                                     "attn_q_norm",
                                                     "attn_k_norm",
                                                     "attn_q",
                                                     "attn_k",
                                                     "attn_v",
                                                     "attn_output",
                                                     "attn_q.bias",
                                                     "attn_qkv (deltanet)",
                                                     "ssm_out (deltanet)",
                                                     "ffn_gate",
                                                     "ffn_up",
                                                     "ffn_down",
                                                     "inp_gate",
                                                     "proj",
                                                     "layer_output_scale"};

_Static_assert(sizeof app_layer_tensor_names / sizeof app_layer_tensor_names[0] == APP_LAYER_TENSORS,
               "a name for each layer tensor");

/* A layer's tensors, in app_layer_tensor_names' order. */
typedef struct app_layer_tensors
{
	const llmcpu_tensor* p[APP_LAYER_TENSORS];
} app_layer_tensors;

static app_layer_tensors app_tensors_of(const llmcpu_model_layer* L)
{
	app_layer_tensors t;
	t.p[0] = L->attn_norm;
	t.p[1] = L->ffn_norm;
	t.p[2] = L->post_attention_norm;
	t.p[3] = L->post_ffw_norm;
	t.p[4] = L->post_norm;
	t.p[5] = L->attn_q_norm;
	t.p[6] = L->attn_k_norm;
	t.p[7] = L->attn_q;
	t.p[8] = L->attn_k;
	t.p[9] = L->attn_v;
	t.p[10] = L->attn_output;
	t.p[11] = L->attn_q_b;
	t.p[12] = L->ssm_qkv;
	t.p[13] = L->ssm_out;
	t.p[14] = L->ffn_gate;
	t.p[15] = L->ffn_up;
	t.p[16] = L->ffn_down;
	t.p[17] = L->inp_gate;
	t.p[18] = L->proj;
	t.p[19] = L->layer_output_scale;
	return t;
}

/* The tokenizer's line: its kind, special tokens, chat format, end-of-generation tokens and thinking switch. */
static void app_print_vocab(app_ui* ui, const llmcpu_model* f)
{
	const llmcpu_tokenizer* v = &f->tokenizer;
	app_message text;
	(void)snprintf(text.text, sizeof text.text,
	               "  vocab=%" PRId32 " tokens, %.*s (bos=%" PRId32 " eos=%" PRId32 " unk=%" PRId32 " pad=%" PRId32
	               "), chat=%s, end-of-generation:",
	               f->hparams.n_vocab, app_len(app_cut(v->model)), app_ptr(v->model), v->bos_id, v->eos_id, v->unk_id,
	               v->pad_id, app_chat_format_name(v->chat));
	app_out_cstr(ui, text.text);
	for (size_t i = 0; i < v->n_eog; ++i)
	{
		(void)snprintf(text.text, sizeof text.text, " %" PRId32 "'", v->eog_ids[i]);
		app_out_cstr(ui, text.text);
		app_out(ui, app_cut(llmcpu_tokenizer_token(v, v->eog_ids[i])));
		app_out_cstr(ui, "'");
	}
	if (v->can_think || v->always_thinks)
	{
		const dd_string open = app_cut(v->always_thinks ? v->reply_open : v->reply_open_think);
		app_out_cstr(ui, v->always_thinks ? "\n  thinking: always; the reply opens \""
		                                  : "\n  thinking: with --think; the reply opens \"");
		for (size_t i = 0; i < open.len; ++i)
		{
			app_out(ui, open.p[i] == '\n' ? (dd_string)DD_STR("\\n") : dd_string_make(open.p + i, 1));
		}
		app_out_cstr(ui, "\"; the system turn starts ");
		if (v->tok_think >= 0)
		{
			app_out_cstr(ui, "<|think|>");
		}
		else if (v->think_instructions.len == 0)
		{
			app_out_cstr(ui, "-");
		}
		else
		{
			app_out_cstr(ui, "\"");
			app_out(ui, app_cut(v->think_instructions));
			app_out_cstr(ui, "\"");
		}
	}
}

static void app_print_model_info(app_ui* ui, const llmcpu_model* f)
{
	const llmcpu_model_hparams* h = &f->hparams;
	app_message text;
	(void)snprintf(text.text, sizeof text.text, "%.*s: arch=%.*s file_type=%" PRId32 " weights=%s\n",
	               app_len(app_cut(f->name)), app_ptr(f->name), app_len(app_cut(f->arch)), app_ptr(f->arch),
	               h->file_type, app_weights_text(f->weights));
	app_out_cstr(ui, text.text);
	(void)snprintf(text.text, sizeof text.text,
	               "  n_layer=%" PRId32 " n_embd=%" PRId32 " n_head=%" PRId32 " n_head_kv=%" PRId32 " head_dim=%" PRId32
	               " (swa=%" PRId32 ")\n",
	               h->n_layer, h->n_embd, h->n_head, h->n_head_kv, h->head_dim, h->head_dim_swa);
	app_out_cstr(ui, text.text);
	(void)snprintf(text.text, sizeof text.text,
	               "  rope: dim=%" PRId32 " (swa=%" PRId32 ") freq_base=%g (swa=%g) scale=%g mode=%s freq_factors=%s\n",
	               h->rope_dim, h->rope_dim_swa, (double)h->rope_freq_base, (double)h->rope_freq_base_swa,
	               (double)h->rope_freq_scale, h->rope_mode == LLMCPU_ROPE_NORM ? "normal" : "neox",
	               f->rope_freqs != NULL ? "yes" : "no");
	app_out_cstr(ui, text.text);
	(void)snprintf(text.text, sizeof text.text,
	               "  ctx=%" PRId32 " sliding_window=%" PRId32 " shared_kv_layers=%" PRId32 " ple_dim=%" PRId32
	               " softcap=%g rms_eps=%g\n",
	               h->n_ctx, h->sliding_window, h->shared_kv_layers, h->ple_dim, (double)h->final_logit_softcap,
	               (double)h->rms_eps);
	app_out_cstr(ui, text.text);
	(void)snprintf(text.text, sizeof text.text, "  attention_scale=%g embd_scale=%g\n", (double)h->attention_scale,
	               (double)h->embd_scale);
	app_out_cstr(ui, text.text);
	if (h->n_layer_rs > 0)
	{
		(void)snprintf(text.text, sizeof text.text,
		               "  gated deltanet: %" PRId32 " layers, conv=%" PRId32 ", %" PRId32 " q/k heads of %" PRId32
		               ", %" PRId32 " v heads of %" PRId32 "\n",
		               h->n_layer_rs, h->ssm_d_conv, h->ssm_n_k, h->ssm_d_k, h->ssm_n_v, h->ssm_d_v);
		app_out_cstr(ui, text.text);
	}
	app_print_vocab(ui, f);
	(void)snprintf(text.text, sizeof text.text, "\n  %.1f MB decoded, %" PRIu64 " parameters\n",
	               (double)f->resident_bytes / (1024.0 * 1024.0), f->n_params);
	app_out_cstr(ui, text.text);

	int32_t present[APP_LAYER_TENSORS] = {0};
	for (size_t i = 0; i < f->layers.len; ++i)
	{
		const app_layer_tensors t = app_tensors_of(&f->layers.p[i]);
		for (size_t k = 0; k < APP_LAYER_TENSORS; ++k)
		{
			present[k] += t.p[k] != NULL ? 1 : 0;
		}
	}
	app_out_cstr(ui, "\nper-layer tensor presence:\n");
	for (size_t k = 0; k < APP_LAYER_TENSORS; ++k)
	{
		const int32_t n = present[k];
		const char* tag = n == h->n_layer ? "ok" : (n == 0 ? "absent" : "partial");
		(void)snprintf(text.text, sizeof text.text, "  layer.%-22s : %3" PRId32 " / %" PRId32 "  [%s]\n",
		               app_layer_tensor_names[k], n, h->n_layer, tag);
		app_out_cstr(ui, text.text);
	}
	if (h->n_layer_kv < h->n_layer)
	{
		(void)snprintf(text.text, sizeof text.text,
		               "  (layers %" PRId32 "..%" PRId32 " reuse earlier layers' K/V, so load no K/V weights)\n",
		               h->n_layer_kv, h->n_layer - 1);
		app_out_cstr(ui, text.text);
	}
	(void)snprintf(text.text, sizeof text.text,
	               "\ntop-level: token_embd=%s output=%s output_norm=%s rope_freqs=%s per_layer_token_embd=%s\n",
	               app_present(f->token_embd), f->output != NULL ? "ok" : "tied", app_present(f->output_norm),
	               app_present(f->rope_freqs), app_present(f->per_layer_token_embd));
	app_out_cstr(ui, text.text);

	int32_t sliding = 0;
	int32_t min_ff = INT32_MAX;
	int32_t max_ff = 0;
	int32_t min_hd = INT32_MAX;
	int32_t max_hd = 0;
	for (size_t i = 0; i < f->layers.len; ++i)
	{
		const llmcpu_model_layer* L = &f->layers.p[i];
		sliding += L->sliding_window ? 1 : 0;
		min_ff = L->n_ff < min_ff ? L->n_ff : min_ff;
		max_ff = L->n_ff > max_ff ? L->n_ff : max_ff;
		if (L->rs_index >= 0)
		{
			continue; /* a Gated DeltaNet layer has no attention heads */
		}
		min_hd = L->head_dim < min_hd ? L->head_dim : min_hd;
		max_hd = L->head_dim > max_hd ? L->head_dim : max_hd;
	}
	(void)snprintf(text.text, sizeof text.text, "sliding-window layers: %" PRId32 " / %" PRId32 "\n", sliding,
	               h->n_layer);
	app_out_cstr(ui, text.text);
	(void)snprintf(text.text, sizeof text.text,
	               "per-layer n_ff: %" PRId32 "..%" PRId32 ", head_dim: %" PRId32 "..%" PRId32 "\n", min_ff, max_ff,
	               min_hd, max_hd);
	app_out_cstr(ui, text.text);
}

/* n floats from scratch; empty when it refuses. */
static dd_slice_f32 app_floats(dd_arena* scratch, size_t n)
{
	float* p = (float*)dd_arena_array(scratch, n, sizeof(float), 32);
	return (dd_slice_f32){p, p != NULL ? n : 0};
}

static dd_view_f32 app_view(dd_slice_f32 s)
{
	return (dd_view_f32){s.p, s.len};
}

/* The first attention layer by hand - embed, attn_norm, Q, its norm, RoPE - with each step's statistics. */
static int app_probe(app_state* a, const llmcpu_model* m, llmcpu_token token)
{
	app_ui* ui = &a->ui;
	const llmcpu_model_hparams* h = &m->hparams;
	app_message text;
	int32_t li = 0;
	while (li < h->n_layer && m->layers.p[li].rs_index >= 0)
	{
		++li;
	}
	if (li == h->n_layer)
	{
		app_out_cstr(ui, "probe: the model has no attention layers\n");
		return 0;
	}
	const llmcpu_model_layer* L0 = &m->layers.p[li];
	const size_t n_embd = (size_t)h->n_embd;
	const size_t q_dim = (size_t)L0->n_head * (size_t)L0->head_dim;
	const size_t head_dim = (size_t)L0->head_dim;
	const dd_string label = app_token_label(m, token);
	(void)snprintf(text.text, sizeof text.text, "probe: token %" PRId32 " ('%.*s')\n", token, app_len(label),
	               app_ptr(label));
	app_out_cstr(ui, text.text);
	(void)snprintf(text.text, sizeof text.text,
	               "  layer %" PRId32 ": sliding_window=%d q_dim=%zu head_dim=%" PRId32 " n_head=%" PRId32
	               " n_rot=%" PRId32 " gated=%d\n",
	               li, L0->sliding_window ? 1 : 0, q_dim, L0->head_dim, L0->n_head, L0->n_rot, L0->attn_gated ? 1 : 0);
	app_out_cstr(ui, text.text);

	const dd_slice_f32 x = app_floats(&a->scratch, n_embd);
	const dd_slice_f32 normed = app_floats(&a->scratch, n_embd);
	dd_slice_f32 q = app_floats(&a->scratch, (size_t)L0->attn_q->ne[1]);
	if (x.p == NULL || normed.p == NULL || q.p == NULL)
	{
		app_error(ui, "no memory for the probe");
		return 1;
	}
	llmcpu_model_embed_row(m->token_embd, x, token, h->embd_scale);
	app_print_stats(ui, "embed * scale", app_view(x));
	llmcpu_rmsnorm_gamma_multi_f32(normed, app_view(x), 1, n_embd,
	                               (dd_view_f32){llmcpu_tensor_f32(L0->attn_norm), n_embd}, h->rms_eps);
	app_print_stats(ui, "rmsnorm * attn_norm", app_view(normed));
	llmcpu_model_gemv(L0->attn_q, app_view(normed), &m->dispatch, q);
	if (L0->attn_q_b != NULL)
	{
		llmcpu_add_inplace_f32(q, (dd_view_f32){llmcpu_tensor_f32(L0->attn_q_b), q.len});
	}
	app_print_stats(ui, "Q = W_q * normed", app_view(q));
	if (L0->attn_gated)
	{
		/* Each head's rows are its query, then its output gate: the queries are kept. */
		for (size_t hh = 0; hh < (size_t)L0->n_head; ++hh)
		{
			memmove(q.p + hh * head_dim, q.p + 2 * hh * head_dim, head_dim * sizeof(float));
		}
		q.len = q_dim;
	}
	if (L0->attn_q_norm != NULL)
	{
		llmcpu_rmsnorm_gamma_multi_f32(q, app_view(q), (size_t)L0->n_head, head_dim,
		                               (dd_view_f32){llmcpu_tensor_f32(L0->attn_q_norm), head_dim}, h->rms_eps);
		app_print_stats(ui, "Q after q_norm", app_view(q));
	}
	/* One RoPE frequency for each pair of rotated lanes, or none. */
	const size_t n_freqs = L0->rope_freqs != NULL ? (size_t)(L0->n_rot / 2) : 0;
	llmcpu_rope_f32(q, (uint32_t)L0->n_head, (uint32_t)L0->head_dim, (uint32_t)L0->n_rot, 0.0f,
	                L0->sliding_window ? h->rope_freq_base_swa : h->rope_freq_base, h->rope_mode,
	                (dd_view_f32){L0->rope_freqs, n_freqs});
	app_print_stats(ui, "Q after RoPE (pos 0)", app_view(q));
	return 0;
}

/* A session of n_ctx positions for a diagnostic, in a->session, profiled under --perf. False after reporting why. */
static bool app_tool_session(app_state* a, const llmcpu_model* m, int32_t n_ctx)
{
	dd_error error;
	memset(&error, 0, sizeof error);
	llmcpu_session_config config = llmcpu_session_default_config(m);
	config.n_ctx = n_ctx;
	config.perf = a->options.perf ? &a->perf : NULL;
	const dd_status status = llmcpu_session_create(&config, a->alloc, &a->session, &error);
	if (status != DD_OK)
	{
		app_error_status(&a->ui, status, &error);
		return false;
	}
	return true;
}

static void app_tool_session_end(app_state* a)
{
	llmcpu_session_destroy(a->session, a->alloc);
	a->session = NULL;
}

/* One token through every layer: the logits' statistics and the five likeliest next tokens. */
static int app_forward(app_state* a, const llmcpu_model* m, llmcpu_token token)
{
	app_ui* ui = &a->ui;
	const llmcpu_model_info* info = &a->model.info;
	app_message text;
	dd_error error;
	memset(&error, 0, sizeof error);
	if (!app_tool_session(a, m, 16))
	{
		return 1;
	}
	const dd_string label = app_token_label(m, token);
	(void)snprintf(text.text, sizeof text.text,
	               "forward: token %" PRId32 " ('%.*s'), %" PRId32 " layers, n_embd %" PRId32 ", vocab %" PRId32 "\n",
	               token, app_len(label), app_ptr(label), info->n_layer, info->n_embd, info->n_vocab);
	app_out_cstr(ui, text.text);
	const uint64_t started = sys_monotonic_ns();
	const dd_status status = llmcpu_session_eval(a->session, (llmcpu_view_token){&token, 1}, &error);
	const dd_view_f32 logits = status == DD_OK ? llmcpu_session_logits(a->session) : (dd_view_f32){NULL, 0};
	const double ms = (double)(sys_monotonic_ns() - started) / 1e6;
	if (logits.p == NULL)
	{
		app_error_status(ui, status, &error);
		app_tool_session_end(a);
		return 1;
	}
	const dd_view_f32 vocab = {logits.p, (size_t)info->n_vocab < logits.len ? (size_t)info->n_vocab : logits.len};
	app_print_stats(ui, "logits", vocab);
	app_print_top5(ui, m, vocab);
	(void)snprintf(text.text, sizeof text.text, "\nforward pass: %.1f ms\n", ms);
	app_out_cstr(ui, text.text);
	app_tool_session_end(a);
	return 0;
}

/* The tokens of text as the library makes them, in scratch: *out views them. */
static dd_status app_tokenize_text(app_state* a, const llmcpu_model* m, dd_string text, bool add_bos,
                                   llmcpu_view_token* out, dd_error* error)
{
	size_t count = 0;
	dd_status status = llmcpu_tokenize(m, text, add_bos, &a->scratch, (llmcpu_slice_token){NULL, 0}, &count, error);
	if (status == DD_OK)
	{
		*out = (llmcpu_view_token){NULL, 0};
		return DD_OK;
	}
	if (status != DD_TOO_SMALL)
	{
		return status;
	}
	llmcpu_token* tokens = (llmcpu_token*)dd_arena_array(&a->scratch, count, sizeof(llmcpu_token),
	                                                     _Alignof(llmcpu_token));
	if (tokens == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("no memory for the tokens"));
	}
	status = llmcpu_tokenize(m, text, add_bos, &a->scratch, (llmcpu_slice_token){tokens, count}, &count, error);
	if (status == DD_OK)
	{
		*out = (llmcpu_view_token){tokens, count};
	}
	return status;
}

static int app_tokenize(app_state* a, const llmcpu_model* m, dd_string text)
{
	app_ui* ui = &a->ui;
	llmcpu_view_token tokens = {NULL, 0};
	dd_error error;
	char line[64];
	memset(&error, 0, sizeof error);
	const dd_status status = app_tokenize_text(a, m, text, llmcpu_token_bos(m) >= 0, &tokens, &error);
	if (status != DD_OK)
	{
		app_error_status(ui, status, &error);
		return 1;
	}
	app_out_cstr(ui, "input  : ");
	app_out(ui, app_cut(text));
	(void)snprintf(line, sizeof line, "\ntokens : %zu\n", tokens.len);
	app_out_cstr(ui, line);
	for (size_t k = 0; k < tokens.len; ++k)
	{
		app_print_token(ui, m, k, tokens.p[k]);
	}
	app_out_cstr(ui, "detok  : ");
	for (size_t k = 0; k < tokens.len; ++k)
	{
		app_out(ui, app_cut(llmcpu_token_piece(m, tokens.p[k])));
	}
	app_out_cstr(ui, "\n");
	return 0;
}

/* The greedy choice after the context: LLMCPU_TOKEN_NULL, after reporting why, when there is none. */
static llmcpu_token app_greedy_next(app_state* a, const llmcpu_sampler_params* greedy)
{
	llmcpu_token next = LLMCPU_TOKEN_NULL;
	dd_error error;
	memset(&error, 0, sizeof error);
	const dd_status status = llmcpu_session_sample(a->session, greedy, &next, &error);
	if (status != DD_OK)
	{
		app_error_status(&a->ui, status, &error);
		return LLMCPU_TOKEN_NULL;
	}
	return next;
}

/* Greedy generation with every token printed: the benchmark harness docs/models.md uses. Prefill and decode are timed
 * apart. */
static int app_generate(app_state* a, const llmcpu_model* m, llmcpu_view_token prompt, int32_t n_predict, int32_t n_ctx)
{
	app_ui* ui = &a->ui;
	char text[160];
	dd_error error;
	memset(&error, 0, sizeof error);
	if (n_ctx <= 0)
	{
		const int64_t wanted = (int64_t)prompt.len + (int64_t)n_predict + 1;
		n_ctx = wanted < 256 ? 256 : (wanted > INT32_MAX ? INT32_MAX : (int32_t)wanted);
	}
	if (!app_tool_session(a, m, n_ctx))
	{
		return 1;
	}
	(void)snprintf(text, sizeof text, "\nprompt (%zu tokens):\n", prompt.len);
	app_out_cstr(ui, text);
	for (size_t i = 0; i < prompt.len; ++i)
	{
		app_print_token(ui, m, i, prompt.p[i]);
	}

	memset(&a->perf, 0, sizeof a->perf);
	const uint64_t prefill_started = sys_monotonic_ns();
	const dd_status prefilled = llmcpu_session_eval(a->session, prompt, &error);
	if (prefilled != DD_OK)
	{
		app_error_status(ui, prefilled, &error);
		app_tool_session_end(a);
		return 1;
	}
	llmcpu_sampler_params greedy = llmcpu_sampler_default_params();
	greedy.temperature = 0.0f;
	llmcpu_token next = app_greedy_next(a, &greedy);
	const double prefill_ms = (double)(sys_monotonic_ns() - prefill_started) / 1e6;
	(void)snprintf(text, sizeof text, "\nprefill: %zu tokens in %.1f ms (%.1f ms/tok)\n", prompt.len, prefill_ms,
	               prefill_ms / (double)prompt.len);
	app_out_cstr(ui, text);

	app_out_cstr(ui, "\ngenerated:\n");
	/* Decode passes are counted: the first token printed came out of the prefill, so it is not one, and dividing by
	 * n_predict would overstate the speed whenever the end of the turn stops it early. */
	int32_t steps = 0;
	const uint64_t generate_started = sys_monotonic_ns();
	for (int32_t g = 0; g < n_predict && next >= 0; ++g)
	{
		app_print_token(ui, m, (size_t)g, next);
		app_out_flush(ui);
		if (llmcpu_token_is_eog(m, next) || g + 1 >= n_predict)
		{
			break;
		}
		memset(&error, 0, sizeof error);
		const dd_status status = llmcpu_session_eval(a->session, (llmcpu_view_token){&next, 1}, &error);
		if (status != DD_OK)
		{
			app_error_status(ui, status, &error);
			break;
		}
		next = app_greedy_next(a, &greedy);
		++steps;
	}
	const double generate_ms = (double)(sys_monotonic_ns() - generate_started) / 1e6;
	(void)snprintf(text, sizeof text, "\ngenerate: %" PRId32 " decode steps in %.1f ms (%.1f ms/tok)\n", steps,
	               generate_ms, generate_ms / (double)(steps > 1 ? steps : 1));
	app_out_cstr(ui, text);
	if (a->options.perf)
	{
		app_perf_report(ui, SYS_STREAM_OUT, &a->perf, (dd_string)DD_STR("prefill + generate"),
		                (int32_t)prompt.len + steps);
	}
	app_tool_session_end(a);
	return 0;
}

/* The whole file at path, into scratch; false after reporting why. */
static bool app_read_text(app_state* a, dd_string path, dd_string* out)
{
	size_t size = 0;
	dd_status status = sys_file_read_all(path, dd_slice_u8_make(NULL, 0), &size, NULL);
	uint8_t* bytes = NULL;
	if (status == DD_TOO_SMALL)
	{
		bytes = (uint8_t*)dd_arena_alloc_uninit(&a->scratch, size + 1, 1);
		status = bytes != NULL ? sys_file_read_all(path, dd_slice_u8_make(bytes, size), &size, NULL) : DD_NO_MEMORY;
	}
	if (status != DD_OK)
	{
		app_message text;
		(void)snprintf(text.text, sizeof text.text, "cannot open '%.*s'", app_len(app_cut(path)), app_ptr(path));
		app_error(&a->ui, text.text);
		return false;
	}
	*out = dd_string_make(bytes, size);
	return true;
}

static dd_status app_score_tokens(app_state* a, llmcpu_view_token tokens, app_progress* bar, double* mean_nll,
                                  double* perplexity, dd_error* error)
{
	const int32_t n_vocab = a->model.info.n_vocab;
	double nll = 0.0;
	for (size_t i = 0; i + 1 < tokens.len; ++i)
	{
		memset(error, 0, sizeof *error);
		const dd_status status = llmcpu_session_eval(a->session, (llmcpu_view_token){tokens.p + i, 1}, error);
		if (status != DD_OK)
		{
			return status;
		}
		const dd_view_f32 logits = llmcpu_session_logits(a->session);
		const llmcpu_token next = tokens.p[i + 1];
		if (n_vocab <= 0 || logits.p == NULL || logits.len < (size_t)n_vocab || next < 0 || next >= n_vocab)
		{
			return dd_fail(error, DD_MALFORMED, (dd_string)DD_STR("invalid logits or next token for perplexity"));
		}
		float top = -INFINITY;
		for (size_t v = 0; v < (size_t)n_vocab; ++v)
		{
			const float value = logits.p[v];
			if (!isfinite(value))
			{
				return dd_fail(error, DD_MALFORMED, (dd_string)DD_STR("non-finite logits"));
			}
			top = value > top ? value : top;
		}
		double sum = 0.0;
		for (size_t v = 0; v < (size_t)n_vocab; ++v)
		{
			sum += exp((double)(logits.p[v] - top));
		}
		nll += ((double)top + log(sum)) - (double)logits.p[next];
		app_progress_update(bar, (double)(i + 1) / (double)(tokens.len - 1), "");
	}
	*mean_nll = nll / (double)(tokens.len - 1);
	*perplexity = exp(*mean_nll);
	if (!isfinite(*mean_nll) || !isfinite(*perplexity))
	{
		return dd_fail(error, DD_TOO_LARGE, (dd_string)DD_STR("non-finite perplexity score"));
	}
	return DD_OK;
}

/* The perplexity of the first max_tokens tokens of a text file: exp of the mean negative log-likelihood the model gives
 * each next token. Lower is better; comparing weight formats or code changes on one text is the point, not the
 * number. */
static int app_perplexity(app_state* a, const llmcpu_model* m, dd_string text_path, int32_t max_tokens)
{
	app_ui* ui = &a->ui;
	app_message text;
	dd_string content = dd_string_make(NULL, 0);
	llmcpu_view_token tokens = {NULL, 0};
	dd_error error;
	memset(&error, 0, sizeof error);
	if (!app_read_text(a, text_path, &content))
	{
		return 1;
	}
	const dd_status tokenized = app_tokenize_text(a, m, content, llmcpu_token_bos(m) >= 0, &tokens, &error);
	if (tokenized != DD_OK)
	{
		app_error_status(ui, tokenized, &error);
		return 1;
	}
	if (tokens.len > (size_t)max_tokens)
	{
		tokens.len = (size_t)max_tokens;
	}
	if (tokens.len < 2)
	{
		(void)snprintf(text.text, sizeof text.text, "'%.*s' is too short to score", app_len(app_cut(text_path)),
		               app_ptr(text_path));
		app_error(ui, text.text);
		return 1;
	}
	if (!app_tool_session(a, m, (int32_t)tokens.len))
	{
		return 1;
	}
	const uint64_t started = sys_monotonic_ns();
	app_progress bar;
	app_progress_begin(&bar, ui, "Scoring", dd_string_make(NULL, 0));
	double mean_nll;
	double perplexity;
	const dd_status scored = app_score_tokens(a, tokens, &bar, &mean_nll, &perplexity, &error);
	int rc = 1;
	app_progress_finish(&bar, scored == DD_OK ? "done" : "failed");
	if (scored == DD_OK)
	{
		(void)snprintf(text.text, sizeof text.text, "perplexity %.4f over %zu tokens (mean NLL %.4f) in %.1f s\n",
		               perplexity, tokens.len - 1, mean_nll, (double)(sys_monotonic_ns() - started) / 1e9);
		app_out_cstr(ui, text.text);
		rc = 0;
	}
	else
	{
		app_error_status(ui, scored, &error);
	}
	app_tool_session_end(a);
	return rc;
}

/* --gemma-gen's prompt: space-, tab- or comma-separated token ids, in scratch. False after reporting a bad one. */
static bool app_parse_ids(app_state* a, dd_string ids, int32_t n_vocab, llmcpu_view_token* out)
{
	size_t count = 0;
	for (size_t i = 0; i < ids.len;)
	{
		while (i < ids.len && (ids.p[i] == ' ' || ids.p[i] == '\t' || ids.p[i] == ','))
		{
			++i;
		}
		if (i < ids.len)
		{
			++count;
		}
		while (i < ids.len && ids.p[i] != ' ' && ids.p[i] != '\t' && ids.p[i] != ',')
		{
			++i;
		}
	}
	llmcpu_token* tokens = (llmcpu_token*)dd_arena_array(&a->scratch, count, sizeof(llmcpu_token),
	                                                     _Alignof(llmcpu_token));
	if (count != 0 && tokens == NULL)
	{
		app_error(&a->ui, "no memory for the prompt");
		return false;
	}
	size_t k = 0;
	for (size_t i = 0; i < ids.len;)
	{
		while (i < ids.len && (ids.p[i] == ' ' || ids.p[i] == '\t' || ids.p[i] == ','))
		{
			++i;
		}
		const size_t start = i;
		while (i < ids.len && ids.p[i] != ' ' && ids.p[i] != '\t' && ids.p[i] != ',')
		{
			++i;
		}
		if (i > start && !app_parse_token(&a->ui, dd_string_make(ids.p + start, i - start), n_vocab, &tokens[k++]))
		{
			return false;
		}
	}
	*out = (llmcpu_view_token){tokens, k};
	return true;
}

/* The modes that load the model: --gemma-info, -probe, -forward, -tokenize, -prompt, -gen and --perplexity. */
static int app_model_tool_with(app_state* a)
{
	const app_options* o = &a->options;
	const llmcpu_model* m = a->model.model;
	const int32_t n_vocab = a->model.info.n_vocab;
	llmcpu_token token = llmcpu_token_bos(m);
	int32_t n_predict = 16;
	int32_t n_ctx = 0;
	if (token < 0)
	{
		token = 0;
	}
	switch (o->mode)
	{
	case APP_MODE_MODEL_INFO: app_print_model_info(&a->ui, m); return 0;
	case APP_MODE_PROBE:
		return o->n_args < 2 || app_parse_token(&a->ui, o->args[1], n_vocab, &token) ? app_probe(a, m, token) : 1;
	case APP_MODE_FORWARD:
		return o->n_args < 2 || app_parse_token(&a->ui, o->args[1], n_vocab, &token) ? app_forward(a, m, token) : 1;
	case APP_MODE_TOKENIZE: return app_tokenize(a, m, o->args[1]);
	case APP_MODE_PROMPT:
	case APP_MODE_GEN:
	{
		llmcpu_view_token prompt = {NULL, 0};
		if ((o->n_args > 2 && !app_parse_count(&a->ui, o->args[2], "token count", &n_predict)) ||
		    (o->n_args > 3 && !app_parse_count(&a->ui, o->args[3], "context size", &n_ctx)))
		{
			return 1;
		}
		if (o->mode == APP_MODE_PROMPT)
		{
			dd_error error;
			memset(&error, 0, sizeof error);
			const dd_status status = app_tokenize_text(a, m, o->args[1], llmcpu_token_bos(m) >= 0, &prompt, &error);
			if (status != DD_OK)
			{
				app_error_status(&a->ui, status, &error);
				return 1;
			}
		}
		else if (!app_parse_ids(a, o->args[1], n_vocab, &prompt))
		{
			return 1;
		}
		if (prompt.len == 0)
		{
			prompt = (llmcpu_view_token){&token, 1};
		}
		return app_generate(a, m, prompt, n_predict, n_ctx);
	}
	case APP_MODE_PERPLEXITY:
	{
		int32_t n_tokens = 512;
		if (o->n_args > 2 && !app_parse_count(&a->ui, o->args[2], "token count", &n_tokens))
		{
			return 1;
		}
		return app_perplexity(a, m, o->args[1], n_tokens);
	}
	case APP_MODE_CHAT:
	case APP_MODE_HELP:
	case APP_MODE_VERSION:
	case APP_MODE_LIST_MODELS:
	case APP_MODE_DOWNLOAD:
	case APP_MODE_GGUF_INFO:
	case APP_MODE_GGUF_STATS:
	case APP_MODE_INSPECT_MODEL:
	case APP_MODE_INSPECT_ALL: break;
	}
	return 1;
}

/* Loads the model, which reads its file in place, runs the tool, and closes the model. */
static int app_model_tool(app_state* a)
{
	const dd_arena_mark mark = dd_arena_save(&a->scratch);
	int rc = 1;
	if (app_load_model(a, a->options.args[0], a->options.weights, &a->model))
	{
		rc = app_model_tool_with(a);
		app_model_close(&a->model, a->alloc);
	}
	dd_arena_restore(&a->scratch, mark);
	return rc;
}

int app_run_devtool(app_state* a)
{
	const app_options* o = &a->options;
	const dd_string none = dd_string_make(NULL, 0);
	switch (o->mode)
	{
	case APP_MODE_GGUF_INFO: return app_gguf_info(a, o->args[0]);
	case APP_MODE_GGUF_STATS: return app_gguf_stats(a, o->args[0], o->n_args > 1 ? o->args[1] : none);
	case APP_MODE_INSPECT_MODEL: return app_inspect_model(a, o->args[0]);
	case APP_MODE_INSPECT_ALL: return app_inspect_all(a);
	case APP_MODE_MODEL_INFO:
	case APP_MODE_PROBE:
	case APP_MODE_FORWARD:
	case APP_MODE_TOKENIZE:
	case APP_MODE_PROMPT:
	case APP_MODE_GEN:
	case APP_MODE_PERPLEXITY: return app_model_tool(a);
	case APP_MODE_CHAT:
	case APP_MODE_HELP:
	case APP_MODE_VERSION:
	case APP_MODE_LIST_MODELS:
	case APP_MODE_DOWNLOAD: break;
	}
	return 1;
}
