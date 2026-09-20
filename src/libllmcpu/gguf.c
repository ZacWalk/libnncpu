/* gguf.c - the GGUF index, parsed in place over the file's bytes. The checks run in the reference reader's order, so a
 * file it refuses is refused here with the same reason. See gguf.h. */

#include "gguf.h"

#include "runtime.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

static const uint32_t llmcpu_gguf_magic = UINT32_C(0x46554747); /* "GGUF", little-endian */
static const uint64_t llmcpu_gguf_max_string_len = UINT64_C(1) << 24;
static const uint64_t llmcpu_gguf_max_array_len = UINT64_C(1) << 28;
static const uint64_t llmcpu_gguf_max_tensor_count = UINT64_C(1) << 20;
static const uint64_t llmcpu_gguf_max_kv_count = UINT64_C(1) << 20;
static const uint64_t llmcpu_gguf_min_budget_bytes = UINT64_C(256) << 20;
/* Each metadata value is budgeted at the size of the record the reference reader kept for it (96 bytes on x64), so
   the files refused by the budget are the same ones. */
static const uint64_t llmcpu_gguf_value_bytes = 96;
static const dd_string llmcpu_gguf_outside = DD_STR(
	"a tensor's data lies outside the file (is the download incomplete?)");

enum
{
	LLMCPU_GGUF_MAX_DEPTH = 8
};

typedef struct gguf_in
{
	dd_view_u8 data; /* the bytes read: the file, or an array's elements */
	size_t pos;
	uint64_t values_left; /* metadata values still within budget */
	bool failed;
	dd_string what; /* why it failed: the first refusal */
} gguf_in;

typedef struct gguf_block
{
	uint32_t bytes; /* of storage per block */
	uint32_t elems; /* elements per block */
} gguf_block;

typedef struct gguf_frame
{
	uint32_t type; /* the element type */
	uint64_t left; /* elements not yet read */
} gguf_frame;

static bool gguf_fail(gguf_in* in, dd_string what)
{
	if (!in->failed)
	{
		in->failed = true;
		in->what = what;
	}
	return false;
}

static size_t gguf_left(const gguf_in* in)
{
	return in->data.len - in->pos;
}

static bool gguf_take(gguf_in* in, size_t n, const uint8_t** at)
{
	if (in->failed)
	{
		return false;
	}
	if (n > gguf_left(in))
	{
		return gguf_fail(in, (dd_string)DD_STR("it ends early (truncated?)"));
	}
	if (n != 0 && in->data.p == NULL)
	{
		return gguf_fail(in, (dd_string)DD_STR("it has a length but no bytes"));
	}
	*at = in->data.p != NULL ? in->data.p + in->pos : NULL;
	in->pos += n;
	return true;
}

static uint64_t gguf_le(const uint8_t* p, size_t n)
{
	uint64_t v = 0;
	for (size_t i = n; i-- > 0;)
	{
		v = (v << 8) | p[i];
	}
	return v;
}

static bool gguf_u32(gguf_in* in, uint32_t* v)
{
	const uint8_t* p = NULL;
	if (!gguf_take(in, 4, &p))
	{
		return false;
	}
	*v = (uint32_t)gguf_le(p, 4);
	return true;
}

static bool gguf_u64(gguf_in* in, uint64_t* v)
{
	const uint8_t* p = NULL;
	if (!gguf_take(in, 8, &p))
	{
		return false;
	}
	*v = gguf_le(p, 8);
	return true;
}

static bool gguf_string(gguf_in* in, dd_string* s)
{
	uint64_t n = 0;
	if (!gguf_u64(in, &n))
	{
		return false;
	}
	if (n > llmcpu_gguf_max_string_len)
	{
		return gguf_fail(in, (dd_string)DD_STR("a string is implausibly long"));
	}
	if (n > (uint64_t)gguf_left(in))
	{
		return gguf_fail(in, (dd_string)DD_STR("it ends early (truncated?)"));
	}
	*s = dd_string_make(in->data.p != NULL ? in->data.p + in->pos : NULL, (size_t)n);
	in->pos += (size_t)n;
	return true;
}

static bool gguf_budget(gguf_in* in)
{
	if (in->values_left == 0)
	{
		return gguf_fail(in, (dd_string)DD_STR("its metadata would take implausibly much memory"));
	}
	--in->values_left;
	return true;
}

/* The bytes of an array's elements: from `start` to the read position. */
static dd_view_u8 gguf_span(const gguf_in* in, size_t start)
{
	return dd_view_u8_make(in->data.p != NULL ? in->data.p + start : NULL, in->pos - start);
}

/* The size of a fixed-size value of `type` in the file, 0 for strings, arrays and codes this build does not know. */
static size_t gguf_fixed_size_of(uint32_t type)
{
	switch (type)
	{
	case LLMCPU_GGUF_TYPE_UINT8:
	case LLMCPU_GGUF_TYPE_INT8:
	case LLMCPU_GGUF_TYPE_BOOL: return 1;
	case LLMCPU_GGUF_TYPE_UINT16:
	case LLMCPU_GGUF_TYPE_INT16: return 2;
	case LLMCPU_GGUF_TYPE_UINT32:
	case LLMCPU_GGUF_TYPE_INT32:
	case LLMCPU_GGUF_TYPE_FLOAT32: return 4;
	case LLMCPU_GGUF_TYPE_UINT64:
	case LLMCPU_GGUF_TYPE_INT64:
	case LLMCPU_GGUF_TYPE_FLOAT64: return 8;
	default: return 0;
	}
}

/* The fewest bytes one element of `type` takes in the file. */
static uint64_t gguf_min_bytes(uint32_t type)
{
	switch (type)
	{
	case LLMCPU_GGUF_TYPE_STRING: return 8; /* the length prefix */
	case LLMCPU_GGUF_TYPE_ARRAY: return 12; /* element type and length */
	default:
	{
		const size_t size = gguf_fixed_size_of(type);
		return size != 0 ? size : 1;
	}
	}
}

/* A two's complement value of `bits` bits, sign-extended. */
static int64_t gguf_signed(uint64_t u, uint32_t bits)
{
	const uint64_t half = UINT64_C(1) << (bits - 1);
	return u >= half ? (int64_t)(u - half) - (int64_t)half : (int64_t)u;
}

static int64_t gguf_signed64(uint64_t u)
{
	if (u > (uint64_t)INT64_MAX)
	{
		return -(int64_t)(~u) - 1;
	}
	return (int64_t)u;
}

static double gguf_f32_bits(uint32_t bits)
{
	float f;
	memcpy(&f, &bits, sizeof f);
	return (double)f;
}

static double gguf_f64_bits(uint64_t bits)
{
	double d;
	memcpy(&d, &bits, sizeof d);
	return d;
}

/* Decodes a fixed-size value of `type` at p, which holds gguf_fixed_size_of(type) bytes. */
static void gguf_decode_fixed(uint32_t type, const uint8_t* p, llmcpu_gguf_value* v)
{
	switch (type)
	{
	case LLMCPU_GGUF_TYPE_UINT8: v->u64 = p[0]; break;
	case LLMCPU_GGUF_TYPE_INT8: v->i64 = gguf_signed(gguf_le(p, 1), 8); break;
	case LLMCPU_GGUF_TYPE_UINT16: v->u64 = gguf_le(p, 2); break;
	case LLMCPU_GGUF_TYPE_INT16: v->i64 = gguf_signed(gguf_le(p, 2), 16); break;
	case LLMCPU_GGUF_TYPE_UINT32: v->u64 = gguf_le(p, 4); break;
	case LLMCPU_GGUF_TYPE_INT32: v->i64 = gguf_signed(gguf_le(p, 4), 32); break;
	case LLMCPU_GGUF_TYPE_FLOAT32: v->f64 = gguf_f32_bits((uint32_t)gguf_le(p, 4)); break;
	case LLMCPU_GGUF_TYPE_BOOL: v->u64 = p[0] != 0 ? 1 : 0; break;
	case LLMCPU_GGUF_TYPE_UINT64: v->u64 = gguf_le(p, 8); break;
	case LLMCPU_GGUF_TYPE_INT64: v->i64 = gguf_signed64(gguf_le(p, 8)); break;
	case LLMCPU_GGUF_TYPE_FLOAT64: v->f64 = gguf_f64_bits(gguf_le(p, 8)); break;
	default: break;
	}
}

/* Reads an array's element type and length, and checks the length against the file and the budget before any element
   is read. */
static bool gguf_array_header(gguf_in* in, uint32_t* elem, uint64_t* len)
{
	uint32_t type = 0;
	uint64_t n = 0;
	if (!gguf_u32(in, &type) || !gguf_u64(in, &n))
	{
		return false;
	}
	/* Every element takes at least this many bytes of the file, so a length the rest of the file cannot hold is corrupt
	 * or hostile. Checking first keeps a few bytes from claiming gigabytes. */
	if (n > llmcpu_gguf_max_array_len || n > (uint64_t)gguf_left(in) / gguf_min_bytes(type))
	{
		return gguf_fail(in, (dd_string)DD_STR("an array is longer than the file can hold"));
	}
	if (n > in->values_left)
	{
		return gguf_fail(in, (dd_string)DD_STR("its metadata would take implausibly much memory"));
	}
	*elem = type;
	*len = n;
	return true;
}

/* Reads every element of an array whose header was read and checked, and every array nested in it. The open arrays
 * live on an explicit stack of LLMCPU_GGUF_MAX_DEPTH frames, so the nesting never grows the call stack. */
static bool gguf_skip_elements(gguf_in* in, uint32_t type, uint64_t len)
{
	gguf_frame open[LLMCPU_GGUF_MAX_DEPTH];
	size_t depth = 1;
	open[0].type = type;
	open[0].left = len;
	while (depth != 0)
	{
		gguf_frame* f = &open[depth - 1];
		if (f->left == 0)
		{
			--depth;
			continue;
		}
		const size_t size = gguf_fixed_size_of(f->type);
		if (size != 0)
		{
			/* One value of the budget per element; the header check has already made sure they fit in the file. */
			if (f->left > in->values_left)
			{
				return gguf_fail(in, (dd_string)DD_STR("its metadata would take implausibly much memory"));
			}
			if (f->left > (uint64_t)(gguf_left(in) / size))
			{
				return gguf_fail(in, (dd_string)DD_STR("it ends early (truncated?)"));
			}
			in->values_left -= f->left;
			in->pos += (size_t)f->left * size;
			f->left = 0;
			continue;
		}
		if (!gguf_budget(in))
		{
			return false;
		}
		if (f->type == LLMCPU_GGUF_TYPE_STRING)
		{
			dd_string s;
			if (!gguf_string(in, &s))
			{
				return false;
			}
			f->left -= 1;
			continue;
		}
		if (f->type != LLMCPU_GGUF_TYPE_ARRAY)
		{
			return gguf_fail(in, (dd_string)DD_STR("a metadata value has an unknown type"));
		}
		if (depth >= LLMCPU_GGUF_MAX_DEPTH)
		{
			return gguf_fail(in, (dd_string)DD_STR("arrays are nested too deeply"));
		}
		uint32_t elem = 0;
		uint64_t n = 0;
		if (!gguf_array_header(in, &elem, &n))
		{
			return false;
		}
		f->left -= 1;
		open[depth].type = elem;
		open[depth].left = n;
		++depth;
	}
	return true;
}

/* Reads one value of `type` into *v: the budget is charged first, as the reference reader charges it. */
static bool gguf_value_read(gguf_in* in, uint32_t type, llmcpu_gguf_value* v)
{
	memset(v, 0, sizeof *v);
	v->type = type;
	if (!gguf_budget(in))
	{
		return false;
	}
	if (type == LLMCPU_GGUF_TYPE_ARRAY)
	{
		uint32_t elem = 0;
		uint64_t len = 0;
		if (!gguf_array_header(in, &elem, &len))
		{
			return false;
		}
		const size_t start = in->pos;
		if (!gguf_skip_elements(in, elem, len))
		{
			return false;
		}
		v->arr.type = elem;
		v->arr.len = (size_t)len;
		v->arr.bytes = gguf_span(in, start);
		return true;
	}
	if (type == LLMCPU_GGUF_TYPE_STRING)
	{
		return gguf_string(in, &v->str);
	}
	const size_t size = gguf_fixed_size_of(type);
	if (size == 0)
	{
		return gguf_fail(in, (dd_string)DD_STR("a metadata value has an unknown type"));
	}
	const uint8_t* p = NULL;
	if (!gguf_take(in, size, &p))
	{
		return false;
	}
	gguf_decode_fixed(type, p, v);
	return true;
}

/* Replies with a refusal of the file: "not a valid GGUF file: <what>". */
static dd_status gguf_refuse(dd_error* error, dd_string what)
{
	uint8_t text[320];
	llmcpu_string_buf b = llmcpu_string_buf_make(dd_slice_u8_make(text, sizeof text));
	llmcpu_string_buf_add(&b, (dd_string)DD_STR("not a valid GGUF file: "));
	llmcpu_string_buf_add(&b, what);
	return dd_fail(error, DD_MALFORMED, llmcpu_string_buf_text(&b));
}

static dd_status gguf_refuse_version(dd_error* error, uint32_t version)
{
	char text[80];
	int n = snprintf(text, sizeof text, "GGUF version %" PRIu32 "; llmcpu reads versions 2 and 3", version);
	const size_t len = n < 0 ? 0 : ((size_t)n < sizeof text ? (size_t)n : sizeof text - 1);
	return dd_fail(error, DD_UNSUPPORTED, dd_string_make((const uint8_t*)text, len));
}

/* The whole parse. With an arena it fills the index; without one it only measures and refuses what the parse would. */
static dd_status gguf_scan(dd_view_u8 file, dd_arena* arena, llmcpu_gguf* out, size_t* index_bytes, dd_error* error)
{
	gguf_in in;
	in.data = file;
	in.pos = 0;
	in.values_left = (uint64_t)file.len > llmcpu_gguf_min_budget_bytes ? (uint64_t)file.len
	                                                                   : llmcpu_gguf_min_budget_bytes;
	in.values_left /= llmcpu_gguf_value_bytes;
	in.failed = false;
	in.what = dd_string_make(NULL, 0);

	uint32_t magic = 0;
	if (!gguf_u32(&in, &magic))
	{
		return gguf_refuse(error, in.what);
	}
	if (magic != llmcpu_gguf_magic)
	{
		return dd_fail(error, DD_MALFORMED, (dd_string)DD_STR("not a GGUF file"));
	}
	uint32_t version = 0;
	if (!gguf_u32(&in, &version))
	{
		return gguf_refuse(error, in.what);
	}
	if (version != 2 && version != 3)
	{
		return gguf_refuse_version(error, version);
	}

	uint64_t n_tensors = 0;
	uint64_t n_kv = 0;
	if (!gguf_u64(&in, &n_tensors) || !gguf_u64(&in, &n_kv))
	{
		return gguf_refuse(error, in.what);
	}
	/* Each metadata entry takes at least 13 bytes of the file and each tensor descriptor 32, so counts the rest of the
	 * file cannot hold are refused before anything is sized. */
	if (n_tensors > llmcpu_gguf_max_tensor_count || n_kv > llmcpu_gguf_max_kv_count ||
	    n_kv * 13 + n_tensors * 32 > (uint64_t)gguf_left(&in))
	{
		gguf_fail(&in, (dd_string)DD_STR("its tensor and metadata counts do not fit in the file"));
		return gguf_refuse(error, in.what);
	}

	llmcpu_gguf_kv* kvs = NULL;
	llmcpu_gguf_tensor* tensors = NULL;
	if (arena != NULL)
	{
		kvs = dd_arena_array(arena, (size_t)n_kv, sizeof *kvs, _Alignof(llmcpu_gguf_kv));
		tensors = dd_arena_array(arena, (size_t)n_tensors, sizeof *tensors, _Alignof(llmcpu_gguf_tensor));
		if (kvs == NULL || tensors == NULL)
		{
			return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("the metadata index does not fit in its arena"));
		}
	}

	uint64_t alignment = 32;
	bool have_alignment = false;
	for (uint64_t i = 0; i < n_kv; ++i)
	{
		llmcpu_gguf_kv kv;
		memset(&kv, 0, sizeof kv);
		uint32_t type = 0;
		if (!gguf_string(&in, &kv.key) || !gguf_u32(&in, &type) || !gguf_value_read(&in, type, &kv.value))
		{
			return gguf_refuse(error, in.what);
		}
		if (!have_alignment && dd_string_eq(kv.key, (dd_string)DD_STR("general.alignment")) &&
		    kv.value.type == LLMCPU_GGUF_TYPE_UINT32)
		{
			alignment = kv.value.u64 != 0 ? kv.value.u64 : 32;
			have_alignment = true;
			if ((alignment & (alignment - 1)) != 0)
			{
				gguf_fail(&in, (dd_string)DD_STR("its alignment is not a power of two"));
				return gguf_refuse(error, in.what);
			}
		}
		if (kvs != NULL)
		{
			kvs[i] = kv;
		}
	}

	uint64_t data_end = 0; /* the furthest any tensor's bytes reach, from the start of the data block */
	for (uint64_t i = 0; i < n_tensors; ++i)
	{
		llmcpu_gguf_tensor t;
		memset(&t, 0, sizeof t);
		if (!gguf_string(&in, &t.name) || !gguf_u32(&in, &t.n_dims))
		{
			return gguf_refuse(error, in.what);
		}
		if (t.n_dims == 0 || t.n_dims > 4)
		{
			gguf_fail(&in, (dd_string)DD_STR("a tensor has an invalid number of dimensions"));
			return gguf_refuse(error, in.what);
		}
		for (uint32_t d = 0; d < 4; ++d)
		{
			t.ne[d] = 1;
		}
		for (uint32_t d = 0; d < t.n_dims; ++d)
		{
			if (!gguf_u64(&in, &t.ne[d]))
			{
				return gguf_refuse(error, in.what);
			}
		}
		if (!gguf_u32(&in, &t.ggml_type) || !gguf_u64(&in, &t.offset))
		{
			return gguf_refuse(error, in.what);
		}
		/* The layout checks the type and the shape and counts the bytes exactly. The offset is the file's, and the bytes
		 * must lie inside the file, which can be checked only once they are counted. */
		llmcpu_gguf_layout layout = {0};
		const dd_status shape = llmcpu_gguf_tensor_layout(&t, &layout, error);
		if (shape != DD_OK)
		{
			return shape;
		}
		if (t.offset > UINT64_MAX - layout.bytes)
		{
			gguf_fail(&in, llmcpu_gguf_outside);
			return gguf_refuse(error, in.what);
		}
		if (t.offset + layout.bytes > data_end)
		{
			data_end = t.offset + layout.bytes;
		}
		if (tensors != NULL)
		{
			tensors[i] = t;
		}
	}

	/* The tensor data block starts at the next multiple of the alignment past the descriptor table, and every tensor's
	 * bytes lie inside the file, so whatever reads them through the index reads only the caller's view. */
	const uint64_t pos = (uint64_t)in.pos;
	const uint64_t data_offset = (pos + alignment - 1) / alignment * alignment;
	if (n_tensors != 0 && (data_offset > (uint64_t)file.len || data_end > (uint64_t)file.len - data_offset))
	{
		gguf_fail(&in, llmcpu_gguf_outside);
		return gguf_refuse(error, in.what);
	}

	if (index_bytes != NULL)
	{
		*index_bytes = (size_t)n_kv * sizeof(llmcpu_gguf_kv) + (_Alignof(llmcpu_gguf_kv) - 1) +
		               (size_t)n_tensors * sizeof(llmcpu_gguf_tensor) + (_Alignof(llmcpu_gguf_tensor) - 1);
	}
	if (out != NULL)
	{
		out->file = file;
		out->version = version;
		out->alignment = alignment;
		out->data_offset = data_offset;
		out->kv.p = kvs;
		out->kv.len = (size_t)n_kv;
		out->tensors.p = tensors;
		out->tensors.len = (size_t)n_tensors;
	}
	return DD_OK;
}

dd_status llmcpu_gguf_measure(dd_view_u8 file, size_t* index_bytes, dd_error* error)
{
	LLMCPU_CHECK(index_bytes != NULL);
	return gguf_scan(file, NULL, NULL, index_bytes, error);
}

dd_status llmcpu_gguf_parse(dd_view_u8 file, dd_arena* arena, llmcpu_gguf* out, dd_error* error)
{
	LLMCPU_CHECK(arena != NULL && out != NULL);
	const dd_arena_mark mark = dd_arena_save(arena);
	const dd_status status = gguf_scan(file, arena, out, NULL, error);
	if (status != DD_OK)
	{
		dd_arena_restore(arena, mark);
	}
	return status;
}

const llmcpu_gguf_value* llmcpu_gguf_find_kv(const llmcpu_gguf* g, dd_string key)
{
	LLMCPU_CHECK(g != NULL);
	for (size_t i = 0; i < g->kv.len; ++i)
	{
		if (dd_string_eq(g->kv.p[i].key, key))
		{
			return &g->kv.p[i].value;
		}
	}
	return NULL;
}

size_t llmcpu_gguf_find_tensor(const llmcpu_gguf* g, dd_string name)
{
	LLMCPU_CHECK(g != NULL);
	for (size_t i = 0; i < g->tensors.len; ++i)
	{
		if (dd_string_eq(g->tensors.p[i].name, name))
		{
			return i;
		}
	}
	return SIZE_MAX;
}

bool llmcpu_gguf_cursor_next(llmcpu_gguf_cursor* cursor, llmcpu_gguf_value* out)
{
	LLMCPU_CHECK(cursor != NULL && out != NULL);
	if (cursor->index >= cursor->arr.len)
	{
		return false;
	}
	/* The elements were checked when the file was parsed, so the budget is unlimited here. */
	gguf_in in;
	in.data = cursor->arr.bytes;
	in.pos = cursor->pos;
	in.values_left = UINT64_MAX;
	in.failed = false;
	in.what = dd_string_make(NULL, 0);
	const bool ok = gguf_value_read(&in, cursor->arr.type, out);
	LLMCPU_CHECK(ok);
	cursor->pos = in.pos;
	++cursor->index;
	return true;
}

llmcpu_gguf_value llmcpu_gguf_array_at(llmcpu_gguf_array arr, size_t index)
{
	LLMCPU_CHECK(index < arr.len);
	llmcpu_gguf_value v;
	memset(&v, 0, sizeof v);
	const size_t size = gguf_fixed_size_of(arr.type);
	if (size != 0)
	{
		v.type = arr.type;
		gguf_decode_fixed(arr.type, arr.bytes.p + index * size, &v);
		return v;
	}
	llmcpu_gguf_cursor c;
	c.arr = arr;
	c.index = 0;
	c.pos = 0;
	for (size_t k = 0; k <= index; ++k)
	{
		const bool ok = llmcpu_gguf_cursor_next(&c, &v);
		LLMCPU_CHECK(ok);
	}
	return v;
}

static gguf_block gguf_block_for(uint32_t type)
{
	gguf_block b = {0, 0};
	switch (type)
	{
	case LLMCPU_GGML_F32: b = (gguf_block){4, 1}; break;
	case LLMCPU_GGML_F16: b = (gguf_block){2, 1}; break;
	case LLMCPU_GGML_Q4_0: b = (gguf_block){18, 32}; break;
	case LLMCPU_GGML_Q4_1: b = (gguf_block){20, 32}; break;
	case LLMCPU_GGML_Q5_0: b = (gguf_block){22, 32}; break;
	case LLMCPU_GGML_Q5_1: b = (gguf_block){24, 32}; break;
	case LLMCPU_GGML_Q8_0: b = (gguf_block){34, 32}; break;
	case LLMCPU_GGML_Q8_1: b = (gguf_block){40, 32}; break;
	/* K-quants: 256 elements a block, sizes as ggml's block_q*_k structs. */
	case LLMCPU_GGML_Q2_K: b = (gguf_block){84, 256}; break;
	case LLMCPU_GGML_Q3_K: b = (gguf_block){110, 256}; break;
	case LLMCPU_GGML_Q4_K: b = (gguf_block){144, 256}; break;
	case LLMCPU_GGML_Q5_K: b = (gguf_block){176, 256}; break;
	case LLMCPU_GGML_Q6_K: b = (gguf_block){210, 256}; break;
	case LLMCPU_GGML_Q8_K: b = (gguf_block){292, 256}; break;
	case LLMCPU_GGML_I8: b = (gguf_block){1, 1}; break;
	case LLMCPU_GGML_I16: b = (gguf_block){2, 1}; break;
	case LLMCPU_GGML_I32: b = (gguf_block){4, 1}; break;
	case LLMCPU_GGML_I64: b = (gguf_block){8, 1}; break;
	case LLMCPU_GGML_F64: b = (gguf_block){8, 1}; break;
	case LLMCPU_GGML_BF16: b = (gguf_block){2, 1}; break;
	default: break;
	}
	return b;
}

/* The longest prefix of a name, at most max bytes, that ends on a character's boundary: a name cut for a message. */
static int gguf_name_clip(dd_string name, size_t max)
{
	size_t n = name.len < max ? name.len : max;
	if (name.p == NULL)
	{
		return 0;
	}
	while (n > 0 && n < name.len && (name.p[n] & 0xC0u) == 0x80u)
	{
		--n;
	}
	return (int)n;
}

dd_status llmcpu_gguf_tensor_layout(const llmcpu_gguf_tensor* tensor, llmcpu_gguf_layout* out, dd_error* error)
{
	LLMCPU_CHECK(tensor != NULL && out != NULL && tensor->n_dims >= 1 && tensor->n_dims <= 4);
	const gguf_block b = gguf_block_for(tensor->ggml_type);
	const char* name = tensor->name.p != NULL ? (const char*)tensor->name.p : "";
	const int name_len = gguf_name_clip(tensor->name, 64);
	/* llmcpu keeps dimensions as 32-bit ints, and byte counts are derived from the element count, so a dimension beyond
	 * INT32_MAX, or a count whose byte size (up to 8 bytes an element) would wrap, would let a small file describe a huge
	 * tensor. */
	const uint64_t max_elements = (uint64_t)INT64_MAX / 8;
	uint64_t elements = 1;
	char text[200];
	if (b.elems == 0)
	{
		uint8_t type_text[16];
		const dd_string type_name = llmcpu_gguf_ggml_type_name(tensor->ggml_type,
		                                                       dd_slice_u8_make(type_text, sizeof type_text));
		(void)snprintf(text, sizeof text,
		               "tensor '%.*s' is %.*s, which llmcpu has no block layout for, so its size cannot be counted",
		               name_len, name, (int)type_name.len, (const char*)type_name.p);
		return dd_fail(error, DD_MALFORMED, dd_string_cstr(text));
	}
	for (uint32_t d = 0; d < tensor->n_dims; ++d)
	{
		if (tensor->ne[d] > (uint64_t)INT32_MAX || (tensor->ne[d] != 0 && elements > max_elements / tensor->ne[d]))
		{
			(void)snprintf(text, sizeof text, "tensor '%.*s' has an impossible shape", name_len, name);
			return dd_fail(error, DD_MALFORMED, dd_string_cstr(text));
		}
		elements *= tensor->ne[d];
	}
	/* A row is whole blocks, as ggml requires of a quantized row; the element count then is too, so the division below
	 * is exact and the count is never floored. */
	if (tensor->ne[0] % b.elems != 0)
	{
		(void)snprintf(text, sizeof text,
		               "tensor '%.*s' has %" PRIu64 " elements in a row, not whole %" PRIu32 "-element blocks",
		               name_len, name, tensor->ne[0], b.elems);
		return dd_fail(error, DD_MALFORMED, dd_string_cstr(text));
	}
	const uint64_t blocks = elements / b.elems;
	if (blocks > UINT64_MAX / b.bytes)
	{
		(void)snprintf(text, sizeof text, "tensor '%.*s' has an impossible shape", name_len, name);
		return dd_fail(error, DD_MALFORMED, dd_string_cstr(text));
	}
	out->elements = elements;
	out->bytes = blocks * b.bytes;
	out->block_elems = b.elems;
	out->block_bytes = b.bytes;
	return DD_OK;
}

dd_view_u8 llmcpu_gguf_tensor_data(const llmcpu_gguf* g, size_t index)
{
	dd_view_u8 none = {NULL, 0};
	if (index >= g->tensors.len)
	{
		return none;
	}
	const uint64_t rel = g->tensors.p[index].offset;
	/* Guard the sum before bounds-checking it: a malformed offset could otherwise wrap to a small position. */
	if (rel > UINT64_MAX - g->data_offset)
	{
		return none;
	}
	const uint64_t off = g->data_offset + rel;
	if (off >= (uint64_t)g->file.len)
	{
		return none;
	}
	/* The whole payload must lie inside the file: a small offset with a huge tensor would otherwise read past it. */
	llmcpu_gguf_layout layout = {0};
	if (llmcpu_gguf_tensor_layout(&g->tensors.p[index], &layout, NULL) != DD_OK)
	{
		return none;
	}
	if (layout.bytes > (uint64_t)g->file.len - off)
	{
		return none;
	}
	return dd_view_u8_make(g->file.p + off, (size_t)layout.bytes);
}

dd_string llmcpu_gguf_ggml_type_name(uint32_t type, dd_slice_u8 scratch)
{
	switch (type)
	{
	case LLMCPU_GGML_F32: return (dd_string)DD_STR("F32");
	case LLMCPU_GGML_F16: return (dd_string)DD_STR("F16");
	case LLMCPU_GGML_Q4_0: return (dd_string)DD_STR("Q4_0");
	case LLMCPU_GGML_Q4_1: return (dd_string)DD_STR("Q4_1");
	case LLMCPU_GGML_Q5_0: return (dd_string)DD_STR("Q5_0");
	case LLMCPU_GGML_Q5_1: return (dd_string)DD_STR("Q5_1");
	case LLMCPU_GGML_Q8_0: return (dd_string)DD_STR("Q8_0");
	case LLMCPU_GGML_Q8_1: return (dd_string)DD_STR("Q8_1");
	case LLMCPU_GGML_Q2_K: return (dd_string)DD_STR("Q2_K");
	case LLMCPU_GGML_Q3_K: return (dd_string)DD_STR("Q3_K");
	case LLMCPU_GGML_Q4_K: return (dd_string)DD_STR("Q4_K");
	case LLMCPU_GGML_Q5_K: return (dd_string)DD_STR("Q5_K");
	case LLMCPU_GGML_Q6_K: return (dd_string)DD_STR("Q6_K");
	case LLMCPU_GGML_Q8_K: return (dd_string)DD_STR("Q8_K");
	case LLMCPU_GGML_IQ2_XXS: return (dd_string)DD_STR("IQ2_XXS");
	case LLMCPU_GGML_IQ2_XS: return (dd_string)DD_STR("IQ2_XS");
	case LLMCPU_GGML_IQ3_XXS: return (dd_string)DD_STR("IQ3_XXS");
	case LLMCPU_GGML_IQ1_S: return (dd_string)DD_STR("IQ1_S");
	case LLMCPU_GGML_IQ4_NL: return (dd_string)DD_STR("IQ4_NL");
	case LLMCPU_GGML_IQ3_S: return (dd_string)DD_STR("IQ3_S");
	case LLMCPU_GGML_IQ2_S: return (dd_string)DD_STR("IQ2_S");
	case LLMCPU_GGML_IQ4_XS: return (dd_string)DD_STR("IQ4_XS");
	case LLMCPU_GGML_I8: return (dd_string)DD_STR("I8");
	case LLMCPU_GGML_I16: return (dd_string)DD_STR("I16");
	case LLMCPU_GGML_I32: return (dd_string)DD_STR("I32");
	case LLMCPU_GGML_I64: return (dd_string)DD_STR("I64");
	case LLMCPU_GGML_F64: return (dd_string)DD_STR("F64");
	case LLMCPU_GGML_IQ1_M: return (dd_string)DD_STR("IQ1_M");
	case LLMCPU_GGML_BF16: return (dd_string)DD_STR("BF16");
	case LLMCPU_GGML_Q4_0_4_4: return (dd_string)DD_STR("Q4_0_4_4");
	case LLMCPU_GGML_Q4_0_4_8: return (dd_string)DD_STR("Q4_0_4_8");
	case LLMCPU_GGML_Q4_0_8_8: return (dd_string)DD_STR("Q4_0_8_8");
	case LLMCPU_GGML_TQ1_0: return (dd_string)DD_STR("TQ1_0");
	case LLMCPU_GGML_TQ2_0: return (dd_string)DD_STR("TQ2_0");
	default: break;
	}
	LLMCPU_CHECK(scratch.len >= 16);
	const int n = snprintf((char*)scratch.p, scratch.len, "?(%" PRIu32 ")", type);
	LLMCPU_CHECK(n > 0 && (size_t)n < scratch.len);
	return dd_string_make(scratch.p, (size_t)n);
}
