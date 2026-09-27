/* model.c - the model's block and its loader, the KV plan and the state rules of a session's cache, and the
 * dtype dispatch of the gemv and of the embedding rows. See model.h.
 *
 * The loader is one body of code run twice. A measuring run takes the decisions and lays the block out in the caller's
 * scratch arena, so its need is the block's size; a filling run carves the same parts from the caller's block, decodes
 * the weights into their part of it and prepares every kernel in the one executable region. Both refuse the same files
 * with the same reasons, so a size always holds the block a fill carves.
 */

#include "model.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

enum
{
	/* Every part of a block starts on this boundary: a block of llmcpu_model_size() bytes holds the model from there. */
	LLMCPU_BLOCK_ALIGN = 16,
	/* The decode runs in chunks of this many elements: a multiple of every block size in play (32 and 256), so no
	 * source block straddles a chunk, and small enough that each task's F32 staging stays in L2. */
	LLMCPU_DECODE_CHUNK = 256 * 64
};

/* ---- helpers --------------------------------------------------------------------------------------------------- */

static size_t align_up(size_t x, size_t align)
{
	return (x + align - 1) & ~(align - 1);
}

static bool add_size(size_t a, size_t b, size_t* out)
{
	return dd_add_size(a, b, out);
}

/* A text for a message: at most 200 bytes of a string, which may be empty. */
static int clip_len(dd_string s)
{
	return s.len > 200 ? 200 : (int)s.len;
}

static const char* text_ptr(dd_string s)
{
	return s.p != NULL ? (const char*)s.p : "";
}

/* An integer metadata value of any integer type, when it fits an int32. */
static bool value_int(const llmcpu_gguf_value* v, int32_t* out)
{
	switch (v->type)
	{
	case LLMCPU_GGUF_TYPE_UINT8:
	case LLMCPU_GGUF_TYPE_UINT16:
	case LLMCPU_GGUF_TYPE_UINT32:
	case LLMCPU_GGUF_TYPE_UINT64:
		if (v->u64 > (uint64_t)INT32_MAX)
		{
			return false;
		}
		*out = (int32_t)v->u64;
		return true;
	case LLMCPU_GGUF_TYPE_INT8:
	case LLMCPU_GGUF_TYPE_INT16:
	case LLMCPU_GGUF_TYPE_INT32:
	case LLMCPU_GGUF_TYPE_INT64:
		if (v->i64 < INT32_MIN || v->i64 > INT32_MAX)
		{
			return false;
		}
		*out = (int32_t)v->i64;
		return true;
	default: return false;
	}
}

/* An integer hyperparameter: a scalar, or the first element of an array. */
static bool kv_int(const llmcpu_gguf_value* v, int32_t* out)
{
	if (v == NULL)
	{
		return false;
	}
	if (v->type == LLMCPU_GGUF_TYPE_ARRAY)
	{
		if (v->arr.len == 0)
		{
			return false;
		}
		const llmcpu_gguf_value e = llmcpu_gguf_array_at(v->arr, 0);
		return value_int(&e, out);
	}
	return value_int(v, out);
}

/* A per-layer integer: element li of an array, or the scalar. */
static bool kv_int_at(const llmcpu_gguf_value* v, size_t li, int32_t* out)
{
	if (v == NULL)
	{
		return false;
	}
	if (v->type == LLMCPU_GGUF_TYPE_ARRAY)
	{
		if (li >= v->arr.len)
		{
			return false;
		}
		const llmcpu_gguf_value e = llmcpu_gguf_array_at(v->arr, li);
		return value_int(&e, out);
	}
	return value_int(v, out);
}

static bool kv_float(const llmcpu_gguf_value* v, float* out)
{
	if (v == NULL || (v->type != LLMCPU_GGUF_TYPE_FLOAT32 && v->type != LLMCPU_GGUF_TYPE_FLOAT64))
	{
		return false;
	}
	*out = (float)v->f64;
	return true;
}

static bool kv_str(const llmcpu_gguf_value* v, dd_string* out)
{
	if (v == NULL || v->type != LLMCPU_GGUF_TYPE_STRING)
	{
		return false;
	}
	*out = v->str;
	return true;
}

static bool kv_bool(const llmcpu_gguf_value* v, bool* out)
{
	if (v == NULL || v->type != LLMCPU_GGUF_TYPE_BOOL)
	{
		return false;
	}
	*out = v->u64 != 0;
	return true;
}

/* A per-layer flag: element li of an array of bools (or integers). */
static bool kv_flag_at(const llmcpu_gguf_value* v, size_t li, bool* out)
{
	if (v == NULL || v->type != LLMCPU_GGUF_TYPE_ARRAY || li >= v->arr.len)
	{
		return false;
	}
	const llmcpu_gguf_value e = llmcpu_gguf_array_at(v->arr, li);
	int32_t i = 0;
	if (e.type == LLMCPU_GGUF_TYPE_BOOL)
	{
		i = e.u64 != 0;
	}
	else if (!value_int(&e, &i))
	{
		return false;
	}
	*out = i != 0;
	return true;
}

/* The metadata key "<arch>.<suffix>", found. The architecture is one of the names detect_arch accepts, so the key is
 * short. */
static const llmcpu_gguf_value* find_arch(const llmcpu_gguf* g, dd_string arch, const char* suffix)
{
	char key[128];
	const size_t n_suffix = strlen(suffix);
	LLMCPU_CHECK(arch.len + 1 + n_suffix < sizeof key);
	memcpy(key, arch.p, arch.len);
	key[arch.len] = '.';
	memcpy(key + arch.len + 1, suffix, n_suffix);
	return llmcpu_gguf_find_kv(g, dd_string_make((const uint8_t*)key, arch.len + 1 + n_suffix));
}

/* The layer a tensor name "blk.N...." names, read as atoi reads the digits after "blk.". Saturates. */
static int64_t blk_layer(dd_string name)
{
	size_t i = 4;
	int64_t v = 0;
	bool neg = false;
	while (i < name.len && (name.p[i] == ' ' || (name.p[i] >= '\t' && name.p[i] <= '\r')))
	{
		++i;
	}
	if (i < name.len && (name.p[i] == '+' || name.p[i] == '-'))
	{
		neg = name.p[i] == '-';
		++i;
	}
	for (; i < name.len && name.p[i] >= '0' && name.p[i] <= '9'; ++i)
	{
		if (v < INT32_MAX)
		{
			v = v * 10 + (name.p[i] - '0');
		}
	}
	return neg ? -v : v;
}

/* ---- the measuring and filling run ----------------------------------------------------------------------------- */

typedef enum llmcpu_load_role
{
	LLMCPU_LOAD_MATRIX, /* read by the gemvs and the embedding rows: BF16, Q8_0 or Q4_S */
	LLMCPU_LOAD_VECTOR, /* a small F32 tensor: norms, biases, RoPE factors, the MoE router */
	LLMCPU_LOAD_EXPERTS /* [cols, rows, n_expert]: one split-layout matrix per expert, back to back */
} llmcpu_load_role;

/* One tensor the model uses, in load order: where its bytes come from and what decoding it takes. */
typedef struct llmcpu_load_item
{
	llmcpu_tensor* t;
	dd_string name;
	uint64_t src_bytes; /* the tensor's bytes in the file: what the progress callback is told it has done */
	bool decode;        /* false: the tensor is used in place, from the file */
	dd_view_u8 src;     /* the tensor's bytes in the file, when it is decoded */
	uint32_t ggml_type;
	uint32_t block_elems; /* elements per storage block in the file */
	size_t block_bytes;   /* bytes per storage block in the file */
	uint64_t n;           /* elements of one matrix */
	uint64_t n_mats;      /* matrices: an expert stack's, or 1 */
	size_t per_mat;       /* bytes of one matrix in the weights allocation */
	size_t src_per_mat;   /* bytes of one matrix in the file */
	size_t offset;        /* where the tensor starts in the weights allocation */
	uint8_t* dst;         /* filling: that place, which the decode writes and the tensor then reads */
	llmcpu_weight_format fmt;
	bool to_f32; /* the vector role: decoded to F32 */
} llmcpu_load_item;

/* A Gated DeltaNet layer's convolution taps, transposed into the weights allocation at this offset. */
typedef struct llmcpu_load_tap
{
	llmcpu_model_layer* layer;
	size_t offset;
} llmcpu_load_tap;

/* The caller's progress, told the file's bytes done as each tensor decodes, every 1/200 of the file and at the end. */
typedef struct llmcpu_load_progress
{
	const dd_progress* report; /* null: none */
	uint64_t total;
	uint64_t done;
	uint64_t reported; /* done at the last report */
	bool has_reported;
	bool cancelled;
} llmcpu_load_progress;

typedef struct llmcpu_load
{
	bool fill;         /* the filling run; false: the measuring run */
	dd_arena* arena;   /* the model's parts: the caller's block when filling, the scratch when measuring */
	dd_arena* scratch; /* the lists, the plan and the staging: freed when the run returns */
	size_t need;       /* measuring: the parts' bytes from a 16-byte boundary */
	dd_error* error;
	dd_status status;
	uint64_t t0; /* filling: the clock at the start, for the log */
	dd_view_u8 file;
	llmcpu_weight_format fmt;
	llmcpu_host host;     /* the config's */
	dd_dispatch dispatch; /* the config's */
	llmcpu_model* m;
	bool qwen;
	bool qwen_moe; /* qwen35moe: every layer has a shared expert and routed ones */
	size_t n_file; /* the file's tensors: every load consumes a distinct one */
	llmcpu_load_item* items;
	size_t n_items;
	llmcpu_tensor** matrices;
	size_t n_matrices;
	llmcpu_load_tap* taps;
	size_t n_taps;
	uint8_t* used; /* per file tensor: 1 once a load consumed it */
	size_t weights_need;
	llmcpu_load_progress progress;
} llmcpu_load;

static bool load_fail(llmcpu_load* L, dd_status status, const char* text)
{
	L->status = status;
	dd_fail(L->error, status, dd_string_cstr(text));
	return false;
}

static bool load_oom(llmcpu_load* L)
{
	return load_fail(L, DD_NO_MEMORY,
	                 "out of memory building the model: the scratch arena refused, or a size overflowed");
}

/* The filling run's parts did not fit: a block shorter than llmcpu_model_size() said. */
static bool load_short(llmcpu_load* L)
{
	return load_fail(L, DD_TOO_SMALL, "the model's block is smaller than llmcpu_model_size() said it must be");
}

/* Takes `bytes` for a part of the model from the parts' arena, aligned: the measuring run adds them to the layout and
 * hands out scratch memory, the filling run carves them from the block. */
static void* mb_take(llmcpu_load* L, size_t bytes, size_t align)
{
	if (!L->fill)
	{
		size_t need = 0;
		if (!add_size(align_up(L->need, align), bytes, &need))
		{
			load_oom(L);
			return NULL;
		}
		L->need = need;
	}
	void* p = dd_arena_alloc(L->arena, bytes, align);
	if (p == NULL)
	{
		(void)(L->fill ? load_short(L) : load_oom(L));
	}
	return p;
}

/* The arena a sub-part of the model is carved from: a part of the block of its own (the filling run), or the scratch
 * (the measuring run, which adds the part's measured bytes to the layout). */
static dd_arena* part_arena(llmcpu_load* L, size_t bytes, dd_arena* sub)
{
	if (!L->fill)
	{
		size_t need = 0;
		if (!add_size(align_up(L->need, LLMCPU_BLOCK_ALIGN), bytes, &need))
		{
			load_oom(L);
			return NULL;
		}
		L->need = need;
		return L->scratch;
	}
	uint8_t* p = (uint8_t*)dd_arena_alloc_uninit(L->arena, bytes, LLMCPU_BLOCK_ALIGN);
	if (p == NULL)
	{
		load_short(L);
		return NULL;
	}
	dd_arena_init(sub, dd_slice_u8_make(p, bytes));
	return sub;
}

/* ---- decoding -------------------------------------------------------------------------------------------------- */

/* Elements per storage block of a ggml type the file may hold a weight in, or 0 for one llmcpu cannot decode. */
static uint32_t decode_block_elems(uint32_t ggml_type)
{
	if (ggml_type == LLMCPU_GGML_F32 || ggml_type == LLMCPU_GGML_F16 || ggml_type == LLMCPU_GGML_BF16)
	{
		return 1;
	}
	return llmcpu_quant_block_elems(ggml_type);
}

/* Bytes of `n` weights in a layout, the secondary arrays included. */
static size_t fmt_bytes(llmcpu_weight_format fmt, uint64_t n)
{
	switch (fmt)
	{
	case LLMCPU_WEIGHTS_Q8_0: return (size_t)n + (size_t)(n / 32) * 2;
	case LLMCPU_WEIGHTS_Q4: return (size_t)(n / 2) + (size_t)(n / 32) * 4;
	case LLMCPU_WEIGHTS_BF16: return (size_t)n * sizeof(llmcpu_bf16_t);
	}
	return (size_t)n * sizeof(llmcpu_bf16_t);
}

static llmcpu_type fmt_type(llmcpu_weight_format fmt)
{
	switch (fmt)
	{
	case LLMCPU_WEIGHTS_Q8_0: return LLMCPU_TYPE_Q8_0;
	case LLMCPU_WEIGHTS_Q4: return LLMCPU_TYPE_Q4_S;
	case LLMCPU_WEIGHTS_BF16: return LLMCPU_TYPE_BF16;
	}
	return LLMCPU_TYPE_BF16;
}

static const char* fmt_name(llmcpu_weight_format fmt)
{
	switch (fmt)
	{
	case LLMCPU_WEIGHTS_Q8_0: return "Q8_0";
	case LLMCPU_WEIGHTS_Q4: return "Q4";
	case LLMCPU_WEIGHTS_BF16: return "BF16";
	}
	return "BF16";
}

/* Encodes `take` F32 weights, starting at element `off`, into `buf`: the layout of a whole matrix of n weights. */
static void encode_chunk(llmcpu_weight_format fmt, uint8_t* buf, uint64_t n, const float* src, size_t off, size_t take)
{
	switch (fmt)
	{
	case LLMCPU_WEIGHTS_Q8_0:
		llmcpu_quantize_f32_to_q8_0((dd_view_f32){src, take}, (llmcpu_slice_i8){(int8_t*)buf + off, take},
		                            (llmcpu_slice_bf16){(llmcpu_bf16_t*)(buf + n) + off / 32, take / 32});
		break;
	case LLMCPU_WEIGHTS_Q4:
	{
		llmcpu_bf16_t* scales = (llmcpu_bf16_t*)(buf + n / 2);
		llmcpu_quantize_f32_to_q4_s((dd_view_f32){src, take}, (dd_slice_u8){buf + off / 2, take / 2},
		                            (llmcpu_slice_bf16){scales + off / 32, take / 32},
		                            (llmcpu_slice_bf16){scales + n / 32 + off / 32, take / 32});
		break;
	}
	case LLMCPU_WEIGHTS_BF16:
	{
		llmcpu_bf16_t* bf = (llmcpu_bf16_t*)buf;
		for (size_t i = 0; i < take; ++i)
		{
			bf[off + i] = llmcpu_f32_to_bf16(src[i]);
		}
		break;
	}
	}
}

typedef struct llmcpu_decode_job
{
	const llmcpu_load_item* it;
	const uint8_t* src; /* this matrix's bytes in the file */
	uint8_t* dst;       /* this matrix's bytes in the weights allocation */
	float* stage;       /* one staging buffer of LLMCPU_DECODE_CHUNK floats per task */
	bool* failed;       /* one flag per task */
	size_t n_tasks;
	size_t n_chunks;
} llmcpu_decode_job;

/* Task i decodes chunks i, i + n_tasks, ...: each chunk is independent, so the bits do not depend on the split. */
static void decode_task(void* arg, size_t i, uint32_t worker)
{
	llmcpu_decode_job* job = (llmcpu_decode_job*)arg;
	(void)worker;
	const llmcpu_load_item* it = job->it;
	float* tmp = job->stage + i * LLMCPU_DECODE_CHUNK;
	for (size_t c = i; c < job->n_chunks; c += job->n_tasks)
	{
		const size_t off = c * LLMCPU_DECODE_CHUNK;
		const size_t rest = (size_t)(it->n - off);
		const size_t take = rest < LLMCPU_DECODE_CHUNK ? rest : LLMCPU_DECODE_CHUNK;
		const size_t blocks_off = (off / it->block_elems) * it->block_bytes;
		const size_t blocks_len = (take / it->block_elems) * it->block_bytes;
		float* out = it->to_f32 ? (float*)job->dst + off : tmp;
		if (!llmcpu_dequantize_to_f32(it->ggml_type, (dd_view_u8){job->src + blocks_off, blocks_len},
		                              (dd_slice_f32){out, take}))
		{
			job->failed[i] = true;
			return;
		}
		if (!it->to_f32)
		{
			encode_chunk(it->fmt, job->dst, it->n, tmp, off, take);
		}
	}
}

static bool decode_item(llmcpu_load* L, const llmcpu_load_item* it, float* stage, bool* failed, size_t n_stage)
{
	uint8_t* base = it->dst;
	const size_t n_chunks = (size_t)((it->n + LLMCPU_DECODE_CHUNK - 1) / LLMCPU_DECODE_CHUNK);
	const size_t n_tasks = n_stage < n_chunks ? n_stage : n_chunks;
	for (uint64_t e = 0; e < it->n_mats; ++e)
	{
		llmcpu_decode_job job;
		job.it = it;
		job.src = it->src.p + (size_t)e * it->src_per_mat;
		job.dst = base + (size_t)e * it->per_mat;
		job.stage = stage;
		job.failed = failed;
		job.n_tasks = n_tasks;
		job.n_chunks = n_chunks;
		for (size_t i = 0; i < n_tasks; ++i)
		{
			failed[i] = false;
		}
		llmcpu_run(&L->dispatch, n_tasks, decode_task, &job);
		for (size_t i = 0; i < n_tasks; ++i)
		{
			if (!failed[i])
			{
				continue;
			}
			char text[320];
			snprintf(text, sizeof text, "cannot decode tensor '%.*s'", clip_len(it->name), text_ptr(it->name));
			return load_fail(L, DD_UNSUPPORTED, text);
		}
	}
	return true;
}

static bool progress_advance(llmcpu_load_progress* p, uint64_t bytes)
{
	p->done += bytes;
	if (p->report == NULL || p->cancelled)
	{
		return !p->cancelled;
	}
	if (p->has_reported && p->done < p->total && p->done - p->reported < p->total / 200)
	{
		return true;
	}
	p->reported = p->done;
	p->has_reported = true;
	if (!dd_progress_report(p->report, p->done, p->total))
	{
		p->cancelled = true;
	}
	return !p->cancelled;
}

/* ---- tensor descriptors ---------------------------------------------------------------------------------------- */

static void set_shape(llmcpu_tensor* t, const llmcpu_gguf_tensor* gt)
{
	/* The index holds n_dims to 1..4 and each dimension to INT32_MAX. */
	t->n_dims = (int32_t)gt->n_dims;
	for (uint32_t d = 0; d < LLMCPU_MAX_DIMS; ++d)
	{
		t->ne[d] = d < gt->n_dims ? (int32_t)gt->ne[d] : 1;
	}
	size_t elem = 1;
	switch (t->type)
	{
	case LLMCPU_TYPE_F32:
	case LLMCPU_TYPE_I32: elem = 4; break;
	case LLMCPU_TYPE_F16:
	case LLMCPU_TYPE_BF16: elem = 2; break;
	case LLMCPU_TYPE_Q8_0:
	case LLMCPU_TYPE_Q4_S: elem = 1; break; /* the int8 / nibble stream of the split layouts */
	}
	t->nb[0] = elem;
	for (size_t d = 1; d < LLMCPU_MAX_DIMS; ++d)
	{
		t->nb[d] = t->nb[d - 1] * (size_t)t->ne[d - 1];
	}
}

/* Loads tensor `name` for role r. An absent tensor leaves *out NULL and succeeds; the caller decides which are
 * needed. */
static bool load_tensor(llmcpu_load* L, dd_string name, llmcpu_load_role r, llmcpu_tensor** out)
{
	llmcpu_model* m = L->m;
	char text[384];
	*out = NULL;
	const size_t idx = llmcpu_gguf_find_tensor(&m->gguf, name);
	if (idx == SIZE_MAX)
	{
		return true;
	}
	const llmcpu_gguf_tensor* gt = &m->gguf.tensors.p[idx];
	llmcpu_gguf_layout lay = {0};
	dd_error why;
	memset(&why, 0, sizeof why);
	if (llmcpu_gguf_tensor_layout(gt, &lay, &why) != DD_OK)
	{
		return load_fail(L, DD_MALFORMED, why.text);
	}
	const uint64_t n = lay.elements;
	const uint64_t src_bytes = lay.bytes;
	const uint32_t be = decode_block_elems(gt->ggml_type);
	if (be == 0)
	{
		char type_buf[16];
		const dd_slice_u8 type_scratch = dd_slice_u8_make((uint8_t*)type_buf, sizeof type_buf);
		const dd_string type_name = llmcpu_gguf_ggml_type_name(gt->ggml_type, type_scratch);
		snprintf(text, sizeof text,
		         "tensor '%.*s' is %.*s, which llmcpu cannot decode (it reads F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, "
		         "Q8_0, Q4_K, Q5_K and Q6_K)",
		         clip_len(name), text_ptr(name), clip_len(type_name), text_ptr(type_name));
		return load_fail(L, DD_UNSUPPORTED, text);
	}
	LLMCPU_CHECK(be == lay.block_elems); /* the index's block sizes and decode's agree on every type decoded */
	if (n == 0)
	{
		snprintf(text, sizeof text, "tensor '%.*s' has no elements", clip_len(name), text_ptr(name));
		return load_fail(L, DD_MALFORMED, text);
	}
	const dd_view_u8 src = llmcpu_gguf_tensor_data(&m->gguf, idx);
	if (src.p == NULL)
	{
		snprintf(text, sizeof text, "tensor '%.*s' lies outside the file (is the download incomplete?)", clip_len(name),
		         text_ptr(name));
		return load_fail(L, DD_MALFORMED, text);
	}

	/* An expert stack is decoded as n_mats independent matrices, each a complete split layout, so one expert is a plain
	 * matrix at an offset (llmcpu_tensor_expert_matrix) that every gemv path takes unchanged. */
	const bool stacked = r == LLMCPU_LOAD_EXPERTS;
	if (stacked && (gt->n_dims != 3 || gt->ne[2] == 0))
	{
		snprintf(text, sizeof text, "tensor '%.*s' is not a stack of expert matrices", clip_len(name), text_ptr(name));
		return load_fail(L, DD_MALFORMED, text);
	}
	const uint64_t n_mats = stacked ? gt->ne[2] : 1;
	const uint64_t n_per = n / n_mats;

	/* The split layouts need whole 32-element blocks per row. */
	llmcpu_weight_format fmt = L->fmt;
	if (r != LLMCPU_LOAD_VECTOR && (gt->ne[0] % 32) != 0)
	{
		fmt = LLMCPU_WEIGHTS_BF16;
	}

	llmcpu_tensor* t = (llmcpu_tensor*)mb_take(L, sizeof *t, _Alignof(llmcpu_tensor));
	if (t == NULL)
	{
		return false;
	}
	t->type = r == LLMCPU_LOAD_VECTOR ? LLMCPU_TYPE_F32 : fmt_type(fmt);
	set_shape(t, gt);

	LLMCPU_CHECK(L->n_items < L->n_file); /* each file tensor is loaded once: a broken invariant */
	llmcpu_load_item* it = &L->items[L->n_items++];
	memset(it, 0, sizeof *it);
	it->t = t;
	it->name = gt->name; /* the index's copy: the name argument may be a caller's buffer */
	it->src_bytes = src_bytes;
	it->fmt = fmt;

	/* A tensor is used where it lies only when its bytes are aligned for their type; one a file places oddly is
	 * copied. */
	const size_t src_align = gt->ggml_type == LLMCPU_GGML_F32 ? _Alignof(float) : _Alignof(llmcpu_bf16_t);
	const bool in_place = (uintptr_t)src.p % src_align == 0 &&
	                      (r == LLMCPU_LOAD_VECTOR ? gt->ggml_type == LLMCPU_GGML_F32
	                                               : (fmt == LLMCPU_WEIGHTS_BF16 && gt->ggml_type == LLMCPU_GGML_BF16));
	if (in_place)
	{
		t->data = src.p;
	}
	else
	{
		const size_t per_mat = r == LLMCPU_LOAD_VECTOR ? (size_t)n_per * sizeof(float) : fmt_bytes(fmt, n_per);
		size_t total = 0;
		size_t end = 0;
		if (!dd_mul_size((size_t)n_mats, per_mat, &total) || !add_size(align_up(L->weights_need, 16), total, &end))
		{
			load_oom(L);
			return false;
		}
		it->decode = true;
		it->src = src;
		it->ggml_type = gt->ggml_type;
		it->block_elems = be;
		it->block_bytes = lay.block_bytes;
		it->n = n_per;
		it->n_mats = n_mats;
		it->per_mat = per_mat;
		it->src_per_mat = (size_t)(n_per / be) * lay.block_bytes;
		it->offset = align_up(L->weights_need, 16);
		it->to_f32 = r == LLMCPU_LOAD_VECTOR;
		L->weights_need = it->offset + total;
	}

	if (r != LLMCPU_LOAD_VECTOR)
	{
		LLMCPU_CHECK(L->n_matrices < L->n_file);
		L->matrices[L->n_matrices++] = t;
	}
	L->used[idx] = 1;
	*out = t;
	return true;
}

/* ---- shape checks: the kernels trust these shapes, so a file that breaks them is refused at load --------------- */

static bool check_vector(llmcpu_load* L, const llmcpu_tensor* t, const char* what, int32_t li, int32_t len)
{
	if (t == NULL)
	{
		return true;
	}
	if (t->n_dims != 1 || t->ne[0] != len)
	{
		char text[256];
		if (li >= 0)
		{
			snprintf(text, sizeof text, "blk.%" PRId32 ".%s has %" PRId32 " values, expected %" PRId32, li, what,
			         t->ne[0], len);
		}
		else
		{
			snprintf(text, sizeof text, "%s has %" PRId32 " values, expected %" PRId32, what, t->ne[0], len);
		}
		return load_fail(L, DD_MALFORMED, text);
	}
	return true;
}

static bool check_matrix(llmcpu_load* L, const llmcpu_tensor* t, const char* what, int32_t li, int32_t cols,
                         int32_t rows)
{
	if (t == NULL)
	{
		return true;
	}
	if (t->n_dims != 2 || t->ne[0] != cols || (rows >= 0 && t->ne[1] != rows))
	{
		char text[256];
		if (li >= 0)
		{
			snprintf(text, sizeof text,
			         "blk.%" PRId32 ".%s is [%" PRId32 ", %" PRId32 "], expected [%" PRId32 ", %" PRId32 "]", li, what,
			         t->ne[0], t->ne[1], cols, rows);
		}
		else
		{
			snprintf(text, sizeof text, "%s is [%" PRId32 ", %" PRId32 "], expected [%" PRId32 ", %" PRId32 "]", what,
			         t->ne[0], t->ne[1], cols, rows);
		}
		return load_fail(L, DD_MALFORMED, text);
	}
	return true;
}

static bool require(llmcpu_load* L, const llmcpu_tensor* t, int32_t li, const char* what)
{
	if (t != NULL)
	{
		return true;
	}
	char text[256];
	snprintf(text, sizeof text, "the model has no blk.%" PRId32 ".%s.weight", li, what);
	return load_fail(L, DD_UNSUPPORTED, text);
}

static bool check_experts(llmcpu_load* L, const llmcpu_tensor* t, const char* what, int32_t li, int32_t cols,
                          int32_t rows, int32_t n_expert)
{
	if (t == NULL)
	{
		return true;
	}
	if (t->n_dims != 3 || t->ne[0] != cols || t->ne[1] != rows || t->ne[2] != n_expert)
	{
		char text[256];
		snprintf(text, sizeof text,
		         "blk.%" PRId32 ".%s is [%" PRId32 ", %" PRId32 ", %" PRId32 "], expected [%" PRId32 ", %" PRId32
		         ", %" PRId32 "]",
		         li, what, t->ne[0], t->ne[1], t->ne[2], cols, rows, n_expert);
		return load_fail(L, DD_MALFORMED, text);
	}
	return true;
}

/* ---- hyperparameters and the architecture ---------------------------------------------------------------------- */

static llmcpu_model_hparams hparams_defaults(void)
{
	llmcpu_model_hparams h;
	memset(&h, 0, sizeof h);
	h.arch_id = LLMCPU_ARCH_GEMMA3;
	h.rope_freq_scale = 1.0f;
	h.rope_mode = LLMCPU_ROPE_NEOX;
	h.attention_scale = 1.0f;
	h.embd_scale = 1.0f;
	h.causal = true;
	h.pooling = LLMCPU_POOL_NONE;
	return h;
}

/* Which family the file holds, and the refusals of the architectures llmcpu does not run. */
static bool detect_arch(llmcpu_load* L)
{
	llmcpu_model* m = L->m;
	llmcpu_model_hparams* h = &m->hparams;
	const llmcpu_gguf* g = &m->gguf;
	dd_string arch = {NULL, 0};
	if (!kv_str(llmcpu_gguf_find_kv(g, (dd_string)DD_STR("general.architecture")), &arch))
	{
		return load_fail(L, DD_UNSUPPORTED, "the file does not say what model it holds (no general.architecture)");
	}
	m->arch = arch;
	char text[384];

	if (dd_string_eq(arch, (dd_string)DD_STR("gemma3")))
	{
		h->arch_id = LLMCPU_ARCH_GEMMA3;
	}
	else if (dd_string_eq(arch, (dd_string)DD_STR("gemma4")))
	{
		h->arch_id = LLMCPU_ARCH_GEMMA4;
	}
	else if (dd_string_eq(arch, (dd_string)DD_STR("llama")))
	{
		h->arch_id = LLMCPU_ARCH_LLAMA;
	}
	else if (dd_string_eq(arch, (dd_string)DD_STR("qwen2")))
	{
		h->arch_id = LLMCPU_ARCH_QWEN2;
	}
	else if (dd_string_eq(arch, (dd_string)DD_STR("qwen3")))
	{
		h->arch_id = LLMCPU_ARCH_QWEN3;
	}
	else if (dd_string_eq(arch, (dd_string)DD_STR("qwen35")) || dd_string_eq(arch, (dd_string)DD_STR("qwen35moe")))
	{
		h->arch_id = LLMCPU_ARCH_QWEN35;
		L->qwen_moe = dd_string_eq(arch, (dd_string)DD_STR("qwen35moe"));
	}
	else if (dd_string_eq(arch, (dd_string)DD_STR("gemma-embedding")) ||
	         dd_string_eq(arch, (dd_string)DD_STR("gemma-embedding2")))
	{
		/* EmbeddingGemma: Gemma 3 (or, for version 2, Gemma 4) layers that attend both ways, pooled into one vector. */
		h->arch_id = dd_string_eq(arch, (dd_string)DD_STR("gemma-embedding")) ? LLMCPU_ARCH_GEMMA3 : LLMCPU_ARCH_GEMMA4;
		h->causal = false;
		h->pooling = LLMCPU_POOL_MEAN;
	}
	else if (dd_string_eq(arch, (dd_string)DD_STR("gemma4-assistant")))
	{
		/* Gemma 4's MTP drafter: query-only Gemma 4 layers over the target model's K/V cache. Its input is twice the
		 * target's width, which must fit an int32_t. */
		h->arch_id = LLMCPU_ARCH_GEMMA4;
		if (!kv_int(llmcpu_gguf_find_kv(g, (dd_string)DD_STR("gemma4-assistant.embedding_length_out")),
		            &h->n_embd_target) ||
		    h->n_embd_target <= 0 || h->n_embd_target > INT32_MAX / 2)
		{
			return load_fail(L, DD_MALFORMED, "the drafter does not say how wide its target model is");
		}
	}
	else if (dd_string_eq(arch, (dd_string)DD_STR("clip")))
	{
		return load_fail(L, DD_UNSUPPORTED, "the file is a vision projector (mmproj), not a language model");
	}
	else if (dd_string_eq(arch, (dd_string)DD_STR("qwen4exp")))
	{
		return load_fail(
			L, DD_UNSUPPORTED,
			"the file is a Qwen4 model (qwen4exp: Qwen4-35B-A3B or Qwen3.8-Flash-Next), whose sparse attention, "
			"hyper-connections and n-gram embeddings llmcpu does not implement; llmcpu runs qwen2, qwen3, qwen35 "
			"(which includes Qwen3.8-27B) and qwen35moe (Qwen3.6-35B-A3B)");
	}
	else if (dd_string_eq(arch, (dd_string)DD_STR("qwen2moe")) || dd_string_eq(arch, (dd_string)DD_STR("qwen3moe")) ||
	         dd_string_eq(arch, (dd_string)DD_STR("qwen3next")))
	{
		snprintf(
			text, sizeof text,
			"the file is a mixture-of-experts Qwen model (%.*s); the experts llmcpu runs are qwen35moe's and Gemma 4's",
			clip_len(arch), text_ptr(arch));
		return load_fail(L, DD_UNSUPPORTED, text);
	}
	else
	{
		snprintf(text, sizeof text,
		         "the file is a '%.*s' model; llmcpu runs gemma3, gemma4, llama, qwen2, qwen3, qwen35, qwen35moe, "
		         "gemma-embedding, gemma-embedding2 and gemma4-assistant drafters",
		         clip_len(arch), text_ptr(arch));
		return load_fail(L, DD_UNSUPPORTED, text);
	}
	L->qwen = h->arch_id == LLMCPU_ARCH_QWEN2 || h->arch_id == LLMCPU_ARCH_QWEN3 || h->arch_id == LLMCPU_ARCH_QWEN35;

	/* Weights rotated by a Hadamard transform need the rotation undone at run time, which llmcpu does not do. */
	if (llmcpu_gguf_find_kv(g, (dd_string)DD_STR("prism.hadamard.version")) != NULL)
	{
		return load_fail(L, DD_UNSUPPORTED, "the file holds Hadamard-rotated weights, which llmcpu cannot run");
	}
	/* Qwen3-Embedding is a qwen3 model that pools its output into a vector. */
	if (L->qwen && find_arch(g, arch, "pooling_type") != NULL)
	{
		return load_fail(L, DD_UNSUPPORTED, "the file is a Qwen text-embedding model, which llmcpu does not run");
	}

	/* Only these two architectures' experts (a dense MLP plus routed experts) are implemented. */
	int32_t n_expert = 0;
	if (h->arch_id != LLMCPU_ARCH_GEMMA4 && !L->qwen_moe &&
	    ((kv_int(find_arch(g, arch, "expert_count"), &n_expert) && n_expert > 0) ||
	     llmcpu_gguf_find_tensor(g, (dd_string)DD_STR("blk.0.ffn_gate_inp.weight")) != SIZE_MAX))
	{
		snprintf(text, sizeof text,
		         "the file is a mixture-of-experts %.*s model; the experts llmcpu runs are qwen35moe's and Gemma 4's",
		         clip_len(arch), text_ptr(arch));
		return load_fail(L, DD_UNSUPPORTED, text);
	}
	return true;
}

static bool read_hparams(llmcpu_load* L)
{
	llmcpu_model* m = L->m;
	const llmcpu_gguf* g = &m->gguf;
	llmcpu_model_hparams* h = &m->hparams;
	const dd_string arch = m->arch;
	char text[384];

	bool ok = kv_int(find_arch(g, arch, "context_length"), &h->n_ctx);
	ok = kv_int(find_arch(g, arch, "embedding_length"), &h->n_embd) && ok;
	ok = kv_int(find_arch(g, arch, "block_count"), &h->n_layer) && ok;
	ok = kv_int(find_arch(g, arch, "attention.head_count"), &h->n_head) && ok;
	if (!ok || h->n_embd <= 0 || h->n_layer <= 0 || h->n_head <= 0)
	{
		snprintf(text, sizeof text,
		         "the file lacks the basic %.*s dimensions (context length, embedding length, block count, head count)",
		         clip_len(arch), text_ptr(arch));
		return load_fail(L, DD_MALFORMED, text);
	}
	if (h->n_ctx <= 0)
	{
		h->n_ctx = 4096;
	}

	/* A Qwen3.5 file may carry its multi-token-prediction block after the trunk, counted in block_count. llmcpu does
	 * not run it. */
	int32_t n_nextn = 0;
	if (h->arch_id == LLMCPU_ARCH_QWEN35 && kv_int(find_arch(g, arch, "nextn_predict_layers"), &n_nextn) &&
	    n_nextn > 0 && n_nextn < h->n_layer)
	{
		h->n_layer -= n_nextn;
	}
	if (!kv_int(find_arch(g, arch, "attention.head_count_kv"), &h->n_head_kv) || h->n_head_kv <= 0)
	{
		h->n_head_kv = h->n_head;
	}

	/* llama doesn't publish key_length; derive from rope.dimension_count or n_embd/n_head. */
	if (!kv_int(find_arch(g, arch, "attention.key_length"), &h->head_dim) || h->head_dim <= 0)
	{
		int32_t rd = 0;
		if (kv_int(find_arch(g, arch, "rope.dimension_count"), &rd) && rd > 0)
		{
			h->head_dim = rd;
		}
		else
		{
			h->head_dim = h->n_embd / h->n_head;
		}
	}
	if (!kv_float(find_arch(g, arch, "rope.freq_base"), &h->rope_freq_base) || h->rope_freq_base <= 0)
	{
		h->rope_freq_base = 10000.0f;
	}
	if (!kv_float(find_arch(g, arch, "attention.layer_norm_rms_epsilon"), &h->rms_eps) || h->rms_eps <= 0)
	{
		h->rms_eps = 1e-6f;
	}

	kv_int(find_arch(g, arch, "attention.key_length_swa"), &h->head_dim_swa);
	if (h->head_dim_swa <= 0)
	{
		h->head_dim_swa = h->head_dim;
	}
	kv_int(find_arch(g, arch, "rope.dimension_count"), &h->rope_dim);
	if (h->rope_dim <= 0)
	{
		h->rope_dim = h->head_dim; /* gemma3 omits this */
	}
	kv_int(find_arch(g, arch, "rope.dimension_count_swa"), &h->rope_dim_swa);
	if (h->rope_dim_swa <= 0)
	{
		h->rope_dim_swa = h->rope_dim;
	}
	kv_float(find_arch(g, arch, "rope.freq_base_swa"), &h->rope_freq_base_swa);
	if (h->rope_freq_base_swa <= 0)
	{
		/* gemma3 uses a hardcoded local-rope theta of 10000 for sliding layers (HF: rope_local_base_freq); it is not
		 * stored in the GGUF. */
		h->rope_freq_base_swa = h->arch_id == LLMCPU_ARCH_GEMMA3 ? 10000.0f : h->rope_freq_base;
	}
	kv_int(find_arch(g, arch, "attention.sliding_window"), &h->sliding_window);
	kv_int(find_arch(g, arch, "attention.shared_kv_layers"), &h->shared_kv_layers);
	kv_int(find_arch(g, arch, "embedding_length_per_layer_input"), &h->ple_dim);
	kv_int(find_arch(g, arch, "expert_count"), &h->n_expert);
	kv_int(find_arch(g, arch, "expert_used_count"), &h->n_expert_used);
	if (h->n_expert < 0)
	{
		h->n_expert = 0;
	}
	/* llama.cpp's convention: a missing scale, 0 and 1 all leave the routing weights alone. */
	float weights_scale = 0.0f;
	kv_float(find_arch(g, arch, "expert_weights_scale"), &weights_scale);
	if (weights_scale != 0.0f && weights_scale != 1.0f)
	{
		snprintf(text, sizeof text, "the model scales its experts' weights by %g, which llmcpu does not do",
		         (double)weights_scale);
		return load_fail(L, DD_UNSUPPORTED, text);
	}
	kv_float(find_arch(g, arch, "final_logit_softcapping"), &h->final_logit_softcap);
	kv_int(llmcpu_gguf_find_kv(g, (dd_string)DD_STR("general.file_type")), &h->file_type);

	if (!h->causal)
	{
		bool causal = false;
		if (kv_bool(find_arch(g, arch, "attention.causal"), &causal) && causal)
		{
			snprintf(text, sizeof text, "this %.*s file asks for causal attention", clip_len(arch), text_ptr(arch));
			return load_fail(L, DD_UNSUPPORTED, text);
		}
		/* llama.cpp's pooling enum: 0 none, 1 mean, 2 cls, 3 last, 4 rank. */
		int32_t pooling = (int32_t)LLMCPU_POOL_MEAN;
		kv_int(find_arch(g, arch, "pooling_type"), &pooling);
		if (pooling < 1 || pooling > 3)
		{
			snprintf(text, sizeof text,
			         "the model pools its output with method %" PRId32
			         "; llmcpu does mean, first-token and last-token pooling",
			         pooling);
			return load_fail(L, DD_UNSUPPORTED, text);
		}
		h->pooling = (llmcpu_model_pooling)pooling;
	}

	if (h->shared_kv_layers < 0 || h->shared_kv_layers > h->n_layer - 2)
	{
		h->shared_kv_layers = 0;
	}
	h->n_layer_kv = h->n_layer - h->shared_kv_layers;
	if (h->n_embd_target > 0)
	{
		h->n_layer_kv = 0; /* a drafter reads its target's cache */
	}
	/* A bidirectional model's layers share one K/V buffer, each rewriting it before it attends, so no layer can read
	 * another's. */
	if (!h->causal && h->shared_kv_layers > 0)
	{
		snprintf(text, sizeof text,
		         "this %.*s model shares K/V between layers, which llmcpu does not support for bidirectional models",
		         clip_len(arch), text_ptr(arch));
		return load_fail(L, DD_UNSUPPORTED, text);
	}

	if (!kv_float(find_arch(g, arch, "attention.scale"), &h->attention_scale) || h->attention_scale <= 0)
	{
		/* Gemma 4 folds the scale into its q_norm (1.0). Gemma 3 27B scales by 1/sqrt(n_embd / n_head) rather than
		 * 1/sqrt(head_dim), per gemma_pytorch's config; everything else uses 1/sqrt(head_dim). */
		if (h->arch_id == LLMCPU_ARCH_GEMMA4)
		{
			h->attention_scale = 1.0f;
		}
		else if (h->arch_id == LLMCPU_ARCH_GEMMA3 && h->n_layer == 62)
		{
			h->attention_scale = 1.0f / sqrtf((float)(h->n_embd / h->n_head));
		}
		else
		{
			h->attention_scale = 1.0f / sqrtf((float)h->head_dim);
		}
	}

	/* RoPE linear scaling: theta_i is scaled by `1 / factor` (i.e. effective_pos = pos / factor). Both gemma3-4B and
	 * recent llama finetunes use this. */
	{
		dd_string scaling_type = {NULL, 0};
		kv_str(find_arch(g, arch, "rope.scaling.type"), &scaling_type);
		float factor = 0.0f;
		kv_float(find_arch(g, arch, "rope.scaling.factor"), &factor);
		if (dd_string_eq(scaling_type, (dd_string)DD_STR("linear")) && factor > 0)
		{
			h->rope_freq_scale = 1.0f / factor;
		}
	}

	/* Llama's GGUF converter permutes Q/K for adjacent-pair RoPE; Gemma and Qwen keep the half-split (NeoX) layout.
	 * Qwen3.5's interleaved multimodal RoPE is NeoX RoPE over its first rope_dim lanes when, as for text, every
	 * position component is the token's position. */
	h->rope_mode = h->arch_id == LLMCPU_ARCH_LLAMA ? LLMCPU_ROPE_NORM : LLMCPU_ROPE_NEOX;
	const bool gemma = h->arch_id == LLMCPU_ARCH_GEMMA3 || h->arch_id == LLMCPU_ARCH_GEMMA4;
	h->embd_scale = gemma ? sqrtf((float)h->n_embd) : 1.0f;

	if (h->arch_id == LLMCPU_ARCH_QWEN35)
	{
		int32_t d_inner = 0;
		ok = kv_int(find_arch(g, arch, "ssm.conv_kernel"), &h->ssm_d_conv);
		ok = kv_int(find_arch(g, arch, "ssm.state_size"), &h->ssm_d_k) && ok;
		ok = kv_int(find_arch(g, arch, "ssm.group_count"), &h->ssm_n_k) && ok;
		ok = kv_int(find_arch(g, arch, "ssm.time_step_rank"), &h->ssm_n_v) && ok;
		ok = kv_int(find_arch(g, arch, "ssm.inner_size"), &d_inner) && ok;
		/* conv_dim and v_dim in resolve_delta_net are int32_t: this check keeps their products in range. */
		if (!ok || h->ssm_d_conv < 1 || h->ssm_d_conv > 16 || h->ssm_d_k <= 0 || h->ssm_d_k > 1024 || h->ssm_n_k <= 0 ||
		    h->ssm_n_v <= 0 || h->ssm_n_v % h->ssm_n_k != 0 || d_inner <= 0 || d_inner % h->ssm_n_v != 0 ||
		    2 * (int64_t)h->ssm_n_k * h->ssm_d_k + d_inner > INT32_MAX)
		{
			snprintf(text, sizeof text, "the file lacks or garbles the Gated DeltaNet dimensions (%.*s.ssm.*)",
			         clip_len(arch), text_ptr(arch));
			return load_fail(L, DD_MALFORMED, text);
		}
		h->ssm_d_v = d_inner / h->ssm_n_v;
	}
	return true;
}

/* ---- the layers ------------------------------------------------------------------------------------------------ */

/* A Gated DeltaNet layer's tensors, checked against the dimensions in hparams. Its convolution taps are transposed into
 * the weights allocation by the decode, once the convolution's weights are F32. */
static bool resolve_delta_net(llmcpu_load* L, llmcpu_model_layer* ly, int32_t li)
{
	const llmcpu_model_hparams* h = &L->m->hparams;
	const char* const names[] = {"attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta", "ssm_conv1d",
	                             "ssm_dt",   "ssm_a",     "ssm_norm",  "ssm_out"};
	const llmcpu_tensor* const parts[] = {ly->ssm_qkv, ly->ssm_gate, ly->ssm_alpha, ly->ssm_beta, ly->ssm_conv1d,
	                                      ly->ssm_dt,  ly->ssm_a,    ly->ssm_norm,  ly->ssm_out};
	for (size_t i = 0; i < sizeof parts / sizeof parts[0]; ++i)
	{
		if (parts[i] != NULL)
		{
			continue;
		}
		char text[256];
		snprintf(text, sizeof text, "the model has no blk.%" PRId32 ".%s tensor for its Gated DeltaNet layer", li,
		         names[i]);
		return load_fail(L, DD_UNSUPPORTED, text);
	}
	const int32_t n_embd = h->n_embd;
	const int32_t v_dim = h->ssm_n_v * h->ssm_d_v;
	const int32_t conv_dim = 2 * h->ssm_n_k * h->ssm_d_k + v_dim;
	if (!check_matrix(L, ly->ssm_qkv, "attn_qkv", li, n_embd, conv_dim) ||
	    !check_matrix(L, ly->ssm_gate, "attn_gate", li, n_embd, v_dim) ||
	    !check_matrix(L, ly->ssm_alpha, "ssm_alpha", li, n_embd, h->ssm_n_v) ||
	    !check_matrix(L, ly->ssm_beta, "ssm_beta", li, n_embd, h->ssm_n_v) ||
	    !check_matrix(L, ly->ssm_conv1d, "ssm_conv1d", li, h->ssm_d_conv, conv_dim) ||
	    !check_vector(L, ly->ssm_dt, "ssm_dt", li, h->ssm_n_v) ||
	    !check_vector(L, ly->ssm_a, "ssm_a", li, h->ssm_n_v) ||
	    !check_vector(L, ly->ssm_norm, "ssm_norm", li, h->ssm_d_v) ||
	    !check_matrix(L, ly->ssm_out, "ssm_out", li, v_dim, n_embd))
	{
		return false;
	}

	const size_t taps_bytes = (size_t)h->ssm_d_conv * (size_t)conv_dim * sizeof(float);
	size_t offset = 0;
	if (!add_size(align_up(L->weights_need, 16), taps_bytes, &offset))
	{
		return load_oom(L);
	}
	LLMCPU_CHECK(L->n_taps < (size_t)h->n_layer);
	llmcpu_load_tap* tap = &L->taps[L->n_taps++];
	tap->layer = ly;
	tap->offset = align_up(L->weights_need, 16);
	L->weights_need = offset;
	ly->kv_layer = -1;
	return true;
}

/* An attention layer's heads, and the K/V cache it reads. */
static bool resolve_attention(llmcpu_load* L, llmcpu_model_layer* ly, int32_t li)
{
	llmcpu_model* m = L->m;
	const llmcpu_model_hparams* h = &m->hparams;
	const int32_t n_embd = h->n_embd;
	if (!require(L, ly->attn_q, li, "attn_q") || !require(L, ly->attn_output, li, "attn_output"))
	{
		return false;
	}
	const bool owns_kv = li < h->n_layer_kv;
	if (owns_kv && !require(L, ly->attn_k, li, "attn_k"))
	{
		return false;
	}

	ly->head_dim = ly->attn_q_norm != NULL ? (int32_t)ly->attn_q_norm->ne[0]
	                                       : (ly->sliding_window ? h->head_dim_swa : h->head_dim);
	if (ly->head_dim <= 0 || (ly->head_dim & 1) != 0 || ly->head_dim > 512)
	{
		char text[256];
		snprintf(text, sizeof text, "blk.%" PRId32 " has head size %" PRId32 "; llmcpu supports even sizes up to 512",
		         li, ly->head_dim);
		return load_fail(L, DD_UNSUPPORTED, text);
	}
	if (!check_matrix(L, ly->attn_q, "attn_q", li, n_embd, -1))
	{
		return false;
	}
	/* Qwen3.5's projection gives each head its query, then a gate for the head's output. */
	ly->attn_gated = h->arch_id == LLMCPU_ARCH_QWEN35;
	const int32_t per_head = ly->attn_gated ? 2 * ly->head_dim : ly->head_dim;
	const int32_t q_rows = (int32_t)ly->attn_q->ne[1];
	if (q_rows % per_head != 0)
	{
		char text[256];
		snprintf(text, sizeof text, "blk.%" PRId32 ".attn_q has %" PRId32 " outputs, not whole heads of %" PRId32, li,
		         q_rows, per_head);
		return load_fail(L, DD_MALFORMED, text);
	}
	ly->n_head = q_rows / per_head;
	const int32_t q_dim = ly->n_head * ly->head_dim;

	int32_t kv_dim = 0;
	if (owns_kv)
	{
		if (!check_matrix(L, ly->attn_k, "attn_k", li, n_embd, -1))
		{
			return false;
		}
		kv_dim = (int32_t)ly->attn_k->ne[1];
		if (!check_matrix(L, ly->attn_v, "attn_v", li, n_embd, kv_dim))
		{
			return false;
		}
		ly->kv_layer = li;
	}
	else if (h->n_embd_target > 0)
	{
		/* An MTP drafter reads its target's cache; llmcpu_model_draft_link checks that these shapes match it. */
		int32_t n_kv = h->n_head_kv;
		kv_int_at(find_arch(&m->gguf, m->arch, "attention.head_count_kv"), (size_t)li, &n_kv);
		ly->kv_layer = -1;
		if (n_kv <= 0 || n_kv > INT32_MAX / ly->head_dim)
		{
			char text[256];
			snprintf(text, sizeof text, "blk.%" PRId32 " has %" PRId32 " KV heads", li, n_kv);
			return load_fail(L, DD_MALFORMED, text);
		}
		kv_dim = n_kv * ly->head_dim;
	}
	else
	{
		/* Shared KV (Gemma 4): the trailing layers read the cache of the last cache-owning layer of the same kind,
		 * global or sliding. */
		ly->kv_layer = h->n_layer_kv - (ly->sliding_window ? 2 : 1);
		if (ly->kv_layer < 0 || m->layers.p[ly->kv_layer].sliding_window != ly->sliding_window)
		{
			char text[256];
			snprintf(text, sizeof text,
			         "blk.%" PRId32 " shares a KV cache in a layer pattern llmcpu does not recognise", li);
			return load_fail(L, DD_UNSUPPORTED, text);
		}
		const llmcpu_model_layer* s = &m->layers.p[ly->kv_layer];
		if (s->head_dim != ly->head_dim)
		{
			char text[256];
			snprintf(text, sizeof text, "blk.%" PRId32 " shares a KV cache of a different head size", li);
			return load_fail(L, DD_UNSUPPORTED, text);
		}
		kv_dim = s->n_head_kv * s->head_dim;
	}
	if (kv_dim <= 0 || kv_dim % ly->head_dim != 0)
	{
		char text[256];
		snprintf(text, sizeof text, "blk.%" PRId32 " has %" PRId32 " K/V outputs, not whole heads of %" PRId32, li,
		         kv_dim, ly->head_dim);
		return load_fail(L, DD_MALFORMED, text);
	}
	ly->n_head_kv = kv_dim / ly->head_dim;
	if (ly->n_head % ly->n_head_kv != 0)
	{
		char text[256];
		snprintf(text, sizeof text, "blk.%" PRId32 " has %" PRId32 " query heads for %" PRId32 " KV heads", li,
		         ly->n_head, ly->n_head_kv);
		return load_fail(L, DD_MALFORMED, text);
	}

	if (!check_matrix(L, ly->attn_output, "attn_output", li, q_dim, n_embd) ||
	    !check_vector(L, ly->attn_q_norm, "attn_q_norm", li, ly->head_dim) ||
	    !check_vector(L, ly->attn_k_norm, "attn_k_norm", li, ly->head_dim) ||
	    !check_vector(L, ly->attn_q_b, "attn_q.bias", li, q_rows) ||
	    !check_vector(L, ly->attn_k_b, "attn_k.bias", li, kv_dim) ||
	    !check_vector(L, ly->attn_v_b, "attn_v.bias", li, kv_dim))
	{
		return false;
	}

	int32_t n_rot = ly->sliding_window ? h->rope_dim_swa : h->rope_dim;
	if (n_rot > ly->head_dim)
	{
		n_rot = ly->head_dim;
	}
	ly->n_rot = n_rot & ~1;

	/* RoPE frequency factors: Llama 3's long-context scaling on every layer, Gemma 4's proportional RoPE on its global
	 * layers only. Their data is read once the weights are decoded. */
	const bool wants_freqs = h->arch_id == LLMCPU_ARCH_LLAMA ||
	                         (h->arch_id == LLMCPU_ARCH_GEMMA4 && !ly->sliding_window);
	if (wants_freqs && m->rope_freqs != NULL && m->rope_freqs->ne[0] == ly->n_rot / 2)
	{
		ly->rope_tensor = m->rope_freqs;
	}
	return true;
}

/* The per-layer shapes, from the tensors themselves (some GGUFs disagree with their own key_length), checked against
 * everything the forward pass will assume. */
static bool resolve_layers(llmcpu_load* L)
{
	llmcpu_model* m = L->m;
	const llmcpu_model_hparams* h = &m->hparams;
	const int32_t n_embd = h->n_embd;
	for (int32_t li = 0; li < h->n_layer; ++li)
	{
		llmcpu_model_layer* ly = &m->layers.p[li];
		if (!require(L, ly->attn_norm, li, "attn_norm") || !require(L, ly->ffn_norm, li, "ffn_norm") ||
		    !require(L, ly->ffn_gate, li, "ffn_gate") || !require(L, ly->ffn_up, li, "ffn_up") ||
		    !require(L, ly->ffn_down, li, "ffn_down"))
		{
			return false;
		}
		if (!(ly->rs_index >= 0 ? resolve_delta_net(L, ly, li) : resolve_attention(L, ly, li)))
		{
			return false;
		}

		if (!check_matrix(L, ly->ffn_gate, "ffn_gate", li, n_embd, -1))
		{
			return false;
		}
		ly->n_ff = (int32_t)ly->ffn_gate->ne[1];
		if (!check_matrix(L, ly->ffn_up, "ffn_up", li, n_embd, ly->n_ff))
		{
			return false;
		}
		if (!check_matrix(L, ly->ffn_down, "ffn_down", li, ly->n_ff, n_embd))
		{
			return false;
		}
		if (!check_vector(L, ly->attn_norm, "attn_norm", li, n_embd) ||
		    !check_vector(L, ly->ffn_norm, "ffn_norm", li, n_embd) ||
		    !check_vector(L, ly->post_attention_norm, "post_attention_norm", li, n_embd) ||
		    !check_vector(L, ly->post_ffw_norm, "post_ffw_norm", li, n_embd) ||
		    !check_vector(L, ly->post_norm, "post_norm", li, n_embd))
		{
			return false;
		}
		if (ly->layer_output_scale != NULL && ly->layer_output_scale->ne[0] < 1)
		{
			char text[128];
			snprintf(text, sizeof text, "blk.%" PRId32 ".layer_output_scale is empty", li);
			return load_fail(L, DD_MALFORMED, text);
		}
		if (ly->inp_gate != NULL || ly->proj != NULL)
		{
			if (ly->inp_gate == NULL || ly->proj == NULL || h->ple_dim <= 0)
			{
				char text[128];
				snprintf(text, sizeof text, "blk.%" PRId32 " has half a per-layer-embedding block", li);
				return load_fail(L, DD_MALFORMED, text);
			}
			if (!check_matrix(L, ly->inp_gate, "inp_gate", li, n_embd, h->ple_dim) ||
			    !check_matrix(L, ly->proj, "proj", li, h->ple_dim, n_embd))
			{
				return false;
			}
		}

		if (L->qwen_moe || ly->ffn_gate_inp != NULL || ly->ffn_gate_up_exps != NULL || ly->ffn_gate_exps != NULL ||
		    ly->ffn_up_exps != NULL || ly->ffn_down_exps != NULL)
		{
			const bool gemma_norms = ly->ffn_gate_inp_scale != NULL && ly->pre_ffw_norm_2 != NULL &&
			                         ly->post_ffw_norm_1 != NULL && ly->post_ffw_norm_2 != NULL;
			const bool any_gemma_norm = ly->ffn_gate_inp_scale != NULL || ly->pre_ffw_norm_2 != NULL ||
			                            ly->post_ffw_norm_1 != NULL || ly->post_ffw_norm_2 != NULL;
			if (ly->ffn_gate_inp == NULL || ly->ffn_down_exps == NULL ||
			    !(ly->ffn_gate_up_exps != NULL || (ly->ffn_gate_exps != NULL && ly->ffn_up_exps != NULL)) ||
			    !(L->qwen_moe ? ly->ffn_gate_inp_shexp != NULL && !any_gemma_norm : gemma_norms))
			{
				char text[128];
				snprintf(text, sizeof text, "blk.%" PRId32 " has a mixture-of-experts layout llmcpu does not recognise",
				         li);
				return load_fail(L, DD_UNSUPPORTED, text);
			}
			const int32_t n_expert = h->n_expert;
			if (n_expert <= 0 || n_expert > LLMCPU_MAX_EXPERTS || h->n_expert_used <= 0 || h->n_expert_used > n_expert)
			{
				char text[192];
				snprintf(text, sizeof text,
				         "the model routes each token to %" PRId32 " of %" PRId32
				         " experts; llmcpu supports up to %" PRId32,
				         h->n_expert_used, n_expert, (int32_t)LLMCPU_MAX_EXPERTS);
				return load_fail(L, DD_UNSUPPORTED, text);
			}
			const int32_t n_ff_exp = (int32_t)ly->ffn_down_exps->ne[0];
			if (n_ff_exp <= 0 || n_ff_exp > INT32_MAX / 2)
			{
				char text[128];
				snprintf(text, sizeof text, "blk.%" PRId32 " has experts %" PRId32 " wide", li, n_ff_exp);
				return load_fail(L, DD_MALFORMED, text);
			}
			if (!check_matrix(L, ly->ffn_gate_inp, "ffn_gate_inp", li, n_embd, n_expert) ||
			    !check_vector(L, ly->ffn_gate_inp_shexp, "ffn_gate_inp_shexp", li, n_embd) ||
			    !check_vector(L, ly->ffn_gate_inp_scale, "ffn_gate_inp.scale", li, n_embd) ||
			    !check_experts(L, ly->ffn_gate_up_exps, "ffn_gate_up_exps", li, n_embd, 2 * n_ff_exp, n_expert) ||
			    !check_experts(L, ly->ffn_gate_exps, "ffn_gate_exps", li, n_embd, n_ff_exp, n_expert) ||
			    !check_experts(L, ly->ffn_up_exps, "ffn_up_exps", li, n_embd, n_ff_exp, n_expert) ||
			    !check_experts(L, ly->ffn_down_exps, "ffn_down_exps", li, n_ff_exp, n_embd, n_expert) ||
			    !check_vector(L, ly->ffn_down_exps_scale, "ffn_down_exps.scale", li, n_expert) ||
			    !check_vector(L, ly->pre_ffw_norm_2, "pre_ffw_norm_2", li, n_embd) ||
			    !check_vector(L, ly->post_ffw_norm_1, "post_ffw_norm_1", li, n_embd) ||
			    !check_vector(L, ly->post_ffw_norm_2, "post_ffw_norm_2", li, n_embd))
			{
				return false;
			}
			ly->n_ff_exp = n_ff_exp;
		}
	}
	return true;
}

/* Loads the layer tensor blk.<li>.<suffix>. */
static bool load_blk(llmcpu_load* L, int32_t li, const char* suffix, llmcpu_load_role r, llmcpu_tensor** out)
{
	char name[160];
	snprintf(name, sizeof name, "blk.%" PRId32 ".%s", li, suffix);
	return load_tensor(L, dd_string_cstr(name), r, out);
}

/* The model's tensors: the top-level weights, the drafter's, the embedding projections, the per-layer embedding tables
 * and every layer, then the resolution of the layers. */
static bool load_tensors(llmcpu_load* L)
{
	llmcpu_model* m = L->m;
	llmcpu_model_hparams* h = &m->hparams;
	const bool embedding = !h->causal;
	const llmcpu_load_role mat = LLMCPU_LOAD_MATRIX;
	const llmcpu_load_role vec = LLMCPU_LOAD_VECTOR;

	llmcpu_model_layer* layers = (llmcpu_model_layer*)mb_take(L, (size_t)h->n_layer * sizeof(llmcpu_model_layer),
	                                                          LLMCPU_BLOCK_ALIGN);
	if (layers == NULL)
	{
		return false;
	}
	for (int32_t li = 0; li < h->n_layer; ++li)
	{
		layers[li].rs_index = -1; /* the attention layers: no recurrent state */
		layers[li].kv_layer = 0;
	}
	m->layers.p = layers;
	m->layers.len = (size_t)h->n_layer;
	/* One tap per Gated DeltaNet layer, at most. */
	L->taps = (llmcpu_load_tap*)dd_arena_array(L->scratch, (size_t)h->n_layer, sizeof *L->taps,
	                                           _Alignof(llmcpu_load_tap));
	if (L->taps == NULL)
	{
		return load_oom(L);
	}

	if (!load_tensor(L, (dd_string)DD_STR("token_embd.weight"), mat, &m->token_embd) ||
	    !load_tensor(L, (dd_string)DD_STR("output_norm.weight"), vec, &m->output_norm) ||
	    (!embedding && !load_tensor(L, (dd_string)DD_STR("output.weight"), mat, &m->output)) ||
	    !load_tensor(L, (dd_string)DD_STR("rope_freqs.weight"), vec, &m->rope_freqs) ||
	    !load_tensor(L, (dd_string)DD_STR("per_layer_token_embd.weight"), mat, &m->per_layer_token_embd) ||
	    !load_tensor(L, (dd_string)DD_STR("per_layer_model_proj.weight"), mat, &m->per_layer_model_proj) ||
	    !load_tensor(L, (dd_string)DD_STR("per_layer_proj_norm.weight"), vec, &m->per_layer_proj_norm))
	{
		return false;
	}
	if (m->token_embd == NULL)
	{
		return load_fail(L, DD_UNSUPPORTED, "the model has no token_embd.weight");
	}
	if (!check_matrix(L, m->token_embd, "token_embd.weight", -1, h->n_embd, h->n_vocab) ||
	    !check_matrix(L, m->output, "output.weight", -1, h->n_embd, h->n_vocab) ||
	    !check_vector(L, m->output_norm, "output_norm.weight", -1, h->n_embd))
	{
		return false;
	}

	if (h->n_embd_target > 0)
	{
		if (!load_tensor(L, (dd_string)DD_STR("nextn.pre_projection.weight"), mat, &m->nextn_pre) ||
		    !load_tensor(L, (dd_string)DD_STR("nextn.post_projection.weight"), mat, &m->nextn_post))
		{
			return false;
		}
		if (m->nextn_pre == NULL || m->nextn_post == NULL || m->output_norm == NULL)
		{
			return load_fail(L, DD_UNSUPPORTED, "the drafter lacks its input or output projection");
		}
		if (!check_matrix(L, m->nextn_pre, "nextn.pre_projection.weight", -1, 2 * h->n_embd_target, h->n_embd) ||
		    !check_matrix(L, m->nextn_post, "nextn.post_projection.weight", -1, h->n_embd, h->n_embd_target))
		{
			return false;
		}
	}

	/* An embedding model has no lm_head: EmbeddingGemma 2's output.weight projects the pooled state, and
	 * EmbeddingGemma's projections are dense_2 and dense_3. */
	if (embedding)
	{
		const bool v2 = h->arch_id == LLMCPU_ARCH_GEMMA4;
		const char* const names_v1[] = {"dense_2.weight", "dense_3.weight"};
		const char* const names_v2[] = {"output.weight"};
		const char* const* names = v2 ? names_v2 : names_v1;
		const size_t n_names = v2 ? 1 : 2;
		int32_t width = h->n_embd;
		for (size_t i = 0; i < n_names; ++i)
		{
			llmcpu_tensor* t = NULL;
			if (!load_tensor(L, dd_string_cstr(names[i]), mat, &t))
			{
				return false;
			}
			if (t == NULL)
			{
				continue; /* EmbeddingGemma converted without its dense layers */
			}
			if (!check_matrix(L, t, names[i], -1, width, -1))
			{
				return false;
			}
			width = (int32_t)t->ne[1];
			m->embd_proj[m->n_embd_proj++] = t;
		}
		if (v2 && m->n_embd_proj == 0)
		{
			return load_fail(L, DD_UNSUPPORTED, "the model has no output.weight projection");
		}
		int32_t declared = 0;
		if (kv_int(find_arch(&m->gguf, m->arch, "embedding_length_out"), &declared) && declared != width)
		{
			char text[192];
			snprintf(text, sizeof text,
			         "the model says its embeddings have %" PRId32 " values, but its projections make %" PRId32,
			         declared, width);
			return load_fail(L, DD_MALFORMED, text);
		}
		h->n_embd_out = width;
	}

	/* The per-token table is optional: EmbeddingGemma 2 derives its per-layer inputs from the projection alone. */
	const bool have_ple = m->per_layer_token_embd != NULL || m->per_layer_model_proj != NULL ||
	                      m->per_layer_proj_norm != NULL;
	if (have_ple)
	{
		const int64_t ple_total = (int64_t)h->ple_dim * h->n_layer;
		if (h->ple_dim <= 0 || m->per_layer_model_proj == NULL || m->per_layer_proj_norm == NULL)
		{
			return load_fail(L, DD_MALFORMED, "the per-layer embedding tables are incomplete");
		}
		if (ple_total > INT32_MAX)
		{
			return load_fail(L, DD_MALFORMED, "the per-layer embedding tables are too large");
		}
		if (!check_matrix(L, m->per_layer_token_embd, "per_layer_token_embd.weight", -1, (int32_t)ple_total,
		                  h->n_vocab) ||
		    !check_matrix(L, m->per_layer_model_proj, "per_layer_model_proj.weight", -1, h->n_embd,
		                  (int32_t)ple_total) ||
		    !check_vector(L, m->per_layer_proj_norm, "per_layer_proj_norm.weight", -1, h->ple_dim))
		{
			return false;
		}
	}
	else
	{
		h->ple_dim = 0;
	}

	/* Qwen3.5: which layers are Gated DeltaNet layers. Newer files list them; older ones give the period of the
	 * attention layers instead. */
	if (h->arch_id == LLMCPU_ARCH_QWEN35)
	{
		int32_t interval = 4;
		kv_int(find_arch(&m->gguf, m->arch, "full_attention_interval"), &interval);
		const llmcpu_gguf_value* flags = find_arch(&m->gguf, m->arch, "attention.recurrent_layers");
		for (int32_t li = 0; li < h->n_layer; ++li)
		{
			bool recurrent = interval > 0 && (li + 1) % interval != 0;
			kv_flag_at(flags, (size_t)li, &recurrent);
			if (recurrent)
			{
				layers[li].rs_index = h->n_layer_rs++;
			}
		}
	}
	const llmcpu_gguf_value* swp = find_arch(&m->gguf, m->arch, "attention.sliding_window_pattern");
	int32_t swa_period = 6;
	if (swp != NULL && swp->type != LLMCPU_GGUF_TYPE_ARRAY)
	{
		kv_int(swp, &swa_period);
	}
	for (int32_t li = 0; li < h->n_layer; ++li)
	{
		llmcpu_model_layer* ly = &layers[li];
		if (swp != NULL && swp->type == LLMCPU_GGUF_TYPE_ARRAY && swp->arr.len == (size_t)h->n_layer)
		{
			ly->sliding_window = llmcpu_gguf_array_at(swp->arr, (size_t)li).u64 != 0;
		}
		else if ((h->arch_id == LLMCPU_ARCH_GEMMA3 || embedding) && h->sliding_window > 0)
		/* Every sixth layer is global; the rest slide. Matches Hugging Face's
		 * `is_sliding = bool((i + 1) % sliding_window_pattern)`. */
		{
			ly->sliding_window = swa_period <= 0 || ((li + 1) % swa_period) != 0;
		}
		if (h->sliding_window <= 0)
		{
			ly->sliding_window = false;
		}

		if (!load_blk(L, li, "attn_norm.weight", vec, &ly->attn_norm) ||
		    !load_blk(L, li, "ffn_norm.weight", vec, &ly->ffn_norm) ||
		    !load_blk(L, li, "post_attention_norm.weight", vec, &ly->post_attention_norm) ||
		    !load_blk(L, li, "post_ffw_norm.weight", vec, &ly->post_ffw_norm) ||
		    !load_blk(L, li, "post_norm.weight", vec, &ly->post_norm) ||
		    !load_blk(L, li, "attn_q_norm.weight", vec, &ly->attn_q_norm) ||
		    !load_blk(L, li, "attn_k_norm.weight", vec, &ly->attn_k_norm) ||
		    !load_blk(L, li, "layer_output_scale.weight", vec, &ly->layer_output_scale) ||
		    !load_blk(L, li, "attn_q.weight", mat, &ly->attn_q) ||
		    !load_blk(L, li, "attn_output.weight", mat, &ly->attn_output) ||
		    !load_blk(L, li, L->qwen_moe ? "ffn_gate_shexp.weight" : "ffn_gate.weight", mat, &ly->ffn_gate) ||
		    !load_blk(L, li, L->qwen_moe ? "ffn_up_shexp.weight" : "ffn_up.weight", mat, &ly->ffn_up) ||
		    !load_blk(L, li, L->qwen_moe ? "ffn_down_shexp.weight" : "ffn_down.weight", mat, &ly->ffn_down) ||
		    !load_blk(L, li, "inp_gate.weight", mat, &ly->inp_gate) ||
		    !load_blk(L, li, "proj.weight", mat, &ly->proj) ||
		    !load_blk(L, li, "ffn_gate_inp.weight", vec, &ly->ffn_gate_inp) ||
		    !load_blk(L, li, "ffn_gate_inp.scale", vec, &ly->ffn_gate_inp_scale) ||
		    !load_blk(L, li, "ffn_gate_up_exps.weight", LLMCPU_LOAD_EXPERTS, &ly->ffn_gate_up_exps) ||
		    !load_blk(L, li, "ffn_gate_exps.weight", LLMCPU_LOAD_EXPERTS, &ly->ffn_gate_exps) ||
		    !load_blk(L, li, "ffn_up_exps.weight", LLMCPU_LOAD_EXPERTS, &ly->ffn_up_exps) ||
		    !load_blk(L, li, "ffn_down_exps.weight", LLMCPU_LOAD_EXPERTS, &ly->ffn_down_exps) ||
		    !load_blk(L, li, "ffn_down_exps.scale", vec, &ly->ffn_down_exps_scale) ||
		    !load_blk(L, li, "pre_ffw_norm_2.weight", vec, &ly->pre_ffw_norm_2) ||
		    !load_blk(L, li, "post_ffw_norm_1.weight", vec, &ly->post_ffw_norm_1) ||
		    !load_blk(L, li, "post_ffw_norm_2.weight", vec, &ly->post_ffw_norm_2))
		{
			return false;
		}
		if (L->qwen_moe && !load_blk(L, li, "ffn_gate_inp_shexp.weight", vec, &ly->ffn_gate_inp_shexp))
		{
			return false;
		}
		/* Layers that reuse an earlier layer's KV never read their own K/V projections, so those are not
		 * loaded at all. */
		if (li < h->n_layer_kv && (!load_blk(L, li, "attn_k.weight", mat, &ly->attn_k) ||
		                           !load_blk(L, li, "attn_v.weight", mat, &ly->attn_v)))
		{
			return false;
		}
		if (ly->rs_index >= 0)
		{
			/* The decay and write-strength rows are few, and steer the state for the rest of the sequence, so they stay
			 * F32 like a router. */
			if (!load_blk(L, li, "attn_qkv.weight", mat, &ly->ssm_qkv) ||
			    !load_blk(L, li, "attn_gate.weight", mat, &ly->ssm_gate) ||
			    !load_blk(L, li, "ssm_alpha.weight", vec, &ly->ssm_alpha) ||
			    !load_blk(L, li, "ssm_beta.weight", vec, &ly->ssm_beta) ||
			    !load_blk(L, li, "ssm_conv1d.weight", vec, &ly->ssm_conv1d) ||
			    !load_blk(L, li, "ssm_dt.bias", vec, &ly->ssm_dt) || !load_blk(L, li, "ssm_a", vec, &ly->ssm_a) ||
			    !load_blk(L, li, "ssm_norm.weight", vec, &ly->ssm_norm) ||
			    !load_blk(L, li, "ssm_out.weight", mat, &ly->ssm_out))
			{
				return false;
			}
		}
		else if (!load_blk(L, li, "attn_q.bias", vec, &ly->attn_q_b) ||
		         !load_blk(L, li, "attn_k.bias", vec, &ly->attn_k_b) ||
		         !load_blk(L, li, "attn_v.bias", vec, &ly->attn_v_b))
		{
			return false;
		}
		/* Qwen3.5 calls its pre-MLP norm post_attention_norm; Gemma's norm of that name scales the attention output
		 * instead. */
		if (h->arch_id == LLMCPU_ARCH_QWEN35)
		{
			ly->ffn_norm = ly->post_attention_norm;
			ly->post_attention_norm = NULL;
		}
	}
	return resolve_layers(L);
}

/* A Qwen file's tensors llmcpu would silently ignore are refused. Blocks past the last layer are Qwen3.5's
 * multi-token predictor, which is skipped. */
static bool check_unused(llmcpu_load* L)
{
	if (!L->qwen)
	{
		return true;
	}
	const llmcpu_model* m = L->m;
	for (size_t i = 0; i < L->n_file; ++i)
	{
		const dd_string name = m->gguf.tensors.p[i].name;
		if (L->used[i] != 0)
		{
			continue;
		}
		if (name.len >= 4 && memcmp(name.p, "blk.", 4) == 0 && blk_layer(name) >= m->hparams.n_layer)
		{
			continue;
		}
		char text[320];
		snprintf(text, sizeof text, "the file holds a tensor llmcpu does not know how to use (%.*s)", clip_len(name),
		         text_ptr(name));
		return load_fail(L, DD_UNSUPPORTED, text);
	}
	return true;
}

/* The model's architecture, GGUF index and vocabulary: everything the tensor table needs. */
static bool load_metadata(llmcpu_load* L)
{
	llmcpu_model* m = (llmcpu_model*)mb_take(L, sizeof *m, LLMCPU_BLOCK_ALIGN);
	if (m == NULL)
	{
		return false;
	}
	L->m = m;
	m->host = L->host;
	m->dispatch = L->dispatch;
	m->file_bytes = (uint64_t)L->file.len;
	m->weights = L->fmt;
	m->hparams = hparams_defaults();
	m->name.p = NULL;
	m->name.len = 0;

	/* The index: the file's metadata and tensor table, parsed in place into a part of the block of its own. */
	size_t index_bytes = 0;
	dd_status st = llmcpu_gguf_measure(L->file, &index_bytes, L->error);
	if (st != DD_OK)
	{
		L->status = st;
		return false;
	}
	dd_arena sub;
	dd_arena* part = part_arena(L, index_bytes, &sub);
	if (part == NULL)
	{
		return false;
	}
	st = llmcpu_gguf_parse(L->file, part, &m->gguf, L->error);
	if (st != DD_OK)
	{
		L->status = st;
		return false;
	}

	/* Lists sized by the file's tensor count: each file tensor is loaded at most once. */
	L->n_file = m->gguf.tensors.len;
	L->items = (llmcpu_load_item*)dd_arena_array(L->scratch, L->n_file, sizeof *L->items, _Alignof(llmcpu_load_item));
	L->matrices = (llmcpu_tensor**)dd_arena_array(L->scratch, L->n_file, sizeof *L->matrices, _Alignof(llmcpu_tensor*));
	L->used = (uint8_t*)dd_arena_array(L->scratch, L->n_file, 1, 1);
	if (L->items == NULL || L->matrices == NULL || L->used == NULL)
	{
		return load_oom(L);
	}

	if (!detect_arch(L))
	{
		return false;
	}
	/* general.name, as the file gives it; empty when it has none. */
	kv_str(llmcpu_gguf_find_kv(&m->gguf, (dd_string)DD_STR("general.name")), &m->name);
	if (!read_hparams(L))
	{
		return false;
	}
	/* llama.cpp's mtp-*.gguf files for Qwen3.5 hold only the trailing multi-token-prediction block, with the
	 * embeddings it shares. */
	char nextn[160];
	snprintf(nextn, sizeof nextn, "blk.%" PRId32 ".nextn.eh_proj.weight", m->hparams.n_layer);
	if (m->hparams.arch_id == LLMCPU_ARCH_QWEN35 &&
	    llmcpu_gguf_find_tensor(&m->gguf, (dd_string)DD_STR("blk.0.attn_norm.weight")) == SIZE_MAX &&
	    llmcpu_gguf_find_tensor(&m->gguf, dd_string_cstr(nextn)) != SIZE_MAX)
	{
		return load_fail(L, DD_UNSUPPORTED,
		                 "the file holds only a Qwen multi-token-prediction drafter, which llmcpu does not run");
	}

	/* The vocabulary: its tables go in a part of the block of their own. */
	const size_t tok_bytes = llmcpu_tokenizer_bytes(&m->gguf);
	part = part_arena(L, tok_bytes, &sub);
	if (part == NULL)
	{
		return false;
	}
	st = llmcpu_tokenizer_init(part, &m->gguf, &m->tokenizer, L->error);
	if (st != DD_OK)
	{
		L->status = st;
		return false;
	}
	m->hparams.n_vocab = (int32_t)llmcpu_tokenizer_n_vocab(&m->tokenizer);

	/* Progress is measured in the bytes of the file, and the weights count the file's parameters. */
	for (size_t i = 0; i < m->gguf.tensors.len; ++i)
	{
		llmcpu_gguf_layout lay = {0};
		dd_error why;
		memset(&why, 0, sizeof why);
		if (llmcpu_gguf_tensor_layout(&m->gguf.tensors.p[i], &lay, &why) != DD_OK)
		{
			return load_fail(L, DD_MALFORMED, why.text);
		}
		L->progress.total += lay.bytes;
		m->n_params += lay.elements;
	}
	return true;
}

/* The part of the block the weights decode into, of the size the tensor table fixed: counted by the measuring run, and
 * carved, as it comes, by the filling run, whose decode writes every byte of it. */
static bool take_weights(llmcpu_load* L)
{
	llmcpu_model* m = L->m;
	uint8_t* mem;
	if (L->weights_need == 0)
	{
		return true;
	}
	if (!L->fill)
	{
		size_t need = 0;
		if (!add_size(align_up(L->need, LLMCPU_BLOCK_ALIGN), L->weights_need, &need))
		{
			return load_oom(L);
		}
		L->need = need;
		return true;
	}
	mem = (uint8_t*)dd_arena_alloc_uninit(L->arena, L->weights_need, LLMCPU_BLOCK_ALIGN);
	if (mem == NULL)
	{
		return load_short(L);
	}
	m->decoded = dd_slice_u8_make(mem, L->weights_need);
	return true;
}

/* The filling run's decode: every decoded tensor into its place in the weights' part of the block, the taps transposed,
 * and the RoPE factors' pointers set. The progress is told of each tensor as it is done. */
static bool decode_weights(llmcpu_load* L)
{
	llmcpu_model* m = L->m;
	uint8_t* mem = m->decoded.p;
	m->resident_bytes = (uint64_t)L->weights_need;
	for (size_t i = 0; i < L->n_items; ++i)
	{
		if (L->items[i].decode)
		{
			L->items[i].dst = mem + L->items[i].offset;
			L->items[i].t->data = L->items[i].dst;
		}
	}

	const size_t n_stage = llmcpu_threads(&L->dispatch);
	float* stage = (float*)dd_arena_array(L->scratch, n_stage * LLMCPU_DECODE_CHUNK, sizeof(float), 16);
	bool* failed = (bool*)dd_arena_array(L->scratch, n_stage, sizeof(bool), _Alignof(bool));
	if (stage == NULL || failed == NULL)
	{
		return load_oom(L);
	}

	if (!progress_advance(&L->progress, 0))
	{
		return load_fail(L, DD_CANCELLED, "loading was cancelled");
	}
	for (size_t i = 0; i < L->n_items; ++i)
	{
		const llmcpu_load_item* it = &L->items[i];
		if (it->decode && !decode_item(L, it, stage, failed, n_stage))
		{
			return false;
		}
		if (!progress_advance(&L->progress, it->src_bytes))
		{
			return load_fail(L, DD_CANCELLED, "loading was cancelled");
		}
	}

	for (size_t k = 0; k < L->n_taps; ++k)
	{
		llmcpu_model_layer* ly = L->taps[k].layer;
		const size_t d_conv = (size_t)m->hparams.ssm_d_conv;
		const size_t conv_dim = 2 * (size_t)m->hparams.ssm_n_k * (size_t)m->hparams.ssm_d_k +
		                        (size_t)m->hparams.ssm_n_v * (size_t)m->hparams.ssm_d_v;
		const float* w = llmcpu_tensor_f32(ly->ssm_conv1d);
		float* taps = (float*)(mem + L->taps[k].offset);
		for (size_t c = 0; c < conv_dim; ++c)
		{
			for (size_t j = 0; j < d_conv; ++j)
			{
				taps[j * conv_dim + c] = w[c * d_conv + j];
			}
		}
		ly->ssm_conv_taps = taps;
	}
	for (int32_t li = 0; li < m->hparams.n_layer; ++li)
	{
		llmcpu_model_layer* ly = &m->layers.p[li];
		if (ly->rope_tensor != NULL)
		{
			ly->rope_freqs = llmcpu_tensor_f32(ly->rope_tensor);
		}
	}
	return true;
}

/* The one executable region: a kernel for each distinct key the matrices need, prepared by the loader and sealed once.
 * The measuring run only counts the region's bytes. */
static bool prepare_kernels(llmcpu_load* L)
{
	llmcpu_model* m = L->m;
	llmcpu_jit_plan plan;
	llmcpu_jit_plan_init(&plan, L->scratch, L->n_matrices);
	if (L->scratch->failed)
	{
		return load_oom(L);
	}
	for (size_t i = 0; i < L->n_matrices; ++i)
	{
		llmcpu_jit_plan_add(&plan, L->matrices[i]->type, (uint32_t)L->matrices[i]->ne[1],
		                    (uint32_t)L->matrices[i]->ne[0]);
	}
	const size_t capacity = llmcpu_jit_plan_count(&plan);
	if (capacity == 0)
	{
		return true; /* no matrix takes a kernel: each slot stays NULL */
	}

	dd_arena sub;
	dd_arena* part = part_arena(L, llmcpu_jit_cache_bytes(capacity), &sub);
	if (part == NULL)
	{
		return false;
	}
	if (!L->fill)
	{
		return true;
	}

	dd_status st = llmcpu_jit_cache_init(&m->jit, &m->host, capacity, part, L->error);
	if (st != DD_OK)
	{
		L->status = st;
		return false;
	}
	m->jit_ready = true;
	for (size_t i = 0; i < L->n_matrices; ++i)
	{
		llmcpu_tensor* t = L->matrices[i];
		st = llmcpu_jit_prepare_matrix(&m->jit, t->type, (uint32_t)t->ne[1], (uint32_t)t->ne[0], t->kernel, L->error);
		if (st != DD_OK)
		{
			L->status = st;
			return false;
		}
	}
	st = llmcpu_jit_seal(&m->jit, L->error);
	if (st != DD_OK)
	{
		L->status = st;
		return false;
	}
	return true;
}

static void log_loaded(const llmcpu_load* L)
{
	const llmcpu_model* m = L->m;
	const dd_string name = m->name.len != 0 ? m->name : (dd_string)DD_STR("the model");
	const uint64_t now = llmcpu_host_now(&m->host);
	const double secs = now >= L->t0 ? (double)(now - L->t0) / 1e9 : 0.0;
	char text[320];
	snprintf(text, sizeof text,
	         "loaded %.*s: %.*s, %" PRId32 " layers, %" PRId32
	         "-token vocabulary, %.1f MB of %s weights decoded in %.1f s",
	         clip_len(name), text_ptr(name), clip_len(m->arch), text_ptr(m->arch), m->hparams.n_layer,
	         m->hparams.n_vocab, (double)m->resident_bytes / (1024.0 * 1024.0), fmt_name(m->weights), secs);
	llmcpu_host_log(&m->host, LLMCPU_LOG_INFO, dd_string_cstr(text));
}

/* The flags llmcpu_model_describe() reports; the output width is known only once the tensors are loaded. */
static void set_info_flags(llmcpu_model* m)
{
	const llmcpu_tokenizer* tok = &m->tokenizer;
	const bool generative = m->hparams.n_embd_out == 0 && m->hparams.n_embd_target == 0;
	m->has_chat_template = generative && llmcpu_tokenizer_chat_format(tok) != LLMCPU_CHAT_NONE;
	m->translator = llmcpu_tokenizer_n_languages(tok) > 0;
	m->has_thinking = m->has_chat_template && (tok->can_think || tok->always_thinks);
}

/* One run: the metadata and tensor table, the weights' part of the block, then (filling only) the decode, and the
 * kernels (counted only, when measuring). */
static bool load_run(llmcpu_load* L)
{
	if (!load_metadata(L) || !load_tensors(L) || !check_unused(L))
	{
		return false;
	}
	set_info_flags(L->m);
	if (!take_weights(L))
	{
		return false;
	}
	if (L->fill && !decode_weights(L))
	{
		return false;
	}
	if (!prepare_kernels(L))
	{
		return false;
	}
	if (L->fill)
	{
		llmcpu_load_progress* p = &L->progress;
		if (p->report != NULL && !p->cancelled && (!p->has_reported || p->reported < p->total))
		{
			(void)dd_progress_report(p->report, p->total, p->total); /* the load is done: a stop asked now is moot */
		}
		log_loaded(L);
	}
	return true;
}

/* What every config must say, and, for a model that is to be made, the executable memory its kernels need. */
static bool config_valid(const llmcpu_model_config* c, bool making, dd_error* error)
{
	char text[96];
	if ((uint32_t)c->weights >= (uint32_t)LLMCPU_WEIGHT_FORMAT_COUNT)
	{
		(void)snprintf(text, sizeof text, "unknown weight format %" PRIu32, (uint32_t)c->weights);
		(void)dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr(text));
		return false;
	}
	if (making && (c->host.exec_alloc == NULL || c->host.exec_seal == NULL || c->host.exec_free == NULL ||
	               c->host.exec_flush == NULL))
	{
		(void)dd_fail(error, DD_INVALID_ARGUMENT,
		              (dd_string)DD_STR("the host gives no executable memory: llmcpu_host's exec functions are null"));
		return false;
	}
	return true;
}

static void load_begin(llmcpu_load* L, bool fill, dd_arena* parts, dd_arena* scratch, const llmcpu_model_config* c,
                       dd_error* error)
{
	memset(L, 0, sizeof *L);
	L->fill = fill;
	L->arena = parts;
	L->scratch = scratch;
	L->error = error;
	L->file = c->file;
	L->fmt = c->weights;
	L->host = c->host;
	L->dispatch = c->dispatch;
	L->progress.report = fill ? c->progress : NULL;
	L->t0 = fill ? llmcpu_host_now(&c->host) : 0;
}

/* Gives back what a model holds outside its block: its kernels' region, to the host. */
static void model_release(llmcpu_model* m)
{
	if (m->jit_ready)
	{
		llmcpu_jit_cache_free(&m->jit);
		m->jit_ready = false;
	}
}

dd_status llmcpu_model_size_avx(const llmcpu_model_config* config, dd_arena* scratch, size_t* size, dd_error* error)
{
	llmcpu_load L;
	dd_arena_mark mark;
	bool ok;
	dd_status status;
	size_t need;
	if (config == NULL || scratch == NULL || size == NULL)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("llmcpu_model_size needs a config, a scratch arena and a place for the size"));
	}
	if (!config_valid(config, false, error))
	{
		return DD_INVALID_ARGUMENT;
	}
	mark = dd_arena_save(scratch);
	load_begin(&L, false, scratch, scratch, config, error);
	ok = load_run(&L);
	status = ok ? DD_OK : L.status;
	need = L.need;
	dd_arena_restore(scratch, mark);
	if (!ok)
	{
		return status;
	}
	*size = need + (LLMCPU_BLOCK_ALIGN - 1); /* the slack that starts the model on a 16-byte boundary */
	return DD_OK;
}

dd_status llmcpu_model_init_avx(dd_slice_u8 block, const llmcpu_model_config* config, dd_arena* scratch,
                                llmcpu_model** out, dd_error* error)
{
	llmcpu_load L;
	dd_arena parts;
	dd_arena_mark mark;
	size_t pad;
	bool ok;
	dd_status status;
	if (config == NULL || scratch == NULL || out == NULL)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR(
						   "llmcpu_model_init needs a config, a scratch arena and a place for the model"));
	}
	if (block.p == NULL)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, (dd_string)DD_STR("the model's block is empty"));
	}
	if (!config_valid(config, true, error))
	{
		return DD_INVALID_ARGUMENT;
	}
	pad = (size_t)((LLMCPU_BLOCK_ALIGN - ((uintptr_t)block.p & (LLMCPU_BLOCK_ALIGN - 1))) & (LLMCPU_BLOCK_ALIGN - 1));
	if (pad > block.len)
	{
		return dd_fail(error, DD_TOO_SMALL, (dd_string)DD_STR("the model's block is too small"));
	}
	dd_arena_init(&parts, dd_slice_u8_make(block.p + pad, block.len - pad));
	mark = dd_arena_save(scratch);
	load_begin(&L, true, &parts, scratch, config, error);
	ok = load_run(&L);
	status = ok ? DD_OK : L.status;
	if (ok)
	{
		L.m->block = block.p;
		L.m->block_bytes = block.len;
		L.m->owns_block = false;
		*out = L.m;
	}
	else if (L.m != NULL)
	{
		model_release(L.m);
	}
	dd_arena_restore(scratch, mark);
	return status;
}

dd_status llmcpu_model_create_avx(const llmcpu_model_config* config, const dd_allocator* alloc, dd_arena* scratch,
                                  llmcpu_model** out, dd_error* error)
{
	size_t bytes = 0;
	uint8_t* block;
	llmcpu_model* m = NULL;
	dd_status status;
	if (config == NULL || alloc == NULL || scratch == NULL || out == NULL)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR(
						   "llmcpu_model_create needs a config, an allocator, a scratch arena and a place "
						   "for the model"));
	}
	status = llmcpu_model_size_avx(config, scratch, &bytes, error);
	if (status != DD_OK)
	{
		return status;
	}
	block = (uint8_t*)dd_alloc(alloc, bytes); /* llmcpu_model_init writes every part it carves */
	if (block == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("out of memory for the model's block"));
	}
	status = llmcpu_model_init_avx(dd_slice_u8_make(block, bytes), config, scratch, &m, error);
	if (status != DD_OK)
	{
		dd_free(alloc, block, bytes);
		return status;
	}
	m->owns_block = true;
	*out = m;
	return DD_OK;
}

void llmcpu_model_destroy(llmcpu_model* model, const dd_allocator* alloc)
{
	uint8_t* block;
	size_t bytes;
	bool owned;
	if (model == NULL)
	{
		return;
	}
	/* A created model goes back to the allocator it came from; an init one stays the caller's. */
	LLMCPU_CHECK(model->owns_block == (alloc != NULL));
	block = model->block;
	bytes = model->block_bytes;
	owned = model->owns_block;
	model_release(model);
	if (owned)
	{
		dd_free(alloc, block, bytes);
	}
}

/* ---- the dtype dispatch of the gemv and the embedding rows ----------------------------------------------------- */

void llmcpu_model_gemv(const llmcpu_tensor* T, dd_view_f32 x, const dd_dispatch* d, dd_slice_f32 squant, dd_slice_f32 y)
{
	if (T->type == LLMCPU_TYPE_BF16)
	{
		llmcpu_gemv_bf16w_f32x(T, x, d, y);
		return;
	}
	llmcpu_gemv_quant_batch(T, x, (size_t)T->ne[0], squant, d, y, (size_t)T->ne[1], 1);
}

void llmcpu_model_embed_row(const llmcpu_tensor* T, dd_slice_f32 y, llmcpu_token token, float scale)
{
	if (T->type == LLMCPU_TYPE_Q8_0)
	{
		llmcpu_embed_row_q8_0(T, y, token, scale);
		return;
	}
	if (T->type == LLMCPU_TYPE_Q4_S)
	{
		llmcpu_embed_row_q4_s(T, y, token, scale);
		return;
	}
	llmcpu_embed_row_bf16(T, y, token, scale);
}

/* ---- the KV plan and a session's cache ------------------------------------------------------------------------- */

/* The layout of a cache, run twice: measuring (arena NULL) adds each part to need; carving takes it from the
 * arena. Both runs take the same parts in the same order, so the plan's bytes hold exactly what the carve takes. */
typedef struct kv_layout
{
	dd_arena* arena;
	size_t need;
	bool failed;
} kv_layout;

static size_t kv_mul(kv_layout* lay, size_t a, size_t b)
{
	size_t r = 0;
	if (!dd_mul_size(a, b, &r))
	{
		lay->failed = true;
		return 0;
	}
	return r;
}

/* `bytes` from a 16-byte boundary. Measuring returns NULL and adds to need; carving returns the memory, zeroed. */
static void* kv_take(kv_layout* lay, size_t bytes)
{
	if (lay->failed)
	{
		return NULL;
	}
	if (lay->arena == NULL)
	{
		size_t end = 0;
		if (!add_size(align_up(lay->need, LLMCPU_BLOCK_ALIGN), bytes, &end))
		{
			lay->failed = true;
			return NULL;
		}
		lay->need = end;
		return NULL;
	}
	void* p = dd_arena_alloc(lay->arena, bytes, LLMCPU_BLOCK_ALIGN);
	if (p == NULL)
	{
		lay->failed = true;
	}
	return p;
}

static dd_slice_f32 kv_f32(kv_layout* lay, size_t n)
{
	dd_slice_f32 s = {NULL, n};
	s.p = (float*)kv_take(lay, kv_mul(lay, n, sizeof(float)));
	return s;
}

static dd_slice_i32 kv_i32(kv_layout* lay, size_t n)
{
	dd_slice_i32 s = {NULL, n};
	s.p = (int32_t*)kv_take(lay, kv_mul(lay, n, sizeof(int32_t)));
	return s;
}

static dd_slice_u8 kv_u8(kv_layout* lay, size_t n)
{
	dd_slice_u8 s = {NULL, n};
	s.p = (uint8_t*)kv_take(lay, n);
	return s;
}

/* The rows of a sliding layer's ring buffer (round_up(window + n_batch, LLMCPU_ATTN_BLOCK)), or 0 when the layer
 * keeps a full buffer: a ring only when it is smaller than the context and every layer reading the buffer slides
 * the same way. */
static int32_t kv_ring_rows(const llmcpu_model* m, int32_t nb, int32_t n_ctx, int32_t li)
{
	const llmcpu_model_hparams* h = &m->hparams;
	const int64_t ring = ((int64_t)h->sliding_window + nb + LLMCPU_ATTN_BLOCK - 1) / LLMCPU_ATTN_BLOCK *
	                     LLMCPU_ATTN_BLOCK;
	if (!(h->sliding_window > 0 && ring < n_ctx))
	{
		return 0;
	}
	for (int32_t j = 0; j < h->n_layer; ++j)
	{
		if (!m->layers.p[j].sliding_window && m->layers.p[j].kv_layer == li)
		{
			return 0;
		}
	}
	return (int32_t)ring;
}

/* The K/V elements of one position in layer li. */
static size_t kv_dim_of(const llmcpu_model* m, int32_t li)
{
	return (size_t)m->layers.p[li].n_head_kv * (size_t)m->layers.p[li].head_dim;
}

/* The whole layout of a cache for `plan`, carved or measured as `lay` says; `c` receives the slices (and is left
 * without them when measuring). */
static void kv_build(const llmcpu_model* m, const llmcpu_model_kv_plan* plan, kv_layout* lay, llmcpu_model_kv_cache* c)
{
	const llmcpu_model_hparams* h = &m->hparams;
	const int32_t n_layer = h->n_layer;
	const bool carve = lay->arena != NULL;
	const int32_t n_ctx = plan->n_ctx;
	const int32_t nb = plan->n_batch;
	const size_t B = (size_t)nb;
	const size_t esize = plan->kv_bf16 ? 2 : 4;
	const size_t n_ctx_z = (size_t)n_ctx;
	const size_t n_blocks = (n_ctx_z + LLMCPU_ATTN_BLOCK - 1) / LLMCPU_ATTN_BLOCK + 1;

	/* The shapes of every layer, and the maxima over them. */
	int32_t max_q_dim = 0, max_kv_dim = 0, max_ff = 0, max_n_head = 1, max_ff_exp = 0;
	bool gated = false;
	size_t attn_slot = 0;
	size_t parts = 0;
	for (int32_t li = 0; li < n_layer; ++li)
	{
		const llmcpu_model_layer* L = &m->layers.p[li];
		const int32_t kv_dim = L->n_head_kv * L->head_dim;
		if (kv_dim > max_kv_dim)
		{
			max_kv_dim = kv_dim;
		}
		if (L->n_head * L->head_dim > max_q_dim)
		{
			max_q_dim = L->n_head * L->head_dim;
		}
		if (L->n_ff > max_ff)
		{
			max_ff = L->n_ff;
		}
		if (L->n_head > max_n_head)
		{
			max_n_head = L->n_head;
		}
		if (L->n_ff_exp > max_ff_exp)
		{
			max_ff_exp = L->n_ff_exp;
		}
		gated = gated || L->attn_gated;
		if (L->n_head > 0 && L->n_head_kv > 0 && L->head_dim > 0)
		{
			const size_t group = (size_t)(L->n_head / L->n_head_kv);
			const size_t slot = llmcpu_attn_slot_floats(group, (size_t)L->head_dim);
			if (slot > attn_slot)
			{
				attn_slot = slot;
			}
			const size_t p = llmcpu_attn_parts_floats((size_t)L->n_head_kv, group, (size_t)L->head_dim, n_blocks);
			if (p > parts)
			{
				parts = p;
			}
		}
	}

	/* The K/V buffers: one shared by every layer of a bidirectional model, else one per cache-owning layer. */
	size_t bytes = 0;
	c->max_rewind = INT32_MAX;
	c->kv_dim_per_layer = kv_i32(lay, (size_t)n_layer);
	c->kv_buf = kv_i32(lay, (size_t)n_layer);
	c->bufs.len = h->causal ? (size_t)n_layer : 1;
	c->bufs.p = (llmcpu_model_kv_buffer*)kv_take(lay, kv_mul(lay, c->bufs.len, sizeof(llmcpu_model_kv_buffer)));
	if (lay->failed)
	{
		return;
	}
	if (carve)
	{
		for (int32_t li = 0; li < n_layer; ++li)
		{
			c->kv_dim_per_layer.p[li] = (int32_t)kv_dim_of(m, li);
		}
		for (size_t i = 0; i < c->kv_buf.len; ++i)
		{
			c->kv_buf.p[i] = 0;
		}
	}
	if (!h->causal)
	{
		const size_t n = kv_mul(lay, kv_mul(lay, n_ctx_z, (size_t)max_kv_dim), esize);
		const dd_slice_u8 k = kv_u8(lay, n);
		const dd_slice_u8 v = kv_u8(lay, n);
		if (lay->failed)
		{
			return;
		}
		if (carve)
		{
			c->bufs.p[0].k = k;
			c->bufs.p[0].v = v;
			c->bufs.p[0].rows = n_ctx;
			c->bufs.p[0].window = 0;
		}
		bytes = 2 * n;
	}
	else
	{
		for (int32_t li = 0; li < n_layer; ++li)
		{
			const llmcpu_model_layer* L = &m->layers.p[li];
			if (carve)
			{
				c->kv_buf.p[li] = L->kv_layer;
			}
			if (L->kv_layer != li)
			{
				continue; /* a layer that reuses another's cache, or has none, owns no buffer */
			}
			const int32_t ring = kv_ring_rows(m, nb, n_ctx, li);
			const int32_t rows = ring != 0 ? ring : n_ctx;
			const int32_t window = ring != 0 ? h->sliding_window : 0;
			if (window != 0 && rows - window < c->max_rewind)
			{
				c->max_rewind = rows - window;
			}
			const size_t n = kv_mul(lay, kv_mul(lay, (size_t)rows, kv_dim_of(m, li)), esize);
			const dd_slice_u8 k = kv_u8(lay, n);
			const dd_slice_u8 v = kv_u8(lay, n);
			if (lay->failed)
			{
				return;
			}
			if (carve)
			{
				c->bufs.p[li].k = k;
				c->bufs.p[li].v = v;
				c->bufs.p[li].rows = rows;
				c->bufs.p[li].window = window;
			}
			bytes += 2 * n;
		}
	}

	/* Forward-pass scratch, sized to the maxima over the layers and n_batch tokens. */
	const size_t n_embd = (size_t)h->n_embd;
	const size_t ple_dim = h->ple_dim > 0 ? (size_t)h->ple_dim : 0;
	const size_t ple_total = ple_dim * (size_t)n_layer;
	const size_t v_dim = (size_t)h->ssm_n_v * (size_t)h->ssm_d_v;
	c->n_ctx = n_ctx;
	c->cur_pos = 0;
	c->kv_bf16 = plan->kv_bf16;
	c->kv_written = 0;
	c->kv_ext = NULL;
	c->saved_pos = -1;
	c->n_batch = nb;
	c->n_head_max = max_n_head;
	c->n_attn_slots = plan->n_slots;
	c->attn_slot = attn_slot;
	c->n_attn_blocks = (int32_t)n_blocks;

	c->sx = kv_f32(lay, B * n_embd);
	c->snormed = kv_f32(lay, B * n_embd);
	c->sq = kv_f32(lay, B * (size_t)max_q_dim);
	c->sk_cur = kv_f32(lay, B * (size_t)max_kv_dim);
	c->sv_cur = kv_f32(lay, B * (size_t)max_kv_dim);
	c->sattn = kv_f32(lay, B * (size_t)max_q_dim);
	c->sgate = kv_f32(lay, B * (size_t)max_ff);
	c->sup = kv_f32(lay, B * (size_t)max_ff);
	c->sscores = kv_f32(lay, kv_mul(lay, attn_slot, (size_t)plan->n_slots));
	c->sattn_part = kv_f32(lay, parts);
	c->sple_gate = kv_f32(lay, B * (ple_dim > 1 ? ple_dim : 1));
	c->sple_contrib = kv_f32(lay, B * n_embd);
	c->sple_inputs = kv_f32(lay, B * (ple_total > 1 ? ple_total : 1));
	c->sple_proj = kv_f32(lay, m->per_layer_token_embd != NULL ? B * (ple_total > 1 ? ple_total : 1) : 0);
	/* The int8 activations of a gemv, sized to the widest input there will ever be. */
	size_t max_cols = n_embd;
	if ((size_t)max_q_dim > max_cols)
	{
		max_cols = (size_t)max_q_dim;
	}
	if ((size_t)max_ff > max_cols)
	{
		max_cols = (size_t)max_ff;
	}
	if (ple_dim > max_cols)
	{
		max_cols = ple_dim;
	}
	if ((size_t)max_ff_exp > max_cols)
	{
		max_cols = (size_t)max_ff_exp;
	}
	if (v_dim > max_cols)
	{
		max_cols = v_dim;
	}
	if (2 * (size_t)h->n_embd_target > max_cols)
	{
		max_cols = 2 * (size_t)h->n_embd_target;
	}
	for (size_t i = 0; i < m->n_embd_proj; ++i)
	{
		if ((size_t)m->embd_proj[i]->ne[0] > max_cols)
		{
			max_cols = (size_t)m->embd_proj[i]->ne[0];
		}
	}
	if (max_cols < 32)
	{
		max_cols = 32;
	}
	c->squant = kv_f32(lay, B * llmcpu_quant_floats(max_cols));
	if (gated)
	{
		c->sq_gate = kv_f32(lay, B * 2 * (size_t)max_q_dim);
		c->sattn_gate = kv_f32(lay, B * (size_t)max_q_dim);
	}
	if (h->n_layer_rs > 0)
	{
		const size_t conv_dim = 2 * (size_t)h->ssm_n_k * (size_t)h->ssm_d_k + v_dim;
		const size_t hist = (size_t)h->ssm_d_conv - 1;
		const size_t n_conv = kv_mul(lay, kv_mul(lay, (size_t)h->n_layer_rs, hist), conv_dim);
		const size_t n_ssm = kv_mul(lay, kv_mul(lay, (size_t)h->n_layer_rs, v_dim), (size_t)h->ssm_d_k);
		c->conv_state = kv_f32(lay, n_conv);
		c->ssm_state = kv_f32(lay, n_ssm);
		c->conv_saved = kv_f32(lay, n_conv);
		c->ssm_saved = kv_f32(lay, n_ssm);
		bytes += 2 * (n_conv + n_ssm) * sizeof(float);
		c->sdn_conv = kv_f32(lay, (hist + B) * conv_dim);
		c->sdn_qkv = kv_f32(lay, B * conv_dim);
		c->sdn_z = kv_f32(lay, B * v_dim);
		c->sdn_gb = kv_f32(lay, B * 2 * (size_t)h->ssm_n_v);
		c->sdn_out = kv_f32(lay, B * v_dim);
	}
	if (max_ff_exp > 0)
	{
		const size_t k = (size_t)h->n_expert_used;
		c->smoe_in = kv_f32(lay, B * n_embd);
		c->smoe_out = kv_f32(lay, B * n_embd);
		c->smoe_rows = kv_f32(lay, B * n_embd);
		c->smoe_down = kv_f32(lay, B * n_embd);
		c->smoe_gate_up = kv_f32(lay, B * 2 * (size_t)max_ff_exp);
		c->smoe_probs = kv_f32(lay, B * (size_t)h->n_expert);
		c->smoe_weight = kv_f32(lay, B * k);
		c->smoe_expert = kv_i32(lay, B * k);
		c->smoe_pairs = kv_i32(lay, B);
	}
	if (h->n_embd_target > 0)
	{
		c->sdraft_in = kv_f32(lay, 2 * (size_t)h->n_embd_target);
		c->sdraft_logits = kv_f32(lay, (size_t)h->n_vocab);
	}
	c->bytes = bytes;
}

dd_status llmcpu_model_kv_plan_make(const llmcpu_model* m, int32_t n_ctx, int32_t n_batch, bool kv_f32,
                                    uint32_t n_threads, llmcpu_model_kv_plan* plan, dd_error* error)
{
	if (n_ctx <= 0)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, (dd_string)DD_STR("the context size must be positive"));
	}
	llmcpu_model_kv_plan p;
	p.n_ctx = n_ctx;
	p.n_batch = n_batch > 0 ? n_batch : 1;
	p.kv_bf16 = !kv_f32;
	p.n_slots = n_threads < 1u ? 1
	                           : (n_threads > (uint32_t)LLMCPU_MAX_THREADS ? LLMCPU_MAX_THREADS : (int32_t)n_threads);
	kv_layout lay = {NULL, 0, false};
	llmcpu_model_kv_cache scratch_cache;
	memset(&scratch_cache, 0, sizeof scratch_cache);
	kv_build(m, &p, &lay, &scratch_cache);
	if (lay.failed)
	{
		char text[128];
		snprintf(text, sizeof text, "out of memory allocating a %" PRId32 "-token context", n_ctx);
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr(text));
	}
	p.bytes = lay.need;
	*plan = p;
	return DD_OK;
}

dd_status llmcpu_model_kv_carve(const llmcpu_model* m, const llmcpu_model_kv_plan* plan, dd_arena* arena,
                                llmcpu_model_kv_cache* cache, dd_error* error)
{
	kv_layout lay = {arena, 0, false};
	llmcpu_model_kv_cache c;
	memset(&c, 0, sizeof c);
	kv_build(m, plan, &lay, &c);
	if (lay.failed)
	{
		char text[128];
		snprintf(text, sizeof text, "out of memory allocating a %" PRId32 "-token context", plan->n_ctx);
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr(text));
	}
	*cache = c;
	return DD_OK;
}

dd_status llmcpu_model_draft_link(const llmcpu_model* d, const llmcpu_model* t, llmcpu_model_kv_cache* tcache,
                                  llmcpu_model_kv_cache* dcache, dd_error* error)
{
	const llmcpu_model_hparams* dh = &d->hparams;
	const llmcpu_model_hparams* th = &t->hparams;
	char text[320];
	if (dh->n_embd_target <= 0)
	{
		snprintf(text, sizeof text, "%.*s is not an MTP drafter", clip_len(d->name), text_ptr(d->name));
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr(text));
	}
	if (th->arch_id != LLMCPU_ARCH_GEMMA4 || !th->causal || th->n_embd_target > 0 || dh->n_embd_target != th->n_embd ||
	    dh->n_vocab != th->n_vocab)
	{
		snprintf(text, sizeof text,
		         "the drafter %.*s was not made for %.*s (it drafts for a Gemma 4 model %" PRId32 " wide)",
		         clip_len(d->name), text_ptr(d->name), clip_len(t->name), text_ptr(t->name), dh->n_embd_target);
		return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr(text));
	}

	/* The drafter's sliding layers read the cache of the target's last sliding layer, and its global layers that of the
	 * last global layer. */
	int32_t last_swa = -1;
	int32_t last_global = -1;
	for (int32_t li = 0; li < th->n_layer; ++li)
	{
		if (t->layers.p[li].sliding_window)
		{
			last_swa = li;
		}
		else
		{
			last_global = li;
		}
	}
	for (int32_t li = 0; li < dh->n_layer; ++li)
	{
		const llmcpu_model_layer* L = &d->layers.p[li];
		const int32_t tl = L->sliding_window ? last_swa : last_global;
		if (tl < 0 || L->head_dim != t->layers.p[tl].head_dim || L->n_head_kv != t->layers.p[tl].n_head_kv ||
		    (L->sliding_window && dh->sliding_window != th->sliding_window))
		{
			snprintf(text, sizeof text, "the drafter %.*s does not match the attention of %.*s", clip_len(d->name),
			         text_ptr(d->name), clip_len(t->name), text_ptr(t->name));
			return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr(text));
		}
		dcache->kv_buf.p[li] = tcache->kv_buf.p[tl];
	}
	dcache->kv_ext = tcache;
	return DD_OK;
}

bool llmcpu_model_kv_rewind(llmcpu_model_kv_cache* cache, int32_t pos)
{
	if (pos < 0 || pos > cache->cur_pos)
	{
		return false;
	}
	if (pos > 0 && cache->kv_written - pos > cache->max_rewind)
	{
		return false;
	}
	cache->cur_pos = pos;
	return true;
}

bool llmcpu_model_is_recurrent(const llmcpu_model* m)
{
	return m->hparams.n_layer_rs > 0;
}

static void copy_f32(dd_slice_f32 dst, dd_slice_f32 src)
{
	LLMCPU_CHECK(dst.len == src.len);
	if (src.len != 0)
	{
		memcpy(dst.p, src.p, src.len * sizeof(float));
	}
}

void llmcpu_model_state_save(llmcpu_model_kv_cache* cache)
{
	if (cache->ssm_state.len == 0)
	{
		return;
	}
	copy_f32(cache->conv_saved, cache->conv_state);
	copy_f32(cache->ssm_saved, cache->ssm_state);
	cache->saved_pos = cache->cur_pos;
}

bool llmcpu_model_state_restore(llmcpu_model_kv_cache* cache)
{
	if (cache->ssm_state.len == 0 || cache->saved_pos < 0)
	{
		return false;
	}
	copy_f32(cache->conv_state, cache->conv_saved);
	copy_f32(cache->ssm_state, cache->ssm_saved);
	cache->cur_pos = cache->saved_pos;
	return true;
}
