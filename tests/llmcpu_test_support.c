/* llmcpu_test_support.c - the suites' shared helpers; see llmcpu_test_support.h. */

#include "llmcpu_test_support.h"

#include "model_forward.h"

#include <inttypes.h>
#include <math.h>
#include <string.h>

/* ---- the test host ------------------------------------------------------------------------------------------------ */

static dd_slice_u8 test_exec_alloc(void* ctx, size_t bytes)
{
	llmcpu_test_host_state* s = (llmcpu_test_host_state*)ctx;
	dd_slice_u8 code;
	if (s->refuse_alloc)
	{
		return dd_slice_u8_make(NULL, 0);
	}
	code = llmcpu_test_system_exec_alloc(NULL, bytes);
	if (code.p != NULL)
	{
		s->regions += 1;
	}
	return code;
}

static bool test_exec_seal(void* ctx, dd_slice_u8 code)
{
	llmcpu_test_host_state* s = (llmcpu_test_host_state*)ctx;
	s->seals += 1;
	return !s->refuse_seal && llmcpu_test_system_exec_seal(NULL, code);
}

static void test_exec_free(void* ctx, dd_slice_u8 code)
{
	llmcpu_test_host_state* s = (llmcpu_test_host_state*)ctx;
	s->regions -= 1;
	llmcpu_test_system_exec_free(NULL, code);
}

static void test_exec_flush(void* ctx, dd_view_u8 code)
{
	(void)ctx;
	llmcpu_test_system_exec_flush(NULL, code);
}

static uint64_t test_clock(void* ctx)
{
	(void)ctx;
	return llmcpu_test_system_clock(NULL);
}

static void test_log(void* ctx, llmcpu_log_level level, dd_string message)
{
	llmcpu_test_host_state* s = (llmcpu_test_host_state*)ctx;
	const size_t n = message.len < sizeof s->last_note - 1 ? message.len : sizeof s->last_note - 1;
	s->notes += 1;
	s->last_level = level;
	if (n != 0)
	{
		memcpy(s->last_note, message.p, n);
	}
	s->last_note[n] = '\0';
}

llmcpu_host llmcpu_test_host(llmcpu_test_host_state* state)
{
	llmcpu_host host;
	memset(&host, 0, sizeof host);
	host.exec_alloc = test_exec_alloc;
	host.exec_seal = test_exec_seal;
	host.exec_free = test_exec_free;
	host.exec_flush = test_exec_flush;
	host.monotonic_ns = test_clock;
	host.log = test_log;
	host.ctx = state;
	return host;
}

static void test_scrambled_run(void* ctx, size_t count, dd_task_fn* task, void* task_ctx)
{
	llmcpu_test_scramble* s = (llmcpu_test_scramble*)ctx;
	const uint32_t width = s->width > 0 ? s->width : 1u;
	for (size_t i = count; i > 0; --i)
	{
		task(task_ctx, i - 1, (uint32_t)((i - 1) % width));
	}
	s->runs += count;
}

dd_dispatch llmcpu_test_scrambled(llmcpu_test_scramble* scramble)
{
	dd_dispatch d;
	d.run = test_scrambled_run;
	d.ctx = scramble;
	d.width = scramble->width > 0 ? scramble->width : 1u;
	return d;
}

bool llmcpu_test_cpu(dd_test* t)
{
	if (!llmcpu_cpu_supported())
	{
		dd_test_skip(t, "this CPU lacks AVX2, FMA or F16C, which llmcpu needs");
		return false;
	}
	return true;
}

/* ---- numbers ------------------------------------------------------------------------------------------------------ */

llmcpu_test_random llmcpu_test_random_make(uint64_t seed)
{
	llmcpu_test_random r;
	r.state = seed;
	return r;
}

static uint64_t test_splitmix(llmcpu_test_random* r)
{
	uint64_t z = (r->state += UINT64_C(0x9e3779b97f4a7c15));
	z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
	z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
	return z ^ (z >> 31);
}

uint32_t llmcpu_test_next(llmcpu_test_random* r)
{
	return (uint32_t)(test_splitmix(r) >> 32);
}

float llmcpu_test_uniform(llmcpu_test_random* r, float lo, float hi)
{
	const float unit = (float)(llmcpu_test_next(r) >> 8) * (1.0f / 16777216.0f);
	return lo + (hi - lo) * unit;
}

float llmcpu_test_normal(llmcpu_test_random* r)
{
	/* Box and Muller, from two uniforms in (0, 1]. */
	const double u1 = ((double)(test_splitmix(r) >> 11) + 1.0) / 9007199254740992.0;
	const double u2 = (double)(test_splitmix(r) >> 11) / 9007199254740992.0;
	return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

void llmcpu_test_fill(llmcpu_test_random* r, dd_slice_f32 values, float lo, float hi)
{
	for (size_t i = 0; i < values.len; ++i)
	{
		values.p[i] = llmcpu_test_uniform(r, lo, hi);
	}
}

bool llmcpu_test_close(float a, float b, float rel_tol)
{
	const float diff = fabsf(a - b);
	const float scale = fmaxf(fabsf(a), fabsf(b));
	return diff <= rel_tol * fmaxf(scale, 1.0f);
}

/* ---- memory ------------------------------------------------------------------------------------------------------- */

dd_slice_u8 llmcpu_test_bytes(dd_test* t, size_t bytes)
{
	uint8_t* p;
	if (bytes == 0)
	{
		return dd_slice_u8_make(NULL, 0);
	}
	p = (uint8_t*)dd_alloc(t->alloc, bytes);
	if (!DD_EXPECT(t, p != NULL))
	{
		return dd_slice_u8_make(NULL, 0);
	}
	memset(p, 0, bytes);
	return dd_slice_u8_make(p, bytes);
}

void llmcpu_test_bytes_free(dd_test* t, dd_slice_u8 bytes)
{
	dd_free(t->alloc, bytes.p, bytes.len);
}

dd_slice_f32 llmcpu_test_floats(dd_test* t, size_t count)
{
	dd_slice_f32 values = {NULL, 0};
	size_t bytes = 0;
	dd_slice_u8 block;
	if (!DD_EXPECT(t, dd_mul_size(count, sizeof(float), &bytes)))
	{
		return values;
	}
	block = llmcpu_test_bytes(t, bytes);
	if (block.len == bytes && bytes != 0)
	{
		values.p = (float*)(void*)block.p;
		values.len = count;
	}
	return values;
}

void llmcpu_test_floats_free(dd_test* t, dd_slice_f32 values)
{
	dd_free(t->alloc, values.p, values.len * sizeof(float));
}

void llmcpu_test_arena(dd_test* t, dd_arena* arena)
{
	dd_arena_init_growable(arena, t->alloc, 0);
}

/* ---- weights and their kernels ------------------------------------------------------------------------------------ */

llmcpu_tensor llmcpu_test_matrix(llmcpu_type type, uint32_t rows, uint32_t cols, const void* data)
{
	llmcpu_tensor t;
	memset(&t, 0, sizeof t);
	t.type = type;
	t.n_dims = 2;
	t.ne[0] = (int32_t)cols;
	t.ne[1] = (int32_t)rows;
	t.ne[2] = 1;
	t.ne[3] = 1;
	t.nb[0] = type == LLMCPU_TYPE_F32 ? (size_t)4 : type == LLMCPU_TYPE_BF16 ? (size_t)2 : (size_t)1;
	for (size_t d = 1; d < LLMCPU_MAX_DIMS; ++d)
	{
		t.nb[d] = t.nb[d - 1] * (size_t)t.ne[d - 1];
	}
	t.data = data;
	return t;
}

bool llmcpu_test_kernels_open(dd_test* t, llmcpu_test_kernels* k, size_t capacity)
{
	dd_error error;
	memset(k, 0, sizeof *k);
	memset(&error, 0, sizeof error);
	k->host = llmcpu_test_host(&k->state);
	llmcpu_test_arena(t, &k->arena);
	if (!DD_EXPECT_OK(t, llmcpu_jit_cache_init(&k->cache, &k->host, capacity, &k->arena, &error)))
	{
		dd_test_note(t, error.text);
		dd_arena_free(&k->arena);
		return false;
	}
	k->open = true;
	return true;
}

static bool test_prepare(dd_test* t, llmcpu_test_kernels* k, llmcpu_tensor* w)
{
	dd_error error;
	memset(&error, 0, sizeof error);
	if (!DD_EXPECT_OK(t, llmcpu_jit_prepare_matrix(&k->cache, w->type, (uint32_t)w->ne[1], (uint32_t)w->ne[0],
	                                               w->kernel, &error)))
	{
		dd_test_note(t, error.text);
		return false;
	}
	return true;
}

bool llmcpu_test_kernels_build(dd_test* t, llmcpu_test_kernels* k, llmcpu_tensor* a, llmcpu_tensor* b)
{
	dd_arena scratch;
	llmcpu_jit_plan plan;
	size_t count;
	dd_error error;
	bool ok;
	memset(&error, 0, sizeof error);
	llmcpu_test_arena(t, &scratch);
	llmcpu_jit_plan_init(&plan, &scratch, 2);
	llmcpu_jit_plan_add(&plan, a->type, (uint32_t)a->ne[1], (uint32_t)a->ne[0]);
	if (b != NULL)
	{
		llmcpu_jit_plan_add(&plan, b->type, (uint32_t)b->ne[1], (uint32_t)b->ne[0]);
	}
	count = llmcpu_jit_plan_count(&plan);
	dd_arena_free(&scratch);
	ok = llmcpu_test_kernels_open(t, k, count) && test_prepare(t, k, a) && (b == NULL || test_prepare(t, k, b)) &&
	     DD_EXPECT_OK(t, llmcpu_jit_seal(&k->cache, &error));
	if (!ok)
	{
		llmcpu_test_kernels_close(k);
	}
	return ok;
}

void llmcpu_test_kernels_close(llmcpu_test_kernels* k)
{
	if (k->open)
	{
		llmcpu_jit_cache_free(&k->cache);
		dd_arena_free(&k->arena);
		k->open = false;
	}
}

dd_slice_u8 llmcpu_test_pack_q8(dd_test* t, dd_view_u8 qs, dd_view_u16 scales)
{
	const size_t scale_bytes = scales.len * sizeof(uint16_t);
	dd_slice_u8 out = llmcpu_test_bytes(t, qs.len + scale_bytes);
	if (out.len != 0)
	{
		memcpy(out.p, qs.p, qs.len);
		memcpy(out.p + qs.len, scales.p, scale_bytes);
	}
	return out;
}

dd_slice_u8 llmcpu_test_pack_q4(dd_test* t, dd_view_u8 qs, dd_view_u16 scales, dd_view_u16 biases)
{
	const size_t scale_bytes = scales.len * sizeof(uint16_t);
	dd_slice_u8 out = llmcpu_test_bytes(t, qs.len + 2 * scale_bytes);
	if (out.len != 0)
	{
		memcpy(out.p, qs.p, qs.len);
		memcpy(out.p + qs.len, scales.p, scale_bytes);
		memcpy(out.p + qs.len + scale_bytes, biases.p, biases.len * sizeof(uint16_t));
	}
	return out;
}

/* ---- GGUF files --------------------------------------------------------------------------------------------------- */

enum
{
	TEST_GGUF_STRING = 8,
	TEST_GGUF_ARRAY = 9
};

static void gguf_put(llmcpu_test_gguf* g, dd_view_u8 bytes)
{
	if (!g->failed && dd_memory_file_write_at(&g->kvs, g->kvs.len, bytes) != DD_OK)
	{
		g->failed = true;
	}
}

static void gguf_put_u32(llmcpu_test_gguf* g, uint32_t v)
{
	const uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
	gguf_put(g, dd_view_u8_make(b, 4));
}

static void gguf_put_u64(llmcpu_test_gguf* g, uint64_t v)
{
	gguf_put_u32(g, (uint32_t)v);
	gguf_put_u32(g, (uint32_t)(v >> 32));
}

static void gguf_put_string(llmcpu_test_gguf* g, dd_string s)
{
	gguf_put_u64(g, (uint64_t)s.len);
	gguf_put(g, dd_string_bytes(s));
}

static void gguf_key(llmcpu_test_gguf* g, const char* key, uint32_t type)
{
	gguf_put_string(g, dd_string_cstr(key));
	gguf_put_u32(g, type);
	g->n_kv += 1;
}

static void gguf_array(llmcpu_test_gguf* g, const char* key, uint32_t element_type, size_t count)
{
	gguf_key(g, key, TEST_GGUF_ARRAY);
	gguf_put_u32(g, element_type);
	gguf_put_u64(g, (uint64_t)count);
}

static uint32_t f32_bits(float value)
{
	uint32_t bits;
	memcpy(&bits, &value, sizeof bits);
	return bits;
}

void llmcpu_test_gguf_begin(dd_test* t, llmcpu_test_gguf* g)
{
	memset(g, 0, sizeof *g);
	g->t = t;
	llmcpu_test_arena(t, &g->arena);
	dd_memory_file_growable(&g->kvs, &g->arena);
}

void llmcpu_test_gguf_end(llmcpu_test_gguf* g)
{
	dd_arena_free(&g->arena);
	memset(g, 0, sizeof *g);
}

void llmcpu_test_gguf_raw(llmcpu_test_gguf* g, const char* key, uint32_t type, dd_view_u8 value)
{
	gguf_key(g, key, type);
	gguf_put(g, value);
}

void llmcpu_test_gguf_u32(llmcpu_test_gguf* g, const char* key, uint32_t value)
{
	gguf_key(g, key, 4);
	gguf_put_u32(g, value);
}

void llmcpu_test_gguf_f32(llmcpu_test_gguf* g, const char* key, float value)
{
	gguf_key(g, key, 6);
	gguf_put_u32(g, f32_bits(value));
}

void llmcpu_test_gguf_str(llmcpu_test_gguf* g, const char* key, const char* value)
{
	gguf_key(g, key, TEST_GGUF_STRING);
	gguf_put_string(g, dd_string_cstr(value));
}

void llmcpu_test_gguf_strs(llmcpu_test_gguf* g, const char* key, llmcpu_test_strings values)
{
	gguf_array(g, key, TEST_GGUF_STRING, values.len);
	for (size_t i = 0; i < values.len; ++i)
	{
		gguf_put_string(g, dd_string_cstr(values.p[i]));
	}
}

void llmcpu_test_gguf_i32s(llmcpu_test_gguf* g, const char* key, dd_view_i32 values)
{
	gguf_array(g, key, 5, values.len);
	for (size_t i = 0; i < values.len; ++i)
	{
		gguf_put_u32(g, (uint32_t)values.p[i]);
	}
}

void llmcpu_test_gguf_f32s(llmcpu_test_gguf* g, const char* key, dd_view_f32 values)
{
	gguf_array(g, key, 6, values.len);
	for (size_t i = 0; i < values.len; ++i)
	{
		gguf_put_u32(g, f32_bits(values.p[i]));
	}
}

void llmcpu_test_gguf_bools(llmcpu_test_gguf* g, const char* key, dd_view_u8 values)
{
	gguf_array(g, key, 7, values.len);
	gguf_put(g, values);
}

static llmcpu_test_tensor* gguf_new_tensor(llmcpu_test_gguf* g, const char* name)
{
	llmcpu_test_tensor* tensor;
	if (g->failed)
	{
		return NULL;
	}
	if (g->n_tensors == g->tensors_cap)
	{
		const size_t cap = g->tensors_cap != 0 ? 2 * g->tensors_cap : 16;
		llmcpu_test_tensor* grown = (llmcpu_test_tensor*)dd_arena_grow(&g->arena, g->tensors,
		                                                               g->tensors_cap * sizeof *grown,
		                                                               cap * sizeof *grown,
		                                                               _Alignof(llmcpu_test_tensor));
		if (grown == NULL)
		{
			g->failed = true;
			return NULL;
		}
		g->tensors = grown;
		g->tensors_cap = cap;
	}
	tensor = &g->tensors[g->n_tensors];
	memset(tensor, 0, sizeof *tensor);
	tensor->name = dd_arena_string(&g->arena, dd_string_cstr(name));
	if (g->arena.failed)
	{
		g->failed = true;
		return NULL;
	}
	g->n_tensors += 1;
	return tensor;
}

dd_slice_f32 llmcpu_test_gguf_tensor(llmcpu_test_gguf* g, const char* name, uint64_t ne0, uint64_t ne1)
{
	dd_slice_f32 data = {NULL, 0};
	const uint64_t rows = ne1 != 0 ? ne1 : 1;
	llmcpu_test_tensor* tensor = gguf_new_tensor(g, name);
	float* p;
	if (tensor == NULL || ne0 == 0 || ne0 > SIZE_MAX / rows)
	{
		g->failed = true;
		return data;
	}
	p = (float*)dd_arena_array(&g->arena, (size_t)(ne0 * rows), sizeof(float), 32);
	if (p == NULL)
	{
		g->failed = true;
		return data;
	}
	tensor->n_dims = ne1 != 0 ? 2u : 1u;
	tensor->ne[0] = ne0;
	tensor->ne[1] = rows;
	tensor->ne[2] = 1;
	tensor->ne[3] = 1;
	tensor->data = dd_view_u8_make((const uint8_t*)(void*)p, (size_t)(ne0 * rows) * sizeof(float));
	data.p = p;
	data.len = (size_t)(ne0 * rows);
	return data;
}

void llmcpu_test_gguf_tensor_typed(llmcpu_test_gguf* g, const char* name, uint32_t ggml_type, dd_view_u64 dims,
                                   size_t data_bytes)
{
	llmcpu_test_tensor* tensor = gguf_new_tensor(g, name);
	uint8_t* p;
	if (tensor == NULL || dims.len == 0 || dims.len > LLMCPU_MAX_DIMS || data_bytes == 0)
	{
		g->failed = true;
		return;
	}
	p = (uint8_t*)dd_arena_alloc(&g->arena, data_bytes, 32);
	if (p == NULL)
	{
		g->failed = true;
		return;
	}
	tensor->n_dims = (uint32_t)dims.len;
	tensor->ggml_type = ggml_type;
	for (size_t d = 0; d < LLMCPU_MAX_DIMS; ++d)
	{
		tensor->ne[d] = d < dims.len ? dims.p[d] : 1;
	}
	tensor->data = dd_view_u8_make(p, data_bytes);
}

void llmcpu_test_gguf_tensor_raw(llmcpu_test_gguf* g, const char* name, dd_view_u64 dims, size_t data_bytes)
{
	llmcpu_test_gguf_tensor_typed(g, name, 0, dims, data_bytes);
}

static size_t round_up_32(size_t n)
{
	return (n + 31) & ~(size_t)31;
}

dd_view_u8 llmcpu_test_gguf_bytes(llmcpu_test_gguf* g)
{
	size_t table_end = 24 + g->kvs.len;
	size_t total;
	size_t data_at;
	uint8_t* p;
	dd_writer w;
	if (g->failed)
	{
		return dd_view_u8_make(NULL, 0);
	}
	if (g->file.p != NULL)
	{
		return g->file;
	}
	for (size_t i = 0; i < g->n_tensors; ++i)
	{
		table_end += 8 + g->tensors[i].name.len + 4 + 8 * (size_t)g->tensors[i].n_dims + 4 + 8;
	}
	total = table_end;
	if (g->n_tensors != 0)
	{
		total = round_up_32(table_end);
		for (size_t i = 0; i < g->n_tensors; ++i)
		{
			total = round_up_32(total) + g->tensors[i].data.len;
		}
	}
	p = (uint8_t*)dd_arena_alloc(&g->arena, total, 64);
	if (p == NULL)
	{
		g->failed = true;
		return dd_view_u8_make(NULL, 0);
	}
	w = dd_writer_make(dd_slice_u8_make(p, total));
	dd_write_u32le(&w, UINT32_C(0x46554747));
	dd_write_u32le(&w, 3);
	dd_write_u64le(&w, (uint64_t)g->n_tensors);
	dd_write_u64le(&w, g->n_kv);
	dd_write_bytes(&w, dd_memory_file_bytes(&g->kvs));
	data_at = 0;
	for (size_t i = 0; i < g->n_tensors; ++i)
	{
		const llmcpu_test_tensor* tensor = &g->tensors[i];
		dd_write_u64le(&w, (uint64_t)tensor->name.len);
		dd_write_bytes(&w, dd_string_bytes(tensor->name));
		dd_write_u32le(&w, tensor->n_dims);
		for (size_t d = 0; d < tensor->n_dims; ++d)
		{
			dd_write_u64le(&w, tensor->ne[d]);
		}
		dd_write_u32le(&w, tensor->ggml_type);
		dd_write_u64le(&w, (uint64_t)data_at);
		data_at = round_up_32(data_at + tensor->data.len);
	}
	for (size_t i = 0; i < g->n_tensors; ++i)
	{
		w.pos = round_up_32(w.pos); /* the padding is zero: the block was zeroed */
		dd_write_bytes(&w, g->tensors[i].data);
	}
	if (w.failed || w.pos != total)
	{
		g->failed = true;
		return dd_view_u8_make(NULL, 0);
	}
	g->file = dd_view_u8_make(p, total);
	return g->file;
}

/* ---- vocabularies ------------------------------------------------------------------------------------------------- */

static void gguf_vocab(llmcpu_test_gguf* g, llmcpu_test_tokens tokens, llmcpu_test_pairs strings,
                       llmcpu_test_strings merges, uint32_t type_element)
{
	gguf_array(g, "tokenizer.ggml.tokens", TEST_GGUF_STRING, tokens.len);
	for (size_t i = 0; i < tokens.len; ++i)
	{
		gguf_put_string(g, dd_string_cstr(tokens.p[i].text));
	}
	gguf_array(g, "tokenizer.ggml.token_type", type_element, tokens.len);
	for (size_t i = 0; i < tokens.len; ++i)
	{
		gguf_put_u32(g, (uint32_t)tokens.p[i].type);
	}
	gguf_array(g, "tokenizer.ggml.scores", 6, tokens.len);
	for (size_t i = 0; i < tokens.len; ++i)
	{
		gguf_put_u32(g, f32_bits(-(float)i));
	}
	for (size_t i = 0; i < strings.len; ++i)
	{
		llmcpu_test_gguf_str(g, strings.p[i].key, strings.p[i].value);
	}
	if (merges.len != 0)
	{
		llmcpu_test_gguf_strs(g, "tokenizer.ggml.merges", merges);
	}
}

void llmcpu_test_gguf_vocab(llmcpu_test_gguf* g, llmcpu_test_tokens tokens, llmcpu_test_pairs strings,
                            llmcpu_test_strings merges)
{
	gguf_vocab(g, tokens, strings, merges, 5); /* INT32 */
}

void llmcpu_test_gguf_vocab_uint32_types(llmcpu_test_gguf* g, llmcpu_test_tokens tokens, llmcpu_test_pairs strings,
                                         llmcpu_test_strings merges)
{
	gguf_vocab(g, tokens, strings, merges, 4); /* UINT32 */
}

void llmcpu_test_vocab_begin(dd_test* t, llmcpu_test_vocab* v)
{
	memset(v, 0, sizeof *v);
	v->t = t;
	llmcpu_test_gguf_begin(t, &v->file);
	llmcpu_test_arena(t, &v->arena);
}

bool llmcpu_test_vocab_load(llmcpu_test_vocab* v)
{
	dd_error error;
	size_t index_bytes = 0;
	const dd_view_u8 file = llmcpu_test_gguf_bytes(&v->file);
	memset(&error, 0, sizeof error);
	if (!DD_EXPECT(v->t, file.len != 0) || !DD_EXPECT_OK(v->t, llmcpu_gguf_measure(file, &index_bytes, &error)) ||
	    !DD_EXPECT_OK(v->t, llmcpu_gguf_parse(file, &v->arena, &v->g, &error)) ||
	    !DD_EXPECT_OK(v->t, llmcpu_tokenizer_init(&v->arena, &v->g, &v->tok, &error)))
	{
		dd_test_note(v->t, error.text);
		return false;
	}
	v->ready = true;
	return true;
}

void llmcpu_test_vocab_end(llmcpu_test_vocab* v)
{
	dd_arena_free(&v->arena);
	llmcpu_test_gguf_end(&v->file);
	v->ready = false;
}

size_t llmcpu_test_vocab_encode(llmcpu_test_vocab* v, const char* text, bool add_bos, llmcpu_slice_token out)
{
	dd_arena scratch;
	dd_error error;
	size_t n = 0;
	dd_status st;
	memset(&error, 0, sizeof error);
	llmcpu_test_arena(v->t, &scratch);
	st = llmcpu_tokenizer_encode(&v->tok, dd_string_cstr(text), add_bos, out, &n, &scratch, &error);
	dd_arena_free(&scratch);
	if (!DD_EXPECT_OK(v->t, st))
	{
		dd_test_note(v->t, error.text);
		return SIZE_MAX;
	}
	return n;
}

bool llmcpu_test_is_text(dd_string s, const char* text)
{
	return dd_string_eq(s, dd_string_cstr(text));
}

/* ---- synthetic models --------------------------------------------------------------------------------------------- */

const llmcpu_token llmcpu_test_tiny_tokens[11] = {3, 7, 1, 29, 5, 12, 0, 18, 26, 9, 4};

llmcpu_token llmcpu_test_tiny_token(int32_t i)
{
	return llmcpu_test_tiny_tokens[(i * 7 + i / 11) % 11];
}

static const char* const tiny_vocab_tokens[LLMCPU_TEST_TINY_VOCAB] = {
	"a",
	"b",
	"c",
	"d",
	"e",
	"f",
	"g",
	"h",
	"i",
	"j",
	"k",
	"l",
	"m",
	"n",
	"o",
	"p",
	"q",
	"r",
	"s",
	"t",
	"u",
	"v",
	"w",
	"x",
	"y",
	"z",
	"ab",
	"cd",
	"<|im_start|>",
	"<|im_end|>",
};

static const char* const tiny_merges[] = {"a b", "c d"};

static void tiny_vocab(llmcpu_test_gguf* g, const char* pre)
{
	int32_t types[LLMCPU_TEST_TINY_VOCAB];
	const llmcpu_test_strings tokens = {tiny_vocab_tokens, LLMCPU_TEST_TINY_VOCAB};
	const llmcpu_test_strings merges = {tiny_merges, 2};
	dd_view_i32 type_view;
	for (size_t i = 0; i < LLMCPU_TEST_TINY_VOCAB; ++i)
	{
		types[i] = i < 28 ? 1 : 3;
	}
	type_view.p = types;
	type_view.len = LLMCPU_TEST_TINY_VOCAB;
	llmcpu_test_gguf_str(g, "tokenizer.ggml.model", "gpt2");
	llmcpu_test_gguf_str(g, "tokenizer.ggml.pre", pre);
	llmcpu_test_gguf_strs(g, "tokenizer.ggml.tokens", tokens);
	llmcpu_test_gguf_i32s(g, "tokenizer.ggml.token_type", type_view);
	llmcpu_test_gguf_strs(g, "tokenizer.ggml.merges", merges);
}

/* Random weights of deviation scale. */
static void tiny_random(llmcpu_test_gguf* g, llmcpu_test_random* r, const char* name, uint64_t ne0, uint64_t ne1,
                        float scale)
{
	const dd_slice_f32 data = llmcpu_test_gguf_tensor(g, name, ne0, ne1);
	for (size_t i = 0; i < data.len; ++i)
	{
		data.p[i] = llmcpu_test_normal(r) * scale;
	}
}

/* A norm's gains, near 1. */
static void tiny_gamma(llmcpu_test_gguf* g, llmcpu_test_random* r, const char* name, uint64_t n)
{
	const dd_slice_f32 data = llmcpu_test_gguf_tensor(g, name, n, 0);
	for (size_t i = 0; i < data.len; ++i)
	{
		data.p[i] = 1.0f + 0.1f * llmcpu_test_normal(r);
	}
}

/* A layer's tensor name, "blk.<layer>.<what>", formatted into a buffer of the caller's. */
typedef struct tiny_name_buf
{
	char text[64];
} tiny_name_buf;

static const char* tiny_name(tiny_name_buf* buffer, int32_t layer, const char* what)
{
	(void)snprintf(buffer->text, sizeof buffer->text, "blk.%" PRId32 ".%s", layer, what);
	return buffer->text;
}

/* A stack of n_expert matrices, [ne0, ne1, n_expert]. */
static void tiny_experts(llmcpu_test_gguf* g, llmcpu_test_random* r, const char* name, uint64_t ne0, uint64_t ne1,
                         uint64_t n_expert, float scale)
{
	tiny_random(g, r, name, ne0, ne1 * n_expert, scale);
	if (!g->failed)
	{
		llmcpu_test_tensor* tensor = &g->tensors[g->n_tensors - 1];
		tensor->n_dims = 3;
		tensor->ne[1] = ne1;
		tensor->ne[2] = n_expert;
	}
}

/* qwen35.<what> or qwen35moe.<what>, formatted into a buffer of the caller's. */
static const char* tiny_key(tiny_name_buf* buffer, bool moe, const char* what)
{
	(void)snprintf(buffer->text, sizeof buffer->text, "%s.%s", moe ? "qwen35moe" : "qwen35", what);
	return buffer->text;
}

static void tiny_qwen35(llmcpu_test_gguf* g, uint32_t conv_kernel, bool moe, const char* extra)
{
	enum
	{
		Q35_N_EMBD = LLMCPU_TEST_TINY_EMBD,
		Q35_N_FF = 96,
		Q35_N_LAYER = 4,
		Q35_HEAD_DIM = 32,
		Q35_N_HEAD = 2,
		Q35_N_KV = 1,
		Q35_D_K = 32,
		Q35_N_K = 2,
		Q35_N_V = 4,
		Q35_V_DIM = Q35_N_V * Q35_D_K,
		Q35_CONV_DIM = 2 * Q35_N_K * Q35_D_K + Q35_V_DIM
	};
	static const uint8_t recurrent[5] = {1, 1, 1, 0, 0};
	llmcpu_test_random r = llmcpu_test_random_make(35);
	tiny_name_buf name;
	llmcpu_test_gguf_str(g, "general.architecture", moe ? "qwen35moe" : "qwen35");
	llmcpu_test_gguf_u32(g, tiny_key(&name, moe, "block_count"), Q35_N_LAYER + 1);
	llmcpu_test_gguf_u32(g, tiny_key(&name, moe, "nextn_predict_layers"), 1);
	llmcpu_test_gguf_u32(g, tiny_key(&name, moe, "context_length"), 256);
	llmcpu_test_gguf_u32(g, tiny_key(&name, moe, "embedding_length"), Q35_N_EMBD);
	llmcpu_test_gguf_u32(g, tiny_key(&name, moe, "feed_forward_length"), Q35_N_FF);
	llmcpu_test_gguf_u32(g, tiny_key(&name, moe, "attention.head_count"), Q35_N_HEAD);
	llmcpu_test_gguf_u32(g, tiny_key(&name, moe, "attention.head_count_kv"), Q35_N_KV);
	llmcpu_test_gguf_u32(g, tiny_key(&name, moe, "attention.key_length"), Q35_HEAD_DIM);
	llmcpu_test_gguf_f32(g, tiny_key(&name, moe, "attention.layer_norm_rms_epsilon"), 1e-6f);
	llmcpu_test_gguf_f32(g, tiny_key(&name, moe, "rope.freq_base"), 10000.0f);
	llmcpu_test_gguf_u32(g, tiny_key(&name, moe, "rope.dimension_count"), 16);
	llmcpu_test_gguf_u32(g, tiny_key(&name, moe, "ssm.conv_kernel"), conv_kernel);
	llmcpu_test_gguf_u32(g, tiny_key(&name, moe, "ssm.state_size"), Q35_D_K);
	llmcpu_test_gguf_u32(g, tiny_key(&name, moe, "ssm.group_count"), Q35_N_K);
	llmcpu_test_gguf_u32(g, tiny_key(&name, moe, "ssm.time_step_rank"), Q35_N_V);
	llmcpu_test_gguf_u32(g, tiny_key(&name, moe, "ssm.inner_size"), Q35_V_DIM);
	llmcpu_test_gguf_bools(g, tiny_key(&name, moe, "attention.recurrent_layers"), dd_view_u8_make(recurrent, 5));
	if (moe)
	{
		llmcpu_test_gguf_u32(g, tiny_key(&name, moe, "expert_count"), LLMCPU_TEST_TINY_EXPERTS);
		llmcpu_test_gguf_u32(g, tiny_key(&name, moe, "expert_used_count"), LLMCPU_TEST_TINY_EXPERTS_USED);
	}
	tiny_vocab(g, "qwen35");

	tiny_random(g, &r, "token_embd.weight", Q35_N_EMBD, LLMCPU_TEST_TINY_VOCAB, 0.5f);
	tiny_gamma(g, &r, "output_norm.weight", Q35_N_EMBD);
	for (int32_t li = 0; li < Q35_N_LAYER; ++li)
	{
		tiny_gamma(g, &r, tiny_name(&name, li, "attn_norm.weight"), Q35_N_EMBD);
		tiny_gamma(g, &r, tiny_name(&name, li, "post_attention_norm.weight"), Q35_N_EMBD);
		tiny_random(g, &r, tiny_name(&name, li, moe ? "ffn_gate_shexp.weight" : "ffn_gate.weight"), Q35_N_EMBD,
		            Q35_N_FF, 0.15f);
		tiny_random(g, &r, tiny_name(&name, li, moe ? "ffn_up_shexp.weight" : "ffn_up.weight"), Q35_N_EMBD, Q35_N_FF,
		            0.15f);
		tiny_random(g, &r, tiny_name(&name, li, moe ? "ffn_down_shexp.weight" : "ffn_down.weight"), Q35_N_FF,
		            Q35_N_EMBD, 0.1f);
		if (moe)
		{
			const uint64_t n_expert = LLMCPU_TEST_TINY_EXPERTS;
			const uint64_t n_ff_exp = LLMCPU_TEST_TINY_EXPERT_FF;
			tiny_random(g, &r, tiny_name(&name, li, "ffn_gate_inp.weight"), Q35_N_EMBD, n_expert, 0.2f);
			tiny_random(g, &r, tiny_name(&name, li, "ffn_gate_inp_shexp.weight"), Q35_N_EMBD, 0, 0.2f);
			tiny_experts(g, &r, tiny_name(&name, li, "ffn_gate_exps.weight"), Q35_N_EMBD, n_ff_exp, n_expert, 0.3f);
			tiny_experts(g, &r, tiny_name(&name, li, "ffn_up_exps.weight"), Q35_N_EMBD, n_ff_exp, n_expert, 0.3f);
			tiny_experts(g, &r, tiny_name(&name, li, "ffn_down_exps.weight"), n_ff_exp, Q35_N_EMBD, n_expert, 0.2f);
		}
		if (li < 3)
		{
			const dd_slice_f32 a = llmcpu_test_gguf_tensor(g, tiny_name(&name, li, "ssm_a"), Q35_N_V, 0);
			for (size_t i = 0; i < a.len; ++i)
			{
				a.p[i] = -expf(0.5f * llmcpu_test_normal(&r));
			}
			tiny_random(g, &r, tiny_name(&name, li, "attn_qkv.weight"), Q35_N_EMBD, Q35_CONV_DIM, 0.15f);
			tiny_random(g, &r, tiny_name(&name, li, "attn_gate.weight"), Q35_N_EMBD, Q35_V_DIM, 0.15f);
			tiny_random(g, &r, tiny_name(&name, li, "ssm_alpha.weight"), Q35_N_EMBD, Q35_N_V, 0.1f);
			tiny_random(g, &r, tiny_name(&name, li, "ssm_beta.weight"), Q35_N_EMBD, Q35_N_V, 0.1f);
			tiny_random(g, &r, tiny_name(&name, li, "ssm_conv1d.weight"), conv_kernel, Q35_CONV_DIM, 0.4f);
			tiny_random(g, &r, tiny_name(&name, li, "ssm_dt.bias"), Q35_N_V, 0, 0.5f);
			tiny_gamma(g, &r, tiny_name(&name, li, "ssm_norm.weight"), Q35_D_K);
			tiny_random(g, &r, tiny_name(&name, li, "ssm_out.weight"), Q35_V_DIM, Q35_N_EMBD, 0.1f);
		}
		else
		{
			tiny_random(g, &r, tiny_name(&name, li, "attn_q.weight"), Q35_N_EMBD, 2 * Q35_N_HEAD * Q35_HEAD_DIM, 0.15f);
			tiny_random(g, &r, tiny_name(&name, li, "attn_k.weight"), Q35_N_EMBD, Q35_N_KV * Q35_HEAD_DIM, 0.15f);
			tiny_random(g, &r, tiny_name(&name, li, "attn_v.weight"), Q35_N_EMBD, Q35_N_KV * Q35_HEAD_DIM, 0.15f);
			tiny_gamma(g, &r, tiny_name(&name, li, "attn_q_norm.weight"), Q35_HEAD_DIM);
			tiny_gamma(g, &r, tiny_name(&name, li, "attn_k_norm.weight"), Q35_HEAD_DIM);
			tiny_random(g, &r, tiny_name(&name, li, "attn_output.weight"), Q35_N_HEAD * Q35_HEAD_DIM, Q35_N_EMBD, 0.1f);
		}
	}
	tiny_random(g, &r, "blk.4.nextn.eh_proj.weight", 2 * Q35_N_EMBD, Q35_N_EMBD, 0.1f);
	if (extra != NULL)
	{
		const dd_slice_f32 one = llmcpu_test_gguf_tensor(g, extra, 1, 0);
		if (one.len == 1)
		{
			one.p[0] = 1.0f;
		}
	}
}

void llmcpu_test_gguf_tiny_qwen35(llmcpu_test_gguf* g, uint32_t conv_kernel, const char* extra)
{
	tiny_qwen35(g, conv_kernel, false, extra);
}

void llmcpu_test_gguf_tiny_qwen35moe(llmcpu_test_gguf* g)
{
	tiny_qwen35(g, 4, true, NULL);
}

static void tiny_qwen3(llmcpu_test_gguf* g, int32_t window, uint32_t n_ff)
{
	enum
	{
		Q3_N_EMBD = LLMCPU_TEST_TINY_EMBD,
		Q3_N_LAYER = 2,
		Q3_HEAD_DIM = 32,
		Q3_N_HEAD = 4,
		Q3_N_KV = 2
	};
	static const uint8_t pattern[2] = {1, 0};
	llmcpu_test_random r = llmcpu_test_random_make(3);
	tiny_name_buf name;
	llmcpu_test_gguf_str(g, "general.architecture", "qwen3");
	llmcpu_test_gguf_u32(g, "qwen3.block_count", Q3_N_LAYER);
	llmcpu_test_gguf_u32(g, "qwen3.context_length", 4096);
	llmcpu_test_gguf_u32(g, "qwen3.embedding_length", Q3_N_EMBD);
	llmcpu_test_gguf_u32(g, "qwen3.feed_forward_length", n_ff);
	llmcpu_test_gguf_u32(g, "qwen3.attention.head_count", Q3_N_HEAD);
	llmcpu_test_gguf_u32(g, "qwen3.attention.head_count_kv", Q3_N_KV);
	llmcpu_test_gguf_u32(g, "qwen3.attention.key_length", Q3_HEAD_DIM);
	llmcpu_test_gguf_f32(g, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
	llmcpu_test_gguf_f32(g, "qwen3.rope.freq_base", 10000.0f);
	llmcpu_test_gguf_u32(g, "qwen3.attention.sliding_window", (uint32_t)window);
	llmcpu_test_gguf_bools(g, "qwen3.attention.sliding_window_pattern", dd_view_u8_make(pattern, 2));
	tiny_vocab(g, "qwen2");

	tiny_random(g, &r, "token_embd.weight", Q3_N_EMBD, LLMCPU_TEST_TINY_VOCAB, 0.5f);
	tiny_gamma(g, &r, "output_norm.weight", Q3_N_EMBD);
	for (int32_t li = 0; li < Q3_N_LAYER; ++li)
	{
		tiny_gamma(g, &r, tiny_name(&name, li, "attn_norm.weight"), Q3_N_EMBD);
		tiny_gamma(g, &r, tiny_name(&name, li, "ffn_norm.weight"), Q3_N_EMBD);
		tiny_random(g, &r, tiny_name(&name, li, "ffn_gate.weight"), Q3_N_EMBD, n_ff, 0.15f);
		tiny_random(g, &r, tiny_name(&name, li, "ffn_up.weight"), Q3_N_EMBD, n_ff, 0.15f);
		tiny_random(g, &r, tiny_name(&name, li, "ffn_down.weight"), n_ff, Q3_N_EMBD, 0.1f);
		tiny_random(g, &r, tiny_name(&name, li, "attn_q.weight"), Q3_N_EMBD, Q3_N_HEAD * Q3_HEAD_DIM, 0.3f);
		tiny_random(g, &r, tiny_name(&name, li, "attn_k.weight"), Q3_N_EMBD, Q3_N_KV * Q3_HEAD_DIM, 0.3f);
		tiny_random(g, &r, tiny_name(&name, li, "attn_v.weight"), Q3_N_EMBD, Q3_N_KV * Q3_HEAD_DIM, 0.3f);
		tiny_gamma(g, &r, tiny_name(&name, li, "attn_q_norm.weight"), Q3_HEAD_DIM);
		tiny_gamma(g, &r, tiny_name(&name, li, "attn_k_norm.weight"), Q3_HEAD_DIM);
		tiny_random(g, &r, tiny_name(&name, li, "attn_output.weight"), Q3_N_HEAD * Q3_HEAD_DIM, Q3_N_EMBD, 0.1f);
	}
}

void llmcpu_test_gguf_tiny_qwen3(llmcpu_test_gguf* g, int32_t window)
{
	tiny_qwen3(g, window, 96);
}

void llmcpu_test_gguf_tiny_qwen3_ff(llmcpu_test_gguf* g, uint32_t n_ff)
{
	tiny_qwen3(g, 0, n_ff);
}

void llmcpu_test_model_begin(dd_test* t, llmcpu_test_model* m, uint32_t threads)
{
	memset(m, 0, sizeof *m);
	m->t = t;
	llmcpu_test_gguf_begin(t, &m->file);
	llmcpu_test_arena(t, &m->scratch);
	m->pool.width = threads > 0 ? threads : 1u;
}

dd_status llmcpu_test_model_make(llmcpu_test_model* m, llmcpu_weight_format weights, dd_error* error)
{
	llmcpu_model_config config = llmcpu_model_default_config();
	config.file = llmcpu_test_gguf_bytes(&m->file);
	config.weights = weights;
	config.host = llmcpu_test_host(&m->state);
	if (m->pool.width > 1)
	{
		config.dispatch = llmcpu_test_threads(&m->pool);
	}
	return llmcpu_model_create(&config, m->t->alloc, &m->scratch, &m->model, error);
}

void llmcpu_test_model_end(llmcpu_test_model* m)
{
	llmcpu_model_destroy(m->model, m->t->alloc);
	m->model = NULL;
	DD_EXPECT(m->t, m->state.regions == 0);
	dd_arena_free(&m->scratch);
	llmcpu_test_gguf_end(&m->file);
}

bool llmcpu_test_kv_make(dd_test* t, const llmcpu_model* m, int32_t n_ctx, int32_t n_batch, bool kv_f32,
                         llmcpu_test_kv* kv)
{
	llmcpu_model_kv_plan plan;
	dd_error error;
	memset(kv, 0, sizeof *kv);
	memset(&error, 0, sizeof error);
	llmcpu_test_arena(t, &kv->arena);
	if (!DD_EXPECT_OK(t, llmcpu_model_kv_plan_make(m, n_ctx, n_batch, kv_f32, llmcpu_threads(&m->dispatch), &plan,
	                                               &error)) ||
	    !DD_EXPECT_OK(t, llmcpu_model_kv_carve(m, &plan, &kv->arena, &kv->cache, &error)))
	{
		dd_test_note(t, error.text);
		return false;
	}
	kv->ready = true;
	return true;
}

void llmcpu_test_kv_end(llmcpu_test_kv* kv)
{
	dd_arena_free(&kv->arena);
	kv->ready = false;
}

bool llmcpu_test_forward(const llmcpu_model* m, llmcpu_model_kv_cache* cache, llmcpu_view_token tokens, int32_t pos)
{
	dd_error error;
	memset(&error, 0, sizeof error);
	return llmcpu_model_forward(m, cache, tokens, pos, &error) == DD_OK;
}
