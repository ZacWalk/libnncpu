/* llmcpu_jit_tests.c - the JIT: kernels emitted into a region of their own and called, the cache's kernels against
 * plain-C references, the cache's keys, the register-general encoders against hand-assembled bytes, and the host's
 * refusals. */

#include "llmcpu_tests.h"

#include "llmcpu_test_support.h"

#include "emitter_avx2.h"
#include "emitter_x64.h"
#include "jit_buffer.h"
#include "jit_ops.h"

#include <inttypes.h>
#include <math.h>
#include <string.h>

typedef void jit_emit_fn(llmcpu_x64_emitter* e);

/* The kernel at byte offset of a sealed region: the one conversion from code address to function in the tests. */
static llmcpu_kernel_fn kernel_at(dd_slice_u8 mem, size_t offset)
{
	uint8_t* code = mem.p + offset;
	llmcpu_kernel_fn fn;
	memcpy(&fn, &code, sizeof fn);
	return fn;
}

/* Emits one kernel into a region of its own and seals it, as the cache does: emit writes the code. Returns the kernel,
 * or null, with the test failed, when a step is refused. The caller frees the region. */
static llmcpu_kernel_fn jit_region_kernel(dd_test* t, llmcpu_jit_region* region, const llmcpu_host* host,
                                          jit_emit_fn* emit)
{
	dd_error error;
	size_t start = 0;
	dd_slice_u8 room;
	llmcpu_x64_emitter e;
	memset(&error, 0, sizeof error);
	if (!DD_EXPECT_OK(t, llmcpu_jit_region_alloc(region, host, LLMCPU_JIT_KERNEL_MAX, &error)) ||
	    !DD_EXPECT_OK(t, llmcpu_jit_region_room(region, &start, &room, &error)))
	{
		return NULL;
	}
	llmcpu_x64_emitter_init(&e, room);
	emit(&e);
	if (!DD_EXPECT(t, !e.overflow))
	{
		return NULL;
	}
	llmcpu_jit_region_claim(region, start, llmcpu_x64_emitter_len(&e));
	if (!DD_EXPECT_OK(t, llmcpu_jit_region_seal(region, &error)))
	{
		return NULL;
	}
	return kernel_at(region->mem, start);
}

static void emit_return_42(llmcpu_x64_emitter* e)
{
	llmcpu_x64_mov_r32_imm32(e, LLMCPU_GPR_RAX, 42);
	llmcpu_x64_ret(e);
}

static void emit_add_two_ints(llmcpu_x64_emitter* e)
{
	llmcpu_x64_emit_win64_arg_shuffle(e, 2); /* (a, b) */
	llmcpu_x64_lea_r32_base_index(e, LLMCPU_GPR_RAX, LLMCPU_GPR_RCX, LLMCPU_GPR_RDX);
	llmcpu_x64_ret(e);
}

typedef int32_t jit_int_fn(void);
typedef int32_t jit_add_fn(int32_t a, int32_t b);

static void test_jit_return_42(dd_test* t)
{
	llmcpu_test_host_state state;
	llmcpu_host host;
	llmcpu_jit_region region;
	llmcpu_kernel_fn fn;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	memset(&state, 0, sizeof state);
	memset(&region, 0, sizeof region);
	host = llmcpu_test_host(&state);
	fn = jit_region_kernel(t, &region, &host, emit_return_42);
	DD_EXPECT(t, fn != NULL && ((jit_int_fn*)fn)() == 42);
	llmcpu_jit_region_free(&region);
	DD_EXPECT(t, state.regions == 0 && state.seals == 1);
}

static void test_jit_add_two_ints(dd_test* t)
{
	llmcpu_test_host_state state;
	llmcpu_host host;
	llmcpu_jit_region region;
	llmcpu_kernel_fn fn;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	memset(&state, 0, sizeof state);
	memset(&region, 0, sizeof region);
	host = llmcpu_test_host(&state);
	fn = jit_region_kernel(t, &region, &host, emit_add_two_ints);
	if (fn != NULL)
	{
		jit_add_fn* add = (jit_add_fn*)fn;
		DD_EXPECT(t, add(2, 3) == 5 && add(-1, 1) == 0 && add(1000, 2345) == 3345);
	}
	llmcpu_jit_region_free(&region);
	DD_EXPECT(t, state.regions == 0);
}

/* A host that refuses executable memory, or refuses to seal it, fails the region with DD_NO_MEMORY or DD_REFUSED, and
 * nothing it handed out is kept. A host without executable memory cannot make a cache. */
static void test_jit_host_refusals(dd_test* t)
{
	llmcpu_test_host_state state;
	llmcpu_host host;
	llmcpu_jit_region region;
	llmcpu_jit_cache cache;
	dd_arena arena;
	dd_error error;
	size_t start = 0;
	dd_slice_u8 room;
	llmcpu_x64_emitter e;
	memset(&state, 0, sizeof state);
	memset(&region, 0, sizeof region);
	memset(&error, 0, sizeof error);
	host = llmcpu_test_host(&state);

	state.refuse_alloc = true;
	DD_EXPECT_STATUS(t, DD_NO_MEMORY, llmcpu_jit_region_alloc(&region, &host, LLMCPU_JIT_KERNEL_MAX, &error));
	DD_EXPECT(t, error.status == DD_NO_MEMORY && error.text[0] != '\0' && state.regions == 0);

	state.refuse_alloc = false;
	state.refuse_seal = true;
	if (DD_EXPECT_OK(t, llmcpu_jit_region_alloc(&region, &host, LLMCPU_JIT_KERNEL_MAX, &error)) &&
	    DD_EXPECT_OK(t, llmcpu_jit_region_room(&region, &start, &room, &error)))
	{
		llmcpu_x64_emitter_init(&e, room);
		llmcpu_x64_ret(&e);
		llmcpu_jit_region_claim(&region, start, llmcpu_x64_emitter_len(&e));
		DD_EXPECT_STATUS(t, DD_REFUSED, llmcpu_jit_region_seal(&region, &error));
		llmcpu_jit_region_free(&region);
	}
	DD_EXPECT(t, state.regions == 0 && state.seals == 1);

	host.exec_alloc = NULL;
	llmcpu_test_arena(t, &arena);
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, llmcpu_jit_cache_init(&cache, &host, 4, &arena, &error));
	dd_arena_free(&arena);
}

/* ---- dot_f32 and gemv_f32 ----------------------------------------------------------------------------------------- */

static float scalar_dot(dd_view_f32 a, dd_view_f32 b)
{
	double s = 0.0;
	for (size_t i = 0; i < a.len; ++i)
	{
		s += (double)a.p[i] * (double)b.p[i];
	}
	return (float)s;
}

static void test_jit_dot_f32(dd_test* t)
{
	static const size_t sizes[] = {8, 64, 768, 4096};
	llmcpu_test_kernels k;
	llmcpu_test_random r = llmcpu_test_random_make(0xC0FFEE);
	dd_error error;
	llmcpu_dot_f32_fn fn;
	memset(&error, 0, sizeof error);
	if (!llmcpu_test_cpu(t) || !llmcpu_test_kernels_open(t, &k, 1))
	{
		return;
	}
	if (DD_EXPECT_OK(t, llmcpu_jit_ensure(&k.cache, LLMCPU_JIT_DOT_F32, 0, 0, &error)) &&
	    DD_EXPECT_OK(t, llmcpu_jit_seal(&k.cache, &error)))
	{
		fn = (llmcpu_dot_f32_fn)llmcpu_jit_find(&k.cache, LLMCPU_JIT_DOT_F32, 0, 0);
		DD_EXPECT(t, fn != NULL);
		for (size_t s = 0; fn != NULL && s < 4; ++s)
		{
			const size_t n = sizes[s];
			const dd_slice_f32 a = llmcpu_test_floats(t, n);
			const dd_slice_f32 b = llmcpu_test_floats(t, n);
			if (a.len == n && b.len == n)
			{
				float got;
				float ref;
				llmcpu_test_fill(&r, a, -1.0f, 1.0f);
				llmcpu_test_fill(&r, b, -1.0f, 1.0f);
				got = fn(a.p, b.p, n);
				ref = scalar_dot(llmcpu_test_view(a), llmcpu_test_view(b));
				DD_EXPECT(t, llmcpu_test_close(got, ref, 1e-4f));
			}
			llmcpu_test_floats_free(t, a);
			llmcpu_test_floats_free(t, b);
		}
	}
	llmcpu_test_kernels_close(&k);
}

typedef struct jit_shape
{
	uint32_t rows;
	uint32_t cols;
} jit_shape;

static bool gemv_one(dd_test* t, const llmcpu_jit_cache* cache, jit_shape s, llmcpu_test_random* r)
{
	const size_t n = (size_t)s.rows * s.cols;
	const dd_slice_f32 w = llmcpu_test_floats(t, n);
	const dd_slice_f32 x = llmcpu_test_floats(t, s.cols);
	const dd_slice_f32 y = llmcpu_test_floats(t, s.rows);
	const llmcpu_gemv_f32_fn fn = (llmcpu_gemv_f32_fn)llmcpu_jit_find(cache, LLMCPU_JIT_GEMV_F32, s.rows, s.cols);
	bool ok = DD_EXPECT(t, fn != NULL && w.len == n && x.len == s.cols && y.len == s.rows);
	if (ok)
	{
		llmcpu_test_fill(r, w, -1.0f, 1.0f);
		llmcpu_test_fill(r, x, -1.0f, 1.0f);
		fn(w.p, x.p, y.p);
		for (uint32_t row = 0; ok && row < s.rows; ++row)
		{
			double acc = 0.0;
			for (uint32_t c = 0; c < s.cols; ++c)
			{
				acc += (double)w.p[(size_t)row * s.cols + c] * (double)x.p[c];
			}
			ok = DD_EXPECT(t, llmcpu_test_close(y.p[row], (float)acc, 1e-4f));
		}
	}
	llmcpu_test_floats_free(t, w);
	llmcpu_test_floats_free(t, x);
	llmcpu_test_floats_free(t, y);
	return ok;
}

static void test_jit_gemv_f32(dd_test* t)
{
	static const jit_shape shapes[] = {{1, 8}, {4, 64}, {16, 128}, {32, 768}};
	llmcpu_test_kernels k;
	llmcpu_test_random r = llmcpu_test_random_make(0xBEEF);
	dd_error error;
	bool ok = true;
	memset(&error, 0, sizeof error);
	if (!llmcpu_test_cpu(t) || !llmcpu_test_kernels_open(t, &k, 4))
	{
		return;
	}
	for (size_t i = 0; ok && i < 4; ++i)
	{
		ok = DD_EXPECT_OK(t, llmcpu_jit_ensure(&k.cache, LLMCPU_JIT_GEMV_F32, shapes[i].rows, shapes[i].cols, &error));
	}
	ok = ok && DD_EXPECT_OK(t, llmcpu_jit_seal(&k.cache, &error));
	for (size_t i = 0; ok && i < 4; ++i)
	{
		ok = gemv_one(t, &k.cache, shapes[i], &r);
	}
	llmcpu_test_kernels_close(&k);
}

static void test_jit_gemv_cache_reuse(dd_test* t)
{
	dd_arena scratch;
	llmcpu_jit_plan plan;
	llmcpu_test_kernels k;
	dd_error error;
	memset(&error, 0, sizeof error);
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	/* The plan counts distinct keys: each BF16 matrix has a kernel of its own shape, and two of one width share the
	 * four-row one. A quantized matrix takes none. */
	llmcpu_test_arena(t, &scratch);
	llmcpu_jit_plan_init(&plan, &scratch, 3);
	llmcpu_jit_plan_add(&plan, LLMCPU_TYPE_BF16, 16, 64);
	llmcpu_jit_plan_add(&plan, LLMCPU_TYPE_BF16, 32, 64);
	llmcpu_jit_plan_add(&plan, LLMCPU_TYPE_Q8_0, 16, 64);
	DD_EXPECT_EQ_U64(t, 3, llmcpu_jit_plan_count(&plan));
	dd_arena_free(&scratch);

	/* Ensuring a key the cache holds adds nothing, so two distinct keys fit a cache of two. */
	if (llmcpu_test_kernels_open(t, &k, 2))
	{
		if (DD_EXPECT_OK(t, llmcpu_jit_ensure(&k.cache, LLMCPU_JIT_GEMV_F32, 16, 64, &error)) &&
		    DD_EXPECT_OK(t, llmcpu_jit_ensure(&k.cache, LLMCPU_JIT_GEMV_F32, 16, 64, &error)) &&
		    DD_EXPECT_OK(t, llmcpu_jit_ensure(&k.cache, LLMCPU_JIT_GEMV_F32, 16, 128, &error)))
		{
			const llmcpu_kernel_fn a = llmcpu_jit_find(&k.cache, LLMCPU_JIT_GEMV_F32, 16, 64);
			const llmcpu_kernel_fn b = llmcpu_jit_find(&k.cache, LLMCPU_JIT_GEMV_F32, 16, 64);
			const llmcpu_kernel_fn c = llmcpu_jit_find(&k.cache, LLMCPU_JIT_GEMV_F32, 16, 128);
			DD_EXPECT(t, a != NULL && a == b && a != c);
			DD_EXPECT_EQ_U64(t, 2, k.cache.count);
			/* A third key does not fit, and a sealed cache takes no kernel. */
			DD_EXPECT_STATUS(t, DD_LIMIT, llmcpu_jit_ensure(&k.cache, LLMCPU_JIT_GEMV_F32, 8, 8, &error));
			DD_EXPECT_OK(t, llmcpu_jit_seal(&k.cache, &error));
			DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, llmcpu_jit_ensure(&k.cache, LLMCPU_JIT_GEMV_F32, 8, 8, &error));
		}
		llmcpu_test_kernels_close(&k);
	}
	DD_EXPECT(t, k.state.regions == 0);
}

/* An emitter writes nothing past its slice: what does not fit is dropped, and overflow stays set. */
static void test_emitter_overflow(dd_test* t)
{
	uint8_t buf[4];
	llmcpu_x64_emitter e;
	memset(buf, 0xAA, sizeof buf);
	llmcpu_x64_emitter_init(&e, dd_slice_u8_make(buf, 3));
	llmcpu_x64_mov_r32_imm32(&e, LLMCPU_GPR_RAX, 42); /* five bytes */
	llmcpu_x64_ret(&e);
	DD_EXPECT(t, e.overflow && llmcpu_x64_emitter_len(&e) <= 3 && buf[3] == 0xAA);
}

static const dd_test_case llmcpu_jit_cases[] = {
	{"jit_return_42", test_jit_return_42},         {"jit_add_two_ints", test_jit_add_two_ints},
	{"jit_host_refusals", test_jit_host_refusals}, {"jit_dot_f32", test_jit_dot_f32},
	{"jit_gemv_f32", test_jit_gemv_f32},           {"jit_gemv_cache_reuse", test_jit_gemv_cache_reuse},
	{"emitter_overflow", test_emitter_overflow},
};

const dd_test_suite llmcpu_jit_suite = {"llmcpu_jit", llmcpu_jit_cases,
                                        sizeof llmcpu_jit_cases / sizeof llmcpu_jit_cases[0]};
