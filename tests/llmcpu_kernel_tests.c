/* llmcpu_kernel_tests.c - the kernels of nn_ops.h and nn_ops_attn.h, and the forward pass's small helpers, against
 * plain-C references: the SIMD kernels and the JIT gemvs each against a scalar twin, the quantizers by their round
 * trips, the dequantizers on blocks built by hand, and the batched and threaded paths against the single ones, bit for
 * bit. */

#include "llmcpu_tests.h"

#include "llmcpu_test_support.h"

#include "model_forward.h"
#include "nn_ops.h"
#include "nn_ops_attn.h"

#include <math.h>
#include <string.h>

static bool same_bits(const float* a, const float* b, size_t n)
{
	return n == 0 || memcmp(a, b, n * sizeof(float)) == 0;
}

/* ---- elementwise, reductions and norms ---------------------------------------------------------------------------- */

static float ref_gelu(float v)
{
	const float sqrt_2_over_pi = 0.79788456080286535f;
	const float a = 0.044715f;
	const float u = sqrt_2_over_pi * (v + a * v * v * v);
	return 0.5f * v * (1.0f + tanhf(u));
}

static void test_gelu_f32(dd_test* t)
{
	static const float spot[] = {0.0f, 1.0f, -1.0f, 3.0f, -3.0f};
	float x[1024];
	float y[1024];
	float out[5];
	llmcpu_test_random r = llmcpu_test_random_make(0xDEAD);
	bool ok = true;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_fill(&r, (dd_slice_f32){x, 1024}, -5.0f, 5.0f);
	llmcpu_gelu_f32((dd_slice_f32){y, 1024}, (dd_view_f32){x, 1024});
	for (size_t i = 0; ok && i < 1024; ++i)
	{
		ok = DD_EXPECT(t, llmcpu_test_close(y[i], ref_gelu(x[i]), 5e-4f));
	}
	llmcpu_gelu_f32((dd_slice_f32){out, 5}, (dd_view_f32){spot, 5});
	DD_EXPECT(t, llmcpu_test_close(out[0], 0.0f, 1e-6f));
	DD_EXPECT(t, llmcpu_test_close(out[1], 0.841192f, 1e-4f));
	DD_EXPECT(t, llmcpu_test_close(out[2], -0.158808f, 1e-4f));
}

static void test_softmax_f32(dd_test* t)
{
	float p[4] = {1.0f, 2.0f, 3.0f, 4.0f};
	float q[5] = {0.5f, -INFINITY, 1.5f, -INFINITY, 2.5f};
	float w[16];
	float v[1024];
	double e[4];
	double s = 0.0;
	double sum = 0.0;
	bool masked = true;
	bool non_negative = true;
	llmcpu_test_random r = llmcpu_test_random_make(0xC0FFEE);
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_softmax_f32_inplace((dd_slice_f32){p, 4});
	for (size_t i = 0; i < 4; ++i)
	{
		e[i] = (double)expf((float)(i + 1) - 4.0f);
		s += e[i];
	}
	for (size_t i = 0; i < 4; ++i)
	{
		DD_EXPECT(t, llmcpu_test_close(p[i], (float)(e[i] / s), 1e-6f));
	}

	/* -INFINITY masks: those entries become 0 and the rest sum to 1, still in order. */
	llmcpu_softmax_f32_inplace((dd_slice_f32){q, 5});
	DD_EXPECT(t, q[1] == 0.0f && q[3] == 0.0f);
	DD_EXPECT(t, llmcpu_test_close(q[0] + q[1] + q[2] + q[3] + q[4], 1.0f, 1e-6f));
	DD_EXPECT(t, q[0] < q[2] && q[2] < q[4]);

	/* The same, long enough for the AVX2 path. */
	for (size_t i = 0; i < 16; ++i)
	{
		w[i] = i % 3 == 0 ? -INFINITY : (float)i;
	}
	llmcpu_softmax_f32_inplace((dd_slice_f32){w, 16});
	s = 0.0;
	for (size_t i = 0; i < 16; ++i)
	{
		masked = masked && (i % 3 != 0 || w[i] == 0.0f);
		s += (double)w[i];
	}
	DD_EXPECT(t, masked && fabs(s - 1.0) <= 1e-6);

	/* A random vector: all at least 0, summing to 1. */
	llmcpu_test_fill(&r, (dd_slice_f32){v, 1024}, -10.0f, 10.0f);
	llmcpu_softmax_f32_inplace((dd_slice_f32){v, 1024});
	for (size_t i = 0; i < 1024; ++i)
	{
		non_negative = non_negative && v[i] >= 0.0f;
		sum += (double)v[i];
	}
	DD_EXPECT(t, non_negative && fabs(sum - 1.0) <= 1e-5);
}

static void test_layernorm_f32(dd_test* t)
{
	float x[768];
	float y[768];
	float z[768];
	double mean = 0.0;
	double var = 0.0;
	bool aliased = true;
	llmcpu_test_random r = llmcpu_test_random_make(0xBEEF);
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_fill(&r, (dd_slice_f32){x, 768}, -3.0f, 3.0f);
	llmcpu_layernorm_f32((dd_slice_f32){y, 768}, (dd_view_f32){x, 768}, 1e-5f);
	for (size_t i = 0; i < 768; ++i)
	{
		mean += (double)y[i];
	}
	mean /= 768.0;
	for (size_t i = 0; i < 768; ++i)
	{
		var += ((double)y[i] - mean) * ((double)y[i] - mean);
	}
	var /= 768.0;
	DD_EXPECT(t, fabs(mean) <= 1e-5);
	DD_EXPECT(t, fabs(var - 1.0) <= 1e-3);

	/* In place. */
	memcpy(z, x, sizeof z);
	llmcpu_layernorm_f32((dd_slice_f32){z, 768}, (dd_view_f32){z, 768}, 1e-5f);
	for (size_t i = 0; i < 768; ++i)
	{
		aliased = aliased && llmcpu_test_close(z[i], y[i], 1e-5f);
	}
	DD_EXPECT(t, aliased);
}

static void test_rmsnorm_f32(dd_test* t)
{
	/* Gemma E2B and E4B's hidden sizes, and a small odd size for the tail. */
	static const size_t sizes[] = {1536, 2560, 256, 13};
	llmcpu_test_random r = llmcpu_test_random_make(0xCAFE);
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	for (size_t s = 0; s < 4; ++s)
	{
		const size_t n = sizes[s];
		const dd_slice_f32 x = llmcpu_test_floats(t, n);
		const dd_slice_f32 y = llmcpu_test_floats(t, n);
		const dd_slice_f32 z = llmcpu_test_floats(t, n);
		if (x.len == n && y.len == n && z.len == n)
		{
			double s2 = 0.0;
			double sy2 = 0.0;
			float scale;
			bool ok = true;
			llmcpu_test_fill(&r, x, -3.0f, 3.0f);
			llmcpu_rmsnorm_f32(y, llmcpu_test_view(x), 1e-6f);
			for (size_t i = 0; i < n; ++i)
			{
				s2 += (double)x.p[i] * (double)x.p[i];
			}
			scale = (float)(1.0 / sqrt(s2 / (double)n + 1e-6));
			for (size_t i = 0; i < n; ++i)
			{
				ok = ok && llmcpu_test_close(y.p[i], x.p[i] * scale, 1e-5f);
				sy2 += (double)y.p[i] * (double)y.p[i];
			}
			DD_EXPECT(t, ok);
			DD_EXPECT(t, fabs(sqrt(sy2 / (double)n) - 1.0) <= 1e-3);
			memcpy(z.p, x.p, n * sizeof(float));
			llmcpu_rmsnorm_f32(z, llmcpu_test_view(z), 1e-6f);
			ok = true;
			for (size_t i = 0; i < n; ++i)
			{
				ok = ok && llmcpu_test_close(z.p[i], y.p[i], 1e-5f);
			}
			DD_EXPECT(t, ok);
		}
		llmcpu_test_floats_free(t, x);
		llmcpu_test_floats_free(t, y);
		llmcpu_test_floats_free(t, z);
	}
}

static void test_bf16_round_trip(dd_test* t)
{
	/* Values with no significant bits below bit 16 come back exactly; others within 2^-7. */
	static const float exact[] = {0.0f, 1.0f, -1.0f, 2.0f, 0.5f, -0.5f, 1024.0f, -2048.0f};
	llmcpu_test_random r = llmcpu_test_random_make(0xBF16);
	bool ok = true;
	for (size_t i = 0; i < 8; ++i)
	{
		ok = ok && llmcpu_bf16_to_f32(llmcpu_f32_to_bf16(exact[i])) == exact[i];
	}
	DD_EXPECT(t, ok);
	for (size_t i = 0; i < 1024; ++i)
	{
		const float v = llmcpu_test_uniform(&r, -3.0f, 3.0f);
		const float back = llmcpu_bf16_to_f32(llmcpu_f32_to_bf16(v));
		ok = ok && fabsf(back - v) / fmaxf(fabsf(v), 1.0f) <= 1.0f / 128.0f;
	}
	DD_EXPECT(t, ok);
}

static void test_bf16_to_f32_row(dd_test* t)
{
	/* 137 values: not a multiple of 8, so the tail runs. */
	uint16_t src[137];
	float got[137];
	bool ok = true;
	llmcpu_test_random r = llmcpu_test_random_make(0xBF16ABCD);
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	for (size_t i = 0; i < 137; ++i)
	{
		src[i] = llmcpu_f32_to_bf16(llmcpu_test_uniform(&r, -100.0f, 100.0f));
	}
	llmcpu_bf16_to_f32_row((dd_view_u16){src, 137}, (dd_slice_f32){got, 137});
	for (size_t i = 0; i < 137; ++i)
	{
		ok = ok && got[i] == llmcpu_bf16_to_f32(src[i]);
	}
	DD_EXPECT(t, ok);
}

static void test_swiglu_f32(dd_test* t)
{
	float g[257];
	float u[257];
	float y[257];
	float z[257];
	bool ok = true;
	llmcpu_test_random r = llmcpu_test_random_make(0x5167);
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_fill(&r, (dd_slice_f32){g, 257}, -3.0f, 3.0f);
	llmcpu_test_fill(&r, (dd_slice_f32){u, 257}, -3.0f, 3.0f);
	llmcpu_swiglu_f32((dd_slice_f32){y, 257}, (dd_view_f32){g, 257}, (dd_view_f32){u, 257});
	for (size_t i = 0; i < 257; ++i)
	{
		const float sig = 1.0f / (1.0f + expf(-g[i]));
		ok = ok && llmcpu_test_close(y[i], g[i] * sig * u[i], 1e-5f);
	}
	DD_EXPECT(t, ok);
	/* y may be gate. */
	memcpy(z, g, sizeof z);
	llmcpu_swiglu_f32((dd_slice_f32){z, 257}, (dd_view_f32){z, 257}, (dd_view_f32){u, 257});
	ok = true;
	for (size_t i = 0; i < 257; ++i)
	{
		ok = ok && llmcpu_test_close(z[i], y[i], 1e-5f);
	}
	DD_EXPECT(t, ok);
}

static void test_mul_sigmoid_f32(dd_test* t)
{
	static const size_t sizes[] = {1, 7, 8, 37};
	llmcpu_test_random r = llmcpu_test_random_make(11);
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	for (size_t s = 0; s < 4; ++s)
	{
		const size_t n = sizes[s];
		float y[37];
		float g[37];
		float want[37];
		bool ok = true;
		for (size_t i = 0; i < n; ++i)
		{
			y[i] = llmcpu_test_uniform(&r, -12.0f, 12.0f);
			g[i] = llmcpu_test_uniform(&r, -12.0f, 12.0f);
			want[i] = y[i] / (1.0f + expf(-g[i]));
		}
		llmcpu_mul_sigmoid_f32((dd_slice_f32){y, n}, (dd_view_f32){g, n});
		for (size_t i = 0; i < n; ++i)
		{
			ok = ok && llmcpu_test_close(y[i], want[i], 1e-5f);
		}
		DD_EXPECT(t, ok);
	}
}

static void test_l2norm_multi_f32(dd_test* t)
{
	enum
	{
		GROUPS = 3,
		DIM = 37
	};
	const float eps = 1e-6f;
	const float scale = 0.5f;
	float x[GROUPS * DIM];
	float want[GROUPS * DIM];
	bool ok = true;
	llmcpu_test_random r = llmcpu_test_random_make(12);
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	for (size_t i = 0; i < GROUPS * DIM; ++i)
	{
		x[i] = 2.0f * llmcpu_test_normal(&r);
	}
	for (size_t g = 0; g < GROUPS; ++g)
	{
		double ss = 0.0;
		for (size_t i = 0; i < DIM; ++i)
		{
			ss += (double)x[g * DIM + i] * (double)x[g * DIM + i];
		}
		for (size_t i = 0; i < DIM; ++i)
		{
			want[g * DIM + i] = (float)((double)x[g * DIM + i] * (double)scale / sqrt(ss + (double)eps));
		}
	}
	llmcpu_l2norm_multi_f32((dd_slice_f32){x, GROUPS * DIM}, GROUPS, DIM, eps, scale);
	for (size_t i = 0; i < GROUPS * DIM; ++i)
	{
		ok = ok && llmcpu_test_close(x[i], want[i], 1e-5f);
	}
	DD_EXPECT(t, ok);
}

/* y[t][c] = silu(sum_j w[j][c] * x[t + j][c]) over the history rows and the batch, with a channel count that leaves a
 * scalar tail. */
static void test_conv1d_silu_f32(dd_test* t)
{
	enum
	{
		CH = 21,
		K = 4,
		N_TOK = 3
	};
	float x[(K - 1 + N_TOK) * CH];
	float w[K * CH];
	float y[N_TOK * CH];
	bool ok = true;
	llmcpu_test_random r = llmcpu_test_random_make(13);
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	for (size_t i = 0; i < sizeof x / sizeof x[0]; ++i)
	{
		x[i] = llmcpu_test_normal(&r);
	}
	for (size_t i = 0; i < sizeof w / sizeof w[0]; ++i)
	{
		w[i] = llmcpu_test_normal(&r);
	}
	llmcpu_conv1d_silu_f32((dd_slice_f32){y, N_TOK * CH}, (dd_view_f32){x, (K - 1 + N_TOK) * CH},
	                       (dd_view_f32){w, K * CH}, N_TOK, CH, K);
	for (size_t tok = 0; tok < N_TOK; ++tok)
	{
		for (size_t c = 0; c < CH; ++c)
		{
			double acc = 0.0;
			for (size_t j = 0; j < K; ++j)
			{
				acc += (double)w[j * CH + c] * (double)x[(tok + j) * CH + c];
			}
			ok = ok && llmcpu_test_close(y[tok * CH + c], (float)(acc / (1.0 + exp(-acc))), 1e-5f);
		}
	}
	DD_EXPECT(t, ok);
}

/* Several steps of the delta rule against its textbook form: S = decay S; S += beta (v - S k) k^T; o = S q. */
static void test_delta_rule_f32(dd_test* t)
{
	enum
	{
		D_K = 43, /* 2 * 16 + 8 + 3: every loop of the kernel */
		D_V = 5
	};
	float s[D_V * D_K];
	float ref[D_V * D_K];
	float q[D_K];
	float k[D_K];
	float v[D_V];
	float o[D_V];
	bool ok = true;
	llmcpu_test_random r = llmcpu_test_random_make(14);
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	memset(s, 0, sizeof s);
	memset(ref, 0, sizeof ref);
	for (uint32_t step = 0; ok && step < 6; ++step)
	{
		double kk = 0.0;
		float decay;
		float beta;
		for (size_t i = 0; i < D_K; ++i)
		{
			q[i] = llmcpu_test_normal(&r);
		}
		for (size_t i = 0; i < D_V; ++i)
		{
			v[i] = llmcpu_test_normal(&r);
		}
		for (size_t i = 0; i < D_K; ++i)
		{
			k[i] = llmcpu_test_normal(&r);
			kk += (double)k[i] * (double)k[i];
		}
		for (size_t i = 0; i < D_K; ++i)
		{
			k[i] = (float)((double)k[i] / sqrt(kk));
		}
		decay = 0.5f + 0.5f * llmcpu_test_uniform(&r, 0.0f, 1.0f);
		beta = llmcpu_test_uniform(&r, 0.0f, 1.0f);
		llmcpu_delta_rule_f32((dd_slice_f32){s, D_V * D_K}, (dd_view_f32){q, D_K}, (dd_view_f32){k, D_K},
		                      (dd_view_f32){v, D_V}, decay, beta, (dd_slice_f32){o, D_V});
		for (size_t j = 0; j < D_V; ++j)
		{
			double sk = 0.0;
			double delta;
			double out = 0.0;
			for (size_t i = 0; i < D_K; ++i)
			{
				ref[j * D_K + i] *= decay;
				sk += (double)ref[j * D_K + i] * (double)k[i];
			}
			delta = (double)beta * ((double)v[j] - sk);
			for (size_t i = 0; i < D_K; ++i)
			{
				ref[j * D_K + i] = (float)((double)ref[j * D_K + i] + delta * (double)k[i]);
				out += (double)ref[j * D_K + i] * (double)q[i];
			}
			ok = ok && llmcpu_test_close(o[j], (float)out, 1e-4f);
		}
		for (size_t i = 0; i < D_V * D_K; ++i)
		{
			ok = ok && llmcpu_test_close(s[i], ref[i], 1e-4f);
		}
	}
	DD_EXPECT(t, ok);
}

static void test_rope_f32(dd_test* t)
{
	float x[8 * 64];
	float x0[8 * 64];
	bool ok = true;
	llmcpu_test_random r = llmcpu_test_random_make(0x5051);
	const dd_view_f32 none = {NULL, 0};
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	/* Position 0 is the identity. */
	llmcpu_test_fill(&r, (dd_slice_f32){x, 8 * 64}, -1.0f, 1.0f);
	memcpy(x0, x, sizeof x0);
	llmcpu_rope_f32((dd_slice_f32){x, 8 * 64}, 8, 64, 64, 0.0f, 10000.0f, LLMCPU_ROPE_NEOX, none);
	for (size_t i = 0; i < 8 * 64; ++i)
	{
		ok = ok && llmcpu_test_close(x[i], x0[i], 1e-6f);
	}
	DD_EXPECT(t, ok);

	/* Against a scalar reference, with n_rot below head_dim so the trailing lanes pass through. */
	{
		const uint32_t heads = 4;
		const uint32_t dim = 64;
		const uint32_t rot = 32;
		const uint32_t half = rot / 2;
		const float pos = 17.0f;
		const float base = 1e6f;
		llmcpu_test_fill(&r, (dd_slice_f32){x, heads * dim}, -1.0f, 1.0f);
		memcpy(x0, x, heads * dim * sizeof(float));
		llmcpu_rope_f32((dd_slice_f32){x, heads * dim}, heads, dim, rot, pos, base, LLMCPU_ROPE_NEOX, none);
		for (uint32_t h = 0; h < heads; ++h)
		{
			float* rh = x0 + h * dim;
			for (uint32_t i = 0; i < half; ++i)
			{
				const float inv = powf(base, -(float)(2 * i) / (float)rot);
				const float theta = pos * inv;
				const float c = cosf(theta);
				const float sn = sinf(theta);
				const float a = rh[i];
				const float b = rh[i + half];
				rh[i] = c * a - sn * b;
				rh[i + half] = sn * a + c * b;
			}
		}
		ok = true;
		for (size_t i = 0; i < heads * dim; ++i)
		{
			ok = ok && llmcpu_test_close(x[i], x0[i], 1e-5f);
		}
		DD_EXPECT(t, ok);
	}

	/* A rotation keeps each pair's magnitude. */
	{
		const uint32_t heads = 2;
		const uint32_t dim = 16;
		const uint32_t half = dim / 2;
		llmcpu_test_fill(&r, (dd_slice_f32){x, heads * dim}, -1.0f, 1.0f);
		memcpy(x0, x, heads * dim * sizeof(float));
		llmcpu_rope_f32((dd_slice_f32){x, heads * dim}, heads, dim, dim, 42.0f, 10000.0f, LLMCPU_ROPE_NEOX, none);
		ok = true;
		for (uint32_t h = 0; h < heads; ++h)
		{
			const float* a = x0 + h * dim;
			const float* b = x + h * dim;
			for (uint32_t i = 0; i < half; ++i)
			{
				const float m0 = a[i] * a[i] + a[i + half] * a[i + half];
				const float m1 = b[i] * b[i] + b[i + half] * b[i + half];
				ok = ok && fabsf(m0 - m1) <= 1e-4f * fmaxf(m0, 1e-6f);
			}
		}
		DD_EXPECT(t, ok);
	}
}

static void test_softcap_f32(dd_test* t)
{
	static const float in[] = {0.0f, 1.0f, -1.0f, 5.0f, -5.0f, 30.0f, 100.0f, -100.0f, 1e6f};
	const float cap = 30.0f;
	float out[9];
	bool ok = true;
	llmcpu_softcap_f32((dd_slice_f32){out, 9}, (dd_view_f32){in, 9}, cap);
	for (size_t i = 0; i < 9; ++i)
	{
		ok = ok && llmcpu_test_close(out[i], tanhf(in[i] / cap) * cap, 1e-5f) && fabsf(out[i]) <= cap + 1e-4f;
	}
	DD_EXPECT(t, ok);
	DD_EXPECT(t, out[0] == 0.0f);
	DD_EXPECT(t, out[8] >= cap - 1e-3f && out[8] <= cap);
}

/* ---- the weight gemvs, against references from the same weights -------------------------------------------------- */

typedef struct kernel_shape
{
	uint32_t rows;
	uint32_t cols;
} kernel_shape;

/* y[r] against the double-precision dot of row r of the F32 weights wf with x. */
static bool gemv_matches(dd_test* t, dd_view_f32 wf, dd_view_f32 x, dd_view_f32 y, kernel_shape s, float tol)
{
	for (uint32_t r = 0; r < s.rows; ++r)
	{
		double acc = 0.0;
		for (uint32_t k = 0; k < s.cols; ++k)
		{
			acc += (double)wf.p[(size_t)r * s.cols + k] * (double)x.p[k];
		}
		if (!DD_EXPECT(t, fabsf(y.p[r] - (float)acc) <= tol * fmaxf(1.0f, fabsf((float)acc))))
		{
			return false;
		}
	}
	return true;
}

static void test_gemv_bf16w_f32x(dd_test* t)
{
	/* Gemma E2B and E4B shapes, and odd small ones for the tail path. */
	static const kernel_shape shapes[] = {{1, 8}, {7, 5}, {16, 1536}, {1536, 1536}, {2048, 1536}, {6144, 1536}};
	llmcpu_test_random r = llmcpu_test_random_make(0xB16E);
	llmcpu_test_pool pool = {4};
	const dd_dispatch threads = llmcpu_test_threads(&pool);
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; ++i)
	{
		const kernel_shape s = shapes[i];
		const size_t n = (size_t)s.rows * s.cols;
		dd_slice_u8 wb = llmcpu_test_bytes(t, n * sizeof(uint16_t));
		dd_slice_f32 wf = llmcpu_test_floats(t, n);
		dd_slice_f32 x = llmcpu_test_floats(t, s.cols);
		dd_slice_f32 y = llmcpu_test_floats(t, s.rows);
		llmcpu_test_kernels k;
		llmcpu_tensor w;
		uint16_t* bits = (uint16_t*)(void*)wb.p;
		if (wb.len != 0 && wf.len == n && x.len != 0 && y.len != 0)
		{
			for (size_t j = 0; j < n; ++j)
			{
				bits[j] = llmcpu_f32_to_bf16(llmcpu_test_uniform(&r, -1.0f, 1.0f));
				wf.p[j] = llmcpu_bf16_to_f32(bits[j]);
			}
			llmcpu_test_fill(&r, x, -1.0f, 1.0f);
			w = llmcpu_test_matrix(LLMCPU_TYPE_BF16, s.rows, s.cols, bits);
			if (llmcpu_test_kernels_build(t, &k, &w, NULL))
			{
				llmcpu_gemv_bf16w_f32x(&w, llmcpu_test_view(x), &threads, y);
				(void)gemv_matches(t, llmcpu_test_view(wf), llmcpu_test_view(x), llmcpu_test_view(y), s, 1e-3f);
			}
			llmcpu_test_kernels_close(&k);
		}
		llmcpu_test_bytes_free(t, wb);
		llmcpu_test_floats_free(t, wf);
		llmcpu_test_floats_free(t, x);
		llmcpu_test_floats_free(t, y);
	}
}

/* Shared out or not, each result is the row's dot product, bit for bit, and the gaps between vectors stay as they were. */
static void test_gemv_f32_batch(dd_test* t)
{
	static const kernel_shape shapes[] = {{5, 24}, {257, 256}};
	enum
	{
		BATCH = 3,
		GAP = 2
	};
	llmcpu_test_random r = llmcpu_test_random_make(0xF32B);
	llmcpu_test_pool pool = {4};
	const dd_dispatch threads = llmcpu_test_threads(&pool);
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; ++i)
	{
		const size_t rows = shapes[i].rows, cols = shapes[i].cols;
		const size_t xs = cols + GAP, ys = rows + GAP;
		dd_slice_f32 W = llmcpu_test_floats(t, rows * cols);
		dd_slice_f32 X = llmcpu_test_floats(t, BATCH * xs);
		dd_slice_f32 Y = llmcpu_test_floats(t, BATCH * ys);
		if (W.len != 0 && X.len != 0 && Y.len != 0)
		{
			bool ok = true;
			llmcpu_test_fill(&r, W, -1.0f, 1.0f);
			llmcpu_test_fill(&r, X, -1.0f, 1.0f);
			for (size_t j = 0; j < Y.len; ++j)
			{
				Y.p[j] = 99.0f;
			}
			llmcpu_gemv_f32_batch(llmcpu_test_view(W), rows, cols, llmcpu_test_view(X), xs, &threads, Y, ys, BATCH);
			for (size_t j = 0; j < Y.len; ++j)
			{
				const size_t row = j % ys;
				const float want = row < rows ? llmcpu_dot_f32_simd((dd_view_f32){W.p + row * cols, cols},
				                                                    (dd_view_f32){X.p + j / ys * xs, cols})
				                              : 99.0f;
				ok = ok && memcmp(&want, &Y.p[j], sizeof want) == 0;
			}
			DD_EXPECT(t, ok);
		}
		llmcpu_test_floats_free(t, W);
		llmcpu_test_floats_free(t, X);
		llmcpu_test_floats_free(t, Y);
	}
}

static void test_gemv_bf16w_argmax_f32x(dd_test* t)
{
	/* The fast path (rows % 4 == 0, cols % 8 == 0) and the fallback. */
	static const kernel_shape shapes[] = {{4, 32}, {16, 256}, {2048, 256}, {256, 1536}, {7, 5}};
	llmcpu_test_random r = llmcpu_test_random_make(0xA12A);
	llmcpu_test_pool pool = {4};
	const dd_dispatch threads = llmcpu_test_threads(&pool);
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; ++i)
	{
		const kernel_shape s = shapes[i];
		const size_t n = (size_t)s.rows * s.cols;
		dd_slice_u8 wb = llmcpu_test_bytes(t, n * sizeof(uint16_t));
		dd_slice_f32 wf = llmcpu_test_floats(t, n);
		dd_slice_f32 x = llmcpu_test_floats(t, s.cols);
		dd_slice_f32 ref = llmcpu_test_floats(t, s.rows);
		dd_slice_f32 scratch = llmcpu_test_floats(t, s.rows);
		llmcpu_test_kernels k;
		llmcpu_tensor w;
		uint16_t* bits = (uint16_t*)(void*)wb.p;
		if (wb.len != 0 && wf.len == n && x.len != 0 && ref.len != 0 && scratch.len != 0)
		{
			uint32_t best = 0;
			for (size_t j = 0; j < n; ++j)
			{
				bits[j] = llmcpu_f32_to_bf16(llmcpu_test_uniform(&r, -1.0f, 1.0f));
				wf.p[j] = llmcpu_bf16_to_f32(bits[j]);
			}
			llmcpu_test_fill(&r, x, -1.0f, 1.0f);
			for (uint32_t row = 0; row < s.rows; ++row)
			{
				double acc = 0.0;
				for (uint32_t c = 0; c < s.cols; ++c)
				{
					acc += (double)wf.p[(size_t)row * s.cols + c] * (double)x.p[c];
				}
				ref.p[row] = (float)acc;
				best = ref.p[row] > ref.p[best] ? row : best;
			}
			w = llmcpu_test_matrix(LLMCPU_TYPE_BF16, s.rows, s.cols, bits);
			if (llmcpu_test_kernels_build(t, &k, &w, NULL))
			{
				const int32_t got = llmcpu_gemv_bf16w_argmax_f32x(&w, llmcpu_test_view(x), &threads, scratch);
				/* FMA's order may flip a near tie: then the two values must be within tolerance. */
				DD_EXPECT(t, got >= 0 && (uint32_t)got < s.rows);
				if (got >= 0 && (uint32_t)got < s.rows && (uint32_t)got != best)
				{
					DD_EXPECT(t, fabsf(ref.p[got] - ref.p[best]) <= 1e-3f * fmaxf(1.0f, fabsf(ref.p[best])));
				}
			}
			llmcpu_test_kernels_close(&k);
			/* A NaN weight makes its row's score NaN: no token is chosen. */
			bits[n - 1] = 0x7FC0;
			if (llmcpu_test_kernels_build(t, &k, &w, NULL))
			{
				DD_EXPECT(t, llmcpu_gemv_bf16w_argmax_f32x(&w, llmcpu_test_view(x), &threads, scratch) == -1);
			}
			llmcpu_test_kernels_close(&k);
		}
		llmcpu_test_bytes_free(t, wb);
		llmcpu_test_floats_free(t, wf);
		llmcpu_test_floats_free(t, x);
		llmcpu_test_floats_free(t, ref);
		llmcpu_test_floats_free(t, scratch);
	}
}

/* ---- Q8_0 and Q4_S ---- */

/* The quantized values a block of 32 recovers are within one step - its scale - of the BF16 originals. */
static void test_q8_0_quantize_roundtrip(dd_test* t)
{
	enum
	{
		ROWS = 3,
		COLS = 64
	};
	uint16_t w[ROWS * COLS];
	float wf[ROWS * COLS];
	int8_t qs[ROWS * COLS];
	uint16_t scales[ROWS * COLS / 32];
	bool ok = true;
	llmcpu_test_random r = llmcpu_test_random_make(0xC0FFEE);
	for (size_t i = 0; i < ROWS * COLS; ++i)
	{
		w[i] = llmcpu_f32_to_bf16(llmcpu_test_uniform(&r, -2.5f, 2.5f));
		wf[i] = llmcpu_bf16_to_f32(w[i]);
	}
	llmcpu_quantize_bf16_to_q8_0((llmcpu_view_bf16){w, ROWS * COLS}, (llmcpu_slice_i8){qs, ROWS * COLS},
	                             (llmcpu_slice_bf16){scales, ROWS * COLS / 32}, ROWS, COLS);
	for (size_t i = 0; i < ROWS * COLS; ++i)
	{
		const float scale = llmcpu_bf16_to_f32(scales[i / 32]);
		ok = ok && fabsf(scale * (float)qs[i] - wf[i]) <= scale + 1e-6f;
	}
	DD_EXPECT(t, ok);
}

static void test_q4_s_quantize_roundtrip(dd_test* t)
{
	float src[64];
	uint8_t qs[32];
	uint16_t scales[2];
	uint16_t biases[2];
	bool ok = true;
	llmcpu_test_random r = llmcpu_test_random_make(0x4B15);

	/* Scale and bias exact in BF16 (powers of two) and values on the 16 levels: the round trip is exact, which pins
	 * the nibble packing down rather than only the numerics. */
	for (size_t i = 0; i < 32; ++i)
	{
		src[i] = -2.0f + (float)(i % 16) * 0.25f;
		src[32 + i] = 4.0f + (float)(i % 16) * 0.5f;
	}
	llmcpu_quantize_f32_to_q4_s((dd_view_f32){src, 64}, (dd_slice_u8){qs, 32}, (llmcpu_slice_bf16){scales, 2},
	                            (llmcpu_slice_bf16){biases, 2});
	{
		const float expect_scale[2] = {0.25f, 0.5f};
		const float expect_bias[2] = {-2.0f, 4.0f};
		for (size_t b = 0; b < 2; ++b)
		{
			const float sc = llmcpu_bf16_to_f32(scales[b]);
			const float bi = llmcpu_bf16_to_f32(biases[b]);
			ok = ok && sc == expect_scale[b] && bi == expect_bias[b];
			for (size_t k = 0; k < 16; ++k)
			{
				const uint8_t byte = qs[b * 16 + k];
				/* byte k holds element k low, element k + 16 high */
				ok = ok && sc * (float)(byte & 0x0F) + bi == src[b * 32 + k] &&
				     sc * (float)(byte >> 4) + bi == src[b * 32 + k + 16];
			}
		}
	}
	DD_EXPECT(t, ok);

	/* Arbitrary values: half a step, plus the BF16 rounding of scale and bias amplified by the largest level. */
	{
		float values[32];
		uint8_t packed[16];
		uint16_t sc_h;
		uint16_t bi_h;
		float sc;
		float bi;
		float tol;
		llmcpu_test_fill(&r, (dd_slice_f32){values, 32}, -3.0f, 7.0f);
		llmcpu_quantize_f32_to_q4_s((dd_view_f32){values, 32}, (dd_slice_u8){packed, 16}, (llmcpu_slice_bf16){&sc_h, 1},
		                            (llmcpu_slice_bf16){&bi_h, 1});
		sc = llmcpu_bf16_to_f32(sc_h);
		bi = llmcpu_bf16_to_f32(bi_h);
		tol = 0.5f * sc + (15.0f * sc + fabsf(bi)) * 0.00391f + 1e-6f;
		ok = true;
		for (size_t k = 0; k < 16; ++k)
		{
			ok = ok && fabsf(sc * (float)(packed[k] & 0x0F) + bi - values[k]) <= tol &&
			     fabsf(sc * (float)(packed[k] >> 4) + bi - values[k + 16]) <= tol;
		}
		DD_EXPECT(t, ok);
	}

	/* A flat block: scale 0, bias the value, every nibble 0. */
	{
		float flat[32];
		uint8_t fq[16];
		uint16_t fs;
		uint16_t fb;
		bool zero = true;
		for (size_t i = 0; i < 32; ++i)
		{
			flat[i] = 3.5f;
		}
		llmcpu_quantize_f32_to_q4_s((dd_view_f32){flat, 32}, (dd_slice_u8){fq, 16}, (llmcpu_slice_bf16){&fs, 1},
		                            (llmcpu_slice_bf16){&fb, 1});
		for (size_t i = 0; i < 16; ++i)
		{
			zero = zero && fq[i] == 0;
		}
		DD_EXPECT(t, llmcpu_bf16_to_f32(fs) == 0.0f && llmcpu_bf16_to_f32(fb) == 3.5f && zero);
	}
}

static void count_run(void* ctx, size_t index, uint32_t worker)
{
	uint32_t* runs = (uint32_t*)ctx;
	(void)worker;
	runs[index] += 1;
}

/* Each dispatch runs every task exactly once. */
static void test_dispatch_runs_once(dd_test* t)
{
	static const size_t counts[] = {2, 7, 64};
	llmcpu_test_pool pool = {4};
	llmcpu_test_scramble scramble = {3, 0};
	const dd_dispatch dispatches[2] = {llmcpu_test_threads(&pool), llmcpu_test_scrambled(&scramble)};
	for (size_t d = 0; d < 2; ++d)
	{
		for (size_t c = 0; c < 3; ++c)
		{
			uint32_t runs[64];
			bool once = true;
			memset(runs, 0, sizeof runs);
			dd_dispatch_run(&dispatches[d], counts[c], count_run, runs);
			for (size_t i = 0; i < counts[c]; ++i)
			{
				once = once && runs[i] == 1;
			}
			DD_EXPECT(t, once);
		}
	}
	DD_EXPECT(t, scramble.runs > 0);
}

/* The gemv of a quantized matrix as nn_ops_avx2.c defines it, in plain C, for one vector; with the most that rounding x
 * to int8 may move each result, and the result in doubles. */
static void ref_gemv_quant(const llmcpu_tensor* w, const float* x, float* y, double* exact, double* slack)
{
	const size_t rows = (size_t)w->ne[1];
	const size_t cols = (size_t)w->ne[0];
	const size_t nblocks = cols / 32;
	const bool q4 = w->type == LLMCPU_TYPE_Q4_S;
	const uint8_t* qs = w->data;
	const uint16_t* scales = (const uint16_t*)(const void*)(qs + (q4 ? rows * cols / 2 : rows * cols));
	const uint16_t* biases = scales + rows * nblocks;
	for (size_t r = 0; r < rows; ++r)
	{
		y[r] = 0.0f;
		exact[r] = 0.0;
		slack[r] = 0.0;
		for (size_t b = 0; b < nblocks; ++b)
		{
			const float scale = llmcpu_bf16_to_f32(scales[r * nblocks + b]);
			const float bias = q4 ? llmcpu_bf16_to_f32(biases[r * nblocks + b]) : 0.0f;
			const float* v = x + b * 32;
			float max = 0.0f;
			int32_t dot = 0;
			int32_t sum = 0;
			for (size_t k = 0; k < 32; ++k)
			{
				max = fmaxf(max, fabsf(v[k]));
			}
			const float x_scale = max / 127.0f;
			const float inverse = max > 1e-30f ? 127.0f / max : 0.0f;
			for (size_t k = 0; k < 32; ++k)
			{
				const size_t at = r * cols + b * 32 + k;
				const uint8_t pair = q4 ? qs[r * cols / 2 + b * 16 + k % 16] : 0;
				const int32_t level = !q4 ? (int32_t)((const int8_t*)qs)[at] : k < 16 ? pair & 15 : pair >> 4;
				const int32_t code = (int32_t)lrintf(v[k] * inverse);
				const double weight = (double)scale * level + (double)bias;
				dot += level * code;
				sum += code;
				exact[r] += weight * (double)v[k];
				slack[r] += fabs(weight) * (0.5 * (double)x_scale + (inverse > 0.0f ? 1e-5 : 1.0) * fabs((double)v[k]));
			}
			y[r] = fmaf((float)dot, scale * x_scale, y[r]);
			if (q4)
			{
				y[r] = fmaf(bias, (float)sum * x_scale, y[r]);
			}
		}
	}
}

/* A matrix of random levels, scales and biases: its first row is all at the largest level, its second at the lowest. */
static llmcpu_tensor random_quant_matrix(llmcpu_test_random* r, llmcpu_type type, kernel_shape s, dd_slice_u8 packed)
{
	const size_t n = (size_t)s.rows * s.cols;
	const bool q4 = type == LLMCPU_TYPE_Q4_S;
	const size_t row_bytes = q4 ? s.cols / 2 : s.cols;
	const size_t bytes = (size_t)s.rows * row_bytes;
	uint16_t* scales = (uint16_t*)(void*)(packed.p + bytes);
	for (size_t i = 0; i < bytes; ++i)
	{
		const int32_t level = q4 ? (int32_t)llmcpu_test_uniform(r, 0.0f, 255.99f)
		                         : (int32_t)llmcpu_test_uniform(r, -127.0f, 127.0f);
		packed.p[i] = (uint8_t)level;
		if (i / row_bytes < 2 && s.rows > 1)
		{
			packed.p[i] = i < row_bytes ? (q4 ? 0xFF : 0x7F) : (q4 ? 0x00 : 0x81);
		}
	}
	for (size_t i = 0; i < (q4 ? 2 : 1) * n / 32; ++i)
	{
		scales[i] = llmcpu_f32_to_bf16(i < n / 32 ? llmcpu_test_uniform(r, 0.001f, 0.1f)
		                                          : llmcpu_test_uniform(r, -1.0f, 1.0f));
	}
	return llmcpu_test_matrix(type, s.rows, s.cols, packed.p);
}

/* Every batch size, row count and dispatch gives each vector the reference's bits, and writes only its own rows; and
 * the reference is the float product within what rounding x to int8 allows. */
static void check_gemv_quant(dd_test* t, llmcpu_type type)
{
	/* Short groups of rows, runs of blocks that are not whole eights, and rows longer than a packed tile. */
	static const kernel_shape shapes[] = {{1, 32}, {7, 288}, {64, 256}, {9, 2336}, {301, 2080}};
	static const uint32_t batches[] = {1, 2, 3, 4, 5, 7, 16, 21};
	enum
	{
		MAX_BATCH = 21,
		GAP = 3
	};
	llmcpu_test_random r = llmcpu_test_random_make(0x18A8 + (uint32_t)type);
	llmcpu_test_pool pool = {4};
	llmcpu_test_scramble scramble = {3, 0};
	const dd_dispatch dispatches[2] = {llmcpu_test_threads(&pool), llmcpu_test_scrambled(&scramble)};
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	for (size_t si = 0; si < sizeof shapes / sizeof shapes[0]; ++si)
	{
		const kernel_shape s = shapes[si];
		const size_t n = (size_t)s.rows * s.cols;
		const size_t xs = s.cols + GAP;
		const size_t ys = s.rows + GAP;
		dd_slice_u8 packed = llmcpu_test_bytes(t, n + n / 8);
		dd_slice_f32 X = llmcpu_test_floats(t, MAX_BATCH * xs);
		dd_slice_f32 Y = llmcpu_test_floats(t, MAX_BATCH * ys);
		dd_slice_f32 ref = llmcpu_test_floats(t, MAX_BATCH * ys);
		dd_slice_f32 scratch = llmcpu_test_floats(t, MAX_BATCH * llmcpu_quant_floats(s.cols));
		dd_slice_u8 doubles = llmcpu_test_bytes(t, 2 * s.rows * sizeof(double));
		if (packed.len != 0 && X.len != 0 && Y.len != 0 && ref.len != 0 && scratch.len != 0 && doubles.len != 0)
		{
			double* exact = (double*)(void*)doubles.p;
			double* slack = exact + s.rows;
			const llmcpu_tensor w = random_quant_matrix(&r, type, s, packed);
			bool close = true;
			llmcpu_test_fill(&r, X, -1.0f, 1.0f);
			/* All at the largest magnitude, all zero, and too small to scale. */
			for (size_t k = 0; k < 32; ++k)
			{
				X.p[k] = -3.0f;
				X.p[1 * xs + k] = 0.0f;
				X.p[2 * xs + k] = k % 2 == 0 ? 1e-39f : 1e-31f;
				X.p[3 * xs + k] = 3.0f;
			}
			for (size_t i = 0; i < MAX_BATCH; ++i)
			{
				ref_gemv_quant(&w, X.p + i * xs, ref.p + i * ys, exact, slack);
				for (size_t row = 0; row < s.rows; ++row)
				{
					close = close && fabs((double)ref.p[i * ys + row] - exact[row]) <= slack[row];
				}
				for (size_t g = 0; g < GAP; ++g)
				{
					ref.p[i * ys + s.rows + g] = 7.0f;
				}
			}
			DD_EXPECT(t, close);
			for (size_t bi = 0; bi < sizeof batches / sizeof batches[0]; ++bi)
			{
				for (size_t d = 0; d < 2; ++d)
				{
					for (size_t i = 0; i < Y.len; ++i)
					{
						Y.p[i] = 7.0f;
					}
					llmcpu_gemv_quant_batch(&w, llmcpu_test_view(X), xs, scratch, &dispatches[d], Y, ys, batches[bi]);
					DD_EXPECT(t, same_bits(Y.p, ref.p, batches[bi] * ys));
				}
			}
		}
		llmcpu_test_bytes_free(t, packed);
		llmcpu_test_floats_free(t, X);
		llmcpu_test_floats_free(t, Y);
		llmcpu_test_floats_free(t, ref);
		llmcpu_test_floats_free(t, scratch);
		llmcpu_test_bytes_free(t, doubles);
	}
	DD_EXPECT(t, scramble.runs > 0);
}

static void test_gemv_q8_0(dd_test* t)
{
	check_gemv_quant(t, LLMCPU_TYPE_Q8_0);
}

static void test_gemv_q4_s(dd_test* t)
{
	check_gemv_quant(t, LLMCPU_TYPE_Q4_S);
}

/* A NaN or an infinity in a vector reaches all its results, and no other vector's: int8 must not hide it. */
static void test_gemv_quant_non_finite(dd_test* t)
{
	enum
	{
		ROWS = 9,
		COLS = 320,
		BATCH = 5
	};
	static const llmcpu_type types[] = {LLMCPU_TYPE_Q8_0, LLMCPU_TYPE_Q4_S};
	_Alignas(4) uint8_t storage[ROWS * COLS + ROWS * COLS / 8];
	float x[BATCH * COLS];
	float y[BATCH * ROWS];
	float scratch[BATCH * (COLS / 4 + COLS / 16)];
	llmcpu_test_random r = llmcpu_test_random_make(0x1F1F);
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_fill(&r, (dd_slice_f32){x, BATCH * COLS}, -1.0f, 1.0f);
	x[0 * COLS + 5] = NAN;
	x[2 * COLS + 319] = -INFINITY;
	x[4 * COLS + 40] = -NAN;
	for (size_t i = 0; i < 2; ++i)
	{
		const llmcpu_tensor w = random_quant_matrix(&r, types[i], (kernel_shape){ROWS, COLS},
		                                            dd_slice_u8_make(storage, sizeof storage));
		for (uint32_t batch = 1; batch <= BATCH; batch += BATCH - 1)
		{
			bool ok = true;
			llmcpu_gemv_quant_batch(&w, (dd_view_f32){x, BATCH * COLS}, COLS,
			                        (dd_slice_f32){scratch, sizeof scratch / sizeof scratch[0]}, NULL,
			                        (dd_slice_f32){y, BATCH * ROWS}, ROWS, batch);
			for (size_t j = 0; j < (size_t)batch * ROWS; ++j)
			{
				ok = ok && (isfinite(y[j]) != 0) == (j / ROWS % 2 == 1);
			}
			DD_EXPECT(t, ok);
		}
	}
}

/* ---- the load-time dequantizers ----------------------------------------------------------------------------------- */

/* IEEE 754 binary32 to binary16, round to nearest even: the scales of the blocks built below. */
static uint16_t fp32_to_fp16(float f)
{
	uint32_t bits;
	uint32_t s;
	int32_t e;
	uint32_t m;
	uint32_t round;
	uint32_t sticky;
	uint32_t mh;
	memcpy(&bits, &f, 4);
	s = (bits >> 31) & 0x1u;
	e = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
	m = bits & 0x7FFFFFu;
	if (e >= 31)
	{
		return (uint16_t)((s << 15) | (0x1Fu << 10));
	}
	if (e <= 0)
	{
		return (uint16_t)(s << 15);
	}
	round = (m >> 12) & 1u;
	sticky = (m & 0xFFFu) != 0 ? 1u : 0u;
	mh = (m >> 13) + (round & (sticky | ((m >> 13) & 1u)));
	if ((mh & 0x400u) != 0)
	{
		mh = 0;
		++e;
		if (e >= 31)
		{
			return (uint16_t)((s << 15) | (0x1Fu << 10));
		}
	}
	return (uint16_t)((s << 15) | ((uint32_t)e << 10) | (mh & 0x3FFu));
}

static void put_u16(uint8_t* at, uint16_t v)
{
	at[0] = (uint8_t)v;
	at[1] = (uint8_t)(v >> 8);
}

/* A Q4_K block whose every scale is 1 and every min 0, so its values are its nibbles. */
static void build_q4k_unit_block(uint8_t out[144], uint8_t nibbles)
{
	memset(out, 0, 144);
	put_u16(out, fp32_to_fp16(1.0f)); /* d; dmin stays 0 */
	/* Sub-blocks 0..3: the scale in the low six bits of sc[0..3], min 0 in sc[4..7]; sub-blocks 4..7: the scale's low
	 * four bits in sc[8..11], its high two from sc[0..3] >> 6, which are 0. */
	out[4] = 1;
	out[5] = 1;
	out[6] = 1;
	out[7] = 1;
	out[12] = 0x01;
	out[13] = 0x01;
	out[14] = 0x01;
	out[15] = 0x01;
	memset(out + 16, nibbles, 128);
}

static void test_dequantize_q8_0(dd_test* t)
{
	/* block_q8_0 = { fp16 d; int8 qs[32] }: two blocks of distinct scales decode to d * qs exactly. */
	uint8_t blocks[68];
	float out[64];
	bool ok = true;
	put_u16(blocks, fp32_to_fp16(0.25f));
	put_u16(blocks + 34, fp32_to_fp16(-2.0f));
	for (int32_t k = 0; k < 32; ++k)
	{
		blocks[2 + k] = (uint8_t)(int8_t)(k - 16);
		blocks[36 + k] = (uint8_t)(int8_t)(127 - k * 4);
	}
	llmcpu_dequantize_q8_0_to_f32(dd_view_u8_make(blocks, sizeof blocks), (dd_slice_f32){out, 64});
	for (int32_t k = 0; k < 32; ++k)
	{
		ok = ok && llmcpu_test_close(out[k], 0.25f * (float)(k - 16), 1e-6f) &&
		     llmcpu_test_close(out[32 + k], -2.0f * (float)(127 - k * 4), 1e-6f);
	}
	DD_EXPECT(t, ok);
	DD_EXPECT(t, llmcpu_quant_block_elems(8) == 32 && llmcpu_quant_block_elems(14) == 256 &&
	                 llmcpu_quant_block_elems(30) == 0);
}

/* The classic 32-element formats, which mixed quantizations use for rows that are not whole 256-element K-quant
 * blocks: one block of each, built as ggml lays it out and decoded through the type dispatcher. */
static void test_dequantize_legacy(dd_test* t)
{
	typedef struct legacy_format
	{
		uint32_t type;
		bool has_min;
		bool has_high;
	} legacy_format;
	static const legacy_format formats[] = {{2, false, false}, {3, true, false}, {6, false, true}, {7, true, true}};
	const float d = 0.5f;
	const float m = -1.25f;
	for (size_t f = 0; f < 4; ++f)
	{
		const legacy_format fmt = formats[f];
		int32_t q[32];
		uint8_t block[24];
		float out[32];
		size_t at = 0;
		int32_t centre;
		bool ok;
		memset(block, 0, sizeof block);
		for (int32_t j = 0; j < 32; ++j)
		{
			q[j] = fmt.has_high ? (j * 11 + 5) % 32 : (j * 7 + 3) % 16;
		}
		put_u16(block + at, fp32_to_fp16(d));
		at += 2;
		if (fmt.has_min)
		{
			put_u16(block + at, fp32_to_fp16(m));
			at += 2;
		}
		if (fmt.has_high)
		{
			uint32_t qh = 0;
			for (int32_t j = 0; j < 32; ++j)
			{
				qh |= (uint32_t)((q[j] >> 4) & 1) << j;
			}
			for (uint32_t b = 0; b < 4; ++b)
			{
				block[at + b] = (uint8_t)(qh >> (8 * b));
			}
			at += 4;
		}
		for (int32_t j = 0; j < 16; ++j)
		{
			block[at + (size_t)j] = (uint8_t)((q[j] & 0x0F) | ((q[j + 16] & 0x0F) << 4));
		}
		ok = DD_EXPECT(t, llmcpu_quant_block_elems(fmt.type) == 32 &&
		                      llmcpu_dequantize_to_f32(fmt.type, dd_view_u8_make(block, sizeof block),
		                                               (dd_slice_f32){out, 32}));
		centre = fmt.has_min ? 0 : (fmt.has_high ? 16 : 8);
		for (int32_t j = 0; ok && j < 32; ++j)
		{
			ok = out[j] == (float)(q[j] - centre) * d + (fmt.has_min ? m : 0.0f);
		}
		DD_EXPECT(t, ok);
	}
}

static void test_dequantize_q4_k(dd_test* t)
{
	/* Every byte 0x21: low nibbles 1, high 2. Each of four rounds writes 32 of each. */
	uint8_t blk[144];
	float out[256];
	bool ok = true;
	build_q4k_unit_block(blk, 0x21);
	llmcpu_dequantize_q4_k_to_f32(dd_view_u8_make(blk, sizeof blk), (dd_slice_f32){out, 256});
	for (size_t j = 0; j < 4; ++j)
	{
		for (size_t k = 0; k < 32; ++k)
		{
			ok = ok && out[j * 64 + k] == 1.0f && out[j * 64 + 32 + k] == 2.0f;
		}
	}
	DD_EXPECT(t, ok);
}

static void test_dequantize_q5_k(dd_test* t)
{
	/* Q4_K's scales and mins, then qh: one bit an element across the four rounds. */
	uint8_t blk[176];
	float out[256];
	bool ok = true;
	memset(blk, 0, sizeof blk);
	put_u16(blk, fp32_to_fp16(1.0f));
	blk[4] = 1;
	blk[5] = 1;
	blk[6] = 1;
	blk[7] = 1;
	blk[12] = 0x01;
	blk[13] = 0x01;
	blk[14] = 0x01;
	blk[15] = 0x01;
	memset(blk + 48, 0x21, 128);
	/* qh all 0: the values Q4_K gives. */
	llmcpu_dequantize_q5_k_to_f32(dd_view_u8_make(blk, sizeof blk), (dd_slice_f32){out, 256});
	for (size_t j = 0; j < 4; ++j)
	{
		for (size_t k = 0; k < 32; ++k)
		{
			ok = ok && out[j * 64 + k] == 1.0f && out[j * 64 + 32 + k] == 2.0f;
		}
	}
	DD_EXPECT(t, ok);
	/* qh all 1: every element 16 more. */
	memset(blk + 16, 0xFF, 32);
	llmcpu_dequantize_q5_k_to_f32(dd_view_u8_make(blk, sizeof blk), (dd_slice_f32){out, 256});
	ok = true;
	for (size_t j = 0; j < 4; ++j)
	{
		for (size_t k = 0; k < 32; ++k)
		{
			ok = ok && out[j * 64 + k] == 17.0f && out[j * 64 + 32 + k] == 18.0f;
		}
	}
	DD_EXPECT(t, ok);
}

/* A super-block scale in fp16's subnormal range, as K-quants' often are, decodes exactly: d = 2^-24, the smallest
 * subnormal, sub-block scale 1, min 0, nibble 1 gives 2^-24. */
static void test_fp16_subnormal_dequant(dd_test* t)
{
	uint8_t blk[144];
	float out[256];
	memset(blk, 0, sizeof blk);
	put_u16(blk, 0x0001);
	blk[4] = 1;
	memset(blk + 16, 0x11, 128);
	llmcpu_dequantize_q4_k_to_f32(dd_view_u8_make(blk, sizeof blk), (dd_slice_f32){out, 256});
	DD_EXPECT(t, fabsf(out[0] - ldexpf(1.0f, -24)) < 1e-12f);
}

static void test_dequantize_q6_k(dd_test* t)
{
	/* d = 1, every scale 1, ql 0x10 (low nibble 0, high 1), qh 0: q1 = q2 = -32 and q3 = q4 = -31. */
	uint8_t blk[210];
	float out[256];
	bool ok = true;
	memset(blk, 0, sizeof blk);
	memset(blk, 0x10, 128);
	memset(blk + 128 + 64, 1, 16);
	put_u16(blk + 208, fp32_to_fp16(1.0f));
	llmcpu_dequantize_q6_k_to_f32(dd_view_u8_make(blk, sizeof blk), (dd_slice_f32){out, 256});
	for (size_t n = 0; n < 256; n += 128)
	{
		for (size_t l = 0; l < 32; ++l)
		{
			ok = ok && out[n + l] == -32.0f && out[n + l + 32] == -32.0f && out[n + l + 64] == -31.0f &&
			     out[n + l + 96] == -31.0f;
		}
	}
	DD_EXPECT(t, ok);
}

/* ---- embedding rows ----------------------------------------------------------------------------------------------- */

static void test_embed_row_bf16(dd_test* t)
{
	enum
	{
		EMBD = 17,
		VOCAB = 5
	};
	uint16_t table[VOCAB * EMBD];
	float y[EMBD];
	llmcpu_tensor tensor;
	bool ok = true;
	llmcpu_test_random r = llmcpu_test_random_make(0xE3B0);
	for (size_t i = 0; i < VOCAB * EMBD; ++i)
	{
		table[i] = llmcpu_f32_to_bf16(llmcpu_test_uniform(&r, -2.0f, 2.0f));
	}
	tensor = llmcpu_test_matrix(LLMCPU_TYPE_BF16, VOCAB, EMBD, table);
	llmcpu_embed_row_bf16(&tensor, (dd_slice_f32){y, EMBD}, 3, 1.5f);
	for (size_t i = 0; i < EMBD; ++i)
	{
		ok = ok && llmcpu_test_close(y[i], llmcpu_bf16_to_f32(table[3 * EMBD + i]) * 1.5f, 1e-6f);
	}
	DD_EXPECT(t, ok);
}

static void test_embed_row_q8_0(dd_test* t)
{
	enum
	{
		EMBD = 64,
		VOCAB = 7
	};
	float src[VOCAB * EMBD];
	int8_t qs[VOCAB * EMBD];
	uint16_t scales[VOCAB * EMBD / 32];
	float y[EMBD];
	dd_slice_u8 packed;
	llmcpu_tensor tensor;
	bool ok = true;
	llmcpu_test_random r = llmcpu_test_random_make(0x0800);
	llmcpu_test_fill(&r, (dd_slice_f32){src, VOCAB * EMBD}, -2.0f, 2.0f);
	llmcpu_quantize_f32_to_q8_0((dd_view_f32){src, VOCAB * EMBD}, (llmcpu_slice_i8){qs, VOCAB * EMBD},
	                            (llmcpu_slice_bf16){scales, VOCAB * EMBD / 32});
	packed = llmcpu_test_pack_q8(t, dd_view_u8_make((const uint8_t*)(const void*)qs, VOCAB * EMBD),
	                             (dd_view_u16){scales, VOCAB * EMBD / 32});
	if (packed.len == 0)
	{
		return;
	}
	tensor = llmcpu_test_matrix(LLMCPU_TYPE_Q8_0, VOCAB, EMBD, packed.p);
	llmcpu_embed_row_q8_0(&tensor, (dd_slice_f32){y, EMBD}, 5, 0.75f);
	for (size_t i = 0; i < EMBD; ++i)
	{
		const size_t gi = 5 * EMBD + i;
		const float ref = (float)qs[gi] * llmcpu_bf16_to_f32(scales[5 * (EMBD / 32) + i / 32]) * 0.75f;
		/* The lookup is the dequantized row, and within Q8_0's error of the original. */
		ok = ok && llmcpu_test_close(y[i], ref, 1e-5f) && fabsf(y[i] - src[gi] * 0.75f) <= 0.05f;
	}
	DD_EXPECT(t, ok);
	llmcpu_test_bytes_free(t, packed);
}

static void test_embed_row_q4_s(dd_test* t)
{
	enum
	{
		EMBD = 64,
		VOCAB = 7,
		NBLOCKS = EMBD / 32
	};
	float src[VOCAB * EMBD];
	uint8_t qs[VOCAB * EMBD / 2];
	uint16_t scales[VOCAB * NBLOCKS];
	uint16_t biases[VOCAB * NBLOCKS];
	float y[EMBD];
	dd_slice_u8 packed;
	llmcpu_tensor tensor;
	bool ok = true;
	llmcpu_test_random r = llmcpu_test_random_make(0x0400);
	llmcpu_test_fill(&r, (dd_slice_f32){src, VOCAB * EMBD}, -2.0f, 2.0f);
	for (size_t v = 0; v < VOCAB; ++v)
	{
		llmcpu_quantize_f32_to_q4_s((dd_view_f32){src + v * EMBD, EMBD}, (dd_slice_u8){qs + v * (EMBD / 2), EMBD / 2},
		                            (llmcpu_slice_bf16){scales + v * NBLOCKS, NBLOCKS},
		                            (llmcpu_slice_bf16){biases + v * NBLOCKS, NBLOCKS});
	}
	packed = llmcpu_test_pack_q4(t, dd_view_u8_make(qs, sizeof qs), (dd_view_u16){scales, VOCAB * NBLOCKS},
	                             (dd_view_u16){biases, VOCAB * NBLOCKS});
	if (packed.len == 0)
	{
		return;
	}
	tensor = llmcpu_test_matrix(LLMCPU_TYPE_Q4_S, VOCAB, EMBD, packed.p);
	llmcpu_embed_row_q4_s(&tensor, (dd_slice_f32){y, EMBD}, 5, 0.75f);
	for (size_t b = 0; b < NBLOCKS; ++b)
	{
		const uint8_t* blk = qs + 5 * (EMBD / 2) + b * 16;
		const float sc = llmcpu_bf16_to_f32(scales[5 * NBLOCKS + b]);
		const float bi = llmcpu_bf16_to_f32(biases[5 * NBLOCKS + b]);
		for (size_t k = 0; k < 16; ++k)
		{
			ok = ok && llmcpu_test_close(y[b * 32 + k], (sc * (float)(blk[k] & 0x0F) + bi) * 0.75f, 1e-5f) &&
			     llmcpu_test_close(y[b * 32 + k + 16], (sc * (float)(blk[k] >> 4) + bi) * 0.75f, 1e-5f);
		}
	}
	/* Four bits over a spread of 4: at most half a step, about 0.13, from the original. */
	for (size_t i = 0; i < EMBD; ++i)
	{
		ok = ok && fabsf(y[i] - src[5 * EMBD + i] * 0.75f) <= 0.2f;
	}
	DD_EXPECT(t, ok);
	llmcpu_test_bytes_free(t, packed);
}

/* ---- mixture of experts, attention spans, embeddings, attention blocks -------------------------------------------- */

static void test_moe_top_k(dd_test* t)
{
	static const float p[6] = {0.10f, 0.30f, 0.05f, 0.30f, 0.20f, 0.05f};
	int32_t idx[3];
	float w[3];
	llmcpu_moe_top_k((dd_view_f32){p, 6}, (dd_slice_i32){idx, 3}, (dd_slice_f32){w, 3});
	/* 0.30 twice: the lower index first; then 0.20. */
	DD_EXPECT(t, idx[0] == 1 && idx[1] == 3 && idx[2] == 4);
	DD_EXPECT(t, llmcpu_test_close(w[0], 0.375f, 1e-6f) && llmcpu_test_close(w[1], 0.375f, 1e-6f) &&
	                 llmcpu_test_close(w[2], 0.25f, 1e-6f));
}

static void test_attn_span(dd_test* t)
{
	typedef struct span_case
	{
		bool causal;
		int32_t window;
		int32_t pos;
		int32_t n_seq;
		int32_t first;
		int32_t last;
	} span_case;
	static const span_case cases[] = {
		{true, 0, 5, 10, 0, 5},           /* causal: the prefix */
		{true, 3, 5, 10, 3, 5},           /* sliding: the last 3 positions */
		{true, 0, 5, 5, 0, 4},            /* MTP drafter: every key the target evaluated */
		{true, 3, 5, 5, 3, 4},            /* */
		{false, 0, 5, 10, 0, 9},          /* bidirectional: everything */
		{false, 4, 5, 10, 3, 7},          /* ...within |key - pos| <= window / 2 */
		{false, 4, 0, 10, 0, 2},          /* */
		{false, 4, 9, 10, 7, 9},          /* */
		{false, 512, 300, 1000, 44, 556}, /* */
	};
	for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i)
	{
		const span_case c = cases[i];
		int32_t first = -1;
		int32_t last = -1;
		llmcpu_model_attn_span(c.causal, c.window, c.pos, c.n_seq, &first, &last);
		DD_EXPECT(t, first == c.first && last == c.last);
	}
}

static void test_embedding_pool_normalize(dd_test* t)
{
	static const float rows[6] = {1, 2, 3, 4, 5, 6}; /* three tokens of two values */
	float out[2];
	float v[3] = {3, 4, 12};
	float z[2] = {0, 0};
	llmcpu_model_pool(LLMCPU_POOL_MEAN, (dd_view_f32){rows, 6}, 3, 2, (dd_slice_f32){out, 2});
	DD_EXPECT(t, out[0] == 3.0f && out[1] == 4.0f);
	llmcpu_model_pool(LLMCPU_POOL_CLS, (dd_view_f32){rows, 6}, 3, 2, (dd_slice_f32){out, 2});
	DD_EXPECT(t, out[0] == 1.0f && out[1] == 2.0f);
	llmcpu_model_pool(LLMCPU_POOL_LAST, (dd_view_f32){rows, 6}, 3, 2, (dd_slice_f32){out, 2});
	DD_EXPECT(t, out[0] == 5.0f && out[1] == 6.0f);
	/* A Matryoshka prefix is normalised on its own; all zeros stay zero. */
	llmcpu_model_l2_normalize((dd_slice_f32){v, 2});
	DD_EXPECT(t, llmcpu_test_close(v[0], 0.6f, 1e-6f) && llmcpu_test_close(v[1], 0.8f, 1e-6f) && v[2] == 12.0f);
	llmcpu_model_l2_normalize((dd_slice_f32){z, 2});
	DD_EXPECT(t, z[0] == 0.0f && z[1] == 0.0f);
}

/* Scalar softmax attention of group heads over n_keys K/V rows. */
static void ref_attention(dd_view_f32 q, const float* k, const float* v, size_t kv_stride, size_t n_keys, size_t hd,
                          size_t group, float scale, dd_slice_f32 scores, float* out)
{
	for (size_t h = 0; h < group; ++h)
	{
		double m = -1e300;
		double sum = 0.0;
		for (size_t tok = 0; tok < n_keys; ++tok)
		{
			double d = 0.0;
			for (size_t i = 0; i < hd; ++i)
			{
				d += (double)q.p[h * hd + i] * (double)k[tok * kv_stride + i];
			}
			scores.p[tok] = (float)(d * (double)scale);
			m = fmax(m, (double)scores.p[tok]);
		}
		for (size_t tok = 0; tok < n_keys; ++tok)
		{
			const double e = exp((double)scores.p[tok] - m);
			scores.p[tok] = (float)e;
			sum += e;
		}
		for (size_t i = 0; i < hd; ++i)
		{
			double o = 0.0;
			for (size_t tok = 0; tok < n_keys; ++tok)
			{
				o += (double)scores.p[tok] * (double)v[tok * kv_stride + i];
			}
			out[h * hd + i] = (float)(o / sum);
		}
	}
}

/* Blocks of keys merged in order give softmax attention over them all, with F32 and with BF16 K/V, and a head size off
 * the 8-wide path. */
static void test_attn_blocks(dd_test* t)
{
	enum
	{
		GROUP = 3,
		N_KV = 2,
		N_KEYS = 600,
		MAX_HD = 64
	};
	static const size_t head_dims[] = {64, 36};
	static const size_t blocks[] = {100, 256, 244};
	llmcpu_test_random r = llmcpu_test_random_make(7);
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	for (size_t b16 = 0; b16 < 2; ++b16)
	{
		for (size_t hi = 0; hi < 2; ++hi)
		{
			const bool bf16 = b16 == 1;
			const size_t hd = head_dims[hi];
			const size_t kv_stride = N_KV * hd;
			const float scale = 1.0f / sqrtf((float)hd);
			const size_t pw = GROUP * llmcpu_attn_part_floats(hd);
			const size_t esz = bf16 ? 2 : 4;
			const size_t total = N_KEYS * kv_stride * esz;
			float q[GROUP * MAX_HD];
			float out[GROUP * MAX_HD];
			float ref[GROUP * MAX_HD];
			dd_slice_f32 kf = llmcpu_test_floats(t, N_KEYS * kv_stride);
			dd_slice_f32 vf = llmcpu_test_floats(t, N_KEYS * kv_stride);
			dd_slice_u8 kb = llmcpu_test_bytes(t, N_KEYS * kv_stride * 2);
			dd_slice_u8 vb = llmcpu_test_bytes(t, N_KEYS * kv_stride * 2);
			dd_slice_f32 scores = llmcpu_test_floats(t, GROUP * 256 > N_KEYS ? GROUP * 256 : N_KEYS);
			dd_slice_f32 acc = llmcpu_test_floats(t, pw);
			dd_slice_f32 part = llmcpu_test_floats(t, pw);
			if (kf.len != 0 && vf.len != 0 && kb.len != 0 && vb.len != 0 && scores.len != 0 && acc.len != 0 &&
			    part.len != 0)
			{
				uint16_t* kbits = (uint16_t*)(void*)kb.p;
				uint16_t* vbits = (uint16_t*)(void*)vb.p;
				const uint8_t* kp;
				const uint8_t* vp;
				size_t k0 = 0;
				bool ok = true;
				for (size_t i = 0; i < GROUP * hd; ++i)
				{
					q[i] = llmcpu_test_normal(&r);
				}
				for (size_t i = 0; i < kf.len; ++i)
				{
					kf.p[i] = 2.0f * llmcpu_test_normal(&r);
					vf.p[i] = llmcpu_test_normal(&r);
					kbits[i] = llmcpu_f32_to_bf16(kf.p[i]);
					vbits[i] = llmcpu_f32_to_bf16(vf.p[i]);
					if (bf16)
					{
						kf.p[i] = llmcpu_bf16_to_f32(kbits[i]);
						vf.p[i] = llmcpu_bf16_to_f32(vbits[i]);
					}
				}
				kp = bf16 ? kb.p : (const uint8_t*)(const void*)kf.p;
				vp = bf16 ? vb.p : (const uint8_t*)(const void*)vf.p;
				/* KV head 1, in blocks of 100, 256 and 244 keys. */
				for (size_t bi = 0; bi < 3; ++bi)
				{
					const size_t n = blocks[bi];
					const size_t at = (k0 * kv_stride + hd) * esz;
					llmcpu_attn_kv kv;
					kv.k = dd_view_u8_make(kp + at, total - at);
					kv.v = dd_view_u8_make(vp + at, total - at);
					kv.stride = kv_stride;
					kv.bf16 = bf16;
					llmcpu_attn_block((dd_view_f32){q, GROUP * hd}, hd, kv, n, hd, GROUP, scale,
					                  (dd_slice_f32){scores.p, GROUP * 256}, k0 == 0 ? acc : part);
					if (k0 > 0)
					{
						llmcpu_attn_merge(acc, llmcpu_test_view(part), hd, GROUP);
					}
					k0 += n;
				}
				llmcpu_attn_finish((dd_slice_f32){out, GROUP * hd}, hd, llmcpu_test_view(acc), hd, GROUP);
				ref_attention((dd_view_f32){q, GROUP * hd}, kf.p + hd, vf.p + hd, kv_stride, N_KEYS, hd, GROUP, scale,
				              scores, ref);
				for (size_t i = 0; i < GROUP * hd; ++i)
				{
					ok = ok && fabsf(out[i] - ref[i]) <= 1e-4f * (1.0f + fabsf(ref[i]));
				}
				DD_EXPECT(t, ok);
			}
			llmcpu_test_floats_free(t, kf);
			llmcpu_test_floats_free(t, vf);
			llmcpu_test_bytes_free(t, kb);
			llmcpu_test_bytes_free(t, vb);
			llmcpu_test_floats_free(t, scores);
			llmcpu_test_floats_free(t, acc);
			llmcpu_test_floats_free(t, part);
		}
	}
}

static const dd_test_case llmcpu_kernel_cases[] = {
	{"gelu_f32", test_gelu_f32},
	{"softmax_f32", test_softmax_f32},
	{"layernorm_f32", test_layernorm_f32},
	{"rmsnorm_f32", test_rmsnorm_f32},
	{"bf16_round_trip", test_bf16_round_trip},
	{"bf16_to_f32_row", test_bf16_to_f32_row},
	{"gemv_bf16w_f32x", test_gemv_bf16w_f32x},
	{"gemv_bf16w_argmax_f32x", test_gemv_bf16w_argmax_f32x},
	{"q8_0_quantize_roundtrip", test_q8_0_quantize_roundtrip},
	{"gemv_q8_0", test_gemv_q8_0},
	{"q4_s_quantize_roundtrip", test_q4_s_quantize_roundtrip},
	{"gemv_q4_s", test_gemv_q4_s},
	{"gemv_quant_non_finite", test_gemv_quant_non_finite},
	{"gemv_f32_batch", test_gemv_f32_batch},
	{"dispatch_runs_once", test_dispatch_runs_once},
	{"dequantize_q8_0", test_dequantize_q8_0},
	{"dequantize_legacy", test_dequantize_legacy},
	{"dequantize_q4_k", test_dequantize_q4_k},
	{"dequantize_q5_k", test_dequantize_q5_k},
	{"fp16_subnormal_dequant", test_fp16_subnormal_dequant},
	{"dequantize_q6_k", test_dequantize_q6_k},
	{"swiglu_f32", test_swiglu_f32},
	{"mul_sigmoid_f32", test_mul_sigmoid_f32},
	{"l2norm_multi_f32", test_l2norm_multi_f32},
	{"conv1d_silu_f32", test_conv1d_silu_f32},
	{"delta_rule_f32", test_delta_rule_f32},
	{"rope_f32", test_rope_f32},
	{"softcap_f32", test_softcap_f32},
	{"embed_row_bf16", test_embed_row_bf16},
	{"embed_row_q8_0", test_embed_row_q8_0},
	{"embed_row_q4_s", test_embed_row_q4_s},
	{"moe_top_k", test_moe_top_k},
	{"attn_span", test_attn_span},
	{"embedding_pool_normalize", test_embedding_pool_normalize},
	{"attn_blocks", test_attn_blocks},
};

const dd_test_suite llmcpu_kernel_suite = {"llmcpu_kernel", llmcpu_kernel_cases,
                                           sizeof llmcpu_kernel_cases / sizeof llmcpu_kernel_cases[0]};
