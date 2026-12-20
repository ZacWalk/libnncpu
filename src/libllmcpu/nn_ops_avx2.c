/* nn_ops_avx2.c - the AVX2/FMA kernels of nn_ops, fenced: the only file with intrinsics. Compiled with /arch:AVX2
 * (-mavx2 -mfma -mf16c elsewhere). Each kernel fixes its lanes, its accumulators, its FMA placement, its reduction
 * tree and the scalar tails after its vector loops, so its bits do not depend on the thread count.
 *
 * Reads: the views the caller passes. Writes: the slices the caller passes, and nothing else. No allocation. */

#include "nn_ops.h"
#include "nn_ops_attn.h"

#include <immintrin.h>
#include <math.h>
#include <string.h>

/* The sum of the eight lanes of v, reduced as ((l0 + l4) + (l1 + l5)) + ((l2 + l6) + (l3 + l7)). */
static inline float hsum_ymm(const __m256 v)
{
	const __m128 hi = _mm256_extractf128_ps(v, 1);
	const __m128 lo = _mm256_castps256_ps128(v);
	__m128 s = _mm_add_ps(lo, hi);
	s = _mm_hadd_ps(s, s);
	s = _mm_hadd_ps(s, s);
	return _mm_cvtss_f32(s);
}

static inline float hmax_ymm(const __m256 v)
{
	const __m128 hi = _mm256_extractf128_ps(v, 1);
	const __m128 lo = _mm256_castps256_ps128(v);
	__m128 m = _mm_max_ps(lo, hi);
	m = _mm_max_ps(m, _mm_movehl_ps(m, m));
	m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
	return _mm_cvtss_f32(m);
}

/* exp(x) by range reduction x = n ln 2 + r, a degree-5 polynomial for exp(r), and an integer add into the exponent. Max
 * relative error ~3e-7 on [-87.3, 88.7]; the clamp saturates the rest. */
static inline __m256 exp_ps(__m256 x)
{
	const __m256 v_lo = _mm256_set1_ps(-87.336544f);
	const __m256 v_hi = _mm256_set1_ps(88.722839f);
	x = _mm256_min_ps(_mm256_max_ps(x, v_lo), v_hi);

	const __m256 LOG2EF = _mm256_set1_ps(1.44269504088896341f);
	const __m256 C1 = _mm256_set1_ps(0.693359375f);
	const __m256 C2 = _mm256_set1_ps(-2.12194440e-4f);
	const __m256 ONE = _mm256_set1_ps(1.0f);

	__m256 fx = _mm256_mul_ps(x, LOG2EF);
	fx = _mm256_round_ps(fx, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

	__m256 r = _mm256_fnmadd_ps(fx, C1, x);
	r = _mm256_fnmadd_ps(fx, C2, r);

	const __m256 P0 = _mm256_set1_ps(1.9875691500e-4f);
	const __m256 P1 = _mm256_set1_ps(1.3981999507e-3f);
	const __m256 P2 = _mm256_set1_ps(8.3334519073e-3f);
	const __m256 P3 = _mm256_set1_ps(4.1665795894e-2f);
	const __m256 P4 = _mm256_set1_ps(1.6666665459e-1f);
	const __m256 P5 = _mm256_set1_ps(5.0000001201e-1f);

	__m256 y = _mm256_fmadd_ps(P0, r, P1);
	y = _mm256_fmadd_ps(y, r, P2);
	y = _mm256_fmadd_ps(y, r, P3);
	y = _mm256_fmadd_ps(y, r, P4);
	y = _mm256_fmadd_ps(y, r, P5);
	const __m256 r2 = _mm256_mul_ps(r, r);
	y = _mm256_fmadd_ps(y, r2, r);
	y = _mm256_add_ps(y, ONE);

	const __m256i emm = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f)), 23);
	return _mm256_mul_ps(y, _mm256_castsi256_ps(emm));
}

/* sigmoid(g) = 1 / (1 + exp(-g)), with the negation as 0 - g. */
static inline __m256 sigmoid_ps(__m256 g)
{
	const __m256 one = _mm256_set1_ps(1.0f);
	const __m256 e = exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), g));
	return _mm256_div_ps(one, _mm256_add_ps(one, e));
}

/* The tanh of GELU's argument u = sqrt(2/pi) (v + 0.044715 v^3), by the Pade[7/6] form over [-5, 5] that saturates to
 * sign(u) beyond. Accuracy: < 5e-4 absolute in GELU's output. */
static inline __m256 gelu_tanh_ps(__m256 v)
{
	const __m256 v_a = _mm256_set1_ps(0.044715f);
	const __m256 v_c = _mm256_set1_ps(0.79788456080286535f);
	const __m256 v_one = _mm256_set1_ps(1.0f);
	const __m256 v_135135 = _mm256_set1_ps(135135.0f);
	const __m256 v_17325 = _mm256_set1_ps(17325.0f);
	const __m256 v_378 = _mm256_set1_ps(378.0f);
	const __m256 v_62370 = _mm256_set1_ps(62370.0f);
	const __m256 v_3150 = _mm256_set1_ps(3150.0f);
	const __m256 v_28 = _mm256_set1_ps(28.0f);
	const __m256 v_5 = _mm256_set1_ps(5.0f);
	const __m256 v_sign_mask = _mm256_set1_ps(-0.0f);

	const __m256 v2 = _mm256_mul_ps(v, v);
	const __m256 v3 = _mm256_mul_ps(v2, v);
	const __m256 u = _mm256_mul_ps(v_c, _mm256_fmadd_ps(v_a, v3, v));

	const __m256 u2 = _mm256_mul_ps(u, u);
	const __m256 u4 = _mm256_mul_ps(u2, u2);
	const __m256 u6 = _mm256_mul_ps(u4, u2);

	__m256 num = _mm256_add_ps(u6, _mm256_fmadd_ps(v_378, u4, _mm256_fmadd_ps(v_17325, u2, v_135135)));
	num = _mm256_mul_ps(u, num);
	const __m256 den = _mm256_fmadd_ps(v_28, u6, _mm256_fmadd_ps(v_3150, u4, _mm256_fmadd_ps(v_62370, u2, v_135135)));
	const __m256 t_pade = _mm256_div_ps(num, den);

	const __m256 u_abs = _mm256_andnot_ps(v_sign_mask, u);
	const __m256 sat = _mm256_cmp_ps(u_abs, v_5, _CMP_GE_OQ);
	const __m256 sign_u = _mm256_or_ps(_mm256_and_ps(u, v_sign_mask), v_one);
	return _mm256_blendv_ps(t_pade, sign_u, sat);
}

/* The scalar GELU of a tail element: the same formula with the library's tanh. */
static inline float gelu_scalar(float v)
{
	const float SQRT_2_OVER_PI = 0.79788456080286535f;
	const float GELU_COEF_A = 0.044715f;
	const float u = SQRT_2_OVER_PI * (v + GELU_COEF_A * v * v * v);
	return 0.5f * v * (1.0f + tanhf(u));
}

void llmcpu_gelu_f32(dd_slice_f32 y, dd_view_f32 x)
{
	LLMCPU_CHECK(x.len == y.len);
	const size_t n = y.len;
	const __m256 v_half = _mm256_set1_ps(0.5f);
	const __m256 v_one = _mm256_set1_ps(1.0f);

	size_t i = 0;
	const size_t np = n & ~(size_t)7;
	for (; i < np; i += 8)
	{
		const __m256 v = _mm256_loadu_ps(x.p + i);
		const __m256 t = gelu_tanh_ps(v);
		_mm256_storeu_ps(y.p + i, _mm256_mul_ps(_mm256_mul_ps(v_half, v), _mm256_add_ps(v_one, t)));
	}
	for (; i < n; ++i)
	{
		y.p[i] = gelu_scalar(x.p[i]);
	}
}

void llmcpu_gelu_mul_f32(dd_slice_f32 y, dd_view_f32 gate, dd_view_f32 up)
{
	LLMCPU_CHECK(gate.len == y.len && up.len == y.len);
	const size_t n = y.len;
	const __m256 v_half = _mm256_set1_ps(0.5f);
	const __m256 v_one = _mm256_set1_ps(1.0f);

	size_t i = 0;
	const size_t np = n & ~(size_t)7;
	for (; i < np; i += 8)
	{
		const __m256 v = _mm256_loadu_ps(gate.p + i);
		const __m256 u_hi = _mm256_loadu_ps(up.p + i);
		const __m256 t = gelu_tanh_ps(v);
		__m256 r = _mm256_mul_ps(_mm256_mul_ps(v_half, v), _mm256_add_ps(v_one, t));
		r = _mm256_mul_ps(r, u_hi);
		_mm256_storeu_ps(y.p + i, r);
	}
	for (; i < n; ++i)
	{
		y.p[i] = gelu_scalar(gate.p[i]) * up.p[i];
	}
}

void llmcpu_softmax_f32_inplace(dd_slice_f32 p)
{
	const size_t n = p.len;
	if (n == 0)
	{
		return;
	}
	float* x = p.p;
	const float NEG_INF = -INFINITY;

	/* Pass 1: the max. */
	float m = NEG_INF;
	{
		size_t i = 0;
		if (n >= 8)
		{
			__m256 vmax = _mm256_loadu_ps(x);
			i = 8;
			for (; i + 8 <= n; i += 8)
			{
				vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(x + i));
			}
			m = hmax_ymm(vmax);
		}
		for (; i < n; ++i)
		{
			if (x[i] > m)
			{
				m = x[i];
			}
		}
	}

	/* Pass 2: exp(x - m) and its sum. exp_ps clamps its argument, so -INFINITY lanes would come out as ~1e-38; they are
	 * masked to 0 explicitly, as the causal-mask contract requires. */
	double sum = 0.0;
	{
		const __m256 vm = _mm256_set1_ps(m);
		const __m256 vninf = _mm256_set1_ps(NEG_INF);
		__m256 vsum = _mm256_setzero_ps();
		size_t i = 0;
		for (; i + 8 <= n; i += 8)
		{
			const __m256 raw = _mm256_loadu_ps(x + i);
			__m256 v = exp_ps(_mm256_sub_ps(raw, vm));
			v = _mm256_andnot_ps(_mm256_cmp_ps(raw, vninf, _CMP_EQ_OQ), v);
			_mm256_storeu_ps(x + i, v);
			vsum = _mm256_add_ps(vsum, v);
		}
		sum = (double)hsum_ymm(vsum);
		for (; i < n; ++i)
		{
			if (x[i] == NEG_INF)
			{
				x[i] = 0.0f;
			}
			else
			{
				const float v = expf(x[i] - m);
				x[i] = v;
				sum += (double)v;
			}
		}
	}

	/* Pass 3: scale by 1/sum. A zero sum (every input -INFINITY) leaves the zeros of pass 2, with no NaN. */
	const float inv = sum > 0.0 ? (float)(1.0 / sum) : 0.0f;
	const __m256 vinv = _mm256_set1_ps(inv);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		_mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv));
	}
	for (; i < n; ++i)
	{
		x[i] *= inv;
	}
}

void llmcpu_layernorm_f32(dd_slice_f32 y, dd_view_f32 x, float eps)
{
	LLMCPU_CHECK(x.len == y.len);
	const size_t n = y.len;
	if (n == 0)
	{
		return;
	}

	double mean = 0.0;
	{
		size_t i = 0;
		if (n >= 8)
		{
			__m256 vs = _mm256_setzero_ps();
			for (; i + 8 <= n; i += 8)
			{
				vs = _mm256_add_ps(vs, _mm256_loadu_ps(x.p + i));
			}
			mean = (double)hsum_ymm(vs);
		}
		for (; i < n; ++i)
		{
			mean += (double)x.p[i];
		}
		mean /= (double)n;
	}

	double sum2 = 0.0;
	{
		const __m256 vmean = _mm256_set1_ps((float)mean);
		__m256 vs2 = _mm256_setzero_ps();
		size_t i = 0;
		for (; i + 8 <= n; i += 8)
		{
			const __m256 v = _mm256_sub_ps(_mm256_loadu_ps(x.p + i), vmean);
			_mm256_storeu_ps(y.p + i, v);
			vs2 = _mm256_fmadd_ps(v, v, vs2);
		}
		sum2 = (double)hsum_ymm(vs2);
		for (; i < n; ++i)
		{
			const float v = (float)((double)x.p[i] - mean);
			y.p[i] = v;
			sum2 += (double)v * (double)v;
		}
	}

	const float scale = (float)(1.0 / sqrt(sum2 / (double)n + (double)eps));
	const __m256 vscale = _mm256_set1_ps(scale);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		_mm256_storeu_ps(y.p + i, _mm256_mul_ps(_mm256_loadu_ps(y.p + i), vscale));
	}
	for (; i < n; ++i)
	{
		y.p[i] *= scale;
	}
}

void llmcpu_rmsnorm_f32(dd_slice_f32 y, dd_view_f32 x, float eps)
{
	LLMCPU_CHECK(x.len == y.len);
	const size_t n = y.len;
	if (n == 0)
	{
		return;
	}

	double sum2 = 0.0;
	{
		size_t i = 0;
		if (n >= 8)
		{
			__m256 vs2 = _mm256_setzero_ps();
			for (; i + 8 <= n; i += 8)
			{
				const __m256 v = _mm256_loadu_ps(x.p + i);
				vs2 = _mm256_fmadd_ps(v, v, vs2);
			}
			sum2 = (double)hsum_ymm(vs2);
		}
		for (; i < n; ++i)
		{
			sum2 += (double)x.p[i] * (double)x.p[i];
		}
	}

	const float scale = (float)(1.0 / sqrt(sum2 / (double)n + (double)eps));
	const __m256 vscale = _mm256_set1_ps(scale);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		_mm256_storeu_ps(y.p + i, _mm256_mul_ps(_mm256_loadu_ps(x.p + i), vscale));
	}
	for (; i < n; ++i)
	{
		y.p[i] = x.p[i] * scale;
	}
}

void llmcpu_rmsnorm_gamma_multi_f32(dd_slice_f32 y, dd_view_f32 x, size_t n_groups, size_t dim, dd_view_f32 gamma,
                                    float eps)
{
	LLMCPU_CHECK(x.len >= n_groups * dim && y.len >= n_groups * dim && gamma.len >= dim);
	if (n_groups == 0 || dim == 0)
	{
		return;
	}
	const float inv_dim = 1.0f / (float)dim;
	for (size_t g = 0; g < n_groups; ++g)
	{
		const float* xg = x.p + g * dim;
		float* yg = y.p + g * dim;

		double sum2 = 0.0;
		{
			size_t i = 0;
			if (dim >= 8)
			{
				__m256 vs2 = _mm256_setzero_ps();
				for (; i + 8 <= dim; i += 8)
				{
					const __m256 v = _mm256_loadu_ps(xg + i);
					vs2 = _mm256_fmadd_ps(v, v, vs2);
				}
				sum2 = (double)hsum_ymm(vs2);
			}
			for (; i < dim; ++i)
			{
				sum2 += (double)xg[i] * (double)xg[i];
			}
		}
		const float scale = (float)(1.0 / sqrt(sum2 * (double)inv_dim + (double)eps));

		/* The second pass multiplies by the scale, then by gamma, element by element. */
		const __m256 vscale = _mm256_set1_ps(scale);
		size_t i = 0;
		for (; i + 8 <= dim; i += 8)
		{
			__m256 v = _mm256_loadu_ps(xg + i);
			v = _mm256_mul_ps(v, vscale);
			v = _mm256_mul_ps(v, _mm256_loadu_ps(gamma.p + i));
			_mm256_storeu_ps(yg + i, v);
		}
		for (; i < dim; ++i)
		{
			yg[i] = xg[i] * scale * gamma.p[i];
		}
	}
}

/* The four-accumulator dot product: 32 elements a step into four accumulators, then the 8-wide tail into the first. */
static float dot_f32_raw(const float* a, const float* b, size_t n)
{
	size_t i = 0;
	__m256 s0 = _mm256_setzero_ps();
	__m256 s1 = _mm256_setzero_ps();
	__m256 s2 = _mm256_setzero_ps();
	__m256 s3 = _mm256_setzero_ps();
	for (; i + 32 <= n; i += 32)
	{
		s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0), _mm256_loadu_ps(b + i + 0), s0);
		s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
		s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
		s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
	}
	for (; i + 8 <= n; i += 8)
	{
		s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
	}
	s0 = _mm256_add_ps(s0, s1);
	s2 = _mm256_add_ps(s2, s3);
	s0 = _mm256_add_ps(s0, s2);
	float acc = hsum_ymm(s0);
	for (; i < n; ++i)
	{
		acc += a[i] * b[i];
	}
	return acc;
}

float llmcpu_dot_f32_simd(dd_view_f32 a, dd_view_f32 b)
{
	LLMCPU_CHECK(a.len == b.len);
	return dot_f32_raw(a.p, b.p, a.len);
}

float llmcpu_dot_bf16_f32_simd(llmcpu_view_bf16 a, dd_view_f32 b)
{
	LLMCPU_CHECK(a.len == b.len);
	const size_t n = a.len;
	__m256 acc = _mm256_setzero_ps();
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		const __m128i raw = _mm_loadu_si128((const __m128i*)(a.p + i));
		const __m256i wide = _mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16);
		acc = _mm256_fmadd_ps(_mm256_castsi256_ps(wide), _mm256_loadu_ps(b.p + i), acc);
	}
	float s = hsum_ymm(acc);
	for (; i < n; ++i)
	{
		s += llmcpu_bf16_to_f32(a.p[i]) * b.p[i];
	}
	return s;
}

void llmcpu_block_sums_f32(dd_view_f32 x, dd_slice_f32 out)
{
	const size_t n = x.len;
	LLMCPU_CHECK(n > 0 && n % 32 == 0 && out.len == n / 32);
	for (size_t b = 0; b < n; b += 32)
	{
		__m256 acc = _mm256_loadu_ps(x.p + b);
		acc = _mm256_add_ps(acc, _mm256_loadu_ps(x.p + b + 8));
		acc = _mm256_add_ps(acc, _mm256_loadu_ps(x.p + b + 16));
		acc = _mm256_add_ps(acc, _mm256_loadu_ps(x.p + b + 24));
		out.p[b / 32] = hsum_ymm(acc);
	}
}

void llmcpu_swiglu_f32(dd_slice_f32 y, dd_view_f32 gate, dd_view_f32 up)
{
	LLMCPU_CHECK(gate.len == y.len && up.len == y.len);
	const size_t n = y.len;
	size_t i = 0;
	const size_t np = n & ~(size_t)7;
	for (; i < np; i += 8)
	{
		const __m256 g = _mm256_loadu_ps(gate.p + i);
		const __m256 r = _mm256_mul_ps(_mm256_mul_ps(g, sigmoid_ps(g)), _mm256_loadu_ps(up.p + i));
		_mm256_storeu_ps(y.p + i, r);
	}
	for (; i < n; ++i)
	{
		const float g = gate.p[i];
		y.p[i] = g / (1.0f + expf(-g)) * up.p[i];
	}
}

void llmcpu_mul_sigmoid_f32(dd_slice_f32 y, dd_view_f32 g)
{
	LLMCPU_CHECK(g.len == y.len);
	const size_t n = y.len;
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		_mm256_storeu_ps(y.p + i, _mm256_mul_ps(_mm256_loadu_ps(y.p + i), sigmoid_ps(_mm256_loadu_ps(g.p + i))));
	}
	for (; i < n; ++i)
	{
		y.p[i] /= 1.0f + expf(-g.p[i]);
	}
}

void llmcpu_l2norm_multi_f32(dd_slice_f32 x, size_t n_groups, size_t dim, float eps, float scale)
{
	LLMCPU_CHECK(x.len >= n_groups * dim);
	for (size_t g = 0; g < n_groups; ++g)
	{
		float* xg = x.p + g * dim;
		const float ss = dot_f32_raw(xg, xg, dim);
		const float s = scale / sqrtf(ss + eps);
		const __m256 vs = _mm256_set1_ps(s);
		size_t i = 0;
		for (; i + 8 <= dim; i += 8)
		{
			_mm256_storeu_ps(xg + i, _mm256_mul_ps(_mm256_loadu_ps(xg + i), vs));
		}
		for (; i < dim; ++i)
		{
			xg[i] *= s;
		}
	}
}

void llmcpu_conv1d_silu_f32(dd_slice_f32 y, dd_view_f32 x, dd_view_f32 w, size_t n_tok, size_t ch, size_t k)
{
	LLMCPU_CHECK(k > 0 && y.len >= n_tok * ch && x.len >= (k - 1 + n_tok) * ch && w.len >= k * ch);
	const __m256 one = _mm256_set1_ps(1.0f);
	for (size_t t = 0; t < n_tok; ++t)
	{
		const float* xt = x.p + t * ch;
		float* yt = y.p + t * ch;
		size_t c = 0;
		for (; c + 8 <= ch; c += 8)
		{
			__m256 acc = _mm256_setzero_ps();
			for (size_t j = 0; j < k; ++j)
			{
				acc = _mm256_fmadd_ps(_mm256_loadu_ps(w.p + j * ch + c), _mm256_loadu_ps(xt + j * ch + c), acc);
			}
			const __m256 e = exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), acc));
			_mm256_storeu_ps(yt + c, _mm256_div_ps(acc, _mm256_add_ps(one, e)));
		}
		for (; c < ch; ++c)
		{
			float acc = 0.0f;
			for (size_t j = 0; j < k; ++j)
			{
				acc += w.p[j * ch + c] * xt[j * ch + c];
			}
			yt[c] = acc / (1.0f + expf(-acc));
		}
	}
}

void llmcpu_delta_rule_f32(dd_slice_f32 S, dd_view_f32 q, dd_view_f32 k, dd_view_f32 v, float decay, float beta,
                           dd_slice_f32 o)
{
	const size_t d_k = q.len;
	const size_t d_v = v.len;
	LLMCPU_CHECK(k.len == d_k && o.len == d_v && S.len == d_v * d_k);
	const __m256 vdecay = _mm256_set1_ps(decay);
	for (size_t j = 0; j < d_v; ++j)
	{
		float* row = S.p + j * d_k;
		/* The decayed row's projection on k, then the step towards v[j]. */
		const float delta = beta * (v.p[j] - decay * dot_f32_raw(row, k.p, d_k));
		const __m256 vdelta = _mm256_set1_ps(delta);
		__m256 acc0 = _mm256_setzero_ps();
		__m256 acc1 = _mm256_setzero_ps();
		size_t i = 0;
		for (; i + 16 <= d_k; i += 16)
		{
			const __m256 s0 = _mm256_fmadd_ps(vdelta, _mm256_loadu_ps(k.p + i),
			                                  _mm256_mul_ps(_mm256_loadu_ps(row + i), vdecay));
			const __m256 s1 = _mm256_fmadd_ps(vdelta, _mm256_loadu_ps(k.p + i + 8),
			                                  _mm256_mul_ps(_mm256_loadu_ps(row + i + 8), vdecay));
			_mm256_storeu_ps(row + i, s0);
			_mm256_storeu_ps(row + i + 8, s1);
			acc0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(q.p + i), acc0);
			acc1 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(q.p + i + 8), acc1);
		}
		for (; i + 8 <= d_k; i += 8)
		{
			const __m256 s0 = _mm256_fmadd_ps(vdelta, _mm256_loadu_ps(k.p + i),
			                                  _mm256_mul_ps(_mm256_loadu_ps(row + i), vdecay));
			_mm256_storeu_ps(row + i, s0);
			acc0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(q.p + i), acc0);
		}
		float out = hsum_ymm(_mm256_add_ps(acc0, acc1));
		for (; i < d_k; ++i)
		{
			const float s = row[i] * decay + delta * k.p[i];
			row[i] = s;
			out += s * q.p[i];
		}
		o.p[j] = out;
	}
}

/* ---- blocked attention ---------------------------------------------------- */

/* One lane group of K or V: eight elements of BF16 widened by a shift, or eight F32. */
static inline __m256 load8_kv(const uint8_t* p, bool bf16)
{
	if (bf16)
	{
		const __m128i h = _mm_loadu_si128((const __m128i*)p);
		return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
	}
	return _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*)p));
}

static inline float kv_scalar(const uint8_t* p, bool bf16)
{
	float f;
	if (bf16)
	{
		uint16_t h;
		memcpy(&h, p, sizeof h);
		const uint32_t u = (uint32_t)h << 16;
		memcpy(&f, &u, sizeof f);
	}
	else
	{
		memcpy(&f, p, sizeof f);
	}
	return f;
}

/* The scores of one key row against nh query heads at once, so the row is loaded, and widened for BF16, once for all of
 * them. The score of head g for key t goes to scores[g * n_keys + t]. */
static inline void attn_scores(const float* q, size_t q_stride, const uint8_t* k, bool bf16, size_t hd, float scale,
                               float* scores, size_t n_keys, size_t t, size_t nh)
{
	__m256 acc[4];
	for (size_t g = 0; g < nh; ++g)
	{
		acc[g] = _mm256_setzero_ps();
	}
	const size_t hd8 = hd & ~(size_t)7;
	const size_t es = bf16 ? 2 : 4;
	for (size_t i = 0; i < hd8; i += 8)
	{
		const __m256 kv = load8_kv(k + i * es, bf16);
		for (size_t g = 0; g < nh; ++g)
		{
			acc[g] = _mm256_fmadd_ps(_mm256_loadu_ps(q + g * q_stride + i), kv, acc[g]);
		}
	}
	for (size_t g = 0; g < nh; ++g)
	{
		float s = hsum_ymm(acc[g]);
		for (size_t i = hd8; i < hd; ++i)
		{
			s += q[g * q_stride + i] * kv_scalar(k + i * es, bf16);
		}
		scores[g * n_keys + t] = s * scale;
	}
}

static inline void attn_block_impl(const float* q, size_t q_stride, const uint8_t* K, const uint8_t* V,
                                   size_t kv_stride, bool bf16, size_t n_keys, size_t hd, size_t n_heads, float scale,
                                   float* scores, float* part)
{
	const size_t pw = llmcpu_attn_part_floats(hd);
	const size_t hd8 = hd & ~(size_t)7;
	const size_t es = bf16 ? 2 : 4;

	/* Scores: each key row once, for all the heads. Four heads per pass, then the remainder. */
	for (size_t t = 0; t < n_keys; ++t)
	{
		const uint8_t* k = K + t * kv_stride * es;
		size_t h = 0;
		for (; h + 4 <= n_heads; h += 4)
		{
			attn_scores(q + h * q_stride, q_stride, k, bf16, hd, scale, scores + h * n_keys, n_keys, t, 4);
		}
		const float* qh = q + h * q_stride;
		float* sh = scores + h * n_keys;
		switch (n_heads - h)
		{
		case 3: attn_scores(qh, q_stride, k, bf16, hd, scale, sh, n_keys, t, 3); break;
		case 2: attn_scores(qh, q_stride, k, bf16, hd, scale, sh, n_keys, t, 2); break;
		case 1: attn_scores(qh, q_stride, k, bf16, hd, scale, sh, n_keys, t, 1); break;
		default: break;
		}
	}

	/* Each head's weights exp(s - m), with m the block's own max. */
	for (size_t h = 0; h < n_heads; ++h)
	{
		float* s = scores + h * n_keys;
		float m = s[0];
		for (size_t t = 1; t < n_keys; ++t)
		{
			m = (m < s[t]) ? s[t] : m;
		}
		const __m256 vm = _mm256_set1_ps(m);
		__m256 vsum = _mm256_setzero_ps();
		size_t t = 0;
		for (; t + 8 <= n_keys; t += 8)
		{
			const __m256 w = exp_ps(_mm256_sub_ps(_mm256_loadu_ps(s + t), vm));
			_mm256_storeu_ps(s + t, w);
			vsum = _mm256_add_ps(vsum, w);
		}
		float l = hsum_ymm(vsum);
		for (; t < n_keys; ++t)
		{
			s[t] = expf(s[t] - m);
			l += s[t];
		}
		part[h * pw + hd] = m;
		part[h * pw + hd + 1] = l;
	}

	/* The weighted sum of V rows, key outermost so each row is read once for all the heads: the first row writes, the
	 * rest accumulate. */
	for (size_t t = 0; t < n_keys; ++t)
	{
		const uint8_t* vr = V + t * kv_stride * es;
		for (size_t h = 0; h < n_heads; ++h)
		{
			const float w = scores[h * n_keys + t];
			const __m256 vw = _mm256_set1_ps(w);
			float* o = part + h * pw;
			size_t i = 0;
			if (t == 0)
			{
				for (; i < hd8; i += 8)
				{
					_mm256_storeu_ps(o + i, _mm256_mul_ps(vw, load8_kv(vr + i * es, bf16)));
				}
				for (; i < hd; ++i)
				{
					o[i] = w * kv_scalar(vr + i * es, bf16);
				}
			}
			else
			{
				for (; i < hd8; i += 8)
				{
					_mm256_storeu_ps(o + i, _mm256_fmadd_ps(vw, load8_kv(vr + i * es, bf16), _mm256_loadu_ps(o + i)));
				}
				for (; i < hd; ++i)
				{
					o[i] += w * kv_scalar(vr + i * es, bf16);
				}
			}
		}
	}
}

static void attn_block_f32(const float* q, size_t q_stride, const uint8_t* K, const uint8_t* V, size_t kv_stride,
                           size_t n_keys, size_t hd, size_t n_heads, float scale, float* scores, float* part)
{
	attn_block_impl(q, q_stride, K, V, kv_stride, false, n_keys, hd, n_heads, scale, scores, part);
}

static void attn_block_bf16(const float* q, size_t q_stride, const uint8_t* K, const uint8_t* V, size_t kv_stride,
                            size_t n_keys, size_t hd, size_t n_heads, float scale, float* scores, float* part)
{
	attn_block_impl(q, q_stride, K, V, kv_stride, true, n_keys, hd, n_heads, scale, scores, part);
}

void llmcpu_attn_block(dd_view_f32 q, size_t q_stride, llmcpu_attn_kv kv, size_t n_keys, size_t head_dim,
                       size_t n_heads, float scale, dd_slice_f32 scores, dd_slice_f32 part)
{
	if (n_keys == 0 || n_heads == 0)
	{
		return;
	}
	const size_t esize = kv.bf16 ? 2 : 4;
	LLMCPU_CHECK(head_dim > 0 && q_stride >= head_dim && kv.stride >= head_dim);
	LLMCPU_CHECK(q.len >= (n_heads - 1) * q_stride + head_dim);
	const size_t span = (n_keys - 1) * kv.stride + head_dim;
	LLMCPU_CHECK(kv.k.len >= span * esize && kv.v.len >= span * esize);
	LLMCPU_CHECK(scores.len >= n_heads * n_keys && part.len >= n_heads * llmcpu_attn_part_floats(head_dim));
	if (kv.bf16)
	{
		attn_block_bf16(q.p, q_stride, kv.k.p, kv.v.p, kv.stride, n_keys, head_dim, n_heads, scale, scores.p, part.p);
	}
	else
	{
		attn_block_f32(q.p, q_stride, kv.k.p, kv.v.p, kv.stride, n_keys, head_dim, n_heads, scale, scores.p, part.p);
	}
}

void llmcpu_attn_merge(dd_slice_f32 acc, dd_view_f32 part, size_t head_dim, size_t n_heads)
{
	const size_t pw = llmcpu_attn_part_floats(head_dim);
	LLMCPU_CHECK(acc.len >= n_heads * pw && part.len >= n_heads * pw);
	const size_t hd8 = head_dim & ~(size_t)7;
	for (size_t h = 0; h < n_heads; ++h)
	{
		float* a = acc.p + h * pw;
		const float* b = part.p + h * pw;
		const float m = (a[head_dim] < b[head_dim]) ? b[head_dim] : a[head_dim];
		const float ca = expf(a[head_dim] - m);
		const float cb = expf(b[head_dim] - m);
		const __m256 vca = _mm256_set1_ps(ca);
		const __m256 vcb = _mm256_set1_ps(cb);
		size_t i = 0;
		for (; i < hd8; i += 8)
		{
			_mm256_storeu_ps(a + i,
			                 _mm256_fmadd_ps(_mm256_loadu_ps(b + i), vcb, _mm256_mul_ps(_mm256_loadu_ps(a + i), vca)));
		}
		for (; i < head_dim; ++i)
		{
			a[i] = a[i] * ca + b[i] * cb;
		}
		a[head_dim] = m;
		a[head_dim + 1] = a[head_dim + 1] * ca + b[head_dim + 1] * cb;
	}
}
