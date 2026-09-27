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

/* ---- Q8_0 and Q4_S weights against int8 activations ----------------------------------------------------------------
 * Every path computes one thing for a row and a vector, block by block in order:
 *   s = sum(weight * x) of the block, exact in int32
 *   y = fma(s, scale * x_scale, y), then for Q4_S y = fma(bias, x_sum, y)
 * so a result does not depend on the path, the batch or the threads. */

enum
{
	LLMCPU_QUANT_TILE = 32,  /* the blocks of eight rows packed at a time: 8 KB of Q8_0 */
	LLMCPU_QUANT_TOKENS = 16 /* the vectors one packing of a tile serves */
};

/* A block no larger than this is all zeros in int8: its 127 / max could overflow. */
static const float llmcpu_quant_min = 1e-30f;

static inline int32_t hsum_epi32(__m256i v)
{
	__m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
	s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
	s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
	return _mm_cvtsi128_si32(s);
}

void llmcpu_quantize_x(dd_view_f32 x, int8_t* values, float* scales, float* sums)
{
	const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
	const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
	const __m256i ones8 = _mm256_set1_epi8(1);
	const __m256i ones16 = _mm256_set1_epi16(1);
	LLMCPU_CHECK(x.len % 32 == 0);
	for (size_t b = 0; b < x.len / 32; ++b)
	{
		__m256 v[4];
		__m256i top = _mm256_setzero_si256();
		for (size_t i = 0; i < 4; ++i)
		{
			v[i] = _mm256_loadu_ps(x.p + b * 32 + i * 8);
			/* Magnitudes compare as integers, where a NaN is above infinity: neither is lost. */
			top = _mm256_max_epi32(top, _mm256_and_si256(_mm256_castps_si256(v[i]), abs_mask));
		}
		__m128i m = _mm_max_epi32(_mm256_castsi256_si128(top), _mm256_extracti128_si256(top, 1));
		m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0x4E));
		m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0xB1));
		const float max = _mm_cvtss_f32(_mm_castsi128_ps(m));
		const float scale = max / 127.0f;
		const __m256 inverse = _mm256_set1_ps(max > llmcpu_quant_min ? 127.0f / max : 0.0f);
		__m256i q[4];
		for (size_t i = 0; i < 4; ++i)
		{
			q[i] = _mm256_cvtps_epi32(_mm256_mul_ps(v[i], inverse));
		}
		const __m256i packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]),
		                                                                      _mm256_packs_epi32(q[2], q[3])),
		                                                   order);
		_mm256_storeu_si256((__m256i*)(values + b * 32), packed);
		scales[b] = scale;
		if (sums != NULL)
		{
			sums[b] = (float)hsum_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, packed), ones16)) * scale;
		}
	}
}

static inline __m256 bf16x8_ps(__m128i v)
{
	return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
}

/* A block's 32 products, added up in fours. */
static inline __m256i q8_block_dot(const uint8_t* w, const int8_t* x)
{
	const __m256i q = _mm256_loadu_si256((const __m256i*)w);
	const __m256i v = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)x), q);
	return _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q), v), _mm256_set1_epi16(1));
}

static inline __m256i q4_block_dot(const uint8_t* w, const int8_t* x)
{
	const __m128i raw = _mm_loadu_si128((const __m128i*)w);
	const __m256i both = _mm256_inserti128_si256(_mm256_castsi128_si256(raw), _mm_srli_epi16(raw, 4), 1);
	const __m256i q = _mm256_and_si256(both, _mm256_set1_epi8(15));
	return _mm256_madd_epi16(_mm256_maddubs_epi16(q, _mm256_loadu_si256((const __m256i*)x)), _mm256_set1_epi16(1));
}

static inline __m256i quant_block_dot(const uint8_t* w, const int8_t* x, bool q4)
{
	return q4 ? q4_block_dot(w, x) : q8_block_dot(w, x);
}

/* One row against one vector, unpacked: a single vector waits for memory, and this reads one stream of it. */
static inline float quant_row(const llmcpu_quant_job* job, size_t r, bool q4)
{
	const size_t nblocks = job->cols / 32;
	const size_t block = q4 ? 16 : 32;
	const uint8_t* w = job->qs + r * nblocks * block;
	const uint16_t* scales = job->scales + r * nblocks;
	const uint16_t* biases = q4 ? job->biases + r * nblocks : NULL;
	const int8_t* x = job->x;
	__m128 y = _mm_setzero_ps();
	size_t b = 0;
	for (; b + 8 <= nblocks; b += 8)
	{
		__m256i s[8];
		_Alignas(32) float dot[8];
		_Alignas(32) float scale[8];
		_Alignas(32) float bias[8];
		for (size_t i = 0; i < 8; ++i)
		{
			s[i] = quant_block_dot(w + (b + i) * block, x + (b + i) * 32, q4);
		}
		const __m256i lo = _mm256_hadd_epi32(_mm256_hadd_epi32(s[0], s[1]), _mm256_hadd_epi32(s[2], s[3]));
		const __m256i hi = _mm256_hadd_epi32(_mm256_hadd_epi32(s[4], s[5]), _mm256_hadd_epi32(s[6], s[7]));
		const __m256i dots = _mm256_add_epi32(_mm256_permute2x128_si256(lo, hi, 0x20),
		                                      _mm256_permute2x128_si256(lo, hi, 0x31));
		_mm256_store_ps(dot, _mm256_cvtepi32_ps(dots));
		_mm256_store_ps(scale, _mm256_mul_ps(bf16x8_ps(_mm_loadu_si128((const __m128i*)(scales + b))),
		                                     _mm256_loadu_ps(job->x_scales + b)));
		if (q4)
		{
			_mm256_store_ps(bias, bf16x8_ps(_mm_loadu_si128((const __m128i*)(biases + b))));
		}
		for (size_t i = 0; i < 8; ++i)
		{
			y = _mm_fmadd_ss(_mm_load_ss(dot + i), _mm_load_ss(scale + i), y);
			if (q4)
			{
				y = _mm_fmadd_ss(_mm_load_ss(bias + i), _mm_load_ss(job->x_sums + b + i), y);
			}
		}
	}
	for (; b < nblocks; ++b)
	{
		const float dot = (float)hsum_epi32(quant_block_dot(w + b * block, x + b * 32, q4));
		const float scale = llmcpu_bf16_to_f32(scales[b]) * job->x_scales[b];
		y = _mm_fmadd_ss(_mm_set_ss(dot), _mm_set_ss(scale), y);
		if (q4)
		{
			y = _mm_fmadd_ss(_mm_set_ss(llmcpu_bf16_to_f32(biases[b])), _mm_set_ss(job->x_sums[b]), y);
		}
	}
	return _mm_cvtss_f32(y);
}

/* 16 bytes of each of eight rows, at `offset`, to four vectors: lane r of vector g is bytes 4g to 4g + 3 of row r. */
static inline void pack_bytes(const uint8_t* const rows[8], size_t offset, uint8_t* out)
{
	__m256i a[4];
	for (size_t i = 0; i < 4; ++i)
	{
		const __m128i lo = _mm_loadu_si128((const __m128i*)(rows[i] + offset));
		const __m128i hi = _mm_loadu_si128((const __m128i*)(rows[i + 4] + offset));
		a[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
	}
	const __m256i l0 = _mm256_unpacklo_epi32(a[0], a[1]);
	const __m256i h0 = _mm256_unpackhi_epi32(a[0], a[1]);
	const __m256i l1 = _mm256_unpacklo_epi32(a[2], a[3]);
	const __m256i h1 = _mm256_unpackhi_epi32(a[2], a[3]);
	_mm256_store_si256((__m256i*)out, _mm256_unpacklo_epi64(l0, l1));
	_mm256_store_si256((__m256i*)(out + 32), _mm256_unpackhi_epi64(l0, l1));
	_mm256_store_si256((__m256i*)(out + 64), _mm256_unpacklo_epi64(h0, h1));
	_mm256_store_si256((__m256i*)(out + 96), _mm256_unpackhi_epi64(h0, h1));
}

/* k BF16 values of each of eight rows to k vectors of floats, a row a lane. */
static void pack_bf16(const uint16_t* const rows[8], size_t offset, size_t k, float* out)
{
	size_t b = 0;
	for (; b + 8 <= k; b += 8)
	{
		__m128i a[8];
		__m128i t[8];
		for (size_t i = 0; i < 8; ++i)
		{
			a[i] = _mm_loadu_si128((const __m128i*)(rows[i] + offset + b));
		}
		for (size_t i = 0; i < 4; ++i)
		{
			t[i] = _mm_unpacklo_epi16(a[2 * i], a[2 * i + 1]);
			t[i + 4] = _mm_unpackhi_epi16(a[2 * i], a[2 * i + 1]);
		}
		for (size_t h = 0; h < 8; h += 4)
		{
			const __m128i l0 = _mm_unpacklo_epi32(t[h], t[h + 1]);
			const __m128i h0 = _mm_unpackhi_epi32(t[h], t[h + 1]);
			const __m128i l1 = _mm_unpacklo_epi32(t[h + 2], t[h + 3]);
			const __m128i h1 = _mm_unpackhi_epi32(t[h + 2], t[h + 3]);
			float* o = out + (b + h) * 8;
			_mm256_store_ps(o, bf16x8_ps(_mm_unpacklo_epi64(l0, l1)));
			_mm256_store_ps(o + 8, bf16x8_ps(_mm_unpackhi_epi64(l0, l1)));
			_mm256_store_ps(o + 16, bf16x8_ps(_mm_unpacklo_epi64(h0, h1)));
			_mm256_store_ps(o + 24, bf16x8_ps(_mm_unpackhi_epi64(h0, h1)));
		}
	}
	for (; b < k; ++b)
	{
		for (size_t i = 0; i < 8; ++i)
		{
			out[b * 8 + i] = llmcpu_bf16_to_f32(rows[i][offset + b]);
		}
	}
}

/* Blocks [first, first + n) of eight rows, packed. */
typedef struct quant_tile
{
	_Alignas(32) uint8_t w[LLMCPU_QUANT_TILE * 256];
	_Alignas(32) float scales[LLMCPU_QUANT_TILE * 8];
	_Alignas(32) float biases[LLMCPU_QUANT_TILE * 8];
	size_t first;
	size_t n;
} quant_tile;

/* Four values of x, the same four in every lane. */
static inline __m256i four_x(const int8_t* x)
{
	int32_t v;
	memcpy(&v, x, sizeof v);
	return _mm256_set1_epi32(v);
}

/* A tile against vectors [t, t + nt), added to acc: eight rows' results for each. nt is a constant, 1 or 4, in every
 * call, so that the accumulators live in registers. */
static inline void q4_tile(const llmcpu_quant_job* job, const quant_tile* tile, size_t t, float* acc, size_t nt)
{
	const size_t nblocks = job->cols / 32;
	const __m256i low = _mm256_set1_epi8(15);
	const __m256i ones = _mm256_set1_epi16(1);
	__m256 y[4];
	for (size_t i = 0; i < nt; ++i)
	{
		y[i] = _mm256_load_ps(acc + i * 8);
	}
	for (size_t b = 0; b < tile->n; ++b)
	{
		const size_t at = tile->first + b;
		__m256i s[4];
		for (size_t i = 0; i < nt; ++i)
		{
			s[i] = _mm256_setzero_si256();
		}
		/* An int16 holds the block's 16 products to a lane: 16 * 15 * 128 at most. */
		for (size_t g = 0; g < 4; ++g)
		{
			const __m256i q = _mm256_load_si256((const __m256i*)(tile->w + b * 128 + g * 32));
			const __m256i lo = _mm256_and_si256(q, low);
			const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), low);
			for (size_t i = 0; i < nt; ++i)
			{
				const int8_t* x = job->x + (t + i) * job->cols + at * 32 + g * 4;
				s[i] = _mm256_add_epi16(s[i], _mm256_maddubs_epi16(lo, four_x(x)));
				s[i] = _mm256_add_epi16(s[i], _mm256_maddubs_epi16(hi, four_x(x + 16)));
			}
		}
		const __m256 scale = _mm256_load_ps(tile->scales + b * 8);
		const __m256 bias = _mm256_load_ps(tile->biases + b * 8);
		for (size_t i = 0; i < nt; ++i)
		{
			const __m256 dot = _mm256_cvtepi32_ps(_mm256_madd_epi16(s[i], ones));
			const __m256 x_scale = _mm256_broadcast_ss(job->x_scales + (t + i) * nblocks + at);
			y[i] = _mm256_fmadd_ps(dot, _mm256_mul_ps(scale, x_scale), y[i]);
			y[i] = _mm256_fmadd_ps(bias, _mm256_broadcast_ss(job->x_sums + (t + i) * nblocks + at), y[i]);
		}
	}
	for (size_t i = 0; i < nt; ++i)
	{
		_mm256_store_ps(acc + i * 8, y[i]);
	}
}

static inline void q8_tile(const llmcpu_quant_job* job, const quant_tile* tile, size_t t, float* acc, size_t nt)
{
	const size_t nblocks = job->cols / 32;
	const __m256i ones = _mm256_set1_epi16(1);
	__m256 y[4];
	for (size_t i = 0; i < nt; ++i)
	{
		y[i] = _mm256_load_ps(acc + i * 8);
	}
	for (size_t b = 0; b < tile->n; ++b)
	{
		const size_t at = tile->first + b;
		__m256i s[4];
		for (size_t i = 0; i < nt; ++i)
		{
			s[i] = _mm256_setzero_si256();
		}
		for (size_t g = 0; g < 8; ++g)
		{
			const __m256i q = _mm256_load_si256((const __m256i*)(tile->w + b * 256 + g * 32));
			const __m256i magnitude = _mm256_abs_epi8(q);
			for (size_t i = 0; i < nt; ++i)
			{
				const __m256i x = four_x(job->x + (t + i) * job->cols + at * 32 + g * 4);
				const __m256i pairs = _mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(x, q));
				s[i] = _mm256_add_epi32(s[i], _mm256_madd_epi16(pairs, ones));
			}
		}
		const __m256 scale = _mm256_load_ps(tile->scales + b * 8);
		for (size_t i = 0; i < nt; ++i)
		{
			const __m256 x_scale = _mm256_broadcast_ss(job->x_scales + (t + i) * nblocks + at);
			y[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s[i]), _mm256_mul_ps(scale, x_scale), y[i]);
		}
	}
	for (size_t i = 0; i < nt; ++i)
	{
		_mm256_store_ps(acc + i * 8, y[i]);
	}
}

/* The eight rows from r0 against vectors [t0, t0 + n). A short group repeats its last row, and drops the copies. */
static void quant_group(const llmcpu_quant_job* job, size_t r0, size_t t0, size_t n)
{
	const size_t nblocks = job->cols / 32;
	const bool q4 = job->biases != NULL;
	const size_t row_bytes = q4 ? job->cols / 2 : job->cols;
	const size_t live = job->rows - r0 < 8 ? job->rows - r0 : 8;
	const uint8_t* w[8];
	const uint16_t* scales[8];
	const uint16_t* biases[8];
	for (size_t i = 0; i < 8; ++i)
	{
		const size_t r = r0 + (i < live ? i : live - 1);
		w[i] = job->qs + r * row_bytes;
		scales[i] = job->scales + r * nblocks;
		biases[i] = q4 ? job->biases + r * nblocks : NULL;
	}

	_Alignas(32) float acc[LLMCPU_QUANT_TOKENS * 8];
	quant_tile tile;
	memset(acc, 0, sizeof acc);
	for (tile.first = 0; tile.first < nblocks; tile.first += LLMCPU_QUANT_TILE)
	{
		tile.n = nblocks - tile.first < LLMCPU_QUANT_TILE ? nblocks - tile.first : LLMCPU_QUANT_TILE;
		pack_bf16(scales, tile.first, tile.n, tile.scales);
		size_t t = 0;
		if (q4)
		{
			pack_bf16(biases, tile.first, tile.n, tile.biases);
			for (size_t b = 0; b < tile.n; ++b)
			{
				pack_bytes(w, (tile.first + b) * 16, tile.w + b * 128);
			}
			for (; t + 4 <= n; t += 4)
			{
				q4_tile(job, &tile, t0 + t, acc + t * 8, 4);
			}
			for (; t < n; ++t)
			{
				q4_tile(job, &tile, t0 + t, acc + t * 8, 1);
			}
		}
		else
		{
			for (size_t b = 0; b < tile.n; ++b)
			{
				pack_bytes(w, (tile.first + b) * 32, tile.w + b * 256);
				pack_bytes(w, (tile.first + b) * 32 + 16, tile.w + b * 256 + 128);
			}
			for (; t + 4 <= n; t += 4)
			{
				q8_tile(job, &tile, t0 + t, acc + t * 8, 4);
			}
			for (; t < n; ++t)
			{
				q8_tile(job, &tile, t0 + t, acc + t * 8, 1);
			}
		}
	}
	for (size_t t = 0; t < n; ++t)
	{
		memcpy(job->y + (t0 + t) * job->y_stride + r0, acc + t * 8, live * sizeof(float));
	}
}

void llmcpu_quant_gemv_groups(const llmcpu_quant_job* job, size_t g0, size_t g1)
{
	if (job->n_batch == 1)
	{
		const size_t end = g1 * 8 < job->rows ? g1 * 8 : job->rows;
		for (size_t r = g0 * 8; r < end; ++r)
		{
			job->y[r] = job->biases != NULL ? quant_row(job, r, true) : quant_row(job, r, false);
		}
		return;
	}
	for (size_t g = g0; g < g1; ++g)
	{
		for (size_t t = 0; t < job->n_batch; t += LLMCPU_QUANT_TOKENS)
		{
			const size_t n = job->n_batch - t < LLMCPU_QUANT_TOKENS ? job->n_batch - t : LLMCPU_QUANT_TOKENS;
			quant_group(job, g * 8, t, n);
		}
	}
}
