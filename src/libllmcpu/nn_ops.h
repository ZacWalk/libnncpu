/* nn_ops.h - the neural-net kernels: typed views and slices, the weight gemvs with their dispatch and
 * parallel split, and the other ops of the forward pass. Internal; the public API is llmcpu.h.
 *
 * A weight is its llmcpu_tensor descriptor. The gemvs read its shape (ne[0] = cols, ne[1] = rows) and its data, and
 * the F32 and BF16 ones the kernel slots the loader filled once with llmcpu_jit_prepare_matrix (llmcpu_tensor.kernel). Nothing looks a kernel up:
 * each slot is cast to its typedef in jit_ops.h at the call. A gemv large enough to share is split over the threads of
 * the dispatch it is given (llmcpu_run); each task writes only its own rows or heads, so the bits never depend on the
 * thread count. No function allocates or keeps a pointer past its call.
 *
 * The files: nn_ops.c (plain C), nn_ops_avx2.c (the AVX2/FMA kernels, fenced: the only file here with intrinsics) and
 * nn_ops_attn.c with nn_ops_attn.h (blocked attention and its split). A view is read-only, a slice writable. A function
 * whose output may be its input says so; pass a slice's view (llmcpu_slice_f32_view) as the input then. */

#ifndef LLMCPU_NN_OPS_H
#define LLMCPU_NN_OPS_H

#include "llmcpu_base.h"
#include "runtime.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* ---- typed views and slices beyond the public f32 and token shapes ----------------------------------------------- */

typedef struct llmcpu_view_bf16
{
	const llmcpu_bf16_t* p;
	size_t len;
} llmcpu_view_bf16;

typedef struct llmcpu_slice_bf16
{
	llmcpu_bf16_t* p;
	size_t len;
} llmcpu_slice_bf16;

typedef struct llmcpu_slice_i8
{
	int8_t* p;
	size_t len;
} llmcpu_slice_i8;

static inline llmcpu_view_bf16 llmcpu_view_bf16_sub(llmcpu_view_bf16 v, size_t off, size_t len)
{
	llmcpu_view_bf16 r;
	LLMCPU_CHECK(off <= v.len && len <= v.len - off);
	r.p = len != 0 ? v.p + off : NULL;
	r.len = len;
	return r;
}

/* ---- rope ------------------------------------------------------------------------------ */

typedef enum llmcpu_rope_mode
{
	LLMCPU_ROPE_NEOX = 0, /* lane i pairs with lane i + n_rot/2 (Gemma, Falcon, ...) */
	LLMCPU_ROPE_NORM = 1  /* lanes 2i and 2i + 1 pair (Llama, whose Q/K weights the converter permutes) */
} llmcpu_rope_mode;

/* ---- elementwise, reductions and norms (nn_ops_avx2.c) -------------------------------- */

/* y[i] = gelu(x[i]) with the Pade tanh of nn_ops_avx2.c. y and x may be the same elements. */
void llmcpu_gelu_f32(dd_slice_f32 y, dd_view_f32 x);
/* y[i] = gelu(gate[i]) * up[i]. y may be gate or up. */
void llmcpu_gelu_mul_f32(dd_slice_f32 y, dd_view_f32 gate, dd_view_f32 up);
/* In-place softmax of p. Entries at -INFINITY come out as 0; a row that is all -INFINITY comes out all 0. */
void llmcpu_softmax_f32_inplace(dd_slice_f32 p);
/* y[i] = (x[i] - mean) / sqrt(var + eps), no affine. y may be x. */
void llmcpu_layernorm_f32(dd_slice_f32 y, dd_view_f32 x, float eps);
/* y[i] = x[i] / sqrt(mean(x^2) + eps). y may be x. */
void llmcpu_rmsnorm_f32(dd_slice_f32 y, dd_view_f32 x, float eps);
/* RMSNorm of n_groups vectors of dim floats, each times gamma (dim floats). y may be x. */
void llmcpu_rmsnorm_gamma_multi_f32(dd_slice_f32 y, dd_view_f32 x, size_t n_groups, size_t dim, dd_view_f32 gamma,
                                    float eps);
/* Dot product of two f32 vectors of equal length, in the four-accumulator order of nn_ops_avx2.c. */
float llmcpu_dot_f32_simd(dd_view_f32 a, dd_view_f32 b);
/* y[i] = silu(gate[i]) * up[i]. y may be gate or up. */
void llmcpu_swiglu_f32(dd_slice_f32 y, dd_view_f32 gate, dd_view_f32 up);
/* y[i] *= sigmoid(g[i]). */
void llmcpu_mul_sigmoid_f32(dd_slice_f32 y, dd_view_f32 g);
/* x[g] *= scale / sqrt(sum(x[g]^2) + eps) for each of the n_groups vectors of dim floats. */
void llmcpu_l2norm_multi_f32(dd_slice_f32 x, size_t n_groups, size_t dim, float eps, float scale);
/* Causal depthwise convolution over time, then SiLU. x holds k - 1 + n_tok rows of ch floats, w the k taps as k rows of
 * ch floats (oldest first), y n_tok rows of ch floats. */
void llmcpu_conv1d_silu_f32(dd_slice_f32 y, dd_view_f32 x, dd_view_f32 w, size_t n_tok, size_t ch, size_t k);
/* One token of the gated delta rule for one head: S (d_v rows of d_k) decays and takes beta * (v - S k) k^T, then
 * o = S q. q, k have d_k floats, v and o d_v. */
void llmcpu_delta_rule_f32(dd_slice_f32 S, dd_view_f32 q, dd_view_f32 k, dd_view_f32 v, float decay, float beta,
                           dd_slice_f32 o);

/* ---- elementwise and tables (nn_ops.c) ------------------------------------------------- */

/* y[i] += b[i], y[i] *= s[i]: equal lengths. */
void llmcpu_add_inplace_f32(dd_slice_f32 y, dd_view_f32 b);
void llmcpu_mul_inplace_f32(dd_slice_f32 y, dd_view_f32 s);
/* y[i] = tanh(x[i] / cap) * cap. y may be x. */
void llmcpu_softcap_f32(dd_slice_f32 y, dd_view_f32 x, float cap);
/* The idx.len largest of p (ties to the lower index) into idx, and their probabilities renormalised to sum to 1 into
 * w (w.len == idx.len). Requires 0 < idx.len <= p.len. */
void llmcpu_moe_top_k(dd_view_f32 p, dd_slice_i32 idx, dd_slice_f32 w);
/* Rotates the first n_rot lanes of each of n_heads head_dim-vectors of x. freq_factors holds n_rot/2 floats, or none
 * (len 0). */
void llmcpu_rope_f32(dd_slice_f32 x, uint32_t n_heads, uint32_t head_dim, uint32_t n_rot, float pos, float freq_base,
                     llmcpu_rope_mode mode, dd_view_f32 freq_factors);

/* Row `token` of an embedding table, written to y (table->ne[0] floats), times scale. */
void llmcpu_embed_row_bf16(const llmcpu_tensor* table, dd_slice_f32 y, llmcpu_token token, float scale);
void llmcpu_embed_row_q8_0(const llmcpu_tensor* table, dd_slice_f32 y, llmcpu_token token, float scale);
void llmcpu_embed_row_q4_s(const llmcpu_tensor* table, dd_slice_f32 y, llmcpu_token token, float scale);

/* A Gated DeltaNet layer's delta rule over a batch, its value heads shared out over the dispatch once the batch's
 * state work passes 64K floats. state holds the layer's n_v matrices of d_v rows of d_k floats (state.len = n_v * d_v *
 * d_k, updated in place); qkv holds n_tok rows of 2 * n_k * d_k + n_v * d_v floats (unit q | unit k | v); gb holds
 * n_tok rows of 2 * n_v floats (each head's decay, then write strength); out: n_tok rows of n_v * d_v floats. */
typedef struct llmcpu_delta_net_batch
{
	dd_slice_f32 state;
	dd_view_f32 qkv;
	dd_view_f32 gb;
	dd_slice_f32 out;
	uint32_t n_tok;
	uint32_t n_k;
	uint32_t n_v;
	uint32_t d_k;
	uint32_t d_v;
	const dd_dispatch* dispatch;
} llmcpu_delta_net_batch;

void llmcpu_delta_net_run(llmcpu_delta_net_batch job);

/* ---- weight gemvs (nn_ops.c, dispatching to the kernels in the slots of w) ---------------- */

/* y[r] = sum_k w[r, k] * x[k] for a BF16 matrix w, rows x cols: y.len >= rows, x.len >= cols. Large ones are shared
 * over d's threads. */
void llmcpu_gemv_bf16w_f32x(const llmcpu_tensor* w, dd_view_f32 x, const dd_dispatch* d, dd_slice_f32 y);
/* The index of the largest y[r] (the first one on a tie), computed without writing y. scratch holds rows floats; it is
 * used only for a shape the four-row kernel does not take. Returns -1 for an empty matrix, or when any y[r] is NaN or
 * infinite: weights that make one cannot rank the rows. */
int32_t llmcpu_gemv_bf16w_argmax_f32x(const llmcpu_tensor* w, dd_view_f32 x, const dd_dispatch* d,
                                      dd_slice_f32 scratch);
/* The index of the largest y[r] (the first one on a tie); -1 when y is empty or any y[r] is NaN or infinite. */
int32_t llmcpu_argmax_f32(dd_view_f32 y);
/* n_batch vectors at x_stride apart against one pass over w; vector n of the result is the single-vector gemv's bits.
 * X holds n_batch vectors of cols floats, Y n_batch of rows floats. */
void llmcpu_gemv_bf16w_f32x_batch(const llmcpu_tensor* w, dd_view_f32 X, size_t x_stride, const dd_dispatch* d,
                                  dd_slice_f32 Y, size_t y_stride, uint32_t n_batch);
/* The same for an F32 matrix W of rows * cols, through llmcpu_dot_f32_simd: the experts' router. */
void llmcpu_gemv_f32_batch(dd_view_f32 W, size_t rows, size_t cols, dd_view_f32 X, size_t x_stride,
                           const dd_dispatch* d, dd_slice_f32 Y, size_t y_stride, size_t n_batch);
/* The scratch floats llmcpu_gemv_quant_batch takes for each vector of cols floats. */
size_t llmcpu_quant_floats(size_t cols);
/* The same for a Q8_0 or Q4_S matrix (docs/design.md#weights has the layouts), its products in integers: each vector
 * is quantized to int8 in scratch first, n_batch * llmcpu_quant_floats(cols) floats of it. A vector's result does not
 * depend on the batch it is in, nor on the threads. A NaN or an infinity in X makes every y of its vector one too. */
void llmcpu_gemv_quant_batch(const llmcpu_tensor* w, dd_view_f32 X, size_t x_stride, dd_slice_f32 scratch,
                             const dd_dispatch* d, dd_slice_f32 Y, size_t y_stride, uint32_t n_batch);

/* ---- the integer kernels under it (nn_ops_avx2.c) ------------------------------------------------------------------ */

/* x in int8 with a scale for each block of 32: x[k] is about values[k] * scales[k / 32], and a block's largest magnitude
 * is 127. sums, unless null, takes scale * sum(values) of each block. x.len is a multiple of 32. */
void llmcpu_quantize_x(dd_view_f32 x, int8_t* values, float* scales, float* sums);

/* A quantized matrix against n_batch quantized vectors: x holds n_batch runs of cols values, x_scales and x_sums
 * n_batch runs of cols / 32. */
typedef struct llmcpu_quant_job
{
	const uint8_t* qs;
	const uint16_t* scales;
	const uint16_t* biases; /* Q4_S's; null for Q8_0 */
	size_t rows;
	size_t cols;
	const int8_t* x;
	const float* x_scales;
	const float* x_sums;
	float* y;
	size_t y_stride;
	size_t n_batch;
} llmcpu_quant_job;

/* The rows of the eight-row groups [g0, g1). The matrix's last group may be short. */
void llmcpu_quant_gemv_groups(const llmcpu_quant_job* job, size_t g0, size_t g1);

/* ---- quantizers and dequantizers (nn_ops.c) ------------------------------------------------------------------------
 * Load-time only. The split layouts: Q8_0 writes qs (rows * cols int8) and scales (rows * cols / 32 BF16); Q4_S writes
 * qs (rows * cols / 2 nibbles), scales and biases (rows * cols / 32 BF16 each). cols is a multiple of 32. The
 * dequantizers read blocks laid out as ggml writes them; the caller checks the bytes it hands over before the call. */

void llmcpu_quantize_bf16_to_q8_0(llmcpu_view_bf16 W, llmcpu_slice_i8 qs, llmcpu_slice_bf16 scales, size_t rows,
                                  size_t cols);
void llmcpu_quantize_f32_to_q8_0(dd_view_f32 src, llmcpu_slice_i8 qs, llmcpu_slice_bf16 scales);
void llmcpu_quantize_f32_to_q4_s(dd_view_f32 src, dd_slice_u8 qs, llmcpu_slice_bf16 scales, llmcpu_slice_bf16 biases);

void llmcpu_dequantize_q8_0_to_f32(dd_view_u8 blocks, dd_slice_f32 dst);
void llmcpu_dequantize_q4_0_to_f32(dd_view_u8 blocks, dd_slice_f32 dst);
void llmcpu_dequantize_q4_1_to_f32(dd_view_u8 blocks, dd_slice_f32 dst);
void llmcpu_dequantize_q5_0_to_f32(dd_view_u8 blocks, dd_slice_f32 dst);
void llmcpu_dequantize_q5_1_to_f32(dd_view_u8 blocks, dd_slice_f32 dst);
void llmcpu_dequantize_q4_k_to_f32(dd_view_u8 blocks, dd_slice_f32 dst);
void llmcpu_dequantize_q5_k_to_f32(dd_view_u8 blocks, dd_slice_f32 dst);
void llmcpu_dequantize_q6_k_to_f32(dd_view_u8 blocks, dd_slice_f32 dst);

/* Decodes dst.len elements of a ggml type code (0 F32, 1 F16, 30 BF16, 2, 3, 6, 7, 8 the 32-element legacy types, 12,
 * 13, 14 the K-quants). Returns false, leaving dst untouched, for any other code. */
bool llmcpu_dequantize_to_f32(uint32_t ggml_type, dd_view_u8 blocks, dd_slice_f32 dst);
/* Elements per storage block of a ggml type code this file decodes; 0 for the plain types and the unknown. */
uint32_t llmcpu_quant_block_elems(uint32_t ggml_type);

#endif
