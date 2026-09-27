/* model_forward.c - the forward pass: the embeddings, the layers, the final norm and the lm_head, MTP drafting and an
 * embedding model's vector. One layer_forward serves decoding, prefill, embedding models and drafters, so a batch row
 * gives the bits decoding gives.
 *
 * Reads: the model, read only, and the cache the caller gives: its K/V buffers, its recurrent state and its scratch.
 * Writes: only the cache (K/V rows, the recurrent state, the scratch and cur_pos), and its profile when it has one.
 *   llmcpu_model_embed() carves its own cache from the caller's scratch arena, which it restores before it returns.
 *   Nothing is allocated per token.
 * Lifetimes: a view returned points into the cache's scratch and is valid until the next call on that cache.
 */

#include "model_forward.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* A batch's attention spans are one array for llmcpu_attn_batch, built on the stack this many tokens at a time. Each
 * group gives the bits the whole batch would: a token's attention does not depend on the group it is in. */
enum
{
	LLMCPU_FORWARD_SPAN_TOKENS = 256
};

static dd_view_f32 f32_of(const llmcpu_tensor* t, size_t n)
{
	LLMCPU_CHECK(llmcpu_nelements(t) >= (int64_t)n);
	const dd_view_f32 v = {llmcpu_tensor_f32(t), n};
	return v;
}

static void copy_f32(dd_slice_f32 dst, dd_view_f32 src)
{
	LLMCPU_CHECK(dst.len >= src.len);
	if (src.len != 0)
	{
		memcpy(dst.p, src.p, src.len * sizeof(float));
	}
}

static void zero_f32(dd_slice_f32 s)
{
	if (s.len != 0)
	{
		memset(s.p, 0, s.len * sizeof(float));
	}
}

/* Writes v as BF16 at `at`. The K/V rows are read through unaligned loads, so the store goes through memcpy too. */
static void store_bf16(uint8_t* at, float v)
{
	const llmcpu_bf16_t b = llmcpu_f32_to_bf16(v);
	memcpy(at, &b, sizeof b);
}

static uint64_t popcount64(uint64_t w)
{
	uint64_t n = 0;
	for (; w != 0; w &= w - 1)
	{
		++n;
	}
	return n;
}

/* The RoPE frequency divisors of a layer (n_rot / 2 floats), or none. */
static dd_view_f32 rope_factors(const llmcpu_model_layer* L)
{
	dd_view_f32 v = {NULL, 0};
	if (L->rope_freqs != NULL)
	{
		v.p = L->rope_freqs;
		v.len = (size_t)L->n_rot / 2;
	}
	return v;
}

/* n activation vectors at x_stride apart against one pass over T's weights; vector t of the result is the single-vector
 * gemv's bits. A quantized weight takes the vectors in int8, in squant. */
static void gemv_batch(const llmcpu_tensor* T, dd_view_f32 X, size_t x_stride, const dd_dispatch* d, dd_slice_f32 Y,
                       size_t y_stride, size_t n, dd_slice_f32 squant)
{
	if (T->type == LLMCPU_TYPE_BF16)
	{
		llmcpu_gemv_bf16w_f32x_batch(T, X, x_stride, d, Y, y_stride, (uint32_t)n);
		return;
	}
	llmcpu_gemv_quant_batch(T, X, x_stride, squant, d, Y, y_stride, (uint32_t)n);
}

/* The routed experts of a layer for n_tok tokens. Leaves the sum over the chosen experts of weight * expert(x) in
 * cache->smoe_out; the dense MLP beside it is the shared expert. In Gemma 4's layout X is the residual stream after
 * attention, which the router and the experts each norm, and the sum gets post_ffw_norm_2. In Qwen's X is the normed
 * state, read as it is, and the shared expert's gate, sigmoid(ffn_gate_inp_shexp . x), is left in cache->smoe_in. */
static void moe_forward(const llmcpu_model* m, llmcpu_model_kv_cache* cache, const llmcpu_model_layer* L, dd_view_f32 X,
                        int32_t n_tok)
{
	const llmcpu_model_hparams* h = &m->hparams;
	const size_t nt = (size_t)n_tok;
	const size_t n_embd = (size_t)h->n_embd;
	const size_t n_expert = (size_t)h->n_expert;
	const size_t k = (size_t)h->n_expert_used;
	const size_t n_ff = (size_t)L->n_ff_exp;
	const size_t n_embd_all = nt * n_embd;
	const size_t gu_stride = 2 * n_ff;
	const dd_slice_f32 squant = cache->squant;
	int32_t* chosen = cache->smoe_expert.p;
	float* weight = cache->smoe_weight.p;
	int32_t* pairs = cache->smoe_pairs.p;
	uint64_t used[LLMCPU_MAX_EXPERTS / 64] = {0};
	const bool qwen = L->ffn_gate_inp_shexp != NULL;
	LLMCPU_CHECK(n_expert <= LLMCPU_MAX_EXPERTS && k > 0 && k <= n_expert);

	// Router: softmax over x (Gemma: rms_norm(x) / sqrt(n_embd) * scale) against the F32 router weights, then the k
	// most likely.
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		const dd_view_f32 router = f32_of(L->ffn_gate_inp, n_embd * n_expert);
		const float inv_sqrt = 1.0f / sqrtf((float)n_embd);
		const dd_slice_f32 probs = llmcpu_slice_f32_sub(cache->smoe_probs, 0, nt * n_expert);
		dd_view_f32 in = llmcpu_view_f32_sub(X, 0, n_embd_all);
		for (size_t t = 0; t < nt; ++t)
		{
			const dd_view_f32 x = llmcpu_view_f32_sub(X, t * n_embd, n_embd);
			if (qwen)
			{
				const float g = llmcpu_dot_f32_simd(f32_of(L->ffn_gate_inp_shexp, n_embd), x);
				cache->smoe_in.p[t] = 1.0f / (1.0f + expf(-g));
			}
			else
			{
				const dd_view_f32 scale = f32_of(L->ffn_gate_inp_scale, n_embd);
				const dd_slice_f32 r = llmcpu_slice_f32_sub(cache->smoe_in, t * n_embd, n_embd);
				llmcpu_rmsnorm_f32(r, x, h->rms_eps);
				for (size_t i = 0; i < n_embd; ++i)
				{
					r.p[i] *= inv_sqrt * scale.p[i];
				}
			}
		}
		if (!qwen)
		{
			in = llmcpu_view_f32_sub(llmcpu_slice_f32_view(cache->smoe_in), 0, n_embd_all);
		}
		llmcpu_gemv_f32_batch(router, n_expert, n_embd, in, n_embd, &m->dispatch, probs, n_expert, nt);
		for (size_t t = 0; t < nt; ++t)
		{
			const dd_slice_f32 p = llmcpu_slice_f32_sub(probs, t * n_expert, n_expert);
			llmcpu_softmax_f32_inplace(p);
			const dd_slice_i32 idx = {chosen + t * k, k};
			llmcpu_moe_top_k(llmcpu_slice_f32_view(p), idx, llmcpu_slice_f32_sub(cache->smoe_weight, t * k, k));
			for (size_t j = 0; j < k; ++j)
			{
				const size_t e = (size_t)chosen[t * k + j];
				used[e / 64] |= (uint64_t)1 << (e % 64);
			}
		}
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_MOE_ROUTE, t0, 0);
	}

	const llmcpu_tensor* first = L->ffn_gate_up_exps != NULL ? L->ffn_gate_up_exps : L->ffn_gate_exps;
	uint64_t expert_bytes = llmcpu_tensor_weight_bytes(first) + llmcpu_tensor_weight_bytes(L->ffn_down_exps);
	if (L->ffn_gate_up_exps == NULL)
	{
		expert_bytes += llmcpu_tensor_weight_bytes(L->ffn_up_exps);
	}
	uint64_t n_used = 0;
	for (size_t w = 0; w < LLMCPU_MAX_EXPERTS / 64; ++w)
	{
		n_used += popcount64(used[w]);
	}

	const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
	const dd_slice_f32 out = llmcpu_slice_f32_sub(cache->smoe_out, 0, n_embd_all);
	const dd_slice_f32 rows = llmcpu_slice_f32_sub(cache->smoe_rows, 0, n_embd_all);
	const dd_slice_f32 gate_up = llmcpu_slice_f32_sub(cache->smoe_gate_up, 0, nt * gu_stride);
	const dd_slice_f32 down = llmcpu_slice_f32_sub(cache->smoe_down, 0, n_embd_all);
	const dd_view_f32 rows_v = llmcpu_slice_f32_view(rows);
	const dd_view_f32 gate_up_v = llmcpu_slice_f32_view(gate_up);
	const float* scales = L->ffn_down_exps_scale != NULL ? llmcpu_tensor_f32(L->ffn_down_exps_scale) : NULL;
	dd_view_f32 in_v = llmcpu_view_f32_sub(X, 0, n_embd_all);
	if (!qwen)
	{
		const dd_slice_f32 in = llmcpu_slice_f32_sub(cache->smoe_in, 0, n_embd_all);
		llmcpu_rmsnorm_gamma_multi_f32(in, in_v, nt, n_embd, f32_of(L->pre_ffw_norm_2, n_embd), h->rms_eps);
		in_v = llmcpu_slice_f32_view(in);
	}
	zero_f32(out);

	// Each chosen expert runs once, over every token that picked it, so its weights are streamed once per batch rather
	// than once per token.
	for (size_t e = 0; e < n_expert; ++e)
	{
		if (((used[e / 64] >> (e % 64)) & 1) == 0)
		{
			continue;
		}
		size_t cnt = 0;
		for (size_t i = 0; i < nt * k; ++i)
		{
			if ((size_t)chosen[i] == e)
			{
				pairs[cnt++] = (int32_t)i;
			}
		}
		for (size_t c = 0; c < cnt; ++c)
		{
			copy_f32(llmcpu_slice_f32_sub(rows, c * n_embd, n_embd),
			         llmcpu_view_f32_sub(in_v, (size_t)pairs[c] / k * n_embd, n_embd));
		}

		// Gate rows come first, then up rows: [gate | up] per token.
		if (L->ffn_gate_up_exps != NULL)
		{
			const llmcpu_tensor W = llmcpu_tensor_expert_matrix(L->ffn_gate_up_exps, (int32_t)e);
			gemv_batch(&W, rows_v, n_embd, &m->dispatch, gate_up, gu_stride, cnt, squant);
		}
		else
		{
			const llmcpu_tensor G = llmcpu_tensor_expert_matrix(L->ffn_gate_exps, (int32_t)e);
			const llmcpu_tensor U = llmcpu_tensor_expert_matrix(L->ffn_up_exps, (int32_t)e);
			gemv_batch(&G, rows_v, n_embd, &m->dispatch, gate_up, gu_stride, cnt, squant);
			const dd_slice_f32 up_half = llmcpu_slice_f32_sub(gate_up, n_ff, gate_up.len - n_ff);
			gemv_batch(&U, rows_v, n_embd, &m->dispatch, up_half, gu_stride, cnt, squant);
		}
		for (size_t c = 0; c < cnt; ++c)
		{
			const dd_slice_f32 g = llmcpu_slice_f32_sub(gate_up, c * gu_stride, n_ff);
			const dd_view_f32 up = llmcpu_view_f32_sub(gate_up_v, c * gu_stride + n_ff, n_ff);
			if (qwen)
			{
				llmcpu_swiglu_f32(g, llmcpu_slice_f32_view(g), up);
			}
			else
			{
				llmcpu_gelu_mul_f32(g, llmcpu_slice_f32_view(g), up);
			}
		}
		const llmcpu_tensor D = llmcpu_tensor_expert_matrix(L->ffn_down_exps, (int32_t)e);
		gemv_batch(&D, gate_up_v, gu_stride, &m->dispatch, down, n_embd, cnt, squant);

		const float s = scales != NULL ? scales[e] : 1.0f;
		for (size_t c = 0; c < cnt; ++c)
		{
			const size_t pair = (size_t)pairs[c];
			const float w = weight[pair] * s;
			float* o = out.p + pair / k * n_embd;
			const float* d = down.p + c * n_embd;
			for (size_t i = 0; i < n_embd; ++i)
			{
				o[i] += w * d[i];
			}
		}
	}
	if (!qwen)
	{
		llmcpu_rmsnorm_gamma_multi_f32(out, llmcpu_slice_f32_view(out), nt, n_embd, f32_of(L->post_ffw_norm_2, n_embd),
		                               h->rms_eps);
	}
	llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_MOE_EXPERTS, t0, n_used * expert_bytes);
}

/* A batch through a Gated DeltaNet layer (Qwen3.5), its normed hidden states in cache->snormed. It leaves the layer's
 * output projection there and carries the layer's recurrent state through the batch. Per token, after the projections:
 *   q, k, v = silu(causal_conv(x W_qkv))       q and k unit length per head
 *   decay   = exp(softplus(x W_alpha + dt) * A),  beta = sigmoid(x W_beta)
 *   S = decay S + beta (v - decay S k) k^T,    o = S q / sqrt(d_k)
 *   out     = W_out (rmsnorm(o) * gamma * silu(x W_gate)) */
static void delta_net_forward(const llmcpu_model* m, llmcpu_model_kv_cache* cache, const llmcpu_model_layer* L,
                              int32_t n_tok)
{
	const llmcpu_model_hparams* h = &m->hparams;
	const size_t nt = (size_t)n_tok;
	const size_t n_embd = (size_t)h->n_embd;
	const size_t n_v = (size_t)h->ssm_n_v;
	const size_t d_k = (size_t)h->ssm_d_k;
	const size_t d_v = (size_t)h->ssm_d_v;
	const size_t qk_dim = (size_t)h->ssm_n_k * d_k;
	const size_t v_dim = n_v * d_v;
	const size_t conv_dim = 2 * qk_dim + v_dim;
	const size_t hist = (size_t)h->ssm_d_conv - 1;
	const size_t state_floats = v_dim * d_k;
	const size_t rs = (size_t)L->rs_index;
	const dd_view_f32 x = llmcpu_slice_f32_view(llmcpu_slice_f32_sub(cache->snormed, 0, nt * n_embd));

	// The convolution reads [its last d_conv - 1 inputs | the batch], so the projection lands straight after the saved
	// history.
	const dd_slice_f32 conv_in = llmcpu_slice_f32_sub(cache->sdn_conv, 0, (hist + nt) * conv_dim);
	const dd_slice_f32 history = llmcpu_slice_f32_sub(cache->conv_state, rs * hist * conv_dim, hist * conv_dim);
	const dd_slice_f32 z = llmcpu_slice_f32_sub(cache->sdn_z, 0, nt * v_dim);
	const dd_slice_f32 gb = llmcpu_slice_f32_sub(cache->sdn_gb, 0, nt * 2 * n_v);
	const dd_slice_f32 qkv = llmcpu_slice_f32_sub(cache->sdn_qkv, 0, nt * conv_dim);
	const dd_slice_f32 o = llmcpu_slice_f32_sub(cache->sdn_out, 0, nt * v_dim);
	copy_f32(conv_in, llmcpu_slice_f32_view(history));
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		const uint64_t wb = llmcpu_tensor_weight_bytes(L->ssm_qkv) + llmcpu_tensor_weight_bytes(L->ssm_gate) +
		                    UINT64_C(2) * n_v * n_embd * sizeof(float);
		gemv_batch(L->ssm_qkv, x, n_embd, &m->dispatch, llmcpu_slice_f32_sub(conv_in, hist * conv_dim, nt * conv_dim),
		           conv_dim, nt, cache->squant);
		gemv_batch(L->ssm_gate, x, n_embd, &m->dispatch, z, v_dim, nt, cache->squant);
		const dd_view_f32 wa = f32_of(L->ssm_alpha, n_v * n_embd);
		const dd_view_f32 wbeta = f32_of(L->ssm_beta, n_v * n_embd);
		for (size_t t = 0; t < nt; ++t)
		{
			const dd_view_f32 xt = llmcpu_view_f32_sub(x, t * n_embd, n_embd);
			float* g = gb.p + t * 2 * n_v;
			for (size_t hv = 0; hv < n_v; ++hv)
			{
				g[hv] = llmcpu_dot_f32_simd(llmcpu_view_f32_sub(wa, hv * n_embd, n_embd), xt);
				g[n_v + hv] = llmcpu_dot_f32_simd(llmcpu_view_f32_sub(wbeta, hv * n_embd, n_embd), xt);
			}
		}
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_DN_PROJ, t0, wb);
	}

	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		const dd_view_f32 taps = {L->ssm_conv_taps, (hist + 1) * conv_dim};
		llmcpu_conv1d_silu_f32(qkv, llmcpu_slice_f32_view(llmcpu_slice_f32_sub(conv_in, 0, (hist + nt) * conv_dim)),
		                       taps, nt, conv_dim, hist + 1);
		copy_f32(history, llmcpu_view_f32_sub(llmcpu_slice_f32_view(conv_in), nt * conv_dim, hist * conv_dim));

		const float q_scale = 1.0f / sqrtf((float)d_k);
		const dd_view_f32 dt = f32_of(L->ssm_dt, n_v);
		const dd_view_f32 A = f32_of(L->ssm_a, n_v);
		for (size_t t = 0; t < nt; ++t)
		{
			const dd_slice_f32 row = llmcpu_slice_f32_sub(qkv, t * conv_dim, conv_dim);
			llmcpu_l2norm_multi_f32(row, (size_t)h->ssm_n_k, d_k, h->rms_eps, q_scale);
			const dd_slice_f32 qk_row = llmcpu_slice_f32_sub(row, qk_dim, qk_dim);
			llmcpu_l2norm_multi_f32(qk_row, (size_t)h->ssm_n_k, d_k, h->rms_eps, 1.0f);
			float* g = gb.p + t * 2 * n_v;
			for (size_t hv = 0; hv < n_v; ++hv)
			{
				const float a = g[hv] + dt.p[hv];
				const float softplus = a > 20.0f ? a : log1pf(expf(a));
				g[hv] = expf(softplus * A.p[hv]);
				g[n_v + hv] = 1.0f / (1.0f + expf(-g[n_v + hv]));
			}
		}

		// A head's state is d_v * d_k floats; llmcpu_delta_net_run shares the heads out once the batch's state work is
		// large enough for dispatch to pay.
		const llmcpu_delta_net_batch job = {
			.state = llmcpu_slice_f32_sub(cache->ssm_state, rs * state_floats, state_floats),
			.qkv = llmcpu_slice_f32_view(qkv),
			.gb = llmcpu_slice_f32_view(gb),
			.out = o,
			.n_tok = (uint32_t)nt,
			.n_k = (uint32_t)h->ssm_n_k,
			.n_v = (uint32_t)n_v,
			.d_k = (uint32_t)d_k,
			.d_v = (uint32_t)d_v,
			.dispatch = &m->dispatch,
		};
		llmcpu_delta_net_run(job);

		llmcpu_rmsnorm_gamma_multi_f32(o, llmcpu_slice_f32_view(o), nt * n_v, d_v, f32_of(L->ssm_norm, d_v),
		                               h->rms_eps);
		llmcpu_swiglu_f32(o, llmcpu_slice_f32_view(z), llmcpu_slice_f32_view(o));
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_DN_CORE, t0,
		                UINT64_C(2) * nt * state_floats * sizeof(float));
	}
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		gemv_batch(L->ssm_out, llmcpu_slice_f32_view(o), v_dim, &m->dispatch,
		           llmcpu_slice_f32_sub(cache->snormed, 0, nt * n_embd), n_embd, nt, cache->squant);
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_DN_OUT, t0, llmcpu_tensor_weight_bytes(L->ssm_out));
	}
}

/* Attention for the n_tok tokens at positions pos0 ..: reads the normed hidden states in cache->snormed, appends the
 * batch's K/V to the layer's buffer, attends, and leaves the output projection in cache->snormed. */
static void attention_forward(const llmcpu_model* m, llmcpu_model_kv_cache* cache, int32_t li, int32_t pos0,
                              int32_t n_tok)
{
	const llmcpu_model_hparams* h = &m->hparams;
	const llmcpu_model_layer* L = &m->layers.p[li];
	const size_t nt = (size_t)n_tok;
	const size_t n_embd = (size_t)h->n_embd;
	const size_t head_dim = (size_t)L->head_dim;
	const size_t n_head = (size_t)L->n_head;
	const size_t n_kv = (size_t)L->n_head_kv;
	const size_t group = n_head / n_kv;
	const size_t q_dim = n_head * head_dim;
	const size_t kv_dim = n_kv * head_dim;
	const float freq = L->sliding_window ? h->rope_freq_base_swa : h->rope_freq_base;
	const bool reuse_kv = L->kv_layer != li;
	const dd_view_f32 normed = llmcpu_slice_f32_view(llmcpu_slice_f32_sub(cache->snormed, 0, nt * n_embd));
	const dd_slice_f32 q = llmcpu_slice_f32_sub(cache->sq, 0, nt * q_dim);
	const dd_slice_f32 k = llmcpu_slice_f32_sub(cache->sk_cur, 0, nt * kv_dim);
	const dd_slice_f32 v = llmcpu_slice_f32_sub(cache->sv_cur, 0, nt * kv_dim);
	const dd_slice_f32 gate = llmcpu_slice_f32_sub(cache->sattn_gate, 0, L->attn_gated ? nt * q_dim : 0);
	const dd_slice_f32 attn = llmcpu_slice_f32_sub(cache->sattn, 0, nt * q_dim);

	{
		uint64_t wb = llmcpu_tensor_weight_bytes(L->attn_q);
		if (!reuse_kv)
		{
			wb += llmcpu_tensor_weight_bytes(L->attn_k) +
			      (L->attn_v != NULL ? llmcpu_tensor_weight_bytes(L->attn_v) : 0);
		}
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		if (L->attn_gated)
		{
			// Each head's rows are its query, then its output gate.
			const dd_slice_f32 qg = llmcpu_slice_f32_sub(cache->sq_gate, 0, nt * 2 * q_dim);
			const dd_view_f32 qg_v = llmcpu_slice_f32_view(qg);
			gemv_batch(L->attn_q, normed, n_embd, &m->dispatch, qg, 2 * q_dim, nt, cache->squant);
			for (size_t r = 0; r < nt * n_head; ++r)
			{
				copy_f32(llmcpu_slice_f32_sub(q, r * head_dim, head_dim),
				         llmcpu_view_f32_sub(qg_v, 2 * r * head_dim, head_dim));
				copy_f32(llmcpu_slice_f32_sub(gate, r * head_dim, head_dim),
				         llmcpu_view_f32_sub(qg_v, (2 * r + 1) * head_dim, head_dim));
			}
		}
		else
		{
			gemv_batch(L->attn_q, normed, n_embd, &m->dispatch, q, q_dim, nt, cache->squant);
		}
		if (!reuse_kv)
		{
			gemv_batch(L->attn_k, normed, n_embd, &m->dispatch, k, kv_dim, nt, cache->squant);
			if (L->attn_v != NULL)
			{
				gemv_batch(L->attn_v, normed, n_embd, &m->dispatch, v, kv_dim, nt, cache->squant);
			}
			else // Gemma 4 global layers without v_proj: V is the raw K projection.
			{
				copy_f32(v, llmcpu_slice_f32_view(k));
			}
		}
		// Projection biases (Qwen2).
		for (size_t t = 0; t < nt && (L->attn_q_b != NULL || L->attn_k_b != NULL || L->attn_v_b != NULL); ++t)
		{
			if (L->attn_q_b != NULL)
			{
				llmcpu_add_inplace_f32(llmcpu_slice_f32_sub(q, t * q_dim, q_dim), f32_of(L->attn_q_b, q_dim));
			}
			if (reuse_kv)
			{
				continue;
			}
			if (L->attn_k_b != NULL)
			{
				llmcpu_add_inplace_f32(llmcpu_slice_f32_sub(k, t * kv_dim, kv_dim), f32_of(L->attn_k_b, kv_dim));
			}
			if (L->attn_v_b != NULL)
			{
				llmcpu_add_inplace_f32(llmcpu_slice_f32_sub(v, t * kv_dim, kv_dim), f32_of(L->attn_v_b, kv_dim));
			}
		}
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_ATTN_QKV, t0, wb);
	}

	// Per-head Q / K norms (Gemma; Llama has none). Every (token, head) pair is an independent length-head_dim group,
	// so the whole batch is one call.
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		if (L->attn_q_norm != NULL)
		{
			llmcpu_rmsnorm_gamma_multi_f32(q, llmcpu_slice_f32_view(q), nt * n_head, head_dim,
			                               f32_of(L->attn_q_norm, head_dim), h->rms_eps);
		}
		if (!reuse_kv)
		{
			if (L->attn_k_norm != NULL)
			{
				llmcpu_rmsnorm_gamma_multi_f32(k, llmcpu_slice_f32_view(k), nt * n_kv, head_dim,
				                               f32_of(L->attn_k_norm, head_dim), h->rms_eps);
			}
			// Gemma 4 also RMS-normalises V per head, with no learned gamma.
			if (h->arch_id == LLMCPU_ARCH_GEMMA4)
			{
				for (size_t g = 0; g < nt * n_kv; ++g)
				{
					const dd_slice_f32 vh = llmcpu_slice_f32_sub(v, g * head_dim, head_dim);
					llmcpu_rmsnorm_f32(vh, llmcpu_slice_f32_view(vh), h->rms_eps);
				}
			}
		}
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_NORM, t0, 0);
	}

	// RoPE on Q always; K only when freshly computed (cached K is already rotated). Gemma 3 applies its linear position
	// scaling to global layers only (HF scales rope_theta, not rope_local_base_freq).
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		const float layer_rope_scale = (h->arch_id == LLMCPU_ARCH_GEMMA3 && L->sliding_window) ? 1.0f
		                                                                                       : h->rope_freq_scale;
		const dd_view_f32 factors = rope_factors(L);
		for (int32_t t = 0; t < n_tok; ++t)
		{
			const float rpos = (float)(pos0 + t) * layer_rope_scale;
			llmcpu_rope_f32(llmcpu_slice_f32_sub(q, (size_t)t * q_dim, q_dim), (uint32_t)n_head, (uint32_t)head_dim,
			                (uint32_t)L->n_rot, rpos, freq, h->rope_mode, factors);
			if (!reuse_kv)
			{
				llmcpu_rope_f32(llmcpu_slice_f32_sub(k, (size_t)t * kv_dim, kv_dim), (uint32_t)n_kv, (uint32_t)head_dim,
				                (uint32_t)L->n_rot, rpos, freq, h->rope_mode, factors);
			}
		}
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_ATTN_ROPE, t0, 0);
	}

	// Append K/V to the layer's cache (only when freshly computed). An MTP drafter's layers read its target's cache.
	llmcpu_model_kv_cache* kv = cache->kv_ext != NULL ? cache->kv_ext : cache;
	llmcpu_model_kv_buffer* buf = &kv->bufs.p[cache->kv_buf.p[li]];
	const size_t esize = kv->kv_bf16 ? 2 : 4;
	LLMCPU_CHECK(buf->window == 0 || (L->sliding_window && buf->window == h->sliding_window));
	if (!reuse_kv)
	{
		for (int32_t t = 0; t < n_tok; ++t)
		{
			const size_t row = (size_t)((pos0 + t) % buf->rows) * kv_dim * esize;
			const dd_view_f32 kt = llmcpu_view_f32_sub(llmcpu_slice_f32_view(k), (size_t)t * kv_dim, kv_dim);
			const dd_view_f32 vt = llmcpu_view_f32_sub(llmcpu_slice_f32_view(v), (size_t)t * kv_dim, kv_dim);
			if (kv->kv_bf16)
			{
				for (size_t i = 0; i < kv_dim; ++i)
				{
					store_bf16(buf->k.p + row + 2 * i, kt.p[i]);
					store_bf16(buf->v.p + row + 2 * i, vt.p[i]);
				}
			}
			else
			{
				memcpy(buf->k.p + row, kt.p, kv_dim * sizeof(float));
				memcpy(buf->v.p + row, vt.p, kv_dim * sizeof(float));
			}
		}
	}

	const int32_t window = L->sliding_window ? h->sliding_window : 0;
	const int32_t n_seq = cache->kv_ext != NULL ? kv->cur_pos : pos0 + n_tok;
	uint64_t attn_bytes = 0;
	for (int32_t t = 0; t < n_tok; ++t)
	{
		int32_t first, last;
		llmcpu_model_attn_span(h->causal, window, pos0 + t, n_seq, &first, &last);
		attn_bytes += UINT64_C(2) * (uint64_t)(last + 1 - first) * kv_dim * esize;
	}

	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		const llmcpu_attn_layer layer = {
			.n_head = (uint32_t)n_head,
			.n_kv = (uint32_t)n_kv,
			.head_dim = (uint32_t)head_dim,
			.scale = h->attention_scale,
			.bf16 = kv->kv_bf16,
			.rows = (uint32_t)buf->rows,
			.k = dd_slice_u8_view(buf->k),
			.v = dd_slice_u8_view(buf->v),
		};
		// The layer's scratch slots, one per task the host runs at once.
		const size_t slot_floats = llmcpu_attn_slot_floats(group, head_dim);
		const dd_slice_f32 slots = llmcpu_slice_f32_sub(cache->sscores, 0, (size_t)cache->n_attn_slots * slot_floats);
		const dd_view_f32 qv = llmcpu_slice_f32_view(q);
		llmcpu_key_span spans[LLMCPU_FORWARD_SPAN_TOKENS];
		for (int32_t g0 = 0; g0 < n_tok; g0 += LLMCPU_FORWARD_SPAN_TOKENS)
		{
			const int32_t g = n_tok - g0 < LLMCPU_FORWARD_SPAN_TOKENS ? n_tok - g0 : LLMCPU_FORWARD_SPAN_TOKENS;
			for (int32_t i = 0; i < g; ++i)
			{
				llmcpu_model_attn_span(h->causal, window, pos0 + g0 + i, n_seq, &spans[i].first, &spans[i].last);
			}
			const llmcpu_view_key_span group_spans = {spans, (size_t)g};
			llmcpu_attn_batch(&layer, llmcpu_view_f32_sub(qv, (size_t)g0 * q_dim, (size_t)g * q_dim), group_spans,
			                  &m->dispatch, llmcpu_slice_f32_sub(attn, (size_t)g0 * q_dim, (size_t)g * q_dim), slots,
			                  cache->sattn_part);
		}
		// Qwen3.5 scales each head's output by its gate.
		if (L->attn_gated)
		{
			llmcpu_mul_sigmoid_f32(attn, llmcpu_slice_f32_view(gate));
		}
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_ATTN_CORE, t0, attn_bytes);
	}

	// Output projection: [q_dim] -> [n_embd], into the normed buffer, which the QKV gemvs have finished with.
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		gemv_batch(L->attn_output, llmcpu_slice_f32_view(attn), q_dim, &m->dispatch,
		           llmcpu_slice_f32_sub(cache->snormed, 0, nt * n_embd), n_embd, nt, cache->squant);
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_ATTN_OUT, t0, llmcpu_tensor_weight_bytes(L->attn_output));
	}
}

/* Runs n_tok consecutive tokens (positions pos0 ..) through one transformer block. X is [n_tok, n_embd], token-major
 * and contiguous, and is updated in place. ple holds the batch's per-layer inputs (empty when the model has none). */
static void layer_forward(const llmcpu_model* m, llmcpu_model_kv_cache* cache, int32_t li, int32_t pos0, int32_t n_tok,
                          dd_slice_f32 X, dd_view_f32 ple)
{
	const llmcpu_model_hparams* h = &m->hparams;
	const llmcpu_model_layer* L = &m->layers.p[li];
	const size_t nt = (size_t)n_tok;
	const size_t n_embd = (size_t)h->n_embd;
	const size_t n_embd_all = nt * n_embd;
	const dd_slice_f32 normed = llmcpu_slice_f32_sub(cache->snormed, 0, n_embd_all);

	// --- attention block, or a Gated DeltaNet in its place ---
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		llmcpu_rmsnorm_gamma_multi_f32(normed, llmcpu_slice_f32_view(X), nt, n_embd, f32_of(L->attn_norm, n_embd),
		                               h->rms_eps);
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_NORM, t0, 0);
	}
	if (L->rs_index >= 0)
	{
		delta_net_forward(m, cache, L, n_tok);
	}
	else
	{
		attention_forward(m, cache, li, pos0, n_tok);
	}

	// Post-attention RMSNorm (Gemma) + residual.
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		if (L->post_attention_norm != NULL)
		{
			llmcpu_rmsnorm_gamma_multi_f32(normed, llmcpu_slice_f32_view(normed), nt, n_embd,
			                               f32_of(L->post_attention_norm, n_embd), h->rms_eps);
		}
		llmcpu_add_inplace_f32(X, llmcpu_slice_f32_view(normed));
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_NORM, t0, 0);
	}

	// --- MLP block (gated). Gemma uses gelu(gate)*up; Llama and Qwen use silu(gate)*up (SwiGLU). ---
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		llmcpu_rmsnorm_gamma_multi_f32(normed, llmcpu_slice_f32_view(X), nt, n_embd, f32_of(L->ffn_norm, n_embd),
		                               h->rms_eps);
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_NORM, t0, 0);
	}

	// Qwen's experts read the normed state too, so they run before the dense MLP writes its output over it.
	const bool qwen_moe = L->ffn_gate_inp_shexp != NULL;
	if (qwen_moe)
	{
		moe_forward(m, cache, L, llmcpu_slice_f32_view(normed), n_tok);
	}

	const size_t n_ff = (size_t)L->n_ff;
	const dd_slice_f32 gate = llmcpu_slice_f32_sub(cache->sgate, 0, nt * n_ff);
	const dd_slice_f32 up = llmcpu_slice_f32_sub(cache->sup, 0, nt * n_ff);
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		gemv_batch(L->ffn_gate, llmcpu_slice_f32_view(normed), n_embd, &m->dispatch, gate, n_ff, nt, cache->squant);
		gemv_batch(L->ffn_up, llmcpu_slice_f32_view(normed), n_embd, &m->dispatch, up, n_ff, nt, cache->squant);
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_FFN_GATE_UP, t0,
		                llmcpu_tensor_weight_bytes(L->ffn_gate) + llmcpu_tensor_weight_bytes(L->ffn_up));
	}
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		if (h->arch_id == LLMCPU_ARCH_GEMMA3 || h->arch_id == LLMCPU_ARCH_GEMMA4)
		{
			llmcpu_gelu_mul_f32(gate, llmcpu_slice_f32_view(gate), llmcpu_slice_f32_view(up));
		}
		else
		{
			llmcpu_swiglu_f32(gate, llmcpu_slice_f32_view(gate), llmcpu_slice_f32_view(up));
		}
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_FFN_ACT, t0, 0);
	}
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		gemv_batch(L->ffn_down, llmcpu_slice_f32_view(gate), n_ff, &m->dispatch, normed, n_embd, nt, cache->squant);
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_FFN_DOWN, t0, llmcpu_tensor_weight_bytes(L->ffn_down));
	}

	// Mixture of experts: the dense MLP above is the shared expert. Qwen gates its output with one value a token; Gemma
	// normalises both halves on their own. Then they are summed.
	if (qwen_moe)
	{
		for (size_t t = 0; t < nt; ++t)
		{
			const float g = cache->smoe_in.p[t];
			for (size_t i = 0; i < n_embd; ++i)
			{
				normed.p[t * n_embd + i] *= g;
			}
		}
		llmcpu_add_inplace_f32(normed, llmcpu_view_f32_sub(llmcpu_slice_f32_view(cache->smoe_out), 0, n_embd_all));
	}
	else if (L->n_ff_exp > 0)
	{
		{
			const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
			llmcpu_rmsnorm_gamma_multi_f32(normed, llmcpu_slice_f32_view(normed), nt, n_embd,
			                               f32_of(L->post_ffw_norm_1, n_embd), h->rms_eps);
			llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_NORM, t0, 0);
		}
		moe_forward(m, cache, L, llmcpu_slice_f32_view(X), n_tok);
		llmcpu_add_inplace_f32(normed, llmcpu_view_f32_sub(llmcpu_slice_f32_view(cache->smoe_out), 0, n_embd_all));
	}

	// Post-FFW RMSNorm (Gemma) + residual.
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		if (L->post_ffw_norm != NULL)
		{
			llmcpu_rmsnorm_gamma_multi_f32(normed, llmcpu_slice_f32_view(normed), nt, n_embd,
			                               f32_of(L->post_ffw_norm, n_embd), h->rms_eps);
		}
		llmcpu_add_inplace_f32(X, llmcpu_slice_f32_view(normed));
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_NORM, t0, 0);
	}

	// --- Per-Layer Embedding (PLE) block (Gemma 4) ---
	// g = gelu(inp_gate(x)) * inp_per_layer[li]; x += post_norm(proj(g))
	if (L->inp_gate != NULL && L->proj != NULL && ple.len != 0)
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		const size_t ple_dim = (size_t)L->inp_gate->ne[1]; // [n_embd, ple_dim]
		const size_t ple_total = (size_t)h->ple_dim * (size_t)h->n_layer;
		const dd_slice_f32 g = llmcpu_slice_f32_sub(cache->sple_gate, 0, nt * ple_dim);
		gemv_batch(L->inp_gate, llmcpu_slice_f32_view(X), n_embd, &m->dispatch, g, ple_dim, nt, cache->squant);
		llmcpu_gelu_f32(g, llmcpu_slice_f32_view(g));
		for (size_t t = 0; t < nt; ++t)
		{
			llmcpu_mul_inplace_f32(llmcpu_slice_f32_sub(g, t * ple_dim, ple_dim),
			                       llmcpu_view_f32_sub(ple, t * ple_total + (size_t)li * (size_t)h->ple_dim, ple_dim));
		}

		const dd_slice_f32 contrib = llmcpu_slice_f32_sub(cache->sple_contrib, 0, n_embd_all);
		gemv_batch(L->proj, llmcpu_slice_f32_view(g), ple_dim, &m->dispatch, contrib, n_embd, nt, cache->squant);
		if (L->post_norm != NULL)
		{
			llmcpu_rmsnorm_gamma_multi_f32(contrib, llmcpu_slice_f32_view(contrib), nt, n_embd,
			                               f32_of(L->post_norm, n_embd), h->rms_eps);
		}
		llmcpu_add_inplace_f32(X, llmcpu_slice_f32_view(contrib));
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_PLE_LAYER, t0,
		                llmcpu_tensor_weight_bytes(L->inp_gate) + llmcpu_tensor_weight_bytes(L->proj));
	}

	// Gemma 4's layer_scalar.
	if (L->layer_output_scale != NULL)
	{
		const float s_val = llmcpu_tensor_f32(L->layer_output_scale)[0];
		for (size_t i = 0; i < n_embd_all; ++i)
		{
			X.p[i] *= s_val;
		}
	}
}

/* The bytes a drafter step streams: its input and output projections, its lm_head and its layers' projections. */
static uint64_t draft_bytes(const llmcpu_model* d, const llmcpu_tensor* lm_head)
{
	uint64_t bytes = llmcpu_tensor_weight_bytes(d->nextn_pre) + llmcpu_tensor_weight_bytes(d->nextn_post) +
	                 llmcpu_tensor_weight_bytes(lm_head);
	for (size_t li = 0; li < d->layers.len; ++li)
	{
		const llmcpu_model_layer* L = &d->layers.p[li];
		bytes += llmcpu_tensor_weight_bytes(L->attn_q) + llmcpu_tensor_weight_bytes(L->attn_output) +
		         llmcpu_tensor_weight_bytes(L->ffn_gate) + llmcpu_tensor_weight_bytes(L->ffn_up) +
		         llmcpu_tensor_weight_bytes(L->ffn_down);
	}
	return bytes;
}

static const llmcpu_tensor* lm_head_of(const llmcpu_model* m)
{
	return m->output != NULL ? m->output : m->token_embd;
}

dd_status llmcpu_model_forward(const llmcpu_model* m, llmcpu_model_kv_cache* cache, llmcpu_view_token tokens,
                               int32_t pos0, dd_error* error)
{
	const llmcpu_model_hparams* h = &m->hparams;
	char text[160];
	if (tokens.len == 0 || tokens.len > (size_t)cache->n_batch)
	{
		snprintf(text, sizeof text, "%zu tokens in one forward pass (at most %" PRId32 ")", tokens.len, cache->n_batch);
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr(text));
	}
	if (pos0 != cache->cur_pos)
	{
		snprintf(text, sizeof text, "position %" PRId32 " does not follow the cache (%" PRId32 ")", pos0,
		         cache->cur_pos);
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr(text));
	}
	if (!h->causal && pos0 != 0)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("a bidirectional model takes its whole sequence in one pass"));
	}
	const int32_t n_tok = (int32_t)tokens.len;
	if ((int64_t)pos0 + n_tok > cache->n_ctx)
	{
		snprintf(text, sizeof text, "%" PRId32 " more tokens do not fit the %" PRId32 "-token context", n_tok,
		         cache->n_ctx);
		return dd_fail(error, DD_LIMIT, dd_string_cstr(text));
	}
	for (int32_t t = 0; t < n_tok; ++t)
	{
		if (tokens.p[t] < 0 || tokens.p[t] >= h->n_vocab)
		{
			snprintf(text, sizeof text, "token %" PRId32 " is outside the vocabulary [0, %" PRId32 ")", tokens.p[t],
			         h->n_vocab);
			return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr(text));
		}
	}

	// A sequence that starts again starts its recurrent state afresh.
	if (pos0 == 0)
	{
		zero_f32(cache->conv_state);
		zero_f32(cache->ssm_state);
	}

	const size_t nt = (size_t)n_tok;
	const size_t n_embd = (size_t)h->n_embd;
	const int32_t ple_dim = h->ple_dim;
	const size_t ple_total = (size_t)ple_dim * (size_t)h->n_layer;
	const dd_slice_f32 X = llmcpu_slice_f32_sub(cache->sx, 0, nt * n_embd);
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		for (int32_t t = 0; t < n_tok; ++t)
		{
			llmcpu_model_embed_row(m->token_embd, llmcpu_slice_f32_sub(X, (size_t)t * n_embd, n_embd), tokens.p[t],
			                       h->embd_scale);
		}
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_EMBED, t0, 0);
	}

	// Per-layer inputs: rms_norm(per_layer_model_proj(x) / sqrt(n_embd)), averaged with the token's own row of
	// per_layer_token_embd (scaled by sqrt(ple_dim)) when the model has that table.
	dd_view_f32 ple = {NULL, 0};
	if (ple_dim > 0)
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		const dd_slice_f32 inputs = llmcpu_slice_f32_sub(cache->sple_inputs, 0, nt * ple_total);
		const bool have_table = m->per_layer_token_embd != NULL;
		const dd_slice_f32 bproj = have_table ? llmcpu_slice_f32_sub(cache->sple_proj, 0, nt * ple_total) : inputs;

		if (have_table)
		{
			const float tok_scale = sqrtf((float)ple_dim);
			for (int32_t t = 0; t < n_tok; ++t)
			{
				llmcpu_model_embed_row(m->per_layer_token_embd,
				                       llmcpu_slice_f32_sub(inputs, (size_t)t * ple_total, ple_total), tokens.p[t],
				                       tok_scale);
			}
		}

		gemv_batch(m->per_layer_model_proj, llmcpu_slice_f32_view(X), n_embd, &m->dispatch, bproj, ple_total, nt,
		           cache->squant);

		const float inv_sqrt_n_embd = 1.0f / sqrtf((float)n_embd);
		for (size_t i = 0; i < nt * ple_total; ++i)
		{
			bproj.p[i] *= inv_sqrt_n_embd;
		}

		// Each layer's slice is an independent RMSNorm group, and the gamma is shared, so the whole batch is one call.
		llmcpu_rmsnorm_gamma_multi_f32(bproj, llmcpu_slice_f32_view(bproj), nt * (size_t)h->n_layer, (size_t)ple_dim,
		                               f32_of(m->per_layer_proj_norm, (size_t)ple_dim), h->rms_eps);

		if (have_table)
		{
			const float inv_sqrt2 = 1.0f / sqrtf(2.0f);
			for (size_t i = 0; i < nt * ple_total; ++i)
			{
				inputs.p[i] = (bproj.p[i] + inputs.p[i]) * inv_sqrt2;
			}
		}
		ple = llmcpu_slice_f32_view(inputs);
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_PLE_PREP, t0,
		                llmcpu_tensor_weight_bytes(m->per_layer_model_proj));
	}

	for (int32_t li = 0; li < h->n_layer; ++li)
	{
		layer_forward(m, cache, li, pos0, n_tok, X, ple);
	}

	if (m->output_norm != NULL)
	{
		const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
		llmcpu_rmsnorm_gamma_multi_f32(X, llmcpu_slice_f32_view(X), nt, n_embd, f32_of(m->output_norm, n_embd),
		                               h->rms_eps);
		llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_NORM, t0, 0);
	}

	cache->cur_pos = pos0 + n_tok;
	const int32_t kv_before = pos0 == 0 ? 0 : cache->kv_written;
	cache->kv_written = kv_before > cache->cur_pos ? kv_before : cache->cur_pos;
	return DD_OK;
}

dd_view_f32 llmcpu_model_last_hidden(const llmcpu_model* m, const llmcpu_model_kv_cache* cache, int32_t n_tok)
{
	const size_t n_embd = (size_t)m->hparams.n_embd;
	LLMCPU_CHECK(n_tok >= 1 && (size_t)n_tok <= (size_t)cache->n_batch);
	return llmcpu_view_f32_sub(llmcpu_slice_f32_view(cache->sx), (size_t)(n_tok - 1) * n_embd, n_embd);
}

void llmcpu_model_logits(const llmcpu_model* m, dd_view_f32 hidden, llmcpu_model_kv_cache* cache, dd_slice_f32 logits)
{
	const llmcpu_tensor* lm_head = lm_head_of(m);
	const size_t n_vocab = (size_t)m->hparams.n_vocab;
	const dd_slice_f32 row = llmcpu_slice_f32_sub(logits, 0, n_vocab);
	const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
	llmcpu_model_gemv(lm_head, hidden, &m->dispatch, cache->squant, row);
	if (m->hparams.final_logit_softcap > 0)
	{
		llmcpu_softcap_f32(row, llmcpu_slice_f32_view(row), m->hparams.final_logit_softcap);
	}
	llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_LM_HEAD, t0, llmcpu_tensor_weight_bytes(lm_head));
}

void llmcpu_model_logits_batch(const llmcpu_model* m, llmcpu_model_kv_cache* cache, int32_t n, dd_slice_f32 logits,
                               bool soft_cap)
{
	LLMCPU_CHECK(n >= 0 && n <= cache->n_batch);
	const llmcpu_tensor* lm_head = lm_head_of(m);
	const size_t n_vocab = (size_t)m->hparams.n_vocab;
	const size_t n_embd = (size_t)m->hparams.n_embd;
	const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
	gemv_batch(lm_head, llmcpu_slice_f32_view(cache->sx), n_embd, &m->dispatch, logits, n_vocab, (size_t)n,
	           cache->squant);
	llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_LM_HEAD, t0, llmcpu_tensor_weight_bytes(lm_head));
	if (soft_cap && m->hparams.final_logit_softcap > 0)
	{
		for (int32_t i = 0; i < n; ++i)
		{
			const dd_slice_f32 row = llmcpu_slice_f32_sub(logits, (size_t)i * n_vocab, n_vocab);
			llmcpu_softcap_f32(row, llmcpu_slice_f32_view(row), m->hparams.final_logit_softcap);
		}
	}
}

llmcpu_token llmcpu_model_argmax(const llmcpu_model* m, dd_view_f32 hidden, llmcpu_model_kv_cache* cache,
                                 dd_slice_f32 scratch)
{
	const llmcpu_tensor* lm_head = lm_head_of(m);
	const uint64_t t0 = llmcpu_perf_begin(cache->perf, &m->host);
	llmcpu_token best = 0;
	// BF16 streams the projection through a running argmax; the quantized formats write the logits (a ~1 MB pass, small
	// next to the gemv).
	if (lm_head->type == LLMCPU_TYPE_BF16)
	{
		best = llmcpu_gemv_bf16w_argmax_f32x(lm_head, hidden, &m->dispatch, scratch);
	}
	else
	{
		const size_t rows = (size_t)lm_head->ne[1];
		llmcpu_model_gemv(lm_head, hidden, &m->dispatch, cache->squant, scratch);
		best = llmcpu_argmax_f32(llmcpu_view_f32_sub(llmcpu_slice_f32_view(scratch), 0, rows));
	}
	llmcpu_perf_end(cache->perf, &m->host, LLMCPU_PERF_LM_HEAD, t0, llmcpu_tensor_weight_bytes(lm_head));
	return best;
}

llmcpu_token llmcpu_model_draft_step(const llmcpu_model* drafter, const llmcpu_model* target,
                                     llmcpu_model_kv_cache* dcache, llmcpu_token token, dd_view_f32 h, int32_t pos,
                                     dd_slice_f32 h_out, float* p)
{
	const llmcpu_model_hparams* dh = &drafter->hparams;
	const size_t n_tgt = (size_t)dh->n_embd_target;
	const size_t n_embd = (size_t)dh->n_embd;
	const size_t n_vocab = (size_t)dh->n_vocab;
	const llmcpu_tensor* lm_head = lm_head_of(drafter);
	LLMCPU_CHECK(h.len >= n_tgt && dcache->sdraft_in.len >= 2 * n_tgt && dcache->sdraft_logits.len >= n_vocab);

	// The step is profiled as one phase: its layers' own scopes are off.
	const uint64_t t0 = llmcpu_perf_begin(dcache->perf, &drafter->host);
	llmcpu_perf_pause(dcache->perf);

	// [the target's embedding of the token | the hidden state before it]
	const dd_slice_f32 xh = llmcpu_slice_f32_sub(dcache->sdraft_in, 0, 2 * n_tgt);
	llmcpu_model_embed_row(target->token_embd, llmcpu_slice_f32_sub(xh, 0, n_tgt), token, target->hparams.embd_scale);
	copy_f32(llmcpu_slice_f32_sub(xh, n_tgt, n_tgt), llmcpu_view_f32_sub(h, 0, n_tgt));
	const dd_slice_f32 x = llmcpu_slice_f32_sub(dcache->sx, 0, n_embd);
	llmcpu_model_gemv(drafter->nextn_pre, llmcpu_slice_f32_view(xh), &drafter->dispatch, dcache->squant, x);

	// All steps of a round share the position of the first token. The drafter's layers take no per-layer inputs.
	const dd_view_f32 no_ple = {NULL, 0};
	for (int32_t li = 0; li < dh->n_layer; ++li)
	{
		layer_forward(drafter, dcache, li, pos, 1, x, no_ple);
	}
	llmcpu_rmsnorm_gamma_multi_f32(x, llmcpu_slice_f32_view(x), 1, n_embd, f32_of(drafter->output_norm, n_embd),
	                               dh->rms_eps);
	llmcpu_model_gemv(drafter->nextn_post, llmcpu_slice_f32_view(x), &drafter->dispatch, dcache->squant, h_out);

	const dd_slice_f32 logits = llmcpu_slice_f32_sub(dcache->sdraft_logits, 0, n_vocab);
	llmcpu_model_gemv(lm_head, llmcpu_slice_f32_view(x), &drafter->dispatch, dcache->squant, logits);
	size_t best = 0;
	for (size_t i = 1; i < n_vocab; ++i)
	{
		if (logits.p[i] > logits.p[best])
		{
			best = i;
		}
	}
	llmcpu_softmax_f32_inplace(logits);
	*p = logits.p[best];

	llmcpu_perf_resume(dcache->perf);
	llmcpu_perf_end(dcache->perf, &drafter->host, LLMCPU_PERF_DRAFT, t0, t0 != 0 ? draft_bytes(drafter, lm_head) : 0);
	return (llmcpu_token)best;
}

void llmcpu_model_attn_span(bool causal, int32_t window, int32_t pos, int32_t n_seq, int32_t* first, int32_t* last)
{
	if (causal)
	{
		*first = (window > 0 && pos + 1 > window) ? pos + 1 - window : 0;
		*last = pos < n_seq - 1 ? pos : n_seq - 1;
		return;
	}
	*first = 0;
	*last = n_seq - 1;
	if (window > 0)
	{
		const int32_t half = window / 2;
		*first = pos - half > 0 ? pos - half : 0;
		*last = pos + half < n_seq - 1 ? pos + half : n_seq - 1;
	}
}

void llmcpu_model_pool(llmcpu_model_pooling pooling, dd_view_f32 rows, int32_t n_tok, int32_t n, dd_slice_f32 out)
{
	const size_t w = (size_t)n;
	const size_t nt = (size_t)n_tok;
	LLMCPU_CHECK(n_tok > 0 && rows.len >= nt * w && out.len >= w);
	if (pooling == LLMCPU_POOL_CLS || pooling == LLMCPU_POOL_LAST)
	{
		const size_t row = pooling == LLMCPU_POOL_CLS ? 0 : nt - 1;
		copy_f32(llmcpu_slice_f32_sub(out, 0, w), llmcpu_view_f32_sub(rows, row * w, w));
		return;
	}
	for (size_t i = 0; i < w; ++i)
	{
		double sum = 0.0;
		for (size_t t = 0; t < nt; ++t)
		{
			sum += (double)rows.p[t * w + i];
		}
		out.p[i] = (float)(sum / n_tok);
	}
}

void llmcpu_model_l2_normalize(dd_slice_f32 x)
{
	double ss = 0.0;
	for (size_t i = 0; i < x.len; ++i)
	{
		ss += (double)x.p[i] * (double)x.p[i];
	}
	if (!(ss > 0.0))
	{
		return;
	}
	const float inv = (float)(1.0 / sqrt(ss));
	for (size_t i = 0; i < x.len; ++i)
	{
		x.p[i] *= inv;
	}
}

/* The vector of `text` into out. Its working memory comes from `arena`, which the caller restores. */
static dd_status embed_text(const llmcpu_model* m, dd_string text, dd_arena* arena, dd_slice_f32 out, dd_error* error)
{
	const llmcpu_model_hparams* h = &m->hparams;
	const llmcpu_tokenizer* tok = &m->tokenizer;

	// [BOS] text [EOS], with the text cut so that the whole fits. The text is counted first, then encoded.
	size_t count = 0;
	dd_status st = llmcpu_tokenizer_encode(tok, text, tok->add_bos, (llmcpu_slice_token){NULL, 0}, &count, arena,
	                                       error);
	if (st != DD_OK)
	{
		return st;
	}
	llmcpu_token* ids = dd_arena_array(arena, count + 1, sizeof *ids, _Alignof(llmcpu_token));
	if (ids == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("out of memory tokenizing the text"));
	}
	size_t encoded = 0;
	st = llmcpu_tokenizer_encode(tok, text, tok->add_bos, (llmcpu_slice_token){ids, count}, &encoded, arena, error);
	if (st != DD_OK)
	{
		return st;
	}
	LLMCPU_CHECK(encoded == count);

	const bool eos = tok->add_eos && tok->eos_id >= 0;
	const size_t max_tokens = (size_t)(h->n_ctx < LLMCPU_EMBED_MAX_TOKENS ? h->n_ctx : LLMCPU_EMBED_MAX_TOKENS);
	const size_t reserved = eos ? 1 : 0;
	const size_t limit = max_tokens > reserved ? max_tokens - reserved : 0;
	size_t keep = count;
	if (count > limit)
	{
		char note[96];
		snprintf(note, sizeof note, "embedding the first %zu of %zu tokens", limit, count);
		llmcpu_host_log(&m->host, LLMCPU_LOG_DEBUG, dd_string_cstr(note));
		keep = limit;
	}
	if (eos)
	{
		ids[keep] = tok->eos_id;
	}
	const size_t n_tok = keep + reserved;
	if (n_tok == 0)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, (dd_string)DD_STR("there is no text to embed"));
	}

	llmcpu_model_kv_plan plan;
	st = llmcpu_model_kv_plan_make(m, (int32_t)n_tok, (int32_t)n_tok, true, llmcpu_threads(&m->dispatch), &plan, error);
	if (st != DD_OK)
	{
		return st;
	}
	llmcpu_model_kv_cache cache;
	st = llmcpu_model_kv_carve(m, &plan, arena, &cache, error);
	if (st != DD_OK)
	{
		return st;
	}
	const llmcpu_view_token tokens = {ids, n_tok};
	st = llmcpu_model_forward(m, &cache, tokens, 0, error);
	if (st != DD_OK)
	{
		return st;
	}

	size_t width = (size_t)h->n_embd;
	for (size_t i = 0; i < m->n_embd_proj; ++i)
	{
		if ((size_t)m->embd_proj[i]->ne[1] > width)
		{
			width = (size_t)m->embd_proj[i]->ne[1];
		}
	}
	float* a_mem = dd_arena_array(arena, width, sizeof(float), _Alignof(float));
	float* b_mem = dd_arena_array(arena, width, sizeof(float), _Alignof(float));
	if (a_mem == NULL || b_mem == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("out of memory embedding the text"));
	}
	dd_slice_f32 a = {a_mem, width};
	dd_slice_f32 b = {b_mem, width};
	llmcpu_model_pool(h->pooling, llmcpu_slice_f32_view(cache.sx), (int32_t)n_tok, h->n_embd, a);
	for (size_t i = 0; i < m->n_embd_proj; ++i)
	{
		llmcpu_model_gemv(m->embd_proj[i], llmcpu_slice_f32_view(a), &m->dispatch, cache.squant, b);
		const dd_slice_f32 swap = a;
		a = b;
		b = swap;
	}
	// Matryoshka models are trained so that a prefix of the vector is itself an embedding; it is normalised on its own.
	const dd_slice_f32 prefix = llmcpu_slice_f32_sub(a, 0, out.len);
	llmcpu_model_l2_normalize(prefix);
	copy_f32(out, llmcpu_slice_f32_view(prefix));
	return DD_OK;
}

dd_status llmcpu_model_embed(const llmcpu_model* m, dd_string text, dd_arena* scratch, dd_slice_f32 out,
                             dd_error* error)
{
	dd_arena_mark mark;
	dd_status st;
	if (m->hparams.n_embd_out <= 0)
	{
		return dd_fail(error, DD_UNSUPPORTED,
		               (dd_string)DD_STR("this model generates text; it is not a text-embedding model"));
	}
	if (out.len == 0 || out.len > (size_t)m->hparams.n_embd_out)
	{
		char msg[128];
		(void)snprintf(msg, sizeof msg, "this model's embeddings have up to %" PRId32 " values, not %zu",
		               m->hparams.n_embd_out, out.len);
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr(msg));
	}
	mark = dd_arena_save(scratch);
	st = embed_text(m, text, scratch, out, error);
	dd_arena_restore(scratch, mark);
	return st;
}
