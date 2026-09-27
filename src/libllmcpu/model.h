/* model.h - a model: the block that holds it, the loader that fills it, the per-layer structs the forward pass reads,
 * the KV plan that sizes a session's cache, and the cache's state rules. Internal; the public API is llmcpu.h.
 *
 * Reads: the GGUF file the caller holds (indexed once in place, decoded once at load), the config's host (its
 *   executable memory, through the JIT, its clock and its log) and dispatch (its threads), and the scratch arena.
 * Writes: the model's block, which llmcpu_model_init carves from the caller's block (or llmcpu_model_create takes from
 *   the caller's allocator): the model struct at its start, the GGUF index, the tokenizer tables, the tensor
 *   descriptors, the layers, the JIT table and the decoded weights; and the kernels, in one executable region from the
 *   host. The file is never written.
 * Lifetimes: the file must outlive the model and every session. Tensor data points into the file (F32, and BF16 under
 *   LLMCPU_WEIGHTS_BF16) or into the decoded weights in the block. llmcpu_model_destroy() gives the executable region
 *   back to the host, and the block to the allocator create took it from. A session's cache is carved into its block by
 *   llmcpu_model_kv_carve(): the cache's slices point into that arena and live as long as it does.
 */

#ifndef LLMCPU_MODEL_H
#define LLMCPU_MODEL_H

#include "gguf.h"
#include "jit_kernel.h"
#include "llmcpu_base.h"
#include "nn_ops.h"
#include "nn_ops_attn.h" /* LLMCPU_ATTN_BLOCK: keys per attention block, which the rings and the spans are cut to */
#include "runtime.h"
#include "tokenizer.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Tokens per prefill batch: large enough to amortise a weight pass, small enough that the batch's activations stay in
 * L2. */
enum
{
	LLMCPU_PREFILL_BATCH = 16
};

/* The most tokens llmcpu_model_embed() looks at; longer input is cut. */
enum
{
	LLMCPU_EMBED_MAX_TOKENS = 8192
};

/* The most experts per layer; bounds the stack-resident bookkeeping of the router. */
enum
{
	LLMCPU_MAX_EXPERTS = 512
};

typedef enum llmcpu_model_arch
{
	LLMCPU_ARCH_GEMMA3 = 0,
	LLMCPU_ARCH_GEMMA4 = 1,
	LLMCPU_ARCH_LLAMA = 2,
	LLMCPU_ARCH_QWEN2 = 3, /* Qwen2, Qwen2.5: Llama layers with Q/K/V biases */
	LLMCPU_ARCH_QWEN3 = 4, /* Qwen3: Llama layers with per-head Q/K norms */
	/* Qwen3.5, 3.6, 3.8 ("qwen35"): Gated DeltaNet layers, gated attention every fourth layer */
	LLMCPU_ARCH_QWEN35 = 5,
} llmcpu_model_arch;

/* How an embedding model turns per-token hidden states into one vector (GGUF <arch>.pooling_type). */
typedef enum llmcpu_model_pooling
{
	LLMCPU_POOL_NONE = 0, /* not an embedding model */
	LLMCPU_POOL_MEAN = 1,
	LLMCPU_POOL_CLS = 2, /* the first token */
	LLMCPU_POOL_LAST = 3,
} llmcpu_model_pooling;

/* One layer. The tensors are descriptors in the model's block; a NULL tensor is absent from the file. */
typedef struct llmcpu_model_layer
{
	/* Pre-norms (RMSNorm gamma, F32 vectors). */
	llmcpu_tensor* attn_norm;           /* [n_embd] */
	llmcpu_tensor* ffn_norm;            /* [n_embd] */
	llmcpu_tensor* post_attention_norm; /* [n_embd] */
	llmcpu_tensor* post_ffw_norm;       /* [n_embd] */
	llmcpu_tensor* post_norm;           /* [n_embd] */
	llmcpu_tensor* attn_q_norm;         /* [head_dim] */
	llmcpu_tensor* attn_k_norm;         /* [head_dim] */

	/* Attention projections. */
	llmcpu_tensor* attn_q;      /* [n_embd, n_head*head_dim]; [q | gate] per head when attn_gated */
	llmcpu_tensor* attn_k;      /* [n_embd, n_head_kv*head_dim] */
	llmcpu_tensor* attn_v;      /* [n_embd, n_head_kv*head_dim]; absent = V is K */
	llmcpu_tensor* attn_output; /* [n_head*head_dim, n_embd] */
	llmcpu_tensor* attn_q_b;    /* [n_head*head_dim] projection biases (Qwen2) */
	llmcpu_tensor* attn_k_b;    /* [n_head_kv*head_dim] */
	llmcpu_tensor* attn_v_b;    /* [n_head_kv*head_dim] */

	/* Gated DeltaNet (Qwen3.5's linear-attention layers), in place of attention. q, k and v come from one projection,
	 * through a short causal convolution; a decaying delta rule writes v into a per-head matrix along k, and q reads it
	 * back. Shapes are in llmcpu_model_hparams (ssm_*). */
	llmcpu_tensor* ssm_qkv;     /* attn_qkv [n_embd, 2*n_k*d_k + n_v*d_v] */
	llmcpu_tensor* ssm_gate;    /* attn_gate [n_embd, n_v*d_v]: the output gate z */
	llmcpu_tensor* ssm_alpha;   /* [n_embd, n_v] (F32): the decay's input */
	llmcpu_tensor* ssm_beta;    /* [n_embd, n_v] (F32): the write strength's input */
	llmcpu_tensor* ssm_conv1d;  /* [d_conv, 2*n_k*d_k + n_v*d_v] (F32) */
	llmcpu_tensor* ssm_dt;      /* [n_v] decay bias */
	llmcpu_tensor* ssm_a;       /* [n_v] -exp(A_log): the decay rate */
	llmcpu_tensor* ssm_norm;    /* [d_v] output norm gamma */
	llmcpu_tensor* ssm_out;     /* [n_v*d_v, n_embd] */
	const float* ssm_conv_taps; /* ssm_conv1d transposed: [d_conv][conv channels], in the weights allocation */

	/* MLP projections. */
	llmcpu_tensor* ffn_gate; /* [n_embd, n_ff] */
	llmcpu_tensor* ffn_up;   /* [n_embd, n_ff] */
	llmcpu_tensor* ffn_down; /* [n_ff, n_embd] */

	/* Per-layer-input embedding gate (Gemma 4 PLE). */
	llmcpu_tensor* inp_gate;           /* [n_embd, ple_dim] */
	llmcpu_tensor* proj;               /* [ple_dim, n_embd] */
	llmcpu_tensor* layer_output_scale; /* [1] */

	/* Mixture of experts (Gemma 4 26B A4B, Qwen3.6-35B-A3B): beside the dense MLP above, a router picks n_expert_used of
	 * n_expert small gated MLPs per token. Expert weights are stacked [cols, rows, n_expert] and stored as one
	 * split-layout matrix per expert, back to back (see llmcpu_tensor_expert_matrix). In Gemma's layout the router and
	 * the experts norm their own input and the two outputs have norms of their own; in Qwen's, both read the normed
	 * state the dense MLP reads, and a sigmoid gate scales the dense MLP's output. */
	llmcpu_tensor* ffn_gate_inp;        /* [n_embd, n_expert] router (F32) */
	llmcpu_tensor* ffn_gate_inp_shexp;  /* [n_embd] the dense MLP's gate; Qwen's layout only */
	llmcpu_tensor* ffn_gate_inp_scale;  /* [n_embd] router input scale; this and the norms below, Gemma's only */
	llmcpu_tensor* ffn_gate_up_exps;    /* [n_embd, 2*n_ff_exp, n_expert]: gate rows, then up rows */
	llmcpu_tensor* ffn_gate_exps;       /* [n_embd, n_ff_exp, n_expert] when gate and up are separate */
	llmcpu_tensor* ffn_up_exps;         /* [n_embd, n_ff_exp, n_expert] */
	llmcpu_tensor* ffn_down_exps;       /* [n_ff_exp, n_embd, n_expert] */
	llmcpu_tensor* ffn_down_exps_scale; /* [n_expert] per-expert output scale; optional */
	llmcpu_tensor* pre_ffw_norm_2;      /* [n_embd] expert input norm */
	llmcpu_tensor* post_ffw_norm_1;     /* [n_embd] dense MLP output norm */
	llmcpu_tensor* post_ffw_norm_2;     /* [n_embd] expert output norm */
	int32_t n_ff_exp;                   /* 0: no experts in this layer */

	/* Per-layer shapes, resolved once at load. */
	int32_t n_ff;
	int32_t head_dim;
	int32_t n_head;
	int32_t n_head_kv;
	int32_t n_rot;
	int32_t kv_layer; /* the layer whose K/V cache this layer reads: itself unless shared; -1 for none */
	int32_t rs_index; /* a Gated DeltaNet layer's slot in the recurrent state; -1 for attention layers */
	bool attn_gated;  /* Qwen3.5: attention output * sigmoid(gate), gate from attn_q */
	bool sliding_window;
	/* RoPE frequency divisors for this layer (n_rot/2 floats), or null; rope_tensor is their descriptor, whose data
	 * rope_freqs points at once the weights are decoded. */
	const llmcpu_tensor* rope_tensor;
	const float* rope_freqs;
} llmcpu_model_layer;

typedef struct llmcpu_model_layers
{
	llmcpu_model_layer* p;
	size_t len;
} llmcpu_model_layers;

typedef struct llmcpu_model_hparams
{
	llmcpu_model_arch arch_id;
	int32_t n_vocab;
	int32_t n_ctx; /* <arch>.context_length (the training context), 4096 when the file has none */
	int32_t n_embd;
	int32_t n_layer; /* layers run; a Qwen3.5 file's trailing MTP block is not one */
	int32_t n_head;
	int32_t n_head_kv;
	int32_t head_dim;
	int32_t head_dim_swa;
	int32_t rope_dim;
	int32_t rope_dim_swa;
	float rope_freq_base;
	float rope_freq_base_swa;
	float rope_freq_scale; /* 1/rope.scaling.factor (linear scaling) */
	llmcpu_rope_mode rope_mode;
	float rms_eps;
	int32_t sliding_window;
	int32_t shared_kv_layers; /* trailing layers that reuse an earlier layer's KV */
	int32_t n_layer_kv;       /* layers [0, n_layer_kv) own a KV cache */
	int32_t ple_dim;          /* embedding_length_per_layer_input (Gemma 4) */
	int32_t n_expert;         /* experts per MoE layer (0: dense model) */
	int32_t n_expert_used;    /* experts the router picks per token */
	float final_logit_softcap;
	float attention_scale;
	float embd_scale;  /* sqrt(n_embd) for Gemma, 1 for Llama and Qwen */
	int32_t file_type; /* raw GGUF general.file_type */

	/* Gated DeltaNet (qwen35): the causal convolution's width, the q/k heads and their size, the value heads and their
	 * size, and how many layers are Gated DeltaNet layers (the rest attend). */
	int32_t ssm_d_conv;
	int32_t ssm_n_k;
	int32_t ssm_d_k;
	int32_t ssm_n_v;
	int32_t ssm_d_v;
	int32_t n_layer_rs;

	/* Text-embedding models: every token sees the whole sequence (sliding layers see |i - j| <= sliding_window / 2),
	 * and the output is a pooled, projected vector of n_embd_out floats, not logits. */
	bool causal;
	llmcpu_model_pooling pooling;
	int32_t n_embd_out; /* 0: a generative model */

	/* MTP drafters (gemma4-assistant): the hidden width of the model they draft for; 0 for every other model. */
	int32_t n_embd_target;
} llmcpu_model_hparams;

/* A model. The struct is the first thing in its block, after the padding that aligns it. Its tensors, layers, tables
 * and decoded weights are the block's; the executable region is the host's. Read by llmcpu.c, model_forward.c and
 * session.c; written only while it loads. */
struct llmcpu_model
{
	/* The block this struct is in, and its size. owns_block: llmcpu_model_create() took it from an allocator, and
	 * llmcpu_model_destroy() gives it back. */
	uint8_t* block;
	size_t block_bytes;
	bool owns_block;
	llmcpu_host host;     /* the config's, copied */
	dd_dispatch dispatch; /* the config's, copied: every task the model's work spreads goes through it */

	llmcpu_gguf gguf;           /* the index over the caller's file (gguf.file is the file's view) */
	llmcpu_tokenizer tokenizer; /* the vocabulary; its tables are in the block */
	dd_string name;             /* general.name, a view into the file; empty when the file has none */
	dd_string arch;             /* general.architecture, a view into the file: "gemma3", "qwen35", ... */
	llmcpu_model_hparams hparams;
	llmcpu_weight_format weights; /* the layout the weights are decoded into */
	uint64_t n_params;            /* weights in the file */
	uint64_t file_bytes;          /* the size of the GGUF file */
	uint64_t resident_bytes;      /* the decoded weights: the bytes of `decoded`, the taps included */
	bool has_chat_template;       /* llmcpu_session_chat() knows the model's turn format */
	bool translator;              /* TranslateGemma: its template names the languages it translates */
	bool has_thinking;            /* it can reason before it answers: see llmcpu_session_config.thinking */

	/* Top-level weights. */
	llmcpu_tensor* token_embd;           /* [n_embd, n_vocab] */
	llmcpu_tensor* per_layer_token_embd; /* [ple_dim*n_layer, n_vocab] */
	llmcpu_tensor* per_layer_model_proj; /* [n_embd, ple_dim*n_layer] */
	llmcpu_tensor* per_layer_proj_norm;  /* [ple_dim] (F32) */
	llmcpu_tensor* output_norm;          /* [n_embd] (F32) */
	llmcpu_tensor* output;               /* [n_embd, n_vocab]; absent = tied to token_embd */
	llmcpu_tensor* rope_freqs;           /* [rope_dim/2] (F32) */

	/* Embedding models: linear maps applied in order to the pooled hidden state (EmbeddingGemma: dense_2 then dense_3;
	 * EmbeddingGemma 2: its output projection). n_embd_proj is 0 for generative models. */
	llmcpu_tensor* embd_proj[2];
	size_t n_embd_proj;

	/* MTP drafters: [target embedding | target hidden] -> n_embd at the input, and n_embd -> the next step's hidden at
	 * the output. */
	llmcpu_tensor* nextn_pre;  /* [2 * n_embd_target, n_embd] */
	llmcpu_tensor* nextn_post; /* [n_embd, n_embd_target] */

	llmcpu_model_layers layers;

	/* The part of the block holding every decoded weight (empty when every weight is used in place). */
	dd_slice_u8 decoded;
	/* The one executable region holding every kernel; jit_ready says whether it was made. */
	llmcpu_jit_cache jit;
	bool jit_ready;
};

/* ---- tensor helpers (the layouts the kernels read) ------------------------------------------------------------ */

/* A Q8_0 split matrix's scales follow its int8 quants (rows * cols bytes). */
static inline const uint16_t* llmcpu_tensor_q8_scales(const llmcpu_tensor* t)
{
	return (const uint16_t*)((const int8_t*)t->data + (size_t)t->ne[1] * (size_t)t->ne[0]);
}

/* A Q4_S split matrix: its packed nibbles, then BF16 scales, then BF16 biases, one of each per 32-element block. */
static inline const uint16_t* llmcpu_tensor_q4_scales(const llmcpu_tensor* t)
{
	return (const uint16_t*)((const uint8_t*)t->data + (size_t)t->ne[1] * (size_t)t->ne[0] / 2);
}

static inline const uint16_t* llmcpu_tensor_q4_biases(const llmcpu_tensor* t)
{
	return llmcpu_tensor_q4_scales(t) + (size_t)t->ne[1] * ((size_t)t->ne[0] / 32);
}

/* Bytes of weight storage a gemv over `t` streams. */
static inline uint64_t llmcpu_tensor_weight_bytes(const llmcpu_tensor* t)
{
	const uint64_t n = (uint64_t)t->ne[0] * (uint64_t)t->ne[1];
	switch (t->type)
	{
	case LLMCPU_TYPE_Q8_0: return n + n / 32 * 2;
	case LLMCPU_TYPE_Q4_S: return n / 2 + n / 32 * 4;
	case LLMCPU_TYPE_F32:
	case LLMCPU_TYPE_I32: return n * 4;
	case LLMCPU_TYPE_F16:
	case LLMCPU_TYPE_BF16: return n * 2;
	}
	return n * 2;
}

/* Expert `e` of a stacked [cols, rows, n_expert] tensor as the 2-D matrix the gemv paths take: the loader stores each
 * expert as a complete split-layout matrix, llmcpu_tensor_weight_bytes() long, back to back. */
static inline llmcpu_tensor llmcpu_tensor_expert_matrix(const llmcpu_tensor* t, int32_t e)
{
	llmcpu_tensor v = *t;
	v.n_dims = 2;
	v.ne[2] = 1;
	v.data = (const uint8_t*)t->data + (size_t)e * (size_t)llmcpu_tensor_weight_bytes(t);
	return v;
}

static inline const float* llmcpu_tensor_f32(const llmcpu_tensor* t)
{
	return (const float*)t->data;
}

/* The dtype-dispatching gemv: y = T x for a weight of any layout, large ones shared over d's threads. x holds T->ne[0]
 * values, y T->ne[1] and squant, for a quantized weight, the llmcpu_quant_floats(T->ne[0]) floats x takes in int8. */
void llmcpu_model_gemv(const llmcpu_tensor* T, dd_view_f32 x, const dd_dispatch* d, dd_slice_f32 squant,
                       dd_slice_f32 y);
/* Row `token` of an embedding table (y holds T->ne[0] values), times scale: the token's embedding. */
void llmcpu_model_embed_row(const llmcpu_tensor* T, dd_slice_f32 y, llmcpu_token token, float scale);

/* The instance's size, init, create and destroy are llmcpu.h's: llmcpu_model_size(), _init() and _create() check the
 * CPU in baseline.c and call the _avx halves in model.c (runtime.h); llmcpu_model_destroy() is model.c's. */

/* ---- the KV plan and a session's cache ------------------------------------------------------------------------ */

/* One layer group of K/V: token-major rows, kv_dim elements of BF16 (the default) or F32 each. A full buffer has n_ctx
 * rows; a causal sliding-window layer keeps only a ring of round_up(window + n_batch, LLMCPU_ATTN_BLOCK) rows. */
typedef struct llmcpu_model_kv_buffer
{
	dd_slice_u8 k;
	dd_slice_u8 v;
	int32_t rows;
	int32_t window; /* a ring's window; 0 for a full buffer */
} llmcpu_model_kv_buffer;

typedef struct llmcpu_model_kv_buffers
{
	llmcpu_model_kv_buffer* p;
	size_t len;
} llmcpu_model_kv_buffers;

typedef struct llmcpu_model_kv_cache llmcpu_model_kv_cache;

/* The cache of one session (or of one MTP drafter's pass over its target's cache), and all the forward pass's scratch:
 * every slice points into the arena it was carved from. Forward scratch is sized once, to the maxima over the layers
 * and n_batch tokens; nothing is allocated per token. */
struct llmcpu_model_kv_cache
{
	int32_t n_ctx;                 /* max positions */
	int32_t cur_pos;               /* next slot to fill */
	dd_slice_i32 kv_dim_per_layer; /* [n_layer] */
	dd_slice_i32 kv_buf;           /* [n_layer] the buffer in bufs each layer uses; -1 for none */
	llmcpu_model_kv_buffers bufs;
	bool kv_bf16;                  /* element type of every buffer */
	int32_t kv_written;            /* the highest position written since position 0, plus one */
	int32_t max_rewind;            /* how far below kv_written cur_pos may go back; INT32_MAX without rings */
	llmcpu_model_kv_cache* kv_ext; /* MTP drafter: the target's cache, whose buffers kv_buf indexes */
	llmcpu_perf* perf;             /* the session's profile, which the forward pass adds to; null for none */

	/* Recurrent state of the Gated DeltaNet layers, in slot rs_index of each: the last d_conv - 1 inputs of the layer's
	 * causal convolution, and its delta-rule matrices, [d_v][d_k] per value head. Unlike K/V it sums up the whole
	 * history, so it always describes exactly cur_pos tokens: the forward pass at position 0 clears it, and going back
	 * means llmcpu_model_state_restore(). */
	dd_slice_f32 conv_state; /* [n_layer_rs][d_conv - 1][conv_dim] */
	dd_slice_f32 ssm_state;  /* [n_layer_rs][n_v][d_v][d_k] */
	dd_slice_f32 conv_saved; /* llmcpu_model_state_save()'s copies */
	dd_slice_f32 ssm_saved;
	int32_t saved_pos; /* cur_pos when they were saved; -1: nothing saved */

	/* Forward-pass scratch. */
	dd_slice_f32 sx;           /* [n_batch, n_embd]: residual stream, then the final hidden state */
	dd_slice_f32 snormed;      /* [n_batch, n_embd] */
	dd_slice_f32 sq;           /* [n_batch, max_q_dim] */
	dd_slice_f32 sk_cur;       /* [n_batch, max_kv_dim] */
	dd_slice_f32 sv_cur;       /* [n_batch, max_kv_dim] */
	dd_slice_f32 sattn;        /* [n_batch, max_q_dim] */
	dd_slice_f32 sgate;        /* [n_batch, max_ff] */
	dd_slice_f32 sup;          /* [n_batch, max_ff] */
	dd_slice_f32 sscores;      /* n_attn_slots x attn_slot: block scores, then two partials */
	dd_slice_f32 sattn_part;   /* the decode's per-block partials, sized for the widest attention layer */
	dd_slice_f32 sple_gate;    /* [n_batch, ple_dim] */
	dd_slice_f32 sple_contrib; /* [n_batch, n_embd] */
	dd_slice_f32 sple_inputs;  /* [n_batch, ple_dim * n_layer] */
	dd_slice_f32 sple_proj;    /* [n_batch, ple_dim * n_layer]; empty without per_layer_token_embd */
	dd_slice_f32 squant;       /* a quantized gemv's int8 activations: [n_batch, llmcpu_quant_floats(max_cols)] */
	dd_slice_f32 sq_gate;      /* [n_batch, 2 * max_q_dim]: gated attention, [q | gate] per head */
	dd_slice_f32 sattn_gate;   /* [n_batch, max_q_dim]: ...and its gate half */

	/* Gated DeltaNet scratch; empty for other models. */
	dd_slice_f32 sdn_conv; /* [d_conv - 1 + n_batch, conv_dim]: convolution input, history then the batch */
	dd_slice_f32 sdn_qkv;  /* [n_batch, conv_dim]: convolution output, q | k | v per token */
	dd_slice_f32 sdn_z;    /* [n_batch, n_v * d_v]: output gate */
	dd_slice_f32 sdn_gb;   /* [n_batch, 2 * n_v]: each head's decay, then its write strength */
	dd_slice_f32 sdn_out;  /* [n_batch, n_v * d_v] */

	/* Mixture-of-experts scratch; empty for dense models. */
	dd_slice_f32 smoe_in;   /* [n_batch, n_embd]: the router's input, then the experts' (pre_ffw_norm_2), or in Qwen's
	                         * layout [n_batch]: the dense MLP's gate, one value a token */
	dd_slice_f32 smoe_out;  /* [n_batch, n_embd]: weighted sum of expert outputs */
	dd_slice_f32 smoe_rows; /* [n_batch, n_embd]: inputs gathered for one expert */
	dd_slice_f32 smoe_down; /* [n_batch, n_embd]: one expert's outputs */
	dd_slice_f32 smoe_gate_up; /* [n_batch, 2 * max_ff_exp] */
	dd_slice_f32 smoe_probs;   /* [n_batch, n_expert] */
	dd_slice_f32 smoe_weight;  /* [n_batch, n_expert_used] */
	dd_slice_i32 smoe_expert;  /* [n_batch, n_expert_used]: chosen experts */
	dd_slice_i32 smoe_pairs;   /* [n_batch]: the (token, slot) pairs that chose one expert */

	/* MTP drafter scratch; empty for other models. */
	dd_slice_f32 sdraft_in;     /* [2 * n_embd_target]: [target embedding | hidden] */
	dd_slice_f32 sdraft_logits; /* [n_vocab] */

	int32_t n_batch;       /* most tokens one forward pass may take */
	int32_t n_head_max;    /* query heads in the widest layer */
	int32_t n_attn_slots;  /* scores slots: how many chunks of attention work run at once */
	size_t attn_slot;      /* floats per slot */
	int32_t n_attn_blocks; /* the most blocks one query's keys span */
	size_t bytes;          /* K/V storage and the recurrent state, the scratch not counted */
};

/* The sizes of one cache, for a session's block. Its bytes are exact from a 16-byte aligned arena, so a session sizes
 * its block as the sum of its plans' bytes and its own parts. */
typedef struct llmcpu_model_kv_plan
{
	int32_t n_ctx;
	int32_t n_batch; /* at least 1 */
	bool kv_bf16;    /* the K/V element type: BF16, or F32 */
	int32_t n_slots; /* attention slots: the thread count, at least 1 and at most LLMCPU_MAX_THREADS */
	size_t bytes;    /* what llmcpu_model_kv_carve() takes from the arena */
} llmcpu_model_kv_plan;

/* Plans a cache of `n_ctx` positions and `n_batch` tokens per pass for `m`, with K/V as F32 when kv_f32, and attention
 * slots for n_threads threads. Fails with DD_INVALID_ARGUMENT when n_ctx is not positive, and with
 * DD_NO_MEMORY when the sizes overflow. `plan` is written only on success. */
dd_status llmcpu_model_kv_plan_make(const llmcpu_model* m, int32_t n_ctx, int32_t n_batch, bool kv_f32,
                                    uint32_t n_threads, llmcpu_model_kv_plan* plan, dd_error* error);

/* Carves `cache` from `arena` as `plan` says: its parts in the order the plan measured them, zeroed, with
 * cur_pos 0, saved_pos -1 and no drafter link. The plan's bytes must fit in the arena (a fixed arena checked by the
 * caller, or a growable one). On failure the arena is marked failed and *cache is unchanged. */
dd_status llmcpu_model_kv_carve(const llmcpu_model* m, const llmcpu_model_kv_plan* plan, dd_arena* arena,
                                llmcpu_model_kv_cache* cache, dd_error* error);

/* Makes `dcache` (carved for `drafter` from a plan of the target's n_ctx and one token per pass) read `tcache`, the
 * target's cache, which must stay put while in use. Fails with DD_UNSUPPORTED, naming both models, when
 * the drafter was not made for the target. */
dd_status llmcpu_model_draft_link(const llmcpu_model* drafter, const llmcpu_model* target,
                                  llmcpu_model_kv_cache* tcache, llmcpu_model_kv_cache* dcache, dd_error* error);

/* Moves cur_pos back to `pos` (at most cur_pos), keeping the K/V below it. A ring buffer may have overwritten keys that
 * position needs, when it is more than max_rewind below the highest position written; then this returns false and
 * changes nothing, and the caller starts again from 0 instead (which always succeeds). The recurrent state is not
 * touched: see llmcpu_model_state_restore(). */
bool llmcpu_model_kv_rewind(llmcpu_model_kv_cache* cache, int32_t pos);

/* A model with Gated DeltaNet layers keeps a recurrent state that cannot be cut back as K/V can. state_save copies it,
 * with cur_pos; state_restore puts both back, and returns false when nothing was saved. For other models neither does
 * anything. */
bool llmcpu_model_is_recurrent(const llmcpu_model* m);
void llmcpu_model_state_save(llmcpu_model_kv_cache* cache);
bool llmcpu_model_state_restore(llmcpu_model_kv_cache* cache);

#endif
