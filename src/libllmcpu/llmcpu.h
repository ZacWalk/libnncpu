/* llmcpu.h - the public API of libllmcpu.
 *
 * libllmcpu runs GGUF language models (Gemma 3, Gemma 4, Llama and Qwen families) and text-embedding models
 * (EmbeddingGemma) on the CPU, with kernels it JIT-compiles for AVX2 and FMA. It makes no system call and has no
 * allocator of its own: the application maps the GGUF file and passes its bytes, passes the allocator and scratch
 * arenas memory comes from, spreads work over its own threads through a dd_dispatch, and supplies executable memory,
 * a clock and a log through an llmcpu_host table. This header and dd.h are the whole public surface; every other header
 * in src/libllmcpu is internal.
 *
 * Typical use:
 *
 *   llmcpu_model_config mc = llmcpu_model_default_config();
 *   mc.file = mapped_gguf;                       // the whole file, mapped by the application; it outlives the model
 *   mc.host = host;                              // executable memory, clock, log: see llmcpu_host
 *   mc.dispatch = pool;                          // the application's threads (run null: the calling thread)
 *   llmcpu_model* model = NULL;
 *   dd_error error;
 *   if (llmcpu_model_create(&mc, &alloc, &scratch, &model, &error) != DD_OK) { ...error.text... }
 *
 *   llmcpu_session_config sc = llmcpu_session_default_config(model);
 *   llmcpu_session* chat = NULL;
 *   llmcpu_session_create(&sc, &alloc, &chat, &error);
 *   llmcpu_generate_params gen = llmcpu_generate_default_params();
 *   gen.on_text = print_text;                    // streamed as it is generated
 *   llmcpu_session_chat(chat, dd_string_cstr("Why is the sky blue?"), &gen, &scratch, NULL, &error);
 *
 *   llmcpu_session_destroy(chat, &alloc);
 *   llmcpu_model_destroy(model, &alloc);
 *
 * Memory: a model is one block - its index of the file, tokenizer tables, tensor descriptors, layers and every decoded
 * weight - plus one executable region from the host; a session is one block - its K/V cache, recurrent state, forward
 * scratch, context and sampler. Each is sized before it is made (_size), placed in the caller's block (_init) or in
 * one from the caller's allocator (_create), and destroyed with one call. Calls that need working memory take a
 * dd_arena, restored to its mark before they return; a growable one over the application's allocator suits them all.
 *
 * Threading: a model is immutable once made and may be shared by any number of sessions on any threads; its dispatch
 * may then be called from several threads at once. A session is used by one thread at a time; the one exception is
 * llmcpu_session_cancel(), which may be called from any thread or from a signal handler.
 *
 * Errors: a failing call returns a dd_status and, where it can say why, fills the dd_error the caller passes (which may
 * be null). Text is UTF-8 throughout. Statuses: DD_INVALID_ARGUMENT for what a call cannot take, DD_UNSUPPORTED for a
 * CPU without AVX2, FMA and F16C or a model llmcpu cannot run, DD_MALFORMED for a corrupt file, DD_NO_MEMORY when an
 * allocator, an arena or the host's executable memory refuses, DD_TOO_SMALL for a caller's buffer or block too small,
 * DD_REFUSED when the host will not make code executable, DD_LIMIT when a session's context is full, and DD_CANCELLED
 * when the caller stopped the work.
 */

#ifndef LLMCPU_H
#define LLMCPU_H

#include "dd.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

/* ---- the library and the CPU ---------------------------------------------------------------------------------- */

/* The library's version, "0.4.0": static text. */
dd_string llmcpu_version(void);

/* True when this CPU and its OS can run llmcpu: x86-64 with AVX2, FMA and F16C, with the OS saving YMM state.
 * Otherwise llmcpu_model_size(), _init() and _create() fail with DD_UNSUPPORTED. Every function that takes no model or
 * session is safe to call on any x86-64 CPU. */
bool llmcpu_cpu_supported(void);

/* ---- the host ------------------------------------------------------------------------------------------------- */

typedef enum llmcpu_log_level
{
	LLMCPU_LOG_DEBUG = 0,
	LLMCPU_LOG_INFO = 1,
	LLMCPU_LOG_WARN = 2,
	LLMCPU_LOG_ERROR = 3
} llmcpu_log_level;

enum
{
	LLMCPU_LOG_LEVEL_COUNT = 4
};

/* What the library needs from the system beyond memory and threads: executable memory for its kernels, a clock and
 * somewhere for its notes. A model copies the table; the functions and ctx must stay valid until the model is
 * destroyed. Every function is passed ctx first. */
typedef struct llmcpu_host
{
	/* bytes of writable memory for machine code, read-write and not yet executable; {NULL, 0} when refused. */
	dd_slice_u8 (*exec_alloc)(void* ctx, size_t bytes);
	/* Makes code, from exec_alloc, read-execute and never writable again; false when refused. */
	bool (*exec_seal)(void* ctx, dd_slice_u8 code);
	/* Gives back code, from exec_alloc, sealed or not. */
	void (*exec_free)(void* ctx, dd_slice_u8 code);
	/* Makes code's bytes visible to instruction fetch; called after exec_seal. */
	void (*exec_flush)(void* ctx, dd_view_u8 code);
	/* A monotonic clock in nanoseconds from any fixed point: the timings of generation and of the profiler, and a
	 * session's seed when none is given. May be null: every time reads 0. */
	uint64_t (*monotonic_ns)(void* ctx);
	/* Receives one complete note, without a trailing newline, valid during the call. May be null: notes are dropped.
	 * The library prints nothing else, but for a broken invariant - a bug - which it writes to stderr as it stops the
	 * program. */
	void (*log)(void* ctx, llmcpu_log_level level, dd_string message);
	void* ctx;
} llmcpu_host;

/* ---- models --------------------------------------------------------------------------------------------------- */

typedef struct llmcpu_model llmcpu_model;

/* How weights are held in memory. They are decoded into this layout once, while the model is made, whatever format the
 * file stores them in. */
typedef enum llmcpu_weight_format
{
	LLMCPU_WEIGHTS_Q8_0 = 0, /* 8-bit, ~1.06 bytes a weight; near-lossless; the default */
	LLMCPU_WEIGHTS_Q4 = 1,   /* 4-bit, ~0.63 bytes a weight; ~1.6x faster, lower quality */
	LLMCPU_WEIGHTS_BF16 = 2  /* 16-bit, used in place from the file where possible */
} llmcpu_weight_format;

enum
{
	LLMCPU_WEIGHT_FORMAT_COUNT = 3
};

/* What a model is made from. Read by the call that makes it; what it says must outlive the model is noted. */
typedef struct llmcpu_model_config
{
	/* The whole GGUF file, as the application mapped it. The model reads it in place - F32 tensors, and BF16 ones under
	 * LLMCPU_WEIGHTS_BF16, are used where they lie, and names are views into it - so it must outlive the model and
	 * every session of it, and is never written. */
	dd_view_u8 file;
	llmcpu_weight_format weights;
	/* Copied. Its functions and ctx must outlive the model. */
	llmcpu_host host;
	/* The application's threads, copied: every task the model's work spreads goes through it - decoding the weights,
	 * and every session's and embedding's forward pass. run null: everything runs on the calling thread. Its ctx must
	 * outlive the model. */
	dd_dispatch dispatch;
	/* Optional, read while the weights decode: bytes of the file done of its total; false stops the call with
	 * DD_CANCELLED. */
	const dd_progress* progress;
} llmcpu_model_config;

/* LLMCPU_WEIGHTS_Q8_0, an empty file, a host of nulls, a dispatch with no run and no progress: set file and the host's
 * executable memory before making a model. */
llmcpu_model_config llmcpu_model_default_config(void);

/* The bytes of the block llmcpu_model_init() needs for config: the model, the file's index and tokenizer tables, its
 * descriptors and layers, the kernels' table and every decoded weight. It reads the whole file's structure without
 * decoding a weight, and refuses a file the loader would refuse, with the same reason. Its working memory comes from
 * scratch, restored before it returns. *size is written only on success. */
dd_status llmcpu_model_size(const llmcpu_model_config* config, dd_arena* scratch, size_t* size, dd_error* error);

/* Makes the model in block, which must hold llmcpu_model_size() bytes, stays the caller's and must outlive the model:
 * it carves every part from the block, decodes the weights into it over the config's dispatch, and prepares every
 * kernel in one executable region from the host, sealed once. Working memory comes from scratch, restored before it
 * returns. On success *out is the model, inside the block; on failure *out is unchanged and nothing is held. */
dd_status llmcpu_model_init(dd_slice_u8 block, const llmcpu_model_config* config, dd_arena* scratch, llmcpu_model** out,
                            dd_error* error);

/* llmcpu_model_size(), one block of that size from alloc, then llmcpu_model_init() in it. */
dd_status llmcpu_model_create(const llmcpu_model_config* config, const dd_allocator* alloc, dd_arena* scratch,
                              llmcpu_model** out, dd_error* error);

/* Gives the kernels' region back to the host and, for a model llmcpu_model_create() made, its block back to alloc, the
 * allocator it came from. A model llmcpu_model_init() placed is destroyed with alloc null, and its block stays the
 * caller's. Destroy its sessions first. Null is ignored. */
void llmcpu_model_destroy(llmcpu_model* model, const dd_allocator* alloc);

/* What a model is: fixed, filled by llmcpu_model_describe(). */
typedef struct llmcpu_model_info
{
	uint64_t n_params;       /* weights in the file */
	uint64_t file_bytes;     /* the size of the GGUF file */
	uint64_t resident_bytes; /* weight bytes decoded into the model's block (the file not counted) */
	uint64_t block_bytes;    /* the whole block: what llmcpu_model_size() said */
	int32_t n_vocab;
	int32_t n_ctx_train; /* the context length the model was trained for */
	int32_t n_embd;
	int32_t n_layer;
	int32_t n_head;
	int32_t n_head_kv;
	int32_t n_embd_out;    /* text-embedding models: values per llmcpu_embed() vector; 0 for generative models */
	int32_t n_embd_target; /* MTP drafters: the width of the model they draft for; else 0 */
	llmcpu_weight_format weights;
	bool has_chat_template; /* llmcpu_session_chat() knows the model's turn format */
	bool translator;        /* TranslateGemma, made for llmcpu_session_translate() */
	bool has_thinking;      /* it can reason before it answers: see llmcpu_session_config.thinking */
	dd_string name;         /* general.name: a view into the file, valid while the file is; empty when it has none */
	dd_string architecture; /* "gemma3", "gemma4", "llama", "qwen2", "qwen3", "qwen35", ...: a view into the file */
} llmcpu_model_info;

/* Writes what model is into *info. */
void llmcpu_model_describe(const llmcpu_model* model, llmcpu_model_info* info);

/* ---- tokens --------------------------------------------------------------------------------------------------- */

typedef int32_t llmcpu_token;

enum
{
	LLMCPU_TOKEN_NULL = -1 /* no token */
};

typedef struct llmcpu_view_token
{
	const llmcpu_token* p;
	size_t len;
} llmcpu_view_token;

typedef struct llmcpu_slice_token
{
	llmcpu_token* p;
	size_t len;
} llmcpu_slice_token;

/* Special tokens; LLMCPU_TOKEN_NULL when the model has none. */
llmcpu_token llmcpu_token_bos(const llmcpu_model* model);
llmcpu_token llmcpu_token_eos(const llmcpu_model* model);

/* True for the tokens that end generation: end-of-sequence and end-of-turn. */
bool llmcpu_token_is_eog(const llmcpu_model* model, llmcpu_token token);

/* Tokenizes the UTF-8 text. Spellings of control tokens in it ("<start_of_turn>") stay plain text; user-defined tokens
 * (FunctionGemma's tags) are matched whole. *count is how many tokens the text needs: they are written to tokens when
 * it holds them all, and otherwise nothing is, with DD_TOO_SMALL. Working memory comes from scratch, restored before it
 * returns. */
dd_status llmcpu_tokenize(const llmcpu_model* model, dd_string text, bool add_bos, dd_arena* scratch,
                          llmcpu_slice_token tokens, size_t* count, dd_error* error);

/* The bytes token renders to: byte tokens become the byte, control tokens nothing. A piece may be part of a UTF-8
 * character, which some characters span several tokens of. A view into the model, valid while it is; empty for a token
 * outside the vocabulary. */
dd_string llmcpu_token_piece(const llmcpu_model* model, llmcpu_token token);

/* The vocabulary's entry for token as the file spells it ("▁Paris", "<0x0A>", "<end_of_turn>"), for debugging. A view
 * into the file, valid while it is; empty for a token outside the vocabulary. */
dd_string llmcpu_token_text(const llmcpu_model* model, llmcpu_token token);

/* ---- profiling ------------------------------------------------------------------------------------------------ */

/* The phases of a forward pass the profiler times, in the order its report lists them. */
typedef enum llmcpu_perf_phase
{
	LLMCPU_PERF_EMBED = 0,        /* the token embedding row lookup */
	LLMCPU_PERF_PLE_PREP = 1,     /* the per-layer-input embedding table and projection */
	LLMCPU_PERF_NORM = 2,         /* RMSNorm and gamma, at every site */
	LLMCPU_PERF_ATTN_QKV = 3,     /* the Q, K and V projections */
	LLMCPU_PERF_ATTN_ROPE = 4,    /* per-head Q and K norms, and RoPE */
	LLMCPU_PERF_ATTN_CORE = 5,    /* Q.K scores and the fused softmax times V */
	LLMCPU_PERF_ATTN_OUT = 6,     /* the attention output projection */
	LLMCPU_PERF_DN_PROJ = 7,      /* Gated DeltaNet input projections */
	LLMCPU_PERF_DN_CORE = 8,      /* Gated DeltaNet convolution, delta-rule recurrence and gated norm */
	LLMCPU_PERF_DN_OUT = 9,       /* the Gated DeltaNet output projection */
	LLMCPU_PERF_FFN_GATE_UP = 10, /* the gate and up projections */
	LLMCPU_PERF_FFN_ACT = 11,     /* gelu(gate) * up, or swiglu */
	LLMCPU_PERF_FFN_DOWN = 12,    /* the down projection */
	LLMCPU_PERF_MOE_ROUTE = 13,   /* the mixture-of-experts router and top-k */
	LLMCPU_PERF_MOE_EXPERTS = 14, /* the chosen experts' gated MLPs */
	LLMCPU_PERF_PLE_LAYER = 15,   /* the per-layer input gate and projection */
	LLMCPU_PERF_LM_HEAD = 16,     /* the final logits projection, or its argmax */
	LLMCPU_PERF_DRAFT = 17        /* MTP draft steps, whole */
} llmcpu_perf_phase;

enum
{
	LLMCPU_PERF_PHASE_COUNT = 18
};

typedef struct llmcpu_perf_slot
{
	uint64_t ns;    /* wall time, from the host's clock */
	uint64_t bytes; /* the weight traffic the phase is credited with, for the report's GB/s */
	uint64_t calls;
} llmcpu_perf_slot;

/* A profile: the application's, zeroed to start or to reset, and named in a session's config; every forward pass of
 * that session then adds to it. The library writes it only during that session's calls. */
typedef struct llmcpu_perf
{
	llmcpu_perf_slot phases[LLMCPU_PERF_PHASE_COUNT];
	uint32_t paused; /* the library's: above 0 while a draft step is timed whole */
	uint32_t reserved;
} llmcpu_perf;

/* The report of perf as a table of time and bandwidth per phase, headed by title, with a per-token line when n_tokens
 * is positive: UTF-8 text in out, *len its length. When out is too small, DD_TOO_SMALL with *len the length it needs,
 * and nothing written. */
dd_status llmcpu_perf_report(const llmcpu_perf* perf, dd_string title, int32_t n_tokens, dd_slice_u8 out, size_t* len);

/* ---- sessions ------------------------------------------------------------------------------------------------- */

/* One conversation: a context window of tokens, its key/value cache, and the sampler's random state. */
typedef struct llmcpu_session llmcpu_session;

typedef enum llmcpu_kv_type
{
	LLMCPU_KV_BF16 = 0, /* half the memory and the bandwidth attention spends; the default */
	LLMCPU_KV_F32 = 1   /* keys and values exactly as computed */
} llmcpu_kv_type;

enum
{
	LLMCPU_KV_TYPE_COUNT = 2
};

/* What a session is made from. Read by the call that makes it; what it says must outlive the session is noted. */
typedef struct llmcpu_session_config
{
	/* The model the session runs: it must outlive the session. */
	const llmcpu_model* model;
	/* Optional speculative decoding with a multi-token-prediction drafter made for model (Gemma 4's "assistant" GGUFs,
	 * mtp-gemma-4-E2B-it-Q8_0.gguf for Gemma 4 E2B). It guesses the next few tokens and the model checks them in one
	 * pass, which is faster and changes nothing generated: with Q8_0 or Q4 weights and one seed, the text is the same
	 * with and without it. It must outlive the session; making the session fails if it was not made for model. */
	const llmcpu_model* draft_model;
	/* Optional: every forward pass of the session adds its phases' times here. It must outlive the session. */
	llmcpu_perf* perf;
	/* Used by llmcpu_session_chat() on the first turn; copied into the session's block. */
	dd_string system_prompt;
	uint64_t seed;   /* the sampler's seed; 0: one from the host's clock */
	int32_t n_ctx;   /* the context window in tokens; 0: min(4096, the model's training context) */
	int32_t n_draft; /* the most tokens drafted a step; 0: 4, or 2 for a mixture-of-experts model */
	llmcpu_kv_type kv_type;
	/* Let the model reason before it answers, in every chat and translation turn, on models that can
	 * (llmcpu_model_info.has_thinking): Gemma 4, and Qwen models whose chat template has a thinking switch. Off by
	 * default: it helps with hard problems and makes every reply much longer. The reasoning goes to
	 * llmcpu_generate_params.on_thinking, never to on_text, and stays in the context, where it counts towards n_ctx.
	 * Models without a thinking mode ignore it; models made to always reason reason anyway. */
	bool thinking;
} llmcpu_session_config;

/* A session of model with the defaults: its training context up to 4096 tokens, a BF16 cache, no drafter, no profile,
 * no system prompt, seed 0, thinking off. */
llmcpu_session_config llmcpu_session_default_config(const llmcpu_model* model);

/* The bytes of the block llmcpu_session_init() needs for config: the session, its caches, its context and its scratch.
 * It depends on the model's dispatch width, which sizes the attention scratch. A text-embedding model or a drafter is
 * refused with DD_UNSUPPORTED. *size is written only on success. */
dd_status llmcpu_session_size(const llmcpu_session_config* config, size_t* size, dd_error* error);

/* Makes the session in block, which must hold llmcpu_session_size() bytes, stays the caller's, must outlive the session
 * and never moves while it lives. On failure *out is unchanged. */
dd_status llmcpu_session_init(dd_slice_u8 block, const llmcpu_session_config* config, llmcpu_session** out,
                              dd_error* error);

/* llmcpu_session_size(), one block of that size from alloc, then llmcpu_session_init() in it. */
dd_status llmcpu_session_create(const llmcpu_session_config* config, const dd_allocator* alloc, llmcpu_session** out,
                                dd_error* error);

/* Gives a session llmcpu_session_create() made back to alloc, the allocator it came from; a session
 * llmcpu_session_init() placed is destroyed with alloc null, and its block stays the caller's. Null is ignored. */
void llmcpu_session_destroy(llmcpu_session* session, const dd_allocator* alloc);

/* Forgets the conversation and starts again from an empty context. */
void llmcpu_session_reset(llmcpu_session* session);

int32_t llmcpu_session_n_ctx(const llmcpu_session* session);

/* The tokens in the context so far. */
int32_t llmcpu_session_n_past(const llmcpu_session* session);

/* Appends tokens to the context and runs the model over them, in batches. Afterwards llmcpu_session_logits() and
 * llmcpu_session_sample() describe the token that would come next. DD_LIMIT, changing nothing, when they do not fit the
 * context. Cancelled, it puts the context back as it was and returns DD_CANCELLED. */
dd_status llmcpu_session_eval(llmcpu_session* session, llmcpu_view_token tokens, dd_error* error);

/* The logits (n_vocab floats) for the token after the context, or empty when nothing has been evaluated: inside the
 * session, valid until its next call. */
dd_view_f32 llmcpu_session_logits(llmcpu_session* session);

typedef struct llmcpu_sampler_params
{
	float temperature; /* 0: greedy, always the single most likely token */
	int32_t top_k;     /* at least 0: keep the k most likely tokens; 0: all */
	float top_p;       /* in [0, 1]: keep the fewest tokens reaching top_p; 0: best token only; 1: off */
	float min_p;       /* in [0, 1]: drop tokens below min_p times the most likely's probability; 0: off */
} llmcpu_sampler_params;

/* Temperature 0.7, top_k 40, top_p 0.95, min_p 0.05. */
llmcpu_sampler_params llmcpu_sampler_default_params(void);

/* Chooses the token after the context, into *token; it is not added to the context. DD_INVALID_ARGUMENT for invalid
 * parameters, or when nothing has been evaluated; DD_MALFORMED when the model gives a NaN or infinite logit, as
 * corrupt weights do. params may be null for the defaults. */
dd_status llmcpu_session_sample(llmcpu_session* session, const llmcpu_sampler_params* params, llmcpu_token* token,
                                dd_error* error);

typedef enum llmcpu_stop_reason
{
	LLMCPU_STOP_END_OF_TURN = 0,  /* the model produced an end-of-generation token */
	LLMCPU_STOP_MAX_TOKENS = 1,   /* max_tokens were generated */
	LLMCPU_STOP_CONTEXT_FULL = 2, /* the context window filled up */
	LLMCPU_STOP_CALLBACK = 3,     /* on_text or on_thinking returned false */
	LLMCPU_STOP_CANCELLED = 4     /* llmcpu_session_cancel() was called */
} llmcpu_stop_reason;

enum
{
	LLMCPU_STOP_REASON_COUNT = 5
};

/* Receives generated text as it is produced: valid UTF-8 in whole characters. A character split across tokens arrives
 * once it is complete; bytes that cannot form one arrive as U+FFFD. The text is valid only during the call. Returns
 * false to stop generating; it is not called again in that call. */
typedef bool llmcpu_text_fn(void* ctx, dd_string text);

typedef struct llmcpu_generate_params
{
	int32_t max_tokens; /* 0: until the end of the turn or a full context; reasoning tokens count */
	llmcpu_sampler_params sampler;
	llmcpu_text_fn* on_text; /* optional: the answer */
	/* Optional: the model's reasoning as it is generated, without the markers around it, for a model that reasons (see
	 * llmcpu_session_config.thinking). Without it the reasoning is generated but not delivered. */
	llmcpu_text_fn* on_thinking;
	void* ctx; /* passed to on_text and on_thinking */
} llmcpu_generate_params;

/* max_tokens 0, llmcpu_sampler_default_params(), no callbacks. */
llmcpu_generate_params llmcpu_generate_default_params(void);

typedef struct llmcpu_generate_result
{
	double prefill_ms; /* time spent on the prompt, by the host's clock */
	double decode_ms;  /* time spent generating */
	llmcpu_stop_reason stop;
	int32_t n_prompt;         /* tokens run through the model before generating */
	int32_t n_generated;      /* tokens generated, the end-of-turn token not counted */
	int32_t n_drafted;        /* tokens a drafter proposed; 0 without one */
	int32_t n_draft_accepted; /* ...and how many of them the model kept */
	int32_t n_thinking;       /* of n_generated, the tokens of reasoning, its markers included */
} llmcpu_generate_result;

/* Appends prompt to the context (it may be empty when the context already ends where generation should start), then
 * generates. Generated tokens join the context, so a later call carries on from them; when this call stopped part way
 * through a character (max_tokens, a cancel or a callback returning false), a later call with an empty prompt delivers
 * the rest of it. params may be null for the defaults, and result null when it is not wanted. Invalid sampler settings
 * are DD_INVALID_ARGUMENT, and a NaN or infinite logit DD_MALFORMED, as in llmcpu_session_sample(). Cancelled while
 * the prompt is being processed, it puts the context back and returns DD_CANCELLED; cancelled while generating, it
 * returns DD_OK with stop LLMCPU_STOP_CANCELLED and no token after the cancel. */
dd_status llmcpu_session_generate(llmcpu_session* session, llmcpu_view_token prompt,
                                  const llmcpu_generate_params* params, llmcpu_generate_result* result,
                                  dd_error* error);

/* One chat turn: adds message to the context as a user turn in the model's chat template (closing the previous reply
 * first, and with the system prompt on the first turn), then generates the reply. A model without a known template
 * gets the text as it is. DD_LIMIT when the turn does not fit the context; llmcpu_session_reset() makes room. In a
 * thinking session the reply opens with the model's reasoning, which goes to on_thinking. The turn's text is built in
 * scratch, restored before the call returns.
 *
 * FunctionGemma takes the system prompt as its "developer" turn: there, declare the functions it may call (see
 * Google's FunctionGemma documentation for the <start_function_declaration> syntax). A reply that calls one ends with
 * <start_function_call>call:NAME{...}<end_function_call>, and generation stops at the <start_function_response> after
 * it. Run the function, then continue the turn with llmcpu_session_generate() on the tokens of
 * "response:NAME{...}<end_function_response>"; the model then answers in words. */
dd_status llmcpu_session_chat(llmcpu_session* session, dd_string message, const llmcpu_generate_params* params,
                              dd_arena* scratch, llmcpu_generate_result* result, dd_error* error);

/* One translation turn: asks the model to translate text from language source into language target, then generates
 * the translation. Languages are codes such as "en", "de" or "pt-BR". TranslateGemma knows 581 codes, regional variants
 * included, and gets exactly the prompt it was trained on; any other chat model gets the same request as a user message
 * and also takes a language's English name. The system prompt is not used. Like a chat turn, the translation joins the
 * context, and its text is built in scratch. */
dd_status llmcpu_session_translate(llmcpu_session* session, dd_string text, dd_string source, dd_string target,
                                   const llmcpu_generate_params* params, dd_arena* scratch,
                                   llmcpu_generate_result* result, dd_error* error);

/* Asks the call running on session to stop at the next token boundary. Safe from any thread and from a signal handler.
 * Every call starts uncancelled, so a cancel that arrives while no call is running is ignored. */
void llmcpu_session_cancel(llmcpu_session* session);

/* ---- embeddings ----------------------------------------------------------------------------------------------- */

/* A text-embedding model (llmcpu_model_info.n_embd_out > 0) turns text into a vector whose direction stands for its
 * meaning: texts about the same thing get vectors that point the same way, the basis of semantic search, clustering
 * and deduplication. Such a model cannot generate text, so making a session of it fails, and llmcpu_embed() refuses a
 * generative model with DD_UNSUPPORTED.
 *
 * Writes the embedding of the UTF-8 text to out: out.len floats, at most n_embd_out. The vector has unit length, so the
 * dot product of two is their cosine similarity: 1 for the same meaning, near 0 for unrelated text. A shorter out keeps
 * the first values; EmbeddingGemma is trained for 512, 256 and 128 as well as its full 768, and the shorter vector is
 * scaled to unit length again. Text beyond the model's context is ignored. Its working memory - the tokens and a cache
 * the size of the text - comes from scratch, restored before it returns.
 *
 * EmbeddingGemma expects a prefix naming the task, embedded with the text:
 *   "task: search result | query: "       a search query, and
 *   "title: none | text: "                the documents it is matched against
 *   "task: sentence similarity | query: " texts compared with each other
 *   "task: clustering | query: "          likewise "classification", "question answering", "fact checking" and
 *                                         "code retrieval"
 *
 * The model is only read, so any number of threads may embed with it at once, each with a scratch arena of its own. */
dd_status llmcpu_embed(const llmcpu_model* model, dd_string text, dd_arena* scratch, dd_slice_f32 out, dd_error* error);

#ifdef __cplusplus
}
#endif

#endif
