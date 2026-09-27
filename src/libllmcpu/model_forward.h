/* model_forward.h - the forward pass: embeddings, the layers, the final norm, the lm_head, MTP drafting and the
 * embedding models. Internal; the public API is llmcpu.h. Defined in model_forward.c.
 *
 * Reads: the model, read only, and the cache it is given: its K/V, its recurrent state and its scratch.
 * Writes: the cache only (K/V rows, the recurrent state, the scratch and cur_pos), and the cache's profile. The model is
 *   never written. Work is shared over the model's dispatch.
 * Lifetimes: a view returned points into the cache's scratch and is valid until the next call on that cache. An
 *   embedding call carves its own cache from the caller's scratch arena, restored before it returns.
 */

#ifndef LLMCPU_MODEL_FORWARD_H
#define LLMCPU_MODEL_FORWARD_H

#include "model.h"

/* Runs tokens.len consecutive tokens at positions [pos0, pos0 + tokens.len), pos0 == cache->cur_pos, appending
 * their K/V and advancing cur_pos. Afterwards llmcpu_model_last_hidden() is the final hidden state of the last
 * token. A bidirectional model takes its whole sequence in one call, from position 0. Fails with
 * DD_INVALID_ARGUMENT for a batch larger than cache->n_batch, a position that does not follow the cache, or a
 * token outside the vocabulary; with DD_LIMIT when the tokens do not fit. The cache is unchanged on
 * failure. */
dd_status llmcpu_model_forward(const llmcpu_model* m, llmcpu_model_kv_cache* cache, llmcpu_view_token tokens,
                               int32_t pos0, dd_error* error);

/* The final hidden state (n_embd values) of the last of the n_tok tokens the last forward pass ran. */
dd_view_f32 llmcpu_model_last_hidden(const llmcpu_model* m, const llmcpu_model_kv_cache* cache, int32_t n_tok);

/* lm_head: logits (n_vocab values, soft-capped) for one final hidden state; timed into perf when it is not null. */
void llmcpu_model_logits(const llmcpu_model* m, dd_view_f32 hidden, llmcpu_model_kv_cache* cache, dd_slice_f32 logits);

/* lm_head for the first n final hidden states the last forward pass left in `cache`, in one pass over the weights: n
 * rows of n_vocab logits, soft-capped when soft_cap. Each row is what llmcpu_model_logits() gives for that hidden state
 * alone. */
void llmcpu_model_logits_batch(const llmcpu_model* m, llmcpu_model_kv_cache* cache, int32_t n, dd_slice_f32 logits,
                               bool soft_cap);

/* The most likely token for a final hidden state, without soft-capping the logits (it is monotonic). `scratch` holds
 * n_vocab values; the BF16 path streams instead. Timed into perf when it is not null. LLMCPU_TOKEN_NULL when a logit
 * is NaN or infinite. */
llmcpu_token llmcpu_model_argmax(const llmcpu_model* m, dd_view_f32 hidden, llmcpu_model_kv_cache* cache,
                                 dd_slice_f32 scratch);

/* MTP drafting with a Gemma 4 "assistant" drafter. One draft step at position `pos`: `token` is the next token, which
 * the target has not evaluated yet (its cache holds positions [0, pos)), and `h` the target's final hidden state before
 * it, or the previous step's h_out. Returns the drafter's guess for the token after `token`, sets *p to the probability
 * it gives that guess, and writes the next step's h to h_out (n_embd_target values; may alias h). Every step of
 * one round uses the same pos. */
llmcpu_token llmcpu_model_draft_step(const llmcpu_model* drafter, const llmcpu_model* target,
                                     llmcpu_model_kv_cache* dcache, llmcpu_token token, dd_view_f32 h, int32_t pos,
                                     dd_slice_f32 h_out, float* p);

/* The keys that the query at `pos` attends to, [*first, *last], in a sequence whose keys fill [0, n_seq). A causal
 * model sees its prefix up to `pos` (an MTP drafter's query, at the position after the keys, sees them all), and a
 * sliding layer (window > 0) only the last `window` positions up to `pos`. A bidirectional model sees the whole
 * sequence, and a sliding layer only |key - pos| <= window / 2. */
void llmcpu_model_attn_span(bool causal, int32_t window, int32_t pos, int32_t n_seq, int32_t* first, int32_t* last);

/* Pools `n_tok` rows of `n` values (token-major, n_tok * n of them) into `out`, as `pooling` says. */
void llmcpu_model_pool(llmcpu_model_pooling pooling, dd_view_f32 rows, int32_t n_tok, int32_t n, dd_slice_f32 out);

/* Scales the values of x to unit Euclidean length (left as they are when they are all zero). */
void llmcpu_model_l2_normalize(dd_slice_f32 x);

/* An embedding model's vector for `text`: the text between the model's BOS and EOS (cut to fit its context), run
 * through the model with bidirectional attention, pooled, projected, cut to the first out.len values and scaled to
 * unit length. It carves its tokens and its own cache from scratch, which it restores before it returns. Fails with
 * DD_UNSUPPORTED for a model that generates text, with DD_INVALID_ARGUMENT when out.len is not in [1, n_embd_out], and
 * with DD_NO_MEMORY when scratch refuses. */
dd_status llmcpu_model_embed(const llmcpu_model* m, dd_string text, dd_arena* scratch, dd_slice_f32 out,
                             dd_error* error);

#endif
