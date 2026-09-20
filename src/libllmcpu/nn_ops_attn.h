/* nn_ops_attn.h - blocked attention: the online-softmax blocks, their merge and finish, the batch split over a
 * dispatch's threads. Internal. A query's keys are cut into blocks of LLMCPU_ATTN_BLOCK keys aligned to absolute
 * positions; each block gives a partial (per query head: its weighted V sum, its max, its weight sum) and the partials
 * are merged in block order, so the arithmetic depends only on the positions and the span, never on who ran which
 * block.
 *
 * Reads: the views the caller passes. Writes: the slices the caller passes. Scratch is the caller's (see
 * llmcpu_attn_batch); nothing is allocated. */

#ifndef LLMCPU_NN_OPS_ATTN_H
#define LLMCPU_NN_OPS_ATTN_H

#include "nn_ops.h"

#include <stddef.h>
#include <stdint.h>

enum
{
	LLMCPU_ATTN_BLOCK = 256
};

/* The floats of one query head's partial: its weighted V sum (head_dim), its max and its weight sum. */
static inline size_t llmcpu_attn_part_floats(size_t head_dim)
{
	return head_dim + 2;
}

/* One layer's keys or values as a block reads them: `k` (and `v`) from the first key's element of this KV head,
 * `stride` elements between consecutive keys, elements of BF16 (2 bytes) when bf16, else F32 (4 bytes). */
typedef struct llmcpu_attn_kv
{
	dd_view_u8 k;
	dd_view_u8 v;
	size_t stride;
	bool bf16;
} llmcpu_attn_kv;

/* Partial attention of n_heads query heads that share one KV head, over n_keys consecutive keys. q holds the heads
 * q_stride floats apart, head_dim each. scores takes n_heads * n_keys floats, part n_heads partials. A block of no keys
 * or no heads does nothing. */
void llmcpu_attn_block(dd_view_f32 q, size_t q_stride, llmcpu_attn_kv kv, size_t n_keys, size_t head_dim,
                       size_t n_heads, float scale, dd_slice_f32 scores, dd_slice_f32 part);
/* acc <- the merge of acc (earlier keys) and part (the next block), per head. */
void llmcpu_attn_merge(dd_slice_f32 acc, dd_view_f32 part, size_t head_dim, size_t n_heads);
/* out[h * out_stride ..] = acc's weighted sum / its weight sum, per head. */
void llmcpu_attn_finish(dd_slice_f32 out, size_t out_stride, dd_view_f32 acc, size_t head_dim, size_t n_heads);

/* A key span: the inclusive range of absolute positions a query attends to. */
typedef struct llmcpu_key_span
{
	int32_t first;
	int32_t last;
} llmcpu_key_span;

typedef struct llmcpu_view_key_span
{
	const llmcpu_key_span* p;
	size_t len;
} llmcpu_view_key_span;

/* One layer's attention: its head counts and scale, and its key and value buffers. Key position p lives in row
 * p % rows (a ring for a sliding layer; a full one has rows >= the context), each row n_kv * head_dim elements. */
typedef struct llmcpu_attn_layer
{
	uint32_t n_head;
	uint32_t n_kv;
	uint32_t head_dim;
	float scale;
	bool bf16;
	uint32_t rows;
	dd_view_u8 k;
	dd_view_u8 v;
} llmcpu_attn_layer;

/* Floats of one task's scratch slot for a layer whose query heads per KV head number group: its scores (group *
 * LLMCPU_ATTN_BLOCK), then two groups of partials. */
size_t llmcpu_attn_slot_floats(size_t group, size_t head_dim);
/* Floats of the partials of one query: n_kv KV heads times n_blocks blocks times group partials. */
size_t llmcpu_attn_parts_floats(size_t n_kv, size_t group, size_t head_dim, size_t n_blocks);

/* Attention for spans.len query tokens: q and out hold one row of n_head * head_dim floats per token, and token t
 * attends to the keys spans[t]. Long decode spans are shared out by (KV head, block) over d's threads, and long
 * batches by token; short work runs on the calling thread. slots holds one llmcpu_attn_slot_floats scratch slot per
 * task (at least one slot; a task count above the slot count is not used), and parts holds the partials of one query
 * with n_blocks of at least the query's blocks. The result is the same bits whichever path runs. */
void llmcpu_attn_batch(const llmcpu_attn_layer* layer, dd_view_f32 q, llmcpu_view_key_span spans, const dd_dispatch* d,
                       dd_slice_f32 out, dd_slice_f32 slots, dd_slice_f32 parts);

#endif
