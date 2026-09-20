/* nn_ops_attn.c - blocked attention's batch: the split of a layer's attention over a dispatch's threads, the merges in
 * block order. The blocks and merges are nn_ops_avx2.c's; this file schedules them.
 *
 * Reads: the layer, the query rows and the spans. Writes: out, and the scratch slots and partials the caller passes. A
 * task writes only its own slot, its own partials, or the output rows of its own tokens, so no two tasks share a write.
 * Nothing is allocated. */

#include "nn_ops_attn.h"

#include <stdint.h>

/* A decode whose span reads at least this many bytes of K and V, or a batch of such spans, is shared out. */
static const uint64_t llmcpu_attn_par_bytes = (uint64_t)256 << 10;

typedef struct attn_job
{
	const llmcpu_attn_layer* layer;
	dd_view_f32 q;
	llmcpu_view_key_span spans;
	dd_slice_f32 out;
	dd_slice_f32 slots;
	dd_slice_f32 parts;
	size_t slot;     /* floats of one scratch slot */
	size_t group;    /* query heads per KV head */
	size_t n_chunks; /* the tasks the work is shared over */
	size_t blk0;     /* decode: the first block of the query's span */
	size_t n_blk;    /* decode: the blocks of the span */
} attn_job;

static size_t span_first(llmcpu_view_key_span spans, size_t t)
{
	LLMCPU_CHECK(spans.p[t].first >= 0 && spans.p[t].first <= spans.p[t].last);
	return (size_t)spans.p[t].first;
}

static size_t span_last(llmcpu_view_key_span spans, size_t t)
{
	LLMCPU_CHECK(spans.p[t].first >= 0 && spans.p[t].first <= spans.p[t].last);
	return (size_t)spans.p[t].last;
}

/* The partial of query token t's head group for KV head kv_h, over the keys of block b that its span [first, last]
 * covers. The keys of a block are consecutive rows: a block never straddles a ring's end, since rows are a multiple of
 * the block for a sliding layer and the whole context otherwise. */
static void attend_block(const attn_job* j, size_t t, size_t kv_h, size_t first, size_t last, size_t b,
                         dd_slice_f32 scores, dd_slice_f32 part)
{
	const llmcpu_attn_layer* L = j->layer;
	const size_t hd = L->head_dim;
	const size_t kv_dim = (size_t)L->n_kv * hd;
	const size_t esize = L->bf16 ? 2 : 4;
	const size_t block_first = b * LLMCPU_ATTN_BLOCK;
	const size_t k0 = first > block_first ? first : block_first;
	const size_t block_last = block_first + LLMCPU_ATTN_BLOCK - 1;
	const size_t k1 = last < block_last ? last : block_last;
	const size_t off = ((k0 % L->rows) * kv_dim + kv_h * hd) * esize;
	const size_t q_row = (size_t)L->n_head * hd;
	const size_t q_off = t * q_row + kv_h * j->group * hd;

	llmcpu_attn_kv kv;
	kv.k = llmcpu_view_u8_from(L->k, off);
	kv.v = llmcpu_view_u8_from(L->v, off);
	kv.stride = kv_dim;
	kv.bf16 = L->bf16;
	llmcpu_attn_block(llmcpu_view_f32_sub(j->q, q_off, j->q.len - q_off), hd, kv, k1 + 1 - k0, hd, j->group, L->scale,
	                  scores, part);
}

/* Query token t's whole attention: for each KV head, its blocks in order, merged, then finished into its output rows.
 * The slot holds the scores (group * BLOCK floats), then the accumulator and a temporary partial (group each). */
static void attend_token(const attn_job* j, size_t t, dd_slice_f32 slot)
{
	const llmcpu_attn_layer* L = j->layer;
	const size_t hd = L->head_dim;
	const size_t group = j->group;
	const size_t part = group * llmcpu_attn_part_floats(hd);
	const size_t first = span_first(j->spans, t);
	const size_t last = span_last(j->spans, t);
	const size_t q_row = (size_t)L->n_head * hd;
	const dd_slice_f32 scores = llmcpu_slice_f32_sub(slot, 0, group * LLMCPU_ATTN_BLOCK);
	const dd_slice_f32 acc = llmcpu_slice_f32_sub(slot, group * LLMCPU_ATTN_BLOCK, part);
	const dd_slice_f32 tmp = llmcpu_slice_f32_sub(slot, group * LLMCPU_ATTN_BLOCK + part, part);
	for (size_t kv_h = 0; kv_h < L->n_kv; ++kv_h)
	{
		const size_t b0 = first / LLMCPU_ATTN_BLOCK;
		const size_t b1 = last / LLMCPU_ATTN_BLOCK;
		attend_block(j, t, kv_h, first, last, b0, scores, acc);
		for (size_t b = b0 + 1; b <= b1; ++b)
		{
			attend_block(j, t, kv_h, first, last, b, scores, tmp);
			llmcpu_attn_merge(acc, llmcpu_slice_f32_view(tmp), hd, group);
		}
		llmcpu_attn_finish(llmcpu_slice_f32_sub(j->out, t * q_row + kv_h * group * hd, group * hd), hd,
		                   llmcpu_slice_f32_view(acc), hd, group);
	}
}

/* Decode: task c takes (KV head, block) items c, c + n_chunks, ..., each into its own partial, on its own slot. */
static void decode_task(void* arg, size_t c, uint32_t worker)
{
	(void)worker;
	const attn_job* j = arg;
	const size_t n_kv = j->layer->n_kv;
	const size_t hd = j->layer->head_dim;
	const size_t part = j->group * llmcpu_attn_part_floats(hd);
	const size_t n_items = n_kv * j->n_blk;
	const dd_slice_f32 slot = llmcpu_slice_f32_sub(j->slots, c * j->slot, j->slot);
	const dd_slice_f32 scores = llmcpu_slice_f32_sub(slot, 0, j->group * LLMCPU_ATTN_BLOCK);
	const size_t first = span_first(j->spans, 0);
	const size_t last = span_last(j->spans, 0);
	for (size_t i = c; i < n_items; i += j->n_chunks)
	{
		const size_t kv_h = i / j->n_blk;
		const size_t b = j->blk0 + i % j->n_blk;
		attend_block(j, 0, kv_h, first, last, b, scores, llmcpu_slice_f32_sub(j->parts, i * part, part));
	}
}

/* Batch: task c takes tokens c, c + n_chunks, ..., each on its own slot. */
static void chunk_task(void* arg, size_t c, uint32_t worker)
{
	(void)worker;
	const attn_job* j = arg;
	const dd_slice_f32 slot = llmcpu_slice_f32_sub(j->slots, c * j->slot, j->slot);
	for (size_t t = c; t < j->spans.len; t += j->n_chunks)
	{
		attend_token(j, t, slot);
	}
}

/* After a parallel decode: each KV head's partials merged in block order, then finished. */
static void decode_merge(const attn_job* j)
{
	const llmcpu_attn_layer* L = j->layer;
	const size_t hd = L->head_dim;
	const size_t group = j->group;
	const size_t part = group * llmcpu_attn_part_floats(hd);
	for (size_t kv_h = 0; kv_h < L->n_kv; ++kv_h)
	{
		const dd_slice_f32 acc = llmcpu_slice_f32_sub(j->parts, kv_h * j->n_blk * part, part);
		for (size_t b = 1; b < j->n_blk; ++b)
		{
			const dd_slice_f32 next = llmcpu_slice_f32_sub(j->parts, (kv_h * j->n_blk + b) * part, part);
			llmcpu_attn_merge(acc, llmcpu_slice_f32_view(next), hd, group);
		}
		llmcpu_attn_finish(llmcpu_slice_f32_sub(j->out, kv_h * group * hd, group * hd), hd, llmcpu_slice_f32_view(acc),
		                   hd, group);
	}
}

size_t llmcpu_attn_slot_floats(size_t group, size_t head_dim)
{
	return group * LLMCPU_ATTN_BLOCK + 2 * group * llmcpu_attn_part_floats(head_dim);
}

size_t llmcpu_attn_parts_floats(size_t n_kv, size_t group, size_t head_dim, size_t n_blocks)
{
	return n_kv * n_blocks * group * llmcpu_attn_part_floats(head_dim);
}

void llmcpu_attn_finish(dd_slice_f32 out, size_t out_stride, dd_view_f32 acc, size_t head_dim, size_t n_heads)
{
	const size_t pw = llmcpu_attn_part_floats(head_dim);
	LLMCPU_CHECK(acc.len >= n_heads * pw);
	if (n_heads == 0)
	{
		return;
	}
	LLMCPU_CHECK(out.len >= (n_heads - 1) * out_stride + head_dim);
	for (size_t h = 0; h < n_heads; ++h)
	{
		const float* a = acc.p + h * pw;
		const float l = a[head_dim + 1];
		const float inv = l > 0.0f ? 1.0f / l : 0.0f;
		float* o = out.p + h * out_stride;
		for (size_t i = 0; i < head_dim; ++i)
		{
			o[i] = a[i] * inv;
		}
	}
}

void llmcpu_attn_batch(const llmcpu_attn_layer* layer, dd_view_f32 q, llmcpu_view_key_span spans, const dd_dispatch* d,
                       dd_slice_f32 out, dd_slice_f32 slots, dd_slice_f32 parts)
{
	const size_t n_tok = spans.len;
	LLMCPU_CHECK(layer->n_kv > 0 && layer->n_head > 0 && layer->n_head % layer->n_kv == 0);
	LLMCPU_CHECK(layer->head_dim > 0 && layer->rows > 0);
	if (n_tok == 0)
	{
		return;
	}

	const size_t n_head = layer->n_head;
	const size_t n_kv = layer->n_kv;
	const size_t hd = layer->head_dim;
	const size_t group = n_head / n_kv;
	const size_t q_row = n_head * hd;
	const size_t kv_dim = n_kv * hd;
	const size_t esize = layer->bf16 ? 2 : 4;
	LLMCPU_CHECK(q.len >= n_tok * q_row && out.len >= n_tok * q_row);
	LLMCPU_CHECK(layer->k.len >= (size_t)layer->rows * kv_dim * esize &&
	             layer->v.len >= (size_t)layer->rows * kv_dim * esize);
	const size_t slot = llmcpu_attn_slot_floats(group, hd);
	LLMCPU_CHECK(slots.len >= slot);
	const size_t n_slots = slots.len / slot;

	uint64_t attn_bytes = 0;
	for (size_t t = 0; t < n_tok; ++t)
	{
		const size_t first = span_first(spans, t);
		const size_t last = span_last(spans, t);
		attn_bytes += UINT64_C(2) * (uint64_t)(last + 1 - first) * kv_dim * esize;
	}

	attn_job j;
	j.layer = layer;
	j.q = q;
	j.spans = spans;
	j.out = out;
	j.slots = slots;
	j.parts = parts;
	j.slot = slot;
	j.group = group;
	j.blk0 = 0;
	j.n_blk = 0;
	j.n_chunks = 1;

	/* Short work runs here. A decode with a long span shares its (KV head, block) pairs out; a batch with long spans
	 * shares its tokens out, each chunk on its own slot. Both merge the blocks in the same order as a serial token, so
	 * the result does not depend on the path. */
	if (n_tok == 1 && attn_bytes >= llmcpu_attn_par_bytes && n_slots > 1)
	{
		const size_t first = span_first(spans, 0);
		const size_t last = span_last(spans, 0);
		j.blk0 = first / LLMCPU_ATTN_BLOCK;
		j.n_blk = last / LLMCPU_ATTN_BLOCK + 1 - j.blk0;
		const size_t n_items = n_kv * j.n_blk;
		j.n_chunks = n_items < n_slots ? n_items : n_slots;
		LLMCPU_CHECK(parts.len >= llmcpu_attn_parts_floats(n_kv, group, hd, j.n_blk));
		llmcpu_run(d, j.n_chunks, decode_task, &j);
		decode_merge(&j);
		return;
	}

	j.n_chunks = n_tok < n_slots ? n_tok : n_slots;
	if (j.n_chunks > 1 && attn_bytes >= llmcpu_attn_par_bytes)
	{
		llmcpu_run(d, j.n_chunks, chunk_task, &j);
		return;
	}
	const dd_slice_f32 slot0 = llmcpu_slice_f32_sub(slots, 0, slot);
	for (size_t t = 0; t < n_tok; ++t)
	{
		attend_token(&j, t, slot0);
	}
}
