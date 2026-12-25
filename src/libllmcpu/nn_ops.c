/* nn_ops.c - the neural-net kernels in plain C (see nn_ops.h): the weight gemvs with their dispatch and parallel split,
 * the table lookups, RoPE, MoE routing, softcap, the quantizers and dequantizers, the Gated DeltaNet batch and the
 * elementwise ops. Their results are those of plain C; the FMA and reduction kernels they call are in nn_ops_avx2.c.
 *
 * Reads: the descriptors and views the caller passes. Writes: the slices the caller passes. The parallel split hands
 * dispatch a context on the caller's stack, and the dispatch returns before the caller's call does. */

#include "nn_ops.h"

#include "jit_ops.h"

#include <math.h>
#include <string.h>

/* A gemv is shared out over the threads from this many rows and columns; a batch from this many rows. */
enum
{
	LLMCPU_PAR_MIN_DIM = 256,
	LLMCPU_PAR_MIN_BATCH_ROWS = 64,
	LLMCPU_ROPE_MAX_HALF = 256
};
/* A Gated DeltaNet batch's state work, in floats, from which its heads are shared out. */
static const size_t llmcpu_par_min_delta_floats = (size_t)64 << 10;

/* ---- dispatch ---------------------------------------------------------------------- */

/* The tasks a range of `items` is shared out over: one, unless the work is shared and the dispatch has threads. */
static size_t tasks_for(const dd_dispatch* d, size_t items, bool shared)
{
	const size_t threads = llmcpu_threads(d);
	if (!shared || threads <= 1 || items <= 1)
	{
		return 1;
	}
	return threads < items ? threads : items;
}

/* [first, last) of `total` items for task `task` of `n_tasks`: an even split, the remainder over the lowest tasks. */
static void split_range(size_t total, size_t task, size_t n_tasks, size_t* first, size_t* last)
{
	const size_t per = total / n_tasks;
	const size_t rem = total % n_tasks;
	*first = task * per + (task < rem ? task : rem);
	*last = *first + per + (task < rem ? 1 : 0);
}

/* The floats that n vectors of len floats at stride apart take, the last one included. */
static size_t batch_extent(size_t n, size_t stride, size_t len)
{
	size_t span = 0, total = 0;
	LLMCPU_CHECK(n > 0 && dd_mul_size(n - 1, stride, &span) && dd_add_size(span, len, &total));
	return total;
}

/* ---- split-layout weights and tables ------------------------------------------------ */

/* A Q8_0 weight's scales follow its rows * cols quants; a Q4_S weight's follow its rows * cols / 2 nibbles, and its
 * biases follow its scales. */
static const uint16_t* q8_scales(const llmcpu_tensor* w)
{
	return (const uint16_t*)((const int8_t*)w->data + (size_t)w->ne[1] * (size_t)w->ne[0]);
}

static const uint16_t* q4_scales(const llmcpu_tensor* w)
{
	return (const uint16_t*)((const uint8_t*)w->data + (size_t)w->ne[1] * (size_t)w->ne[0] / 2);
}

static const uint16_t* q4_biases(const llmcpu_tensor* w)
{
	return q4_scales(w) + (size_t)w->ne[1] * ((size_t)w->ne[0] / 32);
}

static size_t embed_row_index(const llmcpu_tensor* table, llmcpu_token token)
{
	LLMCPU_CHECK(token >= 0 && token < table->ne[1]);
	return (size_t)token;
}

/* ---- BF16 weights ------------------------------------------------------------------------ */

typedef struct bf16_gemv_ctx
{
	const uint16_t* W;
	const float* x;
	float* y;
	size_t cols;
	size_t quads; /* rows / 4: the four-row kernel's groups */
	size_t n_tasks;
	llmcpu_gemv_bf16w_f32x_fn fn4;
} bf16_gemv_ctx;

static void bf16_gemv_quads(const bf16_gemv_ctx* c, size_t q0, size_t q1)
{
	const size_t group = c->cols * 4;
	const uint16_t* W = c->W + q0 * group;
	float* y = c->y + q0 * 4;
	for (size_t q = q0; q < q1; ++q)
	{
		c->fn4(W, c->x, y);
		W += group;
		y += 4;
	}
}

static void bf16_gemv_task(void* arg, size_t i, uint32_t worker)
{
	(void)worker;
	const bf16_gemv_ctx* c = arg;
	size_t q0, q1;
	split_range(c->quads, i, c->n_tasks, &q0, &q1);
	bf16_gemv_quads(c, q0, q1);
}

/* A row-major BF16 matrix without whole groups of 8 columns: the plain loop, with a double accumulator. */
static void bf16_gemv_scalar(const uint16_t* W, dd_view_f32 x, dd_slice_f32 y, size_t rows, size_t cols)
{
	for (size_t r = 0; r < rows; ++r)
	{
		const uint16_t* row = W + r * cols;
		double s = 0.0;
		for (size_t k = 0; k < cols; ++k)
		{
			const uint32_t u = (uint32_t)row[k] << 16;
			float wf;
			memcpy(&wf, &u, sizeof wf);
			s += (double)wf * (double)x.p[k];
		}
		y.p[r] = (float)s;
	}
}

void llmcpu_gemv_bf16w_f32x(const llmcpu_tensor* w, dd_view_f32 x, const dd_dispatch* d, dd_slice_f32 y)
{
	const size_t rows = (size_t)w->ne[1];
	const size_t cols = (size_t)w->ne[0];
	LLMCPU_CHECK(w->type == LLMCPU_TYPE_BF16);
	if (rows == 0 || cols == 0)
	{
		return;
	}
	LLMCPU_CHECK(x.len >= cols && y.len >= rows);
	const uint16_t* W = w->data;

	if ((cols & 7) != 0)
	{
		bf16_gemv_scalar(W, x, y, rows, cols);
		return;
	}
	LLMCPU_CHECK(w->kernel[LLMCPU_KERNEL_ROW] != NULL);
	const size_t n_tasks = ((rows & 3) == 0 && rows >= LLMCPU_PAR_MIN_DIM && cols >= LLMCPU_PAR_MIN_DIM)
	                           ? tasks_for(d, rows / 4, true)
	                           : 1;
	if (n_tasks > 1)
	{
		bf16_gemv_ctx c;
		c.W = W;
		c.x = x.p;
		c.y = y.p;
		c.cols = cols;
		c.quads = rows / 4;
		c.n_tasks = n_tasks;
		c.fn4 = (llmcpu_gemv_bf16w_f32x_fn)w->kernel[LLMCPU_KERNEL_ROW4];
		LLMCPU_CHECK(c.fn4 != NULL);
		llmcpu_run(d, n_tasks, bf16_gemv_task, &c);
		return;
	}
	((llmcpu_gemv_bf16w_f32x_fn)w->kernel[LLMCPU_KERNEL_ROW])(W, x.p, y.p);
}

/* The first largest of the four-row groups' values, with its row, over the groups [q0, q1). Scores are taken in row
 * order with a strict comparison: a tie goes to the lower row. `finite` is false once any score was NaN or infinite. */
typedef struct argmax_local
{
	float bv;
	int32_t bi;
	bool finite;
} argmax_local;

typedef struct argmax_ctx
{
	const uint16_t* W;
	const float* x;
	size_t cols;
	size_t quads;
	size_t n_tasks;
	llmcpu_gemv_bf16w_f32x_fn fn4;
	argmax_local* locals;
} argmax_ctx;

static void argmax_quads(const argmax_ctx* c, size_t q0, size_t q1, argmax_local* out)
{
	_Alignas(16) float s[4];
	float bv = -INFINITY;
	int32_t bi = -1;
	bool finite = true;
	const size_t group = c->cols * 4;
	const uint16_t* W = c->W + q0 * group;
	for (size_t q = q0; q < q1; ++q)
	{
		c->fn4(W, c->x, s);
		finite = finite && isfinite(s[0]) && isfinite(s[1]) && isfinite(s[2]) && isfinite(s[3]);
		const int32_t base = (int32_t)(q * 4);
		if (s[0] > bv)
		{
			bv = s[0];
			bi = base;
		}
		if (s[1] > bv)
		{
			bv = s[1];
			bi = base + 1;
		}
		if (s[2] > bv)
		{
			bv = s[2];
			bi = base + 2;
		}
		if (s[3] > bv)
		{
			bv = s[3];
			bi = base + 3;
		}
		W += group;
	}
	out->bv = bv;
	out->bi = bi;
	out->finite = finite;
}

static void argmax_task(void* arg, size_t i, uint32_t worker)
{
	(void)worker;
	const argmax_ctx* c = arg;
	size_t q0, q1;
	split_range(c->quads, i, c->n_tasks, &q0, &q1);
	argmax_quads(c, q0, q1, &c->locals[i]);
}

int32_t llmcpu_gemv_bf16w_argmax_f32x(const llmcpu_tensor* w, dd_view_f32 x, const dd_dispatch* d, dd_slice_f32 scratch)
{
	const size_t rows = (size_t)w->ne[1];
	const size_t cols = (size_t)w->ne[0];
	LLMCPU_CHECK(w->type == LLMCPU_TYPE_BF16);
	if (rows == 0 || cols == 0)
	{
		return -1;
	}
	LLMCPU_CHECK(x.len >= cols);

	if ((rows & 3) == 0 && (cols & 7) == 0)
	{
		argmax_local locals[LLMCPU_MAX_THREADS];
		argmax_ctx c;
		c.W = w->data;
		c.x = x.p;
		c.cols = cols;
		c.quads = rows / 4;
		c.n_tasks = (rows >= LLMCPU_PAR_MIN_DIM && cols >= LLMCPU_PAR_MIN_DIM) ? tasks_for(d, rows / 4, true) : 1;
		LLMCPU_CHECK(c.n_tasks <= LLMCPU_MAX_THREADS);
		c.fn4 = (llmcpu_gemv_bf16w_f32x_fn)w->kernel[LLMCPU_KERNEL_ROW4];
		LLMCPU_CHECK(c.fn4 != NULL);
		c.locals = locals;
		for (size_t k = 0; k < LLMCPU_MAX_THREADS; ++k)
		{
			locals[k].bv = -INFINITY;
			locals[k].bi = -1;
			locals[k].finite = true;
		}
		if (c.n_tasks > 1)
		{
			llmcpu_run(d, c.n_tasks, argmax_task, &c);
		}
		else
		{
			argmax_quads(&c, 0, c.quads, &locals[0]);
		}

		int32_t best = -1;
		float bv = -INFINITY;
		for (size_t k = 0; k < c.n_tasks; ++k)
		{
			if (!locals[k].finite)
			{
				return -1;
			}
			if (locals[k].bi >= 0 && (best < 0 || locals[k].bv > bv))
			{
				bv = locals[k].bv;
				best = locals[k].bi;
			}
		}
		return best >= 0 ? best : 0;
	}

	/* A shape the four-row kernel does not take: materialise the gemv, then scan it. */
	LLMCPU_CHECK(scratch.len >= rows);
	const dd_slice_f32 y = llmcpu_slice_f32_sub(scratch, 0, rows);
	llmcpu_gemv_bf16w_f32x(w, x, d, y);
	return llmcpu_argmax_f32(llmcpu_slice_f32_view(y));
}

int32_t llmcpu_argmax_f32(dd_view_f32 y)
{
	int32_t best = -1;
	for (size_t r = 0; r < y.len; ++r)
	{
		if (!isfinite(y.p[r]))
		{
			return -1;
		}
		if (best < 0 || y.p[r] > y.p[best])
		{
			best = (int32_t)r;
		}
	}
	return best;
}

/* ---- Q8_0 and Q4_S weights ---------------------------------------------------------- */

typedef struct q8_gemv_ctx
{
	const int8_t* qs;
	const uint16_t* scales;
	const float* x;
	float* y;
	size_t cols;
	size_t rows;
	size_t n_tasks;
	llmcpu_gemv_q8_0_1row_fn fn1;
} q8_gemv_ctx;

static void q8_gemv_rows(const q8_gemv_ctx* c, size_t r0, size_t r1)
{
	const size_t nblocks = c->cols / 32;
	for (size_t r = r0; r < r1; ++r)
	{
		c->fn1(c->qs + r * c->cols, c->x, c->y + r, c->scales + r * nblocks);
	}
}

static void q8_gemv_task(void* arg, size_t i, uint32_t worker)
{
	(void)worker;
	const q8_gemv_ctx* c = arg;
	size_t r0, r1;
	split_range(c->rows, i, c->n_tasks, &r0, &r1);
	q8_gemv_rows(c, r0, r1);
}

void llmcpu_gemv_q8_0_f32x(const llmcpu_tensor* w, dd_view_f32 x, const dd_dispatch* d, dd_slice_f32 y)
{
	const size_t rows = (size_t)w->ne[1];
	const size_t cols = (size_t)w->ne[0];
	LLMCPU_CHECK(w->type == LLMCPU_TYPE_Q8_0);
	if (rows == 0 || cols == 0)
	{
		return;
	}
	LLMCPU_CHECK(cols % 32 == 0 && x.len >= cols && y.len >= rows && w->kernel[LLMCPU_KERNEL_ROW] != NULL);

	q8_gemv_ctx c;
	c.qs = w->data;
	c.scales = q8_scales(w);
	c.x = x.p;
	c.y = y.p;
	c.cols = cols;
	c.rows = rows;
	c.fn1 = (llmcpu_gemv_q8_0_1row_fn)w->kernel[LLMCPU_KERNEL_ROW];
	c.n_tasks = tasks_for(d, rows, rows >= LLMCPU_PAR_MIN_DIM && cols >= LLMCPU_PAR_MIN_DIM);
	if (c.n_tasks > 1)
	{
		llmcpu_run(d, c.n_tasks, q8_gemv_task, &c);
	}
	else
	{
		q8_gemv_rows(&c, 0, rows);
	}
}

typedef struct q4_gemv_ctx
{
	const uint8_t* qs;
	const uint16_t* scales;
	const uint16_t* biases;
	const float* x;
	dd_view_f32 xsum;
	float* y;
	size_t cols;
	size_t rows;
	size_t n_tasks;
	llmcpu_gemv_q4_s_1row_fn fn1;
} q4_gemv_ctx;

static void q4_gemv_rows(const q4_gemv_ctx* c, size_t r0, size_t r1)
{
	const size_t nblocks = c->cols / 32;
	for (size_t r = r0; r < r1; ++r)
	{
		c->fn1(c->qs + r * (c->cols / 2), c->x, c->y + r, c->scales + r * nblocks);
		const llmcpu_view_bf16 b = {c->biases + r * nblocks, nblocks};
		c->y[r] += llmcpu_dot_bf16_f32_simd(b, c->xsum);
	}
}

static void q4_gemv_task(void* arg, size_t i, uint32_t worker)
{
	(void)worker;
	const q4_gemv_ctx* c = arg;
	size_t r0, r1;
	split_range(c->rows, i, c->n_tasks, &r0, &r1);
	q4_gemv_rows(c, r0, r1);
}

void llmcpu_gemv_q4_s_f32x(const llmcpu_tensor* w, dd_view_f32 x, dd_view_f32 xsum, const dd_dispatch* d,
                           dd_slice_f32 y)
{
	const size_t rows = (size_t)w->ne[1];
	const size_t cols = (size_t)w->ne[0];
	LLMCPU_CHECK(w->type == LLMCPU_TYPE_Q4_S);
	if (rows == 0 || cols == 0)
	{
		return;
	}
	LLMCPU_CHECK(cols % 32 == 0 && x.len >= cols && xsum.len >= cols / 32 && y.len >= rows &&
	             w->kernel[LLMCPU_KERNEL_ROW] != NULL);

	q4_gemv_ctx c;
	c.qs = w->data;
	c.scales = q4_scales(w);
	c.biases = q4_biases(w);
	c.x = x.p;
	c.xsum = xsum;
	c.y = y.p;
	c.cols = cols;
	c.rows = rows;
	c.fn1 = (llmcpu_gemv_q4_s_1row_fn)w->kernel[LLMCPU_KERNEL_ROW];
	c.n_tasks = tasks_for(d, rows, rows >= LLMCPU_PAR_MIN_DIM && cols >= LLMCPU_PAR_MIN_DIM);
	if (c.n_tasks > 1)
	{
		llmcpu_run(d, c.n_tasks, q4_gemv_task, &c);
	}
	else
	{
		q4_gemv_rows(&c, 0, rows);
	}
}

/* ---- batched gemvs: one pass over the weights serves the batch ---------------------------- */

typedef struct bf16_batch_ctx
{
	const uint16_t* W;
	dd_view_f32 X;
	size_t x_stride;
	dd_slice_f32 Y;
	size_t y_stride;
	size_t cols;
	size_t n_batch;
	size_t quads;
	size_t n_tasks;
	llmcpu_gemv_bf16w_f32x_fn fn4;
} bf16_batch_ctx;

static void bf16_batch_quads(const bf16_batch_ctx* c, size_t q0, size_t q1)
{
	const size_t group = c->cols * 4;
	for (size_t q = q0; q < q1; ++q)
	{
		const uint16_t* W = c->W + q * group;
		for (size_t n = 0; n < c->n_batch; ++n)
		{
			c->fn4(W, c->X.p + n * c->x_stride, c->Y.p + n * c->y_stride + q * 4);
		}
	}
}

static void bf16_batch_task(void* arg, size_t i, uint32_t worker)
{
	(void)worker;
	const bf16_batch_ctx* c = arg;
	size_t q0, q1;
	split_range(c->quads, i, c->n_tasks, &q0, &q1);
	bf16_batch_quads(c, q0, q1);
}

void llmcpu_gemv_bf16w_f32x_batch(const llmcpu_tensor* w, dd_view_f32 X, size_t x_stride, const dd_dispatch* d,
                                  dd_slice_f32 Y, size_t y_stride, uint32_t n_batch)
{
	const size_t rows = (size_t)w->ne[1];
	const size_t cols = (size_t)w->ne[0];
	LLMCPU_CHECK(w->type == LLMCPU_TYPE_BF16);
	if (rows == 0 || cols == 0 || n_batch == 0)
	{
		return;
	}
	if (n_batch == 1)
	{
		llmcpu_gemv_bf16w_f32x(w, llmcpu_view_f32_sub(X, 0, cols), d, llmcpu_slice_f32_sub(Y, 0, rows));
		return;
	}
	LLMCPU_CHECK(batch_extent(n_batch, x_stride, cols) <= X.len && batch_extent(n_batch, y_stride, rows) <= Y.len);
	if ((rows & 3) != 0 || (cols & 7) != 0)
	{
		for (size_t n = 0; n < n_batch; ++n)
		{
			llmcpu_gemv_bf16w_f32x(w, llmcpu_view_f32_sub(X, n * x_stride, cols), d,
			                       llmcpu_slice_f32_sub(Y, n * y_stride, rows));
		}
		return;
	}
	LLMCPU_CHECK(w->kernel[LLMCPU_KERNEL_ROW4] != NULL);

	bf16_batch_ctx c;
	c.W = w->data;
	c.X = X;
	c.x_stride = x_stride;
	c.Y = Y;
	c.y_stride = y_stride;
	c.cols = cols;
	c.n_batch = n_batch;
	c.quads = rows / 4;
	c.n_tasks = tasks_for(d, rows / 4, rows / 4 >= LLMCPU_PAR_MIN_BATCH_ROWS && cols >= 256);
	c.fn4 = (llmcpu_gemv_bf16w_f32x_fn)w->kernel[LLMCPU_KERNEL_ROW4];
	if (c.n_tasks > 1)
	{
		llmcpu_run(d, c.n_tasks, bf16_batch_task, &c);
	}
	else
	{
		bf16_batch_quads(&c, 0, c.quads);
	}
}

typedef struct q8_batch_ctx
{
	const int8_t* qs;
	const uint16_t* scales;
	dd_view_f32 X;
	size_t x_stride;
	dd_slice_f32 Y;
	size_t y_stride;
	size_t cols;
	size_t rows;
	size_t n_batch;
	size_t n_tasks;
	llmcpu_gemv_q8_0_1row_fn fn1;
	llmcpu_gemv_q8_0_3tok_fn fn3;
} q8_batch_ctx;

static void q8_batch_rows(const q8_batch_ctx* c, size_t r0, size_t r1)
{
	const size_t nblocks = c->cols / 32;
	const int8_t* qs = c->qs + r0 * c->cols;
	const uint16_t* sc = c->scales + r0 * nblocks;
	for (size_t r = r0; r < r1; ++r)
	{
		size_t n = 0;
		for (; n + 3 <= c->n_batch; n += 3)
		{
			const float* xs[3] = {c->X.p + n * c->x_stride, c->X.p + (n + 1) * c->x_stride,
			                      c->X.p + (n + 2) * c->x_stride};
			float* ys[3] = {c->Y.p + n * c->y_stride + r, c->Y.p + (n + 1) * c->y_stride + r,
			                c->Y.p + (n + 2) * c->y_stride + r};
			c->fn3(qs, xs, ys, sc);
		}
		for (; n < c->n_batch; ++n)
		{
			c->fn1(qs, c->X.p + n * c->x_stride, c->Y.p + n * c->y_stride + r, sc);
		}
		qs += c->cols;
		sc += nblocks;
	}
}

static void q8_batch_task(void* arg, size_t i, uint32_t worker)
{
	(void)worker;
	const q8_batch_ctx* c = arg;
	size_t r0, r1;
	split_range(c->rows, i, c->n_tasks, &r0, &r1);
	q8_batch_rows(c, r0, r1);
}

void llmcpu_gemv_q8_0_f32x_batch(const llmcpu_tensor* w, dd_view_f32 X, size_t x_stride, const dd_dispatch* d,
                                 dd_slice_f32 Y, size_t y_stride, uint32_t n_batch)
{
	const size_t rows = (size_t)w->ne[1];
	const size_t cols = (size_t)w->ne[0];
	LLMCPU_CHECK(w->type == LLMCPU_TYPE_Q8_0);
	if (rows == 0 || cols == 0 || n_batch == 0)
	{
		return;
	}
	if (n_batch == 1)
	{
		llmcpu_gemv_q8_0_f32x(w, llmcpu_view_f32_sub(X, 0, cols), d, llmcpu_slice_f32_sub(Y, 0, rows));
		return;
	}
	LLMCPU_CHECK(cols % 32 == 0 && batch_extent(n_batch, x_stride, cols) <= X.len &&
	             batch_extent(n_batch, y_stride, rows) <= Y.len && w->kernel[LLMCPU_KERNEL_ROW] != NULL &&
	             w->kernel[LLMCPU_KERNEL_TOK3] != NULL);

	q8_batch_ctx c;
	c.qs = w->data;
	c.scales = q8_scales(w);
	c.X = X;
	c.x_stride = x_stride;
	c.Y = Y;
	c.y_stride = y_stride;
	c.cols = cols;
	c.rows = rows;
	c.n_batch = n_batch;
	c.n_tasks = tasks_for(d, rows, rows >= LLMCPU_PAR_MIN_BATCH_ROWS && cols >= 256);
	c.fn1 = (llmcpu_gemv_q8_0_1row_fn)w->kernel[LLMCPU_KERNEL_ROW];
	c.fn3 = (llmcpu_gemv_q8_0_3tok_fn)w->kernel[LLMCPU_KERNEL_TOK3];
	if (c.n_tasks > 1)
	{
		llmcpu_run(d, c.n_tasks, q8_batch_task, &c);
	}
	else
	{
		q8_batch_rows(&c, 0, rows);
	}
}

typedef struct q4_batch_ctx
{
	const uint8_t* qs;
	const uint16_t* scales;
	const uint16_t* biases;
	dd_view_f32 X;
	size_t x_stride;
	dd_view_f32 XSUM;
	size_t xsum_stride;
	dd_slice_f32 Y;
	size_t y_stride;
	size_t cols;
	size_t rows;
	size_t n_batch;
	size_t n_tasks;
	llmcpu_gemv_q4_s_1row_fn fn1;
	llmcpu_gemv_q4_s_3tok_fn fn3;
} q4_batch_ctx;

static void q4_batch_rows(const q4_batch_ctx* c, size_t r0, size_t r1)
{
	const size_t nblocks = c->cols / 32;
	const size_t qs_stride = c->cols / 2;
	const uint8_t* qs = c->qs + r0 * qs_stride;
	const uint16_t* sc = c->scales + r0 * nblocks;
	const uint16_t* bi = c->biases + r0 * nblocks;
	for (size_t r = r0; r < r1; ++r)
	{
		size_t n = 0;
		for (; n + 3 <= c->n_batch; n += 3)
		{
			const float* xs[3] = {c->X.p + n * c->x_stride, c->X.p + (n + 1) * c->x_stride,
			                      c->X.p + (n + 2) * c->x_stride};
			float* ys[3] = {c->Y.p + n * c->y_stride + r, c->Y.p + (n + 1) * c->y_stride + r,
			                c->Y.p + (n + 2) * c->y_stride + r};
			c->fn3(qs, xs, ys, sc);
			for (size_t t = 0; t < 3; ++t)
			{
				const llmcpu_view_bf16 b = {bi, nblocks};
				const dd_view_f32 xsum = llmcpu_view_f32_sub(c->XSUM, (n + t) * c->xsum_stride, nblocks);
				*ys[t] += llmcpu_dot_bf16_f32_simd(b, xsum);
			}
		}
		for (; n < c->n_batch; ++n)
		{
			float* yp = c->Y.p + n * c->y_stride + r;
			c->fn1(qs, c->X.p + n * c->x_stride, yp, sc);
			const llmcpu_view_bf16 b = {bi, nblocks};
			*yp += llmcpu_dot_bf16_f32_simd(b, llmcpu_view_f32_sub(c->XSUM, n * c->xsum_stride, nblocks));
		}
		qs += qs_stride;
		sc += nblocks;
		bi += nblocks;
	}
}

static void q4_batch_task(void* arg, size_t i, uint32_t worker)
{
	(void)worker;
	const q4_batch_ctx* c = arg;
	size_t r0, r1;
	split_range(c->rows, i, c->n_tasks, &r0, &r1);
	q4_batch_rows(c, r0, r1);
}

void llmcpu_gemv_q4_s_f32x_batch(const llmcpu_tensor* w, dd_view_f32 X, size_t x_stride, dd_view_f32 XSUM,
                                 size_t xsum_stride, const dd_dispatch* d, dd_slice_f32 Y, size_t y_stride,
                                 uint32_t n_batch)
{
	const size_t rows = (size_t)w->ne[1];
	const size_t cols = (size_t)w->ne[0];
	LLMCPU_CHECK(w->type == LLMCPU_TYPE_Q4_S);
	if (rows == 0 || cols == 0 || n_batch == 0)
	{
		return;
	}
	if (n_batch == 1)
	{
		llmcpu_gemv_q4_s_f32x(w, llmcpu_view_f32_sub(X, 0, cols), llmcpu_view_f32_sub(XSUM, 0, cols / 32), d,
		                      llmcpu_slice_f32_sub(Y, 0, rows));
		return;
	}
	LLMCPU_CHECK(cols % 32 == 0 && batch_extent(n_batch, x_stride, cols) <= X.len &&
	             batch_extent(n_batch, xsum_stride, cols / 32) <= XSUM.len &&
	             batch_extent(n_batch, y_stride, rows) <= Y.len && w->kernel[LLMCPU_KERNEL_ROW] != NULL &&
	             w->kernel[LLMCPU_KERNEL_TOK3] != NULL);

	q4_batch_ctx c;
	c.qs = w->data;
	c.scales = q4_scales(w);
	c.biases = q4_biases(w);
	c.X = X;
	c.x_stride = x_stride;
	c.XSUM = XSUM;
	c.xsum_stride = xsum_stride;
	c.Y = Y;
	c.y_stride = y_stride;
	c.cols = cols;
	c.rows = rows;
	c.n_batch = n_batch;
	c.n_tasks = tasks_for(d, rows, rows >= LLMCPU_PAR_MIN_BATCH_ROWS && cols >= 256);
	c.fn1 = (llmcpu_gemv_q4_s_1row_fn)w->kernel[LLMCPU_KERNEL_ROW];
	c.fn3 = (llmcpu_gemv_q4_s_3tok_fn)w->kernel[LLMCPU_KERNEL_TOK3];
	if (c.n_tasks > 1)
	{
		llmcpu_run(d, c.n_tasks, q4_batch_task, &c);
	}
	else
	{
		q4_batch_rows(&c, 0, rows);
	}
}

/* ---- quantizers ---------------------------------------------------------------------- */

/* x rounded to the nearest integer, ties to even, then clamped to [lo, hi]; NaN gives lo. */
static int32_t round_clamp(float x, float lo, float hi)
{
	const float r = nearbyintf(x);
	if (!(r >= lo))
	{
		return (int32_t)lo;
	}
	if (r > hi)
	{
		return (int32_t)hi;
	}
	return (int32_t)r;
}

/* One 32-element block of the Q8_0 split layout. The scale is rounded to BF16 before the values are quantised against
 * it, so the encoder targets the number the kernel multiplies by. */
static void quantize_q8_block(const float* src, int8_t* qs, uint16_t* scale_out)
{
	float amax = 0.0f;
	for (size_t k = 0; k < 32; ++k)
	{
		const float a = fabsf(src[k]);
		if (a > amax)
		{
			amax = a;
		}
	}
	const float scale = llmcpu_bf16_to_f32(llmcpu_f32_to_bf16(amax / 127.0f));
	*scale_out = llmcpu_f32_to_bf16(scale);
	const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
	for (size_t k = 0; k < 32; ++k)
	{
		qs[k] = (int8_t)round_clamp(src[k] * inv, -127.0f, 127.0f);
	}
}

void llmcpu_quantize_bf16_to_q8_0(llmcpu_view_bf16 W, llmcpu_slice_i8 qs, llmcpu_slice_bf16 scales, size_t rows,
                                  size_t cols)
{
	LLMCPU_CHECK(cols > 0 && cols % 32 == 0);
	size_t n = 0;
	LLMCPU_CHECK(dd_mul_size(rows, cols, &n));
	LLMCPU_CHECK(W.len == n && qs.len == n && scales.len == n / 32);
	float vals[32];
	for (size_t b = 0; b < n; b += 32)
	{
		for (size_t k = 0; k < 32; ++k)
		{
			vals[k] = llmcpu_bf16_to_f32(W.p[b + k]);
		}
		quantize_q8_block(vals, qs.p + b, scales.p + b / 32);
	}
}

void llmcpu_quantize_f32_to_q8_0(dd_view_f32 src, llmcpu_slice_i8 qs, llmcpu_slice_bf16 scales)
{
	const size_t n = src.len;
	LLMCPU_CHECK(n > 0 && n % 32 == 0 && qs.len == n && scales.len == n / 32);
	for (size_t b = 0; b < n; b += 32)
	{
		quantize_q8_block(src.p + b, qs.p + b, scales.p + b / 32);
	}
}

/* Asymmetric (min/max) quantisation: scale = (max - min) / 15 and bias = min, both rounded to BF16 first. Byte k of a
 * block packs element k (low nibble) and element k + 16 (high nibble). */
void llmcpu_quantize_f32_to_q4_s(dd_view_f32 src, dd_slice_u8 qs, llmcpu_slice_bf16 scales, llmcpu_slice_bf16 biases)
{
	const size_t n = src.len;
	LLMCPU_CHECK(n > 0 && n % 32 == 0 && qs.len == n / 2 && scales.len == n / 32 && biases.len == n / 32);
	for (size_t b = 0; b < n; b += 32)
	{
		float lo = src.p[b], hi = src.p[b];
		for (size_t k = 1; k < 32; ++k)
		{
			const float v = src.p[b + k];
			if (v < lo)
			{
				lo = v;
			}
			if (v > hi)
			{
				hi = v;
			}
		}
		const float scale = llmcpu_bf16_to_f32(llmcpu_f32_to_bf16((hi - lo) / 15.0f));
		const float bias = llmcpu_bf16_to_f32(llmcpu_f32_to_bf16(lo));
		scales.p[b / 32] = llmcpu_f32_to_bf16(scale);
		biases.p[b / 32] = llmcpu_f32_to_bf16(bias);
		const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

		uint8_t* blk = qs.p + b / 2;
		for (size_t k = 0; k < 16; ++k)
		{
			const int32_t q0 = round_clamp((src.p[b + k] - bias) * inv, 0.0f, 15.0f);
			const int32_t q1 = round_clamp((src.p[b + k + 16] - bias) * inv, 0.0f, 15.0f);
			blk[k] = (uint8_t)(q0 | (q1 << 4));
		}
	}
}

/* ---- dequantizers ---------------------------------------------------------------- */

/* The blocks are read by their byte offsets, so no pointer is cast onto the file's bytes. */

/* IEEE 754 binary16 -> binary32, in software: the K-quants' fp16 super-block scales need no F16C. */
static float fp16_to_fp32_scalar(uint16_t h)
{
	const uint32_t s = (h >> 15) & 0x1u;
	const uint32_t e = (h >> 10) & 0x1Fu;
	const uint32_t m = h & 0x3FFu;

	uint32_t bits;
	if (e == 0)
	{
		if (m == 0)
		{
			bits = s << 31;
		}
		else
		{
			/* Subnormal: shift until bit 10 (the implicit leading 1) is set; each shift halves the magnitude. */
			uint32_t mm = m;
			uint32_t shifts = 0;
			while ((mm & 0x400u) == 0)
			{
				mm <<= 1;
				++shifts;
			}
			mm &= 0x3FFu;
			bits = (s << 31) | ((uint32_t)(127 - 14 - shifts) << 23) | (mm << 13);
		}
	}
	else if (e == 31)
	{
		bits = (s << 31) | (0xFFu << 23) | (m << 13);
	}
	else
	{
		bits = (s << 31) | ((e + (127 - 15)) << 23) | (m << 13);
	}

	float f;
	memcpy(&f, &bits, sizeof f);
	return f;
}

static float fp16_at(const uint8_t* p)
{
	uint16_t h;
	memcpy(&h, p, sizeof h);
	return fp16_to_fp32_scalar(h);
}

/* Q8_0: fp16 d; int8 qs[32]. 34 bytes per block. */
void llmcpu_dequantize_q8_0_to_f32(dd_view_u8 blocks, dd_slice_f32 dst)
{
	const size_t n = dst.len;
	const size_t nb = n / 32;
	LLMCPU_CHECK(n > 0 && n % 32 == 0 && blocks.len >= nb * 34);
	for (size_t i = 0; i < nb; ++i)
	{
		const uint8_t* p = blocks.p + i * 34;
		const float d = fp16_at(p);
		for (size_t k = 0; k < 32; ++k)
		{
			dst.p[i * 32 + k] = d * (float)(int8_t)p[2 + k];
		}
	}
}

/* The four classic 32-element formats differ only in an optional fp16 min and an optional fifth bit per value. Each
 * block is fp16 d; [fp16 m]; [uint32 qh]; uint8 qs[16]. Value j (or j + 16) is the low (or high) nibble of qs[j], plus
 * bit j (or j + 16) of qh as bit 4, then centred on 8 or 16 when there is no m, or taken as is and offset by m. */
static void dequantize_legacy(dd_view_u8 blocks, dd_slice_f32 dst, bool has_min, bool has_high)
{
	const size_t n = dst.len;
	const size_t nb = n / 32;
	LLMCPU_CHECK(n > 0 && n % 32 == 0);
	size_t bytes = 2 + 16;
	if (has_min)
	{
		bytes += 2;
	}
	if (has_high)
	{
		bytes += 4;
	}
	const int32_t centre = has_min ? 0 : (has_high ? 16 : 8);
	LLMCPU_CHECK(blocks.len >= nb * bytes);
	for (size_t i = 0; i < nb; ++i)
	{
		const uint8_t* p = blocks.p + i * bytes;
		const float d = fp16_at(p);
		float m = 0.0f;
		if (has_min)
		{
			m = fp16_at(p + 2);
		}
		uint32_t qh = 0;
		if (has_high)
		{
			memcpy(&qh, p + 2 + (has_min ? 2 : 0), sizeof qh);
		}
		const uint8_t* qs = p + bytes - 16;
		float* y = dst.p + i * 32;
		for (uint32_t j = 0; j < 16; ++j)
		{
			const int32_t hi0 = has_high ? (int32_t)(((qh >> j) << 4) & 0x10u) : 0;
			const int32_t hi1 = has_high ? (int32_t)((qh >> (j + 12)) & 0x10u) : 0;
			y[j] = (float)(((qs[j] & 0x0F) | hi0) - centre) * d + m;
			y[j + 16] = (float)(((qs[j] >> 4) | hi1) - centre) * d + m;
		}
	}
}

void llmcpu_dequantize_q4_0_to_f32(dd_view_u8 blocks, dd_slice_f32 dst)
{
	dequantize_legacy(blocks, dst, false, false);
}

void llmcpu_dequantize_q4_1_to_f32(dd_view_u8 blocks, dd_slice_f32 dst)
{
	dequantize_legacy(blocks, dst, true, false);
}

void llmcpu_dequantize_q5_0_to_f32(dd_view_u8 blocks, dd_slice_f32 dst)
{
	dequantize_legacy(blocks, dst, false, true);
}

void llmcpu_dequantize_q5_1_to_f32(dd_view_u8 blocks, dd_slice_f32 dst)
{
	dequantize_legacy(blocks, dst, true, true);
}

/* The 6-bit scale and minimum of sub-block j (0..7), from a K-quant block's 12 packed scale bytes (ggml's packing). */
static void scale_min_k4(const uint8_t* q, uint32_t j, uint8_t* d, uint8_t* m)
{
	LLMCPU_CHECK(j < 8);
	if (j < 4)
	{
		*d = (uint8_t)(q[j] & 63u);
		*m = (uint8_t)(q[j + 4] & 63u);
	}
	else
	{
		*d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
		*m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
	}
}

/* Q4_K: 144 bytes per 256 elements: fp16 d, fp16 dmin, scales[12] at 4, qs[128] at 16. */
void llmcpu_dequantize_q4_k_to_f32(dd_view_u8 blocks, dd_slice_f32 dst)
{
	const size_t nb = dst.len / 256;
	LLMCPU_CHECK(dst.len > 0 && dst.len % 256 == 0 && blocks.len >= nb * 144);
	float* y = dst.p;
	for (size_t i = 0; i < nb; ++i)
	{
		const uint8_t* b = blocks.p + i * 144;
		const float d = fp16_at(b);
		const float dmin = fp16_at(b + 2);
		const uint8_t* scales = b + 4;
		const uint8_t* q = b + 16;

		/* Four rounds of 64 outputs; each reads 32 quant bytes, low nibbles with sub-block is, high with is + 1. */
		uint32_t is = 0;
		for (int j = 0; j < 256; j += 64)
		{
			uint8_t sc, mn;
			scale_min_k4(scales, is + 0, &sc, &mn);
			const float d1 = d * sc;
			const float m1 = dmin * mn;
			scale_min_k4(scales, is + 1, &sc, &mn);
			const float d2 = d * sc;
			const float m2 = dmin * mn;

			for (int l = 0; l < 32; ++l)
			{
				*y++ = d1 * (q[l] & 0x0F) - m1;
			}
			for (int l = 0; l < 32; ++l)
			{
				*y++ = d2 * (q[l] >> 4) - m2;
			}
			q += 32;
			is += 2;
		}
	}
}

/* Q5_K: 176 bytes per 256 elements: fp16 d, fp16 dmin, scales[12] at 4, qh[32] at 16, qs[128] at 48. */
void llmcpu_dequantize_q5_k_to_f32(dd_view_u8 blocks, dd_slice_f32 dst)
{
	const size_t nb = dst.len / 256;
	LLMCPU_CHECK(dst.len > 0 && dst.len % 256 == 0 && blocks.len >= nb * 176);
	float* y = dst.p;
	for (size_t i = 0; i < nb; ++i)
	{
		const uint8_t* b = blocks.p + i * 176;
		const float d = fp16_at(b);
		const float dmin = fp16_at(b + 2);
		const uint8_t* scales = b + 4;
		const uint8_t* qh = b + 16;
		const uint8_t* ql = b + 48;

		uint32_t is = 0;
		uint8_t u1 = 1, u2 = 2;
		for (int j = 0; j < 256; j += 64)
		{
			uint8_t sc, mn;
			scale_min_k4(scales, is + 0, &sc, &mn);
			const float d1 = d * sc;
			const float m1 = dmin * mn;
			scale_min_k4(scales, is + 1, &sc, &mn);
			const float d2 = d * sc;
			const float m2 = dmin * mn;

			for (int l = 0; l < 32; ++l)
			{
				*y++ = d1 * (float)((ql[l] & 0x0F) + ((qh[l] & u1) != 0 ? 16 : 0)) - m1;
			}
			for (int l = 0; l < 32; ++l)
			{
				*y++ = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) != 0 ? 16 : 0)) - m2;
			}
			ql += 32;
			is += 2;
			u1 = (uint8_t)(u1 << 2);
			u2 = (uint8_t)(u2 << 2);
		}
	}
}

/* Q6_K: 210 bytes per 256 elements: ql[128], qh[64], int8 scales[16] at 192, fp16 d at 208. */
void llmcpu_dequantize_q6_k_to_f32(dd_view_u8 blocks, dd_slice_f32 dst)
{
	const size_t nb = dst.len / 256;
	LLMCPU_CHECK(dst.len > 0 && dst.len % 256 == 0 && blocks.len >= nb * 210);
	float* y = dst.p;
	for (size_t i = 0; i < nb; ++i)
	{
		const uint8_t* b = blocks.p + i * 210;
		const float d = fp16_at(b + 208);
		const int8_t* sc = (const int8_t*)(b + 192);

		/* Two halves of 128 outputs, each with its own 64 ql bytes, 32 qh bytes and 8 scales. */
		for (int g = 0; g < 2; ++g)
		{
			const uint8_t* ql = b + 64 * g;
			const uint8_t* qh = b + 128 + 32 * g;
			const int8_t* s = sc + 8 * g;
			for (int l = 0; l < 32; ++l)
			{
				const int32_t is = l / 16;
				const int32_t q1 = (int32_t)((ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
				const int32_t q2 = (int32_t)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
				const int32_t q3 = (int32_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
				const int32_t q4 = (int32_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
				y[l + 0] = d * (float)s[is + 0] * (float)q1;
				y[l + 32] = d * (float)s[is + 2] * (float)q2;
				y[l + 64] = d * (float)s[is + 4] * (float)q3;
				y[l + 96] = d * (float)s[is + 6] * (float)q4;
			}
			y += 128;
		}
	}
}

bool llmcpu_dequantize_to_f32(uint32_t ggml_type, dd_view_u8 blocks, dd_slice_f32 dst)
{
	const size_t n = dst.len;
	switch (ggml_type)
	{
	case 0:
		LLMCPU_CHECK(blocks.len >= n * 4);
		if (n != 0)
		{
			memcpy(dst.p, blocks.p, n * sizeof(float));
		}
		return true;
	case 1:
		LLMCPU_CHECK(blocks.len >= n * 2);
		for (size_t i = 0; i < n; ++i)
		{
			dst.p[i] = fp16_at(blocks.p + 2 * i);
		}
		return true;
	case 30:
		LLMCPU_CHECK(blocks.len >= n * 2);
		for (size_t i = 0; i < n; ++i)
		{
			llmcpu_bf16_t h;
			memcpy(&h, blocks.p + 2 * i, sizeof h);
			dst.p[i] = llmcpu_bf16_to_f32(h);
		}
		return true;
	case 8: llmcpu_dequantize_q8_0_to_f32(blocks, dst); return true;
	case 2: llmcpu_dequantize_q4_0_to_f32(blocks, dst); return true;
	case 3: llmcpu_dequantize_q4_1_to_f32(blocks, dst); return true;
	case 6: llmcpu_dequantize_q5_0_to_f32(blocks, dst); return true;
	case 7: llmcpu_dequantize_q5_1_to_f32(blocks, dst); return true;
	case 12: llmcpu_dequantize_q4_k_to_f32(blocks, dst); return true;
	case 13: llmcpu_dequantize_q5_k_to_f32(blocks, dst); return true;
	case 14: llmcpu_dequantize_q6_k_to_f32(blocks, dst); return true;
	default: return false;
	}
}

uint32_t llmcpu_quant_block_elems(uint32_t ggml_type)
{
	switch (ggml_type)
	{
	case 2:              /* Q4_0 */
	case 3:              /* Q4_1 */
	case 6:              /* Q5_0 */
	case 7:              /* Q5_1 */
	case 8: return 32;   /* Q8_0 */
	case 12:             /* Q4_K */
	case 13:             /* Q5_K */
	case 14: return 256; /* Q6_K */
	default: return 0;
	}
}

/* ---- table lookups ---------------------------------------------------------------------- */

void llmcpu_embed_row_bf16(const llmcpu_tensor* table, dd_slice_f32 y, llmcpu_token token, float scale)
{
	const size_t n = y.len;
	LLMCPU_CHECK(table->type == LLMCPU_TYPE_BF16 && (size_t)table->ne[0] == n);
	const size_t row = embed_row_index(table, token);
	const dd_view_u16 src = {(const llmcpu_bf16_t*)table->data + row * n, n};
	llmcpu_bf16_to_f32_row(src, y);
	if (scale != 1.0f)
	{
		for (size_t i = 0; i < n; ++i)
		{
			y.p[i] *= scale;
		}
	}
}

void llmcpu_embed_row_q8_0(const llmcpu_tensor* table, dd_slice_f32 y, llmcpu_token token, float scale)
{
	const size_t n = y.len;
	LLMCPU_CHECK(table->type == LLMCPU_TYPE_Q8_0 && (size_t)table->ne[0] == n && n % 32 == 0);
	const size_t row = embed_row_index(table, token);
	const size_t nblocks = n / 32;
	const int8_t* qs = (const int8_t*)table->data + row * n;
	const uint16_t* rs = q8_scales(table) + row * nblocks;
	for (size_t b = 0; b < nblocks; ++b)
	{
		const float vs = llmcpu_bf16_to_f32(rs[b]) * scale;
		for (size_t j = 0; j < 32; ++j)
		{
			y.p[b * 32 + j] = (float)qs[b * 32 + j] * vs;
		}
	}
}

void llmcpu_embed_row_q4_s(const llmcpu_tensor* table, dd_slice_f32 y, llmcpu_token token, float scale)
{
	const size_t n = y.len;
	LLMCPU_CHECK(table->type == LLMCPU_TYPE_Q4_S && (size_t)table->ne[0] == n && n % 32 == 0);
	const size_t row = embed_row_index(table, token);
	const size_t nblocks = n / 32;
	const uint8_t* qs = (const uint8_t*)table->data + row * (n / 2);
	const uint16_t* rs = q4_scales(table) + row * nblocks;
	const uint16_t* rb = q4_biases(table) + row * nblocks;
	for (size_t b = 0; b < nblocks; ++b)
	{
		const float s = llmcpu_bf16_to_f32(rs[b]) * scale;
		const float bias = llmcpu_bf16_to_f32(rb[b]) * scale;
		const uint8_t* blk = qs + b * 16;
		float* out = y.p + b * 32;
		for (size_t k = 0; k < 16; ++k)
		{
			out[k] = s * (float)(blk[k] & 0x0F) + bias;
			out[k + 16] = s * (float)(blk[k] >> 4) + bias;
		}
	}
}

/* ---- elementwise ---------------------------------------------------------------------- */

void llmcpu_add_inplace_f32(dd_slice_f32 y, dd_view_f32 b)
{
	LLMCPU_CHECK(b.len == y.len);
	for (size_t i = 0; i < y.len; ++i)
	{
		y.p[i] += b.p[i];
	}
}

void llmcpu_mul_inplace_f32(dd_slice_f32 y, dd_view_f32 s)
{
	LLMCPU_CHECK(s.len == y.len);
	for (size_t i = 0; i < y.len; ++i)
	{
		y.p[i] *= s.p[i];
	}
}

void llmcpu_softcap_f32(dd_slice_f32 y, dd_view_f32 x, float cap)
{
	LLMCPU_CHECK(x.len == y.len);
	const float inv = 1.0f / cap;
	for (size_t i = 0; i < y.len; ++i)
	{
		y.p[i] = tanhf(x.p[i] * inv) * cap;
	}
}

void llmcpu_moe_top_k(dd_view_f32 p, dd_slice_i32 idx, dd_slice_f32 w)
{
	const size_t n = p.len;
	const size_t k = idx.len;
	LLMCPU_CHECK(k > 0 && k <= n && w.len == k);

	/* k is small (8 of 128 for Gemma 4), so k passes of a linear scan beat sorting the distribution. */
	float sum = 0.0f;
	for (size_t j = 0; j < k; ++j)
	{
		int32_t best = -1;
		for (size_t e = 0; e < n; ++e)
		{
			bool taken = false;
			for (size_t q = 0; q < j && !taken; ++q)
			{
				taken = idx.p[q] == (int32_t)e;
			}
			if (!taken && (best < 0 || p.p[e] > p.p[best]))
			{
				best = (int32_t)e;
			}
		}
		idx.p[j] = best;
		w.p[j] = p.p[best];
		sum += p.p[best];
	}
	/* As llama.cpp does: never divide by less than the smallest normal FP16. */
	const float min_denom = 6.103515625e-5f;
	const float denom = sum < min_denom ? min_denom : sum;
	for (size_t j = 0; j < k; ++j)
	{
		w.p[j] /= denom;
	}
}

void llmcpu_rope_f32(dd_slice_f32 x, uint32_t n_heads, uint32_t head_dim, uint32_t n_rot, float pos, float freq_base,
                     llmcpu_rope_mode mode, dd_view_f32 freq_factors)
{
	if (n_rot == 0)
	{
		return;
	}
	LLMCPU_CHECK((n_rot & 1u) == 0);
	const uint32_t half = n_rot / 2;
	LLMCPU_CHECK(half <= LLMCPU_ROPE_MAX_HALF);
	LLMCPU_CHECK(freq_factors.len == 0 || freq_factors.len >= half);
	LLMCPU_CHECK(x.len >= (size_t)n_heads * head_dim);

	/* theta_i depends only on the lane, not the head: the cos/sin pair is shared by all heads. */
	float cs[LLMCPU_ROPE_MAX_HALF];
	float sn[LLMCPU_ROPE_MAX_HALF];
	{
		const float ratio = powf(freq_base, -2.0f / (float)n_rot);
		float inv = 1.0f;
		for (uint32_t i = 0; i < half; ++i)
		{
			float theta = pos * inv;
			if (freq_factors.len != 0)
			{
				theta /= freq_factors.p[i];
			}
			cs[i] = cosf(theta);
			sn[i] = sinf(theta);
			inv *= ratio;
		}
	}
	/* NeoX pairs lane i with lane i + n_rot/2; "normal" pairs lanes 2i and 2i + 1. */
	const uint32_t stride = (mode == LLMCPU_ROPE_NEOX) ? 1 : 2;
	const uint32_t partner = (mode == LLMCPU_ROPE_NEOX) ? half : 1;
	for (uint32_t h = 0; h < n_heads; ++h)
	{
		float* xh = x.p + (size_t)h * head_dim;
		for (uint32_t i = 0; i < half; ++i)
		{
			float* p = xh + (size_t)i * stride;
			const float a = p[0];
			const float b = p[partner];
			p[0] = cs[i] * a - sn[i] * b;
			p[partner] = sn[i] * a + cs[i] * b;
		}
	}
}

/* ---- Gated DeltaNet ---------------------------------------------------------------------- */

static void delta_net_head(const llmcpu_delta_net_batch* j, size_t hv)
{
	const size_t d_k = j->d_k, d_v = j->d_v, n_v = j->n_v, n_k = j->n_k;
	const size_t qk_dim = n_k * d_k;
	const size_t conv_dim = 2 * qk_dim + n_v * d_v;
	/* The converter orders value heads so that head hv reads key head hv mod n_k (ggml's broadcast). */
	const size_t hk = hv % n_k;
	const dd_slice_f32 S = llmcpu_slice_f32_sub(j->state, hv * d_v * d_k, d_v * d_k);
	for (size_t t = 0; t < j->n_tok; ++t)
	{
		const dd_view_f32 row = llmcpu_view_f32_sub(j->qkv, t * conv_dim, conv_dim);
		const dd_view_f32 gb = llmcpu_view_f32_sub(j->gb, t * 2 * n_v, 2 * n_v);
		const dd_view_f32 q = llmcpu_view_f32_sub(row, hk * d_k, d_k);
		const dd_view_f32 k = llmcpu_view_f32_sub(row, qk_dim + hk * d_k, d_k);
		const dd_view_f32 v = llmcpu_view_f32_sub(row, 2 * qk_dim + hv * d_v, d_v);
		const dd_slice_f32 o = llmcpu_slice_f32_sub(j->out, t * n_v * d_v + hv * d_v, d_v);
		llmcpu_delta_rule_f32(S, q, k, v, gb.p[hv], gb.p[n_v + hv], o);
	}
}

static void delta_net_task(void* arg, size_t hv, uint32_t worker)
{
	(void)worker;
	delta_net_head(arg, hv);
}

void llmcpu_delta_net_run(llmcpu_delta_net_batch job)
{
	const size_t n_tok = job.n_tok, n_k = job.n_k, n_v = job.n_v, d_k = job.d_k, d_v = job.d_v;
	LLMCPU_CHECK(n_k > 0 && n_v > 0 && d_k > 0 && d_v > 0);
	LLMCPU_CHECK(job.state.len == n_v * d_v * d_k);
	LLMCPU_CHECK(job.qkv.len >= n_tok * (2 * n_k * d_k + n_v * d_v) && job.gb.len >= n_tok * 2 * n_v);
	LLMCPU_CHECK(job.out.len >= n_tok * n_v * d_v);
	if (n_v > 1 && n_tok * job.state.len >= llmcpu_par_min_delta_floats && llmcpu_threads(job.dispatch) > 1)
	{
		llmcpu_run(job.dispatch, n_v, delta_net_task, &job);
		return;
	}
	for (size_t hv = 0; hv < n_v; ++hv)
	{
		delta_net_head(&job, hv);
	}
}
