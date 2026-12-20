/* runtime.h - what the llmcpu sources share: the host's clock and log, the dispatch of tasks, the CPU check, the
 * dtypes, tensor descriptors and sizes, and the phase profiler over a session's llmcpu_perf. Internal; the public API
 * is llmcpu.h.
 *
 * baseline.c is compiled without AVX2 and runs on any x86-64 CPU. runtime.c is compiled for AVX2 and FMA, so its
 * functions run only after the CPU gate: llmcpu_model_size(), _init() and _create() check the CPU first, and nothing
 * else reaches AVX2 code without a model. */

#ifndef LLMCPU_RUNTIME_H
#define LLMCPU_RUNTIME_H

#include "llmcpu.h"
#include "llmcpu_base.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum
{
	LLMCPU_MAX_DIMS = 4,
	/* The most tasks one split shares work over: the argmax keeps a fixed array of that many results. */
	LLMCPU_MAX_THREADS = 64
};

/* ---- the host's services and the dispatch ------------------------------------------------------------------- */

/* The host's clock in nanoseconds, or 0 when it has none. */
static inline uint64_t llmcpu_host_now(const llmcpu_host* host)
{
	return host->monotonic_ns != NULL ? host->monotonic_ns(host->ctx) : 0;
}

/* Passes message to the host's log, when it has one. The message is valid only during the call. */
static inline void llmcpu_host_log(const llmcpu_host* host, llmcpu_log_level level, dd_string message)
{
	if (host->log != NULL)
	{
		host->log(host->ctx, level, message);
	}
}

/* The tasks a split shares work over: the dispatch's width, kept between 1 and LLMCPU_MAX_THREADS. */
static inline uint32_t llmcpu_threads(const dd_dispatch* d)
{
	const uint32_t n = dd_dispatch_width(d);
	return n < (uint32_t)LLMCPU_MAX_THREADS ? n : (uint32_t)LLMCPU_MAX_THREADS;
}

/* Runs task for every index below count and returns when all have finished: one task on the calling thread, more
 * through the dispatch. A task writes only what its index owns, so the bits never depend on who ran it. */
static inline void llmcpu_run(const dd_dispatch* d, size_t count, dd_task_fn* task, void* ctx)
{
	if (count == 1)
	{
		task(ctx, 0, 0);
	}
	else if (count > 1)
	{
		dd_dispatch_run(d, count, task, ctx);
	}
}

/* ---- the CPU (fenced: cpuid_win.c, cpuid_posix.c) ----------------------------------------------------------- */

typedef struct llmcpu_cpu_features
{
	bool avx2;
	bool fma;
	bool f16c;
} llmcpu_cpu_features;

/* This CPU's features, asked of it at each call: avx2 and fma are set only where the OS saves YMM state; f16c is
 * CPUID's own bit. Built without AVX flags. */
llmcpu_cpu_features llmcpu_cpu_detect(void);

/* ---- the AVX2 halves behind the gates (model.c), which baseline.c calls once the CPU has passed -------------- */

dd_status llmcpu_model_size_avx(const llmcpu_model_config* config, dd_arena* scratch, size_t* size, dd_error* error);
dd_status llmcpu_model_init_avx(dd_slice_u8 block, const llmcpu_model_config* config, dd_arena* scratch,
                                llmcpu_model** out, dd_error* error);
dd_status llmcpu_model_create_avx(const llmcpu_model_config* config, const dd_allocator* alloc, dd_arena* scratch,
                                  llmcpu_model** out, dd_error* error);

/* ---- dtypes ------------------------------------------------------------------------------------------------- */

typedef uint16_t llmcpu_bf16_t;

typedef enum llmcpu_type
{
	LLMCPU_TYPE_F32 = 0,
	LLMCPU_TYPE_F16 = 1,
	LLMCPU_TYPE_I32 = 2,
	LLMCPU_TYPE_BF16 = 3,
	/* Q8_0 (split layout): row r of an [rows x cols] weight matrix is stored as `int8 qs[rows*cols]` followed by
	 * `bf16 scales[rows*cols/32]` in the same allocation. `tensor->data` points at `qs`; the kernel computes the scales
	 * pointer from rows*cols. Block size is 32; the quantizer fills cols-multiple-of-32 only. */
	LLMCPU_TYPE_Q8_0 = 4,
	/* Q4 (split layout): `uint8 qs[rows*cols/2]` packed nibbles, then `bf16 scales[rows*cols/32]`, then
	 * `bf16 biases[rows*cols/32]`, all in one allocation. Reconstruction is w = scale*q + bias with q an unsigned
	 * nibble in [0, 15]. Block size is 32; byte i of a block holds element i in its low nibble and element i+16 in
	 * its high nibble. */
	LLMCPU_TYPE_Q4_S = 5
} llmcpu_type;

enum
{
	LLMCPU_TYPE_COUNT = 6
};

/* bf16 holds the top 16 bits of an IEEE 754 single-precision float. */
static inline float llmcpu_bf16_to_f32(llmcpu_bf16_t v)
{
	const uint32_t u = (uint32_t)v << 16;
	float f;
	memcpy(&f, &u, sizeof f);
	return f;
}

/* Rounds to nearest, ties to even. */
static inline llmcpu_bf16_t llmcpu_f32_to_bf16(float f)
{
	uint32_t u;
	uint32_t rounding_bias;
	memcpy(&u, &f, sizeof u);
	rounding_bias = UINT32_C(0x7fff) + ((u >> 16) & 1u);
	return (llmcpu_bf16_t)((u + rounding_bias) >> 16);
}

/* Converts the src.len bf16 values of src to floats at the start of dst, which holds at least as many. */
void llmcpu_bf16_to_f32_row(dd_view_u16 src, dd_slice_f32 dst);

/* ---- tensor descriptors and sizes (runtime.c) --------------------------------------------------------------- */

/* A JIT kernel as a generic function pointer; call sites cast it to the builder's typed signature. */
typedef void (*llmcpu_kernel_fn)(void);

typedef enum llmcpu_kernel_slot
{
	LLMCPU_KERNEL_ROW = 0,  /* one row of a matrix-vector product */
	LLMCPU_KERNEL_ROW4 = 1, /* four rows at once */
	LLMCPU_KERNEL_TOK3 = 2  /* a three-token batch */
} llmcpu_kernel_slot;

enum
{
	LLMCPU_KERNEL_SLOTS = 3 /* the kernel slots of a weight: one for each family the JIT builds for it */
};

/* A weight's descriptor, held in the model's block. `data` points into the GGUF mapping or into the decoded weights in
 * the model's block. The loader fills `kernel` once, NULL where a slot does not apply; nothing looks a kernel up at
 * call time. */
typedef struct llmcpu_tensor
{
	llmcpu_type type;
	int32_t n_dims;
	int32_t ne[LLMCPU_MAX_DIMS]; /* shape (ne[0] = fastest-varying) */
	size_t nb[LLMCPU_MAX_DIMS];  /* strides in bytes */
	const void* data;            /* frozen: never written once the loader has filled it */
	llmcpu_kernel_fn kernel[LLMCPU_KERNEL_SLOTS];
} llmcpu_tensor;

/* Bytes per storage block: 34 for Q8_0's 32 elements, 2 for BF16, ... Traps on a type out of range, so a loader checks
 * a file's type before it sizes a tensor. */
size_t llmcpu_type_size(llmcpu_type t);

/* The bytes the tensor's elements take in storage. */
size_t llmcpu_nbytes(const llmcpu_tensor* t);

/* The number of elements: the product of ne[]. */
int64_t llmcpu_nelements(const llmcpu_tensor* t);

/* ---- the phase profiler (runtime.c) ------------------------------------------------------------------------- */

/* A timed scope is `t = llmcpu_perf_begin(perf, host)`, the work, then `llmcpu_perf_end(perf, host, phase, t, bytes)`,
 * where `bytes` is the traffic the scope is credited with for the report's GB/s column. perf is the session's profile,
 * or null when it keeps none; every function takes null and does nothing. Scopes of one phase must not overlap; a scope
 * may contain scopes of other phases, and then its time includes theirs. A profile belongs to one session, which runs
 * on one thread at a time: scopes are opened and closed on the session's own thread, never in a task. */

/* The host's clock while perf records, else 0. */
uint64_t llmcpu_perf_begin(const llmcpu_perf* perf, const llmcpu_host* host);

/* Adds the time since start_ns and bytes to the phase while perf records. A start of 0 records nothing. */
void llmcpu_perf_end(llmcpu_perf* perf, const llmcpu_host* host, llmcpu_perf_phase phase, uint64_t start_ns,
                     uint64_t bytes);

/* Stops recording until the matching llmcpu_perf_resume(); pauses nest. A scope begun or ended while paused records
 * nothing. The MTP drafter pauses the layers of each draft step, which is recorded whole as LLMCPU_PERF_DRAFT. */
void llmcpu_perf_pause(llmcpu_perf* perf);
void llmcpu_perf_resume(llmcpu_perf* perf);

#endif
