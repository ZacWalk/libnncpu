/* jit_ops.h - the kernel builders. Internal.
 *
 * Each builder emits one kernel, shaped by its arguments, with the emitters of emitter_x64.h and emitter_avx2.h into
 * the code slice of an emitter the caller has initialised, which must be empty. Reads: its arguments. Writes: only the
 * emitter's bytes. It checks its shape first and returns DD_INVALID_ARGUMENT for one a kernel cannot take, and
 * DD_LIMIT when the code does not fit the slice. Kernels follow the Win64 convention (jit_kernel.h),
 * make no calls, and are called through the typedefs below, one per family: nn_ops casts a kernel to the typedef of
 * its family and calls it directly.
 */

#ifndef LLMCPU_JIT_OPS_H
#define LLMCPU_JIT_OPS_H

#include "emitter_x64.h"
#include "llmcpu.h"

#include <stddef.h>
#include <stdint.h>

/* The largest rows or cols a kernel is built for: every 32-bit immediate and displacement it encodes, scaled by the
 * shape, then fits in an int32. A tensor dimension above it is not supported. */
enum
{
	LLMCPU_JIT_MAX_DIM = INT32_MAX / 8
};

typedef float (*llmcpu_dot_f32_fn)(const float* a, const float* b, size_t n);
typedef void (*llmcpu_gemv_f32_fn)(const float* W, const float* x, float* y);
typedef void (*llmcpu_gemv_bf16w_f32x_fn)(const uint16_t* W, const float* x, float* y);
typedef void (*llmcpu_gemv_q8_0_1row_fn)(const int8_t* qs, const float* x, float* y_out, const uint16_t* scales);
typedef void (*llmcpu_gemv_q8_0_3tok_fn)(const int8_t* qs, const float* const* xs, float* const* ys,
                                         const uint16_t* scales);
typedef void (*llmcpu_gemv_q4_s_1row_fn)(const uint8_t* qs, const float* x, float* y_out, const uint16_t* scales);
typedef void (*llmcpu_gemv_q4_s_3tok_fn)(const uint8_t* qs, const float* const* xs, float* const* ys,
                                         const uint16_t* scales);

/* Dot product of two float arrays of n elements; n is a run-time argument, a multiple of 8. */
dd_status llmcpu_build_dot_f32(llmcpu_x64_emitter* e, dd_error* error);
/* y[r] = sum_k W[r*cols + k] * x[k], rows and cols baked; cols a multiple of 8. */
dd_status llmcpu_build_gemv_f32(llmcpu_x64_emitter* e, uint32_t rows, uint32_t cols, dd_error* error);
/* BF16 weights, FP32 x and y, rows and cols baked; cols a multiple of 8. */
dd_status llmcpu_build_gemv_bf16w_f32x(llmcpu_x64_emitter* e, uint32_t rows, uint32_t cols, dd_error* error);
/* The same computation, four rows per step: rows a multiple of 4, cols a multiple of 8. */
dd_status llmcpu_build_gemv_bf16w_f32x_4row(llmcpu_x64_emitter* e, uint32_t rows, uint32_t cols, dd_error* error);
/* One row of Q8_0 weights: the caller walks the rows; cols a multiple of 32. */
dd_status llmcpu_build_gemv_q8_0_f32x_1row(llmcpu_x64_emitter* e, uint32_t cols, dd_error* error);
/* One row of Q4_S weights: the caller walks the rows; cols a multiple of 32. */
dd_status llmcpu_build_gemv_q4_s_f32x_1row(llmcpu_x64_emitter* e, uint32_t cols, dd_error* error);
/* One row of Q8_0 weights against three tokens; each token's bits equal the 1-row kernel's. */
dd_status llmcpu_build_gemv_q8_0_f32x_3tok(llmcpu_x64_emitter* e, uint32_t cols, dd_error* error);
/* One row of Q4_S weights against three tokens; each token's bits equal the 1-row kernel's. */
dd_status llmcpu_build_gemv_q4_s_f32x_3tok(llmcpu_x64_emitter* e, uint32_t cols, dd_error* error);

#endif
