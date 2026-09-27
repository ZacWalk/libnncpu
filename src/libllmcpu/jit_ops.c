/* jit_ops.c - the kernel builders: each emits one shape-specialised kernel with the emitters. Fenced (JIT). The bytes
 * these emit are the kernels' ABI, so the sequence of instructions, and each emitter call's position in it, is kept
 * as it was: a change in order is a change in the arithmetic. */

#include "jit_ops.h"

#include "emitter_avx2.h"
#include "emitter_x64.h"
#include "llmcpu_base.h"
#include "runtime.h"

static bool jit_dim_ok(uint32_t value, uint32_t step)
{
	return value >= step && value <= LLMCPU_JIT_MAX_DIM && value % step == 0;
}

/* A builder's last step: the code must have fitted the slice it was given. */
static dd_status jit_done(const llmcpu_x64_emitter* e, dd_error* error)
{
	if (!e->overflow)
	{
		return DD_OK;
	}
	return dd_fail(error, DD_LIMIT, (dd_string)DD_STR("kernel code does not fit its code slice"));
}

/* =====================================================================
 * dot_f32(const float* a, const float* b, size_t n)
 *   rcx=a  rdx=b  r8=n  -> xmm0
 *   ymm0 = accumulator, ymm1 = load. rax = i.
 * ===================================================================== */
dd_status llmcpu_build_dot_f32(llmcpu_x64_emitter* e, dd_error* error)
{
	llmcpu_x64_emit_win64_arg_shuffle(e, 3); /* (a, b, n) */

	llmcpu_x64_xor_r32_r32(e, LLMCPU_GPR_RAX, LLMCPU_GPR_RAX);
	llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM0);

	const size_t loop_start = llmcpu_x64_emitter_len(e);

	llmcpu_avx2_vmovups_ymm_load_basex4(e, LLMCPU_YMM1, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX);
	llmcpu_avx2_vfmadd231ps_ymm_mem_basex4(e, LLMCPU_YMM0, LLMCPU_YMM1, LLMCPU_GPR_RDX, LLMCPU_GPR_RAX);
	llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RAX, 8);
	llmcpu_x64_cmp_r64_r64(e, LLMCPU_GPR_RAX, LLMCPU_GPR_R8);
	llmcpu_x64_jl_back(e, loop_start);

	llmcpu_avx2_vextractf128_xmm_ymm(e, LLMCPU_YMM1, LLMCPU_YMM0, 1);
	llmcpu_avx2_vaddps_xmm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM1);
	llmcpu_avx2_vhaddps_xmm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM0);
	llmcpu_avx2_vhaddps_xmm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM0);

	llmcpu_avx2_vzeroupper(e);
	llmcpu_x64_ret(e);
	return jit_done(e, error);
}

/* =====================================================================
 * gemv_f32(W, x, y)   — rows and cols baked.
 *   rcx=W  rdx=x  r8=y
 *
 * Internal register usage (low-8 only):
 *   rcx -> advancing W row pointer
 *   rdx -> x (constant)
 *   rsi -> y base (saved/restored — was r8)
 *   rdi -> row counter
 *   rax -> inner column counter
 *   ymm0 = accumulator, ymm1 = load
 *
 * Stack: 2 push_r64 = 16 bytes => realigns to 16 (entry was 8 mod 16
 * after the call). No further sub rsp needed; we make no calls.
 * ===================================================================== */
dd_status llmcpu_build_gemv_f32(llmcpu_x64_emitter* e, uint32_t rows, uint32_t cols, dd_error* error)
{
	if (!jit_dim_ok(rows, 1) || !jit_dim_ok(cols, 8))
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("gemv: rows 1 or more, cols a multiple of 8, within the JIT limit"));
	}

	/* Inner-loop displacement uses rel8: distance must fit in -128. At our current size (~12 bytes), this holds for all
	 * realistic cols. */
	llmcpu_x64_emit_win64_arg_shuffle(e, 3); /* (W, x, y) */

	/* prologue */
	llmcpu_x64_push_r64(e, LLMCPU_GPR_RSI);
	llmcpu_x64_push_r64(e, LLMCPU_GPR_RDI);
	llmcpu_x64_mov_r64_r64_srcext_ok(e, LLMCPU_GPR_RSI, LLMCPU_GPR_R8); /* rsi = y */
	llmcpu_x64_xor_r32_r32(e, LLMCPU_GPR_RDI, LLMCPU_GPR_RDI);          /* row = 0 */

	const int32_t col_bytes_per_row = (int32_t)(cols * 4);

	/* row_loop: */
	const size_t row_loop = llmcpu_x64_emitter_len(e);

	llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM0);
	llmcpu_x64_xor_r32_r32(e, LLMCPU_GPR_RAX, LLMCPU_GPR_RAX); /* i = 0 */

	/* col_loop: */
	const size_t col_loop = llmcpu_x64_emitter_len(e);
	llmcpu_avx2_vmovups_ymm_load_basex4(e, LLMCPU_YMM1, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX);
	llmcpu_avx2_vfmadd231ps_ymm_mem_basex4(e, LLMCPU_YMM0, LLMCPU_YMM1, LLMCPU_GPR_RDX, LLMCPU_GPR_RAX);
	llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RAX, 8);
	llmcpu_x64_cmp_r64_imm32(e, LLMCPU_GPR_RAX, (int32_t)cols);
	llmcpu_x64_jl_back(e, col_loop);

	/* horizontal reduce ymm0 -> xmm0[0] */
	llmcpu_avx2_vextractf128_xmm_ymm(e, LLMCPU_YMM1, LLMCPU_YMM0, 1);
	llmcpu_avx2_vaddps_xmm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM1);
	llmcpu_avx2_vhaddps_xmm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM0);
	llmcpu_avx2_vhaddps_xmm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM0);

	/* y[row] = xmm0[0] */
	llmcpu_avx2_vmovss_store_basex4(e, LLMCPU_GPR_RSI, LLMCPU_GPR_RDI, LLMCPU_YMM0);

	/* W += cols*4   ;   row += 1 */
	llmcpu_x64_add_r64_imm32(e, LLMCPU_GPR_RCX, col_bytes_per_row);
	llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RDI, 1);
	llmcpu_x64_cmp_r64_imm32(e, LLMCPU_GPR_RDI, (int32_t)rows);
	llmcpu_x64_jl_back(e, row_loop);

	/* epilogue */
	llmcpu_avx2_vzeroupper(e);
	llmcpu_x64_pop_r64(e, LLMCPU_GPR_RDI);
	llmcpu_x64_pop_r64(e, LLMCPU_GPR_RSI);
	llmcpu_x64_ret(e);
	return jit_done(e, error);
}

/* =====================================================================
 * gemv_bf16w_f32x(W, x, y)   — rows and cols baked.
 *   rcx=W (bf16)  rdx=x (fp32)  r8=y (fp32)
 *
 * Internal register usage (low-8 only):
 *   rcx -> advancing W row pointer (BF16, advances by cols*2 per row)
 *   rdx -> x (constant)
 *   rsi -> y base (saved/restored — was r8)
 *   rdi -> row counter
 *   rax -> inner column counter (advances by 8 or 32)
 *   ymm0..ymm3 = accumulators (4 when cols%32==0, else just ymm0)
 *   ymm4 = w (fp32), ymm5 = x load
 *
 * BF16 -> F32 is a free shift:
 *   vpmovzxwd ymm, [m128]   ; 8 u16 -> 8 u32 (zero-ext)
 *   vpslld    ymm, ymm, 16  ; bf16 bits -> high half of f32
 *
 * Stack: 2 push_r64 = 16 bytes => realigns to 16 (entry was 8 mod 16
 * after the call). No further sub rsp needed; we make no calls.
 * ===================================================================== */
dd_status llmcpu_build_gemv_bf16w_f32x(llmcpu_x64_emitter* e, uint32_t rows, uint32_t cols, dd_error* error)
{
	if (!jit_dim_ok(rows, 1) || !jit_dim_ok(cols, 8))
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("bf16 gemv: rows 1 or more, cols a multiple of 8, within the JIT limit"));
	}

	const bool unroll4 = (cols % 32) == 0;

	llmcpu_x64_emit_win64_arg_shuffle(e, 3); /* (W, x, y) */

	llmcpu_x64_push_r64(e, LLMCPU_GPR_RSI);
	llmcpu_x64_push_r64(e, LLMCPU_GPR_RDI);
	llmcpu_x64_mov_r64_r64_srcext_ok(e, LLMCPU_GPR_RSI, LLMCPU_GPR_R8); /* rsi = y */
	llmcpu_x64_xor_r32_r32(e, LLMCPU_GPR_RDI, LLMCPU_GPR_RDI);          /* row = 0 */

	const int32_t row_bytes = (int32_t)(cols * 2); /* BF16 row stride */

	const size_t row_loop = llmcpu_x64_emitter_len(e);

	llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM0);
	if (unroll4)
	{
		llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM1, LLMCPU_YMM1, LLMCPU_YMM1);
		llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM2, LLMCPU_YMM2, LLMCPU_YMM2);
		llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM3, LLMCPU_YMM3, LLMCPU_YMM3);
	}
	llmcpu_x64_xor_r32_r32(e, LLMCPU_GPR_RAX, LLMCPU_GPR_RAX); /* i = 0 */

	const size_t col_loop = llmcpu_x64_emitter_len(e);
	if (unroll4)
	{
		llmcpu_avx2_vpmovzxwd_ymm_load_basex2(e, LLMCPU_YMM4, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX);
		llmcpu_avx2_vpslld_ymm_imm8(e, LLMCPU_YMM4, LLMCPU_YMM4, 16);
		llmcpu_avx2_vmovups_ymm_load_basex4(e, LLMCPU_YMM5, LLMCPU_GPR_RDX, LLMCPU_GPR_RAX);
		llmcpu_avx2_vfmadd231ps_ymm_ymm_ymm(e, LLMCPU_YMM0, LLMCPU_YMM4, LLMCPU_YMM5);

		llmcpu_avx2_vpmovzxwd_ymm_load_basex2_disp8(e, LLMCPU_YMM4, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX, 16);
		llmcpu_avx2_vpslld_ymm_imm8(e, LLMCPU_YMM4, LLMCPU_YMM4, 16);
		llmcpu_avx2_vmovups_ymm_load_basex4_disp8(e, LLMCPU_YMM5, LLMCPU_GPR_RDX, LLMCPU_GPR_RAX, 32);
		llmcpu_avx2_vfmadd231ps_ymm_ymm_ymm(e, LLMCPU_YMM1, LLMCPU_YMM4, LLMCPU_YMM5);

		llmcpu_avx2_vpmovzxwd_ymm_load_basex2_disp8(e, LLMCPU_YMM4, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX, 32);
		llmcpu_avx2_vpslld_ymm_imm8(e, LLMCPU_YMM4, LLMCPU_YMM4, 16);
		llmcpu_avx2_vmovups_ymm_load_basex4_disp8(e, LLMCPU_YMM5, LLMCPU_GPR_RDX, LLMCPU_GPR_RAX, 64);
		llmcpu_avx2_vfmadd231ps_ymm_ymm_ymm(e, LLMCPU_YMM2, LLMCPU_YMM4, LLMCPU_YMM5);

		llmcpu_avx2_vpmovzxwd_ymm_load_basex2_disp8(e, LLMCPU_YMM4, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX, 48);
		llmcpu_avx2_vpslld_ymm_imm8(e, LLMCPU_YMM4, LLMCPU_YMM4, 16);
		llmcpu_avx2_vmovups_ymm_load_basex4_disp8(e, LLMCPU_YMM5, LLMCPU_GPR_RDX, LLMCPU_GPR_RAX, 96);
		llmcpu_avx2_vfmadd231ps_ymm_ymm_ymm(e, LLMCPU_YMM3, LLMCPU_YMM4, LLMCPU_YMM5);

		llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RAX, 32);
	}
	else
	{
		llmcpu_avx2_vpmovzxwd_ymm_load_basex2(e, LLMCPU_YMM4, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX);
		llmcpu_avx2_vpslld_ymm_imm8(e, LLMCPU_YMM4, LLMCPU_YMM4, 16);
		llmcpu_avx2_vmovups_ymm_load_basex4(e, LLMCPU_YMM5, LLMCPU_GPR_RDX, LLMCPU_GPR_RAX);
		llmcpu_avx2_vfmadd231ps_ymm_ymm_ymm(e, LLMCPU_YMM0, LLMCPU_YMM4, LLMCPU_YMM5);
		llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RAX, 8);
	}
	llmcpu_x64_cmp_r64_imm32(e, LLMCPU_GPR_RAX, (int32_t)cols);
	llmcpu_x64_jl_back(e, col_loop);

	if (unroll4)
	{
		llmcpu_avx2_vaddps_ymm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM1);
		llmcpu_avx2_vaddps_ymm(e, LLMCPU_YMM2, LLMCPU_YMM2, LLMCPU_YMM3);
		llmcpu_avx2_vaddps_ymm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM2);
	}

	llmcpu_avx2_vextractf128_xmm_ymm(e, LLMCPU_YMM1, LLMCPU_YMM0, 1);
	llmcpu_avx2_vaddps_xmm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM1);
	llmcpu_avx2_vhaddps_xmm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM0);
	llmcpu_avx2_vhaddps_xmm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM0);

	llmcpu_avx2_vmovss_store_basex4(e, LLMCPU_GPR_RSI, LLMCPU_GPR_RDI, LLMCPU_YMM0);

	llmcpu_x64_add_r64_imm32(e, LLMCPU_GPR_RCX, row_bytes);
	llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RDI, 1);
	llmcpu_x64_cmp_r64_imm32(e, LLMCPU_GPR_RDI, (int32_t)rows);
	{
		/* The row loop is always a rel32 jump: its distance is not known until the loop is emitted. */
		const ptrdiff_t after_jl = (ptrdiff_t)llmcpu_x64_emitter_len(e) + 6;
		const ptrdiff_t disp = (ptrdiff_t)row_loop - after_jl;
		llmcpu_x64_jl_rel32(e, (int32_t)disp);
	}

	llmcpu_avx2_vzeroupper(e);
	llmcpu_x64_pop_r64(e, LLMCPU_GPR_RDI);
	llmcpu_x64_pop_r64(e, LLMCPU_GPR_RSI);
	llmcpu_x64_ret(e);
	return jit_done(e, error);
}

/* =====================================================================
 * gemv_bf16w_f32x_4row(W, x, y)   — rows and cols baked. 4 rows / iter.
 *   rcx=W (bf16)  rdx=x (fp32)  r8=y (fp32)
 *
 * Inner-loop body (one 8-col tile per iter):
 *   ymm4   = vmovups   [rdx + rax*4]                ; x[k..k+7]
 *   ymm5   = vpmovzxwd [rcx + rax*2 + 0*RB] ; vpslld 16 ; vfmadd y0,y5,y4
 *   ymm5   = vpmovzxwd [rcx + rax*2 + 1*RB] ; vpslld 16 ; vfmadd y1,y5,y4
 *   ymm5   = vpmovzxwd [rcx + rax*2 + 2*RB] ; vpslld 16 ; vfmadd y2,y5,y4
 *   ymm5   = vpmovzxwd [rcx + rax*2 + 3*RB] ; vpslld 16 ; vfmadd y3,y5,y4
 *   add rax, 8 ; cmp rax, cols ; jl
 *
 * Tail reduction (4 ymms -> 4 contiguous floats):
 *   y0 = vhaddps_ymm(y0, y1)       ; per-lane: (a01,a23,b01,b23) x 2
 *   y2 = vhaddps_ymm(y2, y3)
 *   y0 = vhaddps_ymm(y0, y2)       ; per-lane: (a,b,c,d) x 2
 *   x1 = vextractf128 y0, 1
 *   x0 = vaddps_xmm(x0, x1)        ; [sum_a, sum_b, sum_c, sum_d]
 *   vmovups [rsi + rdi*4], xmm0    ; 16-byte store
 *
 * Then: add rcx, 4*RB ; add rdi, 4 ; cmp rdi, rows ; jl
 *
 * Stack: 2 push_r64 = 16 bytes. No additional sub rsp.
 * ===================================================================== */
dd_status llmcpu_build_gemv_bf16w_f32x_4row(llmcpu_x64_emitter* e, uint32_t rows, uint32_t cols, dd_error* error)
{
	if (!jit_dim_ok(rows, 4) || !jit_dim_ok(cols, 8))
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR(
						   "bf16 4-row: rows a multiple of 4, cols a multiple of 8, within the JIT limit"));
	}

	const int32_t row_bytes = (int32_t)(cols * 2); /* BF16 row stride */

	llmcpu_x64_emit_win64_arg_shuffle(e, 3); /* (W, x, y) */

	llmcpu_x64_push_r64(e, LLMCPU_GPR_RSI);
	llmcpu_x64_push_r64(e, LLMCPU_GPR_RDI);
	llmcpu_x64_mov_r64_r64_srcext_ok(e, LLMCPU_GPR_RSI, LLMCPU_GPR_R8); /* rsi = y */
	llmcpu_x64_xor_r32_r32(e, LLMCPU_GPR_RDI, LLMCPU_GPR_RDI);          /* row_group = 0 */

	const size_t row_loop = llmcpu_x64_emitter_len(e);

	llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM0);
	llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM1, LLMCPU_YMM1, LLMCPU_YMM1);
	llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM2, LLMCPU_YMM2, LLMCPU_YMM2);
	llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM3, LLMCPU_YMM3, LLMCPU_YMM3);
	llmcpu_x64_xor_r32_r32(e, LLMCPU_GPR_RAX, LLMCPU_GPR_RAX); /* i = 0 */

	const size_t col_loop = llmcpu_x64_emitter_len(e);

	/* x tile (shared across all 4 row FMAs) */
	llmcpu_avx2_vmovups_ymm_load_basex4(e, LLMCPU_YMM4, LLMCPU_GPR_RDX, LLMCPU_GPR_RAX);

	/* Row 0: offset 0 from rcx (no displacement form). */
	llmcpu_avx2_vpmovzxwd_ymm_load_basex2(e, LLMCPU_YMM5, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX);
	llmcpu_avx2_vpslld_ymm_imm8(e, LLMCPU_YMM5, LLMCPU_YMM5, 16);
	llmcpu_avx2_vfmadd231ps_ymm_ymm_ymm(e, LLMCPU_YMM0, LLMCPU_YMM5, LLMCPU_YMM4);

	/* Rows 1..3: disp32 (row_bytes can be > 127, e.g. 4096 for cols=2048). */
	llmcpu_avx2_vpmovzxwd_ymm_load_basex2_disp32(e, LLMCPU_YMM5, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX, row_bytes);
	llmcpu_avx2_vpslld_ymm_imm8(e, LLMCPU_YMM5, LLMCPU_YMM5, 16);
	llmcpu_avx2_vfmadd231ps_ymm_ymm_ymm(e, LLMCPU_YMM1, LLMCPU_YMM5, LLMCPU_YMM4);

	llmcpu_avx2_vpmovzxwd_ymm_load_basex2_disp32(e, LLMCPU_YMM5, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX, row_bytes * 2);
	llmcpu_avx2_vpslld_ymm_imm8(e, LLMCPU_YMM5, LLMCPU_YMM5, 16);
	llmcpu_avx2_vfmadd231ps_ymm_ymm_ymm(e, LLMCPU_YMM2, LLMCPU_YMM5, LLMCPU_YMM4);

	llmcpu_avx2_vpmovzxwd_ymm_load_basex2_disp32(e, LLMCPU_YMM5, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX, row_bytes * 3);
	llmcpu_avx2_vpslld_ymm_imm8(e, LLMCPU_YMM5, LLMCPU_YMM5, 16);
	llmcpu_avx2_vfmadd231ps_ymm_ymm_ymm(e, LLMCPU_YMM3, LLMCPU_YMM5, LLMCPU_YMM4);

	llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RAX, 8);
	llmcpu_x64_cmp_r64_imm32(e, LLMCPU_GPR_RAX, (int32_t)cols);
	llmcpu_x64_jl_back(e, col_loop);

	/* Reduce 4 ymm partial sums into 4 contiguous floats in xmm0. */
	llmcpu_avx2_vhaddps_ymm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM1);
	llmcpu_avx2_vhaddps_ymm(e, LLMCPU_YMM2, LLMCPU_YMM2, LLMCPU_YMM3);
	llmcpu_avx2_vhaddps_ymm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM2);
	llmcpu_avx2_vextractf128_xmm_ymm(e, LLMCPU_YMM1, LLMCPU_YMM0, 1);
	llmcpu_avx2_vaddps_xmm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM1);

	/* Store 4 floats at y[rdi .. rdi+3]. */
	llmcpu_avx2_vmovups_xmm_store_basex4(e, LLMCPU_GPR_RSI, LLMCPU_GPR_RDI, LLMCPU_YMM0);

	/* Advance to next row-group of 4. */
	llmcpu_x64_add_r64_imm32(e, LLMCPU_GPR_RCX, row_bytes * 4);
	llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RDI, 4);
	llmcpu_x64_cmp_r64_imm32(e, LLMCPU_GPR_RDI, (int32_t)rows);
	{
		/* The row loop is always a rel32 jump: its distance is not known until the loop is emitted. */
		const ptrdiff_t after_jl = (ptrdiff_t)llmcpu_x64_emitter_len(e) + 6;
		const ptrdiff_t disp = (ptrdiff_t)row_loop - after_jl;
		llmcpu_x64_jl_rel32(e, (int32_t)disp);
	}

	llmcpu_avx2_vzeroupper(e);
	llmcpu_x64_pop_r64(e, LLMCPU_GPR_RDI);
	llmcpu_x64_pop_r64(e, LLMCPU_GPR_RSI);
	llmcpu_x64_ret(e);
	return jit_done(e, error);
}
