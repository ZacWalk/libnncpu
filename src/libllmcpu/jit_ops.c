/* jit_ops.c - the kernel builders: each emits one shape-specialised kernel with the emitters. Fenced (JIT). The bytes
 * these emit are the kernels' ABI, so the sequence of instructions, and each emitter call's position in it, is kept
 * as it was: a change in order is a change in the arithmetic. */

#include "jit_ops.h"

#include "emitter_avx2.h"
#include "emitter_x64.h"
#include "llmcpu_base.h"
#include "runtime.h"

/* The three-token kernels take three tokens; their register plan below assumes it. */
enum
{
	LLMCPU_JIT_TOKENS = 3
};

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

/* =====================================================================
 * gemv_q8_0_f32x_1row(qs, x, y_out, scales)   — single-row Q8_0 dot.
 *   rcx=qs (int8 row, length cols)
 *   rdx=x  (fp32, length cols)
 *   r8 =y_out (one fp32 scalar)
 *   r9 =scales (bf16, length cols/32, one per Q8_0 block)
 *
 * Writes *y_out = sum over blocks b of  scales[b] * sum_{k in b} qs[k] * x[k]
 *
 * Per-block inner-loop body (32 cols, 4 unrolled 8-col FMA steps):
 *   vpbroadcastw y3, [rdi] ; vpslld y3,y3,16   ; bf16 block scale -> 8x f32
 *   for k in 0,8,16,24:
 *     vmovups   y1, [rdx + rax*4 + k*4]    ; x[rax+k..rax+k+7]
 *     vpmovsxbd y2, [rcx + rax + k]        ; 8 i8 -> 8 i32
 *     vcvtdq2ps y2, y2                     ; -> 8 f32
 *     vmulps    y2, y2, y3                 ; * scale
 *     vfmadd231ps y0, y2, y1               ; acc += scaled_q * x
 *   add rax, 32 ; add rdi, 2 ; cmp rax, cols ; jl
 *
 * We pre-multiply qs by the scale and FMA with x (rather than FMA qs*x
 * then mul-add scale at the end of the block) because that keeps a
 * single ymm accumulator and avoids needing 4 partial sums per block.
 * The extra vmulps per inner step is negligible — decode is BW bound.
 * ===================================================================== */
dd_status llmcpu_build_gemv_q8_0_f32x_1row(llmcpu_x64_emitter* e, uint32_t cols, dd_error* error)
{
	if (!jit_dim_ok(cols, 32))
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("Q8_0 gemv: cols a multiple of 32, within the JIT limit"));
	}

	llmcpu_x64_emit_win64_arg_shuffle(e, 4); /* (qs, x, y_out, scales) */

	llmcpu_x64_push_r64(e, LLMCPU_GPR_RSI);
	llmcpu_x64_push_r64(e, LLMCPU_GPR_RDI);
	llmcpu_x64_mov_r64_r64_srcext_ok(e, LLMCPU_GPR_RSI, LLMCPU_GPR_R8); /* rsi = y_out */
	llmcpu_x64_mov_r64_r64_srcext_ok(e, LLMCPU_GPR_RDI, LLMCPU_GPR_R9); /* rdi = scales */

	/* Four independent accumulators (y0..y3): a single one would serialise
	 * four 4-cycle FMAs per block and leave a thread latency-bound well
	 * below what memory can feed. y4 = scale, y5 = weight scratch; x is a
	 * memory operand on the FMA rather than a separate load. */
	llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM0);
	llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM1, LLMCPU_YMM1, LLMCPU_YMM1);
	llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM2, LLMCPU_YMM2, LLMCPU_YMM2);
	llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM3, LLMCPU_YMM3, LLMCPU_YMM3);
	llmcpu_x64_xor_r32_r32(e, LLMCPU_GPR_RAX, LLMCPU_GPR_RAX); /* rax = col index */

	const size_t block_loop = llmcpu_x64_emitter_len(e);

	llmcpu_avx2_vpbroadcastw_ymm_load_base(e, LLMCPU_YMM4, LLMCPU_GPR_RDI);
	llmcpu_avx2_vpslld_ymm_imm8(e, LLMCPU_YMM4, LLMCPU_YMM4, 16);

	llmcpu_avx2_vpmovsxbd_ymm_load_basex1(e, LLMCPU_YMM5, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX);
	llmcpu_avx2_vcvtdq2ps_ymm_ymm(e, LLMCPU_YMM5, LLMCPU_YMM5);
	llmcpu_avx2_vmulps_ymm_ymm_ymm(e, LLMCPU_YMM5, LLMCPU_YMM5, LLMCPU_YMM4);
	llmcpu_avx2_vfmadd231ps_ymm_mem_basex4(e, LLMCPU_YMM0, LLMCPU_YMM5, LLMCPU_GPR_RDX, LLMCPU_GPR_RAX);

	llmcpu_avx2_vpmovsxbd_ymm_load_basex1_disp8(e, LLMCPU_YMM5, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX, 8);
	llmcpu_avx2_vcvtdq2ps_ymm_ymm(e, LLMCPU_YMM5, LLMCPU_YMM5);
	llmcpu_avx2_vmulps_ymm_ymm_ymm(e, LLMCPU_YMM5, LLMCPU_YMM5, LLMCPU_YMM4);
	llmcpu_avx2_vfmadd231ps_ymm_mem_basex4_disp8(e, LLMCPU_YMM1, LLMCPU_YMM5, LLMCPU_GPR_RDX, LLMCPU_GPR_RAX, 32);

	llmcpu_avx2_vpmovsxbd_ymm_load_basex1_disp8(e, LLMCPU_YMM5, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX, 16);
	llmcpu_avx2_vcvtdq2ps_ymm_ymm(e, LLMCPU_YMM5, LLMCPU_YMM5);
	llmcpu_avx2_vmulps_ymm_ymm_ymm(e, LLMCPU_YMM5, LLMCPU_YMM5, LLMCPU_YMM4);
	llmcpu_avx2_vfmadd231ps_ymm_mem_basex4_disp8(e, LLMCPU_YMM2, LLMCPU_YMM5, LLMCPU_GPR_RDX, LLMCPU_GPR_RAX, 64);

	llmcpu_avx2_vpmovsxbd_ymm_load_basex1_disp8(e, LLMCPU_YMM5, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX, 24);
	llmcpu_avx2_vcvtdq2ps_ymm_ymm(e, LLMCPU_YMM5, LLMCPU_YMM5);
	llmcpu_avx2_vmulps_ymm_ymm_ymm(e, LLMCPU_YMM5, LLMCPU_YMM5, LLMCPU_YMM4);
	llmcpu_avx2_vfmadd231ps_ymm_mem_basex4_disp8(e, LLMCPU_YMM3, LLMCPU_YMM5, LLMCPU_GPR_RDX, LLMCPU_GPR_RAX, 96);

	llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RAX, 32);
	llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RDI, 2);
	llmcpu_x64_cmp_r64_imm32(e, LLMCPU_GPR_RAX, (int32_t)cols);
	llmcpu_x64_jl_back(e, block_loop);

	llmcpu_avx2_vaddps_ymm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM1);
	llmcpu_avx2_vaddps_ymm(e, LLMCPU_YMM2, LLMCPU_YMM2, LLMCPU_YMM3);
	llmcpu_avx2_vaddps_ymm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM2);

	llmcpu_avx2_vextractf128_xmm_ymm(e, LLMCPU_YMM1, LLMCPU_YMM0, 1);
	llmcpu_avx2_vaddps_xmm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM1);
	llmcpu_avx2_vhaddps_xmm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM0);
	llmcpu_avx2_vhaddps_xmm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM0);

	/* rdi no longer needed for scales — reuse as zero index for the
	 * existing SIB-form vmovss store: vmovss [rsi + rdi*4], xmm0. */
	llmcpu_x64_xor_r32_r32(e, LLMCPU_GPR_RDI, LLMCPU_GPR_RDI);
	llmcpu_avx2_vmovss_store_basex4(e, LLMCPU_GPR_RSI, LLMCPU_GPR_RDI, LLMCPU_YMM0);

	llmcpu_avx2_vzeroupper(e);
	llmcpu_x64_pop_r64(e, LLMCPU_GPR_RDI);
	llmcpu_x64_pop_r64(e, LLMCPU_GPR_RSI);
	llmcpu_x64_ret(e);
	return jit_done(e, error);
}

/* =====================================================================
 * gemv_q4_s_1row(qs, x, y_out, scales)   — single-row 4-bit dot.
 *   rcx=qs (packed nibbles, cols/2 bytes)
 *   rdx=x  (fp32, cols floats)
 *   r8 =y_out (one fp32 scalar)
 *   r9 =scales (bf16, cols/32, one per block)
 *
 * Writes *y_out = sum over blocks b of  scales[b] * sum_{k in b} q[k]*x[k],
 * with q the unsigned nibble in [0, 15]. The bias term is the caller's job.
 *
 * rax walks the qs byte offset (0, 16, 32, ...). Because 16 qs bytes cover
 * 32 floats = 128 x bytes, the x address is exactly [rdx + rax*8] — one
 * counter drives both streams.
 *
 * Per-block body (32 cols):
 *   vpbroadcastw y3, [rdi] ; vpslld y3,y3,16  ; bf16 block scale -> 8x f32
 *   vpmovzxbd    y2, [rcx + rax]        ; bytes 0..7   -> u32
 *   vpmovzxbd    y6, [rcx + rax + 8]    ; bytes 8..15  -> u32
 *   for (src, shift, xdisp) in (y2,and,0) (y6,and,32) (y2,shr,64) (y6,shr,96):
 *     y5 = nibble(src) ; vcvtdq2ps ; vmulps y5,y5,y3
 *     y1 = [rdx + rax*8 + xdisp]
 *     vfmadd231ps y0, y5, y1
 *   add rax,16 ; add rdi,2 ; cmp rax, cols/2 ; jl
 *
 * Registers: y0-y3 accumulators, y4 scale, y5/y6 raw quant bytes, y7 scratch.
 * Win64 requires preserving the lower halves of XMM6/XMM7; save them in
 * stack-local slots before using their YMM registers.
 * ===================================================================== */
dd_status llmcpu_build_gemv_q4_s_f32x_1row(llmcpu_x64_emitter* e, uint32_t cols, dd_error* error)
{
	if (!jit_dim_ok(cols, 32))
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("Q4_S gemv: cols a multiple of 32, within the JIT limit"));
	}

	llmcpu_x64_emit_win64_arg_shuffle(e, 4); /* (qs, x, y_out, scales) */

	llmcpu_x64_push_r64(e, LLMCPU_GPR_RSI);
	llmcpu_x64_push_r64(e, LLMCPU_GPR_RDI);
	llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RSP, -32);
	llmcpu_x64_xor_r32_r32(e, LLMCPU_GPR_RAX, LLMCPU_GPR_RAX);
	llmcpu_avx2_vmovups_xmm_store_basex4_disp8(e, LLMCPU_GPR_RSP, LLMCPU_GPR_RAX, 0, LLMCPU_YMM6);
	llmcpu_avx2_vmovups_xmm_store_basex4_disp8(e, LLMCPU_GPR_RSP, LLMCPU_GPR_RAX, 16, LLMCPU_YMM7);
	llmcpu_x64_mov_r64_r64_srcext_ok(e, LLMCPU_GPR_RSI, LLMCPU_GPR_R8); /* rsi = y_out */
	llmcpu_x64_mov_r64_r64_srcext_ok(e, LLMCPU_GPR_RDI, LLMCPU_GPR_R9); /* rdi = scales */

	/* Four independent accumulators (y0..y3). One accumulator would chain
	 * four 4-cycle FMAs per block and cap a thread at ~5 GB/s, well under
	 * what the memory system can feed. y4 = scale, y5/y6 = the two loaded
	 * byte groups, y7 = scratch. That leaves no register for a 0x0F mask,
	 * so low nibbles are isolated with a shift pair instead, and x is read
	 * straight into the FMA as a memory operand rather than via a load. */
	llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM0);
	llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM1, LLMCPU_YMM1, LLMCPU_YMM1);
	llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM2, LLMCPU_YMM2, LLMCPU_YMM2);
	llmcpu_avx2_vxorps_ymm(e, LLMCPU_YMM3, LLMCPU_YMM3, LLMCPU_YMM3);
	llmcpu_x64_xor_r32_r32(e, LLMCPU_GPR_RAX, LLMCPU_GPR_RAX); /* rax = qs byte offset */

	const size_t block_loop = llmcpu_x64_emitter_len(e);

	/* bf16 scale -> f32 in all 8 lanes: broadcast the word, then shift it
	 * into the high half of each dword. */
	llmcpu_avx2_vpbroadcastw_ymm_load_base(e, LLMCPU_YMM4, LLMCPU_GPR_RDI);
	llmcpu_avx2_vpslld_ymm_imm8(e, LLMCPU_YMM4, LLMCPU_YMM4, 16);
	llmcpu_avx2_vpmovzxbd_ymm_load_basex1(e, LLMCPU_YMM5, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX);
	llmcpu_avx2_vpmovzxbd_ymm_load_basex1_disp8(e, LLMCPU_YMM6, LLMCPU_GPR_RCX, LLMCPU_GPR_RAX, 8);

	/* elements 0..7 : low nibbles of bytes 0..7 */
	llmcpu_avx2_vpslld_ymm_imm8(e, LLMCPU_YMM7, LLMCPU_YMM5, 28);
	llmcpu_avx2_vpsrld_ymm_imm8(e, LLMCPU_YMM7, LLMCPU_YMM7, 28);
	llmcpu_avx2_vcvtdq2ps_ymm_ymm(e, LLMCPU_YMM7, LLMCPU_YMM7);
	llmcpu_avx2_vmulps_ymm_ymm_ymm(e, LLMCPU_YMM7, LLMCPU_YMM7, LLMCPU_YMM4);
	llmcpu_avx2_vfmadd231ps_ymm_mem_basex8(e, LLMCPU_YMM0, LLMCPU_YMM7, LLMCPU_GPR_RDX, LLMCPU_GPR_RAX);

	/* elements 8..15 : low nibbles of bytes 8..15 */
	llmcpu_avx2_vpslld_ymm_imm8(e, LLMCPU_YMM7, LLMCPU_YMM6, 28);
	llmcpu_avx2_vpsrld_ymm_imm8(e, LLMCPU_YMM7, LLMCPU_YMM7, 28);
	llmcpu_avx2_vcvtdq2ps_ymm_ymm(e, LLMCPU_YMM7, LLMCPU_YMM7);
	llmcpu_avx2_vmulps_ymm_ymm_ymm(e, LLMCPU_YMM7, LLMCPU_YMM7, LLMCPU_YMM4);
	llmcpu_avx2_vfmadd231ps_ymm_mem_basex8_disp8(e, LLMCPU_YMM1, LLMCPU_YMM7, LLMCPU_GPR_RDX, LLMCPU_GPR_RAX, 32);

	/* elements 16..23 : high nibbles of bytes 0..7 (source was
	 * zero-extended from a byte, so the shift needs no mask). y5 is dead
	 * after this, so it doubles as the scratch register. */
	llmcpu_avx2_vpsrld_ymm_imm8(e, LLMCPU_YMM5, LLMCPU_YMM5, 4);
	llmcpu_avx2_vcvtdq2ps_ymm_ymm(e, LLMCPU_YMM5, LLMCPU_YMM5);
	llmcpu_avx2_vmulps_ymm_ymm_ymm(e, LLMCPU_YMM5, LLMCPU_YMM5, LLMCPU_YMM4);
	llmcpu_avx2_vfmadd231ps_ymm_mem_basex8_disp8(e, LLMCPU_YMM2, LLMCPU_YMM5, LLMCPU_GPR_RDX, LLMCPU_GPR_RAX, 64);

	/* elements 24..31 : high nibbles of bytes 8..15 */
	llmcpu_avx2_vpsrld_ymm_imm8(e, LLMCPU_YMM6, LLMCPU_YMM6, 4);
	llmcpu_avx2_vcvtdq2ps_ymm_ymm(e, LLMCPU_YMM6, LLMCPU_YMM6);
	llmcpu_avx2_vmulps_ymm_ymm_ymm(e, LLMCPU_YMM6, LLMCPU_YMM6, LLMCPU_YMM4);
	llmcpu_avx2_vfmadd231ps_ymm_mem_basex8_disp8(e, LLMCPU_YMM3, LLMCPU_YMM6, LLMCPU_GPR_RDX, LLMCPU_GPR_RAX, 96);

	llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RAX, 16);
	llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RDI, 2);
	llmcpu_x64_cmp_r64_imm32(e, LLMCPU_GPR_RAX, (int32_t)(cols / 2));
	llmcpu_x64_jl_back(e, block_loop);

	llmcpu_avx2_vaddps_ymm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM1);
	llmcpu_avx2_vaddps_ymm(e, LLMCPU_YMM2, LLMCPU_YMM2, LLMCPU_YMM3);
	llmcpu_avx2_vaddps_ymm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM2);

	llmcpu_avx2_vextractf128_xmm_ymm(e, LLMCPU_YMM1, LLMCPU_YMM0, 1);
	llmcpu_avx2_vaddps_xmm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM1);
	llmcpu_avx2_vhaddps_xmm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM0);
	llmcpu_avx2_vhaddps_xmm(e, LLMCPU_YMM0, LLMCPU_YMM0, LLMCPU_YMM0);

	llmcpu_x64_xor_r32_r32(e, LLMCPU_GPR_RDI, LLMCPU_GPR_RDI);
	llmcpu_avx2_vmovss_store_basex4(e, LLMCPU_GPR_RSI, LLMCPU_GPR_RDI, LLMCPU_YMM0);

	llmcpu_avx2_vzeroupper(e);
	llmcpu_x64_xor_r32_r32(e, LLMCPU_GPR_RAX, LLMCPU_GPR_RAX);
	llmcpu_avx2_vmovups_xmm_load_basex4_disp8(e, LLMCPU_YMM6, LLMCPU_GPR_RSP, LLMCPU_GPR_RAX, 0);
	llmcpu_avx2_vmovups_xmm_load_basex4_disp8(e, LLMCPU_YMM7, LLMCPU_GPR_RSP, LLMCPU_GPR_RAX, 16);
	llmcpu_avx2_vzeroupper(e);
	llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RSP, 32);
	llmcpu_x64_pop_r64(e, LLMCPU_GPR_RDI);
	llmcpu_x64_pop_r64(e, LLMCPU_GPR_RSI);
	llmcpu_x64_ret(e);
	return jit_done(e, error);
}

/* =====================================================================
 * gemv_*_3tok(qs, xs, ys, scales)   — one row against three tokens.
 *   rcx=qs  rdx=xs[0]  r10=xs[1]  r11=xs[2]  (loaded from the xs array)
 *   rsi=ys (array of 3 output pointers)  rdi=scales  rax=column cursor
 *
 * y0-y11 are four accumulators per token (token t owns y4t..y4t+3); the
 * loop body is the 1-row kernel's, with each FMA issued once per token
 * against the same widened, scaled weights. The reduction is the 1-row
 * kernel's too, so every token's sum has the same bits.
 * Win64 makes xmm6-xmm15 callee-saved: they go to 160 bytes of stack.
 * ===================================================================== */

static const llmcpu_gpr tok3_xbase[LLMCPU_JIT_TOKENS] = {LLMCPU_GPR_RDX, LLMCPU_GPR_R10, LLMCPU_GPR_R11};

static llmcpu_ymm tok3_acc(int32_t t, int32_t k)
{
	LLMCPU_CHECK(t >= 0 && t < LLMCPU_JIT_TOKENS && k >= 0 && k < 4);
	return (llmcpu_ymm)(4 * t + k);
}

static void tok3_prologue(llmcpu_x64_emitter* e)
{
	llmcpu_x64_emit_win64_arg_shuffle(e, 4); /* (qs, xs, ys, scales) */
	llmcpu_x64_push_r64(e, LLMCPU_GPR_RSI);
	llmcpu_x64_push_r64(e, LLMCPU_GPR_RDI);
	llmcpu_x64_add_r64_imm32(e, LLMCPU_GPR_RSP, -160);
	for (int i = 6; i < 16; ++i)
	{
		llmcpu_avx2_g_vmovups_xmm_store(e, llmcpu_vmem_base(LLMCPU_GPR_RSP, 16 * (i - 6)), (llmcpu_ymm)i);
	}
	llmcpu_x64_mov_r64_r64_srcext_ok(e, LLMCPU_GPR_RSI, LLMCPU_GPR_R8);
	llmcpu_x64_mov_r64_r64_srcext_ok(e, LLMCPU_GPR_RDI, LLMCPU_GPR_R9);
	llmcpu_x64_mov_r64_load_disp8(e, LLMCPU_GPR_R10, LLMCPU_GPR_RDX, 8);
	llmcpu_x64_mov_r64_load_disp8(e, LLMCPU_GPR_R11, LLMCPU_GPR_RDX, 16);
	llmcpu_x64_mov_r64_load_disp8(e, LLMCPU_GPR_RDX, LLMCPU_GPR_RDX, 0);
	for (int32_t t = 0; t < LLMCPU_JIT_TOKENS; ++t)
	{
		for (int32_t k = 0; k < 4; ++k)
		{
			llmcpu_avx2_g_vxorps(e, tok3_acc(t, k), tok3_acc(t, k), tok3_acc(t, k));
		}
	}
	llmcpu_x64_xor_r32_r32(e, LLMCPU_GPR_RAX, LLMCPU_GPR_RAX);
}

static void tok3_epilogue(llmcpu_x64_emitter* e)
{
	for (int32_t t = 0; t < LLMCPU_JIT_TOKENS; ++t)
	{
		llmcpu_avx2_g_vaddps(e, tok3_acc(t, 0), tok3_acc(t, 0), tok3_acc(t, 1));
		llmcpu_avx2_g_vaddps(e, tok3_acc(t, 2), tok3_acc(t, 2), tok3_acc(t, 3));
		llmcpu_avx2_g_vaddps(e, tok3_acc(t, 0), tok3_acc(t, 0), tok3_acc(t, 2));
		llmcpu_avx2_g_vextractf128(e, tok3_acc(t, 1), tok3_acc(t, 0), 1);
		llmcpu_avx2_g_vaddps_xmm(e, tok3_acc(t, 0), tok3_acc(t, 0), tok3_acc(t, 1));
		llmcpu_avx2_g_vhaddps_xmm(e, tok3_acc(t, 0), tok3_acc(t, 0), tok3_acc(t, 0));
		llmcpu_avx2_g_vhaddps_xmm(e, tok3_acc(t, 0), tok3_acc(t, 0), tok3_acc(t, 0));
		llmcpu_x64_mov_r64_load_disp8(e, LLMCPU_GPR_R10, LLMCPU_GPR_RSI, (int8_t)(8 * t));
		llmcpu_avx2_g_vmovss_store(e, llmcpu_vmem_base(LLMCPU_GPR_R10, 0), tok3_acc(t, 0));
	}
	for (int i = 6; i < 16; ++i)
	{
		llmcpu_avx2_g_vmovups_xmm_load(e, (llmcpu_ymm)i, llmcpu_vmem_base(LLMCPU_GPR_RSP, 16 * (i - 6)));
	}
	llmcpu_avx2_vzeroupper(e);
	llmcpu_x64_add_r64_imm32(e, LLMCPU_GPR_RSP, 160);
	llmcpu_x64_pop_r64(e, LLMCPU_GPR_RDI);
	llmcpu_x64_pop_r64(e, LLMCPU_GPR_RSI);
	llmcpu_x64_ret(e);
}

dd_status llmcpu_build_gemv_q8_0_f32x_3tok(llmcpu_x64_emitter* e, uint32_t cols, dd_error* error)
{
	if (!jit_dim_ok(cols, 32))
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("Q8_0 3-token gemv: cols a multiple of 32, within the JIT limit"));
	}

	tok3_prologue(e);

	/* y12 = block scale, y13 = widened, scaled weights. */
	const size_t block_loop = llmcpu_x64_emitter_len(e);
	llmcpu_avx2_g_vpbroadcastw(e, LLMCPU_YMM12, llmcpu_vmem_base(LLMCPU_GPR_RDI, 0));
	llmcpu_avx2_g_vpslld(e, LLMCPU_YMM12, LLMCPU_YMM12, 16);
	for (int32_t k = 0; k < 4; ++k)
	{
		llmcpu_avx2_g_vpmovsxbd(e, LLMCPU_YMM13, llmcpu_vmem_index(LLMCPU_GPR_RCX, LLMCPU_GPR_RAX, 0, 8 * k));
		llmcpu_avx2_g_vcvtdq2ps(e, LLMCPU_YMM13, LLMCPU_YMM13);
		llmcpu_avx2_g_vmulps(e, LLMCPU_YMM13, LLMCPU_YMM13, LLMCPU_YMM12);
		for (int32_t t = 0; t < LLMCPU_JIT_TOKENS; ++t)
		{
			llmcpu_avx2_g_vfmadd231ps(e, tok3_acc(t, k), LLMCPU_YMM13,
			                          llmcpu_vmem_index(tok3_xbase[t], LLMCPU_GPR_RAX, 2, 32 * k));
		}
	}
	llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RAX, 32);
	llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RDI, 2);
	llmcpu_x64_cmp_r64_imm32(e, LLMCPU_GPR_RAX, (int32_t)cols);
	llmcpu_x64_jl_back(e, block_loop);

	tok3_epilogue(e);
	return jit_done(e, error);
}

/* Multiplies the widened weights in w by the block scale and feeds each token's accumulator k. */
static void tok3_q4_fma_all(llmcpu_x64_emitter* e, int32_t k, llmcpu_ymm w)
{
	llmcpu_avx2_g_vcvtdq2ps(e, w, w);
	llmcpu_avx2_g_vmulps(e, w, w, LLMCPU_YMM12);
	for (int32_t t = 0; t < LLMCPU_JIT_TOKENS; ++t)
	{
		llmcpu_avx2_g_vfmadd231ps(e, tok3_acc(t, k), w, llmcpu_vmem_index(tok3_xbase[t], LLMCPU_GPR_RAX, 3, 32 * k));
	}
}

dd_status llmcpu_build_gemv_q4_s_f32x_3tok(llmcpu_x64_emitter* e, uint32_t cols, dd_error* error)
{
	if (!jit_dim_ok(cols, 32))
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("Q4_S 3-token gemv: cols a multiple of 32, within the JIT limit"));
	}

	tok3_prologue(e);

	/* y12 = block scale, y13/y14 = the block's two byte groups, y15 =
	 * scratch. rax walks qs bytes, so x is at [x + rax*8]. */
	const size_t block_loop = llmcpu_x64_emitter_len(e);
	llmcpu_avx2_g_vpbroadcastw(e, LLMCPU_YMM12, llmcpu_vmem_base(LLMCPU_GPR_RDI, 0));
	llmcpu_avx2_g_vpslld(e, LLMCPU_YMM12, LLMCPU_YMM12, 16);
	llmcpu_avx2_g_vpmovzxbd(e, LLMCPU_YMM13, llmcpu_vmem_index(LLMCPU_GPR_RCX, LLMCPU_GPR_RAX, 0, 0));
	llmcpu_avx2_g_vpmovzxbd(e, LLMCPU_YMM14, llmcpu_vmem_index(LLMCPU_GPR_RCX, LLMCPU_GPR_RAX, 0, 8));
	llmcpu_avx2_g_vpslld(e, LLMCPU_YMM15, LLMCPU_YMM13, 28);
	llmcpu_avx2_g_vpsrld(e, LLMCPU_YMM15, LLMCPU_YMM15, 28);
	tok3_q4_fma_all(e, 0, LLMCPU_YMM15);
	llmcpu_avx2_g_vpslld(e, LLMCPU_YMM15, LLMCPU_YMM14, 28);
	llmcpu_avx2_g_vpsrld(e, LLMCPU_YMM15, LLMCPU_YMM15, 28);
	tok3_q4_fma_all(e, 1, LLMCPU_YMM15);
	llmcpu_avx2_g_vpsrld(e, LLMCPU_YMM13, LLMCPU_YMM13, 4);
	tok3_q4_fma_all(e, 2, LLMCPU_YMM13);
	llmcpu_avx2_g_vpsrld(e, LLMCPU_YMM14, LLMCPU_YMM14, 4);
	tok3_q4_fma_all(e, 3, LLMCPU_YMM14);
	llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RAX, 16);
	llmcpu_x64_add_r64_imm8(e, LLMCPU_GPR_RDI, 2);
	llmcpu_x64_cmp_r64_imm32(e, LLMCPU_GPR_RAX, (int32_t)(cols / 2));
	llmcpu_x64_jl_back(e, block_loop);

	tok3_epilogue(e);
	return jit_done(e, error);
}
