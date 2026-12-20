/* emitter_x64.h - the x86-64 instruction encoders of the JIT, and the code buffer they write.
 *
 * The emitter is the buffer. llmcpu_x64_emitter_init() takes a slice the host allocated for code (exec_alloc), the
 * encoders append to it, and the builder seals llmcpu_x64_emitter_code() once `overflow` is false.
 * Reads: the emitter and the arguments. Writes: the bytes of the slice given to init, below its length, and nothing
 * else. A write that does not fit is dropped and sets `overflow`, which stays set. The emitter does not own the slice:
 * the bytes it returns are valid while that slice is.
 *
 * Win64 ABI: int args in RCX, RDX, R8, R9; float return in XMM0; integer return in RAX.
 * Volatile: RAX, RCX, RDX, R8-R11, XMM0-XMM5.
 * Nonvolatile (must be saved if used): RBX, RBP, RSI, RDI, R12-R15, XMM6-XMM15.
 *
 * Labels are buffer offsets: llmcpu_x64_emitter_len() where a loop starts. llmcpu_x64_jl_back() jumps back to one,
 * rel8 when the displacement fits and rel32 otherwise. A forward jump is llmcpu_x64_jl_rel32() with the displacement
 * from the offset after it. The AVX2 encoders in emitter_avx2.h write into the same emitter.
 */

#ifndef LLMCPU_EMITTER_X64_H
#define LLMCPU_EMITTER_X64_H

#include "dd.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* The general-purpose registers, by encoding number. */
typedef enum llmcpu_gpr
{
	LLMCPU_GPR_RAX = 0,
	LLMCPU_GPR_RCX = 1,
	LLMCPU_GPR_RDX = 2,
	LLMCPU_GPR_RBX = 3,
	LLMCPU_GPR_RSP = 4,
	LLMCPU_GPR_RBP = 5,
	LLMCPU_GPR_RSI = 6,
	LLMCPU_GPR_RDI = 7,
	LLMCPU_GPR_R8 = 8,
	LLMCPU_GPR_R9 = 9,
	LLMCPU_GPR_R10 = 10,
	LLMCPU_GPR_R11 = 11,
	LLMCPU_GPR_R12 = 12,
	LLMCPU_GPR_R13 = 13,
	LLMCPU_GPR_R14 = 14,
	LLMCPU_GPR_R15 = 15
} llmcpu_gpr;

/* The code buffer. `len` never exceeds code.len; after an overflow it stops at the bytes that fit. */
typedef struct llmcpu_x64_emitter
{
	dd_slice_u8 code;
	size_t len;
	bool overflow;
} llmcpu_x64_emitter;

/* ---- The buffer ---- */

void llmcpu_x64_emitter_init(llmcpu_x64_emitter* e, dd_slice_u8 code);
/* Bytes written so far: the code's size once it is complete, and the label of the next instruction. */
size_t llmcpu_x64_emitter_len(const llmcpu_x64_emitter* e);
/* The bytes written so far: a slice of the buffer, valid while the buffer is. */
dd_slice_u8 llmcpu_x64_emitter_code(const llmcpu_x64_emitter* e);

/* Raw bytes, and integers in little-endian order, at the end of the code. */
void llmcpu_x64_emit_bytes(llmcpu_x64_emitter* e, dd_view_u8 bytes);
void llmcpu_x64_emit_u8(llmcpu_x64_emitter* e, uint8_t value);
void llmcpu_x64_emit_u32(llmcpu_x64_emitter* e, uint32_t value);
void llmcpu_x64_emit_u64(llmcpu_x64_emitter* e, uint64_t value);

/* ---- 32-bit move / xor (low 8 GPRs only) ---- */

/* mov r32, imm32   (B8+rd id) */
void llmcpu_x64_mov_r32_imm32(llmcpu_x64_emitter* e, llmcpu_gpr dst, uint32_t imm);

/* xor r32, r32     (31 /r)   zeroes full r64 implicitly. */
void llmcpu_x64_xor_r32_r32(llmcpu_x64_emitter* e, llmcpu_gpr dst, llmcpu_gpr src);

/* ---- 64-bit moves ---- */

/* mov r64, r64   (REX.W 89 /r)   src may be extended (r8..r15); dst must be one of the low 8. */
void llmcpu_x64_mov_r64_r64_srcext_ok(llmcpu_x64_emitter* e, llmcpu_gpr dst_low8, llmcpu_gpr src_any);

/* mov r64, [base + disp8]   (REX.W 8B /r)   any dst, any base. */
void llmcpu_x64_mov_r64_load_disp8(llmcpu_x64_emitter* e, llmcpu_gpr dst, llmcpu_gpr base, int8_t disp);

/* ---- 64-bit arithmetic (low 8 GPR dst) ---- */

/* add r64, imm8    (REX.W 83 /0 ib)   sign-extended 8-bit immediate. */
void llmcpu_x64_add_r64_imm8(llmcpu_x64_emitter* e, llmcpu_gpr dst, int8_t imm);

/* add r64, imm32   (REX.W 81 /0 id) */
void llmcpu_x64_add_r64_imm32(llmcpu_x64_emitter* e, llmcpu_gpr dst, int32_t imm);

/* cmp r64, imm32   (REX.W 81 /7 id) */
void llmcpu_x64_cmp_r64_imm32(llmcpu_x64_emitter* e, llmcpu_gpr dst, int32_t imm);

/* cmp r64, r64     (REX.W 39 /r) */
void llmcpu_x64_cmp_r64_r64(llmcpu_x64_emitter* e, llmcpu_gpr dst, llmcpu_gpr src);

/* ---- Address forms ---- */

/* lea r32, [base + index*1]   (8D /r, ModRM+SIB) */
void llmcpu_x64_lea_r32_base_index(llmcpu_x64_emitter* e, llmcpu_gpr dst, llmcpu_gpr base, llmcpu_gpr index);

/* ---- Stack ---- */

void llmcpu_x64_push_r64(llmcpu_x64_emitter* e, llmcpu_gpr r); /* 50+rd  (low 8 only) */
void llmcpu_x64_pop_r64(llmcpu_x64_emitter* e, llmcpu_gpr r);  /* 58+rd  (low 8 only) */

/* ---- ABI shim ---- */

/* Under System V x86-64 (Linux), moves the first n integer arguments from the SysV registers (RDI, RSI, RDX,
 * RCX) into the Windows x64 registers (RCX, RDX, R8, R9); on Windows it emits nothing, so every kernel is written for
 * the Win64 ABI whatever the OS. n_int_args must be in [0, 4]. Float arguments land in XMM0..XMM3 in both ABIs and need
 * no shuffle. Defined in the fenced emitter_x64_win.c and emitter_x64_posix.c, one of which CMake lists. */
void llmcpu_x64_emit_win64_arg_shuffle(llmcpu_x64_emitter* e, int32_t n_int_args);

/* ---- Control flow ---- */

void llmcpu_x64_jl_rel8(llmcpu_x64_emitter* e, int8_t disp);   /* 7C cb */
void llmcpu_x64_jl_rel32(llmcpu_x64_emitter* e, int32_t disp); /* 0F 8C cd */
/* A jump back to the label `target`: rel8 when the displacement fits, rel32 otherwise. */
void llmcpu_x64_jl_back(llmcpu_x64_emitter* e, size_t target);
void llmcpu_x64_ret(llmcpu_x64_emitter* e); /* C3 */

#endif
