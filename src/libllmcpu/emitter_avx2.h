/* emitter_avx2.h - the AVX2 and FMA encoders of the JIT: VEX-encoded vector instructions.
 *
 * They write into the llmcpu_x64_emitter of emitter_x64.h, with the same overflow rule, so one code buffer holds both
 * kinds of instruction. Reads: the emitter and the arguments. Writes: the emitter's bytes, nothing else.
 *
 * They take low registers only: ymm0-7, and low GPRs as base and index. Fenced: emitter_avx2.c is compiled with the
 * AVX2 flags, though it only writes bytes.
 */

#ifndef LLMCPU_EMITTER_AVX2_H
#define LLMCPU_EMITTER_AVX2_H

#include "emitter_x64.h"

#include <stdint.h>

/* The vector registers, by encoding number. */
typedef enum llmcpu_ymm
{
	LLMCPU_YMM0 = 0,
	LLMCPU_YMM1 = 1,
	LLMCPU_YMM2 = 2,
	LLMCPU_YMM3 = 3,
	LLMCPU_YMM4 = 4,
	LLMCPU_YMM5 = 5,
	LLMCPU_YMM6 = 6,
	LLMCPU_YMM7 = 7
} llmcpu_ymm;

/* ---- raw VEX builders ---- */

void llmcpu_avx2_vex2(llmcpu_x64_emitter* e, uint8_t r, uint8_t vvvv, uint8_t l, uint8_t pp);
void llmcpu_avx2_vex3(llmcpu_x64_emitter* e, uint8_t r, uint8_t x, uint8_t b, uint8_t map, uint8_t w, uint8_t vvvv,
                      uint8_t l, uint8_t pp);

/* ---- arithmetic / data movement ---- */

void llmcpu_avx2_vxorps_ymm(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm a, llmcpu_ymm b);

/* ymm dst <- [base + index*4] */
void llmcpu_avx2_vmovups_ymm_load_basex4(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base, llmcpu_gpr index);

/* ymm dst <- [base + index*4 + disp8]   (mod=01 SIB form) */
void llmcpu_avx2_vmovups_ymm_load_basex4_disp8(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base, llmcpu_gpr index,
                                               int8_t disp);

/* acc <- acc + a * [base + index*4] */
void llmcpu_avx2_vfmadd231ps_ymm_mem_basex4(llmcpu_x64_emitter* e, llmcpu_ymm acc, llmcpu_ymm a, llmcpu_gpr base,
                                            llmcpu_gpr index);

/* acc <- acc + a * b   (register-register form) */
void llmcpu_avx2_vfmadd231ps_ymm_ymm_ymm(llmcpu_x64_emitter* e, llmcpu_ymm acc, llmcpu_ymm a, llmcpu_ymm b);

/* ymm dst <- vpmovzxwd(xmmword [base + index*2])  (8 u16 -> 8 u32, zero-ext) */
void llmcpu_avx2_vpmovzxwd_ymm_load_basex2(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base, llmcpu_gpr index);

/* ymm dst <- vpmovzxwd(xmmword [base + index*2 + disp8])  (mod=01 SIB) */
void llmcpu_avx2_vpmovzxwd_ymm_load_basex2_disp8(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base,
                                                 llmcpu_gpr index, int8_t disp);

/* ymm dst <- vpmovzxwd(xmmword [base + index*2 + disp32])  (mod=10 SIB) */
void llmcpu_avx2_vpmovzxwd_ymm_load_basex2_disp32(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base,
                                                  llmcpu_gpr index, int32_t disp);

/* ymm dst <- [base + index*8]        (mod=00 SIB, scale 8) */
void llmcpu_avx2_vmovups_ymm_load_basex8(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base, llmcpu_gpr index);

/* ymm dst <- [base + index*8 + disp8]  (mod=01 SIB, scale 8) */
void llmcpu_avx2_vmovups_ymm_load_basex8_disp8(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base, llmcpu_gpr index,
                                               int8_t disp);

/* dst <- a & b */
void llmcpu_avx2_vpand_ymm(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm a, llmcpu_ymm b);

/* dst <- a == b, per dword (all-ones on equal). vpcmpeqd y,y,y is the cheapest way to materialise an all-ones vector
 * without a constant pool. */
void llmcpu_avx2_vpcmpeqd_ymm(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm a, llmcpu_ymm b);

/* ymm dst <- vbroadcastss(dword [base])  (one f32 -> 8 lanes).
 * base must NOT be rsp/rbp/r12/r13 (those need SIB / explicit disp). */
void llmcpu_avx2_vbroadcastss_ymm_load_base(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base);

/* ymm dst <- vpslld(ymm src, imm8)   (logical shift left, 32-bit lanes) */
void llmcpu_avx2_vpslld_ymm_imm8(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm src, uint8_t imm);

/* xmm dst <- ymm src lane (0 = low, 1 = high) */
void llmcpu_avx2_vextractf128_xmm_ymm(llmcpu_x64_emitter* e, llmcpu_ymm dst_xmm, llmcpu_ymm src_ymm, uint8_t lane);

void llmcpu_avx2_vaddps_xmm(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm a, llmcpu_ymm b);
void llmcpu_avx2_vaddps_ymm(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm a, llmcpu_ymm b);
void llmcpu_avx2_vhaddps_xmm(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm a, llmcpu_ymm b);
void llmcpu_avx2_vhaddps_ymm(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm a, llmcpu_ymm b);

/* [base + index*4]  <-  xmm src lane 0  (32-bit store) */
void llmcpu_avx2_vmovss_store_basex4(llmcpu_x64_emitter* e, llmcpu_gpr base, llmcpu_gpr index, llmcpu_ymm src_xmm);

/* [base + index*4]  <-  xmm src (128-bit / 16-byte unaligned store) */
void llmcpu_avx2_vmovups_xmm_store_basex4(llmcpu_x64_emitter* e, llmcpu_gpr base, llmcpu_gpr index, llmcpu_ymm src_xmm);

void llmcpu_avx2_vzeroupper(llmcpu_x64_emitter* e);

#endif
