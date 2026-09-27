/* emitter_avx2.c - the AVX2 and FMA encoders: the VEX prefixes and the vector instructions the JIT kernels use.
 * Fenced: compiled with the AVX2 flags, though it writes plain bytes and calls no intrinsic. */

#include "emitter_avx2.h"

#include "llmcpu_base.h"

/* ModR/M and SIB: a 2-bit field on top, then the low three bits of each register operand. */
static uint8_t modrm(uint32_t mod, uint32_t reg, uint32_t rm)
{
	return (uint8_t)((mod << 6) | ((reg & 7u) << 3) | (rm & 7u));
}

static uint8_t sib(uint32_t scale, uint32_t index, uint32_t base)
{
	return (uint8_t)((scale << 6) | ((index & 7u) << 3) | (base & 7u));
}

/* VEX bit fields are stored inverted relative to REX. */
static uint8_t vex_inv_high(uint8_t r)
{
	return (uint8_t)(((r >> 3) & 1) ^ 1);
}

static uint8_t vex_inv_vvvv(uint8_t r)
{
	return (uint8_t)((~r) & 0xF);
}

void llmcpu_avx2_vex2(llmcpu_x64_emitter* e, uint8_t r, uint8_t vvvv, uint8_t l, uint8_t pp)
{
	const uint8_t b1 = (uint8_t)(((r & 1) << 7) | ((vvvv & 0xF) << 3) | ((l & 1) << 2) | (pp & 3));
	llmcpu_x64_emit_u8(e, 0xC5);
	llmcpu_x64_emit_u8(e, b1);
}

void llmcpu_avx2_vex3(llmcpu_x64_emitter* e, uint8_t r, uint8_t x, uint8_t b, uint8_t map, uint8_t w, uint8_t vvvv,
                      uint8_t l, uint8_t pp)
{
	const uint8_t b1 = (uint8_t)(((r & 1) << 7) | ((x & 1) << 6) | ((b & 1) << 5) | (map & 0x1F));
	const uint8_t b2 = (uint8_t)(((w & 1) << 7) | ((vvvv & 0xF) << 3) | ((l & 1) << 2) | (pp & 3));
	llmcpu_x64_emit_u8(e, 0xC4);
	llmcpu_x64_emit_u8(e, b1);
	llmcpu_x64_emit_u8(e, b2);
}

/* ----- VEX.NDS.256.0F.WIG 57 /r : VXORPS ymm, ymm, ymm ----------------- */
void llmcpu_avx2_vxorps_ymm(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm a, llmcpu_ymm b)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t s1 = (uint8_t)a;
	const uint8_t s2 = (uint8_t)b;
	LLMCPU_CHECK(d < 8 && s1 < 8 && s2 < 8);
	llmcpu_avx2_vex2(e, vex_inv_high(d), vex_inv_vvvv(s1), 1, 0);
	llmcpu_x64_emit_u8(e, 0x57);
	llmcpu_x64_emit_u8(e, modrm(3, d, s2));
}

/* ----- VEX.256.0F.WIG 10 /r : VMOVUPS ymm, m256 ------------------------- */
void llmcpu_avx2_vmovups_ymm_load_basex4(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base, llmcpu_gpr index)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(d < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);
	/* base = RBP/R13 needs the disp8 form; not implemented. */
	LLMCPU_CHECK((bs & 7) != 5);

	llmcpu_avx2_vex2(e, vex_inv_high(d), 0xF, 1, 0);
	llmcpu_x64_emit_u8(e, 0x10);
	llmcpu_x64_emit_u8(e, modrm(0, d, 4));
	llmcpu_x64_emit_u8(e, sib(2, ix, bs));
}

/* ----- VMOVUPS ymm, [base + index*4 + disp8] ---------------------------- */
void llmcpu_avx2_vmovups_ymm_load_basex4_disp8(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base, llmcpu_gpr index,
                                               int8_t disp)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(d < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);

	llmcpu_avx2_vex2(e, vex_inv_high(d), 0xF, 1, 0);
	llmcpu_x64_emit_u8(e, 0x10);
	llmcpu_x64_emit_u8(e, modrm(1, d, 4));
	llmcpu_x64_emit_u8(e, sib(2, ix, bs));
	llmcpu_x64_emit_u8(e, (uint8_t)disp);
}

/* ----- VEX.DDS.256.66.0F38.W0 B8 /r : VFMADD231PS ymm, ymm, m256 -------- */
void llmcpu_avx2_vfmadd231ps_ymm_mem_basex4(llmcpu_x64_emitter* e, llmcpu_ymm acc, llmcpu_ymm a, llmcpu_gpr base,
                                            llmcpu_gpr index)
{
	const uint8_t d = (uint8_t)acc;
	const uint8_t s1 = (uint8_t)a;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(d < 8 && s1 < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);
	LLMCPU_CHECK((bs & 7) != 5);

	llmcpu_avx2_vex3(e, vex_inv_high(d), 1, vex_inv_high(bs), 2, 0, vex_inv_vvvv(s1), 1, 1);
	llmcpu_x64_emit_u8(e, 0xB8);
	llmcpu_x64_emit_u8(e, modrm(0, d, 4));
	llmcpu_x64_emit_u8(e, sib(2, ix, bs));
}

/* ----- VEX.DDS.256.66.0F38.W0 B8 /r : VFMADD231PS ymm, ymm, ymm --------- */
void llmcpu_avx2_vfmadd231ps_ymm_ymm_ymm(llmcpu_x64_emitter* e, llmcpu_ymm acc, llmcpu_ymm a, llmcpu_ymm b)
{
	const uint8_t d = (uint8_t)acc;
	const uint8_t s1 = (uint8_t)a;
	const uint8_t s2 = (uint8_t)b;
	LLMCPU_CHECK(d < 8 && s1 < 8 && s2 < 8);

	llmcpu_avx2_vex3(e, vex_inv_high(d), 1, vex_inv_high(s2), 2, 0, vex_inv_vvvv(s1), 1, 1);
	llmcpu_x64_emit_u8(e, 0xB8);
	llmcpu_x64_emit_u8(e, modrm(3, d, s2));
}

/* ----- VEX.256.66.0F38.W0 33 /r : VPMOVZXWD ymm, m128 (SIB index*2) ----- */
void llmcpu_avx2_vpmovzxwd_ymm_load_basex2(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base, llmcpu_gpr index)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(d < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);
	/* base = RBP/R13 needs the disp8 form; not implemented. */
	LLMCPU_CHECK((bs & 7) != 5);

	llmcpu_avx2_vex3(e, vex_inv_high(d), 1, vex_inv_high(bs), 2, 0, 0xF, 1, 1);
	llmcpu_x64_emit_u8(e, 0x33);
	llmcpu_x64_emit_u8(e, modrm(0, d, 4)); /* SIB follows */
	llmcpu_x64_emit_u8(e, sib(1, ix, bs)); /* scale=*2 */
}

/* ----- VPMOVZXWD ymm, [base + index*2 + disp8] -------------------------- */
void llmcpu_avx2_vpmovzxwd_ymm_load_basex2_disp8(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base,
                                                 llmcpu_gpr index, int8_t disp)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(d < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);

	llmcpu_avx2_vex3(e, vex_inv_high(d), 1, vex_inv_high(bs), 2, 0, 0xF, 1, 1);
	llmcpu_x64_emit_u8(e, 0x33);
	llmcpu_x64_emit_u8(e, modrm(1, d, 4));
	llmcpu_x64_emit_u8(e, sib(1, ix, bs));
	llmcpu_x64_emit_u8(e, (uint8_t)disp);
}

/* ----- VPMOVZXWD ymm, [base + index*2 + disp32] ------------------------- */
void llmcpu_avx2_vpmovzxwd_ymm_load_basex2_disp32(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base,
                                                  llmcpu_gpr index, int32_t disp)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(d < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);

	llmcpu_avx2_vex3(e, vex_inv_high(d), 1, vex_inv_high(bs), 2, 0, 0xF, 1, 1);
	llmcpu_x64_emit_u8(e, 0x33);
	llmcpu_x64_emit_u8(e, modrm(2, d, 4));
	llmcpu_x64_emit_u8(e, sib(1, ix, bs));
	llmcpu_x64_emit_u32(e, (uint32_t)disp);
}

/* ----- VEX.256.66.0F38.W0 21 /r : VPMOVSXBD ymm, m64 (SIB index*1) ------- */
/* ----- VEX.256.66.0F38.W0 31 /r : VPMOVZXBD ymm, m64 (SIB index*1) ------- */
/* ----- VMOVUPS ymm, [base + index*8] ------------------------------------ */
void llmcpu_avx2_vmovups_ymm_load_basex8(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base, llmcpu_gpr index)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(d < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);
	/* base = RBP/R13 needs the disp8 form; not implemented. */
	LLMCPU_CHECK((bs & 7) != 5);

	llmcpu_avx2_vex2(e, vex_inv_high(d), 0xF, 1, 0);
	llmcpu_x64_emit_u8(e, 0x10);
	llmcpu_x64_emit_u8(e, modrm(0, d, 4));
	llmcpu_x64_emit_u8(e, sib(3, ix, bs));
}

/* ----- VMOVUPS ymm, [base + index*8 + disp8] ---------------------------- */
void llmcpu_avx2_vmovups_ymm_load_basex8_disp8(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base, llmcpu_gpr index,
                                               int8_t disp)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(d < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);

	llmcpu_avx2_vex2(e, vex_inv_high(d), 0xF, 1, 0);
	llmcpu_x64_emit_u8(e, 0x10);
	llmcpu_x64_emit_u8(e, modrm(1, d, 4));
	llmcpu_x64_emit_u8(e, sib(3, ix, bs));
	llmcpu_x64_emit_u8(e, (uint8_t)disp);
}

/* ----- VEX.NDS.256.66.0F.WIG DB /r : VPAND ymm, ymm, ymm ---------------- */
void llmcpu_avx2_vpand_ymm(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm a, llmcpu_ymm b)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t s1 = (uint8_t)a;
	const uint8_t s2 = (uint8_t)b;
	LLMCPU_CHECK(d < 8 && s1 < 8 && s2 < 8);

	llmcpu_avx2_vex2(e, vex_inv_high(d), vex_inv_vvvv(s1), 1, 1);
	llmcpu_x64_emit_u8(e, 0xDB);
	llmcpu_x64_emit_u8(e, modrm(3, d, s2));
}

/* ----- VEX.NDS.256.66.0F.WIG 76 /r : VPCMPEQD ymm, ymm, ymm ------------- */
void llmcpu_avx2_vpcmpeqd_ymm(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm a, llmcpu_ymm b)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t s1 = (uint8_t)a;
	const uint8_t s2 = (uint8_t)b;
	LLMCPU_CHECK(d < 8 && s1 < 8 && s2 < 8);

	llmcpu_avx2_vex2(e, vex_inv_high(d), vex_inv_vvvv(s1), 1, 1);
	llmcpu_x64_emit_u8(e, 0x76);
	llmcpu_x64_emit_u8(e, modrm(3, d, s2));
}

/* ----- VEX.NDS.256.66.0F.WIG 72 /2 ib : VPSRLD ymm, ymm, imm8 ----------- */
/* ----- VEX.256.66.0F38.W0 18 /r : VBROADCASTSS ymm, m32 ----------------- */
/* Loads one f32 from [base] and broadcasts to all 8 lanes. */
void llmcpu_avx2_vbroadcastss_ymm_load_base(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t bs = (uint8_t)base;
	LLMCPU_CHECK(d < 8 && bs < 8);
	/* base = RSP/R12 needs a SIB; not implemented. */
	LLMCPU_CHECK((bs & 7) != 4);
	/* base = RBP/R13 needs disp8; not implemented. */
	LLMCPU_CHECK((bs & 7) != 5);

	llmcpu_avx2_vex3(e, vex_inv_high(d), 1, vex_inv_high(bs), 2, 0, 0xF, 1, 1);
	llmcpu_x64_emit_u8(e, 0x18);
	llmcpu_x64_emit_u8(e, modrm(0, d, bs));
}

/* ----- VEX.256.66.0F38.W0 79 /r : VPBROADCASTW ymm, m16 ----------------- */
/* ----- VEX.256.0F.WIG 5B /r : VCVTDQ2PS ymm, ymm ----------------------- */
/* ----- VEX.NDS.256.66.0F.WIG 72 /6 ib : VPSLLD ymm, ymm, imm8 ----------- */
/* dst encoded in vvvv, src in modrm.rm, /6 in modrm.reg. */
void llmcpu_avx2_vpslld_ymm_imm8(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm src, uint8_t imm)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t s = (uint8_t)src;
	LLMCPU_CHECK(d < 8 && s < 8);

	llmcpu_avx2_vex2(e, 1, vex_inv_vvvv(d), 1, 1); /* L=1 (256), pp=66 */
	llmcpu_x64_emit_u8(e, 0x72);
	llmcpu_x64_emit_u8(e, modrm(3, 6, s));
	llmcpu_x64_emit_u8(e, imm);
}

/* ----- VEX.256.66.0F3A.W0 19 /r ib : VEXTRACTF128 xmm, ymm, imm8 -------- */
void llmcpu_avx2_vextractf128_xmm_ymm(llmcpu_x64_emitter* e, llmcpu_ymm dst_xmm, llmcpu_ymm src_ymm, uint8_t lane)
{
	const uint8_t d = (uint8_t)dst_xmm;
	const uint8_t s = (uint8_t)src_ymm;
	LLMCPU_CHECK(d < 8 && s < 8);
	LLMCPU_CHECK(lane < 2);

	llmcpu_avx2_vex3(e, vex_inv_high(s), 1, vex_inv_high(d), 3, 0, 0xF, 1, 1);
	llmcpu_x64_emit_u8(e, 0x19);
	llmcpu_x64_emit_u8(e, modrm(3, s, d));
	llmcpu_x64_emit_u8(e, lane);
}

/* ----- VEX.NDS.128.0F.WIG 58 /r : VADDPS xmm, xmm, xmm ------------------ */
void llmcpu_avx2_vaddps_xmm(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm a, llmcpu_ymm b)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t s1 = (uint8_t)a;
	const uint8_t s2 = (uint8_t)b;
	LLMCPU_CHECK(d < 8 && s1 < 8 && s2 < 8);

	llmcpu_avx2_vex2(e, vex_inv_high(d), vex_inv_vvvv(s1), 0, 0);
	llmcpu_x64_emit_u8(e, 0x58);
	llmcpu_x64_emit_u8(e, modrm(3, d, s2));
}

/* ----- VEX.NDS.256.0F.WIG 58 /r : VADDPS ymm, ymm, ymm ------------------ */
void llmcpu_avx2_vaddps_ymm(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm a, llmcpu_ymm b)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t s1 = (uint8_t)a;
	const uint8_t s2 = (uint8_t)b;
	LLMCPU_CHECK(d < 8 && s1 < 8 && s2 < 8);

	llmcpu_avx2_vex2(e, vex_inv_high(d), vex_inv_vvvv(s1), 1, 0);
	llmcpu_x64_emit_u8(e, 0x58);
	llmcpu_x64_emit_u8(e, modrm(3, d, s2));
}

/* ----- VEX.NDS.128.F2.0F.WIG 7C /r : VHADDPS xmm, xmm, xmm -------------- */
void llmcpu_avx2_vhaddps_xmm(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm a, llmcpu_ymm b)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t s1 = (uint8_t)a;
	const uint8_t s2 = (uint8_t)b;
	LLMCPU_CHECK(d < 8 && s1 < 8 && s2 < 8);

	llmcpu_avx2_vex2(e, vex_inv_high(d), vex_inv_vvvv(s1), 0, 3);
	llmcpu_x64_emit_u8(e, 0x7C);
	llmcpu_x64_emit_u8(e, modrm(3, d, s2));
}

/* ----- VEX.NDS.256.F2.0F.WIG 7C /r : VHADDPS ymm, ymm, ymm -------------- */
/* 256-bit form: hadd is performed per 128-bit lane (does NOT cross lanes). */
void llmcpu_avx2_vhaddps_ymm(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm a, llmcpu_ymm b)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t s1 = (uint8_t)a;
	const uint8_t s2 = (uint8_t)b;
	LLMCPU_CHECK(d < 8 && s1 < 8 && s2 < 8);

	llmcpu_avx2_vex2(e, vex_inv_high(d), vex_inv_vvvv(s1), 1, 3);
	llmcpu_x64_emit_u8(e, 0x7C);
	llmcpu_x64_emit_u8(e, modrm(3, d, s2));
}

/* ----- VEX.128.0F.WIG 11 /r : VMOVUPS m128, xmm ------------------------- */
void llmcpu_avx2_vmovups_xmm_store_basex4(llmcpu_x64_emitter* e, llmcpu_gpr base, llmcpu_gpr index, llmcpu_ymm src_xmm)
{
	const uint8_t s = (uint8_t)src_xmm;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(s < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);
	LLMCPU_CHECK((bs & 7) != 5);

	llmcpu_avx2_vex2(e, vex_inv_high(s), 0xF, 0, 0); /* pp = none, L=0 */
	llmcpu_x64_emit_u8(e, 0x11);
	llmcpu_x64_emit_u8(e, modrm(0, s, 4));
	llmcpu_x64_emit_u8(e, sib(2, ix, bs));
}

/* ----- VEX.128.F3.0F.WIG 11 /r : VMOVSS m32, xmm ------------------------ */
void llmcpu_avx2_vmovss_store_basex4(llmcpu_x64_emitter* e, llmcpu_gpr base, llmcpu_gpr index, llmcpu_ymm src_xmm)
{
	const uint8_t s = (uint8_t)src_xmm;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(s < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);
	LLMCPU_CHECK((bs & 7) != 5);

	llmcpu_avx2_vex2(e, vex_inv_high(s), 0xF, 0, 2); /* pp = F3 */
	llmcpu_x64_emit_u8(e, 0x11);
	llmcpu_x64_emit_u8(e, modrm(0, s, 4));
	llmcpu_x64_emit_u8(e, sib(2, ix, bs));
}

/* ----- VEX.128.0F.WIG 77 : VZEROUPPER ----------------------------------- */
void llmcpu_avx2_vzeroupper(llmcpu_x64_emitter* e)
{
	llmcpu_avx2_vex2(e, 1, 0xF, 0, 0);
	llmcpu_x64_emit_u8(e, 0x77);
}
