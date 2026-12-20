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

static uint8_t reg_id(llmcpu_ymm r)
{
	return (uint8_t)r;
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

/* ----- VEX.DDS.256.66.0F38.W0 B8 /r : VFMADD231PS ymm, ymm, [base+ix*4+d8] */
void llmcpu_avx2_vfmadd231ps_ymm_mem_basex4_disp8(llmcpu_x64_emitter* e, llmcpu_ymm acc, llmcpu_ymm a, llmcpu_gpr base,
                                                  llmcpu_gpr index, int8_t disp)
{
	const uint8_t d = (uint8_t)acc;
	const uint8_t s1 = (uint8_t)a;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(d < 8 && s1 < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);

	llmcpu_avx2_vex3(e, vex_inv_high(d), 1, vex_inv_high(bs), 2, 0, vex_inv_vvvv(s1), 1, 1);
	llmcpu_x64_emit_u8(e, 0xB8);
	llmcpu_x64_emit_u8(e, modrm(1, d, 4));
	llmcpu_x64_emit_u8(e, sib(2, ix, bs));
	llmcpu_x64_emit_u8(e, (uint8_t)disp);
}

/* ----- VEX.DDS.256.66.0F38.W0 B8 /r : VFMADD231PS ymm, ymm, [base+ix*8] - */
void llmcpu_avx2_vfmadd231ps_ymm_mem_basex8(llmcpu_x64_emitter* e, llmcpu_ymm acc, llmcpu_ymm a, llmcpu_gpr base,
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
	llmcpu_x64_emit_u8(e, sib(3, ix, bs));
}

/* ----- VEX.DDS.256.66.0F38.W0 B8 /r : VFMADD231PS ymm, ymm, [base+ix*8+d8] */
void llmcpu_avx2_vfmadd231ps_ymm_mem_basex8_disp8(llmcpu_x64_emitter* e, llmcpu_ymm acc, llmcpu_ymm a, llmcpu_gpr base,
                                                  llmcpu_gpr index, int8_t disp)
{
	const uint8_t d = (uint8_t)acc;
	const uint8_t s1 = (uint8_t)a;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(d < 8 && s1 < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);

	llmcpu_avx2_vex3(e, vex_inv_high(d), 1, vex_inv_high(bs), 2, 0, vex_inv_vvvv(s1), 1, 1);
	llmcpu_x64_emit_u8(e, 0xB8);
	llmcpu_x64_emit_u8(e, modrm(1, d, 4));
	llmcpu_x64_emit_u8(e, sib(3, ix, bs));
	llmcpu_x64_emit_u8(e, (uint8_t)disp);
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
/* 8 packed signed bytes in [base + index] -> 8 sign-extended dwords in ymm. */
void llmcpu_avx2_vpmovsxbd_ymm_load_basex1(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base, llmcpu_gpr index)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(d < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);
	/* base = RBP/R13 needs the disp8 form; not implemented. */
	LLMCPU_CHECK((bs & 7) != 5);

	llmcpu_avx2_vex3(e, vex_inv_high(d), 1, vex_inv_high(bs), 2, 0, 0xF, 1, 1);
	llmcpu_x64_emit_u8(e, 0x21);
	llmcpu_x64_emit_u8(e, modrm(0, d, 4)); /* SIB follows */
	llmcpu_x64_emit_u8(e, sib(0, ix, bs)); /* scale = *1 */
}

/* ----- VPMOVSXBD ymm, [base + index + disp8] ---------------------------- */
void llmcpu_avx2_vpmovsxbd_ymm_load_basex1_disp8(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base,
                                                 llmcpu_gpr index, int8_t disp)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(d < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);

	llmcpu_avx2_vex3(e, vex_inv_high(d), 1, vex_inv_high(bs), 2, 0, 0xF, 1, 1);
	llmcpu_x64_emit_u8(e, 0x21);
	llmcpu_x64_emit_u8(e, modrm(1, d, 4));
	llmcpu_x64_emit_u8(e, sib(0, ix, bs));
	llmcpu_x64_emit_u8(e, (uint8_t)disp);
}

/* ----- VEX.256.66.0F38.W0 31 /r : VPMOVZXBD ymm, m64 (SIB index*1) ------- */
/* 8 packed unsigned bytes in [base + index] -> 8 zero-extended dwords. */
void llmcpu_avx2_vpmovzxbd_ymm_load_basex1(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base, llmcpu_gpr index)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(d < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);
	/* base = RBP/R13 needs the disp8 form; not implemented. */
	LLMCPU_CHECK((bs & 7) != 5);

	llmcpu_avx2_vex3(e, vex_inv_high(d), 1, vex_inv_high(bs), 2, 0, 0xF, 1, 1);
	llmcpu_x64_emit_u8(e, 0x31);
	llmcpu_x64_emit_u8(e, modrm(0, d, 4));
	llmcpu_x64_emit_u8(e, sib(0, ix, bs));
}

/* ----- VPMOVZXBD ymm, [base + index + disp8] ---------------------------- */
void llmcpu_avx2_vpmovzxbd_ymm_load_basex1_disp8(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base,
                                                 llmcpu_gpr index, int8_t disp)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(d < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);

	llmcpu_avx2_vex3(e, vex_inv_high(d), 1, vex_inv_high(bs), 2, 0, 0xF, 1, 1);
	llmcpu_x64_emit_u8(e, 0x31);
	llmcpu_x64_emit_u8(e, modrm(1, d, 4));
	llmcpu_x64_emit_u8(e, sib(0, ix, bs));
	llmcpu_x64_emit_u8(e, (uint8_t)disp);
}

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
/* dst encoded in vvvv, src in modrm.rm, /2 in modrm.reg. */
void llmcpu_avx2_vpsrld_ymm_imm8(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm src, uint8_t imm)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t s = (uint8_t)src;
	LLMCPU_CHECK(d < 8 && s < 8);

	llmcpu_avx2_vex2(e, 1, vex_inv_vvvv(d), 1, 1);
	llmcpu_x64_emit_u8(e, 0x72);
	llmcpu_x64_emit_u8(e, modrm(3, 2, s));
	llmcpu_x64_emit_u8(e, imm);
}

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
/* Broadcasts one 16-bit word to all 16 lanes. With a following `vpslld ymm, ymm, 16` this lands a bf16 value in the
 * high half of every dword, i.e. broadcasts it as f32. */
void llmcpu_avx2_vpbroadcastw_ymm_load_base(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_gpr base)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t bs = (uint8_t)base;
	LLMCPU_CHECK(d < 8 && bs < 8);
	/* base = RSP/R12 needs a SIB; not implemented. */
	LLMCPU_CHECK((bs & 7) != 4);
	/* base = RBP/R13 needs disp8; not implemented. */
	LLMCPU_CHECK((bs & 7) != 5);

	llmcpu_avx2_vex3(e, vex_inv_high(d), 1, vex_inv_high(bs), 2, 0, 0xF, 1, 1);
	llmcpu_x64_emit_u8(e, 0x79);
	llmcpu_x64_emit_u8(e, modrm(0, d, bs));
}

/* ----- VEX.256.0F.WIG 5B /r : VCVTDQ2PS ymm, ymm ----------------------- */
/* 8 packed signed dwords -> 8 packed single-precision floats. */
void llmcpu_avx2_vcvtdq2ps_ymm_ymm(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm src)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t s = (uint8_t)src;
	LLMCPU_CHECK(d < 8 && s < 8);

	llmcpu_avx2_vex2(e, vex_inv_high(d), 0xF, 1, 0); /* L=1 (256), pp=none */
	llmcpu_x64_emit_u8(e, 0x5B);
	llmcpu_x64_emit_u8(e, modrm(3, d, s));
}

/* ----- VEX.NDS.256.0F.WIG 59 /r : VMULPS ymm, ymm, ymm ------------------ */
void llmcpu_avx2_vmulps_ymm_ymm_ymm(llmcpu_x64_emitter* e, llmcpu_ymm dst, llmcpu_ymm a, llmcpu_ymm b)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t s1 = (uint8_t)a;
	const uint8_t s2 = (uint8_t)b;
	LLMCPU_CHECK(d < 8 && s1 < 8 && s2 < 8);

	llmcpu_avx2_vex2(e, vex_inv_high(d), vex_inv_vvvv(s1), 1, 0); /* L=1, pp=none */
	llmcpu_x64_emit_u8(e, 0x59);
	llmcpu_x64_emit_u8(e, modrm(3, d, s2));
}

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

void llmcpu_avx2_vmovups_xmm_load_basex4_disp8(llmcpu_x64_emitter* e, llmcpu_ymm dst_xmm, llmcpu_gpr base,
                                               llmcpu_gpr index, int8_t disp)
{
	const uint8_t d = (uint8_t)dst_xmm;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(d < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);

	llmcpu_avx2_vex2(e, vex_inv_high(d), 0xF, 0, 0);
	llmcpu_x64_emit_u8(e, 0x10);
	llmcpu_x64_emit_u8(e, modrm(1, d, 4));
	llmcpu_x64_emit_u8(e, sib(2, ix, bs));
	llmcpu_x64_emit_u8(e, (uint8_t)disp);
}

void llmcpu_avx2_vmovups_xmm_store_basex4_disp8(llmcpu_x64_emitter* e, llmcpu_gpr base, llmcpu_gpr index, int8_t disp,
                                                llmcpu_ymm src_xmm)
{
	const uint8_t s = (uint8_t)src_xmm;
	const uint8_t bs = (uint8_t)base;
	const uint8_t ix = (uint8_t)index;
	LLMCPU_CHECK(s < 8 && bs < 8 && ix < 8);
	LLMCPU_CHECK(ix != LLMCPU_GPR_RSP);

	llmcpu_avx2_vex2(e, vex_inv_high(s), 0xF, 0, 0);
	llmcpu_x64_emit_u8(e, 0x11);
	llmcpu_x64_emit_u8(e, modrm(1, s, 4));
	llmcpu_x64_emit_u8(e, sib(2, ix, bs));
	llmcpu_x64_emit_u8(e, (uint8_t)disp);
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

/* ---- register-general forms ---- */

/* Register operands: reg in ModR/M.reg, rm in ModR/M.rm, vvvv in the VEX prefix. Always VEX3. */
static void g_rr(llmcpu_x64_emitter* e, uint8_t map, uint8_t pp, uint8_t l, uint8_t opc, uint8_t reg, uint8_t vvvv,
                 uint8_t rm)
{
	llmcpu_avx2_vex3(e, vex_inv_high(reg), 1, vex_inv_high(rm), map, 0, vex_inv_vvvv(vvvv), l, pp);
	llmcpu_x64_emit_u8(e, opc);
	llmcpu_x64_emit_u8(e, modrm(3, reg, rm));
}

/* A memory operand in place of rm: base, optional index, and the shortest displacement that fits. */
static void g_rm(llmcpu_x64_emitter* e, uint8_t map, uint8_t pp, uint8_t l, uint8_t opc, uint8_t reg, uint8_t vvvv,
                 llmcpu_vmem m)
{
	const uint8_t bs = (uint8_t)m.base;
	const uint8_t ix = (uint8_t)m.index;
	const bool has_index = m.index != LLMCPU_GPR_RSP;
	LLMCPU_CHECK(m.scale <= 3);
	llmcpu_avx2_vex3(e, vex_inv_high(reg), (uint8_t)(has_index ? vex_inv_high(ix) : 1), vex_inv_high(bs), map, 0,
	                 vex_inv_vvvv(vvvv), l, pp);
	llmcpu_x64_emit_u8(e, opc);
	/* RBP/R13 as base has no disp-less form; RSP/R12 always need a SIB. */
	const uint32_t mod = (m.disp == 0 && (bs & 7) != 5) ? 0u : (m.disp >= -128 && m.disp <= 127) ? 1u : 2u;
	const bool use_sib = has_index || (bs & 7) == 4;
	llmcpu_x64_emit_u8(e, modrm(mod, reg, use_sib ? 4 : bs));
	if (use_sib)
	{
		llmcpu_x64_emit_u8(e, sib(m.scale, has_index ? ix : 4, bs));
	}
	if (mod == 1)
	{
		llmcpu_x64_emit_u8(e, (uint8_t)m.disp);
	}
	if (mod == 2)
	{
		llmcpu_x64_emit_u32(e, (uint32_t)m.disp);
	}
}

/* VEX.256.0F 57 / 58 / 59 / 5B : VXORPS, VADDPS, VMULPS, VCVTDQ2PS */
void llmcpu_avx2_g_vxorps(llmcpu_x64_emitter* e, llmcpu_ymm d, llmcpu_ymm a, llmcpu_ymm b)
{
	g_rr(e, 1, 0, 1, 0x57, reg_id(d), reg_id(a), reg_id(b));
}

void llmcpu_avx2_g_vaddps(llmcpu_x64_emitter* e, llmcpu_ymm d, llmcpu_ymm a, llmcpu_ymm b)
{
	g_rr(e, 1, 0, 1, 0x58, reg_id(d), reg_id(a), reg_id(b));
}

void llmcpu_avx2_g_vaddps_xmm(llmcpu_x64_emitter* e, llmcpu_ymm d, llmcpu_ymm a, llmcpu_ymm b)
{
	g_rr(e, 1, 0, 0, 0x58, reg_id(d), reg_id(a), reg_id(b));
}

void llmcpu_avx2_g_vmulps(llmcpu_x64_emitter* e, llmcpu_ymm d, llmcpu_ymm a, llmcpu_ymm b)
{
	g_rr(e, 1, 0, 1, 0x59, reg_id(d), reg_id(a), reg_id(b));
}

void llmcpu_avx2_g_vcvtdq2ps(llmcpu_x64_emitter* e, llmcpu_ymm d, llmcpu_ymm s)
{
	g_rr(e, 1, 0, 1, 0x5B, reg_id(d), 0, reg_id(s));
}

/* VEX.128.F2.0F 7C : VHADDPS xmm */
void llmcpu_avx2_g_vhaddps_xmm(llmcpu_x64_emitter* e, llmcpu_ymm d, llmcpu_ymm a, llmcpu_ymm b)
{
	g_rr(e, 1, 3, 0, 0x7C, reg_id(d), reg_id(a), reg_id(b));
}

/* VEX.256.66.0F 72 /6 ib (VPSLLD), /2 ib (VPSRLD): the destination is vvvv. */
void llmcpu_avx2_g_vpslld(llmcpu_x64_emitter* e, llmcpu_ymm d, llmcpu_ymm s, uint8_t imm)
{
	g_rr(e, 1, 1, 1, 0x72, 6, reg_id(d), reg_id(s));
	llmcpu_x64_emit_u8(e, imm);
}

void llmcpu_avx2_g_vpsrld(llmcpu_x64_emitter* e, llmcpu_ymm d, llmcpu_ymm s, uint8_t imm)
{
	g_rr(e, 1, 1, 1, 0x72, 2, reg_id(d), reg_id(s));
	llmcpu_x64_emit_u8(e, imm);
}

/* VEX.256.66.0F3A.W0 19 /r ib : VEXTRACTF128 xmm/m128, ymm (source in reg) */
void llmcpu_avx2_g_vextractf128(llmcpu_x64_emitter* e, llmcpu_ymm d_xmm, llmcpu_ymm s, uint8_t lane)
{
	g_rr(e, 3, 1, 1, 0x19, reg_id(s), 0, reg_id(d_xmm));
	llmcpu_x64_emit_u8(e, lane);
}

/* VEX.256.66.0F38.W0 B8 : VFMADD231PS ymm, ymm, m256 */
void llmcpu_avx2_g_vfmadd231ps(llmcpu_x64_emitter* e, llmcpu_ymm acc, llmcpu_ymm a, llmcpu_vmem m)
{
	g_rm(e, 2, 1, 1, 0xB8, reg_id(acc), reg_id(a), m);
}

/* VEX.256.66.0F38 21 / 31 / 79 : VPMOVSXBD, VPMOVZXBD, VPBROADCASTW */
void llmcpu_avx2_g_vpmovsxbd(llmcpu_x64_emitter* e, llmcpu_ymm d, llmcpu_vmem m)
{
	g_rm(e, 2, 1, 1, 0x21, reg_id(d), 0, m);
}

void llmcpu_avx2_g_vpmovzxbd(llmcpu_x64_emitter* e, llmcpu_ymm d, llmcpu_vmem m)
{
	g_rm(e, 2, 1, 1, 0x31, reg_id(d), 0, m);
}

void llmcpu_avx2_g_vpbroadcastw(llmcpu_x64_emitter* e, llmcpu_ymm d, llmcpu_vmem m)
{
	g_rm(e, 2, 1, 1, 0x79, reg_id(d), 0, m);
}

/* VEX.LIG.F3.0F 11 : VMOVSS m32, xmm ; VEX.128.0F 11 / 10 : VMOVUPS m128 */
void llmcpu_avx2_g_vmovss_store(llmcpu_x64_emitter* e, llmcpu_vmem m, llmcpu_ymm s)
{
	g_rm(e, 1, 2, 0, 0x11, reg_id(s), 0, m);
}

void llmcpu_avx2_g_vmovups_xmm_store(llmcpu_x64_emitter* e, llmcpu_vmem m, llmcpu_ymm s)
{
	g_rm(e, 1, 0, 0, 0x11, reg_id(s), 0, m);
}

void llmcpu_avx2_g_vmovups_xmm_load(llmcpu_x64_emitter* e, llmcpu_ymm d, llmcpu_vmem m)
{
	g_rm(e, 1, 0, 0, 0x10, reg_id(d), 0, m);
}
