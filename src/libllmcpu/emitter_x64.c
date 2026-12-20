/* emitter_x64.c - the x86-64 encoders: REX, ModR/M, SIB, displacement and immediate bytes for the integer and scalar
 * instructions the kernels use. Every byte goes through put(), so a write never leaves the code slice. */

#include "emitter_x64.h"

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

/* Appends all of bytes, or sets the sticky overflow and appends nothing. */
static void put(llmcpu_x64_emitter* e, dd_view_u8 bytes)
{
	if (e->overflow || bytes.len > e->code.len - e->len)
	{
		e->overflow = true;
		return;
	}
	llmcpu_slice_u8_copy(llmcpu_slice_u8_sub(e->code, e->len, bytes.len), bytes);
	e->len += bytes.len;
}

void llmcpu_x64_emitter_init(llmcpu_x64_emitter* e, dd_slice_u8 code)
{
	e->code = code;
	e->len = 0;
	e->overflow = false;
}

size_t llmcpu_x64_emitter_len(const llmcpu_x64_emitter* e)
{
	return e->len;
}

dd_slice_u8 llmcpu_x64_emitter_code(const llmcpu_x64_emitter* e)
{
	return llmcpu_slice_u8_sub(e->code, 0, e->len);
}

void llmcpu_x64_emit_bytes(llmcpu_x64_emitter* e, dd_view_u8 bytes)
{
	put(e, bytes);
}

void llmcpu_x64_emit_u8(llmcpu_x64_emitter* e, uint8_t value)
{
	put(e, dd_view_u8_make(&value, 1));
}

void llmcpu_x64_emit_u32(llmcpu_x64_emitter* e, uint32_t value)
{
	const uint8_t b[4] = {(uint8_t)value, (uint8_t)(value >> 8), (uint8_t)(value >> 16), (uint8_t)(value >> 24)};
	put(e, dd_view_u8_make(b, 4));
}

void llmcpu_x64_emit_u64(llmcpu_x64_emitter* e, uint64_t value)
{
	llmcpu_x64_emit_u32(e, (uint32_t)value);
	llmcpu_x64_emit_u32(e, (uint32_t)(value >> 32));
}

void llmcpu_x64_mov_r32_imm32(llmcpu_x64_emitter* e, llmcpu_gpr dst, uint32_t imm)
{
	const uint8_t r = (uint8_t)dst;
	LLMCPU_CHECK(r < 8);
	llmcpu_x64_emit_u8(e, (uint8_t)(0xB8 + (r & 7)));
	llmcpu_x64_emit_u32(e, imm);
}

void llmcpu_x64_xor_r32_r32(llmcpu_x64_emitter* e, llmcpu_gpr dst, llmcpu_gpr src)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t s = (uint8_t)src;
	LLMCPU_CHECK(d < 8 && s < 8);
	/* 31 /r : xor r/m32, r32. ModRM: reg=src, rm=dst. */
	llmcpu_x64_emit_u8(e, 0x31);
	llmcpu_x64_emit_u8(e, modrm(3, s, d));
}

void llmcpu_x64_mov_r64_r64_srcext_ok(llmcpu_x64_emitter* e, llmcpu_gpr dst_low8, llmcpu_gpr src_any)
{
	const uint8_t d = (uint8_t)dst_low8;
	const uint8_t s = (uint8_t)src_any;
	LLMCPU_CHECK(d < 8);
	/* REX.W=1, REX.R=src high bit, REX.B=dst high bit (=0 here). */
	llmcpu_x64_emit_u8(e, (uint8_t)(0x48 | (((s >> 3) & 1) << 2)));
	llmcpu_x64_emit_u8(e, 0x89); /* mov r/m64, r64 */
	llmcpu_x64_emit_u8(e, modrm(3, s & 7, d));
}

void llmcpu_x64_mov_r64_load_disp8(llmcpu_x64_emitter* e, llmcpu_gpr dst, llmcpu_gpr base, int8_t disp)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t b = (uint8_t)base;
	llmcpu_x64_emit_u8(e, (uint8_t)(0x48 | (((d >> 3) & 1) << 2) | ((b >> 3) & 1)));
	llmcpu_x64_emit_u8(e, 0x8B);
	llmcpu_x64_emit_u8(e, modrm(1, d & 7, (b & 7) == 4 ? 4 : b & 7));
	if ((b & 7) == 4)
	{
		llmcpu_x64_emit_u8(e, sib(0, 4, b));
	}
	llmcpu_x64_emit_u8(e, (uint8_t)disp);
}

void llmcpu_x64_add_r64_imm8(llmcpu_x64_emitter* e, llmcpu_gpr dst, int8_t imm)
{
	const uint8_t d = (uint8_t)dst;
	LLMCPU_CHECK(d < 8);
	llmcpu_x64_emit_u8(e, 0x48); /* REX.W */
	llmcpu_x64_emit_u8(e, 0x83); /* 83 /0 ib */
	llmcpu_x64_emit_u8(e, modrm(3, 0, d));
	llmcpu_x64_emit_u8(e, (uint8_t)imm);
}

void llmcpu_x64_add_r64_imm32(llmcpu_x64_emitter* e, llmcpu_gpr dst, int32_t imm)
{
	const uint8_t d = (uint8_t)dst;
	LLMCPU_CHECK(d < 8);
	llmcpu_x64_emit_u8(e, 0x48); /* REX.W */
	llmcpu_x64_emit_u8(e, 0x81); /* 81 /0 id */
	llmcpu_x64_emit_u8(e, modrm(3, 0, d));
	llmcpu_x64_emit_u32(e, (uint32_t)imm);
}

void llmcpu_x64_cmp_r64_imm32(llmcpu_x64_emitter* e, llmcpu_gpr dst, int32_t imm)
{
	const uint8_t d = (uint8_t)dst;
	LLMCPU_CHECK(d < 8);
	llmcpu_x64_emit_u8(e, 0x48); /* REX.W */
	llmcpu_x64_emit_u8(e, 0x81); /* 81 /7 id */
	llmcpu_x64_emit_u8(e, modrm(3, 7, d));
	llmcpu_x64_emit_u32(e, (uint32_t)imm);
}

void llmcpu_x64_cmp_r64_r64(llmcpu_x64_emitter* e, llmcpu_gpr dst, llmcpu_gpr src)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t s = (uint8_t)src;
	llmcpu_x64_emit_u8(e, (uint8_t)(0x48 | (((s >> 3) & 1) << 2) | ((d >> 3) & 1)));
	llmcpu_x64_emit_u8(e, 0x39);
	llmcpu_x64_emit_u8(e, modrm(3, s & 7, d & 7));
}

void llmcpu_x64_lea_r32_base_index(llmcpu_x64_emitter* e, llmcpu_gpr dst, llmcpu_gpr base, llmcpu_gpr index)
{
	const uint8_t d = (uint8_t)dst;
	const uint8_t b = (uint8_t)base;
	const uint8_t i = (uint8_t)index;
	LLMCPU_CHECK(d < 8 && b < 8 && i < 8);
	LLMCPU_CHECK(i != LLMCPU_GPR_RSP);

	llmcpu_x64_emit_u8(e, 0x8D);
	llmcpu_x64_emit_u8(e, modrm(0, d, 4));
	llmcpu_x64_emit_u8(e, sib(0, i, b));
}

void llmcpu_x64_push_r64(llmcpu_x64_emitter* e, llmcpu_gpr r)
{
	const uint8_t v = (uint8_t)r;
	LLMCPU_CHECK(v < 8);
	llmcpu_x64_emit_u8(e, (uint8_t)(0x50 + v));
}

void llmcpu_x64_pop_r64(llmcpu_x64_emitter* e, llmcpu_gpr r)
{
	const uint8_t v = (uint8_t)r;
	LLMCPU_CHECK(v < 8);
	llmcpu_x64_emit_u8(e, (uint8_t)(0x58 + v));
}

void llmcpu_x64_jl_rel8(llmcpu_x64_emitter* e, int8_t disp)
{
	llmcpu_x64_emit_u8(e, 0x7C);
	llmcpu_x64_emit_u8(e, (uint8_t)disp);
}

void llmcpu_x64_jl_rel32(llmcpu_x64_emitter* e, int32_t disp)
{
	llmcpu_x64_emit_u8(e, 0x0F);
	llmcpu_x64_emit_u8(e, 0x8C);
	llmcpu_x64_emit_u32(e, (uint32_t)disp);
}

void llmcpu_x64_jl_back(llmcpu_x64_emitter* e, size_t target)
{
	/* A displacement counts from the end of the instruction: 2 bytes after rel8, 6 after rel32. */
	const ptrdiff_t disp8 = (ptrdiff_t)target - ((ptrdiff_t)e->len + 2);
	if (disp8 >= -128 && disp8 <= 127)
	{
		llmcpu_x64_jl_rel8(e, (int8_t)disp8);
		return;
	}
	const ptrdiff_t disp32 = (ptrdiff_t)target - ((ptrdiff_t)e->len + 6);
	LLMCPU_CHECK(disp32 >= INT32_MIN && disp32 <= INT32_MAX);
	llmcpu_x64_jl_rel32(e, (int32_t)disp32);
}

void llmcpu_x64_ret(llmcpu_x64_emitter* e)
{
	llmcpu_x64_emit_u8(e, 0xC3);
}
