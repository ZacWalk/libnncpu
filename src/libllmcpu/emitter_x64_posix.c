/* emitter_x64_posix.c - the ABI shim of emitter_x64.h for System V x86-64 (Linux): it moves the integer
 * arguments into the Windows x64 registers the kernels are written for. FENCED: with emitter_x64_win.c, the platform's
 * choice of calling convention, which CMake makes by listing one of the two. */

#include "emitter_x64.h"

#include "llmcpu_base.h"

/* SysV -> Win64: rdi -> rcx, rsi -> rdx, rdx -> r8, rcx -> r9, emitted last register first, so that rdx and rcx are
 * read before they are overwritten. */
void llmcpu_x64_emit_win64_arg_shuffle(llmcpu_x64_emitter* e, int32_t n_int_args)
{
	LLMCPU_CHECK(e != NULL && n_int_args >= 0 && n_int_args <= 4);
	if (n_int_args >= 4)
	{
		/* mov r9, rcx   : REX.WB(49) 89 /r  ModRM 11 001 001 (C9) */
		llmcpu_x64_emit_u8(e, 0x49);
		llmcpu_x64_emit_u8(e, 0x89);
		llmcpu_x64_emit_u8(e, 0xC9);
	}
	if (n_int_args >= 3)
	{
		/* mov r8, rdx   : 49 89 D0 */
		llmcpu_x64_emit_u8(e, 0x49);
		llmcpu_x64_emit_u8(e, 0x89);
		llmcpu_x64_emit_u8(e, 0xD0);
	}
	if (n_int_args >= 2)
	{
		/* mov rdx, rsi  : 48 89 F2 */
		llmcpu_x64_emit_u8(e, 0x48);
		llmcpu_x64_emit_u8(e, 0x89);
		llmcpu_x64_emit_u8(e, 0xF2);
	}
	if (n_int_args >= 1)
	{
		/* mov rcx, rdi  : 48 89 F9 */
		llmcpu_x64_emit_u8(e, 0x48);
		llmcpu_x64_emit_u8(e, 0x89);
		llmcpu_x64_emit_u8(e, 0xF9);
	}
}
