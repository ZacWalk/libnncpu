/* emitter_x64_win.c - the ABI shim of emitter_x64.h for Windows, whose x64 convention the kernels are written for:
 * nothing to shuffle. FENCED: with emitter_x64_posix.c, the platform's choice of calling convention, which CMake makes
 * by listing one of the two. */

#include "emitter_x64.h"

#include "llmcpu_base.h"

void llmcpu_x64_emit_win64_arg_shuffle(llmcpu_x64_emitter* e, int32_t n_int_args)
{
	LLMCPU_CHECK(e != NULL && n_int_args >= 0 && n_int_args <= 4);
}
