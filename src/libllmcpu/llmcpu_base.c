/* llmcpu_base.c - the trap: where libllmcpu stops the program on a broken invariant, after saying which and where. */

#include "llmcpu_base.h"

#include <stdio.h>
#include <stdlib.h>

_Noreturn void llmcpu_trap(const char* what, const char* file, int line)
{
	(void)fprintf(stderr, "llmcpu: check failed: %s at %s:%d\n", what, file, line);
	(void)fflush(stderr);
	abort();
}
