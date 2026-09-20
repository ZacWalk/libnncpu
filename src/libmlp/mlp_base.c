/* mlp_base.c - the trap: where mlp stops the program on a broken invariant, after saying which and where. */

#include "mlp_base.h"

#include <stdio.h>
#include <stdlib.h>

_Noreturn void mlp_trap(const char* what, const char* file, int line)
{
	(void)fprintf(stderr, "mlp: check failed: %s at %s:%d\n", what, file, line);
	(void)fflush(stderr);
	abort();
}
