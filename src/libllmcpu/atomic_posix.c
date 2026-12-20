/* atomic_posix.c - the atomic 32-bit cells of atomic.h for GCC and Clang, through their __atomic builtins. FENCED: with
 * atomic_win.c, the only file in libllmcpu that uses the compiler's atomics. Compiled without AVX flags. */

#include "atomic.h"

#if defined(__GNUC__)

void llmcpu_atomic_store_u32(uint32_t* cell, uint32_t value)
{
	__atomic_store_n(cell, value, __ATOMIC_SEQ_CST);
}

uint32_t llmcpu_atomic_load_u32(const uint32_t* cell)
{
	return __atomic_load_n(cell, __ATOMIC_SEQ_CST);
}

#endif
