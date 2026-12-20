/* atomic_win.c - the atomic 32-bit cells of atomic.h for MSVC, through its interlocked intrinsics. FENCED: with
 * atomic_posix.c, the only file in libllmcpu that uses the compiler's atomics. Compiled without AVX flags. */

#include "atomic.h"

#if defined(_MSC_VER)

#include <intrin.h>

void llmcpu_atomic_store_u32(uint32_t* cell, uint32_t value)
{
	/* The interlocked intrinsics take a 32-bit long, the width of a uint32_t cell. */
	(void)_InterlockedExchange((volatile long*)cell, (long)value);
}

uint32_t llmcpu_atomic_load_u32(const uint32_t* cell)
{
	return (uint32_t)__iso_volatile_load32((const volatile __int32*)cell);
}

#endif
