/* cpuid_posix.c - the CPU check's reach into the processor with GCC and Clang: CPUID through <cpuid.h> and XGETBV in
 * inline assembly. FENCED: with cpuid_win.c, the only files that ask the processor what it has. Compiled without AVX
 * flags. */

#include "runtime.h"

#include <cpuid.h>

static uint64_t llmcpu_xgetbv(uint32_t index)
{
	uint32_t eax = 0;
	uint32_t edx = 0;
	__asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(index));
	return ((uint64_t)edx << 32) | (uint64_t)eax;
}

llmcpu_cpu_features llmcpu_cpu_detect(void)
{
	llmcpu_cpu_features f = {false, false, false};
	uint32_t a = 0;
	uint32_t b = 0;
	uint32_t c = 0;
	uint32_t d = 0;
	uint32_t max_leaf;
	uint32_t ecx;
	bool avx2_bit = false;
	bool ymm = false;

	__cpuid_count(0u, 0u, a, b, c, d);
	max_leaf = a;
	__cpuid_count(1u, 0u, a, b, c, d);
	ecx = c;
	f.fma = (ecx & (UINT32_C(1) << 12)) != 0;
	f.f16c = (ecx & (UINT32_C(1) << 29)) != 0;
	if (max_leaf >= 7)
	{
		__cpuid_count(7u, 0u, a, b, c, d);
		avx2_bit = (b & (UINT32_C(1) << 5)) != 0;
	}
	/* The OS must also save the YMM registers across context switches, which XCR0 bits 1 (SSE) and 2 (AVX) report;
	 * XGETBV may run only where CPUID says the OS enabled XSAVE (OSXSAVE, bit 27) and the CPU has AVX (bit 28). */
	if ((ecx & (UINT32_C(1) << 27)) != 0 && (ecx & (UINT32_C(1) << 28)) != 0)
	{
		ymm = (llmcpu_xgetbv(0) & UINT64_C(6)) == UINT64_C(6);
	}
	f.avx2 = avx2_bit && ymm;
	f.fma = f.fma && ymm;
	return f;
}
