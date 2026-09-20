/* cpuid_win.c - the CPU check's reach into the processor with MSVC: CPUID and XGETBV through its intrinsics. FENCED:
 * with cpuid_posix.c, the only files that ask the processor what it has. Compiled without AVX flags. */

#include "runtime.h"

#include <intrin.h>

llmcpu_cpu_features llmcpu_cpu_detect(void)
{
	llmcpu_cpu_features f = {false, false, false};
	int regs[4] = {0, 0, 0, 0}; /* __cpuidex's own type: EAX, EBX, ECX, EDX */
	uint32_t ecx;
	uint32_t max_leaf;
	bool avx2_bit = false;
	bool ymm = false;

	__cpuidex(regs, 0, 0);
	max_leaf = (uint32_t)regs[0];
	__cpuidex(regs, 1, 0);
	ecx = (uint32_t)regs[2];
	f.fma = (ecx & (UINT32_C(1) << 12)) != 0;
	f.f16c = (ecx & (UINT32_C(1) << 29)) != 0;
	if (max_leaf >= 7)
	{
		__cpuidex(regs, 7, 0);
		avx2_bit = ((uint32_t)regs[1] & (UINT32_C(1) << 5)) != 0;
	}
	/* The OS must also save the YMM registers across context switches, which XCR0 bits 1 (SSE) and 2 (AVX) report;
	 * XGETBV may run only where CPUID says the OS enabled XSAVE (OSXSAVE, bit 27) and the CPU has AVX (bit 28). */
	if ((ecx & (UINT32_C(1) << 27)) != 0 && (ecx & (UINT32_C(1) << 28)) != 0)
	{
		const uint64_t xcr0 = (uint64_t)_xgetbv(0);
		ymm = (xcr0 & UINT64_C(6)) == UINT64_C(6);
	}
	f.avx2 = avx2_bit && ymm;
	f.fma = f.fma && ymm;
	return f;
}
