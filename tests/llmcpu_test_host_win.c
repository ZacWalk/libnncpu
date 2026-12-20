/* llmcpu_test_host_win.c - the tests' reach into Windows: executable memory from VirtualAlloc, the performance counter,
 * and a dispatch over threads from CreateThread. FENCED: with llmcpu_test_host_posix.c, the tests' only system calls;
 * CMake builds the one for the host, with WIN32_LEAN_AND_MEAN. */

#include "llmcpu_test_support.h"

#include <string.h>

#include <windows.h>

dd_slice_u8 llmcpu_test_system_exec_alloc(void* ctx, size_t bytes)
{
	void* p;
	(void)ctx;
	p = VirtualAlloc(NULL, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
	return p != NULL ? dd_slice_u8_make((uint8_t*)p, bytes) : dd_slice_u8_make(NULL, 0);
}

bool llmcpu_test_system_exec_seal(void* ctx, dd_slice_u8 code)
{
	DWORD old = 0; /* VirtualProtect's out-parameter; the old protection is not used */
	(void)ctx;
	return VirtualProtect(code.p, code.len, PAGE_EXECUTE_READ, &old) != 0;
}

void llmcpu_test_system_exec_free(void* ctx, dd_slice_u8 code)
{
	(void)ctx;
	(void)VirtualFree(code.p, 0, MEM_RELEASE);
}

void llmcpu_test_system_exec_flush(void* ctx, dd_view_u8 code)
{
	(void)ctx;
	(void)FlushInstructionCache(GetCurrentProcess(), code.p, code.len);
}

uint64_t llmcpu_test_system_clock(void* ctx)
{
	LARGE_INTEGER counter;
	LARGE_INTEGER frequency;
	uint64_t ticks;
	uint64_t hz;
	(void)ctx;
	(void)QueryPerformanceCounter(&counter);
	(void)QueryPerformanceFrequency(&frequency);
	ticks = (uint64_t)counter.QuadPart;
	hz = (uint64_t)frequency.QuadPart;
	return (ticks / hz) * UINT64_C(1000000000) + (ticks % hz) * UINT64_C(1000000000) / hz;
}

/* One thread's share of a dispatch: tasks worker, worker + width, ... */
typedef struct test_share
{
	dd_task_fn* task;
	void* task_ctx;
	size_t count;
	uint32_t width;
	uint32_t worker;
} test_share;

static void test_share_run(const test_share* share)
{
	for (size_t i = share->worker; i < share->count; i += share->width)
	{
		share->task(share->task_ctx, i, share->worker);
	}
}

static DWORD WINAPI test_thread_main(LPVOID arg)
{
	test_share_run((const test_share*)arg);
	return 0;
}

static void test_threads_run(void* ctx, size_t count, dd_task_fn* task, void* task_ctx)
{
	const llmcpu_test_pool* pool = (const llmcpu_test_pool*)ctx;
	test_share shares[LLMCPU_TEST_MAX_THREADS];
	HANDLE threads[LLMCPU_TEST_MAX_THREADS];
	uint32_t width = pool->width < 1 ? 1u : pool->width;
	width = width > LLMCPU_TEST_MAX_THREADS ? (uint32_t)LLMCPU_TEST_MAX_THREADS : width;
	if (count == 0)
	{
		return;
	}
	memset(threads, 0, sizeof threads);
	for (uint32_t w = 0; w < width; ++w)
	{
		shares[w].task = task;
		shares[w].task_ctx = task_ctx;
		shares[w].count = count;
		shares[w].width = width;
		shares[w].worker = w;
	}
	for (uint32_t w = 1; w < width; ++w)
	{
		threads[w] = CreateThread(NULL, 0, test_thread_main, &shares[w], 0, NULL);
	}
	test_share_run(&shares[0]);
	for (uint32_t w = 1; w < width; ++w)
	{
		if (threads[w] != NULL)
		{
			(void)WaitForSingleObject(threads[w], INFINITE);
			(void)CloseHandle(threads[w]);
		}
		else
		{
			test_share_run(&shares[w]);
		}
	}
}

dd_dispatch llmcpu_test_threads(llmcpu_test_pool* pool)
{
	dd_dispatch d;
	d.run = test_threads_run;
	d.ctx = pool;
	d.width = pool->width < 1                         ? 1u
	          : pool->width > LLMCPU_TEST_MAX_THREADS ? (uint32_t)LLMCPU_TEST_MAX_THREADS
	                                                  : pool->width;
	return d;
}
