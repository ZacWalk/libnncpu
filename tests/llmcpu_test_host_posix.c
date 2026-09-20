/* llmcpu_test_host_posix.c - the tests' reach into Linux: executable memory from anonymous mappings, the monotonic
 * clock, and a dispatch over pthreads. FENCED: with llmcpu_test_host_win.c, the tests' only system calls; CMake builds
 * the one for the host, with _DEFAULT_SOURCE, which -std=c17 needs to show glibc's MAP_ANONYMOUS and clock_gettime.
 * llmcpu runs on x86-64 alone, whose instruction fetch sees what was written, so flushing does nothing. */

#include "llmcpu_test_support.h"

#include <string.h>

#include <pthread.h>
#include <sys/mman.h>
#include <time.h>

dd_slice_u8 llmcpu_test_system_exec_alloc(void* ctx, size_t bytes)
{
	void* p;
	(void)ctx;
	p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	return p != MAP_FAILED ? dd_slice_u8_make((uint8_t*)p, bytes) : dd_slice_u8_make(NULL, 0);
}

bool llmcpu_test_system_exec_seal(void* ctx, dd_slice_u8 code)
{
	(void)ctx;
	/* code starts where exec_alloc's mapping does, on a page; mprotect takes the pages its length reaches into. */
	return mprotect(code.p, code.len, PROT_READ | PROT_EXEC) == 0;
}

void llmcpu_test_system_exec_free(void* ctx, dd_slice_u8 code)
{
	(void)ctx;
	(void)munmap(code.p, code.len);
}

void llmcpu_test_system_exec_flush(void* ctx, dd_view_u8 code)
{
	(void)ctx;
	(void)code;
}

uint64_t llmcpu_test_system_clock(void* ctx)
{
	struct timespec now;
	(void)ctx;
	if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
	{
		return 0;
	}
	return (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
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

static void* test_thread_main(void* arg)
{
	test_share_run((const test_share*)arg);
	return NULL;
}

static void test_threads_run(void* ctx, size_t count, dd_task_fn* task, void* task_ctx)
{
	const llmcpu_test_pool* pool = (const llmcpu_test_pool*)ctx;
	test_share shares[LLMCPU_TEST_MAX_THREADS];
	pthread_t threads[LLMCPU_TEST_MAX_THREADS];
	bool started[LLMCPU_TEST_MAX_THREADS];
	uint32_t width = pool->width < 1 ? 1u : pool->width;
	width = width > LLMCPU_TEST_MAX_THREADS ? (uint32_t)LLMCPU_TEST_MAX_THREADS : width;
	if (count == 0)
	{
		return;
	}
	memset(started, 0, sizeof started);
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
		started[w] = pthread_create(&threads[w], NULL, test_thread_main, &shares[w]) == 0;
	}
	test_share_run(&shares[0]);
	for (uint32_t w = 1; w < width; ++w)
	{
		if (started[w])
		{
			(void)pthread_join(threads[w], NULL);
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
