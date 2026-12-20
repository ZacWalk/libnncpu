/* host.c - the threads and the host table the app gives libllmcpu, all from libdesktop's sys; see host.h. */

#include "host.h"

#include "cli.h"

#include "libdesktop/sys/cpu.h"
#include "libdesktop/sys/memory.h"
#include "libdesktop/sys/system.h"
#include "libdesktop/sys/time.h"

#include <string.h>

/* ---- Executable memory and the clock ---------------------------------------------------------------------------- */

/* n rounded up to a multiple of unit, a power of two that sys gives. */
static size_t app_round_up(size_t n, size_t unit)
{
	return (n + unit - 1) & ~(unit - 1);
}

/* The reservation holds whole allocation granules; its first bytes, rounded up to pages, are committed read-write. */
dd_slice_u8 app_exec_alloc(void* ctx, size_t bytes)
{
	const dd_slice_u8 none = dd_slice_u8_make(NULL, 0);
	dd_slice_u8 reservation = dd_slice_u8_make(NULL, 0);
	(void)ctx;
	if (bytes == 0 || sys_pages_reserve(bytes, &reservation, NULL) != DD_OK)
	{
		return none;
	}
	if (sys_pages_commit(dd_slice_u8_make(reservation.p, app_round_up(bytes, sys_page_size())), SYS_PAGE_READ_WRITE,
	                     NULL) != DD_OK)
	{
		/* Nothing was given out, and a reservation the system will not take back is lost either way. */
		(void)sys_pages_release(reservation, NULL);
		return none;
	}
	return dd_slice_u8_make(reservation.p, bytes);
}

/* The code's pages become read-execute, never to be written again. */
bool app_exec_seal(void* ctx, dd_slice_u8 code)
{
	(void)ctx;
	if (code.p == NULL)
	{
		return false;
	}
	if (code.len == 0)
	{
		return true;
	}
	return sys_pages_protect(dd_slice_u8_make(code.p, app_round_up(code.len, sys_page_size())), SYS_PAGE_READ_EXECUTE,
	                         NULL) == DD_OK;
}

/* The library gives back the region app_exec_alloc returned, whole, so its reservation is the granules its length
 * rounds up to. */
void app_exec_free(void* ctx, dd_slice_u8 code)
{
	(void)ctx;
	if (code.p == NULL || code.len == 0)
	{
		return;
	}
	/* The pages are not used again whether or not the system takes them back. */
	(void)sys_pages_release(dd_slice_u8_make(code.p, app_round_up(code.len, sys_allocation_granularity())), NULL);
}

void app_exec_flush(void* ctx, dd_view_u8 code)
{
	(void)ctx;
	sys_icache_flush(code);
}

uint64_t app_monotonic_ns(void* ctx)
{
	(void)ctx;
	return sys_monotonic_ns();
}

llmcpu_host app_host_table(void (*on_log)(void*, llmcpu_log_level, dd_string), void* ctx)
{
	llmcpu_host host;
	memset(&host, 0, sizeof host);
	host.exec_alloc = app_exec_alloc;
	host.exec_seal = app_exec_seal;
	host.exec_free = app_exec_free;
	host.exec_flush = app_exec_flush;
	host.monotonic_ns = app_monotonic_ns;
	host.log = on_log;
	host.ctx = ctx;
	return host;
}

/* ---- The threads ------------------------------------------------------------------------------------------------ */

/* LLMCPU_THREADS when it holds a positive whole number, at most APP_MAX_THREADS; else 0. */
static uint32_t app_env_threads(void)
{
	uint8_t storage[64];
	dd_string value = dd_string_make(NULL, 0);
	int64_t n = 0;
	if (sys_env_get((dd_string)DD_STR("LLMCPU_THREADS"), dd_slice_u8_make(storage, sizeof storage), &value, NULL,
	                NULL) != DD_OK ||
	    value.len == 0 || !app_parse_i64(value, &n) || n <= 0)
	{
		return 0;
	}
	return n > (int64_t)APP_MAX_THREADS ? (uint32_t)APP_MAX_THREADS : (uint32_t)n;
}

uint32_t app_host_default_threads(void)
{
	const uint32_t from_env = app_env_threads();
	if (from_env != 0)
	{
		return from_env;
	}
	const uint32_t cpus = sys_cpu_count();
	return cpus == 0 ? 1u : (cpus < 8u ? cpus : 8u);
}

void app_host_start(app_host* host, uint32_t threads)
{
	uint32_t n = threads == 0 ? app_host_default_threads() : threads;
	if (n > (uint32_t)APP_MAX_THREADS)
	{
		n = (uint32_t)APP_MAX_THREADS;
	}
	/* A pool that cannot start keeps the caller alone, and every task runs on the calling thread. */
	(void)sys_pool_start(&host->pool, n, NULL);
}

void app_host_stop(app_host* host)
{
	sys_pool_stop(&host->pool);
}

uint32_t app_host_threads(const app_host* host)
{
	return sys_pool_participants(&host->pool);
}

dd_dispatch app_host_dispatch(app_host* host)
{
	return sys_pool_dispatch(&host->pool);
}
