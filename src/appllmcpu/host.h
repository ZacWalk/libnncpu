/* host.h - what the app gives libllmcpu, all from libdesktop's sys: the threads of a worker pool, as the model's
 * dd_dispatch, and an llmcpu_host table of executable memory (pages written, then sealed read-execute and never written
 * again), the clock, and the app's log. The thread count is -t, else LLMCPU_THREADS, else min(8, CPUs). */

#ifndef APP_HOST_H
#define APP_HOST_H

#include "dd.h"
#include "libdesktop/sys/pool.h"
#include "llmcpu.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum
{
	APP_MAX_THREADS = 64 /* the most threads a pool runs on, the caller included; libllmcpu reads no more */
};

/* The threads. Zeroed is a stopped pool: the calling thread alone. It must not move while started. */
typedef struct app_host
{
	sys_pool pool;
} app_host;

/* LLMCPU_THREADS when it holds a positive whole number, else min(8, logical CPUs); at most APP_MAX_THREADS. */
uint32_t app_host_default_threads(void);

/* Starts the pool with threads participants, the caller included: 0 takes the default, and more than APP_MAX_THREADS
 * are cut to it. A pool that cannot start keeps the caller alone, and the work runs on the calling thread. */
void app_host_start(app_host* host, uint32_t threads);
/* Stops the pool's workers and joins them. Destroy every model first. */
void app_host_stop(app_host* host);
/* The threads the pool runs on, the caller included. */
uint32_t app_host_threads(const app_host* host);
/* The pool as a model's dispatch: it refers to host, which must stay started, and not move, while a model uses it. */
dd_dispatch app_host_dispatch(app_host* host);

/* Executable memory from sys's pages, as llmcpu_host asks for it: read-write pages, sealed read-execute, freed whole.
 * ctx is not read. */
dd_slice_u8 app_exec_alloc(void* ctx, size_t bytes);
bool app_exec_seal(void* ctx, dd_slice_u8 code);
void app_exec_free(void* ctx, dd_slice_u8 code);
void app_exec_flush(void* ctx, dd_view_u8 code);
/* sys's monotonic clock. ctx is not read. */
uint64_t app_monotonic_ns(void* ctx);

/* The host table: the executable memory and clock above, and on_log with ctx, which must outlive every model made with
 * the table. */
llmcpu_host app_host_table(void (*on_log)(void*, llmcpu_log_level, dd_string), void* ctx);

#endif
