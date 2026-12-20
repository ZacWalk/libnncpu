/* jit_kernel.h - the kernels of a model, all in one executable region. Internal.
 *
 * A model's matrices name the kernels they run. The loader counts their distinct keys first (llmcpu_jit_plan_*); the
 * count sizes a cache whose region holds one kernel per key. Then, while the model loads, llmcpu_jit_prepare_matrix
 * emits each kernel a weight needs that the cache lacks, packed after the one before it, and fills the weight's kernel
 * slots. llmcpu_jit_ensure emits one kernel by family, for the reference kernels the tests run. llmcpu_jit_seal makes
 * the region read-execute, once. So the cache is filled while the model loads, sealed once, and read-only afterwards:
 * nothing is emitted, and llmcpu_jit_find only reads. A kernel pointer is valid only after the seal, and no kernel is
 * called before it. Nothing locks: no lookup builds code, and sessions never touch the cache.
 * Reads: the host table (given at init, and copied), the arguments. Writes: the table and the region (jit_buffer.h).
 * Lifetime: the kernels and the pointers to them last until llmcpu_jit_cache_free, which releases the region once.
 * The table is the arena's and ends with it.
 * Fenced: the kernels are the JIT's; the one conversion from code address to function pointer is in jit_kernel.c.
 */

#ifndef LLMCPU_JIT_KERNEL_H
#define LLMCPU_JIT_KERNEL_H

#include "jit_buffer.h"
#include "jit_ops.h"
#include "llmcpu_base.h"
#include "runtime.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum llmcpu_jit_family
{
	LLMCPU_JIT_DOT_F32 = 0,         /* keyed as (0, 0): the length is a run-time argument */
	LLMCPU_JIT_GEMV_F32 = 1,        /* keyed by (rows, cols) */
	LLMCPU_JIT_GEMV_BF16W = 2,      /* keyed by (rows, cols), any rows */
	LLMCPU_JIT_GEMV_BF16W_4ROW = 3, /* keyed by (rows, cols), rows a multiple of 4 */
	LLMCPU_JIT_GEMV_Q8_0_1ROW = 4,  /* keyed as (0, cols) */
	LLMCPU_JIT_GEMV_Q8_0_3TOK = 5,  /* keyed as (0, cols) */
	LLMCPU_JIT_GEMV_Q4_S_1ROW = 6,  /* keyed as (0, cols) */
	LLMCPU_JIT_GEMV_Q4_S_3TOK = 7   /* keyed as (0, cols) */
} llmcpu_jit_family;

enum
{
	LLMCPU_JIT_FAMILY_COUNT = 8
};

/* The most bytes a kernel takes: the largest is 589. A region of n kernels is n of these, so it always holds them. */
enum
{
	LLMCPU_JIT_KERNEL_MAX = 1024
};

/* A kernel's key: its family, and the rows and cols that family is keyed by. */
typedef struct llmcpu_jit_key
{
	llmcpu_jit_family family;
	uint32_t rows;
	uint32_t cols;
} llmcpu_jit_key;

/* A slot of a plan's table. The arena's memory starts zeroed, so `taken` is false until a key is added there. */
typedef struct llmcpu_jit_plan_slot
{
	llmcpu_jit_key key;
	bool taken;
} llmcpu_jit_plan_slot;

/* The distinct kernel keys of a model's matrices, in an open-addressing table that is never full. */
typedef struct llmcpu_jit_plan
{
	llmcpu_jit_plan_slot* slots; /* n_slots of them; null when there is no table */
	size_t n_slots;              /* a power of two, at least twice max_keys */
	size_t max_keys;             /* the most keys the plan may hold: max_matrices times LLMCPU_KERNEL_SLOTS */
	size_t count;                /* the distinct keys added */
} llmcpu_jit_plan;

/* A kernel of a cache: its key, and where it starts in the region. */
typedef struct llmcpu_jit_entry
{
	llmcpu_jit_key key;
	size_t offset;
} llmcpu_jit_entry;

typedef struct llmcpu_jit_cache
{
	llmcpu_jit_entry* entries; /* room for `capacity`; the first `count` are emitted */
	size_t count;
	size_t capacity;
	llmcpu_jit_region region; /* the executable memory the kernels are in */
} llmcpu_jit_cache;

/* The bytes a plan of up to max_matrices matrices takes from an arena, alignment included; SIZE_MAX when that
 * overflows. */
size_t llmcpu_jit_plan_bytes(size_t max_matrices);

/* Starts a plan for up to max_matrices matrices, its table taken from `scratch`. When the arena refuses the table, the
 * plan is empty and scratch->failed says so. The table lives as long as scratch does. */
void llmcpu_jit_plan_init(llmcpu_jit_plan* plan, dd_arena* scratch, size_t max_matrices);

/* Counts the distinct kernels a weight of `type` and shape rows x cols needs, as llmcpu_jit_prepare_matrix would build
 * them. A matrix that needs none adds nothing, and neither does one that prepare refuses: prepare reports that. More
 * matrices than max_matrices is a bug. */
void llmcpu_jit_plan_add(llmcpu_jit_plan* plan, llmcpu_type type, uint32_t rows, uint32_t cols);

/* The distinct kernels the plan counted: the capacity of the cache that holds them. */
size_t llmcpu_jit_plan_count(const llmcpu_jit_plan* plan);

/* The bytes a cache of `capacity` kernels takes from an arena for its table, alignment included; SIZE_MAX when that
 * overflows. The region is not in the arena. */
size_t llmcpu_jit_cache_bytes(size_t capacity);

/* Starts a cache of `capacity` kernels: its table from `arena`, and ONE allocation of capacity * LLMCPU_JIT_KERNEL_MAX
 * bytes, read-write, from host, which the cache copies. Fails with DD_INVALID_ARGUMENT when the host has no executable
 * memory, and with DD_NO_MEMORY when the arena or the host cannot supply its part; the cache is then empty and may be
 * freed. */
dd_status llmcpu_jit_cache_init(llmcpu_jit_cache* cache, const llmcpu_host* host, size_t capacity, dd_arena* arena,
                                dd_error* error);

/* Emits the kernel for (family, rows, cols), after the others, unless the cache holds its key. rows is ignored by the
 * families keyed as (0, cols), and both by LLMCPU_JIT_DOT_F32. Fails, leaving the cache as it was, when the shape is
 * not one the family takes, the table is full, or the region has no room. Fails with DD_INVALID_ARGUMENT after
 * the seal. */
dd_status llmcpu_jit_ensure(llmcpu_jit_cache* cache, llmcpu_jit_family family, uint32_t rows, uint32_t cols,
                            dd_error* error);

/* The kernel the cache holds for the key, or NULL. Read-only: call the pointer only after llmcpu_jit_seal. */
llmcpu_kernel_fn llmcpu_jit_find(const llmcpu_jit_cache* cache, llmcpu_jit_family family, uint32_t rows, uint32_t cols);

/* Fills kernel_out with the kernels a weight of `type` and shape rows x cols is called with, emitting those the
 * cache lacks: LLMCPU_KERNEL_ROW, LLMCPU_KERNEL_ROW4 and LLMCPU_KERNEL_TOK3 (runtime.h). A slot the type does not use
 * is NULL: all three for F32 and the other types, for an empty matrix, and for a BF16 row length that is not a multiple
 * of 8 (those run the scalar path). A quantised row length that is not a multiple of 32 is DD_MALFORMED, and a
 * dimension above LLMCPU_JIT_MAX_DIM is DD_UNSUPPORTED. A kernel with no room in the table or the region
 * is DD_LIMIT. kernel_out is written only on success. Fails with DD_INVALID_ARGUMENT after the
 * seal. */
dd_status llmcpu_jit_prepare_matrix(llmcpu_jit_cache* cache, llmcpu_type type, uint32_t rows, uint32_t cols,
                                    llmcpu_kernel_fn kernel_out[LLMCPU_KERNEL_SLOTS], dd_error* error);

/* Makes the region read-execute and flushes it: the one seal, after which the cache is read-only. Idempotent once it
 * has succeeded. Fails with DD_REFUSED, leaving the cache open, when the host refuses. */
dd_status llmcpu_jit_seal(llmcpu_jit_cache* cache, dd_error* error);

/* Releases the region through the host it came from. Null, a zeroed cache and a freed one are all safe to pass. */
void llmcpu_jit_cache_free(llmcpu_jit_cache* cache);

#endif
