/* jit_buffer.h - the executable region a model's kernels are placed in. Internal.
 *
 * A region is one host allocation. It is read-write from llmcpu_jit_region_alloc until llmcpu_jit_region_seal, which
 * makes the bytes the kernels took read-execute, never writable again, and flushes the instruction cache: once.
 * Kernels are placed one after another, each on a LLMCPU_JIT_ALIGN boundary with zeroed padding before it.
 * llmcpu_jit_region_room gives the rest of the region from the next boundary, the caller emits a kernel into it, and
 * llmcpu_jit_region_claim records how many bytes that took.
 * Reads: the host table, copied at alloc. Writes: the region's bytes, and the host's memory through its table.
 * Lifetime: the memory lives until llmcpu_jit_region_free, which releases it through the host it came from. Fenced: it
 * hands code to the host.
 */

#ifndef LLMCPU_JIT_BUFFER_H
#define LLMCPU_JIT_BUFFER_H

#include "llmcpu.h"

#include <stdbool.h>
#include <stddef.h>

/* Each kernel of a region starts on this boundary. */
enum
{
	LLMCPU_JIT_ALIGN = 16
};

typedef struct llmcpu_jit_region
{
	dd_slice_u8 mem;  /* the host's memory, at least as long as asked; read-write until sealed; {NULL, 0} for none */
	size_t used;      /* the bytes the kernels take, from the start of mem */
	bool sealed;      /* read-execute: nothing more is placed in it */
	llmcpu_host host; /* copied at alloc: the host whose memory mem is, for the seal and the release */
} llmcpu_jit_region;

/* Takes `bytes` of read-write memory from the host; none for zero bytes. Fails with DD_NO_MEMORY when the
 * host cannot supply that many, and then *region is as it was. */
dd_status llmcpu_jit_region_alloc(llmcpu_jit_region* region, const llmcpu_host* host, size_t bytes, dd_error* error);

/* The room for the next kernel: the region from the next LLMCPU_JIT_ALIGN boundary past `used` to its end, with the
 * padding before it zeroed. *start is that boundary. Fails with DD_LIMIT when no room is left. */
dd_status llmcpu_jit_region_room(llmcpu_jit_region* region, size_t* start, dd_slice_u8* room, dd_error* error);

/* Records that the kernel placed at `start` took `len` bytes of the room llmcpu_jit_region_room gave. */
void llmcpu_jit_region_claim(llmcpu_jit_region* region, size_t start, size_t len);

/* Makes the bytes the kernels took, rounded up to LLMCPU_JIT_ALIGN, read-execute and flushes them: the one seal. A
 * region with no kernels needs no host call. Idempotent once it has succeeded. Fails with DD_REFUSED, leaving the
 * region open, when the host refuses. */
dd_status llmcpu_jit_region_seal(llmcpu_jit_region* region, dd_error* error);

/* Releases the memory through the host it came from. Safe on a zeroed region and on one already released. */
void llmcpu_jit_region_free(llmcpu_jit_region* region);

#endif
