/* jit_buffer.c - the executable region; see jit_buffer.h. Fenced: it hands code to the host. */

#include "jit_buffer.h"

#include "llmcpu_base.h"
#include "runtime.h"

dd_status llmcpu_jit_region_alloc(llmcpu_jit_region* region, const llmcpu_host* host, size_t bytes, dd_error* error)
{
	LLMCPU_CHECK(region != NULL && host != NULL);
	dd_slice_u8 mem = {NULL, 0};
	if (bytes != 0)
	{
		mem = host->exec_alloc(host->ctx, bytes);
		if (mem.p == NULL || mem.len < bytes)
		{
			if (mem.p != NULL)
			{
				host->exec_free(host->ctx, mem);
			}
			return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("the host gave no executable memory"));
		}
	}
	region->mem = mem;
	region->used = 0;
	region->sealed = false;
	region->host = *host;
	return DD_OK;
}

dd_status llmcpu_jit_region_room(llmcpu_jit_region* region, size_t* start, dd_slice_u8* room, dd_error* error)
{
	LLMCPU_CHECK(region != NULL && start != NULL && room != NULL && !region->sealed);
	const size_t at = (region->used + LLMCPU_JIT_ALIGN - 1) & ~((size_t)LLMCPU_JIT_ALIGN - 1);
	if (at >= region->mem.len)
	{
		return dd_fail(error, DD_LIMIT, (dd_string)DD_STR("the kernel region is full"));
	}
	llmcpu_slice_u8_fill(llmcpu_slice_u8_sub(region->mem, region->used, at - region->used), 0);
	*start = at;
	*room = llmcpu_slice_u8_sub(region->mem, at, region->mem.len - at);
	return DD_OK;
}

void llmcpu_jit_region_claim(llmcpu_jit_region* region, size_t start, size_t len)
{
	LLMCPU_CHECK(region != NULL && start >= region->used && start <= region->mem.len);
	LLMCPU_CHECK(len <= region->mem.len - start);
	region->used = start + len;
}

dd_status llmcpu_jit_region_seal(llmcpu_jit_region* region, dd_error* error)
{
	LLMCPU_CHECK(region != NULL);
	if (region->sealed)
	{
		return DD_OK;
	}
	if (region->used == 0)
	{
		region->sealed = true;
		return DD_OK;
	}
	size_t len = (region->used + LLMCPU_JIT_ALIGN - 1) & ~((size_t)LLMCPU_JIT_ALIGN - 1);
	if (len > region->mem.len)
	{
		len = region->mem.len;
	}
	const dd_slice_u8 code = llmcpu_slice_u8_sub(region->mem, 0, len);
	if (!region->host.exec_seal(region->host.ctx, code))
	{
		return dd_fail(error, DD_REFUSED, (dd_string)DD_STR("the host would not make the code executable"));
	}
	region->host.exec_flush(region->host.ctx, dd_slice_u8_view(code));
	region->sealed = true;
	return DD_OK;
}

void llmcpu_jit_region_free(llmcpu_jit_region* region)
{
	LLMCPU_CHECK(region != NULL);
	if (region->mem.p != NULL)
	{
		region->host.exec_free(region->host.ctx, region->mem);
	}
	*region = (llmcpu_jit_region){0};
}
