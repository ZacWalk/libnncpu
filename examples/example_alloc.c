/* example_alloc.c - the examples' allocator: the one file of theirs that calls malloc and free, as an application's
 * allocator does. Sizes are not recorded: free is told them, and malloc's own bookkeeping does the rest. */

#include "example_host.h"

#include <stdlib.h>

static void* example_alloc(void* ctx, size_t size)
{
	(void)ctx;
	return malloc(size != 0 ? size : 1);
}

static void example_free(void* ctx, void* p, size_t size)
{
	(void)ctx;
	(void)size;
	free(p);
}

static const dd_allocator example_heap = {example_alloc, example_free, NULL};

const dd_allocator* example_allocator(void)
{
	return &example_heap;
}
