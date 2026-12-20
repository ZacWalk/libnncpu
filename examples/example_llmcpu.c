/* example_llmcpu.c - the llmcpu examples' host table and model; see example_llmcpu.h. */

#include "example_llmcpu.h"

#include <string.h>

llmcpu_host example_llmcpu_host(void)
{
	llmcpu_host host;
	memset(&host, 0, sizeof host);
	host.exec_alloc = example_exec_alloc;
	host.exec_seal = example_exec_seal;
	host.exec_free = example_exec_free;
	host.exec_flush = example_exec_flush;
	host.monotonic_ns = example_monotonic_ns;
	host.log = NULL;
	host.ctx = NULL;
	return host;
}

/* The model of the mapped file, made, used and destroyed. */
static int example_run_model(dd_view_u8 file, example_model_fn* fn, void* ctx)
{
	const dd_allocator* alloc = example_allocator();
	llmcpu_model_config config = llmcpu_model_default_config();
	llmcpu_model* model = NULL;
	dd_arena scratch;
	dd_error error;
	dd_status st;
	int rc;
	memset(&error, 0, sizeof error);
	config.file = file;
	config.host = example_llmcpu_host();
	dd_arena_init_growable(&scratch, alloc, 0);
	st = llmcpu_model_create(&config, alloc, &scratch, &model, &error);
	if (st != DD_OK)
	{
		example_print_error("cannot make the model", st, &error);
		dd_arena_free(&scratch);
		return 1;
	}
	rc = fn(model, &scratch, ctx);
	llmcpu_model_destroy(model, alloc);
	dd_arena_free(&scratch);
	return rc;
}

int example_with_model(const char* path, example_model_fn* fn, void* ctx)
{
	example_mapping mapping;
	int rc;
	if (!llmcpu_cpu_supported())
	{
		(void)fprintf(stderr, "error: this CPU lacks AVX2, FMA or F16C, which llmcpu needs\n");
		return 1;
	}
	if (!example_map(path, &mapping))
	{
		return 1;
	}
	rc = example_run_model(mapping.bytes, fn, ctx);
	example_unmap(&mapping);
	return rc;
}
