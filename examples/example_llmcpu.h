/* example_llmcpu.h - what the llmcpu examples share over example_host.h: the host table, and the model each one runs
 * with, made from a mapped GGUF file. */

#ifndef EXAMPLE_LLMCPU_H
#define EXAMPLE_LLMCPU_H

#include "example_host.h"
#include "llmcpu.h"

/* The host table: executable memory and the clock from example_host.h; notes are dropped. */
llmcpu_host example_llmcpu_host(void);

/* What an example does with its model: it may use scratch, a growable arena over the example allocator, and returns the
 * program's exit code. */
typedef int example_model_fn(const llmcpu_model* model, dd_arena* scratch, void* ctx);

/* Maps the GGUF file at path, makes its model with 8-bit weights on the calling thread, runs fn with it, then destroys
 * the model and unmaps the file: fn's exit code, or 1, with the reason printed, when the model cannot be made. */
int example_with_model(const char* path, example_model_fn* fn, void* ctx);

#endif
