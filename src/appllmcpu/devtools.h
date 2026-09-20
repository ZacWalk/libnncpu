/* devtools.h - the inspection and diagnostic modes: --gguf-info, --gguf-stats, --inspect-model, --inspect-all, the
 * --gemma-* loader, tokenizer and forward-pass diagnostics, and --perplexity. They look inside the library, so unlike
 * the chat they use libllmcpu's internal headers as well as llmcpu.h. */

#ifndef APP_DEVTOOLS_H
#define APP_DEVTOOLS_H

#include "dd.h"

#include <stdbool.h>
#include <stdint.h>

struct app_state;

/* Runs the diagnostic mode the options name (any mode from --gguf-info on): its exit code. */
int app_run_devtool(struct app_state* a);

/* A tensor name with each run of digits written "*", so "blk.0.attn_q.weight" and "blk.31.attn_q.weight" share
 * "blk.*.attn_q.weight", in out, which must hold name.len bytes. */
dd_string app_tensor_name_pattern(dd_string name, dd_slice_u8 out);

/* One element of a tensor of ggml type F32 (0), F16 (1) or BF16 (30), from its bytes; NaN for any other type. */
float app_element_to_f32(uint32_t ggml_type, dd_view_u8 element);

/* Whether llmcpu runs the architecture general.architecture names. */
bool app_architecture_supported(dd_string architecture);

#endif
