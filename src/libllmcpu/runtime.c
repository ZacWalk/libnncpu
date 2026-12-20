/* runtime.c - the AVX2-compiled half of the runtime: the dtype table and tensor sizes, the bf16 row conversion, and the
 * phase profiler's scopes over a session's llmcpu_perf. Compiled with the AVX2 and FMA flags, so it runs only after
 * the CPU gate. The profiler's report is in baseline.c, which any CPU may run. */

#include "runtime.h"

/* ---- dtypes and tensor sizes -------------------------------------------------------------------------------- */

typedef struct llmcpu_type_info
{
	size_t blck;  /* elements per storage block */
	size_t bytes; /* bytes per storage block */
} llmcpu_type_info;

/* Q8_0 is 32 elements per block: one int8 each plus a bf16 scale per block, 1.0625 bytes per element. Sizes are whole
 * bytes, so a block counts as 34 (32 + 2), which is what sizes a Q8_0 buffer. Q4_S is 32 elements in 16 bytes of
 * nibbles, a bf16 scale and a bf16 bias: 20 bytes, 0.625 bytes per element. */
static const llmcpu_type_info llmcpu_type_infos[] = {
	[LLMCPU_TYPE_F32] = {1, 4},  [LLMCPU_TYPE_F16] = {1, 2},    [LLMCPU_TYPE_I32] = {1, 4},
	[LLMCPU_TYPE_BF16] = {1, 2}, [LLMCPU_TYPE_Q8_0] = {32, 34}, [LLMCPU_TYPE_Q4_S] = {32, 20},
};

_Static_assert(sizeof llmcpu_type_infos / sizeof llmcpu_type_infos[0] == LLMCPU_TYPE_COUNT,
               "a type info for every llmcpu_type");

static const llmcpu_type_info* type_info(llmcpu_type t)
{
	LLMCPU_CHECK((uint32_t)t < (uint32_t)LLMCPU_TYPE_COUNT);
	return &llmcpu_type_infos[t];
}

size_t llmcpu_type_size(llmcpu_type t)
{
	return type_info(t)->bytes;
}

int64_t llmcpu_nelements(const llmcpu_tensor* t)
{
	return (int64_t)t->ne[0] * (int64_t)t->ne[1] * (int64_t)t->ne[2] * (int64_t)t->ne[3];
}

size_t llmcpu_nbytes(const llmcpu_tensor* t)
{
	const llmcpu_type_info* ti = type_info(t->type);
	return (size_t)llmcpu_nelements(t) * ti->bytes / ti->blck;
}

/* Plain C, not intrinsics, which belong in a fenced file: one shift per value, on a row that is small beside the
 * model's own work. */
void llmcpu_bf16_to_f32_row(dd_view_u16 src, dd_slice_f32 dst)
{
	LLMCPU_CHECK(src.len <= dst.len);
	for (size_t i = 0; i < src.len; ++i)
	{
		dst.p[i] = llmcpu_bf16_to_f32(src.p[i]);
	}
}

/* ---- the phase profiler ------------------------------------------------------------------------------------- */

static bool perf_recording(const llmcpu_perf* perf)
{
	return perf != NULL && perf->paused == 0;
}

uint64_t llmcpu_perf_begin(const llmcpu_perf* perf, const llmcpu_host* host)
{
	return perf_recording(perf) ? llmcpu_host_now(host) : 0;
}

void llmcpu_perf_end(llmcpu_perf* perf, const llmcpu_host* host, llmcpu_perf_phase phase, uint64_t start_ns,
                     uint64_t bytes)
{
	uint64_t now;
	llmcpu_perf_slot* slot;
	/* A start of 0 came from a begin made while the profile was paused, or from a host without a clock. */
	if (start_ns == 0 || !perf_recording(perf))
	{
		return;
	}
	LLMCPU_CHECK((uint32_t)phase < (uint32_t)LLMCPU_PERF_PHASE_COUNT);
	now = llmcpu_host_now(host);
	slot = &perf->phases[phase];
	slot->ns += now >= start_ns ? now - start_ns : 0;
	slot->bytes += bytes;
	slot->calls += 1;
}

void llmcpu_perf_pause(llmcpu_perf* perf)
{
	if (perf != NULL)
	{
		++perf->paused;
	}
}

void llmcpu_perf_resume(llmcpu_perf* perf)
{
	if (perf != NULL)
	{
		LLMCPU_CHECK(perf->paused > 0);
		--perf->paused;
	}
}
