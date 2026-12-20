/* baseline.c - the part of libllmcpu that runs on any x86-64 CPU. It is compiled without the AVX2 and FMA flags. It
 * holds the version, the CPU check, the default configurations and parameters, the gates in front of making a model,
 * and the profiler's report: an old CPU gets DD_UNSUPPORTED from here instead of faulting in AVX2 code. */

#include "runtime.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

/* ---- the library and the CPU -------------------------------------------------------------------------------- */

dd_string llmcpu_version(void)
{
	return (dd_string)DD_STR("0.4.0");
}

bool llmcpu_cpu_supported(void)
{
	const llmcpu_cpu_features f = llmcpu_cpu_detect();
	return f.avx2 && f.fma && f.f16c;
}

/* ---- defaults ----------------------------------------------------------------------------------------------- */

llmcpu_model_config llmcpu_model_default_config(void)
{
	llmcpu_model_config c;
	memset(&c, 0, sizeof c);
	c.weights = LLMCPU_WEIGHTS_Q8_0;
	c.dispatch.width = 1;
	return c;
}

llmcpu_session_config llmcpu_session_default_config(const llmcpu_model* model)
{
	llmcpu_session_config c;
	memset(&c, 0, sizeof c);
	c.model = model;
	c.kv_type = LLMCPU_KV_BF16;
	return c;
}

llmcpu_sampler_params llmcpu_sampler_default_params(void)
{
	llmcpu_sampler_params p;
	p.temperature = 0.7f;
	p.top_k = 40;
	p.top_p = 0.95f;
	p.min_p = 0.05f;
	return p;
}

llmcpu_generate_params llmcpu_generate_default_params(void)
{
	llmcpu_generate_params p;
	memset(&p, 0, sizeof p);
	p.sampler = llmcpu_sampler_default_params();
	return p;
}

/* ---- the gates ---------------------------------------------------------------------------------------------- */

/* Each checks the CPU before it calls an AVX2 half, so AVX2 code never runs on a CPU that lacks it. */
static dd_status cpu_refused(dd_error* error)
{
	return dd_fail(error, DD_UNSUPPORTED,
	               (dd_string)DD_STR("this CPU cannot run llmcpu: it needs an x86-64 processor with AVX2, FMA and F16C "
	                                 "(Intel Haswell / AMD Excavator or newer)"));
}

dd_status llmcpu_model_size(const llmcpu_model_config* config, dd_arena* scratch, size_t* size, dd_error* error)
{
	if (!llmcpu_cpu_supported())
	{
		return cpu_refused(error);
	}
	return llmcpu_model_size_avx(config, scratch, size, error);
}

dd_status llmcpu_model_init(dd_slice_u8 block, const llmcpu_model_config* config, dd_arena* scratch, llmcpu_model** out,
                            dd_error* error)
{
	if (!llmcpu_cpu_supported())
	{
		return cpu_refused(error);
	}
	return llmcpu_model_init_avx(block, config, scratch, out, error);
}

dd_status llmcpu_model_create(const llmcpu_model_config* config, const dd_allocator* alloc, dd_arena* scratch,
                              llmcpu_model** out, dd_error* error)
{
	if (!llmcpu_cpu_supported())
	{
		return cpu_refused(error);
	}
	return llmcpu_model_create_avx(config, alloc, scratch, out, error);
}

/* ---- the profiler's report ---------------------------------------------------------------------------------- */

enum
{
	LLMCPU_PERF_LINE_BYTES = 256
};

static const char* const llmcpu_perf_names[] = {
	[LLMCPU_PERF_EMBED] = "embed",
	[LLMCPU_PERF_PLE_PREP] = "ple_prep",
	[LLMCPU_PERF_NORM] = "norm",
	[LLMCPU_PERF_ATTN_QKV] = "attn_qkv",
	[LLMCPU_PERF_ATTN_ROPE] = "attn_rope",
	[LLMCPU_PERF_ATTN_CORE] = "attn_core",
	[LLMCPU_PERF_ATTN_OUT] = "attn_out",
	[LLMCPU_PERF_DN_PROJ] = "dn_proj",
	[LLMCPU_PERF_DN_CORE] = "dn_core",
	[LLMCPU_PERF_DN_OUT] = "dn_out",
	[LLMCPU_PERF_FFN_GATE_UP] = "ffn_gate_up",
	[LLMCPU_PERF_FFN_ACT] = "ffn_act",
	[LLMCPU_PERF_FFN_DOWN] = "ffn_down",
	[LLMCPU_PERF_MOE_ROUTE] = "moe_route",
	[LLMCPU_PERF_MOE_EXPERTS] = "moe_experts",
	[LLMCPU_PERF_PLE_LAYER] = "ple_layer",
	[LLMCPU_PERF_LM_HEAD] = "lm_head",
	[LLMCPU_PERF_DRAFT] = "mtp_draft",
};

_Static_assert(sizeof llmcpu_perf_names / sizeof llmcpu_perf_names[0] == LLMCPU_PERF_PHASE_COUNT,
               "a name for every phase");

/* Where the report's text goes: counted always, written only when out is given. */
typedef struct perf_sink
{
	dd_slice_u8 out; /* empty while measuring */
	size_t len;
} perf_sink;

static void sink_add(perf_sink* s, dd_string text)
{
	if (s->out.p != NULL && text.len != 0)
	{
		LLMCPU_CHECK(text.len <= s->out.len - s->len);
		memcpy(s->out.p + s->len, text.p, text.len);
	}
	s->len += text.len;
}

/* Adds a line that snprintf formatted into line, n being what snprintf returned. */
static void sink_line(perf_sink* s, const char* line, int n)
{
	size_t len = n > 0 ? (size_t)n : 0;
	if (len >= LLMCPU_PERF_LINE_BYTES)
	{
		len = LLMCPU_PERF_LINE_BYTES - 1;
	}
	sink_add(s, dd_string_make((const uint8_t*)line, len));
}

/* The report: the table of the phases that ran with its totals, or the one line "no samples". */
static void perf_text(const llmcpu_perf* perf, dd_string title, int32_t n_tokens, perf_sink* s)
{
	char line[LLMCPU_PERF_LINE_BYTES];
	uint64_t total_ns = 0;
	uint64_t total_bytes = 0;
	int n = 0;

	for (size_t i = 0; i < (size_t)LLMCPU_PERF_PHASE_COUNT; ++i)
	{
		total_ns += perf->phases[i].ns;
		total_bytes += perf->phases[i].bytes;
	}
	if (total_ns == 0)
	{
		sink_add(s, (dd_string)DD_STR("llmcpu perf ("));
		sink_add(s, title);
		sink_add(s, (dd_string)DD_STR("): no samples\n"));
		return;
	}

	sink_add(s, (dd_string)DD_STR("llmcpu perf \xE2\x80\x94 ")); /* the em dash, in UTF-8 */
	sink_add(s, title);
	sink_add(s, (dd_string)DD_STR("\n"));
	n = snprintf(line, sizeof line, "  %-12s %10s %7s %10s %10s %10s\n", "phase", "ms", "%", "calls", "us/call",
	             "GB/s");
	sink_line(s, line, n);
	n = snprintf(line, sizeof line, "  %-12s %10s %7s %10s %10s %10s\n", "------------", "----------", "-------",
	             "----------", "----------", "----------");
	sink_line(s, line, n);
	for (size_t i = 0; i < (size_t)LLMCPU_PERF_PHASE_COUNT; ++i)
	{
		const llmcpu_perf_slot* slot = &perf->phases[i];
		double ms;
		double pct;
		double us_per_call;
		if (slot->calls == 0)
		{
			continue;
		}
		ms = (double)slot->ns / 1e6;
		pct = 100.0 * (double)slot->ns / (double)total_ns;
		us_per_call = (double)slot->ns / 1e3 / (double)slot->calls;
		if (slot->bytes > 0 && slot->ns > 0)
		{
			n = snprintf(line, sizeof line, "  %-12s %10.1f %6.1f%% %10" PRIu64 " %10.1f %10.1f\n",
			             llmcpu_perf_names[i], ms, pct, slot->calls, us_per_call,
			             (double)slot->bytes / (double)slot->ns);
		}
		else
		{
			n = snprintf(line, sizeof line, "  %-12s %10.1f %6.1f%% %10" PRIu64 " %10.1f\n", llmcpu_perf_names[i], ms,
			             pct, slot->calls, us_per_call);
		}
		sink_line(s, line, n);
	}
	n = snprintf(line, sizeof line, "  %-12s %10.1f %6.1f%%\n", "TOTAL", (double)total_ns / 1e6, 100.0);
	sink_line(s, line, n);
	if (total_bytes > 0)
	{
		n = snprintf(line, sizeof line, "  weight traffic: %.2f GB @ %.1f GB/s effective\n",
		             (double)total_bytes / (1024.0 * 1024.0 * 1024.0), (double)total_bytes / (double)total_ns);
		sink_line(s, line, n);
	}
	if (n_tokens > 0)
	{
		n = snprintf(line, sizeof line, "  %.2f ms/token over %" PRId32 " tokens\n",
		             (double)total_ns / 1e6 / (double)n_tokens, n_tokens);
		sink_line(s, line, n);
	}
}

dd_status llmcpu_perf_report(const llmcpu_perf* perf, dd_string title, int32_t n_tokens, dd_slice_u8 out, size_t* len)
{
	perf_sink measure;
	perf_sink write;
	LLMCPU_CHECK(perf != NULL && len != NULL);
	measure.out = dd_slice_u8_make(NULL, 0);
	measure.len = 0;
	perf_text(perf, title, n_tokens, &measure);
	if (measure.len > out.len)
	{
		*len = measure.len;
		return DD_TOO_SMALL;
	}
	write.out = out;
	write.len = 0;
	perf_text(perf, title, n_tokens, &write);
	LLMCPU_CHECK(write.len == measure.len);
	*len = write.len;
	return DD_OK;
}
