// llmcpu — the part of libllmcpu that runs on any x86-64 CPU.
//
// This file is compiled WITHOUT the AVX2/FMA flags the rest of libllmcpu uses
// (see CMakeLists.txt). It holds the CPU check and every public function
// that needs no model: errors and logging, the version and the default
// parameters, and the gates in front of model loading, the worker pool and
// the profiler. So on a CPU llmcpu cannot use, llmcpu_model_load() fails with
// LLMCPU_ERR_UNSUPPORTED_CPU instead of faulting on the first AVX instruction.
//
// Keep it free of templates, standard containers and other headers' inline
// functions: their out-of-line copies are shared with the AVX-compiled
// files, and the linker may keep an AVX one.

#include "runtime.h"
#include "sys.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>

#ifndef LLMCPU_VERSION
#define LLMCPU_VERSION "0.0.0"
#endif

// ---- CPU ------------------------------------------------------------------

namespace
{
	cpu_features detect()
	{
		cpu_features f{};

		int regs[4] = {0, 0, 0, 0};
		sys_cpuid(regs, 0);
		const int max_leaf = regs[0];

		sys_cpuid(regs, 1);
		const bool osxsave = (regs[2] & (1 << 27)) != 0;
		const bool avx = (regs[2] & (1 << 28)) != 0;
		f.fma = (regs[2] & (1 << 12)) != 0;
		f.f16c = (regs[2] & (1 << 29)) != 0;

		bool avx2_bit = false;
		if (max_leaf >= 7)
		{
			sys_cpuidex(regs, 7, 0);
			avx2_bit = (regs[1] & (1 << 5)) != 0;
		}

		// The OS must also save the YMM registers across context switches,
		// which XCR0 bits 1 (SSE) and 2 (AVX) report.
		bool ymm_enabled = false;
		if (osxsave && avx)
		{
			const uint64_t xcr0 = sys_xgetbv(0);
			ymm_enabled = (xcr0 & 0x6) == 0x6;
		}

		f.avx2 = avx2_bit && ymm_enabled;
		f.fma = f.fma && ymm_enabled;
		return f;
	}
}

const cpu_features& llmcpu_cpu_features()
{
	static const cpu_features f = detect();
	return f;
}

// ---- errors and logging -------------------------------------------------

namespace
{
	constexpr size_t MESSAGE_MAX = 2048;

	// Plain storage: nothing runs to construct it.
	struct thread_error
	{
		llmcpu_status status;
		char message[MESSAGE_MAX];
	};

	thread_local thread_error t_error;

	// vsnprintf into `buf`. Text too long for it is cut short, and then so
	// is a UTF-8 character the cut split, so the result stays valid UTF-8.
	void format(char* buf, const size_t size, const char* fmt, va_list args)
	{
		const int n = std::vsnprintf(buf, size, fmt, args);
		if (n < 0)
		{
			buf[0] = '\0';
			return;
		}
		if (static_cast<size_t>(n) < size) return;
		size_t i = size - 1;
		size_t cont = 0;
		while (i > 0 && cont < 3 && (static_cast<unsigned char>(buf[i - 1]) & 0xC0) == 0x80)
		{
			--i;
			++cont;
		}
		if (i == 0) return;
		const auto lead = static_cast<unsigned char>(buf[i - 1]);
		const size_t need = (lead & 0xE0) == 0xC0 ? 2 : (lead & 0xF0) == 0xE0 ? 3 : (lead & 0xF8) == 0xF0 ? 4 : 1;
		if (cont + 1 < need) buf[i - 1] = '\0';
	}

	void default_log(const llmcpu_log_level level, const char* message, void*)
	{
		if (level < LLMCPU_LOG_WARN) return;
		std::fprintf(stderr, "llmcpu: %s%s\n", level == LLMCPU_LOG_ERROR ? "error: " : "", message);
	}

	llmcpu_log_callback g_log_fn = default_log;
	void* g_log_user = nullptr;
}

bool llmcpu_fail(const llmcpu_status status, const char* fmt, ...)
{
	// Formatted aside first, so a message may quote llmcpu_last_error().
	char text[MESSAGE_MAX];
	va_list args;
	va_start(args, fmt);
	format(text, sizeof(text), fmt, args);
	va_end(args);
	std::memcpy(t_error.message, text, std::strlen(text) + 1);
	t_error.status = status;
	return false;
}

llmcpu_status llmcpu_last_status()
{
	return t_error.status;
}

void llmcpu_clear_error()
{
	t_error.status = LLMCPU_OK;
	t_error.message[0] = '\0';
}

void llmcpu_log(const llmcpu_log_level level, const char* fmt, ...)
{
	char text[MESSAGE_MAX];
	va_list args;
	va_start(args, fmt);
	format(text, sizeof(text), fmt, args);
	va_end(args);
	g_log_fn(level, text, g_log_user);
}

// ---- the public functions that need no model ----------------------------

extern "C"
{

bool llmcpu_cpu_supported(void)
{
	const cpu_features& f = llmcpu_cpu_features();
	return f.avx2 && f.fma;
}

const char* llmcpu_last_error(void)
{
	return t_error.message;
}

void llmcpu_set_log_callback(const llmcpu_log_callback callback, void* user)
{
	g_log_fn = callback ? callback : default_log;
	g_log_user = callback ? user : nullptr;
}

const char* llmcpu_status_string(const llmcpu_status status)
{
	switch (status)
	{
	case LLMCPU_OK: return "ok";
	case LLMCPU_ERR_INVALID_ARGUMENT: return "invalid argument";
	case LLMCPU_ERR_UNSUPPORTED_CPU: return "unsupported CPU";
	case LLMCPU_ERR_IO: return "I/O error";
	case LLMCPU_ERR_BAD_FORMAT: return "bad file format";
	case LLMCPU_ERR_UNSUPPORTED_MODEL: return "unsupported model";
	case LLMCPU_ERR_OUT_OF_MEMORY: return "out of memory";
	case LLMCPU_ERR_CONTEXT_FULL: return "context full";
	case LLMCPU_ERR_CANCELLED: return "cancelled";
	}
	return "unknown status";
}

const char* llmcpu_version(void)
{
	return LLMCPU_VERSION;
}

llmcpu_model_params llmcpu_model_default_params(void)
{
	llmcpu_model_params p{};
	p.weights = LLMCPU_WEIGHTS_Q8_0;
	return p;
}

llmcpu_session_params llmcpu_session_default_params(void)
{
	return llmcpu_session_params{};
}

llmcpu_sampler_params llmcpu_sampler_default_params(void)
{
	llmcpu_sampler_params p{};
	p.temperature = 0.7f;
	p.top_k = 40;
	p.top_p = 0.95f;
	p.min_p = 0.05f;
	return p;
}

llmcpu_generate_params llmcpu_generate_default_params(void)
{
	llmcpu_generate_params p{};
	p.sampler = llmcpu_sampler_default_params();
	return p;
}

// The gates: past these, everything is AVX2 code.

llmcpu_status llmcpu_model_load(const char* path, const llmcpu_model_params* params, llmcpu_model** model)
{
	if (!llmcpu_cpu_supported())
	{
		if (model) *model = nullptr;
		llmcpu_fail(LLMCPU_ERR_UNSUPPORTED_CPU, "this CPU cannot run llmcpu: it needs an x86-64 processor with AVX2 "
		                                        "and FMA (Intel Haswell / AMD Excavator or newer)");
		return LLMCPU_ERR_UNSUPPORTED_CPU;
	}
	return llmcpu_model_load_avx(path, params, model);
}

void llmcpu_set_num_threads(const int n_threads)
{
	if (llmcpu_cpu_supported()) llmcpu_set_num_threads_avx(n_threads);
}

int llmcpu_num_threads(void)
{
	return llmcpu_cpu_supported() ? llmcpu_num_threads_avx() : 1;
}

void llmcpu_perf_enable(const bool enabled)
{
	if (llmcpu_cpu_supported()) llmcpu_perf_enable_avx(enabled);
}

void llmcpu_perf_reset(void)
{
	if (llmcpu_cpu_supported()) llmcpu_perf_reset_avx();
}

const char* llmcpu_perf_report(const char* title, const int32_t n_tokens)
{
	return llmcpu_cpu_supported() ? llmcpu_perf_report_avx(title, n_tokens) : "";
}

} // extern "C"
