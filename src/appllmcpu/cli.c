/* cli.c - the command line: the modes, the options and their values, the usage text, and numbers read as strtoll and
 * strtod read them; see cli.h. */

#include "cli.h"

#include "embed.h"
#include "host.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* ---- Numbers ---------------------------------------------------------------------------------------------------- */

static bool app_is_blank(uint8_t c)
{
	return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';
}

static bool app_is_digit(uint8_t c)
{
	return c >= '0' && c <= '9';
}

bool app_parse_i64(dd_string text, int64_t* out)
{
	size_t i = 0;
	bool negative = false;
	uint64_t magnitude = 0;
	while (i < text.len && app_is_blank(text.p[i]))
	{
		++i;
	}
	if (i < text.len && (text.p[i] == '+' || text.p[i] == '-'))
	{
		negative = text.p[i] == '-';
		++i;
	}
	const size_t first = i;
	const uint64_t limit = negative ? (uint64_t)INT64_MAX + 1 : (uint64_t)INT64_MAX;
	for (; i < text.len && app_is_digit(text.p[i]); ++i)
	{
		const uint64_t digit = (uint64_t)(text.p[i] - '0');
		if (magnitude > (limit - digit) / 10)
		{
			return false;
		}
		magnitude = magnitude * 10 + digit;
	}
	if (i == first || i != text.len)
	{
		return false;
	}
	if (!negative)
	{
		*out = (int64_t)magnitude;
	}
	else if (magnitude == (uint64_t)INT64_MAX + 1)
	{
		*out = INT64_MIN;
	}
	else
	{
		*out = -(int64_t)magnitude;
	}
	return true;
}

/* The powers of ten a double holds exactly. */
static const double app_exact_powers[] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
                                          1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

enum
{
	APP_EXACT_POWERS = 23,
	APP_KEPT_DIGITS = 19 /* the significant digits a uint64_t holds */
};

_Static_assert(sizeof app_exact_powers / sizeof app_exact_powers[0] == APP_EXACT_POWERS, "a power for each exponent");

/* mantissa times ten to exponent: exact, rounded once, when the mantissa and the power are both exact in a double,
 * as nearly every number given on a command line is; a product of powers otherwise. */
static double app_scale(uint64_t mantissa, int64_t exponent)
{
	const double m = (double)mantissa;
	if (mantissa <= (UINT64_C(1) << 53) && exponent >= -(APP_EXACT_POWERS - 1) && exponent <= APP_EXACT_POWERS - 1)
	{
		return exponent >= 0 ? m * app_exact_powers[exponent] : m / app_exact_powers[-exponent];
	}
	return m * pow(10.0, (double)exponent);
}

bool app_parse_f64(dd_string text, double* out)
{
	size_t i = 0;
	bool negative = false;
	bool any = false;
	uint64_t mantissa = 0;
	int32_t kept = 0;
	int64_t exponent = 0;
	while (i < text.len && app_is_blank(text.p[i]))
	{
		++i;
	}
	if (i < text.len && (text.p[i] == '+' || text.p[i] == '-'))
	{
		negative = text.p[i] == '-';
		++i;
	}
	for (; i < text.len && app_is_digit(text.p[i]); ++i)
	{
		any = true;
		if (kept < APP_KEPT_DIGITS)
		{
			mantissa = mantissa * 10 + (uint64_t)(text.p[i] - '0');
			kept += mantissa != 0 ? 1 : 0;
		}
		else
		{
			exponent += 1; /* a digit past those kept only scales the number */
		}
	}
	if (i < text.len && text.p[i] == '.')
	{
		for (++i; i < text.len && app_is_digit(text.p[i]); ++i)
		{
			any = true;
			if (kept < APP_KEPT_DIGITS)
			{
				mantissa = mantissa * 10 + (uint64_t)(text.p[i] - '0');
				kept += mantissa != 0 ? 1 : 0;
				exponent -= 1;
			}
		}
	}
	if (!any)
	{
		return false;
	}
	if (i < text.len && (text.p[i] == 'e' || text.p[i] == 'E'))
	{
		size_t j = i + 1;
		bool exponent_negative = false;
		bool exponent_digits = false;
		int64_t e = 0;
		if (j < text.len && (text.p[j] == '+' || text.p[j] == '-'))
		{
			exponent_negative = text.p[j] == '-';
			++j;
		}
		for (; j < text.len && app_is_digit(text.p[j]); ++j)
		{
			exponent_digits = true;
			if (e < 100000)
			{
				e = e * 10 + (int64_t)(text.p[j] - '0');
			}
		}
		/* An "e" without digits is not part of the number, so the text has more after it. */
		if (exponent_digits)
		{
			exponent += exponent_negative ? -e : e;
			i = j;
		}
	}
	if (i != text.len)
	{
		return false;
	}
	const double value = app_scale(mantissa, exponent);
	if (!isfinite(value))
	{
		return false;
	}
	*out = negative ? -value : value;
	return true;
}

/* ---- The options ------------------------------------------------------------------------------------------------ */

typedef struct app_mode_flag
{
	dd_string name;
	app_mode mode;
	uint32_t min_args;
	uint32_t max_args;
} app_mode_flag;

static const app_mode_flag app_mode_flags[] = {
	{DD_STR("--help"), APP_MODE_HELP, 0, 0},
	{DD_STR("-h"), APP_MODE_HELP, 0, 0},
	{DD_STR("--version"), APP_MODE_VERSION, 0, 0},
	{DD_STR("--list-models"), APP_MODE_LIST_MODELS, 0, 0},
	{DD_STR("--download"), APP_MODE_DOWNLOAD, 0, 1},
	{DD_STR("--gguf-info"), APP_MODE_GGUF_INFO, 1, 1},
	{DD_STR("--gguf-stats"), APP_MODE_GGUF_STATS, 1, 2},
	{DD_STR("--inspect-model"), APP_MODE_INSPECT_MODEL, 1, 1},
	{DD_STR("--inspect-all"), APP_MODE_INSPECT_ALL, 0, 0},
	{DD_STR("--gemma-info"), APP_MODE_MODEL_INFO, 1, 1},
	{DD_STR("--gemma-probe"), APP_MODE_PROBE, 1, 2},
	{DD_STR("--gemma-forward"), APP_MODE_FORWARD, 1, 2},
	{DD_STR("--gemma-tokenize"), APP_MODE_TOKENIZE, 2, 2},
	{DD_STR("--gemma-prompt"), APP_MODE_PROMPT, 2, 4},
	{DD_STR("--gemma-gen"), APP_MODE_GEN, 2, 4},
	{DD_STR("--perplexity"), APP_MODE_PERPLEXITY, 2, 3},
};

/* Options that take a value, short and long spellings. */
static const dd_string app_value_options[] = {
	DD_STR("-m"),
	DD_STR("--model"),
	DD_STR("-p"),
	DD_STR("--prompt"),
	DD_STR("-sys"),
	DD_STR("--system"),
	DD_STR("-n"),
	DD_STR("--n_predict"),
	DD_STR("--n-predict"),
	DD_STR("-c"),
	DD_STR("--ctx-size"),
	DD_STR("--ctx_size"),
	DD_STR("-t"),
	DD_STR("--threads"),
	DD_STR("--temp"),
	DD_STR("--top_k"),
	DD_STR("--top-k"),
	DD_STR("--top_p"),
	DD_STR("--top-p"),
	DD_STR("--min_p"),
	DD_STR("--min-p"),
	DD_STR("-s"),
	DD_STR("--seed"),
	DD_STR("-b"),
	DD_STR("--batch_size"),
	DD_STR("--translate"),
	DD_STR("--task"),
	DD_STR("--dim"),
	DD_STR("--draft"),
	DD_STR("-md"),
	DD_STR("--model-draft"),
	DD_STR("--draft-n"),
};

static const dd_string app_flag_options[] = {
	DD_STR("--bf16"), DD_STR("--q8"),  DD_STR("--q4"),       DD_STR("--perf"),   DD_STR("-v"),      DD_STR("--verbose"),
	DD_STR("-y"),     DD_STR("--yes"), DD_STR("--no-draft"), DD_STR("--kv-f32"), DD_STR("--think"),
};

static bool app_is(dd_string a, const char* spelling)
{
	return dd_string_eq(a, dd_string_cstr(spelling));
}

static bool app_listed(dd_view_string list, dd_string a)
{
	for (size_t i = 0; i < list.len; ++i)
	{
		if (dd_string_eq(list.p[i], a))
		{
			return true;
		}
	}
	return false;
}

static dd_view_string app_values(void)
{
	return (dd_view_string){app_value_options, sizeof app_value_options / sizeof app_value_options[0]};
}

static dd_view_string app_flags(void)
{
	return (dd_view_string){app_flag_options, sizeof app_flag_options / sizeof app_flag_options[0]};
}

static const app_mode_flag* app_find_mode(dd_string a)
{
	for (size_t i = 0; i < sizeof app_mode_flags / sizeof app_mode_flags[0]; ++i)
	{
		if (dd_string_eq(app_mode_flags[i].name, a))
		{
			return &app_mode_flags[i];
		}
	}
	return NULL;
}

static bool app_known(dd_string a)
{
	return app_find_mode(a) != NULL || app_listed(app_values(), a) || app_listed(app_flags(), a);
}

/* Older spellings: "-bf16" and "-temp" mean "--bf16" and "--temp". The longer spelling is made in storage. */
static dd_string app_normalise(dd_string a, dd_slice_u8 storage)
{
	if (a.len > 2 && a.p[0] == '-' && a.p[1] != '-' && a.len < storage.len && !app_known(a))
	{
		storage.p[0] = '-';
		memcpy(storage.p + 1, a.p, a.len);
		const dd_string longer = dd_string_make(storage.p, a.len + 1);
		if (app_known(longer))
		{
			return longer;
		}
	}
	return a;
}

/* What the parser says is wrong, without the program's name. */
static dd_status app_refuse(dd_error* error, const char* text)
{
	return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr(text));
}

static dd_status app_option_int(dd_string flag, dd_string value, int32_t lo, int32_t hi, int32_t* out, dd_error* error)
{
	int64_t v = 0;
	if (!app_parse_i64(value, &v) || v < lo || v > hi)
	{
		char text[512];
		(void)snprintf(text, sizeof text, "%.*s needs a whole number from %" PRId32 " to %" PRId32 ", not '%.*s'",
		               app_len(flag), app_ptr(flag), lo, hi, app_len(value), app_ptr(value));
		return app_refuse(error, text);
	}
	*out = (int32_t)v;
	return DD_OK;
}

static dd_status app_option_float(dd_string flag, dd_string value, float lo, float hi, float* out, dd_error* error)
{
	double v = 0.0;
	if (!app_parse_f64(value, &v) || v < (double)lo || v > (double)hi)
	{
		char text[512];
		(void)snprintf(text, sizeof text, "%.*s needs a number from %g to %g, not '%.*s'", app_len(flag), app_ptr(flag),
		               (double)lo, (double)hi, app_len(value), app_ptr(value));
		return app_refuse(error, text);
	}
	*out = (float)v;
	return DD_OK;
}

/* An option's value, into o: flag is the spelling the user typed, arg its usual one. */
static dd_status app_option_value(dd_string flag, dd_string arg, dd_string v, app_options* o, dd_error* error)
{
	char text[512];
	if (app_is(arg, "-m") || app_is(arg, "--model"))
	{
		o->model = v;
	}
	else if (app_is(arg, "-p") || app_is(arg, "--prompt"))
	{
		o->prompt = v;
	}
	else if (app_is(arg, "-sys") || app_is(arg, "--system"))
	{
		o->system_prompt = v;
	}
	else if (app_is(arg, "-n") || app_is(arg, "--n_predict") || app_is(arg, "--n-predict"))
	{
		return app_option_int(flag, v, 0, INT32_MAX, &o->n_predict, error);
	}
	else if (app_is(arg, "-c") || app_is(arg, "--ctx-size") || app_is(arg, "--ctx_size"))
	{
		return app_option_int(flag, v, 0, 1 << 20, &o->n_ctx, error);
	}
	else if (app_is(arg, "-t") || app_is(arg, "--threads"))
	{
		return app_option_int(flag, v, 0, APP_MAX_THREADS, &o->n_threads, error);
	}
	else if (app_is(arg, "--temp"))
	{
		return app_option_float(flag, v, 0.0f, 100.0f, &o->sampler.temperature, error);
	}
	else if (app_is(arg, "--top_k") || app_is(arg, "--top-k"))
	{
		return app_option_int(flag, v, 0, INT32_MAX, &o->sampler.top_k, error);
	}
	else if (app_is(arg, "--top_p") || app_is(arg, "--top-p"))
	{
		return app_option_float(flag, v, 0.0f, 1.0f, &o->sampler.top_p, error);
	}
	else if (app_is(arg, "--min_p") || app_is(arg, "--min-p"))
	{
		return app_option_float(flag, v, 0.0f, 1.0f, &o->sampler.min_p, error);
	}
	else if (app_is(arg, "--translate"))
	{
		if (!app_parse_language_pair(v, &o->translate_from, &o->translate_to))
		{
			(void)snprintf(text, sizeof text, "%.*s needs two languages as FROM:TO, e.g. en:de, not '%.*s'",
			               app_len(flag), app_ptr(flag), app_len(v), app_ptr(v));
			return app_refuse(error, text);
		}
	}
	else if (app_is(arg, "--task"))
	{
		dd_string prefix;
		if (!app_embed_task_prefix(v, &prefix))
		{
			const dd_string names = app_embed_task_names();
			(void)snprintf(text, sizeof text, "%.*s needs one of %.*s, not '%.*s'", app_len(flag), app_ptr(flag),
			               app_len(names), app_ptr(names), app_len(v), app_ptr(v));
			return app_refuse(error, text);
		}
		o->task = v;
	}
	else if (app_is(arg, "--dim"))
	{
		return app_option_int(flag, v, 1, 1 << 16, &o->dim, error);
	}
	else if (app_is(arg, "--draft") || app_is(arg, "-md") || app_is(arg, "--model-draft"))
	{
		o->draft = v;
	}
	else if (app_is(arg, "--draft-n"))
	{
		return app_option_int(flag, v, 1, 15, &o->n_draft, error);
	}
	else if (app_is(arg, "-s") || app_is(arg, "--seed"))
	{
		/* Negative - the old "-1" - asks for a random seed, as 0 does. */
		int64_t seed = 0;
		if (!app_parse_i64(v, &seed))
		{
			(void)snprintf(text, sizeof text, "%.*s needs a whole number, not '%.*s'", app_len(flag), app_ptr(flag),
			               app_len(v), app_ptr(v));
			return app_refuse(error, text);
		}
		o->seed = seed > 0 ? (uint64_t)seed : 0;
	}
	/* -b is taken for old scripts; prefill batching is fixed. */
	return DD_OK;
}

app_options app_default_options(void)
{
	app_options o;
	memset(&o, 0, sizeof o);
	o.mode = APP_MODE_CHAT;
	o.sampler = llmcpu_sampler_default_params();
	o.weights = LLMCPU_WEIGHTS_Q8_0;
	return o;
}

/* Whether a mode's optional argument looks like an option instead, and is left for the parser. */
static bool app_looks_like_option(dd_string a)
{
	return a.len != 0 && a.p[0] == '-';
}

dd_status app_parse_options(dd_view_string args, app_options* out, dd_error* error)
{
	app_options o = *out;
	char text[512];
	bool have_mode = false;
	for (size_t i = 1; i < args.len; ++i)
	{
		uint8_t storage[64];
		const dd_string flag = args.p[i];
		const dd_string arg = app_normalise(flag, dd_slice_u8_make(storage, sizeof storage));

		const app_mode_flag* m = app_find_mode(arg);
		if (m != NULL)
		{
			if (have_mode && o.mode != m->mode)
			{
				(void)snprintf(text, sizeof text, "%.*s cannot be combined with another mode", app_len(flag),
				               app_ptr(flag));
				return app_refuse(error, text);
			}
			have_mode = true;
			o.mode = m->mode;
			/* Required arguments are taken as they come; optional ones only when they do not look like an option. */
			uint32_t taken = 0;
			while (taken < m->max_args && i + 1 < args.len &&
			       (taken < m->min_args || !app_looks_like_option(args.p[i + 1])))
			{
				++i;
				if (o.n_args < APP_MAX_MODE_ARGS)
				{
					o.args[o.n_args++] = args.p[i];
				}
				++taken;
			}
			if (taken < m->min_args)
			{
				(void)snprintf(text, sizeof text, "%.*s needs %" PRIu32 " argument%s (see --help)", app_len(flag),
				               app_ptr(flag), m->min_args, m->min_args == 1 ? "" : "s");
				return app_refuse(error, text);
			}
			continue;
		}

		if (app_listed(app_flags(), arg))
		{
			if (app_is(arg, "--bf16"))
			{
				o.weights = LLMCPU_WEIGHTS_BF16;
			}
			else if (app_is(arg, "--q8"))
			{
				o.weights = LLMCPU_WEIGHTS_Q8_0;
			}
			else if (app_is(arg, "--q4"))
			{
				o.weights = LLMCPU_WEIGHTS_Q4;
			}
			else if (app_is(arg, "--perf"))
			{
				o.perf = true;
			}
			else if (app_is(arg, "-v") || app_is(arg, "--verbose"))
			{
				o.verbose = true;
			}
			else if (app_is(arg, "-y") || app_is(arg, "--yes"))
			{
				o.yes = true;
			}
			else if (app_is(arg, "--no-draft"))
			{
				o.no_draft = true;
			}
			else if (app_is(arg, "--kv-f32"))
			{
				o.kv_f32 = true;
			}
			else if (app_is(arg, "--think"))
			{
				o.think = true;
			}
			continue;
		}

		if (app_listed(app_values(), arg))
		{
			if (i + 1 >= args.len)
			{
				(void)snprintf(text, sizeof text, "%.*s needs a value", app_len(flag), app_ptr(flag));
				return app_refuse(error, text);
			}
			++i;
			const dd_status status = app_option_value(flag, arg, args.p[i], &o, error);
			if (status != DD_OK)
			{
				return status;
			}
			continue;
		}

		(void)snprintf(text, sizeof text, "unknown argument '%.*s' (see --help)", app_len(flag), app_ptr(flag));
		return app_refuse(error, text);
	}
	*out = o;
	return DD_OK;
}

bool app_parse_language_pair(dd_string pair, dd_string* from, dd_string* to)
{
	size_t colon = SIZE_MAX;
	for (size_t i = 0; i < pair.len; ++i)
	{
		if (pair.p[i] == ':')
		{
			if (colon != SIZE_MAX)
			{
				return false;
			}
			colon = i;
		}
	}
	if (colon == SIZE_MAX || colon == 0 || colon + 1 >= pair.len)
	{
		return false;
	}
	*from = dd_string_make(pair.p, colon);
	*to = dd_string_make(pair.p + colon + 1, pair.len - colon - 1);
	return true;
}

/* ---- The usage text --------------------------------------------------------------------------------------------- */

void app_print_usage(app_ui* ui, dd_string argv0)
{
	char line[128];
	const dd_string version = llmcpu_version();
	const dd_string tasks = app_embed_task_names();
	(void)snprintf(line, sizeof line,
	               "llmcpu %.*s - run Gemma, Llama and Qwen GGUF models on the CPU\n\nusage: ", app_len(version),
	               app_ptr(version));
	app_out_cstr(ui, line);
	app_out(ui, argv0);
	app_out_cstr(ui, " [options]            pick a model (or download one) and chat\n       ");
	app_out(ui, argv0);
	app_out_cstr(ui, " -m MODEL -p TEXT     answer one message and exit\n"
	                 "\n"
	                 "model:\n"
	                 "  -m, --model FILE|NAME    a .gguf file, or a name from --download's list\n"
	                 "                           (default: choose from the models found)\n"
	                 "  --q8                     8-bit weights in memory (default)\n"
	                 "  --q4                     4-bit weights: ~1.6x faster, lower quality\n"
	                 "  --bf16                   keep 16-bit weights, used straight from the file\n"
	                 "  -c, --ctx-size N         context window in tokens (default: up to 4096)\n"
	                 "  --kv-f32                 keep the K/V cache in F32 (default BF16: half the memory)\n"
	                 "  -t, --threads N          worker threads (default: $LLMCPU_THREADS, else up to 8)\n"
	                 "  --draft FILE             an MTP drafter, for faster replies (default: Gemma 4 models use\n"
	                 "                           an mtp-<model>.gguf found beside them or in the model folders)\n"
	                 "  --no-draft               do not use a drafter\n"
	                 "  --draft-n N              most tokens the drafter guesses at a time (default 4; 2 for 26B A4B)\n"
	                 "\n"
	                 "chat:\n"
	                 "  -p, --prompt TEXT        answer TEXT and exit; the reply goes to stdout\n"
	                 "  -sys, --system TEXT      instructions for the model, given before the first message\n"
	                 "  --think                  let the model reason before it answers (Gemma 4, and the Qwen\n"
	                 "                           models with a thinking switch): better at hard problems, much\n"
	                 "                           longer replies; the reasoning is shown dimmed on stderr and\n"
	                 "                           fills the context too\n"
	                 "  -n, --n_predict N        most tokens per reply, reasoning included (default: until the\n"
	                 "                           reply ends)\n"
	                 "  --temp X                 sampling temperature; 0 = always the likeliest token (default 0.7)\n"
	                 "  --top-k N                sample from the N likeliest tokens; 0 = all (default 40)\n"
	                 "  --top-p X                smallest set reaching mass X (default 0.95; 0 best, 1 off)\n"
	                 "  --min-p X                ...each at least X times the likeliest (default 0.05)\n"
	                 "  -s, --seed N             random seed, for repeatable replies (default: random)\n"
	                 "  --perf                   print a per-phase timing breakdown after each reply\n"
	                 "  -v, --verbose            show what the library is doing\n"
	                 "  -y, --yes                download without asking\n"
	                 "\n"
	                 "  In the chat, /help lists commands; Ctrl-C stops a reply.\n"
	                 "\n"
	                 "translation:\n"
	                 "  --translate FROM:TO      translate each message instead of chatting, e.g. en:de\n"
	                 "                           (made for TranslateGemma; works with any chat model)\n"
	                 "\n"
	                 "embedding models (EmbeddingGemma):\n"
	                 "  Typed lines are compared with the ones before; piped lines, or -p TEXT,\n"
	                 "  print one JSON array of values per line.\n"
	                 "  --task NAME              prefix for the task: ");
	app_out(ui, tasks);
	app_out_cstr(ui, "\n"
	                 "                           (default: similarity when typing, none otherwise;\n"
	                 "                           query and document for search)\n"
	                 "  --dim N                  keep the first N values (EmbeddingGemma: 768, 512, 256 or 128)\n"
	                 "\n"
	                 "modes (each runs instead of the chat):\n"
	                 "  --download [NAME]        download a model (no NAME: choose from a list)\n"
	                 "  --list-models            list the .gguf files llmcpu finds\n"
	                 "  --version                print the version\n"
	                 "  --gguf-info FILE         a GGUF file's metadata and tensor table\n"
	                 "  --gguf-stats FILE [NAME] statistics of the F32/F16/BF16 tensors whose name holds NAME\n"
	                 "  --inspect-model FILE     whether llmcpu can load FILE; --inspect-all checks every model found\n"
	                 "  --gemma-info FILE, --gemma-probe FILE [ID], --gemma-forward FILE [ID],\n"
	                 "  --gemma-tokenize FILE \"TEXT\", --gemma-prompt FILE \"TEXT\" [N] [CTX],\n"
	                 "  --gemma-gen FILE \"ID ID ...\" [N] [CTX]\n"
	                 "                           loader, tokenizer and forward-pass diagnostics (greedy)\n"
	                 "  --perplexity FILE TEXTFILE [N]\n"
	                 "                           how well the model predicts the first N tokens of TEXTFILE (default "
	                 "512)\n"
	                 "\n"
	                 "Models are looked for in ./models, ~/.lmstudio/models and ~/models.\n");
}
