/* cli.h - the command line: one parser recognises every option and mode, and main() runs the mode it found. Adding an
 * option means adding it here - to the parser and to the usage text - and nowhere else. */

#ifndef APP_CLI_H
#define APP_CLI_H

#include "dd.h"
#include "llmcpu.h"
#include "ui.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum app_mode
{
	APP_MODE_CHAT = 0, /* the default: pick or download a model, then chat (or answer -p once) */
	APP_MODE_HELP,
	APP_MODE_VERSION,
	APP_MODE_LIST_MODELS,
	APP_MODE_DOWNLOAD,
	APP_MODE_GGUF_INFO,
	APP_MODE_GGUF_STATS,
	APP_MODE_INSPECT_MODEL,
	APP_MODE_INSPECT_ALL,
	APP_MODE_MODEL_INFO,
	APP_MODE_PROBE,
	APP_MODE_FORWARD,
	APP_MODE_TOKENIZE,
	APP_MODE_PROMPT,
	APP_MODE_GEN,
	APP_MODE_PERPLEXITY
} app_mode;

enum
{
	APP_MODE_COUNT = 16,
	APP_MAX_MODE_ARGS = 4 /* the most positional arguments a mode reads; more are taken and not kept */
};

/* What the command line asks for. Its strings are views into the command line, which lives for the whole run. */
typedef struct app_options
{
	app_mode mode;
	size_t n_args;
	dd_string args[APP_MAX_MODE_ARGS]; /* the mode's positional arguments */

	dd_string model;          /* -m: a path, or a name from the download catalogue */
	dd_string prompt;         /* -p: answer this one message and exit */
	dd_string system_prompt;  /* --system */
	dd_string translate_from; /* --translate FROM:TO: translate instead of chatting */
	dd_string translate_to;
	dd_string task;  /* --task: an embedding model's task (embed.h); empty: chosen by mode */
	dd_string draft; /* --draft: an MTP drafter; empty: look for one (Gemma 4) */
	llmcpu_sampler_params sampler;
	uint64_t seed; /* 0: random */
	llmcpu_weight_format weights;
	int32_t dim;       /* --dim: embedding values to keep; 0: all */
	int32_t n_draft;   /* --draft-n: most tokens drafted a step; 0: the library's default */
	int32_t n_predict; /* -n: most tokens a reply; 0: until the turn ends */
	int32_t n_ctx;     /* -c: 0: min(4096, the model's training context) */
	int32_t n_threads; /* -t: 0: the host's default */
	bool no_draft;     /* --no-draft */
	bool kv_f32;       /* --kv-f32: an F32 K/V cache */
	bool think;        /* --think: let the model reason before it answers */
	bool perf;
	bool verbose;
	bool yes; /* answer yes to download questions */
} app_options;

/* The chat with every default: Q8_0 weights, the library's sampler, no limits. */
app_options app_default_options(void);

/* Reads the command line, args[0] the program, into *out. On failure out is left as it was, and error holds what was
 * wrong, without the "llmcpu: " the program prints before it. */
dd_status app_parse_options(dd_view_string args, app_options* out, dd_error* error);

/* "en:de" as from "en" and to "de", views into pair: false unless both are non-empty and there is one colon. */
bool app_parse_language_pair(dd_string pair, dd_string* from, dd_string* to);

/* A whole number in base 10, as strtoll reads one: leading blanks, a sign, digits and nothing after them. False for
 * anything else, or one outside int64_t. */
bool app_parse_i64(dd_string text, int64_t* out);
/* A decimal number, as strtod reads one: leading blanks, a sign, digits with a point, an exponent, and nothing after
 * them. False for anything else, and for one too large to be finite. */
bool app_parse_f64(dd_string text, double* out);

/* Writes the usage text, naming the program argv0, to standard output. */
void app_print_usage(app_ui* ui, dd_string argv0);

#endif
