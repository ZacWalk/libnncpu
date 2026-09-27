/* llmcpu_app_tests.c - the llmcpu app's own cases, on its C sources as llmcpu_app links them: the command line and its
 * refusals, word for word; the names, folders, maps and replacements of model files; the chat's commands and summary
 * line, the console, Ctrl-C and the threads, and chats with a tiny model, one answer and the REPL; and the diagnostic
 * modes' output, line for line. The app's state is one static struct, as main.c keeps it, made afresh for each case
 * from the case's tally; the console writes into memory and reads a script. A case's files are in a folder of its own
 * in the current folder - ctest gives each suite one in the build tree - which the case removes when it ends, and
 * when it starts, should a killed run have left it. Cases that make a model or read a GGUF index skip on a CPU
 * without AVX2, FMA and F16C. */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "llmcpu_app_tests.h"

#include "llmcpu_test_support.h"

#include "app.h"
#include "chat.h"
#include "cli.h"
#include "devtools.h"
#include "embed.h"
#include "host.h"
#include "models.h"
#include "native.h"
#include "platform.h"
#include "ui.h"

#include "libdesktop/sys/file.h"
#include "libdesktop/sys/mapping.h"
#include "libdesktop/sys/path.h"
#include "libdesktop/sys/transfer.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#if !defined(_WIN32)
#include <unistd.h>
#endif

enum
{
	TEST_MAX_ARGS = 64 /* the longest command line a case parses, the program included */
};

/* ---- What the cases share ------------------------------------------------------------------------------------- */

/* The app's state, as main.c keeps it: one, static, made afresh for each case that runs the app. */
static app_state test_app;

static dd_string test_s(const char* text)
{
	return dd_string_cstr(text);
}

/* A script's line in place of one too long for the app's buffer: the console refuses it as sys's does. */
static const char test_too_long[] = "(a line longer than the app reads)";

/* The console a case gives the app: what it writes to each stream, kept in memory, and the lines of a script, read in
 * turn. */
typedef struct test_console
{
	dd_arena arena;
	dd_memory_file out;
	dd_memory_file err;
	const char* const* input; /* the script: lines, ending in a null */
	size_t read;              /* the lines read so far */
	bool failed;              /* a write found no memory */
} test_console;

static void test_console_write(void* ctx, sys_stream stream, dd_string text)
{
	test_console* c = (test_console*)ctx;
	dd_memory_file* file = stream == SYS_STREAM_OUT ? &c->out : &c->err;
	if (dd_memory_file_write_at(file, (uint64_t)file->len, dd_string_bytes(text)) != DD_OK)
	{
		c->failed = true;
	}
}

static dd_status test_console_read(void* ctx, dd_slice_u8 storage, dd_string* line, bool* got)
{
	test_console* c = (test_console*)ctx;
	*got = false;
	if (c->input[c->read] == NULL)
	{
		return DD_OK;
	}
	const char* text = c->input[c->read++];
	const size_t len = strlen(text);
	if (text == test_too_long || len > storage.len)
	{
		return DD_TOO_SMALL;
	}
	if (len != 0)
	{
		memcpy(storage.p, text, len);
	}
	*line = dd_string_make(storage.p, len);
	*got = true;
	return DD_OK;
}

/* Makes the app's state afresh for a case - every block from its tally - with c in place of sys's console, reading
 * the script input (null: none). */
static void test_app_begin(dd_test* t, test_console* c, const char* const* input)
{
	static const char* const no_input[] = {NULL};
	memset(c, 0, sizeof *c);
	llmcpu_test_arena(t, &c->arena);
	dd_memory_file_growable(&c->out, &c->arena);
	dd_memory_file_growable(&c->err, &c->arena);
	c->input = input != NULL ? input : no_input;
	app_state_init(&test_app, t->alloc);
	test_app.ui.sink.write = test_console_write;
	test_app.ui.sink.ctx = c;
	test_app.ui.source.read_line = test_console_read;
	test_app.ui.source.ctx = c;
}

/* Closes what the app holds, as main() does, and then the console. */
static void test_app_end(dd_test* t, test_console* c)
{
	app_state_close(&test_app);
	DD_EXPECT(t, !c->failed);
	dd_arena_free(&c->arena);
}

/* What the app has written to standard output, what it holds included. */
static dd_view_u8 test_out(test_console* c)
{
	app_out_flush(&test_app.ui);
	return dd_memory_file_bytes(&c->out);
}

static dd_view_u8 test_err(const test_console* c)
{
	return dd_memory_file_bytes(&c->err);
}

static dd_string test_text(dd_view_u8 bytes)
{
	return dd_string_of_bytes(bytes);
}

/* Whether text holds word, which is not empty. */
static bool test_has(dd_view_u8 text, const char* word)
{
	const size_t n = strlen(word);
	for (size_t i = 0; n != 0 && n <= text.len && i <= text.len - n; ++i)
	{
		if (memcmp(text.p + i, word, n) == 0)
		{
			return true;
		}
	}
	return false;
}

/* Prints up to 900 bytes of text under the case's result, for whoever reads a failure. */
static void test_show(dd_test* t, const char* label, dd_view_u8 text)
{
	char note[1000];
	const size_t n = text.len < 900 ? text.len : 900;
	(void)snprintf(note, sizeof note, "%s: %.*s", label, (int)n, n != 0 ? (const char*)text.p : "");
	dd_test_note(t, note);
}

/* Checks that text holds word, and shows text when it does not; line is the caller's. */
static bool test_expect_has(dd_test* t, dd_view_u8 text, const char* word, int line)
{
	char what[400];
	(void)snprintf(what, sizeof what, "the text holds \"%.300s\"", word);
	if (dd_test_expect(t, test_has(text, word), what, __FILE__, line))
	{
		return true;
	}
	test_show(t, "the text", text);
	return false;
}

/* Starts text with start? */
static bool test_starts(dd_view_u8 text, const char* start)
{
	const size_t n = strlen(start);
	return n <= text.len && (n == 0 || memcmp(text.p, start, n) == 0);
}

/* A text read a line at a time. */
typedef struct test_lines
{
	dd_view_u8 text;
	size_t at;
} test_lines;

static test_lines test_lines_of(dd_view_u8 text)
{
	test_lines lines;
	lines.text = text;
	lines.at = 0;
	return lines;
}

/* The next line, without its newline; empty past the end. */
static dd_string test_line(test_lines* l)
{
	const size_t start = l->at;
	size_t end = start;
	if (l->text.p == NULL || start >= l->text.len)
	{
		return dd_string_make(NULL, 0);
	}
	while (end < l->text.len && l->text.p[end] != '\n')
	{
		++end;
	}
	l->at = end < l->text.len ? end + 1 : end;
	return dd_string_make(l->text.p + start, end - start);
}

/* A folder of the case's own, in the current folder, for the files it makes; its paths are in its arena. */
typedef struct test_folder
{
	dd_test* t;
	dd_arena arena;
	dd_string path;
} test_folder;

/* Removes path - a file, or a folder and all it holds - when it is there. One that cannot be removed is left for the
 * next run to remove. */
static void test_remove(test_folder* f, dd_string path)
{
	sys_file_info info;
	sys_transfer_result result;
	memset(&info, 0, sizeof info);
	memset(&result, 0, sizeof result);
	if (path.len == 0 || sys_path_info(path, &info, NULL) != DD_OK)
	{
		return;
	}
	const dd_arena_mark mark = dd_arena_save(&f->arena);
	(void)sys_delete_items((dd_view_string){&path, 1}, SYS_DELETE_PERMANENT, NULL, &f->arena, &result, NULL);
	dd_arena_restore(&f->arena, mark);
}

/* The folder "test-SUITE.CASE", made empty: false, with the case failed, when it cannot be. test_folder_end follows
 * either way. */
static bool test_folder_begin(dd_test* t, test_folder* f)
{
	char name[256];
	memset(f, 0, sizeof *f);
	f->t = t;
	llmcpu_test_arena(t, &f->arena);
	(void)snprintf(name, sizeof name, "test-%s.%s", t->suite, t->name);
	f->path = dd_arena_string(&f->arena, test_s(name));
	test_remove(f, f->path);
	return DD_EXPECT(t, f->path.len != 0) && DD_EXPECT_OK(t, sys_dir_create(f->path, NULL));
}

static void test_folder_end(test_folder* f)
{
	test_remove(f, f->path);
	dd_arena_free(&f->arena);
}

/* name inside folder, joined as the app joins paths, in f's arena. */
static dd_string test_join(test_folder* f, dd_string folder, const char* name)
{
	dd_string path = dd_string_make(NULL, 0);
	(void)app_path_join(folder, test_s(name), &f->arena, &path);
	return path;
}

static dd_string test_path(test_folder* f, const char* name)
{
	return test_join(f, f->path, name);
}

/* Writes bytes as the file at path, in place of any there: false, with the case failed, when it cannot. */
static bool test_write(dd_test* t, dd_string path, dd_view_u8 bytes)
{
	sys_open_mode mode;
	sys_file file;
	size_t done = 0;
	memset(&mode, 0, sizeof mode);
	memset(&file, 0, sizeof file);
	mode.access = SYS_ACCESS_WRITE;
	mode.disposition = SYS_CREATE_ALWAYS;
	mode.share = SYS_SHARE_READ;
	if (!DD_EXPECT_OK(t, sys_file_open(path, mode, &file, NULL)))
	{
		return false;
	}
	const dd_status status = bytes.len != 0 ? sys_file_write_at(&file, 0, bytes, &done, NULL) : DD_OK;
	sys_file_close(&file);
	return DD_EXPECT_OK(t, status) && DD_EXPECT_EQ_U64(t, bytes.len, done);
}

static bool test_write_text(dd_test* t, dd_string path, const char* text)
{
	return test_write(t, path, dd_view_u8_make((const uint8_t*)text, strlen(text)));
}

/* A file the app takes for a model by its name alone: GGUF's magic and nothing more. */
static bool test_touch(dd_test* t, dd_string path)
{
	return test_write_text(t, path, "GGUF");
}

/* The file at path read whole into storage; empty when it cannot be. */
static dd_string test_read(dd_string path, dd_slice_u8 storage)
{
	size_t size = 0;
	if (sys_file_read_all(path, storage, &size, NULL) != DD_OK)
	{
		return dd_string_make(NULL, 0);
	}
	return dd_string_make(storage.p, size);
}

/* The test support's tiny Qwen3 - two layers, 64 wide, a 30-token vocabulary - written as name in f: its path, or
 * empty, with the case failed. */
static dd_string test_tiny_model(test_folder* f, const char* name)
{
	llmcpu_test_gguf g;
	const dd_string path = test_path(f, name);
	llmcpu_test_gguf_begin(f->t, &g);
	llmcpu_test_gguf_tiny_qwen3(&g, 0);
	const dd_view_u8 bytes = llmcpu_test_gguf_bytes(&g);
	const bool written = DD_EXPECT(f->t, bytes.len != 0) && test_write(f->t, path, bytes);
	llmcpu_test_gguf_end(&g);
	return written ? path : dd_string_make(NULL, 0);
}

/* The options of a chat with the model at path: greedy, three tokens a reply, a 64-token context, two threads. */
static void test_tiny_chat(dd_string path)
{
	app_options* o = &test_app.options;
	o->model = path;
	o->n_ctx = 64;
	o->n_predict = 3;
	o->seed = 1;
	o->sampler.temperature = 0.0f;
	app_host_start(&test_app.host, 2);
}

/* Sets the app's mode and its arguments: first, when it is not empty, then rest, a list ending in a null (null:
 * none). */
static void test_mode(app_mode mode, dd_string first, const char* const* rest)
{
	app_options* o = &test_app.options;
	o->mode = mode;
	o->n_args = 0;
	if (first.len != 0)
	{
		o->args[o->n_args++] = first;
	}
	for (size_t i = 0; rest != NULL && rest[i] != NULL && o->n_args < APP_MAX_MODE_ARGS; ++i)
	{
		o->args[o->n_args++] = test_s(rest[i]);
	}
}

/* ---- llmcpu_app_cli: the command line ------------------------------------------------------------------------- */

/* Reads the command line "llmcpu" then args, a list ending in a null, into *out, from the defaults. */
static dd_status test_parse(const char* const* args, app_options* out, dd_error* error)
{
	dd_string list[TEST_MAX_ARGS];
	size_t n = 0;
	list[n++] = test_s("llmcpu");
	for (size_t i = 0; args[i] != NULL && n < TEST_MAX_ARGS; ++i)
	{
		list[n++] = test_s(args[i]);
	}
	*out = app_default_options();
	memset(error, 0, sizeof *error);
	return app_parse_options((dd_view_string){list, n}, out, error);
}

/* Nothing on the command line is the chat with every default: 8-bit weights and the library's sampler. */
static void test_cli_defaults(dd_test* t)
{
	static const char* const none[] = {NULL};
	const app_options d = app_default_options();
	const llmcpu_sampler_params s = llmcpu_sampler_default_params();
	app_options o;
	dd_error error;
	DD_EXPECT(t, d.mode == APP_MODE_CHAT && d.n_args == 0 && d.weights == LLMCPU_WEIGHTS_Q8_0);
	DD_EXPECT(t, d.model.len == 0 && d.prompt.len == 0 && d.system_prompt.len == 0 && d.translate_from.len == 0 &&
	                 d.translate_to.len == 0 && d.task.len == 0 && d.draft.len == 0);
	DD_EXPECT(t, d.sampler.temperature == s.temperature && d.sampler.top_k == s.top_k && d.sampler.top_p == s.top_p &&
	                 d.sampler.min_p == s.min_p);
	DD_EXPECT(t, d.seed == 0 && d.dim == 0 && d.n_draft == 0 && d.n_predict == 0 && d.n_ctx == 0 && d.n_threads == 0);
	DD_EXPECT(t, !d.no_draft && !d.kv_f32 && !d.think && !d.perf && !d.verbose && !d.yes);
	DD_EXPECT_OK(t, test_parse(none, &o, &error));
	DD_EXPECT(t, o.mode == APP_MODE_CHAT && o.n_args == 0 && o.model.len == 0 && error.text[0] == '\0');
}

/* Every option in its short spelling, each value where it belongs; -b is taken and its value dropped. */
static void test_cli_options(dd_test* t)
{
	static const char* const args[] = {"-m",      "model.gguf",  "-p",         "hello",     "-sys",    "be brief",
	                                   "-n",      "32",          "-c",         "2048",      "-t",      "4",
	                                   "--temp",  "0.5",         "--top-k",    "20",        "--top-p", "0.9",
	                                   "--min-p", "0.1",         "-s",         "42",        "--q4",    "--perf",
	                                   "-v",      "-y",          "--no-draft", "--kv-f32",  "--think", "--dim",
	                                   "256",     "-md",         "mtp.gguf",   "--draft-n", "3",       "--task",
	                                   "query",   "--translate", "en:de",      "-b",        "512",     NULL};
	app_options o;
	dd_error error;
	if (!DD_EXPECT_OK(t, test_parse(args, &o, &error)))
	{
		dd_test_note(t, error.text);
		return;
	}
	DD_EXPECT(t, o.mode == APP_MODE_CHAT && o.n_args == 0);
	DD_EXPECT_STR(t, "model.gguf", o.model);
	DD_EXPECT_STR(t, "hello", o.prompt);
	DD_EXPECT_STR(t, "be brief", o.system_prompt);
	DD_EXPECT_STR(t, "mtp.gguf", o.draft);
	DD_EXPECT_STR(t, "query", o.task);
	DD_EXPECT_STR(t, "en", o.translate_from);
	DD_EXPECT_STR(t, "de", o.translate_to);
	DD_EXPECT_EQ_I64(t, 32, o.n_predict);
	DD_EXPECT_EQ_I64(t, 2048, o.n_ctx);
	DD_EXPECT_EQ_I64(t, 4, o.n_threads);
	DD_EXPECT_EQ_I64(t, 256, o.dim);
	DD_EXPECT_EQ_I64(t, 3, o.n_draft);
	DD_EXPECT_EQ_I64(t, 20, o.sampler.top_k);
	DD_EXPECT_EQ_U64(t, 42, o.seed);
	DD_EXPECT(t, o.sampler.temperature == 0.5f && o.sampler.top_p == 0.9f && o.sampler.min_p == 0.1f);
	DD_EXPECT(t, o.weights == LLMCPU_WEIGHTS_Q4);
	DD_EXPECT(t, o.perf && o.verbose && o.yes && o.no_draft && o.kv_f32 && o.think);
}

/* The long spellings, both forms of those with an underscore, and the last of a repeated option. */
static void test_cli_long_spellings(dd_test* t)
{
	static const char* const args[] = {"--model",     "a.gguf",
	                                   "--prompt",    "hi",
	                                   "--system",    "s",
	                                   "--n-predict", "1",
	                                   "--n_predict", "5",
	                                   "--ctx-size",  "64",
	                                   "--ctx_size",  "128",
	                                   "--threads",   "2",
	                                   "--top_k",     "1",
	                                   "--top_p",     "0.5",
	                                   "--min_p",     "0.25",
	                                   "--seed",      "9",
	                                   "--bf16",      "--verbose",
	                                   "--yes",       "--model-draft",
	                                   "d.gguf",      "--batch_size",
	                                   "8",           NULL};
	static const char* const weights[] = {"--q4", "--q8", "--draft", "x.gguf", NULL};
	app_options o;
	dd_error error;
	if (DD_EXPECT_OK(t, test_parse(args, &o, &error)))
	{
		DD_EXPECT_STR(t, "a.gguf", o.model);
		DD_EXPECT_STR(t, "hi", o.prompt);
		DD_EXPECT_STR(t, "s", o.system_prompt);
		DD_EXPECT_STR(t, "d.gguf", o.draft);
		DD_EXPECT_EQ_I64(t, 5, o.n_predict);
		DD_EXPECT_EQ_I64(t, 128, o.n_ctx);
		DD_EXPECT_EQ_I64(t, 2, o.n_threads);
		DD_EXPECT_EQ_I64(t, 1, o.sampler.top_k);
		DD_EXPECT_EQ_U64(t, 9, o.seed);
		DD_EXPECT(t, o.sampler.top_p == 0.5f && o.sampler.min_p == 0.25f);
		DD_EXPECT(t, o.weights == LLMCPU_WEIGHTS_BF16 && o.verbose && o.yes);
	}
	if (DD_EXPECT_OK(t, test_parse(weights, &o, &error)))
	{
		DD_EXPECT(t, o.weights == LLMCPU_WEIGHTS_Q8_0);
		DD_EXPECT_STR(t, "x.gguf", o.draft);
	}
}

/* Parses args, which must be refused with the words want, and checks the options are left as they were; line is the
 * caller's. */
static void test_refusal(dd_test* t, const char* const* args, const char* want, int line)
{
	app_options o;
	dd_error error;
	char what[700];
	const dd_status status = test_parse(args, &o, &error);
	(void)snprintf(what, sizeof what, "refused with \"%s\", not \"%s\"", want, error.text);
	(void)dd_test_expect(t, status == DD_INVALID_ARGUMENT && strcmp(error.text, want) == 0, what, __FILE__, line);
	(void)dd_test_expect(t, o.mode == APP_MODE_CHAT && o.n_args == 0 && o.n_predict == 0 && o.model.len == 0,
	                     "the options are left as they were", __FILE__, line);
}

/* "-bf16" and "-temp" are older spellings of "--bf16" and "--temp"; a refusal names the option as it was typed. Two
 * letters are not one, and the self-tests' "--test" has gone with them. */
static void test_cli_older_spellings(dd_test* t)
{
	static const char* const args[] = {"-bf16", "-temp", "0.25", "-perf", "-think", NULL};
	static const char* const warm[] = {"-temp", "warm", NULL};
	static const char* const two[] = {"-x", NULL};
	static const char* const tests[] = {"--test", NULL};
	static const char* const old_tests[] = {"-test", NULL};
	app_options o;
	dd_error error;
	if (DD_EXPECT_OK(t, test_parse(args, &o, &error)))
	{
		DD_EXPECT(t, o.weights == LLMCPU_WEIGHTS_BF16 && o.sampler.temperature == 0.25f && o.perf && o.think);
	}
	test_refusal(t, warm, "-temp needs a number from 0 to 100, not 'warm'", __LINE__);
	test_refusal(t, two, "unknown argument '-x' (see --help)", __LINE__);
	test_refusal(t, tests, "unknown argument '--test' (see --help)", __LINE__);
	test_refusal(t, old_tests, "unknown argument '-test' (see --help)", __LINE__);
}

/* Parses args, which must be taken, into *o, and checks the mode and the count of its arguments; line is the
 * caller's. */
static bool test_mode_of(dd_test* t, const char* const* args, app_mode mode, size_t n_args, app_options* o, int line)
{
	dd_error error;
	char what[200];
	const dd_status status = test_parse(args, o, &error);
	(void)snprintf(what, sizeof what, "\"%s ...\" is mode %d with %zu arguments", args[0], (int)mode, n_args);
	if (!dd_test_expect(t, status == DD_OK && o->mode == mode && o->n_args == n_args, what, __FILE__, line))
	{
		dd_test_note(t, error.text);
		return false;
	}
	return true;
}

/* Each mode, its required arguments taken as they come and its optional ones only when they do not look like an
 * option; one mode given twice is one mode. */
static void test_cli_modes(dd_test* t)
{
	static const char* const help[] = {"--help", NULL};
	static const char* const help_twice[] = {"--help", "-h", NULL};
	static const char* const version[] = {"--version", NULL};
	static const char* const list[] = {"--list-models", NULL};
	static const char* const inspect_all[] = {"--inspect-all", NULL};
	static const char* const download[] = {"--download", NULL};
	static const char* const download_name[] = {"-y", "--download", "gemma-3-1b-q6k", NULL};
	static const char* const download_flag[] = {"--download", "-y", NULL};
	static const char* const info[] = {"--gguf-info", "f.gguf", NULL};
	static const char* const stats[] = {"--gguf-stats", "f.gguf", "attn", NULL};
	static const char* const stats_flag[] = {"--gguf-stats", "f.gguf", "-v", NULL};
	static const char* const inspect[] = {"--inspect-model", "f.gguf", NULL};
	static const char* const model_info[] = {"--gemma-info", "f.gguf", NULL};
	static const char* const probe[] = {"--gemma-probe", "f.gguf", "3", NULL};
	static const char* const forward[] = {"--gemma-forward", "f.gguf", NULL};
	static const char* const tokenize[] = {"--gemma-tokenize", "f.gguf", "-x", NULL};
	static const char* const prompt[] = {"--gemma-prompt", "f.gguf", "hi", "8", "128", NULL};
	static const char* const prompt_empty[] = {"--gemma-prompt", "f.gguf", "hi", "", "-t", "2", NULL};
	static const char* const gen[] = {"--gemma-gen", "f.gguf", "1 2 3", "--bf16", NULL};
	static const char* const perplexity[] = {"--perplexity", "f.gguf", "t.txt", "64", NULL};
	app_options o;
	(void)test_mode_of(t, help, APP_MODE_HELP, 0, &o, __LINE__);
	(void)test_mode_of(t, help_twice, APP_MODE_HELP, 0, &o, __LINE__);
	(void)test_mode_of(t, version, APP_MODE_VERSION, 0, &o, __LINE__);
	(void)test_mode_of(t, list, APP_MODE_LIST_MODELS, 0, &o, __LINE__);
	(void)test_mode_of(t, inspect_all, APP_MODE_INSPECT_ALL, 0, &o, __LINE__);
	(void)test_mode_of(t, download, APP_MODE_DOWNLOAD, 0, &o, __LINE__);
	if (test_mode_of(t, download_name, APP_MODE_DOWNLOAD, 1, &o, __LINE__))
	{
		DD_EXPECT_STR(t, "gemma-3-1b-q6k", o.args[0]);
		DD_EXPECT(t, o.yes);
	}
	if (test_mode_of(t, download_flag, APP_MODE_DOWNLOAD, 0, &o, __LINE__))
	{
		DD_EXPECT(t, o.yes);
	}
	if (test_mode_of(t, info, APP_MODE_GGUF_INFO, 1, &o, __LINE__))
	{
		DD_EXPECT_STR(t, "f.gguf", o.args[0]);
	}
	if (test_mode_of(t, stats, APP_MODE_GGUF_STATS, 2, &o, __LINE__))
	{
		DD_EXPECT_STR(t, "attn", o.args[1]);
	}
	if (test_mode_of(t, stats_flag, APP_MODE_GGUF_STATS, 1, &o, __LINE__))
	{
		DD_EXPECT(t, o.verbose);
	}
	(void)test_mode_of(t, inspect, APP_MODE_INSPECT_MODEL, 1, &o, __LINE__);
	(void)test_mode_of(t, model_info, APP_MODE_MODEL_INFO, 1, &o, __LINE__);
	(void)test_mode_of(t, probe, APP_MODE_PROBE, 2, &o, __LINE__);
	(void)test_mode_of(t, forward, APP_MODE_FORWARD, 1, &o, __LINE__);
	if (test_mode_of(t, tokenize, APP_MODE_TOKENIZE, 2, &o, __LINE__))
	{
		DD_EXPECT_STR(t, "-x", o.args[1]);
	}
	if (test_mode_of(t, prompt, APP_MODE_PROMPT, 4, &o, __LINE__))
	{
		DD_EXPECT_STR(t, "128", o.args[3]);
	}
	if (test_mode_of(t, prompt_empty, APP_MODE_PROMPT, 3, &o, __LINE__))
	{
		DD_EXPECT(t, o.args[2].len == 0 && o.n_threads == 2);
	}
	if (test_mode_of(t, gen, APP_MODE_GEN, 2, &o, __LINE__))
	{
		DD_EXPECT(t, o.weights == LLMCPU_WEIGHTS_BF16);
	}
	(void)test_mode_of(t, perplexity, APP_MODE_PERPLEXITY, 3, &o, __LINE__);
}

/* What the parser refuses, in the words the C++ app printed after "llmcpu: ". */
static void test_cli_refusals(dd_test* t)
{
	static const char* const unknown[] = {"--nope", NULL};
	static const char* const late[] = {"-n", "5", "-m", "x.gguf", "--nope", NULL};
	static const char* const stray[] = {"stray", NULL};
	static const char* const negative[] = {"-n", "-1", NULL};
	static const char* const fraction[] = {"--n-predict", "1.5", NULL};
	static const char* const context[] = {"-c", "2000000", NULL};
	static const char* const threads[] = {"-t", "65", NULL};
	static const char* const top_k[] = {"--top-k", "99999999999", NULL};
	static const char* const temp[] = {"--temp", "abc", NULL};
	static const char* const hot[] = {"--temp", "101", NULL};
	static const char* const infinite[] = {"--temp", "inf", NULL};
	static const char* const top_p[] = {"--top-p", "1.5", NULL};
	static const char* const min_p[] = {"--min-p", "-0.1", NULL};
	static const char* const dim[] = {"--dim", "0", NULL};
	static const char* const draft_n[] = {"--draft-n", "16", NULL};
	static const char* const seed[] = {"-s", "x", NULL};
	static const char* const no_seed[] = {"--seed", "", NULL};
	static const char* const no_model[] = {"-m", NULL};
	static const char* const no_prompt[] = {"--prompt", NULL};
	static const char* const no_file[] = {"--gguf-info", NULL};
	static const char* const one_of_two[] = {"--gemma-tokenize", "f.gguf", NULL};
	static const char* const two_modes[] = {"--help", "--version", NULL};
	static const char* const extra[] = {"--gguf-info", "f.gguf", "extra", NULL};
	static const char* const one_language[] = {"--translate", "en", NULL};
	static const char* const three_languages[] = {"--translate", "en:de:fr", NULL};
	static const char* const task[] = {"--task", "poetry", NULL};
	test_refusal(t, unknown, "unknown argument '--nope' (see --help)", __LINE__);
	test_refusal(t, late, "unknown argument '--nope' (see --help)", __LINE__);
	test_refusal(t, stray, "unknown argument 'stray' (see --help)", __LINE__);
	test_refusal(t, negative, "-n needs a whole number from 0 to 2147483647, not '-1'", __LINE__);
	test_refusal(t, fraction, "--n-predict needs a whole number from 0 to 2147483647, not '1.5'", __LINE__);
	test_refusal(t, context, "-c needs a whole number from 0 to 1048576, not '2000000'", __LINE__);
	test_refusal(t, threads, "-t needs a whole number from 0 to 64, not '65'", __LINE__);
	test_refusal(t, top_k, "--top-k needs a whole number from 0 to 2147483647, not '99999999999'", __LINE__);
	test_refusal(t, temp, "--temp needs a number from 0 to 100, not 'abc'", __LINE__);
	test_refusal(t, hot, "--temp needs a number from 0 to 100, not '101'", __LINE__);
	test_refusal(t, infinite, "--temp needs a number from 0 to 100, not 'inf'", __LINE__);
	test_refusal(t, top_p, "--top-p needs a number from 0 to 1, not '1.5'", __LINE__);
	test_refusal(t, min_p, "--min-p needs a number from 0 to 1, not '-0.1'", __LINE__);
	test_refusal(t, dim, "--dim needs a whole number from 1 to 65536, not '0'", __LINE__);
	test_refusal(t, draft_n, "--draft-n needs a whole number from 1 to 15, not '16'", __LINE__);
	test_refusal(t, seed, "-s needs a whole number, not 'x'", __LINE__);
	test_refusal(t, no_seed, "--seed needs a whole number, not ''", __LINE__);
	test_refusal(t, no_model, "-m needs a value", __LINE__);
	test_refusal(t, no_prompt, "--prompt needs a value", __LINE__);
	test_refusal(t, no_file, "--gguf-info needs 1 argument (see --help)", __LINE__);
	test_refusal(t, one_of_two, "--gemma-tokenize needs 2 arguments (see --help)", __LINE__);
	test_refusal(t, two_modes, "--version cannot be combined with another mode", __LINE__);
	test_refusal(t, extra, "unknown argument 'extra' (see --help)", __LINE__);
	test_refusal(t, one_language, "--translate needs two languages as FROM:TO, e.g. en:de, not 'en'", __LINE__);
	test_refusal(t, three_languages, "--translate needs two languages as FROM:TO, e.g. en:de, not 'en:de:fr'",
	             __LINE__);
	test_refusal(t, task,
	             "--task needs one of none, query, document, similarity, classification, clustering, qa, fact, code, "
	             "not 'poetry'",
	             __LINE__);

	/* A refusal's words fit dd_error's text: an argument too long for it is cut, between characters. */
	{
		char long_argument[301];
		memset(long_argument, 'x', 300);
		long_argument[300] = '\0';
		const char* const args[] = {long_argument, NULL};
		app_options o;
		dd_error error;
		DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, test_parse(args, &o, &error));
		DD_EXPECT(t, strlen(error.text) < sizeof error.text && strncmp(error.text, "unknown argument 'xxx", 21) == 0);
	}
}

/* A negative seed - the old "-1" - asks for a random one, as 0 does; the number is read as strtoll reads it. */
static void test_cli_seeds(dd_test* t)
{
	static const char* const minus_one[] = {"-s", "-1", NULL};
	static const char* const seven[] = {"-s", "7", NULL};
	static const char* const zero[] = {"--seed", "0", NULL};
	static const char* const plus[] = {"-s", "+5", NULL};
	static const char* const blank[] = {"-s", " 3", NULL};
	static const char* const huge[] = {"-s", "18446744073709551615", NULL};
	app_options o;
	dd_error error;
	DD_EXPECT(t, test_parse(minus_one, &o, &error) == DD_OK && o.seed == 0);
	DD_EXPECT(t, test_parse(seven, &o, &error) == DD_OK && o.seed == 7);
	DD_EXPECT(t, test_parse(zero, &o, &error) == DD_OK && o.seed == 0);
	DD_EXPECT(t, test_parse(plus, &o, &error) == DD_OK && o.seed == 5);
	DD_EXPECT(t, test_parse(blank, &o, &error) == DD_OK && o.seed == 3);
	test_refusal(t, huge, "-s needs a whole number, not '18446744073709551615'", __LINE__);
}

/* FROM:TO: two languages around one colon, both there. */
static void test_cli_language_pairs(dd_test* t)
{
	dd_string from = dd_string_make(NULL, 0);
	dd_string to = dd_string_make(NULL, 0);
	DD_EXPECT(t, app_parse_language_pair(test_s("en:de"), &from, &to));
	DD_EXPECT_STR(t, "en", from);
	DD_EXPECT_STR(t, "de", to);
	DD_EXPECT(t, app_parse_language_pair(test_s("zh-Hans:en"), &from, &to));
	DD_EXPECT_STR(t, "zh-Hans", from);
	DD_EXPECT_STR(t, "en", to);
	DD_EXPECT(t,
	          !app_parse_language_pair(test_s(""), &from, &to) && !app_parse_language_pair(test_s("en"), &from, &to));
	DD_EXPECT(t, !app_parse_language_pair(test_s(":de"), &from, &to) &&
	                 !app_parse_language_pair(test_s("en:"), &from, &to));
	DD_EXPECT(t, !app_parse_language_pair(test_s("en:de:fr"), &from, &to) &&
	                 !app_parse_language_pair(test_s(":"), &from, &to));
}

static bool test_i64(const char* text, int64_t want)
{
	int64_t v = 0;
	return app_parse_i64(test_s(text), &v) && v == want;
}

/* Refused, with *out left alone. */
static bool test_not_i64(const char* text)
{
	int64_t v = 7;
	return !app_parse_i64(test_s(text), &v) && v == 7;
}

/* Whole numbers as strtoll reads them in base 10: blanks first, a sign, digits, and nothing after. */
static void test_cli_whole_numbers(dd_test* t)
{
	DD_EXPECT(t, test_i64("0", 0) && test_i64("-0", 0) && test_i64("+12", 12) && test_i64("  42", 42));
	DD_EXPECT(t, test_i64("\t-7", -7) && test_i64("007", 7));
	DD_EXPECT(t, test_i64("9223372036854775807", INT64_MAX) && test_i64("-9223372036854775808", INT64_MIN));
	DD_EXPECT(t, test_not_i64("9223372036854775808") && test_not_i64("-9223372036854775809"));
	DD_EXPECT(t, test_not_i64("") && test_not_i64("-") && test_not_i64("+") && test_not_i64(" "));
	DD_EXPECT(t, test_not_i64("12x") && test_not_i64("1 ") && test_not_i64("0x10") && test_not_i64("1.0"));
}

static bool test_f64(const char* text, double want)
{
	double v = 0.0;
	return app_parse_f64(test_s(text), &v) && v == want;
}

static bool test_not_f64(const char* text)
{
	double v = 7.0;
	return !app_parse_f64(test_s(text), &v) && v == 7.0;
}

/* Decimal numbers as strtod reads them - each value a command line gives, to the nearest double - but no infinities,
 * NaNs or hexadecimal, and nothing too large to be finite. */
static void test_cli_decimal_numbers(dd_test* t)
{
	DD_EXPECT(t, test_f64("0.7", 0.7) && test_f64("0.95", 0.95) && test_f64("0.05", 0.05) && test_f64("40", 40.0));
	DD_EXPECT(t, test_f64(".5", 0.5) && test_f64("5.", 5.0) && test_f64("-1.25", -1.25) && test_f64("+2", 2.0));
	DD_EXPECT(t, test_f64("1e-3", 0.001) && test_f64("2.5E2", 250.0) && test_f64("1e+2", 100.0));
	DD_EXPECT(t, test_f64(" 3", 3.0) && test_f64("0", 0.0) && test_f64("100", 100.0) && test_f64("007.50", 7.5));
	DD_EXPECT(t, test_not_f64("") && test_not_f64(".") && test_not_f64("-") && test_not_f64("e5"));
	DD_EXPECT(t, test_not_f64("1e") && test_not_f64("1e+") && test_not_f64("1.2.3") && test_not_f64("1 "));
	DD_EXPECT(t, test_not_f64("abc") && test_not_f64("inf") && test_not_f64("nan") && test_not_f64("0x1p3"));
	DD_EXPECT(t, test_not_f64("1e400"));
}

/* The usage text, on standard output: the C++ app's, less the self-tests' line. */
static void test_cli_usage(dd_test* t)
{
	static const char last[] = "Models are looked for in ./models, ~/.lmstudio/models and ~/models.\n";
	test_console c;
	char first[300];
	const dd_string version = llmcpu_version();
	test_app_begin(t, &c, NULL);
	app_print_usage(&test_app.ui, test_s("llmcpu"));
	const dd_view_u8 out = test_out(&c);
	(void)snprintf(first, sizeof first,
	               "llmcpu %.*s - run Gemma, Llama and Qwen GGUF models on the CPU\n\n"
	               "usage: llmcpu [options]            pick a model (or download one) and chat\n"
	               "       llmcpu -m MODEL -p TEXT     answer one message and exit\n\nmodel:\n",
	               (int)version.len, (const char*)version.p);
	DD_EXPECT(t, test_starts(out, first));
	(void)test_expect_has(t, out,
	                      "  --task NAME              prefix for the task: none, query, document, similarity, "
	                      "classification, clustering, qa, fact, code\n",
	                      __LINE__);
	(void)test_expect_has(t, out, "  --download [NAME]        download a model (no NAME: choose from a list)\n",
	                      __LINE__);
	(void)test_expect_has(t, out, "  --perplexity FILE TEXTFILE [N]\n", __LINE__);
	DD_EXPECT(t, !test_has(out, "--test"));
	DD_EXPECT(t, out.len > sizeof last - 1 && memcmp(out.p + out.len - (sizeof last - 1), last, sizeof last - 1) == 0);
	DD_EXPECT_EQ_U64(t, 0, test_err(&c).len);
	test_app_end(t, &c);
}

static const dd_test_case llmcpu_app_cli_cases[] = {
	{"defaults", test_cli_defaults},
	{"options", test_cli_options},
	{"long_spellings", test_cli_long_spellings},
	{"older_spellings", test_cli_older_spellings},
	{"modes", test_cli_modes},
	{"refusals", test_cli_refusals},
	{"seeds", test_cli_seeds},
	{"language_pairs", test_cli_language_pairs},
	{"whole_numbers", test_cli_whole_numbers},
	{"decimal_numbers", test_cli_decimal_numbers},
	{"usage", test_cli_usage},
};

const dd_test_suite llmcpu_app_cli_suite = {"llmcpu_app_cli", llmcpu_app_cli_cases,
                                            sizeof llmcpu_app_cli_cases / sizeof llmcpu_app_cli_cases[0]};

/* ---- llmcpu_app_models: model files, the catalogue, and the files the app maps and replaces -------------------- */

/* A model to chat or embed with is a .gguf in any case, not a vision projector and not a drafter. */
static void test_models_file_names(dd_test* t)
{
	DD_EXPECT(t, app_is_model_file(test_s("a.gguf")) && app_is_model_file(test_s("B.GGUF")) &&
	                 app_is_model_file(test_s("Qwen3.5-0.8B-Q8_0.gguf")));
	DD_EXPECT(t, !app_is_model_file(test_s("mmproj-a.gguf")) && !app_is_model_file(test_s("a-MMPROJ-f16.gguf")));
	DD_EXPECT(t, !app_is_model_file(test_s("mtp-a.gguf")) && !app_is_model_file(test_s("DFLASH-a.gguf")));
	DD_EXPECT(t, !app_is_model_file(test_s("a.gguf.part")) && !app_is_model_file(test_s("a.bin")) &&
	                 !app_is_model_file(test_s("")));
	DD_EXPECT(t, app_is_drafter_file(test_s("MTP-x.gguf")) && app_is_drafter_file(test_s("dflash-x")) &&
	                 !app_is_drafter_file(test_s("x-mtp.gguf")));
}

static bool test_fits(const char* drafter, const char* model)
{
	return app_drafter_fits(test_s(drafter), test_s(model));
}

/* mtp-<name>[-<quant>...].gguf fits the model files whose names start with <name>, in any case, then '-' or '.'. */
static void test_models_drafter_fits(dd_test* t)
{
	DD_EXPECT(t, test_fits("mtp-gemma-4-E2B-it.gguf", "gemma-4-E2B-it-Q8_0.gguf"));
	DD_EXPECT(t, test_fits("mtp-gemma-4-E2B-it-Q8_0.gguf", "gemma-4-E2B-it-Q4_K_M.gguf"));
	DD_EXPECT(t, test_fits("mtp-gemma-4-E2B-it-Q8_0.gguf", "gemma-4-E2B-it.gguf"));
	DD_EXPECT(t, test_fits("MTP-Gemma-4-E2B-IT.GGUF", "gemma-4-e2b-it-q8_0.gguf"));
	DD_EXPECT(t, test_fits("mtp-gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"));
	DD_EXPECT(t, test_fits("mtp-gemma-4-E2B-it-BF16.gguf", "gemma-4-E2B-it-BF16.gguf"));
	DD_EXPECT(t, !test_fits("mtp-gemma-4-E4B-it.gguf", "gemma-4-E2B-it-Q8_0.gguf"));
	DD_EXPECT(t, !test_fits("mtp-gemma-4-E2B.gguf", "gemma-4-E2Bx.gguf"));
	DD_EXPECT(t, !test_fits("mtp-gemma.gguf", "gemma"));
	DD_EXPECT(t, !test_fits("gemma-4-E2B-it.gguf", "gemma-4-E2B-it-Q8_0.gguf"));
	DD_EXPECT(t, !test_fits("mtp-.gguf", "x.gguf"));
	DD_EXPECT(t, !test_fits("mtp-gemma-4-E2B-it.bin", "gemma-4-E2B-it-Q8_0.gguf"));
}

/* Whether url ends in "/" and file. */
static bool test_url_names(dd_string url, dd_string file)
{
	return url.len > file.len && url.p[url.len - file.len - 1] == '/' &&
	       memcmp(url.p + url.len - file.len, file.p, file.len) == 0;
}

/* The revision a catalogue URL pins: what lies between "/resolve/" and the next slash. */
static dd_string test_url_revision(dd_string url)
{
	static const dd_string mark = DD_STR("/resolve/");
	for (size_t at = 0; at + mark.len < url.len; ++at)
	{
		if (memcmp(url.p + at, mark.p, mark.len) == 0)
		{
			const uint8_t* p = url.p + at + mark.len;
			const size_t left = url.len - at - mark.len;
			const uint8_t* end = (const uint8_t*)memchr(p, '/', left);
			return dd_string_make(p, end != NULL ? (size_t)(end - p) : left);
		}
	}
	return dd_string_make(NULL, 0);
}

static bool test_lower_hex(dd_string text, size_t size)
{
	if (text.len != size)
	{
		return false;
	}
	for (size_t i = 0; i < text.len; ++i)
	{
		const uint8_t c = text.p[i];
		if (!(c >= '0' && c <= '9') && !(c >= 'a' && c <= 'f'))
		{
			return false;
		}
	}
	return true;
}

/* The catalogue: the recommended model first, names and files unique and found by either, HTTPS URLs that end in the
 * file, and each drafter made for a model the catalogue offers. */
static void test_models_catalogue(dd_test* t)
{
	static const dd_string https = DD_STR("https://");
	const app_catalog all = app_model_catalog();
	if (!DD_EXPECT(t, all.len > 1))
	{
		return;
	}
	DD_EXPECT(t, !app_is_drafter_file(all.p[0].file));
	for (size_t i = 0; i < all.len; ++i)
	{
		const app_catalog_entry* e = &all.p[i];
		bool unique = true;
		bool fits = !app_is_drafter_file(e->file);
		DD_EXPECT(t, e->name.len != 0 && e->description.len != 0 && e->bytes > 0);
		DD_EXPECT(t, e->url.len > https.len && memcmp(e->url.p, https.p, https.len) == 0);
		DD_EXPECT(t, test_url_names(e->url, e->file) && test_lower_hex(test_url_revision(e->url), 40));
		DD_EXPECT(t, test_lower_hex(e->sha256, 64));
		DD_EXPECT(t, app_find_catalog_entry(e->name) == e && app_find_catalog_entry(e->file) == e);
		for (size_t j = 0; j < all.len; ++j)
		{
			if (j != i)
			{
				unique = unique && !dd_string_eq(e->name, all.p[j].name) && !dd_string_eq(e->file, all.p[j].file);
				fits = fits || (!app_is_drafter_file(all.p[j].file) && app_drafter_fits(e->file, all.p[j].file));
			}
		}
		DD_EXPECT(t, unique && fits);
	}
	DD_EXPECT(t, app_find_catalog_entry(test_s("no-such-model")) == NULL);
	DD_EXPECT(t, app_find_catalog_entry(test_s("GEMMA-3-1B-Q6K")) == NULL);
	const app_catalog_entry* drafter = app_find_catalog_drafter(test_s("models/gemma-4-E2B-it-Q4_K_M.gguf"));
	DD_EXPECT(t, drafter != NULL && dd_string_eq(drafter->name, test_s("mtp-gemma-4-e2b-q8")));
	DD_EXPECT(t, app_find_catalog_drafter(test_s("gemma-3-1b-it-Q6_K.gguf")) == NULL);
}

/* The models below each folder, each folder's sorted byte by byte, each file once however many folders reach it; a
 * folder that is not there is passed over. */
static void test_models_find(dd_test* t)
{
	static const char* const names[] = {"B.GGUF",        "a.gguf",    "mmproj-a.gguf", "mtp-a.gguf",
	                                    "dflash-a.gguf", "notes.txt", "a.gguf.part",   NULL};
	test_folder f;
	if (test_folder_begin(t, &f))
	{
		const dd_string models = test_path(&f, "models");
		const dd_string m1 = test_join(&f, models, "m1");
		const dd_string deeper = test_join(&f, test_join(&f, models, "m2"), "deeper");
		const dd_string other = test_path(&f, "other");
		bool made = DD_EXPECT_OK(t, sys_dir_create_chain(m1, NULL)) &&
		            DD_EXPECT_OK(t, sys_dir_create_chain(deeper, NULL)) &&
		            DD_EXPECT_OK(t, sys_dir_create_chain(other, NULL));
		for (size_t i = 0; made && names[i] != NULL; ++i)
		{
			made = test_touch(t, test_join(&f, models, names[i]));
		}
		made = made && test_touch(t, test_join(&f, m1, "c.gguf")) && test_touch(t, test_join(&f, deeper, "d.gguf")) &&
		       test_touch(t, test_join(&f, other, "e.gguf"));
		const dd_string folders[] = {models, test_path(&f, "missing"), other, models};
		dd_view_string found = {NULL, 0};
		if (made && DD_EXPECT_OK(t, app_find_models_in((dd_view_string){folders, 4}, &f.arena, &found)) &&
		    DD_EXPECT_EQ_U64(t, 5, found.len))
		{
			DD_EXPECT(t, dd_string_eq(found.p[0], test_join(&f, models, "B.GGUF")));
			DD_EXPECT(t, dd_string_eq(found.p[1], test_join(&f, models, "a.gguf")));
			DD_EXPECT(t, dd_string_eq(found.p[2], test_join(&f, m1, "c.gguf")));
			DD_EXPECT(t, dd_string_eq(found.p[3], test_join(&f, deeper, "d.gguf")));
			DD_EXPECT(t, dd_string_eq(found.p[4], test_join(&f, other, "e.gguf")));
		}
		DD_EXPECT_OK(t, app_find_models_in((dd_view_string){NULL, 0}, &f.arena, &found));
		DD_EXPECT_EQ_U64(t, 0, found.len);
	}
	test_folder_end(&f);
}

#if !defined(_WIN32)
static void test_models_find_links(dd_test* t)
{
	test_folder f;
	if (test_folder_begin(t, &f))
	{
		const dd_string models = test_path(&f, "models");
		const dd_string files = test_path(&f, "files");
		const dd_string model_link = test_join(&f, models, "model.gguf");
		const dd_string folder_link = test_join(&f, models, "folder.gguf");
		const dd_string broken_link = test_join(&f, models, "broken.gguf");
		if (DD_EXPECT_OK(t, sys_dir_create_chain(models, NULL)) && DD_EXPECT_OK(t, sys_dir_create_chain(files, NULL)) &&
		    test_touch(t, test_join(&f, files, "model.gguf")) &&
		    DD_EXPECT_EQ_I64(t, 0, symlink("../files/model.gguf", app_ptr(model_link))) &&
		    DD_EXPECT_EQ_I64(t, 0, symlink("../files", app_ptr(folder_link))) &&
		    DD_EXPECT_EQ_I64(t, 0, symlink("missing", app_ptr(broken_link))))
		{
			dd_view_string found = {NULL, 0};
			if (DD_EXPECT_OK(t, app_find_models_in((dd_view_string){&models, 1}, &f.arena, &found)) &&
			    DD_EXPECT_EQ_U64(t, 1, found.len))
			{
				DD_EXPECT(t, dd_string_eq(found.p[0], model_link));
			}
		}
	}
	test_folder_end(&f);
}
#endif

/* A drafter is found below the folders for the model it fits, and app_find_drafter looks beside the model first. */
static void test_models_find_drafter(dd_test* t)
{
	test_folder f;
	test_console c;
	app_path drafter;
	if (test_folder_begin(t, &f))
	{
		const dd_string models = test_path(&f, "models");
		const dd_string sub = test_join(&f, models, "sub");
		const dd_string model = test_join(&f, models, "gemma-4-E2B-it-Q4_K_M.gguf");
		const dd_string want = test_join(&f, sub, "mtp-gemma-4-E2B-it-Q8_0.gguf");
		dd_string found = dd_string_make(NULL, 0);
		if (DD_EXPECT_OK(t, sys_dir_create_chain(sub, NULL)) &&
		    test_touch(t, test_join(&f, sub, "mtp-gemma-4-E4B-it-Q8_0.gguf")) && test_touch(t, want) &&
		    test_touch(t, model))
		{
			DD_EXPECT_OK(t, app_find_drafter_in((dd_view_string){&models, 1}, test_s("gemma-4-E2B-it-Q4_K_M.gguf"),
			                                    &f.arena, &found));
			DD_EXPECT(t, dd_string_eq(found, want));
			DD_EXPECT_OK(t, app_find_drafter_in((dd_view_string){&models, 1}, test_s("Llama-3.2-1B-Instruct-Q6_K.gguf"),
			                                    &f.arena, &found));
			DD_EXPECT_EQ_U64(t, 0, found.len);
			test_app_begin(t, &c, NULL);
			app_find_drafter(&test_app, model, &drafter);
			DD_EXPECT(t, dd_string_eq(app_path_text(&drafter), want));
			test_app_end(t, &c);
		}
	}
	test_folder_end(&f);
}

/* A finished download replaces the file it was staged for in one step, and the stage is gone. */
static void test_models_replace_file(dd_test* t)
{
	test_folder f;
	dd_error error;
	uint8_t storage[64];
	memset(&error, 0, sizeof error);
	if (test_folder_begin(t, &f))
	{
		const dd_string source = test_path(&f, "source");
		const dd_string destination = test_path(&f, "destination");
		if (test_write_text(t, source, "verified replacement") &&
		    test_write_text(t, destination, "old partial download"))
		{
			dd_status st;
			DD_EXPECT_OK(t, app_replace_file(source, destination, &error));
			DD_EXPECT_STR(t, "verified replacement", test_read(destination, dd_slice_u8_make(storage, sizeof storage)));
			DD_EXPECT(t, !app_is_file(source) && app_is_file(destination));
			st = app_replace_file(source, destination, &error);
			DD_EXPECT(t, st != DD_OK && app_error_words(st, &error)[0] != '\0');
		}
	}
	test_folder_end(&f);
}

/* The app maps the files it reads, by UTF-8 paths outside any Windows code page, and the GGUF index reads in place. */
static void test_models_map_utf8_path(dd_test* t)
{
	test_folder f;
	llmcpu_test_gguf b;
	sys_mapping file;
	app_message why;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_gguf_begin(t, &b);
	llmcpu_test_gguf_u32(&b, "general.alignment", 64);
	const dd_view_u8 bytes = llmcpu_test_gguf_bytes(&b);
	if (test_folder_begin(t, &f) && DD_EXPECT(t, bytes.len != 0))
	{
		/* é € 漢 */
		const dd_string path = test_path(&f, "llmcpu-test-\xC3\xA9\xE2\x82\xAC\xE6\xBC\xA2.gguf");
		if (test_write(t, path, bytes))
		{
			DD_EXPECT(t, app_is_file(path) && !app_is_folder(path) && app_is_gguf(path));
			DD_EXPECT_EQ_U64(t, bytes.len, app_file_size(path));
			if (DD_EXPECT_OK(t, app_map_file(path, &file, &why)))
			{
				llmcpu_gguf g;
				dd_arena arena;
				dd_error error;
				size_t index_bytes = 0;
				memset(&g, 0, sizeof g);
				memset(&error, 0, sizeof error);
				llmcpu_test_arena(t, &arena);
				DD_EXPECT(t, file.view.len == bytes.len && memcmp(file.view.p, bytes.p, bytes.len) == 0);
				if (DD_EXPECT_OK(t, llmcpu_gguf_measure(file.view, &index_bytes, &error)) &&
				    DD_EXPECT_OK(t, llmcpu_gguf_parse(file.view, &arena, &g, &error)))
				{
					DD_EXPECT(t, g.version == 3 && g.kv.len == 1 && g.alignment == 64 && g.tensors.len == 0);
				}
				dd_arena_free(&arena);
				sys_unmap(&file);
			}
			else
			{
				dd_test_note(t, why.text);
			}
		}
	}
	test_folder_end(&f);
	llmcpu_test_gguf_end(&b);
}

/* What cannot be mapped says why, with the path: a file that is not there, an empty one, a folder. */
static void test_models_map_refusals(dd_test* t)
{
	test_folder f;
	sys_mapping file;
	app_message why;
	char want[600];
	if (test_folder_begin(t, &f))
	{
		const dd_string missing = test_path(&f, "missing.gguf");
		const dd_string empty = test_path(&f, "empty.gguf");
		memset(&file, 0, sizeof file);
		DD_EXPECT(t, app_map_file(missing, &file, &why) != DD_OK && file.view.p == NULL);
		(void)snprintf(want, sizeof want, "cannot open '%.*s': ", app_len(missing), app_ptr(missing));
		DD_EXPECT(t, strncmp(why.text, want, strlen(want)) == 0 && strlen(why.text) > strlen(want));
		if (test_write(t, empty, dd_view_u8_make(NULL, 0)))
		{
			DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, app_map_file(empty, &file, &why));
			(void)snprintf(want, sizeof want, "'%.*s' is empty", app_len(empty), app_ptr(empty));
			DD_EXPECT_STR(t, want, test_s(why.text));
			DD_EXPECT(t, app_is_file(empty) && !app_is_gguf(empty) && app_file_size(empty) == 0);
		}
		DD_EXPECT(t, app_map_file(f.path, &file, &why) != DD_OK && file.view.p == NULL);
		DD_EXPECT(t,
		          app_is_folder(f.path) && !app_is_file(f.path) && !app_is_gguf(f.path) && app_file_size(f.path) == 0);
		DD_EXPECT(t, !app_is_file(missing) && !app_is_folder(missing) && !app_is_gguf(missing) &&
		                 app_file_size(missing) == 0);
		DD_EXPECT(t, !app_is_file(test_s("")) && !app_is_folder(test_s("")));
	}
	test_folder_end(&f);
}

/* Paths: joined with the system's separator, the home folder shown as "~", made absolute from the current folder. */
static void test_models_paths(dd_test* t)
{
	dd_arena arena;
	dd_string out = dd_string_make(NULL, 0);
	app_path kept;
	const uint8_t separator = app_native_separator();
	llmcpu_test_arena(t, &arena);
	DD_EXPECT(t, separator == '/' || separator == '\\');
	DD_EXPECT(t, app_native_is_separator('/') && app_native_is_separator(separator) && !app_native_is_separator('a'));
	DD_EXPECT_OK(t, app_path_join(test_s(""), test_s("a.gguf"), &arena, &out));
	DD_EXPECT_STR(t, "a.gguf", out);
	DD_EXPECT_OK(t, app_path_join(test_s("dir/"), test_s("a.gguf"), &arena, &out));
	DD_EXPECT_STR(t, "dir/a.gguf", out);
	DD_EXPECT_OK(t, app_path_join(test_s("dir"), test_s("a.gguf"), &arena, &out));
	DD_EXPECT(t, out.len == 10 && memcmp(out.p, "dir", 3) == 0 && out.p[3] == separator &&
	                 memcmp(out.p + 4, "a.gguf", 6) == 0 && out.p[10] == '\0');

	DD_EXPECT_STR(t, "~/models/x.gguf", app_path_tidy(test_s("/home/u"), test_s("/home/u/models/x.gguf"), &arena));
	DD_EXPECT_STR(t, "~\\models", app_path_tidy(test_s("C:\\Users\\u"), test_s("C:\\Users\\u\\models"), &arena));
	DD_EXPECT_STR(t, "/home/user2/x", app_path_tidy(test_s("/home/u"), test_s("/home/user2/x"), &arena));
	DD_EXPECT_STR(t, "/home/u", app_path_tidy(test_s("/home/u"), test_s("/home/u"), &arena));
	DD_EXPECT_STR(t, "/x", app_path_tidy(test_s(""), test_s("/x"), &arena));

	DD_EXPECT(t, app_native_is_absolute(test_s("/abs/x")) && !app_native_is_absolute(test_s("rel/x")) &&
	                 !app_native_is_absolute(test_s("")));
	DD_EXPECT_OK(t, app_path_absolute(test_s("/abs/x"), &arena, &out));
	DD_EXPECT_STR(t, "/abs/x", out);
	if (DD_EXPECT_OK(t, app_path_absolute(test_s("rel.gguf"), &arena, &out)))
	{
		DD_EXPECT(t, out.len > 9 && app_native_is_absolute(out) && app_native_is_separator(out.p[out.len - 9]) &&
		                 memcmp(out.p + out.len - 8, "rel.gguf", 8) == 0);
	}

	DD_EXPECT(t, app_path_set(&kept, test_s("models")) && kept.len == 6 && kept.text[6] == '\0');
	DD_EXPECT(t, app_path_set(&kept, dd_string_make(kept.text + 1, 3)));
	DD_EXPECT_STR(t, "ode", app_path_text(&kept));
	{
		uint8_t* long_path = (uint8_t*)dd_arena_alloc(&arena, APP_PATH_BYTES, 1);
		if (DD_EXPECT(t, long_path != NULL))
		{
			memset(long_path, 'p', APP_PATH_BYTES);
			DD_EXPECT(t, !app_path_set(&kept, dd_string_make(long_path, APP_PATH_BYTES)) && kept.len == 0);
		}
	}
	dd_arena_free(&arena);
}

/* Whether the current folder has a models folder of its own, which the app reads beside the home folder's. */
static bool test_skip_beside_models(dd_test* t)
{
	if (app_is_folder(test_s("models")))
	{
		dd_test_skip(t, "the current folder has a models folder, which the app would read");
		return true;
	}
	return false;
}

static void test_catalog_download_verification(dd_test* t)
{
	test_folder f;
	test_console c;
	if (test_skip_beside_models(t))
	{
		return;
	}
	if (test_folder_begin(t, &f))
	{
		const dd_string models = test_path(&f, "models");
		const dd_string file = test_join(&f, models, "fixture.gguf");
		const dd_string part = test_join(&f, models, "fixture.gguf.part");
		uint8_t bytes[16];
		const dd_slice_u8 buffer = dd_slice_u8_make(bytes, sizeof bytes);
		app_path chosen;
		app_catalog_entry e = {DD_STR("fixture"),
		                       DD_STR("fixture.gguf"),
		                       DD_STR("data:application/octet-stream,GGUFbad!"),
		                       8,
		                       DD_STR("b597aca57f34c448fa699e47958e91793b189927bea0f0aa7f42d0a929adbacc"),
		                       DD_STR("test model")};
		test_app_begin(t, &c, NULL);
		DD_EXPECT(t, app_path_set(&test_app.home, f.path));
		if (DD_EXPECT_OK(t, sys_dir_create_chain(models, NULL)) && test_write_text(t, file, "GGUFold!") &&
		    test_write_text(t, part, "junk"))
		{
			DD_EXPECT(t, !app_download_model(&test_app, &e, true, &chosen));
			DD_EXPECT(t, !app_is_file(file) && !app_is_file(part)); /* bytes that fail the check are not kept */
			e.url = test_s("data:application/octet-stream,GGUFgood");
			DD_EXPECT(t, app_download_model(&test_app, &e, true, &chosen));
			DD_EXPECT(t, dd_string_eq(app_path_text(&chosen), file));
			DD_EXPECT_STR(t, "GGUFgood", test_read(file, buffer));
			DD_EXPECT(t, !app_is_file(part));
			e.url = test_s("data:application/octet-stream,GGUFbad!");
			DD_EXPECT(t, app_download_model(&test_app, &e, false, &chosen));
			if (test_write_text(t, file, "GGUFbad!") && test_write_text(t, part, "GGUFgood"))
			{
				DD_EXPECT(t, !app_download_model(&test_app, &e, false, &chosen));
				DD_EXPECT(t, app_download_model(&test_app, &e, true, &chosen));
				DD_EXPECT_STR(t, "GGUFgood", test_read(file, buffer));
				DD_EXPECT(t, !app_is_file(part));
			}
			/* A whole staged file that fails the check, once published, is deleted and downloaded again. */
			e.url = test_s("data:application/octet-stream,GGUFgood");
			if (test_write_text(t, file, "GGUFbad!") && test_write_text(t, part, "GGUFbad!"))
			{
				DD_EXPECT(t, app_download_model(&test_app, &e, true, &chosen));
				DD_EXPECT_STR(t, "GGUFgood", test_read(file, buffer));
				DD_EXPECT(t, !app_is_file(part));
			}
		}
		test_app_end(t, &c);
	}
	test_folder_end(&f);
}

/* The model a chat runs: a path as given, a catalogue name that is not downloaded refused where no one can answer,
 * the one model found, and a choice that no one is there to make refused. */
static void test_models_resolve(dd_test* t)
{
	test_folder f;
	test_console c;
	app_path chosen;
	if (test_skip_beside_models(t))
	{
		return;
	}
	if (test_folder_begin(t, &f))
	{
		static const char no_file[] = "llmcpu: error: there is no model file 'no-such-model.gguf'. Run llmcpu "
									  "--download to see the models llmcpu can fetch.\n";
		static const char not_downloaded[] = "llmcpu: error: gemma-3-1b-q6k is not downloaded; run llmcpu --download "
											 "gemma-3-1b-q6k, or add --yes\n";
		static const char no_models[] = "llmcpu: error: pass -m FILE, or run llmcpu --download to fetch a model\n";
		static const char two_models[] = "llmcpu: error: 2 models found; choose one with -m FILE (llmcpu "
										 "--list-models shows them)\n";
		const dd_string models = test_path(&f, "models");
		const dd_string lmstudio = test_join(&f, test_path(&f, ".lmstudio"), "models");
		const dd_string only = test_join(&f, models, "only.gguf");
		const dd_string none = dd_string_make(NULL, 0);
		test_app_begin(t, &c, NULL);
		(void)app_path_set(&test_app.home, f.path);
		DD_EXPECT(t, !app_resolve_model(&test_app, test_s("no-such-model.gguf"), false, &chosen));
		(void)test_expect_has(t, test_err(&c), no_file, __LINE__);
		DD_EXPECT(t, !app_resolve_model(&test_app, test_s("gemma-3-1b-q6k"), false, &chosen));
		(void)test_expect_has(t, test_err(&c), not_downloaded, __LINE__);
		DD_EXPECT(t, !app_resolve_model(&test_app, none, false, &chosen));
		(void)test_expect_has(t, test_err(&c), "No models found in ./models, ~/.lmstudio/models or ~/models.\n",
		                      __LINE__);
		(void)test_expect_has(t, test_err(&c), no_models, __LINE__);
		if (DD_EXPECT_OK(t, sys_dir_create_chain(models, NULL)) &&
		    DD_EXPECT_OK(t, sys_dir_create_chain(lmstudio, NULL)) && test_touch(t, only))
		{
			DD_EXPECT(t,
			          app_resolve_model(&test_app, none, false, &chosen) && dd_string_eq(app_path_text(&chosen), only));
			DD_EXPECT(t,
			          app_resolve_model(&test_app, only, false, &chosen) && dd_string_eq(app_path_text(&chosen), only));
			if (test_touch(t, test_join(&f, lmstudio, "second.gguf")))
			{
				DD_EXPECT(t, !app_resolve_model(&test_app, none, false, &chosen));
				(void)test_expect_has(t, test_err(&c), two_models, __LINE__);
			}
		}
		DD_EXPECT_EQ_U64(t, 0, test_out(&c).len);
		test_app_end(t, &c);
	}
	test_folder_end(&f);
}

/* --list-models: each model's size and path on standard output, or why there are none. */
static void test_models_list(dd_test* t)
{
	test_folder f;
	test_console c;
	uint8_t bytes[2048];
	char want[600];
	if (test_skip_beside_models(t))
	{
		return;
	}
	memset(bytes, 0x47, sizeof bytes);
	if (test_folder_begin(t, &f))
	{
		const dd_string models = test_path(&f, "models");
		const dd_string small = test_join(&f, models, "a.gguf");
		const dd_string large = test_join(&f, models, "b.gguf");
		test_app_begin(t, &c, NULL);
		(void)app_path_set(&test_app.home, f.path);
		DD_EXPECT_EQ_I64(t, 1, app_run_list_models(&test_app));
		DD_EXPECT_STR(t,
		              "No models found in ./models, ~/.lmstudio/models or ~/models. Run llmcpu --download to fetch "
		              "one.\n",
		              test_text(test_err(&c)));
		test_app_end(t, &c);
		if (DD_EXPECT_OK(t, sys_dir_create_chain(models, NULL)) && test_write(t, small, dd_view_u8_make(bytes, 100)) &&
		    test_write(t, large, dd_view_u8_make(bytes, 2048)))
		{
			test_app_begin(t, &c, NULL);
			(void)app_path_set(&test_app.home, f.path);
			DD_EXPECT_EQ_I64(t, 0, app_run_list_models(&test_app));
			(void)snprintf(want, sizeof want, "   100 B  %.*s\n    2 KB  %.*s\n", app_len(small), app_ptr(small),
			               app_len(large), app_ptr(large));
			DD_EXPECT_STR(t, want, test_text(test_out(&c)));
			test_app_end(t, &c);
		}
	}
	test_folder_end(&f);
}

/* --download of a name the catalogue does not hold lists what it does, without reaching the network. */
static void test_models_download_unknown(dd_test* t)
{
	test_console c;
	char line[400];
	const app_catalog all = app_model_catalog();
	test_app_begin(t, &c, NULL);
	DD_EXPECT_EQ_I64(t, 1, app_run_download(&test_app, test_s("no-such-model"), true));
	const dd_view_u8 err = test_err(&c);
	DD_EXPECT(t, test_starts(err, "llmcpu: error: llmcpu does not know a model called 'no-such-model'. These are the "
	                              "ones it can download:\n"));
	for (size_t i = 0; i < all.len; ++i)
	{
		(void)snprintf(line, sizeof line, "  %-18.*s %.*s\n", app_len(all.p[i].name), app_ptr(all.p[i].name),
		               app_len(all.p[i].description), app_ptr(all.p[i].description));
		(void)test_expect_has(t, err, line, __LINE__);
	}
	DD_EXPECT_EQ_U64(t, 0, test_out(&c).len);
	test_app_end(t, &c);
}

static const dd_test_case llmcpu_app_models_cases[] = {
	{"file_names", test_models_file_names},
	{"drafter_fits", test_models_drafter_fits},
	{"catalogue", test_models_catalogue},
	{"catalog_download_verification", test_catalog_download_verification},
	{"find", test_models_find},
#if !defined(_WIN32)
	{"find_links", test_models_find_links},
#endif
	{"find_drafter", test_models_find_drafter},
	{"replace_file", test_models_replace_file},
	{"map_utf8_path", test_models_map_utf8_path},
	{"map_refusals", test_models_map_refusals},
	{"paths", test_models_paths},
	{"resolve", test_models_resolve},
	{"list", test_models_list},
	{"download_unknown", test_models_download_unknown},
};

const dd_test_suite llmcpu_app_models_suite = {"llmcpu_app_models", llmcpu_app_models_cases,
                                               sizeof llmcpu_app_models_cases / sizeof llmcpu_app_models_cases[0]};

/* ---- llmcpu_app_chat: the chat's lines, the console, Ctrl-C, the threads, and chats with a tiny model ---------- */

/* Checks what line asks for, with its text and argument; at is the caller's line. */
static void test_command(dd_test* t, int at, const char* line, app_chat_command want, const char* text,
                         const char* argument)
{
	dd_string got_text = dd_string_make(NULL, 0);
	dd_string got_argument = dd_string_make(NULL, 0);
	char what[300];
	const app_chat_command got = app_chat_command_of(test_s(line), &got_text, &got_argument);
	(void)snprintf(what, sizeof what, "\"%s\" is command %d with \"%s\" and \"%s\"", line, (int)want, text, argument);
	(void)dd_test_expect(t,
	                     got == want && dd_string_eq(got_text, test_s(text)) &&
	                         dd_string_eq(got_argument, test_s(argument)),
	                     what, __FILE__, at);
}

/* A typed line, trimmed of blanks: a message, or a command - a slash, a word, and no space unless it is /translate's
 * argument. */
static void test_chat_commands(dd_test* t)
{
	test_command(t, __LINE__, "", APP_CHAT_EMPTY, "", "");
	test_command(t, __LINE__, " \t ", APP_CHAT_EMPTY, "", "");
	test_command(t, __LINE__, "hello there", APP_CHAT_MESSAGE, "hello there", "");
	test_command(t, __LINE__, "  hello  ", APP_CHAT_MESSAGE, "hello", "");
	test_command(t, __LINE__, "a/b", APP_CHAT_MESSAGE, "a/b", "");
	test_command(t, __LINE__, "/nope please", APP_CHAT_MESSAGE, "/nope please", "");
	test_command(t, __LINE__, "/exit", APP_CHAT_EXIT, "/exit", "");
	test_command(t, __LINE__, "  /quit\t", APP_CHAT_EXIT, "/quit", "");
	test_command(t, __LINE__, "/bye", APP_CHAT_EXIT, "/bye", "");
	test_command(t, __LINE__, "/help", APP_CHAT_HELP, "/help", "");
	test_command(t, __LINE__, "/?", APP_CHAT_HELP, "/?", "");
	test_command(t, __LINE__, "/reset", APP_CHAT_RESET, "/reset", "");
	test_command(t, __LINE__, "/clear", APP_CHAT_RESET, "/clear", "");
	test_command(t, __LINE__, "/translate", APP_CHAT_TRANSLATE, "/translate", "");
	test_command(t, __LINE__, "/translate en:de", APP_CHAT_TRANSLATE, "/translate en:de", "en:de");
	test_command(t, __LINE__, " /translate   off  ", APP_CHAT_TRANSLATE, "/translate   off", "off");
	test_command(t, __LINE__, "/translatex", APP_CHAT_UNKNOWN, "/translatex", "");
	test_command(t, __LINE__, "/translate\tx", APP_CHAT_UNKNOWN, "/translate\tx", "");
	test_command(t, __LINE__, "/nope", APP_CHAT_UNKNOWN, "/nope", "");
	test_command(t, __LINE__, "/Exit", APP_CHAT_UNKNOWN, "/Exit", "");
	DD_EXPECT_STR(t, "a b", app_trim(test_s(" \t a b \t")));
	DD_EXPECT_STR(t, "", app_trim(test_s("   ")));
	DD_EXPECT_STR(t, "x", app_trim(test_s("x")));
	DD_EXPECT_STR(t, "", app_trim(dd_string_make(NULL, 0)));
}

/* The line after a reply: tokens and speed when they are asked for, more under -v, and why it stopped when the model
 * did not end it itself. */
static void test_chat_turn_summary(dd_test* t)
{
	uint8_t storage[256];
	uint8_t small[8];
	dd_string text = dd_string_make(NULL, 0);
	llmcpu_generate_result r;
	const dd_slice_u8 out = dd_slice_u8_make(storage, sizeof storage);
	memset(&r, 0, sizeof r);
	r.n_generated = 12;
	r.decode_ms = 1000.0;
	r.stop = LLMCPU_STOP_END_OF_TURN;
	r.n_prompt = 7;
	r.prefill_ms = 250.0;
	DD_EXPECT(t, !app_turn_summary(&r, 0, false, false, out, &text));
	DD_EXPECT(t, app_turn_summary(&r, 0, false, true, out, &text));
	DD_EXPECT_STR(t, "[12 tokens, 12.0 tok/s]", text);
	DD_EXPECT(t, app_turn_summary(&r, 0, true, true, out, &text));
	DD_EXPECT_STR(t, "[12 tokens, 12.0 tok/s; prompt 7 tokens in 0.25 s]", text);
	r.n_drafted = 8;
	r.n_draft_accepted = 6;
	DD_EXPECT(t, app_turn_summary(&r, 0, true, true, out, &text));
	DD_EXPECT_STR(t, "[12 tokens, 12.0 tok/s; prompt 7 tokens in 0.25 s; 6 of 8 drafted tokens kept]", text);
	DD_EXPECT(t, app_turn_summary(&r, 0, false, true, out, &text));
	DD_EXPECT_STR(t, "[12 tokens, 12.0 tok/s]", text);
	r.n_thinking = 5;
	DD_EXPECT(t, app_turn_summary(&r, 0, false, true, out, &text));
	DD_EXPECT_STR(t, "[12 tokens (5 of them thinking), 12.0 tok/s]", text);
	r.n_thinking = 0;
	r.stop = LLMCPU_STOP_MAX_TOKENS;
	DD_EXPECT(t, app_turn_summary(&r, 12, false, false, out, &text));
	DD_EXPECT_STR(t, "[12 tokens, 12.0 tok/s, cut at -n 12]", text);
	DD_EXPECT(t, app_turn_summary(&r, 12, true, false, out, &text));
	DD_EXPECT_STR(t, "[12 tokens, 12.0 tok/s; prompt 7 tokens in 0.25 s; 6 of 8 drafted tokens kept, cut at -n 12]",
	              text);
	r.stop = LLMCPU_STOP_CANCELLED;
	DD_EXPECT(t, app_turn_summary(&r, 0, false, false, out, &text));
	DD_EXPECT_STR(t, "[12 tokens, 12.0 tok/s, stopped]", text);
	r.stop = LLMCPU_STOP_CONTEXT_FULL;
	DD_EXPECT(t, app_turn_summary(&r, 0, false, false, out, &text));
	DD_EXPECT_STR(t, "[12 tokens, 12.0 tok/s, context full: the next message starts afresh]", text);
	r.stop = LLMCPU_STOP_CALLBACK;
	DD_EXPECT(t, !app_turn_summary(&r, 0, false, false, out, &text));
	r.decode_ms = 0.0;
	DD_EXPECT(t, app_turn_summary(&r, 0, false, true, out, &text));
	DD_EXPECT_STR(t, "[12 tokens, 0.0 tok/s]", text);
	DD_EXPECT(t, !app_turn_summary(&r, 0, false, true, dd_slice_u8_make(small, sizeof small), &text));
}

static bool test_bytes_read(uint64_t bytes, const char* want)
{
	const app_short_text text = app_format_bytes(bytes);
	return strcmp(text.text, want) == 0;
}

static bool test_duration_reads(double seconds, const char* want)
{
	const app_short_text text = app_format_duration(seconds);
	return strcmp(text.text, want) == 0;
}

/* Sizes in binary units, "GB" above 1024 MB; durations to the nearest second, with hours when there are any. */
static void test_chat_sizes_and_durations(dd_test* t)
{
	DD_EXPECT(t, test_bytes_read(0, "0 B") && test_bytes_read(100, "100 B") && test_bytes_read(1023, "1023 B"));
	DD_EXPECT(t, test_bytes_read(1024, "1 KB") && test_bytes_read(12388, "12 KB") && test_bytes_read(1048576, "1 MB"));
	DD_EXPECT(t, test_bytes_read(536870912, "512 MB") && test_bytes_read(1011738656, "965 MB"));
	DD_EXPECT(t, test_bytes_read(1073741824, "1.0 GB") && test_bytes_read(3106738272, "2.9 GB") &&
	                 test_bytes_read(UINT64_C(16796017248), "15.6 GB"));
	DD_EXPECT(t, test_duration_reads(0.0, "0:00") && test_duration_reads(42.4, "0:42") &&
	                 test_duration_reads(59.6, "1:00"));
	DD_EXPECT(t, test_duration_reads(3599.4, "59:59") && test_duration_reads(3600.0, "1:00:00") &&
	                 test_duration_reads(3909.0, "1:05:09") && test_duration_reads(86399.0, "23:59:59"));
}

/* EmbeddingGemma's task prefixes, the names a message lists, lines clipped between characters, and the bars of the
 * similarities shown. */
static void test_chat_embed_text(dd_test* t)
{
	static const uint8_t block[3] = {0xE2, 0x96, 0x88};
	uint8_t storage[80];
	uint8_t cells[60];
	dd_string prefix = dd_string_make(NULL, 0);
	const dd_slice_u8 clip = dd_slice_u8_make(storage, sizeof storage);
	const dd_slice_u8 bar = dd_slice_u8_make(cells, sizeof cells);
	DD_EXPECT(t, app_embed_task_prefix(test_s("query"), &prefix));
	DD_EXPECT_STR(t, "task: search result | query: ", prefix);
	DD_EXPECT(t, app_embed_task_prefix(test_s("document"), &prefix));
	DD_EXPECT_STR(t, "title: none | text: ", prefix);
	DD_EXPECT(t, app_embed_task_prefix(test_s("none"), &prefix) && prefix.len == 0);
	DD_EXPECT(t, !app_embed_task_prefix(test_s("Query"), &prefix) && !app_embed_task_prefix(test_s(""), &prefix));
	const dd_string names = app_embed_task_names();
	DD_EXPECT_STR(t, "none, query, document, similarity, classification, clustering, qa, fact, code", names);
	for (size_t at = 0; at < names.len;)
	{
		size_t end = at;
		while (end < names.len && names.p[end] != ',')
		{
			++end;
		}
		DD_EXPECT(t, app_embed_task_prefix(dd_string_make(names.p + at, end - at), &prefix));
		at = end + 2;
	}

	DD_EXPECT_STR(t, "hello", app_clip(test_s("hello"), 70, clip));
	DD_EXPECT_STR(t, "abc...", app_clip(test_s("abc\xC3\xA9xyz"), 4, clip));
	DD_EXPECT_STR(t, "abc\xC3\xA9...", app_clip(test_s("abc\xC3\xA9xyz"), 5, clip));
	DD_EXPECT_STR(t, "...", app_clip(test_s("\xC3\xA9"), 1, clip));

	dd_string cells_text = app_similarity_bar(0.5f, bar);
	DD_EXPECT(t, cells_text.len == 40 && memcmp(cells_text.p, block, 3) == 0 &&
	                 memcmp(cells_text.p + 27, block, 3) == 0 && cells_text.p[30] == ' ' && cells_text.p[39] == ' ');
	cells_text = app_similarity_bar(1.5f, bar);
	DD_EXPECT(t, cells_text.len == 60 && memcmp(cells_text.p + 57, block, 3) == 0);
	cells_text = app_similarity_bar(-0.25f, bar);
	DD_EXPECT(t, cells_text.len == 20 && cells_text.p[0] == ' ' && cells_text.p[19] == ' ');
	DD_EXPECT_EQ_U64(t, 20, app_similarity_bar(NAN, bar).len);
	DD_EXPECT_EQ_U64(t, 40, app_similarity_bar(0.524f, bar).len);
	DD_EXPECT_EQ_U64(t, 60, app_similarity_bar(0.98f, bar).len);
}

/* Standard output is held until standard error is written or it is flushed; a message takes its prefix and newline,
 * starts below a half-drawn bar, and is coloured only where both streams are terminals that show colour. */
static void test_chat_console(dd_test* t)
{
	test_console c;
	char want[300];
	dd_error error;
	const dd_string not_found = dd_status_name(DD_NOT_FOUND);
	test_app_begin(t, &c, NULL);
	app_ui* ui = &test_app.ui;
	app_out_cstr(ui, "reply");
	DD_EXPECT_EQ_U64(t, 0, c.out.len);
	app_err_cstr(ui, "note\n");
	DD_EXPECT_STR(t, "reply", test_text(dd_memory_file_bytes(&c.out)));
	app_info(ui, "hello");
	app_error(ui, "bad");
	ui->bar_open = true;
	app_info(ui, "below the bar");
	DD_EXPECT(t, !ui->bar_open);
	app_error_status(ui, DD_NOT_FOUND, NULL);
	(void)snprintf(want, sizeof want, "note\nhello\nllmcpu: error: bad\n\nbelow the bar\nllmcpu: error: %.*s\n",
	               (int)not_found.len, (const char*)not_found.p);
	DD_EXPECT_STR(t, want, test_text(test_err(&c)));

	memset(&error, 0, sizeof error);
	DD_EXPECT(t, strcmp(app_error_words(DD_NOT_FOUND, &error), (const char*)not_found.p) == 0);
	DD_EXPECT(t, strcmp(app_error_words(DD_NOT_FOUND, NULL), (const char*)not_found.p) == 0);
	(void)dd_fail(&error, DD_IO, test_s("the disk is full"));
	DD_EXPECT(t, strcmp(app_error_words(DD_IO, &error), "the disk is full") == 0);

	/* Text longer than the buffer is written at once, after what was held. */
	{
		const size_t big = (size_t)APP_OUT_BYTES + 100;
		uint8_t* bytes = (uint8_t*)dd_arena_alloc(&c.arena, big, 1);
		if (DD_EXPECT(t, bytes != NULL))
		{
			memset(bytes, 'x', big);
			app_out_cstr(ui, "a");
			app_out(ui, dd_string_make(bytes, big));
			app_out_cstr(ui, "b");
			const dd_view_u8 out = test_out(&c);
			DD_EXPECT(t, out.len == big + 7 && memcmp(out.p, "replya", 6) == 0 && out.p[6] == 'x' &&
			                 out.p[out.len - 2] == 'x' && out.p[out.len - 1] == 'b');
		}
	}

	ui->color = true;
	DD_EXPECT(t, app_dim(ui)[0] == '\0' && app_red(ui)[0] == '\0' && app_reset(ui)[0] == '\0');
	ui->err_tty = true;
	DD_EXPECT(t, strcmp(app_dim(ui), "\x1b[2m") == 0 && strcmp(app_bold(ui), "\x1b[1m") == 0 &&
	                 strcmp(app_red(ui), "\x1b[31m") == 0 && strcmp(app_reset(ui), "\x1b[0m") == 0);
	{
		const size_t before = c.err.len;
		app_error(ui, "red");
		DD_EXPECT_STR(t, "\x1b[31mllmcpu: error: red\x1b[0m\n", dd_string_make(c.err.p + before, c.err.len - before));
	}
	test_app_end(t, &c);
}

/* Lines come from the console's source, one too long dropped with a note; a yes/no question takes the first letter
 * that is not a blank, and the fallback for anything else and at the end of input. */
static void test_chat_reads(dd_test* t)
{
	static const char* const script[] = {"first", test_too_long, "after", "y", "N", "", "  yes", "maybe", NULL};
	test_console c;
	dd_string line = dd_string_make(NULL, 0);
	test_app_begin(t, &c, script);
	app_ui* ui = &test_app.ui;
	DD_EXPECT(t, app_read_line(ui, &line));
	DD_EXPECT_STR(t, "first", line);
	DD_EXPECT(t, app_read_line(ui, &line));
	DD_EXPECT_STR(t, "after", line);
	DD_EXPECT_STR(t, "llmcpu: a line longer than 1 MiB was dropped\n", test_text(test_err(&c)));
	DD_EXPECT(t, app_confirm(ui, "Go?", false));
	DD_EXPECT(t, !app_confirm(ui, "Go?", true));
	DD_EXPECT(t, app_confirm(ui, "Go?", true));
	DD_EXPECT(t, app_confirm(ui, "Go?", false));
	DD_EXPECT(t, !app_confirm(ui, "Go?", false));
	DD_EXPECT(t, app_confirm(ui, "Go?", true) && !app_confirm(ui, "Go?", false));
	DD_EXPECT(t, !app_read_line(ui, &line) && line.len == 0);
	(void)test_expect_has(t, test_err(&c), "Go? [y/N] Go? [Y/n] Go? [Y/n] Go? [y/N] Go? [y/N] Go? [Y/n] Go? [y/N] ",
	                      __LINE__);
	test_app_end(t, &c);
}

/* Ctrl-C ends the process unless a scope is open; in one, the first press is taken and requests its cancel, and a
 * second ends the process. A new scope starts clean. */
static void test_chat_interrupt(dd_test* t)
{
	app_interrupt in;
	memset(&in, 0, sizeof in);
	DD_EXPECT(t, !app_interrupt_raise(&in) && !app_interrupted(&in));
	app_interrupt_begin(&in, NULL);
	DD_EXPECT(t, !app_interrupted(&in) && !sys_cancel_requested(&in.cancel));
	DD_EXPECT(t, app_interrupt_raise(&in));
	DD_EXPECT(t, app_interrupted(&in) && sys_cancel_requested(&in.cancel));
	DD_EXPECT(t, !app_interrupt_raise(&in));
	app_interrupt_end(&in);
	DD_EXPECT(t, app_interrupted(&in) && !app_interrupt_raise(&in));
	app_interrupt_begin(&in, NULL);
	DD_EXPECT(t, !app_interrupted(&in) && !sys_cancel_requested(&in.cancel));
	app_interrupt_end(&in);
}

/* Which participant ran each of a dispatch's tasks, plus one. */
typedef struct test_marks
{
	uint32_t by[100];
} test_marks;

static void test_mark(void* ctx, size_t task, uint32_t worker)
{
	test_marks* marks = (test_marks*)ctx;
	marks->by[task] = worker + 1;
}

/* The threads - a pool of -t participants, or the default, as the model's dispatch - and the host table's executable
 * memory, written, sealed and given back, and its clock. */
static void test_chat_host(dd_test* t)
{
	test_console c;
	test_marks marks;
	bool all = true;
	test_app_begin(t, &c, NULL);
	app_host* host = &test_app.host;
	const uint32_t threads = app_host_default_threads();
	DD_EXPECT_EQ_U64(t, 1, app_host_threads(host));
	DD_EXPECT(t, threads >= 1 && threads <= APP_MAX_THREADS);
	app_host_start(host, 3);
	DD_EXPECT_EQ_U64(t, 3, app_host_threads(host));
	const dd_dispatch dispatch = app_host_dispatch(host);
	DD_EXPECT(t, dispatch.run != NULL && dispatch.width == 3);
	memset(&marks, 0, sizeof marks);
	dd_dispatch_run(&dispatch, 100, test_mark, &marks);
	for (size_t i = 0; i < 100; ++i)
	{
		all = all && marks.by[i] >= 1 && marks.by[i] <= 3;
	}
	DD_EXPECT(t, all);
	app_host_stop(host);
	DD_EXPECT_EQ_U64(t, 1, app_host_threads(host));
	app_host_start(host, 0);
	DD_EXPECT_EQ_U64(t, threads, app_host_threads(host));
	app_host_stop(host);

	const dd_slice_u8 code = app_exec_alloc(NULL, 100);
	if (DD_EXPECT(t, code.p != NULL && code.len == 100))
	{
		memset(code.p, 0xC3, code.len);
		DD_EXPECT(t, app_exec_seal(NULL, code));
		app_exec_flush(NULL, dd_view_u8_make(code.p, code.len));
		DD_EXPECT(t, code.p[0] == 0xC3 && code.p[99] == 0xC3);
		app_exec_free(NULL, code);
	}
	DD_EXPECT(t, app_exec_alloc(NULL, 0).p == NULL && !app_exec_seal(NULL, dd_slice_u8_make(NULL, 0)));
	const uint64_t before = app_monotonic_ns(NULL);
	DD_EXPECT(t, app_monotonic_ns(NULL) >= before);
	const llmcpu_host table = app_host_table(NULL, &test_app);
	DD_EXPECT(t, table.exec_alloc == app_exec_alloc && table.exec_seal == app_exec_seal &&
	                 table.exec_free == app_exec_free && table.exec_flush == app_exec_flush);
	DD_EXPECT(t, table.monotonic_ns == app_monotonic_ns && table.log == NULL && table.ctx == (void*)&test_app);
	test_app_end(t, &c);
}

/* -p: the tiny model loaded with its line, one answer, and under -v the library's notes and the turn's numbers. The
 * reply ends its line. */
static void test_chat_one_answer(dd_test* t)
{
	test_folder f;
	test_console c;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	if (test_folder_begin(t, &f))
	{
		const dd_string model = test_tiny_model(&f, "tiny-qwen3.gguf");
		if (model.len != 0)
		{
			test_app_begin(t, &c, NULL);
			test_tiny_chat(model);
			test_app.options.prompt = test_s("ab");
			test_app.options.verbose = true;
			const int rc = app_run_chat(&test_app);
			const dd_view_u8 out = test_out(&c);
			const dd_view_u8 err = test_err(&c);
			if (!DD_EXPECT_EQ_I64(t, 0, rc))
			{
				test_show(t, "stderr", err);
			}
			(void)test_expect_has(t, err, "Loading tiny-qwen3.gguf done in ", __LINE__);
			(void)test_expect_has(t, err, "context: 64 tokens, ", __LINE__);
			(void)test_expect_has(t, err, " tok/s; prompt ", __LINE__);
			DD_EXPECT(t, out.len == 0 || out.p[out.len - 1] == '\n');
			DD_EXPECT(t, test_app.session == NULL && test_app.model.model != NULL);
			test_app_end(t, &c);
		}
	}
	test_folder_end(&f);
}

/* The REPL on a script: the banner, each command's answer, a message's reply and its numbers, and /exit, after which
 * nothing more is read. */
static void test_chat_repl(dd_test* t)
{
	static const char* const script[] = {"/help",
	                                     "/translate en:de",
	                                     "/translate off",
	                                     "/translate nonsense",
	                                     "/nope",
	                                     "/reset",
	                                     "ab",
	                                     "/exit",
	                                     "never read",
	                                     NULL};
	test_folder f;
	test_console c;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	if (test_folder_begin(t, &f))
	{
		const dd_string model = test_tiny_model(&f, "tiny-qwen3.gguf");
		if (model.len != 0)
		{
			test_app_begin(t, &c, script);
			test_tiny_chat(model);
			DD_EXPECT_EQ_I64(t, 0, app_run_chat(&test_app));
			const dd_view_u8 err = test_err(&c);
			(void)test_expect_has(t, err, " (qwen3, 2 layers, Q8_0 weights) - 2 threads, 64-token context\n", __LINE__);
			(void)test_expect_has(t, err,
			                      "Type a message and press Enter. /help lists commands; Ctrl-C stops a reply.\n",
			                      __LINE__);
			(void)test_expect_has(t, err,
			                      "Commands:\n  /reset            forget the conversation and start a new one\n",
			                      __LINE__);
			(void)test_expect_has(t, err, "Ctrl-C stops a reply that is being written.\n", __LINE__);
			(void)test_expect_has(t, err, "(translating from en to de)\n", __LINE__);
			(void)test_expect_has(t, err, "(chatting)\n", __LINE__);
			(void)test_expect_has(t, err,
			                      "Use /translate FROM:TO with language codes, e.g. /translate en:de, or /translate "
			                      "off.\n",
			                      __LINE__);
			(void)test_expect_has(t, err, "Unknown command /nope; /help lists the commands.\n", __LINE__);
			(void)test_expect_has(t, err, "(new conversation)\n", __LINE__);
			(void)test_expect_has(t, err, " tok/s", __LINE__);
			DD_EXPECT_EQ_U64(t, 8, c.read);
			DD_EXPECT(t, test_app.session == NULL);
			test_app_end(t, &c);
		}
	}
	test_folder_end(&f);
}

/* A model that is neither a file nor a catalogue name, and a file that is no GGUF, each end the chat with why. */
static void test_chat_no_model(dd_test* t)
{
	static const char no_file[] = "llmcpu: error: there is no model file 'no-such-model.gguf'. Run llmcpu --download "
								  "to see the models llmcpu can fetch.\n";
	test_folder f;
	test_console c;
	if (test_folder_begin(t, &f))
	{
		const dd_string not_gguf = test_path(&f, "not-a-model.gguf");
		test_app_begin(t, &c, NULL);
		test_app.options.model = test_s("no-such-model.gguf");
		DD_EXPECT_EQ_I64(t, 1, app_run_chat(&test_app));
		(void)test_expect_has(t, test_err(&c), no_file, __LINE__);
		test_app_end(t, &c);
		if (test_write_text(t, not_gguf, "plain text, not a GGUF file"))
		{
			test_app_begin(t, &c, NULL);
			test_app.options.model = not_gguf;
			DD_EXPECT_EQ_I64(t, 1, app_run_chat(&test_app));
			(void)test_expect_has(t, test_err(&c), "Loading not-a-model.gguf failed\n", __LINE__);
			(void)test_expect_has(t, test_err(&c), "llmcpu: error: ", __LINE__);
			DD_EXPECT(t, test_app.model.model == NULL && test_app.session == NULL);
			test_app_end(t, &c);
		}
	}
	test_folder_end(&f);
}

static const dd_test_case llmcpu_app_chat_cases[] = {
	{"commands", test_chat_commands},
	{"turn_summary", test_chat_turn_summary},
	{"sizes_and_durations", test_chat_sizes_and_durations},
	{"embed_text", test_chat_embed_text},
	{"console", test_chat_console},
	{"reads", test_chat_reads},
	{"interrupt", test_chat_interrupt},
	{"host", test_chat_host},
	{"one_answer", test_chat_one_answer},
	{"repl", test_chat_repl},
	{"no_model", test_chat_no_model},
};

const dd_test_suite llmcpu_app_chat_suite = {"llmcpu_app_chat", llmcpu_app_chat_cases,
                                             sizeof llmcpu_app_chat_cases / sizeof llmcpu_app_chat_cases[0]};

/* ---- llmcpu_app_devtools: the diagnostic modes ---------------------------------------------------------------- */

/* Each run of digits in a tensor's name becomes one "*", so the layers of a model share their names' patterns. */
static void test_devtools_name_patterns(dd_test* t)
{
	uint8_t storage[64];
	const dd_slice_u8 out = dd_slice_u8_make(storage, sizeof storage);
	DD_EXPECT_STR(t, "blk.*.attn_q.weight", app_tensor_name_pattern(test_s("blk.0.attn_q.weight"), out));
	DD_EXPECT_STR(t, "blk.*.ffn_down.weight", app_tensor_name_pattern(test_s("blk.31.ffn_down.weight"), out));
	DD_EXPECT_STR(t, "token_embd.weight", app_tensor_name_pattern(test_s("token_embd.weight"), out));
	DD_EXPECT_STR(t, "a*b*c*", app_tensor_name_pattern(test_s("a1b22c333"), out));
	DD_EXPECT_STR(t, "", app_tensor_name_pattern(dd_string_make(NULL, 0), out));
}

static float test_element(uint32_t type, uint32_t bits)
{
	const uint8_t bytes[4] = {(uint8_t)bits, (uint8_t)(bits >> 8), (uint8_t)(bits >> 16), (uint8_t)(bits >> 24)};
	const size_t width = type == LLMCPU_GGML_F32 ? (size_t)4 : (size_t)2;
	return app_element_to_f32(type, dd_view_u8_make(bytes, width));
}

/* --gguf-stats reads F32, F16 - subnormals and infinities included - and BF16, and nothing else. */
static void test_devtools_element_decode(dd_test* t)
{
	const float one_and_a_half = 1.5f;
	uint32_t bits = 0;
	memcpy(&bits, &one_and_a_half, sizeof bits);
	DD_EXPECT(t, test_element(LLMCPU_GGML_F32, bits) == 1.5f);
	DD_EXPECT(t, test_element(LLMCPU_GGML_F16, 0x3C00) == 1.0f && test_element(LLMCPU_GGML_F16, 0xC000) == -2.0f);
	DD_EXPECT(t, test_element(LLMCPU_GGML_F16, 0x0001) == ldexpf(1.0f, -24));
	DD_EXPECT(t, test_element(LLMCPU_GGML_F16, 0x8001) == -ldexpf(1.0f, -24));
	DD_EXPECT(t, test_element(LLMCPU_GGML_F16, 0x03FF) == ldexpf(1023.0f, -24));
	DD_EXPECT(t, test_element(LLMCPU_GGML_F16, 0x0400) == ldexpf(1.0f, -14));
	DD_EXPECT(t,
	          test_element(LLMCPU_GGML_F16, 0x7C00) == INFINITY && test_element(LLMCPU_GGML_F16, 0xFC00) == -INFINITY);
	DD_EXPECT(t, isnan(test_element(LLMCPU_GGML_F16, 0x7E00)));
	DD_EXPECT(t, test_element(LLMCPU_GGML_BF16, 0x3F80) == 1.0f && test_element(LLMCPU_GGML_BF16, 0xC0A0) == -5.0f);
	DD_EXPECT(t, isnan(test_element(LLMCPU_GGML_Q8_0, 0x3F80)));
	DD_EXPECT(t, isnan(app_element_to_f32(LLMCPU_GGML_F32, dd_view_u8_make((const uint8_t*)"ab", 2))));
}

/* The architectures llmcpu loads, by their exact names. */
static void test_devtools_architectures(dd_test* t)
{
	DD_EXPECT(t, app_architecture_supported(test_s("gemma3")) && app_architecture_supported(test_s("gemma4")) &&
	                 app_architecture_supported(test_s("llama")) && app_architecture_supported(test_s("qwen2")));
	DD_EXPECT(t, app_architecture_supported(test_s("qwen3")) && app_architecture_supported(test_s("qwen35")) &&
	                 app_architecture_supported(test_s("qwen35moe")) &&
	                 app_architecture_supported(test_s("gemma-embedding")) &&
	                 app_architecture_supported(test_s("gemma-embedding2")) &&
	                 app_architecture_supported(test_s("gemma4-assistant")));
	DD_EXPECT(t, !app_architecture_supported(test_s("mamba")) && !app_architecture_supported(test_s("Llama")) &&
	                 !app_architecture_supported(test_s("")));
}

/* The data offset of the GGUF in bytes, as the parser finds it; 0, with the case failed, when it cannot. */
static uint64_t test_data_offset(dd_test* t, dd_view_u8 bytes)
{
	llmcpu_gguf g;
	dd_arena arena;
	dd_error error;
	size_t index_bytes = 0;
	uint64_t offset = 0;
	memset(&g, 0, sizeof g);
	memset(&error, 0, sizeof error);
	llmcpu_test_arena(t, &arena);
	if (DD_EXPECT_OK(t, llmcpu_gguf_measure(bytes, &index_bytes, &error)) &&
	    DD_EXPECT_OK(t, llmcpu_gguf_parse(bytes, &arena, &g, &error)))
	{
		offset = g.data_offset;
	}
	dd_arena_free(&arena);
	return offset;
}

/* --gguf-info: the header, every metadata value - strings quoted, arrays' first elements - and the tensor table. */
static void test_devtools_gguf_info(dd_test* t)
{
	static const char* const tokens[] = {"a", "b", "c", "d", "e"};
	test_folder f;
	test_console c;
	llmcpu_test_gguf b;
	char want[300];
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_gguf_begin(t, &b);
	llmcpu_test_gguf_str(&b, "general.architecture", "llama");
	llmcpu_test_gguf_u32(&b, "llama.block_count", 2);
	llmcpu_test_gguf_f32(&b, "llama.rope.freq_base", 10000.0f);
	llmcpu_test_gguf_strs(&b, "tokenizer.ggml.tokens", (llmcpu_test_strings){tokens, 5});
	(void)llmcpu_test_gguf_tensor(&b, "token_embd.weight", 4, 5);
	(void)llmcpu_test_gguf_tensor(&b, "output_norm.weight", 4, 0);
	const dd_view_u8 bytes = llmcpu_test_gguf_bytes(&b);
	if (test_folder_begin(t, &f) && DD_EXPECT(t, bytes.len != 0))
	{
		const dd_string path = test_path(&f, "info.gguf");
		const uint64_t data_offset = test_data_offset(t, bytes);
		if (test_write(t, path, bytes))
		{
			test_app_begin(t, &c, NULL);
			test_mode(APP_MODE_GGUF_INFO, path, NULL);
			DD_EXPECT_EQ_I64(t, 0, app_run_devtool(&test_app));
			test_lines lines = test_lines_of(test_out(&c));
			(void)snprintf(want, sizeof want, "gguf: version=3, kv=4, tensors=2, alignment=32, data_offset=0x%" PRIx64,
			               data_offset);
			DD_EXPECT_STR(t, want, test_line(&lines));
			DD_EXPECT_STR(t, "", test_line(&lines));
			DD_EXPECT_STR(t, "--- metadata (4 entries) ---", test_line(&lines));
			DD_EXPECT_STR(t, "  general.architecture = \"llama\"", test_line(&lines));
			DD_EXPECT_STR(t, "  llama.block_count = 2", test_line(&lines));
			DD_EXPECT_STR(t, "  llama.rope.freq_base = 10000", test_line(&lines));
			DD_EXPECT_STR(t, "  tokenizer.ggml.tokens = array<string>[5] = { \"a\", \"b\", \"c\", \"d\", ... }",
			              test_line(&lines));
			DD_EXPECT_STR(t, "", test_line(&lines));
			DD_EXPECT_STR(t, "--- tensors (2) ---", test_line(&lines));
			(void)snprintf(want, sizeof want, "  %-48s %-8s %-28s %16s", "name", "type", "shape", "offset");
			DD_EXPECT_STR(t, want, test_line(&lines));
			(void)snprintf(want, sizeof want, "  %-48s %-8s %-28s 0x%14" PRIx64, "token_embd.weight", "F32", "[4, 5]",
			               (uint64_t)0);
			DD_EXPECT_STR(t, want, test_line(&lines));
			(void)snprintf(want, sizeof want, "  %-48s %-8s %-28s 0x%14" PRIx64, "output_norm.weight", "F32", "[4]",
			               (uint64_t)0x60);
			DD_EXPECT_STR(t, want, test_line(&lines));
			DD_EXPECT_STR(t, "", test_line(&lines));
			DD_EXPECT_STR(t, "  total elements across all tensors: 24", test_line(&lines));
			DD_EXPECT(t, lines.at == lines.text.len);
			test_app_end(t, &c);
		}
	}
	test_folder_end(&f);
	llmcpu_test_gguf_end(&b);
}

/* --gguf-stats: each scalar tensor's range, mean, deviation, NaNs and first values, all or those a name holds. */
static void test_devtools_gguf_stats(dd_test* t)
{
	static const char* const only_x[] = {"x", NULL};
	static const char* const none[] = {"zzz", NULL};
	test_folder f;
	test_console c;
	llmcpu_test_gguf b;
	char want[400];
	char head[300];
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_gguf_begin(t, &b);
	const dd_slice_f32 w = llmcpu_test_gguf_tensor(&b, "w", 4, 0);
	const dd_slice_f32 x = llmcpu_test_gguf_tensor(&b, "x", 8, 0);
	if (w.len == 4 && x.len == 8)
	{
		for (size_t i = 0; i < 4; ++i)
		{
			w.p[i] = (float)(i + 1);
		}
		for (size_t i = 0; i < 8; ++i)
		{
			x.p[i] = (float)(i + 1);
		}
		x.p[6] = NAN;
	}
	const dd_view_u8 bytes = llmcpu_test_gguf_bytes(&b);
	if (test_folder_begin(t, &f) && DD_EXPECT(t, bytes.len != 0))
	{
		const dd_string path = test_path(&f, "stats.gguf");
		if (test_write(t, path, bytes))
		{
			(void)snprintf(head, sizeof head, "gguf: '%.*s' mapped %zu bytes, 2 tensors", app_len(path), app_ptr(path),
			               bytes.len);
			test_app_begin(t, &c, NULL);
			test_mode(APP_MODE_GGUF_STATS, path, NULL);
			DD_EXPECT_EQ_I64(t, 0, app_run_devtool(&test_app));
			test_lines lines = test_lines_of(test_out(&c));
			DD_EXPECT_STR(t, head, test_line(&lines));
			DD_EXPECT_STR(t, "", test_line(&lines));
			(void)snprintf(want, sizeof want, "  %-48s %-6s n=%-12d%s", "w", "F32", 4,
			               "  min=+1 max=+4 mean=+2.5 rms=1.118  first=[+1, +2, +3, +4]");
			DD_EXPECT_STR(t, want, test_line(&lines));
			(void)snprintf(want, sizeof want, "  %-48s %-6s n=%-12d%s", "x", "F32", 8,
			               "  min=+1 max=+8 mean=+3.625 rms=2.497 nan=1  first=[+1, +2, +3, +4, +5, +6, ...]");
			const dd_string x_line = test_s(want);
			DD_EXPECT_STR(t, want, test_line(&lines));
			DD_EXPECT(t, lines.at == lines.text.len);
			test_app_end(t, &c);

			test_app_begin(t, &c, NULL);
			test_mode(APP_MODE_GGUF_STATS, path, only_x);
			DD_EXPECT_EQ_I64(t, 0, app_run_devtool(&test_app));
			lines = test_lines_of(test_out(&c));
			DD_EXPECT_STR(t, head, test_line(&lines));
			DD_EXPECT_STR(t, "gguf: filter = substring 'x'", test_line(&lines));
			DD_EXPECT_STR(t, "", test_line(&lines));
			DD_EXPECT(t, dd_string_eq(x_line, test_line(&lines)) && lines.at == lines.text.len);
			test_app_end(t, &c);

			test_app_begin(t, &c, NULL);
			test_mode(APP_MODE_GGUF_STATS, path, none);
			DD_EXPECT_EQ_I64(t, 0, app_run_devtool(&test_app));
			(void)test_expect_has(t, test_out(&c), "\n(no tensors matched)\n", __LINE__);
			test_app_end(t, &c);
		}
	}
	test_folder_end(&f);
	llmcpu_test_gguf_end(&b);
}

/* --inspect-model: what the header and the metadata say, the tensors by type and by name pattern, in the order they
 * first appear, and whether llmcpu can load it. */
static void test_devtools_inspect_model(dd_test* t)
{
	static const char* const tokens[] = {"a", "b", "c", "d", "e"};
	test_folder f;
	test_console c;
	llmcpu_test_gguf b;
	llmcpu_test_gguf other;
	char want[400];
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_gguf_begin(t, &b);
	llmcpu_test_gguf_str(&b, "general.architecture", "llama");
	llmcpu_test_gguf_str(&b, "general.name", "Tiny");
	llmcpu_test_gguf_u32(&b, "llama.context_length", 2048);
	llmcpu_test_gguf_u32(&b, "llama.embedding_length", 64);
	llmcpu_test_gguf_f32(&b, "llama.rope.freq_base", 10000.0f);
	llmcpu_test_gguf_str(&b, "tokenizer.ggml.model", "gpt2");
	llmcpu_test_gguf_strs(&b, "tokenizer.ggml.tokens", (llmcpu_test_strings){tokens, 5});
	(void)llmcpu_test_gguf_tensor(&b, "blk.0.attn_q.weight", 4, 4);
	(void)llmcpu_test_gguf_tensor(&b, "blk.1.attn_q.weight", 4, 4);
	(void)llmcpu_test_gguf_tensor(&b, "token_embd.weight", 4, 5);
	llmcpu_test_gguf_begin(t, &other);
	llmcpu_test_gguf_str(&other, "general.architecture", "mamba");
	const dd_view_u8 bytes = llmcpu_test_gguf_bytes(&b);
	const dd_view_u8 other_bytes = llmcpu_test_gguf_bytes(&other);
	if (test_folder_begin(t, &f) && DD_EXPECT(t, bytes.len != 0 && other_bytes.len != 0))
	{
		const dd_string path = test_path(&f, "llama.gguf");
		const dd_string other_path = test_path(&f, "mamba.gguf");
		if (test_write(t, path, bytes) && test_write(t, other_path, other_bytes))
		{
			test_app_begin(t, &c, NULL);
			test_mode(APP_MODE_INSPECT_MODEL, path, NULL);
			DD_EXPECT_EQ_I64(t, 0, app_run_devtool(&test_app));
			test_lines lines = test_lines_of(test_out(&c));
			(void)snprintf(want, sizeof want, "file:         %.*s", app_len(path), app_ptr(path));
			DD_EXPECT_STR(t, want, test_line(&lines));
			DD_EXPECT_STR(t, "gguf:         v3, 7 KVs, 3 tensors, alignment=32", test_line(&lines));
			DD_EXPECT_STR(t, "architecture: llama", test_line(&lines));
			DD_EXPECT_STR(t, "name:         Tiny", test_line(&lines));
			DD_EXPECT_STR(t, "vocab:        5 tokens (gpt2)", test_line(&lines));
			(void)snprintf(want, sizeof want, "  %-44s = %s", "llama.context_length", "2048");
			DD_EXPECT_STR(t, want, test_line(&lines));
			(void)snprintf(want, sizeof want, "  %-44s = %s", "llama.embedding_length", "64");
			DD_EXPECT_STR(t, want, test_line(&lines));
			(void)snprintf(want, sizeof want, "  %-44s = %s", "llama.rope.freq_base", "10000");
			DD_EXPECT_STR(t, want, test_line(&lines));
			DD_EXPECT_STR(t, "", test_line(&lines));
			DD_EXPECT_STR(t, "tensor types (1 unique, 208 B total):", test_line(&lines));
			(void)snprintf(want, sizeof want, "  %-10s %6d tensors  %10s", "F32", 3, "208 B");
			DD_EXPECT_STR(t, want, test_line(&lines));
			DD_EXPECT_STR(t, "", test_line(&lines));
			DD_EXPECT_STR(t, "tensor name patterns (2 unique):", test_line(&lines));
			DD_EXPECT_STR(t, "     2  blk.*.attn_q.weight", test_line(&lines));
			DD_EXPECT_STR(t, "     1  token_embd.weight", test_line(&lines));
			DD_EXPECT_STR(t, "", test_line(&lines));
			DD_EXPECT_STR(t, "llmcpu compatibility:", test_line(&lines));
			DD_EXPECT_STR(t, "  architecture supported: yes", test_line(&lines));
			DD_EXPECT_STR(t, "  tensor types supported: yes", test_line(&lines));
			DD_EXPECT(t, lines.at == lines.text.len);
			test_app_end(t, &c);

			test_app_begin(t, &c, NULL);
			test_mode(APP_MODE_INSPECT_MODEL, other_path, NULL);
			DD_EXPECT_EQ_I64(t, 0, app_run_devtool(&test_app));
			const dd_view_u8 out = test_out(&c);
			(void)test_expect_has(t, out, "\nname:         (none)\n\ntensor types (0 unique, 0 B total):\n", __LINE__);
			(void)
				test_expect_has(t, out,
			                    "\n  architecture supported: no  (llmcpu runs gemma3, gemma4, llama, qwen2, qwen3, "
			                    "qwen35, qwen35moe, gemma-embedding, gemma-embedding2 and gemma4-assistant drafters)\n",
			                    __LINE__);
			DD_EXPECT(t, !test_has(out, "vocab:"));
			test_app_end(t, &c);
		}
	}
	test_folder_end(&f);
	llmcpu_test_gguf_end(&other);
	llmcpu_test_gguf_end(&b);
}

/* A file that is not there, or is no GGUF, is reported on standard error with exit code 1. */
static void test_devtools_unreadable(dd_test* t)
{
	test_folder f;
	test_console c;
	char want[600];
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	if (test_folder_begin(t, &f))
	{
		const dd_string missing = test_path(&f, "missing.gguf");
		const dd_string text = test_path(&f, "text.gguf");
		test_app_begin(t, &c, NULL);
		test_mode(APP_MODE_GGUF_INFO, missing, NULL);
		DD_EXPECT_EQ_I64(t, 1, app_run_devtool(&test_app));
		(void)snprintf(want, sizeof want, "llmcpu: error: cannot open '%.*s': ", app_len(missing), app_ptr(missing));
		DD_EXPECT(t, test_starts(test_err(&c), want) && test_out(&c).len == 0);
		test_app_end(t, &c);
		if (test_write_text(t, text, "this is not a GGUF file, whatever its name says"))
		{
			test_app_begin(t, &c, NULL);
			test_mode(APP_MODE_INSPECT_MODEL, text, NULL);
			DD_EXPECT_EQ_I64(t, 1, app_run_devtool(&test_app));
			DD_EXPECT(t, test_starts(test_err(&c), "llmcpu: error: ") && test_out(&c).len == 0);
			test_app_end(t, &c);
		}
	}
	test_folder_end(&f);
}

/* A file with a tensor llmcpu cannot size - a type with no block layout, or a row that is not whole blocks - is refused by
 * every devtool that reads it: the reason goes to standard error and nothing to standard output, so no total is printed
 * for bytes that were never counted. */
static void test_devtools_refuses_malformed_tensors(dd_test* t)
{
	static const uint64_t iq_dims[] = {256};
	static const uint64_t short_dims[] = {33, 2};
	static const app_mode modes[] = {APP_MODE_GGUF_INFO, APP_MODE_INSPECT_MODEL, APP_MODE_GGUF_STATS};
	static const char* const reasons[] = {"block layout", "whole 32-element blocks"};
	test_folder f;
	llmcpu_test_gguf files[2];
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_gguf_begin(t, &files[0]);
	llmcpu_test_gguf_str(&files[0], "general.architecture", "llama");
	llmcpu_test_gguf_tensor_typed(&files[0], "token_embd.weight", LLMCPU_GGML_IQ4_XS, (dd_view_u64){iq_dims, 1}, 256);
	llmcpu_test_gguf_begin(t, &files[1]);
	llmcpu_test_gguf_str(&files[1], "general.architecture", "llama");
	llmcpu_test_gguf_tensor_typed(&files[1], "token_embd.weight", LLMCPU_GGML_Q8_0, (dd_view_u64){short_dims, 2}, 68);
	if (test_folder_begin(t, &f))
	{
		const dd_string paths[] = {test_path(&f, "unknown-type.gguf"), test_path(&f, "short-row.gguf")};
		const dd_view_u8 bytes[] = {llmcpu_test_gguf_bytes(&files[0]), llmcpu_test_gguf_bytes(&files[1])};
		if (DD_EXPECT(t, bytes[0].len != 0 && bytes[1].len != 0) && test_write(t, paths[0], bytes[0]) &&
		    test_write(t, paths[1], bytes[1]))
		{
			for (size_t m = 0; m < sizeof modes / sizeof modes[0]; ++m)
			{
				for (size_t k = 0; k < 2; ++k)
				{
					test_console c;
					test_app_begin(t, &c, NULL);
					test_mode(modes[m], paths[k], NULL);
					DD_EXPECT_EQ_I64(t, 1, app_run_devtool(&test_app));
					DD_EXPECT(t, test_out(&c).len == 0 && test_starts(test_err(&c), "llmcpu: error: ") &&
					                 test_has(test_err(&c), reasons[k]));
					test_app_end(t, &c);
				}
			}
		}
	}
	test_folder_end(&f);
	llmcpu_test_gguf_end(&files[1]);
	llmcpu_test_gguf_end(&files[0]);
}

/* Runs a diagnostic mode on the model at path with rest after it, the app's state made afresh for it: the exit
 * code, with c holding what the mode wrote until test_app_end. */
static int test_tool(dd_test* t, test_console* c, app_mode mode, dd_string path, const char* const* rest)
{
	test_app_begin(t, c, NULL);
	test_mode(mode, path, rest);
	return app_run_devtool(&test_app);
}

/* --gemma-tokenize: the tokens of a text, each with its id and its text, and the text they decode to. */
static void test_devtools_tokenize(dd_test* t)
{
	static const char* const text[] = {"abcd", NULL};
	test_folder f;
	test_console c;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	if (test_folder_begin(t, &f))
	{
		const dd_string model = test_tiny_model(&f, "tiny.gguf");
		if (model.len != 0)
		{
			DD_EXPECT_EQ_I64(t, 0, test_tool(t, &c, APP_MODE_TOKENIZE, model, text));
			DD_EXPECT_STR(t,
			              "input  : abcd\ntokens : 2\n  [  0] id=26      'ab'\n  [  1] id=27      'cd'\n"
			              "detok  : abcd\n",
			              test_text(test_out(&c)));
			(void)test_expect_has(t, test_err(&c), "Loading tiny.gguf done in ", __LINE__);
			test_app_end(t, &c);
		}
	}
	test_folder_end(&f);
}

/* --gemma-forward: one token through every layer, the logits' statistics and the five likeliest next tokens; a token
 * the vocabulary does not hold is refused. */
static void test_devtools_forward(dd_test* t)
{
	static const char* const token_b[] = {"1", NULL};
	static const char* const too_large[] = {"30", NULL};
	test_folder f;
	test_console c;
	char want[200];
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	if (test_folder_begin(t, &f))
	{
		const dd_string model = test_tiny_model(&f, "tiny.gguf");
		if (model.len != 0)
		{
			DD_EXPECT_EQ_I64(t, 0, test_tool(t, &c, APP_MODE_FORWARD, model, token_b));
			const dd_view_u8 out = test_out(&c);
			test_lines lines = test_lines_of(out);
			DD_EXPECT_STR(t, "forward: token 1 ('b'), 2 layers, n_embd 64, vocab 30", test_line(&lines));
			(void)snprintf(want, sizeof want, "  %-26s n=%-6d min=", "logits", 30);
			DD_EXPECT(t, test_starts(dd_string_bytes(test_line(&lines)), want));
			DD_EXPECT_STR(t, "", test_line(&lines));
			DD_EXPECT_STR(t, "top 5 next tokens:", test_line(&lines));
			for (int i = 0; i < 5; ++i)
			{
				(void)snprintf(want, sizeof want, "  [%d]  id=", i);
				DD_EXPECT(t, test_starts(dd_string_bytes(test_line(&lines)), want));
			}
			(void)test_expect_has(t, out, "\n\nforward pass: ", __LINE__);
			test_app_end(t, &c);

			DD_EXPECT_EQ_I64(t, 1, test_tool(t, &c, APP_MODE_FORWARD, model, too_large));
			(void)test_expect_has(t, test_err(&c), "llmcpu: error: '30' is not a token id (the vocabulary has 30)\n",
			                      __LINE__);
			test_app_end(t, &c);
		}
	}
	test_folder_end(&f);
}

/* --gemma-info: the hyperparameters, the tokenizer, and which tensors every layer has. */
static void test_devtools_model_info(dd_test* t)
{
	static const char* const present[] = {"attn_norm", "attn_q", "attn_output", "ffn_down", NULL};
	static const char* const absent[] = {"attn_q.bias", "ssm_out (deltanet)", "layer_output_scale", NULL};
	test_folder f;
	test_console c;
	char want[200];
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	if (test_folder_begin(t, &f))
	{
		const dd_string model = test_tiny_model(&f, "tiny.gguf");
		if (model.len != 0)
		{
			DD_EXPECT_EQ_I64(t, 0, test_tool(t, &c, APP_MODE_MODEL_INFO, model, NULL));
			const dd_view_u8 out = test_out(&c);
			(void)test_expect_has(t, out, " arch=qwen3 file_type=", __LINE__);
			(void)test_expect_has(t, out, " weights=Q8_0\n", __LINE__);
			(void)test_expect_has(t, out, "\n  n_layer=2 n_embd=64 n_head=4 n_head_kv=2 head_dim=32 (swa=", __LINE__);
			(void)test_expect_has(t, out, "\nper-layer tensor presence:\n", __LINE__);
			for (size_t i = 0; present[i] != NULL; ++i)
			{
				(void)snprintf(want, sizeof want, "  layer.%-22s : %3d / %d  [%s]\n", present[i], 2, 2, "ok");
				(void)test_expect_has(t, out, want, __LINE__);
			}
			for (size_t i = 0; absent[i] != NULL; ++i)
			{
				(void)snprintf(want, sizeof want, "  layer.%-22s : %3d / %d  [%s]\n", absent[i], 0, 2, "absent");
				(void)test_expect_has(t, out, want, __LINE__);
			}
			(void)test_expect_has(t, out,
			                      "\ntop-level: token_embd=ok output=tied output_norm=ok rope_freqs=absent "
			                      "per_layer_token_embd=absent\n",
			                      __LINE__);
			(void)test_expect_has(t, out, "\nper-layer n_ff: 96..96, head_dim: 32..32\n", __LINE__);
			test_app_end(t, &c);
		}
	}
	test_folder_end(&f);
}

/* --gemma-gen and --gemma-prompt: the prompt's tokens, the prefill, and greedy tokens to a count; ids, counts and
 * context sizes that cannot be read are refused. */
static void test_devtools_generate(dd_test* t)
{
	static const char* const ids[] = {"0 1, 2", "3", NULL};
	static const char* const text[] = {"abcd", "2", NULL};
	static const char* const bad_id[] = {"0 x", NULL};
	static const char* const bad_count[] = {"0", "-2", NULL};
	static const char* const bad_context[] = {"0", "2", "abc", NULL};
	test_folder f;
	test_console c;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	if (test_folder_begin(t, &f))
	{
		const dd_string model = test_tiny_model(&f, "tiny.gguf");
		if (model.len != 0)
		{
			DD_EXPECT_EQ_I64(t, 0, test_tool(t, &c, APP_MODE_GEN, model, ids));
			const dd_view_u8 out = test_out(&c);
			DD_EXPECT(t, test_starts(out, "\nprompt (3 tokens):\n  [  0] id=0       'a'\n  [  1] id=1       'b'\n"
			                              "  [  2] id=2       'c'\n\nprefill: 3 tokens in "));
			(void)test_expect_has(t, out, "\n\ngenerated:\n  [  0] id=", __LINE__);
			(void)test_expect_has(t, out, "\n\ngenerate: ", __LINE__);
			test_app_end(t, &c);

			DD_EXPECT_EQ_I64(t, 0, test_tool(t, &c, APP_MODE_PROMPT, model, text));
			DD_EXPECT(t, test_starts(test_out(&c), "\nprompt (2 tokens):\n  [  0] id=26      'ab'\n"
			                                       "  [  1] id=27      'cd'\n\nprefill: 2 tokens in "));
			test_app_end(t, &c);

			DD_EXPECT_EQ_I64(t, 1, test_tool(t, &c, APP_MODE_GEN, model, bad_id));
			(void)test_expect_has(t, test_err(&c), "llmcpu: error: 'x' is not a token id (the vocabulary has 30)\n",
			                      __LINE__);
			test_app_end(t, &c);

			DD_EXPECT_EQ_I64(t, 1, test_tool(t, &c, APP_MODE_GEN, model, bad_count));
			(void)test_expect_has(t, test_err(&c), "llmcpu: error: invalid token count '-2'\n", __LINE__);
			test_app_end(t, &c);

			DD_EXPECT_EQ_I64(t, 1, test_tool(t, &c, APP_MODE_GEN, model, bad_context));
			(void)test_expect_has(t, test_err(&c), "llmcpu: error: invalid context size 'abc'\n", __LINE__);
			test_app_end(t, &c);
		}
	}
	test_folder_end(&f);
}

/* Two unused vocabulary entries get opposite weights in the output head. */
static dd_string test_perplexity_model(test_folder* f, float weight)
{
	llmcpu_test_gguf g;
	const dd_string path = test_path(f, "perplexity.gguf");
	llmcpu_test_gguf_begin(f->t, &g);
	llmcpu_test_gguf_tiny_qwen3(&g, 0);
	const dd_slice_f32 output = llmcpu_test_gguf_tensor(&g, "output.weight", LLMCPU_TEST_TINY_EMBD,
	                                                    LLMCPU_TEST_TINY_VOCAB);
	if (output.len != 0)
	{
		output.p[0] = weight;
		output.p[LLMCPU_TEST_TINY_EMBD] = -weight;
	}
	const dd_view_u8 bytes = llmcpu_test_gguf_bytes(&g);
	const bool written = DD_EXPECT(f->t, bytes.len != 0) && test_write(f->t, path, bytes);
	llmcpu_test_gguf_end(&g);
	return written ? path : dd_string_make(NULL, 0);
}

static void test_perplexity_scores(dd_test* t, test_folder* f, const char* const* scored)
{
	static const struct
	{
		float weight;
		const char* error;
	} cases[] = {
		{0.0f, NULL},
		{NAN, "non-finite logits"},
		{INFINITY, "non-finite logits"},
		{65536.0f, "non-finite perplexity score"},
	};
	for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i)
	{
		const dd_string model = test_perplexity_model(f, cases[i].weight);
		if (model.len == 0)
		{
			return;
		}
		test_console c;
		test_app_begin(t, &c, NULL);
		test_mode(APP_MODE_PERPLEXITY, model, scored);
		test_app.options.weights = LLMCPU_WEIGHTS_BF16;
		const int rc = app_run_devtool(&test_app);
		if (cases[i].error == NULL)
		{
			DD_EXPECT_EQ_I64(t, 0, rc);
			(void)test_expect_has(t, test_out(&c), "perplexity 30.0000 over 7 tokens (mean NLL 3.4012) in ", __LINE__);
		}
		else
		{
			char error[128];
			(void)snprintf(error, sizeof error, "Scoring failed\nllmcpu: error: %s\n", cases[i].error);
			DD_EXPECT_EQ_I64(t, 1, rc);
			DD_EXPECT_EQ_U64(t, 0, test_out(&c).len);
			(void)test_expect_has(t, test_err(&c), error, __LINE__);
		}
		DD_EXPECT(t, test_app.session == NULL && !test_app.ui.bar_open);
		test_app_end(t, &c);
	}
}

/* --perplexity: a text file's tokens scored one after another; a text too short to score, or not there, is refused. */
static void test_devtools_perplexity(dd_test* t)
{
	test_folder f;
	test_console c;
	char want[600];
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	if (test_folder_begin(t, &f))
	{
		const dd_string model = test_tiny_model(&f, "tiny.gguf");
		const dd_string text = test_path(&f, "text.txt");
		const dd_string short_text = test_path(&f, "short.txt");
		const dd_string missing = test_path(&f, "missing.txt");
		if (model.len != 0 && test_write_text(t, text, "abcdabcdabcdabcd") && test_write_text(t, short_text, "ab"))
		{
			const char* const scored[] = {(const char*)text.p, "8", NULL};
			const char* const too_short[] = {(const char*)short_text.p, NULL};
			const char* const not_there[] = {(const char*)missing.p, NULL};
			DD_EXPECT_EQ_I64(t, 0, test_tool(t, &c, APP_MODE_PERPLEXITY, model, scored));
			const dd_view_u8 out = test_out(&c);
			DD_EXPECT(t, test_starts(out, "perplexity "));
			(void)test_expect_has(t, out, " over 7 tokens (mean NLL ", __LINE__);
			test_app_end(t, &c);

			DD_EXPECT_EQ_I64(t, 1, test_tool(t, &c, APP_MODE_PERPLEXITY, model, too_short));
			(void)snprintf(want, sizeof want, "llmcpu: error: '%.*s' is too short to score\n", app_len(short_text),
			               app_ptr(short_text));
			(void)test_expect_has(t, test_err(&c), want, __LINE__);
			test_app_end(t, &c);

			test_perplexity_scores(t, &f, scored);

			DD_EXPECT_EQ_I64(t, 1, test_tool(t, &c, APP_MODE_PERPLEXITY, model, not_there));
			(void)snprintf(want, sizeof want, "llmcpu: error: cannot open '%.*s'\n", app_len(missing),
			               app_ptr(missing));
			(void)test_expect_has(t, test_err(&c), want, __LINE__);
			test_app_end(t, &c);
		}
	}
	test_folder_end(&f);
}

/* --gemma-probe: the first attention layer by hand, each step's statistics. */
static void test_devtools_probe(dd_test* t)
{
	test_folder f;
	test_console c;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	if (test_folder_begin(t, &f))
	{
		const dd_string model = test_tiny_model(&f, "tiny.gguf");
		if (model.len != 0)
		{
			DD_EXPECT_EQ_I64(t, 0, test_tool(t, &c, APP_MODE_PROBE, model, NULL));
			const dd_view_u8 out = test_out(&c);
			DD_EXPECT(t, test_starts(out, "probe: token 0 ('a')\n  layer 0: sliding_window="));
			(void)test_expect_has(t, out, "\n  embed * scale ", __LINE__);
			(void)test_expect_has(t, out, "\n  rmsnorm * attn_norm ", __LINE__);
			(void)test_expect_has(t, out, "\n  Q = W_q * normed ", __LINE__);
			(void)test_expect_has(t, out, "\n  Q after q_norm ", __LINE__);
			(void)test_expect_has(t, out, "\n  Q after RoPE (pos 0) ", __LINE__);
			test_app_end(t, &c);
		}
	}
	test_folder_end(&f);
}

static const dd_test_case llmcpu_app_devtools_cases[] = {
	{"name_patterns", test_devtools_name_patterns},
	{"element_decode", test_devtools_element_decode},
	{"architectures", test_devtools_architectures},
	{"gguf_info", test_devtools_gguf_info},
	{"gguf_stats", test_devtools_gguf_stats},
	{"inspect_model", test_devtools_inspect_model},
	{"unreadable", test_devtools_unreadable},
	{"refuses_malformed_tensors", test_devtools_refuses_malformed_tensors},
	{"tokenize", test_devtools_tokenize},
	{"forward", test_devtools_forward},
	{"model_info", test_devtools_model_info},
	{"generate", test_devtools_generate},
	{"perplexity", test_devtools_perplexity},
	{"probe", test_devtools_probe},
};

const dd_test_suite llmcpu_app_devtools_suite = {"llmcpu_app_devtools", llmcpu_app_devtools_cases,
                                                 sizeof llmcpu_app_devtools_cases /
                                                     sizeof llmcpu_app_devtools_cases[0]};
