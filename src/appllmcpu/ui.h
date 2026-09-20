/* ui.h - the console as the app uses it. Standard output is held in a buffer and written when it fills, when it is
 * flushed, and before anything goes to standard error, so model text and messages keep their order; standard error is
 * written at once. Status, questions and progress go to standard error, so standard output carries only what the model
 * writes. Here too: colour, a progress bar, yes/no questions, lines of input, and sizes and durations as text. Where
 * the text goes and where lines come from is a sink and a source - sys's console, unless a test gives its own. */

#ifndef APP_UI_H
#define APP_UI_H

#include "dd.h"
#include "libdesktop/sys/console.h"
#include "llmcpu.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum
{
	APP_OUT_BYTES = 16384,    /* standard output held before it is written */
	APP_LINE_BYTES = 1048576, /* the longest line of input read; a longer one is dropped */
	APP_MESSAGE_BYTES = 4608  /* the longest message: a path, and the system's words */
};

/* Where the console's text goes: whole pieces of UTF-8, in order, each for one stream. */
typedef struct app_sink
{
	void (*write)(void* ctx, sys_stream stream, dd_string text);
	void* ctx;
} app_sink;

/* Where lines of input come from, as sys_console_read_line reads them: a line without its ending, written into
 * storage, *got false at the end of input, and DD_TOO_SMALL for a line storage cannot hold. */
typedef struct app_source
{
	dd_status (*read_line)(void* ctx, dd_slice_u8 storage, dd_string* line, bool* got);
	void* ctx;
} app_source;

/* The console's state. Its buffers are large, so it lives in the app's static state. */
typedef struct app_ui
{
	app_sink sink;
	app_source source;
	bool in_tty;   /* standard input is a terminal: a person types the lines */
	bool out_tty;  /* standard output is a terminal: a person watches the reply */
	bool err_tty;  /* standard error is a terminal: progress bars are drawn */
	bool color;    /* standard output is a terminal that shows ANSI colour, and NO_COLOR is unset */
	bool bar_open; /* a progress bar has drawn a line that does not end in a newline yet */
	size_t out_len;
	uint8_t out[APP_OUT_BYTES];   /* standard output's text, held until it is written */
	uint8_t line[APP_LINE_BYTES]; /* the line of input read last */
} app_ui;

/* A short text, NUL-terminated: a size or a duration. */
typedef struct app_short_text
{
	char text[32];
} app_short_text;

/* A message, NUL-terminated: why something failed, with the path it failed on. */
typedef struct app_message
{
	char text[APP_MESSAGE_BYTES];
} app_message;

/* s's length and bytes for printf's "%.*s": the length, at most INT32_MAX, and the bytes, "" when it has none. */
static inline int app_len(dd_string s)
{
	return s.len < (size_t)INT32_MAX ? (int)s.len : INT32_MAX;
}

static inline const char* app_ptr(dd_string s)
{
	return s.p != NULL ? (const char*)s.p : "";
}

/* The console through sys - its sink and source - with no stream taken for a terminal and nothing held. */
void app_ui_init(app_ui* ui);

/* Makes the console read and write UTF-8, asks it for ANSI colour, and reads which streams are terminals and whether
 * NO_COLOR is set. */
void app_ui_console(app_ui* ui);

/* Standard output: text is held, and written when the buffer fills, at a flush, or before standard error is written.
 * Text longer than the buffer is written at once, after what was held. */
void app_out(app_ui* ui, dd_string text);
void app_out_cstr(app_ui* ui, const char* text);
void app_out_flush(app_ui* ui);

/* Standard error: written at once, after what standard output holds. */
void app_err(app_ui* ui, dd_string text);
void app_err_cstr(app_ui* ui, const char* text);

/* The ANSI styles of standard error's messages, or "" where it shows no colour: static text. */
const char* app_dim(const app_ui* ui);
const char* app_bold(const app_ui* ui);
const char* app_red(const app_ui* ui);
const char* app_reset(const app_ui* ui);

/* A line on standard error - text, the style reset and a newline - below a progress bar's line when one is open. */
void app_info(app_ui* ui, const char* text);
/* The same with "llmcpu: error: " before text, in red. */
void app_error(app_ui* ui, const char* text);
/* Why a call failed: app_error with app_error_words. error may be null. */
void app_error_status(app_ui* ui, dd_status status, const dd_error* error);
/* The words of a failure: the text the call left in error, or else the status's name. Valid while error is. */
const char* app_error_words(dd_status status, const dd_error* error);

/* Reads a line of input into ui->line, without its ending: false at the end of input. A line longer than the buffer is
 * dropped with a note, and the next one read. *line is valid until the next read. */
bool app_read_line(app_ui* ui, dd_string* line);

/* Asks a yes/no question on standard error and reads the answer: fallback for an empty line and the end of input. */
bool app_confirm(app_ui* ui, const char* question, bool fallback);

/* The blanks (spaces and tabs) at either end of s cut off: a view into s. */
dd_string app_trim(dd_string s);

/* "1.0 GB", "512 MB", "12 KB" or "100 B": binary units, and "GB" above 1024 MB. */
app_short_text app_format_bytes(uint64_t bytes);
/* "0:42" or "1:05:09", to the nearest second. */
app_short_text app_format_duration(double seconds);

/* Writes the report of perf - time and memory bandwidth per phase, headed by title, with a per-token line when
 * n_tokens is positive - to stream, SYS_STREAM_OUT or SYS_STREAM_ERR. */
void app_perf_report(app_ui* ui, sys_stream stream, const llmcpu_perf* perf, dd_string title, int32_t n_tokens);

/* A progress bar: one line on standard error, redrawn in place at most ten times a second and when it completes. Where
 * standard error is not a terminal it draws nothing, and its summary alone is written. */
typedef struct app_progress
{
	app_ui* ui;
	bool live;  /* standard error is a terminal */
	bool drawn; /* the bar has been drawn since it began */
	double last;
	uint64_t last_ns;
	char label[512];
} app_progress;

/* A bar labelled prefix and name, not yet drawn. */
void app_progress_begin(app_progress* bar, app_ui* ui, const char* prefix, dd_string name);
/* Draws fraction, in [0, 1], with detail ("456 MB / 1.0 GB ...", or "") after the bar. */
void app_progress_update(app_progress* bar, double fraction, const char* detail);
/* Ends the bar's line, the bar replaced by summary, which may be "". */
void app_progress_finish(app_progress* bar, const char* summary);

#endif
