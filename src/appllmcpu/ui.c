/* ui.c - the console as the app uses it; see ui.h. */

#include "ui.h"

#include "native.h"
#include "platform.h"

#include "libdesktop/sys/time.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

/* ---- The console through sys ------------------------------------------------------------------------------------ */

static void app_console_write(void* ctx, sys_stream stream, dd_string text)
{
	(void)ctx;
	/* A stream that refuses the text - a reader that has gone - leaves nowhere to say so. */
	(void)sys_console_write_text(stream, text, NULL);
}

static dd_status app_console_read(void* ctx, dd_slice_u8 storage, dd_string* line, bool* got)
{
	(void)ctx;
	return sys_console_read_line(storage, line, got, NULL);
}

void app_ui_init(app_ui* ui)
{
	ui->sink.write = app_console_write;
	ui->sink.ctx = NULL;
	ui->source.read_line = app_console_read;
	ui->source.ctx = NULL;
	ui->in_tty = false;
	ui->out_tty = false;
	ui->err_tty = false;
	ui->color = false;
	ui->bar_open = false;
	ui->out_len = 0;
}

void app_ui_console(app_ui* ui)
{
	/* A console that keeps its code pages still shows the text: sys writes it there as UTF-16. */
	(void)sys_console_use_utf8(NULL);
	const bool capable = app_native_color_capable();
	ui->in_tty = sys_stream_is_terminal(SYS_STREAM_IN);
	ui->out_tty = sys_stream_is_terminal(SYS_STREAM_OUT);
	ui->err_tty = sys_stream_is_terminal(SYS_STREAM_ERR);
	ui->color = ui->out_tty && capable && !app_env_is_set((dd_string)DD_STR("NO_COLOR"));
}

/* ---- Standard output and error ---------------------------------------------------------------------------------- */

void app_out_flush(app_ui* ui)
{
	if (ui->out_len != 0)
	{
		ui->sink.write(ui->sink.ctx, SYS_STREAM_OUT, dd_string_make(ui->out, ui->out_len));
		ui->out_len = 0;
	}
}

void app_out(app_ui* ui, dd_string text)
{
	if (text.len == 0)
	{
		return;
	}
	if (text.len > sizeof ui->out - ui->out_len)
	{
		app_out_flush(ui);
	}
	if (text.len > sizeof ui->out)
	{
		ui->sink.write(ui->sink.ctx, SYS_STREAM_OUT, text);
		return;
	}
	memcpy(ui->out + ui->out_len, text.p, text.len);
	ui->out_len += text.len;
}

void app_out_cstr(app_ui* ui, const char* text)
{
	app_out(ui, dd_string_cstr(text));
}

void app_err(app_ui* ui, dd_string text)
{
	app_out_flush(ui);
	if (text.len != 0)
	{
		ui->sink.write(ui->sink.ctx, SYS_STREAM_ERR, text);
	}
}

void app_err_cstr(app_ui* ui, const char* text)
{
	app_err(ui, dd_string_cstr(text));
}

/* ---- Messages --------------------------------------------------------------------------------------------------- */

/* Colour shows on standard error's messages when output takes it and error is a terminal too. */
static bool app_styled(const app_ui* ui)
{
	return ui->color && ui->err_tty;
}

const char* app_dim(const app_ui* ui)
{
	return app_styled(ui) ? "\x1b[2m" : "";
}

const char* app_bold(const app_ui* ui)
{
	return app_styled(ui) ? "\x1b[1m" : "";
}

const char* app_red(const app_ui* ui)
{
	return app_styled(ui) ? "\x1b[31m" : "";
}

const char* app_reset(const app_ui* ui)
{
	return app_styled(ui) ? "\x1b[0m" : "";
}

static void app_message_line(app_ui* ui, const char* prefix, const char* text)
{
	app_out_flush(ui);
	if (ui->bar_open)
	{
		/* Below a half-drawn bar, not over it. */
		app_err_cstr(ui, "\n");
		ui->bar_open = false;
	}
	app_err_cstr(ui, prefix);
	app_err_cstr(ui, text);
	app_err_cstr(ui, app_reset(ui));
	app_err_cstr(ui, "\n");
}

void app_info(app_ui* ui, const char* text)
{
	app_message_line(ui, "", text);
}

void app_error(app_ui* ui, const char* text)
{
	char prefix[32];
	(void)snprintf(prefix, sizeof prefix, "%sllmcpu: error: ", app_red(ui));
	app_message_line(ui, prefix, text);
}

const char* app_error_words(dd_status status, const dd_error* error)
{
	if (error != NULL && error->text[0] != '\0')
	{
		return error->text;
	}
	return (const char*)dd_status_name(status).p;
}

void app_error_status(app_ui* ui, dd_status status, const dd_error* error)
{
	app_error(ui, app_error_words(status, error));
}

/* ---- Input ------------------------------------------------------------------------------------------------------ */

bool app_read_line(app_ui* ui, dd_string* line)
{
	for (;;)
	{
		dd_string text = dd_string_make(NULL, 0);
		bool got = false;
		const dd_status status = ui->source.read_line(ui->source.ctx, dd_slice_u8_make(ui->line, sizeof ui->line),
		                                              &text, &got);
		if (status == DD_TOO_SMALL)
		{
			app_err_cstr(ui, "llmcpu: a line longer than 1 MiB was dropped\n");
			continue;
		}
		if (status != DD_OK || !got)
		{
			*line = dd_string_make(NULL, 0);
			return false;
		}
		*line = text;
		return true;
	}
}

bool app_confirm(app_ui* ui, const char* question, bool fallback)
{
	dd_string line;
	app_err_cstr(ui, question);
	app_err_cstr(ui, fallback ? " [Y/n] " : " [y/N] ");
	if (!app_read_line(ui, &line))
	{
		return fallback;
	}
	for (size_t i = 0; i < line.len; ++i)
	{
		const uint8_t c = line.p[i];
		if (c == ' ' || c == '\t')
		{
			continue;
		}
		if (c == 'y' || c == 'Y')
		{
			return true;
		}
		if (c == 'n' || c == 'N')
		{
			return false;
		}
		break;
	}
	return fallback;
}

dd_string app_trim(dd_string s)
{
	size_t a = 0;
	size_t b = s.len;
	while (a < b && (s.p[a] == ' ' || s.p[a] == '\t'))
	{
		++a;
	}
	while (b > a && (s.p[b - 1] == ' ' || s.p[b - 1] == '\t'))
	{
		--b;
	}
	return dd_string_make(s.p != NULL ? s.p + a : NULL, b - a);
}

/* ---- Sizes, durations and the profile ---------------------------------------------------------------------------- */

app_short_text app_format_bytes(uint64_t bytes)
{
	app_short_text out;
	const double b = (double)bytes;
	if (b >= 1024.0 * 1024.0 * 1024.0)
	{
		(void)snprintf(out.text, sizeof out.text, "%.1f GB", b / (1024.0 * 1024.0 * 1024.0));
	}
	else if (b >= 1024.0 * 1024.0)
	{
		(void)snprintf(out.text, sizeof out.text, "%.0f MB", b / (1024.0 * 1024.0));
	}
	else if (b >= 1024.0)
	{
		(void)snprintf(out.text, sizeof out.text, "%.0f KB", b / 1024.0);
	}
	else
	{
		(void)snprintf(out.text, sizeof out.text, "%" PRIu64 " B", bytes);
	}
	return out;
}

app_short_text app_format_duration(double seconds)
{
	app_short_text out;
	const int64_t s = (int64_t)(seconds + 0.5);
	if (s >= 3600)
	{
		(void)snprintf(out.text, sizeof out.text, "%" PRId64 ":%02" PRId64 ":%02" PRId64, s / 3600, (s / 60) % 60,
		               s % 60);
	}
	else
	{
		(void)snprintf(out.text, sizeof out.text, "%" PRId64 ":%02" PRId64, s / 60, s % 60);
	}
	return out;
}

void app_perf_report(app_ui* ui, sys_stream stream, const llmcpu_perf* perf, dd_string title, int32_t n_tokens)
{
	/* A table of the eighteen phases, a few lines more, and the title. */
	uint8_t report[8192];
	size_t len = 0;
	if (llmcpu_perf_report(perf, title, n_tokens, dd_slice_u8_make(report, sizeof report), &len) != DD_OK)
	{
		app_error(ui, "the profile's report is longer than its buffer");
		return;
	}
	if (stream == SYS_STREAM_OUT)
	{
		app_out(ui, dd_string_make(report, len));
	}
	else
	{
		app_err(ui, dd_string_make(report, len));
	}
}

/* ---- The progress bar ------------------------------------------------------------------------------------------- */

void app_progress_begin(app_progress* bar, app_ui* ui, const char* prefix, dd_string name)
{
	bar->ui = ui;
	bar->live = ui->err_tty;
	bar->drawn = false;
	bar->last = -1.0;
	bar->last_ns = 0;
	(void)snprintf(bar->label, sizeof bar->label, "%s%.*s", prefix, app_len(name), app_ptr(name));
}

void app_progress_update(app_progress* bar, double fraction, const char* detail)
{
	enum
	{
		APP_BAR_CELLS = 24
	};
	char cells[APP_BAR_CELLS + 1];
	char line[1024];
	if (!bar->live)
	{
		return;
	}
	const double f = fraction < 0.0 ? 0.0 : (fraction > 1.0 ? 1.0 : fraction);
	const uint64_t now = sys_monotonic_ns();
	/* At most ten redraws a second, and the moment it completes. */
	if (bar->drawn && f < 1.0 && (now - bar->last_ns < UINT64_C(100000000) || f - bar->last < 0.001))
	{
		return;
	}
	bar->last = f;
	bar->last_ns = now;
	const int32_t filled = (int32_t)(f * APP_BAR_CELLS + 0.5);
	for (int32_t i = 0; i < APP_BAR_CELLS; ++i)
	{
		cells[i] = (char)(i < filled ? '#' : '-');
	}
	cells[APP_BAR_CELLS] = '\0';
	(void)snprintf(line, sizeof line, "\r%s [%s] %3" PRId32 "%%%s%s%s", bar->label, cells, (int32_t)(f * 100.0 + 0.5),
	               detail[0] != '\0' ? "  " : "", detail, app_styled(bar->ui) ? "\x1b[K" : "   ");
	app_err_cstr(bar->ui, line);
	bar->drawn = true;
	bar->ui->bar_open = true;
}

void app_progress_finish(app_progress* bar, const char* summary)
{
	char line[1024];
	line[0] = '\0';
	if (!bar->live)
	{
		if (summary[0] != '\0')
		{
			(void)snprintf(line, sizeof line, "%s %s\n", bar->label, summary);
		}
		app_err_cstr(bar->ui, line);
		return;
	}
	if (bar->drawn && bar->ui->bar_open)
	{
		(void)snprintf(line, sizeof line, "\r%s %s%s\n", bar->label, summary,
		               app_styled(bar->ui) ? "\x1b[K" : "                                                  ");
	}
	else if (summary[0] != '\0')
	{
		(void)snprintf(line, sizeof line, "%s %s\n", bar->label, summary);
	}
	app_err_cstr(bar->ui, line);
	bar->drawn = false;
	bar->ui->bar_open = false;
}
