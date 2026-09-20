/* download.c - a model fetched by libdesktop's asynchronous web session; see download.h. The session's callbacks run on
 * its own threads and write the file; the calling thread waits for them, reports the progress and watches Ctrl-C. */

#include "download.h"

#include "app.h"

#include "libdesktop/sys/file.h"
#include "libdesktop/sys/sync.h"
#include "libdesktop/web/async.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

enum
{
	APP_DOWNLOAD_WAIT_MS = 100,     /* how often the waiting thread reports progress and looks for Ctrl-C */
	APP_DOWNLOAD_TIMEOUT_MS = 60000 /* how long one network operation may take */
};

/* What the session's callbacks share with the waiting thread. Its fields are read and written under lock, but for
 * finished, the event the callbacks set when the transfer has ended. */
typedef struct app_transfer
{
	sys_mutex lock;
	sys_event finished;
	dd_string dest;
	app_message* why;  /* the first failure's words */
	sys_file file;     /* dest, open for writing once the headers say where the body goes */
	uint64_t offset;   /* where the body is written from: what dest held, or 0 when the server sends the whole file */
	uint64_t received; /* the body's bytes written */
	uint64_t total;    /* the pinned file's size */
	bool open;
	bool done;
	dd_status failure; /* DD_OK until something fails */
} app_transfer;

/* The first failure stands; the lock is held. */
static void app_transfer_fail(app_transfer* t, dd_status status, const char* text)
{
	if (t->failure == DD_OK)
	{
		t->failure = status;
		(void)snprintf(t->why->text, sizeof t->why->text, "%s", text);
		sys_event_set(&t->finished);
	}
}

/* The response to bytes=offset- must cover exactly the rest of this file. */
static bool app_range_matches(dd_string range, uint64_t offset, uint64_t total)
{
	char expected[80];
	if (offset == 0 || offset >= total || range.len == 0)
	{
		return false;
	}
	(void)snprintf(expected, sizeof expected, "bytes %" PRIu64 "-%" PRIu64 "/%" PRIu64, offset, total - 1, total);
	if (range.len != strlen(expected))
	{
		return false;
	}
	for (size_t i = 0; i < 5; ++i)
	{
		if (range.p[i] != (uint8_t)expected[i] && range.p[i] != (uint8_t)(expected[i] - 'a' + 'A'))
		{
			return false;
		}
	}
	return memcmp(range.p + 5, expected + 5, range.len - 5) == 0;
}

static void app_transfer_headers(void* ctx, int32_t status, dd_string content_type, uint64_t content_length,
                                 dd_string content_range)
{
	app_transfer* t = (app_transfer*)ctx;
	char text[APP_MESSAGE_BYTES];
	(void)content_type;
	sys_mutex_lock_exclusive(&t->lock);
	if (status != 200 && status != 206)
	{
		(void)snprintf(text, sizeof text, "the server returned HTTP status %" PRId32, status);
		app_transfer_fail(t, DD_IO, text);
	}
	else if (status == 206 && !app_range_matches(content_range, t->offset, t->total))
	{
		app_transfer_fail(t, DD_IO, "the server did not return the requested Content-Range");
	}
	else
	{
		sys_open_mode mode;
		dd_error error;
		memset(&mode, 0, sizeof mode);
		memset(&error, 0, sizeof error);
		mode.access = SYS_ACCESS_WRITE;
		mode.disposition = SYS_OPEN_OR_CREATE;
		mode.share = SYS_SHARE_READ;
		mode.sequential = true;
		/* A server that will not send the rest sends the whole file, which is written from its start. */
		if (status != 206)
		{
			t->offset = 0;
		}
		if (content_length != 0 && content_length != t->total - t->offset)
		{
			app_transfer_fail(t, DD_IO, "the response length does not match the pinned model's size");
			sys_mutex_unlock_exclusive(&t->lock);
			return;
		}
		dd_status st = sys_file_open(t->dest, mode, &t->file, &error);
		if (st != DD_OK)
		{
			(void)snprintf(text, sizeof text, "cannot write '%.*s': %s", app_len(t->dest), app_ptr(t->dest),
			               app_error_words(st, &error));
			app_transfer_fail(t, st, text);
		}
		else
		{
			t->open = true;
			st = sys_file_set_size(&t->file, t->offset, &error);
			if (st != DD_OK)
			{
				(void)snprintf(text, sizeof text, "cannot position '%.*s': %s", app_len(t->dest), app_ptr(t->dest),
				               app_error_words(st, &error));
				app_transfer_fail(t, st, text);
			}
		}
	}
	sys_mutex_unlock_exclusive(&t->lock);
}

static void app_transfer_data(void* ctx, dd_view_u8 bytes)
{
	app_transfer* t = (app_transfer*)ctx;
	char text[APP_MESSAGE_BYTES];
	sys_mutex_lock_exclusive(&t->lock);
	size_t at = 0;
	if (t->open && bytes.len > t->total - t->offset - t->received)
	{
		app_transfer_fail(t, DD_IO, "the response exceeds the pinned model's size");
	}
	while (t->failure == DD_OK && t->open && at < bytes.len)
	{
		dd_error error;
		size_t written = 0;
		memset(&error, 0, sizeof error);
		const dd_status st = sys_file_write_at(&t->file, t->offset + t->received,
		                                       dd_view_u8_make(bytes.p + at, bytes.len - at), &written, &error);
		if (st != DD_OK || written == 0)
		{
			(void)snprintf(text, sizeof text, "cannot write '%.*s': %s", app_len(t->dest), app_ptr(t->dest),
			               app_error_words(st != DD_OK ? st : DD_IO, &error));
			app_transfer_fail(t, st != DD_OK ? st : DD_IO, text);
			break;
		}
		at += written;
		t->received += written;
	}
	sys_mutex_unlock_exclusive(&t->lock);
}

static void app_transfer_complete(void* ctx)
{
	app_transfer* t = (app_transfer*)ctx;
	sys_mutex_lock_exclusive(&t->lock);
	t->done = true;
	sys_mutex_unlock_exclusive(&t->lock);
	sys_event_set(&t->finished);
}

static void app_transfer_error(void* ctx, dd_string message)
{
	app_transfer* t = (app_transfer*)ctx;
	char text[512];
	(void)snprintf(text, sizeof text, "the download failed: %.*s", app_len(message), app_ptr(message));
	sys_mutex_lock_exclusive(&t->lock);
	app_transfer_fail(t, DD_IO, text);
	t->done = true;
	sys_mutex_unlock_exclusive(&t->lock);
	sys_event_set(&t->finished);
}

/* Starts the request, then waits for it to end, reporting progress; *cancelled when progress or Ctrl-C stopped it. The
 * callbacks may still run when this returns: the session's destruction waits for them. */
static dd_status app_transfer_run(app_state* a, web_async_session* session, app_transfer* t, dd_string url,
                                  const dd_progress* progress, bool* cancelled)
{
	char range[48];
	web_param header;
	web_request request;
	web_async_callbacks callbacks;
	dd_error error;
	uint64_t id = 0;
	memset(&header, 0, sizeof header);
	memset(&request, 0, sizeof request);
	memset(&callbacks, 0, sizeof callbacks);
	memset(&error, 0, sizeof error);
	if (t->offset != 0)
	{
		(void)snprintf(range, sizeof range, "bytes=%" PRIu64 "-", t->offset);
		header.name = (dd_string)DD_STR("Range");
		header.value = dd_string_cstr(range);
		request.headers.p = &header;
		request.headers.len = 1;
	}
	request.timeout_ms = APP_DOWNLOAD_TIMEOUT_MS;
	callbacks.ctx = t;
	callbacks.headers = app_transfer_headers;
	callbacks.data = app_transfer_data;
	callbacks.complete = app_transfer_complete;
	callbacks.error = app_transfer_error;
	const dd_status started = web_async_get(session, url, &request, &callbacks, &id, &error);
	if (started != DD_OK)
	{
		(void)snprintf(t->why->text, sizeof t->why->text, "cannot download %.*s: %s", app_len(url), app_ptr(url),
		               app_error_words(started, &error));
		return started;
	}
	for (;;)
	{
		const dd_status waited = sys_event_wait(&t->finished, APP_DOWNLOAD_WAIT_MS);
		sys_mutex_lock_exclusive(&t->lock);
		const uint64_t held = t->offset + t->received;
		const bool failed = t->failure != DD_OK;
		if (failed || waited == DD_OK)
		{
			sys_mutex_unlock_exclusive(&t->lock);
			return DD_OK;
		}
		if (waited != DD_TIMEOUT)
		{
			app_transfer_fail(t, waited, "cannot wait for the download");
			sys_mutex_unlock_exclusive(&t->lock);
			return DD_OK;
		}
		sys_mutex_unlock_exclusive(&t->lock);
		if (!dd_progress_report(progress, held, t->total) || app_interrupted(&a->interrupt))
		{
			web_async_stop(session);
			*cancelled = true;
			return DD_OK;
		}
	}
}

/* Runs the transfer in a session of its own, which goes, with every callback it made, before the outcome is read. */
static dd_status app_download_session(app_state* a, app_transfer* t, dd_string url, const dd_progress* progress)
{
	web_async_config config;
	web_async_session* session = NULL;
	dd_error error;
	bool cancelled = false;
	memset(&config, 0, sizeof config);
	memset(&error, 0, sizeof error);
	config.user_agent = (dd_string)DD_STR("llmcpu");
	config.requests = 1;
	config.alloc = a->alloc;
	const dd_status made = web_async_session_create(&config, a->alloc, &session, &error);
	if (made != DD_OK)
	{
		(void)snprintf(t->why->text, sizeof t->why->text, "cannot start the download: %s",
		               app_error_words(made, &error));
		return made;
	}
	const dd_status started = app_transfer_run(a, session, t, url, progress, &cancelled);
	web_async_session_destroy(session, a->alloc);
	if (t->open)
	{
		sys_file_close(&t->file);
		t->open = false;
	}
	if (started != DD_OK)
	{
		return started;
	}
	if (cancelled)
	{
		(void)snprintf(t->why->text, sizeof t->why->text, "cancelled");
		return DD_CANCELLED;
	}
	if (t->failure != DD_OK)
	{
		return t->failure;
	}
	if (!t->done || t->received != t->total - t->offset)
	{
		(void)snprintf(t->why->text, sizeof t->why->text, "the connection closed early");
		return DD_IO;
	}
	return DD_OK;
}

dd_status app_download(app_state* a, dd_string url, dd_string dest, uint64_t total, const dd_progress* progress,
                       app_message* why)
{
	app_transfer t;
	dd_error error;
	memset(&t, 0, sizeof t);
	memset(&error, 0, sizeof error);
	why->text[0] = '\0';
	t.dest = dest;
	t.why = why;
	t.offset = app_file_size(dest);
	t.total = total;
	if (t.offset >= total)
	{
		t.offset = 0;
	}
	t.failure = DD_OK;
	const dd_status made = sys_event_init(&t.finished, true, false, &error);
	if (made != DD_OK)
	{
		(void)snprintf(why->text, sizeof why->text, "cannot wait for the download: %s", app_error_words(made, &error));
		return made;
	}
	const dd_status status = app_download_session(a, &t, url, progress);
	sys_event_destroy(&t.finished);
	return status;
}
