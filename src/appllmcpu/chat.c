/* chat.c - a model loaded with a progress bar, then the chat REPL or one answer to -p; see chat.h. */

#include "chat.h"

#include "app.h"
#include "embed.h"
#include "models.h"

#include "libdesktop/sys/path.h"
#include "libdesktop/sys/time.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

/* ---- Loading a model -------------------------------------------------------------------------------------------- */

typedef struct app_load_meter
{
	app_progress* bar;
	const app_interrupt* interrupt;
} app_load_meter;

static bool app_on_load_progress(void* ctx, uint64_t done, uint64_t total)
{
	app_load_meter* m = (app_load_meter*)ctx;
	app_progress_update(m->bar, total != 0 ? (double)done / (double)total : 0.0, "");
	return !app_interrupted(m->interrupt);
}

bool app_load_model(app_state* a, dd_string path, llmcpu_weight_format weights, app_model* out)
{
	app_progress bar;
	app_load_meter meter;
	app_message why;
	dd_error error;
	char summary[160];
	memset(&error, 0, sizeof error);
	app_progress_begin(&bar, &a->ui, "Loading ", sys_path_file_name(path));
	if (app_map_file(path, &out->file, &why) != DD_OK)
	{
		app_progress_finish(&bar, "failed");
		app_error(&a->ui, why.text);
		return false;
	}
	meter.bar = &bar;
	meter.interrupt = &a->interrupt;
	const dd_progress progress = {app_on_load_progress, &meter};
	const llmcpu_model_config config = app_model_config(a, out->file.view, weights, &progress);
	const uint64_t started = sys_monotonic_ns();
	app_interrupt_begin(&a->interrupt, NULL); /* Ctrl-C cancels the load */
	const dd_status status = llmcpu_model_create(&config, a->alloc, &a->scratch, &out->model, &error);
	app_interrupt_end(&a->interrupt);
	const double secs = (double)(sys_monotonic_ns() - started) / 1e9;
	if (status != DD_OK)
	{
		app_progress_finish(&bar, status == DD_CANCELLED ? "cancelled" : "failed");
		if (status != DD_CANCELLED)
		{
			app_error_status(&a->ui, status, &error);
		}
		sys_unmap(&out->file);
		out->model = NULL;
		return false;
	}
	llmcpu_model_describe(out->model, &out->info);
	const uint64_t in_memory = out->info.resident_bytes != 0 ? out->info.resident_bytes : out->info.file_bytes;
	const app_short_text size = app_format_bytes(in_memory);
	(void)snprintf(summary, sizeof summary, "done in %.1f s (%s in memory)", secs, size.text);
	app_progress_finish(&bar, summary);
	return true;
}

void app_model_close(app_model* m, const dd_allocator* alloc)
{
	/* The model reads the mapping's bytes, so it goes first. */
	llmcpu_model_destroy(m->model, alloc);
	m->model = NULL;
	sys_unmap(&m->file);
	memset(&m->info, 0, sizeof m->info);
}

/* ---- The reply, as it streams ----------------------------------------------------------------------------------- */

typedef struct app_stream
{
	app_ui* ui;
	bool flush_each;   /* a person is watching: show every piece at once */
	bool line_open;    /* the reply so far does not end in a newline */
	bool thinking;     /* reasoning is on screen, and the answer has not started */
	bool thought_open; /* ...and the reasoning does not end in a newline */
} app_stream;

/* The model's reasoning goes to standard error, dimmed, so that standard output carries only the answer. */
static bool app_on_thinking(void* ctx, dd_string text)
{
	app_stream* s = (app_stream*)ctx;
	s->thinking = true;
	app_err_cstr(s->ui, app_dim(s->ui));
	app_err(s->ui, text);
	app_err_cstr(s->ui, app_reset(s->ui));
	s->thought_open = text.len > 0 && text.p[text.len - 1] != '\n';
	return true;
}

/* Ends the reasoning's last line, and leaves a blank line before an answer. */
static void app_end_thinking(app_stream* s, bool answer_follows)
{
	if (!s->thinking)
	{
		return;
	}
	if (s->thought_open)
	{
		app_err_cstr(s->ui, "\n");
	}
	if (answer_follows)
	{
		app_err_cstr(s->ui, "\n");
	}
	s->thinking = false;
	s->thought_open = false;
}

static bool app_on_text(void* ctx, dd_string text)
{
	app_stream* s = (app_stream*)ctx;
	app_end_thinking(s, true);
	app_out(s->ui, text);
	if (s->flush_each)
	{
		app_out_flush(s->ui);
	}
	s->line_open = text.len > 0 && text.p[text.len - 1] != '\n';
	return true;
}

/* ---- Turns ------------------------------------------------------------------------------------------------------ */

/* What a message becomes: a chat turn, or with both languages set, a request to translate it. */
typedef struct app_turn_mode
{
	dd_string from; /* empty: chatting */
	dd_string to;
	uint8_t storage[512]; /* where the languages /translate names are kept */
} app_turn_mode;

static dd_status app_chat_once(app_state* a, dd_string message, const app_turn_mode* mode,
                               const llmcpu_generate_params* gp, llmcpu_generate_result* r, dd_error* error)
{
	memset(error, 0, sizeof *error);
	if (mode->from.len != 0)
	{
		return llmcpu_session_translate(a->session, message, mode->from, mode->to, gp, &a->scratch, r, error);
	}
	return llmcpu_session_chat(a->session, message, gp, &a->scratch, r, error);
}

/* One chat or translation turn, with Ctrl-C wired to stop it. When the conversation has filled the context, it starts
 * a fresh one and tries again. */
static dd_status app_chat_turn(app_state* a, dd_string message, const app_turn_mode* mode,
                               const llmcpu_generate_params* gp, llmcpu_generate_result* r, dd_error* error)
{
	app_interrupt_begin(&a->interrupt, a->session);
	dd_status status = app_chat_once(a, message, mode, gp, r, error);
	if (status == DD_LIMIT && llmcpu_session_n_past(a->session) > 0)
	{
		char text[200];
		(void)snprintf(text, sizeof text,
		               "%s(the conversation filled the %" PRId32 "-token context, so it starts afresh)%s",
		               app_dim(&a->ui), llmcpu_session_n_ctx(a->session), app_reset(&a->ui));
		app_info(&a->ui, text);
		llmcpu_session_reset(a->session);
		status = app_chat_once(a, message, mode, gp, r, error);
	}
	app_interrupt_end(&a->interrupt);
	return status;
}

bool app_turn_summary(const llmcpu_generate_result* result, int32_t n_predict, bool verbose, bool show_stats,
                      dd_slice_u8 out, dd_string* text)
{
	char note[80];
	char thought[48];
	char drafts[96];
	note[0] = '\0';
	thought[0] = '\0';
	drafts[0] = '\0';
	switch (result->stop)
	{
	case LLMCPU_STOP_MAX_TOKENS: (void)snprintf(note, sizeof note, ", cut at -n %" PRId32, n_predict); break;
	case LLMCPU_STOP_CANCELLED: (void)snprintf(note, sizeof note, ", stopped"); break;
	case LLMCPU_STOP_CONTEXT_FULL:
		(void)snprintf(note, sizeof note, ", context full: the next message starts afresh");
		break;
	case LLMCPU_STOP_END_OF_TURN:
	case LLMCPU_STOP_CALLBACK: break;
	}
	if (!show_stats && note[0] == '\0')
	{
		return false;
	}
	const double tps = result->decode_ms > 0 ? 1000.0 * (double)result->n_generated / result->decode_ms : 0.0;
	if (result->n_thinking > 0)
	{
		(void)snprintf(thought, sizeof thought, " (%" PRId32 " of them thinking)", result->n_thinking);
	}
	int n = 0;
	if (verbose)
	{
		if (result->n_drafted > 0)
		{
			(void)snprintf(drafts, sizeof drafts, "; %" PRId32 " of %" PRId32 " drafted tokens kept",
			               result->n_draft_accepted, result->n_drafted);
		}
		n = snprintf((char*)out.p, out.len,
		             "[%" PRId32 " tokens%s, %.1f tok/s; prompt %" PRId32 " tokens in %.2f s%s%s]", result->n_generated,
		             thought, tps, result->n_prompt, result->prefill_ms / 1000.0, drafts, note);
	}
	else
	{
		n = snprintf((char*)out.p, out.len, "[%" PRId32 " tokens%s, %.1f tok/s%s]", result->n_generated, thought, tps,
		             note);
	}
	if (n < 0 || (size_t)n >= out.len)
	{
		return false;
	}
	*text = dd_string_make(out.p, (size_t)n);
	return true;
}

/* The line after a reply: tokens, speed, and why it stopped if that was not the model's own choice. */
static void app_report_turn(app_state* a, dd_status status, const llmcpu_generate_result* r, const dd_error* error,
                            app_stream* out, bool show_stats)
{
	app_ui* ui = &a->ui;
	const app_options* o = &a->options;
	uint8_t storage[256];
	dd_string summary = dd_string_make(NULL, 0);
	char text[320];
	app_end_thinking(out, false);
	if (out->line_open)
	{
		app_out_cstr(ui, "\n");
	}
	out->line_open = false;
	app_out_flush(ui);
	if (status == DD_CANCELLED)
	{
		(void)snprintf(text, sizeof text, "%s[stopped]%s", app_dim(ui), app_reset(ui));
		app_info(ui, text);
		return;
	}
	if (status != DD_OK)
	{
		app_error_status(ui, status, error);
		return;
	}
	if (app_turn_summary(r, o->n_predict, o->verbose, show_stats, dd_slice_u8_make(storage, sizeof storage), &summary))
	{
		(void)snprintf(text, sizeof text, "%s%.*s%s", app_dim(ui), app_len(summary), app_ptr(summary), app_reset(ui));
		app_info(ui, text);
	}
	if (o->perf)
	{
		app_perf_report(ui, SYS_STREAM_ERR, &a->perf, (dd_string)DD_STR("reply"), r->n_prompt + r->n_generated);
		memset(&a->perf, 0, sizeof a->perf);
	}
}

/* ---- The REPL --------------------------------------------------------------------------------------------------- */

static bool app_is_word(dd_string s, const char* word)
{
	return dd_string_eq(s, dd_string_cstr(word));
}

app_chat_command app_chat_command_of(dd_string line, dd_string* text, dd_string* argument)
{
	static const dd_string translate = DD_STR("/translate");
	const dd_string msg = app_trim(line);
	*text = msg;
	*argument = dd_string_make(NULL, 0);
	if (msg.len == 0)
	{
		return APP_CHAT_EMPTY;
	}
	if (app_is_word(msg, "/exit") || app_is_word(msg, "/quit") || app_is_word(msg, "/bye"))
	{
		return APP_CHAT_EXIT;
	}
	if (app_is_word(msg, "/help") || app_is_word(msg, "/?"))
	{
		return APP_CHAT_HELP;
	}
	if (app_is_word(msg, "/reset") || app_is_word(msg, "/clear"))
	{
		return APP_CHAT_RESET;
	}
	if (msg.len >= translate.len && memcmp(msg.p, translate.p, translate.len) == 0 &&
	    (msg.len == translate.len || msg.p[translate.len] == ' '))
	{
		*argument = app_trim(dd_string_make(msg.p + translate.len, msg.len - translate.len));
		return APP_CHAT_TRANSLATE;
	}
	if (msg.p[0] == '/' && memchr(msg.p, ' ', msg.len) == NULL)
	{
		return APP_CHAT_UNKNOWN;
	}
	return APP_CHAT_MESSAGE;
}

static void app_chat_help(app_ui* ui)
{
	app_info(ui, "Commands:\n"
	             "  /reset            forget the conversation and start a new one\n"
	             "  /translate EN:DE  translate each message from one language to another\n"
	             "  /translate off    chat again\n"
	             "  /exit             quit (so do Ctrl-D, or Ctrl-Z then Enter on Windows)\n"
	             "  /help             this list\n"
	             "Ctrl-C stops a reply that is being written.");
}

/* /translate off, /translate FROM:TO, or how to use it. The languages are copied: the line goes with the next read. */
static void app_chat_translate(app_state* a, app_turn_mode* mode, dd_string argument)
{
	app_ui* ui = &a->ui;
	app_message text;
	dd_string from = dd_string_make(NULL, 0);
	dd_string to = dd_string_make(NULL, 0);
	if (app_is_word(argument, "off"))
	{
		mode->from = dd_string_make(NULL, 0);
		mode->to = dd_string_make(NULL, 0);
		(void)snprintf(text.text, sizeof text.text, "%s(chatting)%s", app_dim(ui), app_reset(ui));
		app_info(ui, text.text);
		return;
	}
	if (app_parse_language_pair(argument, &from, &to) && from.len + to.len <= sizeof mode->storage)
	{
		memmove(mode->storage, from.p, from.len);
		memmove(mode->storage + from.len, to.p, to.len);
		mode->from = dd_string_make(mode->storage, from.len);
		mode->to = dd_string_make(mode->storage + from.len, to.len);
		(void)snprintf(text.text, sizeof text.text, "%s(translating from %.*s to %.*s)%s", app_dim(ui),
		               app_len(mode->from), app_ptr(mode->from), app_len(mode->to), app_ptr(mode->to), app_reset(ui));
		app_info(ui, text.text);
		return;
	}
	app_info(ui, "Use /translate FROM:TO with language codes, e.g. /translate en:de, or /translate off.");
}

static void app_chat_repl(app_state* a, app_turn_mode* mode, const llmcpu_generate_params* gp, app_stream* out)
{
	app_ui* ui = &a->ui;
	const bool tty = ui->in_tty;
	char prompt[32];
	(void)snprintf(prompt, sizeof prompt, "\n%s>%s ", app_bold(ui), app_reset(ui));
	for (;;)
	{
		dd_string line = dd_string_make(NULL, 0);
		dd_string msg = dd_string_make(NULL, 0);
		dd_string argument = dd_string_make(NULL, 0);
		app_out_flush(ui);
		if (tty)
		{
			app_err_cstr(ui, prompt);
		}
		if (!app_read_line(ui, &line))
		{
			if (tty)
			{
				app_err_cstr(ui, "\n");
			}
			return;
		}
		switch (app_chat_command_of(line, &msg, &argument))
		{
		case APP_CHAT_EMPTY: break;
		case APP_CHAT_EXIT: return;
		case APP_CHAT_HELP: app_chat_help(ui); break;
		case APP_CHAT_RESET:
		{
			char text[64];
			llmcpu_session_reset(a->session);
			(void)snprintf(text, sizeof text, "%s(new conversation)%s", app_dim(ui), app_reset(ui));
			app_info(ui, text);
			break;
		}
		case APP_CHAT_TRANSLATE: app_chat_translate(a, mode, argument); break;
		case APP_CHAT_UNKNOWN:
		{
			app_message text;
			(void)snprintf(text.text, sizeof text.text, "Unknown command %.*s; /help lists the commands.", app_len(msg),
			               app_ptr(msg));
			app_info(ui, text.text);
			break;
		}
		case APP_CHAT_MESSAGE:
		{
			llmcpu_generate_result r;
			dd_error error;
			memset(&r, 0, sizeof r);
			memset(&error, 0, sizeof error);
			const dd_status status = app_chat_turn(a, msg, mode, gp, &r, &error);
			app_report_turn(a, status, &r, &error, out, true);
			break;
		}
		}
	}
}

/* ---- The chat --------------------------------------------------------------------------------------------------- */

static const char* app_weights_name(llmcpu_weight_format weights)
{
	switch (weights)
	{
	case LLMCPU_WEIGHTS_Q4: return "Q4";
	case LLMCPU_WEIGHTS_BF16: return "BF16";
	case LLMCPU_WEIGHTS_Q8_0: return "Q8_0";
	}
	return "Q8_0";
}

/* What the chat says before the first message: the model, and the hints that suit it. */
static void app_chat_banner(app_state* a, const app_turn_mode* mode)
{
	app_ui* ui = &a->ui;
	const app_options* o = &a->options;
	const llmcpu_model_info* info = &a->model.info;
	const bool drafting = a->draft.model != NULL;
	const dd_string drafter = drafting ? sys_path_file_name(app_path_text(&a->draft_path)) : dd_string_make(NULL, 0);
	app_message text;
	(void)snprintf(text.text, sizeof text.text,
	               "%s%.*s%s (%.*s, %" PRId32 " layers, %s weights) - %" PRIu32 " threads, %" PRId32
	               "-token context%s%s%.*s",
	               app_bold(ui), app_len(info->name), app_ptr(info->name), app_reset(ui), app_len(info->architecture),
	               app_ptr(info->architecture), info->n_layer, app_weights_name(info->weights),
	               app_host_threads(&a->host), llmcpu_session_n_ctx(a->session),
	               o->think && info->has_thinking ? ", thinking" : "", drafting ? ", drafting with " : "",
	               app_len(drafter), app_ptr(drafter));
	app_info(ui, text.text);
	if (mode->from.len != 0)
	{
		(void)snprintf(text.text, sizeof text.text,
		               "Each message is translated from %.*s to %.*s; /translate off to chat instead.",
		               app_len(mode->from), app_ptr(mode->from), app_len(mode->to), app_ptr(mode->to));
		app_info(ui, text.text);
	}
	else if (info->translator)
	{
		app_info(ui, "This is a translation model: /translate en:de (or start with --translate en:de) translates "
		             "each message from English to German, and so on.");
	}
	else if (!info->has_chat_template)
	{
		app_info(ui, "llmcpu does not know this model's chat format, so your text goes to it as it is.");
	}
	if (!drafting && !o->no_draft)
	{
		const app_catalog_entry* e = app_find_catalog_drafter(app_path_text(&a->model_path));
		if (e != NULL)
		{
			(void)snprintf(text.text, sizeof text.text,
			               "%sTip: llmcpu --download %.*s fetches a drafter that makes this model reply faster.%s",
			               app_dim(ui), app_len(e->name), app_ptr(e->name), app_reset(ui));
			app_info(ui, text.text);
		}
	}
	if (info->has_thinking && !o->think && mode->from.len == 0)
	{
		(void)snprintf(text.text, sizeof text.text,
		               "%sTip: --think lets this model reason before it answers: slower, better at hard problems.%s",
		               app_dim(ui), app_reset(ui));
		app_info(ui, text.text);
	}
	(void)snprintf(text.text, sizeof text.text,
	               "%sType a message and press Enter. /help lists commands; Ctrl-C stops a reply.%s", app_dim(ui),
	               app_reset(ui));
	app_info(ui, text.text);
}

/* Makes the session, with the drafter when there is one; a drafter that was only found, not asked for, is dropped
 * when the session will not take it. False after reporting why. */
static bool app_chat_session(app_state* a)
{
	app_ui* ui = &a->ui;
	const app_options* o = &a->options;
	dd_error error;
	memset(&error, 0, sizeof error);
	llmcpu_session_config config = llmcpu_session_default_config(a->model.model);
	config.n_ctx = o->n_ctx;
	config.seed = o->seed;
	config.system_prompt = o->system_prompt;
	config.draft_model = a->draft.model;
	config.n_draft = o->n_draft;
	config.kv_type = o->kv_f32 ? LLMCPU_KV_F32 : LLMCPU_KV_BF16;
	config.thinking = o->think;
	config.perf = o->perf ? &a->perf : NULL;
	dd_status status = llmcpu_session_create(&config, a->alloc, &a->session, &error);
	if (status != DD_OK && a->draft.model != NULL && o->draft.len == 0)
	{
		app_message text;
		const dd_string drafter = sys_path_file_name(app_path_text(&a->draft_path));
		(void)snprintf(text.text, sizeof text.text, "%s(not drafting with %.*s: %s)%s", app_dim(ui), app_len(drafter),
		               app_ptr(drafter), app_error_words(status, &error), app_reset(ui));
		app_info(ui, text.text);
		app_model_close(&a->draft, a->alloc);
		config.draft_model = NULL;
		memset(&error, 0, sizeof error);
		status = llmcpu_session_create(&config, a->alloc, &a->session, &error);
	}
	if (status != DD_OK)
	{
		app_error_status(ui, status, &error);
		return false;
	}
	return true;
}

/* Loads the model's drafter: the one -m's --draft names, or for Gemma 4 an mtp-<model>*.gguf found beside it or in
 * the model folders. False only when an asked-for drafter cannot be loaded. */
static bool app_chat_drafter(app_state* a)
{
	const app_options* o = &a->options;
	(void)app_path_set(&a->draft_path, dd_string_make(NULL, 0));
	if (o->draft.len != 0)
	{
		if (!app_path_set(&a->draft_path, o->draft))
		{
			app_error(&a->ui, "the drafter's path is too long");
			return false;
		}
	}
	else if (!o->no_draft && dd_string_eq(a->model.info.architecture, (dd_string)DD_STR("gemma4")))
	{
		app_find_drafter(a, app_path_text(&a->model_path), &a->draft_path);
	}
	if (o->no_draft || a->draft_path.len == 0)
	{
		return true;
	}
	return app_load_model(a, app_path_text(&a->draft_path), LLMCPU_WEIGHTS_Q8_0, &a->draft) || o->draft.len == 0;
}

int app_run_chat(app_state* a)
{
	app_ui* ui = &a->ui;
	const app_options* o = &a->options;
	if (!app_resolve_model(a, o->model, o->yes, &a->model_path) ||
	    !app_load_model(a, app_path_text(&a->model_path), o->weights, &a->model))
	{
		return 1;
	}
	const llmcpu_model_info* info = &a->model.info;
	if (info->n_embd_out > 0)
	{
		return app_run_embed(a);
	}
	if (!app_chat_drafter(a) || !app_chat_session(a))
	{
		return 1;
	}

	app_stream out;
	memset(&out, 0, sizeof out);
	out.ui = ui;
	out.flush_each = ui->out_tty;
	llmcpu_generate_params gp = llmcpu_generate_default_params();
	gp.max_tokens = o->n_predict;
	gp.sampler = o->sampler;
	gp.on_text = app_on_text;
	gp.on_thinking = app_on_thinking;
	gp.ctx = &out;
	if (o->think && !info->has_thinking)
	{
		app_message text;
		(void)snprintf(text.text, sizeof text.text, "%s(%.*s has no thinking mode, so --think changes nothing)%s",
		               app_dim(ui), app_len(info->name), app_ptr(info->name), app_reset(ui));
		app_info(ui, text.text);
	}
	if (o->perf)
	{
		memset(&a->perf, 0, sizeof a->perf);
	}

	app_turn_mode mode;
	memset(&mode, 0, sizeof mode);
	mode.from = o->translate_from;
	mode.to = o->translate_to;
	int rc = 0;
	if (o->prompt.len != 0)
	{
		llmcpu_generate_result r;
		dd_error error;
		memset(&r, 0, sizeof r);
		memset(&error, 0, sizeof error);
		const dd_status status = app_chat_turn(a, o->prompt, &mode, &gp, &r, &error);
		app_report_turn(a, status, &r, &error, &out, o->verbose);
		rc = status == DD_OK ? 0 : 1;
	}
	else
	{
		app_chat_banner(a, &mode);
		app_chat_repl(a, &mode, &gp, &out);
	}
	llmcpu_session_destroy(a->session, a->alloc);
	a->session = NULL;
	return rc;
}
