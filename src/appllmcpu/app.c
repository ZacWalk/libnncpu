/* app.c - the app's state: made empty, closed newest first, and the host table and model config its models are made
 * with; see app.h. */

#include "app.h"

#include <stdio.h>
#include <string.h>

void app_state_init(app_state* a, const dd_allocator* alloc)
{
	a->alloc = alloc;
	dd_arena_init_growable(&a->run, alloc, 0);
	dd_arena_init_growable(&a->scratch, alloc, APP_SCRATCH_CHUNK);
	a->args = (dd_view_string){NULL, 0};
	a->options = app_default_options();
	memset(&a->host, 0, sizeof a->host);
	memset(&a->interrupt, 0, sizeof a->interrupt);
	memset(&a->perf, 0, sizeof a->perf);
	(void)app_path_set(&a->home, dd_string_make(NULL, 0));
	(void)app_path_set(&a->model_path, dd_string_make(NULL, 0));
	(void)app_path_set(&a->draft_path, dd_string_make(NULL, 0));
	memset(&a->model, 0, sizeof a->model);
	memset(&a->draft, 0, sizeof a->draft);
	a->session = NULL;
	app_ui_init(&a->ui);
}

void app_state_close(app_state* a)
{
	app_out_flush(&a->ui);
	llmcpu_session_destroy(a->session, a->alloc);
	a->session = NULL;
	app_model_close(&a->draft, a->alloc);
	app_model_close(&a->model, a->alloc);
	app_host_stop(&a->host);
	dd_arena_free(&a->scratch);
	dd_arena_free(&a->run);
}

/* The library's notes: warnings and errors always, the rest, dimmed, under -v. */
static void app_on_log(void* ctx, llmcpu_log_level level, dd_string message)
{
	app_state* a = (app_state*)ctx;
	char text[1024];
	switch (level)
	{
	case LLMCPU_LOG_WARN:
	case LLMCPU_LOG_ERROR:
		(void)snprintf(text, sizeof text, "llmcpu: %s%.*s", level == LLMCPU_LOG_ERROR ? "error: " : "",
		               app_len(message), app_ptr(message));
		app_info(&a->ui, text);
		break;
	case LLMCPU_LOG_DEBUG:
	case LLMCPU_LOG_INFO:
		if (a->options.verbose)
		{
			(void)snprintf(text, sizeof text, "%s%.*s%s", app_dim(&a->ui), app_len(message), app_ptr(message),
			               app_reset(&a->ui));
			app_info(&a->ui, text);
		}
		break;
	}
}

llmcpu_host app_llmcpu_host(app_state* a)
{
	return app_host_table(app_on_log, a);
}

llmcpu_model_config app_model_config(app_state* a, dd_view_u8 file, llmcpu_weight_format weights,
                                     const dd_progress* progress)
{
	llmcpu_model_config config = llmcpu_model_default_config();
	config.file = file;
	config.weights = weights;
	config.host = app_llmcpu_host(a);
	config.dispatch = app_host_dispatch(&a->host);
	config.progress = progress;
	return config;
}
