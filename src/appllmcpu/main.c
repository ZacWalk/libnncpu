/* main.c - llmcpu's entry point. It checks the CPU before anything else, sets up the console and Ctrl-C, reads the
 * options and runs the mode they name: the chat (chat.c, embed.c), the model list and downloader (models.c), or the
 * diagnostics (devtools.c). The app's state is defined here, once. */

#include "app.h"
#include "devtools.h"
#include "embed.h"
#include "models.h"
#include "native.h"

#include "libdesktop/sys/console.h"
#include "libdesktop/sys/heap.h"
#include "libdesktop/sys/info.h"

#include <stdio.h>
#include <string.h>

/* The app's state: one, for the whole run. */
static app_state app;

/* Ctrl-C, in a signal handler or on a console thread: it reaches the state only through the interrupt's atomic
 * fields. */
static bool app_on_interrupt(void)
{
	return app_interrupt_raise(&app.interrupt);
}

/* The command line in UTF-8, the program first, in the run arena: as the system gives it, which on Windows is not the
 * ANSI code page main() is handed, or else argv as it is. */
static dd_status app_command_line(app_state* a, int argc, char** argv)
{
	dd_view_string args = {NULL, 0};
	if (sys_command_line(&a->run, &args) == DD_OK && args.len != 0)
	{
		a->args = args;
		return DD_OK;
	}
	const size_t count = argc > 0 ? (size_t)argc : 0;
	dd_string* list = (dd_string*)dd_arena_array(&a->run, count != 0 ? count : 1, sizeof(dd_string),
	                                             _Alignof(dd_string));
	if (list == NULL)
	{
		return DD_NO_MEMORY;
	}
	for (int i = 0; i < argc; ++i)
	{
		list[i] = dd_string_cstr(argv[i]);
	}
	a->args = (dd_view_string){list, count};
	return DD_OK;
}

static int app_run(app_state* a)
{
	const app_options* o = &a->options;
	switch (o->mode)
	{
	case APP_MODE_HELP:
		app_print_usage(&a->ui, a->args.len != 0 ? a->args.p[0] : (dd_string)DD_STR("llmcpu"));
		return 0;
	case APP_MODE_VERSION:
	{
		const dd_string version = llmcpu_version();
		app_out_cstr(&a->ui, "llmcpu ");
		app_out(&a->ui, version);
		app_out_cstr(&a->ui, "\n");
		return 0;
	}
	case APP_MODE_LIST_MODELS: return app_run_list_models(a);
	case APP_MODE_DOWNLOAD: return app_run_download(a, o->n_args != 0 ? o->args[0] : dd_string_make(NULL, 0), o->yes);
	case APP_MODE_CHAT: return app_run_chat(a);
	case APP_MODE_GGUF_INFO:
	case APP_MODE_GGUF_STATS:
	case APP_MODE_INSPECT_MODEL:
	case APP_MODE_INSPECT_ALL:
	case APP_MODE_MODEL_INFO:
	case APP_MODE_PROBE:
	case APP_MODE_FORWARD:
	case APP_MODE_TOKENIZE:
	case APP_MODE_PROMPT:
	case APP_MODE_GEN:
	case APP_MODE_PERPLEXITY: return app_run_devtool(a);
	}
	return 1;
}

int main(int argc, char** argv)
{
	/* First, before anything that might run AVX2 code: llmcpu's kernels need AVX2, FMA and F16C, and this file is built
	 * without them, so the check itself is safe. */
	if (!llmcpu_cpu_supported())
	{
		static const dd_string refusal = DD_STR(
			"llmcpu: this CPU is not supported: llmcpu needs an x86-64 processor with AVX2, FMA and F16C (Intel "
			"Haswell / AMD Excavator or newer).\n");
		(void)sys_stream_write(SYS_STREAM_ERR, dd_string_bytes(refusal), NULL);
		return 2;
	}

	app_native_init_crash_handlers();
	app_state_init(&app, sys_heap_allocator());
	int rc = 1;
	if (app_command_line(&app, argc, argv) != DD_OK)
	{
		static const dd_string refusal = DD_STR("llmcpu: no memory for the command line\n");
		(void)sys_stream_write(SYS_STREAM_ERR, dd_string_bytes(refusal), NULL);
	}
	else
	{
		dd_error error;
		memset(&error, 0, sizeof error);
		app_ui_console(&app.ui);
		app_home_folder(&app.home);
		/* Without the handler Ctrl-C ends the process, as it does where no scope is open. */
		(void)sys_interrupt_handler(app_on_interrupt, NULL);
		if (app_parse_options(app.args, &app.options, &error) != DD_OK)
		{
			char text[300];
			(void)snprintf(text, sizeof text, "llmcpu: %s\n", error.text);
			app_err_cstr(&app.ui, text);
		}
		else
		{
			app_host_start(&app.host, (uint32_t)app.options.n_threads);
			rc = app_run(&app);
		}
	}
	app_state_close(&app);
	return rc;
}
