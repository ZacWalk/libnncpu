/* app.h - the llmcpu app's state: one struct, which main.c defines once, statically, and every part of the app is
 * handed. It holds the allocator every block comes from - sys's heap - the arenas, the options, the threads, Ctrl-C,
 * the console, and what the chat has open: its model, the model's drafter and the session. The tests make it from a
 * tally instead, with a console of their own. */

#ifndef APP_APP_H
#define APP_APP_H

#include "chat.h"
#include "cli.h"
#include "dd.h"
#include "host.h"
#include "llmcpu.h"
#include "platform.h"
#include "ui.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum
{
	APP_SCRATCH_CHUNK = 1048576 /* the scratch arena's chunks */
};

typedef struct app_state
{
	/* The allocator every block and chunk comes from: sys's heap in the program, a test's tally in the tests. */
	const dd_allocator* alloc;
	/* What lives for the whole run: the command line. */
	dd_arena run;
	/* Working memory: the libraries' and the app's, each use restored to the mark it began at. */
	dd_arena scratch;
	/* The command line, UTF-8, the program first. */
	dd_view_string args;
	app_options options;
	app_host host;
	app_interrupt interrupt;
	/* --perf: the profile the sessions add to, zeroed after each report. */
	llmcpu_perf perf;
	/* The user's home folder; empty when there is none. */
	app_path home;
	/* What the chat has open, newest last: the model, its drafter and the session. */
	app_path model_path;
	app_path draft_path;
	app_model model;
	app_model draft;
	llmcpu_session* session;
	/* The console, last: its buffers are large. */
	app_ui ui;
} app_state;

/* Empties a: alloc for every block, the arenas over it, the default options, a stopped pool, the console through
 * sys, and nothing open. */
void app_state_init(app_state* a, const dd_allocator* alloc);

/* Releases what a holds, newest first, skipping what it does not hold: what standard output holds is written, then the
 * session, the drafter and the model go, the pool stops, and the arenas are freed. */
void app_state_close(app_state* a);

/* The host table the app's models are made with: executable memory and the clock from sys, and the log, which shows
 * warnings and errors always and the rest under -v. */
llmcpu_host app_llmcpu_host(app_state* a);

/* A model's config: the file's bytes, weights, the host table, the pool and, when not null, progress. */
llmcpu_model_config app_model_config(app_state* a, dd_view_u8 file, llmcpu_weight_format weights,
                                     const dd_progress* progress);

#endif
