/* chat.h - the chat: a model loaded with a progress bar, then the REPL or one answer to -p, chat turns or translations,
 * the reply streamed to standard output and the model's reasoning, dimmed, to standard error. */

#ifndef APP_CHAT_H
#define APP_CHAT_H

#include "dd.h"
#include "libdesktop/sys/mapping.h"
#include "llmcpu.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct app_state;

/* A model the app has loaded: the GGUF file mapped read-only, which the model reads in place, the model made from it,
 * and its description. Zeroed is none. */
typedef struct app_model
{
	sys_mapping file;
	llmcpu_model* model;
	llmcpu_model_info info;
} app_model;

/* Maps the file at path and makes its model, with weights, on the app's host and threads, showing a progress bar;
 * Ctrl-C cancels. False after reporting why, with *out as it was. *out must be empty. */
bool app_load_model(struct app_state* a, dd_string path, llmcpu_weight_format weights, app_model* out);

/* Destroys the model, then unmaps the file whose bytes it read, and empties *m. Its sessions go first. An empty one is
 * left alone. */
void app_model_close(app_model* m, const dd_allocator* alloc);

/* Picks, downloads or opens the model and chats - interactively, or answering -p once: the exit code. An embedding
 * model is handed to app_run_embed. */
int app_run_chat(struct app_state* a);

/* What a line typed in the chat asks for. */
typedef enum app_chat_command
{
	APP_CHAT_EMPTY = 0, /* nothing but blanks */
	APP_CHAT_MESSAGE,   /* a message for the model */
	APP_CHAT_EXIT,      /* /exit, /quit, /bye */
	APP_CHAT_HELP,      /* /help, /? */
	APP_CHAT_RESET,     /* /reset, /clear */
	APP_CHAT_TRANSLATE, /* /translate [ARG] */
	APP_CHAT_UNKNOWN    /* another word after a slash, with no space in the line */
} app_chat_command;

enum
{
	APP_CHAT_COMMAND_COUNT = 7
};

/* What line asks for, trimmed: its text in *text, and for /translate, the trimmed rest of it in *argument (empty
 * otherwise). Views into line. */
app_chat_command app_chat_command_of(dd_string line, dd_string* text, dd_string* argument);

/* The line after a reply, without its brackets' styling - "[12 tokens, 3.4 tok/s]", with more under verbose - into
 * out: false, writing nothing, when there is none to show: no stats asked for and a reply the model ended itself. */
bool app_turn_summary(const llmcpu_generate_result* result, int32_t n_predict, bool verbose, bool show_stats,
                      dd_slice_u8 out, dd_string* text);

#endif
