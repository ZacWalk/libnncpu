/* platform.h - the app's view of the system beyond the console, on libdesktop's sys: Ctrl-C, paths as the system
 * spells them, the files the app checks, maps and replaces, and the environment. native.h holds the little sys does not
 * provide. */

#ifndef APP_PLATFORM_H
#define APP_PLATFORM_H

#include "dd.h"
#include "libdesktop/sys/mapping.h"
#include "libdesktop/sys/transfer.h"
#include "llmcpu.h"
#include "ui.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* ---- Ctrl-C --------------------------------------------------------------------------------------------------------
 *
 * Ctrl-C normally ends the process. While a scope is open it instead marks the scope interrupted, cancels the session
 * the scope names, if any, and requests the scope's cancel, which a download watches. The handler runs in a signal
 * handler or on a console thread, so every field is read and written atomically. A second Ctrl-C in one scope ends the
 * process. */
typedef struct app_interrupt
{
	uint32_t scopes;    /* scopes open */
	uint32_t count;     /* Ctrl-C presses since the last scope opened */
	uint32_t in_flight; /* presses the handler is taking now */
	uintptr_t session;  /* the llmcpu_session the open scope cancels; 0 for none */
	sys_cancel cancel;  /* requested by the first press in a scope */
} app_interrupt;

/* Opens a scope that cancels session, which may be null, on Ctrl-C. */
void app_interrupt_begin(app_interrupt* in, llmcpu_session* session);
/* Closes the scope, waiting out a press in flight: once it returns, the scope's session may be destroyed. */
void app_interrupt_end(app_interrupt* in);
/* Whether Ctrl-C was pressed in the scope open now, or in the last one. */
bool app_interrupted(const app_interrupt* in);
/* What the handler does with a press: true when an open scope took it, false to let the process end. */
bool app_interrupt_raise(app_interrupt* in);

/* ---- Paths ------------------------------------------------------------------------------------------------------- */

enum
{
	APP_PATH_BYTES = 4096 /* the longest path the app keeps, its terminator included */
};

/* A path kept by the app, UTF-8 and NUL-terminated. */
typedef struct app_path
{
	size_t len;
	uint8_t text[APP_PATH_BYTES];
} app_path;

dd_string app_path_text(const app_path* path);
/* Copies text into path; false, with path emptied, when it is too long. text may lie in path. */
bool app_path_set(app_path* path, dd_string text);

/* folder and name joined by the system's separator - name alone when folder is empty, and no second separator when
 * folder ends in one - NUL-terminated, in arena. */
dd_status app_path_join(dd_string folder, dd_string name, dd_arena* arena, dd_string* out);
/* path from the current folder when it is relative, as std::filesystem::absolute makes it; path itself when it is
 * absolute or the current folder cannot be read. In arena. */
dd_status app_path_absolute(dd_string path, dd_arena* arena, dd_string* out);
/* path with home written as "~" where path lies inside it; path itself otherwise, or when arena refuses. */
dd_string app_path_tidy(dd_string home, dd_string path, dd_arena* arena);

/* The user's home folder (the profile on Windows, $HOME on POSIX) into out; empty when there is none. */
void app_home_folder(app_path* out);

/* ---- Files ------------------------------------------------------------------------------------------------------- */

/* The length of the file at path, a link followed; 0 when it cannot be opened, or is a folder. */
uint64_t app_file_size(dd_string path);
/* Whether path names a file, or a link to one. */
bool app_is_file(dd_string path);
/* Whether path names a folder, or a link to one. */
bool app_is_folder(dd_string path);
/* Whether the file at path begins with GGUF's magic. */
bool app_is_gguf(dd_string path);

/* Maps the whole file at path read-only and closes it: the mapping lives until sys_unmap. An empty file is refused. On
 * failure *out is zeroed and why says what happened, with the path. */
dd_status app_map_file(dd_string path, sys_mapping* out, app_message* why);

/* Moves source over destination, replacing it in one step; they must be on one volume. On failure error, which may be
 * null, holds the system's words. */
dd_status app_replace_file(dd_string source, dd_string destination, dd_error* error);

/* Whether the environment variable is set, even to nothing. */
bool app_env_is_set(dd_string name);

#endif
