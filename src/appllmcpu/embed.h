/* embed.h - text-embedding models (EmbeddingGemma): one JSON vector a line for scripts and pipes, and for a person
 * typing, how close in meaning each line is to the lines before it. */

#ifndef APP_EMBED_H
#define APP_EMBED_H

#include "dd.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct app_state;

/* The prefix EmbeddingGemma expects for a task ("query", "document", "similarity", ...) into *prefix - empty for
 * "none" - from its model card: static text. False for a name that is no task. */
bool app_embed_task_prefix(dd_string name, dd_string* prefix);

/* The task names, comma separated, for messages: static text. */
dd_string app_embed_task_names(void);

/* Runs the embedding model app_run_chat loaded: -p TEXT, or each piped line, prints one JSON array a line; typed
 * lines are compared with the lines before them. The exit code. */
int app_run_embed(struct app_state* a);

/* At most max_bytes of s, cut at a character's start, with "..." when something was cut, into out: a view into s when
 * nothing was cut, else into out, which must hold max_bytes + 3. */
dd_string app_clip(dd_string s, size_t max_bytes, dd_slice_u8 out);

/* The bar of a similarity: twenty cells, the similarity in [0, 1] as full blocks (U+2588) and the rest spaces, in out,
 * which must hold 60 bytes. */
dd_string app_similarity_bar(float similarity, dd_slice_u8 out);

#endif
