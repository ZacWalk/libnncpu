/* models.h - finding, choosing and downloading models: the catalogue llmcpu can download, the GGUF files it finds in
 * ./models, ~/.lmstudio/models and ~/models, the MTP drafters that go with them, and the menus and questions that pick
 * one. */

#ifndef APP_MODELS_H
#define APP_MODELS_H

#include "dd.h"
#include "platform.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct app_state;

/* A model llmcpu can download. bytes is the file's exact size: it drives the progress bar and is how a finished
 * download is checked. */
typedef struct app_catalog_entry
{
	dd_string name;
	dd_string file;
	dd_string url;
	uint64_t bytes;
	dd_string sha256;
	dd_string description;
} app_catalog_entry;

typedef struct app_catalog
{
	const app_catalog_entry* p;
	size_t len;
} app_catalog;

/* The models llmcpu can download, the recommended one first: static, in model_catalog.c. */
app_catalog app_model_catalog(void);

/* The entry whose name or file name is name, or null. */
const app_catalog_entry* app_find_catalog_entry(dd_string name);

/* Reuses or downloads the pinned entry, verifying it before returning its path. Asks before downloading unless yes. */
bool app_download_model(struct app_state* a, const app_catalog_entry* entry, bool yes, app_path* out);

/* Whether a file name, in any case, is a drafter's: mtp-* (which llmcpu runs beside Gemma 4) or dflash-* (which it does
 * not run). Drafters only help another model generate. */
bool app_is_drafter_file(dd_string name);

/* Whether a file name is a model to chat or embed with: a .gguf, in any case, that is neither a vision projector
 * (mmproj) nor a drafter. */
bool app_is_model_file(dd_string name);

/* Whether drafter, a file name mtp-<name>[-<quant>].gguf, is made for the model file model: its name, compared in any
 * case, starts with <name> and then '-' or '.'. */
bool app_drafter_fits(dd_string drafter, dd_string model);

/* The catalogue entry of a drafter for the model at model_path, or null. */
const app_catalog_entry* app_find_catalog_drafter(dd_string model_path);

/* The model files in each of folders and the folders below them, those of each folder sorted, each file once however
 * many folders reach it, as paths in the folder's spelling, in arena. */
dd_status app_find_models_in(dd_view_string folders, dd_arena* arena, dd_view_string* out);
/* The model files in ./models, ~/.lmstudio/models and ~/models, as app_find_models_in finds them. */
dd_status app_find_models(const struct app_state* a, dd_arena* arena, dd_view_string* out);

/* The first drafter made for the model file model_name in folders or below them, as a path in arena; empty when there
 * is none. */
dd_status app_find_drafter_in(dd_view_string folders, dd_string model_name, dd_arena* arena, dd_string* out);
/* A drafter for the model at model_path, beside it or in the model folders, into out; empty when there is none. */
void app_find_drafter(struct app_state* a, dd_string model_path, app_path* out);

/* The model to run, into out: requested (-m) when given - a path, or a catalogue name that is downloaded when it is
 * missing - else the one model found, else a choice between the models found, else an offer to download one. yes
 * answers the download questions. False after telling the user why. */
bool app_resolve_model(struct app_state* a, dd_string requested, bool yes, app_path* out);

/* --list-models and --download [NAME]: their exit codes. */
int app_run_list_models(struct app_state* a);
int app_run_download(struct app_state* a, dd_string name, bool yes);

#endif
