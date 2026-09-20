/* models.c - finding, choosing and downloading models; see models.h. */

#include "models.h"

#include "app.h"
#include "cli.h"
#include "download.h"
#include "native.h"

#include "libdesktop/base.h"
#include "libdesktop/sys/file.h"
#include "libdesktop/sys/listing.h"
#include "libdesktop/sys/path.h"
#include "libdesktop/sys/time.h"
#include "libdesktop/sys/transfer.h"
#include "libdesktop/web/download.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

/* ---- Names ------------------------------------------------------------------------------------------------------ */

static uint8_t app_lower(uint8_t c)
{
	return c >= 'A' && c <= 'Z' ? (uint8_t)(c - 'A' + 'a') : c;
}

/* Whether s, in any case, begins with prefix, which is lower case. */
static bool app_starts_with_folded(dd_string s, const char* prefix)
{
	const size_t n = strlen(prefix);
	if (s.len < n)
	{
		return false;
	}
	for (size_t i = 0; i < n; ++i)
	{
		if (app_lower(s.p[i]) != (uint8_t)prefix[i])
		{
			return false;
		}
	}
	return true;
}

static bool app_ends_with_folded(dd_string s, const char* suffix)
{
	const size_t n = strlen(suffix);
	return s.len >= n && app_starts_with_folded(dd_string_make(s.p + (s.len - n), n), suffix);
}

static bool app_equals_folded(dd_string s, const char* text)
{
	return s.len == strlen(text) && app_starts_with_folded(s, text);
}

static bool app_contains_folded(dd_string s, const char* needle)
{
	const size_t n = strlen(needle);
	for (size_t at = 0; at + n <= s.len; ++at)
	{
		if (app_starts_with_folded(dd_string_make(s.p + at, s.len - at), needle))
		{
			return true;
		}
	}
	return false;
}

bool app_is_drafter_file(dd_string name)
{
	return app_starts_with_folded(name, "mtp-") || app_starts_with_folded(name, "dflash-");
}

bool app_is_model_file(dd_string name)
{
	return app_ends_with_folded(name, ".gguf") && !app_contains_folded(name, "mmproj") && !app_is_drafter_file(name);
}

/* "q8_0", "q4_k_m", "iq4_xs", "bf16", "f16", "f32", "ud": a file name's quantization part, in any case. */
static bool app_is_quant_label(dd_string s)
{
	if (app_equals_folded(s, "bf16") || app_equals_folded(s, "f16") || app_equals_folded(s, "f32") ||
	    app_equals_folded(s, "ud"))
	{
		return true;
	}
	size_t digit = 0;
	if (app_starts_with_folded(s, "iq"))
	{
		digit = 2;
	}
	else if (app_starts_with_folded(s, "q"))
	{
		digit = 1;
	}
	else
	{
		return false;
	}
	return digit < s.len && s.p[digit] >= '0' && s.p[digit] <= '9';
}

bool app_drafter_fits(dd_string drafter, dd_string model)
{
	if (!app_starts_with_folded(drafter, "mtp-") || !app_ends_with_folded(drafter, ".gguf") || drafter.len <= 9)
	{
		return false;
	}
	/* The name between "mtp-" and ".gguf", without its quantization labels. */
	dd_string stem = dd_string_make(drafter.p + 4, drafter.len - 4 - 5);
	for (;;)
	{
		size_t dash = SIZE_MAX;
		for (size_t i = stem.len; i-- > 0;)
		{
			if (stem.p[i] == '-')
			{
				dash = i;
				break;
			}
		}
		if (dash == SIZE_MAX || !app_is_quant_label(dd_string_make(stem.p + dash + 1, stem.len - dash - 1)))
		{
			break;
		}
		stem = dd_string_make(stem.p, dash);
	}
	if (stem.len == 0 || model.len <= stem.len)
	{
		return false;
	}
	for (size_t i = 0; i < stem.len; ++i)
	{
		if (app_lower(model.p[i]) != app_lower(stem.p[i]))
		{
			return false;
		}
	}
	const uint8_t after = model.p[stem.len];
	return after == '-' || after == '.';
}

/* ---- The catalogue ---------------------------------------------------------------------------------------------- */

const app_catalog_entry* app_find_catalog_entry(dd_string name)
{
	const app_catalog all = app_model_catalog();
	for (size_t i = 0; i < all.len; ++i)
	{
		if (dd_string_eq(name, all.p[i].name) || dd_string_eq(name, all.p[i].file))
		{
			return &all.p[i];
		}
	}
	return NULL;
}

const app_catalog_entry* app_find_catalog_drafter(dd_string model_path)
{
	const app_catalog all = app_model_catalog();
	const dd_string target = sys_path_file_name(model_path);
	for (size_t i = 0; i < all.len; ++i)
	{
		if (app_drafter_fits(all.p[i].file, target))
		{
			return &all.p[i];
		}
	}
	return NULL;
}

/* ---- Walking folders -------------------------------------------------------------------------------------------- */

/* Sees one entry of a walk that is not a folder: its path and its name, valid during the call. False ends the walk. */
typedef bool app_visit_fn(void* ctx, dd_string path, dd_string name);

/* A folder a walk has yet to list. */
typedef struct app_pending
{
	struct app_pending* next;
	dd_string path;
} app_pending;

enum
{
	APP_WALK_ENTRIES = 64, /* entries read a call */
	APP_WALK_NAMES = 65536 /* their names' storage */
};

/* Walks the tree under root, a folder at a time, handing visit each file or link to a file by its path in root's
 * spelling. Unlistable folders and links to folders are passed over. The paths and the walk's memory are in arena. */
static dd_status app_walk(dd_string root, dd_arena* arena, app_visit_fn* visit, void* ctx)
{
	sys_dir_entry* entries = (sys_dir_entry*)dd_arena_array(arena, APP_WALK_ENTRIES, sizeof(sys_dir_entry),
	                                                        _Alignof(sys_dir_entry));
	uint8_t* names = (uint8_t*)dd_arena_alloc_uninit(arena, APP_WALK_NAMES, 1);
	app_pending* pending = (app_pending*)dd_arena_alloc(arena, sizeof(app_pending), _Alignof(app_pending));
	if (entries == NULL || names == NULL || pending == NULL)
	{
		return DD_NO_MEMORY;
	}
	pending->next = NULL;
	pending->path = root;
	bool going = true;
	dd_status status = DD_OK;
	while (pending != NULL && going && status == DD_OK)
	{
		const dd_string folder = pending->path;
		sys_dir_iter it;
		pending = pending->next;
		memset(&it, 0, sizeof it);
		if (sys_dir_open(folder, &it, NULL) != DD_OK)
		{
			continue;
		}
		while (going && status == DD_OK)
		{
			const sys_dir_entries out = {entries, APP_WALK_ENTRIES};
			size_t count = 0;
			if (sys_dir_next(&it, out, dd_slice_u8_make(names, APP_WALK_NAMES), &count, NULL) != DD_OK || count == 0)
			{
				break;
			}
			for (size_t i = 0; i < count && going && status == DD_OK; ++i)
			{
				dd_string path = dd_string_make(NULL, 0);
				status = app_path_join(folder, entries[i].name, arena, &path);
				if (status != DD_OK)
				{
					break;
				}
				switch (entries[i].info.kind)
				{
				case SYS_KIND_DIRECTORY:
				{
					app_pending* next = (app_pending*)dd_arena_alloc(arena, sizeof(app_pending), _Alignof(app_pending));
					if (next == NULL)
					{
						status = DD_NO_MEMORY;
						break;
					}
					next->next = pending;
					next->path = path;
					pending = next;
					break;
				}
				case SYS_KIND_FILE: going = visit(ctx, path, entries[i].name); break;
				case SYS_KIND_LINK:
					if (app_is_file(path))
					{
						going = visit(ctx, path, entries[i].name);
					}
					break;
				case SYS_KIND_OTHER: break;
				}
			}
		}
		sys_dir_close(&it);
	}
	return status;
}

/* A list of strings growing in an arena. */
typedef struct app_list
{
	dd_arena* arena;
	dd_string* p;
	size_t len;
	size_t cap;
	bool failed;
} app_list;

static void app_list_add(app_list* list, dd_string s)
{
	if (list->failed)
	{
		return;
	}
	if (list->len == list->cap)
	{
		const size_t cap = list->cap != 0 ? list->cap * 2 : 16;
		size_t old_bytes = 0;
		size_t new_bytes = 0;
		dd_string* grown = NULL;
		if (dd_mul_size(list->cap, sizeof(dd_string), &old_bytes) && dd_mul_size(cap, sizeof(dd_string), &new_bytes))
		{
			grown = (dd_string*)dd_arena_grow(list->arena, list->p, old_bytes, new_bytes, _Alignof(dd_string));
		}
		if (grown == NULL)
		{
			list->failed = true;
			return;
		}
		list->p = grown;
		list->cap = cap;
	}
	list->p[list->len++] = s;
}

/* Whether a sorts before b, byte by byte, a prefix first. */
static bool app_sorts_before(dd_string a, dd_string b)
{
	const size_t n = a.len < b.len ? a.len : b.len;
	const int order = n != 0 ? memcmp(a.p, b.p, n) : 0;
	return order < 0 || (order == 0 && a.len < b.len);
}

static void app_sort(dd_slice_string list)
{
	for (size_t i = 1; i < list.len; ++i)
	{
		const dd_string s = list.p[i];
		size_t j = i;
		while (j > 0 && app_sorts_before(s, list.p[j - 1]))
		{
			list.p[j] = list.p[j - 1];
			--j;
		}
		list.p[j] = s;
	}
}

/* ---- Finding models --------------------------------------------------------------------------------------------- */

typedef struct app_model_search
{
	dd_arena* arena;
	app_list found; /* the folder's models */
	app_list seen;  /* the canonical paths of every model found so far */
} app_model_search;

static bool app_visit_model(void* ctx, dd_string path, dd_string name)
{
	app_model_search* s = (app_model_search*)ctx;
	uint8_t storage[APP_PATH_BYTES];
	dd_string resolved = dd_string_make(NULL, 0);
	if (!app_is_model_file(name))
	{
		return true;
	}
	const dd_string canonical = sys_path_canonical(path, dd_slice_u8_make(storage, sizeof storage), &resolved, NULL) ==
	                                    DD_OK
	                                ? resolved
	                                : path;
	for (size_t i = 0; i < s->seen.len; ++i)
	{
		if (dd_string_eq(s->seen.p[i], canonical))
		{
			return true;
		}
	}
	app_list_add(&s->seen, dd_arena_string(s->arena, canonical));
	app_list_add(&s->found, path);
	return true;
}

dd_status app_find_models_in(dd_view_string folders, dd_arena* arena, dd_view_string* out)
{
	app_model_search s;
	app_list all;
	memset(&s, 0, sizeof s);
	memset(&all, 0, sizeof all);
	s.arena = arena;
	s.found.arena = arena;
	s.seen.arena = arena;
	all.arena = arena;
	for (size_t f = 0; f < folders.len; ++f)
	{
		if (!app_is_folder(folders.p[f]))
		{
			continue;
		}
		const dd_status status = app_walk(folders.p[f], arena, app_visit_model, &s);
		if (status != DD_OK)
		{
			return status;
		}
		app_sort((dd_slice_string){s.found.p, s.found.len});
		for (size_t i = 0; i < s.found.len; ++i)
		{
			app_list_add(&all, s.found.p[i]);
		}
		s.found.len = 0;
	}
	if (s.found.failed || s.seen.failed || all.failed || arena->failed)
	{
		return DD_NO_MEMORY;
	}
	*out = (dd_view_string){all.p, all.len};
	return DD_OK;
}

enum
{
	APP_MODEL_FOLDERS = 3 /* ./models, ~/.lmstudio/models, ~/models */
};

/* The folders models are looked for in, into folders, which holds APP_MODEL_FOLDERS: their number. */
static size_t app_model_folders(const app_state* a, dd_arena* arena, dd_slice_string folders)
{
	const dd_string home = app_path_text(&a->home);
	dd_string lmstudio = dd_string_make(NULL, 0);
	dd_string path = dd_string_make(NULL, 0);
	size_t n = 0;
	LD_CHECK(folders.len >= APP_MODEL_FOLDERS);
	folders.p[n++] = (dd_string)DD_STR("models");
	if (home.len == 0)
	{
		return n;
	}
	if (app_path_join(home, (dd_string)DD_STR(".lmstudio"), arena, &lmstudio) == DD_OK &&
	    app_path_join(lmstudio, (dd_string)DD_STR("models"), arena, &path) == DD_OK)
	{
		folders.p[n++] = path;
	}
	if (app_path_join(home, (dd_string)DD_STR("models"), arena, &path) == DD_OK)
	{
		folders.p[n++] = path;
	}
	return n;
}

dd_status app_find_models(const app_state* a, dd_arena* arena, dd_view_string* out)
{
	dd_string folders[APP_MODEL_FOLDERS];
	const size_t n = app_model_folders(a, arena, (dd_slice_string){folders, APP_MODEL_FOLDERS});
	return app_find_models_in((dd_view_string){folders, n}, arena, out);
}

typedef struct app_drafter_search
{
	dd_string target;
	dd_string found;
} app_drafter_search;

static bool app_visit_drafter(void* ctx, dd_string path, dd_string name)
{
	app_drafter_search* s = (app_drafter_search*)ctx;
	if (!app_drafter_fits(name, s->target))
	{
		return true;
	}
	s->found = path;
	return false;
}

dd_status app_find_drafter_in(dd_view_string folders, dd_string model_name, dd_arena* arena, dd_string* out)
{
	app_drafter_search s;
	s.target = model_name;
	s.found = dd_string_make(NULL, 0);
	*out = s.found;
	for (size_t f = 0; f < folders.len; ++f)
	{
		if (!app_is_folder(folders.p[f]))
		{
			continue;
		}
		const dd_status status = app_walk(folders.p[f], arena, app_visit_drafter, &s);
		if (status != DD_OK)
		{
			return status;
		}
		if (s.found.len != 0)
		{
			*out = s.found;
			return DD_OK;
		}
	}
	return DD_OK;
}

void app_find_drafter(app_state* a, dd_string model_path, app_path* out)
{
	dd_string folders[1 + APP_MODEL_FOLDERS];
	dd_string found = dd_string_make(NULL, 0);
	const dd_arena_mark mark = dd_arena_save(&a->scratch);
	const dd_string beside = sys_path_folder(model_path);
	folders[0] = beside.len != 0 ? beside : (dd_string)DD_STR(".");
	const size_t n = 1 + app_model_folders(a, &a->scratch, (dd_slice_string){folders + 1, APP_MODEL_FOLDERS});
	if (app_find_drafter_in((dd_view_string){folders, n}, sys_path_file_name(model_path), &a->scratch, &found) !=
	        DD_OK ||
	    !app_path_set(out, found))
	{
		(void)app_path_set(out, dd_string_make(NULL, 0));
	}
	dd_arena_restore(&a->scratch, mark);
}

/* Where downloads go: ./models when that folder exists, else ~/models, or ./models without a home folder. */
static dd_status app_download_folder(const app_state* a, dd_arena* arena, dd_string* out)
{
	const dd_string models = (dd_string)DD_STR("models");
	const dd_string home = app_path_text(&a->home);
	if (app_is_folder(models) || home.len == 0)
	{
		*out = models;
		return DD_OK;
	}
	return app_path_join(home, models, arena, out);
}

/* path as the user is shown it: absolute, with the home folder as "~". */
static dd_string app_shown_path(const app_state* a, dd_string path, dd_arena* arena)
{
	dd_string absolute = path;
	(void)app_path_absolute(path, arena, &absolute);
	return app_path_tidy(app_path_text(&a->home), absolute, arena);
}

/* ---- Menus ------------------------------------------------------------------------------------------------------ */

/* Reads a menu choice: a number in [1, count], an empty line for fallback, or one of letters, given as its negated
 * code; 0 at the end of input. */
static int32_t app_read_choice(app_ui* ui, const char* prompt, int32_t count, int32_t fallback, const char* letters)
{
	for (;;)
	{
		dd_string line = dd_string_make(NULL, 0);
		int64_t number = 0;
		char text[128];
		app_err_cstr(ui, prompt);
		if (!app_read_line(ui, &line))
		{
			return 0;
		}
		const dd_string s = app_trim(line);
		if (s.len == 0)
		{
			return fallback;
		}
		if (s.len == 1)
		{
			const uint8_t letter = (uint8_t)(s.p[0] | 0x20);
			if (letter != 0 && strchr(letters, letter) != NULL)
			{
				return -(int32_t)letter;
			}
		}
		if (app_parse_i64(s, &number) && number >= 1 && number <= count)
		{
			return (int32_t)number;
		}
		(void)snprintf(text, sizeof text, "Please type a number from 1 to %" PRId32 "%s.\n", count,
		               letters[0] != '\0' ? ", or a letter shown" : "");
		app_err_cstr(ui, text);
	}
}

/* ---- Downloading ------------------------------------------------------------------------------------------------ */

/* What the progress bar of a download shows beside the bar: bytes so far, the rate and the time left. */
typedef struct app_download_meter
{
	app_progress* bar;
	const app_interrupt* interrupt;
	uint64_t start_ns;
	uint64_t start_bytes;
	bool started;
} app_download_meter;

static bool app_on_download_progress(void* ctx, uint64_t done, uint64_t total)
{
	app_download_meter* m = (app_download_meter*)ctx;
	char detail[160];
	if (app_interrupted(m->interrupt))
	{
		return false;
	}
	const uint64_t now = sys_monotonic_ns();
	if (!m->started)
	{
		m->started = true;
		m->start_ns = now;
		m->start_bytes = done;
	}
	const double secs = (double)(now - m->start_ns) / 1e9;
	const double rate = secs > 0.5 && done > m->start_bytes ? (double)(done - m->start_bytes) / secs : 0.0;
	const app_short_text got = app_format_bytes(done);
	const app_short_text all = app_format_bytes(total);
	(void)snprintf(detail, sizeof detail, "%s / %s", got.text, total != 0 ? all.text : "?");
	if (rate > 0.0)
	{
		const app_short_text speed = app_format_bytes((uint64_t)rate);
		size_t at = strlen(detail);
		(void)snprintf(detail + at, sizeof detail - at, "  %s/s", speed.text);
		if (total > done)
		{
			const app_short_text left = app_format_duration((double)(total - done) / rate);
			at = strlen(detail);
			(void)snprintf(detail + at, sizeof detail - at, "  %s left", left.text);
		}
	}
	app_progress_update(m->bar, total != 0 ? (double)done / (double)total : 0.0, detail);
	return true;
}

/* Checks the file at path against e: its size, its SHA-256 and the GGUF magic. The file is held open throughout,
 * letting others only read it, so that on Windows it cannot be written, replaced or deleted between the checks: they
 * all see one file, and it is the one at path when this returns. (POSIX does not enforce sharing.) */
static dd_status app_check_catalog_file(dd_string path, const app_catalog_entry* e, dd_error* error)
{
	sys_open_mode mode;
	sys_file guard;
	uint64_t size = 0;
	memset(&mode, 0, sizeof mode);
	memset(&guard, 0, sizeof guard);
	mode.access = SYS_ACCESS_READ;
	mode.disposition = SYS_OPEN_EXISTING;
	mode.share = SYS_SHARE_READ;
	dd_status status = sys_file_open(path, mode, &guard, error);
	if (status != DD_OK)
	{
		return status;
	}
	status = sys_file_size(&guard, &size, error);
	if (status == DD_OK && size != e->bytes)
	{
		status = DD_MALFORMED;
		(void)snprintf(error->text, sizeof error->text, "expected %" PRIu64 " bytes", e->bytes);
	}
	if (status == DD_OK)
	{
		status = web_file_verify_sha256(path, e->sha256, error);
	}
	if (status == DD_OK)
	{
		uint8_t magic[4];
		size_t got = 0;
		status = sys_file_read_at(&guard, 0, dd_slice_u8_make(magic, sizeof magic), &got, error);
		if (status == DD_OK && (got != sizeof magic || memcmp(magic, "GGUF", sizeof magic) != 0))
		{
			status = DD_MALFORMED;
			(void)snprintf(error->text, sizeof error->text, "not a GGUF file");
		}
	}
	sys_file_close(&guard);
	return status;
}

static void app_catalog_file_error(app_ui* ui, dd_string path, dd_status status, const dd_error* error)
{
	app_message message;
	(void)snprintf(message.text, sizeof message.text, "cannot use '%.*s': %s", app_len(path), app_ptr(path),
	               app_error_words(status, error));
	app_error(ui, message.text);
}

/* Downloads e to the download folder, its working paths in scratch; asks first unless yes. */
static bool app_download_model_in(app_state* a, const app_catalog_entry* e, bool yes, app_path* out)
{
	app_ui* ui = &a->ui;
	app_message message;
	app_message why;
	dd_string folder = dd_string_make(NULL, 0);
	dd_string path = dd_string_make(NULL, 0);
	dd_string part = dd_string_make(NULL, 0);
	dd_error error = {0};
	const app_short_text size = app_format_bytes(e->bytes);
	if (app_download_folder(a, &a->scratch, &folder) != DD_OK ||
	    app_path_join(folder, e->file, &a->scratch, &path) != DD_OK)
	{
		app_error(ui, "no memory for the download's paths");
		return false;
	}
	if (app_is_file(path))
	{
		const dd_status checked = app_check_catalog_file(path, e, &error);
		if (checked == DD_OK)
		{
			return app_path_set(out, path);
		}
		app_catalog_file_error(ui, path, checked, &error);
		if (checked != DD_MALFORMED)
		{
			return false;
		}
	}

	if (!yes)
	{
		if (!ui->in_tty)
		{
			(void)snprintf(message.text, sizeof message.text,
			               "%.*s is not downloaded; run llmcpu --download %.*s, or add --yes", app_len(e->name),
			               app_ptr(e->name), app_len(e->name), app_ptr(e->name));
			app_error(ui, message.text);
			return false;
		}
		const dd_string shown = app_shown_path(a, folder, &a->scratch);
		(void)snprintf(message.text, sizeof message.text, "Download %.*s (%s) to %.*s?", app_len(e->file),
		               app_ptr(e->file), size.text, app_len(shown), app_ptr(shown));
		if (!app_confirm(ui, message.text, true))
		{
			return false;
		}
	}

	memset(&error, 0, sizeof error);
	const dd_status made = sys_dir_create_chain(folder, &error);
	if (made != DD_OK)
	{
		(void)snprintf(message.text, sizeof message.text, "cannot create '%.*s': %s", app_len(folder), app_ptr(folder),
		               app_error_words(made, &error));
		app_error(ui, message.text);
		return false;
	}

	/* The download is written beside its file, as path + ".part", and renamed onto it once it is whole. */
	uint8_t* staged = (uint8_t*)dd_arena_alloc_uninit(&a->scratch, path.len + 6, 1);
	if (staged == NULL)
	{
		app_error(ui, "no memory for the download's paths");
		return false;
	}
	memcpy(staged, path.p, path.len);
	memcpy(staged + path.len, ".part", 6);
	part = dd_string_make(staged, path.len + 5);
	/* A whole staged file is published as it stands; a short one is resumed first. The check runs on the published file,
	 * at path, after the rename: checking the staged file and then renaming it would let another writer change the
	 * bytes between the two, and publish them as checked. A published file that fails the check is deleted, and a
	 * staged file left by an earlier run is then downloaded once more from the start. */
	for (int attempt = 0; attempt < 2; ++attempt)
	{
		app_progress bar;
		const bool download = app_file_size(part) != e->bytes;
		if (download)
		{
			app_download_meter meter;
			memset(&meter, 0, sizeof meter);
			app_progress_begin(&bar, ui, "Downloading ", e->file);
			meter.bar = &bar;
			meter.interrupt = &a->interrupt;
			const dd_progress progress = {app_on_download_progress, &meter};
			app_interrupt_begin(&a->interrupt, NULL); /* Ctrl-C stops the download instead of ending llmcpu */
			const dd_status status = app_download(a, e->url, part, e->bytes, &progress, &why);
			app_interrupt_end(&a->interrupt);
			if (status != DD_OK)
			{
				app_progress_finish(&bar, "stopped");
				if (status == DD_CANCELLED)
				{
					app_info(ui, "Download stopped. Run the same command again to resume it.");
				}
				else
				{
					const dd_string reason = dd_string_cstr(why.text);
					(void)snprintf(message.text, sizeof message.text, "%.*s. Run the same command again to resume.",
					               app_len(reason), app_ptr(reason));
					app_error(ui, message.text);
				}
				return false;
			}
		}
		memset(&error, 0, sizeof error);
		const dd_status replaced = app_replace_file(part, path, &error);
		if (replaced != DD_OK)
		{
			if (download)
			{
				app_progress_finish(&bar, "not saved");
			}
			(void)snprintf(message.text, sizeof message.text, "cannot replace '%.*s': %s", app_len(path), app_ptr(path),
			               app_error_words(replaced, &error));
			app_error(ui, message.text);
			return false;
		}
		memset(&error, 0, sizeof error);
		const dd_status checked = app_check_catalog_file(path, e, &error);
		if (download)
		{
			app_progress_finish(&bar, checked == DD_OK ? "done" : "verification failed");
		}
		if (checked == DD_OK)
		{
			const dd_string shown = app_shown_path(a, path, &a->scratch);
			(void)snprintf(message.text, sizeof message.text, "Saved %.*s", app_len(shown), app_ptr(shown));
			app_info(ui, message.text);
			return app_path_set(out, path);
		}
		app_catalog_file_error(ui, path, checked, &error);
		if (checked != DD_MALFORMED)
		{
			return false; /* the file stays, unverified, and is checked again before it is used */
		}
		dd_error delete_error = {0};
		if (sys_path_delete(path, &delete_error) != DD_OK)
		{
			(void)snprintf(message.text, sizeof message.text, "cannot delete '%.*s': %s", app_len(path), app_ptr(path),
			               app_error_words(DD_IO, &delete_error));
			app_error(ui, message.text);
			return false;
		}
		if (download)
		{
			return false;
		}
		app_info(ui, "Restarting the staged download.");
	}
	return false;
}

/* Downloads e, as app_download_model_in does, giving its scratch back. */
bool app_download_model(app_state* a, const app_catalog_entry* e, bool yes, app_path* out)
{
	const dd_arena_mark mark = dd_arena_save(&a->scratch);
	const bool ok = app_download_model_in(a, e, yes, out);
	dd_arena_restore(&a->scratch, mark);
	return ok;
}

/* Offers the catalogue, without the drafters, which cannot run on their own. With yes, takes the recommended model. */
static bool app_choose_download(app_state* a, bool yes, app_path* out)
{
	app_ui* ui = &a->ui;
	const app_catalog all = app_model_catalog();
	char line[1024];
	if (yes)
	{
		return app_download_model(a, &all.p[0], true, out);
	}
	app_err_cstr(ui, "\nModels llmcpu can download:\n");
	size_t shown = 0;
	for (size_t i = 0; i < all.len; ++i)
	{
		if (app_is_drafter_file(all.p[i].file))
		{
			continue;
		}
		const app_short_text size = app_format_bytes(all.p[i].bytes);
		++shown;
		(void)snprintf(line, sizeof line, "  %zu) %-34.*s %8s  %s%.*s%s\n", shown, app_len(all.p[i].file),
		               app_ptr(all.p[i].file), size.text, app_dim(ui), app_len(all.p[i].description),
		               app_ptr(all.p[i].description), app_reset(ui));
		app_err_cstr(ui, line);
	}
	{
		app_message message;
		dd_string folder = (dd_string)DD_STR("models");
		const dd_arena_mark mark = dd_arena_save(&a->scratch);
		(void)app_download_folder(a, &a->scratch, &folder);
		const dd_string where = app_shown_path(a, folder, &a->scratch);
		(void)snprintf(message.text, sizeof message.text, "Downloads are saved to %.*s.\n", app_len(where),
		               app_ptr(where));
		app_err_cstr(ui, message.text);
		dd_arena_restore(&a->scratch, mark);
	}
	const int32_t choice = app_read_choice(ui, "Choose a model [1], or q to quit: ", (int32_t)shown, 1, "q");
	if (choice <= 0)
	{
		return false;
	}
	size_t k = 0;
	for (size_t i = 0; i < all.len; ++i)
	{
		if (!app_is_drafter_file(all.p[i].file) && ++k == (size_t)choice)
		{
			return app_download_model(a, &all.p[i], true, out);
		}
	}
	return false;
}

/* ---- Choosing the model ----------------------------------------------------------------------------------------- */

/* A catalogue model already among the models found, whole: false when it is not. */
static bool app_find_downloaded(app_state* a, const app_catalog_entry* e, app_path* out)
{
	dd_view_string models = {NULL, 0};
	bool found = false;
	const dd_arena_mark mark = dd_arena_save(&a->scratch);
	if (app_find_models(a, &a->scratch, &models) == DD_OK)
	{
		for (size_t i = 0; i < models.len && !found; ++i)
		{
			if (dd_string_eq(sys_path_file_name(models.p[i]), e->file))
			{
				dd_error error = {0};
				const dd_status checked = app_check_catalog_file(models.p[i], e, &error);
				if (checked == DD_OK)
				{
					found = app_path_set(out, models.p[i]);
				}
				else
				{
					app_catalog_file_error(&a->ui, models.p[i], checked, &error);
				}
			}
		}
	}
	dd_arena_restore(&a->scratch, mark);
	return found;
}

/* The models found, as a menu; the one chosen into out, or the catalogue when "d" is typed. */
static bool app_choose_model(app_state* a, dd_view_string models, app_path* out)
{
	app_ui* ui = &a->ui;
	app_message line;
	app_err_cstr(ui, "Models found:\n");
	for (size_t i = 0; i < models.len; ++i)
	{
		const app_short_text size = app_format_bytes(app_file_size(models.p[i]));
		const dd_string name = sys_path_file_name(models.p[i]);
		const dd_string folder = app_path_tidy(app_path_text(&a->home), sys_path_folder(models.p[i]), &a->scratch);
		(void)snprintf(line.text, sizeof line.text, "  %zu) %-40.*s %8s  %s%.*s%s\n", i + 1, app_len(name),
		               app_ptr(name), size.text, app_dim(ui), app_len(folder), app_ptr(folder), app_reset(ui));
		app_err_cstr(ui, line.text);
	}
	app_err_cstr(ui, "  d) download another model\n");
	const int32_t choice = app_read_choice(ui, "Choose a model [1]: ", (int32_t)models.len, 1, "dq");
	if (choice == -(int32_t)'d')
	{
		return app_choose_download(a, false, out);
	}
	if (choice <= 0)
	{
		return false;
	}
	return app_path_set(out, models.p[choice - 1]);
}

static bool app_resolve_found(app_state* a, bool yes, app_path* out)
{
	app_ui* ui = &a->ui;
	dd_view_string models = {NULL, 0};
	char text[256];
	if (app_find_models(a, &a->scratch, &models) != DD_OK)
	{
		app_error(ui, "no memory to list the models");
		return false;
	}
	if (models.len == 0)
	{
		app_info(ui, "No models found in ./models, ~/.lmstudio/models or ~/models.");
		if (!ui->in_tty && !yes)
		{
			app_error(ui, "pass -m FILE, or run llmcpu --download to fetch a model");
			return false;
		}
		return app_choose_download(a, yes, out);
	}
	if (models.len == 1)
	{
		return app_path_set(out, models.p[0]);
	}
	if (!ui->in_tty)
	{
		(void)snprintf(text, sizeof text, "%zu models found; choose one with -m FILE (llmcpu --list-models shows them)",
		               models.len);
		app_error(ui, text);
		return false;
	}
	return app_choose_model(a, models, out);
}

bool app_resolve_model(app_state* a, dd_string requested, bool yes, app_path* out)
{
	if (requested.len == 0)
	{
		const dd_arena_mark mark = dd_arena_save(&a->scratch);
		const bool ok = app_resolve_found(a, yes, out);
		dd_arena_restore(&a->scratch, mark);
		return ok;
	}
	if (app_is_file(requested))
	{
		if (!app_path_set(out, requested))
		{
			app_error(&a->ui, "the model's path is too long");
			return false;
		}
		return true;
	}
	const app_catalog_entry* e = app_find_catalog_entry(requested);
	if (e != NULL)
	{
		return app_find_downloaded(a, e, out) || app_download_model(a, e, yes, out);
	}
	app_message message;
	(void)snprintf(message.text, sizeof message.text,
	               "there is no model file '%.*s'. Run llmcpu --download to see the models llmcpu can fetch.",
	               app_len(requested), app_ptr(requested));
	app_error(&a->ui, message.text);
	return false;
}

/* ---- The modes -------------------------------------------------------------------------------------------------- */

int app_run_list_models(app_state* a)
{
	app_ui* ui = &a->ui;
	dd_view_string models = {NULL, 0};
	int rc = 0;
	const dd_arena_mark mark = dd_arena_save(&a->scratch);
	if (app_find_models(a, &a->scratch, &models) != DD_OK)
	{
		app_error(ui, "no memory to list the models");
		rc = 1;
	}
	else if (models.len == 0)
	{
		app_info(ui,
		         "No models found in ./models, ~/.lmstudio/models or ~/models. Run llmcpu --download to fetch one.");
		rc = 1;
	}
	for (size_t i = 0; rc == 0 && i < models.len; ++i)
	{
		char size[48];
		(void)snprintf(size, sizeof size, "%8s  ", app_format_bytes(app_file_size(models.p[i])).text);
		app_out_cstr(ui, size);
		app_out(ui, models.p[i]);
		app_out_cstr(ui, "\n");
	}
	dd_arena_restore(&a->scratch, mark);
	return rc;
}

int app_run_download(app_state* a, dd_string name, bool yes)
{
	app_ui* ui = &a->ui;
	app_path* path = &a->model_path;
	bool ok = false;
	if (name.len == 0)
	{
		ok = app_choose_download(a, yes, path);
	}
	else
	{
		const app_catalog_entry* e = app_find_catalog_entry(name);
		if (e == NULL)
		{
			app_message message;
			const app_catalog all = app_model_catalog();
			(void)snprintf(message.text, sizeof message.text,
			               "llmcpu does not know a model called '%.*s'. These are the ones it can download:",
			               app_len(name), app_ptr(name));
			app_error(ui, message.text);
			for (size_t i = 0; i < all.len; ++i)
			{
				char line[512];
				(void)snprintf(line, sizeof line, "  %-18.*s %.*s", app_len(all.p[i].name), app_ptr(all.p[i].name),
				               app_len(all.p[i].description), app_ptr(all.p[i].description));
				app_info(ui, line);
			}
			return 1;
		}
		ok = app_download_model(a, e, yes, path);
	}
	if (!ok || path->len == 0)
	{
		return 1;
	}
	app_out(ui, app_path_text(path));
	app_out_cstr(ui, "\n");
	return 0;
}
