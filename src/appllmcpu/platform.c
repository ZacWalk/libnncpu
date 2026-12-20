/* platform.c - Ctrl-C, paths, files and the environment on libdesktop's sys; see platform.h. */

#include "platform.h"

#include "native.h"

#include "libdesktop/sys/atomic.h"
#include "libdesktop/sys/file.h"
#include "libdesktop/sys/listing.h"
#include "libdesktop/sys/path.h"
#include "libdesktop/sys/system.h"

#include <stdio.h>
#include <string.h>

/* ---- Ctrl-C ----------------------------------------------------------------------------------------------------- */

void app_interrupt_begin(app_interrupt* in, llmcpu_session* session)
{
	sys_atomic_store_u32(&in->count, 0);
	sys_atomic_store_u32(&in->cancel.requested, 0);
	sys_atomic_store_uptr(&in->session, (uintptr_t)session);
	(void)sys_atomic_add_u32(&in->scopes, 1);
}

void app_interrupt_end(app_interrupt* in)
{
	(void)sys_atomic_add_u32(&in->scopes, UINT32_MAX);
	sys_atomic_store_uptr(&in->session, 0);
	/* A press counts itself in before it reads the session, so one that read it before it was cleared is waited for. */
	while (sys_atomic_load_u32(&in->in_flight) != 0)
	{
		sys_cpu_pause();
	}
}

bool app_interrupted(const app_interrupt* in)
{
	return sys_atomic_load_u32(&in->count) > 0;
}

bool app_interrupt_raise(app_interrupt* in)
{
	bool took = false;
	(void)sys_atomic_add_u32(&in->in_flight, 1);
	if (sys_atomic_load_u32(&in->scopes) != 0 && sys_atomic_add_u32(&in->count, 1) == 0)
	{
		const uintptr_t session = sys_atomic_load_uptr(&in->session);
		if (session != 0)
		{
			llmcpu_session_cancel((llmcpu_session*)session);
		}
		sys_cancel_request(&in->cancel);
		took = true;
	}
	(void)sys_atomic_add_u32(&in->in_flight, UINT32_MAX);
	return took;
}

/* ---- Paths ------------------------------------------------------------------------------------------------------ */

dd_string app_path_text(const app_path* path)
{
	return dd_string_make(path->text, path->len);
}

bool app_path_set(app_path* path, dd_string text)
{
	if (text.len >= sizeof path->text)
	{
		path->len = 0;
		path->text[0] = 0;
		return false;
	}
	if (text.len != 0)
	{
		memmove(path->text, text.p, text.len);
	}
	path->text[text.len] = 0;
	path->len = text.len;
	return true;
}

dd_status app_path_join(dd_string folder, dd_string name, dd_arena* arena, dd_string* out)
{
	const bool separate = folder.len != 0 && !app_native_is_separator(folder.p[folder.len - 1]);
	size_t len = 0;
	size_t bytes = 0;
	if (!dd_add_size(folder.len, separate ? (size_t)1 : (size_t)0, &len) || !dd_add_size(len, name.len, &len) ||
	    !dd_add_size(len, 1, &bytes))
	{
		return DD_TOO_LARGE;
	}
	uint8_t* p = (uint8_t*)dd_arena_alloc_uninit(arena, bytes, 1);
	if (p == NULL)
	{
		return DD_NO_MEMORY;
	}
	size_t at = 0;
	if (folder.len != 0)
	{
		memcpy(p, folder.p, folder.len);
		at = folder.len;
	}
	if (separate)
	{
		p[at++] = app_native_separator();
	}
	if (name.len != 0)
	{
		memcpy(p + at, name.p, name.len);
	}
	p[len] = 0;
	*out = dd_string_make(p, len);
	return DD_OK;
}

dd_status app_path_absolute(dd_string path, dd_arena* arena, dd_string* out)
{
	uint8_t storage[APP_PATH_BYTES];
	dd_string current = dd_string_make(NULL, 0);
	if (app_native_is_absolute(path) ||
	    sys_folder_path(SYS_FOLDER_CURRENT, dd_slice_u8_make(storage, sizeof storage), &current, NULL) != DD_OK)
	{
		*out = path;
		return DD_OK;
	}
	return app_path_join(current, path, arena, out);
}

dd_string app_path_tidy(dd_string home, dd_string path, dd_arena* arena)
{
	if (home.len == 0 || path.len <= home.len || memcmp(path.p, home.p, home.len) != 0 ||
	    (path.p[home.len] != '/' && path.p[home.len] != '\\'))
	{
		return path;
	}
	const size_t rest = path.len - home.len;
	uint8_t* p = (uint8_t*)dd_arena_alloc_uninit(arena, rest + 2, 1);
	if (p == NULL)
	{
		return path;
	}
	p[0] = '~';
	memcpy(p + 1, path.p + home.len, rest);
	p[rest + 1] = 0;
	return dd_string_make(p, rest + 1);
}

void app_home_folder(app_path* out)
{
	dd_string home = dd_string_make(NULL, 0);
	if (sys_folder_path(SYS_FOLDER_HOME, dd_slice_u8_make(out->text, sizeof out->text), &home, NULL) != DD_OK)
	{
		out->len = 0;
		out->text[0] = 0;
		return;
	}
	out->len = home.len;
}

/* ---- Files ------------------------------------------------------------------------------------------------------ */

/* Opens path to read, letting others read, write and delete it meanwhile. */
static dd_status app_open_to_read(dd_string path, sys_file* file, dd_error* error)
{
	sys_open_mode mode;
	memset(&mode, 0, sizeof mode);
	mode.access = SYS_ACCESS_READ;
	mode.disposition = SYS_OPEN_EXISTING;
	mode.share = SYS_SHARE_ALL;
	return sys_file_open(path, mode, file, error);
}

uint64_t app_file_size(dd_string path)
{
	sys_file file;
	uint64_t size = 0;
	memset(&file, 0, sizeof file);
	if (app_open_to_read(path, &file, NULL) != DD_OK)
	{
		return 0;
	}
	if (sys_file_size(&file, &size, NULL) != DD_OK)
	{
		size = 0;
	}
	sys_file_close(&file);
	return size;
}

/* Check the target's kind without opening it for data; a link may reach a special file. */
static bool app_link_reaches_file(dd_string path)
{
	uint8_t storage[APP_PATH_BYTES];
	dd_string target = dd_string_make(NULL, 0);
	sys_file_info info;
	return sys_path_canonical(path, dd_slice_u8_make(storage, sizeof storage), &target, NULL) == DD_OK &&
	       sys_path_info(target, &info, NULL) == DD_OK && info.kind == SYS_KIND_FILE;
}

bool app_is_file(dd_string path)
{
	sys_file_info info;
	memset(&info, 0, sizeof info);
	if (path.len == 0 || sys_path_info(path, &info, NULL) != DD_OK)
	{
		return false;
	}
	switch (info.kind)
	{
	case SYS_KIND_FILE: return true;
	case SYS_KIND_LINK: return app_link_reaches_file(path);
	case SYS_KIND_DIRECTORY:
	case SYS_KIND_OTHER: return false;
	}
	return false;
}

bool app_is_folder(dd_string path)
{
	sys_file_info info;
	memset(&info, 0, sizeof info);
	if (path.len == 0 || sys_path_info(path, &info, NULL) != DD_OK)
	{
		return false;
	}
	switch (info.kind)
	{
	case SYS_KIND_DIRECTORY: return true;
	case SYS_KIND_LINK:
	{
		/* A link reaches a folder when the folder lists through it. */
		sys_dir_iter it;
		memset(&it, 0, sizeof it);
		if (sys_dir_open(path, &it, NULL) != DD_OK)
		{
			return false;
		}
		sys_dir_close(&it);
		return true;
	}
	case SYS_KIND_FILE:
	case SYS_KIND_OTHER: return false;
	}
	return false;
}

bool app_is_gguf(dd_string path)
{
	sys_file file;
	uint8_t magic[4];
	size_t got = 0;
	memset(&file, 0, sizeof file);
	if (app_open_to_read(path, &file, NULL) != DD_OK)
	{
		return false;
	}
	const dd_status status = sys_file_read_at(&file, 0, dd_slice_u8_make(magic, sizeof magic), &got, NULL);
	sys_file_close(&file);
	return status == DD_OK && got == sizeof magic && memcmp(magic, "GGUF", sizeof magic) == 0;
}

dd_status app_map_file(dd_string path, sys_mapping* out, app_message* why)
{
	sys_open_mode mode;
	sys_file file;
	dd_error error;
	uint64_t size = 0;
	memset(out, 0, sizeof *out);
	memset(&mode, 0, sizeof mode);
	memset(&file, 0, sizeof file);
	memset(&error, 0, sizeof error);
	mode.access = SYS_ACCESS_READ;
	mode.disposition = SYS_OPEN_EXISTING;
	mode.share = SYS_SHARE_READ;
	dd_status status = sys_file_open(path, mode, &file, &error);
	if (status != DD_OK)
	{
		(void)snprintf(why->text, sizeof why->text, "cannot open '%.*s': %s", app_len(path), app_ptr(path),
		               app_error_words(status, &error));
		return status;
	}
	status = sys_file_size(&file, &size, &error);
	if (status != DD_OK)
	{
		(void)snprintf(why->text, sizeof why->text, "cannot size '%.*s': %s", app_len(path), app_ptr(path),
		               app_error_words(status, &error));
		sys_file_close(&file);
		return status;
	}
	if (size == 0)
	{
		(void)snprintf(why->text, sizeof why->text, "'%.*s' is empty", app_len(path), app_ptr(path));
		sys_file_close(&file);
		return DD_INVALID_ARGUMENT;
	}
	status = sys_map_file(&file, 0, 0, out, &error);
	sys_file_close(&file);
	if (status != DD_OK)
	{
		memset(out, 0, sizeof *out);
		(void)snprintf(why->text, sizeof why->text, "cannot map '%.*s': %s", app_len(path), app_ptr(path),
		               app_error_words(status, &error));
		return status;
	}
	return DD_OK;
}

dd_status app_replace_file(dd_string source, dd_string destination, dd_error* error)
{
	return sys_path_replace(source, destination, error);
}

bool app_env_is_set(dd_string name)
{
	uint8_t probe[64];
	dd_string value = dd_string_make(NULL, 0);
	/* A value too long for the probe still counts as set. */
	const dd_status status = sys_env_get(name, dd_slice_u8_make(probe, sizeof probe), &value, NULL, NULL);
	return status == DD_OK || status == DD_TOO_SMALL;
}
