/* native_posix.c - native.h on Linux: colour where $TERM names a terminal, no debug CRT to quiet, and POSIX path rules.
 * FENCED: CMake builds it everywhere but Windows, where native_win.c stands in. */

#include "native.h"

#include "libdesktop/sys/system.h"

bool app_native_color_capable(void)
{
	uint8_t storage[256];
	dd_string term = dd_string_make(NULL, 0);
	const dd_status status = sys_env_get((dd_string)DD_STR("TERM"), dd_slice_u8_make(storage, sizeof storage), &term,
	                                     NULL, NULL);
	/* A value too long for the storage is set, and is not "dumb". */
	if (status == DD_TOO_SMALL)
	{
		return true;
	}
	return status == DD_OK && !dd_string_eq(term, (dd_string)DD_STR("dumb"));
}

void app_native_init_crash_handlers(void)
{
}

uint8_t app_native_separator(void)
{
	return (uint8_t)'/';
}

bool app_native_is_separator(uint8_t c)
{
	return c == '/';
}

bool app_native_is_absolute(dd_string path)
{
	return path.len >= 1 && path.p[0] == '/';
}
