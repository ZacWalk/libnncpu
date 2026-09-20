/* native_win.c - native.h on Windows: ANSI colour asked of the console, the debug CRT's reports on standard error, and
 * Windows' path rules. FENCED: the app's one reach into Windows beside libdesktop's sys; CMake builds it on Windows,
 * with WIN32_LEAN_AND_MEAN, and native_posix.c elsewhere. */

#include "native.h"

#include <windows.h>

#if defined(_MSC_VER) && defined(_DEBUG)
#include <crtdbg.h>
#include <stdlib.h>
#endif

/* Turns on the console's reading of ANSI sequences for one standard stream; false where it is not a console that
 * takes them. */
static bool app_native_enable_vt(DWORD which)
{
	const HANDLE handle = GetStdHandle(which);
	DWORD mode = 0;
	if (GetConsoleMode(handle, &mode) == 0)
	{
		return false;
	}
	return SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
}

bool app_native_color_capable(void)
{
	const bool output = app_native_enable_vt(STD_OUTPUT_HANDLE);
	(void)app_native_enable_vt(STD_ERROR_HANDLE);
	return output;
}

void app_native_init_crash_handlers(void)
{
#if defined(_MSC_VER) && defined(_DEBUG)
	(void)_set_error_mode(_OUT_TO_STDERR);
	(void)_set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
	(void)_CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
	(void)_CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
#endif
}

uint8_t app_native_separator(void)
{
	return (uint8_t)'\\';
}

bool app_native_is_separator(uint8_t c)
{
	return c == '/' || c == '\\';
}

bool app_native_is_absolute(dd_string path)
{
	if (path.len >= 1 && app_native_is_separator(path.p[0]))
	{
		/* A share ("\\server"), or the root of the current drive, which the app takes as it is. */
		return true;
	}
	const bool drive = path.len >= 3 &&
	                   ((path.p[0] >= 'A' && path.p[0] <= 'Z') || (path.p[0] >= 'a' && path.p[0] <= 'z'));
	return drive && path.p[1] == ':' && app_native_is_separator(path.p[2]);
}
