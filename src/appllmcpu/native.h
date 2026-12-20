/* native.h - what the app takes from the system beside libdesktop's sys, which provides no call for it: ANSI colour on
 * the console, the debug CRT's reports, and how the system spells a path. native_win.c holds Windows' and
 * native_posix.c the rest; CMake builds the one for the platform. */

#ifndef APP_NATIVE_H
#define APP_NATIVE_H

#include "dd.h"

#include <stdbool.h>
#include <stdint.h>

/* Whether standard output and error can show ANSI colour. Windows asks the console to read the sequences on both and
 * answers whether output took them; POSIX answers whether $TERM names a terminal other than "dumb". The caller also
 * checks that standard output is a terminal and that NO_COLOR is unset. */
bool app_native_color_capable(void);

/* In an MSVC debug build, asserts and aborts are reported on standard error rather than in a dialog. Elsewhere it does
 * nothing. */
void app_native_init_crash_handlers(void);

/* The separator the system writes between a folder and a name: '\' on Windows, '/' elsewhere. */
uint8_t app_native_separator(void);

/* Whether c ends a folder's name in a path: '/', and on Windows '\' as well. */
bool app_native_is_separator(uint8_t c);

/* Whether path names its place without the current folder: from a root ("/"), and on Windows from a drive ("C:\") or a
 * share ("\\server") as well. */
bool app_native_is_absolute(dd_string path);

#endif
