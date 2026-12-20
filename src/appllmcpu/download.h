/* download.h - a model fetched over HTTPS by libdesktop's web client: into a .part file, resumed where an earlier
 * attempt stopped, with progress, and stopped by Ctrl-C. */

#ifndef APP_DOWNLOAD_H
#define APP_DOWNLOAD_H

#include "dd.h"
#include "ui.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct app_state;

/* Fetches url into the file at dest, following redirects. When dest already holds the start of the file, the rest is
 * asked for only if dest is smaller than total; a full or oversized stage is restarted. A 206 must match the
 * requested range; a 200 restarts from byte zero. total is the pinned file size.
 * progress, which may be null, hears the bytes dest holds of the total about ten times a second on the calling
 * thread; false from it stops the download, as Ctrl-C does:
 * DD_CANCELLED, with what arrived kept for the next attempt. Any other failure answers its status, with why saying what
 * happened. */
dd_status app_download(struct app_state* a, dd_string url, dd_string dest, uint64_t total, const dd_progress* progress,
                       app_message* why);

#endif
