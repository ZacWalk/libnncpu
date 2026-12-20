/* example_host.h - what the examples on libllmcpu and mlp share: the application's allocator, files mapped whole, text
 * and errors printed, a clock, and the executable memory llmcpu's host table hands out.
 *
 * The examples are applications, so these files call the C library and the system that the libraries never do:
 * example_alloc.c is the one file that calls malloc and free; example_host.c holds the stdio helpers; the fenced
 * example_host_win.c and example_host_posix.c, one of which CMake builds, map files and hold the clock and executable
 * memory.
 */

#ifndef EXAMPLE_HOST_H
#define EXAMPLE_HOST_H

#include "dd.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* The application's allocator, over malloc and free: static, valid for the whole run. */
const dd_allocator* example_allocator(void);

/* A file mapped read-only, whole: its bytes, and what the system needs to unmap them. */
typedef struct example_mapping
{
	dd_view_u8 bytes;
	void* base; /* the mapping's address, as the system gave it */
	void* file; /* Windows: the file's handle and its mapping's; unused elsewhere */
	void* section;
} example_mapping;

/* Maps the file at path; false, with the reason printed to stderr, when it cannot be opened or mapped, or is empty.
 * The bytes stay valid until example_unmap(). */
bool example_map(const char* path, example_mapping* out);
void example_unmap(example_mapping* mapping);

/* Writes text to out as it is. */
void example_write(FILE* out, dd_string text);

/* Prints "error: what: STATUS: TEXT" and a newline to stderr, for a call that returned status, with the text the call
 * left in error (zeroed before it) when it filled it in for that status. */
void example_print_error(const char* what, dd_status status, const dd_error* error);

/* A monotonic clock in nanoseconds from a fixed point; ctx is unused, so it fits a host table's clock. */
uint64_t example_monotonic_ns(void* ctx);

/* Executable memory, as llmcpu_host asks for it: read-write pages, sealed read-execute, freed whole. ctx is unused. */
dd_slice_u8 example_exec_alloc(void* ctx, size_t bytes);
bool example_exec_seal(void* ctx, dd_slice_u8 code);
void example_exec_free(void* ctx, dd_slice_u8 code);
void example_exec_flush(void* ctx, dd_view_u8 code);

#endif
