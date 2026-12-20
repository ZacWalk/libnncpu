/* example_host.c - the examples' text output: what they print, and how they report a call that failed. */

#include "example_host.h"

void example_write(FILE* out, dd_string text)
{
	if (text.len != 0)
	{
		(void)fwrite(text.p, 1, text.len, out);
	}
}

void example_print_error(const char* what, dd_status status, const dd_error* error)
{
	(void)fprintf(stderr, "error: %s: ", what);
	example_write(stderr, dd_status_name(status));
	if (error->status == status && error->text[0] != '\0')
	{
		(void)fprintf(stderr, ": %s", error->text);
	}
	(void)fputc('\n', stderr);
}
