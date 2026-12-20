/* example_host_posix.c - the examples' reach into Linux: files mapped with mmap, the monotonic clock, and executable
 * memory from anonymous mappings. FENCED: with example_host_win.c, the examples' only system calls; CMake builds the
 * one for the host, with _DEFAULT_SOURCE, which -std=c17 needs to show glibc's MAP_ANONYMOUS and clock_gettime. The
 * examples run on x86-64 alone, whose instruction fetch sees what was written, so flushing does nothing. */

#include "example_host.h"

#include <errno.h>
#include <string.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

bool example_map(const char* path, example_mapping* out)
{
	struct stat st;
	void* p;
	const int fd = open(path, O_RDONLY);
	memset(out, 0, sizeof *out);
	if (fd < 0)
	{
		(void)fprintf(stderr, "error: cannot open %s: %s\n", path, strerror(errno));
		return false;
	}
	if (fstat(fd, &st) != 0 || st.st_size <= 0 || (uint64_t)st.st_size > (uint64_t)SIZE_MAX)
	{
		(void)fprintf(stderr, "error: %s is empty, or cannot be measured\n", path);
		(void)close(fd);
		return false;
	}
	p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
	(void)close(fd);
	if (p == MAP_FAILED)
	{
		(void)fprintf(stderr, "error: cannot map %s: %s\n", path, strerror(errno));
		return false;
	}
	out->bytes = dd_view_u8_make((const uint8_t*)p, (size_t)st.st_size);
	out->base = p;
	return true;
}

void example_unmap(example_mapping* mapping)
{
	if (mapping->base != NULL)
	{
		(void)munmap(mapping->base, mapping->bytes.len);
	}
	memset(mapping, 0, sizeof *mapping);
}

uint64_t example_monotonic_ns(void* ctx)
{
	struct timespec now;
	(void)ctx;
	if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
	{
		return 0;
	}
	return (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
}

dd_slice_u8 example_exec_alloc(void* ctx, size_t bytes)
{
	void* p;
	(void)ctx;
	p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	return p != MAP_FAILED ? dd_slice_u8_make((uint8_t*)p, bytes) : dd_slice_u8_make(NULL, 0);
}

bool example_exec_seal(void* ctx, dd_slice_u8 code)
{
	(void)ctx;
	/* code starts where exec_alloc's mapping does, on a page; mprotect takes the pages its length reaches into. */
	return mprotect(code.p, code.len, PROT_READ | PROT_EXEC) == 0;
}

void example_exec_free(void* ctx, dd_slice_u8 code)
{
	(void)ctx;
	(void)munmap(code.p, code.len);
}

void example_exec_flush(void* ctx, dd_view_u8 code)
{
	(void)ctx;
	(void)code;
}
