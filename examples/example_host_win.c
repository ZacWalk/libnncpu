/* example_host_win.c - the examples' reach into Windows: files mapped with CreateFileMapping, the performance counter,
 * and executable memory from VirtualAlloc. FENCED: with example_host_posix.c, the examples' only system calls; CMake
 * builds the one for the host, with WIN32_LEAN_AND_MEAN. */

#include "example_host.h"

#include <inttypes.h>
#include <string.h>

#include <windows.h>

static bool example_map_failed(const char* path, const char* what, HANDLE file)
{
	const uint32_t code = (uint32_t)GetLastError();
	(void)fprintf(stderr, "error: cannot %s %s (Windows error %" PRIu32 ")\n", what, path, code);
	if (file != INVALID_HANDLE_VALUE)
	{
		(void)CloseHandle(file);
	}
	return false;
}

bool example_map(const char* path, example_mapping* out)
{
	HANDLE file;
	HANDLE section;
	LARGE_INTEGER size;
	void* view;
	memset(out, 0, sizeof *out);
	file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
	if (file == INVALID_HANDLE_VALUE)
	{
		return example_map_failed(path, "open", INVALID_HANDLE_VALUE);
	}
	if (GetFileSizeEx(file, &size) == 0)
	{
		return example_map_failed(path, "measure", file);
	}
	if (size.QuadPart <= 0 || (uint64_t)size.QuadPart > (uint64_t)SIZE_MAX)
	{
		(void)fprintf(stderr, "error: %s is empty, or too large to map\n", path);
		(void)CloseHandle(file);
		return false;
	}
	section = CreateFileMappingA(file, NULL, PAGE_READONLY, 0, 0, NULL);
	if (section == NULL)
	{
		return example_map_failed(path, "map", file);
	}
	view = MapViewOfFile(section, FILE_MAP_READ, 0, 0, 0);
	if (view == NULL)
	{
		(void)CloseHandle(section);
		return example_map_failed(path, "view", file);
	}
	out->bytes = dd_view_u8_make((const uint8_t*)view, (size_t)size.QuadPart);
	out->base = view;
	out->file = file;
	out->section = section;
	return true;
}

void example_unmap(example_mapping* mapping)
{
	if (mapping->base != NULL)
	{
		(void)UnmapViewOfFile(mapping->base);
		(void)CloseHandle(mapping->section);
		(void)CloseHandle(mapping->file);
	}
	memset(mapping, 0, sizeof *mapping);
}

uint64_t example_monotonic_ns(void* ctx)
{
	LARGE_INTEGER counter;
	LARGE_INTEGER frequency;
	uint64_t ticks;
	uint64_t hz;
	(void)ctx;
	(void)QueryPerformanceCounter(&counter);
	(void)QueryPerformanceFrequency(&frequency);
	ticks = (uint64_t)counter.QuadPart;
	hz = (uint64_t)frequency.QuadPart;
	/* Whole seconds first, so that the product cannot overflow. */
	return (ticks / hz) * UINT64_C(1000000000) + (ticks % hz) * UINT64_C(1000000000) / hz;
}

dd_slice_u8 example_exec_alloc(void* ctx, size_t bytes)
{
	void* p;
	(void)ctx;
	p = VirtualAlloc(NULL, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
	return p != NULL ? dd_slice_u8_make((uint8_t*)p, bytes) : dd_slice_u8_make(NULL, 0);
}

bool example_exec_seal(void* ctx, dd_slice_u8 code)
{
	DWORD old = 0; /* VirtualProtect's out-parameter; the old protection is not used */
	(void)ctx;
	return VirtualProtect(code.p, code.len, PAGE_EXECUTE_READ, &old) != 0;
}

void example_exec_free(void* ctx, dd_slice_u8 code)
{
	(void)ctx;
	(void)VirtualFree(code.p, 0, MEM_RELEASE);
}

void example_exec_flush(void* ctx, dd_view_u8 code)
{
	(void)ctx;
	(void)FlushInstructionCache(GetCurrentProcess(), code.p, code.len);
}
