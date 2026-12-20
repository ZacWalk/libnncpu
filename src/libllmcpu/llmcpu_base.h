/* llmcpu_base.h - what libllmcpu's sources share beyond dd.h: the check that stops on a broken invariant, and the
 * view accessors and the bounded text builder that use it. Internal. */

#ifndef LLMCPU_BASE_H
#define LLMCPU_BASE_H

#include "dd.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* ---- Stopping ----------------------------------------------------------------------------------------------- */

/* A broken invariant: a bug, never malformed input. Reports what failed and where, then stops the program. */
_Noreturn void llmcpu_trap(const char* what, const char* file, int line);

#define LLMCPU_CHECK(condition) ((condition) ? (void)0 : llmcpu_trap(#condition, __FILE__, __LINE__))

/* ---- Views and slices, checked ------------------------------------------------------------------------------ */

/* [off, off + len) of v. */
static inline dd_view_u8 llmcpu_view_u8_sub(dd_view_u8 v, size_t off, size_t len)
{
	LLMCPU_CHECK(off <= v.len && len <= v.len - off);
	return dd_view_u8_make(v.p != NULL ? v.p + off : NULL, len);
}

/* Everything from off to the end. */
static inline dd_view_u8 llmcpu_view_u8_from(dd_view_u8 v, size_t off)
{
	LLMCPU_CHECK(off <= v.len);
	return llmcpu_view_u8_sub(v, off, v.len - off);
}

static inline uint8_t llmcpu_view_u8_at(dd_view_u8 v, size_t i)
{
	LLMCPU_CHECK(i < v.len);
	return v.p[i];
}

static inline dd_slice_u8 llmcpu_slice_u8_sub(dd_slice_u8 s, size_t off, size_t len)
{
	LLMCPU_CHECK(off <= s.len && len <= s.len - off);
	return dd_slice_u8_make(s.p != NULL ? s.p + off : NULL, len);
}

/* Copies all of src to the start of dst, which must be large enough. They may overlap. */
static inline void llmcpu_slice_u8_copy(dd_slice_u8 dst, dd_view_u8 src)
{
	LLMCPU_CHECK(src.len <= dst.len);
	if (src.len != 0)
	{
		memmove(dst.p, src.p, src.len);
	}
}

static inline void llmcpu_slice_u8_fill(dd_slice_u8 dst, uint8_t value)
{
	if (dst.len != 0)
	{
		memset(dst.p, value, dst.len);
	}
}

static inline dd_string llmcpu_string_sub(dd_string s, size_t off, size_t len)
{
	LLMCPU_CHECK(off <= s.len && len <= s.len - off);
	return dd_string_make(s.p != NULL ? s.p + off : NULL, len);
}

static inline dd_view_f32 llmcpu_view_f32_sub(dd_view_f32 v, size_t off, size_t len)
{
	dd_view_f32 r;
	LLMCPU_CHECK(off <= v.len && len <= v.len - off);
	r.p = len != 0 ? v.p + off : NULL;
	r.len = len;
	return r;
}

static inline dd_slice_f32 llmcpu_slice_f32_sub(dd_slice_f32 s, size_t off, size_t len)
{
	dd_slice_f32 r;
	LLMCPU_CHECK(off <= s.len && len <= s.len - off);
	r.p = len != 0 ? s.p + off : NULL;
	r.len = len;
	return r;
}

static inline dd_view_f32 llmcpu_slice_f32_view(dd_slice_f32 s)
{
	dd_view_f32 v;
	v.p = s.p;
	v.len = s.len;
	return v;
}

/* ---- Text built into a caller's storage --------------------------------------------------------------------- */

/* What does not fit is cut, and truncated says so. p[len] is always 0. */
typedef struct llmcpu_string_buf
{
	uint8_t* p;
	size_t len;
	size_t cap; /* the most text it holds: the storage's size less the terminator */
	bool truncated;
} llmcpu_string_buf;

static inline llmcpu_string_buf llmcpu_string_buf_make(dd_slice_u8 storage)
{
	llmcpu_string_buf b;
	b.p = storage.len != 0 ? storage.p : NULL; /* no room even for the terminator: nothing is ever written */
	b.len = 0;
	b.cap = storage.len != 0 ? storage.len - 1 : 0;
	b.truncated = false;
	if (b.p != NULL)
	{
		b.p[0] = 0;
	}
	return b;
}

static inline void llmcpu_string_buf_add(llmcpu_string_buf* b, dd_string s)
{
	size_t take = s.len;
	if (take > b->cap - b->len)
	{
		take = b->cap - b->len;
		b->truncated = true;
	}
	if (take != 0)
	{
		memcpy(b->p + b->len, s.p, take);
	}
	b->len += take;
	if (b->p != NULL)
	{
		b->p[b->len] = 0;
	}
}

static inline dd_string llmcpu_string_buf_text(const llmcpu_string_buf* b)
{
	return dd_string_make(b->p, b->len);
}

#endif
