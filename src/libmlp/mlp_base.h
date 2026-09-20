/* mlp_base.h - what the mlp sources share beyond dd.h: the check that stops on a broken invariant, and the view
 * accessors that use it. Internal. */

#ifndef MLP_BASE_H
#define MLP_BASE_H

#include "dd.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* A broken invariant: a bug, never malformed input. Reports what failed and where, then stops the program. */
_Noreturn void mlp_trap(const char* what, const char* file, int line);

#define MLP_CHECK(condition) ((condition) ? (void)0 : mlp_trap(#condition, __FILE__, __LINE__))

/* [off, off + len) of v. */
static inline dd_view_u8 mlp_view_u8_sub(dd_view_u8 v, size_t off, size_t len)
{
	MLP_CHECK(off <= v.len && len <= v.len - off);
	return dd_view_u8_make(v.p != NULL ? v.p + off : NULL, len);
}

static inline dd_slice_u8 mlp_slice_u8_sub(dd_slice_u8 s, size_t off, size_t len)
{
	MLP_CHECK(off <= s.len && len <= s.len - off);
	return dd_slice_u8_make(s.p != NULL ? s.p + off : NULL, len);
}

#endif
