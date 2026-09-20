/* atomic.h - two atomic 32-bit cells, for the one flag another thread or a signal handler sets while a call runs: a
 * session's cancel flag. A plain header of declarations. The functions are defined in atomic_win.c (MSVC) and in
 * atomic_posix.c (GCC and Clang); those two are the fenced files that hold every compiler atomic of the library, and
 * CMake lists the one for the platform. Both operations are sequentially consistent and may be called from any thread
 * and from a signal handler.
 *
 * Reads and writes: the cell only. A cell is a uint32_t member, 4-byte aligned.
 */

#ifndef LLMCPU_ATOMIC_H
#define LLMCPU_ATOMIC_H

#include <stdint.h>

/* Stores `value` into `cell`. */
void llmcpu_atomic_store_u32(uint32_t* cell, uint32_t value);

/* The value of `cell`, as the last store left it. */
uint32_t llmcpu_atomic_load_u32(const uint32_t* cell);

#endif
