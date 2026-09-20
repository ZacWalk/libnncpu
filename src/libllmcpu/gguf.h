/* gguf.h - a GGUF v2/v3 file indexed in place: its header, each metadata key and value, and its tensor table.
 *
 * Reads: the whole file as the caller holds it, as a view. The index copies nothing out of the file and never writes
 *   to it. llmcpu_gguf_measure() and llmcpu_gguf_parse() read the file once each.
 * Writes: llmcpu_gguf_parse() writes the index records into the arena it is given, and nothing else.
 * Lifetimes: every string and array the index returns is a view into the file, valid while the caller keeps the file
 *   mapped, so the file must outlive the index. The index records live in the arena: valid until the arena is freed or
 *   restored past them. The llmcpu_gguf structure is the caller's. A pointer from llmcpu_gguf_find_kv() lives as long
 *   as the records do.
 * Refusals are the reference reader's, so the same files are refused with the same reasons: a string over 16 MiB, an
 *   array longer than the rest of the file can hold, more metadata values than the file's size (or 256 MiB, for a small
 *   file) allows at 96 bytes each, arrays nested more than eight levels deep, and tensor dimensions above INT32_MAX or
 *   a byte count that could overflow. Also refused are a tensor of a type this build has no block layout for, and one
 *   whose first dimension is not a whole number of its type's blocks: its bytes could not be counted, so nothing
 *   could be checked against the file. Beyond them, as llama.cpp's loader does, a file is refused when a tensor's bytes
 *   do not lie inside it - a download cut short - so nothing read through the index reaches past the caller's view.
 */

#ifndef LLMCPU_GGUF_H
#define LLMCPU_GGUF_H

#include "llmcpu_base.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* GGUF's value types. Stored as uint32_t, so a code this build does not know is still representable. */
typedef enum llmcpu_gguf_type
{
	LLMCPU_GGUF_TYPE_UINT8 = 0,
	LLMCPU_GGUF_TYPE_INT8 = 1,
	LLMCPU_GGUF_TYPE_UINT16 = 2,
	LLMCPU_GGUF_TYPE_INT16 = 3,
	LLMCPU_GGUF_TYPE_UINT32 = 4,
	LLMCPU_GGUF_TYPE_INT32 = 5,
	LLMCPU_GGUF_TYPE_FLOAT32 = 6,
	LLMCPU_GGUF_TYPE_BOOL = 7,
	LLMCPU_GGUF_TYPE_STRING = 8,
	LLMCPU_GGUF_TYPE_ARRAY = 9,
	LLMCPU_GGUF_TYPE_UINT64 = 10,
	LLMCPU_GGUF_TYPE_INT64 = 11,
	LLMCPU_GGUF_TYPE_FLOAT64 = 12,
} llmcpu_gguf_type;

/* ggml's tensor types, by the codes the file uses. A code outside this list, or one without a block layout in
   llmcpu_gguf_tensor_layout(), is refused when the index is parsed. */
typedef enum llmcpu_ggml_type
{
	LLMCPU_GGML_F32 = 0,
	LLMCPU_GGML_F16 = 1,
	LLMCPU_GGML_Q4_0 = 2,
	LLMCPU_GGML_Q4_1 = 3,
	LLMCPU_GGML_Q5_0 = 6,
	LLMCPU_GGML_Q5_1 = 7,
	LLMCPU_GGML_Q8_0 = 8,
	LLMCPU_GGML_Q8_1 = 9,
	LLMCPU_GGML_Q2_K = 10,
	LLMCPU_GGML_Q3_K = 11,
	LLMCPU_GGML_Q4_K = 12,
	LLMCPU_GGML_Q5_K = 13,
	LLMCPU_GGML_Q6_K = 14,
	LLMCPU_GGML_Q8_K = 15,
	LLMCPU_GGML_IQ2_XXS = 16,
	LLMCPU_GGML_IQ2_XS = 17,
	LLMCPU_GGML_IQ3_XXS = 18,
	LLMCPU_GGML_IQ1_S = 19,
	LLMCPU_GGML_IQ4_NL = 20,
	LLMCPU_GGML_IQ3_S = 21,
	LLMCPU_GGML_IQ2_S = 22,
	LLMCPU_GGML_IQ4_XS = 23,
	LLMCPU_GGML_I8 = 24,
	LLMCPU_GGML_I16 = 25,
	LLMCPU_GGML_I32 = 26,
	LLMCPU_GGML_I64 = 27,
	LLMCPU_GGML_F64 = 28,
	LLMCPU_GGML_IQ1_M = 29,
	LLMCPU_GGML_BF16 = 30,
	LLMCPU_GGML_Q4_0_4_4 = 31,
	LLMCPU_GGML_Q4_0_4_8 = 32,
	LLMCPU_GGML_Q4_0_8_8 = 33,
	LLMCPU_GGML_TQ1_0 = 34,
	LLMCPU_GGML_TQ2_0 = 35,
} llmcpu_ggml_type;

/* An array value. Its elements are not copied: they are read in place, in order with a cursor, or one at a time by
   index when they are fixed-size (llmcpu_gguf_array_at). */
typedef struct llmcpu_gguf_array
{
	uint32_t type;    /* the element type: an llmcpu_gguf_type */
	size_t len;       /* the number of elements */
	dd_view_u8 bytes; /* the elements' encodings, back to back, in the file; the array's header is not included */
} llmcpu_gguf_array;

/* A decoded value. The fields its type does not use are zero: u64 holds unsigned integers and bools (0 or 1), i64
   signed integers, f64 floats, str a string and arr an array. */
typedef struct llmcpu_gguf_value
{
	uint32_t type; /* an llmcpu_gguf_type */
	uint64_t u64;
	int64_t i64;
	double f64;
	dd_string str;
	llmcpu_gguf_array arr;
} llmcpu_gguf_value;

/* Walks an array's elements in order. Start one with {arr, 0, 0}. */
typedef struct llmcpu_gguf_cursor
{
	llmcpu_gguf_array arr;
	size_t index; /* the next element */
	size_t pos;   /* the offset of the next element in arr.bytes */
} llmcpu_gguf_cursor;

typedef struct llmcpu_gguf_kv
{
	dd_string key;
	llmcpu_gguf_value value;
} llmcpu_gguf_kv;

typedef struct llmcpu_gguf_kv_list
{
	const llmcpu_gguf_kv* p;
	size_t len;
} llmcpu_gguf_kv_list;

typedef struct llmcpu_gguf_tensor
{
	dd_string name;
	uint32_t n_dims;    /* 1 to 4 */
	uint64_t ne[4];     /* the dimensions; those past n_dims are 1; each at most INT32_MAX */
	uint32_t ggml_type; /* an llmcpu_ggml_type code with a block layout here: the parse refuses any other */
	uint64_t offset;    /* from the start of the tensor data block */
} llmcpu_gguf_tensor;

/* A tensor's storage, worked out from its type and shape by llmcpu_gguf_tensor_layout(). */
typedef struct llmcpu_gguf_layout
{
	uint64_t elements;    /* the product of the dimensions */
	uint64_t bytes;       /* what the elements take in the file: whole blocks, so the count is never floored */
	uint32_t block_elems; /* elements per storage block of the tensor's type */
	uint32_t block_bytes; /* bytes per storage block */
} llmcpu_gguf_layout;

typedef struct llmcpu_gguf_tensor_list
{
	const llmcpu_gguf_tensor* p;
	size_t len;
} llmcpu_gguf_tensor_list;

typedef struct llmcpu_gguf
{
	dd_view_u8 file;      /* the whole file, as the caller holds it: not owned, and must stay mapped */
	uint32_t version;     /* 2 or 3 */
	uint64_t alignment;   /* general.alignment, a power of two; 32 when the file has none */
	uint64_t data_offset; /* the file offset of the tensor data block */
	llmcpu_gguf_kv_list kv;
	llmcpu_gguf_tensor_list tensors;
} llmcpu_gguf;

/* The bytes llmcpu_gguf_parse() takes from its arena for a file, the alignment of each allocation included, so a block
   sized with it holds the index. Refuses a file the parser would refuse, with the reason in `error`. */
dd_status llmcpu_gguf_measure(dd_view_u8 file, size_t* index_bytes, dd_error* error);

/* Parses `file` into `out`, allocating the index records from `arena`. On failure `out` is unchanged and the arena is
   restored to its state before the call. The index refers to `file`, which must outlive it. */
dd_status llmcpu_gguf_parse(dd_view_u8 file, dd_arena* arena, llmcpu_gguf* out, dd_error* error);

/* The first metadata value with exactly this key, or NULL when there is none. Valid as long as the index. */
const llmcpu_gguf_value* llmcpu_gguf_find_kv(const llmcpu_gguf* g, dd_string key);

/* The index of the first tensor with exactly this name, or SIZE_MAX when there is none. */
size_t llmcpu_gguf_find_tensor(const llmcpu_gguf* g, dd_string name);

/* The element at `index` of `arr` (which must be below arr.len). Fixed-size element types are read directly; other
   element types are walked from the start, so a sequential walk should use a cursor instead. */
llmcpu_gguf_value llmcpu_gguf_array_at(llmcpu_gguf_array arr, size_t index);

/* Decodes the next element into *out; false once every element has been read. */
bool llmcpu_gguf_cursor_next(llmcpu_gguf_cursor* cursor, llmcpu_gguf_value* out);

/* The layout of a tensor: the one shape check and byte count that the index, the loader and the devtools share. Refused
   (DD_MALFORMED, with the reason in error, which may be null) for a type with no block layout here, a first dimension
   that is not a whole number of its type's blocks, a dimension above INT32_MAX, or a shape whose element count would
   overflow. out is written only on success. A tensor with no elements has no bytes. */
dd_status llmcpu_gguf_tensor_layout(const llmcpu_gguf_tensor* tensor, llmcpu_gguf_layout* out, dd_error* error);

/* The bytes of tensor `index` in the file: its data view has p NULL when the tensor's bytes do not lie inside the
   file. Valid as long as the file is mapped. */
dd_view_u8 llmcpu_gguf_tensor_data(const llmcpu_gguf* g, size_t index);

/* The name of a ggml type code. An unknown code is written into `scratch` as "?(<code>)", which needs at least 16
   bytes; the returned text lives in the static name table or in `scratch`. */
dd_string llmcpu_gguf_ggml_type_name(uint32_t type, dd_slice_u8 scratch);

#endif
