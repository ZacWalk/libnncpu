/* llmcpu_gguf_tests.c - the GGUF parser on files built in memory: an index measured and parsed into a block of exactly
 * the measured size, and the files it must refuse before they cost anything - arrays longer than the file, nesting
 * deeper than the stack, metadata past its budget, shapes whose sizes overflow, an alignment not a power of two, tensor
 * types with no block layout, quantized rows that are not whole blocks, and every file cut short. The layout that counts
 * each tensor's bytes is checked on its own, as the index uses it. */

#include "llmcpu_tests.h"

#include "llmcpu_test_support.h"

#include <string.h>

enum
{
	GGUF_TYPE_UINT8 = 0,
	GGUF_TYPE_UINT32 = 4,
	GGUF_TYPE_STRING = 8,
	GGUF_TYPE_ARRAY = 9
};

/* Measures the index of file and parses it into g, its records in a block of the measured size from the tally, which
 * *block holds for the caller to free; g refers to file and the block. */
static dd_status parse_gguf(dd_test* t, dd_view_u8 file, dd_slice_u8* block, llmcpu_gguf* g, dd_error* error)
{
	size_t bytes = 0;
	dd_arena arena;
	dd_status st = llmcpu_gguf_measure(file, &bytes, error);
	*block = dd_slice_u8_make(NULL, 0);
	if (st != DD_OK)
	{
		return st;
	}
	*block = llmcpu_test_bytes(t, bytes + 64);
	dd_arena_init(&arena, *block);
	return llmcpu_gguf_parse(file, &arena, g, error);
}

/* Little-endian integers appended to bytes at *at, which must hold them. */
static void put_u32(dd_slice_u8 bytes, size_t* at, uint32_t v)
{
	for (uint32_t i = 0; i < 4; ++i)
	{
		bytes.p[*at + i] = (uint8_t)(v >> (8 * i));
	}
	*at += 4;
}

static void put_u64(dd_slice_u8 bytes, size_t* at, uint64_t v)
{
	put_u32(bytes, at, (uint32_t)v);
	put_u32(bytes, at, (uint32_t)(v >> 32));
}

/* A file of no tensors and one metadata value parses in memory, and its index says so: the case of the files an
 * application maps. An alignment that is not a power of two is refused. */
static void test_gguf_parse_in_memory(dd_test* t)
{
	llmcpu_test_gguf b;
	llmcpu_test_gguf odd;
	llmcpu_gguf g;
	dd_slice_u8 block;
	dd_error error;
	memset(&g, 0, sizeof g);
	memset(&error, 0, sizeof error);
	llmcpu_test_gguf_begin(t, &b);
	llmcpu_test_gguf_u32(&b, "general.alignment", 64);
	if (DD_EXPECT_OK(t, parse_gguf(t, llmcpu_test_gguf_bytes(&b), &block, &g, &error)))
	{
		DD_EXPECT(t, g.version == 3 && g.kv.len == 1 && g.alignment == 64 && g.tensors.len == 0);
	}
	llmcpu_test_bytes_free(t, block);
	llmcpu_test_gguf_end(&b);
	memset(&g, 0, sizeof g);
	llmcpu_test_gguf_begin(t, &odd);
	llmcpu_test_gguf_u32(&odd, "general.alignment", 48);
	DD_EXPECT_STATUS(t, DD_MALFORMED, parse_gguf(t, llmcpu_test_gguf_bytes(&odd), &block, &g, &error));
	DD_EXPECT(t, g.kv.len == 0);
	llmcpu_test_bytes_free(t, block);
	llmcpu_test_gguf_end(&odd);
}

/* A few bytes must not be able to claim gigabytes: an array whose length the rest of the file cannot hold is refused
 * before anything is sized. */
static void test_gguf_rejects_oversized_array(dd_test* t)
{
	uint8_t value[13];
	size_t at = 0;
	llmcpu_test_gguf b;
	llmcpu_gguf g;
	dd_slice_u8 block;
	dd_error error;
	memset(&g, 0, sizeof g);
	memset(&error, 0, sizeof error);
	put_u32(dd_slice_u8_make(value, sizeof value), &at, GGUF_TYPE_UINT8);
	put_u64(dd_slice_u8_make(value, sizeof value), &at, UINT64_C(1) << 27);
	value[12] = 7; /* the only element there is */
	llmcpu_test_gguf_begin(t, &b);
	llmcpu_test_gguf_raw(&b, "bogus", GGUF_TYPE_ARRAY, dd_view_u8_make(value, sizeof value));
	DD_EXPECT_STATUS(t, DD_MALFORMED, parse_gguf(t, llmcpu_test_gguf_bytes(&b), &block, &g, &error));
	DD_EXPECT(t, error.status == DD_MALFORMED && g.kv.len == 0);
	llmcpu_test_bytes_free(t, block);
	llmcpu_test_gguf_end(&b);
}

/* Each level of a nested array would be a frame for 12 bytes of file, so a deep nest is refused rather than allowed to
 * overflow the stack, while an array of arrays still loads. */
static void test_gguf_rejects_deep_array_nesting(dd_test* t)
{
	enum
	{
		LEVELS = 100000
	};
	const size_t deep_bytes = (LEVELS - 1) * 12 + 13;
	dd_slice_u8 deep = llmcpu_test_bytes(t, deep_bytes);
	uint8_t two[25];
	size_t at = 0;
	llmcpu_test_gguf deep_file;
	llmcpu_test_gguf two_file;
	llmcpu_gguf g;
	llmcpu_gguf g2;
	dd_slice_u8 block;
	dd_slice_u8 block2;
	dd_error error;
	if (deep.len == 0)
	{
		return;
	}
	memset(&g, 0, sizeof g);
	memset(&g2, 0, sizeof g2);
	memset(&error, 0, sizeof error);
	for (size_t level = 1; level < LEVELS; ++level)
	{
		put_u32(deep, &at, GGUF_TYPE_ARRAY); /* an array of... */
		put_u64(deep, &at, 1);
	}
	put_u32(deep, &at, GGUF_TYPE_UINT8); /* ...one UINT8 */
	put_u64(deep, &at, 1);
	deep.p[at] = 7;

	at = 0;
	put_u32(dd_slice_u8_make(two, sizeof two), &at, GGUF_TYPE_ARRAY);
	put_u64(dd_slice_u8_make(two, sizeof two), &at, 1);
	put_u32(dd_slice_u8_make(two, sizeof two), &at, GGUF_TYPE_UINT8);
	put_u64(dd_slice_u8_make(two, sizeof two), &at, 1);
	two[at] = 7;

	llmcpu_test_gguf_begin(t, &deep_file);
	llmcpu_test_gguf_raw(&deep_file, "deep", GGUF_TYPE_ARRAY, dd_slice_u8_view(deep));
	llmcpu_test_gguf_begin(t, &two_file);
	llmcpu_test_gguf_raw(&two_file, "two", GGUF_TYPE_ARRAY, dd_view_u8_make(two, sizeof two));
	DD_EXPECT(t, parse_gguf(t, llmcpu_test_gguf_bytes(&deep_file), &block, &g, &error) != DD_OK);
	if (DD_EXPECT_OK(t, parse_gguf(t, llmcpu_test_gguf_bytes(&two_file), &block2, &g2, &error)) &&
	    DD_EXPECT(t, g2.kv.len == 1 && g2.kv.p[0].value.arr.len == 1))
	{
		const llmcpu_gguf_value nested = llmcpu_gguf_array_at(g2.kv.p[0].value.arr, 0);
		DD_EXPECT(t, nested.arr.len == 1 && llmcpu_gguf_array_at(nested.arr, 0).u64 == 7);
	}
	llmcpu_test_bytes_free(t, block);
	llmcpu_test_bytes_free(t, block2);
	llmcpu_test_gguf_end(&deep_file);
	llmcpu_test_gguf_end(&two_file);
	llmcpu_test_bytes_free(t, deep);
}

/* Each metadata value is far larger in memory than its one byte of file, so the parser budgets them: an array past the
 * budget is refused before any of it is read. */
static void test_gguf_rejects_metadata_bomb(dd_test* t)
{
	const uint64_t length = (UINT64_C(256) << 20) / 96 + 1; /* 96 bytes a value: 256 MiB for a file this small */
	dd_slice_u8 value = llmcpu_test_bytes(t, 12 + (size_t)length);
	size_t at = 0;
	llmcpu_test_gguf b;
	llmcpu_gguf g;
	dd_slice_u8 block;
	dd_error error;
	if (value.len == 0)
	{
		return;
	}
	memset(&g, 0, sizeof g);
	memset(&error, 0, sizeof error);
	put_u32(value, &at, GGUF_TYPE_UINT8);
	put_u64(value, &at, length);
	memset(value.p + at, 7, (size_t)length);
	llmcpu_test_gguf_begin(t, &b);
	llmcpu_test_gguf_raw(&b, "bomb", GGUF_TYPE_ARRAY, dd_slice_u8_view(value));
	DD_EXPECT_STATUS(t, DD_MALFORMED, parse_gguf(t, llmcpu_test_gguf_bytes(&b), &block, &g, &error));
	DD_EXPECT(t, g.kv.len == 0);
	llmcpu_test_bytes_free(t, block);
	llmcpu_test_gguf_end(&b);
	llmcpu_test_bytes_free(t, value);
}

/* Dimensions are kept as int32 and byte counts derived from the element count, so a dimension past INT32_MAX or a
 * product that wraps is refused: [2^62 + 1, 4] would otherwise count as 4 elements. */
static void test_gguf_rejects_impossible_shapes(dd_test* t)
{
	static const uint64_t bad0[] = {UINT64_C(1) << 32, UINT64_C(1) << 32};
	static const uint64_t bad1[] = {(UINT64_C(1) << 62) + 1, 4};
	static const uint64_t bad2[] = {UINT64_C(1) << 30, UINT64_C(1) << 30, UINT64_C(1) << 30, UINT64_C(1) << 30};
	static const uint64_t bad3[] = {UINT64_C(1) << 21, UINT64_C(1) << 21, UINT64_C(1) << 20}; /* 2^64 bytes: 0 */
	static const uint64_t good[] = {4, 2};
	const dd_view_u64 bad[] = {{bad0, 2}, {bad1, 2}, {bad2, 4}, {bad3, 3}};
	for (size_t i = 0; i < 4; ++i)
	{
		llmcpu_test_gguf b;
		llmcpu_gguf g;
		dd_slice_u8 block;
		dd_error error;
		memset(&g, 0, sizeof g);
		memset(&error, 0, sizeof error);
		llmcpu_test_gguf_begin(t, &b);
		llmcpu_test_gguf_tensor_raw(&b, "t", bad[i], 64);
		DD_EXPECT(t, parse_gguf(t, llmcpu_test_gguf_bytes(&b), &block, &g, &error) != DD_OK);
		llmcpu_test_bytes_free(t, block);
		llmcpu_test_gguf_end(&b);
	}
	{
		llmcpu_test_gguf b;
		llmcpu_gguf g;
		dd_slice_u8 block;
		dd_error error;
		memset(&g, 0, sizeof g);
		memset(&error, 0, sizeof error);
		llmcpu_test_gguf_begin(t, &b);
		llmcpu_test_gguf_tensor_raw(&b, "t", (dd_view_u64){good, 2}, 32);
		if (DD_EXPECT_OK(t, parse_gguf(t, llmcpu_test_gguf_bytes(&b), &block, &g, &error)))
		{
			llmcpu_gguf_layout layout;
			DD_EXPECT(t, g.tensors.len == 1 && llmcpu_gguf_tensor_layout(&g.tensors.p[0], &layout, &error) == DD_OK &&
			                 layout.elements == 8);
		}
		llmcpu_test_bytes_free(t, block);
		llmcpu_test_gguf_end(&b);
	}
}

/* Every prefix of a valid file - its header, one metadata value of each kind it reads, a tensor's descriptor, the
 * padding to the tensors' data and the data itself - is refused, and no read runs past its end, which the sanitizers
 * would catch. The whole file parses, its tensor's bytes where the file holds them. */
static void test_gguf_rejects_every_truncation(dd_test* t)
{
	static const char* const words[] = {"one", "two"};
	const size_t data_bytes = 8 * 2 * sizeof(float);
	llmcpu_test_gguf b;
	dd_view_u8 file;
	size_t index_end;
	bool refused = true;
	llmcpu_test_gguf_begin(t, &b);
	llmcpu_test_gguf_u32(&b, "general.alignment", 32);
	llmcpu_test_gguf_str(&b, "general.name", "tiny");
	llmcpu_test_gguf_strs(&b, "tokens", (llmcpu_test_strings){words, 2});
	llmcpu_test_gguf_f32(&b, "eps", 1e-6f);
	(void)llmcpu_test_gguf_tensor(&b, "w", 8, 2);
	file = llmcpu_test_gguf_bytes(&b);
	/* The header, the metadata, and the descriptor of "w": its name, two dimensions, type and offset; then padding to
	 * the alignment, and the bytes of "w". */
	index_end = 24 + b.kvs.len + 8 + 1 + 4 + 2 * 8 + 4 + 8;
	if (DD_EXPECT(t, file.len == ((index_end + 31) & ~(size_t)31) + data_bytes))
	{
		llmcpu_gguf whole;
		dd_slice_u8 whole_block;
		dd_error whole_error;
		for (size_t len = 0; len < file.len; ++len)
		{
			dd_slice_u8 copy = llmcpu_test_bytes(t, len);
			llmcpu_gguf g;
			dd_slice_u8 block;
			dd_error error;
			dd_status st;
			memset(&g, 0, sizeof g);
			memset(&error, 0, sizeof error);
			if (len != 0)
			{
				memcpy(copy.p, file.p, len);
			}
			st = parse_gguf(t, dd_slice_u8_view(copy), &block, &g, &error);
			refused = refused && st != DD_OK;
			llmcpu_test_bytes_free(t, block);
			llmcpu_test_bytes_free(t, copy);
		}
		DD_EXPECT(t, refused);
		memset(&whole, 0, sizeof whole);
		memset(&whole_error, 0, sizeof whole_error);
		if (DD_EXPECT_OK(t, parse_gguf(t, file, &whole_block, &whole, &whole_error)) &&
		    DD_EXPECT(t, whole.tensors.len == 1))
		{
			const dd_view_u8 w = llmcpu_gguf_tensor_data(&whole, 0);
			DD_EXPECT(t, w.p == file.p + file.len - data_bytes && w.len == data_bytes);
		}
		llmcpu_test_bytes_free(t, whole_block);
	}
	llmcpu_test_gguf_end(&b);
}

/* A whole index whose tensor's bytes would lie past the file's end is refused before anything can read them: a shape
 * larger than the bytes that follow it, an offset into the data that runs past the end, one past the end, and one whose
 * sum with the tensor's size wraps. The same file with its own offset parses. */
static void test_gguf_rejects_data_outside_file(dd_test* t)
{
	static const uint64_t dims[] = {8, 4}; /* 128 bytes of F32 */
	llmcpu_test_gguf short_data;
	llmcpu_test_gguf b;
	dd_view_u8 file;
	llmcpu_test_gguf_begin(t, &short_data);
	llmcpu_test_gguf_tensor_raw(&short_data, "w", (dd_view_u64){dims, 2}, 64);
	{
		llmcpu_gguf g;
		dd_slice_u8 block;
		dd_error error;
		memset(&g, 0, sizeof g);
		memset(&error, 0, sizeof error);
		DD_EXPECT_STATUS(t, DD_MALFORMED, parse_gguf(t, llmcpu_test_gguf_bytes(&short_data), &block, &g, &error));
		DD_EXPECT(t, error.status == DD_MALFORMED && g.tensors.len == 0);
		llmcpu_test_bytes_free(t, block);
	}
	llmcpu_test_gguf_end(&short_data);

	llmcpu_test_gguf_begin(t, &b);
	(void)llmcpu_test_gguf_tensor(&b, "w", 8, 2); /* 64 bytes of F32, at offset 0 of the data */
	file = llmcpu_test_gguf_bytes(&b);
	if (DD_EXPECT(t, file.len > 64))
	{
		/* The offset of "w" ends the index: the header, then the descriptor's name, two dimensions and type. */
		const size_t offset_at = 24 + 8 + 1 + 4 + 2 * 8 + 4;
		const uint64_t offsets[] = {0, 32, 64, (uint64_t)file.len, UINT64_MAX - 31};
		for (size_t i = 0; i < sizeof offsets / sizeof offsets[0]; ++i)
		{
			dd_slice_u8 copy = llmcpu_test_bytes(t, file.len);
			size_t at = offset_at;
			llmcpu_gguf g;
			dd_slice_u8 block;
			dd_error error;
			dd_status st;
			if (copy.len != file.len)
			{
				break;
			}
			memset(&g, 0, sizeof g);
			memset(&error, 0, sizeof error);
			memcpy(copy.p, file.p, file.len);
			put_u64(copy, &at, offsets[i]);
			st = parse_gguf(t, dd_slice_u8_view(copy), &block, &g, &error);
			DD_EXPECT_STATUS(t, i == 0 ? DD_OK : DD_MALFORMED, st);
			llmcpu_test_bytes_free(t, block);
			llmcpu_test_bytes_free(t, copy);
		}
	}
	llmcpu_test_gguf_end(&b);
}

/* A tensor record for the layout alone: named "w", with the dimensions past n_dims at 1. */
static llmcpu_gguf_tensor layout_tensor(uint32_t ggml_type, uint32_t n_dims, const uint64_t ne[4])
{
	llmcpu_gguf_tensor tensor;
	memset(&tensor, 0, sizeof tensor);
	tensor.name = dd_string_cstr("w");
	tensor.ggml_type = ggml_type;
	tensor.n_dims = n_dims;
	for (uint32_t d = 0; d < 4; ++d)
	{
		tensor.ne[d] = d < n_dims ? ne[d] : 1;
	}
	return tensor;
}

/* The layout counts each type's storage in whole blocks, as ggml stores them, so every count is exact: a row of whole
 * blocks, a tensor with no elements, and each type llmcpu sizes. */
static void test_gguf_layout_counts_whole_blocks(dd_test* t)
{
	static const struct
	{
		uint32_t ggml_type;
		uint32_t n_dims;
		uint64_t ne[4];
		uint64_t elements;
		uint64_t bytes;
		uint32_t block_elems;
		uint32_t block_bytes;
	} cases[] = {
		{LLMCPU_GGML_F32, 2, {4, 2, 0, 0}, 8, 32, 1, 4},
		{LLMCPU_GGML_F16, 1, {5, 0, 0, 0}, 5, 10, 1, 2},
		{LLMCPU_GGML_F64, 1, {3, 0, 0, 0}, 3, 24, 1, 8},
		{LLMCPU_GGML_Q4_0, 1, {32, 0, 0, 0}, 32, 18, 32, 18},
		{LLMCPU_GGML_Q8_0, 2, {64, 3, 0, 0}, 192, 204, 32, 34},
		{LLMCPU_GGML_Q6_K, 3, {256, 1, 2, 0}, 512, 420, 256, 210},
		{LLMCPU_GGML_Q4_K, 2, {512, 2, 0, 0}, 1024, 576, 256, 144},
		{LLMCPU_GGML_Q8_0, 1, {0, 0, 0, 0}, 0, 0, 32, 34},
	};
	for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i)
	{
		const llmcpu_gguf_tensor tensor = layout_tensor(cases[i].ggml_type, cases[i].n_dims, cases[i].ne);
		llmcpu_gguf_layout layout;
		dd_error error;
		memset(&layout, 0, sizeof layout);
		memset(&error, 0, sizeof error);
		if (DD_EXPECT_OK(t, llmcpu_gguf_tensor_layout(&tensor, &layout, &error)))
		{
			DD_EXPECT(t, layout.elements == cases[i].elements && layout.bytes == cases[i].bytes &&
			                 layout.block_elems == cases[i].block_elems && layout.block_bytes == cases[i].block_bytes);
		}
	}
}

/* A layout refuses what it cannot count, and leaves its output as it was: a type with no block layout in this build,
 * a row that is not whole blocks (a floored count would give such a tensor too few bytes, or none), and a shape llmcpu
 * cannot hold. */
static void test_gguf_layout_refuses_uncountable(dd_test* t)
{
	static const struct
	{
		uint32_t ggml_type;
		uint32_t n_dims;
		uint64_t ne[4];
		const char* reason;
	} cases[] = {
		{LLMCPU_GGML_IQ2_XXS, 1, {256, 0, 0, 0}, "block layout"},
		{LLMCPU_GGML_Q4_0_8_8, 1, {32, 0, 0, 0}, "block layout"},
		{LLMCPU_GGML_TQ2_0, 2, {256, 2, 0, 0}, "block layout"},
		{36, 1, {32, 0, 0, 0}, "block layout"},
		{UINT32_C(0xFFFF), 1, {32, 0, 0, 0}, "block layout"},
		{LLMCPU_GGML_Q8_0, 2, {33, 2, 0, 0}, "whole"},
		{LLMCPU_GGML_Q8_0, 1, {16, 0, 0, 0}, "whole"},
		{LLMCPU_GGML_Q6_K, 2, {128, 2, 0, 0}, "whole"},
		{LLMCPU_GGML_Q4_K, 1, {255, 0, 0, 0}, "whole"},
		{LLMCPU_GGML_F32, 1, {UINT64_C(1) << 31, 0, 0, 0}, "impossible shape"},
		{LLMCPU_GGML_F32,
	     4,
	     {UINT64_C(1) << 30, UINT64_C(1) << 30, UINT64_C(1) << 30, UINT64_C(1) << 30},
	     "impossible shape"},
	};
	for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i)
	{
		const llmcpu_gguf_tensor tensor = layout_tensor(cases[i].ggml_type, cases[i].n_dims, cases[i].ne);
		llmcpu_gguf_layout layout;
		llmcpu_gguf_layout before;
		dd_error error;
		memset(&layout, 0xEE, sizeof layout);
		memcpy(&before, &layout, sizeof layout);
		memset(&error, 0, sizeof error);
		DD_EXPECT_STATUS(t, DD_MALFORMED, llmcpu_gguf_tensor_layout(&tensor, &layout, &error));
		DD_EXPECT(t, error.status == DD_MALFORMED && strstr(error.text, cases[i].reason) != NULL);
		DD_EXPECT(t, memcmp(&layout, &before, sizeof layout) == 0);
	}
}

/* A file whose tensor has a type this build has no block layout for is refused when its index is parsed, as malformed:
 * its bytes could not be counted, so nothing could be checked against the file, and the loader never sees it. */
static void test_gguf_rejects_unknown_tensor_type(dd_test* t)
{
	static const uint32_t codes[] =
		{LLMCPU_GGML_IQ2_XXS, LLMCPU_GGML_IQ4_XS, LLMCPU_GGML_Q4_0_8_8, LLMCPU_GGML_TQ2_0, 36, UINT32_C(0xFFFF)};
	static const uint64_t dims[] = {256};
	for (size_t i = 0; i < sizeof codes / sizeof codes[0]; ++i)
	{
		llmcpu_test_gguf b;
		llmcpu_gguf g;
		dd_slice_u8 block;
		dd_error error;
		memset(&g, 0, sizeof g);
		memset(&error, 0, sizeof error);
		llmcpu_test_gguf_begin(t, &b);
		llmcpu_test_gguf_tensor_typed(&b, "w", codes[i], (dd_view_u64){dims, 1}, 256);
		DD_EXPECT_STATUS(t, DD_MALFORMED, parse_gguf(t, llmcpu_test_gguf_bytes(&b), &block, &g, &error));
		DD_EXPECT(t, error.status == DD_MALFORMED && g.tensors.len == 0 && strstr(error.text, "block layout") != NULL);
		llmcpu_test_bytes_free(t, block);
		llmcpu_test_gguf_end(&b);
	}
}

/* A quantized row must be whole blocks, as ggml requires. A row a block short is refused even when the file holds the
 * bytes a floored count would give it (68 for Q8_0's [33, 2]); the same type with whole rows, [32, 2], parses, and its
 * data is the bytes its blocks take. */
static void test_gguf_rejects_rows_that_are_not_whole_blocks(dd_test* t)
{
	static const uint64_t short_row[] = {33, 2};
	static const uint64_t short_q6[] = {128, 2};
	static const uint64_t whole_row[] = {32, 2};
	static const struct
	{
		uint32_t ggml_type;
		dd_view_u64 dims;
		size_t data_bytes;
	} bad[] = {
		{LLMCPU_GGML_Q8_0, {short_row, 2}, 68},
		{LLMCPU_GGML_Q6_K, {short_q6, 2}, 210},
	};
	for (size_t i = 0; i < sizeof bad / sizeof bad[0]; ++i)
	{
		llmcpu_test_gguf b;
		llmcpu_gguf g;
		dd_slice_u8 block;
		dd_error error;
		memset(&g, 0, sizeof g);
		memset(&error, 0, sizeof error);
		llmcpu_test_gguf_begin(t, &b);
		llmcpu_test_gguf_tensor_typed(&b, "w", bad[i].ggml_type, bad[i].dims, bad[i].data_bytes);
		DD_EXPECT_STATUS(t, DD_MALFORMED, parse_gguf(t, llmcpu_test_gguf_bytes(&b), &block, &g, &error));
		DD_EXPECT(t, error.status == DD_MALFORMED && g.tensors.len == 0 && strstr(error.text, "whole") != NULL);
		llmcpu_test_bytes_free(t, block);
		llmcpu_test_gguf_end(&b);
	}
	{
		const size_t want = 2 * 34; /* two rows of one Q8_0 block each */
		llmcpu_test_gguf b;
		llmcpu_gguf g;
		dd_slice_u8 block;
		dd_error error;
		memset(&g, 0, sizeof g);
		memset(&error, 0, sizeof error);
		llmcpu_test_gguf_begin(t, &b);
		llmcpu_test_gguf_tensor_typed(&b, "w", LLMCPU_GGML_Q8_0, (dd_view_u64){whole_row, 2}, want);
		if (DD_EXPECT_OK(t, parse_gguf(t, llmcpu_test_gguf_bytes(&b), &block, &g, &error)) &&
		    DD_EXPECT(t, g.tensors.len == 1 && g.tensors.p[0].ggml_type == LLMCPU_GGML_Q8_0))
		{
			DD_EXPECT(t, llmcpu_gguf_tensor_data(&g, 0).len == want);
		}
		llmcpu_test_bytes_free(t, block);
		llmcpu_test_gguf_end(&b);
	}
}

/* A quantized tensor's bytes are the blocks its shape wants: a file that holds one byte fewer is refused as cut short,
 * and the same tensor with all its bytes parses. */
static void test_gguf_rejects_quantized_data_past_end(dd_test* t)
{
	static const uint64_t dims[] = {64, 2}; /* Q8_0: two rows of two 34-byte blocks */
	const size_t want = 2 * 2 * 34;
	for (size_t i = 0; i < 2; ++i)
	{
		llmcpu_test_gguf b;
		llmcpu_gguf g;
		dd_slice_u8 block;
		dd_error error;
		memset(&g, 0, sizeof g);
		memset(&error, 0, sizeof error);
		llmcpu_test_gguf_begin(t, &b);
		llmcpu_test_gguf_tensor_typed(&b, "w", LLMCPU_GGML_Q8_0, (dd_view_u64){dims, 2}, want - (i == 0 ? 1 : 0));
		if (i == 0)
		{
			DD_EXPECT_STATUS(t, DD_MALFORMED, parse_gguf(t, llmcpu_test_gguf_bytes(&b), &block, &g, &error));
			DD_EXPECT(t, strstr(error.text, "outside the file") != NULL && g.tensors.len == 0);
		}
		else if (DD_EXPECT_OK(t, parse_gguf(t, llmcpu_test_gguf_bytes(&b), &block, &g, &error)))
		{
			DD_EXPECT(t, g.tensors.len == 1 && llmcpu_gguf_tensor_data(&g, 0).len == want);
		}
		llmcpu_test_bytes_free(t, block);
		llmcpu_test_gguf_end(&b);
	}
}

static const dd_test_case llmcpu_gguf_cases[] = {
	{"gguf_parse_in_memory", test_gguf_parse_in_memory},
	{"gguf_rejects_oversized_array", test_gguf_rejects_oversized_array},
	{"gguf_rejects_deep_array_nesting", test_gguf_rejects_deep_array_nesting},
	{"gguf_rejects_metadata_bomb", test_gguf_rejects_metadata_bomb},
	{"gguf_rejects_impossible_shapes", test_gguf_rejects_impossible_shapes},
	{"gguf_rejects_every_truncation", test_gguf_rejects_every_truncation},
	{"gguf_rejects_data_outside_file", test_gguf_rejects_data_outside_file},
	{"gguf_layout_counts_whole_blocks", test_gguf_layout_counts_whole_blocks},
	{"gguf_layout_refuses_uncountable", test_gguf_layout_refuses_uncountable},
	{"gguf_rejects_unknown_tensor_type", test_gguf_rejects_unknown_tensor_type},
	{"gguf_rejects_rows_that_are_not_whole_blocks", test_gguf_rejects_rows_that_are_not_whole_blocks},
	{"gguf_rejects_quantized_data_past_end", test_gguf_rejects_quantized_data_past_end},
};

const dd_test_suite llmcpu_gguf_suite = {"llmcpu_gguf", llmcpu_gguf_cases,
                                         sizeof llmcpu_gguf_cases / sizeof llmcpu_gguf_cases[0]};
