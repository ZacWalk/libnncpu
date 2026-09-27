/* llmcpu_test_support.h - what llmcpu's suites share: the test host and its fakes, dispatches over the system's threads
 * and over one, a stream of numbers, memory from a test's tally, weights and their kernels, and GGUF files built in
 * memory - metadata, F32 tensors and whole synthetic models - with the vocabularies and models made from them.
 *
 * The system's part - executable memory, a clock and threads - is in the fenced llmcpu_test_host_win.c and
 * llmcpu_test_host_posix.c, one of which CMake builds; llmcpu_test_support.c holds the rest. Everything a helper
 * allocates comes from the test's tally and is given back by the helper's own free. */

#ifndef LLMCPU_TEST_SUPPORT_H
#define LLMCPU_TEST_SUPPORT_H

#include "dd_test.h"

#include "gguf.h"
#include "jit_kernel.h"
#include "llmcpu.h"
#include "model.h"
#include "runtime.h"
#include "tokenizer.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* ---- the system, from the fenced test host ------------------------------------------------------------------------ */

/* Executable memory and a monotonic clock, as llmcpu_host's functions take them; ctx is unused. */
dd_slice_u8 llmcpu_test_system_exec_alloc(void* ctx, size_t bytes);
bool llmcpu_test_system_exec_seal(void* ctx, dd_slice_u8 code);
void llmcpu_test_system_exec_free(void* ctx, dd_slice_u8 code);
void llmcpu_test_system_exec_flush(void* ctx, dd_view_u8 code);
uint64_t llmcpu_test_system_clock(void* ctx);

/* How many threads a dispatch over the system's threads starts, from 1 to LLMCPU_TEST_MAX_THREADS. */
enum
{
	LLMCPU_TEST_MAX_THREADS = 16
};

typedef struct llmcpu_test_pool
{
	uint32_t width;
} llmcpu_test_pool;

/* A dispatch over pool, which must outlive it: its run starts pool->width threads, thread w running the tasks w,
 * w + width, ... as worker w, and returns once every thread has finished. A thread that cannot be started runs its
 * tasks on the calling thread. */
dd_dispatch llmcpu_test_threads(llmcpu_test_pool* pool);

/* ---- the test host ------------------------------------------------------------------------------------------------ */

/* What a test host saw, and what it refuses. */
typedef struct llmcpu_test_host_state
{
	bool refuse_alloc;           /* exec_alloc answers nothing */
	bool refuse_seal;            /* exec_seal answers false */
	int32_t regions;             /* regions handed out and not yet given back */
	uint32_t seals;              /* exec_seal calls */
	uint32_t notes;              /* log calls */
	llmcpu_log_level last_level; /* the last note's level and text */
	char last_note[256];
} llmcpu_test_host_state;

/* A host table over the system's executable memory and clock that counts what it is asked in state, which must outlive
 * every model made with it, and refuses what state says. */
llmcpu_host llmcpu_test_host(llmcpu_test_host_state* state);

/* A dispatch on the calling thread that runs its tasks last first, task i as worker i % width: the split paths, on one
 * thread, in an order no pool keeps. runs counts the tasks it ran. */
typedef struct llmcpu_test_scramble
{
	uint32_t width;
	uint64_t runs;
} llmcpu_test_scramble;

dd_dispatch llmcpu_test_scrambled(llmcpu_test_scramble* scramble);

/* Skips the test, and answers false, on a CPU that cannot run llmcpu. */
bool llmcpu_test_cpu(dd_test* t);

/* ---- numbers ------------------------------------------------------------------------------------------------------ */

/* A deterministic stream, the same on every host. */
typedef struct llmcpu_test_random
{
	uint64_t state;
} llmcpu_test_random;

llmcpu_test_random llmcpu_test_random_make(uint64_t seed);
uint32_t llmcpu_test_next(llmcpu_test_random* r);
/* Uniform in [lo, hi). */
float llmcpu_test_uniform(llmcpu_test_random* r, float lo, float hi);
/* Normal, of mean 0 and deviation 1. */
float llmcpu_test_normal(llmcpu_test_random* r);
/* Fills values uniformly from [lo, hi). */
void llmcpu_test_fill(llmcpu_test_random* r, dd_slice_f32 values, float lo, float hi);

/* Whether a and b agree within rel_tol of the larger of their magnitudes, or of 1. */
bool llmcpu_test_close(float a, float b, float rel_tol);

/* ---- memory from the test's tally --------------------------------------------------------------------------------- */

/* bytes zeroed bytes, aligned to 16; empty, with the test failed, when refused. Freed with llmcpu_test_bytes_free. */
dd_slice_u8 llmcpu_test_bytes(dd_test* t, size_t bytes);
void llmcpu_test_bytes_free(dd_test* t, dd_slice_u8 bytes);

/* count zeroed floats; empty, with the test failed, when refused. */
dd_slice_f32 llmcpu_test_floats(dd_test* t, size_t count);
void llmcpu_test_floats_free(dd_test* t, dd_slice_f32 values);

/* A growable arena over the test's tally. Freed with dd_arena_free. */
void llmcpu_test_arena(dd_test* t, dd_arena* arena);

static inline dd_view_f32 llmcpu_test_view(dd_slice_f32 s)
{
	dd_view_f32 v;
	v.p = s.p;
	v.len = s.len;
	return v;
}

/* ---- weights and their kernels ------------------------------------------------------------------------------------ */

/* A rows x cols weight as the loader describes one, over data: ne[0] = cols, ne[1] = rows, and the strides set_shape
 * gives them. Its kernel slots are empty until llmcpu_test_kernels_build() fills them. */
llmcpu_tensor llmcpu_test_matrix(llmcpu_type type, uint32_t rows, uint32_t cols, const void* data);

/* The kernels of a test: a cache whose table is in an arena of its own and whose code is in one region from the test
 * host. It must not move while open. */
typedef struct llmcpu_test_kernels
{
	llmcpu_test_host_state state;
	llmcpu_host host;
	dd_arena arena;
	llmcpu_jit_cache cache;
	bool open;
} llmcpu_test_kernels;

/* An empty cache for capacity kernels; false, with the test failed, when it cannot be made. */
bool llmcpu_test_kernels_open(dd_test* t, llmcpu_test_kernels* k, size_t capacity);
/* The kernels of a, and of b when it is not null, built as the loader builds them - a plan of their distinct keys, a
 * cache of that size, every kernel slot filled, the region sealed once. On failure the test fails and nothing is left
 * open; on success the caller closes the kernels. */
bool llmcpu_test_kernels_build(dd_test* t, llmcpu_test_kernels* k, llmcpu_tensor* a, llmcpu_tensor* b);
void llmcpu_test_kernels_close(llmcpu_test_kernels* k);

/* The split layouts in one block from the tally: Q8_0's quants then its BF16 scales; Q4_S's nibbles, then its scales
 * and biases. */
dd_slice_u8 llmcpu_test_pack_q8(dd_test* t, dd_view_u8 qs, dd_view_u16 scales);
dd_slice_u8 llmcpu_test_pack_q4(dd_test* t, dd_view_u8 qs, dd_view_u16 scales, dd_view_u16 biases);

/* ---- GGUF files built in memory ----------------------------------------------------------------------------------- */

/* A list of C strings. */
typedef struct llmcpu_test_strings
{
	const char* const* p;
	size_t len;
} llmcpu_test_strings;

typedef struct llmcpu_test_tensor
{
	dd_string name;
	uint32_t n_dims;
	uint32_t ggml_type; /* the file's type code: 0, F32, unless a test says otherwise */
	uint64_t ne[LLMCPU_MAX_DIMS];
	dd_view_u8 data;
} llmcpu_test_tensor;

/* A GGUF file being built: its metadata and F32 tensors, all in an arena over the test's tally. A failed step marks it
 * failed, and llmcpu_test_gguf_bytes() then answers nothing. */
typedef struct llmcpu_test_gguf
{
	dd_test* t;
	dd_arena arena;
	dd_memory_file kvs;
	uint64_t n_kv;
	llmcpu_test_tensor* tensors; /* in the arena */
	size_t n_tensors;
	size_t tensors_cap;
	dd_view_u8 file; /* the file, once llmcpu_test_gguf_bytes() has assembled it */
	bool failed;
} llmcpu_test_gguf;

void llmcpu_test_gguf_begin(dd_test* t, llmcpu_test_gguf* g);
void llmcpu_test_gguf_end(llmcpu_test_gguf* g);

/* Metadata: a key with its type code and value bytes as they are, or a typed value. */
void llmcpu_test_gguf_raw(llmcpu_test_gguf* g, const char* key, uint32_t type, dd_view_u8 value);
void llmcpu_test_gguf_u32(llmcpu_test_gguf* g, const char* key, uint32_t value);
void llmcpu_test_gguf_f32(llmcpu_test_gguf* g, const char* key, float value);
void llmcpu_test_gguf_str(llmcpu_test_gguf* g, const char* key, const char* value);
void llmcpu_test_gguf_strs(llmcpu_test_gguf* g, const char* key, llmcpu_test_strings values);
void llmcpu_test_gguf_i32s(llmcpu_test_gguf* g, const char* key, dd_view_i32 values);
void llmcpu_test_gguf_f32s(llmcpu_test_gguf* g, const char* key, dd_view_f32 values);
void llmcpu_test_gguf_bools(llmcpu_test_gguf* g, const char* key, dd_view_u8 values);

/* An F32 tensor of ne0 values a row and ne1 rows (ne1 0: one dimension): its data, zeroed, for the caller to fill. */
dd_slice_f32 llmcpu_test_gguf_tensor(llmcpu_test_gguf* g, const char* name, uint64_t ne0, uint64_t ne1);
/* An F32 tensor of any shape, with data_bytes of zeros as its data whatever the shape says. */
void llmcpu_test_gguf_tensor_raw(llmcpu_test_gguf* g, const char* name, dd_view_u64 dims, size_t data_bytes);
/* A tensor of the file's type code ggml_type, of any shape, with data_bytes of zeros as its data: a test can give a
   file a type or a shape that the index must refuse, or a size the shape does not want. */
void llmcpu_test_gguf_tensor_typed(llmcpu_test_gguf* g, const char* name, uint32_t ggml_type, dd_view_u64 dims,
                                   size_t data_bytes);

/* The whole file, assembled once - header, metadata, tensor descriptors, data on 32-byte boundaries - in the builder's
 * arena, 64-byte aligned, valid until llmcpu_test_gguf_end(); empty when a step failed. */
dd_view_u8 llmcpu_test_gguf_bytes(llmcpu_test_gguf* g);

/* ---- vocabularies ------------------------------------------------------------------------------------------------- */

/* A token for a vocabulary: its text and its GGUF token type (1 normal, 3 control, 4 user-defined). */
typedef struct llmcpu_test_token
{
	const char* text;
	int32_t type;
} llmcpu_test_token;

typedef struct llmcpu_test_tokens
{
	const llmcpu_test_token* p;
	size_t len;
} llmcpu_test_tokens;

/* A pair of strings: a key and its value. */
typedef struct llmcpu_test_pair
{
	const char* key;
	const char* value;
} llmcpu_test_pair;

typedef struct llmcpu_test_pairs
{
	const llmcpu_test_pair* p;
	size_t len;
} llmcpu_test_pairs;

/* Writes a GGUF holding just a tokenizer into g: tokens with descending scores, string metadata and, for byte-level
 * BPE, merges (empty for none). */
void llmcpu_test_gguf_vocab(llmcpu_test_gguf* g, llmcpu_test_tokens tokens, llmcpu_test_pairs strings,
                            llmcpu_test_strings merges);
/* The same, with token types written as a UINT32 array, as some converters write them. */
void llmcpu_test_gguf_vocab_uint32_types(llmcpu_test_gguf* g, llmcpu_test_tokens tokens, llmcpu_test_pairs strings,
                                         llmcpu_test_strings merges);

/* A vocabulary read as the loader reads one: the file, its GGUF index and its tokenizer's tables, all from the test's
 * tally. It must not move once loaded. */
typedef struct llmcpu_test_vocab
{
	dd_test* t;
	llmcpu_test_gguf file;
	dd_arena arena;
	llmcpu_gguf g;
	llmcpu_tokenizer tok;
	bool ready;
} llmcpu_test_vocab;

/* Starts a vocabulary whose file the caller then writes into v->file. */
void llmcpu_test_vocab_begin(dd_test* t, llmcpu_test_vocab* v);
/* Parses v->file and reads its tokenizer; false, with the test failed, when either is refused. */
bool llmcpu_test_vocab_load(llmcpu_test_vocab* v);
void llmcpu_test_vocab_end(llmcpu_test_vocab* v);

/* The tokens of text, into out: how many there are (all written when out holds them), or SIZE_MAX, with the test
 * failed, when the encoder refuses. */
size_t llmcpu_test_vocab_encode(llmcpu_test_vocab* v, const char* text, bool add_bos, llmcpu_slice_token out);

/* Whether the string s reads as the C string text. */
bool llmcpu_test_is_text(dd_string s, const char* text);

/* ---- synthetic models --------------------------------------------------------------------------------------------- */

enum
{
	LLMCPU_TEST_TINY_EMBD = 64,
	LLMCPU_TEST_TINY_VOCAB = 30,
	LLMCPU_TEST_TINY_EXPERTS = 6,
	LLMCPU_TEST_TINY_EXPERTS_USED = 2,
	LLMCPU_TEST_TINY_EXPERT_FF = 32
};

/* Qwen3.5 in miniature: three Gated DeltaNet layers, then one gated attention layer, and a trailing multi-token-
 * prediction block that the loader must skip. Random F32 weights; a 30-token byte-level vocabulary. conv_kernel is
 * the number of convolution taps. extra, when not null, names a tensor to add that llmcpu has no use for. */
void llmcpu_test_gguf_tiny_qwen35(llmcpu_test_gguf* g, uint32_t conv_kernel, const char* extra);
/* The same layers with Qwen3.6's mixture of experts: a gated shared expert in the dense MLP's place, and a router that
 * picks LLMCPU_TEST_TINY_EXPERTS_USED experts a token. */
void llmcpu_test_gguf_tiny_qwen35moe(llmcpu_test_gguf* g);
/* A dense Qwen3 in miniature with two attention layers, the first sliding over window keys, the second global. */
void llmcpu_test_gguf_tiny_qwen3(llmcpu_test_gguf* g, int32_t window);
/* The same with feed-forward layers n_ff wide and no sliding window. */
void llmcpu_test_gguf_tiny_qwen3_ff(llmcpu_test_gguf* g, uint32_t n_ff);

/* The tokens the model tests run: eleven of the tiny vocabulary, and the i-th of a long run of them. */
llmcpu_token llmcpu_test_tiny_token(int32_t i);
extern const llmcpu_token llmcpu_test_tiny_tokens[11];

/* A model made from a synthetic file, with the test host and a dispatch; the file, the model and its scratch are the
 * test's. It must not move while made. */
typedef struct llmcpu_test_model
{
	dd_test* t;
	llmcpu_test_gguf file;
	llmcpu_test_host_state state;
	llmcpu_test_pool pool;
	dd_arena scratch;
	llmcpu_model* model;
} llmcpu_test_model;

/* Starts a model whose file the caller then writes into m->file; threads is the dispatch's width (1: the calling
 * thread). */
void llmcpu_test_model_begin(dd_test* t, llmcpu_test_model* m, uint32_t threads);
/* Makes the model of m->file with weights; the status llmcpu_model_create() returned, error filled. */
dd_status llmcpu_test_model_make(llmcpu_test_model* m, llmcpu_weight_format weights, dd_error* error);
void llmcpu_test_model_end(llmcpu_test_model* m);

/* A cache of n_ctx positions and n_batch tokens a pass, carved for the model from an arena of its own over the tally. */
typedef struct llmcpu_test_kv
{
	dd_arena arena;
	llmcpu_model_kv_cache cache;
	bool ready;
} llmcpu_test_kv;

bool llmcpu_test_kv_make(dd_test* t, const llmcpu_model* m, int32_t n_ctx, int32_t n_batch, bool kv_f32,
                         llmcpu_test_kv* kv);
void llmcpu_test_kv_end(llmcpu_test_kv* kv);

/* One forward pass over tokens from position pos, as a session runs its batches. */
bool llmcpu_test_forward(const llmcpu_model* m, llmcpu_model_kv_cache* cache, llmcpu_view_token tokens, int32_t pos);

#endif
