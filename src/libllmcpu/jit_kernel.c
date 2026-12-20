/* jit_kernel.c - the kernels of a model, all emitted into one executable region; see jit_kernel.h. Fenced: it builds
 * JIT code and places it. */

#include "jit_kernel.h"

#include "emitter_x64.h"
#include "jit_buffer.h"
#include "jit_ops.h"
#include "llmcpu_base.h"
#include "runtime.h"

#include <string.h>

/* The key a kernel is cached under. The families keyed by cols alone carry rows 0, and DOT_F32 carries neither. */
static llmcpu_jit_key jit_key_of(llmcpu_jit_family family, uint32_t rows, uint32_t cols)
{
	llmcpu_jit_key key = {family, rows, cols};
	switch (family)
	{
	case LLMCPU_JIT_DOT_F32:
		key.rows = 0;
		key.cols = 0;
		break;
	case LLMCPU_JIT_GEMV_Q8_0_1ROW:
	case LLMCPU_JIT_GEMV_Q8_0_3TOK:
	case LLMCPU_JIT_GEMV_Q4_S_1ROW:
	case LLMCPU_JIT_GEMV_Q4_S_3TOK: key.rows = 0; break;
	case LLMCPU_JIT_GEMV_F32:
	case LLMCPU_JIT_GEMV_BF16W:
	case LLMCPU_JIT_GEMV_BF16W_4ROW: break;
	}
	return key;
}

static bool jit_key_eq(llmcpu_jit_key a, llmcpu_jit_key b)
{
	return a.family == b.family && a.rows == b.rows && a.cols == b.cols;
}

static size_t jit_key_hash(llmcpu_jit_key key)
{
	uint64_t h = ((uint64_t)key.rows << 32) | key.cols;
	h ^= (uint64_t)key.family * UINT64_C(0x9E3779B97F4A7C15);
	h ^= h >> 31;
	h *= UINT64_C(0xBF58476D1CE4E5B9);
	h ^= h >> 29;
	return (size_t)h;
}

static size_t jit_find_index(const llmcpu_jit_cache* cache, llmcpu_jit_key key)
{
	for (size_t i = 0; i < cache->count; ++i)
	{
		if (jit_key_eq(cache->entries[i].key, key))
		{
			return i;
		}
	}
	return SIZE_MAX;
}

static dd_status jit_build(llmcpu_x64_emitter* e, llmcpu_jit_family family, uint32_t rows, uint32_t cols,
                           dd_error* error)
{
	switch (family)
	{
	case LLMCPU_JIT_DOT_F32: return llmcpu_build_dot_f32(e, error);
	case LLMCPU_JIT_GEMV_F32: return llmcpu_build_gemv_f32(e, rows, cols, error);
	case LLMCPU_JIT_GEMV_BF16W: return llmcpu_build_gemv_bf16w_f32x(e, rows, cols, error);
	case LLMCPU_JIT_GEMV_BF16W_4ROW: return llmcpu_build_gemv_bf16w_f32x_4row(e, rows, cols, error);
	case LLMCPU_JIT_GEMV_Q8_0_1ROW: return llmcpu_build_gemv_q8_0_f32x_1row(e, cols, error);
	case LLMCPU_JIT_GEMV_Q8_0_3TOK: return llmcpu_build_gemv_q8_0_f32x_3tok(e, cols, error);
	case LLMCPU_JIT_GEMV_Q4_S_1ROW: return llmcpu_build_gemv_q4_s_f32x_1row(e, cols, error);
	case LLMCPU_JIT_GEMV_Q4_S_3TOK: return llmcpu_build_gemv_q4_s_f32x_3tok(e, cols, error);
	}
	return dd_fail(error, DD_INVALID_ARGUMENT, (dd_string)DD_STR("unknown kernel family"));
}

/* The kernel at `offset` in the region as a function pointer: the one conversion from data to code in the JIT. It may
 * be called only once the region is sealed. */
static llmcpu_kernel_fn jit_fn_at(dd_slice_u8 mem, size_t offset)
{
	LLMCPU_CHECK(offset < mem.len);
	uint8_t* code = mem.p + offset;
	llmcpu_kernel_fn fn;
	memcpy(&fn, &code, sizeof fn);
	return fn;
}

size_t llmcpu_jit_cache_bytes(size_t capacity)
{
	size_t entries, total;
	if (capacity == 0)
	{
		return 0;
	}
	if (!dd_mul_size(capacity, sizeof(llmcpu_jit_entry), &entries))
	{
		return SIZE_MAX;
	}
	if (!dd_add_size(entries, _Alignof(llmcpu_jit_entry) - 1, &total))
	{
		return SIZE_MAX;
	}
	return total;
}

dd_status llmcpu_jit_cache_init(llmcpu_jit_cache* cache, const llmcpu_host* host, size_t capacity, dd_arena* arena,
                                dd_error* error)
{
	LLMCPU_CHECK(cache != NULL && host != NULL && arena != NULL);
	*cache = (llmcpu_jit_cache){0};
	if (host->exec_alloc == NULL || host->exec_seal == NULL || host->exec_free == NULL || host->exec_flush == NULL)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("the host gives no executable memory: llmcpu_host's exec functions are null"));
	}
	size_t bytes;
	if (!dd_mul_size(capacity, LLMCPU_JIT_KERNEL_MAX, &bytes))
	{
		return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("the kernel region is too large"));
	}

	llmcpu_jit_entry* entries = NULL;
	if (capacity != 0)
	{
		entries = (llmcpu_jit_entry*)dd_arena_array(arena, capacity, sizeof *entries, _Alignof(llmcpu_jit_entry));
		if (entries == NULL)
		{
			return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("no room for the kernel table"));
		}
	}
	const dd_status status = llmcpu_jit_region_alloc(&cache->region, host, bytes, error);
	if (status != DD_OK)
	{
		return status;
	}
	cache->entries = entries;
	cache->capacity = capacity;
	return DD_OK;
}

void llmcpu_jit_cache_free(llmcpu_jit_cache* cache)
{
	if (cache == NULL)
	{
		return;
	}
	llmcpu_jit_region_free(&cache->region);
	cache->entries = NULL;
	cache->count = 0;
	cache->capacity = 0;
}

/* The offset of the kernel for `key`: emitted after the others unless the cache holds it already. */
static dd_status jit_place(llmcpu_jit_cache* cache, llmcpu_jit_key key, size_t* offset, dd_error* error)
{
	const size_t i = jit_find_index(cache, key);
	if (i != SIZE_MAX)
	{
		*offset = cache->entries[i].offset;
		return DD_OK;
	}
	if (cache->count == cache->capacity)
	{
		return dd_fail(error, DD_LIMIT, (dd_string)DD_STR("the kernel table is full"));
	}

	size_t start;
	dd_slice_u8 room;
	dd_status status = llmcpu_jit_region_room(&cache->region, &start, &room, error);
	if (status != DD_OK)
	{
		return status;
	}
	llmcpu_x64_emitter e;
	llmcpu_x64_emitter_init(&e, room);
	status = jit_build(&e, key.family, key.rows, key.cols, error);
	if (status != DD_OK)
	{
		return status;
	}
	LLMCPU_CHECK(!e.overflow);
	llmcpu_jit_region_claim(&cache->region, start, llmcpu_x64_emitter_len(&e));
	cache->entries[cache->count].key = key;
	cache->entries[cache->count].offset = start;
	++cache->count;
	*offset = start;
	return DD_OK;
}

dd_status llmcpu_jit_ensure(llmcpu_jit_cache* cache, llmcpu_jit_family family, uint32_t rows, uint32_t cols,
                            dd_error* error)
{
	LLMCPU_CHECK(cache != NULL && (uint32_t)family < (uint32_t)LLMCPU_JIT_FAMILY_COUNT);
	if (cache->region.sealed)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, (dd_string)DD_STR("the kernel cache is sealed"));
	}
	size_t offset;
	return jit_place(cache, jit_key_of(family, rows, cols), &offset, error);
}

llmcpu_kernel_fn llmcpu_jit_find(const llmcpu_jit_cache* cache, llmcpu_jit_family family, uint32_t rows, uint32_t cols)
{
	LLMCPU_CHECK(cache != NULL);
	const size_t i = jit_find_index(cache, jit_key_of(family, rows, cols));
	return i != SIZE_MAX ? jit_fn_at(cache->region.mem, cache->entries[i].offset) : NULL;
}

static dd_status check_dims(uint32_t rows, uint32_t cols, dd_error* error)
{
	if (rows <= LLMCPU_JIT_MAX_DIM && cols <= LLMCPU_JIT_MAX_DIM)
	{
		return DD_OK;
	}
	return dd_fail(error, DD_UNSUPPORTED, (dd_string)DD_STR("a tensor dimension is too large for a JIT kernel"));
}

/* A kernel a matrix calls: the slot it fills, and the family and shape it is keyed by. */
typedef struct jit_need
{
	llmcpu_kernel_slot slot;
	llmcpu_jit_family family;
	uint32_t rows;
	uint32_t cols;
} jit_need;

/* The kernels a BF16 matrix calls. ROW covers the whole matrix, as the original's get_gemv_bf16w_f32x(rows, cols)
 * chose it: the 4-row builder when rows is a multiple of 4, the plain one otherwise. ROW4 is the 4-row kernel for one
 * group of four rows, which the parallel and batched paths walk. */
static dd_status bf16_needs(uint32_t rows, uint32_t cols, jit_need* needs, size_t* n, dd_error* error)
{
	if (rows == 0 || cols == 0 || cols % 8 != 0)
	{
		return DD_OK;
	}
	const dd_status status = check_dims(rows, cols, error);
	if (status != DD_OK)
	{
		return status;
	}
	const bool four = rows % 4 == 0;
	needs[0] = (jit_need){LLMCPU_KERNEL_ROW, four ? LLMCPU_JIT_GEMV_BF16W_4ROW : LLMCPU_JIT_GEMV_BF16W, rows, cols};
	*n = 1;
	if (four)
	{
		needs[1] = (jit_need){LLMCPU_KERNEL_ROW4, LLMCPU_JIT_GEMV_BF16W_4ROW, 4, cols};
		*n = 2;
	}
	return DD_OK;
}

/* The kernels a quantised matrix calls: its 1-row and 3-token kernels, both keyed by cols. */
static dd_status quant_needs(uint32_t rows, uint32_t cols, llmcpu_jit_family row_family, llmcpu_jit_family tok3_family,
                             jit_need* needs, size_t* n, dd_error* error)
{
	if (rows == 0 || cols == 0)
	{
		return DD_OK;
	}
	if (cols % 32 != 0)
	{
		return dd_fail(error, DD_MALFORMED, (dd_string)DD_STR("a quantised row is not a multiple of 32 long"));
	}
	const dd_status status = check_dims(rows, cols, error);
	if (status != DD_OK)
	{
		return status;
	}
	needs[0] = (jit_need){LLMCPU_KERNEL_ROW, row_family, 0, cols};
	needs[1] = (jit_need){LLMCPU_KERNEL_TOK3, tok3_family, 0, cols};
	*n = 2;
	return DD_OK;
}

/* The kernels a weight of `type` and shape rows x cols calls, or the error prepare reports for it. */
static dd_status jit_needs(llmcpu_type type, uint32_t rows, uint32_t cols, jit_need* needs, size_t* n, dd_error* error)
{
	*n = 0;
	switch (type)
	{
	case LLMCPU_TYPE_BF16: return bf16_needs(rows, cols, needs, n, error);
	case LLMCPU_TYPE_Q8_0:
		return quant_needs(rows, cols, LLMCPU_JIT_GEMV_Q8_0_1ROW, LLMCPU_JIT_GEMV_Q8_0_3TOK, needs, n, error);
	case LLMCPU_TYPE_Q4_S:
		return quant_needs(rows, cols, LLMCPU_JIT_GEMV_Q4_S_1ROW, LLMCPU_JIT_GEMV_Q4_S_3TOK, needs, n, error);
	case LLMCPU_TYPE_F32:
	case LLMCPU_TYPE_F16:
	case LLMCPU_TYPE_I32: break;
	}
	return DD_OK;
}

/* The table of a plan that holds `max_keys` keys: a power of two at least twice that, so it never fills. 0 for none,
 * SIZE_MAX when that overflows. */
static size_t jit_plan_slots(size_t max_keys)
{
	size_t slots = 1;
	if (max_keys == 0)
	{
		return 0;
	}
	if (max_keys > SIZE_MAX / 4)
	{
		return SIZE_MAX;
	}
	while (slots < 2 * max_keys)
	{
		slots *= 2;
	}
	return slots;
}

size_t llmcpu_jit_plan_bytes(size_t max_matrices)
{
	size_t max_keys, n_slots, bytes;
	if (!dd_mul_size(max_matrices, LLMCPU_KERNEL_SLOTS, &max_keys))
	{
		return SIZE_MAX;
	}
	n_slots = jit_plan_slots(max_keys);
	if (n_slots == 0)
	{
		return 0;
	}
	if (!dd_mul_size(n_slots, sizeof(llmcpu_jit_plan_slot), &bytes))
	{
		return SIZE_MAX;
	}
	if (!dd_add_size(bytes, _Alignof(llmcpu_jit_plan_slot) - 1, &bytes))
	{
		return SIZE_MAX;
	}
	return bytes;
}

void llmcpu_jit_plan_init(llmcpu_jit_plan* plan, dd_arena* scratch, size_t max_matrices)
{
	LLMCPU_CHECK(plan != NULL && scratch != NULL);
	size_t max_keys;
	*plan = (llmcpu_jit_plan){0};
	if (!dd_mul_size(max_matrices, LLMCPU_KERNEL_SLOTS, &max_keys))
	{
		max_keys = SIZE_MAX;
	}
	plan->max_keys = max_keys;
	plan->n_slots = jit_plan_slots(max_keys);
	if (plan->n_slots == 0)
	{
		return;
	}
	plan->slots = (llmcpu_jit_plan_slot*)dd_arena_array(scratch, plan->n_slots, sizeof *plan->slots,
	                                                    _Alignof(llmcpu_jit_plan_slot));
	if (plan->slots == NULL)
	{
		plan->n_slots = 0;
	}
}

/* Adds `key` unless the plan holds it. A plan with no table counts nothing. */
static void jit_plan_insert(llmcpu_jit_plan* plan, llmcpu_jit_key key)
{
	if (plan->n_slots == 0)
	{
		return;
	}
	const size_t mask = plan->n_slots - 1;
	size_t i = jit_key_hash(key) & mask;
	while (plan->slots[i].taken && !jit_key_eq(plan->slots[i].key, key))
	{
		i = (i + 1) & mask;
	}
	if (plan->slots[i].taken)
	{
		return;
	}
	LLMCPU_CHECK(plan->count < plan->max_keys);
	plan->slots[i].key = key;
	plan->slots[i].taken = true;
	++plan->count;
}

void llmcpu_jit_plan_add(llmcpu_jit_plan* plan, llmcpu_type type, uint32_t rows, uint32_t cols)
{
	LLMCPU_CHECK(plan != NULL);
	jit_need needs[LLMCPU_KERNEL_SLOTS];
	size_t n = 0;
	if (jit_needs(type, rows, cols, needs, &n, NULL) != DD_OK)
	{
		return;
	}
	for (size_t i = 0; i < n; ++i)
	{
		jit_plan_insert(plan, jit_key_of(needs[i].family, needs[i].rows, needs[i].cols));
	}
}

size_t llmcpu_jit_plan_count(const llmcpu_jit_plan* plan)
{
	LLMCPU_CHECK(plan != NULL);
	return plan->count;
}

dd_status llmcpu_jit_prepare_matrix(llmcpu_jit_cache* cache, llmcpu_type type, uint32_t rows, uint32_t cols,
                                    llmcpu_kernel_fn kernel_out[LLMCPU_KERNEL_SLOTS], dd_error* error)
{
	LLMCPU_CHECK(cache != NULL && kernel_out != NULL);
	if (cache->region.sealed)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, (dd_string)DD_STR("the kernel cache is sealed"));
	}
	jit_need needs[LLMCPU_KERNEL_SLOTS];
	size_t n = 0;
	dd_status status = jit_needs(type, rows, cols, needs, &n, error);
	if (status != DD_OK)
	{
		return status;
	}
	llmcpu_kernel_fn out[LLMCPU_KERNEL_SLOTS] = {NULL};
	for (size_t i = 0; i < n; ++i)
	{
		size_t offset = 0;
		status = jit_place(cache, jit_key_of(needs[i].family, needs[i].rows, needs[i].cols), &offset, error);
		if (status != DD_OK)
		{
			return status;
		}
		out[needs[i].slot] = jit_fn_at(cache->region.mem, offset);
	}
	for (size_t i = 0; i < LLMCPU_KERNEL_SLOTS; ++i)
	{
		kernel_out[i] = out[i];
	}
	return DD_OK;
}

dd_status llmcpu_jit_seal(llmcpu_jit_cache* cache, dd_error* error)
{
	LLMCPU_CHECK(cache != NULL);
	return llmcpu_jit_region_seal(&cache->region, error);
}
