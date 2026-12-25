/* mlp_tests.c - mlp's tests, through its public API alone, on synthetic networks and data: making and sizing models,
 * training them, and their checkpoints. Every model and buffer comes from the test's tally. */

#include "mlp_tests.h"

#include "mlp.h"

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum
{
	MLP_TEST_MAX_BATCH = 4, /* the largest batch any test runs: golden_bits' four samples */
	MLP_TEST_VALUES = 256   /* the most floats a test's values hold */
};

/* Floats a test holds on its stack: parameters, a batch, a row of outputs. */
typedef struct mlp_test_values
{
	size_t len;
	float v[MLP_TEST_VALUES];
} mlp_test_values;

static dd_view_i32 widths_of(const int32_t* p, size_t len)
{
	dd_view_i32 v;
	v.p = p;
	v.len = len;
	return v;
}

static dd_view_f32 f32v(const float* p, size_t len)
{
	dd_view_f32 v;
	v.p = p;
	v.len = len;
	return v;
}

static dd_slice_f32 f32s(float* p, size_t len)
{
	dd_slice_f32 s;
	s.p = p;
	s.len = len;
	return s;
}

static mlp_test_values values_of(const float* p, size_t len)
{
	mlp_test_values out;
	memset(&out, 0, sizeof out);
	out.len = len <= MLP_TEST_VALUES ? len : MLP_TEST_VALUES;
	if (out.len != 0)
	{
		memcpy(out.v, p, out.len * sizeof(float));
	}
	return out;
}

static mlp_test_values zeros(size_t len)
{
	mlp_test_values out;
	memset(&out, 0, sizeof out);
	out.len = len <= MLP_TEST_VALUES ? len : MLP_TEST_VALUES;
	return out;
}

static dd_view_f32 view_of(const mlp_test_values* values)
{
	return f32v(values->v, values->len);
}

static bool same_bits(const mlp_test_values* a, const mlp_test_values* b)
{
	return a->len == b->len && memcmp(a->v, b->v, a->len * sizeof(float)) == 0;
}

static bool finite_all(const mlp_test_values* a)
{
	for (size_t k = 0; k < a->len; ++k)
	{
		if (!isfinite(a->v[k]))
		{
			return false;
		}
	}
	return true;
}

/* A deterministic batch: values on a grid of 1/8 in [-1, 1), exact in binary32. */
static mlp_test_values grid(size_t count, uint32_t salt)
{
	mlp_test_values g = zeros(count);
	for (size_t k = 0; k < g.len; ++k)
	{
		g.v[k] = (float)((int32_t)((k * 37 + (size_t)salt * 11) % 17) - 8) / 8.0f;
	}
	return g;
}

static mlp_test_values joined(const mlp_test_values* a, const mlp_test_values* b)
{
	mlp_test_values out = *a;
	for (size_t k = 0; k < b->len && out.len < MLP_TEST_VALUES; ++k)
	{
		out.v[out.len++] = b->v[k];
	}
	return out;
}

/* FNV-1a over the values' bits, little-endian, so the hash is the same on every platform. */
static uint64_t fingerprint(const mlp_test_values* values)
{
	uint64_t hash = UINT64_C(0xcbf29ce484222325);
	for (size_t k = 0; k < values->len; ++k)
	{
		uint32_t bits;
		memcpy(&bits, &values->v[k], sizeof bits);
		for (uint32_t shift = 0; shift < 32; shift += 8)
		{
			hash ^= (bits >> shift) & 0xFFu;
			hash *= UINT64_C(0x100000001b3);
		}
	}
	return hash;
}

static uint32_t f32_bits(float value)
{
	uint32_t bits;
	memcpy(&bits, &value, sizeof bits);
	return bits;
}

static mlp_config config_for(dd_view_i32 layers, mlp_activation hidden, mlp_activation output, mlp_optimizer optimizer,
                             uint32_t seed)
{
	mlp_config config = mlp_default_config();
	config.layers = layers;
	config.max_batch = MLP_TEST_MAX_BATCH;
	config.hidden_activation = hidden;
	config.output_activation = output;
	config.optimizer = optimizer;
	config.seed = seed;
	return config;
}

static mlp_model* create_from(dd_test* t, const mlp_config* config)
{
	mlp_model* m = NULL;
	if (!DD_EXPECT_OK(t, mlp_model_create(config, t->alloc, &m, NULL)))
	{
		return NULL;
	}
	return m;
}

static mlp_model* create(dd_test* t, dd_view_i32 layers, mlp_activation hidden, mlp_activation output,
                         mlp_optimizer optimizer, uint32_t seed)
{
	const mlp_config config = config_for(layers, hidden, output, optimizer, seed);
	return create_from(t, &config);
}

/* ReLU hidden units, linear outputs, Adam and seed 7. */
static mlp_model* create_plain(dd_test* t, dd_view_i32 layers)
{
	return create(t, layers, MLP_RELU, MLP_LINEAR, MLP_ADAM, 7);
}

static void destroy(dd_test* t, mlp_model* m)
{
	mlp_model_destroy(m, t->alloc);
}

static mlp_test_values parameters_of(dd_test* t, const mlp_model* m)
{
	mlp_test_values out = zeros(0);
	if (m == NULL || !DD_EXPECT(t, mlp_parameter_count(m) <= MLP_TEST_VALUES))
	{
		return out;
	}
	out.len = mlp_parameter_count(m);
	DD_EXPECT_OK(t, mlp_parameters(m, f32s(out.v, out.len)));
	return out;
}

static mlp_test_values gradients_of(dd_test* t, const mlp_model* m)
{
	mlp_test_values out = zeros(0);
	if (m == NULL || !DD_EXPECT(t, mlp_parameter_count(m) <= MLP_TEST_VALUES))
	{
		return out;
	}
	out.len = mlp_parameter_count(m);
	DD_EXPECT_OK(t, mlp_gradients(m, f32s(out.v, out.len)));
	return out;
}

/* The outputs of one forward pass; none when it is refused. */
static mlp_test_values forward(mlp_model* m, const mlp_test_values* inputs)
{
	mlp_test_values out = zeros(inputs->len / mlp_input_size(m) * mlp_output_size(m));
	if (mlp_forward(m, view_of(inputs), f32s(out.v, out.len), NULL) != DD_OK)
	{
		out.len = 0;
	}
	return out;
}

/* One forward pass, backward with the given output gradients, and a step. */
static bool train(mlp_model* m, const mlp_test_values* inputs, const mlp_test_values* output_gradients)
{
	mlp_test_values outputs = zeros(output_gradients->len);
	return mlp_forward(m, view_of(inputs), f32s(outputs.v, outputs.len), NULL) == DD_OK &&
	       mlp_backward(m, view_of(output_gradients), NULL) == DD_OK && mlp_step(m, NULL) == DD_OK;
}

/* len bytes from the test's tally; empty, with the test failed, when refused. */
static dd_slice_u8 test_bytes(dd_test* t, size_t len)
{
	uint8_t* p;
	if (len == 0)
	{
		return dd_slice_u8_make(NULL, 0);
	}
	p = (uint8_t*)dd_alloc(t->alloc, len);
	DD_EXPECT(t, p != NULL);
	return dd_slice_u8_make(p, p != NULL ? len : 0);
}

static void test_bytes_free(dd_test* t, dd_slice_u8 bytes)
{
	dd_free(t->alloc, bytes.p, bytes.len);
}

/* The first len bytes of from, in bytes of their own, zeros past its end. */
static dd_slice_u8 copy_bytes(dd_test* t, dd_view_u8 from, size_t len)
{
	dd_slice_u8 to = test_bytes(t, len);
	if (to.len != 0)
	{
		memset(to.p, 0, to.len);
		memcpy(to.p, from.p, from.len < to.len ? from.len : to.len);
	}
	return to;
}

/* The checkpoint's bytes, as the caller holds them; empty when mlp_save refuses. */
static dd_slice_u8 checkpoint_bytes(dd_test* t, const mlp_model* m)
{
	const size_t need = mlp_save_size(m);
	dd_slice_u8 bytes = test_bytes(t, need);
	size_t size = 0;
	if (bytes.len != need || !DD_EXPECT_OK(t, mlp_save(m, bytes, &size, NULL)) || !DD_EXPECT_EQ_U64(t, need, size))
	{
		test_bytes_free(t, bytes);
		return dd_slice_u8_make(NULL, 0);
	}
	return bytes;
}

/* Whether two models' parameters have the same bits, however many there are: they are read into bytes from the
 * tally, not into a test's values. */
static bool same_parameters(dd_test* t, const mlp_model* a, const mlp_model* b)
{
	const size_t count = mlp_parameter_count(a);
	dd_slice_u8 pa = test_bytes(t, count * sizeof(float));
	dd_slice_u8 pb = test_bytes(t, count * sizeof(float));
	bool same = false;
	if (mlp_parameter_count(b) == count && pa.len == count * sizeof(float) && pb.len == pa.len)
	{
		same = DD_EXPECT_OK(t, mlp_parameters(a, f32s((float*)(void*)pa.p, count))) &&
		       DD_EXPECT_OK(t, mlp_parameters(b, f32s((float*)(void*)pb.p, count))) && memcmp(pa.p, pb.p, pa.len) == 0;
	}
	test_bytes_free(t, pa);
	test_bytes_free(t, pb);
	return same;
}

/* zlib's CRC-32, bit by bit: the checkpoint's own is table-driven. */
static uint32_t reference_crc32(dd_view_u8 data)
{
	uint32_t crc = 0xFFFFFFFFu;
	for (size_t i = 0; i < data.len; ++i)
	{
		crc ^= data.p[i];
		for (uint32_t bit = 0; bit < 8; ++bit)
		{
			crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
		}
	}
	return ~crc;
}

static void put_u32(dd_slice_u8 bytes, size_t at, uint32_t value)
{
	for (uint32_t i = 0; i < 4; ++i)
	{
		bytes.p[at + i] = (uint8_t)(value >> (8 * i));
	}
}

static uint32_t get_u32(dd_view_u8 bytes, size_t at)
{
	uint32_t value = 0;
	for (uint32_t i = 0; i < 4; ++i)
	{
		value |= (uint32_t)bytes.p[at + i] << (8 * i);
	}
	return value;
}

/* Rewrites a checkpoint's CRC after a deliberate edit, so only the edit is what a reader must catch. */
static void reseal(dd_slice_u8 bytes)
{
	put_u32(bytes, bytes.len - 4, reference_crc32(dd_view_u8_make(bytes.p, bytes.len - 4)));
}

/* A load of content that must fail with expected and leave the out-parameter as it was. */
static bool load_refused(dd_test* t, dd_view_u8 content, dd_status expected)
{
	uint64_t mark = 0;
	mlp_model* const sentinel = (mlp_model*)(void*)&mark;
	mlp_model* out = sentinel;
	const dd_status st = mlp_model_load(content, 1, t->alloc, &out, NULL);
	return st == expected && out == sentinel;
}

/* ---- making and sizing ------------------------------------------------------------------------------------------- */

/* A failing call says why in the dd_error it is given, and takes a null one. */
static void test_error_texts(dd_test* t)
{
	const int32_t layers[] = {3, 4, 2};
	mlp_config config = config_for(widths_of(layers, 1), MLP_RELU, MLP_LINEAR, MLP_ADAM, 1);
	mlp_model* m = NULL;
	dd_error error;
	memset(&error, 0, sizeof error);
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_model_create(&config, t->alloc, &m, &error));
	DD_EXPECT(t, error.status == DD_INVALID_ARGUMENT && error.text[0] != '\0' && m == NULL);
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_model_create(&config, t->alloc, &m, NULL));

	config.layers = widths_of(layers, 3);
	m = create_from(t, &config);
	if (m == NULL)
	{
		return;
	}
	{
		const mlp_test_values x = grid(3 * 5, 1);
		mlp_test_values y = zeros(2 * 5);
		const mlp_test_values g = zeros(2);
		memset(&error, 0, sizeof error);
		DD_EXPECT_STATUS(t, DD_LIMIT, mlp_forward(m, view_of(&x), f32s(y.v, y.len), &error));
		DD_EXPECT(t, error.status == DD_LIMIT && error.text[0] != '\0');
		memset(&error, 0, sizeof error);
		DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_backward(m, view_of(&g), &error));
		DD_EXPECT(t, error.status == DD_INVALID_ARGUMENT && error.text[0] != '\0');
	}
	destroy(t, m);
}

static void test_default_config(dd_test* t)
{
	const mlp_config c = mlp_default_config();
	DD_EXPECT(t, c.layers.p == NULL && c.layers.len == 0);
	DD_EXPECT(t, c.hidden_activation == MLP_RELU && c.output_activation == MLP_LINEAR && c.optimizer == MLP_ADAM);
	DD_EXPECT(t, c.learning_rate == 1e-3f && c.beta1 == 0.9f && c.beta2 == 0.999f && c.epsilon == 1e-8f);
	DD_EXPECT(t, c.gradient_clip == 0.0f && c.momentum == 0.9f && c.seed == 0 && c.max_batch == 1);
}

static bool create_refused(dd_test* t, mlp_config config, dd_status expected)
{
	uint64_t mark = 0;
	mlp_model* const sentinel = (mlp_model*)(void*)&mark;
	mlp_model* out = sentinel;
	return mlp_model_create(&config, t->alloc, &out, NULL) == expected && out == sentinel;
}

typedef enum mlp_test_setting
{
	MLP_TEST_LEARNING_RATE,
	MLP_TEST_BETA1,
	MLP_TEST_BETA2,
	MLP_TEST_EPSILON,
	MLP_TEST_GRADIENT_CLIP,
	MLP_TEST_MOMENTUM
} mlp_test_setting;

static bool setting_refused(dd_test* t, mlp_config config, mlp_test_setting which, float value)
{
	switch (which)
	{
	case MLP_TEST_LEARNING_RATE: config.learning_rate = value; break;
	case MLP_TEST_BETA1: config.beta1 = value; break;
	case MLP_TEST_BETA2: config.beta2 = value; break;
	case MLP_TEST_EPSILON: config.epsilon = value; break;
	case MLP_TEST_GRADIENT_CLIP: config.gradient_clip = value; break;
	case MLP_TEST_MOMENTUM: config.momentum = value; break;
	}
	return create_refused(t, config, DD_INVALID_ARGUMENT);
}

static void test_create_validates(dd_test* t)
{
	const int32_t layers[] = {3, 4, 2};
	const int32_t zero[] = {3, 0, 2};
	const int32_t negative[] = {3, 4, -2};
	const int32_t huge[] = {INT32_MAX, INT32_MAX, INT32_MAX};
	const mlp_config good = config_for(widths_of(layers, 3), MLP_RELU, MLP_LINEAR, MLP_ADAM, 1);
	uint64_t mark = 0;
	mlp_model* const sentinel = (mlp_model*)(void*)&mark;
	mlp_model* out = sentinel;
	mlp_config c;
	mlp_model* m;

	DD_EXPECT(t, mlp_model_create(NULL, t->alloc, &out, NULL) == DD_INVALID_ARGUMENT && out == sentinel);
	DD_EXPECT(t, mlp_model_create(&good, NULL, &out, NULL) == DD_INVALID_ARGUMENT && out == sentinel);
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_model_create(&good, t->alloc, NULL, NULL));

	/* No layers, one layer, a layer of no units or of fewer. */
	c = good;
	c.layers.p = NULL;
	DD_EXPECT(t, create_refused(t, c, DD_INVALID_ARGUMENT));
	c = good;
	c.layers.len = 0;
	DD_EXPECT(t, create_refused(t, c, DD_INVALID_ARGUMENT));
	c = good;
	c.layers.len = 1;
	DD_EXPECT(t, create_refused(t, c, DD_INVALID_ARGUMENT));
	c = good;
	c.layers = widths_of(zero, 3);
	DD_EXPECT(t, create_refused(t, c, DD_INVALID_ARGUMENT));
	c.layers = widths_of(negative, 3);
	DD_EXPECT(t, create_refused(t, c, DD_INVALID_ARGUMENT));
	c = good;
	c.layers = widths_of(huge, 3);
	DD_EXPECT(t, create_refused(t, c, DD_INVALID_ARGUMENT) || create_refused(t, c, DD_TOO_LARGE) ||
	                 create_refused(t, c, DD_NO_MEMORY));

	DD_EXPECT(t, setting_refused(t, good, MLP_TEST_LEARNING_RATE, -1.0f) &&
	                 setting_refused(t, good, MLP_TEST_LEARNING_RATE, NAN) &&
	                 setting_refused(t, good, MLP_TEST_LEARNING_RATE, INFINITY));
	DD_EXPECT(t, setting_refused(t, good, MLP_TEST_BETA1, 1.0f) && setting_refused(t, good, MLP_TEST_BETA1, -0.1f) &&
	                 setting_refused(t, good, MLP_TEST_BETA1, NAN));
	DD_EXPECT(t, setting_refused(t, good, MLP_TEST_BETA2, 1.0f) && setting_refused(t, good, MLP_TEST_BETA2, NAN));
	DD_EXPECT(t, setting_refused(t, good, MLP_TEST_EPSILON, 0.0f) &&
	                 setting_refused(t, good, MLP_TEST_EPSILON, -1e-8f) &&
	                 setting_refused(t, good, MLP_TEST_EPSILON, INFINITY));
	DD_EXPECT(t, setting_refused(t, good, MLP_TEST_GRADIENT_CLIP, -1.0f) &&
	                 setting_refused(t, good, MLP_TEST_GRADIENT_CLIP, NAN) &&
	                 setting_refused(t, good, MLP_TEST_GRADIENT_CLIP, INFINITY));
	DD_EXPECT(t,
	          setting_refused(t, good, MLP_TEST_MOMENTUM, 1.0f) && setting_refused(t, good, MLP_TEST_MOMENTUM, -0.5f));

	c = good;
	c.hidden_activation = (mlp_activation)(MLP_SIGMOID + 1);
	DD_EXPECT(t, create_refused(t, c, DD_INVALID_ARGUMENT));
	c = good;
	c.output_activation = (mlp_activation)-1;
	DD_EXPECT(t, create_refused(t, c, DD_INVALID_ARGUMENT));
	c = good;
	c.optimizer = (mlp_optimizer)2;
	DD_EXPECT(t, create_refused(t, c, DD_INVALID_ARGUMENT));
	c = good;
	c.max_batch = 0;
	DD_EXPECT(t, create_refused(t, c, DD_INVALID_ARGUMENT));

	/* Zero learning rate and gradient clip are allowed: no training, and no clipping. */
	c = good;
	c.learning_rate = 0.0f;
	c.gradient_clip = 0.0f;
	m = create_from(t, &c);
	DD_EXPECT(t, m != NULL);
	destroy(t, m);
}

static void test_sizes(dd_test* t)
{
	const int32_t layers[] = {5, 7, 3};
	mlp_model* m = create_plain(t, widths_of(layers, 3));
	DD_EXPECT(t, m != NULL && mlp_input_size(m) == 5 && mlp_output_size(m) == 3);
	DD_EXPECT_EQ_U64(t, (5 + 1) * 7 + (7 + 1) * 3, mlp_parameter_count(m));
	DD_EXPECT(t, mlp_input_size(NULL) == 0 && mlp_output_size(NULL) == 0 && mlp_parameter_count(NULL) == 0);
	DD_EXPECT(t, mlp_learning_rate(NULL) == 0.0f && mlp_max_batch(NULL) == 0);
	mlp_model_destroy(NULL, t->alloc);
	mlp_model_destroy(NULL, NULL);
	destroy(t, m);
}

/* mlp_model_init places a model in the caller's block; mlp_model_grow moves it into a bigger block of either kind. */
static void test_init_and_grow(dd_test* t)
{
	const int32_t layers[] = {3, 4, 2};
	mlp_config config = config_for(widths_of(layers, 3), MLP_RELU, MLP_LINEAR, MLP_ADAM, 9);
	mlp_config one_layer;
	uint64_t mark = 0;
	mlp_model* const sentinel = (mlp_model*)(void*)&mark;
	mlp_model* placed = sentinel;
	mlp_model* grown;
	bool grown_owned = false;
	dd_slice_u8 block;
	dd_slice_u8 short_block;
	dd_slice_u8 bigger;
	size_t size;
	config.max_batch = 2;
	size = mlp_model_size(&config);
	DD_EXPECT(t, size > 0);
	one_layer = config;
	one_layer.layers.len = 1;
	DD_EXPECT_EQ_U64(t, 0, mlp_model_size(&one_layer));
	DD_EXPECT_EQ_U64(t, 0, mlp_model_size(NULL));
	DD_EXPECT(t, mlp_model_size_for_batch(NULL, 2) == 0 && mlp_save_size(NULL) == 0);

	mlp_config wider = config;
	wider.max_batch = 5;
	const size_t wider_size = mlp_model_size(&wider);
	block = test_bytes(t, wider_size + 16);
	if (block.len != wider_size + 16)
	{
		return;
	}
	DD_EXPECT(t, mlp_model_init(dd_slice_u8_make(block.p, size - 1), &config, &placed, NULL) == DD_TOO_SMALL &&
	                 placed == sentinel);
	DD_EXPECT(t,
	          mlp_model_init(dd_slice_u8_make(block.p, size), &config, &placed, NULL) == DD_OK && placed != sentinel);
	if (placed == sentinel)
	{
		test_bytes_free(t, block);
		return;
	}
	DD_EXPECT(t, (const uint8_t*)(void*)placed >= block.p && (const uint8_t*)(void*)placed < block.p + size);
	DD_EXPECT_EQ_U64(t, 2, mlp_max_batch(placed));
	DD_EXPECT(t, mlp_model_size_for_batch(placed, 5) > mlp_model_size_for_batch(placed, 2));
	DD_EXPECT_EQ_U64(t, size, mlp_model_size_for_batch(placed, 2));

	{
		const mlp_test_values before = parameters_of(t, placed);
		const mlp_test_values in2 = grid(2 * 3, 1);
		const mlp_test_values in3 = grid(3 * 3, 1);
		const mlp_test_values in5 = grid(5 * 3, 2);
		mlp_test_values out = zeros(2 * 2);
		mlp_test_values after;
		DD_EXPECT_OK(t, mlp_forward(placed, view_of(&in2), f32s(out.v, 2 * 2), NULL));
		DD_EXPECT_STATUS(t, DD_LIMIT, mlp_forward(placed, view_of(&in3), f32s(out.v, 3 * 2), NULL));

		/* Growing to the size already held changes nothing; a block one byte short is refused. */
		grown = placed;
		DD_EXPECT(t, mlp_model_grow(&grown, 2, NULL, dd_slice_u8_make(NULL, 0), NULL) == DD_OK && grown == placed);
		short_block = test_bytes(t, mlp_model_size_for_batch(placed, 5) - 1);
		DD_EXPECT(t, mlp_model_grow(&grown, 5, NULL, short_block, NULL) == DD_TOO_SMALL && grown == placed);
		DD_EXPECT(t, mlp_model_grow(&grown, 5, NULL, dd_slice_u8_make(NULL, 0), NULL) == DD_INVALID_ARGUMENT &&
		                 grown == placed);
		DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_model_grow(&grown, 5, NULL, block, NULL));
		DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT,
		                 mlp_model_grow(&grown, 5, NULL, dd_slice_u8_make(block.p + 16, wider_size), NULL));
		after = parameters_of(t, placed);
		DD_EXPECT(t, grown == placed && mlp_max_batch(placed) == 2 && same_bits(&after, &before));

		/* Into a block of the caller's, which must outlive the model; then into one from the allocator. */
		bigger = test_bytes(t, mlp_model_size_for_batch(placed, 5));
		DD_EXPECT_OK(t, mlp_model_grow(&grown, 5, NULL, bigger, NULL));
		after = parameters_of(t, grown);
		DD_EXPECT(t, mlp_max_batch(grown) == 5 && same_bits(&after, &before));
		out = zeros(5 * 2);
		DD_EXPECT_OK(t, mlp_forward(grown, view_of(&in5), f32s(out.v, out.len), NULL));
		grown_owned = DD_EXPECT_OK(t, mlp_model_grow(&grown, 8, t->alloc, dd_slice_u8_make(NULL, 0), NULL));
		after = parameters_of(t, grown);
		DD_EXPECT(t, mlp_max_batch(grown) == 8 && same_bits(&after, &before));
	}
	mlp_model_destroy(grown, grown_owned ? t->alloc : NULL);
	test_bytes_free(t, bigger);
	test_bytes_free(t, short_block);
	test_bytes_free(t, block);
}

/* A model in a block on the stack trains to the same bits as one from the allocator. */
static void test_model_in_stack_block(dd_test* t)
{
	union
	{
		uint8_t bytes[4096];
		uint64_t align;
	} storage;
	const int32_t layers[] = {2, 3, 1};
	const mlp_config config = config_for(widths_of(layers, 3), MLP_TANH, MLP_LINEAR, MLP_ADAM, 21);
	const float inputs[] = {0.5f, -0.25f};
	const float gradient[] = {0.75f};
	const mlp_test_values x = values_of(inputs, 2);
	const mlp_test_values g = values_of(gradient, 1);
	mlp_model* placed = NULL;
	mlp_model* made = create_from(t, &config);
	DD_EXPECT(t, mlp_model_size(&config) <= sizeof storage.bytes);
	DD_EXPECT_OK(t, mlp_model_init(dd_slice_u8_make(storage.bytes, sizeof storage.bytes), &config, &placed, NULL));
	if (placed != NULL && made != NULL)
	{
		mlp_test_values a;
		mlp_test_values b;
		DD_EXPECT(t, train(placed, &x, &g) && train(made, &x, &g));
		a = parameters_of(t, placed);
		b = parameters_of(t, made);
		DD_EXPECT(t, same_bits(&a, &b));
	}
	mlp_model_destroy(placed, NULL);
	destroy(t, made);
}

static dd_status create_then_destroy(dd_test* t, const dd_allocator* alloc, void* ctx)
{
	const mlp_config* config = (const mlp_config*)ctx;
	mlp_model* m = NULL;
	const dd_status st = mlp_model_create(config, alloc, &m, NULL);
	(void)t;
	if (st != DD_OK)
	{
		return st;
	}
	mlp_model_destroy(m, alloc);
	return DD_OK;
}

static dd_status create_grow_destroy(dd_test* t, const dd_allocator* alloc, void* ctx)
{
	const mlp_config* config = (const mlp_config*)ctx;
	mlp_model* m = NULL;
	dd_status st = mlp_model_create(config, alloc, &m, NULL);
	(void)t;
	if (st != DD_OK)
	{
		return st;
	}
	st = mlp_model_grow(&m, 16, alloc, dd_slice_u8_make(NULL, 0), NULL);
	mlp_model_destroy(m, alloc);
	return st;
}

/* Each allocation the making and growing calls make, refused in turn, fails the call and leaves nothing live. */
static void test_refuse_each_allocation(dd_test* t)
{
	const int32_t layers[] = {3, 4, 2};
	mlp_config config = config_for(widths_of(layers, 3), MLP_RELU, MLP_LINEAR, MLP_SGD, 4);
	dd_test_refuse_each(t, create_then_destroy, &config);
	dd_test_refuse_each(t, create_grow_destroy, &config);
}

/* ---- initial weights --------------------------------------------------------------------------------------------- */

static void test_seed_determinism(dd_test* t)
{
	const int32_t layers[] = {6, 16, 16, 3};
	mlp_model* a = create(t, widths_of(layers, 4), MLP_RELU, MLP_LINEAR, MLP_ADAM, 12345);
	mlp_model* b = create(t, widths_of(layers, 4), MLP_RELU, MLP_LINEAR, MLP_ADAM, 12345);
	mlp_model* c = create(t, widths_of(layers, 4), MLP_RELU, MLP_LINEAR, MLP_ADAM, 12346);
	mlp_model* d = create(t, widths_of(layers, 4), MLP_RELU, MLP_LINEAR, MLP_ADAM, 0);
	mlp_model* e = create(t, widths_of(layers, 4), MLP_RELU, MLP_LINEAR, MLP_ADAM, 0);
	if (a != NULL && b != NULL && c != NULL && d != NULL && e != NULL)
	{
		const mlp_test_values x = grid(6 * 4, 1);
		const mlp_test_values ya = forward(a, &x);
		const mlp_test_values yb = forward(b, &x);
		DD_EXPECT(t, same_parameters(t, a, b));
		DD_EXPECT(t, !same_parameters(t, a, c));
		DD_EXPECT(t, ya.len == 3 * 4 && same_bits(&ya, &yb));
		/* Seed 0 is an ordinary seed: the same network every time. */
		DD_EXPECT(t, same_parameters(t, d, e));
	}
	destroy(t, a);
	destroy(t, b);
	destroy(t, c);
	destroy(t, d);
	destroy(t, e);
}

/* Uniform He, limit sqrt(6 / in), for a ReLU layer; uniform Xavier, sqrt(6 / (in + out)), for the rest. Biases 0. */
static void test_initial_weights(dd_test* t)
{
	const int32_t layers[] = {200, 100, 10};
	mlp_model* m = create(t, widths_of(layers, 3), MLP_RELU, MLP_LINEAR, MLP_ADAM, 99);
	const size_t count = mlp_parameter_count(m);
	dd_slice_u8 bytes = test_bytes(t, count * sizeof(float));
	size_t at = 0;
	float* p;
	DD_EXPECT_EQ_U64(t, 201 * 100 + 101 * 10, count);
	if (m == NULL || bytes.len == 0)
	{
		destroy(t, m);
		test_bytes_free(t, bytes);
		return;
	}
	p = (float*)(void*)bytes.p;
	DD_EXPECT_OK(t, mlp_parameters(m, f32s(p, count)));
	for (size_t l = 0; l + 1 < 3; ++l)
	{
		const size_t in = (size_t)layers[l];
		const size_t out = (size_t)layers[l + 1];
		const double limit = l == 0 ? sqrt(6.0 / (double)in) : sqrt(6.0 / (double)(in + out));
		double largest = 0.0;
		double sum = 0.0;
		bool biases_zero = true;
		for (size_t k = 0; k < in * out; ++k)
		{
			largest = fmax(largest, fabs((double)p[at + k]));
			sum += (double)p[at + k];
		}
		DD_EXPECT(t, largest <= limit * (1.0 + 1e-6) && largest > 0.95 * limit);
		DD_EXPECT(t, fabs(sum / (double)(in * out)) < 0.05 * limit);
		for (size_t k = 0; k < out; ++k)
		{
			biases_zero = biases_zero && p[at + in * out + k] == 0.0f;
		}
		DD_EXPECT(t, biases_zero);
		at += (in + 1) * out;
	}
	destroy(t, m);
	test_bytes_free(t, bytes);
}

/* The bits of a ReLU network's weights after training, from a seed: the same from every build on every platform. A
 * change that moves them changes what a recorded run reproduces, and the numerics' version with it. */
static void test_golden_bits(dd_test* t)
{
	const int32_t layers[] = {3, 8, 8, 2};
	const mlp_optimizer optimizers[] = {MLP_ADAM, MLP_SGD};
	for (size_t o = 0; o < 2; ++o)
	{
		const mlp_optimizer optimizer = optimizers[o];
		mlp_config config = config_for(widths_of(layers, 4), MLP_RELU, MLP_LINEAR, optimizer, 12345);
		mlp_model* m;
		uint64_t expected;
		uint64_t actual;
		mlp_test_values p;
		config.learning_rate = optimizer == MLP_ADAM ? 1e-2f : 5e-2f;
		config.gradient_clip = 1.0f;
		m = create_from(t, &config);
		if (m == NULL)
		{
			return;
		}
		for (uint32_t step = 0; step < 20; ++step)
		{
			const mlp_test_values x = grid(3 * 4, step);
			const mlp_test_values target = grid(2 * 4, step + 100);
			mlp_test_values y = forward(m, &x);
			for (size_t k = 0; k < y.len; ++k)
			{
				y.v[k] -= target.v[k];
			}
			DD_EXPECT(t, mlp_backward(m, view_of(&y), NULL) == DD_OK && mlp_step(m, NULL) == DD_OK);
		}
		expected = optimizer == MLP_ADAM ? UINT64_C(0xc34b59f434a56264) : UINT64_C(0x7dab076b7e87a631);
		p = parameters_of(t, m);
		actual = fingerprint(&p);
		if (actual != expected)
		{
			char note[96];
			(void)snprintf(note, sizeof note, "golden %s: 0x%016" PRIx64, optimizer == MLP_ADAM ? "adam" : "sgd",
			               actual);
			dd_test_note(t, note);
		}
		DD_EXPECT_EQ_U64(t, expected, actual);
		destroy(t, m);
	}
}

/* ---- forward and backward ---------------------------------------------------------------------------------------- */

/* A 2-2-1 network whose every value is exact: the parameters' order, the forward pass and the gradients. */
static void test_layout_forward_backward(dd_test* t)
{
	const int32_t layers[] = {2, 2, 1};
	/* Layer 1: weights from input 0 to outputs 0 and 1, from input 1 to both, then the biases. Layer 2 likewise. */
	const float start[] = {1.0f, 2.0f, 3.0f, 4.0f, 0.5f, -1.0f, 0.5f, -0.25f, 2.0f};
	const float expected_gradients[] = {0.5f, -0.25f, 1.0f, -0.5f, 0.5f, -0.25f, 7.5f, 9.0f, 1.0f};
	const float through_bias_only[] = {0, 0, 0, 0, 0, 0, 0, 0, 1.0f};
	const float in_a[] = {1.0f, 2.0f};
	const float in_b[] = {-1.0f, 0.0f};
	const float one = 1.0f;
	const mlp_test_values p = values_of(start, 9);
	const mlp_test_values xa = values_of(in_a, 2);
	const mlp_test_values xb = values_of(in_b, 2);
	mlp_model* m = create(t, widths_of(layers, 3), MLP_LINEAR, MLP_LINEAR, MLP_SGD, 1);
	mlp_model* r = create(t, widths_of(layers, 3), MLP_RELU, MLP_LINEAR, MLP_SGD, 1);
	if (m != NULL && r != NULL)
	{
		mlp_test_values got;
		mlp_test_values want;
		mlp_test_values y;
		DD_EXPECT_OK(t, mlp_set_parameters(m, view_of(&p)));
		got = parameters_of(t, m);
		DD_EXPECT(t, same_bits(&got, &p));
		y = forward(m, &xa);
		/* Hidden: 0.5 + 1 * 1 + 2 * 3 = 7.5 and -1 + 1 * 2 + 2 * 4 = 9; out: 2 + 7.5 * 0.5 - 9 * 0.25 = 3.5. */
		DD_EXPECT(t, y.len == 1 && y.v[0] == 3.5f);
		DD_EXPECT_OK(t, mlp_backward(m, f32v(&one, 1), NULL));
		got = gradients_of(t, m);
		want = values_of(expected_gradients, 9);
		DD_EXPECT(t, same_bits(&got, &want));

		/* ReLU zeroes a negative unit, and with it the gradient through it. */
		DD_EXPECT_OK(t, mlp_set_parameters(r, view_of(&p)));
		y = forward(r, &xb);
		DD_EXPECT(t, y.len == 1 && y.v[0] == 2.0f);
		DD_EXPECT_OK(t, mlp_backward(r, f32v(&one, 1), NULL));
		got = gradients_of(t, r);
		want = values_of(through_bias_only, 9);
		DD_EXPECT(t, same_bits(&got, &want));
	}
	destroy(t, m);
	destroy(t, r);
}

static void test_forward_rules(dd_test* t)
{
	const int32_t layers[] = {2, 3, 2};
	const float io_start[] = {0.5f, -0.25f, 1.0f, 2.0f};
	mlp_model* m = create_plain(t, widths_of(layers, 3));
	mlp_test_values io = values_of(io_start, 4);
	mlp_test_values out = zeros(4);
	const mlp_test_values g = values_of(io_start, 4);
	const dd_view_f32 no_inputs = {NULL, 4};
	const dd_slice_f32 no_outputs = {NULL, 4};
	if (m == NULL)
	{
		return;
	}
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_forward(NULL, view_of(&io), f32s(out.v, 4), NULL));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_forward(m, no_inputs, f32s(out.v, 4), NULL));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_forward(m, view_of(&io), no_outputs, NULL));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_forward(m, f32v(io.v, 0), f32s(out.v, 4), NULL));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_forward(m, f32v(io.v, 3), f32s(out.v, 4), NULL));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_forward(m, view_of(&io), f32s(out.v, 3), NULL));

	/* The outputs may overwrite the inputs. */
	DD_EXPECT_OK(t, mlp_forward(m, view_of(&io), f32s(out.v, 4), NULL));
	DD_EXPECT(t, mlp_forward(m, view_of(&io), f32s(io.v, 4), NULL) == DD_OK && same_bits(&io, &out));

	/* A failed forward pass forgets the batch the last one kept, whatever the failure. */
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_forward(m, f32v(out.v, 0), f32s(out.v, 0), NULL));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_backward(m, view_of(&g), NULL));
	DD_EXPECT_OK(t, mlp_forward(m, view_of(&io), f32s(out.v, 4), NULL));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_forward(m, f32v(io.v, 3), f32s(out.v, 4), NULL));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_backward(m, view_of(&g), NULL));
	destroy(t, m);
}

static void test_backward_rules(dd_test* t)
{
	const int32_t layers[] = {2, 3, 2};
	mlp_model* m = create_plain(t, widths_of(layers, 3));
	const mlp_test_values x = grid(2 * 3, 4);
	mlp_test_values g = zeros(2 * 3);
	mlp_test_values y = zeros(2 * 3);
	const dd_view_f32 no_gradients = {NULL, 6};
	if (m == NULL)
	{
		return;
	}
	for (size_t k = 0; k < g.len; ++k)
	{
		g.v[k] = 0.5f;
	}
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_backward(m, view_of(&g), NULL)); /* no forward pass yet */
	DD_EXPECT_OK(t, mlp_forward(m, view_of(&x), f32s(y.v, y.len), NULL));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_backward(NULL, view_of(&g), NULL));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_backward(m, no_gradients, NULL));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_backward(m, f32v(g.v, 0), NULL));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_backward(m, f32v(g.v, 5), NULL)); /* no whole number of samples */
	/* Two samples, not the kept three: refused, and the three stay kept. */
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_backward(m, f32v(g.v, 4), NULL));
	DD_EXPECT_OK(t, mlp_backward(m, view_of(&g), NULL));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_backward(m, view_of(&g), NULL)); /* used up */
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_step(NULL, NULL));
	destroy(t, m);
}

static double squared_loss(mlp_model* m, const mlp_test_values* x, const mlp_test_values* target)
{
	const mlp_test_values y = forward(m, x);
	double sum = 0.0;
	for (size_t k = 0; k < y.len; ++k)
	{
		const double d = (double)y.v[k] - (double)target->v[k];
		sum += 0.5 * d * d;
	}
	return sum;
}

/* Back-propagation against central differences of a squared error, for every activation. */
static void test_gradients_match_differences(dd_test* t)
{
	const int32_t layers[] = {3, 5, 4, 2};
	const mlp_activation kinds[] = {MLP_LINEAR, MLP_RELU, MLP_TANH, MLP_SIGMOID};
	for (size_t h = 0; h < 4; ++h)
	{
		for (size_t o = 0; o < 4; ++o)
		{
			mlp_model* m = create(t, widths_of(layers, 4), kinds[h], kinds[o], MLP_SGD, 31);
			const mlp_test_values x = grid(3 * 3, (uint32_t)(h * 4 + o));
			const mlp_test_values target = grid(2 * 3, 50);
			mlp_test_values y;
			mlp_test_values analytic;
			mlp_test_values p;
			double base;
			size_t kinks = 0;
			if (m == NULL)
			{
				return;
			}
			y = forward(m, &x);
			for (size_t k = 0; k < y.len; ++k)
			{
				y.v[k] -= target.v[k];
			}
			DD_EXPECT_OK(t, mlp_backward(m, view_of(&y), NULL));
			analytic = gradients_of(t, m);
			p = parameters_of(t, m);
			base = squared_loss(m, &x, &target);
			for (size_t k = 0; k < p.len; ++k)
			{
				const float saved = p.v[k];
				const float above = saved + 1e-3f;
				const float below = saved - 1e-3f;
				double up;
				double down;
				double rise;
				double fall;
				double numeric;
				p.v[k] = above;
				DD_EXPECT_OK(t, mlp_set_parameters(m, view_of(&p)));
				up = squared_loss(m, &x, &target);
				p.v[k] = below;
				DD_EXPECT_OK(t, mlp_set_parameters(m, view_of(&p)));
				down = squared_loss(m, &x, &target);
				p.v[k] = saved;
				/* A ReLU that turns on or off between the two probes leaves the one-sided slopes apart: no derivative
				 * to compare there. */
				rise = (up - base) / ((double)above - (double)saved);
				fall = (base - down) / ((double)saved - (double)below);
				if (fabs(rise - fall) > 1e-2 + 1e-2 * fabs(rise))
				{
					++kinks;
					continue;
				}
				numeric = (up - down) / ((double)above - (double)below);
				if (!DD_EXPECT(t, fabs(numeric - (double)analytic.v[k]) <= 1e-3 + 1e-2 * fabs(numeric)))
				{
					char note[160];
					(void)snprintf(note, sizeof note, "hidden %zu output %zu parameter %zu: analytic %.6f numeric %.6f",
					               h, o, k, (double)analytic.v[k], numeric);
					dd_test_note(t, note);
					destroy(t, m);
					return;
				}
			}
			DD_EXPECT(t, kinks * 10 <= p.len);
			destroy(t, m);
		}
	}
}

/* ---- steps ------------------------------------------------------------------------------------------------------- */

/* One weight w and one bias b, a sample x = 2 and an output gradient g: their gradients are 2g and g. Adam's two steps
 * worked in binary64 from the formulas, with the bias corrections 1 - 0.9^t and 1 - 0.999^t. */
static void test_adam_by_hand(dd_test* t)
{
	const int32_t layers[] = {1, 1};
	const float start[] = {0.5f, -0.25f};
	const float output_gradients[] = {3.0f, -1.0f};
	const float two = 2.0f;
	const double beta1 = 0.9;
	const double beta2 = 0.999;
	const double rate = 0.1;
	const double epsilon = 1e-8;
	mlp_config c = config_for(widths_of(layers, 2), MLP_LINEAR, MLP_LINEAR, MLP_ADAM, 1);
	mlp_model* m;
	const mlp_test_values p0 = values_of(start, 2);
	const mlp_test_values x = values_of(&two, 1);
	double w = 0.5;
	double b = -0.25;
	double mw = 0.0;
	double mb = 0.0;
	double vw = 0.0;
	double vb = 0.0;
	c.learning_rate = 0.1f;
	m = create_from(t, &c);
	if (m == NULL)
	{
		return;
	}
	DD_EXPECT_OK(t, mlp_set_parameters(m, view_of(&p0)));
	for (uint32_t step = 1; step <= 2; ++step)
	{
		const mlp_test_values g1 = values_of(&output_gradients[step - 1], 1);
		const double g = (double)output_gradients[step - 1];
		const double gw = 2.0 * g;
		double c1;
		double c2;
		mlp_test_values p;
		DD_EXPECT(t, train(m, &x, &g1));
		mw = beta1 * mw + (1 - beta1) * gw;
		mb = beta1 * mb + (1 - beta1) * g;
		vw = beta2 * vw + (1 - beta2) * gw * gw;
		vb = beta2 * vb + (1 - beta2) * g * g;
		c1 = 1 - pow(beta1, (double)step);
		c2 = 1 - pow(beta2, (double)step);
		w -= rate * (mw / c1) / (sqrt(vw / c2) + epsilon);
		b -= rate * (mb / c1) / (sqrt(vb / c2) + epsilon);
		p = parameters_of(t, m);
		DD_EXPECT(t, fabs((double)p.v[0] - w) <= 1e-6 && fabs((double)p.v[1] - b) <= 1e-6);
	}
	/* The first step moves each parameter by the learning rate: Adam's update is the gradient's sign at t = 1. */
	DD_EXPECT(t, fabs(w - (0.5 - 0.1 - 0.0399)) < 1e-3);
	destroy(t, m);
}

static void test_sgd_by_hand(dd_test* t)
{
	const int32_t layers[] = {1, 1};
	const float start[] = {1.0f, 0.0f};
	const float after_one[] = {0.0f, -0.5f};
	const float after_two[] = {0.5f, -0.25f};
	const float two = 2.0f;
	const float plus = 1.0f;
	const float minus = -1.0f;
	mlp_config c = config_for(widths_of(layers, 2), MLP_LINEAR, MLP_LINEAR, MLP_SGD, 1);
	const mlp_test_values p0 = values_of(start, 2);
	const mlp_test_values x = values_of(&two, 1);
	const mlp_test_values gp = values_of(&plus, 1);
	const mlp_test_values gm = values_of(&minus, 1);
	mlp_model* m;
	c.learning_rate = 0.5f;
	c.momentum = 0.5f;
	m = create_from(t, &c);
	if (m == NULL)
	{
		return;
	}
	DD_EXPECT_OK(t, mlp_set_parameters(m, view_of(&p0)));
	/* Gradients 2g and g for x = 2. Velocity v = 0.5 v - 0.5 g, then the parameter moves by v: all exact. */
	DD_EXPECT(t, train(m, &x, &gp));
	{
		const mlp_test_values p = parameters_of(t, m);
		const mlp_test_values want = values_of(after_one, 2);
		DD_EXPECT(t, same_bits(&p, &want));
	}
	DD_EXPECT(t, train(m, &x, &gm));
	{
		const mlp_test_values p = parameters_of(t, m);
		const mlp_test_values want = values_of(after_two, 2);
		DD_EXPECT(t, same_bits(&p, &want));
	}
	destroy(t, m);
}

/* Steps take the mean over every sample since the last step, however the backward passes split them. */
static void test_batch_mean(dd_test* t)
{
	const int32_t layers[] = {3, 4, 2};
	const float g_start[] = {0.75f, -1.5f};
	mlp_model* one = create(t, widths_of(layers, 3), MLP_RELU, MLP_LINEAR, MLP_ADAM, 5);
	mlp_model* two = create(t, widths_of(layers, 3), MLP_RELU, MLP_LINEAR, MLP_ADAM, 5);
	mlp_model* split = create(t, widths_of(layers, 3), MLP_RELU, MLP_LINEAR, MLP_ADAM, 5);
	const mlp_test_values x = grid(3, 9);
	const mlp_test_values g = values_of(g_start, 2);
	const mlp_test_values xx = joined(&x, &x);
	const mlp_test_values gg = joined(&g, &g);
	mlp_test_values y = zeros(2);
	if (one != NULL && two != NULL && split != NULL)
	{
		mlp_test_values p1;
		mlp_test_values p2;
		mlp_test_values ps;
		DD_EXPECT(t, train(one, &x, &g));
		DD_EXPECT(t, train(two, &xx, &gg));
		p1 = parameters_of(t, one);
		p2 = parameters_of(t, two);
		DD_EXPECT(t, same_bits(&p1, &p2));
		for (uint32_t pass = 0; pass < 2; ++pass)
		{
			DD_EXPECT(t, mlp_forward(split, view_of(&x), f32s(y.v, y.len), NULL) == DD_OK &&
			                 mlp_backward(split, view_of(&g), NULL) == DD_OK);
		}
		DD_EXPECT_OK(t, mlp_step(split, NULL));
		ps = parameters_of(t, split);
		DD_EXPECT(t, same_bits(&ps, &p2));
	}
	destroy(t, one);
	destroy(t, two);
	destroy(t, split);
}

/* The mean gradient's norm is scaled down to the clip, and only when it is larger. */
static void test_gradient_clip(dd_test* t)
{
	const int32_t layers[] = {1, 2};
	const float clips[] = {0.0f, 1.0f, 100.0f};
	const float one = 1.0f;
	const float gradient[] = {3.0f, 4.0f};
	const mlp_test_values x = values_of(&one, 1);
	const mlp_test_values g = values_of(gradient, 2);
	for (size_t i = 0; i < 3; ++i)
	{
		mlp_config c = config_for(widths_of(layers, 2), MLP_LINEAR, MLP_LINEAR, MLP_SGD, 1);
		const mlp_test_values zero = zeros(4);
		mlp_model* m;
		mlp_test_values p;
		double norm = 0.0;
		double expected;
		c.learning_rate = 1.0f;
		c.momentum = 0.0f;
		c.gradient_clip = clips[i];
		m = create_from(t, &c);
		if (m == NULL)
		{
			return;
		}
		DD_EXPECT_OK(t, mlp_set_parameters(m, view_of(&zero)));
		/* Input 1, output gradients 3 and 4: the weights' gradients are 3 and 4, the biases' too; norm sqrt(50). */
		DD_EXPECT(t, train(m, &x, &g));
		p = parameters_of(t, m);
		for (size_t k = 0; k < p.len; ++k)
		{
			norm += (double)p.v[k] * (double)p.v[k];
		}
		norm = sqrt(norm);
		expected = clips[i] == 1.0f ? 1.0 : sqrt(50.0);
		DD_EXPECT(t, fabs(norm - expected) < 1e-5);
		DD_EXPECT(t, fabs((double)p.v[0] / (double)p.v[1] - 0.75) < 1e-6 && p.v[0] < 0.0f);
		destroy(t, m);
	}
}

static void test_step_without_gradients(dd_test* t)
{
	const int32_t layers[] = {3, 4, 2};
	mlp_model* m = create_plain(t, widths_of(layers, 3));
	if (m != NULL)
	{
		const mlp_test_values before = parameters_of(t, m);
		mlp_test_values after;
		DD_EXPECT_OK(t, mlp_step(m, NULL));
		after = parameters_of(t, m);
		DD_EXPECT(t, same_bits(&after, &before));
	}
	destroy(t, m);
}

static void test_step_invalidates_saved_forward(dd_test* t)
{
	const int32_t layers[] = {3, 4, 2};
	mlp_model* m = create_plain(t, widths_of(layers, 3));
	if (m != NULL)
	{
		const mlp_test_values x = grid(3, 2);
		const mlp_test_values g = grid(2, 2);
		mlp_test_values y = zeros(2);
		DD_EXPECT_OK(t, mlp_forward(m, view_of(&x), f32s(y.v, y.len), NULL));
		DD_EXPECT_OK(t, mlp_step(m, NULL)); /* No pending gradients: the forward pass remains valid. */
		DD_EXPECT_OK(t, mlp_backward(m, view_of(&g), NULL));
		DD_EXPECT_OK(t, mlp_forward(m, view_of(&x), f32s(y.v, y.len), NULL));
		DD_EXPECT_OK(t, mlp_step(m, NULL));
		DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_backward(m, view_of(&g), NULL));
		DD_EXPECT_OK(t, mlp_forward(m, view_of(&x), f32s(y.v, y.len), NULL));
		DD_EXPECT_OK(t, mlp_backward(m, view_of(&g), NULL));
	}
	destroy(t, m);
}

/* A gradient that is not finite is discarded unapplied, and the model trains on afterwards. */
static void test_non_finite_gradient(dd_test* t)
{
	const int32_t layers[] = {3, 4, 2};
	const float bad_start[] = {NAN, 1.0f};
	const float huge_start[] = {INFINITY, 1.0f};
	const float vast_start[] = {1e30f, -1e30f};
	const float fine_start[] = {1.0f, -1.0f};
	mlp_model* m = create_plain(t, widths_of(layers, 3));
	const mlp_test_values x = grid(3, 2);
	const mlp_test_values bad = values_of(bad_start, 2);
	const mlp_test_values huge = values_of(huge_start, 2);
	const mlp_test_values vast = values_of(vast_start, 2);
	const mlp_test_values fine = values_of(fine_start, 2);
	mlp_test_values y = zeros(2);
	if (m != NULL)
	{
		const mlp_test_values before = parameters_of(t, m);
		const mlp_test_values none = zeros(before.len);
		mlp_test_values now;
		DD_EXPECT(t, mlp_forward(m, view_of(&x), f32s(y.v, 2), NULL) == DD_OK &&
		                 mlp_backward(m, view_of(&bad), NULL) == DD_OK);
		DD_EXPECT_OK(t, mlp_forward(m, view_of(&x), f32s(y.v, 2), NULL));
		DD_EXPECT_STATUS(t, DD_MALFORMED, mlp_step(m, NULL));
		now = parameters_of(t, m);
		DD_EXPECT(t, same_bits(&now, &before));
		now = gradients_of(t, m);
		DD_EXPECT(t, same_bits(&now, &none));
		DD_EXPECT_OK(t, mlp_backward(m, view_of(&fine), NULL));
		DD_EXPECT(t, mlp_forward(m, view_of(&x), f32s(y.v, 2), NULL) == DD_OK &&
		                 mlp_backward(m, view_of(&huge), NULL) == DD_OK);
		DD_EXPECT_STATUS(t, DD_MALFORMED, mlp_step(m, NULL));
		now = parameters_of(t, m);
		DD_EXPECT(t, same_bits(&now, &before));
		/* A finite gradient whose square overflows Adam's second moment is discarded the same way. */
		DD_EXPECT(t, mlp_forward(m, view_of(&x), f32s(y.v, 2), NULL) == DD_OK &&
		                 mlp_backward(m, view_of(&vast), NULL) == DD_OK);
		now = gradients_of(t, m);
		DD_EXPECT(t, finite_all(&now));
		DD_EXPECT_STATUS(t, DD_MALFORMED, mlp_step(m, NULL));
		now = parameters_of(t, m);
		DD_EXPECT(t, same_bits(&now, &before));
		now = gradients_of(t, m);
		DD_EXPECT(t, same_bits(&now, &none));
		DD_EXPECT(t, train(m, &x, &fine));
		now = parameters_of(t, m);
		DD_EXPECT(t, !same_bits(&now, &before) && finite_all(&now));
	}
	destroy(t, m);
}

static void test_learning_rate(dd_test* t)
{
	const int32_t layers[] = {2, 2};
	mlp_model* m = create_plain(t, widths_of(layers, 2));
	if (m == NULL)
	{
		return;
	}
	DD_EXPECT(t, mlp_learning_rate(m) == 1e-3f);
	DD_EXPECT(t, mlp_set_learning_rate(m, 0.25f) == DD_OK && mlp_learning_rate(m) == 0.25f);
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_set_learning_rate(m, -1.0f));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_set_learning_rate(m, NAN));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_set_learning_rate(m, INFINITY));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_set_learning_rate(NULL, 1.0f));
	DD_EXPECT(t, mlp_learning_rate(m) == 0.25f);
	DD_EXPECT(t, mlp_scale_learning_rate(m, 0.5f) == DD_OK && mlp_learning_rate(m) == 0.125f);
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_scale_learning_rate(m, 0.0f));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_scale_learning_rate(m, -2.0f));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_scale_learning_rate(m, NAN));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_scale_learning_rate(m, INFINITY));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_scale_learning_rate(NULL, 2.0f));
	DD_EXPECT_OK(t, mlp_set_learning_rate(m, 1e30f));
	DD_EXPECT(t, mlp_scale_learning_rate(m, 1e30f) == DD_INVALID_ARGUMENT && mlp_learning_rate(m) == 1e30f);
	DD_EXPECT(t, mlp_set_learning_rate(m, 0.0f) == DD_OK && mlp_learning_rate(m) == 0.0f);
	destroy(t, m);
}

/* ---- copies and parameters --------------------------------------------------------------------------------------- */

static void test_copy_from(dd_test* t)
{
	const int32_t layers[] = {3, 6, 2};
	const int32_t wider_layers[] = {3, 7, 2};
	const float g_start[] = {1.0f, 2.0f};
	mlp_model* source = create(t, widths_of(layers, 3), MLP_RELU, MLP_LINEAR, MLP_ADAM, 1);
	mlp_model* target = create(t, widths_of(layers, 3), MLP_RELU, MLP_LINEAR, MLP_ADAM, 2);
	mlp_model* wider = create(t, widths_of(wider_layers, 3), MLP_RELU, MLP_LINEAR, MLP_ADAM, 1);
	mlp_model* tanh_hidden = create(t, widths_of(layers, 3), MLP_TANH, MLP_LINEAR, MLP_ADAM, 1);
	mlp_model* relu_out = create(t, widths_of(layers, 3), MLP_RELU, MLP_RELU, MLP_ADAM, 1);
	mlp_model* sgd = create(t, widths_of(layers, 3), MLP_RELU, MLP_LINEAR, MLP_SGD, 1);
	const mlp_test_values x = grid(3, 3);
	const mlp_test_values g = values_of(g_start, 2);
	mlp_test_values y = zeros(2);
	if (source != NULL && target != NULL && wider != NULL && tanh_hidden != NULL && relu_out != NULL && sgd != NULL)
	{
		mlp_test_values before;
		mlp_test_values now;
		mlp_test_values other;
		mlp_test_values none;
		DD_EXPECT(t, train(source, &x, &g));
		DD_EXPECT_OK(t, mlp_set_learning_rate(target, 0.5f));
		before = parameters_of(t, source);
		none = zeros(before.len);

		/* The copy forgets the target's kept batch and pending gradients, and keeps its learning rate. */
		DD_EXPECT_OK(t, mlp_forward(target, view_of(&x), f32s(y.v, 2), NULL));
		DD_EXPECT_OK(t, mlp_backward(target, view_of(&y), NULL));
		DD_EXPECT_OK(t, mlp_forward(target, view_of(&x), f32s(y.v, 2), NULL));
		DD_EXPECT_OK(t, mlp_copy_from(target, source, NULL));
		now = parameters_of(t, target);
		other = parameters_of(t, source);
		DD_EXPECT(t, same_bits(&now, &before) && same_bits(&other, &before));
		now = forward(target, &x);
		other = forward(source, &x);
		DD_EXPECT(t, now.len == 2 && same_bits(&now, &other));
		DD_EXPECT(t, mlp_learning_rate(target) == 0.5f);
		now = gradients_of(t, target);
		DD_EXPECT(t, same_bits(&now, &none));
		DD_EXPECT_OK(t, mlp_copy_from(target, target, NULL));
		DD_EXPECT_OK(t, mlp_backward(target, view_of(&y), NULL)); /* the forward pass after the copy is kept */

		DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_copy_from(wider, source, NULL));
		DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_copy_from(tanh_hidden, source, NULL));
		DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_copy_from(relu_out, source, NULL));
		DD_EXPECT_OK(t, mlp_copy_from(sgd, source, NULL)); /* parameters alone: optimizers may differ */
		DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_copy_from(NULL, source, NULL));
		DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_copy_from(target, NULL, NULL));
	}
	destroy(t, source);
	destroy(t, target);
	destroy(t, wider);
	destroy(t, tanh_hidden);
	destroy(t, relu_out);
	destroy(t, sgd);
}

static void test_parameter_access(dd_test* t)
{
	const int32_t layers[] = {2, 3, 1};
	mlp_model* m = create_plain(t, widths_of(layers, 3));
	mlp_test_values values = zeros(0);
	mlp_test_values y = zeros(1);
	size_t count;
	const dd_slice_f32 no_slice = {NULL, 13};
	const dd_view_f32 no_view = {NULL, 13};
	if (m == NULL)
	{
		return;
	}
	count = mlp_parameter_count(m);
	DD_EXPECT_EQ_U64(t, 13, count);
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_parameters(m, f32s(values.v, count + 1)));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_parameters(m, f32s(values.v, count - 1)));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_set_parameters(m, f32v(values.v, count + 1)));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_gradients(m, f32s(values.v, 0)));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_parameters(NULL, f32s(values.v, count)));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_parameters(m, no_slice));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_set_parameters(m, no_view));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_gradients(m, no_slice));

	values.len = count;
	for (size_t k = 0; k < count; ++k)
	{
		values.v[k] = (float)k * 0.125f - 0.5f;
	}
	/* Replacing the parameters forgets the kept batch. */
	DD_EXPECT_OK(t, mlp_forward(m, f32v(values.v, 2), f32s(y.v, 1), NULL));
	DD_EXPECT_OK(t, mlp_set_parameters(m, view_of(&values)));
	{
		const mlp_test_values now = parameters_of(t, m);
		DD_EXPECT(t, same_bits(&now, &values));
	}
	{
		mlp_test_values poisoned = values;
		poisoned.v[count - 1] = NAN;
		DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_set_parameters(m, view_of(&poisoned)));
		poisoned.v[count - 1] = -INFINITY;
		DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_set_parameters(m, view_of(&poisoned)));
		const mlp_test_values now = parameters_of(t, m);
		DD_EXPECT(t, same_bits(&now, &values));
	}
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_backward(m, view_of(&y), NULL));
	destroy(t, m);
}

/* ---- checkpoints ------------------------------------------------------------------------------------------------- */

/* The caller's storage of a checkpoint: written through a dd_file_writer into a file in memory, then read back whole
 * through its dd_file_reader into bytes of their own. Empty when a step fails, with the test failed. */
static dd_slice_u8 stored_and_read_back(dd_test* t, dd_memory_file* file, dd_view_u8 bytes)
{
	const dd_file_writer writer = dd_memory_file_writer(file);
	const dd_file_reader reader = dd_memory_file_reader(file);
	dd_slice_u8 reread;
	if (!DD_EXPECT_OK(t, writer.resize(writer.ctx, 0)) || !DD_EXPECT_OK(t, writer.write_at(writer.ctx, 0, bytes)))
	{
		return dd_slice_u8_make(NULL, 0);
	}
	reread = test_bytes(t, (size_t)reader.size(reader.ctx));
	if (!DD_EXPECT_OK(t, dd_file_read_exact(&reader, 0, reread)))
	{
		test_bytes_free(t, reread);
		return dd_slice_u8_make(NULL, 0);
	}
	return reread;
}

static void test_checkpoint_round_trip(dd_test* t)
{
	static const uint8_t head[8] = {'C', 'M', 'L', 'P', 1, 0, 0, 0};
	const int32_t layers[] = {4, 9, 5, 3};
	const mlp_optimizer optimizers[] = {MLP_ADAM, MLP_SGD};
	for (size_t o = 0; o < 2; ++o)
	{
		const mlp_optimizer optimizer = optimizers[o];
		mlp_config c = config_for(widths_of(layers, 4), MLP_TANH, MLP_SIGMOID, optimizer, 77);
		mlp_model* m;
		mlp_model* loaded = NULL;
		mlp_model* placed = NULL;
		dd_slice_u8 bytes;
		dd_slice_u8 reread;
		dd_slice_u8 block;
		dd_arena arena;
		dd_memory_file file;
		size_t count;
		size_t need = 0;
		c.learning_rate = 0.02f;
		c.gradient_clip = 2.5f;
		c.momentum = 0.8f;
		c.beta1 = 0.85f;
		c.beta2 = 0.99f;
		c.epsilon = 1e-6f;
		m = create_from(t, &c);
		if (m == NULL)
		{
			return;
		}
		for (uint32_t step = 0; step < 4; ++step)
		{
			const mlp_test_values x = grid(4 * 2, step);
			const mlp_test_values g = grid(3 * 2, step + 7);
			DD_EXPECT(t, train(m, &x, &g));
		}
		DD_EXPECT_OK(t, mlp_scale_learning_rate(m, 0.75f));

		bytes = checkpoint_bytes(t, m);
		count = mlp_parameter_count(m);
		DD_EXPECT_EQ_U64(t, 64 + 4 * 4 + 4 * count * (optimizer == MLP_ADAM ? (size_t)3 : (size_t)2) + 4,
		                 mlp_save_size(m));
		DD_EXPECT(t, bytes.len > 8 && memcmp(bytes.p, head, sizeof head) == 0);
		if (bytes.len <= 8)
		{
			destroy(t, m);
			return;
		}
		DD_EXPECT_EQ_U64(t, reference_crc32(dd_view_u8_make(bytes.p, bytes.len - 4)),
		                 get_u32(dd_slice_u8_view(bytes), bytes.len - 4));

		/* The caller stores the bytes and reads them back: what it reads is what mlp_save wrote. */
		dd_arena_init_growable(&arena, t->alloc, 0);
		dd_memory_file_growable(&file, &arena);
		reread = stored_and_read_back(t, &file, dd_slice_u8_view(bytes));
		DD_EXPECT_BYTES(t, dd_slice_u8_view(bytes), dd_slice_u8_view(reread));

		/* A model loaded holding one sample, grown to the batch the saved model trained on. */
		DD_EXPECT(t, mlp_model_load(dd_slice_u8_view(reread), 1, t->alloc, &loaded, NULL) == DD_OK && loaded != NULL);
		DD_EXPECT(t, loaded != NULL && mlp_max_batch(loaded) == 1);
		DD_EXPECT(t, loaded != NULL &&
		                 mlp_model_grow(&loaded, mlp_max_batch(m), t->alloc, dd_slice_u8_make(NULL, 0), NULL) == DD_OK);

		/* And one in a block of the caller's, holding two. */
		DD_EXPECT_OK(t, mlp_model_load_size(dd_slice_u8_view(bytes), 2, &need, NULL));
		block = test_bytes(t, need);
		if (block.len != 0)
		{
			DD_EXPECT_STATUS(t, DD_TOO_SMALL,
			                 mlp_model_load_init(dd_slice_u8_make(block.p, need - 1), dd_slice_u8_view(bytes), 2,
			                                     &placed, NULL));
			DD_EXPECT(t, placed == NULL);
			DD_EXPECT_OK(t, mlp_model_load_init(block, dd_slice_u8_view(bytes), 2, &placed, NULL));
		}

		if (loaded != NULL && placed != NULL)
		{
			mlp_test_values a = parameters_of(t, loaded);
			mlp_test_values b = parameters_of(t, m);
			mlp_test_values p = parameters_of(t, placed);
			DD_EXPECT(t, same_bits(&a, &b) && same_bits(&p, &b));
			DD_EXPECT(t, mlp_learning_rate(loaded) == mlp_learning_rate(m));
			DD_EXPECT(t, mlp_input_size(loaded) == 4 && mlp_output_size(loaded) == 3 && mlp_max_batch(placed) == 2);

			/* The optimizer's state comes back too: both go on training to the same bits. */
			for (uint32_t step = 10; step < 13; ++step)
			{
				const mlp_test_values x = grid(4 * 3, step);
				const mlp_test_values g = grid(3 * 3, step + 7);
				DD_EXPECT(t, train(m, &x, &g));
				DD_EXPECT(t, train(loaded, &x, &g));
			}
			a = parameters_of(t, loaded);
			b = parameters_of(t, m);
			DD_EXPECT(t, same_bits(&a, &b));
		}
		mlp_model_destroy(placed, NULL);
		destroy(t, loaded);
		destroy(t, m);
		test_bytes_free(t, block);
		test_bytes_free(t, reread);
		test_bytes_free(t, bytes);
		dd_arena_free(&arena);
	}
}

/* An edit of the header resealed with a matching CRC, which the reader must still refuse with expected. */
static bool resealed_refused(dd_test* t, dd_view_u8 bytes, size_t at, uint32_t value, dd_status expected)
{
	dd_slice_u8 copy = copy_bytes(t, bytes, bytes.len);
	bool refused;
	if (copy.len == 0)
	{
		return false;
	}
	put_u32(copy, at, value);
	reseal(copy);
	refused = load_refused(t, dd_slice_u8_view(copy), expected);
	test_bytes_free(t, copy);
	return refused;
}

static bool resealed_refused_somehow(dd_test* t, dd_view_u8 bytes, size_t at, uint32_t value)
{
	return resealed_refused(t, bytes, at, value, DD_MALFORMED) || resealed_refused(t, bytes, at, value, DD_TRUNCATED);
}

static void test_checkpoint_rejects(dd_test* t)
{
	const int32_t layers[] = {3, 4, 2};
	const float g_start[] = {0.5f, -0.5f};
	const uint8_t stranger[] = {'S', 'P', 'Q', 'N', 1};
	const uint8_t nothing = 0;
	mlp_model* m = create_plain(t, widths_of(layers, 3));
	const mlp_test_values x = grid(3, 1);
	const mlp_test_values g = values_of(g_start, 2);
	uint64_t mark = 0;
	mlp_model* const sentinel = (mlp_model*)(void*)&mark;
	mlp_model* out = sentinel;
	dd_slice_u8 bytes;
	dd_slice_u8 edited;
	dd_view_u8 v;
	dd_view_u8 no_bytes;
	if (m == NULL)
	{
		return;
	}
	DD_EXPECT(t, train(m, &x, &g));
	bytes = checkpoint_bytes(t, m);
	DD_EXPECT(t, bytes.len > 100);
	if (bytes.len <= 100)
	{
		destroy(t, m);
		test_bytes_free(t, bytes);
		return;
	}
	v = dd_slice_u8_view(bytes);
	no_bytes.p = NULL;
	no_bytes.len = bytes.len;

	DD_EXPECT(t, mlp_model_load(no_bytes, 1, t->alloc, &out, NULL) == DD_INVALID_ARGUMENT && out == sentinel);
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_model_load(v, 1, t->alloc, NULL, NULL));
	DD_EXPECT(t, mlp_model_load(v, 1, NULL, &out, NULL) == DD_INVALID_ARGUMENT && out == sentinel);
	DD_EXPECT(t, mlp_model_load(v, 0, t->alloc, &out, NULL) == DD_INVALID_ARGUMENT && out == sentinel);
	DD_EXPECT(t,
	          mlp_model_load(dd_view_u8_make(&nothing, 0), 1, t->alloc, &out, NULL) == DD_TRUNCATED && out == sentinel);
	DD_EXPECT(t, load_refused(t, dd_view_u8_make(stranger, sizeof stranger), DD_TRUNCATED));

	edited = copy_bytes(t, v, v.len);
	if (edited.len == 0)
	{
		destroy(t, m);
		test_bytes_free(t, bytes);
		return;
	}
	edited.p[0] = 'X'; /* the magic */
	DD_EXPECT(t, load_refused(t, dd_slice_u8_view(edited), DD_MALFORMED));
	reseal(edited);
	DD_EXPECT(t, load_refused(t, dd_slice_u8_view(edited), DD_MALFORMED));
	memcpy(edited.p, bytes.p, bytes.len);
	edited.p[bytes.len / 2] ^= 0x40; /* a weight: only the CRC tells */
	DD_EXPECT(t, load_refused(t, dd_slice_u8_view(edited), DD_MALFORMED));
	test_bytes_free(t, edited);
	edited = copy_bytes(t, v, v.len - 1); /* cut short */
	DD_EXPECT(t, load_refused(t, dd_slice_u8_view(edited), DD_TRUNCATED));
	test_bytes_free(t, edited);
	edited = copy_bytes(t, v, 70);
	DD_EXPECT(t, load_refused(t, dd_slice_u8_view(edited), DD_TRUNCATED));
	test_bytes_free(t, edited);
	edited = copy_bytes(t, v, v.len + 1); /* one byte too many */
	DD_EXPECT(t, load_refused(t, dd_slice_u8_view(edited), DD_MALFORMED));
	test_bytes_free(t, edited);

	/* Edits a reader must catch even with a CRC that matches them. */
	DD_EXPECT(t, resealed_refused(t, v, 4, 2, DD_UNSUPPORTED));                 /* another version */
	DD_EXPECT(t, resealed_refused_somehow(t, v, 8, 4));                         /* more layers than the file holds */
	DD_EXPECT(t, resealed_refused(t, v, 8, 1, DD_MALFORMED));                   /* one layer */
	DD_EXPECT(t, resealed_refused(t, v, 12, 9, DD_MALFORMED));                  /* no such activation */
	DD_EXPECT(t, resealed_refused(t, v, 20, 5, DD_MALFORMED));                  /* no such optimizer */
	DD_EXPECT(t, resealed_refused(t, v, 20, 0, DD_MALFORMED));                  /* SGD's state is shorter than Adam's */
	DD_EXPECT(t, resealed_refused(t, v, 24, f32_bits(-1.0f), DD_MALFORMED));    /* a negative learning rate */
	DD_EXPECT(t, resealed_refused(t, v, 28, f32_bits(1.0f), DD_MALFORMED));     /* beta1 of 1 */
	DD_EXPECT(t, resealed_refused(t, v, 56, f32_bits(2.0f), DD_MALFORMED));     /* beta1's power above 1 */
	DD_EXPECT(t, resealed_refused(t, v, 64, 0, DD_MALFORMED));                  /* a layer of no units */
	DD_EXPECT(t, resealed_refused(t, v, 68, 5, DD_TRUNCATED));                  /* a wider layer than the file holds */
	DD_EXPECT(t, resealed_refused(t, v, 76, 0x7FC00000u, DD_MALFORMED));        /* a NaN weight */
	DD_EXPECT(t, resealed_refused(t, v, v.len - 8, 0x7F800000u, DD_MALFORMED)); /* an infinite second moment */
	DD_EXPECT(t, resealed_refused(t, v, v.len - 8, f32_bits(-1.0f), DD_MALFORMED)); /* a negative second moment */

	/* The checkpoint itself still loads. */
	out = NULL;
	DD_EXPECT(t, mlp_model_load(v, 1, t->alloc, &out, NULL) == DD_OK && out != NULL);
	destroy(t, out);
	destroy(t, m);
	test_bytes_free(t, bytes);
}

static void test_save_rules(dd_test* t)
{
	const int32_t layers[] = {3, 4, 2};
	mlp_model* m = create_plain(t, widths_of(layers, 3));
	mlp_model* other = create(t, widths_of(layers, 3), MLP_RELU, MLP_LINEAR, MLP_ADAM, 8);
	const size_t need = mlp_save_size(m);
	dd_slice_u8 bytes = test_bytes(t, need);
	dd_slice_u8 second;
	dd_slice_u8 reread;
	const mlp_test_values x = grid(3, 5);
	mlp_test_values y = zeros(2);
	const dd_slice_u8 no_buffer = {NULL, need};
	mlp_model* loaded = NULL;
	dd_arena arena;
	dd_memory_file file;
	size_t size = 0;
	bool untouched = true;
	if (m == NULL || other == NULL || bytes.len != need)
	{
		destroy(t, m);
		destroy(t, other);
		test_bytes_free(t, bytes);
		return;
	}
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_save(NULL, bytes, &size, NULL));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_save(m, no_buffer, &size, NULL));
	DD_EXPECT(t, mlp_save(m, dd_slice_u8_make(bytes.p, 0), &size, NULL) == DD_TOO_SMALL && size == need);
	memset(bytes.p, 0xAB, bytes.len);
	size = 0;
	DD_EXPECT(t, mlp_save(m, dd_slice_u8_make(bytes.p, need - 1), &size, NULL) == DD_TOO_SMALL && size == need);
	for (size_t k = 0; k < bytes.len; ++k)
	{
		untouched = untouched && bytes.p[k] == 0xAB;
	}
	DD_EXPECT(t, untouched); /* too small writes nothing */

	/* A checkpoint is taken between steps. */
	DD_EXPECT(t,
	          mlp_forward(m, view_of(&x), f32s(y.v, 2), NULL) == DD_OK && mlp_backward(m, view_of(&y), NULL) == DD_OK);
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, mlp_save(m, bytes, &size, NULL));
	DD_EXPECT(t, mlp_step(m, NULL) == DD_OK && mlp_save(m, bytes, NULL, NULL) == DD_OK);

	/* A save over an earlier one replaces it whole. */
	dd_arena_init_growable(&arena, t->alloc, 0);
	dd_memory_file_growable(&file, &arena);
	reread = stored_and_read_back(t, &file, dd_slice_u8_view(bytes));
	test_bytes_free(t, reread);
	second = checkpoint_bytes(t, other);
	reread = stored_and_read_back(t, &file, dd_slice_u8_view(second));
	DD_EXPECT_OK(t, mlp_model_load(dd_slice_u8_view(reread), 1, t->alloc, &loaded, NULL));
	if (loaded != NULL)
	{
		const mlp_test_values a = parameters_of(t, loaded);
		const mlp_test_values b = parameters_of(t, other);
		DD_EXPECT(t, same_bits(&a, &b));
	}
	destroy(t, loaded);
	destroy(t, m);
	destroy(t, other);
	test_bytes_free(t, reread);
	test_bytes_free(t, second);
	test_bytes_free(t, bytes);
	dd_arena_free(&arena);
}

/* A checkpoint stored in a file of fixed size and read back through the file's reader loads to the same network. */
static void test_checkpoint_through_files(dd_test* t)
{
	const int32_t layers[] = {2, 3, 1};
	mlp_model* m = create(t, widths_of(layers, 3), MLP_SIGMOID, MLP_LINEAR, MLP_SGD, 3);
	dd_slice_u8 bytes = checkpoint_bytes(t, m);
	dd_slice_u8 storage = test_bytes(t, bytes.len);
	dd_slice_u8 reread;
	dd_memory_file file;
	mlp_model* loaded = NULL;
	if (m == NULL || bytes.len == 0 || storage.len == 0)
	{
		destroy(t, m);
		test_bytes_free(t, bytes);
		test_bytes_free(t, storage);
		return;
	}
	dd_memory_file_fixed(&file, storage, 0);
	reread = stored_and_read_back(t, &file, dd_slice_u8_view(bytes));
	DD_EXPECT_OK(t, mlp_model_load(dd_slice_u8_view(reread), 1, t->alloc, &loaded, NULL));
	if (loaded != NULL)
	{
		const mlp_test_values a = parameters_of(t, loaded);
		const mlp_test_values b = parameters_of(t, m);
		DD_EXPECT(t, same_bits(&a, &b));
	}
	destroy(t, loaded);
	destroy(t, m);
	test_bytes_free(t, reread);
	test_bytes_free(t, storage);
	test_bytes_free(t, bytes);
}

static dd_status load_then_destroy(dd_test* t, const dd_allocator* alloc, void* ctx)
{
	const dd_view_u8* checkpoint = (const dd_view_u8*)ctx;
	mlp_model* m = NULL;
	const dd_status st = mlp_model_load(*checkpoint, 3, alloc, &m, NULL);
	(void)t;
	if (st != DD_OK)
	{
		return st;
	}
	mlp_model_destroy(m, alloc);
	return DD_OK;
}

static void test_load_refuses_each_allocation(dd_test* t)
{
	const int32_t layers[] = {3, 4, 2};
	mlp_model* m = create_plain(t, widths_of(layers, 3));
	dd_slice_u8 bytes = checkpoint_bytes(t, m);
	dd_view_u8 checkpoint = dd_slice_u8_view(bytes);
	if (bytes.len != 0)
	{
		dd_test_refuse_each(t, load_then_destroy, &checkpoint);
	}
	destroy(t, m);
	test_bytes_free(t, bytes);
}

static const dd_test_case mlp_model_cases[] = {
	{"error_texts", test_error_texts},
	{"default_config", test_default_config},
	{"create_validates", test_create_validates},
	{"sizes", test_sizes},
	{"init_and_grow", test_init_and_grow},
	{"model_in_stack_block", test_model_in_stack_block},
	{"refuse_each_allocation", test_refuse_each_allocation},
	{"seed_determinism", test_seed_determinism},
	{"initial_weights", test_initial_weights},
};

static const dd_test_case mlp_training_cases[] = {
	{"golden_bits", test_golden_bits},
	{"layout_forward_backward", test_layout_forward_backward},
	{"forward_rules", test_forward_rules},
	{"backward_rules", test_backward_rules},
	{"gradients_match_differences", test_gradients_match_differences},
	{"adam_by_hand", test_adam_by_hand},
	{"sgd_by_hand", test_sgd_by_hand},
	{"batch_mean", test_batch_mean},
	{"gradient_clip", test_gradient_clip},
	{"step_without_gradients", test_step_without_gradients},
	{"step_invalidates_saved_forward", test_step_invalidates_saved_forward},
	{"non_finite_gradient", test_non_finite_gradient},
	{"learning_rate", test_learning_rate},
	{"copy_from", test_copy_from},
	{"parameter_access", test_parameter_access},
};

static const dd_test_case mlp_checkpoint_cases[] = {
	{"checkpoint_round_trip", test_checkpoint_round_trip},
	{"checkpoint_rejects", test_checkpoint_rejects},
	{"save_rules", test_save_rules},
	{"checkpoint_through_files", test_checkpoint_through_files},
	{"load_refuses_each_allocation", test_load_refuses_each_allocation},
};

const dd_test_suite mlp_model_suite = {"mlp_model", mlp_model_cases,
                                       sizeof mlp_model_cases / sizeof mlp_model_cases[0]};
const dd_test_suite mlp_training_suite = {"mlp_training", mlp_training_cases,
                                          sizeof mlp_training_cases / sizeof mlp_training_cases[0]};
const dd_test_suite mlp_checkpoint_suite = {"mlp_checkpoint", mlp_checkpoint_cases,
                                            sizeof mlp_checkpoint_cases / sizeof mlp_checkpoint_cases[0]};
