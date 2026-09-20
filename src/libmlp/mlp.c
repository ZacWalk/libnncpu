/* mlp.c - the C API: every argument checked and every failure a status. The arithmetic is network.c's and the bytes of
 * a checkpoint are checkpoint.c's. This file sizes a model's one block and carves it. The block is the caller's, or
 * comes from the caller's allocator in mlp_model_create(), mlp_model_load() and mlp_model_grow(), and goes back to it in
 * mlp_model_destroy() or when mlp_model_grow() moves the model out of it; nothing else allocates. */

#include "mlp_model.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

enum
{
	MLP_ARRAY_ALIGN = 4 /* the widest alignment an array takes: int32_t, uint32_t and binary32 */
};

static dd_status mlp_fail(dd_error* error, dd_status status, const char* text)
{
	return dd_fail(error, status, dd_string_cstr(text));
}

static dd_status mlp_too_small(dd_error* error, const char* function, size_t need, size_t have)
{
	char text[160];
	(void)snprintf(text, sizeof text, "%s: the block holds %zu bytes of the %zu it needs", function, have, need);
	return dd_fail(error, DD_TOO_SMALL, dd_string_cstr(text));
}

static bool mlp_valid_activation(mlp_activation activation)
{
	return (uint32_t)activation < (uint32_t)MLP_ACTIVATION_COUNT;
}

static bool mlp_valid_optimizer(mlp_optimizer optimizer)
{
	return (uint32_t)optimizer < (uint32_t)MLP_OPTIMIZER_COUNT;
}

bool mlp_settings_valid(float learning_rate, float beta1, float beta2, float epsilon, float gradient_clip,
                        float momentum)
{
	return isfinite(learning_rate) && learning_rate >= 0.0f && beta1 >= 0.0f && beta1 < 1.0f && beta2 >= 0.0f &&
	       beta2 < 1.0f && isfinite(epsilon) && epsilon > 0.0f && isfinite(gradient_clip) && gradient_clip >= 0.0f &&
	       momentum >= 0.0f && momentum < 1.0f;
}

bool mlp_shape_add_layer(mlp_shape* shape, size_t* previous, size_t width)
{
	const size_t most = SIZE_MAX / (4 * sizeof(float));
	if (width == 0 || width > INT32_MAX)
	{
		return false;
	}
	if (shape->layers > 0)
	{
		const size_t in = *previous + 1; /* the bias is one more input */
		if (in > most / width)
		{
			return false;
		}
		if (shape->count > most - in * width)
		{
			return false;
		}
		shape->count += in * width;
	}
	if (width > shape->widest)
	{
		shape->widest = width;
	}
	if (!dd_add_size(shape->width_sum, width, &shape->width_sum))
	{
		return false;
	}
	shape->layers += 1;
	*previous = width;
	return true;
}

static bool mlp_shape_of(dd_view_i32 widths, bool adam, mlp_shape* shape)
{
	size_t previous = 0;
	memset(shape, 0, sizeof *shape);
	shape->adam = adam;
	for (size_t l = 0; l < widths.len; ++l)
	{
		if (widths.p[l] <= 0 || !mlp_shape_add_layer(shape, &previous, (size_t)widths.p[l]))
		{
			return false;
		}
	}
	return shape->layers >= 2;
}

/* Adds count * each bytes to *total; false when the sum would not fit in a size_t. */
static bool mlp_add_bytes(size_t* total, size_t count, size_t each)
{
	size_t bytes = 0;
	return dd_mul_size(count, each, &bytes) && dd_add_size(*total, bytes, total);
}

/* The bytes a block holds a model of this shape in, with max_batch samples of activations: the struct, every array and
 * the spare bytes the struct's alignment may take. 0 when that overflows, or when a ref could not reach the end. */
static size_t mlp_shape_bytes(const mlp_shape* shape, size_t max_batch)
{
	size_t total = sizeof(struct mlp_model) + (MLP_MODEL_ALIGN - 1);
	size_t activations = 0;
	const bool sized = mlp_add_bytes(&total, shape->layers, sizeof(int32_t)) &&
	                   mlp_add_bytes(&total, shape->layers, 2 * sizeof(uint32_t)) &&
	                   mlp_add_bytes(&total, shape->count, 3 * sizeof(float)) &&
	                   mlp_add_bytes(&total, shape->adam ? shape->count : 0, sizeof(float)) &&
	                   mlp_add_bytes(&total, shape->widest, 2 * sizeof(float)) &&
	                   dd_mul_size(shape->width_sum, max_batch, &activations) &&
	                   mlp_add_bytes(&total, activations, sizeof(float));
	return (sized && total <= UINT32_MAX) ? total : 0;
}

static mlp_shape mlp_model_shape(const mlp_model* model)
{
	mlp_shape shape;
	shape.layers = model->layer_count;
	shape.count = model->count;
	shape.widest = model->widest;
	shape.width_sum = model->width_sum;
	shape.adam = model->optimizer == MLP_ADAM;
	return shape;
}

/* An array of count elements of each bytes, carved from the arena: its ref from the struct at m. */
static dd_ref mlp_carve_ref(dd_arena* arena, const mlp_model* m, size_t count, size_t each)
{
	dd_ref ref = {0, 0};
	size_t bytes = 0;
	const uint8_t* p;
	if (!dd_mul_size(count, each, &bytes))
	{
		arena->failed = true;
		return ref;
	}
	p = (const uint8_t*)dd_arena_alloc(arena, bytes, MLP_ARRAY_ALIGN);
	if (p == NULL)
	{
		return ref;
	}
	MLP_CHECK((size_t)(p - (const uint8_t*)m) <= UINT32_MAX && bytes <= UINT32_MAX);
	ref.off = (uint32_t)(p - (const uint8_t*)m);
	ref.len = (uint32_t)bytes;
	return ref;
}

/* A model of this shape, with max_batch samples of activations, carved from the start of block: its arrays zeroed, its
 * counts and refs set. NULL when the block is too small. */
static mlp_model* mlp_model_carve(dd_slice_u8 block, const mlp_shape* shape, size_t max_batch)
{
	dd_arena arena;
	mlp_model* m;
	size_t activations = 0;
	dd_arena_init(&arena, block);
	m = (mlp_model*)dd_arena_alloc(&arena, sizeof(struct mlp_model), MLP_MODEL_ALIGN);
	if (m == NULL)
	{
		return NULL;
	}
	MLP_CHECK(dd_mul_size(shape->width_sum, max_batch, &activations));
	m->block_bytes = block.len;
	m->shift = (uint32_t)((uint8_t*)m - block.p);
	m->layer_count = shape->layers;
	m->count = shape->count;
	m->widest = shape->widest;
	m->width_sum = shape->width_sum;
	m->max_batch = max_batch;
	m->optimizer = shape->adam ? MLP_ADAM : MLP_SGD;
	m->widths = mlp_carve_ref(&arena, m, shape->layers, sizeof(int32_t));
	m->offsets = mlp_carve_ref(&arena, m, 2 * shape->layers, sizeof(uint32_t));
	m->parameters = mlp_carve_ref(&arena, m, shape->count, sizeof(float));
	m->gradients = mlp_carve_ref(&arena, m, shape->count, sizeof(float));
	m->first_moment = mlp_carve_ref(&arena, m, shape->count, sizeof(float));
	m->second_moment = mlp_carve_ref(&arena, m, shape->adam ? shape->count : 0, sizeof(float));
	m->delta = mlp_carve_ref(&arena, m, shape->widest, sizeof(float));
	m->delta_below = mlp_carve_ref(&arena, m, shape->widest, sizeof(float));
	m->activations = mlp_carve_ref(&arena, m, activations, sizeof(float));
	if (arena.failed)
	{
		return NULL;
	}
	m->size = arena.used - m->shift;
	return m;
}

void mlp_model_layout(mlp_model* model)
{
	const dd_view_i32 widths = mlp_model_widths(model);
	const dd_slice_u32 offsets = mlp_model_offsets_mut(model);
	size_t rows = 0;
	size_t weights = 0;
	for (size_t l = 0; l < model->layer_count; ++l)
	{
		MLP_CHECK(rows <= UINT32_MAX && weights <= UINT32_MAX);
		offsets.p[2 * l] = (uint32_t)rows;
		offsets.p[2 * l + 1] = (uint32_t)weights;
		rows += (size_t)widths.p[l];
		if (l + 1 < model->layer_count)
		{
			weights += ((size_t)widths.p[l] + 1) * (size_t)widths.p[l + 1];
		}
	}
	MLP_CHECK(weights == model->count);
}

/* The shape a configuration describes, and the reason when it describes none. */
static dd_status mlp_config_check(const mlp_config* config, mlp_shape* shape, dd_error* error)
{
	if (config->layers.p == NULL || config->layers.len < 2)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp: a network needs at least two layers");
	}
	if (config->max_batch == 0)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp: max_batch must be at least 1");
	}
	if (!mlp_valid_activation(config->hidden_activation) || !mlp_valid_activation(config->output_activation) ||
	    !mlp_valid_optimizer(config->optimizer))
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp: no such activation or optimizer");
	}
	if (!mlp_settings_valid(config->learning_rate, config->beta1, config->beta2, config->epsilon, config->gradient_clip,
	                        config->momentum))
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT,
		                "mlp: the learning rate, a beta, epsilon, the gradient clip or the momentum is out of range");
	}
	if (!mlp_shape_of(config->layers, config->optimizer == MLP_ADAM, shape))
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp: a layer has no units, or the network is too large");
	}
	if (mlp_shape_bytes(shape, config->max_batch) == 0)
	{
		return mlp_fail(error, DD_TOO_LARGE, "mlp: the network and its batch need a block of more than 4 GB");
	}
	return DD_OK;
}

/* Carves and fills a network for a checked config in block, which holds its shape. */
static mlp_model* mlp_build(dd_slice_u8 block, const mlp_config* config, const mlp_shape* shape)
{
	mlp_model* m = mlp_model_carve(block, shape, config->max_batch);
	dd_slice_i32 widths;
	if (m == NULL)
	{
		return NULL;
	}
	widths = mlp_model_widths_mut(m);
	for (size_t l = 0; l < shape->layers; ++l)
	{
		widths.p[l] = config->layers.p[l];
	}
	mlp_model_layout(m);
	m->hidden = config->hidden_activation;
	m->output = config->output_activation;
	m->learning_rate = config->learning_rate;
	m->beta1 = config->beta1;
	m->beta2 = config->beta2;
	m->epsilon = config->epsilon;
	m->gradient_clip = config->gradient_clip;
	m->momentum = config->momentum;
	m->beta1_power = 1.0f;
	m->beta2_power = 1.0f;
	mlp_network_initialise(m, config->seed);
	return m;
}

/* Copies from into block, which holds it at max_batch: the struct and every array before the activations as they are,
 * then the activations, with the batch the last forward pass kept in them. */
static mlp_model* mlp_model_move(const mlp_model* from, dd_slice_u8 block, size_t max_batch)
{
	const mlp_shape shape = mlp_model_shape(from);
	mlp_model* m = mlp_model_carve(block, &shape, max_batch);
	uint32_t shift;
	size_t size;
	dd_ref activations;
	if (m == NULL)
	{
		return NULL;
	}
	shift = m->shift;
	size = m->size;
	activations = m->activations;
	MLP_CHECK(from->activations.len <= activations.len);
	memcpy(m, from, from->activations.off);
	m->block_bytes = block.len;
	m->shift = shift;
	m->size = size;
	m->activations = activations;
	m->max_batch = max_batch;
	m->owned = false;
	memcpy(mlp_model_bytes(m, activations), mlp_model_cbytes(from, from->activations), from->activations.len);
	return m;
}

mlp_config mlp_default_config(void)
{
	mlp_config config;
	memset(&config, 0, sizeof config);
	config.layers.p = NULL;
	config.layers.len = 0;
	config.hidden_activation = MLP_RELU;
	config.output_activation = MLP_LINEAR;
	config.optimizer = MLP_ADAM;
	config.learning_rate = 1e-3f;
	config.beta1 = 0.9f;
	config.beta2 = 0.999f;
	config.epsilon = 1e-8f;
	config.gradient_clip = 0.0f;
	config.momentum = 0.9f;
	config.seed = 0;
	config.max_batch = 1;
	return config;
}

size_t mlp_model_size(const mlp_config* config)
{
	mlp_shape shape;
	if (config == NULL || mlp_config_check(config, &shape, NULL) != DD_OK)
	{
		return 0;
	}
	return mlp_shape_bytes(&shape, config->max_batch);
}

dd_status mlp_model_init(dd_slice_u8 block, const mlp_config* config, mlp_model** out, dd_error* error)
{
	mlp_shape shape;
	size_t need;
	mlp_model* built;
	dd_status st;
	if (config == NULL || out == NULL)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_model_init needs a config and a place for the model");
	}
	st = mlp_config_check(config, &shape, error);
	if (st != DD_OK)
	{
		return st;
	}
	need = mlp_shape_bytes(&shape, config->max_batch);
	if (block.p == NULL && block.len != 0)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_model_init: the block has a length but no bytes");
	}
	if (block.len < need)
	{
		return mlp_too_small(error, "mlp_model_init", need, block.len);
	}
	built = mlp_build(block, config, &shape);
	MLP_CHECK(built != NULL);
	*out = built;
	return DD_OK;
}

dd_status mlp_model_create(const mlp_config* config, const dd_allocator* alloc, mlp_model** out, dd_error* error)
{
	mlp_shape shape;
	size_t need;
	uint8_t* raw;
	mlp_model* built;
	dd_status st;
	if (config == NULL || alloc == NULL || out == NULL)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT,
		                "mlp_model_create needs a config, an allocator and a place for the model");
	}
	st = mlp_config_check(config, &shape, error);
	if (st != DD_OK)
	{
		return st;
	}
	need = mlp_shape_bytes(&shape, config->max_batch);
	raw = (uint8_t*)dd_alloc(alloc, need); /* mlp_model_carve zeroes every part it carves */
	if (raw == NULL)
	{
		return mlp_fail(error, DD_NO_MEMORY, "mlp_model_create: the allocator refused the model's block");
	}
	built = mlp_build(dd_slice_u8_make(raw, need), config, &shape);
	MLP_CHECK(built != NULL);
	built->owned = true;
	*out = built;
	return DD_OK;
}

void mlp_model_destroy(mlp_model* model, const dd_allocator* alloc)
{
	if (model == NULL)
	{
		return;
	}
	MLP_CHECK(model->owned == (alloc != NULL));
	if (model->owned)
	{
		dd_free(alloc, (uint8_t*)model - model->shift, model->block_bytes);
	}
}

dd_status mlp_model_grow(mlp_model** model, size_t max_batch, const dd_allocator* alloc, dd_slice_u8 block,
                         dd_error* error)
{
	mlp_model* from;
	mlp_model* moved;
	size_t need;
	bool owned = false;
	if (model == NULL || *model == NULL)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_model_grow: no model");
	}
	from = *model;
	if (max_batch <= from->max_batch)
	{
		return DD_OK;
	}
	if (from->owned && alloc == NULL)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT,
		                "mlp_model_grow: a model in a block of its own needs the allocator the block came from");
	}
	need = mlp_model_size_for_batch(from, max_batch);
	if (need == 0)
	{
		return mlp_fail(error, DD_TOO_LARGE, "mlp_model_grow: the batch needs a block of more than 4 GB");
	}
	if (block.len == 0)
	{
		uint8_t* raw;
		if (alloc == NULL)
		{
			return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_model_grow needs a block or an allocator");
		}
		raw = (uint8_t*)dd_alloc(alloc, need);
		if (raw == NULL)
		{
			return mlp_fail(error, DD_NO_MEMORY, "mlp_model_grow: the allocator refused the larger block");
		}
		block = dd_slice_u8_make(raw, need);
		owned = true;
	}
	else if (block.p == NULL)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_model_grow: the block has a length but no bytes");
	}
	else if (block.len < need)
	{
		return mlp_too_small(error, "mlp_model_grow", need, block.len);
	}
	else
	{
		const uintptr_t src = (uintptr_t)((const uint8_t*)from - from->shift);
		const uintptr_t dst = (uintptr_t)block.p;
		if (dst >= src ? dst - src < from->block_bytes : src - dst < block.len)
		{
			return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_model_grow: the destination overlaps the model's block");
		}
	}
	moved = mlp_model_move(from, block, max_batch);
	MLP_CHECK(moved != NULL);
	moved->owned = owned;
	if (from->owned)
	{
		dd_free(alloc, (uint8_t*)from - from->shift, from->block_bytes);
	}
	*model = moved;
	return DD_OK;
}

size_t mlp_model_size_for_batch(const mlp_model* model, size_t max_batch)
{
	mlp_shape shape;
	if (model == NULL)
	{
		return 0;
	}
	shape = mlp_model_shape(model);
	return mlp_shape_bytes(&shape, max_batch);
}

size_t mlp_max_batch(const mlp_model* model)
{
	return model != NULL ? model->max_batch : 0;
}

size_t mlp_input_size(const mlp_model* model)
{
	return model != NULL ? (size_t)mlp_model_widths(model).p[0] : 0;
}

size_t mlp_output_size(const mlp_model* model)
{
	return model != NULL ? (size_t)mlp_model_widths(model).p[model->layer_count - 1] : 0;
}

size_t mlp_parameter_count(const mlp_model* model)
{
	return model != NULL ? model->count : 0;
}

dd_status mlp_forward(mlp_model* model, dd_view_f32 inputs, dd_slice_f32 outputs, dd_error* error)
{
	size_t in;
	size_t out;
	size_t samples;
	size_t wanted = 0;
	if (model == NULL)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_forward: no model");
	}
	mlp_network_forget(model);
	if (inputs.p == NULL || outputs.p == NULL || inputs.len == 0 || outputs.len == 0)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_forward: no inputs or no room for the outputs");
	}
	in = mlp_input_size(model);
	out = mlp_output_size(model);
	if (inputs.len % in != 0)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_forward: the inputs are not a whole number of samples");
	}
	samples = inputs.len / in;
	if (!dd_mul_size(samples, out, &wanted) || outputs.len != wanted)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_forward: the outputs do not hold one row for each sample");
	}
	if (samples > model->max_batch)
	{
		char text[160];
		(void)snprintf(text, sizeof text, "mlp_forward: %zu samples, and the model holds %zu (see mlp_model_grow)",
		               samples, model->max_batch);
		return dd_fail(error, DD_LIMIT, dd_string_cstr(text));
	}
	mlp_network_forward(model, inputs, outputs);
	return DD_OK;
}

dd_status mlp_backward(mlp_model* model, dd_view_f32 output_gradients, dd_error* error)
{
	size_t out;
	size_t samples;
	if (model == NULL || output_gradients.p == NULL || output_gradients.len == 0)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_backward needs a model and the output gradients");
	}
	out = mlp_output_size(model);
	if (output_gradients.len % out != 0)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT,
		                "mlp_backward: the output gradients are not a whole number of samples");
	}
	samples = output_gradients.len / out;
	if (model->kept == 0)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT,
		                "mlp_backward: no batch is kept; each backward pass follows its own forward pass");
	}
	if (samples != model->kept)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT,
		                "mlp_backward: the output gradients are not for the batch the forward pass kept");
	}
	mlp_network_backward(model, output_gradients);
	return DD_OK;
}

dd_status mlp_step(mlp_model* model, dd_error* error)
{
	if (model == NULL)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_step: no model");
	}
	if (!mlp_network_step(model))
	{
		return mlp_fail(error, DD_MALFORMED,
		                "mlp_step: the mean gradient or its update is not finite, and was discarded");
	}
	return DD_OK;
}

dd_status mlp_copy_from(mlp_model* model, const mlp_model* source, dd_error* error)
{
	dd_view_f32 from;
	dd_slice_f32 to;
	if (model == NULL || source == NULL)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_copy_from needs two models");
	}
	if (model == source)
	{
		return DD_OK;
	}
	/* The hidden activation describes nothing in a network without hidden layers. */
	if (model->layer_count != source->layer_count ||
	    memcmp(mlp_model_widths(model).p, mlp_model_widths(source).p, model->layer_count * sizeof(int32_t)) != 0 ||
	    model->output != source->output || (model->layer_count > 2 && model->hidden != source->hidden))
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT,
		                "mlp_copy_from: the models' layer widths or activations are not the same");
	}
	from = mlp_model_cfloats(source, source->parameters);
	to = mlp_model_floats(model, model->parameters);
	MLP_CHECK(from.len == to.len);
	memcpy(to.p, from.p, from.len * sizeof(float));
	mlp_network_forget_gradients(model);
	return DD_OK;
}

dd_status mlp_parameters(const mlp_model* model, dd_slice_f32 values)
{
	dd_view_f32 parameters;
	if (model == NULL || values.p == NULL)
	{
		return DD_INVALID_ARGUMENT;
	}
	parameters = mlp_model_cfloats(model, model->parameters);
	if (values.len != parameters.len)
	{
		return DD_INVALID_ARGUMENT;
	}
	memcpy(values.p, parameters.p, parameters.len * sizeof(float));
	return DD_OK;
}

dd_status mlp_set_parameters(mlp_model* model, dd_view_f32 values)
{
	dd_slice_f32 parameters;
	if (model == NULL || values.p == NULL)
	{
		return DD_INVALID_ARGUMENT;
	}
	parameters = mlp_model_floats(model, model->parameters);
	if (values.len != parameters.len)
	{
		return DD_INVALID_ARGUMENT;
	}
	for (size_t k = 0; k < values.len; ++k)
	{
		if (!isfinite(values.p[k]))
		{
			return DD_INVALID_ARGUMENT;
		}
	}
	memcpy(parameters.p, values.p, values.len * sizeof(float));
	mlp_network_forget_gradients(model);
	return DD_OK;
}

dd_status mlp_gradients(const mlp_model* model, dd_slice_f32 values)
{
	dd_view_f32 gradients;
	if (model == NULL || values.p == NULL)
	{
		return DD_INVALID_ARGUMENT;
	}
	gradients = mlp_model_cfloats(model, model->gradients);
	if (values.len != gradients.len)
	{
		return DD_INVALID_ARGUMENT;
	}
	memcpy(values.p, gradients.p, gradients.len * sizeof(float));
	return DD_OK;
}

dd_status mlp_set_learning_rate(mlp_model* model, float learning_rate)
{
	if (model == NULL || !isfinite(learning_rate) || learning_rate < 0.0f)
	{
		return DD_INVALID_ARGUMENT;
	}
	model->learning_rate = learning_rate;
	return DD_OK;
}

dd_status mlp_scale_learning_rate(mlp_model* model, float factor)
{
	float scaled;
	if (model == NULL || !isfinite(factor) || factor <= 0.0f)
	{
		return DD_INVALID_ARGUMENT;
	}
	scaled = model->learning_rate * factor;
	if (!isfinite(scaled))
	{
		return DD_INVALID_ARGUMENT;
	}
	model->learning_rate = scaled;
	return DD_OK;
}

float mlp_learning_rate(const mlp_model* model)
{
	return model != NULL ? model->learning_rate : 0.0f;
}

size_t mlp_save_size(const mlp_model* model)
{
	if (model == NULL)
	{
		return 0;
	}
	return mlp_checkpoint_file_size(model->layer_count, model->count, model->optimizer == MLP_ADAM);
}

dd_status mlp_save(const mlp_model* model, dd_slice_u8 out, size_t* size, dd_error* error)
{
	size_t need;
	if (model == NULL || (out.p == NULL && out.len != 0))
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_save needs a model and a buffer");
	}
	if (model->pending != 0)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_save: gradients are pending; save between steps");
	}
	need = mlp_save_size(model);
	if (size != NULL)
	{
		*size = need;
	}
	if (out.len < need)
	{
		char text[128];
		(void)snprintf(text, sizeof text, "mlp_save: the buffer holds %zu bytes of the %zu the checkpoint needs",
		               out.len, need);
		return dd_fail(error, DD_TOO_SMALL, dd_string_cstr(text));
	}
	mlp_checkpoint_write(model, mlp_slice_u8_sub(out, 0, need));
	return DD_OK;
}

/* The checks every load makes before it takes a block: the arguments, the checkpoint whole, and the block's size. */
static dd_status mlp_load_check(dd_view_u8 checkpoint, size_t max_batch, mlp_checkpoint_head* head, size_t* need,
                                dd_error* error)
{
	dd_status st;
	if (checkpoint.p == NULL && checkpoint.len != 0)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp: the checkpoint has a length but no bytes");
	}
	if (max_batch == 0)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp: max_batch must be at least 1");
	}
	st = mlp_checkpoint_probe(checkpoint, head, error);
	if (st != DD_OK)
	{
		return st;
	}
	*need = mlp_shape_bytes(&head->shape, max_batch);
	if (*need == 0)
	{
		return mlp_fail(error, DD_TOO_LARGE, "mlp: the network and its batch need a block of more than 4 GB");
	}
	return DD_OK;
}

dd_status mlp_model_load_size(dd_view_u8 checkpoint, size_t max_batch, size_t* size, dd_error* error)
{
	mlp_checkpoint_head head;
	size_t need = 0;
	dd_status st;
	if (size == NULL)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_model_load_size needs a place for the size");
	}
	st = mlp_load_check(checkpoint, max_batch, &head, &need, error);
	if (st != DD_OK)
	{
		return st;
	}
	*size = need;
	return DD_OK;
}

/* The model of a checked checkpoint, carved and filled in block, which holds it. */
static mlp_model* mlp_load_into(dd_slice_u8 block, dd_view_u8 checkpoint, const mlp_checkpoint_head* head,
                                size_t max_batch)
{
	mlp_model* loaded = mlp_model_carve(block, &head->shape, max_batch);
	MLP_CHECK(loaded != NULL);
	mlp_checkpoint_fill(loaded, checkpoint, head);
	return loaded;
}

dd_status mlp_model_load_init(dd_slice_u8 block, dd_view_u8 checkpoint, size_t max_batch, mlp_model** out,
                              dd_error* error)
{
	mlp_checkpoint_head head;
	size_t need = 0;
	dd_status st;
	if (out == NULL)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_model_load_init needs a place for the model");
	}
	st = mlp_load_check(checkpoint, max_batch, &head, &need, error);
	if (st != DD_OK)
	{
		return st;
	}
	if (block.p == NULL && block.len != 0)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_model_load_init: the block has a length but no bytes");
	}
	if (block.len < need)
	{
		return mlp_too_small(error, "mlp_model_load_init", need, block.len);
	}
	*out = mlp_load_into(block, checkpoint, &head, max_batch);
	return DD_OK;
}

dd_status mlp_model_load(dd_view_u8 checkpoint, size_t max_batch, const dd_allocator* alloc, mlp_model** out,
                         dd_error* error)
{
	mlp_checkpoint_head head;
	size_t need = 0;
	uint8_t* raw;
	mlp_model* loaded;
	dd_status st;
	if (alloc == NULL || out == NULL)
	{
		return mlp_fail(error, DD_INVALID_ARGUMENT, "mlp_model_load needs an allocator and a place for the model");
	}
	st = mlp_load_check(checkpoint, max_batch, &head, &need, error);
	if (st != DD_OK)
	{
		return st;
	}
	raw = (uint8_t*)dd_alloc(alloc, need); /* mlp_model_carve zeroes every part it carves */
	if (raw == NULL)
	{
		return mlp_fail(error, DD_NO_MEMORY, "mlp_model_load: the allocator refused the model's block");
	}
	loaded = mlp_load_into(dd_slice_u8_make(raw, need), checkpoint, &head, max_batch);
	loaded->owned = true;
	*out = loaded;
	return DD_OK;
}
