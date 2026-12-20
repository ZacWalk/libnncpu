/* mlp_model.h - the model's block, and what the mlp sources share. Internal: nothing outside src\libmlp includes it.
 *
 * A model is one block: struct mlp_model first, its arrays after it, the activations last. Each array is a ref - an
 * offset from the struct and a length in bytes - so nothing in the block points into it, and mlp_model_grow() moves a
 * model by memcpy. mlp.c carves a block for a shape, and says how big that block is.
 */

#ifndef MLP_MODEL_H
#define MLP_MODEL_H

#include "mlp.h"
#include "mlp_base.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum
{
	MLP_MODEL_ALIGN = 16, /* the struct starts on this boundary, so a block carries up to this much less one spare */
	MLP_CHECKPOINT_HEADER_BYTES = 64, /* a checkpoint's fixed header, before its widths */
	MLP_CHECKPOINT_CRC_BYTES = 4,     /* its CRC-32, at the end */
};

struct mlp_model
{
	size_t size;        /* bytes from the struct to the end of the activations: what mlp_model_grow() copies */
	size_t block_bytes; /* the whole block, as it was allocated: what an owned block's free is told */
	uint32_t shift;     /* bytes from the block's start to the struct: an owned block is freed from there */
	bool owned;         /* the block came from the caller's allocator, and goes back to it */
	size_t layer_count;
	size_t count;     /* weights and biases */
	size_t widest;    /* the widest layer: the length of each delta */
	size_t width_sum; /* the widths added up: the floats one sample's activations take */
	size_t max_batch; /* the most samples the activations hold */
	size_t kept;      /* samples in the batch the last forward pass kept; 0 for none */
	size_t pending;   /* samples the gradients sum, since the last step */
	mlp_activation hidden;
	mlp_activation output;
	mlp_optimizer optimizer;
	float learning_rate;
	float beta1;
	float beta2;
	float epsilon;
	float gradient_clip;
	float momentum;
	uint64_t steps;
	float beta1_power; /* beta1 raised to the steps taken: Adam's bias correction, as a running product */
	float beta2_power;
	dd_ref widths;  /* int32_t per layer, inputs first */
	dd_ref offsets; /* uint32_t pairs per layer: the widths of the layers before it, where its weights start */
	dd_ref parameters;
	dd_ref gradients;
	dd_ref first_moment;
	dd_ref second_moment; /* empty for SGD */
	dd_ref delta;         /* back-propagation's two error buffers, each as wide as the widest layer */
	dd_ref delta_below;
	dd_ref activations; /* max_batch samples' rows of every layer, one layer after another */
};

/* The shape a model's arrays are sized from. */
typedef struct mlp_shape
{
	size_t layers;
	size_t count; /* weights and biases */
	size_t widest;
	size_t width_sum;
	bool adam;
} mlp_shape;

/* A checkpoint's header, probed from its bytes before a model is built for it. */
typedef struct mlp_checkpoint_head
{
	mlp_shape shape;
	mlp_activation hidden;
	mlp_activation output;
	float learning_rate;
	float beta1;
	float beta2;
	float epsilon;
	float gradient_clip;
	float momentum;
	uint64_t steps;
	float beta1_power;
	float beta2_power;
} mlp_checkpoint_head;

static inline uint8_t* mlp_model_bytes(mlp_model* m, dd_ref r)
{
	MLP_CHECK(r.off <= m->size && r.len <= m->size - r.off);
	return (uint8_t*)m + r.off;
}

static inline const uint8_t* mlp_model_cbytes(const mlp_model* m, dd_ref r)
{
	MLP_CHECK(r.off <= m->size && r.len <= m->size - r.off);
	return (const uint8_t*)m + r.off;
}

static inline dd_slice_f32 mlp_model_floats(mlp_model* m, dd_ref r)
{
	MLP_CHECK(r.len % sizeof(float) == 0);
	dd_slice_f32 s;
	s.p = (float*)mlp_model_bytes(m, r);
	s.len = r.len / sizeof(float);
	return s;
}

static inline dd_view_f32 mlp_model_cfloats(const mlp_model* m, dd_ref r)
{
	MLP_CHECK(r.len % sizeof(float) == 0);
	dd_view_f32 v;
	v.p = (const float*)mlp_model_cbytes(m, r);
	v.len = r.len / sizeof(float);
	return v;
}

static inline dd_view_i32 mlp_model_widths(const mlp_model* m)
{
	dd_view_i32 v;
	MLP_CHECK(m->widths.len == m->layer_count * sizeof(int32_t));
	v.p = (const int32_t*)mlp_model_cbytes(m, m->widths);
	v.len = m->layer_count;
	return v;
}

static inline dd_slice_i32 mlp_model_widths_mut(mlp_model* m)
{
	dd_slice_i32 s;
	MLP_CHECK(m->widths.len == m->layer_count * sizeof(int32_t));
	s.p = (int32_t*)mlp_model_bytes(m, m->widths);
	s.len = m->layer_count;
	return s;
}

static inline dd_view_u32 mlp_model_offsets(const mlp_model* m)
{
	dd_view_u32 v;
	MLP_CHECK(m->offsets.len == 2 * m->layer_count * sizeof(uint32_t));
	v.p = (const uint32_t*)mlp_model_cbytes(m, m->offsets);
	v.len = 2 * m->layer_count;
	return v;
}

static inline dd_slice_u32 mlp_model_offsets_mut(mlp_model* m)
{
	dd_slice_u32 s;
	MLP_CHECK(m->offsets.len == 2 * m->layer_count * sizeof(uint32_t));
	s.p = (uint32_t*)mlp_model_bytes(m, m->offsets);
	s.len = 2 * m->layer_count;
	return s;
}

/* Adds a layer `width` wide to `shape`, whose last layer was *previous wide. False for a width the model cannot
 * hold, or for a parameter count that overflows. */
bool mlp_shape_add_layer(mlp_shape* shape, size_t* previous, size_t width);
bool mlp_settings_valid(float learning_rate, float beta1, float beta2, float epsilon, float gradient_clip,
                        float momentum);
/* Sets every layer's offsets from the widths in the block. */
void mlp_model_layout(mlp_model* model);

void mlp_network_initialise(mlp_model* model, uint64_t seed);
void mlp_network_forward(mlp_model* model, dd_view_f32 inputs, dd_slice_f32 outputs);
void mlp_network_backward(mlp_model* model, dd_view_f32 output_gradients);
bool mlp_network_step(mlp_model* model);
void mlp_network_forget(mlp_model* model);
void mlp_network_forget_gradients(mlp_model* model);

size_t mlp_checkpoint_file_size(size_t layers, size_t parameters, bool adam);
void mlp_checkpoint_write(const mlp_model* model, dd_slice_u8 out);
/* Checks a checkpoint whole and reads its header into *head: DD_TRUNCATED, DD_MALFORMED or DD_UNSUPPORTED, with the
 * reason, for one mlp_checkpoint_fill() must not be given. */
dd_status mlp_checkpoint_probe(dd_view_u8 bytes, mlp_checkpoint_head* head, dd_error* error);
void mlp_checkpoint_fill(mlp_model* model, dd_view_u8 bytes, const mlp_checkpoint_head* head);

#endif
