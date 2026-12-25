/* mlp.h - the public API of the mlp library.
 *
 * A multilayer perceptron in binary32: fully connected layers of ReLU, tanh, sigmoid or linear units, trained by
 * mini-batch gradient descent with momentum or by Adam, with checkpoints that keep the optimiser's state. It makes no
 * system call and has no allocator of its own: the caller supplies the seed, the memory - a block, or the dd_allocator
 * one comes from - and the bytes of a checkpoint. This header and dd.h are the whole public surface.
 *
 * Typical use:
 *
 *   const int32_t widths[] = {4, 64, 64, 3};
 *   mlp_config config = mlp_default_config();   // ReLU hidden, linear out, Adam
 *   config.layers.p = widths;
 *   config.layers.len = 4;
 *   config.seed = 42;                            // the same seed gives the same network
 *   config.max_batch = 32;                       // the most samples one forward or backward call takes
 *   mlp_model* model = NULL;
 *   if (mlp_model_create(&config, &alloc, &model, &error) != DD_OK) { ...error.text... }
 *
 *   mlp_forward(model, inputs, outputs, &error);  // rows of 4 in, of 3 out; the batch is kept
 *   // ... the loss's gradient with respect to each output of each sample ...
 *   mlp_backward(model, output_gradients, &error); // adds them up
 *   mlp_step(model, &error);                       // one update with their mean
 *
 *   // A checkpoint is bytes: the caller stores them, atomically if it cares (see docs/design.md#the-checkpoint).
 *   size_t size = mlp_save_size(model);
 *   mlp_save(model, buffer_of_size, &size, &error);
 *   mlp_model_destroy(model, &alloc);
 *
 * Numerics: binary32 throughout, in one fixed order of operations, with no multiply-add contracted into a fused one,
 * so a network of ReLU and linear units gives the same bits across supported builds. Tanh and sigmoid use the C
 * library's functions, whose last bit may differ between platforms. Initialization is deterministic for a fixed seed
 * and configuration.
 *
 * Memory: a model is one block holding its parameters, gradients, optimizer state and the activations of up to
 * max_batch samples, which refers to itself only by offsets, so it moves by a copy. mlp_model_init() and
 * mlp_model_load_init() place it in the caller's block; mlp_model_create() and mlp_model_load() take it from the
 * caller's allocator; mlp_model_grow() moves it into a larger one.
 *
 * Errors: a failing call returns a dd_status - DD_INVALID_ARGUMENT for what it cannot take, a configuration that
 * describes no network or a call out of order; DD_LIMIT for a batch larger than the model holds; DD_MALFORMED for a
 * mean gradient that is not finite or a checkpoint that breaks its format; DD_TRUNCATED for a checkpoint cut short;
 * DD_UNSUPPORTED for a checkpoint of another version; DD_TOO_SMALL for a caller's block or buffer too small; DD_NO_MEMORY
 * when the allocator refuses - and, where it takes one, fills the dd_error (which may be null) with the reason.
 *
 * Threading: use a model from one thread at a time; separate models are independent.
 */

#ifndef MLP_H
#define MLP_H

#include "dd.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

typedef enum mlp_activation
{
	MLP_LINEAR = 0,
	MLP_RELU = 1,
	MLP_TANH = 2,
	MLP_SIGMOID = 3
} mlp_activation;

enum
{
	MLP_ACTIVATION_COUNT = 4
};

typedef enum mlp_optimizer
{
	MLP_SGD = 0, /* gradient descent with classical momentum */
	MLP_ADAM = 1 /* Adam, with bias correction */
} mlp_optimizer;

enum
{
	MLP_OPTIMIZER_COUNT = 2
};

/* What a model is made from: read by the call that makes it, and needed no longer. */
typedef struct mlp_config
{
	/* Layer widths, inputs first and outputs last; at least two layers, each at least one. */
	dd_view_i32 layers;
	mlp_activation hidden_activation; /* every layer between the first and the last */
	mlp_activation output_activation; /* the last layer */
	mlp_optimizer optimizer;
	float learning_rate; /* at least 0 */
	float beta1;         /* Adam: in [0, 1) */
	float beta2;         /* Adam: in [0, 1) */
	float epsilon;       /* Adam: above 0 */
	/* The most the L2 norm of a step's mean gradient, over every parameter, may be; a larger one is scaled down to it. 0
	 * turns clipping off. */
	float gradient_clip;
	float momentum; /* SGD: in [0, 1) */
	/* Initial weights: uniform He for ReLU layers, uniform Xavier for the rest, from splitmix64 seeded with this value;
	 * biases start at 0. Every value is a seed; mlp draws none of its own. */
	uint32_t seed;
	/* The most samples one mlp_forward() or mlp_backward() call takes; at least 1. Sizes the activations in the model's
	 * block. */
	size_t max_batch;
} mlp_config;

/* ReLU hidden units, linear outputs and Adam with learning rate 0.001, beta1 0.9, beta2 0.999, epsilon 1e-8, no
 * clipping, momentum 0.9 for SGD, seed 0, max_batch 1, and no layers: set layers before making a model. */
mlp_config mlp_default_config(void);

typedef struct mlp_model mlp_model;

/* ---- making and sizing ------------------------------------------------------------------------------------------- */

/* The bytes of the block mlp_model_init() needs for config; 0 when config describes no network, or one too large. */
size_t mlp_model_size(const mlp_config* config);

/* Makes a network in block, which must hold mlp_model_size(config) bytes (DD_TOO_SMALL otherwise), stays the caller's
 * and must outlive the model. On success *out points into the block; on failure *out is unchanged. */
dd_status mlp_model_init(dd_slice_u8 block, const mlp_config* config, mlp_model** out, dd_error* error);

/* mlp_model_size(), one block of that size from alloc, then mlp_model_init() in it. */
dd_status mlp_model_create(const mlp_config* config, const dd_allocator* alloc, mlp_model** out, dd_error* error);

/* Gives a model's block back to alloc, the allocator it came from, when the model holds one of its own - made by
 * mlp_model_create() or mlp_model_load(), or grown into one from an allocator. A model in the caller's block is
 * destroyed with alloc null, and the block stays the caller's. Null is ignored. */
void mlp_model_destroy(mlp_model* model, const dd_allocator* alloc);

/* The bytes of the block a model of this one's shape needs to hold max_batch samples; 0 for a null model or a size
 * too large. */
size_t mlp_model_size_for_batch(const mlp_model* model, size_t max_batch);

/* Makes room for max_batch samples; a model that already holds that many is left as it is. Otherwise the model moves,
 * with its parameters, optimizer state, pending gradients and kept batch, into block - which must hold
 * mlp_model_size_for_batch(*model, max_batch) bytes (DD_TOO_SMALL otherwise), stays the caller's and must outlive the
 * model - or, when block is empty, into one from alloc, and *model is updated. A block that overlaps the current block
 * is refused with DD_INVALID_ARGUMENT. The block the model leaves goes back to
 * alloc when it was the model's own, and otherwise stays the caller's. alloc may be null only when block is given and
 * the model is in the caller's block. On failure *model is unchanged and still usable. */
dd_status mlp_model_grow(mlp_model** model, size_t max_batch, const dd_allocator* alloc, dd_slice_u8 block,
                         dd_error* error);

/* The most samples a forward or backward call takes. 0 for a null model. */
size_t mlp_max_batch(const mlp_model* model);

/* The widths of the first and last layers, and the number of weights and biases. 0 for a null model. */
size_t mlp_input_size(const mlp_model* model);
size_t mlp_output_size(const mlp_model* model);
size_t mlp_parameter_count(const mlp_model* model);

/* ---- training ---------------------------------------------------------------------------------------------------- */

/* Runs the rows of inputs (mlp_input_size() values each; there are inputs.len / mlp_input_size() of them) and writes
 * one row of mlp_output_size() values per sample to outputs, which must hold exactly that many. The model keeps the
 * batch - what each layer computed - for mlp_backward(); any call here, failed or not, forgets the batch kept before.
 * outputs may be the memory of inputs. DD_LIMIT when the batch has more samples than max_batch. */
dd_status mlp_forward(mlp_model* model, dd_view_f32 inputs, dd_slice_f32 outputs, dd_error* error);

/* Takes the loss's gradient with respect to every output of the batch the last mlp_forward() kept - one row of
 * mlp_output_size() values per sample - and adds the gradients of the weights and biases it implies, summed over the
 * samples, to those pending for the next step. Uses the batch up: DD_INVALID_ARGUMENT when there is none, or when the
 * number of samples is not the kept batch's. */
dd_status mlp_backward(mlp_model* model, dd_view_f32 output_gradients, dd_error* error);

/* One update with the mean of the pending gradients, over every sample mlp_backward() has taken since the last step:
 * clipped to gradient_clip, then applied by the optimizer. Clears them and forgets the batch kept by a forward pass.
 * Does nothing when none are pending. A mean that is not finite, or one whose update would overflow a parameter or the
 * optimizer's state, is discarded unapplied, with DD_MALFORMED, and leaves the kept batch alone. */
dd_status mlp_step(mlp_model* model, dd_error* error);

/* Copies the weights and biases of source, which must have the same layer widths and activations (DD_INVALID_ARGUMENT
 * otherwise), into model. model keeps its own learning rate and optimizer state, and forgets its kept batch and pending
 * gradients. */
dd_status mlp_copy_from(mlp_model* model, const mlp_model* source, dd_error* error);

/* The parameters, as mlp_parameter_count() floats: for each layer after the first, its weights by input - every weight
 * from input 0, one per output, then every one from input 1, ... - then its biases. mlp_set_parameters() replaces them,
 * and forgets the kept batch and pending gradients; mlp_gradients() reads the pending gradients' sums, in the same
 * order. The slice or view must hold exactly that many values (DD_INVALID_ARGUMENT otherwise), and those set must all be
 * finite (DD_INVALID_ARGUMENT, changing nothing, otherwise). */
dd_status mlp_parameters(const mlp_model* model, dd_slice_f32 values);
dd_status mlp_set_parameters(mlp_model* model, dd_view_f32 values);
dd_status mlp_gradients(const mlp_model* model, dd_slice_f32 values);

/* The learning rate the next step uses. mlp_set_learning_rate() takes a finite one of at least 0;
 * mlp_scale_learning_rate() multiplies it by a finite factor above 0, and refuses one that would leave it infinite.
 * Each refuses with DD_INVALID_ARGUMENT and changes nothing. mlp_learning_rate() answers 0 for a null model. */
dd_status mlp_set_learning_rate(mlp_model* model, float learning_rate);
dd_status mlp_scale_learning_rate(mlp_model* model, float factor);
float mlp_learning_rate(const mlp_model* model);

/* ---- checkpoints ------------------------------------------------------------------------------------------------- */

/* The checkpoint's size in bytes: layers, activations, optimizer settings, learning rate, weights, biases, optimizer
 * state and step count, with a CRC-32. 0 for a null model. */
size_t mlp_save_size(const mlp_model* model);

/* Writes the checkpoint into the first mlp_save_size() bytes of out, and its length to *size (which may be null). When
 * out is too small, DD_TOO_SMALL with *size the length it needs, and nothing written. DD_INVALID_ARGUMENT while
 * gradients are pending: a checkpoint is taken between steps. Storing the bytes - atomically, as a new file flushed and
 * then moved over the old one - is the caller's job. */
dd_status mlp_save(const mlp_model* model, dd_slice_u8 out, size_t* size, dd_error* error);

/* The bytes of the block mlp_model_load_init() needs for checkpoint, holding max_batch samples (at least 1). The
 * checkpoint is checked whole, as loading it would: DD_TRUNCATED, DD_MALFORMED or DD_UNSUPPORTED when it would be
 * refused. *size is written only on success. */
dd_status mlp_model_load_size(dd_view_u8 checkpoint, size_t max_batch, size_t* size, dd_error* error);

/* Makes the model a checkpoint mlp_save() wrote, holding max_batch samples, in block, which must hold
 * mlp_model_load_size() bytes, stays the caller's and must outlive the model. It continues training exactly as the
 * saved one would have. Everything is checked before *out is set, and only then. */
dd_status mlp_model_load_init(dd_slice_u8 block, dd_view_u8 checkpoint, size_t max_batch, mlp_model** out,
                              dd_error* error);

/* mlp_model_load_size(), one block of that size from alloc, then mlp_model_load_init() in it. */
dd_status mlp_model_load(dd_view_u8 checkpoint, size_t max_batch, const dd_allocator* alloc, mlp_model** out,
                         dd_error* error);

#ifdef __cplusplus
}
#endif

#endif
