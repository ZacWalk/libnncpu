/* mlp.h - the public API of the mlp library.
 *
 * A multilayer perceptron in binary32: fully connected layers of ReLU, tanh,
 * sigmoid or linear units, trained by mini-batch gradient descent with
 * momentum or by Adam, with checkpoints that keep the optimiser's state. It is
 * plain C, so it works from C, from C++ and through FFI; inside it is C++ over
 * the standard library alone. This header is the whole public surface.
 *
 * Typical use:
 *
 *   const int layers[] = {4, 64, 64, 3};
 *   mlp_config config = mlp_default_config();   // ReLU hidden, linear out, Adam
 *   config.layers = layers;
 *   config.layer_count = 4;
 *   config.seed = 42;                            // 0 draws one from the OS
 *   mlp_model* model = NULL;
 *   if (mlp_create(&config, &model) != MLP_OK) return 1;
 *
 *   mlp_forward(model, inputs, samples, outputs); // samples rows of 4 in, of 3 out
 *   // ... the loss's gradient with respect to each output of each sample ...
 *   mlp_backward(model, gradients, samples);      // adds them up
 *   mlp_step(model);                              // one update with their mean
 *
 *   mlp_save(model, "weights.bin");               // and mlp_load() to resume
 *   mlp_destroy(model);
 *
 * Numerics: binary32 throughout, in one fixed order of operations, with no
 * multiply-add contracted into a fused one, so a network of ReLU and linear
 * units gives the same bits from every build on every platform; tanh and
 * sigmoid use the C library's functions, whose last bit may differ between
 * platforms. A nonzero seed always makes the same network.
 *
 * Threading: use a model from one thread at a time; separate models are
 * independent. Paths are UTF-8, on Windows too.
 */

#ifndef MLP_H
#define MLP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

typedef enum mlp_status
{
	MLP_OK = 0,
	MLP_ERR_ARGUMENT = 1, /* a NULL pointer, a count below one, or a value outside its range */
	MLP_ERR_CONFIG = 2,   /* mlp_create: the configuration describes no network mlp can build */
	MLP_ERR_SHAPE = 3,    /* networks of different layers or activations, or a buffer of the wrong size */
	MLP_ERR_STATE = 4,    /* a call out of order: mlp_backward without its forward pass, ... */
	MLP_ERR_NUMERIC = 5,  /* mlp_step: a gradient that is not finite; nothing was updated */
	MLP_ERR_MEMORY = 6,   /* an allocation failed */
	MLP_ERR_IO = 7,       /* a file could not be created, written, replaced or read */
	MLP_ERR_FORMAT = 8,   /* not an mlp checkpoint, another version of one, cut short or corrupted */
	MLP_ERR_ENTROPY = 9,  /* seed 0: the operating system's random source failed */
} mlp_status;

/* A short, static description of `status`, e.g. "shape mismatch". Never NULL. */
const char* mlp_status_string(mlp_status status);

typedef enum mlp_activation
{
	MLP_LINEAR = 0,
	MLP_RELU = 1,
	MLP_TANH = 2,
	MLP_SIGMOID = 3,
} mlp_activation;

typedef enum mlp_optimizer
{
	MLP_SGD = 0,  /* gradient descent with classical momentum */
	MLP_ADAM = 1, /* Adam, with bias correction */
} mlp_optimizer;

typedef struct mlp_config
{
	/* Layer widths, inputs first and outputs last; at least two, each at
	 * least one. Read by mlp_create() alone, so it need not outlive it. */
	const int* layers;
	size_t layer_count;
	mlp_activation hidden_activation; /* every layer between the first and the last */
	mlp_activation output_activation; /* the last layer */
	mlp_optimizer optimizer;
	float learning_rate; /* at least 0 */
	float beta1;         /* Adam: in [0, 1) */
	float beta2;         /* Adam: in [0, 1) */
	float epsilon;       /* Adam: above 0 */
	/* The most the L2 norm of a step's mean gradient, over every parameter,
	 * may be; a larger one is scaled down to it. 0 turns clipping off. */
	float gradient_clip;
	float momentum; /* SGD: in [0, 1) */
	/* Initial weights: uniform He for ReLU layers, uniform Xavier for the
	 * rest, from splitmix64; biases start at 0. 0 asks the operating
	 * system's random source for the seed. */
	uint32_t seed;
} mlp_config;

/* ReLU hidden units, linear outputs and Adam with learning rate 0.001,
 * beta1 0.9, beta2 0.999, epsilon 1e-8, no clipping, momentum 0.9 for SGD,
 * seed 0, and no layers: set layers and layer_count before mlp_create(). */
mlp_config mlp_default_config(void);

typedef struct mlp_model mlp_model;

/* Builds a network. On success *model owns it; release it with
 * mlp_destroy(). On failure *model is left as it was. */
mlp_status mlp_create(const mlp_config* config, mlp_model** model);
void mlp_destroy(mlp_model* model);

/* Widths of the first and last layers, and the number of weights and biases.
 * 0 for a NULL model. */
size_t mlp_input_size(const mlp_model* model);
size_t mlp_output_size(const mlp_model* model);
size_t mlp_parameter_count(const mlp_model* model);

/* Runs `samples` rows of mlp_input_size() inputs, one after the other in
 * memory, and writes as many rows of mlp_output_size() outputs. The model
 * keeps the batch - what each layer computed - for mlp_backward(); any call
 * here, failed or not, forgets the batch kept before. `outputs` may be
 * `inputs`. */
mlp_status mlp_forward(mlp_model* model, const float* inputs, int samples, float* outputs);

/* Takes the loss's gradient with respect to every output of the batch the
 * last mlp_forward() kept - `samples` rows of mlp_output_size() - and adds
 * the gradients of the weights and biases it implies, summed over the
 * samples, to those pending for the next step. Uses the batch up:
 * MLP_ERR_STATE when there is none, or when `samples` is not its size. */
mlp_status mlp_backward(mlp_model* model, const float* output_gradients, int samples);

/* One update with the mean of the pending gradients, over every sample
 * mlp_backward() has taken since the last step: clipped to gradient_clip,
 * then applied by the optimizer. Clears them. Does nothing when none are
 * pending. A mean that is not finite is discarded unapplied, with
 * MLP_ERR_NUMERIC. */
mlp_status mlp_step(mlp_model* model);

/* Copies the weights and biases of `source`, which must have the same layer
 * widths and activations (MLP_ERR_SHAPE otherwise), into `model`. `model`
 * keeps its own learning rate and optimizer state, and forgets its kept batch
 * and pending gradients. */
mlp_status mlp_copy_from(mlp_model* model, const mlp_model* source);

/* The parameters, as `count` (= mlp_parameter_count()) floats: for each
 * layer after the first, its weights by input - every weight from input 0,
 * one per output, then every one from input 1, ... - then its biases.
 * mlp_set_parameters() replaces them, and forgets the kept batch and pending
 * gradients; mlp_gradients() reads the pending gradients' sums, in the same
 * order. */
mlp_status mlp_parameters(const mlp_model* model, float* values, size_t count);
mlp_status mlp_set_parameters(mlp_model* model, const float* values, size_t count);
mlp_status mlp_gradients(const mlp_model* model, float* values, size_t count);

/* The learning rate the next step uses. mlp_set_learning_rate() takes a
 * finite one of at least 0; mlp_scale_learning_rate() multiplies it by a
 * finite factor above 0, and refuses one that would leave it infinite.
 * mlp_learning_rate() answers 0 for a NULL model. */
mlp_status mlp_set_learning_rate(mlp_model* model, float learning_rate);
mlp_status mlp_scale_learning_rate(mlp_model* model, float factor);
float mlp_learning_rate(const mlp_model* model);

/* Writes a checkpoint - layers, activations, optimizer settings, learning
 * rate, weights, biases, optimizer state and step count, with a CRC-32 - to
 * a new file beside `path`, then moves it over `path` in one step, so a
 * reader finds the old checkpoint or the new one, never a part of either.
 * MLP_ERR_STATE while gradients are pending: a checkpoint is taken between
 * steps. */
mlp_status mlp_save(const mlp_model* model, const char* path);

/* Reads a checkpoint mlp_save() wrote; a model loaded from it continues
 * training exactly as the saved one would have. Everything is checked
 * before *model is set, and only then: MLP_ERR_FORMAT for a file that is
 * not a whole, valid checkpoint of this version. */
mlp_status mlp_load(const char* path, mlp_model** model);

#ifdef __cplusplus
}
#endif

#endif
