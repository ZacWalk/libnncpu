/* network.c - the network's arithmetic: the initial weights, the forward pass, back-propagation and the two optimizers.
 * Binary32 in one fixed order of operations. The build forbids contracting a multiply and an add into a fused one, so a
 * network of ReLU and linear units gives the same bits across supported builds. Loops that only add along a row are
 * written so a compiler can vectorise them without changing a rounding. */

#include "mlp_model.h"

#include <math.h>
#include <string.h>

typedef struct mlp_splitmix64
{
	uint64_t state;
} mlp_splitmix64;

/* Vigna's splitmix64: a 64-bit state stepped by the golden ratio and mixed. */
static uint64_t mlp_splitmix64_next(mlp_splitmix64* random)
{
	uint64_t z = (random->state += UINT64_C(0x9e3779b97f4a7c15));
	z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
	z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
	return z ^ (z >> 31);
}

/* Uniform on [-1, 1), on a grid of 2^-23 that binary32 holds exactly, so only the scaling that follows rounds. */
static float mlp_splitmix64_symmetric(mlp_splitmix64* random)
{
	const float unit = (float)(mlp_splitmix64_next(random) >> 40) * (1.0f / 16777216.0f);
	return unit * 2.0f - 1.0f;
}

static size_t mlp_width(const mlp_model* model, size_t layer)
{
	return (size_t)mlp_model_widths(model).p[layer];
}

static mlp_activation mlp_layer_activation(const mlp_model* model, size_t layer)
{
	return layer + 1 == model->layer_count ? model->output : model->hidden;
}

static void mlp_activate(mlp_activation kind, dd_slice_f32 values)
{
	switch (kind)
	{
	case MLP_RELU:
		for (size_t i = 0; i < values.len; ++i)
		{
			values.p[i] = values.p[i] > 0.0f ? values.p[i] : 0.0f;
		}
		break;
	case MLP_TANH:
		for (size_t i = 0; i < values.len; ++i)
		{
			values.p[i] = tanhf(values.p[i]);
		}
		break;
	case MLP_SIGMOID:
		for (size_t i = 0; i < values.len; ++i)
		{
			/* Whichever form keeps exp's argument at or below 0, so neither overflows. */
			const float x = values.p[i];
			if (x >= 0.0f)
			{
				values.p[i] = 1.0f / (1.0f + expf(-x));
			}
			else
			{
				const float e = expf(x);
				values.p[i] = e / (1.0f + e);
			}
		}
		break;
	case MLP_LINEAR: break;
	}
}

/* The activation's derivative, from its output alone. */
static float mlp_slope(mlp_activation kind, float output)
{
	switch (kind)
	{
	case MLP_RELU: return output > 0.0f ? 1.0f : 0.0f;
	case MLP_TANH: return 1.0f - output * output;
	case MLP_SIGMOID: return output * (1.0f - output);
	case MLP_LINEAR: return 1.0f;
	}
	return 1.0f;
}

void mlp_network_initialise(mlp_model* model, uint64_t seed)
{
	mlp_splitmix64 random = {seed};
	dd_slice_f32 parameters = mlp_model_floats(model, model->parameters);
	size_t at = 0;
	for (size_t l = 0; l + 1 < model->layer_count; ++l)
	{
		const size_t in = mlp_width(model, l);
		const size_t out = mlp_width(model, l + 1);
		/* He for ReLU, whose variance 2 / in keeps a layer's output as large as its input; Xavier, 2 / (in + out), for
		 * the units whose slope at 0 is about 1. */
		const float fan = mlp_layer_activation(model, l + 1) == MLP_RELU ? (float)in : (float)(in + out);
		const float limit = sqrtf(6.0f / fan);
		for (size_t k = 0; k < in * out; ++k)
		{
			parameters.p[at + k] = mlp_splitmix64_symmetric(&random) * limit;
		}
		for (size_t o = 0; o < out; ++o)
		{
			parameters.p[at + in * out + o] = 0.0f;
		}
		at += (in + 1) * out;
	}
	MLP_CHECK(at == parameters.len);
}

void mlp_network_forget(mlp_model* model)
{
	model->kept = 0;
}

void mlp_network_forget_gradients(mlp_model* model)
{
	dd_slice_f32 gradients = mlp_model_floats(model, model->gradients);
	if (gradients.len != 0)
	{
		memset(gradients.p, 0, gradients.len * sizeof(float));
	}
	model->pending = 0;
	model->kept = 0;
}

void mlp_network_forward(mlp_model* model, dd_view_f32 inputs, dd_slice_f32 outputs)
{
	const size_t layers = model->layer_count;
	const size_t batch = inputs.len / mlp_width(model, 0);
	const size_t out_last = mlp_width(model, layers - 1);
	const dd_slice_f32 activations = mlp_model_floats(model, model->activations);
	const dd_view_f32 parameters = mlp_model_cfloats(model, model->parameters);
	const dd_view_u32 offsets = mlp_model_offsets(model);

	/* The inputs are copied before any output is written, so outputs may be the inputs. */
	memmove(activations.p, inputs.p, inputs.len * sizeof(float));
	for (size_t l = 0; l + 1 < layers; ++l)
	{
		const size_t in = mlp_width(model, l);
		const size_t out = mlp_width(model, l + 1);
		const size_t rows_in = (size_t)offsets.p[2 * l] * batch;
		const size_t rows_out = (size_t)offsets.p[2 * (l + 1)] * batch;
		const float* w = parameters.p + offsets.p[2 * l + 1];
		const float* b = w + in * out;
		const mlp_activation kind = mlp_layer_activation(model, l + 1);
		for (size_t s = 0; s < batch; ++s)
		{
			const float* x = activations.p + rows_in + s * in;
			float* z = activations.p + rows_out + s * out;
			memcpy(z, b, out * sizeof(float));
			/* Each output is its bias plus every input's contribution in input order. A zero input adds nothing, so it
			 * is skipped - common after a ReLU, and in a picture's blank margins. */
			for (size_t i = 0; i < in; ++i)
			{
				const float xi = x[i];
				if (xi == 0.0f)
				{
					continue;
				}
				const float* row = w + i * out;
				for (size_t o = 0; o < out; ++o)
				{
					z[o] += xi * row[o];
				}
			}
			const dd_slice_f32 zs = {z, out};
			mlp_activate(kind, zs);
		}
	}
	memcpy(outputs.p, activations.p + (size_t)offsets.p[2 * (layers - 1)] * batch, batch * out_last * sizeof(float));
	model->kept = batch;
}

void mlp_network_backward(mlp_model* model, dd_view_f32 output_gradients)
{
	const size_t layers = model->layer_count;
	const size_t top = layers - 1;
	const size_t outputs = mlp_width(model, top);
	const size_t batch = output_gradients.len / outputs;
	const dd_view_f32 activations = mlp_model_cfloats(model, model->activations);
	const dd_view_f32 parameters = mlp_model_cfloats(model, model->parameters);
	const dd_slice_f32 gradients = mlp_model_floats(model, model->gradients);
	const dd_slice_f32 delta = mlp_model_floats(model, model->delta);
	const dd_slice_f32 delta_below = mlp_model_floats(model, model->delta_below);
	const dd_view_u32 offsets = mlp_model_offsets(model);

	/* Sample by sample, so every gradient sums its samples in batch order. */
	for (size_t s = 0; s < batch; ++s)
	{
		float* d = delta.p;
		float* below = delta_below.p;
		const float* a = activations.p + (size_t)offsets.p[2 * top] * batch + s * outputs;
		const float* g = output_gradients.p + s * outputs;
		const mlp_activation output_kind = mlp_layer_activation(model, top);
		for (size_t o = 0; o < outputs; ++o)
		{
			d[o] = output_kind == MLP_LINEAR ? g[o] : g[o] * mlp_slope(output_kind, a[o]);
		}

		for (size_t l = top; l-- > 0;)
		{
			const size_t in = mlp_width(model, l);
			const size_t out = mlp_width(model, l + 1);
			const float* x = activations.p + (size_t)offsets.p[2 * l] * batch + s * in;
			float* gw = gradients.p + offsets.p[2 * l + 1];
			float* gb = gw + in * out;
			for (size_t i = 0; i < in; ++i)
			{
				const float xi = x[i];
				if (xi == 0.0f)
				{
					continue;
				}
				float* row = gw + i * out;
				for (size_t o = 0; o < out; ++o)
				{
					row[o] += xi * d[o];
				}
			}
			for (size_t o = 0; o < out; ++o)
			{
				gb[o] += d[o];
			}

			if (l == 0)
			{
				break;
			}
			/* The layer below's error: each of its units' weights to this layer, against this layer's error, in output
			 * order, times the unit's slope. */
			const float* w = parameters.p + offsets.p[2 * l + 1];
			const mlp_activation kind = mlp_layer_activation(model, l);
			for (size_t i = 0; i < in; ++i)
			{
				const float unit_slope = mlp_slope(kind, x[i]);
				if (unit_slope == 0.0f)
				{
					below[i] = 0.0f;
					continue;
				}
				const float* row = w + i * out;
				float sum = 0.0f;
				for (size_t o = 0; o < out; ++o)
				{
					sum += row[o] * d[o];
				}
				below[i] = sum * unit_slope;
			}
			float* swap = d;
			d = below;
			below = swap;
		}
	}
	model->pending += batch;
	model->kept = 0;
}

bool mlp_network_step(mlp_model* model)
{
	if (model->pending == 0)
	{
		return true;
	}

	/* The mean over every sample since the last step, and its L2 norm, summed in binary64 so that no finite gradient
	 * overflows it. */
	const dd_slice_f32 gradients = mlp_model_floats(model, model->gradients);
	const float inverse = 1.0f / (float)model->pending;
	double squares = 0.0;
	for (size_t k = 0; k < gradients.len; ++k)
	{
		gradients.p[k] *= inverse;
		squares += (double)gradients.p[k] * (double)gradients.p[k];
	}
	model->pending = 0;
	if (!isfinite(squares))
	{
		memset(gradients.p, 0, gradients.len * sizeof(float));
		return false;
	}
	float scale = 1.0f;
	if (model->gradient_clip > 0.0f)
	{
		const double norm = sqrt(squares);
		if (norm > (double)model->gradient_clip)
		{
			scale = (float)((double)model->gradient_clip / norm);
		}
	}

	model->kept = 0;
	++model->steps;
	const dd_slice_f32 parameters = mlp_model_floats(model, model->parameters);
	const dd_slice_f32 first = mlp_model_floats(model, model->first_moment);
	const float rate = model->learning_rate;
	if (model->optimizer == MLP_ADAM)
	{
		const dd_slice_f32 second = mlp_model_floats(model, model->second_moment);
		model->beta1_power *= model->beta1;
		model->beta2_power *= model->beta2;
		const float beta1 = model->beta1;
		const float beta2 = model->beta2;
		const float rest1 = 1.0f - beta1;
		const float rest2 = 1.0f - beta2;
		const float correction1 = 1.0f - model->beta1_power;
		const float correction2 = 1.0f - model->beta2_power;
		const float epsilon = model->epsilon;
		for (size_t k = 0; k < parameters.len; ++k)
		{
			const float gk = gradients.p[k] * scale;
			first.p[k] = beta1 * first.p[k] + rest1 * gk;
			second.p[k] = beta2 * second.p[k] + rest2 * gk * gk;
			parameters.p[k] -= rate * (first.p[k] / correction1) / (sqrtf(second.p[k] / correction2) + epsilon);
			gradients.p[k] = 0.0f;
		}
	}
	else
	{
		const float momentum = model->momentum;
		for (size_t k = 0; k < parameters.len; ++k)
		{
			first.p[k] = momentum * first.p[k] - rate * (gradients.p[k] * scale);
			parameters.p[k] += first.p[k];
			gradients.p[k] = 0.0f;
		}
	}
	return true;
}
