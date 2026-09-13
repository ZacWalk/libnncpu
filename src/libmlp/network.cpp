// network.cpp - the network's arithmetic: the initial weights, the forward pass, back-propagation and the two
// optimizers. Scalar binary32, in one fixed order of operations; the build forbids contracting a multiply and an add
// into a fused one (CMakeLists.txt), so a network of ReLU and linear units gives the same bits everywhere. Loops that
// only add along a row are written so a compiler can vectorise them without changing a single rounding.

#include "mlp_model.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <utility>

namespace
{
	// Vigna's splitmix64: a 64-bit state stepped by the golden ratio and mixed.
	struct splitmix64
	{
		std::uint64_t state;

		std::uint64_t next()
		{
			std::uint64_t z = (state += 0x9e3779b97f4a7c15ull);
			z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
			z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
			return z ^ (z >> 31);
		}

		// Uniform on [-1, 1), on a grid of 2^-23 that binary32 holds exactly, so only the scaling that follows
		// rounds.
		float symmetric()
		{
			const float unit = static_cast<float>(next() >> 40) * 0x1.0p-24f;
			return unit * 2.0f - 1.0f;
		}
	};

	std::size_t width(const mlp_model& model, const std::size_t layer)
	{
		return static_cast<std::size_t>(model.widths[layer]);
	}

	void activate(const mlp_activation kind, float* values, const std::size_t count)
	{
		switch (kind)
		{
		case MLP_RELU:
			for (std::size_t i = 0; i < count; ++i) values[i] = values[i] > 0.0f ? values[i] : 0.0f;
			break;
		case MLP_TANH:
			for (std::size_t i = 0; i < count; ++i) values[i] = std::tanh(values[i]);
			break;
		case MLP_SIGMOID:
			for (std::size_t i = 0; i < count; ++i)
			{
				// Whichever form keeps exp's argument at or below 0, so neither overflows.
				const float x = values[i];
				if (x >= 0.0f)
				{
					values[i] = 1.0f / (1.0f + std::exp(-x));
				}
				else
				{
					const float e = std::exp(x);
					values[i] = e / (1.0f + e);
				}
			}
			break;
		case MLP_LINEAR:
		default: break;
		}
	}

	// The activation's derivative, from its output alone.
	float slope(const mlp_activation kind, const float output)
	{
		switch (kind)
		{
		case MLP_RELU: return output > 0.0f ? 1.0f : 0.0f;
		case MLP_TANH: return 1.0f - output * output;
		case MLP_SIGMOID: return output * (1.0f - output);
		case MLP_LINEAR:
		default: return 1.0f;
		}
	}

	// Where each layer's rows start in model.activations for a batch of `samples`, and where each layer's weights
	// start in model.parameters. Answers the floats the batch's rows take, all layers together.
	std::size_t offsets(const mlp_model& model, const std::size_t samples, std::vector<std::size_t>& rows,
	                    std::vector<std::size_t>& weights)
	{
		constexpr std::size_t most = std::numeric_limits<std::size_t>::max() / sizeof(float);
		const std::size_t layers = model.layer_count();
		rows.resize(layers);
		weights.resize(layers);
		std::size_t row = 0;
		std::size_t weight = 0;
		for (std::size_t l = 0; l < layers; ++l)
		{
			rows[l] = row;
			weights[l] = weight;
			if (width(model, l) > (most - row) / samples) throw std::bad_alloc();
			row += width(model, l) * samples;
			if (l + 1 < layers) weight += (width(model, l) + 1) * width(model, l + 1);
		}
		return row;
	}
}

namespace mlp_detail
{
	std::size_t count_parameters(const std::vector<int>& widths)
	{
		constexpr std::size_t most = std::numeric_limits<std::size_t>::max() / (4 * sizeof(float));
		std::size_t total = 0;
		for (std::size_t l = 0; l + 1 < widths.size(); ++l)
		{
			if (widths[l] <= 0 || widths[l + 1] <= 0) return 0;
			const std::size_t in = static_cast<std::size_t>(widths[l]) + 1; // the bias is one more input
			const std::size_t out = static_cast<std::size_t>(widths[l + 1]);
			if (in > most / out) return 0;
			if (total > most - in * out) return 0;
			total += in * out;
		}
		return total;
	}

	bool valid_activation(const mlp_activation activation)
	{
		const auto value = static_cast<int>(activation);
		return value >= MLP_LINEAR && value <= MLP_SIGMOID;
	}

	bool valid_optimizer(const mlp_optimizer optimizer)
	{
		const auto value = static_cast<int>(optimizer);
		return value == MLP_SGD || value == MLP_ADAM;
	}

	bool valid_settings(const mlp_model& model)
	{
		const auto fraction = [](const float value)
		{
			return value >= 0.0f && value < 1.0f;
		};
		return std::isfinite(model.learning_rate) && model.learning_rate >= 0.0f && fraction(model.beta1) &&
		       fraction(model.beta2) && std::isfinite(model.epsilon) && model.epsilon > 0.0f &&
		       std::isfinite(model.gradient_clip) && model.gradient_clip >= 0.0f && fraction(model.momentum);
	}

	void allocate(mlp_model& model)
	{
		const std::size_t count = count_parameters(model.widths);
		model.parameters.assign(count, 0.0f);
		model.gradients.assign(count, 0.0f);
		model.first_moment.assign(count, 0.0f);
		model.second_moment.assign(model.optimizer == MLP_ADAM ? count : 0, 0.0f);
		model.pending = 0;
		model.kept = 0;
	}

	void initialise(mlp_model& model, const std::uint64_t seed)
	{
		splitmix64 random{seed};
		float* parameters = model.parameters.data();
		for (std::size_t l = 0; l + 1 < model.layer_count(); ++l)
		{
			const std::size_t in = width(model, l);
			const std::size_t out = width(model, l + 1);
			// He for ReLU, whose variance 2 / in keeps a layer's output as large as its input; Xavier, 2 / (in +
			// out), for the units whose slope at 0 is about 1.
			const float fan = model.activation(l + 1) == MLP_RELU ? static_cast<float>(in)
			                                                      : static_cast<float>(in + out);
			const float limit = std::sqrt(6.0f / fan);
			for (std::size_t k = 0; k < in * out; ++k) parameters[k] = random.symmetric() * limit;
			std::fill_n(parameters + in * out, out, 0.0f);
			parameters += (in + 1) * out;
		}
	}

	void forget_batch(mlp_model& model)
	{
		model.kept = 0;
	}

	void forward(mlp_model& model, const float* inputs, const int samples, float* outputs)
	{
		const auto batch = static_cast<std::size_t>(samples);
		std::vector<std::size_t> rows;
		std::vector<std::size_t> weights;
		model.activations.resize(offsets(model, batch, rows, weights));
		const std::size_t layers = model.layer_count();

		// The inputs are copied before any output is written, so outputs may be inputs.
		std::copy_n(inputs, batch * model.inputs(), model.activations.data());
		for (std::size_t l = 0; l + 1 < layers; ++l)
		{
			const std::size_t in = width(model, l);
			const std::size_t out = width(model, l + 1);
			const float* w = model.parameters.data() + weights[l];
			const float* b = w + in * out;
			const mlp_activation kind = model.activation(l + 1);
			for (std::size_t s = 0; s < batch; ++s)
			{
				const float* x = model.activations.data() + rows[l] + s * in;
				float* z = model.activations.data() + rows[l + 1] + s * out;
				// Each output is its bias plus every input's contribution in input order. A zero input adds
				// nothing, so it is skipped - common after a ReLU, and in a picture's blank margins.
				std::copy_n(b, out, z);
				for (std::size_t i = 0; i < in; ++i)
				{
					const float xi = x[i];
					if (xi == 0.0f) continue;
					const float* row = w + i * out;
					for (std::size_t o = 0; o < out; ++o) z[o] += xi * row[o];
				}
				activate(kind, z, out);
			}
		}
		std::copy_n(model.activations.data() + rows[layers - 1], batch * model.outputs(), outputs);
		model.kept = samples;
	}

	void backward(mlp_model& model, const float* output_gradients, const int samples)
	{
		const auto batch = static_cast<std::size_t>(samples);
		std::vector<std::size_t> rows;
		std::vector<std::size_t> weights;
		offsets(model, batch, rows, weights);
		const std::size_t layers = model.layer_count();
		const auto widest = static_cast<std::size_t>(*std::max_element(model.widths.begin(), model.widths.end()));
		model.delta.resize(widest);
		model.delta_below.resize(widest);

		// Sample by sample, so every gradient sums its samples in batch order.
		for (std::size_t s = 0; s < batch; ++s)
		{
			const std::size_t top = layers - 1;
			const std::size_t outputs = width(model, top);
			const float* a = model.activations.data() + rows[top] + s * outputs;
			const float* g = output_gradients + s * outputs;
			const mlp_activation output_kind = model.activation(top);
			for (std::size_t o = 0; o < outputs; ++o)
				model.delta[o] = output_kind == MLP_LINEAR ? g[o] : g[o] * slope(output_kind, a[o]);

			for (std::size_t l = top; l-- > 0;)
			{
				const std::size_t in = width(model, l);
				const std::size_t out = width(model, l + 1);
				const float* x = model.activations.data() + rows[l] + s * in;
				const float* d = model.delta.data();
				float* gw = model.gradients.data() + weights[l];
				float* gb = gw + in * out;
				for (std::size_t i = 0; i < in; ++i)
				{
					const float xi = x[i];
					if (xi == 0.0f) continue;
					float* row = gw + i * out;
					for (std::size_t o = 0; o < out; ++o) row[o] += xi * d[o];
				}
				for (std::size_t o = 0; o < out; ++o) gb[o] += d[o];

				if (l == 0) break;
				// The layer below's error: each of its units' weights to this layer, against this layer's error,
				// in output order, times the unit's slope.
				const float* w = model.parameters.data() + weights[l];
				const mlp_activation kind = model.activation(l);
				for (std::size_t i = 0; i < in; ++i)
				{
					const float unit_slope = slope(kind, x[i]);
					if (unit_slope == 0.0f)
					{
						model.delta_below[i] = 0.0f;
						continue;
					}
					const float* row = w + i * out;
					float sum = 0.0f;
					for (std::size_t o = 0; o < out; ++o) sum += row[o] * d[o];
					model.delta_below[i] = sum * unit_slope;
				}
				std::swap(model.delta, model.delta_below);
			}
		}
		model.pending += batch;
		model.kept = 0;
	}

	bool step(mlp_model& model)
	{
		if (model.pending == 0) return true;

		// The mean over every sample since the last step, and its L2 norm, summed in binary64 so that no finite
		// gradient overflows it.
		const float inverse = 1.0f / static_cast<float>(model.pending);
		double squares = 0.0;
		for (float& g : model.gradients)
		{
			g *= inverse;
			squares += static_cast<double>(g) * static_cast<double>(g);
		}
		model.pending = 0;
		if (!std::isfinite(squares))
		{
			std::fill(model.gradients.begin(), model.gradients.end(), 0.0f);
			return false;
		}
		float scale = 1.0f;
		if (model.gradient_clip > 0.0f)
		{
			const double norm = std::sqrt(squares);
			if (norm > model.gradient_clip) scale = static_cast<float>(model.gradient_clip / norm);
		}

		++model.steps;
		const std::size_t count = model.parameters.size();
		float* p = model.parameters.data();
		float* g = model.gradients.data();
		float* m = model.first_moment.data();
		const float rate = model.learning_rate;
		if (model.optimizer == MLP_ADAM)
		{
			model.beta1_power *= model.beta1;
			model.beta2_power *= model.beta2;
			const float beta1 = model.beta1;
			const float beta2 = model.beta2;
			const float rest1 = 1.0f - beta1;
			const float rest2 = 1.0f - beta2;
			const float correction1 = 1.0f - model.beta1_power;
			const float correction2 = 1.0f - model.beta2_power;
			const float epsilon = model.epsilon;
			float* v = model.second_moment.data();
			for (std::size_t k = 0; k < count; ++k)
			{
				const float gk = g[k] * scale;
				m[k] = beta1 * m[k] + rest1 * gk;
				v[k] = beta2 * v[k] + rest2 * gk * gk;
				p[k] -= rate * (m[k] / correction1) / (std::sqrt(v[k] / correction2) + epsilon);
				g[k] = 0.0f;
			}
		}
		else
		{
			const float momentum = model.momentum;
			for (std::size_t k = 0; k < count; ++k)
			{
				m[k] = momentum * m[k] - rate * (g[k] * scale);
				p[k] += m[k];
				g[k] = 0.0f;
			}
		}
		return true;
	}
}
