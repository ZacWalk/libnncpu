// mlp_model.h - the model behind mlp.h's opaque mlp_model, and the numerics and file functions mlp.cpp builds
// the C API from. Internal: nothing outside src/libmlp includes it.

#pragma once

#include "mlp.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

struct mlp_model
{
	std::vector<int> widths; // inputs first
	mlp_activation hidden = MLP_RELU;
	mlp_activation output = MLP_LINEAR;
	mlp_optimizer optimizer = MLP_ADAM;
	float learning_rate = 0;
	float beta1 = 0;
	float beta2 = 0;
	float epsilon = 0;
	float gradient_clip = 0;
	float momentum = 0;

	// Steps taken, and Adam's beta1 and beta2 raised to that power as running products: the bias corrections.
	std::uint64_t steps = 0;
	float beta1_power = 1;
	float beta2_power = 1;

	// Every layer's weights, input by input, then its biases, one layer after another; gradients and the
	// optimizer's state share that layout. first_moment is SGD's velocity or Adam's mean; second_moment is
	// Adam's alone.
	std::vector<float> parameters;
	std::vector<float> gradients;
	std::vector<float> first_moment;
	std::vector<float> second_moment;
	std::size_t pending = 0; // samples the gradients sum, since the last step

	// The batch the last forward pass kept for backward: every layer's outputs, the inputs as layer 0, each
	// layer's rows one after another. kept is 0 when there is none.
	int kept = 0;
	std::vector<float> activations;
	std::vector<float> delta;
	std::vector<float> delta_below;

	std::size_t layer_count() const { return widths.size(); }
	std::size_t inputs() const { return static_cast<std::size_t>(widths.front()); }
	std::size_t outputs() const { return static_cast<std::size_t>(widths.back()); }
	mlp_activation activation(std::size_t layer) const { return layer + 1 == widths.size() ? output : hidden; }
};

namespace mlp_detail
{
	// Total weights and biases for these widths, or 0 when the count overflows.
	std::size_t count_parameters(const std::vector<int>& widths);

	bool valid_activation(mlp_activation activation);
	bool valid_optimizer(mlp_optimizer optimizer);
	// Whether the optimizer settings are in range: the rule mlp_create and mlp_load share.
	bool valid_settings(const mlp_model& model);

	// Sizes the parameter, gradient and optimizer vectors for model.widths and model.optimizer, all zero.
	void allocate(mlp_model& model);
	// Uniform He for ReLU layers and uniform Xavier for the rest, from splitmix64 seeded with `seed`; zero biases.
	void initialise(mlp_model& model, std::uint64_t seed);

	void forward(mlp_model& model, const float* inputs, int samples, float* outputs);
	void backward(mlp_model& model, const float* output_gradients, int samples);
	// False, with the gradients discarded and nothing updated, when their mean is not finite.
	bool step(mlp_model& model);
	void forget_batch(mlp_model& model);

	// The checkpoint, whole, and a model rebuilt from one; false for anything that is not a valid checkpoint.
	std::vector<unsigned char> serialise(const mlp_model& model);
	bool deserialise(const std::vector<unsigned char>& bytes, mlp_model& model);
	// The checkpoint's fixed header and widths, from which the size of the rest follows; 0 when they are invalid.
	std::size_t checkpoint_size(const unsigned char* header, std::size_t available);
	constexpr std::size_t checkpoint_header_bytes = 64;

	// The operating system's: random bytes, and a new file - never an existing one - written and flushed to the
	// disk, then moved over another in one step.
	bool system_random(void* buffer, std::size_t size);
	bool system_write_new(const std::filesystem::path& path, const unsigned char* data, std::size_t size);
	bool system_replace(const std::filesystem::path& from, const std::filesystem::path& to);
}
