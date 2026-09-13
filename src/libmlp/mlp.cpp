// mlp.cpp - the C API: every argument checked, every failure a status, and nothing thrown across it. The arithmetic
// is network.cpp's, the file format checkpoint.cpp's and the operating system's part system.cpp's.

#include "mlp_model.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>

namespace
{
	template <class Body> mlp_status guarded(Body&& body, const mlp_status otherwise) noexcept
	{
		try
		{
			return body();
		}
		catch (const std::bad_alloc&)
		{
			return MLP_ERR_MEMORY;
		}
		catch (const std::length_error&)
		{
			return MLP_ERR_MEMORY;
		}
		catch (...)
		{
			return otherwise;
		}
	}

	// A UTF-8 path as the file system takes it; none for one that is empty or, on Windows, not UTF-8.
	std::optional<std::filesystem::path> utf8_path(const char* text)
	{
		const std::size_t length = std::strlen(text);
		if (length == 0) return std::nullopt;
		try
		{
			std::u8string units(length, u8'\0');
			std::memcpy(units.data(), text, length);
			return std::filesystem::path(units);
		}
		catch (...)
		{
			return std::nullopt;
		}
	}

	// A name for a checkpoint's new file that no other save, in this process or another, picks.
	std::string unique_suffix()
	{
		static std::atomic<std::uint64_t> counter{0};
		std::uint64_t bits = 0;
		if (!mlp_detail::system_random(&bits, sizeof bits))
		{
			bits = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
			       (counter.fetch_add(1) * 0x9e3779b97f4a7c15ull);
		}
		std::string suffix = ".tmp-";
		for (int shift = 60; shift >= 0; shift -= 4) suffix += "0123456789abcdef"[(bits >> shift) & 0xF];
		return suffix;
	}

	void forget_gradients(mlp_model& model)
	{
		std::fill(model.gradients.begin(), model.gradients.end(), 0.0f);
		model.pending = 0;
		mlp_detail::forget_batch(model);
	}
}

extern "C"
{
const char* mlp_status_string(const mlp_status status)
{
	switch (status)
	{
	case MLP_OK: return "ok";
	case MLP_ERR_ARGUMENT: return "invalid argument";
	case MLP_ERR_CONFIG: return "invalid configuration";
	case MLP_ERR_SHAPE: return "shape mismatch";
	case MLP_ERR_STATE: return "call out of order";
	case MLP_ERR_NUMERIC: return "gradient not finite";
	case MLP_ERR_MEMORY: return "out of memory";
	case MLP_ERR_IO: return "file error";
	case MLP_ERR_FORMAT: return "not a valid checkpoint";
	case MLP_ERR_ENTROPY: return "no random seed";
	default: return "unknown status";
	}
}

mlp_config mlp_default_config(void)
{
	mlp_config config{};
	config.layers = nullptr;
	config.layer_count = 0;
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
	return config;
}

mlp_status mlp_create(const mlp_config* config, mlp_model** model)
{
	if (config == nullptr || model == nullptr) return MLP_ERR_ARGUMENT;
	if (config->layers == nullptr || config->layer_count < 2 ||
	    config->layer_count > std::numeric_limits<std::uint32_t>::max())
		return MLP_ERR_CONFIG;
	return guarded([&]
	{
		auto built = std::make_unique<mlp_model>();
		built->widths.assign(config->layers, config->layers + config->layer_count);
		built->hidden = config->hidden_activation;
		built->output = config->output_activation;
		built->optimizer = config->optimizer;
		built->learning_rate = config->learning_rate;
		built->beta1 = config->beta1;
		built->beta2 = config->beta2;
		built->epsilon = config->epsilon;
		built->gradient_clip = config->gradient_clip;
		built->momentum = config->momentum;
		if (mlp_detail::count_parameters(built->widths) == 0 || !mlp_detail::valid_activation(built->hidden) ||
		    !mlp_detail::valid_activation(built->output) || !mlp_detail::valid_optimizer(built->optimizer) ||
		    !mlp_detail::valid_settings(*built))
			return MLP_ERR_CONFIG;
		std::uint64_t seed = config->seed;
		if (seed == 0 && !mlp_detail::system_random(&seed, sizeof seed)) return MLP_ERR_ENTROPY;
		mlp_detail::allocate(*built);
		mlp_detail::initialise(*built, seed);
		*model = built.release();
		return MLP_OK;
	}, MLP_ERR_MEMORY);
}

void mlp_destroy(mlp_model* model)
{
	delete model;
}

size_t mlp_input_size(const mlp_model* model)
{
	return model != nullptr ? model->inputs() : 0;
}

size_t mlp_output_size(const mlp_model* model)
{
	return model != nullptr ? model->outputs() : 0;
}

size_t mlp_parameter_count(const mlp_model* model)
{
	return model != nullptr ? model->parameters.size() : 0;
}

mlp_status mlp_forward(mlp_model* model, const float* inputs, const int samples, float* outputs)
{
	if (model == nullptr) return MLP_ERR_ARGUMENT;
	mlp_detail::forget_batch(*model);
	if (inputs == nullptr || outputs == nullptr || samples <= 0) return MLP_ERR_ARGUMENT;
	return guarded([&]
	{
		mlp_detail::forward(*model, inputs, samples, outputs);
		return MLP_OK;
	}, MLP_ERR_MEMORY);
}

mlp_status mlp_backward(mlp_model* model, const float* output_gradients, const int samples)
{
	if (model == nullptr || output_gradients == nullptr || samples <= 0) return MLP_ERR_ARGUMENT;
	if (model->kept == 0 || samples != model->kept) return MLP_ERR_STATE;
	return guarded([&]
	{
		mlp_detail::backward(*model, output_gradients, samples);
		return MLP_OK;
	}, MLP_ERR_MEMORY);
}

mlp_status mlp_step(mlp_model* model)
{
	if (model == nullptr) return MLP_ERR_ARGUMENT;
	return mlp_detail::step(*model) ? MLP_OK : MLP_ERR_NUMERIC;
}

mlp_status mlp_copy_from(mlp_model* model, const mlp_model* source)
{
	if (model == nullptr || source == nullptr) return MLP_ERR_ARGUMENT;
	if (model == source) return MLP_OK;
	// The hidden activation describes nothing in a network without hidden layers.
	if (model->widths != source->widths || model->output != source->output ||
	    (model->layer_count() > 2 && model->hidden != source->hidden))
		return MLP_ERR_SHAPE;
	std::copy(source->parameters.begin(), source->parameters.end(), model->parameters.begin());
	forget_gradients(*model);
	return MLP_OK;
}

mlp_status mlp_parameters(const mlp_model* model, float* values, const size_t count)
{
	if (model == nullptr || values == nullptr) return MLP_ERR_ARGUMENT;
	if (count != model->parameters.size()) return MLP_ERR_SHAPE;
	std::copy(model->parameters.begin(), model->parameters.end(), values);
	return MLP_OK;
}

mlp_status mlp_set_parameters(mlp_model* model, const float* values, const size_t count)
{
	if (model == nullptr || values == nullptr) return MLP_ERR_ARGUMENT;
	if (count != model->parameters.size()) return MLP_ERR_SHAPE;
	std::copy(values, values + count, model->parameters.begin());
	forget_gradients(*model);
	return MLP_OK;
}

mlp_status mlp_gradients(const mlp_model* model, float* values, const size_t count)
{
	if (model == nullptr || values == nullptr) return MLP_ERR_ARGUMENT;
	if (count != model->gradients.size()) return MLP_ERR_SHAPE;
	std::copy(model->gradients.begin(), model->gradients.end(), values);
	return MLP_OK;
}

mlp_status mlp_set_learning_rate(mlp_model* model, const float learning_rate)
{
	if (model == nullptr || !std::isfinite(learning_rate) || learning_rate < 0.0f) return MLP_ERR_ARGUMENT;
	model->learning_rate = learning_rate;
	return MLP_OK;
}

mlp_status mlp_scale_learning_rate(mlp_model* model, const float factor)
{
	if (model == nullptr || !std::isfinite(factor) || factor <= 0.0f) return MLP_ERR_ARGUMENT;
	const float scaled = model->learning_rate * factor;
	if (!std::isfinite(scaled)) return MLP_ERR_ARGUMENT;
	model->learning_rate = scaled;
	return MLP_OK;
}

float mlp_learning_rate(const mlp_model* model)
{
	return model != nullptr ? model->learning_rate : 0.0f;
}

mlp_status mlp_save(const mlp_model* model, const char* path)
{
	if (model == nullptr || path == nullptr) return MLP_ERR_ARGUMENT;
	if (model->pending != 0) return MLP_ERR_STATE;
	const std::optional<std::filesystem::path> target = utf8_path(path);
	if (!target) return MLP_ERR_ARGUMENT;
	return guarded([&]
	{
		const std::vector<unsigned char> bytes = mlp_detail::serialise(*model);
		// Beside the checkpoint, so the move that replaces it stays on one volume and cannot be a copy.
		std::filesystem::path temporary = *target;
		temporary += unique_suffix();
		if (!mlp_detail::system_write_new(temporary, bytes.data(), bytes.size())) return MLP_ERR_IO;
		if (!mlp_detail::system_replace(temporary, *target))
		{
			std::error_code ignored;
			std::filesystem::remove(temporary, ignored);
			return MLP_ERR_IO;
		}
		return MLP_OK;
	}, MLP_ERR_IO);
}

mlp_status mlp_load(const char* path, mlp_model** model)
{
	if (path == nullptr || model == nullptr) return MLP_ERR_ARGUMENT;
	const std::optional<std::filesystem::path> source = utf8_path(path);
	if (!source) return MLP_ERR_ARGUMENT;
	return guarded([&]
	{
		std::ifstream file(*source, std::ios::binary);
		if (!file) return MLP_ERR_IO;
		file.seekg(0, std::ios::end);
		const std::streamoff end = file.tellg();
		file.seekg(0, std::ios::beg);
		if (!file || end < 0) return MLP_ERR_IO;
		const auto size = static_cast<std::uintmax_t>(end);

		// The header and widths say how long the whole file must be; anything else is not a checkpoint,
		// and is refused before the rest is read.
		const auto read = [&file](std::vector<unsigned char>& bytes, const std::size_t from)
		{
			file.read(reinterpret_cast<char*>(bytes.data() + from), static_cast<std::streamsize>(bytes.size() - from));
			return static_cast<std::size_t>(file.gcount()) == bytes.size() - from;
		};
		if (size < mlp_detail::checkpoint_header_bytes) return MLP_ERR_FORMAT;
		std::vector<unsigned char> bytes(mlp_detail::checkpoint_header_bytes);
		if (!read(bytes, 0)) return MLP_ERR_FORMAT;
		const std::uint32_t layers = static_cast<std::uint32_t>(bytes[8]) | static_cast<std::uint32_t>(bytes[9]) << 8 |
		                             static_cast<std::uint32_t>(bytes[10]) << 16 |
		                             static_cast<std::uint32_t>(bytes[11]) << 24;
		if (layers < 2 || layers > (size - mlp_detail::checkpoint_header_bytes) / 4) return MLP_ERR_FORMAT;
		bytes.resize(mlp_detail::checkpoint_header_bytes + std::size_t{layers} * 4);
		if (!read(bytes, mlp_detail::checkpoint_header_bytes)) return MLP_ERR_FORMAT;
		const std::size_t expected = mlp_detail::checkpoint_size(bytes.data(), bytes.size());
		if (expected == 0 || expected != size) return MLP_ERR_FORMAT;
		const std::size_t prefix = bytes.size();
		bytes.resize(expected);
		if (!read(bytes, prefix)) return MLP_ERR_FORMAT;

		auto loaded = std::make_unique<mlp_model>();
		if (!mlp_detail::deserialise(bytes, *loaded)) return MLP_ERR_FORMAT;
		*model = loaded.release();
		return MLP_OK;
	}, MLP_ERR_IO);
}
}
