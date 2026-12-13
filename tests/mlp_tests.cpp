// mlp_tests.cpp - mlp's tests, through its C API alone, on synthetic networks and data. Run by CTest as
// `mlp_tests <scratch folder>`: checkpoints are written there, and the folder is removed at the end. Prints [PASS] or
// [FAIL] for each test, then "mlp: N passed, M failed"; the exit code is the number of failures.

#include "mlp.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

namespace
{
	int g_pass = 0;
	int g_fail = 0;
	std::string g_failure; // the running test's first failed check
	std::filesystem::path g_folder;

	bool check(const bool ok, const char* what, const int line)
	{
		if (!ok && g_failure.empty()) g_failure = std::string(what) + " (line " + std::to_string(line) + ")";
		return ok;
	}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)

	void run(const char* name, void (*test)())
	{
		g_failure.clear();
		test();
		if (g_failure.empty())
		{
			++g_pass;
			std::printf("[PASS] %s\n", name);
		}
		else
		{
			++g_fail;
			std::printf("[FAIL] %s : %s\n", name, g_failure.c_str());
		}
	}

	using model_ptr = std::unique_ptr<mlp_model, void (*)(mlp_model*)>;

	model_ptr adopt(mlp_model* raw)
	{
		return {raw, mlp_destroy};
	}

	mlp_config config_for(const std::vector<int>& layers, const mlp_activation hidden, const mlp_activation output,
	                      const mlp_optimizer optimizer, const std::uint32_t seed)
	{
		mlp_config config = mlp_default_config();
		config.layers = layers.data();
		config.layer_count = layers.size();
		config.hidden_activation = hidden;
		config.output_activation = output;
		config.optimizer = optimizer;
		config.seed = seed;
		return config;
	}

	model_ptr create(const mlp_config& config)
	{
		mlp_model* raw = nullptr;
		if (mlp_create(&config, &raw) != MLP_OK) return adopt(nullptr);
		return adopt(raw);
	}

	model_ptr create(const std::vector<int>& layers, const mlp_activation hidden = MLP_RELU,
	                 const mlp_activation output = MLP_LINEAR, const mlp_optimizer optimizer = MLP_ADAM,
	                 const std::uint32_t seed = 7)
	{
		return create(config_for(layers, hidden, output, optimizer, seed));
	}

	std::vector<float> parameters(const mlp_model* m)
	{
		std::vector<float> values(mlp_parameter_count(m));
		mlp_parameters(m, values.data(), values.size());
		return values;
	}

	std::vector<float> gradients(const mlp_model* m)
	{
		std::vector<float> values(mlp_parameter_count(m));
		mlp_gradients(m, values.data(), values.size());
		return values;
	}

	bool same_bits(const std::vector<float>& a, const std::vector<float>& b)
	{
		return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
	}

	std::vector<float> forward(mlp_model* m, const std::vector<float>& inputs)
	{
		const int samples = static_cast<int>(inputs.size() / mlp_input_size(m));
		std::vector<float> outputs(static_cast<std::size_t>(samples) * mlp_output_size(m));
		if (mlp_forward(m, inputs.data(), samples, outputs.data()) != MLP_OK) outputs.clear();
		return outputs;
	}

	// One forward pass, backward with the given output gradients, and a step.
	bool train(mlp_model* m, const std::vector<float>& inputs, const std::vector<float>& output_gradients)
	{
		const int samples = static_cast<int>(inputs.size() / mlp_input_size(m));
		std::vector<float> outputs(output_gradients.size());
		return mlp_forward(m, inputs.data(), samples, outputs.data()) == MLP_OK &&
		       mlp_backward(m, output_gradients.data(), samples) == MLP_OK && mlp_step(m) == MLP_OK;
	}

	// A deterministic batch: values on a grid of 1/8 in [-1, 1), exact in binary32.
	std::vector<float> grid(const std::size_t count, const unsigned salt)
	{
		std::vector<float> values(count);
		for (std::size_t k = 0; k < count; ++k)
			values[k] = static_cast<float>(static_cast<int>((k * 37 + salt * 11) % 17) - 8) / 8.0f;
		return values;
	}

	// FNV-1a over the parameters' bits, little-endian, so the value is the same on every platform.
	std::uint64_t fingerprint(const std::vector<float>& values)
	{
		std::uint64_t hash = 0xcbf29ce484222325ull;
		for (const float value : values)
		{
			const auto bits = std::bit_cast<std::uint32_t>(value);
			for (int shift = 0; shift < 32; shift += 8)
			{
				hash ^= (bits >> shift) & 0xFFu;
				hash *= 0x100000001b3ull;
			}
		}
		return hash;
	}

	// The UTF-8 path of `name`, itself UTF-8, in the scratch folder.
	std::string file(const char* name)
	{
		const std::string text(name);
		const std::u8string utf8 = (g_folder / std::filesystem::path(std::u8string(text.begin(), text.end())))
		                               .u8string();
		return {utf8.begin(), utf8.end()};
	}

	std::vector<unsigned char> read_bytes(const std::string& path)
	{
		std::ifstream in(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary);
		return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
	}

	void write_bytes(const std::string& path, const std::vector<unsigned char>& bytes)
	{
		std::ofstream out(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary);
		out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
	}

	// zlib's CRC-32, bit by bit: the checkpoint's own is table-driven.
	std::uint32_t reference_crc32(const unsigned char* data, const std::size_t size)
	{
		std::uint32_t crc = 0xFFFFFFFFu;
		for (std::size_t i = 0; i < size; ++i)
		{
			crc ^= data[i];
			for (int bit = 0; bit < 8; ++bit) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
		}
		return ~crc;
	}

	// Rewrites a checkpoint's CRC after a deliberate edit, so only the edit is what a reader must catch.
	void reseal(std::vector<unsigned char>& bytes)
	{
		const std::uint32_t crc = reference_crc32(bytes.data(), bytes.size() - 4);
		for (int i = 0; i < 4; ++i) bytes[bytes.size() - 4 + i] = static_cast<unsigned char>(crc >> (8 * i));
	}

	void put_u32(std::vector<unsigned char>& bytes, const std::size_t at, const std::uint32_t value)
	{
		for (int i = 0; i < 4; ++i) bytes[at + i] = static_cast<unsigned char>(value >> (8 * i));
	}

	// ---- configuration ----------------------------------------------------------------------------------------

	void test_status_strings()
	{
		const mlp_status all[] = {MLP_OK,          MLP_ERR_ARGUMENT, MLP_ERR_CONFIG, MLP_ERR_SHAPE,  MLP_ERR_STATE,
		                          MLP_ERR_NUMERIC, MLP_ERR_MEMORY,   MLP_ERR_IO,     MLP_ERR_FORMAT, MLP_ERR_ENTROPY};
		for (const mlp_status a : all)
		{
			CHECK(mlp_status_string(a) != nullptr && *mlp_status_string(a) != '\0');
			for (const mlp_status b : all)
				if (a != b) CHECK(std::strcmp(mlp_status_string(a), mlp_status_string(b)) != 0);
		}
		CHECK(std::strcmp(mlp_status_string(static_cast<mlp_status>(99)), "unknown status") == 0);
	}

	void test_default_config()
	{
		const mlp_config c = mlp_default_config();
		CHECK(c.layers == nullptr && c.layer_count == 0);
		CHECK(c.hidden_activation == MLP_RELU && c.output_activation == MLP_LINEAR && c.optimizer == MLP_ADAM);
		CHECK(c.learning_rate == 1e-3f && c.beta1 == 0.9f && c.beta2 == 0.999f && c.epsilon == 1e-8f);
		CHECK(c.gradient_clip == 0.0f && c.momentum == 0.9f && c.seed == 0);
	}

	void test_create_validates()
	{
		const std::vector<int> layers = {3, 4, 2};
		const mlp_config good = config_for(layers, MLP_RELU, MLP_LINEAR, MLP_ADAM, 1);
		mlp_model* const sentinel = reinterpret_cast<mlp_model*>(static_cast<std::uintptr_t>(0x5EED));
		const auto refused = [&](mlp_config config, const mlp_status expected)
		{
			mlp_model* out = sentinel;
			return mlp_create(&config, &out) == expected && out == sentinel;
		};
		mlp_model* out = sentinel;
		CHECK(mlp_create(nullptr, &out) == MLP_ERR_ARGUMENT && out == sentinel);
		CHECK(mlp_create(&good, nullptr) == MLP_ERR_ARGUMENT);

		mlp_config c = good;
		c.layers = nullptr;
		CHECK(refused(c, MLP_ERR_CONFIG));
		c = good;
		c.layer_count = 1;
		CHECK(refused(c, MLP_ERR_CONFIG));
		const std::vector<int> zero = {3, 0, 2};
		const std::vector<int> negative = {3, 4, -2};
		c = good;
		c.layers = zero.data();
		CHECK(refused(c, MLP_ERR_CONFIG));
		c.layers = negative.data();
		CHECK(refused(c, MLP_ERR_CONFIG));
		const std::vector<int> huge = {std::numeric_limits<int>::max(), std::numeric_limits<int>::max(),
		                               std::numeric_limits<int>::max()};
		c = good;
		c.layers = huge.data();
		CHECK(refused(c, MLP_ERR_CONFIG) || refused(c, MLP_ERR_MEMORY));

		const float nan = std::numeric_limits<float>::quiet_NaN();
		const float inf = std::numeric_limits<float>::infinity();
		const auto refuses = [&](float mlp_config::* field, const float value)
		{
			mlp_config bad = good;
			bad.*field = value;
			return refused(bad, MLP_ERR_CONFIG);
		};
		CHECK(refuses(&mlp_config::learning_rate, -1.0f) && refuses(&mlp_config::learning_rate, nan) &&
		      refuses(&mlp_config::learning_rate, inf));
		CHECK(refuses(&mlp_config::beta1, 1.0f) && refuses(&mlp_config::beta1, -0.1f) &&
		      refuses(&mlp_config::beta1, nan));
		CHECK(refuses(&mlp_config::beta2, 1.0f) && refuses(&mlp_config::beta2, nan));
		CHECK(refuses(&mlp_config::epsilon, 0.0f) && refuses(&mlp_config::epsilon, -1e-8f) &&
		      refuses(&mlp_config::epsilon, inf));
		CHECK(refuses(&mlp_config::gradient_clip, -1.0f) && refuses(&mlp_config::gradient_clip, nan) &&
		      refuses(&mlp_config::gradient_clip, inf));
		CHECK(refuses(&mlp_config::momentum, 1.0f) && refuses(&mlp_config::momentum, -0.5f));

		c = good;
		c.hidden_activation = static_cast<mlp_activation>(3 + 1);
		CHECK(refused(c, MLP_ERR_CONFIG));
		c = good;
		c.output_activation = static_cast<mlp_activation>(-1);
		CHECK(refused(c, MLP_ERR_CONFIG));
		c = good;
		c.optimizer = static_cast<mlp_optimizer>(2);
		CHECK(refused(c, MLP_ERR_CONFIG));

		// Zero learning rate and gradient clip are allowed: no training, and no clipping.
		c = good;
		c.learning_rate = 0.0f;
		c.gradient_clip = 0.0f;
		const model_ptr m = create(c);
		CHECK(m != nullptr);
	}

	void test_sizes()
	{
		const model_ptr m = create({5, 7, 3});
		CHECK(m && mlp_input_size(m.get()) == 5 && mlp_output_size(m.get()) == 3);
		CHECK(mlp_parameter_count(m.get()) == (5 + 1) * 7 + (7 + 1) * 3);
		CHECK(mlp_input_size(nullptr) == 0 && mlp_output_size(nullptr) == 0 && mlp_parameter_count(nullptr) == 0);
		CHECK(mlp_learning_rate(nullptr) == 0.0f);
		mlp_destroy(nullptr);
	}

	// ---- initial weights ----------------------------------------------------------------------------------------

	void test_seed_determinism()
	{
		const std::vector<int> layers = {6, 16, 16, 3};
		const model_ptr a = create(layers, MLP_RELU, MLP_LINEAR, MLP_ADAM, 12345);
		const model_ptr b = create(layers, MLP_RELU, MLP_LINEAR, MLP_ADAM, 12345);
		const model_ptr c = create(layers, MLP_RELU, MLP_LINEAR, MLP_ADAM, 12346);
		CHECK(a && b && c);
		CHECK(same_bits(parameters(a.get()), parameters(b.get())));
		CHECK(!same_bits(parameters(a.get()), parameters(c.get())));
		const std::vector<float> x = grid(6 * 4, 1);
		CHECK(same_bits(forward(a.get(), x), forward(b.get(), x)));

		// Seed 0 asks the operating system, so two networks differ.
		const model_ptr d = create(layers, MLP_RELU, MLP_LINEAR, MLP_ADAM, 0);
		const model_ptr e = create(layers, MLP_RELU, MLP_LINEAR, MLP_ADAM, 0);
		CHECK(d && e && !same_bits(parameters(d.get()), parameters(e.get())));
	}

	// Uniform He, limit sqrt(6 / in), for a ReLU layer; uniform Xavier, sqrt(6 / (in + out)), for the rest. Biases 0.
	void test_initial_weights()
	{
		const std::vector<int> layers = {200, 100, 10};
		const model_ptr m = create(layers, MLP_RELU, MLP_LINEAR, MLP_ADAM, 99);
		const std::vector<float> p = parameters(m.get());
		CHECK(p.size() == 201 * 100 + 101 * 10);
		std::size_t at = 0;
		for (std::size_t l = 0; l + 1 < layers.size(); ++l)
		{
			const std::size_t in = static_cast<std::size_t>(layers[l]);
			const std::size_t out = static_cast<std::size_t>(layers[l + 1]);
			const double limit = l == 0 ? std::sqrt(6.0 / static_cast<double>(in))
			                            : std::sqrt(6.0 / static_cast<double>(in + out));
			double largest = 0.0;
			double sum = 0.0;
			for (std::size_t k = 0; k < in * out; ++k)
			{
				largest = std::fmax(largest, std::fabs(p[at + k]));
				sum += p[at + k];
			}
			CHECK(largest <= limit * (1.0 + 1e-6) && largest > 0.95 * limit);
			CHECK(std::fabs(sum / static_cast<double>(in * out)) < 0.05 * limit);
			for (std::size_t k = 0; k < out; ++k) CHECK(p[at + in * out + k] == 0.0f);
			at += (in + 1) * out;
		}
	}

	// The bits of a ReLU network's weights after training, from a seed: the same from every build on every platform.
	// A change that moves them changes what a recorded run reproduces, and the numerics' version with it.
	void test_golden_bits()
	{
		const std::vector<int> layers = {3, 8, 8, 2};
		for (const mlp_optimizer optimizer : {MLP_ADAM, MLP_SGD})
		{
			mlp_config config = config_for(layers, MLP_RELU, MLP_LINEAR, optimizer, 12345);
			config.learning_rate = optimizer == MLP_ADAM ? 1e-2f : 5e-2f;
			config.gradient_clip = 1.0f;
			const model_ptr m = create(config);
			CHECK(m != nullptr);
			if (!m) return;
			for (unsigned step = 0; step < 20; ++step)
			{
				const std::vector<float> x = grid(3 * 4, step);
				const std::vector<float> target = grid(2 * 4, step + 100);
				std::vector<float> y = forward(m.get(), x);
				for (std::size_t k = 0; k < y.size(); ++k) y[k] -= target[k];
				CHECK(mlp_backward(m.get(), y.data(), 4) == MLP_OK && mlp_step(m.get()) == MLP_OK);
			}
			const std::uint64_t expected = optimizer == MLP_ADAM ? 0xc34b59f434a56264ull : 0x7dab076b7e87a631ull;
			const std::uint64_t actual = fingerprint(parameters(m.get()));
			if (actual != expected)
			{
				std::printf("  golden %s: 0x%016llx\n", optimizer == MLP_ADAM ? "adam" : "sgd",
				            static_cast<unsigned long long>(actual));
			}
			CHECK(actual == expected);
		}
	}

	// ---- forward and backward ---------------------------------------------------------------------------------

	// A 2-2-1 network whose every value is exact: the parameters' order, the forward pass and the gradients.
	void test_layout_forward_backward()
	{
		const model_ptr m = create({2, 2, 1}, MLP_LINEAR, MLP_LINEAR, MLP_SGD, 1);
		// Layer 1: weights from input 0 to outputs 0 and 1, from input 1 to both, then the biases. Layer 2 likewise.
		const std::vector<float> p = {1.0f, 2.0f, 3.0f, 4.0f, 0.5f, -1.0f, 0.5f, -0.25f, 2.0f};
		CHECK(m && mlp_set_parameters(m.get(), p.data(), p.size()) == MLP_OK);
		CHECK(same_bits(parameters(m.get()), p));
		const std::vector<float> y = forward(m.get(), {1.0f, 2.0f});
		// Hidden: 0.5 + 1 * 1 + 2 * 3 = 7.5 and -1 + 1 * 2 + 2 * 4 = 9; out: 2 + 7.5 * 0.5 - 9 * 0.25 = 3.5.
		CHECK(y.size() == 1 && y[0] == 3.5f);
		const float g = 1.0f;
		CHECK(mlp_backward(m.get(), &g, 1) == MLP_OK);
		const std::vector<float> expected = {0.5f, -0.25f, 1.0f, -0.5f, 0.5f, -0.25f, 7.5f, 9.0f, 1.0f};
		CHECK(same_bits(gradients(m.get()), expected));

		// ReLU zeroes a negative unit, and with it the gradient through it.
		const model_ptr r = create({2, 2, 1}, MLP_RELU, MLP_LINEAR, MLP_SGD, 1);
		CHECK(r && mlp_set_parameters(r.get(), p.data(), p.size()) == MLP_OK);
		const std::vector<float> z = forward(r.get(), {-1.0f, 0.0f});
		CHECK(z.size() == 1 && z[0] == 2.0f);
		CHECK(mlp_backward(r.get(), &g, 1) == MLP_OK);
		const std::vector<float> through_bias = {0, 0, 0, 0, 0, 0, 0, 0, 1.0f};
		CHECK(same_bits(gradients(r.get()), through_bias));
	}

	void test_forward_rules()
	{
		const model_ptr m = create({2, 3, 2});
		std::vector<float> io = {0.5f, -0.25f, 1.0f, 2.0f};
		std::vector<float> out(4);
		CHECK(mlp_forward(nullptr, io.data(), 2, out.data()) == MLP_ERR_ARGUMENT);
		CHECK(mlp_forward(m.get(), nullptr, 2, out.data()) == MLP_ERR_ARGUMENT);
		CHECK(mlp_forward(m.get(), io.data(), 2, nullptr) == MLP_ERR_ARGUMENT);
		CHECK(mlp_forward(m.get(), io.data(), 0, out.data()) == MLP_ERR_ARGUMENT);
		CHECK(mlp_forward(m.get(), io.data(), -1, out.data()) == MLP_ERR_ARGUMENT);

		// The outputs may overwrite the inputs.
		CHECK(mlp_forward(m.get(), io.data(), 2, out.data()) == MLP_OK);
		CHECK(mlp_forward(m.get(), io.data(), 2, io.data()) == MLP_OK && same_bits(io, out));

		// A failed forward pass forgets the batch the last one kept.
		const std::vector<float> g(4, 1.0f);
		CHECK(mlp_forward(m.get(), out.data(), 0, out.data()) == MLP_ERR_ARGUMENT);
		CHECK(mlp_backward(m.get(), g.data(), 2) == MLP_ERR_STATE);
	}

	void test_backward_rules()
	{
		const model_ptr m = create({2, 3, 2});
		const std::vector<float> x = grid(2 * 3, 4);
		const std::vector<float> g(2 * 3, 0.5f);
		std::vector<float> y(2 * 3);
		CHECK(mlp_backward(m.get(), g.data(), 3) == MLP_ERR_STATE); // no forward pass yet
		CHECK(mlp_forward(m.get(), x.data(), 3, y.data()) == MLP_OK);
		CHECK(mlp_backward(nullptr, g.data(), 3) == MLP_ERR_ARGUMENT);
		CHECK(mlp_backward(m.get(), nullptr, 3) == MLP_ERR_ARGUMENT);
		CHECK(mlp_backward(m.get(), g.data(), 0) == MLP_ERR_ARGUMENT);
		CHECK(mlp_backward(m.get(), g.data(), 2) == MLP_ERR_STATE); // not the kept batch's size, which stays kept
		CHECK(mlp_backward(m.get(), g.data(), 3) == MLP_OK);
		CHECK(mlp_backward(m.get(), g.data(), 3) == MLP_ERR_STATE); // used up
		CHECK(mlp_step(nullptr) == MLP_ERR_ARGUMENT);
	}

	// Back-propagation against central differences of a squared error, for every activation.
	void test_gradients_match_differences()
	{
		const mlp_activation kinds[] = {MLP_LINEAR, MLP_RELU, MLP_TANH, MLP_SIGMOID};
		for (const mlp_activation hidden : kinds)
		{
			for (const mlp_activation output : kinds)
			{
				const model_ptr m = create({3, 5, 4, 2}, hidden, output, MLP_SGD, 31);
				const std::vector<float> x = grid(3 * 3, static_cast<unsigned>(hidden * 4 + output));
				const std::vector<float> target = grid(2 * 3, 50);
				const auto loss = [&]
				{
					const std::vector<float> y = forward(m.get(), x);
					double sum = 0.0;
					for (std::size_t k = 0; k < y.size(); ++k)
						sum += 0.5 * (static_cast<double>(y[k]) - target[k]) * (static_cast<double>(y[k]) - target[k]);
					return sum;
				};
				std::vector<float> y = forward(m.get(), x);
				for (std::size_t k = 0; k < y.size(); ++k) y[k] -= target[k];
				CHECK(mlp_backward(m.get(), y.data(), 3) == MLP_OK);
				const std::vector<float> analytic = gradients(m.get());

				std::vector<float> p = parameters(m.get());
				const double base = loss();
				std::size_t kinks = 0;
				for (std::size_t k = 0; k < p.size(); ++k)
				{
					const float saved = p[k];
					const float above = saved + 1e-3f;
					const float below = saved - 1e-3f;
					p[k] = above;
					mlp_set_parameters(m.get(), p.data(), p.size());
					const double up = loss();
					p[k] = below;
					mlp_set_parameters(m.get(), p.data(), p.size());
					const double down = loss();
					p[k] = saved;
					// A ReLU that turns on or off between the two probes leaves the one-sided slopes apart: no
					// derivative to compare there.
					const double rise = (up - base) / (static_cast<double>(above) - saved);
					const double fall = (base - down) / (static_cast<double>(saved) - below);
					if (std::fabs(rise - fall) > 1e-2 + 1e-2 * std::fabs(rise))
					{
						++kinks;
						continue;
					}
					const double numeric = (up - down) / (static_cast<double>(above) - below);
					if (!CHECK(std::fabs(numeric - analytic[k]) <= 1e-3 + 1e-2 * std::fabs(numeric)))
					{
						std::printf("  hidden %d output %d parameter %zu: analytic %.6f numeric %.6f\n", hidden, output,
						            k, static_cast<double>(analytic[k]), numeric);
						return;
					}
				}
				CHECK(kinks * 10 <= p.size());
			}
		}
	}

	// ---- steps --------------------------------------------------------------------------------------------------

	// One weight w and one bias b, a sample x = 2 and an output gradient g: their gradients are 2g and g. Adam's two
	// steps worked in binary64 from the formulas, with the bias corrections 1 - 0.9^t and 1 - 0.999^t.
	void test_adam_by_hand()
	{
		const std::vector<int> layers = {1, 1};
		mlp_config c = config_for(layers, MLP_LINEAR, MLP_LINEAR, MLP_ADAM, 1);
		c.learning_rate = 0.1f;
		const model_ptr m = create(c);
		const std::vector<float> start = {0.5f, -0.25f};
		CHECK(m && mlp_set_parameters(m.get(), start.data(), 2) == MLP_OK);

		double w = 0.5;
		double b = -0.25;
		double mw = 0.0, mb = 0.0, vw = 0.0, vb = 0.0;
		const double beta1 = 0.9, beta2 = 0.999, rate = 0.1, epsilon = 1e-8;
		const float output_gradients[] = {3.0f, -1.0f};
		for (int t = 1; t <= 2; ++t)
		{
			const double g = output_gradients[t - 1];
			CHECK(train(m.get(), {2.0f}, {output_gradients[t - 1]}));
			const double gw = 2.0 * g;
			mw = beta1 * mw + (1 - beta1) * gw;
			mb = beta1 * mb + (1 - beta1) * g;
			vw = beta2 * vw + (1 - beta2) * gw * gw;
			vb = beta2 * vb + (1 - beta2) * g * g;
			const double c1 = 1 - std::pow(beta1, t);
			const double c2 = 1 - std::pow(beta2, t);
			w -= rate * (mw / c1) / (std::sqrt(vw / c2) + epsilon);
			b -= rate * (mb / c1) / (std::sqrt(vb / c2) + epsilon);
			const std::vector<float> p = parameters(m.get());
			CHECK(std::fabs(p[0] - w) <= 1e-6 && std::fabs(p[1] - b) <= 1e-6);
		}
		// The first step moves each parameter by the learning rate: Adam's update is the gradient's sign at t = 1.
		CHECK(std::fabs(w - (0.5 - 0.1 - 0.0399)) < 1e-3);
	}

	void test_sgd_by_hand()
	{
		const std::vector<int> layers = {1, 1};
		mlp_config c = config_for(layers, MLP_LINEAR, MLP_LINEAR, MLP_SGD, 1);
		c.learning_rate = 0.5f;
		c.momentum = 0.5f;
		const model_ptr m = create(c);
		const std::vector<float> start = {1.0f, 0.0f};
		CHECK(m && mlp_set_parameters(m.get(), start.data(), 2) == MLP_OK);
		// Gradients 2g and g for x = 2. Velocity v = 0.5 v - 0.5 g, then the parameter moves by v: all exact.
		CHECK(train(m.get(), {2.0f}, {1.0f}));
		CHECK(same_bits(parameters(m.get()), {0.0f, -0.5f}));
		CHECK(train(m.get(), {2.0f}, {-1.0f}));
		CHECK(same_bits(parameters(m.get()), {0.5f, -0.25f}));
	}

	// Steps take the mean over every sample since the last step, however the backward passes split them.
	void test_batch_mean()
	{
		const std::vector<int> layers = {3, 4, 2};
		const model_ptr one = create(layers, MLP_RELU, MLP_LINEAR, MLP_ADAM, 5);
		const model_ptr two = create(layers, MLP_RELU, MLP_LINEAR, MLP_ADAM, 5);
		const model_ptr split = create(layers, MLP_RELU, MLP_LINEAR, MLP_ADAM, 5);
		const std::vector<float> x = grid(3, 9);
		const std::vector<float> g = {0.75f, -1.5f};
		std::vector<float> xx = x;
		xx.insert(xx.end(), x.begin(), x.end());
		std::vector<float> gg = g;
		gg.insert(gg.end(), g.begin(), g.end());

		CHECK(train(one.get(), x, g));
		CHECK(train(two.get(), xx, gg));
		CHECK(same_bits(parameters(one.get()), parameters(two.get())));

		std::vector<float> y(2);
		for (int pass = 0; pass < 2; ++pass)
			CHECK(mlp_forward(split.get(), x.data(), 1, y.data()) == MLP_OK &&
			      mlp_backward(split.get(), g.data(), 1) == MLP_OK);
		CHECK(mlp_step(split.get()) == MLP_OK);
		CHECK(same_bits(parameters(split.get()), parameters(two.get())));
	}

	// The mean gradient's norm is scaled down to the clip, and only when it is larger.
	void test_gradient_clip()
	{
		const std::vector<int> layers = {1, 2};
		for (const float clip : {0.0f, 1.0f, 100.0f})
		{
			mlp_config c = config_for(layers, MLP_LINEAR, MLP_LINEAR, MLP_SGD, 1);
			c.learning_rate = 1.0f;
			c.momentum = 0.0f;
			c.gradient_clip = clip;
			const model_ptr m = create(c);
			const std::vector<float> zero(4, 0.0f);
			CHECK(m && mlp_set_parameters(m.get(), zero.data(), 4) == MLP_OK);
			// Input 1, output gradients 3 and 4: the weights' gradients are 3 and 4, the biases' too; norm sqrt(50).
			CHECK(train(m.get(), {1.0f}, {3.0f, 4.0f}));
			const std::vector<float> p = parameters(m.get());
			double norm = 0.0;
			for (const float v : p) norm += static_cast<double>(v) * v;
			norm = std::sqrt(norm);
			const double expected = clip == 1.0f ? 1.0 : std::sqrt(50.0);
			CHECK(std::fabs(norm - expected) < 1e-5);
			CHECK(std::fabs(p[0] / p[1] - 0.75) < 1e-6 && p[0] < 0.0f);
		}
	}

	void test_step_without_gradients()
	{
		const model_ptr m = create({3, 4, 2});
		const std::vector<float> before = parameters(m.get());
		CHECK(mlp_step(m.get()) == MLP_OK);
		CHECK(same_bits(parameters(m.get()), before));
	}

	// A gradient that is not finite is discarded unapplied, and the model trains on afterwards.
	void test_non_finite_gradient()
	{
		const model_ptr m = create({3, 4, 2});
		const std::vector<float> before = parameters(m.get());
		const std::vector<float> x = grid(3, 2);
		std::vector<float> y(2);
		const std::vector<float> bad = {std::numeric_limits<float>::quiet_NaN(), 1.0f};
		CHECK(mlp_forward(m.get(), x.data(), 1, y.data()) == MLP_OK && mlp_backward(m.get(), bad.data(), 1) == MLP_OK);
		CHECK(mlp_step(m.get()) == MLP_ERR_NUMERIC);
		CHECK(same_bits(parameters(m.get()), before));
		CHECK(same_bits(gradients(m.get()), std::vector<float>(before.size(), 0.0f)));
		const std::vector<float> huge = {std::numeric_limits<float>::infinity(), 1.0f};
		CHECK(mlp_forward(m.get(), x.data(), 1, y.data()) == MLP_OK && mlp_backward(m.get(), huge.data(), 1) == MLP_OK);
		CHECK(mlp_step(m.get()) == MLP_ERR_NUMERIC && same_bits(parameters(m.get()), before));
		CHECK(train(m.get(), x, {1.0f, -1.0f}) && !same_bits(parameters(m.get()), before));
	}

	void test_learning_rate()
	{
		const model_ptr m = create({2, 2});
		const float nan = std::numeric_limits<float>::quiet_NaN();
		const float inf = std::numeric_limits<float>::infinity();
		CHECK(mlp_learning_rate(m.get()) == 1e-3f);
		CHECK(mlp_set_learning_rate(m.get(), 0.25f) == MLP_OK && mlp_learning_rate(m.get()) == 0.25f);
		CHECK(mlp_set_learning_rate(m.get(), -1.0f) == MLP_ERR_ARGUMENT);
		CHECK(mlp_set_learning_rate(m.get(), nan) == MLP_ERR_ARGUMENT);
		CHECK(mlp_set_learning_rate(m.get(), inf) == MLP_ERR_ARGUMENT);
		CHECK(mlp_set_learning_rate(nullptr, 1.0f) == MLP_ERR_ARGUMENT);
		CHECK(mlp_learning_rate(m.get()) == 0.25f);
		CHECK(mlp_scale_learning_rate(m.get(), 0.5f) == MLP_OK && mlp_learning_rate(m.get()) == 0.125f);
		CHECK(mlp_scale_learning_rate(m.get(), 0.0f) == MLP_ERR_ARGUMENT);
		CHECK(mlp_scale_learning_rate(m.get(), -2.0f) == MLP_ERR_ARGUMENT);
		CHECK(mlp_scale_learning_rate(m.get(), nan) == MLP_ERR_ARGUMENT);
		CHECK(mlp_scale_learning_rate(m.get(), inf) == MLP_ERR_ARGUMENT);
		CHECK(mlp_scale_learning_rate(nullptr, 2.0f) == MLP_ERR_ARGUMENT);
		CHECK(mlp_set_learning_rate(m.get(), 1e30f) == MLP_OK);
		CHECK(mlp_scale_learning_rate(m.get(), 1e30f) == MLP_ERR_ARGUMENT && mlp_learning_rate(m.get()) == 1e30f);
		CHECK(mlp_set_learning_rate(m.get(), 0.0f) == MLP_OK && mlp_learning_rate(m.get()) == 0.0f);
	}

	// ---- copies and parameters ----------------------------------------------------------------------------------

	void test_copy_from()
	{
		const std::vector<int> layers = {3, 6, 2};
		const model_ptr source = create(layers, MLP_RELU, MLP_LINEAR, MLP_ADAM, 1);
		const model_ptr target = create(layers, MLP_RELU, MLP_LINEAR, MLP_ADAM, 2);
		const std::vector<float> x = grid(3, 3);
		CHECK(train(source.get(), x, {1.0f, 2.0f}));
		CHECK(mlp_set_learning_rate(target.get(), 0.5f) == MLP_OK);
		const std::vector<float> before = parameters(source.get());

		// The copy forgets the target's kept batch and pending gradients, and keeps its learning rate.
		std::vector<float> y(2);
		CHECK(mlp_forward(target.get(), x.data(), 1, y.data()) == MLP_OK);
		CHECK(mlp_backward(target.get(), y.data(), 1) == MLP_OK);
		CHECK(mlp_forward(target.get(), x.data(), 1, y.data()) == MLP_OK);
		CHECK(mlp_copy_from(target.get(), source.get()) == MLP_OK);
		CHECK(same_bits(parameters(target.get()), before) && same_bits(parameters(source.get()), before));
		CHECK(same_bits(forward(target.get(), x), forward(source.get(), x)));
		CHECK(mlp_learning_rate(target.get()) == 0.5f);
		CHECK(same_bits(gradients(target.get()), std::vector<float>(before.size(), 0.0f)));
		CHECK(mlp_copy_from(target.get(), target.get()) == MLP_OK);
		CHECK(mlp_backward(target.get(), y.data(), 1) == MLP_OK); // the forward pass after the copy is kept

		const model_ptr wider = create({3, 7, 2}, MLP_RELU, MLP_LINEAR, MLP_ADAM, 1);
		const model_ptr tanh_hidden = create(layers, MLP_TANH, MLP_LINEAR, MLP_ADAM, 1);
		const model_ptr relu_out = create(layers, MLP_RELU, MLP_RELU, MLP_ADAM, 1);
		const model_ptr sgd = create(layers, MLP_RELU, MLP_LINEAR, MLP_SGD, 1);
		CHECK(mlp_copy_from(wider.get(), source.get()) == MLP_ERR_SHAPE);
		CHECK(mlp_copy_from(tanh_hidden.get(), source.get()) == MLP_ERR_SHAPE);
		CHECK(mlp_copy_from(relu_out.get(), source.get()) == MLP_ERR_SHAPE);
		CHECK(mlp_copy_from(sgd.get(), source.get()) == MLP_OK); // parameters alone: optimizers may differ
		CHECK(mlp_copy_from(nullptr, source.get()) == MLP_ERR_ARGUMENT);
		CHECK(mlp_copy_from(target.get(), nullptr) == MLP_ERR_ARGUMENT);
	}

	void test_parameter_access()
	{
		const model_ptr m = create({2, 3, 1});
		const std::size_t count = mlp_parameter_count(m.get());
		std::vector<float> values(count + 1);
		CHECK(mlp_parameters(m.get(), values.data(), count + 1) == MLP_ERR_SHAPE);
		CHECK(mlp_parameters(m.get(), values.data(), count - 1) == MLP_ERR_SHAPE);
		CHECK(mlp_set_parameters(m.get(), values.data(), count + 1) == MLP_ERR_SHAPE);
		CHECK(mlp_gradients(m.get(), values.data(), 0) == MLP_ERR_SHAPE);
		CHECK(mlp_parameters(nullptr, values.data(), count) == MLP_ERR_ARGUMENT);
		CHECK(mlp_parameters(m.get(), nullptr, count) == MLP_ERR_ARGUMENT);
		CHECK(mlp_set_parameters(m.get(), nullptr, count) == MLP_ERR_ARGUMENT);
		CHECK(mlp_gradients(m.get(), nullptr, count) == MLP_ERR_ARGUMENT);

		values.resize(count);
		for (std::size_t k = 0; k < count; ++k) values[k] = static_cast<float>(k) * 0.125f - 0.5f;
		// Replacing the parameters forgets the kept batch.
		std::vector<float> y(1);
		CHECK(mlp_forward(m.get(), values.data(), 1, y.data()) == MLP_OK);
		CHECK(mlp_set_parameters(m.get(), values.data(), count) == MLP_OK);
		CHECK(same_bits(parameters(m.get()), values));
		CHECK(mlp_backward(m.get(), y.data(), 1) == MLP_ERR_STATE);
	}

	// ---- checkpoints --------------------------------------------------------------------------------------------

	void test_checkpoint_round_trip()
	{
		for (const mlp_optimizer optimizer : {MLP_ADAM, MLP_SGD})
		{
			const std::vector<int> layers = {4, 9, 5, 3};
			mlp_config c = config_for(layers, MLP_TANH, MLP_SIGMOID, optimizer, 77);
			c.learning_rate = 0.02f;
			c.gradient_clip = 2.5f;
			c.momentum = 0.8f;
			c.beta1 = 0.85f;
			c.beta2 = 0.99f;
			c.epsilon = 1e-6f;
			const model_ptr m = create(c);
			for (unsigned step = 0; step < 4; ++step) CHECK(train(m.get(), grid(4 * 2, step), grid(3 * 2, step + 7)));
			CHECK(mlp_scale_learning_rate(m.get(), 0.75f) == MLP_OK);

			const std::string path = file(optimizer == MLP_ADAM ? "adam.bin" : "sgd.bin");
			CHECK(mlp_save(m.get(), path.c_str()) == MLP_OK);
			const std::vector<unsigned char> bytes = read_bytes(path);
			const std::size_t count = mlp_parameter_count(m.get());
			CHECK(bytes.size() == 64 + 4 * layers.size() + 4 * count * (optimizer == MLP_ADAM ? 3 : 2) + 4);
			CHECK(bytes.size() > 8 && std::memcmp(bytes.data(), "CMLP\x01\x00\x00\x00", 8) == 0);
			std::uint32_t stored = 0;
			for (int i = 0; i < 4; ++i) stored |= static_cast<std::uint32_t>(bytes[bytes.size() - 4 + i]) << (8 * i);
			CHECK(stored == reference_crc32(bytes.data(), bytes.size() - 4));

			mlp_model* raw = nullptr;
			CHECK(mlp_load(path.c_str(), &raw) == MLP_OK);
			const model_ptr loaded = adopt(raw);
			CHECK(loaded != nullptr);
			if (!loaded) return;
			CHECK(same_bits(parameters(loaded.get()), parameters(m.get())));
			CHECK(mlp_learning_rate(loaded.get()) == mlp_learning_rate(m.get()));
			CHECK(mlp_input_size(loaded.get()) == 4 && mlp_output_size(loaded.get()) == 3);

			// The optimizer's state comes back too: both go on training to the same bits.
			for (unsigned step = 10; step < 13; ++step)
			{
				CHECK(train(m.get(), grid(4 * 3, step), grid(3 * 3, step + 7)));
				CHECK(train(loaded.get(), grid(4 * 3, step), grid(3 * 3, step + 7)));
			}
			CHECK(same_bits(parameters(loaded.get()), parameters(m.get())));
		}
	}

	void test_checkpoint_rejects()
	{
		const model_ptr m = create({3, 4, 2});
		CHECK(train(m.get(), grid(3, 1), {0.5f, -0.5f}));
		const std::string good = file("good.bin");
		CHECK(mlp_save(m.get(), good.c_str()) == MLP_OK);
		const std::vector<unsigned char> bytes = read_bytes(good);
		CHECK(bytes.size() > 100);
		if (bytes.size() <= 100) return;

		mlp_model* const sentinel = reinterpret_cast<mlp_model*>(static_cast<std::uintptr_t>(0x5EED));
		const std::string bad = file("bad.bin");
		const auto refused = [&](const std::vector<unsigned char>& content, const mlp_status expected)
		{
			write_bytes(bad, content);
			mlp_model* out = sentinel;
			return mlp_load(bad.c_str(), &out) == expected && out == sentinel;
		};

		mlp_model* out = sentinel;
		CHECK(mlp_load(file("missing.bin").c_str(), &out) == MLP_ERR_IO && out == sentinel);
		CHECK(mlp_load(nullptr, &out) == MLP_ERR_ARGUMENT && mlp_load(good.c_str(), nullptr) == MLP_ERR_ARGUMENT);
		CHECK(mlp_load("", &out) == MLP_ERR_ARGUMENT && out == sentinel);
		CHECK(refused({}, MLP_ERR_FORMAT));
		CHECK(refused({'S', 'P', 'Q', 'N', 1}, MLP_ERR_FORMAT));

		std::vector<unsigned char> edited = bytes;
		edited[0] = 'X'; // the magic
		CHECK(refused(edited, MLP_ERR_FORMAT));
		reseal(edited);
		CHECK(refused(edited, MLP_ERR_FORMAT));
		edited = bytes;
		edited[bytes.size() / 2] ^= 0x40; // a weight: only the CRC tells
		CHECK(refused(edited, MLP_ERR_FORMAT));
		edited = bytes;
		edited.pop_back(); // cut short
		CHECK(refused(edited, MLP_ERR_FORMAT));
		edited = std::vector<unsigned char>(bytes.begin(), bytes.begin() + 70);
		CHECK(refused(edited, MLP_ERR_FORMAT));
		edited = bytes;
		edited.push_back(0); // one byte too many
		CHECK(refused(edited, MLP_ERR_FORMAT));

		// Edits a reader must catch even with a CRC that matches them.
		const auto resealed = [&](const std::size_t at, const std::uint32_t value)
		{
			std::vector<unsigned char> copy = bytes;
			put_u32(copy, at, value);
			reseal(copy);
			return refused(copy, MLP_ERR_FORMAT);
		};
		CHECK(resealed(4, 2));                                    // another version
		CHECK(resealed(8, 4));                                    // more layers than the file holds
		CHECK(resealed(8, 1));                                    // one layer
		CHECK(resealed(12, 9));                                   // no such activation
		CHECK(resealed(20, 5));                                   // no such optimizer
		CHECK(resealed(20, 0));                                   // SGD's state is a vector shorter than Adam's
		CHECK(resealed(24, std::bit_cast<std::uint32_t>(-1.0f))); // a negative learning rate
		CHECK(resealed(28, std::bit_cast<std::uint32_t>(1.0f)));  // beta1 of 1
		CHECK(resealed(56, std::bit_cast<std::uint32_t>(2.0f)));  // beta1's power above 1
		CHECK(resealed(64, 0));                                   // a layer of no units
		CHECK(resealed(68, 5));                                   // a wider layer than the file holds

		// The checkpoint itself still loads.
		out = nullptr;
		CHECK(mlp_load(good.c_str(), &out) == MLP_OK && out != nullptr);
		mlp_destroy(out);
	}

	void test_save_rules()
	{
		const model_ptr m = create({3, 4, 2});
		const std::string path = file("rules.bin");
		CHECK(mlp_save(nullptr, path.c_str()) == MLP_ERR_ARGUMENT);
		CHECK(mlp_save(m.get(), nullptr) == MLP_ERR_ARGUMENT);
		CHECK(mlp_save(m.get(), "") == MLP_ERR_ARGUMENT);
		CHECK(mlp_save(m.get(), file("no-such-folder/rules.bin").c_str()) == MLP_ERR_IO);

		// A checkpoint is taken between steps.
		std::vector<float> y(2);
		const std::vector<float> x = grid(3, 5);
		CHECK(mlp_forward(m.get(), x.data(), 1, y.data()) == MLP_OK && mlp_backward(m.get(), y.data(), 1) == MLP_OK);
		CHECK(mlp_save(m.get(), path.c_str()) == MLP_ERR_STATE);
		CHECK(mlp_step(m.get()) == MLP_OK && mlp_save(m.get(), path.c_str()) == MLP_OK);

		// A save replaces the checkpoint, and leaves nothing else behind.
		const model_ptr other = create({3, 4, 2}, MLP_RELU, MLP_LINEAR, MLP_ADAM, 8);
		CHECK(mlp_save(other.get(), path.c_str()) == MLP_OK);
		mlp_model* raw = nullptr;
		CHECK(mlp_load(path.c_str(), &raw) == MLP_OK);
		const model_ptr loaded = adopt(raw);
		CHECK(loaded && same_bits(parameters(loaded.get()), parameters(other.get())));
		for (const auto& entry : std::filesystem::directory_iterator(g_folder))
			CHECK(entry.path().filename().u8string().find(u8".tmp-") == std::u8string::npos);
	}

	// Paths are UTF-8, on Windows too.
	void test_utf8_path()
	{
		const model_ptr m = create({2, 3, 1}, MLP_SIGMOID, MLP_LINEAR, MLP_SGD, 3);
		const std::string path = file("\xC3\xBC"
		                              "ber-\xE6\xA4\x9C\xE6\x9F\xBB.bin"); // "über-検査.bin"
		CHECK(mlp_save(m.get(), path.c_str()) == MLP_OK);
		mlp_model* raw = nullptr;
		CHECK(mlp_load(path.c_str(), &raw) == MLP_OK);
		const model_ptr loaded = adopt(raw);
		CHECK(loaded && same_bits(parameters(loaded.get()), parameters(m.get())));
	}
}

int main(const int argc, char** argv)
{
	g_folder = std::filesystem::absolute(argc > 1 ? std::filesystem::path(argv[1])
	                                              : std::filesystem::path("mlp-tests"));
	std::error_code error;
	std::filesystem::remove_all(g_folder, error);
	std::filesystem::create_directories(g_folder, error);
	if (error)
	{
		std::printf("mlp: cannot create %s\n", g_folder.string().c_str());
		return 1;
	}

	std::printf("mlp: running tests\n");
	run("status_strings", test_status_strings);
	run("default_config", test_default_config);
	run("create_validates", test_create_validates);
	run("sizes", test_sizes);
	run("seed_determinism", test_seed_determinism);
	run("initial_weights", test_initial_weights);
	run("golden_bits", test_golden_bits);
	run("layout_forward_backward", test_layout_forward_backward);
	run("forward_rules", test_forward_rules);
	run("backward_rules", test_backward_rules);
	run("gradients_match_differences", test_gradients_match_differences);
	run("adam_by_hand", test_adam_by_hand);
	run("sgd_by_hand", test_sgd_by_hand);
	run("batch_mean", test_batch_mean);
	run("gradient_clip", test_gradient_clip);
	run("step_without_gradients", test_step_without_gradients);
	run("non_finite_gradient", test_non_finite_gradient);
	run("learning_rate", test_learning_rate);
	run("copy_from", test_copy_from);
	run("parameter_access", test_parameter_access);
	run("checkpoint_round_trip", test_checkpoint_round_trip);
	run("checkpoint_rejects", test_checkpoint_rejects);
	run("save_rules", test_save_rules);
	run("utf8_path", test_utf8_path);
	std::printf("mlp: %d passed, %d failed\n", g_pass, g_fail);

	std::filesystem::remove_all(g_folder, error);
	return g_fail;
}
