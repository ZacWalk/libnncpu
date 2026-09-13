// main.cpp - the Fashion-MNIST classifier on mlp's C API. A multilayer perceptron of sigmoid units, with a softmax
// over its ten linear outputs and a cross-entropy loss, learns from 60,000 pictures by mini-batch gradient descent
// with momentum, its learning rate decaying after every epoch, and is scored on the 10,000 it has not seen.
// docs/mlp.md explains the defaults and how they were chosen.

#include "dataset.h"

#include "mlp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace
{
	constexpr int classes = 10;
	constexpr float pixel_max = 255.0f;

	struct options
	{
		const char* train = "data/fashion-mnist_train.csv";
		const char* test = "data/fashion-mnist_test.csv";
		std::vector<int> hidden = {100, 50};
		float learning_rate = 0.08f;
		float learning_rate_decay = 0.90f; // multiplies the learning rate after every epoch
		float momentum = 0.9f;
		int batch = 16;
		int epochs = 30;
		std::uint32_t seed = 0; // 0 draws one
	};

	void usage()
	{
		std::fputs("usage: fashion_mnist [--train FILE] [--test FILE] [--hidden N,N,...] [--lr X] [--lr-decay X]\n"
		           "                     [--momentum X] [--batch N] [--epochs N] [--seed N]\n"
		           "Defaults: data/fashion-mnist_train.csv and _test.csv, --hidden 100,50, --lr 0.08,\n"
		           "--lr-decay 0.9, --momentum 0.9, --batch 16, --epochs 30, --seed 0 (a new one each run).\n",
		           stderr);
	}

	bool parse_int(const char* text, long long lo, long long hi, long long& value)
	{
		char* end = nullptr;
		value = std::strtoll(text, &end, 10);
		return end != text && *end == '\0' && value >= lo && value <= hi;
	}

	bool parse_float(const char* text, float& value)
	{
		char* end = nullptr;
		value = std::strtof(text, &end);
		return end != text && *end == '\0' && std::isfinite(value);
	}

	bool parse_widths(const char* text, std::vector<int>& widths)
	{
		widths.clear();
		std::string_view rest(text);
		while (!rest.empty())
		{
			const std::size_t comma = rest.find(',');
			const std::string item(rest.substr(0, comma));
			long long width = 0;
			if (!parse_int(item.c_str(), std::numeric_limits<int>::min(), std::numeric_limits<int>::max(), width))
				return false;
			widths.push_back(static_cast<int>(width));
			rest = comma == std::string_view::npos ? std::string_view() : rest.substr(comma + 1);
		}
		return !widths.empty();
	}

	bool parse(const int argc, char** argv, options& o)
	{
		for (int i = 1; i < argc; ++i)
		{
			const std::string_view flag = argv[i];
			if (i + 1 >= argc)
			{
				std::fprintf(stderr, "error: %s needs a value\n", argv[i]);
				return false;
			}
			const char* value = argv[++i];
			const auto whole = [&](const long long lo, const long long hi, auto& field)
			{
				long long number = 0;
				if (!parse_int(value, lo, hi, number)) return false;
				field = static_cast<std::remove_reference_t<decltype(field)>>(number);
				return true;
			};
			bool ok = true;
			if (flag == "--train") o.train = value;
			else if (flag == "--test") o.test = value;
			else if (flag == "--hidden") ok = parse_widths(value, o.hidden);
			else if (flag == "--lr") ok = parse_float(value, o.learning_rate);
			else if (flag == "--lr-decay") ok = parse_float(value, o.learning_rate_decay);
			else if (flag == "--momentum") ok = parse_float(value, o.momentum);
			else if (flag == "--batch") ok = whole(1, std::numeric_limits<int>::max(), o.batch);
			else if (flag == "--epochs") ok = whole(1, std::numeric_limits<int>::max(), o.epochs);
			else if (flag == "--seed") ok = whole(0, std::numeric_limits<std::uint32_t>::max(), o.seed);
			else
			{
				std::fprintf(stderr, "error: unknown option %s\n", argv[i - 1]);
				return false;
			}
			if (!ok)
			{
				std::fprintf(stderr, "error: %s %s is not valid\n", argv[i - 1], value);
				return false;
			}
		}
		return true;
	}

	// splitmix64, for the order the pictures are shown in: the same on every platform for a given seed, which
	// std::shuffle does not promise.
	struct shuffler
	{
		std::uint64_t state;

		std::uint64_t next()
		{
			std::uint64_t z = (state += 0x9e3779b97f4a7c15ull);
			z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
			z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
			return z ^ (z >> 31);
		}

		void shuffle(std::vector<std::size_t>& order)
		{
			for (std::size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[next() % i]);
		}
	};

	struct score
	{
		double loss = 0.0;
		std::size_t correct = 0;
	};

	// Turns one sample's ten logits into the softmax, shifted by the largest for stability; adds its cross-entropy
	// and whether the likeliest class is the label to `s`. The probabilities minus the one-hot label are the loss's
	// gradient with respect to the logits, which the linear output layer passes straight back.
	void softmax_cross_entropy(float* row, const int label, score& s)
	{
		const float* largest = std::max_element(row, row + classes);
		const auto guess = static_cast<int>(largest - row);
		const float shift = *largest;
		float total = 0.0f;
		for (int k = 0; k < classes; ++k)
		{
			row[k] = std::exp(row[k] - shift);
			total += row[k];
		}
		for (int k = 0; k < classes; ++k) row[k] /= total;
		s.loss -= std::log(std::max(row[label], std::numeric_limits<float>::min()));
		if (guess == label) ++s.correct;
	}

	bool check(const mlp_status status, const char* what)
	{
		if (status == MLP_OK) return true;
		std::fprintf(stderr, "error: %s: %s\n", what, mlp_status_string(status));
		return false;
	}
}

int main(int argc, char** argv)
{
	if (argc == 2 && (std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0))
	{
		usage();
		return 0;
	}
	options o;
	if (!parse(argc, argv, o))
	{
		usage();
		return 2;
	}
	const auto start = std::chrono::steady_clock::now();

	dataset train;
	dataset test;
	if (!load_csv(o.train, classes, pixel_max, train) || !load_csv(o.test, classes, pixel_max, test)) return 1;
	if (train.features != test.features)
	{
		std::fprintf(stderr, "error: the training pictures have %d pixels and the test pictures %d\n", train.features,
		             test.features);
		return 1;
	}

	std::vector<int> layers = {train.features};
	layers.insert(layers.end(), o.hidden.begin(), o.hidden.end());
	layers.push_back(classes);
	mlp_config config = mlp_default_config();
	config.layers = layers.data();
	config.layer_count = layers.size();
	config.hidden_activation = MLP_SIGMOID;
	config.output_activation = MLP_LINEAR;
	config.optimizer = MLP_SGD;
	config.learning_rate = o.learning_rate;
	config.momentum = o.momentum;
	config.seed = o.seed;
	mlp_model* model = nullptr;
	if (!check(mlp_create(&config, &model), "cannot build the network")) return 1;

	std::string shape;
	for (const int width : layers) shape += (shape.empty() ? "" : " -> ") + std::to_string(width);
	std::printf("\nNetwork  %s, sigmoid hidden units, softmax output: %zu parameters\n", shape.c_str(),
	            mlp_parameter_count(model));
	std::printf("Training %d epochs of %zu pictures in batches of %d; learning rate %g, times %g per epoch; "
	            "momentum %g\n",
	            o.epochs, train.samples(), o.batch, static_cast<double>(o.learning_rate),
	            static_cast<double>(o.learning_rate_decay), static_cast<double>(o.momentum));

	shuffler order_source{
		o.seed != 0 ? o.seed : (static_cast<std::uint64_t>(std::random_device{}()) << 32) ^ std::random_device{}()};
	std::vector<std::size_t> order(train.samples());
	for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
	const auto batch_capacity = static_cast<std::size_t>(o.batch);
	const auto width = static_cast<std::size_t>(train.features);
	std::vector<float> inputs(batch_capacity * width);
	std::vector<float> outputs(batch_capacity * classes);

	bool ok = true;
	for (int epoch = 1; ok && epoch <= o.epochs; ++epoch)
	{
		order_source.shuffle(order);
		score s;
		for (std::size_t first = 0; ok && first < order.size(); first += batch_capacity)
		{
			const std::size_t count = std::min(batch_capacity, order.size() - first);
			for (std::size_t b = 0; b < count; ++b)
				std::memcpy(inputs.data() + b * width, train.sample(order[first + b]), width * sizeof(float));
			const int samples = static_cast<int>(count);
			ok = check(mlp_forward(model, inputs.data(), samples, outputs.data()), "forward pass");
			for (std::size_t b = 0; ok && b < count; ++b)
			{
				const int label = train.labels[order[first + b]];
				softmax_cross_entropy(outputs.data() + b * classes, label, s);
				outputs[b * classes + static_cast<std::size_t>(label)] -= 1.0f;
			}
			ok = ok && check(mlp_backward(model, outputs.data(), samples), "backward pass") &&
			     check(mlp_step(model), "step");
		}
		if (ok && o.learning_rate_decay != 1.0f)
			ok = check(mlp_scale_learning_rate(model, o.learning_rate_decay), "learning rate decay");
		std::printf("[EPOCH %4d] [LOSS %.5f] [ACCURACY %6zu out of %zu]\n", epoch,
		            s.loss / static_cast<double>(train.samples()), s.correct, train.samples());
	}

	score evaluation;
	constexpr std::size_t chunk = 256;
	std::vector<float> scores(chunk * classes);
	for (std::size_t first = 0; ok && first < test.samples(); first += chunk)
	{
		const std::size_t count = std::min(chunk, test.samples() - first);
		ok = check(mlp_forward(model, test.sample(first), static_cast<int>(count), scores.data()), "forward pass");
		for (std::size_t b = 0; ok && b < count; ++b)
			softmax_cross_entropy(scores.data() + b * classes, test.labels[first + b], evaluation);
	}
	mlp_destroy(model);
	if (!ok) return 1;
	std::printf("\n[EVALUATION] [LOSS %.5f] [ACCURACY %6zu out of %zu]\n",
	            evaluation.loss / static_cast<double>(test.samples()), evaluation.correct, test.samples());

	const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
	std::printf("\nTime taken: %.1f seconds\n", elapsed.count());
	return 0;
}
