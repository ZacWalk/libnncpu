// dataset.h - Fashion-MNIST, or any data shaped like it, read from CSV: one row per picture, its label first and its
// pixels after, under an optional header row. tools/fetch_fashion_mnist.py writes the real files.

#pragma once

#include <cstddef>
#include <vector>

struct dataset
{
	int features = 0;
	std::vector<float> pixels; // `features` per sample, scaled into [0, 1]
	std::vector<int> labels;

	std::size_t samples() const { return labels.size(); }
	const float* sample(const std::size_t index) const
	{
		return pixels.data() + index * static_cast<std::size_t>(features);
	}
};

// Reads `path` into `out`, every pixel divided by `pixel_max`. A row that does not parse, or whose label is not below
// `classes`, is reported and skipped. False, with the reason on stderr, for a file that cannot be read or holds no
// sample.
bool load_csv(const char* path, int classes, float pixel_max, dataset& out);
