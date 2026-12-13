// dataset.cpp - the CSV reader: std::from_chars over string views, with no locale and no allocation per value. A
// trailing carriage return is dropped, so a file with Windows line endings reads the same everywhere.

#include "dataset.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>

namespace
{
	bool next_token(const std::string_view line, std::size_t& start, std::string_view& token)
	{
		if (start == std::string_view::npos) return false;
		const std::size_t end = line.find(',', start);
		token = end == std::string_view::npos ? line.substr(start) : line.substr(start, end - start);
		start = end == std::string_view::npos ? std::string_view::npos : end + 1;
		return true;
	}

	bool parse_int(const std::string_view token, int& value)
	{
		const char* const end = token.data() + token.size();
		const auto [ptr, error] = std::from_chars(token.data(), end, value);
		return error == std::errc{} && ptr == end;
	}

	void strip_carriage_return(std::string& line)
	{
		if (!line.empty() && line.back() == '\r') line.pop_back();
	}
}

bool load_csv(const char* path, const int classes, const float pixel_max, dataset& out)
{
	out = dataset{};
	// The buffer is installed before the file is opened, as the standard requires for it to take effect.
	std::vector<char> buffer(std::size_t{1} << 20);
	std::ifstream stream;
	stream.rdbuf()->pubsetbuf(buffer.data(), static_cast<std::streamsize>(buffer.size()));
	stream.open(path);
	if (!stream.is_open())
	{
		std::fprintf(stderr, "error: cannot open %s\n", path);
		return false;
	}
	std::printf("Loading %s\n", path);

	std::string line;
	if (!std::getline(stream, line))
	{
		std::fprintf(stderr, "error: %s is empty\n", path);
		return false;
	}
	strip_carriage_return(line);
	out.features = static_cast<int>(std::count(line.begin(), line.end(), ',')); // every column but the label
	if (out.features <= 0)
	{
		std::fprintf(stderr, "error: %s is not a CSV of a label and pixels\n", path);
		return false;
	}
	// A header row names its columns; a data row starts with a number.
	const bool header = line.empty() || line.front() < '0' || line.front() > '9';
	if (header && !std::getline(stream, line))
	{
		std::fprintf(stderr, "error: %s has no rows\n", path);
		return false;
	}

	// Room for every row, judged from the file's size and the first row's length.
	std::error_code error;
	const auto bytes = std::filesystem::file_size(path, error);
	if (!error && !line.empty())
	{
		const std::size_t rows = static_cast<std::size_t>(bytes) / (line.size() + 1);
		out.labels.reserve(rows);
		out.pixels.reserve(rows * static_cast<std::size_t>(out.features));
	}

	const float scale = 1.0f / pixel_max;
	std::size_t skipped = 0;
	do
	{
		strip_carriage_return(line);
		if (line.empty()) continue;
		std::size_t start = 0;
		std::string_view token;
		int label = 0;
		if (!next_token(line, start, token) || !parse_int(token, label) || label < 0 || label >= classes)
		{
			++skipped;
			continue;
		}
		const std::size_t first = out.pixels.size();
		int count = 0;
		int pixel = 0;
		while (count <= out.features && next_token(line, start, token) && parse_int(token, pixel))
		{
			out.pixels.push_back(static_cast<float>(pixel) * scale);
			++count;
		}
		if (count != out.features || start != std::string_view::npos)
		{
			out.pixels.resize(first);
			++skipped;
			continue;
		}
		out.labels.push_back(label);
	} while (std::getline(stream, line));

	if (skipped > 0) std::fprintf(stderr, "warning: skipped %zu malformed rows of %s\n", skipped, path);
	if (out.samples() == 0)
	{
		std::fprintf(stderr, "error: %s holds no sample\n", path);
		return false;
	}
	return true;
}
