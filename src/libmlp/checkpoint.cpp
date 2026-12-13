// checkpoint.cpp - the checkpoint file, version 1 ("CMLP-v1-binary32"): a fixed little-endian header, the layer
// widths, the parameters and the optimizer's state as binary32, and a CRC-32 of everything before it. docs/mlp.md
// has the layout. A reader accepts exactly what a writer of this version writes, or nothing.

#include "mlp_model.h"

#include <array>
#include <bit>
#include <limits>

namespace
{
	constexpr unsigned char magic[4] = {'C', 'M', 'L', 'P'};
	constexpr std::uint32_t version = 1;

	// CRC-32 as zlib and PNG compute it: the reflected polynomial 0xEDB88320, starting from and finishing with
	// every bit inverted.
	constexpr std::array<std::uint32_t, 256> crc_table = []
	{
		std::array<std::uint32_t, 256> table{};
		for (std::uint32_t n = 0; n < 256; ++n)
		{
			std::uint32_t c = n;
			for (int k = 0; k < 8; ++k) c = (c & 1u) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
			table[n] = c;
		}
		return table;
	}();

	std::uint32_t crc32(const unsigned char* data, const std::size_t size)
	{
		std::uint32_t c = 0xFFFFFFFFu;
		for (std::size_t i = 0; i < size; ++i) c = crc_table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
		return c ^ 0xFFFFFFFFu;
	}

	class writer
	{
	public:
		explicit writer(std::vector<unsigned char>& out) : out_(out) {}

		void bytes(const unsigned char* data, const std::size_t size) { out_.insert(out_.end(), data, data + size); }

		void u32(const std::uint32_t value)
		{
			for (int shift = 0; shift < 32; shift += 8) out_.push_back(static_cast<unsigned char>(value >> shift));
		}

		void u64(const std::uint64_t value)
		{
			for (int shift = 0; shift < 64; shift += 8) out_.push_back(static_cast<unsigned char>(value >> shift));
		}

		void f32(const float value) { u32(std::bit_cast<std::uint32_t>(value)); }

		void floats(const std::vector<float>& values)
		{
			for (const float value : values) f32(value);
		}

	private:
		std::vector<unsigned char>& out_;
	};

	// Reads little-endian fields in order. Every read is checked against what is left; one that would run past
	// the end reads zero and fails the reader for good.
	class reader
	{
	public:
		reader(const unsigned char* data, const std::size_t size) : data_(data), left_(size) {}

		bool ok() const { return ok_; }
		std::size_t left() const { return left_; }

		std::uint32_t u32() { return static_cast<std::uint32_t>(little_endian(4)); }

		std::uint64_t u64() { return little_endian(8); }

		float f32() { return std::bit_cast<float>(u32()); }

		void floats(std::vector<float>& values)
		{
			if (left_ / 4 < values.size()) ok_ = false;
			for (float& value : values) value = f32();
		}

	private:
		std::uint64_t little_endian(const std::size_t bytes)
		{
			if (!ok_ || left_ < bytes)
			{
				ok_ = false;
				return 0;
			}
			std::uint64_t value = 0;
			for (std::size_t i = 0; i < bytes; ++i) value |= static_cast<std::uint64_t>(data_[i]) << (8 * i);
			data_ += bytes;
			left_ -= bytes;
			return value;
		}

		const unsigned char* data_;
		std::size_t left_;
		bool ok_ = true;
	};

	constexpr std::uint32_t magic_number = std::uint32_t{magic[0]} | std::uint32_t{magic[1]} << 8 |
	                                       std::uint32_t{magic[2]} << 16 | std::uint32_t{magic[3]} << 24;

	// The whole file's size, from the layer count, the parameter count and the optimizer, whose state is one more
	// vector of parameters for SGD and two for Adam; 0 when that would not fit in memory.
	std::size_t file_size(const std::size_t layers, const std::size_t parameters, const bool adam)
	{
		constexpr std::size_t most = std::numeric_limits<std::size_t>::max() - mlp_detail::checkpoint_header_bytes - 4;
		const std::size_t vectors = adam ? 3 : 2;
		if (parameters > most / 4 / vectors) return 0;
		const std::size_t body = parameters * 4 * vectors;
		if (layers > (most - body) / 4) return 0;
		return mlp_detail::checkpoint_header_bytes + layers * 4 + body + 4;
	}

	// The widths after the header, or false for a count or a width the format does not allow.
	bool read_widths(reader& r, const std::uint32_t layers, std::vector<int>& widths)
	{
		if (layers < 2 || layers > r.left() / 4) return false;
		widths.assign(layers, 0);
		for (int& width : widths)
		{
			const std::uint32_t value = r.u32();
			if (value == 0 || value > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) return false;
			width = static_cast<int>(value);
		}
		return r.ok();
	}
}

namespace mlp_detail
{
	std::vector<unsigned char> serialise(const mlp_model& model)
	{
		std::vector<unsigned char> out;
		out.reserve(file_size(model.layer_count(), model.parameters.size(), model.optimizer == MLP_ADAM));
		writer w(out);
		w.bytes(magic, sizeof magic);
		w.u32(version);
		w.u32(static_cast<std::uint32_t>(model.layer_count()));
		w.u32(static_cast<std::uint32_t>(model.hidden));
		w.u32(static_cast<std::uint32_t>(model.output));
		w.u32(static_cast<std::uint32_t>(model.optimizer));
		w.f32(model.learning_rate);
		w.f32(model.beta1);
		w.f32(model.beta2);
		w.f32(model.epsilon);
		w.f32(model.gradient_clip);
		w.f32(model.momentum);
		w.u64(model.steps);
		w.f32(model.beta1_power);
		w.f32(model.beta2_power);
		for (const int width : model.widths) w.u32(static_cast<std::uint32_t>(width));
		w.floats(model.parameters);
		w.floats(model.first_moment);
		if (model.optimizer == MLP_ADAM) w.floats(model.second_moment);
		w.u32(crc32(out.data(), out.size()));
		return out;
	}

	std::size_t checkpoint_size(const unsigned char* header, const std::size_t available)
	{
		if (available < checkpoint_header_bytes) return 0;
		reader r(header, available);
		r.u64(); // the magic and version, checked when the whole file is read
		const std::uint32_t layers = r.u32();
		r.u64(); // the activations
		const std::uint32_t optimizer = r.u32();
		if (available != checkpoint_header_bytes + std::size_t{layers} * 4) return 0;
		reader widths_reader(header + checkpoint_header_bytes, available - checkpoint_header_bytes);
		std::vector<int> widths;
		if (!read_widths(widths_reader, layers, widths)) return 0;
		const std::size_t parameters = count_parameters(widths);
		if (parameters == 0) return 0;
		return file_size(layers, parameters, optimizer == static_cast<std::uint32_t>(MLP_ADAM));
	}

	bool deserialise(const std::vector<unsigned char>& bytes, mlp_model& model)
	{
		if (bytes.size() < checkpoint_header_bytes + 4) return false;
		const std::size_t body = bytes.size() - 4;
		if (reader(bytes.data() + body, 4).u32() != crc32(bytes.data(), body)) return false;

		reader r(bytes.data(), body);
		if (r.u32() != magic_number || r.u32() != version) return false;
		const std::uint32_t layers = r.u32();
		const std::uint32_t hidden = r.u32();
		const std::uint32_t output = r.u32();
		const std::uint32_t optimizer = r.u32();
		constexpr auto last_activation = static_cast<std::uint32_t>(MLP_SIGMOID);
		if (hidden > last_activation || output > last_activation || optimizer > static_cast<std::uint32_t>(MLP_ADAM))
			return false;
		model.hidden = static_cast<mlp_activation>(hidden);
		model.output = static_cast<mlp_activation>(output);
		model.optimizer = static_cast<mlp_optimizer>(optimizer);
		model.learning_rate = r.f32();
		model.beta1 = r.f32();
		model.beta2 = r.f32();
		model.epsilon = r.f32();
		model.gradient_clip = r.f32();
		model.momentum = r.f32();
		model.steps = r.u64();
		model.beta1_power = r.f32();
		model.beta2_power = r.f32();
		const auto power = [](const float value)
		{
			return value >= 0.0f && value <= 1.0f;
		};
		if (!r.ok() || !valid_settings(model) || !power(model.beta1_power) || !power(model.beta2_power)) return false;

		if (!read_widths(r, layers, model.widths)) return false;
		const std::size_t parameters = count_parameters(model.widths);
		if (parameters == 0 || file_size(layers, parameters, model.optimizer == MLP_ADAM) != bytes.size()) return false;
		allocate(model);
		r.floats(model.parameters);
		r.floats(model.first_moment);
		if (model.optimizer == MLP_ADAM) r.floats(model.second_moment);
		return r.ok() && r.left() == 0;
	}
}
