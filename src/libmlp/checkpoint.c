/* checkpoint.c - a checkpoint's bytes, version 1 ("CMLP"): a fixed little-endian header, the layer widths, the
 * parameters and the optimizer's state as binary32, and a CRC-32 of everything before it. docs/design.md#the-checkpoint
 * has the layout. A reader accepts exactly what a writer of this version writes, or nothing. */

#include "mlp_model.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

enum
{
	MLP_CHECKPOINT_VERSION = 1
};

static const uint8_t mlp_checkpoint_magic[4] = {'C', 'M', 'L', 'P'};

/* CRC-32 as zlib and PNG compute it: the reflected polynomial 0xEDB88320, starting from and finishing with every bit
 * inverted. The table is built per call, so nothing is shared between calls. */
static uint32_t mlp_checkpoint_crc32(dd_view_u8 data)
{
	uint32_t table[256];
	for (uint32_t n = 0; n < 256; ++n)
	{
		uint32_t c = n;
		for (uint32_t k = 0; k < 8; ++k)
		{
			c = (c & 1u) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
		}
		table[n] = c;
	}
	uint32_t c = 0xFFFFFFFFu;
	for (size_t i = 0; i < data.len; ++i)
	{
		c = table[(c ^ data.p[i]) & 0xFFu] ^ (c >> 8);
	}
	return c ^ 0xFFFFFFFFu;
}

static float mlp_read_f32(dd_reader* r)
{
	const uint32_t bits = dd_read_u32le(r);
	float value;
	memcpy(&value, &bits, sizeof value);
	return value;
}

static void mlp_write_f32(dd_writer* w, float value)
{
	uint32_t bits;
	memcpy(&bits, &value, sizeof bits);
	dd_write_u32le(w, bits);
}

static void mlp_write_floats(dd_writer* w, dd_view_f32 values)
{
	for (size_t k = 0; k < values.len; ++k)
	{
		mlp_write_f32(w, values.p[k]);
	}
}

size_t mlp_checkpoint_file_size(size_t layers, size_t parameters, bool adam)
{
	const size_t most = SIZE_MAX - MLP_CHECKPOINT_HEADER_BYTES - MLP_CHECKPOINT_CRC_BYTES;
	const size_t vectors = adam ? 3 : 2;
	if (parameters > most / 4 / vectors)
	{
		return 0;
	}
	const size_t body = parameters * 4 * vectors;
	if (layers > (most - body) / 4)
	{
		return 0;
	}
	return MLP_CHECKPOINT_HEADER_BYTES + layers * 4 + body + MLP_CHECKPOINT_CRC_BYTES;
}

void mlp_checkpoint_write(const mlp_model* model, dd_slice_u8 out)
{
	const size_t layers = model->layer_count;
	const dd_view_i32 widths = mlp_model_widths(model);
	dd_writer w = dd_writer_make(out);
	dd_write_bytes(&w, dd_view_u8_make(mlp_checkpoint_magic, sizeof mlp_checkpoint_magic));
	dd_write_u32le(&w, MLP_CHECKPOINT_VERSION);
	dd_write_u32le(&w, (uint32_t)layers);
	dd_write_u32le(&w, (uint32_t)model->hidden);
	dd_write_u32le(&w, (uint32_t)model->output);
	dd_write_u32le(&w, (uint32_t)model->optimizer);
	mlp_write_f32(&w, model->learning_rate);
	mlp_write_f32(&w, model->beta1);
	mlp_write_f32(&w, model->beta2);
	mlp_write_f32(&w, model->epsilon);
	mlp_write_f32(&w, model->gradient_clip);
	mlp_write_f32(&w, model->momentum);
	dd_write_u32le(&w, (uint32_t)model->steps);
	dd_write_u32le(&w, (uint32_t)(model->steps >> 32));
	mlp_write_f32(&w, model->beta1_power);
	mlp_write_f32(&w, model->beta2_power);
	for (size_t l = 0; l < layers; ++l)
	{
		dd_write_u32le(&w, (uint32_t)widths.p[l]);
	}
	mlp_write_floats(&w, mlp_model_cfloats(model, model->parameters));
	mlp_write_floats(&w, mlp_model_cfloats(model, model->first_moment));
	if (model->optimizer == MLP_ADAM)
	{
		mlp_write_floats(&w, mlp_model_cfloats(model, model->second_moment));
	}
	const uint32_t crc = mlp_checkpoint_crc32(mlp_view_u8_sub(dd_slice_u8_view(out), 0, w.pos));
	dd_write_u32le(&w, crc);
	MLP_CHECK(!w.failed && w.pos == out.len);
}

static dd_status mlp_checkpoint_refuse(dd_error* error, dd_status status, const char* text)
{
	return dd_fail(error, status, dd_string_cstr(text));
}

dd_status mlp_checkpoint_probe(dd_view_u8 bytes, mlp_checkpoint_head* head, dd_error* error)
{
	dd_reader r = dd_reader_make(bytes);
	dd_reader crc;
	dd_view_u8 magic;
	mlp_shape shape;
	size_t previous = 0;
	size_t expected;
	size_t body;
	uint32_t version;
	uint32_t layers;
	uint32_t hidden;
	uint32_t output;
	uint32_t optimizer;
	if (bytes.len < 8)
	{
		return mlp_checkpoint_refuse(error, DD_TRUNCATED, "mlp: the checkpoint ends before its magic and version");
	}
	magic = dd_read_bytes(&r, sizeof mlp_checkpoint_magic);
	if (memcmp(magic.p, mlp_checkpoint_magic, sizeof mlp_checkpoint_magic) != 0)
	{
		return mlp_checkpoint_refuse(error, DD_MALFORMED, "mlp: not an mlp checkpoint");
	}
	version = dd_read_u32le(&r);
	if (version != (uint32_t)MLP_CHECKPOINT_VERSION)
	{
		char text[96];
		(void)snprintf(text, sizeof text, "mlp: a checkpoint of version %" PRIu32 "; this build reads version %" PRIu32,
		               version, (uint32_t)MLP_CHECKPOINT_VERSION);
		return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr(text));
	}
	if (bytes.len < MLP_CHECKPOINT_HEADER_BYTES)
	{
		return mlp_checkpoint_refuse(error, DD_TRUNCATED, "mlp: the checkpoint ends inside its header");
	}
	layers = dd_read_u32le(&r);
	hidden = dd_read_u32le(&r);
	output = dd_read_u32le(&r);
	optimizer = dd_read_u32le(&r);
	head->learning_rate = mlp_read_f32(&r);
	head->beta1 = mlp_read_f32(&r);
	head->beta2 = mlp_read_f32(&r);
	head->epsilon = mlp_read_f32(&r);
	head->gradient_clip = mlp_read_f32(&r);
	head->momentum = mlp_read_f32(&r);
	head->steps = dd_read_u64le(&r);
	head->beta1_power = mlp_read_f32(&r);
	head->beta2_power = mlp_read_f32(&r);
	if (layers < 2)
	{
		return mlp_checkpoint_refuse(error, DD_MALFORMED, "mlp: the checkpoint's network has fewer than two layers");
	}
	if (layers > (bytes.len - MLP_CHECKPOINT_HEADER_BYTES) / 4)
	{
		return mlp_checkpoint_refuse(error, DD_TRUNCATED, "mlp: the checkpoint ends inside its layer widths");
	}
	if (optimizer >= (uint32_t)MLP_OPTIMIZER_COUNT)
	{
		return mlp_checkpoint_refuse(error, DD_MALFORMED, "mlp: the checkpoint names an optimizer this build lacks");
	}

	memset(&shape, 0, sizeof shape);
	for (uint32_t l = 0; l < layers; ++l)
	{
		if (!mlp_shape_add_layer(&shape, &previous, dd_read_u32le(&r)))
		{
			return mlp_checkpoint_refuse(error, DD_MALFORMED, "mlp: a layer width in the checkpoint is 0 or too large");
		}
	}
	shape.adam = optimizer == (uint32_t)MLP_ADAM;
	expected = mlp_checkpoint_file_size(layers, shape.count, shape.adam);
	if (expected == 0)
	{
		return mlp_checkpoint_refuse(error, DD_MALFORMED, "mlp: the checkpoint describes a network too large to hold");
	}
	if (bytes.len < expected)
	{
		return mlp_checkpoint_refuse(error, DD_TRUNCATED, "mlp: the checkpoint ends before its parameters do");
	}
	if (bytes.len > expected)
	{
		return mlp_checkpoint_refuse(error, DD_MALFORMED, "mlp: the checkpoint has bytes after its CRC");
	}

	body = bytes.len - MLP_CHECKPOINT_CRC_BYTES;
	crc = dd_reader_make(bytes);
	dd_read_seek(&crc, body);
	if (mlp_checkpoint_crc32(mlp_view_u8_sub(bytes, 0, body)) != dd_read_u32le(&crc))
	{
		return mlp_checkpoint_refuse(error, DD_MALFORMED, "mlp: the checkpoint's CRC does not match its bytes");
	}
	if (hidden >= (uint32_t)MLP_ACTIVATION_COUNT || output >= (uint32_t)MLP_ACTIVATION_COUNT)
	{
		return mlp_checkpoint_refuse(error, DD_MALFORMED, "mlp: the checkpoint names an activation this build lacks");
	}
	if (!mlp_settings_valid(head->learning_rate, head->beta1, head->beta2, head->epsilon, head->gradient_clip,
	                        head->momentum) ||
	    !(head->beta1_power >= 0.0f && head->beta1_power <= 1.0f && head->beta2_power >= 0.0f &&
	      head->beta2_power <= 1.0f))
	{
		return mlp_checkpoint_refuse(error, DD_MALFORMED, "mlp: the checkpoint's optimizer settings are out of range");
	}
	/* The parameters, then the first moments, then Adam's second moments: all finite, the second never negative, so
	 * a model saved with a poisoned state does not come back to train on it. */
	for (size_t v = 0; v < (shape.adam ? 3u : 2u); ++v)
	{
		for (size_t k = 0; k < shape.count; ++k)
		{
			const float x = mlp_read_f32(&r);
			if (!isfinite(x) || (v == 2 && x < 0.0f))
			{
				return mlp_checkpoint_refuse(error, DD_MALFORMED,
				                             v == 0 ? "mlp: a parameter in the checkpoint is not finite"
				                                    : "mlp: the checkpoint's optimizer state is not finite");
			}
		}
	}

	head->shape = shape;
	head->hidden = (mlp_activation)hidden;
	head->output = (mlp_activation)output;
	return DD_OK;
}

void mlp_checkpoint_fill(mlp_model* model, dd_view_u8 bytes, const mlp_checkpoint_head* head)
{
	model->hidden = head->hidden;
	model->output = head->output;
	model->optimizer = head->shape.adam ? MLP_ADAM : MLP_SGD;
	model->learning_rate = head->learning_rate;
	model->beta1 = head->beta1;
	model->beta2 = head->beta2;
	model->epsilon = head->epsilon;
	model->gradient_clip = head->gradient_clip;
	model->momentum = head->momentum;
	model->steps = head->steps;
	model->beta1_power = head->beta1_power;
	model->beta2_power = head->beta2_power;

	dd_reader r = dd_reader_make(bytes);
	dd_read_seek(&r, MLP_CHECKPOINT_HEADER_BYTES);
	const dd_slice_i32 widths = mlp_model_widths_mut(model);
	for (size_t l = 0; l < model->layer_count; ++l)
	{
		widths.p[l] = (int32_t)dd_read_u32le(&r);
	}
	mlp_model_layout(model);
	const dd_slice_f32 parameters = mlp_model_floats(model, model->parameters);
	for (size_t k = 0; k < parameters.len; ++k)
	{
		parameters.p[k] = mlp_read_f32(&r);
	}
	const dd_slice_f32 first = mlp_model_floats(model, model->first_moment);
	for (size_t k = 0; k < first.len; ++k)
	{
		first.p[k] = mlp_read_f32(&r);
	}
	const dd_slice_f32 second = mlp_model_floats(model, model->second_moment);
	for (size_t k = 0; k < second.len; ++k)
	{
		second.p[k] = mlp_read_f32(&r);
	}
	MLP_CHECK(!r.failed && dd_reader_left(&r) == MLP_CHECKPOINT_CRC_BYTES);
}
