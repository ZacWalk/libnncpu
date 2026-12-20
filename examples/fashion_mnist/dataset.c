/* dataset.c - the CSV reader, over the file mapped whole: no locale, and no allocation per value. A trailing carriage
 * return is dropped, so a file with Windows line endings reads the same everywhere. */

#include "dataset.h"

#include "example_host.h"

#include <string.h>

/* A line's comma-separated tokens, one at a time. */
typedef struct fashion_cursor
{
	dd_string line;
	size_t at;
	bool done; /* the last token has been taken */
} fashion_cursor;

/* The line at *pos, without its line break, and *pos moved past it; false at the end of the bytes. */
static bool fashion_next_line(dd_view_u8 bytes, size_t* pos, dd_string* line)
{
	size_t end = *pos;
	size_t len;
	if (*pos >= bytes.len)
	{
		return false;
	}
	while (end < bytes.len && bytes.p[end] != '\n')
	{
		++end;
	}
	len = end - *pos;
	if (len != 0 && bytes.p[*pos + len - 1] == '\r')
	{
		--len;
	}
	*line = dd_string_make(bytes.p + *pos, len);
	*pos = end < bytes.len ? end + 1 : end;
	return true;
}

static bool fashion_next_token(fashion_cursor* c, dd_string* token)
{
	size_t end = c->at;
	if (c->done)
	{
		return false;
	}
	while (end < c->line.len && c->line.p[end] != ',')
	{
		++end;
	}
	*token = dd_string_make(c->line.len != 0 ? c->line.p + c->at : NULL, end - c->at);
	if (end < c->line.len)
	{
		c->at = end + 1;
	}
	else
	{
		c->done = true;
	}
	return true;
}

/* A decimal integer, with an optional minus sign, and nothing else. */
static bool fashion_parse_int(dd_string token, int32_t* value)
{
	size_t i = 0;
	bool negative = false;
	int64_t v = 0;
	if (token.len != 0 && token.p[0] == '-')
	{
		negative = true;
		i = 1;
	}
	if (i == token.len)
	{
		return false;
	}
	for (; i < token.len; ++i)
	{
		const uint8_t c = token.p[i];
		if (c < '0' || c > '9')
		{
			return false;
		}
		v = v * 10 + (int64_t)(c - '0');
		if (v > (int64_t)INT32_MAX + 1)
		{
			return false;
		}
	}
	v = negative ? -v : v;
	if (v < INT32_MIN || v > INT32_MAX)
	{
		return false;
	}
	*value = (int32_t)v;
	return true;
}

/* Grows the arrays to hold at least samples samples, at least doubling them; false when the allocator refuses. */
static bool fashion_reserve(fashion_dataset* d, size_t samples, const dd_allocator* alloc)
{
	size_t want = samples;
	size_t pixels;
	size_t pixel_bytes;
	size_t label_bytes;
	float* p;
	int32_t* l;
	if (samples <= d->labels.len)
	{
		return true;
	}
	if (want < 2 * d->labels.len)
	{
		want = 2 * d->labels.len;
	}
	if (!dd_mul_size(want, d->features, &pixels) || !dd_mul_size(pixels, sizeof(float), &pixel_bytes) ||
	    !dd_mul_size(want, sizeof(int32_t), &label_bytes))
	{
		return false;
	}
	p = (float*)dd_alloc(alloc, pixel_bytes);
	l = (int32_t*)dd_alloc(alloc, label_bytes);
	if (p == NULL || l == NULL)
	{
		dd_free(alloc, p, pixel_bytes);
		dd_free(alloc, l, label_bytes);
		return false;
	}
	if (d->samples != 0)
	{
		memcpy(p, d->pixels.p, d->samples * d->features * sizeof(float));
		memcpy(l, d->labels.p, d->samples * sizeof(int32_t));
	}
	dd_free(alloc, d->pixels.p, d->pixels.len * sizeof(float));
	dd_free(alloc, d->labels.p, d->labels.len * sizeof(int32_t));
	d->pixels.p = p;
	d->pixels.len = pixels;
	d->labels.p = l;
	d->labels.len = want;
	return true;
}

/* One data row into the next sample: false when it does not parse, or has another number of pixels. */
static bool fashion_parse_row(fashion_dataset* d, dd_string line, int32_t classes, float scale)
{
	fashion_cursor c;
	dd_string token;
	int32_t label = 0;
	int32_t pixel = 0;
	size_t count = 0;
	float* row = d->pixels.p + d->samples * d->features;
	c.line = line;
	c.at = 0;
	c.done = false;
	if (!fashion_next_token(&c, &token) || !fashion_parse_int(token, &label) || label < 0 || label >= classes)
	{
		return false;
	}
	while (count <= d->features && fashion_next_token(&c, &token) && fashion_parse_int(token, &pixel))
	{
		if (count < d->features)
		{
			row[count] = (float)pixel * scale;
		}
		++count;
	}
	if (count != d->features || !c.done)
	{
		return false;
	}
	d->labels.p[d->samples] = label;
	d->samples += 1;
	return true;
}

static bool fashion_parse(dd_view_u8 bytes, const char* path, int32_t classes, float pixel_max,
                          const dd_allocator* alloc, fashion_dataset* out)
{
	const float scale = 1.0f / pixel_max;
	size_t pos = 0;
	size_t skipped = 0;
	dd_string line;
	bool header;
	if (!fashion_next_line(bytes, &pos, &line))
	{
		(void)fprintf(stderr, "error: %s is empty\n", path);
		return false;
	}
	for (size_t i = 0; i < line.len; ++i)
	{
		out->features += line.p[i] == ',' ? 1u : 0u; /* every column but the label */
	}
	if (out->features == 0)
	{
		(void)fprintf(stderr, "error: %s is not a CSV of a label and pixels\n", path);
		return false;
	}
	/* A header row names its columns; a data row starts with a number. */
	header = line.len == 0 || line.p[0] < '0' || line.p[0] > '9';
	if (header && !fashion_next_line(bytes, &pos, &line))
	{
		(void)fprintf(stderr, "error: %s has no rows\n", path);
		return false;
	}
	/* Room for every row, judged from the file's size and the first row's length. */
	if (!fashion_reserve(out, bytes.len / (line.len + 1) + 1, alloc))
	{
		(void)fprintf(stderr, "error: no memory for the pictures of %s\n", path);
		return false;
	}
	do
	{
		if (line.len == 0)
		{
			continue;
		}
		if (!fashion_reserve(out, out->samples + 1, alloc))
		{
			(void)fprintf(stderr, "error: no memory for the pictures of %s\n", path);
			return false;
		}
		if (!fashion_parse_row(out, line, classes, scale))
		{
			++skipped;
		}
	} while (fashion_next_line(bytes, &pos, &line));

	if (skipped > 0)
	{
		(void)fprintf(stderr, "warning: skipped %zu malformed rows of %s\n", skipped, path);
	}
	if (out->samples == 0)
	{
		(void)fprintf(stderr, "error: %s holds no sample\n", path);
		return false;
	}
	return true;
}

bool fashion_dataset_load(const char* path, int32_t classes, float pixel_max, const dd_allocator* alloc,
                          fashion_dataset* out)
{
	example_mapping mapping;
	bool ok;
	memset(out, 0, sizeof *out);
	if (!example_map(path, &mapping))
	{
		return false;
	}
	(void)printf("Loading %s\n", path);
	ok = fashion_parse(mapping.bytes, path, classes, pixel_max, alloc, out);
	example_unmap(&mapping);
	if (!ok)
	{
		fashion_dataset_free(out, alloc);
	}
	return ok;
}

void fashion_dataset_free(fashion_dataset* dataset, const dd_allocator* alloc)
{
	dd_free(alloc, dataset->pixels.p, dataset->pixels.len * sizeof(float));
	dd_free(alloc, dataset->labels.p, dataset->labels.len * sizeof(int32_t));
	memset(dataset, 0, sizeof *dataset);
}

dd_view_f32 fashion_dataset_rows(const fashion_dataset* dataset, size_t first, size_t count)
{
	dd_view_f32 v;
	v.p = dataset->pixels.p + first * dataset->features;
	v.len = count * dataset->features;
	return v;
}
