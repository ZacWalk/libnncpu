/* dataset.h - Fashion-MNIST, or any data shaped like it, read from CSV: one row per picture, its label first and its
 * pixels after, under an optional header row. tools/fetch_fashion_mnist.py writes the real files. */

#ifndef FASHION_DATASET_H
#define FASHION_DATASET_H

#include "dd.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* The samples of one file: features pixels each, scaled into [0, 1], and a label each. Its two arrays are blocks from
 * the allocator it was loaded with, which fashion_dataset_free() gives back. */
typedef struct fashion_dataset
{
	size_t features;     /* pixels per sample */
	size_t samples;      /* samples held */
	dd_slice_f32 pixels; /* the block of pixels: samples * features of it in use */
	dd_slice_i32 labels; /* the block of labels: samples of it in use */
} fashion_dataset;

/* Reads the CSV at path into out, every pixel divided by pixel_max, its arrays from alloc. A row that does not parse,
 * or whose label is not below classes, is reported and skipped. False, with the reason on stderr, for a file that
 * cannot be read or holds no sample; out then holds nothing. */
bool fashion_dataset_load(const char* path, int32_t classes, float pixel_max, const dd_allocator* alloc,
                          fashion_dataset* out);

void fashion_dataset_free(fashion_dataset* dataset, const dd_allocator* alloc);

/* The pixels of count samples from first: a view into the dataset, valid while it is. */
dd_view_f32 fashion_dataset_rows(const fashion_dataset* dataset, size_t first, size_t count);

#endif
