/* main.c - the Fashion-MNIST classifier on mlp's C API. A multilayer perceptron of sigmoid units, with a softmax over
 * its ten linear outputs and a cross-entropy loss, learns from 60,000 pictures by mini-batch gradient descent with
 * momentum, its learning rate decaying after every epoch, and is scored on the 10,000 it has not seen.
 * docs/design.md#the-fashion-mnist-example lists its options and their defaults. */

#include "dataset.h"

#include "example_host.h"
#include "mlp.h"

#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <string.h>

enum
{
	FASHION_CLASSES = 10,
	FASHION_MAX_HIDDEN = 32,        /* the most hidden layers --hidden takes */
	FASHION_EVALUATION_CHUNK = 256, /* test pictures per forward pass */
	FASHION_SHAPE_TEXT = 512        /* the bytes of the network's description */
};

static const float fashion_pixel_max = 255.0f;

typedef struct fashion_options
{
	const char* train;
	const char* test;
	int32_t hidden[FASHION_MAX_HIDDEN];
	size_t hidden_count;
	float learning_rate;
	float learning_rate_decay; /* multiplies the learning rate after every epoch */
	float momentum;
	int32_t batch;
	int32_t epochs;
	uint32_t seed; /* 0 draws one */
} fashion_options;

static fashion_options fashion_default_options(void)
{
	fashion_options o;
	memset(&o, 0, sizeof o);
	o.train = "data/fashion-mnist_train.csv";
	o.test = "data/fashion-mnist_test.csv";
	o.hidden[0] = 100;
	o.hidden[1] = 50;
	o.hidden_count = 2;
	o.learning_rate = 0.08f;
	o.learning_rate_decay = 0.90f;
	o.momentum = 0.9f;
	o.batch = 16;
	o.epochs = 30;
	o.seed = 0;
	return o;
}

static void usage(void)
{
	(void)fputs("usage: fashion_mnist [--train FILE] [--test FILE] [--hidden N,N,...] [--lr X] [--lr-decay X]\n"
	            "                     [--momentum X] [--batch N] [--epochs N] [--seed N]\n"
	            "Defaults: data/fashion-mnist_train.csv and _test.csv, --hidden 100,50, --lr 0.08,\n"
	            "--lr-decay 0.9, --momentum 0.9, --batch 16, --epochs 30, --seed 0 (a new one each run).\n",
	            stderr);
}

/* A decimal integer from lo to hi, with an optional sign, and nothing else, from text up to end. */
static bool parse_whole(const char* text, const char* end, int64_t lo, int64_t hi, int64_t* value)
{
	bool negative = false;
	int64_t v = 0;
	if (text < end && (*text == '-' || *text == '+'))
	{
		negative = *text == '-';
		++text;
	}
	if (text == end)
	{
		return false;
	}
	for (; text < end; ++text)
	{
		const int64_t digit = (int64_t)(*text - '0');
		if (digit < 0 || digit > 9 || v > (INT64_MAX - digit) / 10)
		{
			return false;
		}
		v = v * 10 + digit;
	}
	v = negative ? -v : v;
	if (v < lo || v > hi)
	{
		return false;
	}
	*value = v;
	return true;
}

static bool parse_int(const char* text, int64_t lo, int64_t hi, int64_t* value)
{
	return parse_whole(text, text + strlen(text), lo, hi, value);
}

/* A finite decimal number - digits, an optional fraction and an optional exponent - as the nearest float, near enough
 * for an option. */
static bool parse_float(const char* text, float* value)
{
	double mantissa = 0.0;
	int64_t exponent = 0;
	int64_t written = 0;
	bool negative = false;
	bool digits = false;
	double v;
	if (*text == '-' || *text == '+')
	{
		negative = *text == '-';
		++text;
	}
	for (; *text >= '0' && *text <= '9'; ++text)
	{
		mantissa = mantissa * 10.0 + (double)(*text - '0');
		digits = true;
	}
	if (*text == '.')
	{
		for (++text; *text >= '0' && *text <= '9'; ++text)
		{
			mantissa = mantissa * 10.0 + (double)(*text - '0');
			--exponent;
			digits = true;
		}
	}
	if (digits && (*text == 'e' || *text == 'E'))
	{
		const char* start = ++text;
		while (*text != '\0')
		{
			++text;
		}
		if (!parse_whole(start, text, -400, 400, &written))
		{
			return false;
		}
		exponent += written;
	}
	if (!digits || *text != '\0')
	{
		return false;
	}
	v = exponent < 0 ? mantissa / pow(10.0, (double)-exponent) : mantissa * pow(10.0, (double)exponent);
	v = negative ? -v : v;
	if (!(fabs(v) <= (double)FLT_MAX))
	{
		return false;
	}
	*value = (float)v;
	return true;
}

/* Widths separated by commas, each any integer: the library judges them. */
static bool parse_widths(const char* text, fashion_options* o)
{
	const char* start = text;
	o->hidden_count = 0;
	for (;;)
	{
		const char* end = start;
		int64_t width = 0;
		while (*end != '\0' && *end != ',')
		{
			++end;
		}
		if (o->hidden_count == FASHION_MAX_HIDDEN || !parse_whole(start, end, INT32_MIN, INT32_MAX, &width))
		{
			return false;
		}
		o->hidden[o->hidden_count++] = (int32_t)width;
		if (*end == '\0')
		{
			return true;
		}
		start = end + 1;
	}
}

static bool parse_option(const char* flag, const char* value, fashion_options* o, bool* known)
{
	int64_t number = 0;
	*known = true;
	if (strcmp(flag, "--train") == 0)
	{
		o->train = value;
		return true;
	}
	if (strcmp(flag, "--test") == 0)
	{
		o->test = value;
		return true;
	}
	if (strcmp(flag, "--hidden") == 0)
	{
		return parse_widths(value, o);
	}
	if (strcmp(flag, "--lr") == 0)
	{
		return parse_float(value, &o->learning_rate);
	}
	if (strcmp(flag, "--lr-decay") == 0)
	{
		return parse_float(value, &o->learning_rate_decay);
	}
	if (strcmp(flag, "--momentum") == 0)
	{
		return parse_float(value, &o->momentum);
	}
	if (strcmp(flag, "--batch") == 0 || strcmp(flag, "--epochs") == 0)
	{
		if (!parse_int(value, 1, INT32_MAX, &number))
		{
			return false;
		}
		*(strcmp(flag, "--batch") == 0 ? &o->batch : &o->epochs) = (int32_t)number;
		return true;
	}
	if (strcmp(flag, "--seed") == 0)
	{
		if (!parse_int(value, 0, UINT32_MAX, &number))
		{
			return false;
		}
		o->seed = (uint32_t)number;
		return true;
	}
	*known = false;
	return false;
}

static bool parse(int argc, char** argv, fashion_options* o)
{
	for (int i = 1; i < argc; i += 2)
	{
		bool known = true;
		if (i + 1 >= argc)
		{
			(void)fprintf(stderr, "error: %s needs a value\n", argv[i]);
			return false;
		}
		if (!parse_option(argv[i], argv[i + 1], o, &known))
		{
			if (known)
			{
				(void)fprintf(stderr, "error: %s %s is not valid\n", argv[i], argv[i + 1]);
			}
			else
			{
				(void)fprintf(stderr, "error: unknown option %s\n", argv[i]);
			}
			return false;
		}
	}
	return true;
}

/* splitmix64, for the order the pictures are shown in: the same on every platform for a given seed. */
static uint64_t shuffler_next(uint64_t* state)
{
	uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
	z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
	z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
	return z ^ (z >> 31);
}

static void shuffle(uint64_t* state, size_t* order, size_t count)
{
	for (size_t i = count; i > 1; --i)
	{
		const size_t j = (size_t)(shuffler_next(state) % (uint64_t)i);
		const size_t swap = order[i - 1];
		order[i - 1] = order[j];
		order[j] = swap;
	}
}

typedef struct fashion_score
{
	double loss;
	size_t correct;
} fashion_score;

/* Turns one sample's ten logits into the softmax, shifted by the largest for stability; adds its cross-entropy and
 * whether the likeliest class is the label to s. The probabilities minus the one-hot label are the loss's gradient
 * with respect to the logits, which the linear output layer passes straight back. */
static void softmax_cross_entropy(float* row, int32_t label, fashion_score* s)
{
	size_t guess = 0;
	float shift;
	float total = 0.0f;
	for (size_t k = 1; k < FASHION_CLASSES; ++k)
	{
		if (row[k] > row[guess])
		{
			guess = k;
		}
	}
	shift = row[guess];
	for (size_t k = 0; k < FASHION_CLASSES; ++k)
	{
		row[k] = expf(row[k] - shift);
		total += row[k];
	}
	for (size_t k = 0; k < FASHION_CLASSES; ++k)
	{
		row[k] /= total;
	}
	s->loss -= (double)logf(fmaxf(row[label], FLT_MIN));
	if (guess == (size_t)label)
	{
		s->correct += 1;
	}
}

static bool check(dd_status status, const dd_error* error, const char* what)
{
	if (status == DD_OK)
	{
		return true;
	}
	example_print_error(what, status, error);
	return false;
}

/* The training run's buffers, from the allocator: a batch in and out, and the order of the pictures. */
typedef struct fashion_buffers
{
	dd_slice_f32 inputs;
	dd_slice_f32 outputs;
	dd_slice_f32 scores;
	size_t* order;
	size_t order_count;
} fashion_buffers;

static void buffers_free(fashion_buffers* b, const dd_allocator* alloc)
{
	dd_free(alloc, b->inputs.p, b->inputs.len * sizeof(float));
	dd_free(alloc, b->outputs.p, b->outputs.len * sizeof(float));
	dd_free(alloc, b->scores.p, b->scores.len * sizeof(float));
	dd_free(alloc, b->order, b->order_count * sizeof(size_t));
	memset(b, 0, sizeof *b);
}

static bool buffers_make(size_t batch, size_t width, size_t samples, const dd_allocator* alloc, fashion_buffers* b)
{
	memset(b, 0, sizeof *b);
	b->inputs.len = batch * width;
	b->outputs.len = batch * FASHION_CLASSES;
	b->scores.len = (size_t)FASHION_EVALUATION_CHUNK * FASHION_CLASSES;
	b->order_count = samples;
	b->inputs.p = (float*)dd_alloc(alloc, b->inputs.len * sizeof(float));
	b->outputs.p = (float*)dd_alloc(alloc, b->outputs.len * sizeof(float));
	b->scores.p = (float*)dd_alloc(alloc, b->scores.len * sizeof(float));
	b->order = (size_t*)dd_alloc(alloc, samples * sizeof(size_t));
	if (b->inputs.p == NULL || b->outputs.p == NULL || b->scores.p == NULL || b->order == NULL)
	{
		(void)fprintf(stderr, "error: no memory for the training buffers\n");
		buffers_free(b, alloc);
		return false;
	}
	for (size_t i = 0; i < samples; ++i)
	{
		b->order[i] = i;
	}
	return true;
}

/* One epoch: every training picture once, in a new order, a step per batch. */
static bool train_epoch(mlp_model* model, const fashion_dataset* train, const fashion_options* o, uint64_t* order_state,
                        fashion_buffers* b, fashion_score* s)
{
	const size_t batch = (size_t)o->batch;
	const size_t width = train->features;
	dd_error error;
	memset(&error, 0, sizeof error);
	shuffle(order_state, b->order, b->order_count);
	for (size_t first = 0; first < b->order_count; first += batch)
	{
		const size_t count = batch < b->order_count - first ? batch : b->order_count - first;
		const dd_view_f32 inputs = {b->inputs.p, count * width};
		const dd_slice_f32 outputs = {b->outputs.p, count * FASHION_CLASSES};
		for (size_t k = 0; k < count; ++k)
		{
			const dd_view_f32 row = fashion_dataset_rows(train, b->order[first + k], 1);
			memcpy(b->inputs.p + k * width, row.p, width * sizeof(float));
		}
		if (!check(mlp_forward(model, inputs, outputs, &error), &error, "forward pass"))
		{
			return false;
		}
		for (size_t k = 0; k < count; ++k)
		{
			const int32_t label = train->labels.p[b->order[first + k]];
			softmax_cross_entropy(b->outputs.p + k * FASHION_CLASSES, label, s);
			b->outputs.p[k * FASHION_CLASSES + (size_t)label] -= 1.0f;
		}
		if (!check(mlp_backward(model, (dd_view_f32){outputs.p, outputs.len}, &error), &error, "backward pass") ||
		    !check(mlp_step(model, &error), &error, "step"))
		{
			return false;
		}
	}
	if (o->learning_rate_decay != 1.0f)
	{
		return check(mlp_scale_learning_rate(model, o->learning_rate_decay), &error, "learning rate decay");
	}
	return true;
}

static bool evaluate(mlp_model* model, const fashion_dataset* test, fashion_buffers* b, fashion_score* s)
{
	dd_error error;
	memset(&error, 0, sizeof error);
	for (size_t first = 0; first < test->samples; first += FASHION_EVALUATION_CHUNK)
	{
		const size_t left = test->samples - first;
		const size_t count = left < FASHION_EVALUATION_CHUNK ? left : FASHION_EVALUATION_CHUNK;
		const dd_slice_f32 scores = {b->scores.p, count * FASHION_CLASSES};
		if (!check(mlp_forward(model, fashion_dataset_rows(test, first, count), scores, &error), &error,
		           "forward pass"))
		{
			return false;
		}
		for (size_t k = 0; k < count; ++k)
		{
			softmax_cross_entropy(b->scores.p + k * FASHION_CLASSES, test->labels.p[first + k], s);
		}
	}
	return true;
}

/* Trains and scores the network, with its buffers. */
static int run_model(mlp_model* model, const fashion_dataset* train, const fashion_dataset* test,
                     const fashion_options* o, uint32_t seed, const dd_allocator* alloc)
{
	fashion_buffers b;
	fashion_score evaluation = {0.0, 0};
	uint64_t order_state = seed;
	bool ok = true;
	if (!buffers_make((size_t)o->batch, train->features, train->samples, alloc, &b))
	{
		return 1;
	}
	for (int32_t epoch = 1; ok && epoch <= o->epochs; ++epoch)
	{
		fashion_score s = {0.0, 0};
		ok = train_epoch(model, train, o, &order_state, &b, &s);
		(void)printf("[EPOCH %4" PRId32 "] [LOSS %.5f] [ACCURACY %6zu out of %zu]\n", epoch,
		             s.loss / (double)train->samples, s.correct, train->samples);
	}
	ok = ok && evaluate(model, test, &b, &evaluation);
	buffers_free(&b, alloc);
	if (!ok)
	{
		return 1;
	}
	(void)printf("\n[EVALUATION] [LOSS %.5f] [ACCURACY %6zu out of %zu]\n", evaluation.loss / (double)test->samples,
	             evaluation.correct, test->samples);
	return 0;
}

/* Builds the network for the datasets, then trains and scores it. */
static int run(const fashion_dataset* train, const fashion_dataset* test, const fashion_options* o,
               const dd_allocator* alloc)
{
	int32_t layers[FASHION_MAX_HIDDEN + 2];
	size_t layer_count = 0;
	char shape[FASHION_SHAPE_TEXT];
	size_t shape_len = 0;
	mlp_config config = mlp_default_config();
	mlp_model* model = NULL;
	dd_error error;
	uint32_t seed = o->seed;
	int rc;
	memset(&error, 0, sizeof error);
	layers[layer_count++] = (int32_t)train->features;
	for (size_t i = 0; i < o->hidden_count; ++i)
	{
		layers[layer_count++] = o->hidden[i];
	}
	layers[layer_count++] = FASHION_CLASSES;
	/* mlp takes seed 0 as an ordinary seed; here 0 draws one, for the weights and the order of the pictures alike. */
	if (seed == 0)
	{
		uint64_t state = example_monotonic_ns(NULL);
		seed = (uint32_t)shuffler_next(&state);
	}
	config.layers.p = layers;
	config.layers.len = layer_count;
	config.hidden_activation = MLP_SIGMOID;
	config.output_activation = MLP_LINEAR;
	config.optimizer = MLP_SGD;
	config.learning_rate = o->learning_rate;
	config.momentum = o->momentum;
	config.seed = seed;
	/* The largest batch a forward pass takes: a training step, or an evaluation chunk when that is larger. */
	config.max_batch = (size_t)o->batch > FASHION_EVALUATION_CHUNK ? (size_t)o->batch : FASHION_EVALUATION_CHUNK;
	if (!check(mlp_model_create(&config, alloc, &model, &error), &error, "cannot build the network"))
	{
		return 1;
	}

	shape[0] = '\0';
	for (size_t i = 0; i < layer_count && shape_len < sizeof shape; ++i)
	{
		const int written = snprintf(shape + shape_len, sizeof shape - shape_len, "%s%" PRId32, i == 0 ? "" : " -> ",
		                             layers[i]);
		shape_len += written > 0 ? (size_t)written : 0;
	}
	(void)printf("\nNetwork  %s, sigmoid hidden units, softmax output: %zu parameters\n", shape,
	             mlp_parameter_count(model));
	(void)printf("Training %" PRId32 " epochs of %zu pictures in batches of %" PRId32
	             "; learning rate %g, times %g per epoch; momentum %g\n",
	             o->epochs, train->samples, o->batch, (double)o->learning_rate, (double)o->learning_rate_decay,
	             (double)o->momentum);
	rc = run_model(model, train, test, o, seed, alloc);
	mlp_model_destroy(model, alloc);
	return rc;
}

/* Loads both datasets and runs on them. */
static int run_on_files(const fashion_options* o, const dd_allocator* alloc)
{
	fashion_dataset train;
	fashion_dataset test;
	int rc = 1;
	if (!fashion_dataset_load(o->train, FASHION_CLASSES, fashion_pixel_max, alloc, &train))
	{
		return 1;
	}
	if (fashion_dataset_load(o->test, FASHION_CLASSES, fashion_pixel_max, alloc, &test))
	{
		if (train.features != test.features)
		{
			(void)fprintf(stderr, "error: the training pictures have %zu pixels and the test pictures %zu\n",
			              train.features, test.features);
		}
		else
		{
			rc = run(&train, &test, o, alloc);
		}
		fashion_dataset_free(&test, alloc);
	}
	fashion_dataset_free(&train, alloc);
	return rc;
}

int main(int argc, char** argv)
{
	fashion_options o = fashion_default_options();
	uint64_t start;
	int rc;
	if (argc == 2 && (strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0))
	{
		usage();
		return 0;
	}
	if (!parse(argc, argv, &o))
	{
		usage();
		return 2;
	}
	start = example_monotonic_ns(NULL);
	rc = run_on_files(&o, example_allocator());
	if (rc == 0)
	{
		(void)printf("\nTime taken: %.1f seconds\n", (double)(example_monotonic_ns(NULL) - start) / 1e9);
	}
	return rc;
}
