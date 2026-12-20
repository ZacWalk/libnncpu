/* minimal.c - the smallest complete libllmcpu program.
 *
 *   llmcpu-minimal MODEL.gguf "Why is the sky blue?"
 *
 * Makes the model of a GGUF file, sends one message in the model's own chat format, and streams the reply to stdout.
 * The library's API is llmcpu.h; example_llmcpu.h supplies the host it runs on.
 */

#include "example_llmcpu.h"

#include <inttypes.h>
#include <string.h>

static bool print_text(void* ctx, dd_string text)
{
	(void)ctx;
	example_write(stdout, text);
	(void)fflush(stdout);
	return true; /* false would stop the reply */
}

static int chat(const llmcpu_model* model, dd_arena* scratch, void* ctx)
{
	const char* message = (const char*)ctx;
	const dd_allocator* alloc = example_allocator();
	llmcpu_session_config config = llmcpu_session_default_config(model);
	llmcpu_generate_params gen = llmcpu_generate_default_params();
	llmcpu_session* session = NULL;
	llmcpu_generate_result result;
	dd_error error;
	dd_status st;
	memset(&error, 0, sizeof error);
	memset(&result, 0, sizeof result);
	st = llmcpu_session_create(&config, alloc, &session, &error);
	if (st != DD_OK)
	{
		example_print_error("cannot start a session", st, &error);
		return 1;
	}
	gen.on_text = print_text;
	st = llmcpu_session_chat(session, dd_string_cstr(message), &gen, scratch, &result, &error);
	(void)printf("\n");
	if (st == DD_OK)
	{
		const double rate = result.decode_ms > 0.0 ? 1000.0 * (double)result.n_generated / result.decode_ms : 0.0;
		(void)fprintf(stderr, "[%" PRId32 " tokens at %.1f tokens/s]\n", result.n_generated, rate);
	}
	else
	{
		example_print_error("the reply failed", st, &error);
	}
	llmcpu_session_destroy(session, alloc);
	return st == DD_OK ? 0 : 1;
}

int main(int argc, char** argv)
{
	if (argc < 3)
	{
		(void)fprintf(stderr, "usage: %s MODEL.gguf \"message\"\n", argv[0]);
		return 2;
	}
	return example_with_model(argv[1], chat, argv[2]);
}
