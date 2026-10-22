/* minimal.c — the smallest complete libllmcpu program, in plain C.
 *
 *   llmcpu-minimal MODEL.gguf "Why is the sky blue?"
 *
 * Loads a model, sends one message in the model's own chat format, and
 * streams the reply to stdout. Everything it uses is in llmcpu.h.
 */

#include "llmcpu.h"

#include <stdio.h>

static bool print_text(const char* text, size_t length, void* user)
{
	(void)user;
	fwrite(text, 1, length, stdout);
	fflush(stdout);
	return true; /* returning false would stop the reply */
}

int main(int argc, char** argv)
{
	llmcpu_model* model = NULL;
	llmcpu_session* session = NULL;
	llmcpu_generate_params gen;
	llmcpu_generate_result result;
	llmcpu_status status;

	if (argc < 3)
	{
		fprintf(stderr, "usage: %s MODEL.gguf \"message\"\n", argv[0]);
		return 2;
	}
	if (!llmcpu_cpu_supported())
	{
		fprintf(stderr, "this CPU lacks AVX2 and FMA, which llmcpu needs\n");
		return 1;
	}

	/* NULL params: the defaults (8-bit weights, no progress callback). */
	if (llmcpu_model_load(argv[1], NULL, &model) != LLMCPU_OK)
	{
		fprintf(stderr, "cannot load %s: %s\n", argv[1], llmcpu_last_error());
		return 1;
	}
	if (llmcpu_session_create(model, NULL, &session) != LLMCPU_OK)
	{
		fprintf(stderr, "cannot start a session: %s\n", llmcpu_last_error());
		llmcpu_model_free(model);
		return 1;
	}

	gen = llmcpu_generate_default_params();
	gen.on_text = print_text;
	status = llmcpu_session_chat(session, argv[2], &gen, &result);
	printf("\n");
	if (status == LLMCPU_OK)
		fprintf(stderr, "[%d tokens at %.1f tokens/s]\n", result.n_generated,
		        result.decode_ms > 0 ? 1000.0 * result.n_generated / result.decode_ms : 0.0);
	else
		fprintf(stderr, "error: %s\n", llmcpu_last_error());

	llmcpu_session_free(session);
	llmcpu_model_free(model);
	return status == LLMCPU_OK ? 0 : 1;
}
