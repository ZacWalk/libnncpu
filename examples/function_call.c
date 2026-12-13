/* function_call.c — a function-calling round trip with FunctionGemma, in
 * plain C.
 *
 *   llmcpu-function-call functiongemma-270m-it-q8_0.gguf "What's the weather in Tokyo?"
 *
 * Declares one function in the system prompt (FunctionGemma's developer
 * turn), lets the model call it, hands back a made-up result in the same
 * turn, and lets the model answer in words. Everything it uses is in llmcpu.h.
 */

#include "llmcpu.h"

#include <stdio.h>
#include <string.h>

static const char k_declarations[] =
	"You are a model that can do function calling with the following functions"
	"<start_function_declaration>declaration:get_current_weather{description:<escape>Gets the current weather "
	"in a given location.<escape>,parameters:{properties:{location:{description:<escape>The city and state, "
	"e.g. \"San Francisco, CA\" or \"Tokyo, JP\"<escape>,type:<escape>STRING<escape>}},"
	"required:[<escape>location<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>";

/* The reply so far, to look for a call in. */
typedef struct
{
	char text[4096];
	size_t length;
} reply;

static bool collect(const char* text, size_t length, void* user)
{
	reply* r = (reply*)user;
	if (r->length + length < sizeof(r->text))
	{
		memcpy(r->text + r->length, text, length);
		r->length += length;
		r->text[r->length] = '\0';
	}
	return true;
}

int main(int argc, char** argv)
{
	llmcpu_model* model = NULL;
	llmcpu_session* session = NULL;
	llmcpu_session_params sp;
	llmcpu_generate_params gen;
	llmcpu_token tokens[256];
	reply r;
	int32_t n;
	int rc = 1;
	/* What the function returned, in FunctionGemma's syntax. */
	const char* result = "response:get_current_weather{temperature:15,weather:<escape>sunny<escape>}"
						 "<end_function_response>";

	if (argc < 3)
	{
		fprintf(stderr, "usage: %s FUNCTIONGEMMA.gguf \"question\"\n", argv[0]);
		return 2;
	}
	if (llmcpu_model_load(argv[1], NULL, &model) != LLMCPU_OK)
	{
		fprintf(stderr, "cannot load %s: %s\n", argv[1], llmcpu_last_error());
		return 1;
	}
	sp = llmcpu_session_default_params();
	sp.system_prompt = k_declarations;
	if (llmcpu_session_create(model, &sp, &session) != LLMCPU_OK) goto failed;

	gen = llmcpu_generate_default_params();
	gen.sampler.temperature = 0.0f; /* greedy, so the run is repeatable */
	gen.on_text = collect;
	gen.user = &r;

	r.length = 0;
	r.text[0] = '\0';
	if (llmcpu_session_chat(session, argv[2], &gen, NULL) != LLMCPU_OK) goto failed;
	printf("model:    %s\n", r.text);
	if (!strstr(r.text, "<start_function_call>call:get_current_weather"))
	{
		printf("(the model answered without calling the function)\n");
		rc = 0;
		goto done;
	}

	/* Generation stopped where the function's response belongs. Run the
	 * function (here, pretend) and continue the same turn with its result. */
	printf("function: %s\n", result);
	n = llmcpu_tokenize(model, result, strlen(result), false, tokens, 256);
	if (n < 0 || n > 256) goto failed;
	r.length = 0;
	r.text[0] = '\0';
	if (llmcpu_session_generate(session, tokens, n, &gen, NULL) != LLMCPU_OK) goto failed;
	printf("model:    %s\n", r.text);
	rc = 0;
	goto done;

failed:
	fprintf(stderr, "error: %s\n", llmcpu_last_error());
done:
	llmcpu_session_free(session);
	llmcpu_model_free(model);
	return rc;
}
