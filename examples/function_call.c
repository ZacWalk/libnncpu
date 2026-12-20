/* function_call.c - a function-calling round trip with FunctionGemma.
 *
 *   llmcpu-function-call functiongemma-270m-it-q8_0.gguf "What's the weather in Tokyo?"
 *
 * Declares one function in the system prompt (FunctionGemma's developer turn), lets the model call it, hands back a
 * made-up result in the same turn, and lets the model answer in words. The library's API is llmcpu.h;
 * example_llmcpu.h supplies the host it runs on.
 */

#include "example_llmcpu.h"

#include <string.h>

static const char function_declarations[] =
	"You are a model that can do function calling with the following functions"
	"<start_function_declaration>declaration:get_current_weather{description:<escape>Gets the current weather "
	"in a given location.<escape>,parameters:{properties:{location:{description:<escape>The city and state, "
	"e.g. \"San Francisco, CA\" or \"Tokyo, JP\"<escape>,type:<escape>STRING<escape>}},"
	"required:[<escape>location<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>";

/* What the function returned, in FunctionGemma's syntax. */
static const char function_result[] = "response:get_current_weather{temperature:15,weather:<escape>sunny<escape>}"
									  "<end_function_response>";

enum
{
	FUNCTION_REPLY_BYTES = 4096,
	FUNCTION_RESPONSE_TOKENS = 256
};

/* The reply so far, to look for a call in. */
typedef struct function_reply
{
	char text[FUNCTION_REPLY_BYTES];
	size_t len;
} function_reply;

static bool collect(void* ctx, dd_string text)
{
	function_reply* r = (function_reply*)ctx;
	if (text.len != 0 && r->len + text.len < sizeof r->text)
	{
		memcpy(r->text + r->len, text.p, text.len);
		r->len += text.len;
		r->text[r->len] = '\0';
	}
	return true;
}

static void reply_clear(function_reply* r)
{
	r->len = 0;
	r->text[0] = '\0';
}

static int converse(llmcpu_session* session, const llmcpu_model* model, const char* question, dd_arena* scratch)
{
	llmcpu_generate_params gen = llmcpu_generate_default_params();
	llmcpu_token tokens[FUNCTION_RESPONSE_TOKENS];
	llmcpu_slice_token slice;
	llmcpu_view_token prompt;
	function_reply reply;
	size_t count = 0;
	dd_error error;
	dd_status st;
	memset(&error, 0, sizeof error);
	slice.p = tokens;
	slice.len = FUNCTION_RESPONSE_TOKENS;
	gen.sampler.temperature = 0.0f; /* greedy, so the run is repeatable */
	gen.on_text = collect;
	gen.ctx = &reply;

	reply_clear(&reply);
	st = llmcpu_session_chat(session, dd_string_cstr(question), &gen, scratch, NULL, &error);
	if (st != DD_OK)
	{
		example_print_error("the reply failed", st, &error);
		return 1;
	}
	(void)printf("model:    %s\n", reply.text);
	if (strstr(reply.text, "<start_function_call>call:get_current_weather") == NULL)
	{
		(void)printf("(the model answered without calling the function)\n");
		return 0;
	}

	/* Generation stopped where the function's response belongs. Run the function (here, pretend) and continue the
	 * same turn with its result. */
	(void)printf("function: %s\n", function_result);
	st = llmcpu_tokenize(model, dd_string_cstr(function_result), false, scratch, slice, &count, &error);
	if (st != DD_OK)
	{
		example_print_error("cannot tokenize the function's response", st, &error);
		return 1;
	}
	prompt.p = tokens;
	prompt.len = count;
	reply_clear(&reply);
	st = llmcpu_session_generate(session, prompt, &gen, NULL, &error);
	if (st != DD_OK)
	{
		example_print_error("the answer failed", st, &error);
		return 1;
	}
	(void)printf("model:    %s\n", reply.text);
	return 0;
}

static int call_function(const llmcpu_model* model, dd_arena* scratch, void* ctx)
{
	const dd_allocator* alloc = example_allocator();
	llmcpu_session_config config = llmcpu_session_default_config(model);
	llmcpu_session* session = NULL;
	dd_error error;
	dd_status st;
	int rc;
	memset(&error, 0, sizeof error);
	config.system_prompt = dd_string_make((const uint8_t*)function_declarations, sizeof function_declarations - 1);
	st = llmcpu_session_create(&config, alloc, &session, &error);
	if (st != DD_OK)
	{
		example_print_error("cannot start a session", st, &error);
		return 1;
	}
	rc = converse(session, model, (const char*)ctx, scratch);
	llmcpu_session_destroy(session, alloc);
	return rc;
}

int main(int argc, char** argv)
{
	if (argc < 3)
	{
		(void)fprintf(stderr, "usage: %s FUNCTIONGEMMA.gguf \"question\"\n", argv[0]);
		return 2;
	}
	return example_with_model(argv[1], call_function, argv[2]);
}
