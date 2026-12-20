/* llmcpu_api_tests.c - the public API's plain calls: the CPU check, the defaults, the refusals of what a call cannot
 * take, the profile's bounded report, and the UTF-8 streaming every text callback relies on. */

#include "llmcpu_tests.h"

#include "llmcpu_test_support.h"

#include "session.h"

#include <string.h>

static void test_cpu_has_avx2_fma(dd_test* t)
{
	const llmcpu_cpu_features f = llmcpu_cpu_detect();
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	DD_EXPECT(t, f.avx2 && f.fma && f.f16c && llmcpu_cpu_supported());
	DD_EXPECT_STR(t, "0.4.0", llmcpu_version());
}

static void test_api_defaults(dd_test* t)
{
	const llmcpu_model_config model = llmcpu_model_default_config();
	const llmcpu_session_config session = llmcpu_session_default_config(NULL);
	const llmcpu_sampler_params sampler = llmcpu_sampler_default_params();
	const llmcpu_generate_params generate = llmcpu_generate_default_params();
	DD_EXPECT(t, model.weights == LLMCPU_WEIGHTS_Q8_0 && model.progress == NULL && model.file.len == 0);
	DD_EXPECT(t, model.dispatch.run == NULL && model.host.exec_alloc == NULL && model.host.log == NULL);
	DD_EXPECT(t, session.model == NULL && session.n_ctx == 0 && session.seed == 0 && session.system_prompt.p == NULL);
	DD_EXPECT(t, session.draft_model == NULL && session.n_draft == 0 && session.kv_type == LLMCPU_KV_BF16);
	DD_EXPECT(t, !session.thinking && session.perf == NULL);
	DD_EXPECT(t,
	          sampler.temperature == 0.7f && sampler.top_k == 40 && sampler.top_p == 0.95f && sampler.min_p == 0.05f);
	DD_EXPECT(t, generate.max_tokens == 0 && generate.on_text == NULL && generate.on_thinking == NULL &&
	                 generate.ctx == NULL && generate.sampler.temperature == sampler.temperature);
}

static void test_api_rejects_invalid_handles(dd_test* t)
{
	llmcpu_model_config config = llmcpu_model_default_config();
	llmcpu_session_config session_config = llmcpu_session_default_config(NULL);
	llmcpu_model* model = NULL;
	llmcpu_session* session = NULL;
	llmcpu_token token = 7;
	llmcpu_token tokens[4];
	size_t count = 99;
	size_t size = 99;
	float out[4];
	dd_arena scratch;
	dd_error error;
	/* The calls that take a model or a session are AVX2 code. */
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	memset(&error, 0, sizeof error);
	llmcpu_test_arena(t, &scratch);

	/* Nowhere for the model: refused, saying why. No file: refused, and nothing made. */
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, llmcpu_model_create(&config, t->alloc, &scratch, NULL, &error));
	DD_EXPECT(t, error.status == DD_INVALID_ARGUMENT && error.text[0] != '\0');
	DD_EXPECT(t, llmcpu_model_create(&config, t->alloc, &scratch, &model, &error) != DD_OK && model == NULL);
	DD_EXPECT(t, llmcpu_model_size(&config, &scratch, &size, &error) != DD_OK && size == 99);
	DD_EXPECT(t, llmcpu_model_create(NULL, t->alloc, &scratch, &model, &error) != DD_OK && model == NULL);

	/* No model: every call refuses or answers nothing. */
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, llmcpu_session_create(&session_config, t->alloc, &session, &error));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, llmcpu_session_create(NULL, t->alloc, &session, &error));
	DD_EXPECT(t, session == NULL && llmcpu_session_size(&session_config, &size, &error) != DD_OK && size == 99);
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT,
	                 llmcpu_tokenize(NULL, (dd_string)DD_STR("a"), false, &scratch, (llmcpu_slice_token){tokens, 4},
	                                 &count, &error));
	DD_EXPECT(t, count == 99);
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT,
	                 llmcpu_embed(NULL, (dd_string)DD_STR("a"), &scratch, (dd_slice_f32){out, 4}, &error));
	DD_EXPECT(t, llmcpu_token_bos(NULL) == LLMCPU_TOKEN_NULL && llmcpu_token_eos(NULL) == LLMCPU_TOKEN_NULL);
	DD_EXPECT(t, !llmcpu_token_is_eog(NULL, 0) && llmcpu_token_piece(NULL, 0).len == 0 &&
	                 llmcpu_token_text(NULL, 0).len == 0);

	/* No session: likewise. */
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, llmcpu_session_eval(NULL, (llmcpu_view_token){tokens, 1}, &error));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, llmcpu_session_sample(NULL, NULL, &token, &error));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT,
	                 llmcpu_session_generate(NULL, (llmcpu_view_token){NULL, 0}, NULL, NULL, &error));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT,
	                 llmcpu_session_chat(NULL, (dd_string)DD_STR("hi"), NULL, &scratch, NULL, &error));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT,
	                 llmcpu_session_translate(NULL, (dd_string)DD_STR("hi"), (dd_string)DD_STR("en"),
	                                          (dd_string)DD_STR("de"), NULL, &scratch, NULL, &error));
	DD_EXPECT(t, token == 7 && llmcpu_session_logits(NULL).len == 0);
	DD_EXPECT(t, llmcpu_session_n_ctx(NULL) == 0 && llmcpu_session_n_past(NULL) == 0);
	llmcpu_session_cancel(NULL);
	llmcpu_session_reset(NULL);
	llmcpu_session_destroy(NULL, t->alloc);
	llmcpu_model_destroy(NULL, t->alloc);
	dd_arena_free(&scratch);
}

/* Consumes what llmcpu_utf8_take gives of pending, and checks it gave want_out and left want_rest (NULL: not
 * checked). out holds the three bytes a byte of pending may become, for the longest text passed: a dd_error's. */
static bool utf8_takes(const char* pending, bool final, const char* want_out, const char* want_rest)
{
	dd_error longest;
	uint8_t out[3 * sizeof longest.text];
	size_t out_len = 0;
	const size_t len = strlen(pending);
	const size_t used = llmcpu_utf8_take(dd_view_u8_make((const uint8_t*)pending, len), final,
	                                     dd_slice_u8_make(out, sizeof out), &out_len);
	return used <= len && out_len == strlen(want_out) && (out_len == 0 || memcmp(out, want_out, out_len) == 0) &&
	       (want_rest == NULL || strcmp(pending + used, want_rest) == 0);
}

/* Streamed text is valid UTF-8 in whole characters: a character split across tokens waits for the rest of it, and
 * bytes that cannot form one become U+FFFD, one per maximal invalid subpart. */
static void test_utf8_take(dd_test* t)
{
	static const char fffd[] = "\xEF\xBF\xBD";
	DD_EXPECT(t, utf8_takes("abc", false, "abc", ""));
	/* 中 (E4 B8 AD) in two pieces, and never finished. */
	DD_EXPECT(t, utf8_takes("a\xE4\xB8", false, "a", "\xE4\xB8"));
	DD_EXPECT(t, utf8_takes("\xE4\xB8\xAD", false, "\xE4\xB8\xAD", ""));
	DD_EXPECT(t, utf8_takes("\xE4\xB8", true, fffd, ""));
	/* 😀 (F0 9F 98 80) after its first byte. */
	DD_EXPECT(t, utf8_takes("\xF0", false, "", "\xF0"));
	DD_EXPECT(t, utf8_takes("\xF0\x9F\x98\x80", false, "\xF0\x9F\x98\x80", ""));
	/* A broken character is replaced as soon as the break shows. */
	DD_EXPECT(t, utf8_takes("\xE4\xB8"
	                        "a",
	                        false,
	                        "\xEF\xBF\xBD"
	                        "a",
	                        ""));
	/* Stray continuation and lead bytes; overlong, surrogate, past U+10FFFF. */
	DD_EXPECT(t, utf8_takes("\x80"
	                        "b\xFF",
	                        false,
	                        "\xEF\xBF\xBD"
	                        "b\xEF\xBF\xBD",
	                        NULL));
	DD_EXPECT(t, utf8_takes("\xC0\xAF", false, "\xEF\xBF\xBD\xEF\xBF\xBD", NULL));
	DD_EXPECT(t, utf8_takes("\xED\xA0\x80", false, "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD", NULL));
	DD_EXPECT(t, utf8_takes("\xF4\x90\x80\x80", false, "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD", NULL));
}

/* A dd_error's text is fixed-size: a message cut to fit ends between UTF-8 characters, never inside one. Each é is two
 * bytes, so the 255-byte cut falls inside one and the text stops before it. */
static void test_error_cuts_between_characters(dd_test* t)
{
	uint8_t message[3000];
	dd_error error;
	size_t cut;
	memset(&error, 0, sizeof error);
	for (size_t i = 0; i < sizeof message; i += 2)
	{
		message[i] = 0xC3;
		message[i + 1] = 0xA9;
	}
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT,
	                 dd_fail(&error, DD_INVALID_ARGUMENT, dd_string_make(message, sizeof message)));
	cut = strlen(error.text);
	DD_EXPECT_EQ_U64(t, 254, cut);
	DD_EXPECT(t, memcmp(error.text, message, cut) == 0 && utf8_takes(error.text, true, error.text, ""));
}

static bool contains(dd_view_u8 text, const char* word)
{
	const size_t n = strlen(word);
	for (size_t i = 0; n <= text.len && i <= text.len - n; ++i)
	{
		if (memcmp(text.p + i, word, n) == 0)
		{
			return true;
		}
	}
	return false;
}

/* The profile's report is bounded: into a buffer too small it writes nothing and says how much it needs; into one large
 * enough, the same text whatever the buffer's size. */
static void test_perf_report_bounded(dd_test* t)
{
	llmcpu_perf perf;
	uint8_t small[16];
	uint8_t big[8192];
	size_t need = 0;
	size_t len = 0;
	memset(&perf, 0, sizeof perf);
	memset(small, 0xAB, sizeof small);
	perf.phases[LLMCPU_PERF_ATTN_QKV].ns = UINT64_C(2000000);
	perf.phases[LLMCPU_PERF_ATTN_QKV].bytes = UINT64_C(1) << 20;
	perf.phases[LLMCPU_PERF_ATTN_QKV].calls = 4;
	perf.phases[LLMCPU_PERF_LM_HEAD].ns = UINT64_C(1000000);
	perf.phases[LLMCPU_PERF_LM_HEAD].calls = 4;
	DD_EXPECT_STATUS(t, DD_TOO_SMALL,
	                 llmcpu_perf_report(&perf, (dd_string)DD_STR("decode"), 4, dd_slice_u8_make(small, sizeof small),
	                                    &need));
	DD_EXPECT(t, need > sizeof small && small[0] == 0xAB && small[sizeof small - 1] == 0xAB);
	if (DD_EXPECT(t, need <= sizeof big))
	{
		DD_EXPECT_OK(t, llmcpu_perf_report(&perf, (dd_string)DD_STR("decode"), 4, dd_slice_u8_make(big, sizeof big),
		                                   &len));
		DD_EXPECT(t, len == need && contains(dd_view_u8_make(big, len), "decode"));
	}
}

static const dd_test_case llmcpu_api_cases[] = {
	{"cpu_has_avx2_fma", test_cpu_has_avx2_fma},
	{"api_defaults", test_api_defaults},
	{"api_rejects_invalid_handles", test_api_rejects_invalid_handles},
	{"error_cuts_between_characters", test_error_cuts_between_characters},
	{"utf8_take", test_utf8_take},
	{"perf_report_bounded", test_perf_report_bounded},
};

const dd_test_suite llmcpu_api_suite = {"llmcpu_api", llmcpu_api_cases,
                                        sizeof llmcpu_api_cases / sizeof llmcpu_api_cases[0]};
