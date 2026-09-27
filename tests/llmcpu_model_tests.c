/* llmcpu_model_tests.c - models and sessions made from synthetic GGUF files built in memory: the model's and the
 * session's size, init, create and destroy; every allocation refused in turn; the host's refusals, a file held off its
 * alignment and a cancelled load; tokens; generation, chat and the profile; a 4-bit model's matrices too wide for Q4
 * loaded as Q8_0; and the forward pass's own guarantees - a batch gives each token the bits single steps give it, a
 * sliding layer's ring the bits of a full buffer, and a recurrent model's saved state puts its sequence back exactly. */

#include "llmcpu_tests.h"

#include "llmcpu_test_support.h"

#include "atomic.h"
#include "model_forward.h"
#include "session.h"

#include <math.h>
#include <string.h>

enum
{
	TINY_EMBD = LLMCPU_TEST_TINY_EMBD,
	TINY_VOCAB = LLMCPU_TEST_TINY_VOCAB
};

/* Makes m's model with 8-bit weights; false, with the test failed and the reason noted, when it is refused. */
static bool make_model(dd_test* t, llmcpu_test_model* m)
{
	dd_error error;
	dd_status st;
	memset(&error, 0, sizeof error);
	st = llmcpu_test_model_make(m, LLMCPU_WEIGHTS_Q8_0, &error);
	if (!DD_EXPECT_OK(t, st))
	{
		dd_test_note(t, error.text);
		return false;
	}
	return true;
}

static llmcpu_view_token tokens_view(const llmcpu_token* p, size_t len)
{
	llmcpu_view_token v;
	v.p = p;
	v.len = len;
	return v;
}

/* Feeds tokens [from, to) in batches of up to batch; true when each call leaves the same final hidden states in both
 * caches, bit for bit. */
static bool forward_both(const llmcpu_model* m, llmcpu_model_kv_cache* a, llmcpu_model_kv_cache* b, int32_t from,
                         int32_t to, int32_t batch)
{
	llmcpu_token ids[16];
	for (int32_t p = from; p < to;)
	{
		const int32_t n = batch < to - p ? batch : to - p;
		for (int32_t i = 0; i < n; ++i)
		{
			ids[i] = llmcpu_test_tiny_token(p + i);
		}
		if (!llmcpu_test_forward(m, a, tokens_view(ids, (size_t)n), p) ||
		    !llmcpu_test_forward(m, b, tokens_view(ids, (size_t)n), p) ||
		    memcmp(a->sx.p, b->sx.p, (size_t)n * TINY_EMBD * sizeof(float)) != 0)
		{
			return false;
		}
		p += n;
	}
	return true;
}

/* ---- the model's instance ----------------------------------------------------------------------------------------- */

/* A model sized, then placed in the caller's block - one too small refused - and made from an allocator; each
 * destroyed, its kernels' region back with the host. */
static void test_model_size_init_create(dd_test* t)
{
	llmcpu_test_model m;
	llmcpu_model_config config = llmcpu_model_default_config();
	llmcpu_model* model = NULL;
	dd_slice_u8 block;
	size_t size = 0;
	dd_error error;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	memset(&error, 0, sizeof error);
	llmcpu_test_model_begin(t, &m, 1);
	llmcpu_test_gguf_tiny_qwen3(&m.file, 0);
	config.file = llmcpu_test_gguf_bytes(&m.file);
	config.weights = LLMCPU_WEIGHTS_BF16;
	config.host = llmcpu_test_host(&m.state);
	if (DD_EXPECT_OK(t, llmcpu_model_size(&config, &m.scratch, &size, &error)) && DD_EXPECT(t, size > 0))
	{
		block = llmcpu_test_bytes(t, size);
		if (block.len == size)
		{
			llmcpu_model_info info;
			DD_EXPECT_STATUS(t, DD_TOO_SMALL,
			                 llmcpu_model_init(dd_slice_u8_make(block.p, size / 2), &config, &m.scratch, &model,
			                                   &error));
			DD_EXPECT(t, model == NULL && m.state.regions == 0);
			if (DD_EXPECT_OK(t, llmcpu_model_init(block, &config, &m.scratch, &model, &error)))
			{
				DD_EXPECT(t, (const uint8_t*)(const void*)model >= block.p &&
				                 (const uint8_t*)(const void*)model < block.p + size);
				llmcpu_model_describe(model, &info);
				DD_EXPECT(t, info.block_bytes == size && info.file_bytes == config.file.len);
				DD_EXPECT(t, info.n_vocab == TINY_VOCAB && info.n_embd == TINY_EMBD && info.n_layer == 2);
				DD_EXPECT(t, info.n_head == 4 && info.n_head_kv == 2 && info.n_embd_out == 0);
				DD_EXPECT(t, info.weights == LLMCPU_WEIGHTS_BF16 && llmcpu_test_is_text(info.architecture, "qwen3"));
				DD_EXPECT(t, m.state.regions == 1 && m.state.seals >= 1 && m.state.notes > 0);
				llmcpu_model_destroy(model, NULL);
				model = NULL;
			}
			DD_EXPECT(t, m.state.regions == 0);
		}
		llmcpu_test_bytes_free(t, block);
	}
	DD_EXPECT(t, make_model(t, &m) && m.model != NULL);
	llmcpu_test_model_end(&m);
}

typedef struct model_refusal
{
	llmcpu_model_config config;
} model_refusal;

static dd_status create_model_then_destroy(dd_test* t, const dd_allocator* alloc, void* ctx)
{
	const model_refusal* r = (const model_refusal*)ctx;
	llmcpu_model* model = NULL;
	dd_arena scratch;
	dd_status st;
	(void)t;
	dd_arena_init_growable(&scratch, alloc, 0);
	st = llmcpu_model_create(&r->config, alloc, &scratch, &model, NULL);
	if (st == DD_OK)
	{
		llmcpu_model_destroy(model, alloc);
	}
	dd_arena_free(&scratch);
	return st;
}

/* Each allocation a model's making takes - its scratch's chunks and its block - refused in turn fails the call and
 * leaves nothing behind, in the tally or with the host. */
static void test_model_refuse_each(dd_test* t)
{
	llmcpu_test_model m;
	model_refusal r;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_model_begin(t, &m, 1);
	llmcpu_test_gguf_tiny_qwen35(&m.file, 4, NULL);
	r.config = llmcpu_model_default_config();
	r.config.file = llmcpu_test_gguf_bytes(&m.file);
	r.config.host = llmcpu_test_host(&m.state);
	dd_test_refuse_each(t, create_model_then_destroy, &r);
	DD_EXPECT(t, m.state.regions == 0);
	llmcpu_test_model_end(&m);
}

/* A host that gives no executable memory, or will not seal it, fails the model with DD_NO_MEMORY or DD_REFUSED; one
 * without the functions at all, with DD_INVALID_ARGUMENT. Nothing is kept. */
static void test_model_host_refusals(dd_test* t)
{
	llmcpu_test_model m;
	dd_error error;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	memset(&error, 0, sizeof error);
	llmcpu_test_model_begin(t, &m, 1);
	llmcpu_test_gguf_tiny_qwen3(&m.file, 0);
	m.state.refuse_alloc = true;
	DD_EXPECT_STATUS(t, DD_NO_MEMORY, llmcpu_test_model_make(&m, LLMCPU_WEIGHTS_BF16, &error));
	DD_EXPECT(t, m.model == NULL && m.state.regions == 0 && error.text[0] != '\0');
	m.state.refuse_alloc = false;
	m.state.refuse_seal = true;
	DD_EXPECT_STATUS(t, DD_REFUSED, llmcpu_test_model_make(&m, LLMCPU_WEIGHTS_BF16, &error));
	DD_EXPECT(t, m.model == NULL && m.state.regions == 0 && m.state.seals > 0);
	{
		llmcpu_model_config config = llmcpu_model_default_config();
		llmcpu_model* model = NULL;
		config.file = llmcpu_test_gguf_bytes(&m.file);
		DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, llmcpu_model_create(&config, t->alloc, &m.scratch, &model, &error));
		DD_EXPECT(t, model == NULL);
	}
	llmcpu_test_model_end(&m);
}

/* A file held a byte off its types' alignment loads by copying the tensors it would use where they lie, so no float is
 * read out of line. */
static void test_model_misaligned_file(dd_test* t)
{
	llmcpu_test_model m;
	llmcpu_model_config config = llmcpu_model_default_config();
	llmcpu_model* model = NULL;
	dd_view_u8 file;
	dd_slice_u8 block;
	dd_error error;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	memset(&error, 0, sizeof error);
	llmcpu_test_model_begin(t, &m, 1);
	llmcpu_test_gguf_tiny_qwen3(&m.file, 0);
	file = llmcpu_test_gguf_bytes(&m.file);
	block = llmcpu_test_bytes(t, file.len + 1);
	if (block.len == file.len + 1)
	{
		memcpy(block.p + 1, file.p, file.len);
		config.file = dd_view_u8_make(block.p + 1, file.len);
		config.host = llmcpu_test_host(&m.state);
		if (DD_EXPECT_OK(t, llmcpu_model_create(&config, t->alloc, &m.scratch, &model, &error)))
		{
			DD_EXPECT(t, (uintptr_t)model->output_norm->data % _Alignof(float) == 0);
			DD_EXPECT(t, (uintptr_t)model->layers.p[0].attn_norm->data % _Alignof(float) == 0);
			llmcpu_model_destroy(model, t->alloc);
		}
	}
	llmcpu_test_bytes_free(t, block);
	llmcpu_test_model_end(&m);
}

typedef struct load_progress
{
	uint32_t calls;
	bool stop;
	uint64_t done;
	uint64_t total;
} load_progress;

static bool report_progress(void* ctx, uint64_t done, uint64_t total)
{
	load_progress* p = (load_progress*)ctx;
	p->calls += 1;
	p->done = done;
	p->total = total;
	return !p->stop;
}

/* The weights' decode reports its progress, ending at the total; asked to stop, the load stops with DD_CANCELLED and
 * keeps nothing. */
static void test_model_progress_cancel(dd_test* t)
{
	llmcpu_test_model m;
	llmcpu_model_config config = llmcpu_model_default_config();
	load_progress p;
	dd_progress progress;
	llmcpu_model* model = NULL;
	dd_error error;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	memset(&error, 0, sizeof error);
	memset(&p, 0, sizeof p);
	progress.report = report_progress;
	progress.ctx = &p;
	llmcpu_test_model_begin(t, &m, 1);
	llmcpu_test_gguf_tiny_qwen3(&m.file, 0);
	config.file = llmcpu_test_gguf_bytes(&m.file);
	config.host = llmcpu_test_host(&m.state);
	config.progress = &progress;
	p.stop = true;
	DD_EXPECT_STATUS(t, DD_CANCELLED, llmcpu_model_create(&config, t->alloc, &m.scratch, &model, &error));
	DD_EXPECT(t, model == NULL && p.calls == 1 && m.state.regions == 0);
	memset(&p, 0, sizeof p);
	if (DD_EXPECT_OK(t, llmcpu_model_create(&config, t->alloc, &m.scratch, &model, &error)))
	{
		DD_EXPECT(t, p.calls >= 1 && p.total > 0 && p.done == p.total);
		llmcpu_model_destroy(model, t->alloc);
	}
	llmcpu_test_model_end(&m);
}

/* The vocabulary through the public API: a token's text and piece, the end of a turn, and tokenization into a slice
 * that holds the tokens or one that does not, which is refused with the count and nothing written. */
static void test_model_tokens(dd_test* t)
{
	llmcpu_test_model m;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_model_begin(t, &m, 1);
	llmcpu_test_gguf_tiny_qwen3(&m.file, 0);
	if (make_model(t, &m))
	{
		llmcpu_token one[1] = {-7};
		llmcpu_token four[4] = {-7, -7, -7, -7};
		size_t count = 0;
		dd_error error;
		memset(&error, 0, sizeof error);
		DD_EXPECT(t, llmcpu_test_is_text(llmcpu_token_text(m.model, 26), "ab"));
		DD_EXPECT(t, llmcpu_test_is_text(llmcpu_token_piece(m.model, 0), "a"));
		DD_EXPECT(t, llmcpu_token_piece(m.model, TINY_VOCAB).len == 0 && llmcpu_token_text(m.model, -1).len == 0);
		DD_EXPECT(t, llmcpu_token_is_eog(m.model, 29) && !llmcpu_token_is_eog(m.model, 0));
		DD_EXPECT_STATUS(t, DD_TOO_SMALL,
		                 llmcpu_tokenize(m.model, (dd_string)DD_STR("abcd"), false, &m.scratch,
		                                 (llmcpu_slice_token){one, 1}, &count, &error));
		DD_EXPECT(t, count == 2 && one[0] == -7);
		count = 0;
		DD_EXPECT_OK(t, llmcpu_tokenize(m.model, (dd_string)DD_STR("abcd"), false, &m.scratch,
		                                (llmcpu_slice_token){four, 4}, &count, &error));
		DD_EXPECT(t, count == 2 && four[0] == 26 && four[1] == 27 && four[2] == -7);
		DD_EXPECT(t, m.scratch.failed == false);
	}
	llmcpu_test_model_end(&m);
}

/* ---- sessions ----------------------------------------------------------------------------------------------------- */

typedef struct text_sink
{
	char text[512];
	size_t len;
	uint32_t calls;
	uint32_t stop_after; /* 0: never stop */
} text_sink;

static bool collect_text(void* ctx, dd_string text)
{
	text_sink* s = (text_sink*)ctx;
	if (s->len + text.len < sizeof s->text && text.len != 0)
	{
		memcpy(s->text + s->len, text.p, text.len);
		s->len += text.len;
	}
	s->text[s->len] = '\0';
	s->calls += 1;
	return s->stop_after == 0 || s->calls < s->stop_after;
}

/* What a session does with the tiny model, wherever its block came from: evaluation and its logits, a greedy sample,
 * generation to a limit and to a callback's stop, a reset, and the profile it fills. */
static void exercise_session(dd_test* t, llmcpu_session* s, const llmcpu_perf* perf, dd_arena* scratch)
{
	static const llmcpu_token prompt[5] = {0, 1, 2, 3, 4};
	llmcpu_sampler_params greedy = llmcpu_sampler_default_params();
	llmcpu_generate_params gen = llmcpu_generate_default_params();
	llmcpu_generate_result result;
	llmcpu_token token = -1;
	text_sink sink;
	dd_error error;
	memset(&error, 0, sizeof error);
	memset(&sink, 0, sizeof sink);
	greedy.temperature = 0.0f;
	DD_EXPECT(t, llmcpu_session_n_ctx(s) == 64 && llmcpu_session_n_past(s) == 0 && llmcpu_session_logits(s).len == 0);
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, llmcpu_session_sample(s, &greedy, &token, &error));
	if (!DD_EXPECT_OK(t, llmcpu_session_eval(s, tokens_view(prompt, 5), &error)))
	{
		return;
	}
	DD_EXPECT(t, llmcpu_session_n_past(s) == 5 && llmcpu_session_logits(s).len == TINY_VOCAB);
	DD_EXPECT(t, llmcpu_session_sample(s, &greedy, &token, &error) == DD_OK && token >= 0 && token < TINY_VOCAB);
	const llmcpu_token best = token;
	llmcpu_sampler_params nucleus = greedy;
	nucleus.temperature = 1.0f;
	nucleus.top_k = 0;
	nucleus.min_p = 0.0f;
	nucleus.top_p = 0.0f;
	for (int i = 0; i < 32; ++i)
	{
		DD_EXPECT_OK(t, llmcpu_session_sample(s, &nucleus, &token, &error));
		DD_EXPECT_EQ_I64(t, best, token);
	}
	nucleus.top_p = 1.0f;
	bool sampled_other = false;
	for (int i = 0; i < 32; ++i)
	{
		DD_EXPECT_OK(t, llmcpu_session_sample(s, &nucleus, &token, &error));
		sampled_other = sampled_other || token != best;
	}
	DD_EXPECT(t, sampled_other);

	/* A cancel while no call runs is ignored: every call starts uncancelled. */
	llmcpu_session_cancel(s);
	gen.max_tokens = 3;
	gen.sampler = greedy;
	gen.on_text = collect_text;
	gen.ctx = &sink;
	memset(&result, 0, sizeof result);
	if (DD_EXPECT_OK(t, llmcpu_session_generate(s, tokens_view(NULL, 0), &gen, &result, &error)))
	{
		DD_EXPECT(t, result.n_generated <= 3 && result.n_prompt == 0);
		DD_EXPECT(t, result.stop == LLMCPU_STOP_MAX_TOKENS || result.stop == LLMCPU_STOP_END_OF_TURN);
		DD_EXPECT(t, llmcpu_session_n_past(s) >= 5 + result.n_generated);
	}

	/* A callback that answers false stops generation. */
	memset(&sink, 0, sizeof sink);
	sink.stop_after = 1;
	gen.max_tokens = 20;
	gen.sampler.temperature = 0.0f;
	gen.sampler.top_k = 0;
	memset(&result, 0, sizeof result);
	if (DD_EXPECT_OK(t, llmcpu_session_generate(s, tokens_view(prompt, 2), &gen, &result, &error)))
	{
		/* The last token the call before generated joined the context unevaluated, so it runs with the prompt. */
		DD_EXPECT_EQ_I64(t, 3, result.n_prompt);
		DD_EXPECT(t, result.stop == LLMCPU_STOP_CALLBACK || result.stop == LLMCPU_STOP_END_OF_TURN);
	}

	/* A reset forgets the conversation. */
	llmcpu_session_reset(s);
	DD_EXPECT(t, llmcpu_session_n_past(s) == 0 && !scratch->failed);

	/* The profile: the forward passes added to it. */
	DD_EXPECT(t, perf->phases[LLMCPU_PERF_LM_HEAD].calls > 0 && perf->phases[LLMCPU_PERF_ATTN_QKV].calls > 0);
}

/* A session sized, then placed in the caller's block - one too small refused - and made from an allocator; and one
 * asked for a K/V type that does not exist, refused. */
static void test_session_size_init_create(dd_test* t)
{
	llmcpu_test_model m;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_model_begin(t, &m, 1);
	llmcpu_test_gguf_tiny_qwen3(&m.file, 0);
	if (make_model(t, &m))
	{
		llmcpu_perf perf;
		llmcpu_session_config config = llmcpu_session_default_config(m.model);
		llmcpu_session* s = NULL;
		size_t size = 0;
		dd_error error;
		memset(&error, 0, sizeof error);
		memset(&perf, 0, sizeof perf);
		config.n_ctx = 64;
		config.seed = 1;
		config.perf = &perf;
		if (DD_EXPECT_OK(t, llmcpu_session_size(&config, &size, &error)) && DD_EXPECT(t, size > 0))
		{
			dd_slice_u8 block = llmcpu_test_bytes(t, size);
			if (block.len == size)
			{
				DD_EXPECT_STATUS(t, DD_TOO_SMALL,
				                 llmcpu_session_init(dd_slice_u8_make(block.p, size - 64), &config, &s, &error));
				DD_EXPECT(t, s == NULL);
				if (DD_EXPECT_OK(t, llmcpu_session_init(block, &config, &s, &error)))
				{
					exercise_session(t, s, &perf, &m.scratch);
					llmcpu_session_destroy(s, NULL);
				}
			}
			llmcpu_test_bytes_free(t, block);
		}
		s = NULL;
		memset(&perf, 0, sizeof perf);
		if (DD_EXPECT_OK(t, llmcpu_session_create(&config, t->alloc, &s, &error)))
		{
			exercise_session(t, s, &perf, &m.scratch);
			llmcpu_session_destroy(s, t->alloc);
		}
		config.kv_type = (llmcpu_kv_type)LLMCPU_KV_TYPE_COUNT;
		s = NULL;
		DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, llmcpu_session_create(&config, t->alloc, &s, &error));
		DD_EXPECT(t, s == NULL);
	}
	llmcpu_test_model_end(&m);
}

static dd_status create_session_then_destroy(dd_test* t, const dd_allocator* alloc, void* ctx)
{
	const llmcpu_session_config* config = (const llmcpu_session_config*)ctx;
	llmcpu_session* s = NULL;
	const dd_status st = llmcpu_session_create(config, alloc, &s, NULL);
	(void)t;
	if (st == DD_OK)
	{
		llmcpu_session_destroy(s, alloc);
	}
	return st;
}

static void test_session_refuse_each(dd_test* t)
{
	llmcpu_test_model m;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_model_begin(t, &m, 1);
	llmcpu_test_gguf_tiny_qwen35(&m.file, 4, NULL);
	if (make_model(t, &m))
	{
		llmcpu_session_config config = llmcpu_session_default_config(m.model);
		config.n_ctx = 32;
		dd_test_refuse_each(t, create_session_then_destroy, &config);
	}
	llmcpu_test_model_end(&m);
}

/* A generative model cannot embed. */
static void test_embed_refuses_generative(dd_test* t)
{
	llmcpu_test_model m;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_model_begin(t, &m, 1);
	llmcpu_test_gguf_tiny_qwen3(&m.file, 0);
	if (make_model(t, &m))
	{
		float out[8];
		dd_error error;
		memset(&error, 0, sizeof error);
		DD_EXPECT_STATUS(t, DD_UNSUPPORTED,
		                 llmcpu_embed(m.model, (dd_string)DD_STR("ab"), &m.scratch, (dd_slice_f32){out, 8}, &error));
	}
	llmcpu_test_model_end(&m);
}

/* ---- the forward pass --------------------------------------------------------------------------------------------- */

/* A batch through the Gated DeltaNet layers - the convolution window spanning the saved history and the batch, the
 * recurrence carried from token to token - gives each token the state that one token at a time does. */
static void check_qwen35_batch_matches_steps(dd_test* t, bool moe)
{
	llmcpu_test_model m;
	llmcpu_test_kv a;
	llmcpu_test_kv b;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	memset(&a, 0, sizeof a);
	memset(&b, 0, sizeof b);
	llmcpu_test_model_begin(t, &m, 4);
	if (moe)
	{
		llmcpu_test_gguf_tiny_qwen35moe(&m.file);
	}
	else
	{
		llmcpu_test_gguf_tiny_qwen35(&m.file, 4, NULL);
	}
	if (make_model(t, &m))
	{
		const llmcpu_model* model = m.model;
		DD_EXPECT(t, (model->layers.p[0].n_ff_exp > 0) == moe);
		DD_EXPECT(t, model->hparams.n_layer == 4 && model->hparams.n_layer_rs == 3 && model->layers.p[3].attn_gated &&
		                 model->layers.p[3].rs_index < 0);
		if (llmcpu_test_kv_make(t, model, 64, 16, false, &a) && llmcpu_test_kv_make(t, model, 64, 16, false, &b) &&
		    DD_EXPECT(t, llmcpu_test_forward(model, &a.cache, tokens_view(llmcpu_test_tiny_tokens, 11), 0)))
		{
			bool ok = true;
			for (int32_t tok = 0; ok && tok < 11; ++tok)
			{
				ok = DD_EXPECT(t, llmcpu_test_forward(model, &b.cache, tokens_view(llmcpu_test_tiny_tokens + tok, 1),
				                                      tok));
				for (size_t i = 0; ok && i < TINY_EMBD; ++i)
				{
					ok = DD_EXPECT(t, llmcpu_test_close(b.cache.sx.p[i], a.cache.sx.p[(size_t)tok * TINY_EMBD + i],
					                                    1e-4f));
				}
			}
		}
	}
	llmcpu_test_kv_end(&a);
	llmcpu_test_kv_end(&b);
	llmcpu_test_model_end(&m);
}

static void test_qwen35_batch_matches_steps(dd_test* t)
{
	check_qwen35_batch_matches_steps(t, false);
}

static void test_qwen35moe_batch_matches_steps(dd_test* t)
{
	check_qwen35_batch_matches_steps(t, true);
}

/* The file's own weights for a tensor of the last layer. */
static const float* last_layer_weights(dd_test* t, const llmcpu_test_gguf* g, const char* what)
{
	char name[64];
	snprintf(name, sizeof name, "blk.3.%s", what);
	for (size_t i = 0; i < g->n_tensors; ++i)
	{
		if (llmcpu_test_is_text(g->tensors[i].name, name))
		{
			return (const float*)(const void*)g->tensors[i].data.p;
		}
	}
	DD_EXPECT(t, !"the tensor is in the file");
	return NULL;
}

static double plain_dot(const float* w, const double* x, size_t n)
{
	double sum = 0.0;
	for (size_t i = 0; i < n; ++i)
	{
		sum += (double)w[i] * x[i];
	}
	return sum;
}

/* y += scale * down (silu(gate x) * (up x)), one token through one SwiGLU block. */
static void plain_swiglu(const float* gate, const float* up, const float* down, size_t n_ff, const double* x,
                         double scale, double* y)
{
	double h[96];
	for (size_t i = 0; i < n_ff; ++i)
	{
		const double g = plain_dot(gate + i * TINY_EMBD, x, TINY_EMBD);
		h[i] = g / (1.0 + exp(-g)) * plain_dot(up + i * TINY_EMBD, x, TINY_EMBD);
	}
	for (size_t i = 0; i < TINY_EMBD; ++i)
	{
		y[i] += scale * plain_dot(down + i * n_ff, h, n_ff);
	}
}

/* The last layer's feed-forward output against Qwen's formula worked out plainly from the file's weights. That layer
 * leaves its output in snormed and has added it to sx, so its input is the difference. */
static void test_qwen35moe_matches_formula(dd_test* t)
{
	enum
	{
		N_EXPERT = LLMCPU_TEST_TINY_EXPERTS,
		N_FF_EXP = LLMCPU_TEST_TINY_EXPERT_FF
	};
	llmcpu_test_model m;
	llmcpu_test_kv kv;
	dd_error error;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	memset(&kv, 0, sizeof kv);
	memset(&error, 0, sizeof error);
	llmcpu_test_model_begin(t, &m, 4);
	llmcpu_test_gguf_tiny_qwen35moe(&m.file);
	if (DD_EXPECT_OK(t, llmcpu_test_model_make(&m, LLMCPU_WEIGHTS_BF16, &error)) &&
	    llmcpu_test_kv_make(t, m.model, 64, 16, false, &kv))
	{
		m.model->output_norm = NULL; /* it would rewrite sx after the last layer */
		DD_EXPECT(t, llmcpu_test_forward(m.model, &kv.cache, tokens_view(llmcpu_test_tiny_tokens, 11), 0));
		const float* gamma = last_layer_weights(t, &m.file, "post_attention_norm.weight");
		const float* router = last_layer_weights(t, &m.file, "ffn_gate_inp.weight");
		const float* shared_gate = last_layer_weights(t, &m.file, "ffn_gate_inp_shexp.weight");
		const float* shared[3] = {last_layer_weights(t, &m.file, "ffn_gate_shexp.weight"),
		                          last_layer_weights(t, &m.file, "ffn_up_shexp.weight"),
		                          last_layer_weights(t, &m.file, "ffn_down_shexp.weight")};
		const float* experts[3] = {last_layer_weights(t, &m.file, "ffn_gate_exps.weight"),
		                           last_layer_weights(t, &m.file, "ffn_up_exps.weight"),
		                           last_layer_weights(t, &m.file, "ffn_down_exps.weight")};
		const size_t n_ff = (size_t)m.model->layers.p[3].n_ff;
		const size_t stride = (size_t)N_FF_EXP * TINY_EMBD;
		for (size_t tok = 0; tok < 11; ++tok)
		{
			const float* out = kv.cache.snormed.p + tok * TINY_EMBD;
			double x[TINY_EMBD];
			double y[TINY_EMBD] = {0};
			double p[N_EXPERT];
			double mean = 0.0;
			double err = 0.0;
			double size = 0.0;
			size_t first = 0;
			size_t second = 1;
			for (size_t i = 0; i < TINY_EMBD; ++i)
			{
				x[i] = (double)kv.cache.sx.p[tok * TINY_EMBD + i] - (double)out[i];
				mean += x[i] * x[i] / TINY_EMBD;
			}
			for (size_t i = 0; i < TINY_EMBD; ++i)
			{
				x[i] *= (double)gamma[i] / sqrt(mean + 1e-6);
			}
			/* The two likeliest experts; the softmax over all of them cancels when the two are renormalised. */
			for (size_t e = 0; e < N_EXPERT; ++e)
			{
				p[e] = exp(plain_dot(router + e * TINY_EMBD, x, TINY_EMBD));
			}
			if (p[1] > p[0])
			{
				first = 1;
				second = 0;
			}
			for (size_t e = 2; e < N_EXPERT; ++e)
			{
				if (p[e] > p[first])
				{
					second = first;
					first = e;
				}
				else if (p[e] > p[second])
				{
					second = e;
				}
			}
			plain_swiglu(shared[0], shared[1], shared[2], n_ff, x,
			             1.0 / (1.0 + exp(-plain_dot(shared_gate, x, TINY_EMBD))), y);
			plain_swiglu(experts[0] + first * stride, experts[1] + first * stride, experts[2] + first * stride,
			             N_FF_EXP, x, p[first] / (p[first] + p[second]), y);
			plain_swiglu(experts[0] + second * stride, experts[1] + second * stride, experts[2] + second * stride,
			             N_FF_EXP, x, p[second] / (p[first] + p[second]), y);
			for (size_t i = 0; i < TINY_EMBD; ++i)
			{
				err += (y[i] - (double)out[i]) * (y[i] - (double)out[i]);
				size += y[i] * y[i];
			}
			DD_EXPECT(t, size > 0.0 && sqrt(err / size) < 0.01); /* BF16's rounding of the weights */
		}
	}
	llmcpu_test_kv_end(&kv);
	llmcpu_test_model_end(&m);
}

/* The recurrent state cannot be cut back: a saved copy puts it, and the position, back exactly, and a sequence that
 * starts again at position 0 starts from a clear state. */
static void check_qwen35_state_save_restore(dd_test* t, uint32_t conv_kernel)
{
	llmcpu_test_model m;
	llmcpu_test_kv c;
	memset(&c, 0, sizeof c);
	llmcpu_test_model_begin(t, &m, 4);
	llmcpu_test_gguf_tiny_qwen35(&m.file, conv_kernel, NULL);
	if (make_model(t, &m) && llmcpu_test_kv_make(t, m.model, 64, 16, false, &c) &&
	    DD_EXPECT(t, llmcpu_test_forward(m.model, &c.cache, tokens_view(llmcpu_test_tiny_tokens, 6), 0)))
	{
		float first[5 * TINY_EMBD];
		bool ok = true;
		DD_EXPECT(t, (c.cache.conv_state.len == 0) == (conv_kernel == 1) && c.cache.ssm_state.len > 0);
		llmcpu_model_state_save(&c.cache);
		if (DD_EXPECT(t, llmcpu_test_forward(m.model, &c.cache, tokens_view(llmcpu_test_tiny_tokens + 6, 5), 6)))
		{
			memcpy(first, c.cache.sx.p, sizeof first);
			if (DD_EXPECT(t, llmcpu_model_state_restore(&c.cache) && c.cache.cur_pos == 6) &&
			    DD_EXPECT(t, llmcpu_test_forward(m.model, &c.cache, tokens_view(llmcpu_test_tiny_tokens + 6, 5), 6)))
			{
				DD_EXPECT(t, memcmp(first, c.cache.sx.p, sizeof first) == 0);
			}
			c.cache.cur_pos = 0;
			DD_EXPECT(t, llmcpu_test_forward(m.model, &c.cache, tokens_view(llmcpu_test_tiny_tokens, 11), 0));
			for (size_t i = 0; i < TINY_EMBD; ++i)
			{
				ok = ok && llmcpu_test_close(c.cache.sx.p[10 * TINY_EMBD + i], first[4 * TINY_EMBD + i], 1e-5f);
			}
			DD_EXPECT(t, ok);
		}
	}
	llmcpu_test_kv_end(&c);
	llmcpu_test_model_end(&m);
}

static void test_qwen35_state_save_restore(dd_test* t)
{
	if (llmcpu_test_cpu(t))
	{
		check_qwen35_state_save_restore(t, 4);
		check_qwen35_state_save_restore(t, 1);
	}
}

static bool logits_into(llmcpu_session* s, float* out)
{
	const dd_view_f32 l = llmcpu_session_logits(s);
	if (l.len != TINY_VOCAB)
	{
		return false;
	}
	memcpy(out, l.p, TINY_VOCAB * sizeof(float));
	return true;
}

static bool logits_are(llmcpu_session* s, const float* want)
{
	const dd_view_f32 l = llmcpu_session_logits(s);
	return l.len == TINY_VOCAB && memcmp(l.p, want, TINY_VOCAB * sizeof(float)) == 0;
}

/* A session over a recurrent model: a lost prediction is rebuilt from the state saved when a multi-batch call began, a
 * cancelled call changes nothing, and a reset starts afresh - each giving exactly the logits of a straight run. */
static void test_qwen35_session_rewind(dd_test* t)
{
	llmcpu_test_model m;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_model_begin(t, &m, 4);
	llmcpu_test_gguf_tiny_qwen35(&m.file, 4, NULL);
	if (make_model(t, &m))
	{
		llmcpu_session_config config = llmcpu_session_default_config(m.model);
		llmcpu_session* s = NULL;
		dd_error error;
		memset(&error, 0, sizeof error);
		config.n_ctx = 64;
		if (DD_EXPECT_OK(t, llmcpu_session_create(&config, t->alloc, &s, &error)))
		{
			/* Two runs of 20 tokens: each takes two prefill batches. */
			llmcpu_token a[20];
			llmcpu_token b[20];
			float la[TINY_VOCAB];
			float lb[TINY_VOCAB];
			for (size_t i = 0; i < 20; ++i)
			{
				a[i] = llmcpu_test_tiny_tokens[i % 11];
				b[i] = llmcpu_test_tiny_tokens[(i * 7 + 3) % 11];
			}
			if (DD_EXPECT_OK(t, llmcpu_session_eval(s, tokens_view(a, 20), &error)) &&
			    DD_EXPECT(t, logits_into(s, la)) &&
			    DD_EXPECT_OK(t, llmcpu_session_eval(s, tokens_view(b, 20), &error)) &&
			    DD_EXPECT(t, s->cache.saved_pos == 20 && logits_into(s, lb)))
			{
				s->have_hidden = false; /* as a cancel can leave it */
				DD_EXPECT(t, logits_are(s, lb) && s->cache.cur_pos == 40);
				llmcpu_atomic_store_u32(&s->cancel, 1u);
				DD_EXPECT_STATUS(t, DD_CANCELLED, llmcpu_session_do_eval(s, tokens_view(a, 20), &error));
				llmcpu_atomic_store_u32(&s->cancel, 0u);
				DD_EXPECT(t, s->n_tokens == 40 && logits_are(s, lb));
				llmcpu_session_reset(s);
				DD_EXPECT(t, llmcpu_session_eval(s, tokens_view(a, 20), &error) == DD_OK && logits_are(s, la));
			}
			llmcpu_session_destroy(s, t->alloc);
		}
	}
	llmcpu_test_model_end(&m);
}

/* Files llmcpu would run wrongly are refused: a Qwen model holding a tensor llmcpu has no use for, and the Qwen
 * architectures it does not implement. */
static void test_qwen_refusals(dd_test* t)
{
	static const char* const archs[] = {"qwen4exp", "qwen3moe"};
	llmcpu_test_model m;
	dd_error error;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	memset(&error, 0, sizeof error);
	llmcpu_test_model_begin(t, &m, 1);
	llmcpu_test_gguf_tiny_qwen35(&m.file, 4, "blk.0.attn_qkv.scale");
	DD_EXPECT_STATUS(t, DD_UNSUPPORTED, llmcpu_test_model_make(&m, LLMCPU_WEIGHTS_Q8_0, &error));
	DD_EXPECT(t, m.model == NULL && strstr(error.text, "blk.0.attn_qkv.scale") != NULL);
	llmcpu_test_model_end(&m);
	for (size_t i = 0; i < 2; ++i)
	{
		llmcpu_test_model_begin(t, &m, 1);
		llmcpu_test_gguf_str(&m.file, "general.architecture", archs[i]);
		DD_EXPECT_STATUS(t, DD_UNSUPPORTED, llmcpu_test_model_make(&m, LLMCPU_WEIGHTS_Q8_0, &error));
		DD_EXPECT(t, m.model == NULL);
		llmcpu_test_model_end(&m);
	}
}

/* A mixture of experts whose layout or scaling is not the one llmcpu implements is refused, never run wrongly. */
static void test_qwen35moe_refusals(dd_test* t)
{
	static const char* const wanted[] = {"mixture-of-experts layout", "scales its experts",
	                                     "mixture-of-experts qwen35"};
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	for (size_t i = 0; i < 3; ++i)
	{
		llmcpu_test_model m;
		dd_error error;
		memset(&error, 0, sizeof error);
		llmcpu_test_model_begin(t, &m, 1);
		if (i == 2)
		{
			llmcpu_test_gguf_tiny_qwen35(&m.file, 4, NULL);
			llmcpu_test_gguf_u32(&m.file, "qwen35.expert_count", 6);
		}
		else
		{
			llmcpu_test_gguf_tiny_qwen35moe(&m.file);
		}
		if (i == 1)
		{
			llmcpu_test_gguf_f32(&m.file, "qwen35moe.expert_weights_scale", 2.5f);
		}
		for (size_t k = 0; i == 0 && k < m.file.n_tensors; ++k)
		{
			if (llmcpu_test_is_text(m.file.tensors[k].name, "blk.1.ffn_gate_inp_shexp.weight"))
			{
				m.file.tensors[k].name = (dd_string)DD_STR("blk.1.unknown.weight");
			}
		}
		DD_EXPECT_STATUS(t, DD_UNSUPPORTED, llmcpu_test_model_make(&m, LLMCPU_WEIGHTS_Q8_0, &error));
		if (!DD_EXPECT(t, m.model == NULL && strstr(error.text, wanted[i]) != NULL))
		{
			dd_test_note(t, error.text);
		}
		llmcpu_test_model_end(&m);
	}
}

/* A sliding layer's ring buffer gives exactly what a full buffer does, through many wraps and a step back, and refuses
 * to go back further than it holds. */
static void test_sliding_ring_matches_full(dd_test* t)
{
	llmcpu_test_model m;
	llmcpu_test_kv ring;
	llmcpu_test_kv full;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	memset(&ring, 0, sizeof ring);
	memset(&full, 0, sizeof full);
	llmcpu_test_model_begin(t, &m, 4);
	llmcpu_test_gguf_tiny_qwen3(&m.file, 40);
	if (make_model(t, &m))
	{
		const llmcpu_model* model = m.model;
		bool ok = DD_EXPECT(t, model->layers.p[0].sliding_window && !model->layers.p[1].sliding_window) &&
		          llmcpu_test_kv_make(t, model, 1200, 16, false, &ring) &&
		          llmcpu_test_kv_make(t, model, 1200, 16, false, &full);
		ok = ok && DD_EXPECT(t, ring.cache.bufs.p[0].rows == 256 && ring.cache.bufs.p[0].window == 40 &&
		                            ring.cache.bufs.p[1].rows == 1200 && ring.cache.max_rewind == 216);
		if (ok)
		{
			/* The same cache with the sliding layer kept in full. */
			llmcpu_model_kv_buffer* buffer = &full.cache.bufs.p[0];
			const size_t bytes = (size_t)1200 * 64 * 2;
			buffer->rows = 1200;
			buffer->window = 0;
			buffer->k = dd_arena_bytes(&full.arena, bytes);
			buffer->v = dd_arena_bytes(&full.arena, bytes);
			full.cache.bytes += 2 * (bytes - ring.cache.bufs.p[0].k.len);
			full.cache.max_rewind = INT32_MAX;
			ok = DD_EXPECT(t, buffer->k.len == bytes && buffer->v.len == bytes);
		}
		ok = ok && DD_EXPECT(t, ring.cache.bytes < full.cache.bytes) &&
		     DD_EXPECT(t, forward_both(model, &ring.cache, &full.cache, 0, 700, 16)) &&
		     DD_EXPECT(t, forward_both(model, &ring.cache, &full.cache, 700, 720, 1));
		ok = ok && DD_EXPECT(t, llmcpu_model_kv_rewind(&ring.cache, 705) && llmcpu_model_kv_rewind(&full.cache, 705)) &&
		     DD_EXPECT(t, forward_both(model, &ring.cache, &full.cache, 705, 760, 16));
		ok = ok && DD_EXPECT(t, !llmcpu_model_kv_rewind(&ring.cache, 760 - 217) && ring.cache.cur_pos == 760);
		ok = ok && DD_EXPECT(t, llmcpu_model_kv_rewind(&ring.cache, 760 - 216) &&
		                            llmcpu_model_kv_rewind(&ring.cache, 0) && llmcpu_model_kv_rewind(&full.cache, 0));
		(void)(ok && DD_EXPECT(t, forward_both(model, &ring.cache, &full.cache, 0, 300, 16)));
	}
	llmcpu_test_kv_end(&ring);
	llmcpu_test_kv_end(&full);
	llmcpu_test_model_end(&m);
}

/* Decode attention over a long span is shared out by (KV head, block), yet each token gets the bits a batch gives it -
 * with F32 or BF16 K/V. */
static void test_attn_decode_matches_batch(dd_test* t)
{
	llmcpu_test_model m;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_model_begin(t, &m, 4);
	llmcpu_test_gguf_tiny_qwen3(&m.file, 0);
	if (make_model(t, &m))
	{
		for (size_t f = 0; f < 2; ++f)
		{
			llmcpu_test_kv a;
			llmcpu_test_kv b;
			memset(&a, 0, sizeof a);
			memset(&b, 0, sizeof b);
			if (llmcpu_test_kv_make(t, m.model, 1200, 16, f == 1, &a) &&
			    llmcpu_test_kv_make(t, m.model, 1200, 16, f == 1, &b) &&
			    DD_EXPECT(t, forward_both(m.model, &a.cache, &b.cache, 0, 1100, 16)))
			{
				const llmcpu_token ids[3] = {llmcpu_test_tiny_token(1100), llmcpu_test_tiny_token(1101),
				                             llmcpu_test_tiny_token(1102)};
				float batch[3 * TINY_EMBD];
				if (DD_EXPECT(t, llmcpu_test_forward(m.model, &a.cache, tokens_view(ids, 3), 1100)))
				{
					memcpy(batch, a.cache.sx.p, sizeof batch);
					for (int32_t tok = 0; tok < 3; ++tok)
					{
						DD_EXPECT(t, llmcpu_test_forward(m.model, &b.cache, tokens_view(ids + tok, 1), 1100 + tok) &&
						                 memcmp(b.cache.sx.p, batch + (size_t)tok * TINY_EMBD,
						                        TINY_EMBD * sizeof(float)) == 0);
					}
				}
			}
			llmcpu_test_kv_end(&a);
			llmcpu_test_kv_end(&b);
		}
	}
	llmcpu_test_model_end(&m);
}

/* The int8 scratch is sized from the model's own widths: FFN-down rows of over a thousand blocks stay quantized, and the
 * model runs. */
static void test_wide_rows_stay_quantized(dd_test* t)
{
	enum
	{
		WIDE_FF = 32 * 1025
	};
	llmcpu_test_model m;
	llmcpu_test_kv kv;
	dd_error error;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	memset(&kv, 0, sizeof kv);
	memset(&error, 0, sizeof error);
	llmcpu_test_model_begin(t, &m, 4);
	llmcpu_test_gguf_tiny_qwen3_ff(&m.file, WIDE_FF);
	if (!DD_EXPECT_OK(t, llmcpu_test_model_make(&m, LLMCPU_WEIGHTS_Q4, &error)))
	{
		dd_test_note(t, error.text);
	}
	else
	{
		const llmcpu_model* model = m.model;
		bool ok = true;
		for (size_t li = 0; li < model->layers.len; ++li)
		{
			const llmcpu_model_layer* layer = &model->layers.p[li];
			ok = ok &&
			     DD_EXPECT(t, layer->ffn_down->type == LLMCPU_TYPE_Q4_S && layer->ffn_up->type == LLMCPU_TYPE_Q4_S &&
			                      layer->attn_q->type == LLMCPU_TYPE_Q4_S);
		}
		ok = ok && llmcpu_test_kv_make(t, model, 64, 16, false, &kv);
		(void)(ok &&
		       DD_EXPECT(t, llmcpu_test_forward(model, &kv.cache, tokens_view(llmcpu_test_tiny_tokens, 11), 0) &&
		                        llmcpu_test_forward(model, &kv.cache, tokens_view(llmcpu_test_tiny_tokens, 1), 11)));
	}
	llmcpu_test_kv_end(&kv);
	llmcpu_test_model_end(&m);
}

static void test_kv_carve_refuses_small_arena(dd_test* t)
{
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	llmcpu_test_model m;
	llmcpu_test_model_begin(t, &m, 1);
	llmcpu_test_gguf_tiny_qwen3(&m.file, 0);
	if (make_model(t, &m))
	{
		llmcpu_model_kv_plan plan;
		dd_error error = {0};
		if (DD_EXPECT_OK(t, llmcpu_model_kv_plan_make(m.model, 64, 16, false, 1, &plan, &error)))
		{
			uint8_t storage[256];
			/* Refuse the per-layer tables first, then the K/V rows after those tables fit. */
			const size_t caps[] = {1, sizeof storage};
			for (size_t i = 0; i < sizeof caps / sizeof caps[0]; ++i)
			{
				dd_arena arena;
				llmcpu_model_kv_cache cache = {.cur_pos = 17};
				dd_arena_init(&arena, dd_slice_u8_make(storage, caps[i]));
				DD_EXPECT_STATUS(t, DD_NO_MEMORY, llmcpu_model_kv_carve(m.model, &plan, &arena, &cache, &error));
				DD_EXPECT(t, arena.failed && error.status == DD_NO_MEMORY && cache.cur_pos == 17);
			}
		}
	}
	llmcpu_test_model_end(&m);
}

/* A tensor llmcpu has no block layout for, or a quantized row that is not whole blocks, makes the file malformed: the model
 * is refused with DD_MALFORMED, naming the tensor, before the file's architecture is judged. */
static void test_load_refuses_malformed_tensors(dd_test* t)
{
	static const uint64_t dim[] = {256};
	static const uint64_t row[] = {33, 2};
	llmcpu_test_model m;
	dd_error error;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	memset(&error, 0, sizeof error);
	llmcpu_test_model_begin(t, &m, 1);
	llmcpu_test_gguf_tensor_typed(&m.file, "blk.0.attn_q.weight", LLMCPU_GGML_IQ4_XS, (dd_view_u64){dim, 1}, 256);
	DD_EXPECT_STATUS(t, DD_MALFORMED, llmcpu_test_model_make(&m, LLMCPU_WEIGHTS_Q8_0, &error));
	DD_EXPECT(t, m.model == NULL && strstr(error.text, "blk.0.attn_q.weight") != NULL &&
	                 strstr(error.text, "block layout") != NULL);
	llmcpu_test_model_end(&m);
	llmcpu_test_model_begin(t, &m, 1);
	llmcpu_test_gguf_tensor_typed(&m.file, "token_embd.weight", LLMCPU_GGML_Q8_0, (dd_view_u64){row, 2}, 68);
	DD_EXPECT_STATUS(t, DD_MALFORMED, llmcpu_test_model_make(&m, LLMCPU_WEIGHTS_Q8_0, &error));
	DD_EXPECT(t, m.model == NULL && strstr(error.text, "whole") != NULL);
	llmcpu_test_model_end(&m);
}

/* A tensor whose bytes can be counted but whose type llmcpu does not decode refuses the whole model, naming the tensor,
 * its type and the types llmcpu reads. */
static void test_load_refuses_undecodable_types(dd_test* t)
{
	static const uint32_t types[] = {LLMCPU_GGML_I8, LLMCPU_GGML_Q2_K, LLMCPU_GGML_Q3_K};
	size_t i;
	if (!llmcpu_test_cpu(t))
	{
		return;
	}
	for (i = 0; i < sizeof types / sizeof types[0]; ++i)
	{
		llmcpu_test_model m;
		dd_error error;
		char text[16];
		char named[32];
		dd_string type;
		size_t k = 0;
		memset(&error, 0, sizeof error);
		llmcpu_test_model_begin(t, &m, 1);
		llmcpu_test_gguf_tiny_qwen3(&m.file, 0);
		while (k + 1 < m.file.n_tensors &&
		       !dd_string_eq(m.file.tensors[k].name, (dd_string)DD_STR("token_embd.weight")))
		{
			k += 1;
		}
		m.file.tensors[k].ggml_type = types[i];
		m.file.tensors[k].ne[0] = 256; /* a whole block of every type here */
		m.file.tensors[k].ne[1] = 1;
		type = llmcpu_gguf_ggml_type_name(types[i], dd_slice_u8_make((uint8_t*)text, sizeof text));
		DD_EXPECT_STATUS(t, DD_UNSUPPORTED, llmcpu_test_model_make(&m, LLMCPU_WEIGHTS_Q8_0, &error));
		DD_EXPECT(t, m.model == NULL && strstr(error.text, "token_embd.weight") != NULL &&
		                 strstr(error.text, "cannot decode") != NULL);
		snprintf(named, sizeof named, " is %.*s,", (int)type.len, (const char*)type.p);
		DD_EXPECT(t, strstr(error.text, named) != NULL);
		llmcpu_test_model_end(&m);
	}
}

static const dd_test_case llmcpu_model_cases[] = {
	{"model_size_init_create", test_model_size_init_create},
	{"model_refuse_each", test_model_refuse_each},
	{"model_host_refusals", test_model_host_refusals},
	{"model_misaligned_file", test_model_misaligned_file},
	{"model_progress_cancel", test_model_progress_cancel},
	{"model_tokens", test_model_tokens},
	{"session_size_init_create", test_session_size_init_create},
	{"session_refuse_each", test_session_refuse_each},
	{"embed_refuses_generative", test_embed_refuses_generative},
	{"qwen35_batch_matches_steps", test_qwen35_batch_matches_steps},
	{"qwen35moe_batch_matches_steps", test_qwen35moe_batch_matches_steps},
	{"qwen35moe_matches_formula", test_qwen35moe_matches_formula},
	{"qwen35_state_save_restore", test_qwen35_state_save_restore},
	{"qwen35_session_rewind", test_qwen35_session_rewind},
	{"qwen_refusals", test_qwen_refusals},
	{"qwen35moe_refusals", test_qwen35moe_refusals},
	{"load_refuses_malformed_tensors", test_load_refuses_malformed_tensors},
	{"load_refuses_undecodable_types", test_load_refuses_undecodable_types},
	{"sliding_ring_matches_full", test_sliding_ring_matches_full},
	{"attn_decode_matches_batch", test_attn_decode_matches_batch},
	{"wide_rows_stay_quantized", test_wide_rows_stay_quantized},
	{"kv_carve_refuses_small_arena", test_kv_carve_refuses_small_arena},
};

const dd_test_suite llmcpu_model_suite = {"llmcpu_model", llmcpu_model_cases,
                                          sizeof llmcpu_model_cases / sizeof llmcpu_model_cases[0]};
