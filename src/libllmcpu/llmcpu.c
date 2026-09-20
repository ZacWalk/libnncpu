/* llmcpu.c - the public API's glue for models, tokens, sessions and embeddings: argument checks, the model's fixed
 * description, the bounded tokenization, and the calls into tokenizer.c, session.c and model_forward.c.
 * AVX2-compiled: every function here takes a model or a session, which only a CPU that passed the gate in baseline.c
 * can have. Nothing here computes anything. Not fenced.
 *
 * Reads: the caller's arguments, and the model or session they name.
 * Writes: the outputs the caller passes, a session's cancel cell (atomically), and the scratch arenas the caller passes,
 *   restored before each call returns.
 */

#include "llmcpu.h"

#include "atomic.h"
#include "model.h"
#include "model_forward.h"
#include "session.h"
#include "tokenizer.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* ---- helpers ------------------------------------------------------------------------------------------------ */

static bool valid_sampler(const llmcpu_sampler_params* p)
{
	return isfinite(p->temperature) && p->temperature >= 0.0f && p->top_k >= 0 && isfinite(p->top_p) &&
	       p->top_p >= 0.0f && p->top_p <= 1.0f && isfinite(p->min_p) && p->min_p >= 0.0f && p->min_p <= 1.0f;
}

static dd_status invalid_sampler(dd_error* error, const char* function)
{
	char text[160];
	(void)snprintf(text, sizeof text, "%s: temperature must be >= 0, top_k >= 0, and top_p and min_p in [0, 1]",
	               function);
	return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr(text));
}

static llmcpu_generate_params generate_params(const llmcpu_generate_params* p)
{
	return p != NULL ? *p : llmcpu_generate_default_params();
}

/* The checks every generating call makes before it starts: a session, a scratch arena when it needs one, a max_tokens
 * of at least 0 and a valid sampler. */
static dd_status generate_checks(const llmcpu_session* session, bool needs_scratch, const dd_arena* scratch,
                                 const llmcpu_generate_params* p, const char* function, dd_error* error)
{
	char text[160];
	if (session == NULL || (needs_scratch && scratch == NULL))
	{
		(void)snprintf(text, sizeof text, "%s needs a session%s", function,
		               needs_scratch ? " and a scratch arena" : "");
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr(text));
	}
	if (p->max_tokens < 0)
	{
		(void)snprintf(text, sizeof text, "%s: max_tokens must not be negative", function);
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr(text));
	}
	if (!valid_sampler(&p->sampler))
	{
		return invalid_sampler(error, function);
	}
	return DD_OK;
}

/* ---- the model ---------------------------------------------------------------------------------------------- */

void llmcpu_model_describe(const llmcpu_model* model, llmcpu_model_info* info)
{
	LLMCPU_CHECK(model != NULL && info != NULL);
	memset(info, 0, sizeof *info);
	info->n_params = model->n_params;
	info->file_bytes = model->file_bytes;
	info->resident_bytes = model->resident_bytes;
	info->block_bytes = (uint64_t)model->block_bytes;
	info->n_vocab = model->hparams.n_vocab;
	info->n_ctx_train = model->hparams.n_ctx;
	info->n_embd = model->hparams.n_embd;
	info->n_layer = model->hparams.n_layer;
	info->n_head = model->hparams.n_head;
	info->n_head_kv = model->hparams.n_head_kv;
	info->n_embd_out = model->hparams.n_embd_out;
	info->n_embd_target = model->hparams.n_embd_target;
	info->weights = model->weights;
	info->has_chat_template = model->has_chat_template;
	info->translator = model->translator;
	info->has_thinking = model->has_thinking;
	info->name = model->name;
	info->architecture = model->arch;
}

/* ---- tokens ------------------------------------------------------------------------------------------------- */

llmcpu_token llmcpu_token_bos(const llmcpu_model* model)
{
	return model != NULL ? model->tokenizer.bos_id : LLMCPU_TOKEN_NULL;
}

llmcpu_token llmcpu_token_eos(const llmcpu_model* model)
{
	return model != NULL ? model->tokenizer.eos_id : LLMCPU_TOKEN_NULL;
}

bool llmcpu_token_is_eog(const llmcpu_model* model, llmcpu_token token)
{
	return model != NULL && llmcpu_tokenizer_is_eog(&model->tokenizer, token);
}

/* Counted first, so that a slice too small is refused with nothing written. */
dd_status llmcpu_tokenize(const llmcpu_model* model, dd_string text, bool add_bos, dd_arena* scratch,
                          llmcpu_slice_token tokens, size_t* count, dd_error* error)
{
	size_t needed = 0;
	size_t written = 0;
	dd_status st;
	if (model == NULL || scratch == NULL || count == NULL)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("llmcpu_tokenize needs a model, a scratch arena and a place for the count"));
	}
	st = llmcpu_tokenizer_encode(&model->tokenizer, text, add_bos, (llmcpu_slice_token){NULL, 0}, &needed, scratch,
	                             error);
	if (st != DD_OK)
	{
		return st;
	}
	*count = needed;
	if (needed > tokens.len)
	{
		return DD_TOO_SMALL;
	}
	st = llmcpu_tokenizer_encode(&model->tokenizer, text, add_bos, tokens, &written, scratch, error);
	if (st != DD_OK)
	{
		return st;
	}
	LLMCPU_CHECK(written == needed);
	return DD_OK;
}

dd_string llmcpu_token_piece(const llmcpu_model* model, llmcpu_token token)
{
	if (model == NULL || !llmcpu_tokenizer_valid(&model->tokenizer, token))
	{
		return dd_string_make(NULL, 0);
	}
	return llmcpu_tokenizer_piece(&model->tokenizer, token);
}

dd_string llmcpu_token_text(const llmcpu_model* model, llmcpu_token token)
{
	if (model == NULL || !llmcpu_tokenizer_valid(&model->tokenizer, token))
	{
		return dd_string_make(NULL, 0);
	}
	return llmcpu_tokenizer_token(&model->tokenizer, token);
}

/* ---- sessions ----------------------------------------------------------------------------------------------- */

void llmcpu_session_reset(llmcpu_session* session)
{
	if (session != NULL)
	{
		llmcpu_session_do_reset(session);
	}
}

int32_t llmcpu_session_n_ctx(const llmcpu_session* session)
{
	return session != NULL ? session->cache.n_ctx : 0;
}

int32_t llmcpu_session_n_past(const llmcpu_session* session)
{
	return session != NULL ? (int32_t)session->n_tokens : 0;
}

dd_status llmcpu_session_eval(llmcpu_session* session, llmcpu_view_token tokens, dd_error* error)
{
	if (session == NULL)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, (dd_string)DD_STR("llmcpu_session_eval: no session"));
	}
	llmcpu_atomic_store_u32(&session->cancel, 0u);
	return llmcpu_session_do_eval(session, tokens, error);
}

dd_view_f32 llmcpu_session_logits(llmcpu_session* session)
{
	dd_view_f32 none = {NULL, 0};
	if (session == NULL)
	{
		return none;
	}
	/* Rebuilding a prediction lost to an earlier cancel is cancellable work of this call, not a reason to fail it. */
	llmcpu_atomic_store_u32(&session->cancel, 0u);
	return llmcpu_session_do_logits(session);
}

dd_status llmcpu_session_sample(llmcpu_session* session, const llmcpu_sampler_params* params, llmcpu_token* token,
                                dd_error* error)
{
	llmcpu_sampler_params p;
	if (session == NULL || token == NULL)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("llmcpu_session_sample needs a session and a place for the token"));
	}
	p = params != NULL ? *params : llmcpu_sampler_default_params();
	if (!valid_sampler(&p))
	{
		return invalid_sampler(error, "llmcpu_session_sample");
	}
	llmcpu_atomic_store_u32(&session->cancel, 0u);
	return llmcpu_session_do_sample(session, &p, token, error);
}

dd_status llmcpu_session_generate(llmcpu_session* session, llmcpu_view_token prompt,
                                  const llmcpu_generate_params* params, llmcpu_generate_result* result, dd_error* error)
{
	const llmcpu_generate_params p = generate_params(params);
	llmcpu_generate_result r;
	dd_status st = generate_checks(session, false, NULL, &p, "llmcpu_session_generate", error);
	if (st != DD_OK)
	{
		return st;
	}
	llmcpu_atomic_store_u32(&session->cancel, 0u);
	memset(&r, 0, sizeof r);
	st = llmcpu_session_do_generate(session, prompt, &p, &r, error);
	if (result != NULL)
	{
		*result = r;
	}
	return st;
}

dd_status llmcpu_session_chat(llmcpu_session* session, dd_string message, const llmcpu_generate_params* params,
                              dd_arena* scratch, llmcpu_generate_result* result, dd_error* error)
{
	const llmcpu_generate_params p = generate_params(params);
	llmcpu_generate_result r;
	dd_status st = generate_checks(session, true, scratch, &p, "llmcpu_session_chat", error);
	if (st != DD_OK)
	{
		return st;
	}
	llmcpu_atomic_store_u32(&session->cancel, 0u);
	memset(&r, 0, sizeof r);
	st = llmcpu_session_do_chat(session, message, &p, scratch, &r, error);
	if (result != NULL)
	{
		*result = r;
	}
	return st;
}

dd_status llmcpu_session_translate(llmcpu_session* session, dd_string text, dd_string source, dd_string target,
                                   const llmcpu_generate_params* params, dd_arena* scratch,
                                   llmcpu_generate_result* result, dd_error* error)
{
	const llmcpu_generate_params p = generate_params(params);
	llmcpu_generate_result r;
	dd_status st = generate_checks(session, true, scratch, &p, "llmcpu_session_translate", error);
	if (st != DD_OK)
	{
		return st;
	}
	llmcpu_atomic_store_u32(&session->cancel, 0u);
	memset(&r, 0, sizeof r);
	st = llmcpu_session_do_translate(session, text, source, target, &p, scratch, &r, error);
	if (result != NULL)
	{
		*result = r;
	}
	return st;
}

void llmcpu_session_cancel(llmcpu_session* session)
{
	if (session != NULL)
	{
		llmcpu_atomic_store_u32(&session->cancel, 1u);
	}
}

/* ---- embeddings --------------------------------------------------------------------------------------------- */

dd_status llmcpu_embed(const llmcpu_model* model, dd_string text, dd_arena* scratch, dd_slice_f32 out, dd_error* error)
{
	if (model == NULL || scratch == NULL)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, (dd_string)DD_STR("llmcpu_embed needs a model and a scratch arena"));
	}
	if (model->hparams.n_embd_out == 0)
	{
		return dd_fail(error, DD_UNSUPPORTED,
		               (dd_string)DD_STR("llmcpu_embed: the model generates text; it cannot embed"));
	}
	if (out.len == 0 || out.len > (size_t)model->hparams.n_embd_out || out.p == NULL)
	{
		char message[160];
		(void)snprintf(message, sizeof message, "llmcpu_embed: out must hold between 1 and %" PRId32 " values",
		               model->hparams.n_embd_out);
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr(message));
	}
	return llmcpu_model_embed(model, text, scratch, out, error);
}
