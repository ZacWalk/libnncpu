// llmcpu — the C API (llmcpu.h) for models and sessions: argument checks,
// exception containment and handle ownership around the model and session
// engines. The functions that need no model, and the CPU gate in front of
// llmcpu_model_load(), are in baseline.cpp. Nothing in here computes anything.

#include "llmcpu.h"

#include "model.h"
#include "session.h"

#include <cstring>
#include <memory>
#include <new>
#include <string>

namespace
{
	llmcpu_status invalid(const char* what)
	{
		llmcpu_fail(LLMCPU_ERR_INVALID_ARGUMENT, "%s", what);
		return LLMCPU_ERR_INVALID_ARGUMENT;
	}

	// C callers cannot catch C++ exceptions, so none may cross the API.
	// The library only throws std::bad_alloc in practice.
	template <typename F> llmcpu_status guarded(F&& body)
	{
		try
		{
			return body();
		}
		catch (const std::bad_alloc&)
		{
			llmcpu_fail(LLMCPU_ERR_OUT_OF_MEMORY, "out of memory");
			return LLMCPU_ERR_OUT_OF_MEMORY;
		}
		catch (const std::exception& e)
		{
			llmcpu_fail(LLMCPU_ERR_INVALID_ARGUMENT, "internal error: %s", e.what());
			return LLMCPU_ERR_INVALID_ARGUMENT;
		}
	}

	llmcpu_generate_params generate_params(const llmcpu_generate_params* p)
	{
		return p ? *p : llmcpu_generate_default_params();
	}

	bool finite_float(const float value)
	{
		uint32_t bits;
		std::memcpy(&bits, &value, sizeof(bits));
		return (bits & 0x7F800000u) != 0x7F800000u;
	}

	bool valid_sampler(const llmcpu_sampler_params& p)
	{
		return finite_float(p.temperature) && p.temperature >= 0.0f && p.top_k >= 0 && finite_float(p.top_p) &&
		       p.top_p >= 0.0f && p.top_p <= 1.0f && finite_float(p.min_p) && p.min_p >= 0.0f && p.min_p <= 1.0f;
	}

	llmcpu_status invalid_sampler(const char* function)
	{
		llmcpu_fail(LLMCPU_ERR_INVALID_ARGUMENT, "%s: temperature must be >= 0, top_k >= 0, and top_p/min_p in [0, 1]",
		            function);
		return LLMCPU_ERR_INVALID_ARGUMENT;
	}
}

// llmcpu_model_load(), once baseline.cpp has checked the CPU.
llmcpu_status llmcpu_model_load_avx(const char* path, const llmcpu_model_params* params, llmcpu_model** model)
{
	if (model) *model = nullptr;
	if (!path || !*path || !model) return invalid("llmcpu_model_load needs a path and somewhere to put the model");
	const llmcpu_model_params p = params ? *params : llmcpu_model_default_params();
	return guarded([&]
	{
		auto m = std::make_unique<llmcpu_model>();
		if (!model_load(path, *m, p.weights, p.progress, p.progress_user)) return llmcpu_last_status();
		*model = m.release();
		return LLMCPU_OK;
	});
}

extern "C"
{

// ---- models -------------------------------------------------------------

void llmcpu_model_free(llmcpu_model* model)
{
	delete model;
}

llmcpu_model_info llmcpu_model_get_info(const llmcpu_model* model)
{
	llmcpu_model_info info{};
	if (!model) return info;
	const auto& h = model->hparams;
	info.name = model->name.c_str();
	info.architecture = h.arch.c_str();
	info.weights = model->weights;
	info.n_vocab = h.n_vocab;
	info.n_ctx_train = h.n_ctx;
	info.n_embd = h.n_embd;
	info.n_layer = h.n_layer;
	info.n_head = h.n_head;
	info.n_head_kv = h.n_head_kv;
	info.n_params = model->n_params;
	info.file_bytes = model->gguf.mapped_size;
	info.resident_bytes = model->decoded_bytes;
	info.has_chat_template = model->vocab.chat != chat_format::none && h.n_embd_out == 0 && h.n_embd_target == 0;
	info.n_embd_out = h.n_embd_out;
	info.translator = !model->vocab.languages.empty();
	info.n_embd_target = h.n_embd_target;
	info.has_thinking = info.has_chat_template && (model->vocab.can_think || model->vocab.always_thinks);
	return info;
}

// ---- tokens -------------------------------------------------------------

llmcpu_token llmcpu_token_bos(const llmcpu_model* model)
{
	return model ? model->vocab.bos_id : LLMCPU_TOKEN_NULL;
}
llmcpu_token llmcpu_token_eos(const llmcpu_model* model)
{
	return model ? model->vocab.eos_id : LLMCPU_TOKEN_NULL;
}

bool llmcpu_token_is_eog(const llmcpu_model* model, const llmcpu_token token)
{
	return model && vocab_is_eog(model->vocab, token);
}

int32_t llmcpu_tokenize(const llmcpu_model* model, const char* text, const size_t length, const bool add_bos,
                        llmcpu_token* tokens, const int32_t capacity)
{
	if (!model || (!text && length > 0) || capacity < 0 || (!tokens && capacity > 0))
	{
		invalid("llmcpu_tokenize: invalid arguments");
		return -1;
	}
	int32_t n = -1;
	const llmcpu_status st = guarded([&]
	{
		const std::vector<int> ids = vocab_tokenize(model->vocab, std::string(text ? text : "", length), add_bos);
		n = static_cast<int32_t>(ids.size());
		const int32_t copy = n < capacity ? n : capacity;
		for (int32_t i = 0; i < copy; ++i) tokens[i] = ids[i];
		return LLMCPU_OK;
	});
	return st == LLMCPU_OK ? n : -1;
}

int32_t llmcpu_token_to_piece(const llmcpu_model* model, const llmcpu_token token, char* buffer, const int32_t capacity)
{
	if (!model || !model->vocab.valid(token) || capacity < 0 || (!buffer && capacity > 0))
	{
		invalid("llmcpu_token_to_piece: invalid arguments");
		return -1;
	}
	const std::string& piece = vocab_piece(model->vocab, token);
	const int32_t n = static_cast<int32_t>(piece.size());
	if (n > 0 && capacity > 0) std::memcpy(buffer, piece.data(), static_cast<size_t>(n < capacity ? n : capacity));
	return n;
}

const char* llmcpu_token_text(const llmcpu_model* model, const llmcpu_token token)
{
	if (!model || !model->vocab.valid(token)) return nullptr;
	return model->vocab.tokens[static_cast<size_t>(token)].c_str();
}

// ---- sessions -------------------------------------------------------------

llmcpu_status llmcpu_session_create(const llmcpu_model* model, const llmcpu_session_params* params,
                                    llmcpu_session** session)
{
	if (session) *session = nullptr;
	if (!model || !session) return invalid("llmcpu_session_create needs a model and somewhere to put the session");
	const llmcpu_session_params p = params ? *params : llmcpu_session_default_params();
	if (p.n_ctx < 0) return invalid("llmcpu_session_create: n_ctx must not be negative");
	if (p.n_draft < 0) return invalid("llmcpu_session_create: n_draft must not be negative");
	if (p.kv_type != LLMCPU_KV_BF16 && p.kv_type != LLMCPU_KV_F32)
		return invalid("llmcpu_session_create: kv_type must be LLMCPU_KV_BF16 or LLMCPU_KV_F32");
	return guarded([&]
	{
		auto s = std::make_unique<llmcpu_session>();
		if (!session_init(*s, *model, p)) return llmcpu_last_status();
		*session = s.release();
		return LLMCPU_OK;
	});
}

void llmcpu_session_free(llmcpu_session* session)
{
	delete session;
}

void llmcpu_session_reset(llmcpu_session* session)
{
	if (session) session_reset(*session);
}

int32_t llmcpu_session_n_ctx(const llmcpu_session* session)
{
	return session ? session->cache.n_ctx : 0;
}

int32_t llmcpu_session_n_past(const llmcpu_session* session)
{
	return session ? static_cast<int32_t>(session->tokens.size()) : 0;
}

llmcpu_status llmcpu_session_eval(llmcpu_session* session, const llmcpu_token* tokens, const int32_t n_tokens)
{
	if (!session) return invalid("llmcpu_session_eval: no session");
	session->cancel.store(false);
	return guarded([&] { return session_eval(*session, tokens, n_tokens); });
}

const float* llmcpu_session_logits(llmcpu_session* session)
{
	if (!session) return nullptr;
	// Rebuilding a prediction lost to an earlier cancel is cancellable work
	// of this call, not a reason to fail it.
	session->cancel.store(false);
	const float* out = nullptr;
	guarded([&]
	{
		out = session_logits(*session);
		return LLMCPU_OK;
	});
	return out;
}

llmcpu_token llmcpu_session_sample(llmcpu_session* session, const llmcpu_sampler_params* params)
{
	if (!session) return LLMCPU_TOKEN_NULL;
	const llmcpu_sampler_params p = params ? *params : llmcpu_sampler_default_params();
	if (!valid_sampler(p))
	{
		invalid_sampler("llmcpu_session_sample");
		return LLMCPU_TOKEN_NULL;
	}
	session->cancel.store(false);
	llmcpu_token tok = LLMCPU_TOKEN_NULL;
	guarded([&]
	{
		tok = session_sample(*session, p);
		return LLMCPU_OK;
	});
	return tok;
}

llmcpu_status llmcpu_session_generate(llmcpu_session* session, const llmcpu_token* prompt, const int32_t n_prompt,
                                      const llmcpu_generate_params* params, llmcpu_generate_result* result)
{
	if (!session) return invalid("llmcpu_session_generate: no session");
	if (params && params->max_tokens < 0) return invalid("llmcpu_session_generate: max_tokens must not be negative");
	const llmcpu_generate_params p = generate_params(params);
	if (!valid_sampler(p.sampler)) return invalid_sampler("llmcpu_session_generate");
	session->cancel.store(false);
	llmcpu_generate_result r{};
	const llmcpu_status st = guarded([&] { return session_generate(*session, prompt, n_prompt, p, r); });
	if (result) *result = r;
	return st;
}

llmcpu_status llmcpu_session_chat(llmcpu_session* session, const char* message, const llmcpu_generate_params* params,
                                  llmcpu_generate_result* result)
{
	if (!session || !message) return invalid("llmcpu_session_chat needs a session and a message");
	if (params && params->max_tokens < 0) return invalid("llmcpu_session_chat: max_tokens must not be negative");
	const llmcpu_generate_params p = generate_params(params);
	if (!valid_sampler(p.sampler)) return invalid_sampler("llmcpu_session_chat");
	session->cancel.store(false);
	llmcpu_generate_result r{};
	const llmcpu_status st = guarded([&] { return session_chat(*session, message, p, r); });
	if (result) *result = r;
	return st;
}

llmcpu_status llmcpu_session_translate(llmcpu_session* session, const char* text, const char* source,
                                       const char* target, const llmcpu_generate_params* params,
                                       llmcpu_generate_result* result)
{
	if (!session || !text || !source || !target)
		return invalid("llmcpu_session_translate needs a session, the text, and both languages");
	if (params && params->max_tokens < 0) return invalid("llmcpu_session_translate: max_tokens must not be negative");
	const llmcpu_generate_params p = generate_params(params);
	if (!valid_sampler(p.sampler)) return invalid_sampler("llmcpu_session_translate");
	session->cancel.store(false);
	llmcpu_generate_result r{};
	const llmcpu_status st = guarded([&] { return session_translate(*session, text, source, target, p, r); });
	if (result) *result = r;
	return st;
}

void llmcpu_session_cancel(llmcpu_session* session)
{
	if (session) session->cancel.store(true, std::memory_order_relaxed);
}

// ---- embeddings -------------------------------------------------------------

llmcpu_status llmcpu_embed(const llmcpu_model* model, const char* text, const size_t length, float* out,
                           const int32_t n_out)
{
	if (!model || (!text && length > 0) || !out || n_out <= 0)
		return invalid("llmcpu_embed needs a model, the text, and room for at least one value");
	return guarded([&]
	{
		if (!model_embed(*model, std::string(text ? text : "", length), out, n_out)) return llmcpu_last_status();
		return LLMCPU_OK;
	});
}

} // extern "C"
