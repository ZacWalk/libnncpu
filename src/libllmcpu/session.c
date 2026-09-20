/* session.c - a session: its block and its size, init, create and destroy; the context and its evaluation in prefill
 * batches, the sampler and its random stream, generation with its stop rules and its streams, the MTP draft and verify
 * round, the rewind rules, and the chat and translation turns. llmcpu.c wraps the calls in the public API.
 *
 * Reads: the model and its tokenizer, read only; the session's block; the model's host's clock, for the timings.
 * Writes: the session's block, its profile when it has one, and the caller's scratch arena, where a turn's text is
 *   built and which the call restores before it returns.
 * Fenced: none. The cancel cell is read through atomic.h.
 */

#include "session.h"

#include "atomic.h"
#include "model_forward.h"
#include "runtime.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

enum
{
	SESSION_ALIGN = 16 /* the alignment of every part of a session's block */
};

/* A guess the drafter gives less than this probability ends the round: it is rarely kept, and checking it costs more
 * than it saves. */
static const float llmcpu_session_draft_p_min = 0.7f;

static const uint8_t k_replacement[3] = {0xEF, 0xBF, 0xBD}; /* U+FFFD */

/* ---- helpers --------------------------------------------------------------------------------- */

static bool cancelled(const llmcpu_session* s)
{
	return llmcpu_atomic_load_u32(&s->cancel) != 0;
}

static double ms_since(const llmcpu_session* s, uint64_t t0_ns)
{
	const uint64_t now = llmcpu_host_now(&s->model->host);
	return now >= t0_ns ? (double)(now - t0_ns) / 1e6 : 0.0;
}

static llmcpu_view_token token_view(const llmcpu_token* p, size_t len)
{
	llmcpu_view_token v;
	v.p = p;
	v.len = len;
	return v;
}

static int32_t min_i32(int32_t a, int32_t b)
{
	return a < b ? a : b;
}

static uint8_t ascii_lower(uint8_t c)
{
	return (c >= 'A' && c <= 'Z') ? (uint8_t)(c - 'A' + 'a') : c;
}

static bool equal_ascii_lower(dd_string a, dd_string b)
{
	if (a.len != b.len)
	{
		return false;
	}
	for (size_t i = 0; i < a.len; ++i)
	{
		if (ascii_lower(a.p[i]) != ascii_lower(b.p[i]))
		{
			return false;
		}
	}
	return true;
}

static void copy_f32(dd_slice_f32 dst, dd_slice_f32 src)
{
	LLMCPU_CHECK(dst.len == src.len);
	if (src.len != 0)
	{
		memcpy(dst.p, src.p, src.len * sizeof(float));
	}
}

/* ---- the sampler's random stream: std::mt19937_64, seeded, twisted and tempered as specified ---- */

enum
{
	RNG_M = 156
};

static const uint64_t rng_upper = UINT64_C(0xFFFFFFFF80000000);
static const uint64_t rng_lower = UINT64_C(0x000000007FFFFFFF);
static const uint64_t rng_matrix = UINT64_C(0xB5026F5AA96619E9);

void llmcpu_rng_seed(llmcpu_rng* rng, uint64_t seed)
{
	rng->state[0] = seed;
	for (size_t i = 1; i < LLMCPU_RNG_WORDS; ++i)
	{
		const uint64_t prev = rng->state[i - 1];
		rng->state[i] = UINT64_C(6364136223846793005) * (prev ^ (prev >> 62)) + (uint64_t)i;
	}
	rng->next = LLMCPU_RNG_WORDS;
}

static uint64_t rng_twist_word(uint64_t upper_source, uint64_t lower_source)
{
	const uint64_t y = (upper_source & rng_upper) | (lower_source & rng_lower);
	return (y >> 1) ^ ((y & 1) != 0 ? rng_matrix : 0);
}

static void rng_twist(llmcpu_rng* rng)
{
	uint64_t* mt = rng->state;
	size_t i = 0;
	for (; i < LLMCPU_RNG_WORDS - RNG_M; ++i)
	{
		mt[i] = mt[i + RNG_M] ^ rng_twist_word(mt[i], mt[i + 1]);
	}
	for (; i < LLMCPU_RNG_WORDS - 1; ++i)
	{
		mt[i] = mt[(i + RNG_M) - LLMCPU_RNG_WORDS] ^ rng_twist_word(mt[i], mt[i + 1]);
	}
	mt[LLMCPU_RNG_WORDS - 1] = mt[RNG_M - 1] ^ rng_twist_word(mt[LLMCPU_RNG_WORDS - 1], mt[0]);
	rng->next = 0;
}

static uint64_t rng_next(llmcpu_rng* rng)
{
	if (rng->next >= LLMCPU_RNG_WORDS)
	{
		rng_twist(rng);
	}
	uint64_t y = rng->state[rng->next++];
	y ^= (y >> 29) & UINT64_C(0x5555555555555555);
	y ^= (y << 17) & UINT64_C(0x71D67FFFEDA60000);
	y ^= (y << 37) & UINT64_C(0xFFF7EEE000000000);
	y ^= y >> 43;
	return y;
}

/* The top 53 bits of one word, scaled by 2^-53: the draw the MSVC standard library makes for a 64-bit engine, which the
 * original's Windows build used. (libstdc++ divides the whole word by 2^64 and rounds instead.) */
double llmcpu_rng_uniform(llmcpu_rng* rng)
{
	return (double)(rng_next(rng) >> 11) * (1.0 / 9007199254740992.0);
}

/* ---- the sampler: top-k, top-p and min-p on the model's distribution, then temperature and one draw ---- */

/* Whether `a` ranks before `b`: the higher logit first, and for equal logits the lower token. The order is total,
 * so the candidates kept and their order do not depend on the algorithm that finds them. */
static bool candidate_before(llmcpu_candidate a, llmcpu_candidate b)
{
	return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}

/* The first n of the session's candidates. */
static llmcpu_slice_candidate candidates_first(const llmcpu_session* s, size_t n)
{
	llmcpu_slice_candidate c;
	LLMCPU_CHECK(n <= s->candidates.len);
	c.p = s->candidates.p;
	c.len = n;
	return c;
}

/* A max-heap under candidate_before: the root is the candidate that ranks last. Sifts c.p[i] down within c. */
static void candidate_sift_down(llmcpu_slice_candidate c, size_t i)
{
	for (;;)
	{
		size_t last = i;
		const size_t l = 2 * i + 1;
		const size_t r = 2 * i + 2;
		if (l < c.len && candidate_before(c.p[last], c.p[l]))
		{
			last = l;
		}
		if (r < c.len && candidate_before(c.p[last], c.p[r]))
		{
			last = r;
		}
		if (last == i)
		{
			return;
		}
		const llmcpu_candidate t = c.p[i];
		c.p[i] = c.p[last];
		c.p[last] = t;
		i = last;
	}
}

/* Sifts the last of c up into the heap the others make. */
static void candidate_sift_up(llmcpu_slice_candidate c)
{
	LLMCPU_CHECK(c.len > 0);
	size_t i = c.len - 1;
	while (i > 0)
	{
		const size_t parent = (i - 1) / 2;
		if (!candidate_before(c.p[parent], c.p[i]))
		{
			return;
		}
		const llmcpu_candidate t = c.p[parent];
		c.p[parent] = c.p[i];
		c.p[i] = t;
		i = parent;
	}
}

/* Heapsort into candidate_before order: the best first. */
static void candidate_sort(llmcpu_slice_candidate c)
{
	for (size_t i = c.len / 2; i > 0; --i)
	{
		candidate_sift_down(c, i - 1);
	}
	for (size_t end = c.len; end > 1; --end)
	{
		const llmcpu_candidate t = c.p[0];
		c.p[0] = c.p[end - 1];
		c.p[end - 1] = t;
		c.len = end - 1;
		candidate_sift_down(c, 0);
	}
}

llmcpu_token llmcpu_session_sample_logits(llmcpu_session* s, dd_view_f32 logits, const llmcpu_sampler_params* p)
{
	const int32_t n_vocab = s->model->hparams.n_vocab;
	llmcpu_candidate* cand = s->candidates.p;
	size_t n = 0;
	const int32_t k = (p->top_k > 0 && p->top_k < n_vocab) ? p->top_k : n_vocab;
	LLMCPU_CHECK(logits.len == (size_t)n_vocab && s->candidates.len >= logits.len);
	/* Non-finite logits (from corrupt weights, or an overflow) have no order or probability to sample from. */
	for (size_t i = 0; i < logits.len; ++i)
	{
		if (!isfinite(logits.p[i]))
		{
			return LLMCPU_TOKEN_NULL;
		}
	}
	if (k < n_vocab)
	{
		/* The k best so far, in a heap whose root is the worst of them. */
		for (int32_t i = 0; i < n_vocab; ++i)
		{
			if ((int32_t)n < k)
			{
				cand[n].logit = logits.p[i];
				cand[n].id = i;
				++n;
				candidate_sift_up(candidates_first(s, n));
			}
			else if (logits.p[i] > cand[0].logit)
			{
				cand[0].logit = logits.p[i];
				cand[0].id = i;
				candidate_sift_down(candidates_first(s, n), 0);
			}
		}
	}
	else
	{
		for (int32_t i = 0; i < n_vocab; ++i)
		{
			cand[i].logit = logits.p[i];
			cand[i].id = i;
		}
		n = (size_t)n_vocab;
	}
	candidate_sort(candidates_first(s, n));
	if (n == 0)
	{
		return LLMCPU_TOKEN_NULL;
	}

	/* Probabilities at temperature 1, for the truncation rules. */
	float* prob = s->probs.p;
	const float top = cand[0].logit;
	double sum = 0;
	for (size_t i = 0; i < n; ++i)
	{
		prob[i] = expf(cand[i].logit - top);
		sum += (double)prob[i];
	}
	size_t keep = n;
	if (p->top_p < 1.0f)
	{
		double cum = 0;
		for (size_t i = 0; i < keep; ++i)
		{
			cum += (double)prob[i] / sum;
			if (cum >= (double)p->top_p)
			{
				keep = i + 1;
				break;
			}
		}
	}
	if (p->min_p > 0.0f)
	{
		const float floor_p = p->min_p * prob[0];
		size_t i = 1;
		while (i < keep && prob[i] >= floor_p)
		{
			++i;
		}
		keep = i;
	}

	/* Temperature over the survivors, then one uniform draw. */
	const double inv_t = 1.0 / (double)p->temperature;
	double total = 0;
	for (size_t i = 0; i < keep; ++i)
	{
		prob[i] = (float)exp((double)(cand[i].logit - top) * inv_t);
		total += (double)prob[i];
	}
	double r = llmcpu_rng_uniform(&s->rng) * total;
	for (size_t i = 0; i < keep; ++i)
	{
		r -= (double)prob[i];
		if (r <= 0)
		{
			return cand[i].id;
		}
	}
	return cand[keep - 1].id;
}

/* ---- text out: valid UTF-8 in whole characters ---------------------------------------------- */

size_t llmcpu_utf8_take(dd_view_u8 pending, bool final, dd_slice_u8 out, size_t* out_len)
{
	LLMCPU_CHECK(pending.len <= out.len / 3);
	size_t i = 0;
	size_t w = 0;
	while (i < pending.len)
	{
		/* The length from the lead byte, and the range of the second byte, per RFC 3629: no overlong forms,
		 * surrogates or code points past U+10FFFF. */
		const uint8_t c = pending.p[i];
		size_t len = 0;
		uint8_t lo = 0x80;
		uint8_t hi = 0xBF;
		if (c < 0x80)
		{
			len = 1;
		}
		else if (c >= 0xC2 && c <= 0xDF)
		{
			len = 2;
		}
		else if (c == 0xE0)
		{
			len = 3;
			lo = 0xA0;
		}
		else if (c == 0xED)
		{
			len = 3;
			hi = 0x9F;
		}
		else if (c >= 0xE1 && c <= 0xEF)
		{
			len = 3;
		}
		else if (c == 0xF0)
		{
			len = 4;
			lo = 0x90;
		}
		else if (c == 0xF4)
		{
			len = 4;
			hi = 0x8F;
		}
		else if (c >= 0xF1 && c <= 0xF3)
		{
			len = 4;
		}
		if (len == 0)
		{
			memcpy(out.p + w, k_replacement, sizeof k_replacement);
			w += sizeof k_replacement;
			++i;
			continue;
		}
		size_t k = 1;
		bool broken = false;
		while (k < len && i + k < pending.len)
		{
			const uint8_t b = pending.p[i + k];
			if (b < (k == 1 ? lo : 0x80) || b > (k == 1 ? hi : 0xBF))
			{
				broken = true;
				break;
			}
			++k;
		}
		if (k == len)
		{
			memcpy(out.p + w, pending.p + i, len);
			w += len;
		}
		else if (!broken && !final)
		{
			break; /* the rest of this character has not arrived yet */
		}
		else
		{
			memcpy(out.p + w, k_replacement, sizeof k_replacement);
			w += sizeof k_replacement;
		}
		i += k;
	}
	*out_len = w;
	return i;
}

/* A stream hands the session's text to a callback, carrying the bytes of an unfinished character between calls. */
typedef struct text_stream
{
	llmcpu_text_fn* callback;
	void* ctx;
	uint8_t* pending; /* the bytes carried over: the start of a character that has not fully arrived */
	size_t* pending_len;
	bool stopped; /* the callback asked to stop; it is not called again */
} text_stream;

/* Adds `piece` to what the stream carries and hands on the valid text that completes. False once the callback has asked
 * to stop. Without a callback nothing is kept. */
static bool stream_write(text_stream* st, dd_slice_u8 work, dd_slice_u8 ready, dd_string piece, bool final)
{
	if (st->callback == NULL || st->stopped)
	{
		return !st->stopped;
	}
	const size_t carried = *st->pending_len;
	const size_t n = carried + piece.len;
	LLMCPU_CHECK(n <= work.len);
	if (carried != 0)
	{
		memcpy(work.p, st->pending, carried);
	}
	if (piece.len != 0)
	{
		memcpy(work.p + carried, piece.p, piece.len);
	}
	size_t ready_len = 0;
	const size_t used = llmcpu_utf8_take(dd_view_u8_make(work.p, n), final, ready, &ready_len);
	const size_t left = n - used;
	LLMCPU_CHECK(left <= LLMCPU_UTF8_CARRY);
	if (left != 0)
	{
		memcpy(st->pending, work.p + used, left);
	}
	*st->pending_len = left;
	if (ready_len != 0 && !st->callback(st->ctx, dd_string_make(ready.p, ready_len)))
	{
		st->stopped = true;
	}
	return !st->stopped;
}

/* ---- the reasoning split ---------------------------------------------------------------------- */

static bool is_blank(uint8_t c)
{
	return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

static dd_string trim_text(dd_string s)
{
	size_t a = 0;
	size_t b = s.len;
	while (a < b && is_blank(s.p[a]))
	{
		++a;
	}
	while (b > a && is_blank(s.p[b - 1]))
	{
		--b;
	}
	return llmcpu_string_sub(s, a, b - a);
}

void llmcpu_thought_split_start(llmcpu_thought_split* split, const llmcpu_tokenizer* tok, llmcpu_view_token context)
{
	*split = (llmcpu_thought_split){.open = -1, .close = -1};
	split->open = tok->tok_thought_open;
	split->close = tok->tok_thought_close;
	split->label = tok->thought_label;
	if (split->open < 0 || split->close < 0)
	{
		return;
	}
	/* Back to the current turn's last marker, then forward over what has been shown since, for a name line or newlines
	 * still to be dropped. */
	size_t at = context.len;
	for (; at > 0; --at)
	{
		const llmcpu_token t = context.p[at - 1];
		if (t == split->open || t == split->close)
		{
			break;
		}
		if (t == tok->tok_turn_start)
		{
			return;
		}
	}
	if (at == 0)
	{
		return;
	}
	for (size_t i = at - 1; i < context.len; ++i)
	{
		dd_string shown;
		(void)llmcpu_thought_split_route(split, context.p[i], llmcpu_tokenizer_piece(tok, context.p[i]), &shown);
	}
}

bool llmcpu_thought_split_route(llmcpu_thought_split* split, llmcpu_token token, dd_string piece, dd_string* text)
{
	*text = dd_string_make(NULL, 0);
	if (split->open >= 0 && token == split->open)
	{
		split->inside = true;
		split->skip_line = split->label;
		split->trim = true;
		return true;
	}
	if (split->close >= 0 && token == split->close)
	{
		const bool reasoning = split->inside;
		split->inside = false;
		split->skip_line = false;
		split->trim = true;
		return reasoning;
	}
	size_t i = 0;
	if (split->inside && split->skip_line)
	{
		while (i < piece.len && piece.p[i] != '\n')
		{
			++i;
		}
		if (i == piece.len)
		{
			return true; /* the name line goes on past this piece */
		}
		split->skip_line = false;
		++i;
	}
	if (split->trim)
	{
		while (i < piece.len && (piece.p[i] == '\n' || piece.p[i] == '\r'))
		{
			++i;
		}
		if (i < piece.len)
		{
			split->trim = false;
		}
	}
	*text = llmcpu_string_sub(piece, i, piece.len - i);
	return split->inside;
}

/* ---- text joined in scratch ------------------------------------------------------------------- */

static dd_status join_text(dd_arena* scratch, dd_view_string parts, dd_string* out, dd_error* error)
{
	size_t total = 0;
	for (size_t i = 0; i < parts.len; ++i)
	{
		if (!dd_add_size(total, parts.p[i].len, &total))
		{
			return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("the chat text is too long"));
		}
	}
	*out = dd_string_make(NULL, 0);
	if (total == 0)
	{
		return DD_OK;
	}
	uint8_t* p = (uint8_t*)dd_arena_alloc_uninit(scratch, total, 1);
	if (p == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("out of memory for the chat text"));
	}
	size_t at = 0;
	for (size_t i = 0; i < parts.len; ++i)
	{
		if (parts.p[i].len != 0)
		{
			memcpy(p + at, parts.p[i].p, parts.p[i].len);
		}
		at += parts.p[i].len;
	}
	*out = dd_string_make(p, total);
	return DD_OK;
}

static dd_status copy_scratch(dd_arena* scratch, dd_string text, dd_slice_u8* out, dd_error* error)
{
	*out = (dd_slice_u8){NULL, 0};
	if (text.len == 0)
	{
		return DD_OK;
	}
	uint8_t* p = (uint8_t*)dd_arena_alloc_uninit(scratch, text.len, 1);
	if (p == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("out of memory for the chat text"));
	}
	memcpy(p, text.p, text.len);
	out->p = p;
	out->len = text.len;
	return DD_OK;
}

/* ---- the chat turn ---------------------------------------------------------------------------- */

/* A turn's tokens as they are built: the first out.len of them are written to out, and the rest only counted, so a turn
 * that does not fit is still measured. */
typedef struct turn_tokens
{
	const llmcpu_tokenizer* tok;
	dd_arena* scratch;
	llmcpu_slice_token out;
	size_t len;
	dd_status status;
	dd_error* error;
} turn_tokens;

static void turn_push(turn_tokens* t, llmcpu_token token)
{
	if (t->len < t->out.len)
	{
		t->out.p[t->len] = token;
	}
	++t->len;
}

static void turn_text(turn_tokens* t, dd_string text)
{
	if (t->status != DD_OK)
	{
		return;
	}
	const size_t at = t->len < t->out.len ? t->len : t->out.len;
	llmcpu_slice_token room = {t->out.p != NULL ? t->out.p + at : NULL, t->out.len - at};
	size_t count = 0;
	t->status = llmcpu_tokenizer_encode(t->tok, text, false, room, &count, t->scratch, t->error);
	if (t->status == DD_OK)
	{
		t->len += count;
	}
}

static bool turn_join(turn_tokens* t, dd_view_string parts, dd_string* out)
{
	if (t->status != DD_OK)
	{
		return false;
	}
	t->status = join_text(t->scratch, parts, out, t->error);
	return t->status == DD_OK;
}

static void turn_text_parts(turn_tokens* t, dd_view_string parts)
{
	dd_string joined;
	if (turn_join(t, parts, &joined))
	{
		turn_text(t, joined);
	}
}

static void turn_bos(turn_tokens* t)
{
	if (t->tok->add_bos && t->tok->bos_id >= 0)
	{
		turn_push(t, t->tok->bos_id);
	}
}

/* The turn of each format, written out the way the model's template renders it. */
static void build_turn(turn_tokens* t, llmcpu_view_token context, dd_string system, dd_string message, bool thinking)
{
	const llmcpu_tokenizer* v = t->tok;
	const bool first = context.len == 0;
	const bool think = thinking && v->can_think;
	const bool reply_closed = !first && context.p[context.len - 1] == v->tok_turn_end;

	switch (v->chat)
	{
	case LLMCPU_CHAT_GEMMA:
	{
		/* <start_of_turn>user\n{system\n\n}{message}<end_of_turn>\n<start_of_turn>model\n. Gemma has no system role,
		 * so its template prepends the system text to the first user turn. FunctionGemma gives it a turn of its own:
		 * <start_of_turn>developer\n{system}<end_of_turn>\n. */
		if (first)
		{
			turn_bos(t);
			if (v->developer_turn && system.len != 0)
			{
				turn_push(t, v->tok_turn_start);
				turn_text(t, (dd_string)DD_STR("developer"));
				turn_push(t, v->tok_newline);
				turn_text(t, system);
				turn_push(t, v->tok_turn_end);
				turn_push(t, v->tok_newline);
			}
		}
		else
		{
			if (!reply_closed)
			{
				turn_push(t, v->tok_turn_end);
			}
			turn_push(t, v->tok_newline);
		}
		turn_push(t, v->tok_turn_start);
		turn_text(t, (dd_string)DD_STR("user"));
		turn_push(t, v->tok_newline);
		if (first && system.len != 0 && !v->developer_turn)
		{
			const dd_string parts[] = {system, (dd_string)DD_STR("\n\n"), message};
			turn_text_parts(t, dd_view_string_make(parts, sizeof parts / sizeof parts[0]));
		}
		else
		{
			turn_text(t, message);
		}
		turn_push(t, v->tok_turn_end);
		turn_push(t, v->tok_newline);
		turn_push(t, v->tok_turn_start);
		turn_text(t, (dd_string)DD_STR("model"));
		turn_push(t, v->tok_newline);
		break;
	}

	case LLMCPU_CHAT_GEMMA4:
	{
		/* [<|turn>system\n[<|think|>\n]{system}<turn|>\n]<|turn>user\n{message}<turn|>\n<|turn>model\n
		 * [<|channel>thought\n<channel|>]. With thinking on there is a system turn even without a system prompt, since
		 * <|think|> heads it. */
		if (first)
		{
			turn_bos(t);
			if (system.len != 0 || think)
			{
				turn_push(t, v->tok_turn_start);
				turn_text(t, (dd_string)DD_STR("system"));
				turn_push(t, v->tok_newline);
				if (think)
				{
					turn_push(t, v->tok_think);
					turn_push(t, v->tok_newline);
				}
				if (system.len != 0)
				{
					turn_text(t, system);
				}
				turn_push(t, v->tok_turn_end);
				turn_push(t, v->tok_newline);
			}
		}
		else
		{
			if (!reply_closed)
			{
				turn_push(t, v->tok_turn_end);
			}
			turn_push(t, v->tok_newline);
		}
		turn_push(t, v->tok_turn_start);
		turn_text(t, (dd_string)DD_STR("user"));
		turn_push(t, v->tok_newline);
		turn_text(t, message);
		turn_push(t, v->tok_turn_end);
		turn_push(t, v->tok_newline);
		turn_push(t, v->tok_turn_start);
		turn_text(t, (dd_string)DD_STR("model"));
		turn_push(t, v->tok_newline);
		if (v->empty_thought && !think)
		{
			turn_push(t, v->tok_channel_start);
			turn_text(t, (dd_string)DD_STR("thought\n"));
			turn_push(t, v->tok_channel_end);
		}
		break;
	}

	case LLMCPU_CHAT_LLAMA3:
	{
		/* <|start_header_id|>user<|end_header_id|>\n\n{message}<|eot_id|>
		 * <|start_header_id|>assistant<|end_header_id|>\n\n */
		if (first)
		{
			turn_bos(t);
			if (system.len != 0)
			{
				turn_push(t, v->tok_turn_start);
				turn_text(t, (dd_string)DD_STR("system"));
				turn_push(t, v->tok_header_end);
				const dd_string parts[] = {(dd_string)DD_STR("\n\n"), system};
				turn_text_parts(t, dd_view_string_make(parts, sizeof parts / sizeof parts[0]));
				turn_push(t, v->tok_turn_end);
			}
		}
		else if (!reply_closed)
		{
			turn_push(t, v->tok_turn_end);
		}
		turn_push(t, v->tok_turn_start);
		turn_text(t, (dd_string)DD_STR("user"));
		turn_push(t, v->tok_header_end);
		const dd_string user_parts[] = {(dd_string)DD_STR("\n\n"), message};
		turn_text_parts(t, dd_view_string_make(user_parts, sizeof user_parts / sizeof user_parts[0]));
		turn_push(t, v->tok_turn_end);
		turn_push(t, v->tok_turn_start);
		turn_text(t, (dd_string)DD_STR("assistant"));
		turn_push(t, v->tok_header_end);
		turn_text(t, (dd_string)DD_STR("\n\n"));
		break;
	}

	case LLMCPU_CHAT_CHATML:
	{
		/* [<|im_start|>system\n{system}<|im_end|>\n]<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n
		 * [...]. Without a system prompt the template's own is used. With thinking on, Qwen3.8's system turn starts
		 * with the instruction for its default reasoning effort, and the reply opens as the template opens it then.
		 * Each run of text between markers is encoded whole, as llama.cpp encodes the rendered template. */
		if (first)
		{
			turn_bos(t);
			dd_string sys = system.len != 0 ? system : v->default_system;
			if (think && v->think_instructions.len != 0)
			{
				if (sys.len == 0)
				{
					sys = v->think_instructions;
				}
				else
				{
					const dd_string parts[] = {v->think_instructions, (dd_string)DD_STR("\n\n"), sys};
					(void)turn_join(t, dd_view_string_make(parts, sizeof parts / sizeof parts[0]), &sys);
				}
			}
			if (sys.len != 0)
			{
				turn_push(t, v->tok_turn_start);
				const dd_string parts[] = {(dd_string)DD_STR("system\n"), sys};
				turn_text_parts(t, dd_view_string_make(parts, sizeof parts / sizeof parts[0]));
				turn_push(t, v->tok_turn_end);
				turn_text(t, (dd_string)DD_STR("\n"));
			}
		}
		else
		{
			if (!reply_closed)
			{
				turn_push(t, v->tok_turn_end);
			}
			turn_text(t, (dd_string)DD_STR("\n"));
		}
		turn_push(t, v->tok_turn_start);
		const dd_string user_parts[] = {(dd_string)DD_STR("user\n"), message};
		turn_text_parts(t, dd_view_string_make(user_parts, sizeof user_parts / sizeof user_parts[0]));
		turn_push(t, v->tok_turn_end);
		turn_text(t, (dd_string)DD_STR("\n"));
		turn_push(t, v->tok_turn_start);
		const dd_string reply = think ? v->reply_open_think : v->reply_open;
		const dd_string open_parts[] = {(dd_string)DD_STR("assistant\n"), reply};
		turn_text_parts(t, dd_view_string_make(open_parts, sizeof open_parts / sizeof open_parts[0]));
		break;
	}

	case LLMCPU_CHAT_NONE:
	{
		/* No known turn format: the text goes in as it is, one line per turn. */
		if (first)
		{
			turn_bos(t);
			if (system.len == 0)
			{
				turn_text(t, message);
			}
			else
			{
				const dd_string parts[] = {system, (dd_string)DD_STR("\n\n"), message};
				turn_text_parts(t, dd_view_string_make(parts, sizeof parts / sizeof parts[0]));
			}
		}
		else
		{
			const dd_string parts[] = {(dd_string)DD_STR("\n"), message};
			turn_text_parts(t, dd_view_string_make(parts, sizeof parts / sizeof parts[0]));
		}
		break;
	}
	}
}

dd_status llmcpu_session_turn_tokens(const llmcpu_tokenizer* tok, llmcpu_view_token context, dd_string system,
                                     dd_string message, bool thinking, llmcpu_slice_token out, size_t* count,
                                     dd_arena* scratch, dd_error* error)
{
	turn_tokens t = {tok, scratch, out, 0, DD_OK, error};
	build_turn(&t, context, system, message, thinking);
	if (t.status != DD_OK)
	{
		return t.status;
	}
	*count = t.len;
	return DD_OK;
}

/* ---- languages: TranslateGemma's table, or the English names of the common codes ------------- */

typedef struct language_entry
{
	dd_string code;
	dd_string name;
} language_entry;

/* Languages for models that bring no list of their own, in the order the original listed them. */
static const language_entry k_languages[] = {
	{DD_STR("ar"), DD_STR("Arabic")},     {DD_STR("bg"), DD_STR("Bulgarian")},
	{DD_STR("bn"), DD_STR("Bengali")},    {DD_STR("ca"), DD_STR("Catalan")},
	{DD_STR("cs"), DD_STR("Czech")},      {DD_STR("cy"), DD_STR("Welsh")},
	{DD_STR("da"), DD_STR("Danish")},     {DD_STR("de"), DD_STR("German")},
	{DD_STR("el"), DD_STR("Greek")},      {DD_STR("en"), DD_STR("English")},
	{DD_STR("es"), DD_STR("Spanish")},    {DD_STR("et"), DD_STR("Estonian")},
	{DD_STR("eu"), DD_STR("Basque")},     {DD_STR("fa"), DD_STR("Persian")},
	{DD_STR("fi"), DD_STR("Finnish")},    {DD_STR("fr"), DD_STR("French")},
	{DD_STR("ga"), DD_STR("Irish")},      {DD_STR("gl"), DD_STR("Galician")},
	{DD_STR("gu"), DD_STR("Gujarati")},   {DD_STR("he"), DD_STR("Hebrew")},
	{DD_STR("hi"), DD_STR("Hindi")},      {DD_STR("hr"), DD_STR("Croatian")},
	{DD_STR("hu"), DD_STR("Hungarian")},  {DD_STR("hy"), DD_STR("Armenian")},
	{DD_STR("id"), DD_STR("Indonesian")}, {DD_STR("is"), DD_STR("Icelandic")},
	{DD_STR("it"), DD_STR("Italian")},    {DD_STR("ja"), DD_STR("Japanese")},
	{DD_STR("ka"), DD_STR("Georgian")},   {DD_STR("kk"), DD_STR("Kazakh")},
	{DD_STR("km"), DD_STR("Khmer")},      {DD_STR("kn"), DD_STR("Kannada")},
	{DD_STR("ko"), DD_STR("Korean")},     {DD_STR("lt"), DD_STR("Lithuanian")},
	{DD_STR("lv"), DD_STR("Latvian")},    {DD_STR("mk"), DD_STR("Macedonian")},
	{DD_STR("ml"), DD_STR("Malayalam")},  {DD_STR("mn"), DD_STR("Mongolian")},
	{DD_STR("mr"), DD_STR("Marathi")},    {DD_STR("ms"), DD_STR("Malay")},
	{DD_STR("my"), DD_STR("Burmese")},    {DD_STR("nb"), DD_STR("Norwegian Bokmal")},
	{DD_STR("ne"), DD_STR("Nepali")},     {DD_STR("nl"), DD_STR("Dutch")},
	{DD_STR("no"), DD_STR("Norwegian")},  {DD_STR("pa"), DD_STR("Punjabi")},
	{DD_STR("pl"), DD_STR("Polish")},     {DD_STR("pt"), DD_STR("Portuguese")},
	{DD_STR("ro"), DD_STR("Romanian")},   {DD_STR("ru"), DD_STR("Russian")},
	{DD_STR("sk"), DD_STR("Slovak")},     {DD_STR("sl"), DD_STR("Slovenian")},
	{DD_STR("sq"), DD_STR("Albanian")},   {DD_STR("sr"), DD_STR("Serbian")},
	{DD_STR("sv"), DD_STR("Swedish")},    {DD_STR("sw"), DD_STR("Swahili")},
	{DD_STR("ta"), DD_STR("Tamil")},      {DD_STR("te"), DD_STR("Telugu")},
	{DD_STR("th"), DD_STR("Thai")},       {DD_STR("tl"), DD_STR("Tagalog")},
	{DD_STR("tr"), DD_STR("Turkish")},    {DD_STR("uk"), DD_STR("Ukrainian")},
	{DD_STR("ur"), DD_STR("Urdu")},       {DD_STR("uz"), DD_STR("Uzbek")},
	{DD_STR("vi"), DD_STR("Vietnamese")}, {DD_STR("zh"), DD_STR("Chinese")},
	{DD_STR("zu"), DD_STR("Zulu")},
};

static const size_t language_count = sizeof k_languages / sizeof k_languages[0];

/* "en", "pt_BR" or "German" -> the code (empty for a name) and English name the prompt uses.
 * TranslateGemma accepts only its own codes. The code and name are views into the model's tables or into scratch. */
static dd_status language_of(const llmcpu_tokenizer* tok, dd_string given, dd_arena* scratch, dd_string* code,
                             dd_string* name, dd_error* error)
{
	dd_slice_u8 buf;
	dd_status st = copy_scratch(scratch, trim_text(given), &buf, error);
	if (st != DD_OK)
	{
		return st;
	}
	for (size_t i = 0; i < buf.len; ++i)
	{
		if (buf.p[i] == '_')
		{
			buf.p[i] = '-';
		}
	}
	const dd_string c = dd_string_make(buf.p, buf.len);
	if (c.len == 0)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, (dd_string)DD_STR("no language was given"));
	}

	const size_t n = llmcpu_tokenizer_n_languages(tok);
	if (n != 0)
	{
		size_t index = llmcpu_tokenizer_find_language(tok, c);
		for (size_t i = 0; index == SIZE_MAX && i < n; ++i)
		{
			if (equal_ascii_lower(llmcpu_tokenizer_language_code(tok, i), c))
			{
				index = i;
			}
		}
		if (index == SIZE_MAX)
		{
			char text[256];
			const size_t shown = given.len < 128 ? given.len : 128;
			snprintf(text, sizeof text,
			         "the model does not know the language '%.*s'; it takes codes such as en, de or pt-BR", (int)shown,
			         (const char*)given.p);
			return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr(text));
		}
		*code = llmcpu_tokenizer_language_code(tok, index);
		*name = llmcpu_tokenizer_language_name(tok, index);
		return DD_OK;
	}

	size_t base = 0;
	while (base < c.len && c.p[base] != '-')
	{
		++base;
	}
	const dd_string prefix = llmcpu_string_sub(c, 0, base);
	for (size_t i = 0; i < language_count; ++i)
	{
		if (equal_ascii_lower(prefix, k_languages[i].code))
		{
			*code = c;
			*name = k_languages[i].name;
			return DD_OK;
		}
	}
	*code = dd_string_make(NULL, 0);
	*name = c;
	return DD_OK;
}

/* ---- the context: evaluation, the rewind rules and the logits ---------------------------------- */

static dd_status check_tokens(const llmcpu_model* m, llmcpu_view_token tokens, dd_error* error)
{
	if (tokens.len > 0 && tokens.p == NULL)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, (dd_string)DD_STR("invalid token array"));
	}
	for (size_t i = 0; i < tokens.len; ++i)
	{
		if (!llmcpu_tokenizer_valid(&m->tokenizer, tokens.p[i]))
		{
			char text[96];
			snprintf(text, sizeof text, "token %" PRId32 " is outside the vocabulary [0, %zu)", tokens.p[i],
			         llmcpu_tokenizer_n_vocab(&m->tokenizer));
			return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr(text));
		}
	}
	return DD_OK;
}

/* Whether `n_prompt` more tokens, and one generated after them, fit: the prompt of a turn or a generation. */
static dd_status prompt_fits(const llmcpu_session* s, size_t n_prompt, dd_error* error)
{
	const size_t size = s->n_tokens;
	const size_t n_ctx = (size_t)s->cache.n_ctx;
	if (n_prompt >= n_ctx - size)
	{
		char text[160];
		snprintf(text, sizeof text, "a %zu-token prompt does not fit: %zu of the %zu-token context are in use",
		         n_prompt, size, n_ctx);
		return dd_fail(error, DD_LIMIT, dd_string_cstr(text));
	}
	return DD_OK;
}

static void append_tokens(llmcpu_session* s, llmcpu_view_token tokens)
{
	if (tokens.len != 0)
	{
		memcpy(s->tokens.p + s->n_tokens, tokens.p, tokens.len * sizeof(llmcpu_token));
	}
	s->n_tokens += tokens.len;
}

/* Recurrent models: before a call evaluates `pending` tokens, note where the context stands, so that a cancel between
 * its batches can go back. A single batch needs no copy: a cancel lands before it or not at all. */
static void save_recurrent(llmcpu_session* s, size_t pending)
{
	if (!llmcpu_model_is_recurrent(s->model) || pending <= (size_t)LLMCPU_PREFILL_BATCH)
	{
		return;
	}
	llmcpu_model_state_save(&s->cache);
	copy_f32(s->saved_hidden, s->hidden);
	s->saved_have_hidden = s->have_hidden;
}

/* Recurrent models: back to at most `target` evaluated tokens, to the last saved state when it lies within them,
 * else to the start, so that the context is evaluated again. */
static void rewind_recurrent(llmcpu_session* s, int32_t target)
{
	if (s->cache.saved_pos >= 0 && s->cache.saved_pos <= target && llmcpu_model_state_restore(&s->cache))
	{
		copy_f32(s->hidden, s->saved_hidden);
		s->have_hidden = s->saved_have_hidden;
	}
	else
	{
		s->cache.cur_pos = 0;
		s->have_hidden = false;
	}
	s->logits_valid = false;
}

/* Evaluates every pending token, in prefill-sized batches. Stops between batches if cancelled; what was evaluated stays
 * valid. */
static dd_status eval_pending(llmcpu_session* s, dd_error* error)
{
	const llmcpu_model* m = s->model;
	const int32_t size = (int32_t)s->n_tokens;
	while (s->cache.cur_pos < size)
	{
		if (cancelled(s))
		{
			return dd_fail(error, DD_CANCELLED, (dd_string)DD_STR("cancelled"));
		}
		const int32_t pos = s->cache.cur_pos;
		const int32_t n = min_i32(LLMCPU_PREFILL_BATCH, size - pos);
		const dd_status st = llmcpu_model_forward(m, &s->cache, token_view(s->tokens.p + pos, (size_t)n), pos, error);
		if (st != DD_OK)
		{
			s->have_hidden = false;
			s->logits_valid = false;
			return st;
		}
		const dd_view_f32 last = llmcpu_model_last_hidden(m, &s->cache, n);
		memcpy(s->hidden.p, last.p, s->hidden.len * sizeof(float));
		s->have_hidden = true;
		s->logits_valid = false;
	}
	return DD_OK;
}

/* Makes `hidden` describe the token after the whole context. */
static dd_status refresh(llmcpu_session* s, dd_error* error)
{
	const int32_t size = (int32_t)s->n_tokens;
	/* A prediction lost to a cancel is rebuilt by re-evaluating the last token; its K/V are rewritten unchanged. A
	 * recurrent state has already taken the token in, so it goes back. */
	if (!s->have_hidden && size > 0 && s->cache.cur_pos == size)
	{
		if (llmcpu_model_is_recurrent(s->model))
		{
			rewind_recurrent(s, size - 1);
		}
		else if (!llmcpu_model_kv_rewind(&s->cache, size - 1))
		{
			(void)llmcpu_model_kv_rewind(&s->cache, 0);
		}
	}
	return eval_pending(s, error);
}

/* Puts the context back to its first `size` tokens after a failed or cancelled call. Evaluated K/V for those tokens
 * stay valid, but the prediction may describe a dropped token, so it is rebuilt later. A recurrent state that took in
 * dropped tokens goes back instead, and so does a ring buffer that has overwritten keys still needed. */
static void rollback(llmcpu_session* s, size_t size)
{
	s->n_tokens = size;
	s->logits_valid = false;
	if (llmcpu_model_is_recurrent(s->model))
	{
		if (s->cache.cur_pos > (int32_t)size)
		{
			rewind_recurrent(s, (int32_t)size);
		}
		return;
	}
	if (s->cache.cur_pos > (int32_t)size && !llmcpu_model_kv_rewind(&s->cache, (int32_t)size))
	{
		(void)llmcpu_model_kv_rewind(&s->cache, 0);
	}
	s->have_hidden = false;
}

static void ensure_logits(llmcpu_session* s)
{
	if (s->logits_valid)
	{
		return;
	}
	llmcpu_model_logits(s->model, llmcpu_slice_f32_view(s->hidden), s->cache.perf, s->logits);
	s->logits_valid = true;
}

void llmcpu_session_do_reset(llmcpu_session* s)
{
	s->n_tokens = 0;
	s->cache.cur_pos = 0;
	s->cache.saved_pos = -1;
	s->have_hidden = false;
	s->logits_valid = false;
	s->text_pending_len = 0;
	s->thought_pending_len = 0;
}

dd_status llmcpu_session_do_eval(llmcpu_session* s, llmcpu_view_token tokens, dd_error* error)
{
	dd_status st = check_tokens(s->model, tokens, error);
	if (st != DD_OK)
	{
		return st;
	}
	const size_t size = s->n_tokens;
	const size_t n_ctx = (size_t)s->cache.n_ctx;
	if (tokens.len > n_ctx - size)
	{
		char text[160];
		snprintf(text, sizeof text, "%zu more tokens do not fit: %zu of the %zu-token context are in use", tokens.len,
		         size, n_ctx);
		return dd_fail(error, DD_LIMIT, dd_string_cstr(text));
	}
	save_recurrent(s, size + tokens.len - (size_t)s->cache.cur_pos);
	append_tokens(s, tokens);
	st = refresh(s, error);
	if (st != DD_OK)
	{
		rollback(s, size);
	}
	else if (tokens.len > 0)
	{
		/* Generated text no longer runs on from here. */
		s->text_pending_len = 0;
		s->thought_pending_len = 0;
	}
	return st;
}

dd_view_f32 llmcpu_session_do_logits(llmcpu_session* s)
{
	dd_view_f32 none = {NULL, 0};
	if (refresh(s, NULL) != DD_OK || !s->have_hidden)
	{
		return none;
	}
	ensure_logits(s);
	return llmcpu_slice_f32_view(s->logits);
}

static dd_status non_finite_logits(dd_error* error)
{
	return dd_fail(error, DD_MALFORMED,
	               (dd_string)DD_STR("the model produced a NaN or infinite logit: its weights may be corrupt"));
}

/* The sampler as a call uses it: the greedy path for temperature zero, else the sampler over the logits. */
static dd_status sample_token(llmcpu_session* s, const llmcpu_sampler_params* p, llmcpu_token* token, dd_error* error)
{
	*token = LLMCPU_TOKEN_NULL;
	const dd_status st = refresh(s, error);
	if (st != DD_OK)
	{
		return st;
	}
	if (!s->have_hidden)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("there is nothing to predict from: the context is empty"));
	}
	const int32_t n_vocab = s->model->hparams.n_vocab;
	if (p->temperature <= 0.0f)
	{
		/* The scratch receives raw (not soft-capped) logits, so it does not count as the session's afterwards. */
		if (s->logits_valid)
		{
			*token = llmcpu_argmax_f32(llmcpu_view_f32_sub(llmcpu_slice_f32_view(s->logits), 0, (size_t)n_vocab));
		}
		else
		{
			*token = llmcpu_model_argmax(s->model, llmcpu_slice_f32_view(s->hidden), s->cache.perf, s->logits);
		}
	}
	else
	{
		ensure_logits(s);
		*token = llmcpu_session_sample_logits(s,
		                                      llmcpu_view_f32_sub(llmcpu_slice_f32_view(s->logits), 0, (size_t)n_vocab),
		                                      p);
	}
	return *token >= 0 ? DD_OK : non_finite_logits(error);
}

dd_status llmcpu_session_do_sample(llmcpu_session* s, const llmcpu_sampler_params* p, llmcpu_token* token,
                                   dd_error* error)
{
	return sample_token(s, p, token, error);
}

/* ---- generation ------------------------------------------------------------------------------- */

/* One generation call's state: what emit and the draft round share. */
typedef struct gen_run
{
	llmcpu_session* s;
	const llmcpu_generate_params* p;
	llmcpu_generate_result* r;
	text_stream out;
	text_stream thought;
	llmcpu_thought_split split;
	llmcpu_token next; /* the token a draft round sampled and has not emitted yet; -1 for none */
	bool stopped;      /* a draft round ended the reply: a kept guess stopped it, or a cancel did */
} gen_run;

/* Adds a generated token to the context (unevaluated, unless a draft round already evaluated it) and to the answer
 * or the reasoning. False once generation must stop, with the stop reason set. */
static bool gen_emit(gen_run* g, llmcpu_token token)
{
	llmcpu_session* s = g->s;
	const llmcpu_tokenizer* tok = &s->model->tokenizer;
	const size_t n_ctx = (size_t)s->cache.n_ctx;
	LLMCPU_CHECK(s->n_tokens < n_ctx);
	s->tokens.p[s->n_tokens++] = token;
	if (llmcpu_tokenizer_is_eog(tok, token))
	{
		g->r->stop = LLMCPU_STOP_END_OF_TURN;
		return false;
	}
	++g->r->n_generated;
	dd_string shown;
	const bool reasoning = llmcpu_thought_split_route(&g->split, token, llmcpu_tokenizer_piece(tok, token), &shown);
	if (reasoning)
	{
		++g->r->n_thinking;
	}
	if (!stream_write(reasoning ? &g->thought : &g->out, s->work, s->ready, shown, false))
	{
		g->r->stop = LLMCPU_STOP_CALLBACK;
		return false;
	}
	if (s->n_tokens >= n_ctx)
	{
		g->r->stop = LLMCPU_STOP_CONTEXT_FULL;
		return false;
	}
	if (g->p->max_tokens > 0 && g->r->n_generated >= g->p->max_tokens)
	{
		g->r->stop = LLMCPU_STOP_MAX_TOKENS;
		return false;
	}
	return true;
}

/* One round of speculative decoding. The context ends with a generated token that is not evaluated yet; the drafter
 * guesses the tokens after it, and one forward pass over the token and its guesses yields the model's own prediction
 * after each. Guesses are kept while they match the token the model samples at that place, so the output is exactly
 * what plain decoding gives. `next` receives the first sampled token that was not a guess. */
static dd_status gen_speculate(gen_run* g, dd_error* error)
{
	llmcpu_session* s = g->s;
	const llmcpu_model* m = s->model;
	const int32_t pos = s->cache.cur_pos;
	const int32_t n_ctx = s->cache.n_ctx;
	int32_t k = min_i32(min_i32(s->n_draft, n_ctx - (pos + 1)), s->cache.n_batch - 1);
	if (g->p->max_tokens > 0)
	{
		k = min_i32(k, g->p->max_tokens - g->r->n_generated);
	}
	if (k < 1 || pos == 0 || !s->have_hidden || s->n_tokens != (size_t)pos + 1)
	{
		return eval_pending(s, error);
	}

	llmcpu_token* vt = s->verify_tokens.p;
	vt[0] = s->tokens.p[s->n_tokens - 1];
	copy_f32(s->draft_h, s->hidden);
	int32_t n = 0;
	while (n < k && !llmcpu_tokenizer_is_eog(&m->tokenizer, vt[n]))
	{
		float prob = 0.0f;
		const llmcpu_token d = llmcpu_model_draft_step(s->draft, m, &s->dcache, vt[n],
		                                               llmcpu_slice_f32_view(s->draft_h), pos, s->draft_h, &prob);
		if (prob < llmcpu_session_draft_p_min)
		{
			break;
		}
		vt[n + 1] = d;
		++n;
	}
	if (n == 0)
	{
		return eval_pending(s, error);
	}
	g->r->n_drafted += n;

	const dd_status st = llmcpu_model_forward(m, &s->cache, token_view(vt, (size_t)n + 1), pos, error);
	if (st != DD_OK)
	{
		s->have_hidden = false;
		s->logits_valid = false;
		return st;
	}
	const bool greedy = g->p->sampler.temperature <= 0.0f;
	const int32_t n_vocab = m->hparams.n_vocab;
	const size_t n_embd = (size_t)m->hparams.n_embd;
	llmcpu_model_logits_batch(m, &s->cache, n + 1,
	                          llmcpu_slice_f32_sub(s->verify_logits, 0, (size_t)(n + 1) * (size_t)n_vocab), !greedy);

	/* Row a predicts the token after vt[a]. A cancel is honoured before each token, as plain decoding does, so a round
	 * never emits a kept guess after one. */
	dd_status result = DD_OK;
	int32_t a = 0;
	for (;;)
	{
		if (cancelled(s))
		{
			g->r->stop = LLMCPU_STOP_CANCELLED;
			g->stopped = true;
			break;
		}
		const dd_view_f32 row = llmcpu_view_f32_sub(llmcpu_slice_f32_view(s->verify_logits),
		                                            (size_t)a * (size_t)n_vocab, (size_t)n_vocab);
		const llmcpu_token t = greedy ? llmcpu_argmax_f32(row) : llmcpu_session_sample_logits(s, row, &g->p->sampler);
		if (t < 0)
		{
			result = non_finite_logits(error);
			break;
		}
		if (a < n && t == vt[a + 1])
		{
			++a;
			++g->r->n_draft_accepted;
			if (gen_emit(g, t))
			{
				continue;
			}
			g->stopped = true;
			break;
		}
		g->next = t;
		break;
	}

	/* The kept tokens' K/V stay; those of rejected guesses are dropped. (Should a ring buffer not allow that, the
	 * context is evaluated again from the start.) */
	s->logits_valid = false;
	if (!llmcpu_model_kv_rewind(&s->cache, pos + a + 1))
	{
		(void)llmcpu_model_kv_rewind(&s->cache, 0);
		s->have_hidden = false;
		return result;
	}
	memcpy(s->hidden.p, s->cache.sx.p + (size_t)a * n_embd, n_embd * sizeof(float));
	s->have_hidden = true;
	return result;
}

dd_status llmcpu_session_do_generate(llmcpu_session* s, llmcpu_view_token prompt, const llmcpu_generate_params* p,
                                     llmcpu_generate_result* r, dd_error* error)
{
	*r = (llmcpu_generate_result){0};
	const llmcpu_model* m = s->model;
	dd_status st = check_tokens(m, prompt, error);
	if (st != DD_OK)
	{
		return st;
	}
	const size_t size0 = s->n_tokens;
	st = prompt_fits(s, prompt.len, error);
	if (st != DD_OK)
	{
		return st;
	}
	if (size0 == 0 && prompt.len == 0)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("there is nothing to continue: the context and the prompt are empty"));
	}
	save_recurrent(s, size0 + prompt.len - (size_t)s->cache.cur_pos);
	append_tokens(s, prompt);

	const uint64_t t_prefill = llmcpu_host_now(&m->host);
	const int32_t before = s->cache.cur_pos;
	st = refresh(s, error);
	if (st != DD_OK)
	{
		rollback(s, size0);
		return st;
	}
	r->n_prompt = s->cache.cur_pos - before;
	r->prefill_ms = ms_since(s, t_prefill);
	/* A character cut in half by the last call is completed only when this call carries straight on from it and
	 * streams. Cleared only now, so a prompt that is cancelled and rolled back keeps it. */
	if (prompt.len > 0 || p->on_text == NULL)
	{
		s->text_pending_len = 0;
	}
	if (prompt.len > 0 || p->on_thinking == NULL)
	{
		s->thought_pending_len = 0;
	}

	const uint64_t t_decode = llmcpu_host_now(&m->host);
	gen_run g;
	g.s = s;
	g.p = p;
	g.r = r;
	g.out = (text_stream){p->on_text, p->ctx, s->text_pending, &s->text_pending_len, false};
	g.thought = (text_stream){p->on_thinking, p->ctx, s->thought_pending, &s->thought_pending_len, false};
	llmcpu_thought_split_start(&g.split, &m->tokenizer, token_view(s->tokens.p, s->n_tokens));
	g.next = -1;
	g.stopped = false;

	for (;;)
	{
		if (cancelled(s))
		{
			r->stop = LLMCPU_STOP_CANCELLED;
			break;
		}
		llmcpu_token token = g.next;
		if (token < 0)
		{
			st = sample_token(s, &p->sampler, &token, error);
			if (st != DD_OK)
			{
				return st;
			}
		}
		g.next = -1;
		/* Room for this token was checked before; it joins the context unevaluated, and is evaluated only if
		 * generation goes on. */
		if (!gen_emit(&g, token))
		{
			break;
		}
		st = s->draft != NULL ? gen_speculate(&g, error) : eval_pending(s, error);
		if (st == DD_CANCELLED)
		{
			r->stop = LLMCPU_STOP_CANCELLED;
			break;
		}
		if (st != DD_OK)
		{
			return st;
		}
		if (g.stopped)
		{
			break;
		}
	}
	/* A reply that cannot go on ends here, so a character still cut in half becomes U+FFFD. One stopped by max_tokens,
	 * a cancel or the callback keeps it for a call that carries on. */
	if (r->stop == LLMCPU_STOP_END_OF_TURN || r->stop == LLMCPU_STOP_CONTEXT_FULL)
	{
		(void)stream_write(&g.out, s->work, s->ready, dd_string_make(NULL, 0), true);
		(void)stream_write(&g.thought, s->work, s->ready, dd_string_make(NULL, 0), true);
	}
	r->decode_ms = ms_since(s, t_decode);
	return DD_OK;
}

/* ---- chat and translation turns --------------------------------------------------------------- */

/* One user turn in the model's chat format, then the reply. The system prompt goes with the first turn when
 * `use_system` is set. The turn's text is built in `scratch`, which the caller restores. */
static dd_status chat_turn(llmcpu_session* s, dd_string message, bool use_system, const llmcpu_generate_params* p,
                           llmcpu_generate_result* r, dd_arena* scratch, dd_error* error)
{
	*r = (llmcpu_generate_result){0};
	const dd_string system = use_system ? s->system_prompt : dd_string_make(NULL, 0);
	size_t n = 0;
	dd_status st = llmcpu_session_turn_tokens(&s->model->tokenizer, token_view(s->tokens.p, s->n_tokens), system,
	                                          message, s->thinking, s->turn, &n, scratch, error);
	if (st != DD_OK)
	{
		return st;
	}
	st = prompt_fits(s, n, error);
	if (st != DD_OK)
	{
		return st;
	}
	return llmcpu_session_do_generate(s, token_view(s->turn.p, n), p, r, error);
}

dd_status llmcpu_session_do_chat(llmcpu_session* s, dd_string message, const llmcpu_generate_params* p,
                                 dd_arena* scratch, llmcpu_generate_result* r, dd_error* error)
{
	const dd_arena_mark mark = dd_arena_save(scratch);
	const dd_status st = chat_turn(s, message, true, p, r, scratch, error);
	dd_arena_restore(scratch, mark);
	return st;
}

/* TranslateGemma's prompt, word for word from its chat template. */
static dd_status translate_turn(llmcpu_session* s, dd_string text, dd_string source, dd_string target,
                                const llmcpu_generate_params* p, llmcpu_generate_result* r, dd_arena* scratch,
                                dd_error* error)
{
	const llmcpu_tokenizer* tok = &s->model->tokenizer;
	dd_string src_code;
	dd_string src;
	dd_string tgt_code;
	dd_string tgt;
	dd_status st = language_of(tok, source, scratch, &src_code, &src, error);
	if (st != DD_OK)
	{
		return st;
	}
	st = language_of(tok, target, scratch, &tgt_code, &tgt, error);
	if (st != DD_OK)
	{
		return st;
	}

	/* "name (code)", or the name alone when the code is empty. */
	dd_string src_label = src;
	dd_string tgt_label = tgt;
	if (src_code.len != 0)
	{
		const dd_string parts[] = {src, (dd_string)DD_STR(" ("), src_code, (dd_string)DD_STR(")")};
		st = join_text(scratch, dd_view_string_make(parts, sizeof parts / sizeof parts[0]), &src_label, error);
		if (st != DD_OK)
		{
			return st;
		}
	}
	if (tgt_code.len != 0)
	{
		const dd_string parts[] = {tgt, (dd_string)DD_STR(" ("), tgt_code, (dd_string)DD_STR(")")};
		st = join_text(scratch, dd_view_string_make(parts, sizeof parts / sizeof parts[0]), &tgt_label, error);
		if (st != DD_OK)
		{
			return st;
		}
	}

	const dd_string parts[] = {
		(dd_string)DD_STR("You are a professional "),
		src_label,
		(dd_string)DD_STR(" to "),
		tgt_label,
		(dd_string)DD_STR(" translator. Your goal is to accurately convey the meaning and nuances of the original "),
		src,
		(dd_string)DD_STR(" text while adhering to "),
		tgt,
		(dd_string)DD_STR(" grammar, vocabulary, and cultural sensitivities.\nProduce only the "),
		tgt,
		(dd_string)DD_STR(
			" translation, without any additional explanations or commentary. Please translate the following "),
		src,
		(dd_string)DD_STR(" text into "),
		tgt,
		(dd_string)DD_STR(":\n\n\n"),
		trim_text(text),
	};
	dd_string message;
	st = join_text(scratch, dd_view_string_make(parts, sizeof parts / sizeof parts[0]), &message, error);
	if (st != DD_OK)
	{
		return st;
	}
	return chat_turn(s, message, false, p, r, scratch, error);
}

dd_status llmcpu_session_do_translate(llmcpu_session* s, dd_string text, dd_string source, dd_string target,
                                      const llmcpu_generate_params* p, dd_arena* scratch, llmcpu_generate_result* r,
                                      dd_error* error)
{
	const dd_arena_mark mark = dd_arena_save(scratch);
	const dd_status st = translate_turn(s, text, source, target, p, r, scratch, error);
	dd_arena_restore(scratch, mark);
	return st;
}

/* ---- the block: sizes, the layout run twice, and the carve ------------------------------------ */

/* The most bytes a token's piece takes, over the vocabulary: the bound on what a stream joins at once. */
static size_t longest_piece(const llmcpu_tokenizer* tok)
{
	size_t longest = 0;
	const size_t n = llmcpu_tokenizer_n_vocab(tok);
	for (size_t t = 0; t < n; ++t)
	{
		const size_t len = llmcpu_tokenizer_piece(tok, (llmcpu_token)t).len;
		if (len > longest)
		{
			longest = len;
		}
	}
	return longest;
}

/* What a session's block holds, decided before any memory is taken. */
typedef struct session_plan
{
	int32_t n_ctx;
	bool has_draft;
	const llmcpu_model* draft;
	int32_t n_draft;
	llmcpu_model_kv_plan kv;
	llmcpu_model_kv_plan dkv;
	dd_string system_prompt;
	size_t work_len; /* three bytes of carried character, and the longest token's piece */
} session_plan;

static dd_status refuse_model(dd_error* error, const llmcpu_model* m, const char* what)
{
	char text[256];
	if (m->name.len == 0)
	{
		snprintf(text, sizeof text, "this model%s", what);
	}
	else
	{
		snprintf(text, sizeof text, "%.*s%s", (int)(m->name.len < 96 ? m->name.len : 96), (const char*)m->name.p, what);
	}
	return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr(text));
}

static dd_status session_prepare(const llmcpu_session_config* p, session_plan* pl, dd_error* error)
{
	const llmcpu_model* m = p->model;
	if (m == NULL)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, (dd_string)DD_STR("a session's config names no model"));
	}
	if (p->n_ctx < 0)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, (dd_string)DD_STR("a session's n_ctx must not be negative"));
	}
	if (p->n_draft < 0)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, (dd_string)DD_STR("a session's n_draft must not be negative"));
	}
	if ((uint32_t)p->kv_type >= (uint32_t)LLMCPU_KV_TYPE_COUNT)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("a session's kv_type must be LLMCPU_KV_BF16 or LLMCPU_KV_F32"));
	}
	if (m->hparams.n_embd_out > 0)
	{
		return refuse_model(error, m,
		                    " is a text-embedding model: it turns text into vectors (llmcpu_embed) rather than "
		                    "generating text");
	}
	if (m->hparams.n_embd_target > 0)
	{
		return refuse_model(error, m,
		                    " is an MTP drafter: it speeds up the model it was made for (draft_model), and cannot "
		                    "generate on its own");
	}
	const int32_t n_ctx = p->n_ctx > 0 ? p->n_ctx : min_i32(4096, m->hparams.n_ctx);
	const uint32_t threads = llmcpu_threads(&m->dispatch);
	dd_status st = llmcpu_model_kv_plan_make(m, n_ctx, LLMCPU_PREFILL_BATCH, p->kv_type == LLMCPU_KV_F32, threads,
	                                         &pl->kv, error);
	if (st != DD_OK)
	{
		return st;
	}
	pl->n_ctx = n_ctx;
	pl->has_draft = p->draft_model != NULL;
	pl->draft = p->draft_model;
	pl->n_draft = 0;
	pl->system_prompt = p->system_prompt;
	if (pl->has_draft)
	{
		/* The drafter's cache is BF16 whatever the session's K/V type, and holds one token per pass. */
		st = llmcpu_model_kv_plan_make(p->draft_model, n_ctx, 1, false, threads, &pl->dkv, error);
		if (st != DD_OK)
		{
			return st;
		}
		const int32_t n_default = m->hparams.n_expert > 0 ? LLMCPU_SESSION_DRAFT_N_MOE : LLMCPU_SESSION_DRAFT_N;
		pl->n_draft = p->n_draft > 0 ? min_i32(p->n_draft, LLMCPU_PREFILL_BATCH - 1) : n_default;
	}
	pl->work_len = 3 + longest_piece(&m->tokenizer);
	return DD_OK;
}

/* The layout of a session's block, run twice as a packed result is: measuring (no arena: each part adds to need) and
 * carving (the arena gives the memory, zeroed). Both runs take the same parts in the same order, so what is measured is
 * what is carved. Every part starts on a SESSION_ALIGN boundary. */
typedef struct session_layout
{
	dd_arena* arena; /* the session's arena while carving; NULL while measuring */
	size_t need;     /* measuring: the bytes the parts take, from a SESSION_ALIGN boundary */
	bool failed;
} session_layout;

static void* layout_take(session_layout* lay, size_t bytes)
{
	if (lay->failed)
	{
		return NULL;
	}
	if (lay->arena == NULL)
	{
		size_t start = 0;
		size_t end = 0;
		if (!dd_add_size(lay->need, SESSION_ALIGN - 1, &start))
		{
			lay->failed = true;
			return NULL;
		}
		start &= ~(size_t)(SESSION_ALIGN - 1);
		if (!dd_add_size(start, bytes, &end))
		{
			lay->failed = true;
			return NULL;
		}
		lay->need = end;
		return NULL;
	}
	void* p = dd_arena_alloc(lay->arena, bytes, SESSION_ALIGN);
	if (p == NULL)
	{
		lay->failed = true;
	}
	return p;
}

static dd_slice_u8 layout_bytes(session_layout* lay, size_t n)
{
	dd_slice_u8 s = {NULL, n};
	s.p = (uint8_t*)layout_take(lay, n);
	return s;
}

static dd_slice_f32 layout_f32(session_layout* lay, size_t n)
{
	dd_slice_f32 s = {NULL, n};
	size_t bytes = 0;
	if (!dd_mul_size(n, sizeof(float), &bytes))
	{
		lay->failed = true;
		return s;
	}
	s.p = (float*)layout_take(lay, bytes);
	return s;
}

static llmcpu_slice_token layout_tokens(session_layout* lay, size_t n)
{
	llmcpu_slice_token s = {NULL, n};
	size_t bytes = 0;
	if (!dd_mul_size(n, sizeof(llmcpu_token), &bytes))
	{
		lay->failed = true;
		return s;
	}
	s.p = (llmcpu_token*)layout_take(lay, bytes);
	return s;
}

static llmcpu_slice_candidate layout_candidates(session_layout* lay, size_t n)
{
	llmcpu_slice_candidate s = {NULL, n};
	size_t bytes = 0;
	if (!dd_mul_size(n, sizeof(llmcpu_candidate), &bytes))
	{
		lay->failed = true;
		return s;
	}
	s.p = (llmcpu_candidate*)layout_take(lay, bytes);
	return s;
}

/* The parts of a session, in order. `s` is the session when carving; when measuring it is a scratch struct, and
 * only the sizes it is given matter. */
static dd_status session_layout_run(session_layout* lay, const llmcpu_model* m, const session_plan* pl,
                                    llmcpu_session* s, dd_error* error)
{
	const bool carving = lay->arena != NULL;
	const size_t n_embd = (size_t)m->hparams.n_embd;
	const size_t n_vocab = (size_t)m->hparams.n_vocab;
	const size_t n_ctx = (size_t)pl->n_ctx;
	const size_t n_slots = pl->has_draft ? (size_t)pl->n_draft + 1 : 0;
	dd_status st = DD_OK;

	if (carving)
	{
		st = llmcpu_model_kv_carve(m, &pl->kv, lay->arena, &s->cache, error);
	}
	else
	{
		(void)layout_take(lay, pl->kv.bytes);
	}
	if (st != DD_OK)
	{
		return st;
	}
	if (pl->has_draft)
	{
		if (carving)
		{
			st = llmcpu_model_kv_carve(pl->draft, &pl->dkv, lay->arena, &s->dcache, error);
		}
		else
		{
			(void)layout_take(lay, pl->dkv.bytes);
		}
		if (st != DD_OK)
		{
			return st;
		}
	}

	const dd_slice_u8 system = layout_bytes(lay, pl->system_prompt.len);
	if (carving && system.p != NULL && pl->system_prompt.len != 0)
	{
		memcpy(system.p, pl->system_prompt.p, pl->system_prompt.len);
	}
	s->system_prompt.p = system.p;
	s->system_prompt.len = system.len;
	s->hidden = layout_f32(lay, n_embd);
	s->saved_hidden = layout_f32(lay, n_embd);
	s->logits = layout_f32(lay, n_vocab);
	s->probs = layout_f32(lay, n_vocab);
	s->candidates = layout_candidates(lay, n_vocab);
	s->tokens = layout_tokens(lay, n_ctx);
	s->turn = layout_tokens(lay, n_ctx);
	s->work = layout_bytes(lay, pl->work_len);
	s->ready = layout_bytes(lay, 3 * pl->work_len);
	if (pl->has_draft)
	{
		size_t verify_logits = 0;
		if (!dd_mul_size(n_slots, n_vocab, &verify_logits))
		{
			lay->failed = true;
		}
		s->draft_h = layout_f32(lay, n_embd);
		s->verify_tokens = layout_tokens(lay, n_slots);
		s->verify_logits = layout_f32(lay, verify_logits);
	}
	if (lay->failed)
	{
		return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("out of memory allocating a session"));
	}
	return DD_OK;
}

dd_status llmcpu_session_size(const llmcpu_session_config* config, size_t* size, dd_error* error)
{
	session_plan pl;
	llmcpu_session dummy;
	session_layout lay = {NULL, 0, false};
	dd_status st;
	if (config == NULL || size == NULL)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("llmcpu_session_size needs a config and a place for the size"));
	}
	st = session_prepare(config, &pl, error);
	if (st != DD_OK)
	{
		return st;
	}
	memset(&dummy, 0, sizeof dummy);
	(void)layout_take(&lay, sizeof dummy);
	st = session_layout_run(&lay, config->model, &pl, &dummy, error);
	if (st != DD_OK)
	{
		return st;
	}
	if (lay.failed)
	{
		return dd_fail(error, DD_TOO_LARGE, (dd_string)DD_STR("the session's sizes overflow"));
	}
	*size = lay.need + (SESSION_ALIGN - 1); /* the slack that starts the session on a SESSION_ALIGN boundary */
	return DD_OK;
}

dd_status llmcpu_session_init(dd_slice_u8 block, const llmcpu_session_config* config, llmcpu_session** out,
                              dd_error* error)
{
	session_plan pl;
	dd_arena arena;
	session_layout lay;
	llmcpu_session* s;
	const llmcpu_model* model;
	uint64_t seed;
	dd_status st;
	size_t pad;
	if (config == NULL || out == NULL || block.p == NULL)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("llmcpu_session_init needs a block, a config and a place for the session"));
	}
	st = session_prepare(config, &pl, error);
	if (st != DD_OK)
	{
		return st;
	}
	model = config->model;
	pad = (size_t)((SESSION_ALIGN - ((uintptr_t)block.p & (SESSION_ALIGN - 1))) & (SESSION_ALIGN - 1));
	if (pad > block.len)
	{
		return dd_fail(error, DD_TOO_SMALL, (dd_string)DD_STR("the session's block is too small"));
	}
	dd_arena_init(&arena, dd_slice_u8_make(block.p + pad, block.len - pad));
	lay.arena = &arena;
	lay.need = 0;
	lay.failed = false;
	s = (llmcpu_session*)layout_take(&lay, sizeof *s);
	if (s == NULL)
	{
		return dd_fail(error, DD_TOO_SMALL, (dd_string)DD_STR("the session's block is too small"));
	}
	st = session_layout_run(&lay, model, &pl, s, error);
	if (st != DD_OK)
	{
		return st == DD_NO_MEMORY ? dd_fail(error, DD_TOO_SMALL, (dd_string)DD_STR("the session's block is too small"))
		                          : st;
	}

	s->block = block.p;
	s->block_bytes = block.len;
	s->owns_block = false;
	s->model = model;
	s->draft = config->draft_model;
	s->n_draft = pl.n_draft;
	s->thinking = config->thinking && model->tokenizer.can_think;
	s->n_tokens = 0;
	s->have_hidden = false;
	s->logits_valid = false;
	s->saved_have_hidden = false;
	s->text_pending_len = 0;
	s->thought_pending_len = 0;
	s->cancel = 0;
	seed = config->seed;
	if (seed == 0)
	{
		/* The library has no entropy source: the host's clock, and where the session lies, stand in. */
		seed = llmcpu_host_now(&model->host) ^ ((uint64_t)(uintptr_t)s << 1);
	}
	llmcpu_rng_seed(&s->rng, seed);
	if (pl.has_draft)
	{
		st = llmcpu_model_draft_link(config->draft_model, model, &s->cache, &s->dcache, error);
		if (st != DD_OK)
		{
			return st;
		}
	}
	s->cache.perf = config->perf;
	s->dcache.perf = config->perf;

	{
		char text[160];
		const int n = snprintf(text, sizeof text, "context: %" PRId32 " tokens, %.1f MB of %s K/V cache%s",
		                       s->cache.n_ctx, (double)s->cache.bytes / (1024.0 * 1024.0),
		                       s->cache.kv_bf16 ? "BF16" : "F32",
		                       llmcpu_model_is_recurrent(model) ? " and recurrent state" : "");
		const size_t len = n < 0 ? 0 : ((size_t)n < sizeof text ? (size_t)n : sizeof text - 1);
		llmcpu_host_log(&model->host, LLMCPU_LOG_INFO, dd_string_make((const uint8_t*)text, len));
	}
	*out = s;
	return DD_OK;
}

dd_status llmcpu_session_create(const llmcpu_session_config* config, const dd_allocator* alloc, llmcpu_session** out,
                                dd_error* error)
{
	size_t bytes = 0;
	uint8_t* block;
	llmcpu_session* s = NULL;
	dd_status st;
	if (config == NULL || alloc == NULL || out == NULL)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               (dd_string)DD_STR("llmcpu_session_create needs a config, an allocator and a place for the "
		                                 "session"));
	}
	st = llmcpu_session_size(config, &bytes, error);
	if (st != DD_OK)
	{
		return st;
	}
	block = (uint8_t*)dd_alloc(alloc, bytes); /* llmcpu_session_init writes every part it carves */
	if (block == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("out of memory for the session"));
	}
	st = llmcpu_session_init(dd_slice_u8_make(block, bytes), config, &s, error);
	if (st != DD_OK)
	{
		dd_free(alloc, block, bytes);
		return st;
	}
	s->owns_block = true;
	*out = s;
	return DD_OK;
}

void llmcpu_session_destroy(llmcpu_session* session, const dd_allocator* alloc)
{
	if (session == NULL)
	{
		return;
	}
	/* A created session goes back to the allocator it came from; an init one stays the caller's. */
	LLMCPU_CHECK(session->owns_block == (alloc != NULL));
	if (session->owns_block)
	{
		dd_free(alloc, session->block, session->block_bytes);
	}
}
