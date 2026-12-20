/* tokenizer.h - the tokenizer of a model's vocabulary, read from the GGUF metadata: the tokens, the three encoders
 * (SentencePiece by score; byte-level BPE by merge rank, cut by the pre-tokenizer of llama-bpe, Qwen2 or Qwen3.5; and
 * BPE over ▁-for-space by merge rank), user-defined and control tokens, and the chat formats the vocabulary and its
 * template imply.
 *
 * Reads: the tokenizer.* keys, the vocabulary arrays and the chat template of a parsed llmcpu_gguf, and the text given
 *   to the encoders.
 * Writes: llmcpu_tokenizer_init() writes its tables into the arena it is given, and the tokenizer it is asked to
 *   fill. The encoders and the pre-tokenizer write into the slice the caller passes. Their scratch memory comes from
 *   the arena the caller passes, which they restore before they return.
 * Lifetimes: the token texts, merges, language names and template are views into the file, valid while the caller keeps
 *   the file mapped. Pieces, copies of scores and types, the hash tables and the unescaped prompt texts are in the init
 *   arena, valid until it is freed or restored past them. A tokenizer refers to both, so both must outlive it.
 * Counts: the encoders and the pre-tokenizer write as many entries as the slice holds and report how many the input
 *   needs, so a count above the slice's length means the slice was too small. A failed call may leave its slice partly
 *   written.
 */

#ifndef LLMCPU_TOKENIZER_H
#define LLMCPU_TOKENIZER_H

#include "gguf.h"
#include "llmcpu.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* The kinds of tokenizer.ggml.model. */
typedef enum llmcpu_vocab_kind
{
	LLMCPU_VOCAB_SPM = 0,  /* "llama": SentencePiece by score */
	LLMCPU_VOCAB_GPT2 = 1, /* "gpt2": byte-level BPE by merge rank */
	LLMCPU_VOCAB_BPE = 2,  /* anything else with merges: ▁-for-space BPE by merge rank */
} llmcpu_vocab_kind;

/* How a byte-level vocabulary's pre-tokenizer cuts text (tokenizer.ggml.pre). */
typedef enum llmcpu_vocab_pre
{
	LLMCPU_PRE_LLAMA3 = 0, /* llama-bpe, and anything unrecognised */
	LLMCPU_PRE_QWEN2 = 1,  /* one digit per piece */
	LLMCPU_PRE_QWEN35 = 2, /* one digit per piece; combining marks count as letters */
} llmcpu_vocab_pre;

/* The tokenizer.ggml.token_type values. */
typedef enum llmcpu_vocab_token_type
{
	LLMCPU_TOKEN_TYPE_NORMAL = 1,
	LLMCPU_TOKEN_TYPE_UNKNOWN = 2,
	LLMCPU_TOKEN_TYPE_CONTROL = 3,
	LLMCPU_TOKEN_TYPE_USER_DEFINED = 4,
	LLMCPU_TOKEN_TYPE_UNUSED = 5,
	LLMCPU_TOKEN_TYPE_BYTE = 6,
} llmcpu_vocab_token_type;

/* The turn format llmcpu_session_chat() writes. */
typedef enum llmcpu_chat_format
{
	LLMCPU_CHAT_NONE = 0,   /* unknown: user text goes in as it is */
	LLMCPU_CHAT_GEMMA = 1,  /* <start_of_turn>user ... <end_of_turn> */
	LLMCPU_CHAT_GEMMA4 = 2, /* <|turn>user ... <turn|>, with a system role and a thought channel */
	LLMCPU_CHAT_LLAMA3 = 3, /* <|start_header_id|>user<|end_header_id|> ... <|eot_id|> */
	LLMCPU_CHAT_CHATML = 4, /* <|im_start|>user ... <|im_end|> (Qwen) */
} llmcpu_chat_format;

typedef struct llmcpu_user_token
{
	dd_string text;
	llmcpu_token id;
} llmcpu_user_token;

typedef struct llmcpu_view_user_token
{
	const llmcpu_user_token* p;
	size_t len;
} llmcpu_view_user_token;

/* A hash table from strings to entry numbers: open addressing with linear probing, the entries' keys in `keys`. Each
   slot holds an entry number, or -1 when it is empty; the slot count is a power of two, at least twice the entries. */
typedef struct llmcpu_strmap
{
	dd_view_string keys;
	dd_view_i32 slots;
} llmcpu_strmap;

/* The most end-of-generation tokens the vocabulary can name: EOS, the turn terminators, and the nine common end
 * markers. */
enum
{
	LLMCPU_TOKENIZER_MAX_EOG = 12
};

typedef struct llmcpu_tokenizer
{
	llmcpu_vocab_kind kind;
	llmcpu_vocab_pre pre;
	dd_string model; /* tokenizer.ggml.model as the file writes it */

	dd_view_string tokens;   /* the token texts as the file spells them ("▁Paris", "<0x0A>") */
	dd_view_f32 scores;      /* one per token, or empty when the file has no matching array */
	dd_view_i32 types;       /* an llmcpu_vocab_token_type per token, or empty */
	dd_view_string pieces;   /* the bytes each token renders to */
	llmcpu_strmap token_map; /* token text -> id of its first token */
	llmcpu_strmap merge_map; /* merge "lhs rhs" -> its rank: its index in the merges */

	llmcpu_token bos_id;
	llmcpu_token eos_id;
	llmcpu_token unk_id;
	llmcpu_token pad_id; /* -1 wherever the file names none */
	bool add_bos;        /* a sequence starts with BOS */
	bool add_eos;        /* a sequence ends with EOS (embedding models) */
	bool add_space_prefix;
	llmcpu_token byte_ids[256]; /* the <0xHH> token of each byte, or -1 */

	llmcpu_token eog_ids[LLMCPU_TOKENIZER_MAX_EOG]; /* end-of-generation tokens */
	size_t n_eog;

	/* User-defined tokens (function-call tags, runs of spaces or newlines): one token wherever their text appears.
	 * Sorted by first byte, then longest first; those starting with byte b are user_defined[at[b] .. at[b + 1]). */
	llmcpu_view_user_token user_defined;
	uint32_t user_defined_at[257];

	llmcpu_chat_format chat;
	llmcpu_token tok_turn_start;    /* <start_of_turn> | <|turn> | <|start_header_id|> | <|im_start|> */
	llmcpu_token tok_turn_end;      /* <end_of_turn> | <turn|> | <|eot_id|> | <|im_end|> */
	llmcpu_token tok_header_end;    /* <|end_header_id|> (llama3) */
	llmcpu_token tok_newline;       /* "\n" (gemma) */
	llmcpu_token tok_channel_start; /* <|channel> (gemma4): opens the thought channel */
	llmcpu_token tok_channel_end;   /* <channel|> */
	/* The template opens each reply with an empty thought channel (Gemma 4 with thinking off, where it has one). */
	bool empty_thought;
	/* FunctionGemma: the system prompt, with the function declarations, is a turn of its own under the "developer"
	 * role. */
	bool developer_turn;
	/* ChatML, from the template: the system prompt it writes when none is given, how each reply opens with thinking
	 * off and on, and the reasoning instruction the system turn starts with when thinking is on. Empty when there is
	 * none. */
	dd_string default_system;
	dd_string reply_open;
	dd_string reply_open_think;
	dd_string think_instructions;
	/* can_think: llmcpu_session_config.thinking lets the model reason. always_thinks: it reasons whatever it is
	 * told. */
	bool can_think;
	bool always_thinks;
	llmcpu_token tok_think;         /* <|think|> (gemma4) */
	llmcpu_token tok_thought_open;  /* <think> or <|channel>: the markers around the reasoning, -1 without them */
	llmcpu_token tok_thought_close; /* </think> or <channel|> */
	bool thought_label;             /* gemma4: the first line of the channel names it */

	/* TranslateGemma: language code -> English name, from the template; empty for other models. The entries are in the
	 * order the template lists them, each code once. */
	llmcpu_strmap language_map;
	dd_view_string language_names;
} llmcpu_tokenizer;

/* The bytes llmcpu_tokenizer_init() takes from its arena for this vocabulary, each allocation's alignment included,
 * so a block sized with it holds the tables. Zero when the vocabulary is refused; llmcpu_tokenizer_init() then says
 * why. */
size_t llmcpu_tokenizer_bytes(const llmcpu_gguf* g);

/* Reads the vocabulary of `g` into *out, allocating its tables from `arena`. On failure *out is unchanged and the
 * arena is restored to its state before the call. The tokenizer refers to `g`'s file and to the arena's allocations. */
dd_status llmcpu_tokenizer_init(dd_arena* arena, const llmcpu_gguf* g, llmcpu_tokenizer* out, dd_error* error);

/* Encodes the UTF-8 `text`, which may hold user-defined tokens' texts: those become their tokens, and the rest is
 * encoded on its own. Writes the ids to `out` as far as it holds them and sets *count to how many ids the text needs.
 * Its working memory comes from scratch, restored before it returns. */
dd_status llmcpu_tokenizer_encode(const llmcpu_tokenizer* tok, dd_string text, bool add_bos, llmcpu_slice_token out,
                                  size_t* count, dd_arena* scratch, dd_error* error);

/* The chunks that a byte-level vocabulary's pre-tokenizer cuts `text` into, which merges never cross, as views into
 * `text`. Count-first, like the encoders; `scratch` is as for llmcpu_tokenizer_encode(). */
dd_status llmcpu_tokenizer_pretokenize(const llmcpu_tokenizer* tok, dd_string text, dd_slice_string chunks,
                                       size_t* count, dd_arena* scratch, dd_error* error);

/* The bytes `token` renders to: byte tokens become their byte, control tokens nothing. Empty for an invalid id.
 * Valid as long as the tokenizer's arena. */
dd_string llmcpu_tokenizer_piece(const llmcpu_tokenizer* tok, llmcpu_token token);

/* The token's text as the file spells it; {NULL, 0} for an invalid id. Valid as long as the file. */
dd_string llmcpu_tokenizer_token(const llmcpu_tokenizer* tok, llmcpu_token token);

/* The id of the first token spelled `text`, or -1. */
llmcpu_token llmcpu_tokenizer_find(const llmcpu_tokenizer* tok, dd_string text);

/* True for tokens that end generation: the tokens listed in eog_ids. */
bool llmcpu_tokenizer_is_eog(const llmcpu_tokenizer* tok, llmcpu_token token);

llmcpu_chat_format llmcpu_tokenizer_chat_format(const llmcpu_tokenizer* tok);

/* TranslateGemma's language table, in template order. */
size_t llmcpu_tokenizer_n_languages(const llmcpu_tokenizer* tok);
dd_string llmcpu_tokenizer_language_code(const llmcpu_tokenizer* tok, size_t index);
dd_string llmcpu_tokenizer_language_name(const llmcpu_tokenizer* tok, size_t index);
/* The index of the entry whose code is exactly `code`, or SIZE_MAX. */
size_t llmcpu_tokenizer_find_language(const llmcpu_tokenizer* tok, dd_string code);

static inline size_t llmcpu_tokenizer_n_vocab(const llmcpu_tokenizer* tok)
{
	return tok->tokens.len;
}

static inline bool llmcpu_tokenizer_valid(const llmcpu_tokenizer* tok, llmcpu_token token)
{
	return token >= 0 && (size_t)token < tok->tokens.len;
}

#endif
