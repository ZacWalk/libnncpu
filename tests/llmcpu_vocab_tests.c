/* llmcpu_vocab_tests.c - the tokenizer on vocabularies built in memory: user-defined tokens, the pre-tokenizers, the
 * chat formats and generation prompts their templates imply, chat turns with thinking on and off, and the split of a
 * reply into its reasoning and its answer. */

#include "llmcpu_tests.h"

#include "llmcpu_test_support.h"

#include "session.h"

#include <string.h>

enum
{
	VOCAB_MAX_TOKENS = 256,
	VOCAB_TEXT = 1024
};

/* Tokens built in parts: the tokens of a text, or one token by its id. */
typedef struct token_list
{
	llmcpu_token p[VOCAB_MAX_TOKENS];
	size_t len;
} token_list;

static void list_text(llmcpu_test_vocab* v, token_list* list, const char* text)
{
	const llmcpu_slice_token room = {list->p + list->len, VOCAB_MAX_TOKENS - list->len};
	const size_t n = llmcpu_test_vocab_encode(v, text, false, room);
	if (DD_EXPECT(v->t, n <= room.len))
	{
		list->len += n;
	}
}

static void list_id(token_list* list, llmcpu_token id)
{
	if (list->len < VOCAB_MAX_TOKENS)
	{
		list->p[list->len++] = id;
	}
}

static llmcpu_view_token list_view(const token_list* list)
{
	llmcpu_view_token view;
	view.p = list->p;
	view.len = list->len;
	return view;
}

static bool tokens_are(const token_list* got, const llmcpu_token* want, size_t n)
{
	return got->len == n && memcmp(got->p, want, n * sizeof(llmcpu_token)) == 0;
}

static llmcpu_test_tokens tokens_of(const llmcpu_test_token* p, size_t len)
{
	llmcpu_test_tokens tokens;
	tokens.p = p;
	tokens.len = len;
	return tokens;
}

static llmcpu_test_pairs pairs_of(const llmcpu_test_pair* p, size_t len)
{
	llmcpu_test_pairs pairs;
	pairs.p = p;
	pairs.len = len;
	return pairs;
}

static llmcpu_test_strings strings_of(const char* const* p, size_t len)
{
	llmcpu_test_strings strings;
	strings.p = p;
	strings.len = len;
	return strings;
}

/* The tokens of a chat turn for message after context, as the tokenizer writes them. */
static void turn_tokens(llmcpu_test_vocab* v, llmcpu_view_token context, const char* system, const char* message,
                        bool thinking, token_list* out)
{
	dd_arena scratch;
	dd_error error;
	size_t n = 0;
	dd_status st;
	memset(&error, 0, sizeof error);
	llmcpu_test_arena(v->t, &scratch);
	st = llmcpu_session_turn_tokens(&v->tok, context, dd_string_cstr(system), dd_string_cstr(message), thinking,
	                                (llmcpu_slice_token){out->p, VOCAB_MAX_TOKENS}, &n, &scratch, &error);
	dd_arena_free(&scratch);
	out->len = DD_EXPECT_OK(v->t, st) && DD_EXPECT(v->t, n <= VOCAB_MAX_TOKENS) ? n : 0;
}

/* Whether ids read as want, written as a template writes them: control tokens by name, the rest by their pieces. */
static bool rendered(llmcpu_test_vocab* v, const token_list* ids, const char* want)
{
	char text[VOCAB_TEXT];
	size_t len = 0;
	for (size_t i = 0; i < ids->len; ++i)
	{
		const llmcpu_token id = ids->p[i];
		const dd_string s = v->tok.types.p[id] == LLMCPU_TOKEN_TYPE_CONTROL ? llmcpu_tokenizer_token(&v->tok, id)
		                                                                    : llmcpu_tokenizer_piece(&v->tok, id);
		if (len + s.len >= sizeof text)
		{
			return false;
		}
		if (s.len != 0)
		{
			memcpy(text + len, s.p, s.len);
		}
		len += s.len;
	}
	return dd_string_eq(dd_string_make((const uint8_t*)text, len), dd_string_cstr(want));
}

/* Whether a turn for message, with no context before it, renders as want. */
static bool turn_reads(llmcpu_test_vocab* v, const char* system, bool thinking, const char* want)
{
	token_list ids;
	const llmcpu_view_token none = {NULL, 0};
	turn_tokens(v, none, system, "Hi", thinking, &ids);
	return rendered(v, &ids, want);
}

/* The chunks the pre-tokenizer cuts text into, against want. */
static bool pretokenized_as(llmcpu_test_vocab* v, const char* text, llmcpu_test_strings want)
{
	dd_string chunks[32];
	dd_arena scratch;
	dd_error error;
	size_t n = 0;
	dd_status st;
	bool same;
	memset(&error, 0, sizeof error);
	llmcpu_test_arena(v->t, &scratch);
	st = llmcpu_tokenizer_pretokenize(&v->tok, dd_string_cstr(text), (dd_slice_string){chunks, 32}, &n, &scratch,
	                                  &error);
	dd_arena_free(&scratch);
	same = st == DD_OK && n == want.len;
	for (size_t i = 0; same && i < n; ++i)
	{
		same = llmcpu_test_is_text(chunks[i], want.p[i]);
	}
	return same;
}

/* User-defined tokens (FunctionGemma's tags, Gemma's newline and space runs) are one token wherever they appear,
 * longest first; control tokens are not. A vocabulary with function tags is FunctionGemma's: its system prompt gets a
 * developer turn, and a function response ends generation. */
static void test_vocab_user_defined_tokens(dd_test* t)
{
	static const llmcpu_test_token tokens[] = {
		{"<pad>", 3},
		{"<eos>", 3},
		{"<bos>", 3},
		{"<unk>", 3},
		{"a", 1},
		{"b", 1},
		{"\xE2\x96\x81", 1},
		{"<escape>", 4},
		{"\n", 4},
		{"\n\n", 4},
		{"  ", 4},
		{"<start_of_turn>", 3},
		{"<end_of_turn>", 3},
		{"<start_function_declaration>", 4},
		{"<start_function_response>", 4},
	};
	static const llmcpu_test_pair strings[] = {{"tokenizer.ggml.model", "llama"}};
	static const llmcpu_token want[] = {4, 7, 5, 9, 8, 4, 10, 5};
	llmcpu_test_vocab v;
	llmcpu_test_vocab_begin(t, &v);
	llmcpu_test_gguf_vocab(&v.file, tokens_of(tokens, sizeof tokens / sizeof tokens[0]), pairs_of(strings, 1),
	                       strings_of(NULL, 0));
	if (llmcpu_test_vocab_load(&v))
	{
		token_list got;
		got.len = 0;
		list_text(&v, &got, "a<escape>b\n\n\na  b");
		DD_EXPECT(t, tokens_are(&got, want, 8));
		DD_EXPECT(t, v.tok.chat == LLMCPU_CHAT_GEMMA && v.tok.developer_turn);
		DD_EXPECT(t, llmcpu_tokenizer_is_eog(&v.tok, 14) && llmcpu_tokenizer_is_eog(&v.tok, 12) &&
		                 !llmcpu_tokenizer_is_eog(&v.tok, 13));
	}
	llmcpu_test_vocab_end(&v);
}

/* Token types are read by value whatever integer type the file writes them as: a UINT32 array (as some converters
 * write it) gives the same types as an INT32 one, so a control token stays a control token. */
static void test_vocab_token_type_integers(dd_test* t)
{
	static const llmcpu_test_token tokens[] = {
		{"<pad>", 3}, {"<eos>", 3}, {"<bos>", 3}, {"a", 1}, {"<start_of_turn>", 3}, {"\n", 4},
	};
	static const llmcpu_test_pair strings[] = {{"tokenizer.ggml.model", "llama"}};
	llmcpu_test_vocab v;
	llmcpu_test_vocab_begin(t, &v);
	llmcpu_test_gguf_vocab_uint32_types(&v.file, tokens_of(tokens, sizeof tokens / sizeof tokens[0]),
	                                    pairs_of(strings, 1), strings_of(NULL, 0));
	if (llmcpu_test_vocab_load(&v))
	{
		DD_EXPECT(t, v.tok.types.p[0] == LLMCPU_TOKEN_TYPE_CONTROL);
		DD_EXPECT(t, v.tok.types.p[3] == LLMCPU_TOKEN_TYPE_NORMAL);
		DD_EXPECT(t, v.tok.types.p[4] == LLMCPU_TOKEN_TYPE_CONTROL);
		DD_EXPECT(t, v.tok.types.p[5] == LLMCPU_TOKEN_TYPE_USER_DEFINED);
	}
	llmcpu_test_vocab_end(&v);
}

/* A NaN SentencePiece score would leave the merge order undefined: the vocabulary is refused. */
static void test_vocab_nan_score(dd_test* t)
{
	static const llmcpu_test_token tokens[] = {{"<unk>", 2}, {"<s>", 3}, {"</s>", 3}, {"a", 1}, {"b", 1}, {"ab", 1}};
	static const llmcpu_test_pair strings[] = {{"tokenizer.ggml.model", "llama"}};
	static const char key[] = "tokenizer.ggml.scores";
	llmcpu_test_vocab v;
	llmcpu_test_vocab_begin(t, &v);
	llmcpu_test_gguf_vocab(&v.file, tokens_of(tokens, sizeof tokens / sizeof tokens[0]), pairs_of(strings, 1),
	                       strings_of(NULL, 0));
	const dd_view_u8 file = llmcpu_test_gguf_bytes(&v.file);
	dd_slice_u8 copy = llmcpu_test_bytes(t, file.len);
	if (copy.len == file.len && file.len != 0)
	{
		size_t at = SIZE_MAX;
		memcpy(copy.p, file.p, file.len);
		for (size_t i = 0; i + sizeof key - 1 <= copy.len && at == SIZE_MAX; ++i)
		{
			at = memcmp(copy.p + i, key, sizeof key - 1) == 0 ? i + sizeof key - 1 : SIZE_MAX;
		}
		/* After the key: the array's type, its element type and its count, then the scores. */
		at += at == SIZE_MAX ? 0 : 4 + 4 + 8 + 4 * 4;
		if (DD_EXPECT(t, at != SIZE_MAX && at + 4 <= copy.len))
		{
			static const uint8_t nan_bits[] = {0x00, 0x00, 0xC0, 0x7F};
			llmcpu_gguf g;
			llmcpu_tokenizer tok;
			dd_error error;
			memset(&error, 0, sizeof error);
			memcpy(copy.p + at, nan_bits, sizeof nan_bits);
			if (DD_EXPECT_OK(t, llmcpu_gguf_parse(dd_slice_u8_view(copy), &v.arena, &g, &error)))
			{
				DD_EXPECT_STATUS(t, DD_MALFORMED, llmcpu_tokenizer_init(&v.arena, &g, &tok, &error));
			}
		}
	}
	llmcpu_test_bytes_free(t, copy);
	llmcpu_test_vocab_end(&v);
}

static void test_vocab_translation_languages(dd_test* t)
{
	static const llmcpu_test_token tokens[] = {
		{"<pad>", 3}, {"<eos>", 3}, {"<bos>", 3}, {"<start_of_turn>", 3}, {"<end_of_turn>", 3}, {"\n", 4},
	};
	static const llmcpu_test_pair strings[] = {
		{"tokenizer.chat_template",
	     "{%- set languages = {\n    \"de\": \"German\",\n    \"pt-BR\": \"Portuguese\",\n}\n"
	     "-%}{{ bos_token }}{{ content[\"source_lang_code\"] }}"},
	};
	llmcpu_test_vocab v;
	llmcpu_test_vocab_begin(t, &v);
	llmcpu_test_gguf_vocab(&v.file, tokens_of(tokens, sizeof tokens / sizeof tokens[0]), pairs_of(strings, 1),
	                       strings_of(NULL, 0));
	if (llmcpu_test_vocab_load(&v))
	{
		const size_t de = llmcpu_tokenizer_find_language(&v.tok, (dd_string)DD_STR("de"));
		const size_t pt = llmcpu_tokenizer_find_language(&v.tok, (dd_string)DD_STR("pt-BR"));
		DD_EXPECT(t, v.tok.chat == LLMCPU_CHAT_GEMMA && !v.tok.developer_turn);
		DD_EXPECT_EQ_U64(t, 2, llmcpu_tokenizer_n_languages(&v.tok));
		DD_EXPECT(t, de != SIZE_MAX && llmcpu_test_is_text(llmcpu_tokenizer_language_name(&v.tok, de), "German"));
		DD_EXPECT(t, pt != SIZE_MAX && llmcpu_test_is_text(llmcpu_tokenizer_language_name(&v.tok, pt), "Portuguese"));
		DD_EXPECT(t, llmcpu_tokenizer_find_language(&v.tok, (dd_string)DD_STR("xx")) == SIZE_MAX);
	}
	llmcpu_test_vocab_end(&v);
}

/* Qwen's pre-tokenizers take digits one at a time, llama-bpe's in runs of up to three. All keep full-width and CJK
 * punctuation and symbols such as arrows out of the words beside them, and only Qwen3.5's keeps combining marks
 * (Devanagari's vowel signs) inside them. */
static void test_vocab_pretokenize_qwen(dd_test* t)
{
	static const llmcpu_test_token tokens[] = {{"a", 1}, {"b", 1}, {"ab", 1}};
	static const char* const merges[] = {"a b"};
	static const char* const pres[] = {"llama-bpe", "qwen2", "qwen35"};
	/* "ab 12345 你好？→x" */
	static const char text[] = "ab 12345 \xE4\xBD\xA0\xE5\xA5\xBD\xEF\xBC\x9F\xE2\x86\x92x";
	static const char* const want_qwen[] =
		{"ab", " ", "1", "2", "3", "4", "5", " \xE4\xBD\xA0\xE5\xA5\xBD", "\xEF\xBC\x9F\xE2\x86\x92", "x"};
	static const char* const want_llama[] =
		{"ab", " ", "123", "45", " \xE4\xBD\xA0\xE5\xA5\xBD", "\xEF\xBC\x9F\xE2\x86\x92", "x"};
	/* नमस्ते: न म स ् त े, where ् and े are combining marks. */
	static const char hindi[] = "\xE0\xA4\xA8\xE0\xA4\xAE\xE0\xA4\xB8\xE0\xA5\x8D\xE0\xA4\xA4\xE0\xA5\x87";
	static const char* const want_split[] = {"\xE0\xA4\xA8\xE0\xA4\xAE\xE0\xA4\xB8", "\xE0\xA5\x8D\xE0\xA4\xA4",
	                                         "\xE0\xA5\x87"};
	static const char* const want_whole[] = {hindi};
	static const llmcpu_vocab_pre want_pre[] = {LLMCPU_PRE_LLAMA3, LLMCPU_PRE_QWEN2, LLMCPU_PRE_QWEN35};
	for (size_t i = 0; i < 3; ++i)
	{
		const llmcpu_test_pair strings[] = {{"tokenizer.ggml.model", "gpt2"}, {"tokenizer.ggml.pre", pres[i]}};
		llmcpu_test_vocab v;
		llmcpu_test_vocab_begin(t, &v);
		llmcpu_test_gguf_vocab(&v.file, tokens_of(tokens, 3), pairs_of(strings, 2), strings_of(merges, 1));
		if (llmcpu_test_vocab_load(&v))
		{
			DD_EXPECT(t, v.tok.pre == want_pre[i]);
			DD_EXPECT(t, i == 0 ? pretokenized_as(&v, text, strings_of(want_llama, 7))
			                    : pretokenized_as(&v, text, strings_of(want_qwen, 10)));
			DD_EXPECT(t, i == 2 ? pretokenized_as(&v, hindi, strings_of(want_whole, 1))
			                    : pretokenized_as(&v, hindi, strings_of(want_split, 3)));
			if (i == 1)
			{
				static const llmcpu_token ab[] = {2};
				token_list got;
				got.len = 0;
				list_text(&v, &got, "ab");
				DD_EXPECT(t, tokens_are(&got, ab, 1));
			}
		}
		llmcpu_test_vocab_end(&v);
	}
}

/* Qwen3.5's generation prompt (thinking off unless asked for) and Qwen3.8's (on unless switched off, with an
 * instruction for its reasoning effort), cut down to the parts llmcpu reads. */
static const char qwen35_template[] =
	"{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- if enable_thinking is defined and "
	"enable_thinking is true %}{{- '<think>\\n' }}{%- else %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}"
	"{%- endif %}";
static const char qwen38_template[] =
	"{%- if enable_thinking is undefined or enable_thinking is true %}"
	"{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}"
	"{%- if resolved_reasoning_effort == 'xhigh' %}"
	"{%- set reasoning_instructions = 'Think hard.\\nThen answer.' %}"
	"{%- elif resolved_reasoning_effort == 'low' %}{%- set reasoning_instructions = 'Be brief.' %}{%- endif %}"
	"{%- endif %}"
	"{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- if enable_thinking is defined and "
	"enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- else %}{{- '<think>\\n' }}{%- endif %}"
	"{%- endif %}";

/* A vocabulary with <|im_start|> and <|im_end|> takes ChatML turns, and the template says what llmcpu writes on its
 * own: Qwen2.5's default system prompt, the empty <think> block that turns thinking off (Qwen3, 3.5, 3.8), or the open
 * one of a model that always thinks - and, with thinking on, how the reply opens (Qwen3.5 and 3.8 write "<think>\n",
 * Qwen3 nothing) and the instruction for Qwen3.8's default reasoning effort. */
static void test_vocab_chatml(dd_test* t)
{
	static const llmcpu_test_token tokens[] = {
		{"<|endoftext|>", 3}, {"<|im_start|>", 3}, {"<|im_end|>", 3}, {"a", 1}, {"b", 1}, {"ab", 1},
		{"<think>", 4},       {"</think>", 4},
	};
	static const char* const merges[] = {"a b"};
	static const char* const templates[] = {
		"{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}{%- else %}"
		"{{- '<|im_start|>system\\nYou are Qwen, a helpful assistant.<|im_end|>\\n' }}{%- endif %}"
		"{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}",
		"{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}"
		"{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- if enable_thinking is defined and "
		"enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}",
		"{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>\\n' }}{%- endif %}",
		qwen35_template,
		qwen38_template,
	};
	static const char* const want_system[] = {"You are Qwen, a helpful assistant.", "", "", "", ""};
	static const char* const want_open[] = {"", "<think>\n\n</think>\n\n", "<think>\n", "<think>\n\n</think>\n\n",
	                                        "<think>\n\n</think>\n\n"};
	static const char* const want_open_think[] = {"", "", "", "<think>\n", "<think>\n"};
	static const bool want_can_think[] = {false, true, false, true, true};
	static const char* const want_instructions[] = {"", "", "", "", "Think hard.\nThen answer."};
	for (size_t i = 0; i < 5; ++i)
	{
		const llmcpu_test_pair strings[] = {{"tokenizer.ggml.model", "gpt2"},
		                                    {"tokenizer.chat_template", templates[i]}};
		llmcpu_test_vocab v;
		llmcpu_test_vocab_begin(t, &v);
		llmcpu_test_gguf_vocab(&v.file, tokens_of(tokens, sizeof tokens / sizeof tokens[0]), pairs_of(strings, 2),
		                       strings_of(merges, 1));
		if (llmcpu_test_vocab_load(&v))
		{
			const llmcpu_tokenizer* tk = &v.tok;
			DD_EXPECT(t, tk->chat == LLMCPU_CHAT_CHATML && tk->tok_turn_start == 1 && tk->tok_turn_end == 2);
			DD_EXPECT(t, llmcpu_test_is_text(tk->default_system, want_system[i]));
			DD_EXPECT(t, llmcpu_test_is_text(tk->reply_open, want_open[i]));
			DD_EXPECT(t, llmcpu_tokenizer_is_eog(tk, 2) && llmcpu_tokenizer_is_eog(tk, 0));
			DD_EXPECT(t, tk->tok_thought_open == 6 && tk->tok_thought_close == 7);
			DD_EXPECT(t, llmcpu_test_is_text(tk->reply_open_think, want_open_think[i]));
			DD_EXPECT(t, tk->can_think == want_can_think[i] && tk->always_thinks == (i == 2));
			DD_EXPECT(t, llmcpu_test_is_text(tk->think_instructions, want_instructions[i]));
		}
		llmcpu_test_vocab_end(&v);
	}
}

/* ---- thinking ----------------------------------------------------------------------------------------------------- */

static const llmcpu_test_token chatml_specials[] = {
	{"<|endoftext|>", 3}, {"<|im_start|>", 3}, {"<|im_end|>", 3}, {"<think>", 4}, {"</think>", 4},
};
static const llmcpu_test_token gemma4_specials[] = {
	{"<pad>", 3}, {"<eos>", 3},     {"<bos>", 3},      {"<|turn>", 3},    {"<turn|>", 3},
	{"\n", 4},    {"<|think|>", 3}, {"<|channel>", 4}, {"<channel|>", 4},
};
static const char gemma4_template[] = "{%- if enable_thinking -%}{{- '<|think|>\\n' -}}{%- endif -%}";

/* Vocabularies from the tally rather than the stack, which several would crowd; zeroed, so that ending one never begun
 * is harmless. */
static llmcpu_test_vocab* vocabs_make(dd_test* t, size_t n)
{
	return (llmcpu_test_vocab*)(void*)llmcpu_test_bytes(t, n * sizeof(llmcpu_test_vocab)).p;
}

static void vocabs_free(dd_test* t, llmcpu_test_vocab* vocabs, size_t n)
{
	for (size_t i = 0; i < n; ++i)
	{
		llmcpu_test_vocab_end(&vocabs[i]);
	}
	llmcpu_test_bytes_free(t, dd_slice_u8_make((uint8_t*)(void*)vocabs, n * sizeof(llmcpu_test_vocab)));
}

/* A vocabulary in which every printable ASCII character is a token, so that any prompt text encodes, and renders back,
 * exactly; extra are the model's special tokens. Byte-level (gpt2) for ChatML, SentencePiece for Gemma. */
static bool load_ascii_vocab(dd_test* t, llmcpu_test_tokens extra, bool byte_level, const char* chat_template,
                             llmcpu_test_vocab* v)
{
	static const char* const merges[] = {"a b"};
	char chars[94][2];
	llmcpu_test_token tokens[128];
	size_t n = 0;
	llmcpu_test_pair strings[2];
	llmcpu_test_vocab_begin(t, v);
	for (size_t i = 0; i < extra.len; ++i)
	{
		tokens[n++] = extra.p[i];
	}
	for (size_t c = 0; c < 94; ++c)
	{
		chars[c][0] = (char)(0x21 + c);
		chars[c][1] = '\0';
		tokens[n].text = chars[c];
		tokens[n].type = 1;
		++n;
	}
	strings[0].key = "tokenizer.chat_template";
	strings[0].value = chat_template;
	if (byte_level)
	{
		tokens[n].text = "\xC4\xA0"; /* a space, byte-level */
		tokens[n++].type = 1;
		tokens[n].text = "\xC4\x8A"; /* a newline */
		tokens[n++].type = 1;
		tokens[n].text = "ab";
		tokens[n++].type = 1;
		strings[1].key = "tokenizer.ggml.model";
		strings[1].value = "gpt2";
	}
	else
	{
		tokens[n].text = "\xE2\x96\x81"; /* a space, SentencePiece */
		tokens[n++].type = 1;
	}
	llmcpu_test_gguf_vocab(&v->file, tokens_of(tokens, n), pairs_of(strings, byte_level ? 2u : 1u),
	                       byte_level ? strings_of(merges, 1) : strings_of(NULL, 0));
	return llmcpu_test_vocab_load(v);
}

/* Chat turns with thinking on and off, as the templates write them: Qwen3.8's reasoning instruction heads the system
 * turn and the reply opens with "<think>\n" (Qwen3's with nothing); Gemma 4's <|think|> heads a system turn, written
 * for it alone if need be, and replaces the empty thought channel of the 26B and 31B templates. */
static void test_chat_turn_thinking(dd_test* t)
{
	static const char qwen3_template[] =
		"{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- if enable_thinking is defined and "
		"enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}";
	static const char gemma26_template[] = "{%- if enable_thinking -%}{{- '<|think|>\\n' -}}{%- endif -%}"
										   "{{- '<|channel>thought\\n<channel|>' -}}";
	llmcpu_test_vocab* vocabs = vocabs_make(t, 4);
	const llmcpu_test_tokens chatml = tokens_of(chatml_specials, sizeof chatml_specials / sizeof chatml_specials[0]);
	const llmcpu_test_tokens gemma4 = tokens_of(gemma4_specials, sizeof gemma4_specials / sizeof gemma4_specials[0]);
	if (vocabs == NULL)
	{
		return;
	}
	if (load_ascii_vocab(t, chatml, true, qwen38_template, &vocabs[0]) &&
	    load_ascii_vocab(t, chatml, true, qwen3_template, &vocabs[1]) &&
	    load_ascii_vocab(t, gemma4, false, gemma4_template, &vocabs[2]) &&
	    load_ascii_vocab(t, gemma4, false, gemma26_template, &vocabs[3]))
	{
		llmcpu_test_vocab* q38 = &vocabs[0];
		llmcpu_test_vocab* q3 = &vocabs[1];
		llmcpu_test_vocab* g4 = &vocabs[2];
		llmcpu_test_vocab* g26 = &vocabs[3];
		const llmcpu_tokenizer* t38 = &q38->tok;
		const llmcpu_tokenizer* t4 = &g4->tok;
		const llmcpu_view_token none = {NULL, 0};
		token_list first;
		token_list context;
		token_list more;
		DD_EXPECT(t, t38->can_think && q3->tok.can_think && t4->can_think && g26->tok.can_think);
		DD_EXPECT(t, !t4->empty_thought && g26->tok.empty_thought);
		DD_EXPECT(t,
		          t4->chat == LLMCPU_CHAT_GEMMA4 && t4->thought_label && t4->tok_thought_open == t4->tok_channel_start);

		turn_tokens(q38, none, "Be helpful.", "Hi", true, &first);
		DD_EXPECT(
			t, rendered(q38, &first,
		                "<|im_start|>system\nThink hard.\nThen answer.\n\nBe helpful.<|im_end|>\n<|im_start|>user\nHi"
		                "<|im_end|>\n<|im_start|>assistant\n<think>\n"));
		context = first;
		list_text(q38, &context, "Ok");
		list_id(&context, t38->tok_turn_end);
		turn_tokens(q38, list_view(&context), "Be helpful.", "More", true, &more);
		DD_EXPECT(t, rendered(q38, &more, "\n<|im_start|>user\nMore<|im_end|>\n<|im_start|>assistant\n<think>\n"));
		DD_EXPECT(t, turn_reads(q38, "", true,
		                        "<|im_start|>system\nThink hard.\nThen answer.<|im_end|>\n<|im_start|>user\nHi"
		                        "<|im_end|>\n<|im_start|>assistant\n<think>\n"));
		DD_EXPECT(t, turn_reads(q38, "Be helpful.", false,
		                        "<|im_start|>system\nBe helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
		                        "<|im_start|>assistant\n<think>\n\n</think>\n\n"));
		DD_EXPECT(t, turn_reads(q3, "", true, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"));
		DD_EXPECT(t, turn_reads(q3, "", false,
		                        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));
		DD_EXPECT(t,
		          turn_reads(g4, "Be helpful.", true,
		                     "<|turn>system\n<|think|>\nBe helpful.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"));
		DD_EXPECT(t, turn_reads(g4, "", true,
		                        "<|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"));
		DD_EXPECT(t, turn_reads(g4, "", false, "<|turn>user\nHi<turn|>\n<|turn>model\n"));
		DD_EXPECT(t, turn_reads(g26, "", false, "<|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"));
		DD_EXPECT(t, turn_reads(g26, "", true,
		                        "<|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"));
	}
	vocabs_free(t, vocabs, 4);
}

/* A reply routed after its context: the reasoning shown, the answer shown, and how many tokens were reasoning. */
typedef struct split_result
{
	char thought[VOCAB_TEXT];
	size_t thought_len;
	char answer[VOCAB_TEXT];
	size_t answer_len;
	int32_t n_thought;
} split_result;

static void append_text(char* buffer, size_t* len, dd_string s)
{
	if (*len + s.len < VOCAB_TEXT && s.len != 0)
	{
		memcpy(buffer + *len, s.p, s.len);
		*len += s.len;
	}
	buffer[*len] = '\0';
}

static void run_split(llmcpu_test_vocab* v, const token_list* context, const token_list* reply, split_result* r)
{
	llmcpu_thought_split split;
	memset(&split, 0, sizeof split);
	memset(r, 0, sizeof *r);
	llmcpu_thought_split_start(&split, &v->tok, list_view(context));
	for (size_t i = 0; i < reply->len; ++i)
	{
		dd_string shown = dd_string_make(NULL, 0);
		const llmcpu_token token = reply->p[i];
		const bool reasoning = llmcpu_thought_split_route(&split, token, llmcpu_tokenizer_piece(&v->tok, token),
		                                                  &shown);
		if (reasoning)
		{
			append_text(r->thought, &r->thought_len, shown);
			r->n_thought += 1;
		}
		else
		{
			append_text(r->answer, &r->answer_len, shown);
		}
	}
}

/* A reply's reasoning and answer are told apart by the thought markers, which show nowhere, as do a Gemma 4 channel's
 * name line and the newlines that open the reasoning and the answer. A call that carries on picks up where the context
 * left off, within the current turn. */
static void test_thought_split(dd_test* t)
{
	llmcpu_test_vocab* vocabs = vocabs_make(t, 2);
	const llmcpu_test_tokens chatml = tokens_of(chatml_specials, sizeof chatml_specials / sizeof chatml_specials[0]);
	const llmcpu_test_tokens gemma4 = tokens_of(gemma4_specials, sizeof gemma4_specials / sizeof gemma4_specials[0]);
	if (vocabs == NULL)
	{
		return;
	}
	if (load_ascii_vocab(t, chatml, true, qwen38_template, &vocabs[0]) &&
	    load_ascii_vocab(t, gemma4, false, gemma4_template, &vocabs[1]))
	{
		llmcpu_test_vocab* q = &vocabs[0];
		llmcpu_test_vocab* g = &vocabs[1];
		const llmcpu_tokenizer* tq = &q->tok;
		const llmcpu_tokenizer* tg = &g->tok;
		const llmcpu_view_token none = {NULL, 0};
		token_list qp;
		token_list gp;
		token_list reply;
		token_list context;
		split_result r;

		/* Qwen: the prompt opened the reasoning; "Plan\n" is 5 tokens. */
		turn_tokens(q, none, "", "Hi", true, &qp);
		reply.len = 0;
		list_text(q, &reply, "Plan\n");
		list_id(&reply, tq->tok_thought_close);
		list_text(q, &reply, "\n\nDone");
		run_split(q, &qp, &reply, &r);
		DD_EXPECT(t, strcmp(r.thought, "Plan\n") == 0 && strcmp(r.answer, "Done") == 0 && r.n_thought == 6);

		/* Gemma 4: the model opens its thought channel and names it. */
		turn_tokens(g, none, "", "Hi", true, &gp);
		reply.len = 0;
		list_id(&reply, tg->tok_thought_open);
		list_text(g, &reply, "thought");
		list_id(&reply, tg->tok_newline);
		list_text(g, &reply, "Why");
		list_id(&reply, tg->tok_newline);
		list_id(&reply, tg->tok_thought_close);
		list_text(g, &reply, "Sky");
		run_split(g, &gp, &reply, &r);
		DD_EXPECT(t, strcmp(r.thought, "Why\n") == 0 && strcmp(r.answer, "Sky") == 0 && r.n_thought == 14);

		/* Carrying on in the middle of the channel's name. */
		context = gp;
		list_id(&context, tg->tok_thought_open);
		list_text(g, &context, "tho");
		reply.len = 0;
		list_text(g, &reply, "ught");
		list_id(&reply, tg->tok_newline);
		list_text(g, &reply, "X");
		run_split(g, &context, &reply, &r);
		DD_EXPECT(t, strcmp(r.thought, "X") == 0 && r.answer_len == 0);

		/* Thinking off: after the empty block, the answer's opening newline goes. */
		turn_tokens(q, none, "", "Hi", false, &context);
		reply.len = 0;
		list_text(q, &reply, "\nA");
		run_split(q, &context, &reply, &r);
		DD_EXPECT(t, strcmp(r.answer, "A") == 0 && r.thought_len == 0);

		/* A reasoning block left open in an earlier turn does not reach this one. */
		context = qp;
		list_text(q, &context, "x");
		list_id(&context, tq->tok_turn_end);
		list_text(q, &context, "\n");
		list_id(&context, tq->tok_turn_start);
		list_text(q, &context, "assistant\n");
		reply.len = 0;
		list_text(q, &reply, "B");
		run_split(q, &context, &reply, &r);
		DD_EXPECT(t, strcmp(r.answer, "B") == 0 && r.thought_len == 0);
	}
	vocabs_free(t, vocabs, 2);
}

/* The encoder writes as many tokens as its slice holds and says how many the text needs, so a count above the slice's
 * length means the slice was too small. */
static void test_vocab_encode_counts(dd_test* t)
{
	static const llmcpu_test_token tokens[] = {{"<bos>", 3}, {"a", 1}, {"b", 1}, {"\xE2\x96\x81", 1}};
	static const llmcpu_test_pair strings[] = {{"tokenizer.ggml.model", "llama"}};
	llmcpu_test_vocab v;
	llmcpu_test_vocab_begin(t, &v);
	llmcpu_test_gguf_vocab(&v.file, tokens_of(tokens, 4), pairs_of(strings, 1), strings_of(NULL, 0));
	if (llmcpu_test_vocab_load(&v))
	{
		llmcpu_token two[2] = {-7, -7};
		const size_t needed = llmcpu_test_vocab_encode(&v, "abab", false, (llmcpu_slice_token){NULL, 0});
		const size_t again = llmcpu_test_vocab_encode(&v, "abab", false, (llmcpu_slice_token){two, 2});
		DD_EXPECT(t, needed > 2 && again == needed && two[0] >= 0 && two[1] >= 0);
	}
	llmcpu_test_vocab_end(&v);
}

static const dd_test_case llmcpu_vocab_cases[] = {
	{"vocab_user_defined_tokens", test_vocab_user_defined_tokens},
	{"vocab_token_type_integers", test_vocab_token_type_integers},
	{"vocab_nan_score", test_vocab_nan_score},
	{"vocab_translation_languages", test_vocab_translation_languages},
	{"vocab_pretokenize_qwen", test_vocab_pretokenize_qwen},
	{"vocab_chatml", test_vocab_chatml},
	{"vocab_encode_counts", test_vocab_encode_counts},
	{"chat_turn_thinking", test_chat_turn_thinking},
	{"thought_split", test_thought_split},
};

const dd_test_suite llmcpu_vocab_suite = {"llmcpu_vocab", llmcpu_vocab_cases,
                                          sizeof llmcpu_vocab_cases / sizeof llmcpu_vocab_cases[0]};
