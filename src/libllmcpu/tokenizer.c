/* tokenizer.c - the vocabulary's tokenizer: its tables from the GGUF metadata, and the three encoders with their
 * pre-tokenizer. See tokenizer.h. The reference tokenizer's algorithms, step for step: a symbol is a range of the
 * text's bytes, a merge joins adjacent ranges, and a lookup hashes a view, so no string is built per symbol or
 * lookup. */

#include "tokenizer.h"

#include "runtime.h"

#include <math.h>
#include <string.h>

/* No position: what a search answers when it finds nothing. */
static const size_t tok_none = SIZE_MAX;

/* ---- Names the tokenizer looks up ---- */

enum tok_name
{
	TOK_NAME_START_OF_TURN,
	TOK_NAME_TURN,
	TOK_NAME_END_OF_TURN,
	TOK_NAME_TURN_END,
	TOK_NAME_NEWLINE,
	TOK_NAME_START_HEADER,
	TOK_NAME_END_HEADER,
	TOK_NAME_EOT_ID,
	TOK_NAME_IM_START,
	TOK_NAME_IM_END,
	TOK_NAME_CHANNEL_START,
	TOK_NAME_CHANNEL_END,
	TOK_NAME_START_FUNCTION_DECLARATION,
	TOK_NAME_THINK,
	TOK_NAME_THINK_OPEN,
	TOK_NAME_THINK_CLOSE,
	TOK_NAME_START_FUNCTION_RESPONSE,
	TOK_NAME_EOM_ID,
	TOK_NAME_END_OF_TEXT,
	TOK_NAME_ENDOFTEXT,
	TOK_NAME_EOS,
	TOK_NAME_SLASH_S,
	TOK_NAME_COUNT
};

static const dd_string k_tok_names[TOK_NAME_COUNT] = {
	DD_STR("<start_of_turn>"),
	DD_STR("<|turn>"),
	DD_STR("<end_of_turn>"),
	DD_STR("<turn|>"),
	DD_STR("\n"),
	DD_STR("<|start_header_id|>"),
	DD_STR("<|end_header_id|>"),
	DD_STR("<|eot_id|>"),
	DD_STR("<|im_start|>"),
	DD_STR("<|im_end|>"),
	DD_STR("<|channel>"),
	DD_STR("<channel|>"),
	DD_STR("<start_function_declaration>"),
	DD_STR("<|think|>"),
	DD_STR("<think>"),
	DD_STR("</think>"),
	DD_STR("<start_function_response>"),
	DD_STR("<|eom_id|>"),
	DD_STR("<|end_of_text|>"),
	DD_STR("<|endoftext|>"),
	DD_STR("<eos>"),
	DD_STR("</s>"),
};

/* ---- Character classes for the pre-tokenizer ---- */

enum tok_class
{
	TOK_LETTER,
	TOK_DIGIT,
	TOK_SPACE,
	TOK_NEWLINE,
	TOK_OTHER,
	TOK_MARK, /* a combining mark: a letter or punctuation, per pre-tokenizer */
};

typedef struct tok_range
{
	uint32_t lo;
	uint32_t hi;
	enum tok_class cls;
} tok_range;

/* Codepoints past ASCII whose class is not the default, letter. Sorted and disjoint, for a binary search. */
static const tok_range k_ranges[] = {
	{0x00A1, 0x00A9, TOK_OTHER},   {0x00AB, 0x00B1, TOK_OTHER},   {0x00B2, 0x00B3, TOK_DIGIT},
	{0x00B4, 0x00B4, TOK_OTHER},   {0x00B6, 0x00B8, TOK_OTHER},   {0x00B9, 0x00B9, TOK_DIGIT},
	{0x00BB, 0x00BB, TOK_OTHER},   {0x00BC, 0x00BE, TOK_DIGIT},   {0x00BF, 0x00BF, TOK_OTHER},
	{0x00D7, 0x00D7, TOK_OTHER},   {0x00F7, 0x00F7, TOK_OTHER},   {0x0300, 0x036F, TOK_MARK},
	{0x0483, 0x0489, TOK_MARK},    {0x055A, 0x055F, TOK_OTHER},   {0x0589, 0x058A, TOK_OTHER},
	{0x0591, 0x05BD, TOK_MARK},    {0x05BE, 0x05BE, TOK_OTHER},   {0x05BF, 0x05BF, TOK_MARK},
	{0x05C0, 0x05C0, TOK_OTHER},   {0x05C1, 0x05C2, TOK_MARK},    {0x05C3, 0x05C3, TOK_OTHER},
	{0x05C4, 0x05C5, TOK_MARK},    {0x05C6, 0x05C6, TOK_OTHER},   {0x05C7, 0x05C7, TOK_MARK},
	{0x05F3, 0x05F4, TOK_OTHER},   {0x0600, 0x060F, TOK_OTHER},   {0x0610, 0x061A, TOK_MARK},
	{0x061B, 0x061F, TOK_OTHER},   {0x064B, 0x065F, TOK_MARK},    {0x0660, 0x0669, TOK_DIGIT},
	{0x066A, 0x066D, TOK_OTHER},   {0x0670, 0x0670, TOK_MARK},    {0x06D4, 0x06D4, TOK_OTHER},
	{0x06D6, 0x06DC, TOK_MARK},    {0x06DD, 0x06DE, TOK_OTHER},   {0x06DF, 0x06E4, TOK_MARK},
	{0x06E7, 0x06E8, TOK_MARK},    {0x06E9, 0x06E9, TOK_OTHER},   {0x06EA, 0x06ED, TOK_MARK},
	{0x06F0, 0x06F9, TOK_DIGIT},   {0x06FD, 0x06FE, TOK_OTHER},   {0x0E31, 0x0E31, TOK_MARK},
	{0x0E34, 0x0E3A, TOK_MARK},    {0x0E3F, 0x0E3F, TOK_OTHER},   {0x0E47, 0x0E4E, TOK_MARK},
	{0x0E4F, 0x0E4F, TOK_OTHER},   {0x0E50, 0x0E59, TOK_DIGIT},   {0x0E5A, 0x0E5B, TOK_OTHER},
	{0x0EB1, 0x0EB1, TOK_MARK},    {0x0EB4, 0x0EBC, TOK_MARK},    {0x0EC8, 0x0ECE, TOK_MARK},
	{0x0ED0, 0x0ED9, TOK_DIGIT},   {0x0F20, 0x0F33, TOK_DIGIT},   {0x1040, 0x1049, TOK_DIGIT},
	{0x17E0, 0x17E9, TOK_DIGIT},   {0x1810, 0x1819, TOK_DIGIT},   {0x1AB0, 0x1AFF, TOK_MARK},
	{0x1DC0, 0x1DFF, TOK_MARK},    {0x200B, 0x205E, TOK_OTHER},   {0x2060, 0x206F, TOK_OTHER},
	{0x2070, 0x2070, TOK_DIGIT},   {0x2074, 0x2079, TOK_DIGIT},   {0x207A, 0x207E, TOK_OTHER},
	{0x2080, 0x2089, TOK_DIGIT},   {0x208A, 0x208E, TOK_OTHER},   {0x20A0, 0x20C0, TOK_OTHER},
	{0x20D0, 0x20F0, TOK_MARK},    {0x2150, 0x2189, TOK_DIGIT},   {0x218A, 0x218B, TOK_OTHER},
	{0x2190, 0x245F, TOK_OTHER},   {0x2460, 0x249B, TOK_DIGIT},   {0x249C, 0x24E9, TOK_OTHER},
	{0x24EA, 0x24FF, TOK_DIGIT},   {0x2500, 0x2775, TOK_OTHER},   {0x2776, 0x2793, TOK_DIGIT},
	{0x2794, 0x2BFF, TOK_OTHER},   {0x2E00, 0x2E7F, TOK_OTHER},   {0x3001, 0x3004, TOK_OTHER},
	{0x3007, 0x3007, TOK_DIGIT},   {0x3008, 0x3020, TOK_OTHER},   {0x3021, 0x3029, TOK_DIGIT},
	{0x302A, 0x302F, TOK_MARK},    {0x3030, 0x3030, TOK_OTHER},   {0x3036, 0x3037, TOK_OTHER},
	{0x3038, 0x303A, TOK_DIGIT},   {0x303D, 0x303F, TOK_OTHER},   {0x3099, 0x309A, TOK_MARK},
	{0x309B, 0x309C, TOK_OTHER},   {0x30A0, 0x30A0, TOK_OTHER},   {0x30FB, 0x30FB, TOK_OTHER},
	{0x3190, 0x3191, TOK_OTHER},   {0x3192, 0x3195, TOK_DIGIT},   {0x3196, 0x319F, TOK_OTHER},
	{0x3200, 0x321E, TOK_OTHER},   {0x3220, 0x3229, TOK_DIGIT},   {0x322A, 0x3247, TOK_OTHER},
	{0x3248, 0x324F, TOK_DIGIT},   {0x3250, 0x3250, TOK_OTHER},   {0x3251, 0x325F, TOK_DIGIT},
	{0x3260, 0x327F, TOK_OTHER},   {0x3280, 0x3289, TOK_DIGIT},   {0x328A, 0x32B0, TOK_OTHER},
	{0x32B1, 0x32BF, TOK_DIGIT},   {0x32C0, 0x33FF, TOK_OTHER},   {0xFE00, 0xFE0F, TOK_MARK},
	{0xFE10, 0xFE19, TOK_OTHER},   {0xFE20, 0xFE2F, TOK_MARK},    {0xFE30, 0xFE6B, TOK_OTHER},
	{0xFEFF, 0xFEFF, TOK_OTHER},   {0xFF01, 0xFF0F, TOK_OTHER},   {0xFF10, 0xFF19, TOK_DIGIT},
	{0xFF1A, 0xFF20, TOK_OTHER},   {0xFF3B, 0xFF40, TOK_OTHER},   {0xFF5B, 0xFF65, TOK_OTHER},
	{0xFFE0, 0xFFEE, TOK_OTHER},   {0xFFF9, 0xFFFD, TOK_OTHER},   {0x1D7CE, 0x1D7FF, TOK_DIGIT},
	{0x1F000, 0x1F0FF, TOK_OTHER}, {0x1F100, 0x1F10C, TOK_DIGIT}, {0x1F10D, 0x1FBEF, TOK_OTHER},
	{0x1FBF0, 0x1FBF9, TOK_DIGIT}, {0xE0000, 0xE007F, TOK_OTHER}, {0xE0100, 0xE01EF, TOK_MARK},
};

static const size_t tok_range_count = sizeof k_ranges / sizeof k_ranges[0];

typedef struct tok_cp
{
	size_t offset; /* byte offset in the text */
	uint32_t cp;
	enum tok_class cls;
} tok_cp;

/* ---- Bytes and UTF-8 ---- */

/* The length of the UTF-8 character that starts with lead byte c. An invalid lead byte stands for one byte. */
static size_t tok_utf8_len(uint8_t c)
{
	if (c < 0x80)
	{
		return 1;
	}
	if ((c & 0xE0) == 0xC0)
	{
		return 2;
	}
	if ((c & 0xF0) == 0xE0)
	{
		return 3;
	}
	if ((c & 0xF8) == 0xF0)
	{
		return 4;
	}
	return 1;
}

/* Writes codepoint cp (below 0x800) as UTF-8 into w. */
static void tok_utf8_put(uint32_t cp, dd_writer* w)
{
	LLMCPU_CHECK(cp < 0x800);
	if (cp < 0x80)
	{
		dd_write_u8(w, (uint8_t)cp);
		return;
	}
	dd_write_u8(w, (uint8_t)(0xC0 | (cp >> 6)));
	dd_write_u8(w, (uint8_t)(0x80 | (cp & 0x3F)));
}

/* A writer over nothing: it writes no byte, and its wanted counts what the text would take. */
static dd_writer tok_measure(void)
{
	return dd_writer_make(dd_slice_u8_make(NULL, 0));
}

/* True when the three bytes of ▁ (SentencePiece's space, U+2581) start at i. */
static bool tok_has_space_mark(dd_string s, size_t i)
{
	return i + 3 <= s.len && s.p[i] == 0xE2 && s.p[i + 1] == 0x96 && s.p[i + 2] == 0x81;
}

/* Every space of s written as ▁ into w, with a leading ▁ when `prefix`. */
static void tok_mark_spaces(dd_string s, bool prefix, dd_writer* w)
{
	static const uint8_t k_mark[3] = {0xE2, 0x96, 0x81};
	const dd_view_u8 mark = dd_view_u8_make(k_mark, sizeof k_mark);
	if (prefix)
	{
		dd_write_bytes(w, mark);
	}
	for (size_t i = 0; i < s.len; ++i)
	{
		if (s.p[i] == ' ')
		{
			dd_write_bytes(w, mark);
		}
		else
		{
			dd_write_u8(w, s.p[i]);
		}
	}
}

/* s into w, with each ▁ written as a space. */
static void tok_marks_to_spaces(dd_string s, dd_writer* w)
{
	for (size_t i = 0; i < s.len;)
	{
		if (tok_has_space_mark(s, i))
		{
			dd_write_u8(w, ' ');
			i += 3;
		}
		else
		{
			dd_write_u8(w, s.p[i]);
			++i;
		}
	}
}

static void tok_copy(dd_string s, dd_writer* w)
{
	dd_write_bytes(w, dd_view_u8_make(s.p, s.len));
}

/* The codepoint the GPT-2 byte-to-unicode table maps byte b to: bytes that print as themselves keep their value, the
 * others map to 256 and up, in byte order. */
static uint32_t tok_gpt2_cp(uint8_t b)
{
	if ((b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE)
	{
		return b;
	}
	if (b <= 0x20)
	{
		return 256u + b;
	}
	if (b <= 0xA0)
	{
		return 256u + 33u + (b - 0x7Fu);
	}
	return 256u + 67u; /* 0xAD */
}

/* The byte whose GPT-2 codepoint is cp, into *byte; false when cp stands for no byte. */
static bool tok_gpt2_byte(uint32_t cp, uint8_t* byte)
{
	if ((cp >= 0x21 && cp <= 0x7E) || (cp >= 0xA1 && cp <= 0xAC) || (cp >= 0xAE && cp <= 0xFF))
	{
		*byte = (uint8_t)cp;
		return true;
	}
	if (cp >= 256 && cp <= 256 + 67)
	{
		const uint32_t n = cp - 256;
		if (n < 33)
		{
			*byte = (uint8_t)n;
		}
		else if (n < 67)
		{
			*byte = (uint8_t)(0x7F + (n - 33));
		}
		else
		{
			*byte = 0xAD;
		}
		return true;
	}
	return false;
}

/* Inverts the GPT-2 table over a token's text into w: each two-byte character that is a mapped codepoint becomes its
 * byte; any other character passes through. */
static void tok_unicode_to_bytes(dd_string s, dd_writer* w)
{
	for (size_t i = 0; i < s.len;)
	{
		const size_t n = tok_utf8_len(s.p[i]);
		const size_t take = i + n <= s.len ? n : s.len - i;
		uint8_t b = 0;
		bool mapped = false;
		if (take == 2 && (s.p[i] & 0xE0) == 0xC0 && (s.p[i + 1] & 0xC0) == 0x80)
		{
			const uint32_t cp = ((uint32_t)(s.p[i] & 0x1F) << 6) | (uint32_t)(s.p[i + 1] & 0x3F);
			mapped = cp >= 0x80 && tok_gpt2_byte(cp, &b);
		}
		if (mapped)
		{
			dd_write_u8(w, b);
		}
		else
		{
			dd_write_bytes(w, dd_view_u8_make(s.p + i, take));
		}
		i += take;
	}
}

/* The value of the hex digit c, into *value; false when c is not one. */
static bool tok_hex(uint8_t c, uint8_t* value)
{
	if (c >= '0' && c <= '9')
	{
		*value = (uint8_t)(c - '0');
		return true;
	}
	if (c >= 'A' && c <= 'F')
	{
		*value = (uint8_t)(c - 'A' + 10);
		return true;
	}
	if (c >= 'a' && c <= 'f')
	{
		*value = (uint8_t)(c - 'a' + 10);
		return true;
	}
	return false;
}

/* "<0xHH>" -> HH, into *byte; false for any other text. */
static bool tok_parse_byte(dd_string t, uint8_t* byte)
{
	uint8_t hi = 0;
	uint8_t lo = 0;
	if (t.len != 6 || t.p[0] != '<' || t.p[1] != '0' || t.p[2] != 'x' || t.p[5] != '>' || !tok_hex(t.p[3], &hi) ||
	    !tok_hex(t.p[4], &lo))
	{
		return false;
	}
	*byte = (uint8_t)(hi * 16 + lo);
	return true;
}

/* What the reference's render_piece() gives a token: its bytes, into w. A measuring writer and a writing one agree on
 * the length. */
static void tok_render(dd_string text, int32_t type, llmcpu_vocab_kind kind, dd_writer* w)
{
	switch (type)
	{
	case LLMCPU_TOKEN_TYPE_CONTROL:
	case LLMCPU_TOKEN_TYPE_UNUSED:
	case LLMCPU_TOKEN_TYPE_UNKNOWN: return;
	case LLMCPU_TOKEN_TYPE_BYTE:
	{
		uint8_t b = 0;
		if (tok_parse_byte(text, &b))
		{
			dd_write_u8(w, b);
		}
		return;
	}
	case LLMCPU_TOKEN_TYPE_USER_DEFINED:
		if (kind == LLMCPU_VOCAB_GPT2)
		{
			tok_copy(text, w);
		}
		else
		{
			tok_marks_to_spaces(text, w);
		}
		return;
	default:
		if (kind == LLMCPU_VOCAB_GPT2)
		{
			tok_unicode_to_bytes(text, w);
		}
		else
		{
			tok_marks_to_spaces(text, w);
		}
		return;
	}
}

/* The type of token i when the file has no token_type array, as the reference derives it. */
static int32_t tok_derived_type(const llmcpu_tokenizer* t, size_t i, dd_string text)
{
	const int64_t id = (int64_t)i;
	uint8_t byte = 0;
	if (id == t->bos_id || id == t->eos_id || id == t->pad_id || id == t->unk_id)
	{
		return LLMCPU_TOKEN_TYPE_CONTROL;
	}
	if (tok_parse_byte(text, &byte))
	{
		return LLMCPU_TOKEN_TYPE_BYTE;
	}
	return LLMCPU_TOKEN_TYPE_NORMAL;
}

/* ---- Searching text ---- */

static size_t tok_find(dd_string hay, dd_string needle, size_t from)
{
	if (from > hay.len || needle.len > hay.len - from)
	{
		return tok_none;
	}
	for (size_t i = from; i + needle.len <= hay.len; ++i)
	{
		if (needle.len == 0 || memcmp(hay.p + i, needle.p, needle.len) == 0)
		{
			return i;
		}
	}
	return tok_none;
}

static size_t tok_find_char(dd_string hay, uint8_t c, size_t from)
{
	for (size_t i = from; i < hay.len; ++i)
	{
		if (hay.p[i] == c)
		{
			return i;
		}
	}
	return tok_none;
}

static size_t tok_rfind(dd_string hay, dd_string needle)
{
	if (needle.len > hay.len)
	{
		return tok_none;
	}
	for (size_t i = hay.len - needle.len + 1; i-- > 0;)
	{
		if (needle.len == 0 || memcmp(hay.p + i, needle.p, needle.len) == 0)
		{
			return i;
		}
	}
	return tok_none;
}

static bool tok_has(dd_string hay, dd_string needle)
{
	return tok_find(hay, needle, 0) != tok_none;
}

static bool tok_has_any(dd_string s, dd_string chars)
{
	for (size_t i = 0; i < s.len; ++i)
	{
		for (size_t k = 0; k < chars.len; ++k)
		{
			if (s.p[i] == chars.p[k])
			{
				return true;
			}
		}
	}
	return false;
}

/* The first place from `from` where the parts follow each other in hay, or tok_none. */
static size_t tok_find_parts(dd_string hay, size_t from, dd_view_string parts)
{
	size_t total = 0;
	for (size_t k = 0; k < parts.len; ++k)
	{
		total += parts.p[k].len;
	}
	if (from > hay.len || total > hay.len - from)
	{
		return tok_none;
	}
	for (size_t i = from; i + total <= hay.len; ++i)
	{
		size_t at = i;
		bool match = true;
		for (size_t k = 0; k < parts.len && match; ++k)
		{
			match = parts.p[k].len == 0 || memcmp(hay.p + at, parts.p[k].p, parts.p[k].len) == 0;
			at += parts.p[k].len;
		}
		if (match)
		{
			return i;
		}
	}
	return tok_none;
}

/* ---- Chat templates ---- */

/* A Jinja string literal's text, into w: "\n" (two characters in the template) becomes a newline. */
static void tok_unescape(dd_string s, dd_writer* w)
{
	for (size_t i = 0; i < s.len; ++i)
	{
		if (s.p[i] == '\\' && i + 1 < s.len && s.p[i + 1] == 'n')
		{
			dd_write_u8(w, '\n');
			++i;
		}
		else
		{
			dd_write_u8(w, s.p[i]);
		}
	}
}

/* The length of a Jinja string literal's text. */
static size_t tok_unescaped_len(dd_string s)
{
	dd_writer w = tok_measure();
	tok_unescape(s, &w);
	return w.wanted;
}

/* The (code, name) pairs of TranslateGemma's language table, in template order, repeats included: writes them into the
 * slices as far as they hold, and returns how many there are. */
static size_t tok_languages(dd_string tpl, dd_string* codes, dd_string* names, size_t cap)
{
	const size_t at = tok_find(tpl, (dd_string)DD_STR("set languages"), 0);
	const size_t open = at == tok_none ? tok_none : tok_find_char(tpl, '{', at);
	const size_t close = open == tok_none ? tok_none : tok_find_char(tpl, '}', open);
	if (close == tok_none)
	{
		return 0;
	}
	size_t count = 0;
	bool have_key = false;
	dd_string key = dd_string_make(NULL, 0);
	for (size_t i = open + 1; i < close; ++i)
	{
		if (tpl.p[i] != '"')
		{
			continue;
		}
		const size_t end = tok_find_char(tpl, '"', i + 1);
		if (end == tok_none || end > close)
		{
			break;
		}
		const dd_string s = llmcpu_string_sub(tpl, i + 1, end - i - 1);
		if (have_key)
		{
			if (count < cap && codes != NULL)
			{
				codes[count] = key;
				names[count] = s;
			}
			++count;
		}
		else
		{
			key = s;
		}
		have_key = !have_key;
		i = end;
	}
	return count;
}

/* The reasoning instruction a template with a reasoning_effort setting (Qwen3.8) puts at the top of the system turn
 * when thinking is on, for its default effort, as the text is written in the template (still escaped). Empty when
 * none. */
static dd_string tok_chatml_think(dd_string tpl)
{
	const dd_string none = dd_string_make(NULL, 0);
	const dd_string def = (dd_string)DD_STR("reasoning_effort|default('");
	const size_t d = tok_find(tpl, def, 0);
	if (d == tok_none)
	{
		return none;
	}
	const size_t name = d + def.len;
	const size_t name_end = tok_find_char(tpl, '\'', name);
	if (name_end == tok_none)
	{
		return none;
	}
	const dd_string effort = llmcpu_string_sub(tpl, name, name_end - name);
	const dd_string test[3] = {(dd_string)DD_STR("resolved_reasoning_effort == '"), effort, (dd_string)DD_STR("'")};
	const size_t branch = tok_find_parts(tpl, name_end, dd_view_string_make(test, sizeof test / sizeof test[0]));
	if (branch == tok_none)
	{
		return none;
	}
	const dd_string set = (dd_string)DD_STR("set reasoning_instructions = '");
	const size_t at = tok_find(tpl, set, branch);
	/* The literal must belong to this branch, not to a later effort's. */
	const size_t later = tok_find(tpl, (dd_string)DD_STR("resolved_reasoning_effort =="), branch + 1);
	if (at == tok_none || later < at)
	{
		return none;
	}
	const size_t text = at + set.len;
	const size_t end = tok_find_char(tpl, '\'', text);
	if (end == tok_none)
	{
		return none;
	}
	return llmcpu_string_sub(tpl, text, end - text);
}

/* ---- Hash tables ---- */

static uint32_t tok_hash_bytes(uint32_t h, dd_view_u8 bytes)
{
	for (size_t i = 0; i < bytes.len; ++i)
	{
		h ^= bytes.p[i];
		h *= 16777619u;
	}
	return h;
}

/* FNV-1a. A merge key "lhs rhs" hashes as its two parts and the space between them, with no string built. */
static uint32_t tok_hash(dd_string s)
{
	return tok_hash_bytes(2166136261u, dd_view_u8_make(s.p, s.len));
}

/* The slot count for `count` entries: a power of two, at least twice the count. */
static size_t tok_slots_for(size_t count)
{
	size_t cap = 2;
	while (cap < count * 2)
	{
		cap *= 2;
	}
	return cap;
}

/* Adds entry `entry` under `key` unless the table already holds that key (the first entry of a key wins, as emplace
 * does). Returns true when it was added. */
static bool tok_map_insert(dd_string key, int32_t entry, dd_view_string keys, int32_t* slots, size_t cap)
{
	const size_t mask = cap - 1;
	size_t s = tok_hash(key) & mask;
	while (slots[s] >= 0)
	{
		if (dd_string_eq(keys.p[slots[s]], key))
		{
			return false;
		}
		s = (s + 1) & mask;
	}
	slots[s] = entry;
	return true;
}

static void tok_map_init(llmcpu_strmap* m, dd_view_string keys, int32_t* slots, size_t cap)
{
	for (size_t s = 0; s < cap; ++s)
	{
		slots[s] = -1;
	}
	for (size_t i = 0; i < keys.len; ++i)
	{
		tok_map_insert(keys.p[i], (int32_t)i, keys, slots, cap);
	}
	m->keys = keys;
	m->slots.p = slots;
	m->slots.len = cap;
}

/* The entry whose key is `key`, or -1. */
static int32_t tok_map_get(const llmcpu_strmap* m, dd_string key)
{
	LLMCPU_CHECK(m->slots.len != 0);
	const size_t mask = m->slots.len - 1;
	size_t s = tok_hash(key) & mask;
	for (;;)
	{
		const int32_t e = m->slots.p[s];
		if (e < 0)
		{
			return -1;
		}
		if (dd_string_eq(m->keys.p[e], key))
		{
			return e;
		}
		s = (s + 1) & mask;
	}
}

/* The entry whose key is "a b", or -1, without building the key. */
static int32_t tok_pair_get(const llmcpu_strmap* m, dd_string a, dd_string b)
{
	static const uint8_t k_space = ' ';
	LLMCPU_CHECK(m->slots.len != 0);
	const size_t mask = m->slots.len - 1;
	uint32_t h = tok_hash_bytes(2166136261u, dd_view_u8_make(a.p, a.len));
	h = tok_hash_bytes(h, dd_view_u8_make(&k_space, 1));
	h = tok_hash_bytes(h, dd_view_u8_make(b.p, b.len));
	const size_t key_len = a.len + 1 + b.len;
	size_t s = h & mask;
	for (;;)
	{
		const int32_t e = m->slots.p[s];
		if (e < 0)
		{
			return -1;
		}
		const dd_string key = m->keys.p[e];
		if (key.len == key_len && (a.len == 0 || memcmp(key.p, a.p, a.len) == 0) && key.p[a.len] == ' ' &&
		    (b.len == 0 || memcmp(key.p + a.len + 1, b.p, b.len) == 0))
		{
			return e;
		}
		s = (s + 1) & mask;
	}
}

/* ---- Analysis: what the vocabulary and its template say, before any table is allocated ---- */

typedef struct tok_analysis
{
	llmcpu_tokenizer t; /* the plain fields, and views into the file */
	size_t n;           /* tokens */
	size_t n_scores;    /* 0 or n */
	size_t n_types;     /* 0 or n */
	size_t n_merges;
	size_t n_user;                /* user-defined tokens */
	size_t piece_bytes;           /* every piece's bytes, back to back */
	size_t n_pairs;               /* language table entries in the template, repeats included */
	dd_string languages_tpl;      /* the template, when it has a language table */
	dd_string default_system_raw; /* as the template writes it; empty when it has none */
	dd_string think_raw;          /* likewise */
	llmcpu_gguf_array tokens;
	llmcpu_gguf_array scores;
	llmcpu_gguf_array types;
	llmcpu_gguf_array merges;
	int32_t found[TOK_NAME_COUNT]; /* the first token spelled each name, or -1 */
} tok_analysis;

static llmcpu_gguf_cursor tok_cursor(llmcpu_gguf_array arr)
{
	llmcpu_gguf_cursor c;
	c.arr = arr;
	c.index = 0;
	c.pos = 0;
	return c;
}

static llmcpu_gguf_value tok_next(llmcpu_gguf_cursor* c)
{
	llmcpu_gguf_value v;
	const bool ok = llmcpu_gguf_cursor_next(c, &v);
	LLMCPU_CHECK(ok);
	return v;
}

/* A scalar integer metadata value, as the reference reads it: unsigned values by their low 32 bits, signed as they
 * are. */
static bool tok_kv_int(const llmcpu_gguf* g, dd_string key, int32_t* out)
{
	const llmcpu_gguf_value* v = llmcpu_gguf_find_kv(g, key);
	if (v == NULL)
	{
		return false;
	}
	switch (v->type)
	{
	case LLMCPU_GGUF_TYPE_UINT8:
	case LLMCPU_GGUF_TYPE_UINT16:
	case LLMCPU_GGUF_TYPE_UINT32:
	case LLMCPU_GGUF_TYPE_UINT64: *out = (int32_t)(uint32_t)v->u64; return true;
	case LLMCPU_GGUF_TYPE_INT8:
	case LLMCPU_GGUF_TYPE_INT16:
	case LLMCPU_GGUF_TYPE_INT32:
	case LLMCPU_GGUF_TYPE_INT64: *out = (int32_t)v->i64; return true;
	default: return false;
	}
}

static bool tok_is_integer_type(uint32_t type)
{
	switch (type)
	{
	case LLMCPU_GGUF_TYPE_UINT8:
	case LLMCPU_GGUF_TYPE_INT8:
	case LLMCPU_GGUF_TYPE_UINT16:
	case LLMCPU_GGUF_TYPE_INT16:
	case LLMCPU_GGUF_TYPE_UINT32:
	case LLMCPU_GGUF_TYPE_INT32:
	case LLMCPU_GGUF_TYPE_UINT64:
	case LLMCPU_GGUF_TYPE_INT64: return true;
	default: return false;
	}
}

static bool tok_is_float_type(uint32_t type)
{
	return type == LLMCPU_GGUF_TYPE_FLOAT32 || type == LLMCPU_GGUF_TYPE_FLOAT64;
}

/* An integer element read as tok_kv_int reads a scalar: unsigned by its low 32 bits, signed as it is. */
static int32_t tok_element_int(const llmcpu_gguf_value* v)
{
	switch (v->type)
	{
	case LLMCPU_GGUF_TYPE_UINT8:
	case LLMCPU_GGUF_TYPE_UINT16:
	case LLMCPU_GGUF_TYPE_UINT32:
	case LLMCPU_GGUF_TYPE_UINT64: return (int32_t)(uint32_t)v->u64;
	default: return (int32_t)v->i64;
	}
}

static bool tok_kv_bool(const llmcpu_gguf* g, dd_string key, bool* out)
{
	const llmcpu_gguf_value* v = llmcpu_gguf_find_kv(g, key);
	if (v == NULL || v->type != LLMCPU_GGUF_TYPE_BOOL)
	{
		return false;
	}
	*out = v->u64 != 0;
	return true;
}

static bool tok_kv_string(const llmcpu_gguf* g, dd_string key, dd_string* out)
{
	const llmcpu_gguf_value* v = llmcpu_gguf_find_kv(g, key);
	if (v == NULL || v->type != LLMCPU_GGUF_TYPE_STRING)
	{
		return false;
	}
	*out = v->str;
	return true;
}

static llmcpu_token tok_special(const llmcpu_gguf* g, dd_string key, size_t n)
{
	int32_t id = -1;
	if (tok_kv_int(g, key, &id) && id >= 0 && (size_t)id < n)
	{
		return id;
	}
	return -1;
}

/* The first token of the two names that exists, as find({a, b}) gives it; -1 when neither does. */
static int32_t tok_first(const tok_analysis* a, enum tok_name first, enum tok_name second)
{
	return a->found[first] >= 0 ? a->found[first] : a->found[second];
}

static void tok_chatml(dd_string tpl, tok_analysis* a)
{
	llmcpu_tokenizer* t = &a->t;
	const dd_string open = (dd_string)DD_STR("'<|im_start|>system\\n");
	const dd_string close = (dd_string)DD_STR("<|im_end|>\\n'");
	for (size_t at = tok_find(tpl, open, 0); at != tok_none; at = tok_find(tpl, open, at + 1))
	{
		const size_t text = at + open.len;
		const size_t end = tok_find(tpl, close, text);
		if (end == tok_none)
		{
			break;
		}
		const dd_string body = llmcpu_string_sub(tpl, text, end - text);
		if (body.len != 0 && !tok_has_any(body, (dd_string)DD_STR("'\"{}+")))
		{
			a->default_system_raw = body;
			break;
		}
	}
	const size_t gen = tok_rfind(tpl, (dd_string)DD_STR("add_generation_prompt"));
	if (gen == tok_none)
	{
		return;
	}
	const dd_string tail = llmcpu_string_sub(tpl, gen, tpl.len - gen);
	const bool markers = t->tok_thought_open >= 0 && t->tok_thought_close >= 0;
	if (tok_has(tail, (dd_string)DD_STR("<think>\\n\\n</think>\\n\\n")))
	{
		t->reply_open = (dd_string)DD_STR("<think>\n\n</think>\n\n");
		t->can_think = markers;
		if (tok_has(tail, (dd_string)DD_STR("'<think>\\n'")))
		{
			t->reply_open_think = (dd_string)DD_STR("<think>\n");
		}
		a->think_raw = tok_chatml_think(tpl);
	}
	else if (tok_has(tail, (dd_string)DD_STR("<|im_start|>assistant\\n<think>\\n")))
	{
		t->reply_open = (dd_string)DD_STR("<think>\n");
		t->always_thinks = markers;
	}
}

/* Which turn format the control tokens name, and what the template adds. */
static void tok_chat(tok_analysis* a, dd_string tpl, bool have_tpl)
{
	llmcpu_tokenizer* t = &a->t;
	const int32_t* f = a->found;
	const int32_t sot = tok_first(a, TOK_NAME_START_OF_TURN, TOK_NAME_TURN);
	const int32_t eot = tok_first(a, TOK_NAME_END_OF_TURN, TOK_NAME_TURN_END);
	if (sot >= 0 && eot >= 0 && f[TOK_NAME_NEWLINE] >= 0)
	{
		/* Gemma 4 spells Gemma's turn markers "<|turn>" and "<turn|>", and adds a system role and a thought channel. */
		t->chat = f[TOK_NAME_START_OF_TURN] >= 0 ? LLMCPU_CHAT_GEMMA : LLMCPU_CHAT_GEMMA4;
		t->tok_turn_start = sot;
		t->tok_turn_end = eot;
		t->tok_newline = f[TOK_NAME_NEWLINE];
		t->tok_channel_start = f[TOK_NAME_CHANNEL_START];
		t->tok_channel_end = f[TOK_NAME_CHANNEL_END];
		t->developer_turn = t->chat == LLMCPU_CHAT_GEMMA && f[TOK_NAME_START_FUNCTION_DECLARATION] >= 0;
		t->empty_thought = t->tok_channel_start >= 0 && t->tok_channel_end >= 0 && have_tpl &&
		                   tok_has(tpl, (dd_string)DD_STR("<|channel>thought\\n<channel|>"));
		if (t->chat == LLMCPU_CHAT_GEMMA4 && t->tok_channel_start >= 0 && t->tok_channel_end >= 0)
		{
			t->tok_thought_open = t->tok_channel_start;
			t->tok_thought_close = t->tok_channel_end;
			t->thought_label = true;
			t->tok_think = f[TOK_NAME_THINK];
			t->can_think = t->tok_think >= 0 && have_tpl && tok_has(tpl, (dd_string)DD_STR("<|think|>"));
		}
		if (have_tpl && tok_has(tpl, (dd_string)DD_STR("source_lang_code")))
		{
			a->languages_tpl = tpl;
			a->n_pairs = tok_languages(tpl, NULL, NULL, 0);
		}
	}
	else if (f[TOK_NAME_START_HEADER] >= 0 && f[TOK_NAME_END_HEADER] >= 0 && f[TOK_NAME_EOT_ID] >= 0)
	{
		t->chat = LLMCPU_CHAT_LLAMA3;
		t->tok_turn_start = f[TOK_NAME_START_HEADER];
		t->tok_header_end = f[TOK_NAME_END_HEADER];
		t->tok_turn_end = f[TOK_NAME_EOT_ID];
	}
	else if (f[TOK_NAME_IM_START] >= 0 && f[TOK_NAME_IM_END] >= 0)
	{
		t->chat = LLMCPU_CHAT_CHATML;
		t->tok_turn_start = f[TOK_NAME_IM_START];
		t->tok_turn_end = f[TOK_NAME_IM_END];
		if (f[TOK_NAME_THINK_OPEN] >= 0 && f[TOK_NAME_THINK_CLOSE] >= 0)
		{
			t->tok_thought_open = f[TOK_NAME_THINK_OPEN];
			t->tok_thought_close = f[TOK_NAME_THINK_CLOSE];
		}
		if (have_tpl)
		{
			tok_chatml(tpl, a);
		}
	}
}

/* Reads the vocabulary's metadata and its token texts: the sizes of everything, the names' ids and the chat format. */
static dd_status tok_analyze(const llmcpu_gguf* g, tok_analysis* a, dd_error* error)
{
	memset(a, 0, sizeof *a);
	llmcpu_tokenizer* t = &a->t;
	t->kind = LLMCPU_VOCAB_SPM;
	t->pre = LLMCPU_PRE_LLAMA3;
	t->bos_id = -1;
	t->eos_id = -1;
	t->unk_id = -1;
	t->pad_id = -1;
	t->add_bos = true;
	t->tok_turn_start = -1;
	t->tok_turn_end = -1;
	t->tok_header_end = -1;
	t->tok_newline = -1;
	t->tok_channel_start = -1;
	t->tok_channel_end = -1;
	t->tok_think = -1;
	t->tok_thought_open = -1;
	t->tok_thought_close = -1;
	for (size_t j = 0; j < TOK_NAME_COUNT; ++j)
	{
		a->found[j] = -1;
	}

	const llmcpu_gguf_value* tokens = llmcpu_gguf_find_kv(g, (dd_string)DD_STR("tokenizer.ggml.tokens"));
	if (tokens == NULL || tokens->type != LLMCPU_GGUF_TYPE_ARRAY || tokens->arr.type != LLMCPU_GGUF_TYPE_STRING ||
	    tokens->arr.len == 0)
	{
		return dd_fail(error, DD_UNSUPPORTED, (dd_string)DD_STR("the file has no tokenizer vocabulary"));
	}
	const size_t n = tokens->arr.len;
	if (n > (size_t)INT32_MAX)
	{
		return dd_fail(error, DD_MALFORMED, (dd_string)DD_STR("the vocabulary is implausibly large"));
	}
	a->n = n;
	a->tokens = tokens->arr;

	/* A table of the wrong element type is refused rather than read as zeros. */
	const llmcpu_gguf_value* sc = llmcpu_gguf_find_kv(g, (dd_string)DD_STR("tokenizer.ggml.scores"));
	if (sc != NULL && sc->type == LLMCPU_GGUF_TYPE_ARRAY && sc->arr.len == n)
	{
		if (!tok_is_float_type(sc->arr.type))
		{
			return dd_fail(error, DD_MALFORMED, (dd_string)DD_STR("tokenizer.ggml.scores is not an array of floats"));
		}
		/* A NaN score has no order, so merge priorities would compare inconsistently: refuse it. */
		llmcpu_gguf_cursor c = tok_cursor(sc->arr);
		for (size_t i = 0; i < n; ++i)
		{
			if (isnan((float)tok_next(&c).f64))
			{
				return dd_fail(error, DD_MALFORMED, (dd_string)DD_STR("tokenizer.ggml.scores holds a NaN"));
			}
		}
		a->n_scores = n;
		a->scores = sc->arr;
	}
	const llmcpu_gguf_value* tt = llmcpu_gguf_find_kv(g, (dd_string)DD_STR("tokenizer.ggml.token_type"));
	if (tt != NULL && tt->type == LLMCPU_GGUF_TYPE_ARRAY && tt->arr.len == n)
	{
		if (!tok_is_integer_type(tt->arr.type))
		{
			return dd_fail(error, DD_MALFORMED,
			               (dd_string)DD_STR("tokenizer.ggml.token_type is not an array of integers"));
		}
		a->n_types = n;
		a->types = tt->arr;
	}

	t->bos_id = tok_special(g, (dd_string)DD_STR("tokenizer.ggml.bos_token_id"), n);
	t->eos_id = tok_special(g, (dd_string)DD_STR("tokenizer.ggml.eos_token_id"), n);
	t->unk_id = tok_special(g, (dd_string)DD_STR("tokenizer.ggml.unknown_token_id"), n);
	t->pad_id = tok_special(g, (dd_string)DD_STR("tokenizer.ggml.padding_token_id"), n);
	tok_kv_string(g, (dd_string)DD_STR("tokenizer.ggml.model"), &t->model);

	const llmcpu_gguf_value* mg = llmcpu_gguf_find_kv(g, (dd_string)DD_STR("tokenizer.ggml.merges"));
	if (mg != NULL && mg->type == LLMCPU_GGUF_TYPE_ARRAY && mg->arr.type == LLMCPU_GGUF_TYPE_STRING)
	{
		a->n_merges = mg->arr.len;
		a->merges = mg->arr;
	}

	if (dd_string_eq(t->model, (dd_string)DD_STR("gpt2")))
	{
		if (a->n_merges == 0)
		{
			return dd_fail(error, DD_UNSUPPORTED, (dd_string)DD_STR("the byte-level BPE tokenizer has no merges"));
		}
		t->kind = LLMCPU_VOCAB_GPT2;
		dd_string pre = dd_string_make(NULL, 0);
		if (tok_kv_string(g, (dd_string)DD_STR("tokenizer.ggml.pre"), &pre))
		{
			if (dd_string_eq(pre, (dd_string)DD_STR("qwen2")))
			{
				t->pre = LLMCPU_PRE_QWEN2;
			}
			else if (dd_string_eq(pre, (dd_string)DD_STR("qwen35")))
			{
				t->pre = LLMCPU_PRE_QWEN35;
			}
		}
	}
	else
	{
		t->kind = a->n_merges == 0 ? LLMCPU_VOCAB_SPM : LLMCPU_VOCAB_BPE;
	}

	/* SentencePiece Llama models prepend a space unless the file says otherwise; Gemma files always say. */
	dd_string arch = dd_string_make(NULL, 0);
	tok_kv_string(g, (dd_string)DD_STR("general.architecture"), &arch);
	t->add_space_prefix = t->kind == LLMCPU_VOCAB_SPM && dd_string_eq(arch, (dd_string)DD_STR("llama"));
	tok_kv_bool(g, (dd_string)DD_STR("tokenizer.ggml.add_space_prefix"), &t->add_space_prefix);
	tok_kv_bool(g, (dd_string)DD_STR("tokenizer.ggml.add_bos_token"), &t->add_bos);
	tok_kv_bool(g, (dd_string)DD_STR("tokenizer.ggml.add_eos_token"), &t->add_eos);

	/* One pass over the texts: the first token of each name, the size of every piece, and the user-defined tokens. */
	llmcpu_gguf_cursor tc = tok_cursor(a->tokens);
	llmcpu_gguf_cursor yc = tok_cursor(a->types);
	for (size_t i = 0; i < n; ++i)
	{
		const dd_string text = tok_next(&tc).str;
		int32_t type = 0;
		if (a->n_types != 0)
		{
			const llmcpu_gguf_value tv = tok_next(&yc);
			type = tok_element_int(&tv);
		}
		else
		{
			type = tok_derived_type(t, i, text);
		}
		for (size_t j = 0; j < TOK_NAME_COUNT; ++j)
		{
			if (a->found[j] < 0 && dd_string_eq(text, k_tok_names[j]))
			{
				a->found[j] = (int32_t)i;
			}
		}
		dd_writer piece = tok_measure();
		tok_render(text, type, t->kind, &piece);
		a->piece_bytes += piece.wanted;
		if (a->n_types != 0 && type == LLMCPU_TOKEN_TYPE_USER_DEFINED && text.len != 0)
		{
			++a->n_user;
		}
	}

	dd_string tpl = dd_string_make(NULL, 0);
	const bool have_tpl = tok_kv_string(g, (dd_string)DD_STR("tokenizer.chat_template"), &tpl);
	tok_chat(a, tpl, have_tpl);
	return DD_OK;
}

/* ---- Tables: taken from the arena, counted when there is no arena ---- */

typedef struct tok_mem
{
	dd_arena* arena; /* NULL: count the bytes only */
	size_t bytes;    /* counted, alignment slack included */
	bool failed;
} tok_mem;

static void* tok_take(tok_mem* m, size_t count, size_t size, size_t align)
{
	size_t body = 0;
	size_t total = 0;
	if (!dd_mul_size(count, size, &body) || !dd_add_size(body, align - 1, &total) ||
	    !dd_add_size(m->bytes, total, &m->bytes))
	{
		m->failed = true;
		return NULL;
	}
	if (m->arena == NULL)
	{
		return NULL;
	}
	void* p = dd_arena_array(m->arena, count, size, align);
	if (p == NULL)
	{
		m->failed = true;
	}
	return p;
}

/* Whether a goes before b among the user-defined tokens: by first byte, then longest first, then by id. The order is
 * total, so the sort's result does not depend on how it sorts. */
static bool tok_user_before(const llmcpu_user_token* a, const llmcpu_user_token* b)
{
	const uint8_t fa = a->text.p[0];
	const uint8_t fb = b->text.p[0];
	if (fa != fb)
	{
		return fa < fb;
	}
	if (a->text.len != b->text.len)
	{
		return a->text.len > b->text.len;
	}
	return a->id < b->id;
}

typedef struct tok_slice_user
{
	llmcpu_user_token* p;
	size_t len;
} tok_slice_user;

/* Moves the entry at i down the max-heap the entries of u make under tok_user_before. */
static void tok_user_sift(tok_slice_user u, size_t i)
{
	for (;;)
	{
		size_t largest = i;
		const size_t left = 2 * i + 1;
		const size_t right = left + 1;
		if (left < u.len && tok_user_before(&u.p[largest], &u.p[left]))
		{
			largest = left;
		}
		if (right < u.len && tok_user_before(&u.p[largest], &u.p[right]))
		{
			largest = right;
		}
		if (largest == i)
		{
			return;
		}
		{
			const llmcpu_user_token swap = u.p[i];
			u.p[i] = u.p[largest];
			u.p[largest] = swap;
		}
		i = largest;
	}
}

/* Sorts the user-defined tokens in place by tok_user_before: a heap sort, which needs no memory and no recursion. */
static void tok_user_sort(tok_slice_user u)
{
	for (size_t i = u.len / 2; i-- > 0;)
	{
		tok_user_sift(u, i);
	}
	for (size_t end = u.len; end > 1; --end)
	{
		const tok_slice_user heap = {u.p, end - 1};
		const llmcpu_user_token swap = u.p[0];
		u.p[0] = u.p[end - 1];
		u.p[end - 1] = swap;
		tok_user_sift(heap, 0);
	}
}

/* Takes every table of the tokenizer from m and, when m has an arena, fills them from the file. */
static dd_status tok_fill(tok_analysis* a, tok_mem* m, dd_error* error)
{
	llmcpu_tokenizer* t = &a->t;
	const size_t n = a->n;
	dd_string* tokens = tok_take(m, n, sizeof *tokens, _Alignof(dd_string));
	float* scores = tok_take(m, a->n_scores, sizeof *scores, _Alignof(float));
	int32_t* types = tok_take(m, a->n_types, sizeof *types, _Alignof(int32_t));
	dd_string* pieces = tok_take(m, n, sizeof *pieces, _Alignof(dd_string));
	uint8_t* piece_text = tok_take(m, a->piece_bytes, 1, 1);
	int32_t* token_slots = tok_take(m, tok_slots_for(n), sizeof *token_slots, _Alignof(int32_t));
	dd_string* merges = tok_take(m, a->n_merges, sizeof *merges, _Alignof(dd_string));
	int32_t* merge_slots = tok_take(m, tok_slots_for(a->n_merges), sizeof *merge_slots, _Alignof(int32_t));
	llmcpu_user_token* user = tok_take(m, a->n_user, sizeof *user, _Alignof(llmcpu_user_token));
	dd_string* codes = tok_take(m, a->n_pairs, sizeof *codes, _Alignof(dd_string));
	dd_string* names = tok_take(m, a->n_pairs, sizeof *names, _Alignof(dd_string));
	int32_t* language_slots = tok_take(m, tok_slots_for(a->n_pairs), sizeof *language_slots, _Alignof(int32_t));
	const size_t default_len = tok_unescaped_len(a->default_system_raw);
	const size_t think_len = tok_unescaped_len(a->think_raw);
	uint8_t* default_text = tok_take(m, default_len, 1, 1);
	uint8_t* think_text = tok_take(m, think_len, 1, 1);
	if (m->failed)
	{
		return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("the tokenizer's tables do not fit in the arena"));
	}
	if (m->arena == NULL)
	{
		return DD_OK;
	}

	llmcpu_gguf_cursor c = tok_cursor(a->tokens);
	for (size_t i = 0; i < n; ++i)
	{
		tokens[i] = tok_next(&c).str;
	}
	t->tokens.p = tokens;
	t->tokens.len = n;

	if (a->n_scores != 0)
	{
		c = tok_cursor(a->scores);
		for (size_t i = 0; i < n; ++i)
		{
			scores[i] = (float)tok_next(&c).f64;
		}
		t->scores.p = scores;
		t->scores.len = n;
	}
	if (a->n_types != 0)
	{
		c = tok_cursor(a->types);
		for (size_t i = 0; i < n; ++i)
		{
			const llmcpu_gguf_value tv = tok_next(&c);
			types[i] = tok_element_int(&tv);
		}
		t->types.p = types;
		t->types.len = n;
	}

	dd_writer piece_writer = dd_writer_make(dd_slice_u8_make(piece_text, a->piece_bytes));
	for (size_t i = 0; i < n; ++i)
	{
		const int32_t type = a->n_types != 0 ? types[i] : tok_derived_type(t, i, tokens[i]);
		const size_t at = piece_writer.pos;
		tok_render(tokens[i], type, t->kind, &piece_writer);
		const dd_view_u8 piece = llmcpu_view_u8_from(dd_writer_written(&piece_writer), at);
		pieces[i] = dd_string_make(piece.p, piece.len);
	}
	LLMCPU_CHECK(!piece_writer.failed && piece_writer.pos == a->piece_bytes);
	t->pieces.p = pieces;
	t->pieces.len = n;

	tok_map_init(&t->token_map, t->tokens, token_slots, tok_slots_for(n));

	if (a->n_merges != 0)
	{
		c = tok_cursor(a->merges);
		for (size_t i = 0; i < a->n_merges; ++i)
		{
			merges[i] = tok_next(&c).str;
		}
	}
	tok_map_init(&t->merge_map, (dd_view_string){merges, a->n_merges}, merge_slots, tok_slots_for(a->n_merges));

	for (size_t b = 0; b < 256; ++b)
	{
		t->byte_ids[b] = -1;
	}
	for (size_t i = 0; i < n; ++i)
	{
		uint8_t b = 0;
		if (tok_parse_byte(tokens[i], &b) && (a->n_types == 0 || types[i] == LLMCPU_TOKEN_TYPE_BYTE) &&
		    t->byte_ids[b] < 0)
		{
			t->byte_ids[b] = (int32_t)i;
		}
	}

	/* User-defined tokens, sorted by first byte, then longest first, then by id: the order the match depends on. */
	size_t n_user = 0;
	if (a->n_types != 0)
	{
		for (size_t i = 0; i < n; ++i)
		{
			if (types[i] == LLMCPU_TOKEN_TYPE_USER_DEFINED && tokens[i].len != 0)
			{
				user[n_user].text = tokens[i];
				user[n_user].id = (int32_t)i;
				++n_user;
			}
		}
	}
	LLMCPU_CHECK(n_user == a->n_user);
	tok_user_sort((tok_slice_user){user, n_user});
	t->user_defined.p = user;
	t->user_defined.len = n_user;
	size_t j = 0;
	for (uint32_t b = 0; b < 256; ++b)
	{
		t->user_defined_at[b] = (uint32_t)j;
		while (j < n_user && user[j].text.p[0] == b)
		{
			++j;
		}
	}
	t->user_defined_at[256] = (uint32_t)j;

	/* Language table: the first entry of each code is kept, compacted in place, as emplace keeps it. */
	const size_t n_pairs = tok_languages(a->languages_tpl, codes, names, a->n_pairs);
	LLMCPU_CHECK(n_pairs == a->n_pairs);
	const size_t lang_cap = tok_slots_for(n_pairs);
	for (size_t s = 0; s < lang_cap; ++s)
	{
		language_slots[s] = -1;
	}
	size_t n_lang = 0;
	for (size_t k = 0; k < n_pairs; ++k)
	{
		const dd_string code = codes[k];
		const dd_string name = names[k];
		if (tok_map_insert(code, (int32_t)n_lang, (dd_view_string){codes, n_lang}, language_slots, lang_cap))
		{
			codes[n_lang] = code;
			names[n_lang] = name;
			++n_lang;
		}
	}
	t->language_map.keys = (dd_view_string){codes, n_lang};
	t->language_map.slots.p = language_slots;
	t->language_map.slots.len = lang_cap;
	t->language_names = (dd_view_string){names, n_lang};

	if (a->default_system_raw.len != 0)
	{
		dd_writer w = dd_writer_make(dd_slice_u8_make(default_text, default_len));
		tok_unescape(a->default_system_raw, &w);
		LLMCPU_CHECK(!w.failed);
		t->default_system = dd_string_make(default_text, w.pos);
	}
	if (a->think_raw.len != 0)
	{
		dd_writer w = dd_writer_make(dd_slice_u8_make(think_text, think_len));
		tok_unescape(a->think_raw, &w);
		LLMCPU_CHECK(!w.failed);
		t->think_instructions = dd_string_make(think_text, w.pos);
	}

	/* End of generation: EOS, the turn terminator, and the other common end markers that are control tokens. */
	t->n_eog = 0;
	{
		llmcpu_token candidates[LLMCPU_TOKENIZER_MAX_EOG];
		size_t n_cand = 0;
		candidates[n_cand++] = t->eos_id;
		candidates[n_cand++] = t->tok_turn_end;
		static const enum tok_name k_eog_names[] = {
			TOK_NAME_END_OF_TURN, TOK_NAME_TURN_END, TOK_NAME_EOT_ID, TOK_NAME_EOM_ID,  TOK_NAME_END_OF_TEXT,
			TOK_NAME_ENDOFTEXT,   TOK_NAME_IM_END,   TOK_NAME_EOS,    TOK_NAME_SLASH_S,
		};
		for (size_t k = 0; k < sizeof k_eog_names / sizeof k_eog_names[0]; ++k)
		{
			const int32_t id = a->found[k_eog_names[k]];
			if (id < 0)
			{
				continue;
			}
			if (a->n_types == 0 || types[id] == LLMCPU_TOKEN_TYPE_CONTROL)
			{
				candidates[n_cand++] = id;
			}
		}
		/* FunctionGemma ends its turn early after a function call, where the caller supplies the response. */
		if (t->developer_turn)
		{
			candidates[n_cand++] = a->found[TOK_NAME_START_FUNCTION_RESPONSE];
		}
		for (size_t k = 0; k < n_cand; ++k)
		{
			const llmcpu_token id = candidates[k];
			if (id < 0)
			{
				continue;
			}
			bool seen = false;
			for (size_t e = 0; e < t->n_eog; ++e)
			{
				seen = seen || t->eog_ids[e] == id;
			}
			if (seen)
			{
				continue;
			}
			LLMCPU_CHECK(t->n_eog < LLMCPU_TOKENIZER_MAX_EOG);
			t->eog_ids[t->n_eog++] = id;
		}
	}
	return DD_OK;
}

size_t llmcpu_tokenizer_bytes(const llmcpu_gguf* g)
{
	LLMCPU_CHECK(g != NULL);
	tok_analysis a;
	if (tok_analyze(g, &a, NULL) != DD_OK)
	{
		return 0;
	}
	tok_mem m = {NULL, 0, false};
	if (tok_fill(&a, &m, NULL) != DD_OK)
	{
		return 0;
	}
	return m.bytes;
}

dd_status llmcpu_tokenizer_init(dd_arena* arena, const llmcpu_gguf* g, llmcpu_tokenizer* out, dd_error* error)
{
	LLMCPU_CHECK(arena != NULL && g != NULL && out != NULL);
	tok_analysis a;
	const dd_status analyzed = tok_analyze(g, &a, error);
	if (analyzed != DD_OK)
	{
		return analyzed;
	}
	const dd_arena_mark mark = dd_arena_save(arena);
	tok_mem m = {arena, 0, false};
	const dd_status filled = tok_fill(&a, &m, error);
	if (filled != DD_OK)
	{
		dd_arena_restore(arena, mark);
		return filled;
	}
	*out = a.t;
	return DD_OK;
}

/* ---- The pre-tokenizer ---- */

/* The class of a codepoint past the ASCII range's first rules; the ranges, and the Indic layout of Devanagari to
 * Malayalam, which shares one 128-codepoint pattern. */
static enum tok_class tok_classify(uint32_t cp)
{
	if (cp == '\n' || cp == '\r')
	{
		return TOK_NEWLINE;
	}
	if (cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f' || cp == 0x85 || cp == 0xA0 ||
	    (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000)
	{
		return TOK_SPACE;
	}
	if (cp < 0x80)
	{
		if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z'))
		{
			return TOK_LETTER;
		}
		if (cp >= '0' && cp <= '9')
		{
			return TOK_DIGIT;
		}
		return TOK_OTHER;
	}
	if (cp >= 0x0900 && cp < 0x0D80)
	{
		const uint32_t off = cp & 0x7F;
		if (off >= 0x66 && off <= 0x6F)
		{
			return TOK_DIGIT;
		}
		if (off <= 0x03 || (off >= 0x3A && off <= 0x3C) || (off >= 0x3E && off <= 0x4F) ||
		    (off >= 0x51 && off <= 0x57) || off == 0x62 || off == 0x63)
		{
			return TOK_MARK;
		}
		return (cp == 0x0964 || cp == 0x0965 || cp == 0x0970) ? TOK_OTHER : TOK_LETTER;
	}
	/* The last range that starts at or below cp, if it reaches cp. */
	size_t lo = 0;
	size_t hi = tok_range_count;
	while (lo < hi)
	{
		const size_t mid = lo + (hi - lo) / 2;
		if (k_ranges[mid].lo <= cp)
		{
			lo = mid + 1;
		}
		else
		{
			hi = mid;
		}
	}
	if (lo != 0 && cp <= k_ranges[lo - 1].hi)
	{
		return k_ranges[lo - 1].cls;
	}
	return TOK_LETTER;
}

/* The codepoints of text, with their classes, in scratch memory. Marks count as letters or as punctuation. */
static bool tok_decode(dd_string text, bool marks_are_letters, dd_arena* s, tok_cp** out, size_t* count)
{
	tok_cp* cps = dd_arena_array(s, text.len, sizeof *cps, _Alignof(tok_cp));
	if (cps == NULL)
	{
		return false;
	}
	size_t n = 0;
	for (size_t i = 0; i < text.len;)
	{
		const uint8_t c0 = text.p[i];
		size_t w = tok_utf8_len(c0);
		if (i + w > text.len)
		{
			w = 1;
		}
		uint32_t cp = c0;
		if (w == 2)
		{
			cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(text.p[i + 1] & 0x3Fu);
		}
		else if (w == 3)
		{
			cp = ((uint32_t)(c0 & 0x0Fu) << 12) | ((uint32_t)(text.p[i + 1] & 0x3Fu) << 6) |
			     (uint32_t)(text.p[i + 2] & 0x3Fu);
		}
		else if (w == 4)
		{
			cp = ((uint32_t)(c0 & 0x07u) << 18) | ((uint32_t)(text.p[i + 1] & 0x3Fu) << 12) |
			     ((uint32_t)(text.p[i + 2] & 0x3Fu) << 6) | (uint32_t)(text.p[i + 3] & 0x3Fu);
		}
		enum tok_class cls = (w == 1 && c0 >= 0x80) ? TOK_OTHER : tok_classify(cp);
		if (cls == TOK_MARK)
		{
			cls = marks_are_letters ? TOK_LETTER : TOK_OTHER;
		}
		cps[n].offset = i;
		cps[n].cp = cp;
		cps[n].cls = cls;
		++n;
		i += w;
	}
	*out = cps;
	*count = n;
	return true;
}

typedef struct tok_pre
{
	dd_string text;
	const tok_cp* cps;
	size_t n;    /* codepoints */
	size_t next; /* the codepoint the next chunk starts at */
	size_t max_digits;
} tok_pre;

static enum tok_class tok_cls(const tok_pre* p, size_t k)
{
	return p->cps[k].cls;
}

static bool tok_is_ws(const tok_pre* p, size_t k)
{
	return tok_cls(p, k) == TOK_SPACE || tok_cls(p, k) == TOK_NEWLINE;
}

static uint32_t tok_lower(const tok_pre* p, size_t k)
{
	const uint32_t c = p->cps[k].cp;
	return (c >= 'A' && c <= 'Z') ? c + 32 : c;
}

/* Where the chunk that starts at codepoint i ends: the llama-bpe split, its alternatives tried in order at each
 * position (contractions, letters, digits, punctuation, then whitespace). */
static size_t tok_chunk_end(const tok_pre* p, size_t i)
{
	const size_t n = p->n;
	if (p->cps[i].cp == '\'' && i + 1 < n)
	{
		const uint32_t c1 = tok_lower(p, i + 1);
		const uint32_t c2 = i + 2 < n ? tok_lower(p, i + 2) : 0;
		if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l'))
		{
			return i + 3;
		}
		if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd')
		{
			return i + 2;
		}
	}
	{
		size_t j = i;
		if (tok_cls(p, j) != TOK_LETTER && tok_cls(p, j) != TOK_DIGIT && tok_cls(p, j) != TOK_NEWLINE && j + 1 < n &&
		    tok_cls(p, j + 1) == TOK_LETTER)
		{
			++j;
		}
		if (tok_cls(p, j) == TOK_LETTER)
		{
			size_t k = j;
			while (k < n && tok_cls(p, k) == TOK_LETTER)
			{
				++k;
			}
			return k;
		}
	}
	if (tok_cls(p, i) == TOK_DIGIT)
	{
		size_t k = i;
		while (k < n && k - i < p->max_digits && tok_cls(p, k) == TOK_DIGIT)
		{
			++k;
		}
		return k;
	}
	{
		size_t j = i;
		if (p->cps[j].cp == ' ' && j + 1 < n && tok_cls(p, j + 1) == TOK_OTHER)
		{
			++j;
		}
		if (tok_cls(p, j) == TOK_OTHER)
		{
			size_t k = j;
			while (k < n && tok_cls(p, k) == TOK_OTHER)
			{
				++k;
			}
			while (k < n && tok_cls(p, k) == TOK_NEWLINE)
			{
				++k;
			}
			return k;
		}
	}
	size_t k = i;
	size_t last_nl = n;
	while (k < n && tok_is_ws(p, k))
	{
		if (tok_cls(p, k) == TOK_NEWLINE)
		{
			last_nl = k;
		}
		++k;
	}
	if (last_nl < n)
	{
		return last_nl + 1; /* \s*[\r\n]+ */
	}
	if (k > i && k < n && k - i >= 2)
	{
		return k - 1; /* \s+(?!\S): leave one space for the word */
	}
	if (k > i)
	{
		return k; /* \s+ */
	}
	return i + 1;
}

/* The next chunk, as byte offsets into the text. False once the text is used up. */
static bool tok_pre_next(tok_pre* p, size_t* begin, size_t* end)
{
	if (p->next >= p->n)
	{
		return false;
	}
	const size_t stop = tok_chunk_end(p, p->next);
	*begin = p->cps[p->next].offset;
	*end = stop < p->n ? p->cps[stop].offset : p->text.len;
	p->next = stop;
	return true;
}

static size_t tok_max_digits(llmcpu_vocab_pre pre)
{
	return pre == LLMCPU_PRE_LLAMA3 ? 3 : 1;
}

/* ---- Merging symbols ---- */

/* A symbol is a range of the fragment's marked or mapped bytes. A merge joins a symbol with the one after it, whose
 * range starts where its own ends, so the joined symbol is one range too. */
typedef struct tok_span
{
	size_t off;
	size_t len;
} tok_span;

/* A queued merge: the pair starting at `left`, valid while the symbols still have the revisions it was queued with. */
typedef struct tok_cand
{
	double pri;
	size_t left;
	size_t rev_left;
	size_t rev_right;
} tok_cand;

/* The priority of joining symbols a and b, if the vocabulary joins them at all. */
static bool tok_priority(const llmcpu_tokenizer* t, const uint8_t* buf, tok_span a, tok_span b, double* p)
{
	if (t->kind == LLMCPU_VOCAB_SPM)
	{
		/* SentencePiece: the joined text must be a token; its score ranks it. */
		const int32_t id = tok_map_get(&t->token_map, dd_string_make(buf + a.off, a.len + b.len));
		if (id < 0)
		{
			return false;
		}
		*p = t->scores.len != 0 ? (double)t->scores.p[(size_t)id] : 0.0;
		return true;
	}
	const int32_t rank = tok_pair_get(&t->merge_map, dd_string_make(buf + a.off, a.len),
	                                  dd_string_make(buf + b.off, b.len));
	if (rank < 0)
	{
		return false;
	}
	*p = -(double)rank;
	return true;
}

/* Candidates order: the greatest is the one with the highest priority, and of equal priorities the leftmost. */
static bool tok_cand_lower(const tok_cand* a, const tok_cand* b)
{
	if (a->pri != b->pri)
	{
		return a->pri < b->pri;
	}
	return a->left > b->left;
}

typedef struct tok_merger
{
	const llmcpu_tokenizer* t;
	const uint8_t* buf;
	tok_span* sym;
	size_t* prev;
	size_t* next;
	size_t* rev;
	tok_cand* heap;
	size_t size;
} tok_merger;

static void tok_heap_push(tok_merger* m, tok_cand c)
{
	size_t i = m->size++;
	m->heap[i] = c;
	while (i > 0)
	{
		const size_t parent = (i - 1) / 2;
		if (!tok_cand_lower(&m->heap[parent], &m->heap[i]))
		{
			break;
		}
		const tok_cand tmp = m->heap[parent];
		m->heap[parent] = m->heap[i];
		m->heap[i] = tmp;
		i = parent;
	}
}

static tok_cand tok_heap_pop(tok_merger* m)
{
	const tok_cand top = m->heap[0];
	m->heap[0] = m->heap[--m->size];
	size_t i = 0;
	for (;;)
	{
		size_t big = i;
		const size_t l = 2 * i + 1;
		const size_t r = l + 1;
		if (l < m->size && tok_cand_lower(&m->heap[big], &m->heap[l]))
		{
			big = l;
		}
		if (r < m->size && tok_cand_lower(&m->heap[big], &m->heap[r]))
		{
			big = r;
		}
		if (big == i)
		{
			break;
		}
		const tok_cand tmp = m->heap[i];
		m->heap[i] = m->heap[big];
		m->heap[big] = tmp;
		i = big;
	}
	return top;
}

/* Queues the pair that starts at `left`, if the vocabulary can join it. */
static void tok_push(tok_merger* m, size_t left)
{
	if (left == tok_none)
	{
		return;
	}
	const size_t right = m->next[left];
	if (right == tok_none)
	{
		return;
	}
	double p = 0;
	if (!tok_priority(m->t, m->buf, m->sym[left], m->sym[right], &p))
	{
		return;
	}
	tok_cand c;
	c.pri = p;
	c.left = left;
	c.rev_left = m->rev[left];
	c.rev_right = m->rev[right];
	tok_heap_push(m, c);
}

/* The reference's merge_symbols: joins, again and again, the adjacent pair of highest priority (ties to the leftmost),
 * skipping a queued pair whose symbols changed after it was queued. The survivors are moved to the front of sym, in
 * order, and *count is their number. */
static bool tok_merge(const llmcpu_tokenizer* t, const uint8_t* buf, tok_span* sym, size_t* count, dd_arena* s)
{
	const size_t n = *count;
	if (n < 2)
	{
		return true;
	}
	size_t* prev = dd_arena_array(s, n, sizeof *prev, _Alignof(size_t));
	size_t* next = dd_arena_array(s, n, sizeof *next, _Alignof(size_t));
	size_t* rev = dd_arena_array(s, n, sizeof *rev, _Alignof(size_t));
	tok_cand* heap = dd_arena_array(s, 3 * n, sizeof *heap, _Alignof(tok_cand));
	if (prev == NULL || next == NULL || rev == NULL || heap == NULL)
	{
		return false;
	}
	for (size_t i = 0; i < n; ++i)
	{
		prev[i] = i == 0 ? tok_none : i - 1;
		next[i] = i + 1 < n ? i + 1 : tok_none;
		rev[i] = 0;
	}
	tok_merger m;
	m.t = t;
	m.buf = buf;
	m.sym = sym;
	m.prev = prev;
	m.next = next;
	m.rev = rev;
	m.heap = heap;
	m.size = 0;
	for (size_t i = 0; i + 1 < n; ++i)
	{
		tok_push(&m, i);
	}
	while (m.size != 0)
	{
		const tok_cand c = tok_heap_pop(&m);
		const size_t right = next[c.left];
		if (rev[c.left] != c.rev_left || right == tok_none || rev[right] != c.rev_right)
		{
			continue;
		}
		sym[c.left].len += sym[right].len;
		sym[right].len = 0;
		rev[c.left]++;
		rev[right] = tok_none;
		const size_t after = next[right];
		next[c.left] = after;
		if (after != tok_none)
		{
			prev[after] = c.left;
		}
		tok_push(&m, prev[c.left]);
		tok_push(&m, c.left);
	}
	/* The symbol at 0 is never joined away, and each survivor lies after the one before it, so the list compacts in
	 * place. */
	size_t k = 0;
	for (size_t i = 0; i != tok_none; i = next[i])
	{
		sym[k++] = sym[i];
	}
	*count = k;
	return true;
}

/* ---- Encoding ---- */

typedef struct tok_out
{
	llmcpu_slice_token out;
	size_t count; /* ids produced, whether or not they fit */
} tok_out;

static void tok_emit(tok_out* o, llmcpu_token id)
{
	if (o->count < o->out.len)
	{
		o->out.p[o->count] = id;
	}
	++o->count;
}

/* Maps each final symbol to its token, or to its bytes' tokens: <0xHH> per byte, or <unk>. */
static void tok_emit_symbols(const llmcpu_tokenizer* t, const uint8_t* buf, const tok_span* sym, size_t count,
                             tok_out* o)
{
	for (size_t i = 0; i < count; ++i)
	{
		const dd_string s = dd_string_make(buf + sym[i].off, sym[i].len);
		const int32_t id = tok_map_get(&t->token_map, s);
		if (id >= 0)
		{
			tok_emit(o, id);
			continue;
		}
		for (size_t k = 0; k < s.len; ++k)
		{
			const uint8_t c = s.p[k];
			if (t->byte_ids[c] >= 0)
			{
				tok_emit(o, t->byte_ids[c]);
			}
			else if (t->unk_id >= 0)
			{
				tok_emit(o, t->unk_id);
			}
		}
	}
}

/* A byte-level fragment: each chunk of the pre-tokenizer, its bytes mapped to GPT-2's characters, merged by rank. */
static bool tok_encode_gpt2(const llmcpu_tokenizer* t, dd_string text, tok_out* o, dd_arena* s)
{
	tok_cp* cps = NULL;
	size_t n_cps = 0;
	if (!tok_decode(text, t->pre == LLMCPU_PRE_QWEN35, s, &cps, &n_cps))
	{
		return false;
	}
	tok_pre p;
	p.text = text;
	p.cps = cps;
	p.n = n_cps;
	p.next = 0;
	p.max_digits = tok_max_digits(t->pre);
	size_t begin = 0;
	size_t end = 0;
	while (tok_pre_next(&p, &begin, &end))
	{
		const dd_arena_mark mark = dd_arena_save(s);
		const size_t len = end - begin;
		uint8_t* buf = dd_arena_array(s, len, 2, 1);
		tok_span* sym = dd_arena_array(s, len, sizeof *sym, _Alignof(tok_span));
		if (buf == NULL || sym == NULL)
		{
			dd_arena_restore(s, mark);
			return false;
		}
		dd_writer w = dd_writer_make(dd_slice_u8_make(buf, 2 * len));
		for (size_t k = 0; k < len; ++k)
		{
			const size_t at = w.pos;
			tok_utf8_put(tok_gpt2_cp(text.p[begin + k]), &w);
			sym[k].off = at;
			sym[k].len = w.pos - at;
		}
		LLMCPU_CHECK(!w.failed);
		size_t count = len;
		const bool merged = tok_merge(t, buf, sym, &count, s);
		if (merged)
		{
			tok_emit_symbols(t, buf, sym, count, o);
		}
		dd_arena_restore(s, mark);
		if (!merged)
		{
			return false;
		}
	}
	return true;
}

/* A SentencePiece or ▁-for-space fragment: its spaces marked, split into UTF-8 characters, merged by score or by
 * rank. */
static bool tok_encode_marked(const llmcpu_tokenizer* t, dd_string text, tok_out* o, dd_arena* s)
{
	dd_writer measure = tok_measure();
	tok_mark_spaces(text, t->add_space_prefix, &measure);
	const size_t len = measure.wanted;
	uint8_t* buf = dd_arena_array(s, len, 1, 1);
	tok_span* sym = dd_arena_array(s, len, sizeof *sym, _Alignof(tok_span));
	if (buf == NULL || sym == NULL)
	{
		return false;
	}
	dd_writer marked = dd_writer_make(dd_slice_u8_make(buf, len));
	tok_mark_spaces(text, t->add_space_prefix, &marked);
	LLMCPU_CHECK(!marked.failed && marked.pos == len);
	size_t count = 0;
	for (size_t i = 0; i < len;)
	{
		size_t take = tok_utf8_len(buf[i]);
		if (i + take > len)
		{
			take = len - i;
		}
		sym[count].off = i;
		sym[count].len = take;
		++count;
		i += take;
	}
	if (!tok_merge(t, buf, sym, &count, s))
	{
		return false;
	}
	tok_emit_symbols(t, buf, sym, count, o);
	return true;
}

/* A fragment that holds no user-defined token. */
static bool tok_encode_fragment(const llmcpu_tokenizer* t, dd_string text, tok_out* o, dd_arena* s)
{
	const dd_arena_mark mark = dd_arena_save(s);
	const bool ok = t->kind == LLMCPU_VOCAB_GPT2 ? tok_encode_gpt2(t, text, o, s) : tok_encode_marked(t, text, o, s);
	dd_arena_restore(s, mark);
	return ok;
}

/* Splits the text at user-defined tokens, leftmost and then longest first, and encodes the pieces between them. */
static bool tok_encode_all(const llmcpu_tokenizer* t, dd_string text, bool add_bos, tok_out* o, dd_arena* s)
{
	if (add_bos && t->bos_id >= 0)
	{
		tok_emit(o, t->bos_id);
	}
	size_t start = 0;
	for (size_t i = 0; i < text.len;)
	{
		const uint8_t b = text.p[i];
		llmcpu_token id = -1;
		size_t len = 0;
		for (uint32_t c = t->user_defined_at[b]; c < t->user_defined_at[b + 1]; ++c)
		{
			const llmcpu_user_token* u = &t->user_defined.p[c];
			if (text.len - i >= u->text.len && memcmp(text.p + i, u->text.p, u->text.len) == 0)
			{
				id = u->id;
				len = u->text.len;
				break;
			}
		}
		if (id < 0)
		{
			++i;
			continue;
		}
		if (i > start && !tok_encode_fragment(t, llmcpu_string_sub(text, start, i - start), o, s))
		{
			return false;
		}
		tok_emit(o, id);
		i += len;
		start = i;
	}
	if (start < text.len)
	{
		return tok_encode_fragment(t, llmcpu_string_sub(text, start, text.len - start), o, s);
	}
	return true;
}

dd_status llmcpu_tokenizer_encode(const llmcpu_tokenizer* tok, dd_string text, bool add_bos, llmcpu_slice_token out,
                                  size_t* count, dd_arena* scratch, dd_error* error)
{
	LLMCPU_CHECK(tok != NULL && count != NULL && scratch != NULL);
	const dd_arena_mark mark = dd_arena_save(scratch);
	tok_out o;
	o.out = out;
	o.count = 0;
	const bool ok = tok_encode_all(tok, text, add_bos, &o, scratch);
	dd_arena_restore(scratch, mark);
	if (!ok)
	{
		return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("the scratch arena is too small for the text"));
	}
	*count = o.count;
	return DD_OK;
}

dd_status llmcpu_tokenizer_pretokenize(const llmcpu_tokenizer* tok, dd_string text, dd_slice_string chunks,
                                       size_t* count, dd_arena* scratch, dd_error* error)
{
	LLMCPU_CHECK(tok != NULL && count != NULL && scratch != NULL);
	const dd_arena_mark mark = dd_arena_save(scratch);
	size_t n = 0;
	tok_cp* cps = NULL;
	size_t n_cps = 0;
	const bool ok = tok_decode(text, tok->pre == LLMCPU_PRE_QWEN35, scratch, &cps, &n_cps);
	if (ok)
	{
		tok_pre p;
		p.text = text;
		p.cps = cps;
		p.n = n_cps;
		p.next = 0;
		p.max_digits = tok_max_digits(tok->pre);
		size_t begin = 0;
		size_t end = 0;
		while (tok_pre_next(&p, &begin, &end))
		{
			if (n < chunks.len)
			{
				chunks.p[n] = llmcpu_string_sub(text, begin, end - begin);
			}
			++n;
		}
	}
	dd_arena_restore(scratch, mark);
	if (!ok)
	{
		return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("the scratch arena is too small for the text"));
	}
	*count = n;
	return DD_OK;
}

dd_string llmcpu_tokenizer_piece(const llmcpu_tokenizer* tok, llmcpu_token token)
{
	if (!llmcpu_tokenizer_valid(tok, token))
	{
		return dd_string_make(NULL, 0);
	}
	return tok->pieces.p[(size_t)token];
}

dd_string llmcpu_tokenizer_token(const llmcpu_tokenizer* tok, llmcpu_token token)
{
	if (!llmcpu_tokenizer_valid(tok, token))
	{
		return dd_string_make(NULL, 0);
	}
	return tok->tokens.p[(size_t)token];
}

llmcpu_token llmcpu_tokenizer_find(const llmcpu_tokenizer* tok, dd_string text)
{
	LLMCPU_CHECK(tok != NULL);
	return tok_map_get(&tok->token_map, text);
}

bool llmcpu_tokenizer_is_eog(const llmcpu_tokenizer* tok, llmcpu_token token)
{
	LLMCPU_CHECK(tok != NULL);
	if (token < 0)
	{
		return false;
	}
	for (size_t i = 0; i < tok->n_eog; ++i)
	{
		if (tok->eog_ids[i] == token)
		{
			return true;
		}
	}
	return false;
}

llmcpu_chat_format llmcpu_tokenizer_chat_format(const llmcpu_tokenizer* tok)
{
	LLMCPU_CHECK(tok != NULL);
	return tok->chat;
}

size_t llmcpu_tokenizer_n_languages(const llmcpu_tokenizer* tok)
{
	LLMCPU_CHECK(tok != NULL);
	return tok->language_names.len;
}

dd_string llmcpu_tokenizer_language_code(const llmcpu_tokenizer* tok, size_t index)
{
	LLMCPU_CHECK(index < tok->language_names.len);
	return tok->language_map.keys.p[index];
}

dd_string llmcpu_tokenizer_language_name(const llmcpu_tokenizer* tok, size_t index)
{
	LLMCPU_CHECK(index < tok->language_names.len);
	return tok->language_names.p[index];
}

size_t llmcpu_tokenizer_find_language(const llmcpu_tokenizer* tok, dd_string code)
{
	LLMCPU_CHECK(tok != NULL);
	const int32_t entry = tok->language_names.len == 0 ? -1 : tok_map_get(&tok->language_map, code);
	return entry < 0 ? tok_none : (size_t)entry;
}
