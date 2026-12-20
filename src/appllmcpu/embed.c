/* embed.c - text-embedding models: JSON vectors for scripts, similarities for a person typing; see embed.h. */

#include "embed.h"

#include "app.h"

#include "libdesktop/base.h"
#include "libdesktop/sys/time.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

typedef struct app_task
{
	dd_string name;
	dd_string prefix;
} app_task;

/* EmbeddingGemma's prompts, from its model card. */
static const app_task app_tasks[] = {
	{DD_STR("none"), DD_STR("")},
	{DD_STR("query"), DD_STR("task: search result | query: ")},
	{DD_STR("document"), DD_STR("title: none | text: ")},
	{DD_STR("similarity"), DD_STR("task: sentence similarity | query: ")},
	{DD_STR("classification"), DD_STR("task: classification | query: ")},
	{DD_STR("clustering"), DD_STR("task: clustering | query: ")},
	{DD_STR("qa"), DD_STR("task: question answering | query: ")},
	{DD_STR("fact"), DD_STR("task: fact checking | query: ")},
	{DD_STR("code"), DD_STR("task: code retrieval | query: ")},
};

bool app_embed_task_prefix(dd_string name, dd_string* prefix)
{
	for (size_t i = 0; i < sizeof app_tasks / sizeof app_tasks[0]; ++i)
	{
		if (dd_string_eq(name, app_tasks[i].name))
		{
			*prefix = app_tasks[i].prefix;
			return true;
		}
	}
	return false;
}

dd_string app_embed_task_names(void)
{
	/* The names of app_tasks, in its order. */
	return (dd_string)DD_STR("none, query, document, similarity, classification, clustering, qa, fact, code");
}

dd_string app_clip(dd_string s, size_t max_bytes, dd_slice_u8 out)
{
	if (s.len <= max_bytes)
	{
		return s;
	}
	size_t n = max_bytes;
	while (n > 0 && (s.p[n] & 0xC0) == 0x80)
	{
		--n;
	}
	LD_CHECK(out.len >= n + 3);
	if (n != 0)
	{
		memcpy(out.p, s.p, n);
	}
	memcpy(out.p + n, "...", 3);
	return dd_string_make(out.p, n + 3);
}

dd_string app_similarity_bar(float similarity, dd_slice_u8 out)
{
	enum
	{
		APP_BAR_CELLS = 20
	};
	/* Not above 0 - a NaN included - is an empty bar. */
	const float clamped = !(similarity > 0.0f) ? 0.0f : (similarity > 1.0f ? 1.0f : similarity);
	const int32_t filled = (int32_t)(clamped * 20.0f + 0.5f);
	size_t at = 0;
	LD_CHECK(out.len >= 3 * APP_BAR_CELLS);
	for (int32_t cell = 0; cell < APP_BAR_CELLS; ++cell)
	{
		if (cell < filled)
		{
			out.p[at++] = 0xE2; /* U+2588, a full block */
			out.p[at++] = 0x96;
			out.p[at++] = 0x88;
		}
		else
		{
			out.p[at++] = ' ';
		}
	}
	return dd_string_make(out.p, at);
}

/* ---- Embedding a text ------------------------------------------------------------------------------------------- */

/* The embedding of prefix and text, into vec: false after reporting why. */
static bool app_embed_text(app_state* a, dd_string prefix, dd_string text, dd_slice_f32 vec)
{
	dd_error error;
	size_t len = 0;
	memset(&error, 0, sizeof error);
	if (!dd_add_size(prefix.len, text.len, &len))
	{
		app_error(&a->ui, "the text is too long to embed");
		return false;
	}
	const dd_arena_mark mark = dd_arena_save(&a->scratch);
	uint8_t* full = (uint8_t*)dd_arena_alloc_uninit(&a->scratch, len + 1, 1);
	dd_status status = DD_NO_MEMORY;
	if (full != NULL)
	{
		if (prefix.len != 0)
		{
			memcpy(full, prefix.p, prefix.len);
		}
		if (text.len != 0)
		{
			memcpy(full + prefix.len, text.p, text.len);
		}
		status = llmcpu_embed(a->model.model, dd_string_make(full, len), &a->scratch, vec, &error);
	}
	dd_arena_restore(&a->scratch, mark);
	if (status != DD_OK)
	{
		app_error_status(&a->ui, status, &error);
		return false;
	}
	return true;
}

static void app_print_json(app_ui* ui, dd_view_f32 v)
{
	char number[32];
	app_out_cstr(ui, "[");
	for (size_t i = 0; i < v.len; ++i)
	{
		if (i != 0)
		{
			app_out_cstr(ui, ",");
		}
		(void)snprintf(number, sizeof number, "%.7g", (double)v.p[i]);
		app_out_cstr(ui, number);
	}
	app_out_cstr(ui, "]\n");
}

/* The vectors have unit length, so this is their cosine similarity. */
static float app_dot(dd_view_f32 a, dd_view_f32 b)
{
	double s = 0.0;
	for (size_t i = 0; i < a.len && i < b.len; ++i)
	{
		s += (double)a.p[i] * (double)b.p[i];
	}
	return (float)s;
}

/* -p TEXT, or each line of input, as one JSON array a line. */
static int app_embed_lines(app_state* a, dd_string prefix, dd_slice_f32 vec)
{
	app_ui* ui = &a->ui;
	const dd_view_f32 values = {vec.p, vec.len};
	int rc = 0;
	if (a->options.prompt.len != 0)
	{
		rc = app_embed_text(a, prefix, a->options.prompt, vec) ? 0 : 1;
		if (rc == 0)
		{
			app_print_json(ui, values);
		}
	}
	else
	{
		dd_string line = dd_string_make(NULL, 0);
		while (rc == 0 && app_read_line(ui, &line))
		{
			if (!app_embed_text(a, prefix, line, vec))
			{
				rc = 1;
			}
			else
			{
				app_print_json(ui, values);
			}
		}
	}
	app_out_flush(ui);
	return rc;
}

/* ---- Comparing typed lines -------------------------------------------------------------------------------------- */

/* A line typed before, and its vector, in the arena of lines seen. */
typedef struct app_seen
{
	struct app_seen* next;
	dd_string text;
	dd_view_f32 vec;
} app_seen;

/* The lines seen so far, oldest first. */
typedef struct app_seen_list
{
	dd_arena* arena;
	app_seen* first;
	app_seen* last;
	size_t count;
} app_seen_list;

static void app_embed_help(app_ui* ui)
{
	app_info(ui, "Type a line to see how close in meaning it is to each line before it\n"
	             "(1 = the same meaning, around 0 = unrelated).\n"
	             "Commands:\n"
	             "  /list     the lines so far\n"
	             "  /reset    forget them\n"
	             "  /exit     quit (so do Ctrl-D, or Ctrl-Z then Enter on Windows)\n"
	             "  /help     this list");
}

static bool app_is_word(dd_string s, const char* word)
{
	return dd_string_eq(s, dd_string_cstr(word));
}

/* Keeps text and vec, copied into the list's arena. False when the arena refuses. */
static bool app_seen_add(app_seen_list* list, dd_string text, dd_view_f32 vec)
{
	app_seen* s = (app_seen*)dd_arena_alloc(list->arena, sizeof(app_seen), _Alignof(app_seen));
	const dd_string copy = dd_arena_string(list->arena, text);
	float* values = (float*)dd_arena_array(list->arena, vec.len, sizeof(float), _Alignof(float));
	if (s == NULL || values == NULL || (copy.p == NULL && text.len != 0))
	{
		return false;
	}
	memcpy(values, vec.p, vec.len * sizeof(float));
	s->next = NULL;
	s->text = copy;
	s->vec = (dd_view_f32){values, vec.len};
	if (list->last != NULL)
	{
		list->last->next = s;
	}
	else
	{
		list->first = s;
	}
	list->last = s;
	list->count += 1;
	return true;
}

/* The five lines closest in meaning to vec, most alike first, with their bars, and how many more there are. */
static void app_embed_ranking(app_ui* ui, const app_seen_list* list, dd_view_f32 vec)
{
	enum
	{
		APP_SHOWN = 5,
		APP_CLIPPED = 70
	};
	const app_seen* best[APP_SHOWN] = {NULL};
	float similarity[APP_SHOWN] = {0.0f};
	size_t kept = 0;
	for (const app_seen* s = list->first; s != NULL; s = s->next)
	{
		const float sim = app_dot(vec, s->vec);
		size_t at = kept;
		while (at > 0 && similarity[at - 1] < sim)
		{
			--at;
		}
		if (at >= APP_SHOWN)
		{
			continue;
		}
		if (kept < APP_SHOWN)
		{
			++kept;
		}
		for (size_t j = kept - 1; j > at; --j)
		{
			best[j] = best[j - 1];
			similarity[j] = similarity[j - 1];
		}
		best[at] = s;
		similarity[at] = sim;
	}
	for (size_t k = 0; k < kept; ++k)
	{
		uint8_t bar_storage[64];
		uint8_t clip_storage[APP_CLIPPED + 3];
		char number[32];
		const dd_string bar = app_similarity_bar(similarity[k], dd_slice_u8_make(bar_storage, sizeof bar_storage));
		const dd_string text = app_clip(best[k]->text, APP_CLIPPED,
		                                dd_slice_u8_make(clip_storage, sizeof clip_storage));
		(void)snprintf(number, sizeof number, "  %5.2f  ", (double)similarity[k]);
		app_out_cstr(ui, number);
		app_out(ui, bar);
		app_out_cstr(ui, "  ");
		app_out(ui, text);
		app_out_cstr(ui, "\n");
	}
	if (list->count > kept)
	{
		char text[64];
		(void)snprintf(text, sizeof text, "%s  (%zu more)%s", app_dim(ui), list->count - kept, app_reset(ui));
		app_info(ui, text);
	}
}

static void app_embed_list(app_ui* ui, const app_seen_list* list)
{
	size_t n = 0;
	for (const app_seen* s = list->first; s != NULL; s = s->next)
	{
		char number[32];
		(void)snprintf(number, sizeof number, "  %zu. ", ++n);
		app_out_cstr(ui, number);
		app_out(ui, s->text);
		app_out_cstr(ui, "\n");
	}
	if (list->first == NULL)
	{
		char text[64];
		(void)snprintf(text, sizeof text, "%s(no lines yet)%s", app_dim(ui), app_reset(ui));
		app_info(ui, text);
	}
}

static int app_embed_repl(app_state* a, dd_arena* seen_arena, dd_string task, dd_string prefix, dd_slice_f32 vec)
{
	app_ui* ui = &a->ui;
	const llmcpu_model_info* info = &a->model.info;
	const dd_view_f32 values = {vec.p, vec.len};
	app_seen_list list;
	app_message text;
	char prompt[32];
	memset(&list, 0, sizeof list);
	list.arena = seen_arena;
	(void)snprintf(text.text, sizeof text.text,
	               "%s%.*s%s (%.*s, %" PRId32 " layers) - a text-embedding model: %zu values per text, task \"%.*s\"",
	               app_bold(ui), app_len(info->name), app_ptr(info->name), app_reset(ui), app_len(info->architecture),
	               app_ptr(info->architecture), info->n_layer, vec.len, app_len(task), app_ptr(task));
	app_info(ui, text.text);
	(void)snprintf(text.text, sizeof text.text,
	               "%sType a line to see how close in meaning it is to the lines before it. /help lists commands.%s",
	               app_dim(ui), app_reset(ui));
	app_info(ui, text.text);
	(void)snprintf(prompt, sizeof prompt, "\n%s>%s ", app_bold(ui), app_reset(ui));

	for (;;)
	{
		dd_string line = dd_string_make(NULL, 0);
		app_out_flush(ui);
		app_err_cstr(ui, prompt);
		if (!app_read_line(ui, &line))
		{
			app_err_cstr(ui, "\n");
			break;
		}
		const dd_string msg = app_trim(line);
		if (msg.len == 0)
		{
			continue;
		}
		if (app_is_word(msg, "/exit") || app_is_word(msg, "/quit") || app_is_word(msg, "/bye"))
		{
			break;
		}
		if (app_is_word(msg, "/help") || app_is_word(msg, "/?"))
		{
			app_embed_help(ui);
			continue;
		}
		if (app_is_word(msg, "/reset") || app_is_word(msg, "/clear"))
		{
			dd_arena_free(seen_arena);
			memset(&list, 0, sizeof list);
			list.arena = seen_arena;
			(void)snprintf(text.text, sizeof text.text, "%s(forgotten)%s", app_dim(ui), app_reset(ui));
			app_info(ui, text.text);
			continue;
		}
		if (app_is_word(msg, "/list"))
		{
			app_embed_list(ui, &list);
			continue;
		}
		if (msg.p[0] == '/' && memchr(msg.p, ' ', msg.len) == NULL)
		{
			(void)snprintf(text.text, sizeof text.text, "Unknown command %.*s; /help lists the commands.", app_len(msg),
			               app_ptr(msg));
			app_info(ui, text.text);
			continue;
		}

		const uint64_t started = sys_monotonic_ns();
		if (!app_embed_text(a, prefix, msg, vec))
		{
			continue;
		}
		const double ms = (double)(sys_monotonic_ns() - started) / 1e6;
		app_embed_ranking(ui, &list, values);
		(void)snprintf(text.text, sizeof text.text, "%s[%zu values in %.0f ms%s]%s", app_dim(ui), vec.len, ms,
		               list.count == 0 ? "; type another line to compare it with this one" : "", app_reset(ui));
		app_info(ui, text.text);
		if (!app_seen_add(&list, msg, values))
		{
			app_error(ui, "no memory to keep the line");
		}
	}
	return 0;
}

int app_run_embed(app_state* a)
{
	const app_options* o = &a->options;
	app_ui* ui = &a->ui;
	const llmcpu_model_info* info = &a->model.info;
	const int32_t dim = o->dim > 0 ? o->dim : info->n_embd_out;
	if (dim > info->n_embd_out)
	{
		app_message text;
		(void)snprintf(text.text, sizeof text.text,
		               "%.*s makes vectors of %" PRId32 " values; --dim %" PRId32 " asks for more", app_len(info->name),
		               app_ptr(info->name), info->n_embd_out, o->dim);
		app_error(ui, text.text);
		return 1;
	}

	/* Scripts get one vector a line of input, in order; a person typing gets similarities, for which the "similarity"
	 * prompt suits best. */
	const bool interactive = o->prompt.len == 0 && ui->in_tty;
	const dd_string task = o->task.len != 0
	                           ? o->task
	                           : (interactive ? (dd_string)DD_STR("similarity") : (dd_string)DD_STR("none"));
	dd_string prefix = dd_string_make(NULL, 0);
	(void)app_embed_task_prefix(task, &prefix); /* the parser took only a task that has one */

	const dd_arena_mark mark = dd_arena_save(&a->scratch);
	float* values = (float*)dd_arena_array(&a->scratch, (size_t)dim, sizeof(float), _Alignof(float));
	int rc = 1;
	if (values == NULL)
	{
		app_error(ui, "no memory for the vector");
	}
	else if (!interactive)
	{
		rc = app_embed_lines(a, prefix, (dd_slice_f32){values, (size_t)dim});
	}
	else
	{
		dd_arena seen;
		dd_arena_init_growable(&seen, a->alloc, 0);
		rc = app_embed_repl(a, &seen, task, prefix, (dd_slice_f32){values, (size_t)dim});
		dd_arena_free(&seen);
	}
	dd_arena_restore(&a->scratch, mark);
	return rc;
}
