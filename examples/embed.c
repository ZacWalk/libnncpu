/* embed.c - semantic search with a text-embedding model.
 *
 *   llmcpu-embed embeddinggemma-300M-Q8_0.gguf "Which planet is known as the Red Planet?"
 *
 * Embeds a few documents and the query, then ranks the documents by how close their meaning is to the query's.
 * Embeddings have unit length, so the dot product of two is their cosine similarity. The library's API is llmcpu.h;
 * example_llmcpu.h supplies the host it runs on.
 */

#include "example_llmcpu.h"

#include <string.h>

static const char* const embed_documents[] = {
	"Venus is often called Earth's twin because of its similar size and proximity.",
	"Mars, known for its reddish appearance, is often referred to as the Red Planet.",
	"Jupiter, the largest planet in our solar system, has a prominent red spot.",
	"Saturn, famous for its rings, is sometimes mistaken for the Red Planet.",
};

enum
{
	EMBED_DOCUMENTS = 4
};

/* The embedding of prefix and text joined - EmbeddingGemma wants the task in front of the text - into out. The joined
 * text is built in scratch, given back before it returns. */
static dd_status embed_text(const llmcpu_model* model, const char* prefix, const char* text, dd_arena* scratch,
                            dd_slice_f32 out, dd_error* error)
{
	const size_t a = strlen(prefix);
	const size_t b = strlen(text);
	const dd_arena_mark mark = dd_arena_save(scratch);
	uint8_t* joined = (uint8_t*)dd_arena_alloc_uninit(scratch, a + b, 1);
	dd_status st;
	if (joined == NULL)
	{
		dd_arena_restore(scratch, mark);
		return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("the text does not fit the scratch arena"));
	}
	memcpy(joined, prefix, a);
	memcpy(joined + a, text, b);
	st = llmcpu_embed(model, dd_string_make(joined, a + b), scratch, out, error);
	dd_arena_restore(scratch, mark);
	return st;
}

/* The query's and each document's embeddings, and each document's similarity to the query, in score, one for each
 * document. */
static dd_status embed_all(const llmcpu_model* model, const char* query_text, size_t n, dd_arena* scratch,
                           dd_slice_f32 score, dd_error* error)
{
	dd_slice_f32 query;
	dd_slice_f32 doc;
	dd_status st;
	query.p = (float*)dd_arena_array(scratch, n, sizeof(float), _Alignof(float));
	query.len = n;
	doc.p = (float*)dd_arena_array(scratch, n, sizeof(float), _Alignof(float));
	doc.len = n;
	if (query.p == NULL || doc.p == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, (dd_string)DD_STR("no room for the embeddings"));
	}
	st = embed_text(model, "task: search result | query: ", query_text, scratch, query, error);
	for (size_t i = 0; st == DD_OK && i < score.len; ++i)
	{
		st = embed_text(model, "title: none | text: ", embed_documents[i], scratch, doc, error);
		if (st == DD_OK)
		{
			float dot = 0.0f;
			for (size_t k = 0; k < n; ++k)
			{
				dot += query.p[k] * doc.p[k];
			}
			score.p[i] = dot;
		}
	}
	return st;
}

static int search(const llmcpu_model* model, dd_arena* scratch, void* ctx)
{
	const char* query_text = (const char*)ctx;
	float score[EMBED_DOCUMENTS] = {0.0f, 0.0f, 0.0f, 0.0f};
	size_t order[EMBED_DOCUMENTS] = {0, 1, 2, 3};
	llmcpu_model_info info;
	dd_arena_mark mark;
	dd_error error;
	dd_status st;
	memset(&error, 0, sizeof error);
	llmcpu_model_describe(model, &info);
	if (info.n_embd_out <= 0)
	{
		example_write(stderr, info.name);
		(void)fputs(" is not a text-embedding model\n", stderr);
		return 1;
	}
	mark = dd_arena_save(scratch);
	st = embed_all(model, query_text, (size_t)info.n_embd_out, scratch, (dd_slice_f32){score, EMBED_DOCUMENTS}, &error);
	dd_arena_restore(scratch, mark);
	if (st != DD_OK)
	{
		example_print_error("cannot embed", st, &error);
		return 1;
	}

	/* Best match first. */
	for (size_t i = 1; i < EMBED_DOCUMENTS; ++i)
	{
		for (size_t j = i; j > 0 && score[order[j]] > score[order[j - 1]]; --j)
		{
			const size_t swap = order[j];
			order[j] = order[j - 1];
			order[j - 1] = swap;
		}
	}
	for (size_t i = 0; i < EMBED_DOCUMENTS; ++i)
	{
		(void)printf("%.3f  %s\n", (double)score[order[i]], embed_documents[order[i]]);
	}
	return 0;
}

int main(int argc, char** argv)
{
	if (argc < 3)
	{
		(void)fprintf(stderr, "usage: %s EMBEDDING-MODEL.gguf \"query\"\n", argv[0]);
		return 2;
	}
	return example_with_model(argv[1], search, argv[2]);
}
