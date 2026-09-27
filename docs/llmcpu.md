# llmcpu

llmcpu runs large language models on a computer's ordinary processor: Gemma, Llama and Qwen models from GGUF files,
with no graphics card, cloud account or Python. It is `libllmcpu`, a static library with a plain-C API
([llmcpu.h](../src/libllmcpu/llmcpu.h)) to build into your own programs, and `llmcpu`, the command-line app on it, which
chats, translates and turns text into embeddings, offline. This is the guide to using both; [design.md](design.md) is
how they work inside, and [models.md](models.md) what loads and how fast it runs.

## Requirements

- **CPU**: x86-64 with AVX2, FMA and F16C, under an operating system that saves the AVX registers: Intel Haswell or
  AMD Excavator, or newer. llmcpu checks at startup and says so when the CPU falls short. It uses no GPU, and does not
  run on ARM.
- **OS**: 64-bit Windows or Linux.
- **Memory**: under 1 GB for the small models, and about 20 GB with `--q4` for the largest; see
  [choosing a model](#choosing-a-model).
- **To build on Windows**: Visual Studio with its x64 C compiler (the component
  `Microsoft.VisualStudio.Component.VC.Tools.x86.x64`), CMake 3.21 or later and Ninja. `dd.ps1` finds Visual Studio
  itself ([the wrappers](../../dd/docs/build.md#the-wrappers)).
- **To build on Linux**: GCC, CMake 3.21 or later and Ninja, and for the app libdesktop's development packages: Pango,
  fontconfig, FreeType, the X11 and Wayland headers, libcurl and the rest of the list in `.github/workflows/ci.yml`.
- **Dependency**: the app builds libdesktop's `sys` and `web` layers (`libdesktop::sys`, `libdesktop::web`) from the
  sibling checkout `../libdesktop` when there is one, else from the commit `cmake/dd-dependencies.json` pins
  ([dependencies](../../dd/docs/build.md#dependencies)). `-DLIBNNCPU_APPS=OFF` builds without it; the libraries have
  no dependencies.

## Choosing a model

Pass one of these names to `-m`, and llmcpu offers to download it if it is missing, or download one with
`llmcpu --download NAME`. Without `-m`, llmcpu uses the one model it finds, lets you choose when it finds several, and
offers this list when it finds none. Model discovery accepts links to regular model files but does not descend into
linked subfolders.

| Name | Download | RAM | `--q4` RAM | Notes |
| --- | --- | --- | --- | --- |
| `gemma-3-270m-q8` | 0.3 GB | 0.3 GB | 0.2 GB | tiny; fine for simple tasks |
| `gemma-3-1b-q6k` | 1.0 GB | 1.0 GB | 0.6 GB | **start here**: small and quick; the download list's default |
| `gemma-3-1b-bf16` | 2.0 GB | 1.0 GB | 0.6 GB | the same model's 16-bit source weights, for `--bf16` |
| `llama-3.2-1b-q6k` | 1.0 GB | 1.2 GB | 0.7 GB | Meta's small model |
| `qwen3.5-0.8b-q8` | 0.8 GB | 0.7 GB | 0.4 GB | Qwen's small hybrid (Gated DeltaNet) model |
| `gemma-4-e2b-q4km` | 3.1 GB | 4.6 GB | 2.7 GB | much smarter; faster still with its drafter |
| `gemma-3-4b-q4km` | 2.5 GB | 3.8 GB | 2.3 GB | |
| `qwen3-4b-2507-q4km` | 2.5 GB | 4.0 GB | 2.3 GB | an all-attention Qwen that answers without thinking |
| `qwen3.5-4b-q4km` | 2.7 GB | 4.2 GB | 2.5 GB | |
| `gemma-4-e4b-q4km` | 5.0 GB | 7.4 GB | 4.3 GB | |
| `gemma-4-e4b-qat-q4` | 5.2 GB | 7.4 GB | 4.3 GB | the same model trained for 4-bit weights: better under `--q4` |
| `gemma-4-12b-q4km` | 7.1 GB | 11.8 GB | 6.9 GB | between E4B and 26B A4B; use `--q4` |
| `gemma-4-26b-a4b-q4km` | 16.8 GB | about 25 GB | 14.7 GB | mixture of experts: a 26B model at 4B speed; use `--q4` |
| `qwen3.6-35b-a3b-q4km` | 20.5 GB | about 34 GB | 20.2 GB | mixture of experts: a 35B model at small-model speed; use `--q4` |
| `qwen3.8-27b-q4km` | 19.0 GB | 27 GB | 16 GB | the strongest here, and slow; use `--q4` |
| `translategemma-4b-q4km` | 2.5 GB | 3.8 GB | 2.3 GB | translates between 55 languages: `--translate en:de` |
| `functiongemma-270m-q8` | 0.3 GB | 0.3 GB | 0.2 GB | function calls ([function_call.c](../examples/function_call.c)) |
| `embeddinggemma-300m-q8` | 0.3 GB | 0.3 GB | | text embeddings, of texts up to 2K tokens |
| `embeddinggemma-2-q8` | 0.3 GB | 0.3 GB | | text embeddings, of texts up to 8K tokens |

- **Speed**: [models.md](models.md#measured-speed) has each model's measured speeds, and
  [getting the best speed](#getting-the-best-speed) what sets them.
- **RAM** is the weights as llmcpu holds them. It re-encodes them while it loads, to 8 bits by default, so a 4-bit
  download takes about 1.5 times its file size; `--q4` keeps them near the file size and is about 1.5 times as fast, at
  some cost in quality ([weights](design.md#weights)).
- **The conversation's K/V cache** comes on top, and `-v` prints its size. At the default 4096-token context it is
  about 33 MB for Gemma 3 1B and Gemma 4 E2B, 128 MB for Llama 3.2 1B, 225 MB for Gemma 3 4B and 576 MB for Qwen3 4B.
  It grows with `-c`, apart from Gemma's sliding-window layers and Qwen 3.5's recurrent layers, which stay the same
  size.
- **Drafters**: `mtp-gemma-4-e2b-q8`, `mtp-gemma-4-e4b-q8`, `mtp-gemma-4-12b-q8` and `mtp-gemma-4-26b-a4b-q8` (0.1 to
  0.5 GB) are downloaded by name, not run. With one beside it or in a model folder, the Gemma 4 model it is made for
  replies faster, with the same text. The list leaves them out, and llmcpu names the right one when a Gemma 4 model
  loads without it. The E4B one also serves `gemma-4-e4b-qat-q4`, whose file name does not match: name it with
  `--draft`.
- **Other GGUF files** of a supported architecture work too: pass the path to `-m`. [models.md](models.md#what-loads)
  says what loads, and `llmcpu --inspect-model FILE` whether a file will.
- **Where models are**: llmcpu looks in `./models`, `~/.lmstudio/models` and `~/models`. Downloads go to `./models`
  when that folder exists, else to `~/models`. Each catalogue URL pins a publisher revision; a download is written
  beside its file as `.part`, renamed onto the file, and checked there for its size, SHA-256 and GGUF signature; a file
  that fails is deleted. Run the same command again to resume one that stopped. A catalogue name given to `-m` checks a
  downloaded copy the same way; a path is used as it is.

## Using the app

`.\dd.ps1 run` (`./dd run` on Linux) builds Release and runs the app with the arguments that follow, and
`.\dd.ps1 download NAME` fetches a model. The app is `exe\llmcpu.exe` (`./exe/llmcpu` on Linux), and `llmcpu-d` in a
Debug build.

```powershell
.\exe\llmcpu.exe                                       # choose a model found on disk (or download one), then chat
.\exe\llmcpu.exe -m gemma-4-e2b-q4km                   # a catalogue name; offers to download it if needed
.\exe\llmcpu.exe -m D:\models\some-model-Q4_K_M.gguf   # or any GGUF file
.\exe\llmcpu.exe -m qwen3.5-4b-q4km -p "Write a haiku about memory bandwidth"   # one reply, to stdout
.\exe\llmcpu.exe -m gemma-4-e4b-q4km --think -c 16384  # reason before answering
.\exe\llmcpu.exe -m translategemma-4b-q4km --translate en:de -p "Good morning!"
.\exe\llmcpu.exe -m embeddinggemma-300m-q8             # type sentences, see how alike they are
Get-Content docs.txt | .\exe\llmcpu.exe -m embeddinggemma-300m-q8 --task document > vectors.jsonl
```

In the chat, Ctrl-C stops a reply. `/reset` (or `/clear`) starts a new conversation, `/translate en:de` translates each
message instead of answering it (`/translate off` to chat again), `/help` lists the commands, and `/exit` quits, as do
Ctrl-D and, on Windows, Ctrl-Z then Enter. A conversation that fills its context starts afresh, and llmcpu says so. An
embedding model gets its own mode instead: typed lines are compared with the ones before, and piped lines, or
`-p TEXT`, print one JSON array of values a line.

The options you are most likely to want (`--help` lists them all):

| Option | What it does |
| --- | --- |
| `-m FILE\|NAME` | the model: a `.gguf` path, or a name from the table above |
| `-p TEXT` | answer one message, print the reply to stdout and exit |
| `-sys TEXT` | instructions for the model, given before the first message |
| `-c N` | the context window in tokens (default: up to 4096) |
| `-n N` | the most tokens a reply, reasoning included (default: until the reply ends) |
| `--temp X`, `-s N` | the sampling temperature (default 0.7; 0 always picks the likeliest token), and a seed |
| `--q4`, `--bf16` | 4-bit weights (less RAM, faster, lower quality), or 16-bit ones (more RAM, slower) |
| `--kv-f32` | the K/V cache in F32 rather than BF16, at twice the memory |
| `--think` | let the model reason before it answers |
| `-t N` | worker threads (default: `$LLMCPU_THREADS`, else up to 8) |
| `--no-draft`, `--draft FILE` | no Gemma 4 drafter, or this one |
| `--perf`, `-v` | a timing table after each reply; the library's notes |
| `--download [NAME]`, `--list-models` | download a model; list the models llmcpu finds |
| `-y` | download without asking |

`--think` works with the models that have a thinking mode: Gemma 4, and the Qwen models whose chat template has a
thinking switch. With another, llmcpu says it changes nothing, and a model made to always reason reasons without it. A
thinking model is better at hard problems but writes many more tokens: the reasoning shows dimmed on stderr and stays
in the context, so a larger `-c` helps.

For looking inside models there are `--inspect-model`, `--inspect-all`, `--gguf-info`, `--gguf-stats`, `--gemma-info`,
`--gemma-probe`, `--gemma-forward`, `--gemma-tokenize`, `--gemma-prompt`, `--gemma-gen` and `--perplexity`; `--help`
gives their arguments, and [models.md](models.md#timing-a-model) times a model with `--gemma-prompt`.
`--perplexity` reports an error and exits nonzero rather than printing a score if evaluation fails or produces
non-finite logits or a non-finite score.

## Using libllmcpu in your own program

### Adding it to your build

With CMake, add libnncpu as a subdirectory or through FetchContent. A subproject builds only the libraries, not the
app, the examples or the tests, and fetches nothing; `-DLIBNNCPU_MLP=OFF` leaves out mlp:

```cmake
set(LIBNNCPU_MLP OFF)   # llmcpu alone
add_subdirectory(path/to/libnncpu)
target_link_libraries(myapp PRIVATE llmcpu::llmcpu)
```

Or install it once and use `find_package`:

```powershell
.\dd.ps1 release
cmake --install build\x64-windows\release --prefix C:\path\to\libnncpu-install   # build/x64-linux/release on Linux
```

```cmake
find_package(llmcpu CONFIG REQUIRED)
target_link_libraries(myapp PRIVATE llmcpu::llmcpu)
```

The library is `llmcpu.lib` on Windows and `libllmcpu.a` on Linux, in C17, and links nothing but the C library and,
on Linux, the math library: CMake adds that to a consumer's link, and a build without CMake adds `-lm`. Your own code
needs no AVX2 compiler flags, and `llmcpu_cpu_supported()` says at run time whether the CPU can run llmcpu
([the CPU gate](design.md#the-cpu-gate)).

The program provides, in the model's config, the GGUF file's bytes, mapped or read into memory, which stay put until
the model and every session of it are destroyed; a host, the `llmcpu_host` table of executable memory, a clock and a
log; and its threads, as a `dd_dispatch` (without one, everything runs on the calling thread). Memory comes from the
program too: an allocator for the model's and the sessions' blocks, and a scratch arena for the calls that need
working memory ([data](design.md#data), [threads](design.md#threads)). The examples' host,
[example_host.h](../examples/example_host.h) and its files, maps files and gives executable memory and a clock on
both platforms.

### A complete program

This program makes a model, starts a conversation and streams two replies. It uses the examples' host for the file,
the executable memory, the clock and the allocator.

```c
#include "example_llmcpu.h"

#include <string.h>

/* Receives the reply as it is generated, in whole UTF-8 characters. */
static bool print_text(void* ctx, dd_string text)
{
	(void)ctx;
	example_write(stdout, text);
	(void)fflush(stdout);
	return true; /* false would stop the reply */
}

static int converse(const llmcpu_model* model, dd_arena* scratch, void* ctx)
{
	static const char* const turns[2] = {"Why is the sky blue?", "Then why are sunsets red?"};
	const dd_allocator* alloc = example_allocator();
	llmcpu_session_config config = llmcpu_session_default_config(model);
	llmcpu_generate_params gen = llmcpu_generate_default_params();
	llmcpu_session* chat = NULL;
	dd_error error;
	dd_status st;
	(void)ctx;
	memset(&error, 0, sizeof error);
	config.system_prompt = dd_string_cstr("Answer in two sentences.");
	st = llmcpu_session_create(&config, alloc, &chat, &error);
	if (st != DD_OK)
	{
		example_print_error("cannot start a session", st, &error);
		return 1;
	}
	/* Each turn streams its reply to print_text; the session keeps the conversation between them. */
	gen.on_text = print_text;
	for (size_t i = 0; i < 2 && st == DD_OK; ++i)
	{
		st = llmcpu_session_chat(chat, dd_string_cstr(turns[i]), &gen, scratch, NULL, &error);
		(void)printf("\n");
	}
	if (st != DD_OK)
	{
		example_print_error("the reply failed", st, &error);
	}
	llmcpu_session_destroy(chat, alloc);
	return st == DD_OK ? 0 : 1;
}

int main(void)
{
	/* Maps the file, makes the model, runs converse with it, then destroys the model and unmaps the file. */
	return example_with_model("models/gemma-3-1b-it-Q6_K.gguf", converse, NULL);
}
```

[examples/](../examples) has three complete programs, which the presets build as `llmcpu-minimal`, `llmcpu-embed` and
`llmcpu-function-call` (elsewhere, configure with `-DLLMCPU_BUILD_EXAMPLES=ON`):

- [minimal.c](../examples/minimal.c): one chat message, from the command line, and its speed.
- [embed.c](../examples/embed.c): semantic search with an embedding model.
- [function_call.c](../examples/function_call.c): a FunctionGemma call and its result.

### The API at a glance

- **A model**: `llmcpu_model_size`, `llmcpu_model_init`, `llmcpu_model_create` and `llmcpu_model_destroy`, of a GGUF
  file's bytes, as one block. `llmcpu_model_config`, which `llmcpu_model_default_config` fills, holds the file, the
  weight format, the host, the dispatch and a progress callback. `llmcpu_model_describe` says what a model is, in an
  `llmcpu_model_info`.
- **A conversation**: `llmcpu_session_size`, `llmcpu_session_init`, `llmcpu_session_create`, `llmcpu_session_destroy`
  and `llmcpu_session_reset`. `llmcpu_session_config`, which `llmcpu_session_default_config` fills, sets the context
  size, the seed, the system prompt, the drafter, the K/V type, thinking and a profile.
- **A turn**: `llmcpu_session_chat`, in the model's own template, streams the answer to `on_text` and, with thinking
  on, the reasoning to `on_thinking`; `llmcpu_session_translate` translates (TranslateGemma, or any chat model).
- **Raw tokens**: `llmcpu_session_generate`, `llmcpu_session_eval`, `llmcpu_session_logits` and
  `llmcpu_session_sample`, for completion, scoring and your own sampling; `llmcpu_session_n_ctx` and
  `llmcpu_session_n_past`.
- **The tokenizer**: `llmcpu_tokenize`, `llmcpu_token_piece`, `llmcpu_token_text`, `llmcpu_token_is_eog`,
  `llmcpu_token_bos` and `llmcpu_token_eos`.
- **Embeddings**: `llmcpu_embed` writes a unit-length vector from an embedding model, with no session.
- **The rest**: `llmcpu_session_cancel` stops a running call, from any thread or a signal handler;
  `llmcpu_perf_report` writes a session's `llmcpu_perf` as a table of time and bandwidth per phase;
  `llmcpu_cpu_supported` and `llmcpu_version`.

The rules that matter:

- **A model is read-only once made**: any number of sessions on any threads can share it, and its dispatch may then
  be called from several threads at once. Destroy the model and each of its sessions before the file's bytes go, and
  keep a session's drafter until the session is destroyed.
- **One thread drives a session at a time.** `llmcpu_session_cancel` is the exception, and `llmcpu_embed` may run on
  any number of threads at once, each with a scratch arena of its own.
- **Failures**: a call that can fail returns a `dd_status` and fills the `dd_error` it is given, which may be null,
  with the reason. The init and create calls leave `*out` unchanged when they fail, and `llmcpu_session_eval` changes
  nothing when the context is full (`DD_LIMIT`).
- **Text** is UTF-8 in a `dd_string`, a pointer and a length with no terminator. Streamed text arrives in whole
  characters, with U+FFFD for bytes that are not UTF-8.
- **Results go into memory you pass**: `llmcpu_tokenize` writes the tokens when your slice holds them all, and
  otherwise returns `DD_TOO_SMALL` with the count it needs, writing nothing; `llmcpu_perf_report` does the same with
  the length. Calls that need working memory take it from your scratch arena and give it back before they return.
- **The library makes no system call** and allocates only from your allocator and arenas. Its notes go to the host's
  `log`, and are dropped without one. The one exception is a broken invariant, which is a bug: it stops the program
  with a line on stderr.
- **Sessions share the model's dispatch**, so they share its threads.

[llmcpu.h](../src/libllmcpu/llmcpu.h) documents every function. With [dd.h](../include/dd.h) it is the whole public
surface; the other headers in `src/libllmcpu` are internal.

## Getting the best speed

- **Writing is limited by memory bandwidth.** Each new token reads every weight it uses once, so a smaller model or
  `--q4` is faster, and the memory's bandwidth matters more than the number of cores. `--q4` reads prompts faster too.
- **With the memory for it, choose a mixture of experts.** Each token uses only a few of its experts, so
  `gemma-4-26b-a4b-q4km` and `qwen3.6-35b-a3b-q4km` reply about as fast as a 4B model.
- **Gemma 4 has drafters.** With `mtp-gemma-4-e2b-q8` (or the E4B, 12B or 26B A4B one) downloaded, llmcpu uses it
  unasked, and replies come faster with exactly the same text
  ([speculative decoding](design.md#speculative-decoding)); [models.md](models.md#with-a-drafter) has the measured
  gains.
- **Prompts are cheaper than replies.** llmcpu reads a prompt 16 tokens to a pass over the weights
  ([batches](design.md#batches)), so a long pasted document costs far less a token than the reply.
- **Thinking is paid for at reply speed.** With `--think`, a model writes its reasoning before its answer, token by
  token, so turn it on for the questions that need it.
- **Long contexts are cheapest on Gemma.** Each reply token reads the K/V cache as well as the weights. The cache is
  BF16, and Gemma's sliding-window layers keep only their window, so Gemma 3 1B holds an 8K context (`-c 8192`) in
  under 50 MB, where an all-attention model such as Qwen3 4B needs over 1 GB.
- **`--perf`** shows where the time goes, phase by phase, with the bandwidth each phase reached.

## Limitations

- x86-64 with AVX2, FMA and F16C, on Windows and Linux: no GPU, and no ARM.
- Text only: vision projector files (`mmproj-*`) are refused, and the picker skips them, so models take no images.
- Thinking is off unless asked for (`--think`, or `llmcpu_session_config.thinking`), but for a model made to always
  reason, and a model's earlier reasoning stays in the context rather than being dropped between turns.
- Of the mixtures of experts, only Gemma 4's and Qwen3.6-35B-A3B's run: Qwen's others, Qwen3.8-Flash-Next among them,
  are refused ([what does not load](models.md#what-does-not-load)).
- One conversation a session, and no server mode: llmcpu is a library and a command-line app.

## Troubleshooting

- **"this CPU is not supported"**: the CPU lacks AVX2, FMA or F16C ([requirements](#requirements)), so llmcpu cannot
  run on it.
- **A model will not load**: the message says why, and `llmcpu --inspect-model FILE` lists the file's tensor types and
  says whether llmcpu supports its architecture and types. Prefer a Q4_K_M, Q6_K or Q8_0 file
  ([what loads](models.md#what-loads)).
- **The conversation started afresh**: it filled the context window (up to 4096 tokens by default). Use a larger `-c`.
- **Replies are slow**: try `--q4` or a smaller model, and look at `--perf`.
- **`dd.ps1` will not run**: a repository downloaded as a ZIP may need `Get-ChildItem -Recurse | Unblock-File` first,
  or run it as `powershell -ExecutionPolicy Bypass -File .\dd.ps1 ...`.
- **The Windows build finds no compiler**: install Visual Studio's x64 C compiler, the component `dd.ps1` asks
  `vswhere.exe` for ([requirements](#requirements)).

## How it works

The program passes the GGUF file's bytes; the library indexes them in place and makes the model as one block, decoding
the weights once into its own format ([weights](design.md#weights)). Its 8-bit and 4-bit matrices run through integer
AVX2 kernels ([batches](design.md#batches)); F32 and BF16 ones through x86-64 machine code it emits for each matrix's
shape, into executable memory from the host, sealed before any kernel runs ([the JIT](design.md#the-jit)). Its parallel
work runs on the program's threads through the dispatch ([threads](design.md#threads)), the forward pass runs each layer
through those kernels ([the forward pass](design.md#the-forward-pass)), and a session holds a conversation, its K/V
cache and its sampler ([the session](design.md#the-session)). The app implements the host on libdesktop's `sys` layer,
and downloads models through its `web` layer.

![llmcpu architecture](../llmcpu-diagram.png)

[llmcpu-diagram.py](llmcpu-diagram.py) draws the figure, with Python and Pillow, and [llmcpu-demo.py](llmcpu-demo.py)
records a chat with llmcpu on Linux and renders the README's animation from it.

## Where this lives

- `src/libllmcpu/llmcpu.h`: the API and its rules.
- `src/appllmcpu/cli.c` (`app_print_usage`): the options. `chat.c` (`app_run_chat`, `app_chat_command_of`): the chat
  and its commands. `embed.c` (`app_run_embed`): the embedding mode.
- `src/appllmcpu/models.c` (`app_resolve_model`, `app_find_drafter`, `app_download_folder`, `app_check_catalog_file`),
  `model_catalog.c` and `download.c`: finding, downloading and checking models.
- `src/appllmcpu/host.c`: the app's host and threads; `main.c`: the CPU check.
- `examples/`: the example programs, over `example_llmcpu.h` and `example_host.h`.
- `CMakeLists.txt`: the targets, their options and the install.
