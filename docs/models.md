# Models

What llmcpu loads, and how fast each model runs. [design.md](design.md) explains the numbers: the formats the weights
are decoded into, the kernels that read them, and the batches a prompt is read in.

## What loads

- **Chat and completion**: `gemma3` (Gemma 3, and its fine-tunes FunctionGemma and TranslateGemma), `gemma4` (Gemma 4,
  the 26B A4B mixture of experts included), `llama`, and Qwen's dense architectures: `qwen2` (Qwen2.5 among them),
  `qwen3` (Qwen3, the 2507 updates included) and `qwen35` (Qwen3.5 and Qwen3.8-27B, with Gated DeltaNet layers between
  the attention ones).
- **Embeddings**: `gemma-embedding` and `gemma-embedding2`, EmbeddingGemma 1 and 2, through `llmcpu_embed`.
- **Drafters**: `gemma4-assistant`, Gemma 4's multi-token-prediction drafters, which run only beside the model they are
  made for ([with a drafter](#with-a-drafter)).
- **Tensor types**: the ones [the loader decodes](design.md#weights), once, into its own format. The file's type sets
  its size on disk and the load time, not the time a token takes. The plain `Q4_K_M`, `Q6_K` and `Q8_0` files load;
  files with `IQ*`, `Q2_K` or `Q3_K` tensors do not.

`llmcpu --inspect-model FILE` lists a file's tensor types and says whether llmcpu supports its architecture and types,
without loading it. `llmcpu --gemma-info FILE` loads it and prints its dimensions, its parameters and the size of its
decoded weights.

## Measured speed

These are measurements on one machine: a Ryzen 9 5900XT with dual-channel DDR4-2400, a Release build and 8 threads,
with nothing else running. Each model reads a 32- or 33-token prompt asking why the sky is blue and decodes 32 tokens
([timing a model](#timing-a-model)). Every model and format ran in one session, in three interleaved rounds, and the
table gives the best round. `resident` is the size of the decoded weights; decode is in ms a token, fastest first.

| model | arch | file | `--q4` resident | `--q4` decode | `--q8` resident | `--q8` decode |
| --- | --- | --- | --- | --- | --- | --- |
| functiongemma-270m-it | gemma3 | Q8_0, 0.29 GB | 160 MB | 6.1 (165 tok/s) | 272 MB | 9.9 (102 tok/s) |
| gemma-3-270m-it | gemma3 | Q8_0, 0.29 GB | 160 MB | 6.3 (159 tok/s) | 272 MB | 10.3 (97 tok/s) |
| qwen2.5-0.5b-instruct | qwen2 | Q8_0, 0.68 GB | 376 MB | 11.0 (91 tok/s) | 639 MB | 17.9 (56 tok/s) |
| Qwen3-0.6B | qwen3 | Q8_0, 0.64 GB | 355 MB | 13.6 (73 tok/s) | 604 MB | 22.6 (44 tok/s) |
| Qwen3.5-0.8B | qwen35 | Q8_0, 0.83 GB | 452 MB | 19.1 (52 tok/s) | 765 MB | 28.5 (35 tok/s) |
| gemma-3-1b-it | gemma3 | Q6_K, 1.01 GB | 596 MB | 22.0 (45 tok/s) | 1013 MB | 35.2 (28 tok/s) |
| Llama-3.2-1B-Instruct | llama | Q6_K, 1.02 GB | 737 MB | 26.5 (38 tok/s) | 1252 MB | 43.4 (23 tok/s) |
| gemma-4-E2B-it | gemma4 | Q4_K_M, 3.11 GB | 2759 MB | 48.3 (20.7 tok/s) | 4690 MB | 77.5 (12.9 tok/s) |
| translategemma-4b-it | gemma3 | Q4_K_M, 2.49 GB | 2313 MB | 82.4 (12.1 tok/s) | 3931 MB | 132.4 (7.6 tok/s) |
| Qwen3-4B-Instruct-2507 | qwen3 | Q4_K_M, 2.50 GB | 2398 MB | 89.6 (11.2 tok/s) | 4076 MB | 144.0 (6.9 tok/s) |
| Qwen3.5-4B | qwen35 | Q4_K_M, 2.74 GB | 2522 MB | 99.7 (10.0 tok/s) | 4275 MB | 167.6 (6.0 tok/s) |
| gemma-4-E4B-it | gemma4 | Q4_K_M, 4.98 GB | 4448 MB | 101.3 (9.9 tok/s) | 7562 MB | 164.8 (6.1 tok/s) |
| Qwen3.8-27B | qwen35 | Q4_K_M, 18.97 GB | 16113 MB | 544 (1.8 tok/s) | 27324 MB | 888 (1.1 tok/s) |

TranslateGemma 4B has Gemma 3 4B's shapes, so its row stands for `gemma-3-4b-it` too.

**Gemma 4 26B A4B** (gemma4, Q4_K_M, 16.80 GB), measured the same way in another session, best of 2: 14.7 GB resident
and 109.2 ms a token (9.2 tok/s) under `--q4`, and about 25 GB resident under `--q8`. It holds 26B weights but reads,
each token, only its dense part and the 8 of its 128 experts its router picks, so it decodes about as fast as a 4B
dense model while needing a 26B model's memory. Use `--q4` unless the machine has well over 25 GB free.

### Qwen

The Gated DeltaNet layers cost little: the Qwen3.5 models stream their weights at much the same rate as the
all-attention Qwen3 ones, 27 against 28 GB/s at 4B ([reading the table](#reading-the-table)). Qwen3.8-27B is a dense
27B model and decodes like one, streaming nearly all of its 16 GB of `--q4` weights each token; use `--q4` unless the
machine has well over 28 GB free. [The forward pass](design.md#the-forward-pass) says how the recurrent layers run.

### Prefill

Reading a prompt costs far less a token than writing a reply, because each pass over the weights serves a batch of 16
prompt tokens ([batches](design.md#batches)). Milliseconds a prompt token, with a 34- or 35-token prompt, the best of 3
interleaved rounds, measured with the table above:

| model | `--q4` | `--q8` |
| --- | --- | --- |
| functiongemma-270m-it | 1.0 | 1.2 |
| gemma-3-270m-it | 1.3 | 1.1 |
| qwen2.5-0.5b-instruct | 2.6 | 2.9 |
| Qwen3-0.6B | 3.0 | 3.5 |
| Qwen3.5-0.8B | 4.4 | 4.3 |
| gemma-3-1b-it | 4.5 | 5.3 |
| Llama-3.2-1B-Instruct | 6.9 | 6.5 |
| gemma-4-E2B-it | 14.5 | 14.3 |
| translategemma-4b-it | 21.8 | 22.0 |
| Qwen3-4B-Instruct-2507 | 22.8 | 25.6 |
| Qwen3.5-4B | 23.7 | 24.8 |
| gemma-4-E4B-it | 36.2 | 33.3 |
| Qwen3.8-27B | 269 | 279 |

Prefill is bound by arithmetic, not by memory, so `--q4` is no faster than `--q8` here: its weights take as much work
to widen, though fewer bytes to read.

## With a drafter

A Gemma 4 model uses its `mtp-*.gguf` drafter unasked when the drafter lies beside it or in a model folder, and loads
the drafter as Q8_0; `--no-draft` turns it off, and `--draft FILE` names one. The text is the same as without it
([speculative decoding](design.md#speculative-decoding)); only the speed changes, and that depends on how predictable
the text is. Greedy, 120 tokens of a short story (prose) and of a Python function (code), each the best of 3 runs
interleaved with the same model without its drafter; the 26B A4B row is measured the same way in another session:

| model | prose: without, with | code: without, with | guesses kept, prose and code |
| --- | --- | --- | --- |
| gemma-4-E2B-it (Q4_K_M file, Q8_0 weights) | 11.1, 14.8 tok/s | 11.0, 22.8 tok/s | 62%, 58% |
| gemma-4-26B-A4B-it (`--q4`) | about 7.5, 9.2 tok/s | about 7.6, 11.5 tok/s | 68%, 81% |

On code the drafter is sure of its guesses more often, so a round checks more of them, and E2B's replies come twice as
fast though a smaller share is kept. With `-v`, the line after each reply counts the drafted tokens and those kept.

## Embedding models

Timed with piped input, as the difference between a run with many inputs and a run with one, so the load cancels out;
the best of 3 or more runs:

| model | arch | values | one sentence | a 1500-token text |
| --- | --- | --- | --- | --- |
| embeddinggemma-300M (Q8_0) | gemma-embedding | 768 | 14 ms | 2.4 s |
| embeddinggemma-2 (Q8_0) | gemma-embedding2 | 768 | 18 ms | 3.8 s |

EmbeddingGemma 300M reads texts of up to 2048 tokens, and EmbeddingGemma 2 up to 8192
([the forward pass](design.md#the-forward-pass)).

## Reading the table

Decoding is bound by memory bandwidth, so the ranking follows the bytes a token reads and little else. Those bytes over
the decode time give the rate the memory sustains. The bytes are the resident size, but for Qwen3.8-27B, whose
input-embedding table (0.8 GB under `--q4`) is apart from its output matrix and only gives each token one row:

| model | bytes read over decode time, `--q4` |
| --- | --- |
| gemma-3-1b-it | about 28 GB/s |
| Llama-3.2-1B-Instruct | about 29 GB/s |
| translategemma-4b-it (Gemma 3 4B) | about 29 GB/s |
| Qwen3-4B-Instruct-2507 | about 28 GB/s |
| Qwen3.5-4B | about 27 GB/s |
| Qwen3.8-27B | about 30 GB/s |

These six sit on this machine's roof of about 28 GB/s: they stream every weight once a token, and the memory bus sets
the pace. Gemma 4's E2B and E4B are not on the list: each holds a per-layer input table (`per_layer_token_embd`) of
which a token reads only its own row, so much of their resident size goes unread on a given token. For them the
resident size is the memory the model needs, not a predictor of its speed.

- **`--q4` is about 1.6 times as fast as `--q8`** (1.5 to 1.7 times in the table), at some cost in quality: the same
  weights in 0.625 bytes each against 1.0625 ([weights](design.md#weights)).
- **The file's type does not change the decode speed.** `gemma-3-1b-it-BF16.gguf` and `gemma-3-1b-it-Q6_K.gguf` hold
  the same model, both decode to 596 MB under `--q4`, and take 23.4 and 22.9 ms a token (the best of 7, interleaved),
  the same within noise. The file's size, 2.01 GB against 1.01 GB, changes the load time.

## What does not load

Each refusal below is `DD_UNSUPPORTED`, with a message that says why, except the last: a malformed tensor is `DD_MALFORMED`.

- **Vision projectors** (`mmproj-*.gguf`, architecture `clip`): not a language model. The app's model search skips any
  file whose name holds `mmproj`.
- **Other mixtures of experts**: only Gemma 4's experts run. Qwen's (`qwen2moe`, `qwen3moe`, `qwen35moe` and
  `qwen3next`) are refused by architecture, and any other model with an `expert_count` or a
  `blk.0.ffn_gate_inp.weight` tensor as a mixture of experts.
- **Qwen3.8-Flash-Next** (`qwen4exp`): its sparse attention, hyper-connections, n-gram embeddings and 512 experts are
  not implemented. Qwen3.8-27B is the Qwen 3.8 model llmcpu runs.
- **Qwen's own drafters**: a file holding only a Qwen3.5 multi-token-prediction block, as the `mtp-*.gguf` drafters
  made for Qwen3.5 do. The block inside a full Qwen3.5 file is skipped, and the model runs.
- **Qwen text-embedding models**, such as Qwen3-Embedding: a Qwen file with a `pooling_type`.
- **Hadamard-rotated weights**: a file with `prism.hadamard.version`.
- **Any other architecture**: the message names the eight llmcpu runs.
- **A tensor type llmcpu cannot decode**: the message names the tensor, its type and the types llmcpu reads.
- **A malformed tensor** (`DD_MALFORMED`): a type with no block layout at all (the IQ and TQ types, and the Q4_0 repacks),
  or a quantized row that is not a whole number of its type's blocks. Its bytes cannot be counted, so the file is refused
  as it is parsed: the loader and every `llmcpu --gguf-*` and `--inspect-model` mode say so, and print no totals.

Two kinds of file load but cannot hold a conversation, and a session of one is refused: an embedding model, which the
app gives [its own mode](llmcpu.md#using-the-app), and a Gemma 4 drafter on its own. The app's model search skips the
drafters, `mtp-*` and `dflash-*`; llmcpu does not run the `dflash-*` ones.

## Timing a model

```powershell
.\exe\llmcpu.exe --q4 --gemma-prompt FILE.gguf "PROMPT" 33
```

`--gemma-prompt FILE "TEXT" [N] [CTX]` evaluates the raw text, with the model's BOS token if it has one and no chat
template, then picks N tokens greedily (16 by default) in a context of CTX tokens (by default the prompt, N and one
more, and at least 256). It prints the prompt's tokens, the tokens it generates, and two timings: `prefill`, in ms a
prompt token, and `generate`, in ms a decode step. The first token comes out of the prefill, so 33 tokens take 32
decode steps; the count is of the steps actually run, so a reply that ends early still divides by the right number,
though a one-word answer leaves too few to time, and a prompt that asks for an explanation avoids that. `-v` adds the
size of the decoded weights, and `--perf` a table of time and bandwidth for each phase.

## Where this lives

- `src/libllmcpu/model.c`: `detect_arch` (the architectures, and the refusals of a projector, of Flash-Next, of Qwen's
  mixtures of experts, of Hadamard rotation, of Qwen embeddings and of other experts), `read_hparams` (the trailing
  Qwen3.5 block skipped), `load_metadata` (a Qwen drafter on its own refused) and `load_tensor` (the tensor types).
- `src/libllmcpu/gguf.c`: `llmcpu_gguf_tensor_layout` (a tensor's types, shape and bytes, refused when malformed), which
  `gguf_scan` runs on each tensor as the index is parsed.
- `src/libllmcpu/session.c`: `session_prepare`, which refuses a session of an embedding model or a drafter.
- `src/appllmcpu/devtools.c`: `app_inspect_of` (`--inspect-model`), `app_print_model_info` (`--gemma-info`) and
  `app_generate` (`--gemma-prompt`).
- `src/appllmcpu/models.c`: `app_is_model_file`, `app_is_drafter_file` and `app_find_drafter`; `chat.c`:
  `app_chat_drafter`, which loads a Gemma 4 model's drafter.
- `src/appllmcpu/model_catalog.c`: `app_model_catalog`, the models the app downloads.
