# libnncpu design

libnncpu holds two C17 libraries for AI on the CPU. Neither makes a system call, holds an allocator of its own or
creates a thread; both follow [c.md](../../dd/docs/c.md#the-language), [memory.md](../../dd/docs/memory.md#the-rules)
for blocks, scratch and results, [threads.md](../../dd/docs/threads.md#the-rules) for the dispatch, and
[dd-h.md](../../dd/docs/dd-h.md#the-statuses) for the statuses. This document records what is particular to them, and
why. **llmcpu** runs language models from GGUF files with int8 AVX2 kernels, and with kernels it JIT-compiles for F32
and BF16 matrices: the application maps the file, passes an allocator and scratch arenas, spreads the work through a
`dd_dispatch`, and supplies executable memory, a clock and a log through `llmcpu_host`. **mlp** is a multilayer
perceptron in binary32 whose order of operations is fixed, so a ReLU network gives the same bits on every platform; its
caller supplies the seed, the memory and a checkpoint's bytes. [llmcpu.md](llmcpu.md) is the app's guide, and
[models.md](models.md) the models'.

## The parts

| Target | Folder | What it is |
| --- | --- | --- |
| `libllmcpu` (`llmcpu::llmcpu`) | src/libllmcpu | the language-model runtime, x86-64 only; its API is llmcpu.h |
| `mlp` (`mlp::mlp`) | src/libmlp | the perceptron, on any platform; its API is mlp.h |
| `llmcpu_app`, `llmcpu` | src/appllmcpu | the command-line app on libdesktop's `sys` and `web`; `llmcpu-d` in Debug |
| `llmcpu-minimal`, `llmcpu-embed`, `llmcpu-function-call` | examples | a chat, a semantic search, a function call |
| `fashion_mnist` | examples/fashion_mnist | mlp learning Fashion-MNIST |
| `libnncpu_example_host` | examples | the examples' allocator, mapped files, clock and executable memory |
| `llmcpu_tests`, `llmcpu_app_tests`, `mlp_tests` | tests | the suites; none needs a model, real data or the network |

- **The options**: `LIBNNCPU_LLM` and `LIBNNCPU_MLP`, both on, choose the libraries. CMake refuses llmcpu on anything
  but an x86-64 build, and `-DLIBNNCPU_LLM=OFF` builds mlp alone, as [price-app](../../price-app) does for its DQN
  agent's network. `LIBNNCPU_APPS`, on, builds the app and its tests, and libdesktop with them, when libnncpu is the
  top-level project. `LLMCPU_BUILD_EXAMPLES` and `MLP_BUILD_EXAMPLE` are off unless a preset turns them on, as this
  repository's presets do; `LIBNNCPU_SANITIZE` builds with ASan
  ([testing.md](../../dd/docs/testing.md#sanitizers-and-analysis)).
- **llmcpu's two halves**: the SIMD sources build with `/arch:AVX2`, or `-mavx2 -mfma -mf16c`. llmcpu_base.c,
  baseline.c and the fenced CPUID and atomic files build without them, so [the CPU gate](#the-cpu-gate) runs on any
  x86-64. The source lists are explicit: a new file does nothing until CMakeLists.txt names it.
- **No fast-math** for llmcpu: it would let the compiler reorder the reductions whose order keeps a batch row's bits
  equal to decoding's ([Batches](#batches)). Measured against `/fp:fast`, decoding is no slower and prompt processing
  about 2% slower.
- **No `/GL`** for llmcpu: its objects link only with the toolset that built them, which would make an installed
  llmcpu.lib unusable elsewhere, and inlining across files could carry AVX2 code into baseline.c's check.
- **mlp's private flags**, `/fp:precise` or `-ffp-contract=off -fno-fast-math`, keep fused multiply-adds and
  reassociation out of its arithmetic whatever flags a consumer builds the rest with ([Determinism](#determinism)).

**llmcpu's files** each open with a comment saying what they read and write:

| File | What it holds |
| --- | --- |
| llmcpu.h, llmcpu.c | the public API, and its glue: every function takes a model or a session |
| baseline.c | the version, the CPU check, the defaults and the gates: what runs on any x86-64 |
| cpuid_win.c, cpuid_posix.c, atomic_win.c, atomic_posix.c | the fenced CPUID and atomics |
| llmcpu_base.c | the trap that stops the program on a broken invariant |
| gguf.c | the GGUF index, parsed in place |
| tokenizer.c | SentencePiece, GPT-2 byte-level BPE and ▁ BPE; the Gemma, Gemma 4, Llama 3 and ChatML chat formats |
| model.c | the model's block and its loader, the KV plan, the cache's rules, the gemv's dispatch by type |
| model_forward.c | the forward pass, MTP drafting and embeddings |
| session.c | the session: its context, generation, sampling and speculative decoding |
| nn_ops.c | the kernels in plain C, their dispatch and parallel split, the quantizers |
| nn_ops_attn.c | attention's split over the threads, and its merges |
| nn_ops_avx2.c | the FMA and reduction kernels, and the integer gemvs: the only file with intrinsics |
| jit_kernel.c, jit_ops.c, jit_buffer.c | the kernels' cache, their builders, the executable region |
| emitter_x64.c, emitter_avx2.c | the x86-64 and VEX encoders |
| emitter_x64_win.c, emitter_x64_posix.c | the calling convention's shim |
| runtime.c | the data types and the profiler |

**mlp's files**: mlp.c checks every argument and carves the block, network.c holds the arithmetic, checkpoint.c a
checkpoint's bytes, mlp_model.h the block's layout (internal) and mlp_base.c the trap.

**The app's files**: main.c checks the CPU, sets up the console and Ctrl-C and runs the mode the options name; app.c
makes and closes the app's state and gives the models their host table and config; cli.c reads the options; chat.c and
embed.c run the models; models.c, model_catalog.c and download.c find, offer and fetch them; host.c gives llmcpu its
threads and host table; platform.c holds Ctrl-C, paths and files on `sys`; ui.c the console; devtools.c the inspection
modes, through libllmcpu's internal headers; native_win.c and native_posix.c are fenced.

## Data

### llmcpu's blocks

**A model is one block and one executable region.** The block holds the model, the file's index, the tokenizer
tables, the tensor descriptors, the layers, the kernels' table and every decoded weight, each part aligned to
`LLMCPU_BLOCK_ALIGN` (16); the region holds the kernels ([The JIT](#the-jit)). F32 tensors, and BF16 ones under
`LLMCPU_WEIGHTS_BF16`, are used where they lie in the file, and names are views into it, so the file must outlive the
model and every session of it. llmcpu never writes it.

**The loader is one body run twice** (`load_run`). A measuring run lays the parts out in the caller's scratch without
decoding a weight, so what it uses is the block's size: that is `llmcpu_model_size`. A filling run carves the same
parts from the caller's block, decodes the weights over the dispatch and prepares the kernels. Both refuse the same
files with the same reasons, so a file that cannot load is refused before its block is allocated. On failure `*out` is
unchanged and nothing is held.

| What | Whose | Must last |
| --- | --- | --- |
| the GGUF file | the application's mapping, never written | as long as the model and its sessions |
| the host table, the dispatch | copied in; their functions and ctx are the application's | as long as the model |
| a model's block | the caller's, or from its allocator (`llmcpu_model_create`) | until `llmcpu_model_destroy` |
| the kernels' region | the host's executable memory | until `llmcpu_model_destroy` gives it back |
| a session's block | the caller's or its allocator's; it never moves | until `llmcpu_session_destroy` |
| what a session names: the model, `draft_model`, `perf` | the application's | as long as the session |
| scratch | the caller's arena | the call: restored to its mark before it returns |

**A session is one block**: the session, its K/V cache and its drafter's, its recurrent state, the forward scratch,
the context and the sampler. `llmcpu_model_kv_plan_make` plans the caches, `llmcpu_model_kv_carve` lays them out, and
`llmcpu_model_draft_link` points the drafter's cache at its target's (`kv_ext`), which is why the block must not move.
Its size depends on the dispatch's width, which sizes the attention scratch, and on nothing per token, so
`llmcpu_session_eval` and `llmcpu_session_generate` take no scratch. `system_prompt` is copied in. Embedding models and
drafters have no sessions (`DD_UNSUPPORTED`): `llmcpu_embed` takes the tokens and a cache the size of the text from
scratch, so any number of threads may embed with one model at once, each with an arena of its own.

**Scratch** is taken by `llmcpu_model_size`, `llmcpu_model_init`, `llmcpu_model_create`, `llmcpu_tokenize`,
`llmcpu_session_chat`, `llmcpu_session_translate` and `llmcpu_embed`
([memory.md](../../dd/docs/memory.md#arenas-scratch)). **Results** are views or the caller's buffers:

| Result | Valid |
| --- | --- |
| `llmcpu_token_piece` | while the model is: a view into it |
| `llmcpu_token_text`; `llmcpu_model_info`'s `name` and `architecture` | while the file is: views into it |
| `llmcpu_session_logits` | until the session's next call; empty before anything is evaluated |
| text given to `on_text` and `on_thinking` | during the call: whole UTF-8 characters, U+FFFD for bad bytes |
| `llmcpu_tokenize`, `llmcpu_perf_report` | the caller's buffer; `DD_TOO_SMALL` gives the size needed, nothing written |
| `llmcpu_perf` | the application's, zeroed; a session adds to it only during its own calls |

### mlp's block

**A model is one block that refers to itself only by offsets**: `struct mlp_model`, then its arrays - the parameters,
the gradients, `first_moment` (Adam's m, or SGD's velocity), `second_moment` (Adam only), the deltas' scratch, and the
activations of up to `max_batch` samples last - each an offset and a length, so nothing in the block points into it.
It moves by a copy, which is how `mlp_model_grow` makes room for a larger batch: a model already big enough is left as
it is, and any other moves with its parameters, optimizer state, pending gradients and kept batch. A block that
overlaps the old one is refused with `DD_INVALID_ARGUMENT`, and on failure the model is unchanged and still usable.
`mlp_model_size` is 0 for a configuration that describes no network, and `mlp_model_size_for_batch` sizes a grown one.

**The kept batch** is the one state that passes between calls:

- `mlp_forward` keeps what each layer computed, for `mlp_backward`; any forward call, failed or not, forgets the batch
  kept before. Outputs may be the inputs' memory. A batch over `max_batch` is `DD_LIMIT`.
- `mlp_backward` uses the kept batch up, adding its gradients to those pending; with none kept, or a different number
  of samples, it is `DD_INVALID_ARGUMENT`.
- `mlp_step` applies the mean of the pending gradients, clears them and forgets the kept batch; with none pending it
  does nothing. A mean that is not finite is discarded unapplied, with `DD_MALFORMED`, and the kept batch stays.
- `mlp_set_parameters` and `mlp_copy_from` forget the kept batch and the pending gradients; `mlp_copy_from` takes a
  model of the same widths and activations, and keeps the target's learning rate and optimizer state.

`mlp_parameters`, `mlp_set_parameters` and `mlp_gradients` share one order: for each layer after the first, its weights
by input - every weight from input 0, one per output, then those from input 1 - then its biases.

### The app's state

`app_state` (app.h) is a static in main.c, its memory from `sys_heap_allocator()`: the options, a `run` arena for the
command line, a growable `scratch` arena in chunks of `APP_SCRATCH_CHUNK` (1 MB), the `app_host`, the Ctrl-C state,
the profile, the paths, the model and its drafter - each an `app_model` of the file's `sys_mapping`, the model and its
`llmcpu_model_info` - the session and the console. `app_map_file` maps a GGUF file read-only. `app_state_close`
releases it newest first: the session, then the drafter and the model, each destroyed before its file is unmapped,
then the pool, then the arenas.

## Threads

**llmcpu creates no thread** ([threads.md](../../dd/docs/threads.md#the-rules)). Its work goes through the model's
dispatch, copied from its config: `llmcpu_run` runs one task on the calling thread and more through
`dd_dispatch_run`, which runs them on the caller when the dispatch has no `run`. `llmcpu_threads` caps the dispatch's
width at `LLMCPU_MAX_THREADS` (64), the number of per-task bests the greedy argmax keeps. A task writes only what its
index owns, so the bits never depend on which thread ran it; the argmax merges its tasks' bests in task order, a tie
going to the lower row.

`tasks_for` shares a range out over min(threads, items) tasks where its site's condition holds, and runs it as one task
otherwise; `split_range` splits it evenly, the remainder over the lowest tasks.

| Work | Shared out when | Over |
| --- | --- | --- |
| BF16 gemv | rows a multiple of 4; rows and cols at least 256 (`LLMCPU_PAR_MIN_DIM`) | groups of 4 rows |
| BF16 greedy argmax | the same, and cols a multiple of 8 | groups of 4 rows |
| Q8_0 and Q4 gemvs | rows and cols at least 256 | groups of 8 rows |
| batched BF16 gemv | at least 64 groups of 4 rows (`LLMCPU_PAR_MIN_BATCH_ROWS`); cols at least 256 | groups of 4 rows |
| batched Q8_0 and Q4 gemvs | rows at least 64; cols at least 256 | groups of 8 rows |
| the F32 MoE router | 64K products (`llmcpu_par_min_f32_products`) | rows, one an expert |
| Gated DeltaNet | several value heads, and 64K floats of state work (`llmcpu_par_min_delta_floats`) | value heads |
| decoding attention | the span reads 256 KB of K and V (`llmcpu_attn_par_bytes`) | (KV head, key block) pairs |
| batched attention | several tokens, whose spans read 256 KB in all | tokens, one scratch slot a task |
| decoding weights at load | always | chunks of `LLMCPU_DECODE_CHUNK` elements, which no block straddles |

Decoding attention merges the pairs' partials on the calling thread in block order (`decode_merge`), the order a
serial pass takes, so the path does not change the result. An argmax whose shape the 4-row kernel cannot take writes
the logits and scans them; an F32 gemv of a single vector runs on one thread.

**A model is immutable once made**, so any number of sessions on any threads may share it, and its dispatch may be
called from several threads at once: the kernels' cache is sealed and only read, and sessions never touch it, so
nothing locks. **A session is used by one thread at a time**, but for `llmcpu_session_cancel`, safe from any thread or
a signal handler: it sets a cell the session reads through the fenced atomic.h, whose 32-bit cells are llmcpu's only
atomics, and the running call stops at the next token boundary. Every call starts uncancelled, so a cancel while
nothing runs is ignored. **An mlp model** is used by one thread at a time; separate models are independent.

**The app's pool** (host.h) is a `sys_pool` behind the dispatch. `app_host_start` counts the caller among its threads:
`-t`'s count, else `LLMCPU_THREADS` when it is a positive whole number, else min(8, the logical CPUs), at most
`APP_MAX_THREADS` (64); a pool that cannot start leaves the caller alone. The host must not move while it runs, and
`app_host_stop` comes after every model is destroyed.

**Ctrl-C** (platform.h): main installs `app_on_interrupt` with `sys_interrupt_handler`. Loading, generating and
downloading each open a scope (`app_interrupt_begin`, `app_interrupt_end`). A press marks the scope interrupted,
cancels its session and asks its `sys_cancel` to stop, which a download watches; a second press in the scope, or a
press outside any, ends the process. The handler runs in a signal handler or on a console thread, so `app_interrupt`'s
fields are atomic, and `app_interrupt_end` waits out a press in flight, so the scope's session may be destroyed once it
returns.

**Downloads** (download.c) run on libdesktop's asynchronous web session (`web_async_session_create`, `web_async_get`),
whose callbacks run on its own threads: they write the file under a `sys_mutex` and set a `sys_event`. The calling
thread waits on the event 100 ms at a time (`APP_DOWNLOAD_WAIT_MS`), reporting progress and watching Ctrl-C, and calls
`web_async_stop` on a cancel; each network operation may take 60 s (`APP_DOWNLOAD_TIMEOUT_MS`). models.c fetches a
file into its path plus `.part`, resuming where an earlier fetch stopped, renames it into place, and then checks its
size, its SHA-256 (`web_file_verify_sha256`) and its GGUF magic while it holds the file open against writes and
deletes, so the bytes it checked are the bytes at the path. Checking the staged file and renaming it afterwards would
let another writer change it in between. A published file that fails is deleted; a whole `.part` left by an earlier
run that fails is fetched once more from the start.

## The CPU gate

`llmcpu_cpu_supported` asks the CPU for AVX2, FMA and F16C - the instructions the AVX2 sources are compiled for -
which count only where the operating system saves the YMM registers (XCR0's bits 1 and 2). `llmcpu_model_size`,
`llmcpu_model_init` and `llmcpu_model_create` live in baseline.c: on a CPU that fails they return `DD_UNSUPPORTED`,
and otherwise call their AVX2 halves in model.c (`llmcpu_model_size_avx`, `llmcpu_model_init_avx`,
`llmcpu_model_create_avx`). Every public function a caller can reach before it has a model is built without AVX flags,
so a program linking llmcpu runs on any x86-64 and can say why it cannot load a model. The app's main.c, built without
them too, checks first, names the processors it needs and returns 2.

## Weights

**The formats** a model's matrices are decoded into once, while it loads, whatever the file stores:

| `llmcpu_weight_format` | Bytes a weight | Layout |
| --- | --- | --- |
| `LLMCPU_WEIGHTS_Q8_0`, the default | about 1.06 | Q8_0, split: `int8 qs[rows*cols]`, then a BF16 scale per 32 |
| `LLMCPU_WEIGHTS_Q4` | about 0.63 | Q4_S, split: nibbles, then a BF16 scale and a BF16 bias per 32 |
| `LLMCPU_WEIGHTS_BF16` | 2 | BF16, used in place in the file where it is BF16 already |

- **Roles**: a tensor loads as a matrix (the gemvs and the embedding rows, in the chosen format), a vector (norms,
  biases, RoPE factors and the MoE router, always F32) or experts (`[cols, rows, n_expert]`: one matrix per expert,
  back to back). A matrix whose rows are not a multiple of 32 wide loads as BF16.
- **Q8_0**: each block of 32 has one scale, rounded to BF16 before the block is quantized, so the encoder targets the
  number the kernel multiplies by; values are clamped to ±127.
- **Q4_S** is asymmetric: w = scale·q + bias, q in [0, 15], with scale (max − min)/15 and bias min, both rounded to
  BF16. Byte i of a block holds element i in its low nibble and element i + 16 in its high nibble.
- **Activations are int8** where the matrix is Q8_0 or Q4_S: `llmcpu_quantize_x` rounds each vector once, for every row,
  to int8 with an F32 scale per 32 (the block's largest magnitude over 127), and for Q4_S sums each block for the bias.
  A block's 32 products then add up exactly in integers, and only its scaled sum is a float. A NaN or an infinity in a
  vector makes its block's scale the same, so it still reaches every output.
- **Decoding**: `llmcpu_dequantize_to_f32` reads F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K and Q6_K, and
  `encode_chunk` writes the chosen format, in chunks the dispatch shares out ([Threads](#threads)); a type it cannot
  read is `DD_UNSUPPORTED`.
- **Sizes** are counted once, by the index: `llmcpu_gguf_tensor_layout` (gguf.h) gives a tensor's elements and bytes,
  and the loader, the devtools and the file's own bounds check all use it. A type with no block layout in this build,
  a first dimension that is not a whole number of the type's blocks, and a shape that overflows are `DD_MALFORMED` when
  the file is parsed, since its bytes could not be checked against the file. Every count is exact: none is floored.

## The JIT

**The F32 and BF16 gemv kernels are emitted for their shapes** while the model loads, into one region of executable
memory from the host, and the region is sealed before any kernel runs. Q8_0 and Q4_S matrices need none: their integer
kernels are intrinsics in nn_ops_avx2.c ([Batches](#batches)), so a model with only those takes no region. There are
four families (`LLMCPU_JIT_FAMILY_COUNT`):

| Family | Keyed by | For |
| --- | --- | --- |
| `LLMCPU_JIT_DOT_F32` | nothing: the length is an argument | dot products |
| `LLMCPU_JIT_GEMV_F32` | rows and cols | F32 matrices |
| `LLMCPU_JIT_GEMV_BF16W`, `LLMCPU_JIT_GEMV_BF16W_4ROW` | rows and cols | BF16 matrices: any rows, or 4 rows at a time |

- **What a matrix needs** (`bf16_needs`): a BF16 matrix whose rows are a multiple of 4 uses the 4-row
  kernel, else the plain one, and the 4-row kernel also serves the parallel and batched paths; one whose cols are not a
  multiple of 8 gets no kernel and runs in plain C. Every other matrix leaves its `LLMCPU_KERNEL_SLOTS` (2) null; a
  quantized one whose cols are not a multiple of 32 is `DD_MALFORMED`.
- **The flow** (`prepare_kernels`): `llmcpu_jit_plan_add` counts each matrix's distinct keys in an open-addressing
  table; `llmcpu_jit_cache_init` takes the table from the block and one region of `LLMCPU_JIT_KERNEL_MAX` (1024) bytes
  a key from the host, more than any kernel takes; `llmcpu_jit_prepare_matrix` emits
  each kernel a matrix needs that the cache lacks, packed after the one before, and fills the matrix's slots;
  `llmcpu_jit_seal` seals the region once. Emitting runs on the calling thread, after the weights are decoded.
- **The host's memory** is read-write until `exec_seal` makes it read-execute and never writable again, then
  `exec_flush` makes it visible to instruction fetch; `exec_free` takes it back, sealed or not. No code is ever
  writable and executable at once. A host that gives no memory is `DD_NO_MEMORY`; one that will not seal it is
  `DD_REFUSED`, and the region stays unsealed and unused.

**What is checked** before a byte becomes code:

- **The shape**: a builder checks its arguments first (`DD_INVALID_ARGUMENT`), and a dimension above
  `LLMCPU_JIT_MAX_DIM` (INT32_MAX/8), past which a scaled 32-bit displacement could overflow, is `DD_UNSUPPORTED`.
- **The bytes**: every byte goes through the emitter's `put()`, which drops what does not fit its slice and marks it
  overflowed; `jit_done` turns that into `DD_LIMIT`, and `jit_place` checks it before the slice is claimed.
- **The region**: `llmcpu_jit_region_claim` checks the claim's bounds; `jit_place` refuses a full table or a full
  region with `DD_LIMIT`; padding between kernels is zeroed to `LLMCPU_JIT_ALIGN` (16).
- **The pointer**: `jit_fn_at` checks that the offset lies in the region and makes the one conversion from data to
  code. A kernel pointer is valid only once the region is sealed, and nothing calls a kernel before then.
- **After the seal** nothing is emitted: `llmcpu_jit_find` only reads, and `llmcpu_jit_ensure`, which the tests use to
  build reference kernels, is `DD_INVALID_ARGUMENT` on a sealed cache.

**The kernels** make no calls and follow the Win64 convention on every platform; on Linux
`llmcpu_x64_emit_win64_arg_shuffle` moves the System V arguments into Win64's registers first. Each keeps four
accumulators, since one would leave a thread waiting on each 4-cycle FMA, and ends with `vzeroupper`. A change in the
order of operations is a change in the arithmetic.

**The app's host** (host.c) takes the memory from `sys`: `sys_pages_reserve` and a read-write commit, then
`sys_pages_protect` to read-execute, `sys_icache_flush`, and `sys_pages_release`; the clock is `sys_monotonic_ns`.

## The forward pass

**One `layer_forward`** serves decoding, prompt batches, embeddings and drafters. `llmcpu_model_forward` is `DD_LIMIT`
when the tokens do not fit the cache, which is unchanged on failure.

- **The K/V cache** holds token-major rows, BF16 or F32 (`llmcpu_kv_type`). A sliding layer's cache is a ring of
  window + batch rows rounded up to `LLMCPU_ATTN_BLOCK` (256), position p in row p mod rows. `llmcpu_model_kv_rewind`
  returns false and changes nothing when a ring has overwritten keys that going back would need; going back to 0
  always works. Its scratch is sized once, with nothing allocated per token.
- **Spans** (`llmcpu_model_attn_span`): a causal model's query sees the positions up to its own, and a sliding layer's
  the last `window` of them; a drafter's query sees every key; a bidirectional model's sees the whole sequence, or the
  keys within half a window.
- **Shared K/V** (Gemma 4): `attention.shared_kv_layers` trailing layers read the cache of the last layer of their kind,
  global or sliding, that owns one; layers [0, `n_layer_kv`) own theirs, and a drafter owns none. A bidirectional model
  that shares K/V is `DD_UNSUPPORTED`.
- **Mixture of experts** (Gemma 4, qwen35moe): `llmcpu_moe_top_k` picks the experts, a tie going to the lower index,
  and renormalises their weights. Each chosen expert runs once over every token of the batch that chose it, so its
  weights stream once a batch. The dense MLP is the shared expert: Gemma normalises the two halves apart and sums them;
  Qwen, whose router and experts read the same normed state as the shared expert, scales the shared half by a sigmoid
  gate of that state and has no norms of its own. A model has at most `LLMCPU_MAX_EXPERTS` (512).
- **Gated DeltaNet** (qwen35, qwen35moe): the recurrent layers are those `attention.recurrent_layers` names, else every
  layer but each `full_attention_interval`th (4 when unset). Their state sums the whole history, so position 0 clears it
  and going back takes `llmcpu_model_state_save` and `llmcpu_model_state_restore` ([The session](#the-session)), even
  when a one-tap convolution has no history of its own.
- **Embeddings** (`llmcpu_model_embed`): a bidirectional pass over at most `LLMCPU_EMBED_MAX_TOKENS` (8192), pooled
  and projected; `out.len` keeps a prefix of the vector (Matryoshka), scaled to unit length.

### Batches

A prompt is evaluated `LLMCPU_PREFILL_BATCH` (16) tokens at a time, and **a batch row has decoding's bits**, which is
what lets speculative decoding change nothing. A Q8_0 or Q4_S batch takes eight rows at a time: 32 blocks of them are
packed so that a vector register holds four weights of each row, and every token of the batch reads the packed tile,
four tokens at a time. A single token reads its rows unpacked, one stream of memory; the block sums are exact integers
and both paths add them in block order, so the bits agree. Attention runs in `LLMCPU_ATTN_BLOCK` blocks of keys aligned
to absolute positions, and each block's partials - a weighted sum of V, a maximum and a sum of weights - merge in block
order whatever the path. No fast-math lets the compiler reorder them. Greedy decoding with a BF16 output matrix runs
`llmcpu_gemv_bf16w_argmax_f32x`, which keeps a running argmax instead of the logits, a tie going to the lower row.

## The session

- **`llmcpu_session_eval`** appends tokens and evaluates them in batches, checking for a cancel between batches.
  `DD_LIMIT` changes nothing. A cancel (`DD_CANCELLED`) or a failure puts the context back (`rollback`): the K/V of
  the tokens it keeps stay, unless a ring has overwritten keys they need, and the prediction is rebuilt when next
  asked for.
- **`llmcpu_session_generate`** evaluates its prompt, then samples. An empty prompt continues a context that already
  ends where generation starts; a cancel during the prompt is `DD_CANCELLED` with the context put back, and one while
  generating is `DD_OK` with `LLMCPU_STOP_CANCELLED`. It stops at the end of a turn, at `max_tokens`, with the context
  full, when a callback returns false, or on a cancel. A character cut off part way reaches a later call with an empty
  prompt.
- **`llmcpu_session_chat`** and **`llmcpu_session_translate`** build a turn in the model's chat format in scratch, then
  generate; a turn that does not fit is `DD_LIMIT`, and `llmcpu_session_reset` makes room.
- **The sampler** defaults to temperature 0.7, top-k 40, top-p 0.95 and min-p 0.05; temperature 0 is greedy. A session
  given seed 0 takes one from the host's clock.
- **Going back**: a recurrent model notes its state (`save_recurrent`) before a call evaluates more than one batch, so
  a cancel between batches can return to it; one batch needs no copy, since a cancel lands before it or not at all.
  `rollback` returns the context to a length: a recurrent model restores a state noted at or before it, else starts
  again from 0; others rewind the K/V cache, or start again from 0 when a ring forbids it. `refresh` rebuilds the
  prediction a cancel lost by evaluating the last token again.

### Speculative decoding

A session given a `draft_model` - Gemma 4's "assistant" GGUFs, a multi-token-prediction drafter made for its target -
guesses ahead and lets the target check the guesses in one pass (`gen_speculate`):

1. k is the least of `n_draft` (4, or 2 for a mixture-of-experts model; at most 15), the room left in the context and
   the batch, and the tokens still allowed.
2. `llmcpu_model_draft_step` guesses one token at a time until an end of turn, k guesses, or a guess the drafter gives
   less than 0.7 (`llmcpu_session_draft_p_min`).
3. One `llmcpu_model_forward` runs the last token and the guesses, and `llmcpu_model_logits_batch` gives the target's
   own prediction after each.
4. Guesses are kept while each equals the token the target samples, or picks greedily, at its place; the first that
   differs is replaced by the target's token.
5. `llmcpu_model_kv_rewind` drops the rejected guesses' K/V; where a ring forbids it, the context is evaluated again
   from the start.

The drafter's own cache is BF16, one token a pass, and it reads the target's K/V through `kv_ext`;
`llmcpu_model_draft_link` refuses a drafter made for another model with `DD_UNSUPPORTED`, naming both. Because a batch
row has decoding's bits, **with Q8_0 or Q4 weights and one seed the text is the same with and without a drafter**.

## mlp

`mlp_config` names the layer widths, the hidden and output activations (`MLP_LINEAR`, `MLP_RELU`, `MLP_TANH`,
`MLP_SIGMOID`), the optimizer (`MLP_SGD` with momentum, or `MLP_ADAM`) and its settings, `gradient_clip`, the `seed`
and `max_batch`. `mlp_default_config` is ReLU hidden units, linear outputs, Adam at 0.001 with betas 0.9 and 0.999 and
epsilon 1e-8, no clipping, momentum 0.9, seed 0 and a batch of 1. The learning rate is set and scaled between steps
(`mlp_set_learning_rate`, `mlp_scale_learning_rate`), finite and not negative.

### Determinism

**mlp's numbers are binary32 in one fixed order, with no multiply-add contracted**, so a network of ReLU and linear
units gives the same bits on every supported build; tanh and sigmoid call the C library, whose last bit may differ
between platforms. A loaded checkpoint goes on training exactly as the saved model would have.

- **Initialisation**: splitmix64 from the 32-bit seed draws uniform values in [-1, 1) on a 2^-23 grid, scaled by
  sqrt(6/fan): He's for ReLU, Xavier's otherwise. Biases start at 0. Every value comes from the seed; mlp draws
  nothing of its own.
- **Forward**: each output is its bias plus the contributions of its inputs in input order, skipping zero inputs.
- **Backward**: sample by sample in batch order, each layer's gradients row by row, skipping zeros, and each error
  summed in output order and multiplied by the activation's slope.
- **Step** (`mlp_network_step`): the pending gradients are scaled to their mean and their squares summed in binary64,
  so no finite gradient overflows the sum; a sum that is not finite zeroes the gradients and fails. Over a positive
  `gradient_clip`, the norm scales them down to it. Adam then updates its moments and corrects them by its betas'
  powers; SGD keeps a velocity, v = momentum·v − rate·g, and adds it to the parameters.

**The contract is a test**: `mlp_training.golden_bits` trains a 3-8-8-2 ReLU network with seed 12345 for 20 steps of
4 samples, with Adam and with SGD, and compares an FNV-1a hash of the parameters' bits with a recorded value. A change
that moves the hash changes what a recorded run reproduces, and the numerics' version with it: price-app records its
own as `PA_DQN_NUMERICS` ([network.h](../../price-app/src/network.h)) in its manifests and model tags, and compares
it before it uses a saved network.

### The checkpoint

`mlp_save` writes a checkpoint, and `mlp_model_load_size`, `mlp_model_load_init` and `mlp_model_load` read one back.
A reader accepts exactly what a writer of its version writes, or nothing (`MLP_CHECKPOINT_VERSION` 1):

| Part | What it holds |
| --- | --- |
| the magic and version | "CMLP", then a u32 version |
| the network | u32s: the number of layers, the hidden and output activations, the optimizer |
| the settings | f32s: the learning rate, beta1, beta2, epsilon, the gradient clip and the momentum |
| the progress | the u64 step count as two u32 halves, low first; the f32 powers of beta1 and beta2 |
| the widths | a u32 per layer, at least 2 layers |
| the state | the parameters, `first_moment`, and `second_moment` for Adam, as binary32 |
| the CRC | a CRC-32 (zlib's) of everything before it |

Every number is little-endian, and the parts before the widths are 64 bytes. A checkpoint cut short is
`DD_TRUNCATED`; another version is `DD_UNSUPPORTED`; a bad magic, an unknown optimizer or activation, a bad width, a
size out of range, bytes after the CRC, a CRC that does not match, settings out of range, or a parameter or optimizer
state that is not finite (or a negative second moment) are `DD_MALFORMED`. Training never makes such a state: a step
that would overflow one is refused, and `mlp_set_parameters` takes only finite values.
`max_batch` is not stored: the loader is given one. Saving with gradients pending is `DD_INVALID_ARGUMENT`, so a
checkpoint always holds a whole step. Writing it atomically - a new file flushed, then moved over the old - is the
caller's work.

### The Fashion-MNIST example

examples/fashion_mnist trains mlp on Fashion-MNIST's 60,000 pictures and scores it on the 10,000 it has not seen:
sigmoid hidden units, a softmax over ten linear outputs with a cross-entropy loss, and SGD with momentum, its learning
rate scaled by `--lr-decay` after every epoch. Its options and defaults are `--hidden 100,50`, `--lr 0.08`,
`--lr-decay 0.9`, `--momentum 0.9`, `--batch 16`, `--epochs 30` and `--seed 0`, which draws a seed from the clock;
`--train` and `--test` name the CSV files, data/fashion-mnist_train.csv and data/fashion-mnist_test.csv by default.
tools/fetch_fashion_mnist.py fetches the data and checks its SHA-256, and `.\dd.ps1 example` fetches, builds and runs
it with any options after it. torch_baseline.py is the same network in PyTorch, for comparison.

The CTest cases need no download: `fashion_mnist.dataset` writes 400 training and 200 test rows of 32 features to
test-temp/fashion_mnist, and `fashion_mnist.cleanup` removes them. `runs`, `loads`, `accuracy`, `reproducible` and
`rejects-invalid-topology` each train for 20 epochs with seed 12345; `accuracy` wants 150 of the 200 right,
`reproducible` the same printed result twice, and `--hidden 0,50` must fail.

## Where this lives

- **llmcpu**: src/libllmcpu/llmcpu.h; baseline.c (`llmcpu_cpu_supported`, the gates); runtime.h (`llmcpu_run`,
  `llmcpu_threads`, the data types); model.c (`load_run`, `decode_task`, `encode_chunk`, `prepare_kernels`); model.h
  (`llmcpu_model_kv_plan_make`, `llmcpu_model_kv_carve`, `llmcpu_model_draft_link`, `llmcpu_model_kv_rewind`,
  `llmcpu_model_attn_span`, `llmcpu_model_state_save`); model_forward.c (`layer_forward`, `llmcpu_model_embed`);
  nn_ops.c (`tasks_for`, `split_range`, `llmcpu_moe_top_k`, `llmcpu_gemv_f32_batch`, the weight quantizers);
  nn_ops_avx2.c (`llmcpu_quantize_x`, the int8 kernels); nn_ops_attn.c (`decode_merge`);
  session.c (`save_recurrent`, `rollback`, `refresh`, `gen_speculate`).
- **The JIT**: jit_kernel.h and jit_kernel.c (`bf16_needs`, `jit_place`, `jit_fn_at`,
  `llmcpu_jit_seal`); jit_ops.h (`LLMCPU_JIT_MAX_DIM`) and jit_ops.c (`jit_done`); jit_buffer.c; emitter_x64.c;
  emitter_x64_posix.c; atomic.h.
- **mlp**: src/libmlp/mlp.h; mlp.c; mlp_model.h; network.c (`mlp_network_step`); checkpoint.c; the golden bits in
  tests/mlp_tests.c (`test_golden_bits`).
- **The app**: src/appllmcpu/app.h and app.c (`app_state_close`); host.h and host.c; platform.h and platform.c
  (`app_map_file`); download.c (`app_transfer_run`); models.c; chat.c.
- **The example**: examples/fashion_mnist/main.c; tests/fashion_mnist_data.cmake and fashion_mnist_smoke.cmake.
