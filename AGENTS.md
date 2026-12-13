# libnncpu — agent instructions

[README.md](README.md): what the two libraries are and how to build, test and
use them. Read the design document for the library you change first:
[docs/design.md](docs/design.md) is the single source of truth for how llmcpu
works - layering, dtypes and the Q8_0 split layout, the JIT and its ABI,
threading, the forward pass, the profiler - and [docs/mlp.md](docs/mlp.md) for
mlp's API rules, numerics and checkpoint format. This file covers only the
rules for *changing* the code. When behaviour changes, update the design
document; the README and this file link to it rather than restating it. When
you add, remove or repurpose an llmcpu source file or change a flow, also
update `docs/llmcpu-diagram.py` and re-run it to redraw `llmcpu-diagram.png`.

## Non-negotiables

- **Two libraries, plain-C APIs.** `src/libllmcpu/llmcpu.h` and
  `src/libmlp/mlp.h` are the whole public surface; every other header is
  internal. Target names (`libllmcpu`/`llmcpu::llmcpu`, `mlp`/`mlp::mlp`),
  function names and signatures do not change without an explicit ask:
  price-app links `mlp` and records its numerics. Additions are fine.
- **Libraries alone inside another project.** When libnncpu is not the
  top-level project it builds `libllmcpu` and `mlp` and nothing else - no app,
  examples or tests - and `LIBNNCPU_LLM` / `LIBNNCPU_MLP` leave either out.
  Never set `CMAKE_MSVC_RUNTIME_LIBRARY`: the CRT is the consumer's choice.
- **No dependencies.** MSVC and the Windows SDK, or GCC and libstdc++; nothing
  else without an explicit ask. Data and models are fetched, never committed:
  `tools/fetch_fashion_mnist.py` pins Fashion-MNIST by SHA-256, and models
  live in `models/` or `~/models`.
- **llmcpu: x86-64 with AVX2 + FMA.** No AVX-512 intrinsics or codegen. Detect
  AVX2/FMA at startup and refuse to run on older CPUs.
- **mlp: the same bits everywhere.** Scalar binary32 in one fixed order; no
  fused multiply-add (`/fp:precise`, `-ffp-contract=off -fno-fast-math` on its
  sources), no reassociation, no SIMD intrinsics. A change that moves the
  `golden_bits` hashes in `tests/mlp_tests.cpp` changes what price-app's
  recorded runs reproduce (`cmlp-f32-scalar-he-splitmix64-v1`): don't, unless
  asked, and then say so in docs/mlp.md.
- **mlp's checkpoints.** Version 1, `CMLP`, is read exactly as written or
  refused; a layout change is a new version with its own reader. Saves stay
  atomic (new file, flush, one-step replace), loads stay transactional.

## Layout

| Path | Holds |
|---|---|
| `src/libllmcpu/` | libllmcpu: model and runtime, tokenizer and sessions, GGUF, kernels, JIT, OS layer (`sys_*.cpp`); `llmcpu.h` is its API |
| `src/appllmcpu/` | `llmcpu`, the app: CLI, chat and translation, embeddings, model picker and downloader, UI, and every llmcpu test (`tests.cpp`) |
| `src/libmlp/` | mlp: `mlp.h` the API, `mlp.cpp` its checks, `network.cpp` the arithmetic, `checkpoint.cpp` the file, `system.cpp` the OS (entropy, durable files) |
| `examples/*.c` | Plain-C consumers of llmcpu.h: `minimal.c`, `embed.c`, `function_call.c` |
| `examples/fashion_mnist/` | The Fashion-MNIST classifier on mlp, and a PyTorch baseline |
| `tests/` | `mlp_tests.cpp`, and the example's CTest checks with the small dataset CMake generates |
| `tools/fetch_fashion_mnist.py` | Fashion-MNIST's IDX files, checked, to `data/*.csv` |
| `docs/` | `design.md` and `llmcpu.md` (llmcpu), `models.md` (measurements), `mlp.md`; `llmcpu-diagram.py` draws `llmcpu-diagram.png`, `llmcpu-demo.py` records `ncc-prompt.gif` |
| `cmake/` | Package config templates, `dependencies.cmake` and its (empty) pin manifest |
| `exe/`, `build/`, `models/`, `data/`, `tmp/` | The app's binaries (`llmcpu`, `llmcpu-d`), build trees, model files, the fetched dataset, scratch: none in Git |

**OS isolation:** no `windows.h`, `<intrin.h>`, `<sys/mman.h>`, `<unistd.h>`
etc. outside `src/libllmcpu/sys_win.cpp` / `sys_linux.cpp` and
`src/libmlp/system.cpp`. New OS functionality for llmcpu goes through a `sys_*`
function declared in `sys.h` and implemented in both backends.

**Source lists are explicit:** a new `.cpp` does nothing until it is listed in
`CMakeLists.txt`.

## llmcpu

### CLI conventions

The executable is one mode-dispatched app. Bare `llmcpu` searches `./models`,
`$HOME/.lmstudio/models` and `$HOME/models`; it uses the only model found or
asks the user to choose when there are several. If none are found, it offers
the download catalogue and confirms before downloading. `-m` accepts either a
GGUF path or a catalogue name. Downloads use `./models` when it exists, else
`$HOME/models` (or `./models` when no home directory is available). `-y` /
`--yes` skips the download confirmation.

Q8_0 is the default in-memory weight format. `--bf16` preserves BF16 values
where possible, and `--q4` selects the lower-quality smaller layout.
Sampling defaults to temperature 0.7, top-k 40, top-p 0.95 and min-p 0.05;
temperature zero selects greedy decoding. `-n` defaults to zero (generate
until end-of-turn or context full).

- `llmcpu --download [NAME]` — choose from the catalogue
  (`src/appllmcpu/model_catalog.def`) or download a named entry; `dd download`
  runs it.
- `llmcpu --list-models` — list discovered local GGUF files.
- `llmcpu --test` — run all self-tests; tests live in `src/appllmcpu/tests.cpp`.
- `--translate FROM:TO` — translate each message (TranslateGemma's prompt; any
  chat model). `/translate` switches it in the REPL.
- `--task NAME`, `--dim N` — for text-embedding models, which `run_chat` hands
  to `src/appllmcpu/embed.cpp`.
- `--draft FILE`, `--no-draft`, `--draft-n N` — the MTP drafter. A Gemma 4
  model looks for `mtp-<model>*.gguf` on its own; an automatically found
  drafter that does not fit is dropped with a note, a `--draft` one is an
  error.
- `--kv-f32` — keep the K/V cache in F32 rather than the default BF16
  (`llmcpu_session_params.kv_type`).
- `--think` — let a model with a thinking mode (Gemma 4; Qwen 3, 3.5, 3.6,
  3.8) reason before it answers (`llmcpu_session_params.thinking`). The app
  shows the reasoning dimmed on stderr, so stdout carries only the answer.
- Diagnostic modes are declared in `src/appllmcpu/cli.cpp`; update its parser
  and help text together when adding a CLI option.
- On Windows, the app converts argv and file paths through the platform layer;
  paths exposed by the C API are UTF-8.

Quantization belongs to `libllmcpu`'s model loader. Callers select a
`llmcpu_weight_format` in `llmcpu_model_params`; no app code should add a separate
quantization pass.

The app's REPL is implemented in `src/appllmcpu/chat.cpp`. The console,
interrupt, and download code is native, so it lives in
`src/libllmcpu/sys_win.cpp` / `sys_linux.cpp`; `src/appllmcpu/platform.cpp`
adapts it to the app's interrupt scopes and progress callbacks.
Chat templates — including FunctionGemma's developer turn,
TranslateGemma's prompt and each family's thinking switch — are applied by
`libllmcpu` based on the vocabulary, not by CLI code; so is the split of a
reply into its reasoning (`on_thinking`) and its answer (`on_text`), which
must never carry reasoning. Keep the C API's one-session/one-driving-thread
contract and its UTF-8 callback guarantee intact. Drafters (`mtp-*`) are
catalogue entries but stay out of the first-run menu: they cannot run on
their own.

### Tests (`src/appllmcpu/tests.cpp`)

- Single translation unit. No framework. Plain functions returning `bool`, collected in a static array, run sequentially.
- Each test prints `[PASS]` / `[FAIL] reason` with a stable name. Final line: `llmcpu: N passed, M failed`. Exit code = number of failures. CTest runs it as `llmcpu-selftest`, with the temporary directory inside the build tree.
- Cover both app-level helpers and JIT/SIMD primitives (allocator, emitter encodings, dot/gemv numerical equivalence to a scalar reference, gelu/softmax/layernorm/rmsnorm/swiglu/rope/softcap, bf16-W and Q8_0-W gemv, three-token batch gemvs bit-identical to single-vector ones, Q8_0/legacy/K-quant dequant, both embedding-row lookups, MoE top-k, attention spans, blocked attention with F32/BF16 K/V, sliding-window rings and parallel decode attention, embedding pooling, the tokenizer's user-defined tokens, pre-tokenizer splits and chat-format detection, chat turns with thinking on and off and the split of a reply into reasoning and answer, the Gated DeltaNet kernels, and a synthetic Qwen3.5 model's batching and recurrent-state handling).
- JIT numerical tests compare against a scalar reference within a relative tolerance (start at `1e-4`); FMA rounding will differ from naive scalar order — that is expected, not a bug.
- Tests must not require model files. Generate synthetic inputs (a tiny GGUF in the temp directory, removed afterwards, is fine).

Current test count: **63 tests, all passing**.

### Design invariants worth restating

These are the ones most easily broken by a well-meaning change. The reasoning
behind each lives in [docs/design.md](docs/design.md).

- **No computation graph.** Call kernels directly from `src/libllmcpu/model.cpp`.
- **`vzeroupper` before every `ret`** in emitted code. Non-negotiable.
- **Kernels assume the Win64 ABI**; every builder starts with
  `emit_win64_arg_shuffle(n_int_args)` so Linux works with the same encoders.
- **Decode is DRAM-bandwidth bound, against a *measured* roof.** This
  machine tops out near 28 GB/s and reaches 25.3 GB/s on a **single**
  thread, so threads are there to cover dequantisation, not to accumulate
  bandwidth. A kernel that needs many threads to approach the roof has a
  kernel problem. Check `--perf` before and after, and compare GB/s per
  phase.
- **Benchmark by interleaving the two binaries run-by-run, with an
  untouched control** (`--bf16` shares no kernel with Q8_0/Q4). Session-to-
  session variance is ~20%, which is bigger than most wins worth having;
  measuring all of A then all of B will invent results.
- **Every gemv kernel uses 4 independent FMA accumulators.** One
  accumulator chains four 4-cycle FMAs per block and caps a thread at
  ~5 GB/s. To afford the registers, x is a memory operand on the FMA and
  Q4 isolates low nibbles with a `vpslld 28`/`vpsrld 28` pair rather than
  holding a `0x0F` mask. Kernels needing `ymm8`–`ymm15` use the `g_*`
  encoders and save `xmm6`–`xmm15` (Win64 callee-saved).
- **Block metadata (Q8_0 / Q4 scales and biases) is BF16, never FP16.** A
  block scale can be arbitrarily small; FP16 would flush it to subnormal.
  BF16 also decodes with `vpbroadcastw` + `vpslld 16`, needing no F16C.
- **Query heads sharing a KV head are processed together** so the K/V cache
  is walked once per KV head, not once per query head.
- **Prefill is compute-bound** — the opposite regime, since a batch of 16
  tokens shares each weight pass. Do not assume a change helps both.
- **`layer_forward` is one code path for decode and prefill** (`n_tok` 1 or
  16), for embedding models (bidirectional, the whole sequence as one batch)
  and for MTP drafters (queries over the target's cache via `kv_ext`). Do
  not fork it; a batched copy will drift.
- **Attention spans come only from `model_attn_span`.** Causal, sliding,
  bidirectional and drafter spans are all one function, tested on its own.
- **MTP must not change the output.** Verification samples the target's own
  token at every position from logits computed with the same bits as plain
  decoding, so with Q8_0/Q4 weights greedy and seeded output are
  identical with or without a drafter. Check that after any change to the
  session loop, the batched lm_head, the batch gemv kernels or attention.
- **A batch row gives the bits decoding gives.** The `_3tok` prefill
  kernels follow their 1-row kernel's operation order exactly, and
  attention works in 256-key blocks aligned to absolute positions, merged
  in order, whichever thread or path runs them. A "faster" reduction order
  in either breaks MTP; keep the `memcmp` tests. For the same reason
  libllmcpu is built without fast-math, which licenses the compiler to
  reorder reductions.
- **Moving `cur_pos` back goes through `model_kv_rewind`.** A sliding
  layer's buffer is a ring of `round_up(window + n_batch, 256)` rows, so
  keys more than `max_rewind` behind `kv_written` are gone; when the
  rewind is refused, start again from 0.
- **A recurrent state is restored, never cut back.** Gated DeltaNet layers
  (Qwen3.5) keep a state that sums up the whole history, so it describes
  exactly `cur_pos` tokens: `model_forward` at position 0 clears it, and
  anything that moves `cur_pos` back must restore a saved copy
  (`model_state_restore`) or start again from 0, never just lower `cur_pos`
  or re-evaluate a token the state has already taken in.
- **Forward scratch lives in the session cache** and is sized once by
  `model_kv_init`; preserve the no-reallocation hot path after setup.
- **`llmcpu_gemv_pool` thread count is capped at `MAX_THREADS`** because dispatch
  and the argmax reduction index fixed-size stack arrays by thread id.
- **Packed weights are decoded exactly once, at load**, straight into the
  target layout — never via an intermediate whole-tensor BF16 or F32 image.
- **`src/libllmcpu/baseline.cpp` is built without AVX flags** and holds the CPU
  check plus every public function that needs no model, so an old CPU gets
  `LLMCPU_ERR_UNSUPPORTED_CPU` rather than a crash. Keep templates, standard
  containers and other headers' inline functions out of it (the linker may
  keep their AVX-compiled copies), and keep `/GL` off libllmcpu.

### Runtime (`src/libllmcpu/runtime.cpp` / `runtime.h`)

The assert handler, dtype table, tensor descriptors and sizes, timers, and the
`--perf` phase profiler. Nothing else: errors and logging live in
`baseline.cpp`, which must run before the CPU check. The Q8_0 split layout, the
load-time decode path and the `token_embd` handling are described in
[docs/design.md §3](docs/design.md#3-data-types).

Model-owned tensor descriptors live in `llmcpu_model::tensors`; their weight
bytes live in the GGUF mapping or in model-owned decode buffers. Preserve that
ownership split.

### JIT design rules

Full detail (kernel list, encodings, W^X pool, cache) is in
[docs/design.md §4](docs/design.md#4-the-jit). The rules for changing it:

- **ABI:** kernels assume Windows x64 (int args in RCX, RDX, R8, R9). Every builder calls `x64_emitter::emit_win64_arg_shuffle(n_int_args)` as its first instruction — a no-op on Windows, the SysV→Win64 moves on Linux. Document register usage at the top of each builder. Preserve every nonvolatile GPR and the low 128 bits of XMM6–XMM15 if used. Kernels make no calls, so outgoing shadow space is not needed.
- **`vzeroupper` before every `ret`.** Non-negotiable.
- **No third-party JIT libs.** Hand-rolled encoders only.
- **Specialization:** bake shape constants as 32-bit immediates. Use 4-accumulator FMA unrolling whenever `cols % 32 == 0` to break the FMA latency chain.
- **Fallback:** anything off the JIT fast path runs through the scalar tail in the corresponding `nn_ops.cpp` wrapper. Keep that tail correct — it is what the tests compare against.
- Add a numerical test against a scalar reference for every new kernel.

### Before claiming a performance win

Decode is DRAM-bandwidth bound (see
[docs/design.md §7](docs/design.md#7-profiler)). Run `--perf` before and
after and compare the effective GB/s per phase, not just wall time. A change
that removes instructions without removing bytes read will measure as noise.

## mlp

- **mlp.h owns the contract**; docs/mlp.md explains it. Keep the two in step,
  and keep price-app's uses working: its adapter (`src/mlp_adapter.cpp`) and
  `tests/network.cpp` must still print `network checks passed` against a
  changed mlp. Build them against your tree before claiming a change is safe.
- **Every failure is a status, nothing throws across the API**, and a failed
  call leaves the caller's model and `*model` out-parameters as they were.
- **Backward sums, step means.** `mlp_backward` adds per-sample gradients;
  `mlp_step` divides by every sample since the last step, clips the mean's
  global L2 norm, then applies the optimizer. Adam's bias corrections are
  running products saved in the checkpoint.
- **Tests (`tests/mlp_tests.cpp`)** go through the C API alone, with synthetic
  networks: finite differences, hand-worked optimizer steps, clipping, the
  batch mean, checkpoints and their corruption, seeds and the golden bits.
  Each prints `[PASS]` / `[FAIL] name : reason`; the final line is
  `mlp: N passed, M failed`. Checkpoints go in the scratch folder CTest gives
  it, removed at the end.
- **The example** keeps printing `[EPOCH ...]` and
  `[EVALUATION] [LOSS x] [ACCURACY c out of n]`: its CTest checks read them.
  Its defaults come from docs/mlp.md §9; read that before tuning, and judge a
  gain over several `--seed` values - a single run varies by about ±65.

## Verifying a change

```pwsh
.\dd.ps1 test               # Debug and Release: llmcpu, mlp and the example's checks (./dd test on Linux)
.\dd.ps1 test-debug -R mlp  # extra arguments go to ctest
.\exe\llmcpu-d.exe --test   # llmcpu's tests alone, with their names
```

Done means both configurations pass on Windows with no warning at MSVC's
`/W4`, and `./dd test` passes with no warning from GCC's `-Wall -Wextra` (in
WSL: `wsl -d Ubuntu --cd /mnt/c/code/apps/libnncpu -- ./dd test`). Read the
test counts, not just the exit code. With a Debug build present, run the
Clang Static Analyzer and clang-tidy from the workspace folder:

```pwsh
pwsh -NoProfile -File tools\analyze.ps1 -Project libnncpu -ClangTidy <clang-tidy.exe>
pwsh -NoProfile -File tools\analyze.ps1 -Project libnncpu -ClangTidy <clang-tidy.exe> -Tidy
```

Both must report 0 diagnostics; fix the code, or for a genuine false positive
add a narrow `// NOLINT(<check>)` with the reason. They read
[.csa.psd1](.csa.psd1) and every file in the working tree Git does not ignore,
committed or not.

Also: after changing a kernel, run `--perf` on a real model before and after,
interleaved; after changing mlp's numerics, retrain the example and update
docs/mlp.md §8.

## Style

- C++23, C17 for the C examples. Tabs, Allman braces, 120 columns:
  `.\dd.ps1 fmt` applies `.clang-format` (it needs clang-format on the PATH -
  Visual Studio ships one in `VC\Tools\Llvm\x64\bin`). `SortIncludes` is off;
  keep includes in their order.
- snake_case. A short comment atop every file says what it holds; comments
  only where the code needs explaining, saying why.
- **Asserts in llmcpu:** use `LLMCPU_ASSERT(expr)` from `runtime.h`. It prints `llmcpu: ASSERT failed: <expr> at <file>:<line>` to stderr and exits via `std::_Exit` — no modal message box. Plain `assert(...)` is acceptable inside the emitters for build-time invariants.
- Exceptions are allowed but not used in hot paths, and never cross a C API.
- Standard-library portability: explicitly include `<cstddef>` for `size_t`, `<cstring>` for `memcpy`/`memset`, `<cmath>` for math — don't rely on transitive includes that happen to work on MSVC.
- When concatenating C/C++ files on Windows, strip any 0x1A (Ctrl+Z) bytes — MSVC treats them as EOF in text mode.
