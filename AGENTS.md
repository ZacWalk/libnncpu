# libnncpu

Two C17 libraries for Windows and Linux x64: `llmcpu_` runs GGUF language models with int8 and JIT-compiled AVX2
kernels, and `mlp_` is a bit-reproducible multilayer perceptron. The `llmcpu` CLI uses libdesktop's sys and web.
[dd's docs](../dd/README.md) hold the shared workspace rules.

## Commands

Run from the repository root: `.\dd.ps1 <command>` in PowerShell on Windows, `./dd <command>` on Linux.

| Task | Command |
| --- | --- |
| Build | `.\dd.ps1 build` (Debug and Release), `.\dd.ps1 debug` or `.\dd.ps1 release` |
| Test, headless | `.\dd.ps1 test-debug`, `.\dd.ps1 test-release`, or `.\dd.ps1 test` (both) |
| One suite | `.\dd.ps1 test-debug -R mlp-training` (arguments pass to `ctest --preset windows-debug`) |
| One case, after a Debug build | `.\build\x64-windows\debug\mlp_tests.exe "mlp_training.golden_bits"` (`--list` lists cases) |
| Sanitizers | `.\dd.ps1 asan`, a Debug build of its own in `build\x64-windows\asan` |
| Format | `.\dd.ps1 fmt`, with `clang-format` on `PATH` |
| Chat | `.\dd.ps1 run -m FILE` (or a name from the catalogue); builds Release, runs `exe\llmcpu.exe` |
| One answer, timed | `.\dd.ps1 run -m FILE -p TEXT --perf` |
| Download a model | `.\dd.ps1 download [NAME] [-y]` |
| Train the mlp example | `.\dd.ps1 example [options]`: fetches Fashion-MNIST into `data\`, then runs `fashion_mnist` |
| Remove this system's builds | `.\dd.ps1 clean` |
| MSVC in this shell (Windows) | `.\dd.ps1 env` |

Run the app suites through CTest: it gives each a working directory under the build's `test-temp`.

## Layout

- `src/libllmcpu/llmcpu.h` and `src/libmlp/mlp.h` are public; `mlp_model.h` owns the internal packed layout.
- `src/appllmcpu/main.c` is the CLI entry point; the CLI and `llmcpu_app_tests` both link `llmcpu_app`.
  `devtools.c` uses libllmcpu internals and `model_catalog.c` holds the download sizes and SHA-256 hashes.
- `tests/llmcpu_test_support.c` builds GGUF fixtures in memory; the platform test hosts supply executable memory,
  a clock and threads. The `examples/` hosts support the public-API examples.

## Rules

- **Keep AVX2 behind the gate:** `baseline.c` checks AVX2, FMA and F16C before model sizing, init or creation; code
  without a model or session must run on any x86-64 ([CPU gate](docs/design.md#the-cpu-gate)).
- **List new sources in CMakeLists.txt** in the portable or AVX2 list; no fast-math (changes reduction order)
  or `/GL` (can inline AVX2 into the baseline).
- **Keep platform code fenced:** `_win.c` and `_posix.c` own platform, CPU and atomic seams; `nn_ops_avx2.c`,
  `jit_*.c` and `emitter_*.c` own intrinsics and emission ([fenced files](../dd/docs/c.md#the-operating-system-and-fenced-files)).
- **Keep the JIT ABI and arithmetic:** kernels use Win64 even on Linux (the SysV shim is in `emitter_x64_posix.c`),
  end with `vzeroupper`, and preserve emitted and intrinsic instruction order ([JIT](docs/design.md#the-jit)).
- **Keep dispatch deterministic:** `llmcpu_run` gives each task its own writes; merge in serial order, with no
  library locks and only the session cancel atomic ([threads](docs/design.md#threads)).
- **Keep GGUF bytes read-only and alive** for the model and its sessions; some weights and names are views
  into the caller's file ([weights](docs/design.md#weights)).
- **Keep mlp bit-reproducible:** fixed-order binary32 without contraction (`/fp:precise`, `-ffp-contract=off`);
  a change to `mlp_training.golden_bits` also renames price-app's `PA_DQN_NUMERICS` in the same step
  ([determinism](docs/design.md#determinism)).
- **Version checkpoint layout changes** with `MLP_CHECKPOINT_VERSION` in `checkpoint.c`
  ([checkpoint](docs/design.md#the-checkpoint)).
- **Keep CLI options in `cli.c`:** update `app_value_options` or `app_flag_options`, `app_parse_options` and `app_print_usage`.
- **Keep the diagram current:** if a file, layer or flow it draws changes, update and rerun `docs/llmcpu-diagram.py`.

## Boundaries

- **Always:** give new allocations a refusal sweep, as `llmcpu_model.model_refuse_each` and
  `mlp_model.refuse_each_allocation` do ([testing.md](../dd/docs/testing.md#allocation)); test with a real dispatch and
  a scrambled one (`llmcpu_test_threads`, `llmcpu_test_scrambled`).
- **Ask first:** changing `llmcpu.h` or `mlp.h`, a target, option or preset, the checkpoint format, the golden hashes,
  the model catalogue, or the libdesktop pin. Adding a `llmcpu_host` callback is a public API change.
- **Never:** call the OS or C allocator from a library; use the caller's block, arena or `dd_allocator`, and ask
  `llmcpu_host` for executable memory, clock and logging. The CLI uses sys's heap (`app.h`).
- **Never:** write to code after `llmcpu_jit_seal`; `prepare_kernels` builds it at model load and only `jit_fn_at` casts it to code.
- **Never:** load real models or datasets or use the network in tests; build GGUF fixtures or generate the dataset.
- **Never:** edit [vendored dd files](../dd/docs/dd-h.md#changing-it), including `include/dd.h` and `tests/dd_test.h`.

## Before finishing

1. Build warning-free: `.\dd.ps1 build`.
2. Test what the change touches: `.\dd.ps1 test-debug -R <test>`; then `.\dd.ps1 test`, `.\dd.ps1 asan`
   and, on Linux or in WSL, `./dd asan`.
3. Format with `.\dd.ps1 fmt`; rebuild and retest if it changes sources.
4. `dd-h` and `alloc-sites` run with CTest. Analyze the Debug build: `pwsh -File ..\tools\analyze.ps1 -Project libnncpu`.
5. After kernel or forward-pass changes, compare `--perf` before and after on a real model; after mlp changes,
   build and test [price-app](../dd/docs/workspace.md#what-depends-on-what).
6. Report commands, failures and unchecked platforms; CI runs `test-release` on Windows and Ubuntu,
   never Debug or the sanitizers.

## Documents

| Read | When |
| --- | --- |
| [docs/design.md](docs/design.md) | before changing memory layout, the JIT, threads or mlp numerics |
| [docs/llmcpu.md](docs/llmcpu.md) | before changing the app's options or the library's calls |
| [docs/models.md](docs/models.md) | before changing which models load, or the catalogue |
| [../dd/docs/memory.md](../dd/docs/memory.md) | before allocating or handing memory to another thread |
| [../dd/docs/threads.md](../dd/docs/threads.md) | before splitting work over threads |
| [../dd/docs/c.md](../dd/docs/c.md) | before writing C: names, errors, checks, fenced files |
| [../dd/docs/testing.md](../dd/docs/testing.md) | before writing a test |
| [../dd/docs/build.md](../dd/docs/build.md) | before changing CMake, flags or checks; how to analyze a build |
