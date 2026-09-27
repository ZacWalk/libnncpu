# libnncpu

[![CI][ci-badge]][ci]

[ci-badge]: https://github.com/ZacWalk/libnncpu/actions/workflows/ci.yml/badge.svg
[ci]: https://github.com/ZacWalk/libnncpu/actions/workflows/ci.yml

My libraries for AI on an ordinary CPU, in C17 on the workspace's shared
[dd.h](include/dd.h), with no dependencies and no GPU. They make no system call
and have no allocator of their own: the application passes the memory, the
threads and, for llmcpu, the executable memory they use.

- **llmcpu** runs large language models - Gemma, Llama and Qwen, from GGUF
  files - on an x86-64 processor with AVX2, FMA and F16C. It is a static library,
  `libllmcpu`, and a command-line app, `llmcpu`, that chats, translates and
  embeds text offline: C17 too, on libdesktop's `sys` and `web`, which give it
  its files, threads, executable memory and downloads.
- **mlp** is a multilayer perceptron in binary32, trained by gradient descent
  with momentum or by Adam, with checkpoints that resume training exactly on
  the same build. ReLU and linear networks are bit-reproducible across the
  supported builds; sigmoid and tanh depend on the platform's math library.

Both build on Windows x64 with MSVC and on Linux x64 with GCC; mlp is plain C17
and needs no particular processor.

**Fresh checkout:** the libraries and C examples [build without the CLI](#build-without-the-cli).
The `llmcpu` app also builds [libdesktop](https://github.com/ZacWalk/libdesktop),
from a checkout beside this one or else from the commit
[pinned here](cmake/dd-dependencies.json), which CMake fetches.

## llmcpu

![llmcpu prompt demo](ncc-prompt.gif)

Writing each token means reading every weight of the model once, so speed is
set mostly by memory bandwidth: llmcpu shrinks the weights to 8 or 4 bits as it
loads them and multiplies them with integer AVX2 kernels. On a desktop PC a 1B
model writes 28-50 tokens a second and a 4B model 7-14. A mixture of experts
reads only part of itself for each token, so a 35B one writes about 12, in 22 GB
of memory. llmcpu needs an x86-64 CPU with AVX2, FMA and F16C (Intel Haswell or
AMD Excavator and later) and, for a model, under 1 GB of memory for a small one
and 2-4 GB for a capable 4B one ([measured](docs/models.md#measured-speed)).

```powershell
.\dd.ps1 run                          # build Release; offers to download a model, then chats
.\dd.ps1 run -m gemma-4-e2b-q4km -p "Why is the sky blue?"
.\dd.ps1 download gemma-3-1b-q6k      # llmcpu --download: a model from the catalogue
```

`./dd run` and `./dd download` do the same on Linux; the app itself is
`exe/llmcpu` (`llmcpu-d` in Debug). Catalogue downloads are resumable and
checked against a pinned SHA-256 before they are used. From your own
program (error checks left out; [examples/minimal.c](examples/minimal.c) has them):

```c
llmcpu_model_config mc = llmcpu_model_default_config();
mc.file = mapped_gguf;                   /* the GGUF file's bytes, mapped; they outlive the model */
mc.host = host;                          /* executable memory, a clock, a log: an llmcpu_host table */
mc.dispatch = pool;                      /* your threads, as a dd_dispatch; none: the calling thread */
llmcpu_model* model = NULL;
dd_arena scratch;
dd_arena_init_growable(&scratch, &alloc, 0);
dd_error error;
llmcpu_model_create(&mc, &alloc, &scratch, &model, &error);

llmcpu_session_config sc = llmcpu_session_default_config(model);
llmcpu_session* chat = NULL;
llmcpu_session_create(&sc, &alloc, &chat, &error);
llmcpu_generate_params gen = llmcpu_generate_default_params();
gen.on_text = print_text;                /* streamed as it is written */
llmcpu_session_chat(chat, dd_string_cstr("Why is the sky blue?"), &gen, &scratch, NULL, &error);
llmcpu_session_destroy(chat, &alloc);
llmcpu_model_destroy(model, &alloc);
dd_arena_free(&scratch);
```

[docs/llmcpu.md](docs/llmcpu.md) covers choosing a model, the app's options,
the C API and its rules, speed, limitations and troubleshooting;
[examples/](examples) has three complete C programs, with a host - mapped files,
executable memory, a clock and an allocator over malloc - of their own.

## mlp

```c
#include "mlp.h"

const int32_t widths[] = {4, 64, 64, 3};
mlp_config config = mlp_default_config();     /* ReLU hidden, linear out, Adam */
config.layers.p = widths;
config.layers.len = 4;
config.max_batch = 32;                        /* the most samples one call takes */
config.seed = 42;
mlp_model* model = NULL;
if (mlp_model_create(&config, &alloc, &model, &error) != DD_OK) return 1;

mlp_forward(model, inputs, outputs, &error);      /* views: rows of 4 in, of 3 out */
mlp_backward(model, output_gradients, &error);    /* dLoss/doutput per sample */
mlp_step(model, &error);                          /* with their mean */
/* mlp_save(model, bytes, &size, &error) writes the checkpoint into mlp_save_size(model) bytes,
 * which the caller stores. */
mlp_model_destroy(model, &alloc);
```

[price-app](../price-app/README.md)'s DQN agent learns with it.
[examples/fashion_mnist](examples/fashion_mnist) trains `784 -> 100 -> 50 -> 10`
on Fashion-MNIST for 30 epochs. `.\dd.ps1 example` (or `./dd example`) fetches
the data and runs it. Without libdesktop, use the
[standalone build](#build-without-the-cli), run
`python tools/fetch_fashion_mnist.py` with Python 3, then run
`build/standalone/fashion_mnist` (`.exe` on Windows) from the repository root.
[docs/design.md](docs/design.md#mlp) has mlp's configuration, its determinism
contract, the checkpoint format and the example's options.

## Using the libraries

Add libnncpu to a CMake project with `add_subdirectory` or `FetchContent` and
link `llmcpu::llmcpu`, `mlp::mlp` or both. Inside another project only the
libraries are built; `LIBNNCPU_LLM` and `LIBNNCPU_MLP` (both `ON`) leave
either out, and `option()` honours them as normal variables:

```cmake
set(LIBNNCPU_LLM OFF)   # mlp alone, on any platform
FetchContent_Declare(libnncpu GIT_REPOSITORY https://github.com/ZacWalk/libnncpu.git GIT_TAG <commit>)
FetchContent_MakeAvailable(libnncpu)
target_link_libraries(app PRIVATE mlp::mlp)
```

The CRT is the consumer's choice. `cmake --install` installs the enabled
libraries, their headers and `dd.h`, and their CMake packages for `find_package`.

## Building and testing

MSVC on Windows and GCC on Linux, with CMake 3.21+ and Ninja. The commands use
[CMakePresets.json](CMakePresets.json).

### Build without the CLI

From an x64 Visual Studio developer shell on Windows (use `linux-release`
instead of `windows-release` on Linux):

```sh
cmake --preset windows-release -B build/standalone -DLIBNNCPU_APPS=OFF -DBUILD_TESTING=OFF
cmake --build build/standalone
```

This builds both libraries and their examples with a C compiler alone, without
libdesktop. To include the tests, configure with `-DBUILD_TESTING=ON` and run
`ctest --test-dir build/standalone` after building; the public-header check,
`libnncpu_header_check`, also compiles each header as C++.

### Build the CLI with libdesktop

A checkout at `../libdesktop` is built in place of the pinned commit. On Linux, see the
[CLI requirements](docs/llmcpu.md#requirements) for its development packages.
The `dd` wrappers use the matching presets and build the CLI by default:

```pwsh
.\dd.ps1 build            # Debug and Release, into build\x64-windows (./dd build: build/x64-linux)
.\dd.ps1 test             # llmcpu's, the app's and mlp's suites and the example's checks, in both
.\dd.ps1 asan             # isolated sanitizer Debug build and CTest (./dd asan on Linux)
.\dd.ps1 fmt              # clang-format over src, examples and tests (on the PATH)
```

The sanitizer preset writes to `build/<platform>/asan`; its `llmcpu-d` stays
there instead of replacing `exe/llmcpu-d`. MSVC uses ASan, and GCC also enables
fatal UBSan. Extra arguments go to CTest. Every first-party C target builds
with [dd's warnings](../dd/docs/c.md#warnings) as errors (`dd_c_target`, in
[cmake/dd-c.cmake](cmake/dd-c.cmake)).

The tests are C, on [tests/dd_test.h](tests/dd_test.h): suites of cases, each
with an allocator that fails a leak. They need no model, no dataset and no
network - their GGUF files are built in memory, and the app's cases write
theirs into folders of their own in the build tree - and `llmcpu_tests`,
`llmcpu_app_tests` or `mlp_tests` with a pattern (`"llmcpu_kernel.*"`) runs a
part of them.

`dd help` lists every command.

## Documentation

- [docs/llmcpu.md](docs/llmcpu.md) - using llmcpu: models, the app, the C API, speed.
- [docs/design.md](docs/design.md) - how both libraries work: llmcpu's data, threads, JIT
  and forward pass; mlp's determinism, checkpoint and example.
- [docs/models.md](docs/models.md) - which models load, and how fast each runs.
- [AGENTS.md](AGENTS.md) - rules for contributors and coding agents.

## Licence

MIT; see [LICENSE](LICENSE).
