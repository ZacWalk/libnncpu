# libnncpu

[![CI](https://github.com/ZacWalk/libnncpu/actions/workflows/ci.yml/badge.svg)](https://github.com/ZacWalk/libnncpu/actions/workflows/ci.yml)

My libraries for AI on an ordinary CPU, in C++23 behind plain-C APIs, with no
dependencies and no GPU:

- **llmcpu** runs large language models - Gemma, Llama and Qwen, from GGUF
  files - on an x86-64 processor with AVX2, through machine code it
  JIT-compiles for each matrix shape. A static library, `libllmcpu`, and a
  command-line app, `llmcpu`, that chats, translates and embeds text offline.
- **mlp** is a multilayer perceptron in binary32, trained by gradient descent
  with momentum or by Adam, that gives the same bits from every compiler on
  every platform, with checkpoints that resume training exactly.

Both build on Windows x64 with MSVC and on Linux x64 with GCC; mlp is plain C++23
and needs no particular processor.

## llmcpu

![llmcpu prompt demo](ncc-prompt.gif)

Writing each token means reading every weight of the model once, so speed is
set mostly by memory bandwidth: llmcpu shrinks the weights to 8 or 4 bits as it
loads them and streams them through kernels generated for the processor's
vector instructions. On a desktop PC a 1B model writes 23-45 tokens a second, a
4B model 6-12. It needs an x86-64 CPU with AVX2 and FMA (Intel Haswell or AMD
Excavator and later) and, for a model, under 1 GB of memory for a small one and
2-4 GB for a capable 4B one. A Rust port, [nncpu](https://github.com/ZacWalk/nncpu),
runs the same models with the same in-memory layouts.

```powershell
.\dd.ps1 run                          # build Release; offers to download a model, then chats
.\dd.ps1 run -m gemma-4-e2b-q4km -p "Why is the sky blue?"
.\dd.ps1 download gemma-3-1b-q6k      # llmcpu --download: a model from the catalogue
```

`./dd run` and `./dd download` do the same on Linux; the app itself is
`exe/llmcpu` (`llmcpu-d` in Debug). From your own program:

```c
#include "llmcpu.h"

llmcpu_model* model = NULL;
llmcpu_model_load("models/gemma-3-1b-it-Q6_K.gguf", NULL, &model);
llmcpu_session* chat = NULL;
llmcpu_session_create(model, NULL, &chat);
llmcpu_generate_params gen = llmcpu_generate_default_params();
gen.on_text = print_text;                     /* streamed as it is written */
llmcpu_session_chat(chat, "Why is the sky blue?", &gen, NULL);
llmcpu_session_free(chat);
llmcpu_model_free(model);
```

[docs/llmcpu.md](docs/llmcpu.md) covers choosing a model, the app's options,
the C API and its rules, speed, limitations and troubleshooting;
[examples/](examples) has three complete C programs.

## mlp

```c
#include "mlp.h"

const int layers[] = {4, 64, 64, 3};
mlp_config config = mlp_default_config();     /* ReLU hidden, linear out, Adam */
config.layers = layers;
config.layer_count = 4;
config.seed = 42;
mlp_model* model = NULL;
mlp_create(&config, &model);

mlp_forward(model, inputs, samples, outputs);
mlp_backward(model, output_gradients, samples);   /* dLoss/doutput per sample */
mlp_step(model);                                  /* with their mean */
mlp_save(model, "weights.bin");
mlp_destroy(model);
```

[price-app](https://github.com/ZacWalk/price-app)'s DQN agent learns with it.
[examples/fashion_mnist](examples/fashion_mnist) classifies Fashion-MNIST:
`.\dd.ps1 example` (or `./dd example`) fetches the dataset with
[tools/fetch_fashion_mnist.py](tools/fetch_fashion_mnist.py), which needs
Python 3, then trains `784 -> 100 -> 50 -> 10` for 30 epochs - about 40 s on
one core - and scores about 8,900 of the 10,000 test pictures.
[docs/mlp.md](docs/mlp.md) has the API's rules, the numerics, the checkpoint
format and the experiments behind the example.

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

The CRT is the consumer's choice. `cmake --install` installs both headers,
both libraries and `llmcpu` and `mlp` packages for `find_package`.

## Building and testing

MSVC on Windows (Visual Studio 2022 or later) and GCC 11+ on Linux, with CMake
3.21+ and Ninja. The `dd` wrappers - `.\dd.ps1` on Windows, in Windows
PowerShell 5.1 or PowerShell 7, and `./dd` on Linux - drive CMake and CTest
through [CMakePresets.json](CMakePresets.json):

```pwsh
.\dd.ps1 build            # Debug and Release, into build\x64-windows (./dd build: build/x64-linux)
.\dd.ps1 test             # llmcpu's self-tests, mlp's tests and the example's checks, in both
.\dd.ps1 fmt              # clang-format over src, examples and tests (on the PATH)
```

The tests need no model, no dataset and no network. `llmcpu --test` runs
llmcpu's directly. `dd help` lists every command.

## Documentation

- [docs/llmcpu.md](docs/llmcpu.md) - using llmcpu: models, the app, the C API, speed.
- [docs/design.md](docs/design.md) - how llmcpu works: data layouts, the JIT and its ABI,
  threading, the forward pass, the profiler.
- [docs/models.md](docs/models.md) - every model run end to end, measured.
- [docs/mlp.md](docs/mlp.md) - mlp's design, numerics, checkpoints and example.
- [AGENTS.md](AGENTS.md) - rules for contributors and coding agents.

## Licence

MIT; see [LICENSE](LICENSE).
