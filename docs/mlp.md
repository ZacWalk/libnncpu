# mlp — design

mlp is a multilayer perceptron in C++ behind a plain-C API,
[src/libmlp/mlp.h](../src/libmlp/mlp.h): fully connected layers of ReLU, tanh,
sigmoid or linear units, trained by mini-batch gradient descent with momentum
or by Adam, in scalar binary32 that gives the same bits from every compiler on
every platform. It needs nothing but the C++ standard library, and BCrypt on
Windows for a random seed. [price-app](https://github.com/ZacWalk/price-app)'s
DQN agent learns with it, and [examples/fashion_mnist](../examples/fashion_mnist)
classifies Fashion-MNIST with it.

This document is mlp's design: the API's rules, the network, the numerics, the
checkpoint file, the example, and the experiments behind the example's
defaults. mlp.h owns the exact contract of every function; this explains why
it is so.

---

## 1. Goals and non-goals

| | |
|---|---|
| **Goal** | A readable multilayer perceptron that a C or C++ program trains in a few calls |
| **Goal** | The same bits everywhere: a seed and a sequence of calls give one result, from any build, on any platform |
| **Goal** | Checkpoints that resume training exactly, and that a reader refuses rather than misreads |
| **Goal** | No dependencies, and fast enough to iterate on: the example's 30 epochs over 60,000 pictures take about 40 s on one core |
| **Non-goal** | Convolutions, GPU offload, threads, half precision, automatic differentiation of arbitrary graphs |
| **Non-goal** | SIMD intrinsics: the arithmetic is scalar, written so a compiler vectorises it without changing a rounding |

---

## 2. Using it

From CMake, add libnncpu and link `mlp::mlp`. A consumer that wants mlp alone
turns llmcpu off first; nothing else of libnncpu - the llmcpu app, the
examples, the tests - is built inside another project:

```cmake
set(LIBNNCPU_LLM OFF)   # option() honours a normal variable (CMP0077)
FetchContent_Declare(libnncpu GIT_REPOSITORY https://github.com/ZacWalk/libnncpu.git GIT_TAG <commit>)
FetchContent_MakeAvailable(libnncpu)
target_link_libraries(app PRIVATE mlp::mlp)   # mlp.h; links bcrypt on Windows
```

A dd consumer declares libnncpu in its `cmake/dd-dependencies.json` with
`"sibling": "../libnncpu"`, and sets `LIBNNCPU_LLM` before
`dd_load_dependencies`. `cmake --install` installs `mlp.h`, the library and an
`mlp` package for `find_package(mlp CONFIG)`.

```c
#include "mlp.h"

const int layers[] = {4, 64, 64, 3};
mlp_config config = mlp_default_config();       /* ReLU hidden, linear out, Adam */
config.layers = layers;
config.layer_count = 4;
config.gradient_clip = 10.0f;
config.seed = 42;
mlp_model* model = NULL;
if (mlp_create(&config, &model) != MLP_OK) return 1;

for (each batch)
{
	mlp_forward(model, inputs, samples, outputs); /* samples rows of 4 in, 3 out */
	/* gradients[k] = dLoss/doutputs[k], for every output of every sample */
	mlp_backward(model, gradients, samples);
	mlp_step(model);
}
mlp_save(model, "weights.bin");
mlp_destroy(model);
```

The rules:

- **Every call that can fail answers an `mlp_status`**, and
  `mlp_status_string()` names it. Nothing is thrown across the API. A failed
  `mlp_create` or `mlp_load` leaves `*model` as it was.
- **A model is used from one thread at a time.** Separate models are
  independent; there is no global state but the source of temporary file names.
- **Paths are UTF-8**, on Windows too.
- **The parameters are open.** `mlp_parameters` and `mlp_set_parameters` read
  and replace every weight and bias, and `mlp_gradients` reads the pending
  gradients, in the order [§3](#parameters) gives.

---

## 3. The network

### Layers and activations

`layers` lists the widths, inputs first and outputs last; every layer after
the first is fully connected to the one before it, with a bias per unit.
`hidden_activation` applies to every layer between the first and the last,
`output_activation` to the last:

| Activation | Output | Slope, from the output `a` |
|---|---|---|
| `MLP_LINEAR` | `z` | 1 |
| `MLP_RELU` | `z > 0 ? z : 0` | `a > 0 ? 1 : 0` |
| `MLP_TANH` | `tanh(z)` | `1 - a²` |
| `MLP_SIGMOID` | `1 / (1 + e^-z)`, or `e^z / (1 + e^z)` below 0 so `exp` never overflows | `a (1 - a)` |

There is no softmax: a classifier keeps linear outputs and applies its own
softmax and loss, whose gradient with respect to the logits it passes to
`mlp_backward` - for softmax and cross-entropy that is simply the
probabilities minus the one-hot label, as [the example](#6-the-fashion-mnist-example)
does.

### Parameters

All of a model's parameters live in one array, one layer after another. A
layer's weights come first, **by input**: every weight from input 0 (one per
output), then every weight from input 1, and so on - then its biases.
Gradients and the optimizer's state share the layout, so an update walks
three or four arrays in lockstep, and `mlp_parameters` hands the array out as
it is. A layer of `in` inputs and `out` outputs holds `(in + 1) × out`
parameters.

Input-major order makes the forward pass a sum of rows: each input adds
`x[i] × W[i][·]` to every output at once, a loop a compiler vectorises
without reordering any output's sum (see [§5](#5-numerics)).

### Initial weights

From `splitmix64` (Vigna's: the state steps by `0x9e3779b97f4a7c15` and is
mixed), seeded with the configuration's `seed`, or with 64 bits from the
operating system - BCryptGenRandom on Windows, getrandom on Linux,
getentropy on macOS - when it is 0. Each weight takes the top 24 bits of the
next draw as `u` in `[0, 1)`, exact in binary32, and becomes
`(2u - 1) × limit`:

- **uniform He** for a ReLU layer, `limit = sqrt(6 / in)`, whose variance
  `2 / in` keeps a layer's output as large as its input;
- **uniform Xavier** for every other layer, `limit = sqrt(6 / (in + out))`.

Biases start at 0. Only the scaling rounds, and `sqrt` is correctly rounded,
so a seed gives the same network everywhere. Price-app's run manifests record
this as `dqn_initialization=libcmlp-He-hidden-Xavier-linear`.

---

## 4. Training

### Forward and backward

`mlp_forward` runs a batch of rows and **keeps** what every layer computed,
for the backward pass. Any call to it - even one that fails - forgets the
batch kept before.

`mlp_backward` takes the loss's gradient with respect to every output of that
batch and adds each parameter's gradient, **summed over the samples**, to
those pending. It uses the batch up: a second backward pass needs a new
forward one, and one whose sample count is not the kept batch's is refused
with `MLP_ERR_STATE`. Samples are processed one after another, so each
gradient sums them in batch order.

Hidden layers' errors are accumulated row by row - each unit's weights
against the layer above's errors, then the unit's slope - so the inner loop
reads memory in order. A unit whose slope is 0 (a ReLU that is off) passes
nothing down and is skipped, as is an input of 0 when the weights' gradients
are added: adding `0 × g` changes no sum.

### The step

`mlp_step` updates with the **mean** of the pending gradients, over every
sample `mlp_backward` has taken since the last step, however many calls
brought them:

1. `g = sum × (1 / samples)`, in binary32.
2. The mean's L2 norm over every parameter, summed in binary64 so that no
   finite gradient overflows it. A norm that is not finite discards the
   gradients unapplied, with `MLP_ERR_NUMERIC`. Otherwise, with
   `gradient_clip` above 0 and a larger norm, `g` is scaled by
   `gradient_clip / norm`.
3. The optimizer, per parameter `p`:
   - **SGD**, classical momentum: `v = momentum × v - rate × g`, then
     `p = p + v`.
   - **Adam**, with the bias corrections kept as running products: per step
     `β1ᵗ = β1ᵗ⁻¹ × β1` and `β2ᵗ = β2ᵗ⁻¹ × β2`; then
     `m = β1 m + (1 - β1) g`, `v = β2 v + (1 - β2) g g`, and
     `p = p - rate × (m / (1 - β1ᵗ)) / (sqrt(v / (1 - β2ᵗ)) + ε)`.
4. The gradients clear.

A step with nothing pending does nothing. The mean is what makes a batch's
learning rate independent of its size, and is the semantics the DQN agent
was written for: it passes each sample's Huber derivative, not divided by
the batch.

### Learning rate and copies

`mlp_set_learning_rate` takes any finite rate of at least 0;
`mlp_scale_learning_rate` multiplies it by a finite factor above 0, and
refuses a product that is not finite - a schedule that decays the rate each
epoch is one call. `mlp_copy_from` copies the weights and biases of a network
of the same widths and activations (a DQN's target network); the copy keeps
its own learning rate and optimizer state and forgets its kept batch and
pending gradients, as `mlp_set_parameters` does.

---

## 5. Numerics

Everything is binary32, in one fixed order of operations, and the build
forbids what would change a rounding: `/fp:precise` with MSVC, and
`-ffp-contract=off -fno-fast-math` with GCC and Clang, on mlp's sources
whatever flags a consumer gives the rest. No multiply-add is fused - an FMA
rounds once where the C++ rounds twice - and no sum is reassociated. A loop
a compiler vectorises adds along a row, lane by lane, so it rounds exactly as
the scalar loop does.

So a network of ReLU and linear units, trained by either optimizer, gives
**the same bits from every build on every platform**: MSVC and GCC, Debug and
Release, Windows and Linux. `golden_bits` in
[tests/mlp_tests.cpp](../tests/mlp_tests.cpp) holds the FNV-1a hash of such a
network's parameters after 20 steps of each optimizer, with clipping, and
fails on any change. `tanh` and `sigmoid` call the C library's `tanh` and
`exp`, whose last bit may differ between platforms, so networks that use them
are reproducible on one platform but not across platforms.

Price-app's run manifests name this contract `cmlp-f32-scalar-he-splitmix64-v1`
- binary32, scalar kernels, He initialisation, splitmix64 - and its optimizer
`Adam-beta1=0.9-beta2=0.999-epsilon=1e-8-clip=10`. A change that moves the
golden hashes changes what a recorded run reproduces, and needs a new name
there.

---

## 6. Checkpoints

`mlp_save` writes the model whole - layers, activations, optimizer settings,
learning rate, step count, weights, biases and the optimizer's state - so
that `mlp_load` resumes training exactly where the saved model stood. Pending
gradients and the kept batch are not part of a model: a save while gradients
are pending is refused with `MLP_ERR_STATE`, since a checkpoint is taken
between steps.

The file is written to a new file beside the destination
(`<path>.tmp-<16 hex digits>`), flushed to the disk, and moved over the
destination in one step (`MoveFileExW` with `MOVEFILE_REPLACE_EXISTING` on
Windows, `rename` elsewhere), so a reader finds the old checkpoint or the new
one, never part of either.

The format is version 1, `CMLP-v1-binary32` in price-app's manifests. Every
field is little-endian:

| Offset | Bytes | Field |
|---|---|---|
| 0 | 4 | magic `CMLP` |
| 4 | 4 | version, 1 |
| 8 | 4 | layer count `n`, at least 2 |
| 12 | 4 | hidden activation (`mlp_activation`) |
| 16 | 4 | output activation |
| 20 | 4 | optimizer (`mlp_optimizer`) |
| 24 | 4 | learning rate, binary32 - the current one |
| 28 | 4 × 5 | beta1, beta2, epsilon, gradient clip, momentum |
| 48 | 8 | steps taken |
| 56 | 4 × 2 | β1 and β2 raised to the steps taken, the running products |
| 64 | 4 × `n` | layer widths, inputs first |
| … | 4 × `P` | the parameters, in [§3](#parameters)'s order |
| … | 4 × `P` | SGD's velocity, or Adam's first moment |
| … | 4 × `P` | Adam's second moment; absent for SGD |
| end − 4 | 4 | CRC-32 (zlib's) of every byte before it |

`mlp_load` checks everything before it sets `*model`: the file's size against
what its header and widths imply (before reading the rest), the CRC, the
magic and version, every width, activation, optimizer setting and power. A
file cut short, one byte longer, with a byte changed, or of another version
is refused with `MLP_ERR_FORMAT`, and the caller's model is untouched. A
version 2 would be a new reader, never a reinterpretation.

---

## 7. The Fashion-MNIST example

[examples/fashion_mnist](../examples/fashion_mnist) classifies Zalando's
Fashion-MNIST - 28×28 grey pictures of ten kinds of clothing, 60,000 to learn
from and 10,000 to test on - with mlp: `784 -> 100 -> 50 -> 10`, sigmoid
hidden units, softmax and cross-entropy over linear outputs, SGD with
momentum, and a learning rate that decays after every epoch.

```powershell
.\dd.ps1 example                                # fetch the data, build Release, train and test
.\dd.ps1 example --epochs 10 --lr 0.10 --lr-decay 0.70 --seed 1
```

`./dd example` does the same on Linux. [tools/fetch_fashion_mnist.py](../tools/fetch_fashion_mnist.py)
(Python 3, standard library only) downloads the original IDX files from
[zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist)
at a pinned commit, checks their SHA-256s, and writes `data/fashion-mnist_train.csv`
and `data/fashion-mnist_test.csv` - a header row, then a label and 784 pixels
per row, in the IDX files' order. It downloads nothing when the CSVs are there
and match their own pinned SHA-256s; `data/` is not in Git.

| Option | Default | Meaning |
|---|---|---|
| `--train FILE`, `--test FILE` | `data/fashion-mnist_train.csv`, `data/fashion-mnist_test.csv` | The datasets |
| `--hidden N,N,...` | `100,50` | Hidden layer widths |
| `--lr X` | `0.08` | Initial learning rate |
| `--lr-decay X` | `0.90` | Multiplies the learning rate after every epoch |
| `--momentum X` | `0.9` | SGD's momentum |
| `--batch N` | `16` | Samples per step |
| `--epochs N` | `30` | Passes over the training set |
| `--seed N` | `0` | Seeds the weights and the order of the pictures; 0 draws one |

The CSV reader uses `std::from_chars` over string views, with no locale and no
allocation per value, reserves room from the file's size, and skips - and
reports - rows that do not parse. Every pixel is divided by 255. Each epoch
shows the pictures in a new order, shuffled by splitmix64, so a seed gives
the same run on every platform but for the last bits of `exp`.

It prints `[EPOCH n] [LOSS x] [ACCURACY c out of 60000]` after each epoch and
`[EVALUATION] [LOSS x] [ACCURACY c out of 10000]` at the end, which
[tests/fashion_mnist_smoke.cmake](../tests/fashion_mnist_smoke.cmake) reads.
Its CTest checks run it on a 400 + 200-row dataset that
[tests/fashion_mnist_data.cmake](../tests/fashion_mnist_data.cmake) generates
- ten classes of flat, noisy blocks, learnable only if the forward and
backward passes both work - and need neither the real data nor the network:
it runs, it loads every row, it scores at least 150 of 200, two seeded runs
agree, and a hidden layer of no units is refused.

[torch_baseline.py](../examples/fashion_mnist/torch_baseline.py) is a PyTorch
model for comparison (ReLU and dropout, so not a mirror of this one).

---

## 8. Results

The defaults, seed 12345, on one core of a Ryzen 9 5900XT (MSVC, Release):

| Metric | Value |
|---|---|
| Training accuracy, epoch 30 | 56,489 / 60,000 |
| Evaluation accuracy | **8,915 / 10,000** (89.2 %) |
| Evaluation loss | 0.325 |
| Wall clock | about 40 s |

Over the four seeds the tuning used (12345, 1, 7, 99) the evaluation
accuracy is 8,915, 8,880, 8,910 and 8,874: a mean of **8,895**. Built with GCC
on Linux, whose `exp` differs from MSVC's in the last bit now and then, seed
12345 scores 8,907: a sigmoid network repeats exactly on one platform, not
across them.

These are on the canonical split. The tuning below was done on CSVs of
Fashion-MNIST from Kaggle that this repository once kept in Git LFS, and that
split differs: of its 10,000 test pictures, 7,919 are in Zalando's training
set and 790 in neither file, and 5,604 of its 70,000 pictures match none of
Zalando's exactly. On those CSVs, seed 12345 scores 8,950 here, where the
original implementation (below) scored 8,994 - within the ±65 a single run
varies by. `--train` and `--test` still read them.

The ceiling is the architecture's: training accuracy reaches 94 % while
evaluation stays near 89-90 %, and nothing that does not encode spatial
structure closes that gap. For context:

- a simple MLP: 87-89 %
- a well-tuned dense model: about 90 %
- a CNN: the low 90s and above

---

## 9. How the defaults were chosen

The example's defaults come from an accuracy search on the original
implementation (see [§10](#10-where-it-came-from)), on the Kaggle split, with
mean evaluation accuracy over the four seeds as the measure. Exactly one
change survived: a geometric learning-rate schedule. Everything else was
implemented, measured against a control and reverted, and is recorded here so
it is not tried again.

**Method.** Every round re-ran its control rather than comparing with a
remembered number, and a result counted only if it held over several seeds:
a single run varies by about ±65 samples, so differences under about 100 are
noise. Clear every setting between configurations: a harness that cleared a
fixed list of variables once leaked a flag into every later run, and the only
sign was two configurations that consume random numbers differently giving
byte-identical results. A leaked setting does not cause an error.

**Starting point:** `784 -> 100 -> 50 -> 10`, flat `lr = 0.04`, 10 epochs:
8,806 / 10,000 evaluation against 53,712 / 60,000 training. The small gap
said the model was underfitting, which pointed at capacity and schedule
rather than regularisation.

| Round | Change, seed 12345 | Evaluation | Verdict |
|---|---|---|---|
| Capacity | 30 epochs; 256/128 hidden | 8,905; 8,967 (3× the time) | Underfitting confirmed |
| ReLU, He initialisation | best at `lr = 0.01` | 8,808 against 8,806 | No gain; diverges at sigmoid's rate |
| Learning-rate decay | `lr = 0.08`, × 0.90 per epoch, 30 epochs | **8,994** against 8,905 | **Adopted** |
| Refining the schedule | 0.10 / 0.90; 0.08 / 0.85; 50 epochs / 0.93 | 8,973; 8,979; 8,972 | A broad plateau; 50 epochs starts to overfit |
| Shift augmentation | ±1 pixel; ±2 with flips | 8,893; 8,677 | Harmful: a dense layer has no translation invariance |
| Flip augmentation | horizontal | 8,969 | Mildly harmful: shoes and bags face one way |
| L2 weight decay | 1e-5 … 1e-2 | 8,990 … 8,740 | Flat, then harmful: the gap is not weight size |
| Batch size | 8 at `lr = 0.04`; 32 at 0.15 | 8,981; 8,991 | No effect once the rate scales with it |
| Width | 300/100 | 8,980 (3× the time) | Capacity is not the constraint |

Over four seeds:

| Configuration | 12345 | 1 | 7 | 99 | Mean |
|---|---|---|---|---|---|
| 10 epochs, flat `lr = 0.04` (the original) | 8,806 | 8,675 | 8,775 | 8,785 | 8,760 |
| 10 epochs, `lr = 0.10`, × 0.70 | 8,919 | 8,871 | 8,917 | 8,885 | 8,898 |
| 30 epochs, `lr = 0.08`, × 0.90 (**the default**) | 8,994 | 8,949 | 8,953 | 8,944 | 8,960 |

The decay is worth +1.4 points at the same run time and +2.0 with three times
the epochs. When changing the epoch count, keep the overall shrink about the
same, `decay^epochs ≈ 0.04`; the fast profile above, `--epochs 10 --lr 0.10
--lr-decay 0.70`, takes a third of the time for about 0.6 points less.

---

## 10. Where it came from

mlp began in 2024 as nn, a Fashion-MNIST classifier with AVX2 intrinsics in
its three hot loops, sigmoid units, a bias kept as a pinned `1.0` input, and
`/fp:fast` builds. Its network became libcmlp, a C library for price-app's
DQN agent - binary32, scalar, He and Xavier initialisation, splitmix64,
Adam with clipping, checkpoints - and then libmlp. libmlp's repository was
deleted and no copy of its source survived, so mlp is rebuilt from what did:
price-app's adapter, its network tests and run manifests, the network
price-app used before it had a library (which took the mean over a batch,
clipped at 10 and ran Adam with bias correction), and nn.

So the contract - the API, the behaviour price-app's tests hold it to, the
numerics' description and the checkpoint's name - is libmlp's, but the bits
are this implementation's own: the order of every operation, the exact
initial weights, the checkpoint's layout and its CRC were reconstructed, not
recovered. A run recorded with the original libmlp does not reproduce bit for
bit, and its checkpoints do not load. nn's AVX2 trainer was retired: the
example now trains through the library, in scalar code the compiler
vectorises, about as fast.
