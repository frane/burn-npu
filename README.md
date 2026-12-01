# burn-npu

> **Early development.** On Apple, eager ops do not reach the Neural Engine, but
> the opt-in [graph mode](#apple-graph-mode) compiles them into Core ML programs
> that do — [see the evidence](#does-this-actually-use-the-neural-engine).
> Intel has been tested on an Intel NPU. Qualcomm has not been run on its target
> hardware. Contributions welcome.

NPU backend for [Burn](https://burn.dev). A drop-in replacement for `burn-wgpu` or `burn-flex` that targets hardware Neural Processing Units through each vendor's own API.

```rust
use burn::tensor::Tensor;
use burn_npu::{NpuBurnBackend, NpuBurnDevice};

type B = NpuBurnBackend;  // swap this line — that's it

let device = NpuBurnDevice::Default;
let a = Tensor::<B, 2>::from_floats([[1.0, 2.0], [3.0, 4.0]], &device);
let b = Tensor::<B, 2>::from_floats([[5.0, 6.0], [7.0, 8.0]], &device);
let c = a.matmul(b);
```

Supported inference models keep the standard Burn tensor/module interface when changing the backend type. See the platform notes for accelerated operations and CPU fallback.

## What NPUs can and can't do

NPUs are **inference-only accelerators**. They are not programmable like GPUs — you can't write custom kernels. Each vendor provides their own API (Apple MLTensor, Intel OpenVINO, Qualcomm QNN), and there is no universal standard like Vulkan or WebGPU.

burn-npu works by wrapping each vendor's API behind Burn's `Backend` trait. This means:

- **Works:** matrix multiply, elementwise ops, reductions, attention, feedforward — the ops that make up transformer inference
- **Doesn't work:** training (no autograd), custom kernels, ops the vendor API doesn't support
- **Fragmented:** each platform is a separate implementation, not a single portable backend

For training, use `burn-wgpu` (Metal/Vulkan GPU) or `burn-cuda` (NVIDIA).

## Benchmark

GPT-2 124M forward pass, seq=32, random weights, Apple M2 Pro, macOS 27,
burn 0.21. Every iteration reads the logits back, so lazy and eager backends
do the same work.

| Backend | Latency | Throughput | Runs on |
|---|---|---|---|
| **burn-npu (apple, graph mode)** | **5.9–6.4 ms** | **156–169 tok/s** | Neural Engine (760 of 808 program ops, rest unplaced) |
| burn-npu (apple, eager) | 27.6 ms | 36.2 tok/s | CPU via `MLTensor` |
| burn-flex (CPU) | 69–78 ms | 13–15 tok/s | CPU |
| burn-wgpu (Metal GPU) | 77–79 ms | 13 tok/s | GPU |

> Graph mode computes in fp16; the other rows compute in fp32. Graph-mode
> outputs match eager within about 1e-3 relative on the block tests in
> `tests/apple_graph.rs`. The first graph-mode forward also pays a one-time
> Core ML compile of a few seconds, cached on disk afterwards (not included
> above). Earlier README revisions measured eager at 30.5 ms and burn-wgpu at
> 95 ms on the same machine under load.

```bash
cargo run --release --example bench --features apple                          # eager
BURN_NPU_APPLE_MODE=graph cargo run --release --example bench --features apple # graph
```

## Installation

```toml
[dependencies]
burn-npu = { version = "0.6", features = ["apple"] }
```

| Feature | Hardware | Status | Requires |
|---|---|---|---|
| `apple` | Apple Silicon (M1-M6) via MLTensor | **tested, working** -- but see the [Neural Engine caveat](#does-this-actually-use-the-neural-engine) | macOS 15+, Xcode |
| `intel` | Intel Core Ultra NPU | **tested on Intel NPU** | OpenVINO runtime |
| `qualcomm` | Qualcomm Hexagon (Snapdragon) | implemented, **never run on hardware** | QAIRT/QNN SDK at build time (`QNN_SDK_ROOT`) |

burn-npu 0.6 targets **burn 0.21**. burn 0.22 made `Tensor` dispatch only to
burn's built-in backends, so an out-of-tree backend can no longer be used as
`Tensor<B, D>`. burn-npu stays on 0.21 until burn supports third-party
backends again, tracked in
[tracel-ai/burn#4934](https://github.com/tracel-ai/burn/issues/4934).

Enable one feature at a time. Without any feature, falls back to burn-flex (CPU).

Intel environment variables: `BURN_NPU_TRACE=1` logs NPU/GPU/CPU dispatch,
`BURN_NPU_DISABLE=1` forces CPU fallback, `BURN_NPU_CONSTANT_WEIGHTS=1` compiles
stable FP32 weights into NPU models for repeated inference.

## How It Works

Storage and dispatch differ by platform. Intel uses shared host storage for Burn tensors, with copies at the OpenVINO boundary. Compiled models and inference requests are reused; the optional constant-weight path embeds reusable weights in compiled models.

| Platform | Tensor type | Dispatch |
|---|---|---|
| Apple | MLTensor handle, or a recorded op in graph mode | eager: CPU/GPU via `MLTensor` (**not** the ANE); graph mode: compiled Core ML programs on the ANE |
| Intel | Shared burn-flex storage and views | FP32 matmul via OpenVINO NPU / GPU / CPU; supported attention graphs on NPU |
| Qualcomm | QNN graph on Hexagon (HTP) | matmul on NPU, everything else CPU |

On Apple, 37 float ops run natively in MLTensor rather than round-tripping to the CPU delegate. On Intel, FP32 matmul and supported attention graphs run on the NPU via OpenVINO; everything else delegates to burn-flex.

## Apple graph mode

Eager `MLTensor` ops never reach the Neural Engine, and a single op is too
small for it anyway: a Neural Engine call costs at least ~0.1–0.2 ms. Graph mode
gives Core ML what it needs instead, a whole compiled program:

1. Float ops are **recorded**, not run: matmul, add/sub/mul/div (tensor and
   scalar), exp, log, sqrt, tanh, erf, neg, abs, powf, sum/mean/max over a dim,
   reshape, permute/swap_dims and step-1 slices. Any other op materialises its
   inputs first, so semantics never change.
2. When a result is read, the pending graph runs **eagerly** until the same
   graph structure has been seen `min_runs` times (default 2).
3. After that it is **compiled** into an fp16 Core ML ML Program. Leaves that
   are the same tensor as in the previous run (weights) become constants,
   leaves that change (activations, per-call masks) become inputs, and
   matmuls against constant weights are emitted as `linear`, the form the
   Core ML planner places on the Neural Engine.
4. Compiled programs are cached in memory and as `.mlmodelc` on disk, keyed by
   content. A GPT-2 program compiles in ~6–7 s once and then loads in well
   under a second in later processes.

Turn it on with `BURN_NPU_APPLE_MODE=graph`, or in code:

```rust
use burn_npu::apple::{self, AppleConfig, AppleMode, ComputeUnits};

let mut config = AppleConfig::from_env();
config.mode = AppleMode::Graph;
config.compute_units = ComputeUnits::CpuAndNeuralEngine;
apple::set_config(config);
```

| Variable | Values | Default |
|---|---|---|
| `BURN_NPU_APPLE_MODE` | `eager`, `graph` | `eager` |
| `BURN_NPU_COMPUTE_UNITS` | `cpu`, `gpu`, `ane`, `all` | `ane` (CPU + Neural Engine) |
| `BURN_NPU_GRAPH_MIN_RUNS` | runs of the same graph before compiling | `2` |
| `BURN_NPU_GRAPH_MIN_OPS` | smaller graphs always run eagerly | `4` |
| `BURN_NPU_GRAPH_MAX_DEPTH` | longest recorded op chain | `2048` |
| `BURN_NPU_CACHE_DIR` | compiled model cache (empty disables) | `~/Library/Caches/burn-npu` |
| `BURN_NPU_CACHE_MAX_MB` | cache size before least recently used models go | `4096` |
| `BURN_NPU_TRACE` | `1` logs each compile and its op placement | off |

`burn_npu::apple::graph_stats()` reports recorded ops, eager and compiled runs,
compiles and failures.

Limits, today:

- **fp16 inside the program.** The Neural Engine has no fp32 datapath. Storage
  stays f32 at the API, but values beyond ±65504 overflow; use a finite mask
  value such as `-1e4` rather than `-1e9`. Validate numerics for your model.
- **One program per shape.** Shapes are static, so every new sequence length is
  a new compile. Fixed-shape inference benefits most; autoregressive decoding
  with a growing sequence does not yet.
- **Ops outside the list split the graph.** Embedding lookups, masking with
  `mask_fill`, `cat` and similar run eagerly and cut the program in two.
- Graph mode is opt-in until it has seen more models.

## Does this actually use the Neural Engine?

**On Apple, the honest answer is: probably not, today.**

The Apple backend is built on `MLTensor`, whose documentation implies it
dispatches to ANE, GPU or CPU automatically. Measured on an M2 Pro, it does not
appear to reach the ANE. The same 512x768x768 matmul, run under each Core ML
compute policy via `withMLTensorComputePolicy`:

| policy | eager `MLTensor` | compiled Core ML model |
|---|---|---|
| `.cpuOnly` | 0.30 ms | 1.58 ms |
| `.cpuAndNeuralEngine` | 0.32 ms | **0.90 ms** |
| `.cpuAndGPU` | 0.65 ms | 1.71 ms |
| `.all` | 0.59 ms | 0.99 ms |

Allowing the ANE makes no difference to eager `MLTensor` ops. For a *compiled*
Core ML model doing comparable work it is 1.77x faster than CPU-only, and
`MLComputePlan` confirms the assignment directly -- every layer reports
`MLNeuralEngineComputeDevice`. Other developers have reported the same thing for
`MLTensor` using Instruments
([Apple Developer Forums](https://developer.apple.com/forums/thread/775589)).

So what you get on Apple today is a fast **CPU** backend: `MLTensor` routing
through Accelerate/AMX, roughly 2x quicker than burn-flex and 3x quicker than
burn-wgpu on the GPT-2 benchmark above. That is a genuinely useful result. It is
just not the Neural Engine.

The evidence that compiled models reach the ANE is direct. The evidence that
eager `MLTensor` never does is strong but indirect -- no speedup when the ANE is
enabled, plus the forum reports. Confirming it properly needs:

```bash
sudo powermetrics --samplers ane_power -i 1000 -n 5
# ...while `cargo run --release --example bench --features apple` runs
```

Reaching the ANE means giving Core ML a compiled graph instead of one eager op
at a time, and that is what [graph mode](#apple-graph-mode) does. For the GPT-2
benchmark it produces one program of 808 ops; `MLComputePlan` assigns 760 of
them to the Neural Engine and none to the CPU or GPU (the remaining ops report
no device). Run with `BURN_NPU_TRACE=1` to see the placement of every program.
What is still indirect is power: a `powermetrics` reading of ANE power during
the graph-mode benchmark would confirm it from the hardware side.

The Intel path targets OpenVINO devices explicitly and has been confirmed on NPU hardware.

## Background

This project was motivated by [this discussion](https://github.com/tracel-ai/burn/discussions/4245) in the Burn repo, where NPU support was considered difficult because NPUs "are often not programmable chips" with no common API across vendors. That's true — there is no universal NPU API. burn-npu takes a different approach: per-vendor integration using each vendor's own tensor/inference API (MLTensor, OpenVINO, QNN), wrapped behind Burn's `Backend` trait.

## Contributing

This is an early project. Help is welcome:

- **Apple graph mode coverage** — more recordable ops (embedding, `mask_fill`,
  `cat`, attention), enumerated shapes so a growing sequence does not compile
  per length, and fp16 range guards like the Intel path has. See
  [Apple graph mode](#apple-graph-mode)
- **Confirming the ANE finding** — a `powermetrics` ANE power reading while
  the graph-mode benchmark runs would add hardware-side evidence to the
  `MLComputePlan` placement
- **Intel hardware testing** — run `cargo test --features intel` on a Core Ultra machine and open an issue with results
- **Qualcomm hardware testing** — the QNN integration is written but has never
  been compiled against real SDK headers or run on a device. If you have a
  Snapdragon X Elite or Rubik Pi 3, building with `QNN_SDK_ROOT` set is the
  single most useful thing you could contribute. See the notes in
  `src/backends/qualcomm/qnn.rs` for what is most likely to need fixing first.
- **More NPU-accelerated ops** — move remaining float ops from burn-flex delegation to native NPU execution on Intel/Qualcomm
- **Bug reports** — if a Burn model doesn't work on `NpuBurnBackend`, open an issue

## License

MIT OR Apache-2.0
