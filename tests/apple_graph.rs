//! Apple graph mode: recorded ops compile into Core ML programs and match eager.
#![cfg(feature = "apple")]

use burn::module::Module;
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::{activation, Distribution, Tensor};
use burn_npu::apple::{self, AppleConfig, AppleMode, ComputeUnits};
use burn_npu::{NpuBurnBackend, NpuBurnDevice};
use std::sync::Mutex;

type B = NpuBurnBackend;

/// Graph mode is process-wide configuration; tests must not interleave.
static LOCK: Mutex<()> = Mutex::new(());

fn configure(mode: AppleMode, units: ComputeUnits) {
    let mut c = AppleConfig::from_env();
    c.mode = mode;
    c.compute_units = units;
    c.min_runs = 2;
    c.min_ops = 4;
    apple::set_config(c);
}

#[derive(Module, Debug, Clone)]
struct Block {
    ln1: LayerNorm<B>,
    qkv: Linear<B>,
    proj: Linear<B>,
    ln2: LayerNorm<B>,
    fc: Linear<B>,
    out: Linear<B>,
}

const D: usize = 256;
const H: usize = 4;
const T: usize = 16;

impl Block {
    fn new(device: &NpuBurnDevice) -> Self {
        Self {
            ln1: LayerNormConfig::new(D).init(device),
            qkv: LinearConfig::new(D, 3 * D).init(device),
            proj: LinearConfig::new(D, D).init(device),
            ln2: LayerNormConfig::new(D).init(device),
            fc: LinearConfig::new(D, 4 * D).init(device),
            out: LinearConfig::new(4 * D, D).init(device),
        }
    }

    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        self.forward_masked(x, None)
    }

    fn forward_masked(&self, x: Tensor<B, 3>, mask: Option<Tensor<B, 4>>) -> Tensor<B, 3> {
        let hd = D / H;
        let h = self.ln1.forward(x.clone());
        let qkv = self.qkv.forward(h);
        let heads = |t: Tensor<B, 3>| t.reshape([1, T, H, hd]).swap_dims(1, 2);
        let q = heads(qkv.clone().narrow(2, 0, D));
        let k = heads(qkv.clone().narrow(2, D, D));
        let v = heads(qkv.narrow(2, 2 * D, D));
        let mut scores = q.matmul(k.swap_dims(2, 3)).div_scalar((hd as f32).sqrt());
        if let Some(mask) = mask {
            scores = scores + mask;
        }
        let a = activation::softmax(scores, 3).matmul(v);
        let a = a.swap_dims(1, 2).reshape([1, T, D]);
        let x = x + self.proj.forward(a);
        let h = activation::gelu(self.fc.forward(self.ln2.forward(x.clone())));
        x + self.out.forward(h)
    }
}

/// A fresh tensor with `x`'s values, as a new request's input would be.
fn run(block: &Block, x: &Tensor<B, 3>) -> Vec<f32> {
    let fresh = Tensor::<B, 3>::from_data(x.to_data(), &x.device());
    block.forward(fresh).into_data().to_vec().unwrap()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn transformer_block_compiles_and_matches_eager() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let device = NpuBurnDevice::default();
    let block = Block::new(&device);
    let x = Tensor::<B, 3>::random([1, T, D], Distribution::Normal(0.0, 1.0), &device);

    configure(AppleMode::Eager, ComputeUnits::CpuAndNeuralEngine);
    let expected = run(&block, &x);

    configure(AppleMode::Graph, ComputeUnits::CpuAndNeuralEngine);
    let before = apple::graph_stats();
    let mut last = Vec::new();
    for _ in 0..3 {
        last = run(&block, &x);
    }
    let after = apple::graph_stats();
    configure(AppleMode::Eager, ComputeUnits::CpuAndNeuralEngine);

    eprintln!("stats before {before:?} after {after:?}");
    assert!(after.recorded_ops > before.recorded_ops, "nothing recorded");
    assert!(
        after.compiled_runs > before.compiled_runs,
        "nothing compiled"
    );
    let diff = max_abs_diff(&expected, &last);
    eprintln!("max abs diff vs eager: {diff}");
    // fp16 inside the program; values are O(1).
    assert!(diff < 5e-2, "graph result differs from eager by {diff}");
}

/// A fresh causal mask per forward, as a model would build it.
fn causal_mask(device: &NpuBurnDevice) -> Tensor<B, 4> {
    let mut m = vec![0.0f32; T * T];
    for i in 0..T {
        for j in i + 1..T {
            // Large but finite in fp16 (max 65504).
            m[i * T + j] = -1e4;
        }
    }
    Tensor::from_data(burn::tensor::TensorData::new(m, [1, 1, T, T]), device)
}

fn stack(blocks: &[Block], x: &Tensor<B, 3>) -> Vec<f32> {
    let device = x.device();
    let mut h = Tensor::<B, 3>::from_data(x.to_data(), &device);
    for b in blocks {
        h = b.forward_masked(h, Some(causal_mask(&device)));
    }
    h.into_data().to_vec().unwrap()
}

#[test]
fn masked_block_stack_matches_eager() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let device = NpuBurnDevice::default();
    // Fixed weights, so a rerun of the test hits the on-disk model cache.
    <B as burn::tensor::backend::Backend>::seed(&device, 7);
    let blocks: Vec<Block> = (0..4).map(|_| Block::new(&device)).collect();
    let x = Tensor::<B, 3>::random([1, T, D], Distribution::Normal(0.0, 1.0), &device);

    configure(AppleMode::Eager, ComputeUnits::CpuAndNeuralEngine);
    let expected = stack(&blocks, &x);

    configure(AppleMode::Graph, ComputeUnits::CpuAndNeuralEngine);
    let before = apple::graph_stats();
    let mut last = Vec::new();
    for _ in 0..3 {
        last = stack(&blocks, &x);
    }
    let after = apple::graph_stats();
    configure(AppleMode::Eager, ComputeUnits::CpuAndNeuralEngine);

    assert!(
        after.compiled_runs > before.compiled_runs,
        "nothing compiled"
    );
    assert_eq!(
        after.failures, before.failures,
        "a compile or prediction failed"
    );
    let diff = max_abs_diff(&expected, &last);
    let scale = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    eprintln!("4 blocks: max abs diff {diff} (max |value| {scale})");
    assert!(
        diff < 1e-2 * scale.max(1.0),
        "graph result differs from eager by {diff}"
    );
}

#[test]
fn eager_mode_records_nothing() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let device = NpuBurnDevice::default();
    configure(AppleMode::Eager, ComputeUnits::CpuAndNeuralEngine);
    let before = apple::graph_stats().recorded_ops;
    let a = Tensor::<B, 2>::random([8, 8], Distribution::Default, &device);
    let _ = (a.clone().matmul(a) + 1.0).exp().into_data();
    assert_eq!(apple::graph_stats().recorded_ops, before);
}
