//! Graph mode for the Apple backend.
//!
//! Eager `MLTensor` ops never reach the Neural Engine, and a single op is too
//! small to pay for a Neural Engine dispatch anyway. Graph mode records float
//! ops instead of running them. When a result is needed, the pending subgraph
//! is either run eagerly (first sightings, failures) or compiled into an fp16
//! Core ML ML Program and run as one model:
//!
//! - A graph runs eagerly until the same structure has been seen
//!   [`AppleConfig::min_runs`] times. That keeps one-off graphs from paying a
//!   compile.
//! - Leaves that are the very same tensor as in the previous run of that
//!   structure (weights, cached masks) are compiled in as constants; leaves
//!   that change (activations) become model inputs.
//! - Matmuls against a constant 2-D weight are emitted as `linear`, which the
//!   Core ML planner places on the Neural Engine; `matmul` with a constant
//!   operand was observed to stay on the CPU.
//! - Compiled models are kept in memory and as `.mlmodelc` directories in a
//!   persistent cache, so the Neural Engine compile is paid once per machine.
//!
//! The model computes in fp16, the Neural Engine's only datapath. Storage
//! dtype is unchanged: an f32 tensor stays f32 at the API boundary.

use std::collections::HashMap;
use std::ffi::CString;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

use burn_tensor::ops::FloatTensorOps;
use burn_tensor::{f16, DType, Scalar, Shape};

use super::ffi::*;
use super::tensor::{read_f16, read_f32, NpuFloatTensor};
use super::NpuBurnBackend;

// ===========================================================================
// Configuration
// ===========================================================================

/// How the Apple backend executes float ops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppleMode {
    /// Run every op immediately through `MLTensor` (CPU/GPU).
    Eager,
    /// Record ops and run repeated graphs as compiled Core ML programs.
    Graph,
}

/// Which processors compiled Core ML programs may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeUnits {
    /// CPU only.
    Cpu,
    /// CPU and GPU.
    CpuAndGpu,
    /// CPU and Neural Engine.
    CpuAndNeuralEngine,
    /// Let Core ML choose among all of them.
    All,
}

impl ComputeUnits {
    fn code(self) -> i32 {
        match self {
            ComputeUnits::Cpu => 0,
            ComputeUnits::CpuAndGpu => 1,
            ComputeUnits::CpuAndNeuralEngine => 2,
            ComputeUnits::All => 3,
        }
    }
}

/// Apple backend configuration. Defaults come from environment variables:
///
/// | Variable | Values | Default |
/// |---|---|---|
/// | `BURN_NPU_APPLE_MODE` | `eager`, `graph` | `eager` |
/// | `BURN_NPU_COMPUTE_UNITS` | `cpu`, `gpu`, `ane`, `all` | `ane` |
/// | `BURN_NPU_GRAPH_MIN_RUNS` | runs before compiling a graph | `2` |
/// | `BURN_NPU_GRAPH_MIN_OPS` | smallest graph worth compiling | `4` |
/// | `BURN_NPU_GRAPH_MAX_DEPTH` | longest recorded op chain | `2048` |
/// | `BURN_NPU_CACHE_DIR` | compiled model cache, empty disables | `~/Library/Caches/burn-npu` |
/// | `BURN_NPU_CACHE_MAX_MB` | cache size before oldest models are evicted | `4096` |
/// | `BURN_NPU_TRACE` | `1` logs compiles and op placement | off |
#[derive(Clone, Debug)]
pub struct AppleConfig {
    /// Eager or graph execution.
    pub mode: AppleMode,
    /// Processors compiled programs may use.
    pub compute_units: ComputeUnits,
    /// How many times an identical graph runs eagerly before it is compiled.
    pub min_runs: u32,
    /// Graphs with fewer recorded ops always run eagerly.
    pub min_ops: usize,
    /// Recording stops (the input is materialised) beyond this op depth.
    pub max_depth: u32,
    /// Where compiled `.mlmodelc` directories are kept. `None` disables the
    /// on-disk cache (compiles then go to a temporary directory).
    pub cache_dir: Option<PathBuf>,
    /// The on-disk cache is pruned, least recently used first, beyond this.
    pub cache_max_bytes: u64,
    /// Log compiles and MLComputePlan op placement to stderr.
    pub trace: bool,
}

impl AppleConfig {
    /// Configuration from environment variables, see the type docs.
    pub fn from_env() -> Self {
        let var = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_ascii_lowercase());
        let num = |k: &str, d: u64| var(k).and_then(|v| v.parse().ok()).unwrap_or(d);
        let mode = match var("BURN_NPU_APPLE_MODE").as_deref() {
            Some("graph") => AppleMode::Graph,
            _ => AppleMode::Eager,
        };
        let compute_units = match var("BURN_NPU_COMPUTE_UNITS").as_deref() {
            Some("cpu") => ComputeUnits::Cpu,
            Some("gpu") => ComputeUnits::CpuAndGpu,
            Some("all") => ComputeUnits::All,
            _ => ComputeUnits::CpuAndNeuralEngine,
        };
        let cache_dir = match std::env::var_os("BURN_NPU_CACHE_DIR") {
            Some(d) if d.is_empty() => None,
            Some(d) => Some(PathBuf::from(d)),
            None => {
                std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Caches/burn-npu"))
            }
        };
        Self {
            mode,
            compute_units,
            min_runs: num("BURN_NPU_GRAPH_MIN_RUNS", 2).max(1) as u32,
            min_ops: num("BURN_NPU_GRAPH_MIN_OPS", 4) as usize,
            max_depth: num("BURN_NPU_GRAPH_MAX_DEPTH", 2048).max(1) as u32,
            cache_dir,
            cache_max_bytes: num("BURN_NPU_CACHE_MAX_MB", 4096) << 20,
            trace: matches!(var("BURN_NPU_TRACE").as_deref(), Some("1" | "true")),
        }
    }
}

impl Default for AppleConfig {
    fn default() -> Self {
        Self::from_env()
    }
}

const MODE_UNSET: u8 = 0;
const MODE_EAGER: u8 = 1;
const MODE_GRAPH: u8 = 2;
static MODE: AtomicU8 = AtomicU8::new(MODE_UNSET);
static CONFIG: RwLock<Option<AppleConfig>> = RwLock::new(None);

/// The active configuration.
pub fn config() -> AppleConfig {
    if let Some(c) = CONFIG.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        return c.clone();
    }
    let c = AppleConfig::from_env();
    set_config(c.clone());
    c
}

/// Replace the configuration. Ops recorded before the call keep their graphs;
/// the new settings apply to the next materialisation.
pub fn set_config(config: AppleConfig) {
    MODE.store(
        match config.mode {
            AppleMode::Eager => MODE_EAGER,
            AppleMode::Graph => MODE_GRAPH,
        },
        Ordering::Relaxed,
    );
    *CONFIG.write().unwrap_or_else(|e| e.into_inner()) = Some(config);
}

fn graph_mode() -> bool {
    match MODE.load(Ordering::Relaxed) {
        MODE_GRAPH => true,
        MODE_EAGER => false,
        _ => config().mode == AppleMode::Graph,
    }
}

thread_local! {
    /// Set while the graph executor runs ops eagerly, so they do not record.
    static SUPPRESS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn suppressed<R>(f: impl FnOnce() -> R) -> R {
    SUPPRESS.with(|s| {
        let prev = s.replace(true);
        let r = f();
        s.set(prev);
        r
    })
}

// ===========================================================================
// Diagnostics
// ===========================================================================

/// Counters for graph mode, see [`graph_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphStats {
    /// Ops recorded instead of run.
    pub recorded_ops: u64,
    /// Graph materialisations run op by op.
    pub eager_runs: u64,
    /// Graph materialisations run as one compiled Core ML program.
    pub compiled_runs: u64,
    /// Programs compiled (or loaded from the disk cache) this process.
    pub compiles: u64,
    /// Compiles or predictions that failed and fell back to eager.
    pub failures: u64,
}

static RECORDED: AtomicU64 = AtomicU64::new(0);
static EAGER_RUNS: AtomicU64 = AtomicU64::new(0);
static COMPILED_RUNS: AtomicU64 = AtomicU64::new(0);
static COMPILES: AtomicU64 = AtomicU64::new(0);
static FAILURES: AtomicU64 = AtomicU64::new(0);

/// Process-wide graph mode counters.
pub fn graph_stats() -> GraphStats {
    GraphStats {
        recorded_ops: RECORDED.load(Ordering::Relaxed),
        eager_runs: EAGER_RUNS.load(Ordering::Relaxed),
        compiled_runs: COMPILED_RUNS.load(Ordering::Relaxed),
        compiles: COMPILES.load(Ordering::Relaxed),
        failures: FAILURES.load(Ordering::Relaxed),
    }
}

// ===========================================================================
// Ops
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Bin {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Un {
    Exp,
    Log,
    Sqrt,
    Tanh,
    Erf,
    Neg,
    Abs,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Red {
    Sum,
    Mean,
    Max,
}

/// A recordable float op. Every variant has an eager twin in the backend and
/// an ML Program lowering below.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Op {
    Matmul,
    Binary(Bin),
    Scalar(Bin, f32),
    Unary(Un),
    PowScalar(f32),
    Reduce(Red, usize),
    Reshape(Vec<usize>),
    Permute(Vec<usize>),
    /// Per-dim `(start, len)`, step 1.
    Slice(Vec<(usize, usize)>),
}

fn broadcast(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![0; n];
    for i in 0..n {
        let x = if i + a.len() >= n {
            a[i + a.len() - n]
        } else {
            1
        };
        let y = if i + b.len() >= n {
            b[i + b.len() - n]
        } else {
            1
        };
        out[i] = match (x, y) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => return None,
        };
    }
    Some(out)
}

fn infer_shape(op: &Op, inputs: &[&[usize]]) -> Option<Vec<usize>> {
    match op {
        Op::Matmul => {
            let (a, b) = (inputs[0], inputs[1]);
            if a.len() < 2 || b.len() < 2 || a[a.len() - 1] != b[b.len() - 2] {
                return None;
            }
            let mut out = broadcast(&a[..a.len() - 2], &b[..b.len() - 2])?;
            out.push(a[a.len() - 2]);
            out.push(b[b.len() - 1]);
            Some(out)
        }
        Op::Binary(_) => broadcast(inputs[0], inputs[1]),
        Op::Scalar(..) | Op::Unary(_) | Op::PowScalar(_) => Some(inputs[0].to_vec()),
        Op::Reduce(_, dim) => {
            let mut s = inputs[0].to_vec();
            *s.get_mut(*dim)? = 1;
            Some(s)
        }
        Op::Reshape(shape) => (shape.iter().product::<usize>()
            == inputs[0].iter().product::<usize>())
        .then(|| shape.clone()),
        Op::Permute(axes) => {
            let s = inputs[0];
            if axes.len() != s.len() {
                return None;
            }
            axes.iter().map(|&a| s.get(a).copied()).collect()
        }
        Op::Slice(ranges) => {
            let s = inputs[0];
            if ranges.len() != s.len()
                || ranges
                    .iter()
                    .zip(s)
                    .any(|(&(b, n), &d)| n == 0 || b + n > d)
            {
                return None;
            }
            Some(ranges.iter().map(|&(_, n)| n).collect())
        }
    }
}

// ===========================================================================
// Nodes
// ===========================================================================

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

enum State {
    Ready(i32),
    Pending(Op, Vec<NpuFloatTensor>),
    Taken,
}

/// A float tensor in the Apple backend: a live MLTensor handle or a recorded op.
pub struct Node {
    id: u64,
    depth: u32,
    shape: OnceLock<Vec<usize>>,
    dtype: OnceLock<DType>,
    state: Mutex<State>,
}

impl std::fmt::Debug for Node {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Node")
            .field("id", &self.id)
            .field("pending", &self.is_pending())
            .finish()
    }
}

impl Node {
    /// Wrap a live MLTensor handle, taking ownership of it.
    pub(crate) fn ready(handle: i32) -> Arc<Node> {
        Arc::new(Node {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            depth: 0,
            shape: OnceLock::new(),
            dtype: OnceLock::new(),
            state: Mutex::new(State::Ready(handle)),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn is_pending(&self) -> bool {
        matches!(*self.lock(), State::Pending(..))
    }

    pub(crate) fn shape(&self) -> &[usize] {
        self.shape.get_or_init(|| {
            let h = match *self.lock() {
                State::Ready(h) => h,
                _ => unreachable!("pending nodes are created with a shape"),
            };
            let mut buf = [0i32; 8];
            let n = unsafe { npu_get_shape(h, buf.as_mut_ptr(), 8) }.max(0) as usize;
            buf[..n].iter().map(|&d| d as usize).collect()
        })
    }

    pub(crate) fn dtype(&self) -> DType {
        *self.dtype.get_or_init(|| {
            let h = match *self.lock() {
                State::Ready(h) => h,
                _ => unreachable!("pending nodes are created with a dtype"),
            };
            match unsafe { npu_get_dtype(h) } {
                1 => DType::F16,
                _ => DType::F32,
            }
        })
    }
}

impl Drop for Node {
    /// Frees the handle; unwinds long pending chains iteratively so dropping a
    /// deep graph cannot overflow the stack.
    fn drop(&mut self) {
        let mut stack = Vec::new();
        let take = |state: State, stack: &mut Vec<Arc<Node>>| match state {
            State::Ready(h) => unsafe { npu_free_tensor(h) },
            State::Pending(_, inputs) => stack.extend(inputs.into_iter().map(|t| t.node)),
            State::Taken => {}
        };
        let state = std::mem::replace(
            self.state.get_mut().unwrap_or_else(|e| e.into_inner()),
            State::Taken,
        );
        take(state, &mut stack);
        while let Some(node) = stack.pop() {
            if let Ok(mut node) = Arc::try_unwrap(node) {
                let state = std::mem::replace(
                    node.state.get_mut().unwrap_or_else(|e| e.into_inner()),
                    State::Taken,
                );
                take(state, &mut stack);
            }
        }
    }
}

/// Record `op` instead of running it. Returns `None` when graph mode is off or
/// the op cannot be recorded; the caller then runs it eagerly.
pub(crate) fn record(op: Op, inputs: &[&NpuFloatTensor]) -> Option<NpuFloatTensor> {
    if !graph_mode() || SUPPRESS.with(|s| s.get()) {
        return None;
    }
    let dtype = inputs[0].node.dtype();
    if !matches!(dtype, DType::F32 | DType::F16) || inputs.iter().any(|t| t.node.dtype() != dtype) {
        return None;
    }
    let shapes: Vec<&[usize]> = inputs.iter().map(|t| t.node.shape()).collect();
    let shape = infer_shape(&op, &shapes)?;
    // The Neural Engine and ML Program tensors stop at rank 5.
    if shape.is_empty() || shape.len() > 5 || shapes.iter().any(|s| s.is_empty() || s.len() > 5) {
        return None;
    }
    let max_depth = config().max_depth;
    let mut depth = 0;
    for t in inputs {
        if t.node.depth >= max_depth {
            t.handle(); // bound the graph: materialise this input first
        }
        if t.node.is_pending() {
            depth = depth.max(t.node.depth);
        }
    }
    RECORDED.fetch_add(1, Ordering::Relaxed);
    let node = Node {
        id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        depth: depth + 1,
        shape: OnceLock::from(shape),
        dtype: OnceLock::from(dtype),
        state: Mutex::new(State::Pending(
            op,
            inputs.iter().map(|t| (*t).clone()).collect(),
        )),
    };
    Some(NpuFloatTensor {
        node: Arc::new(node),
    })
}

// ===========================================================================
// Materialisation
// ===========================================================================

/// A pending subgraph in topological order.
struct Graph {
    /// Pending nodes, inputs before users; the last one is the target.
    ops: Vec<(Arc<Node>, Op, Vec<Ref>)>,
    /// Ready leaves in first-use order.
    leaves: Vec<Arc<Node>>,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Ref {
    Leaf(usize),
    Op(usize),
}

fn collect(target: &Arc<Node>) -> Graph {
    let mut index: HashMap<u64, Ref> = HashMap::new();
    let mut ops = Vec::new();
    let mut leaves = Vec::new();
    // (node, children already pushed)
    let mut stack: Vec<(Arc<Node>, bool)> = vec![(target.clone(), false)];
    while let Some((node, expanded)) = stack.pop() {
        if index.contains_key(&node.id) {
            continue;
        }
        let pending = match &*node.lock() {
            State::Pending(op, inputs) => Some((op.clone(), inputs.clone())),
            _ => None,
        };
        match pending {
            None => {
                index.insert(node.id, Ref::Leaf(leaves.len()));
                leaves.push(node);
            }
            Some((op, inputs)) if expanded => {
                let refs = inputs.iter().map(|t| index[&t.node.id]).collect();
                index.insert(node.id, Ref::Op(ops.len()));
                ops.push((node, op, refs));
            }
            Some((_, inputs)) => {
                stack.push((node, true));
                for t in inputs.iter().rev() {
                    if !index.contains_key(&t.node.id) {
                        stack.push((t.node.clone(), false));
                    }
                }
            }
        }
    }
    Graph { ops, leaves }
}

/// Structural hash: ops, wiring, leaf shapes and dtypes. Leaf identity is not
/// part of it, so the same model forward hashes the same on every call.
fn structure_hash(g: &Graph) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for leaf in &g.leaves {
        leaf.shape().hash(&mut h);
        format!("{:?}", leaf.dtype()).hash(&mut h);
    }
    for (node, op, refs) in &g.ops {
        format!("{op:?}").hash(&mut h);
        refs.hash(&mut h);
        format!("{:?}", node.dtype()).hash(&mut h);
    }
    h.finish()
}

/// What graph mode remembers per graph structure.
#[derive(Default)]
struct Seen {
    runs: u32,
    last_leaves: Vec<u64>,
    compiles: u32,
    failed: bool,
}

struct Compiled {
    model: i32,
    /// Leaf positions fed as `x0..xN`.
    inputs: Vec<usize>,
}

impl Drop for Compiled {
    fn drop(&mut self) {
        unsafe { npu_model_free(self.model) };
    }
}

#[derive(Hash, PartialEq, Eq)]
struct ModelKey {
    structure: u64,
    /// Node ids of the leaves compiled in as constants, by position.
    consts: Vec<Option<u64>>,
    units: i32,
}

static SEEN: OnceLock<Mutex<HashMap<u64, Seen>>> = OnceLock::new();
static MODELS: OnceLock<Mutex<HashMap<ModelKey, Arc<Compiled>>>> = OnceLock::new();
const MAX_SEEN: usize = 1024;
const MAX_MODELS: usize = 64;
const MAX_COMPILES_PER_STRUCTURE: u32 = 4;

/// Materialise `node`, returning its (still owned) handle.
pub(crate) fn materialize(node: &Arc<Node>) -> i32 {
    if let State::Ready(h) = *node.lock() {
        return h;
    }
    let graph = collect(node);
    let cfg = config();
    let handle = if graph.ops.len() >= cfg.min_ops.max(1) {
        run_compiled(&graph, &cfg)
    } else {
        None
    };
    match handle {
        Some(h) => {
            COMPILED_RUNS.fetch_add(1, Ordering::Relaxed);
            set_ready(node, h)
        }
        None => {
            EAGER_RUNS.fetch_add(1, Ordering::Relaxed);
            run_eager(&graph);
            match *node.lock() {
                State::Ready(h) => h,
                _ => unreachable!("eager run materialises the target"),
            }
        }
    }
}

fn set_ready(node: &Arc<Node>, h: i32) -> i32 {
    let mut state = node.lock();
    if let State::Ready(existing) = *state {
        // Another thread finished first; keep its handle.
        unsafe { npu_free_tensor(h) };
        return existing;
    }
    // Dropping the pending inputs releases the recorded graph.
    let _old = std::mem::replace(&mut *state, State::Ready(h));
    h
}

/// Run each pending op through the backend's eager implementation, inputs
/// first, so no step recurses into a deep graph.
fn run_eager(g: &Graph) {
    suppressed(|| {
        for (node, op, _) in &g.ops {
            let inputs = match &*node.lock() {
                State::Pending(_, inputs) => inputs.clone(),
                _ => continue,
            };
            let out = eager(op, inputs);
            // The result may share a node with an input (a no-op reshape), so
            // take an independent handle to the same MLTensor.
            let h = unsafe { npu_clone(out.handle()) };
            set_ready(node, h);
        }
    });
}

fn eager(op: &Op, mut x: Vec<NpuFloatTensor>) -> NpuFloatTensor {
    type B = NpuBurnBackend;
    let a = x.remove(0);
    let s = |v: f32| Scalar::Float(v as f64);
    match op {
        Op::Matmul => B::float_matmul(a, x.remove(0)),
        Op::Binary(b) => {
            let r = x.remove(0);
            match b {
                Bin::Add => B::float_add(a, r),
                Bin::Sub => B::float_sub(a, r),
                Bin::Mul => B::float_mul(a, r),
                Bin::Div => B::float_div(a, r),
            }
        }
        Op::Scalar(b, v) => match b {
            Bin::Add => B::float_add_scalar(a, s(*v)),
            Bin::Sub => B::float_sub_scalar(a, s(*v)),
            Bin::Mul => B::float_mul_scalar(a, s(*v)),
            Bin::Div => B::float_div_scalar(a, s(*v)),
        },
        Op::Unary(u) => match u {
            Un::Exp => B::float_exp(a),
            Un::Log => B::float_log(a),
            Un::Sqrt => B::float_sqrt(a),
            Un::Tanh => B::float_tanh(a),
            Un::Erf => B::float_erf(a),
            Un::Neg => B::float_neg(a),
            Un::Abs => B::float_abs(a),
        },
        Op::PowScalar(v) => B::float_powf_scalar_impl(a, s(*v)),
        Op::Reduce(r, dim) => match r {
            Red::Sum => B::float_sum_dim(a, *dim),
            Red::Mean => B::float_mean_dim(a, *dim),
            Red::Max => B::float_max_dim(a, *dim),
        },
        Op::Reshape(shape) => B::float_reshape(a, Shape::from(shape.clone())),
        Op::Permute(axes) => B::float_permute(a, axes),
        Op::Slice(ranges) => {
            let slices: Vec<burn_tensor::Slice> = ranges
                .iter()
                .map(|&(b, n)| burn_tensor::Slice {
                    start: b as isize,
                    end: Some((b + n) as isize),
                    step: 1,
                })
                .collect();
            B::float_slice(a, &slices)
        }
    }
}

fn run_compiled(g: &Graph, cfg: &AppleConfig) -> Option<i32> {
    let structure = structure_hash(g);
    let leaf_ids: Vec<u64> = g.leaves.iter().map(|l| l.id).collect();
    let consts: Vec<Option<u64>> = {
        let seen = SEEN.get_or_init(Default::default);
        let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() >= MAX_SEEN && !seen.contains_key(&structure) {
            seen.clear();
        }
        let entry = seen.entry(structure).or_default();
        entry.runs += 1;
        let ready = !entry.failed && entry.runs >= cfg.min_runs;
        let consts = leaf_ids
            .iter()
            .enumerate()
            .map(|(i, id)| (entry.last_leaves.get(i) == Some(id)).then_some(*id))
            .collect();
        entry.last_leaves = leaf_ids;
        if !ready {
            return None;
        }
        consts
    };
    let key = ModelKey {
        structure,
        consts,
        units: cfg.compute_units.code(),
    };
    let models = MODELS.get_or_init(Default::default);
    let cached = models
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .cloned();
    let compiled = match cached {
        Some(c) => c,
        None => {
            let allowed = {
                let mut seen = SEEN
                    .get()
                    .unwrap()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let e = seen.entry(structure).or_default();
                e.compiles += 1;
                e.compiles <= MAX_COMPILES_PER_STRUCTURE
            };
            if !allowed {
                return None;
            }
            match compile(g, &key.consts, cfg) {
                Some(c) => {
                    let c = Arc::new(c);
                    let mut m = models.lock().unwrap_or_else(|e| e.into_inner());
                    if m.len() >= MAX_MODELS {
                        m.clear();
                    }
                    m.insert(key, c.clone());
                    c
                }
                None => {
                    fail(structure);
                    return None;
                }
            }
        }
    };
    let handles: Vec<i32> = compiled
        .inputs
        .iter()
        .map(|&i| match *g.leaves[i].lock() {
            State::Ready(h) => h,
            _ => unreachable!("leaves are ready"),
        })
        .collect();
    let target = &g.ops.last().expect("non-empty graph").0;
    let out_f32 = (target.dtype() == DType::F32) as i32;
    let h = unsafe {
        npu_model_predict(
            compiled.model,
            handles.as_ptr(),
            handles.len() as i32,
            out_f32,
        )
    };
    if h < 0 {
        fail(structure);
        return None;
    }
    Some(h)
}

fn fail(structure: u64) {
    FAILURES.fetch_add(1, Ordering::Relaxed);
    if let Some(seen) = SEEN.get() {
        seen.lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(structure)
            .or_default()
            .failed = true;
    }
}

// ===========================================================================
// ML Program lowering
// ===========================================================================

fn dims(s: &[usize]) -> Vec<i64> {
    s.iter().map(|&d| d as i64).collect()
}

fn leaf_f16(node: &Node) -> Vec<f16> {
    let dtype = node.dtype();
    let h = match *node.lock() {
        State::Ready(h) => h,
        _ => unreachable!("leaves are ready"),
    };
    if dtype == DType::F16 {
        read_f16(h).0
    } else {
        read_f32(h).0.into_iter().map(f16::from_f32).collect()
    }
}

/// The constant 2-D leaf behind a matmul operand, if it is one.
fn const_weight(g: &Graph, consts: &[Option<u64>], r: Ref) -> Option<usize> {
    let leaf = match r {
        Ref::Leaf(i) => i,
        Ref::Op(j) => match &g.ops[j] {
            (node, Op::Reshape(_), refs) => match refs[0] {
                Ref::Leaf(i) => {
                    let to = node.shape();
                    let from = g.leaves[i].shape();
                    let lead = to.len().checked_sub(2)?;
                    (to[lead..] == *from && to[..lead].iter().all(|&d| d == 1)).then_some(i)?
                }
                _ => return None,
            },
            _ => return None,
        },
    };
    (consts[leaf].is_some() && g.leaves[leaf].shape().len() == 2).then_some(leaf)
}

fn f16_bytes(v: &[f16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

fn compile(g: &Graph, consts: &[Option<u64>], cfg: &AppleConfig) -> Option<Compiled> {
    use mil_spec::{
        encode_model, write_mlpackage, Block, DType as MDT, Feature, ModelMeta, TensorType,
        ValueType, WeightBin, NVT,
    };
    const BLOB: &str = "@model_path/weights/weight.bin";

    let started = Instant::now();
    let mut b = Block::new();
    let mut wb = WeightBin::new();
    let mut names: Vec<String> = Vec::with_capacity(g.leaves.len());
    let mut transposed: HashMap<usize, String> = HashMap::new();
    let mut inputs = Vec::new();
    let mut features = Vec::new();
    let mut fn_inputs = Vec::new();
    let mut leaf_data: HashMap<usize, Vec<f16>> = HashMap::new();

    for (i, leaf) in g.leaves.iter().enumerate() {
        let shape = dims(leaf.shape());
        if consts[i].is_some() {
            let data = leaf_f16(leaf);
            let off = wb.put(&format!("c{i}"), MDT::Fp16, &shape, &f16_bytes(&data));
            names.push(b.konst_blob(&format!("c{i}"), BLOB, off, MDT::Fp16, &shape));
            leaf_data.insert(i, data);
        } else {
            let name = format!("x{}", inputs.len());
            features.push(Feature {
                name: name.clone(),
                shape: shape.clone(),
                dtype: MDT::Fp16,
                is_state: false,
            });
            fn_inputs.push(NVT {
                name: name.clone(),
                ty: ValueType::Tensor(TensorType::f16(&shape)),
            });
            inputs.push(i);
            names.push(name);
        }
    }

    let mut out: Vec<String> = Vec::with_capacity(g.ops.len());
    let last = g.ops.len() - 1;
    for (k, (node, op, refs)) in g.ops.iter().enumerate() {
        let name = if k == last {
            "y".to_string()
        } else {
            format!("n{k}")
        };
        let shape = dims(node.shape());
        let arg = |r: &Ref| match *r {
            Ref::Leaf(i) => names[i].clone(),
            Ref::Op(j) => out[j].clone(),
        };
        let x = arg(&refs[0]);
        let v = match op {
            Op::Matmul => match const_weight(g, consts, refs[1]) {
                // A constant 2-D weight becomes `linear`, the form the planner
                // puts on the Neural Engine. Its weight is [out, in]. burn's
                // Linear unsqueezes the weight first, so look through
                // reshapes that only add leading ones.
                Some(i) => {
                    let w = match transposed.get(&i) {
                        Some(w) => w.clone(),
                        None => {
                            let s = g.leaves[i].shape();
                            let (kk, nn) = (s[0], s[1]);
                            let src = &leaf_data[&i];
                            let mut t = vec![f16::ZERO; kk * nn];
                            for r in 0..kk {
                                for c in 0..nn {
                                    t[c * kk + r] = src[r * nn + c];
                                }
                            }
                            let ts = [nn as i64, kk as i64];
                            let off = wb.put(&format!("c{i}t"), MDT::Fp16, &ts, &f16_bytes(&t));
                            let w = b.konst_blob(&format!("c{i}t"), BLOB, off, MDT::Fp16, &ts);
                            transposed.insert(i, w.clone());
                            w
                        }
                    };
                    b.linear(&x, &w, None, &shape, &name)
                }
                _ => b.matmul(&x, &arg(&refs[1]), false, &shape, &name),
            },
            Op::Binary(op) => {
                let y = arg(&refs[1]);
                match op {
                    Bin::Add => b.add(&x, &y, &shape, &name),
                    Bin::Sub => b.sub(&x, &y, &shape, &name),
                    Bin::Mul => b.mul(&x, &y, &shape, &name),
                    Bin::Div => b.real_div(&x, &y, &shape, &name),
                }
            }
            Op::Scalar(op, c) => {
                let cn = b.konst_f16(&format!("s{k}"), *c);
                match op {
                    Bin::Add => b.add(&x, &cn, &shape, &name),
                    Bin::Sub => b.sub(&x, &cn, &shape, &name),
                    Bin::Mul => b.mul(&x, &cn, &shape, &name),
                    Bin::Div => b.real_div(&x, &cn, &shape, &name),
                }
            }
            Op::Unary(u) => match u {
                Un::Exp => b.exp(&x, &shape, &name),
                Un::Log => b.log(&x, 0.0, &shape, &name),
                Un::Sqrt => b.sqrt(&x, &shape, &name),
                Un::Tanh => b.tanh(&x, &shape, &name),
                Un::Erf => b.erf(&x, &shape, &name),
                Un::Neg => b.neg(&x, &shape, &name),
                Un::Abs => b.abs(&x, &shape, &name),
            },
            Op::PowScalar(c) => {
                let cn = b.konst_f16(&format!("s{k}"), *c);
                b.pow(&x, &cn, &shape, &name)
            }
            Op::Reduce(r, dim) => {
                let axes = [*dim as i32];
                match r {
                    Red::Sum => b.reduce_sum(&x, &axes, true, &shape, &name),
                    Red::Mean => b.reduce_mean(&x, &axes, true, &shape, &name),
                    Red::Max => b.reduce_max(&x, &axes, true, &shape, &name),
                }
            }
            Op::Reshape(_) => b.reshape(&x, &shape, &name),
            Op::Permute(axes) => {
                let perm: Vec<i32> = axes.iter().map(|&a| a as i32).collect();
                b.transpose(&x, &perm, &shape, &name)
            }
            Op::Slice(ranges) => {
                let begin: Vec<i32> = ranges.iter().map(|&(b, _)| b as i32).collect();
                let size: Vec<i32> = ranges.iter().map(|&(_, n)| n as i32).collect();
                b.slice_by_size(&x, &begin, &size, &shape, &name)
            }
        };
        out.push(v);
    }
    b.outputs = vec![out[last].clone()];

    let target_shape = dims(g.ops[last].0.shape());
    let outputs = [Feature {
        name: "y".into(),
        shape: target_shape,
        dtype: MDT::Fp16,
        is_state: false,
    }];
    let spec = encode_model(
        &features,
        &outputs,
        &[],
        &b,
        &fn_inputs,
        &ModelMeta::new(9, "CoreML8").creator("burn-npu"),
    );
    let blob = wb.finish();

    // Content-addressed: same program and weights, same compiled model.
    let digest = {
        let mut h1 = std::collections::hash_map::DefaultHasher::new();
        let mut h2 = std::collections::hash_map::DefaultHasher::new();
        0x9e37_79b9u32.hash(&mut h2);
        spec.hash(&mut h1);
        blob.hash(&mut h1);
        spec.hash(&mut h2);
        blob.hash(&mut h2);
        format!("{:016x}{:016x}", h1.finish(), h2.finish())
    };
    let dir = match &cfg.cache_dir {
        Some(d) => d.join("coreml"),
        None => std::env::temp_dir().join(format!("burn-npu-{}", std::process::id())),
    };
    let compiled = dir.join(format!("{digest}.mlmodelc"));
    let pkg = dir.join(format!("{digest}.{}.mlpackage", std::process::id()));
    let cached = compiled.exists();
    if !cached {
        std::fs::create_dir_all(&dir).ok()?;
        write_mlpackage(&pkg, &spec, Some(&blob)).ok()?;
    }
    let pkg_c = CString::new(pkg.to_string_lossy().as_bytes()).ok()?;
    let compiled_c = CString::new(compiled.to_string_lossy().as_bytes()).ok()?;
    let mut placement = [-1i32; 3];
    let model = unsafe {
        npu_model_load(
            pkg_c.as_ptr(),
            compiled_c.as_ptr(),
            cfg.compute_units.code(),
            inputs.len() as i32,
            cfg.trace as i32,
            placement.as_mut_ptr(),
        )
    };
    if !cached {
        let _ = std::fs::remove_dir_all(&pkg);
        if cfg.cache_dir.is_some() {
            prune(&dir, cfg.cache_max_bytes);
        }
    } else {
        touch(&compiled);
    }
    COMPILES.fetch_add(1, Ordering::Relaxed);
    if cfg.trace {
        eprintln!(
            "burn-npu graph: {} ops, {} inputs, {} consts, {} in {:.0} ms, placement cpu={} gpu={} ane={}{}",
            g.ops.len(),
            inputs.len(),
            consts.iter().filter(|c| c.is_some()).count(),
            if cached { "loaded" } else { "compiled" },
            started.elapsed().as_secs_f64() * 1e3,
            placement[0],
            placement[1],
            placement[2],
            if model < 0 { " FAILED" } else { "" },
        );
    }
    (model >= 0).then_some(Compiled { model, inputs })
}

// ===========================================================================
// On-disk cache maintenance
// ===========================================================================

/// Mark a cached model as recently used.
fn touch(model: &std::path::Path) {
    if let Ok(f) = std::fs::File::open(model.join("model.mil")) {
        let _ = f.set_modified(std::time::SystemTime::now());
    }
}

fn dir_size(p: &std::path::Path) -> u64 {
    let mut total = 0;
    let mut stack = vec![p.to_path_buf()];
    while let Some(d) = stack.pop() {
        if let Ok(rd) = std::fs::read_dir(&d) {
            for e in rd.flatten() {
                match e.metadata() {
                    Ok(m) if m.is_dir() => stack.push(e.path()),
                    Ok(m) => total += m.len(),
                    Err(_) => {}
                }
            }
        }
    }
    total
}

/// Delete the least recently used compiled models until the cache fits.
fn prune(dir: &std::path::Path, max_bytes: u64) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<(std::time::SystemTime, u64, PathBuf)> = rd
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "mlmodelc"))
        .map(|e| {
            let p = e.path();
            let used = std::fs::metadata(p.join("model.mil"))
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            (used, dir_size(&p), p)
        })
        .collect();
    let mut total: u64 = entries.iter().map(|e| e.1).sum();
    entries.sort_by_key(|e| e.0);
    for (_, size, path) in entries {
        if total <= max_bytes {
            break;
        }
        if std::fs::remove_dir_all(&path).is_ok() {
            total = total.saturating_sub(size);
        }
    }
}
