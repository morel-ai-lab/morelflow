//! Tensor + autograd framework layer, PyTorch-shaped, ROCm-first.
//!
//! Design notes (the tradeoffs are deliberate and documented, not hidden):
//!
//! - **ROCm is the compute platform; CPU is the correctness oracle.**
//!   [`Device::Cpu`] tensors exist so operators can be gradchecked and
//!   models debugged locally. CPU kernels here are plain reference loops,
//!   intentionally not performance-tuned. [`Device::Rocm`] tensors dispatch
//!   to the hand-written HIP kernels in [`crate::rocm`] (feature `rocm`).
//! - **No silent fallback, ever.** An operator with no ROCm kernel panics
//!   with a `NotImplemented: ...` message naming the missing piece. It
//!   never quietly computes on CPU and pretends the GPU did it. The same
//!   applies to ROCm *backward*: every framework op below has a
//!   hand-written HIP backward (or differentiates through a composed
//!   form); the fused FlashAttention and fused delta-chunkwise
//!   kernels have hand-written backwards too and are opt-in via
//!   `MoreLFlashConfig` switches until GPU-verified, with the
//!   composed forms as the default/reference path.
//! - **ROCm storage is a persistent device allocation.** A ROCm tensor
//!   owns a real `hipMalloc` buffer (RAII: freed when the last handle
//!   sharing it drops); ops launch kernels directly on those buffers
//!   and allocate a fresh output buffer — no host staging, no
//!   per-op upload/download, no per-op synchronization. Host access is
//!   explicit and priced: [`Tensor::data`]/[`Tensor::item`] on a ROCm
//!   tensor synchronize the device and download (a full copy for
//!   `data()`), [`Tensor::to`] copies host<->device with `hipMemcpy`,
//!   and the optimizer/`load_state_dict` host-write path downloads,
//!   edits, and re-uploads per parameter. Gradients are tensors on the
//!   same device as their parameter, so `backward()` stays on device
//!   end to end; only reading `.grad().data()` syncs.
//! - **Memory lifetime / release timing.** Intermediates live as long
//!   as some handle or autograd node references them. Under
//!   `no_grad()` (inference), a MoreLFlash forward frees each
//!   intermediate as soon as the block that produced it returns —
//!   peak is roughly parameters + one block's working set (residual
//!   stream, qkv/ffn activations, per-chunk delta matrices; the
//!   chunk outputs are retained until `cat`, and attention scores
//!   `[B,H,T,T]` exist transiently inside SDPA). With grad enabled,
//!   the tape retains every op's parents (and saved tensors like
//!   softmax probabilities) until the loss and graph are dropped, so
//!   a training step holds all layers' activations plus parameters
//!   and gradients (default config: 290.7M params = ~1.16 GB in f32,
//!   the same again for grads; composed SDPA additionally retains
//!   `[B,H,T,T]` scores/probabilities per Transformer layer, which
//!   dominates at long sequence lengths — there is no gradient
//!   checkpointing yet). `zero_grad()` releases gradient buffers;
//!   dropping the loss releases the graph. No caching allocator yet:
//!   every op output is a fresh `hipMalloc`/`hipFree` pair, which is
//!   correct but not yet a performance design, and **no GPU
//!   performance is claimed** until measured on hardware.
//! - **Errors panic** (shape mismatch, bad dim, device mismatch), the Rust
//!   analogue of PyTorch raising. Recoverable, expected failures
//!   (`load_state_dict`, file IO) return [`crate::Result`] instead.
//!   A ROCm allocation failure (no GPU, out of memory) panics with the
//!   raw `hipError_t` code — it never falls back to CPU storage.
//! - **Autograd** is a define-by-run tape: each op that sees a
//!   `requires_grad` input (outside [`no_grad`]) records its parents and a
//!   backward closure taking/returning [`Tensor`] gradients on the
//!   op's device. `backward()` walks the graph in reverse topological
//!   order and *accumulates* into `.grad()` (PyTorch semantics; call
//!   `zero_grad()` between steps). Two deliberate deviations: intermediate
//!   tensors also retain their grad (like `retain_grad()` everywhere), and
//!   the graph is always retained, so a second `backward()` accumulates a
//!   second time.
//! - **Performance target (not yet measured):** decayaf MoreLFlash
//!   training on a W7900D (gfx1100) at **>= 30k tok/s**, vs ~18k for
//!   PyTorch-ROCm eager without compile (~1.67x). Nothing in this
//!   crate claims that number today; HIP has not run on a GPU yet.
//!   The path there, in order: bf16 compute with f32 accumulation
//!   (below), WMMA bf16 GEMM on gfx1100 as the default matrix path
//!   (MFMA is the gfx942 variant; the f32 tiled GEMM here is the
//!   correctness fallback), fused elementwise chains
//!   (`functional::{qkv_tanh_split_heads, split_silu_mul, tap_conv,
//!   rope_bhtd, delta_chunk_prepare, sigmoid_affine,
//!   fused_add_rms_norm}`), a fused chunkwise delta kernel, device
//!   AdamW, a caching allocator with stable addresses, and HIP Graph
//!   capture of the training step (stream plumbing exists in
//!   [`crate::rocm`]; capture blockers are listed there).
//! - **bf16 strategy (autocast-shaped).** Master weights, gradients,
//!   and optimizer state stay **f32**; compute operands convert to
//!   **bf16 storage** at explicit points ([`Tensor::to_bf16`] /
//!   [`Tensor::to_f32`], differentiable casts; grads widen back to
//!   f32). ROCm bf16 tensors hold true u16 device storage
//!   (`Storage::RocmBf16`); CPU bf16 is rounded f32 storage with a
//!   tag (oracle only). Landed bf16 compute: cast kernels, rms_norm,
//!   silu_mul, fused_add_rms_norm (forward; backward is explicit
//!   `NotImplemented`), and the bf16 GEMM dispatch + Linear autocast
//!   path ([`Tensor::matmul_trans_b_bf16`] /
//!   `functional::linear_bf16`): f32 master weight and activations
//!   cast to bf16 storage, WMMA (gfx1100) / MFMA (gfx942) or tiled
//!   bf16 GEMM with f32 accumulation and f32 output, backward composed
//!   from bf16 GEMMs (grad cast to bf16 for dA; dW accumulated in f32
//!   from bf16 operands). It is opt-in
//!   (`MoreLFlashConfig::bf16_linear`, default off): the default
//!   training path is still f32 compute. Known gaps to the 30k
//!   target, in closing order: (1) bf16 GEMM trans_a/batched and the
//!   bf16 weight cache have landed (dW no longer transposes the grad;
//!   weight casts are cached per tensor version and invalidated by
//!   optimizer steps / in-place writes — see
//!   [`Tensor::matmul_trans_b_bf16`]), (2) bf16 backward for
//!   rms_norm/silu_mul/fused_add_rms_norm/split_silu_mul has landed
//!   (f32 grads out, autocast shape), (3) bf16 variants of the
//!   remaining fused chains (qkv split, tap conv, RoPE) and bf16
//!   logits into the fused CE, (4) norms/softmax/CE accumulation
//!   staying f32 by design (accumulation-sensitive).
//! - **Layout serves GEMM.** Linear weights stay `[out, in]`
//!   row-major and the GEMM reads them trans_b in place (no
//!   transpose copy, f32 or bf16). Head-major `[B,H,T,dh]` is the
//!   delta/attention layout (batch = B*H for batched GEMM/triangular
//!   solve); `qkv_tanh_split_heads` produces it directly from the
//!   `[B,T,3D]` projection output instead of permute-copying.
//! - `Clone` shares storage (PyTorch semantics): mutating through an
//!   optimizer or `load_state_dict` is visible through every clone.
//!   `reshape`/`view`/`unsqueeze`/`squeeze` are views sharing the same
//!   allocation. [`Tensor::detach`] copies data into a fresh tensor
//!   (device-to-device copy on ROCm) with no history.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

/// Caching-allocator size-class policy (pure logic, CPU-tested; the
/// allocator itself lives in `crate::rocm`). Blocks are bucketed by
/// exact size class and reused only within the class: deterministic
/// addresses for a repeating allocation sequence (HIP Graph
/// capture), bounded internal fragmentation, no splitting/coalescing
/// complexity. Small blocks round to 512B (PyTorch's small pool),
/// large blocks to 1MiB (training tensors repeat exact shapes, so
/// rounding mainly absorbs minor shape jitter).
#[allow(dead_code)] // used by crate::rocm under the rocm feature
pub(crate) mod alloc_policy {
    /// Size class (bucket key / allocated capacity) for `bytes`.
    pub fn size_class(bytes: usize) -> usize {
        const SMALL_MAX: usize = 1 << 20;
        if bytes <= SMALL_MAX {
            bytes.div_ceil(512) * 512
        } else {
            bytes.div_ceil(1 << 20) << 20
        }
    }

    #[cfg(test)]
    mod tests {
        use super::size_class;

        #[test]
        fn size_classes_round_up_and_are_stable() {
            assert_eq!(size_class(1), 512);
            assert_eq!(size_class(512), 512);
            assert_eq!(size_class(513), 1024);
            assert_eq!(size_class(1 << 20), 1 << 20);
            // Just over 1MiB rounds to the next whole MiB.
            assert_eq!(size_class((1 << 20) + 1), 2 << 20);
            // Training shapes: logits f32 16384x32768, weight 3072x1024 bf16.
            assert_eq!(size_class(16384 * 32768 * 4), 16384 * 32768 * 4);
            assert_eq!(size_class(3072 * 1024 * 2), 6 << 20);
            // Idempotent: a class maps to itself (bucket key stability).
            for bytes in [1usize, 100, 4096, 100_000, 5_000_000, 123_456_789] {
                assert_eq!(size_class(size_class(bytes)), size_class(bytes));
                assert!(size_class(bytes) >= bytes);
            }
        }
    }
}

/// Compute device. ROCm is the first-class platform; CPU is the local
/// correctness oracle / test stand-in.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Device {
    Cpu,
    Rocm,
}

/// Element type tag. On ROCm, `Bf16` tensors hold true bf16 (u16)
/// device storage; on CPU they hold bf16-rounded f32 values. Master
/// weights/grads/optimizer state are f32 (see module docs).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum DType {
    F32,
    Bf16,
}

/// Round an f32 to bf16 precision (round-to-nearest-even on the truncated
/// mantissa), returned as f32.
pub fn f32_to_bf16_rounded(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb) & 0xffff_0000;
    f32::from_bits(rounded)
}

/// The bf16 bit pattern of `x` (round-to-nearest-even).
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    (f32_to_bf16_rounded(x).to_bits() >> 16) as u16
}

/// Widen a bf16 bit pattern back to f32 (exact).
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

thread_local! {
    static NO_GRAD_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Run `f` with autograd recording disabled (PyTorch `torch.no_grad()`).
/// Outputs of ops inside do not require grad and record no history, even
/// from `requires_grad` inputs. Nests correctly; restores on panic.
pub fn no_grad<T>(f: impl FnOnce() -> T) -> T {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            NO_GRAD_DEPTH.with(|d| d.set(d.get() - 1));
        }
    }
    NO_GRAD_DEPTH.with(|d| d.set(d.get() + 1));
    let _guard = Guard;
    f()
}

/// Whether autograd recording is currently enabled on this thread.
pub fn grad_enabled() -> bool {
    NO_GRAD_DEPTH.with(|d| d.get() == 0)
}

/// Backward closure: grad-output tensor (on the op's device) ->
/// per-parent grad tensors (`None` = no gradient needed for that
/// parent). Runs under `no_grad`, so closures may compose Tensor ops.
type BackwardFn = Box<dyn Fn(&Tensor) -> Vec<Option<Tensor>>>;

// ---- launch accounting / profiling (30k tok/s audit) ------------------------
//
// Every ROCm dispatch launch is counted by category so the launch
// audit in docs/BENCHMARK.md is reproducible on hardware instead of
// only statically derived: enable with `MOREL_FLOW_PROFILE=1` or
// [`launch_profile::set_enabled`], run one step, read
// [`launch_profile::snapshot`]. Default off: the only cost is one
// relaxed atomic load per dispatch (near-zero; no timing, no bytes
// accounting). When on, each dispatch also records host enqueue
// wall time (NOT GPU kernel time — use rocprof for that; see
// BENCHMARK.md) and, where the dispatch knows tensor sizes, an
// HBM-traffic estimate (bytes read+written by the kernel, ignoring
// cache reuse; a lower bound where a dispatch does not report).
pub mod launch_profile {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    /// Launch categories for the audit. Delta/attention internals are
    /// bucketed by subsystem (their internal GEMMs/elementwise ops
    /// count there, not under Gemm/Elementwise) so the table shows
    /// where fragmentation lives; casts count as Elementwise;
    /// permute/narrow/cat/memset/memcpy/embedding-gather count as
    /// CopySync.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Category {
        Gemm,
        FusedChain,
        Delta,
        Attention,
        Elementwise,
        Norm,
        CrossEntropy,
        Optimizer,
        CopySync,
    }

    impl Category {
        pub const ALL: [Category; 9] = [
            Category::Gemm,
            Category::FusedChain,
            Category::Delta,
            Category::Attention,
            Category::Elementwise,
            Category::Norm,
            Category::CrossEntropy,
            Category::Optimizer,
            Category::CopySync,
        ];
        pub fn name(self) -> &'static str {
            match self {
                Category::Gemm => "gemm",
                Category::FusedChain => "fused_chain",
                Category::Delta => "delta",
                Category::Attention => "attention",
                Category::Elementwise => "elementwise",
                Category::Norm => "norm",
                Category::CrossEntropy => "cross_entropy",
                Category::Optimizer => "optimizer",
                Category::CopySync => "copy_sync",
            }
        }
        fn idx(self) -> usize {
            self as usize
        }
    }

    /// Point-in-time counters. `host_dispatch_ns` is host enqueue
    /// time summed over dispatches in the category (profiling on
    /// only); `hbm_bytes_est` is the reported traffic estimate.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Snapshot {
        pub launches: [u64; 9],
        pub host_dispatch_ns: [u64; 9],
        pub hbm_bytes_est: [u64; 9],
        /// Host synchronizations (device sync / blocking copies).
        pub syncs: u64,
    }

    impl Snapshot {
        pub fn total_launches(&self) -> u64 {
            self.launches.iter().sum()
        }
        pub fn launches_of(&self, c: Category) -> u64 {
            self.launches[c.idx()]
        }
        /// `self - earlier` (saturating), for per-step deltas.
        pub fn delta_since(&self, earlier: &Snapshot) -> Snapshot {
            let mut out = Snapshot::default();
            for i in 0..9 {
                out.launches[i] = self.launches[i].saturating_sub(earlier.launches[i]);
                out.host_dispatch_ns[i] =
                    self.host_dispatch_ns[i].saturating_sub(earlier.host_dispatch_ns[i]);
                out.hbm_bytes_est[i] =
                    self.hbm_bytes_est[i].saturating_sub(earlier.hbm_bytes_est[i]);
            }
            out.syncs = self.syncs.saturating_sub(earlier.syncs);
            out
        }
        /// One-line JSON object keyed by category name.
        pub fn to_json(&self) -> String {
            let mut s = String::from("{");
            for (i, c) in Category::ALL.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(&format!(
                    "\"{}\": {{\"launches\": {}, \"host_dispatch_ms\": {:.3}, \
                     \"hbm_bytes_est\": {}}}",
                    c.name(),
                    self.launches[i],
                    self.host_dispatch_ns[i] as f64 / 1e6,
                    self.hbm_bytes_est[i]
                ));
            }
            s.push_str(&format!(
                ", \"total_launches\": {}, \"syncs\": {}}}",
                self.total_launches(),
                self.syncs
            ));
            s
        }
    }

    static ENABLED: AtomicBool = AtomicBool::new(false);
    static ENV_CHECKED: AtomicBool = AtomicBool::new(false);
    static LAUNCHES: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
    static HOST_NS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
    static HBM_BYTES: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
    static SYNCS: AtomicU64 = AtomicU64::new(0);

    fn env_enabled() -> bool {
        if !ENV_CHECKED.swap(true, Ordering::Relaxed) {
            if std::env::var_os("MOREL_FLOW_PROFILE").is_some() {
                ENABLED.store(true, Ordering::Relaxed);
            }
        }
        ENABLED.load(Ordering::Relaxed)
    }

    pub fn set_enabled(on: bool) {
        ENV_CHECKED.store(true, Ordering::Relaxed);
        ENABLED.store(on, Ordering::Relaxed);
    }

    pub fn enabled() -> bool {
        env_enabled()
    }

    pub fn reset() {
        for i in 0..9 {
            LAUNCHES[i].store(0, Ordering::Relaxed);
            HOST_NS[i].store(0, Ordering::Relaxed);
            HBM_BYTES[i].store(0, Ordering::Relaxed);
        }
        SYNCS.store(0, Ordering::Relaxed);
    }

    pub fn snapshot() -> Snapshot {
        let mut out = Snapshot::default();
        for i in 0..9 {
            out.launches[i] = LAUNCHES[i].load(Ordering::Relaxed);
            out.host_dispatch_ns[i] = HOST_NS[i].load(Ordering::Relaxed);
            out.hbm_bytes_est[i] = HBM_BYTES[i].load(Ordering::Relaxed);
        }
        out.syncs = SYNCS.load(Ordering::Relaxed);
        out
    }

    /// Record `n` launches in `c` with an HBM-traffic estimate.
    /// No-op (one atomic load) when profiling is off.
    #[allow(dead_code)] // dispatch-side; unused without rocm feature
    pub(crate) fn record(c: Category, n: u64, hbm_bytes_est: u64) {
        if !env_enabled() {
            return;
        }
        LAUNCHES[c.idx()].fetch_add(n, Ordering::Relaxed);
        if hbm_bytes_est > 0 {
            HBM_BYTES[c.idx()].fetch_add(hbm_bytes_est, Ordering::Relaxed);
        }
    }

    #[allow(dead_code)] // dispatch-side; unused without rocm feature
    pub(crate) fn record_sync() {
        if env_enabled() {
            SYNCS.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Time a dispatch closure (host enqueue time) when profiling.
    #[allow(dead_code)] // dispatch-side; unused without rocm feature
    pub(crate) fn timed<T>(c: Category, f: impl FnOnce() -> T) -> T {
        if !env_enabled() {
            return f();
        }
        let t0 = std::time::Instant::now();
        let out = f();
        HOST_NS[c.idx()].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        out
    }

    /// Category for a dispatch op name (the `run("...")` strings in
    /// `rocm_dispatch`). Unknown names bucket as Elementwise so a new
    /// kernel is still counted, never dropped.
    #[allow(dead_code)] // dispatch-side; unused without rocm feature
    pub(crate) fn category_of(op: &str) -> Category {
        match op {
            "gemm" | "gemm_bf16" | "gemm_bf16_ex" | "gemm_bf16_epilogue"
            | "gemm_bf16_epilogue_bf16_out" => Category::Gemm,
            "delta_chunkwise" | "delta_chunkwise_backward" | "delta_chunk_prepare"
            | "delta_chunk_prepare_backward" | "triangular_solve" | "cumsum"
            | "l2_normalize_rows" | "l2_normalize_backward" => Category::Delta,
            "flash_attention" | "flash_attention_backward" | "attention_causal"
            | "softmax_rows" | "softmax_backward" => Category::Attention,
            "qkv_tanh_split_heads" | "qkv_tanh_split_heads_backward" | "split_silu_mul"
            | "split_silu_mul_backward" | "split_silu_mul_bf16"
            | "split_silu_mul_bf16_backward" | "tap_conv" | "tap_conv_backward"
            | "rope_bhtd" | "rope" | "silu_mul" | "silu_mul_backward" | "silu_mul_bf16"
            | "silu_mul_bf16_backward" => Category::FusedChain,
            "rms_norm" | "rms_norm_backward" | "rms_norm_bf16" | "rms_norm_bf16_backward"
            | "fused_add_rms_norm" | "fused_add_rms_norm_backward"
            | "fused_add_rms_norm_bf16" | "fused_add_rms_norm_bf16_backward" => {
                Category::Norm
            }
            "cross_entropy" | "cross_entropy_backward" | "cross_entropy_fused"
            | "cross_entropy_fused_backward" | "cross_entropy_fused_bf16"
            | "cross_entropy_fused_backward_bf16" | "log_softmax_rows"
            | "log_softmax_backward" => Category::CrossEntropy,
            "adamw_f32" | "adamw_packed" | "grad_norm_sq_partials" | "grad_norm_reduce"
            | "grad_clip_scale" | "grad_clip_packed" | "packed_grad_add" => {
                Category::Optimizer
            }
            "strided_copy" | "reduce_to_shape" | "embedding" | "embedding_backward"
            | "tril_mask" => Category::CopySync,
            _ => Category::Elementwise,
        }
    }

    /// Log sink for profile reports. Reserved integration point for
    /// the framework log module: profiling code emits through this
    /// trait instead of printing, so the log module can route,
    /// format, and level-filter reports without this module
    /// depending on it. Until then, callers pass a closure or a
    /// no-op sink.
    pub trait LaunchProfileSink {
        fn on_launch_profile(&self, label: &str, snapshot: &Snapshot);
    }

    impl<F: Fn(&str, &Snapshot)> LaunchProfileSink for F {
        fn on_launch_profile(&self, label: &str, snapshot: &Snapshot) {
            self(label, snapshot);
        }
    }

    /// Emit the current snapshot to `sink` under `label`.
    pub fn emit_to_sink<S: LaunchProfileSink>(sink: &S, label: &str) {
        sink.on_launch_profile(label, &snapshot());
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn categories_cover_dispatch_names() {
            assert_eq!(category_of("gemm_bf16_ex"), Category::Gemm);
            assert_eq!(category_of("delta_chunkwise"), Category::Delta);
            assert_eq!(category_of("flash_attention_backward"), Category::Attention);
            assert_eq!(category_of("qkv_tanh_split_heads"), Category::FusedChain);
            assert_eq!(category_of("fused_add_rms_norm"), Category::Norm);
            assert_eq!(category_of("cross_entropy_fused"), Category::CrossEntropy);
            assert_eq!(category_of("adamw_packed"), Category::Optimizer);
            assert_eq!(category_of("strided_copy"), Category::CopySync);
            assert_eq!(category_of("unary"), Category::Elementwise);
            assert_eq!(category_of("some_future_kernel"), Category::Elementwise);
        }

        #[test]
        fn snapshot_delta_and_json() {
            let mut a = Snapshot::default();
            a.launches[0] = 10;
            a.syncs = 2;
            let mut b = a;
            b.launches[0] = 25;
            b.launches[8] = 3;
            b.syncs = 5;
            let d = b.delta_since(&a);
            assert_eq!(d.total_launches(), 18);
            assert_eq!(d.syncs, 3);
            assert!(d.to_json().contains("\"total_launches\": 18"));
        }
    }
}

struct GradFn {
    parents: Vec<Tensor>,
    backward: BackwardFn,
}

/// The device allocation behind a ROCm tensor. Without the `rocm`
/// feature this is an uninhabited placeholder: ROCm tensors cannot be
/// constructed, and every path that would need one panics
/// `NotImplemented` first.
#[cfg(feature = "rocm")]
pub(crate) type DeviceStorage = crate::rocm::DeviceBuffer;
#[cfg(feature = "rocm")]
pub(crate) type DeviceStorageU16 = crate::rocm::DeviceBufferU16;
#[cfg(not(feature = "rocm"))]
pub(crate) struct DeviceStorage {
    _private: (),
}
#[cfg(not(feature = "rocm"))]
pub(crate) struct DeviceStorageU16 {
    _private: (),
}

/// Tensor storage: host vector (shared, so views/clones alias) or a
/// persistent ROCm device allocation (shared `Rc`, freed by RAII when
/// the last handle drops).
#[derive(Clone)]
pub(crate) enum Storage {
    Host(Rc<RefCell<Vec<f32>>>),
    // Never constructed without the rocm feature (by design).
    #[cfg_attr(not(feature = "rocm"), allow(dead_code))]
    Rocm(Rc<DeviceStorage>),
    /// True bf16 storage (u16 bits) on ROCm: the autocast compute
    /// dtype. Master weights, grads, and optimizer state stay f32;
    /// activations/GEMM operands convert through `Tensor::to_bf16`.
    #[cfg_attr(not(feature = "rocm"), allow(dead_code))]
    RocmBf16(Rc<DeviceStorageU16>),
}

impl Storage {
    pub(crate) fn host(data: Vec<f32>) -> Storage {
        Storage::Host(Rc::new(RefCell::new(data)))
    }

    pub(crate) fn device(&self) -> Device {
        match self {
            Storage::Host(_) => Device::Cpu,
            Storage::Rocm(_) | Storage::RocmBf16(_) => Device::Rocm,
        }
    }

    pub(crate) fn is_bf16(&self) -> bool {
        matches!(self, Storage::RocmBf16(_))
    }

    pub(crate) fn numel(&self) -> usize {
        match self {
            Storage::Host(v) => v.borrow().len(),
            Storage::Rocm(buf) => {
                #[cfg(feature = "rocm")]
                {
                    buf.len()
                }
                #[cfg(not(feature = "rocm"))]
                {
                    let _ = buf;
                    unreachable!("ROCm storage without the rocm feature")
                }
            }
            Storage::RocmBf16(buf) => {
                #[cfg(feature = "rocm")]
                {
                    buf.len()
                }
                #[cfg(not(feature = "rocm"))]
                {
                    let _ = buf;
                    unreachable!("ROCm storage without the rocm feature")
                }
            }
        }
    }

    /// Fresh device allocation of `numel` elements. Panics with the
    /// raw hipError_t on failure (no GPU / OOM) — never CPU fallback.
    pub(crate) fn alloc_device(numel: usize, zero: bool) -> Storage {
        #[cfg(feature = "rocm")]
        {
            if zero && numel > 0 {
                // hipMemsetAsync launch.
                launch_profile::record(
                    launch_profile::Category::CopySync,
                    1,
                    (numel * 4) as u64,
                );
            }
            let buf = if zero {
                crate::rocm::DeviceBuffer::zeros(numel)
            } else {
                crate::rocm::DeviceBuffer::new(numel)
            };
            match buf {
                Ok(buf) => Storage::Rocm(Rc::new(buf)),
                Err(e) => panic!(
                    "ROCm device allocation of {numel} f32 elements failed: {e} \
                     (is a GPU present and enough memory free? refusing silent CPU fallback)"
                ),
            }
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (numel, zero);
            not_implemented(
                "Device::Rocm requested but this build has no `rocm` feature; \
                 rebuild with --features rocm (no silent CPU fallback)"
                    .to_string(),
            )
        }
    }

    /// Fresh bf16 device allocation of `numel` elements.
    pub(crate) fn alloc_device_bf16(numel: usize) -> Storage {
        #[cfg(feature = "rocm")]
        {
            match crate::rocm::DeviceBufferU16::new(numel) {
                Ok(buf) => Storage::RocmBf16(Rc::new(buf)),
                Err(e) => panic!(
                    "ROCm bf16 device allocation of {numel} elements failed: {e} \
                     (refusing silent CPU fallback)"
                ),
            }
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = numel;
            not_implemented(
                "Device::Rocm requested but this build has no `rocm` feature; \
                 rebuild with --features rocm (no silent CPU fallback)"
                    .to_string(),
            )
        }
    }

    /// Storage holding `data` on `device` (uploads for ROCm).
    pub(crate) fn from_host_on_device(data: &[f32], device: Device) -> Storage {
        match device {
            Device::Cpu => Storage::host(data.to_vec()),
            Device::Rocm => {
                let storage = Storage::alloc_device(data.len(), false);
                storage.write_host(data);
                storage
            }
        }
    }

    /// Independent copy of the contents on the same device
    /// (device-to-device `hipMemcpy` for ROCm, no host round-trip).
    pub(crate) fn copy(&self) -> Storage {
        match self {
            Storage::Host(v) => Storage::host(v.borrow().clone()),
            Storage::Rocm(_) => {
                launch_profile::record(
                    launch_profile::Category::CopySync,
                    1,
                    (self.numel() * 8) as u64,
                );
                let out = Storage::alloc_device(self.numel(), false);
                #[cfg(feature = "rocm")]
                {
                    out.buffer()
                        .copy_from_device(self.buffer())
                        .unwrap_or_else(|e| panic!("ROCm device-to-device copy failed: {e}"));
                }
                out
            }
            Storage::RocmBf16(_) => {
                launch_profile::record(
                    launch_profile::Category::CopySync,
                    1,
                    (self.numel() * 4) as u64,
                );
                let out = Storage::alloc_device_bf16(self.numel());
                #[cfg(feature = "rocm")]
                {
                    out.buffer_u16()
                        .copy_from_device(self.buffer_u16())
                        .unwrap_or_else(|e| panic!("ROCm bf16 device-to-device copy failed: {e}"));
                }
                out
            }
        }
    }

    /// Copy of the contents migrated to `device` (real `hipMemcpy`
    /// host<->device; same-device is [`Storage::copy`]).
    pub(crate) fn migrate(&self, device: Device) -> Storage {
        if device == self.device() {
            return self.copy();
        }
        match device {
            Device::Rocm => Storage::from_host_on_device(&self.to_host(), Device::Rocm),
            Device::Cpu => Storage::host(self.to_host()),
        }
    }

    /// Download the full contents to host. For ROCm this synchronizes
    /// the device first — an explicit, priced host access, never done
    /// implicitly by ops.
    pub(crate) fn to_host(&self) -> Vec<f32> {
        match self {
            Storage::Host(v) => v.borrow().clone(),
            Storage::Rocm(_) => {
                #[cfg(feature = "rocm")]
                {
                    launch_profile::record_sync();
                    launch_profile::record(
                        launch_profile::Category::CopySync,
                        1,
                        (self.numel() * 4) as u64,
                    );
                    crate::rocm::synchronize()
                        .unwrap_or_else(|e| panic!("ROCm synchronize before download failed: {e}"));
                    let mut host = vec![0.0f32; self.numel()];
                    self.buffer()
                        .copy_to_host(&mut host)
                        .unwrap_or_else(|e| panic!("ROCm device-to-host copy failed: {e}"));
                    host
                }
                #[cfg(not(feature = "rocm"))]
                {
                    unreachable!("ROCm storage without the rocm feature")
                }
            }
            Storage::RocmBf16(_) => {
                #[cfg(feature = "rocm")]
                {
                    crate::rocm::synchronize()
                        .unwrap_or_else(|e| panic!("ROCm synchronize before download failed: {e}"));
                    let mut bits = vec![0u16; self.numel()];
                    self.buffer_u16()
                        .copy_to_host(&mut bits)
                        .unwrap_or_else(|e| panic!("ROCm bf16 device-to-host copy failed: {e}"));
                    bits.iter().map(|b| bf16_bits_to_f32(*b)).collect()
                }
                #[cfg(not(feature = "rocm"))]
                {
                    unreachable!("ROCm storage without the rocm feature")
                }
            }
        }
    }

    /// Overwrite the contents from host data (uploads for ROCm).
    pub(crate) fn write_host(&self, data: &[f32]) {
        assert_eq!(
            data.len(),
            self.numel(),
            "write_host: {} elements for storage of {}",
            data.len(),
            self.numel()
        );
        match self {
            Storage::Host(v) => v.borrow_mut().copy_from_slice(data),
            Storage::Rocm(_) => {
                #[cfg(feature = "rocm")]
                {
                    launch_profile::record_sync();
                    launch_profile::record(
                        launch_profile::Category::CopySync,
                        1,
                        (data.len() * 4) as u64,
                    );
                    self.buffer()
                        .copy_from_host(data)
                        .unwrap_or_else(|e| panic!("ROCm host-to-device copy failed: {e}"));
                }
                #[cfg(not(feature = "rocm"))]
                {
                    unreachable!("ROCm storage without the rocm feature")
                }
            }
            Storage::RocmBf16(_) => {
                #[cfg(feature = "rocm")]
                {
                    let bits: Vec<u16> =
                        data.iter().map(|v| f32_to_bf16_bits(*v)).collect();
                    self.buffer_u16()
                        .copy_from_host(&bits)
                        .unwrap_or_else(|e| panic!("ROCm bf16 host-to-device copy failed: {e}"));
                }
                #[cfg(not(feature = "rocm"))]
                {
                    unreachable!("ROCm storage without the rocm feature")
                }
            }
        }
    }

    /// First `n` elements on host (Debug preview; downloads only the
    /// prefix for ROCm, after a synchronize).
    pub(crate) fn preview(&self, n: usize) -> Vec<f32> {
        match self {
            Storage::Host(v) => v.borrow().iter().take(n).copied().collect(),
            Storage::Rocm(_) => {
                #[cfg(feature = "rocm")]
                {
                    let take = n.min(self.numel());
                    let mut host = vec![0.0f32; take];
                    crate::rocm::synchronize()
                        .unwrap_or_else(|e| panic!("ROCm synchronize before preview failed: {e}"));
                    self.buffer()
                        .copy_prefix_to_host(&mut host)
                        .unwrap_or_else(|e| panic!("ROCm preview download failed: {e}"));
                    host
                }
                #[cfg(not(feature = "rocm"))]
                {
                    unreachable!("ROCm storage without the rocm feature")
                }
            }
            Storage::RocmBf16(_) => self.to_host().into_iter().take(n).collect(),
        }
    }

    #[cfg(feature = "rocm")]
    pub(crate) fn buffer(&self) -> &crate::rocm::DeviceBuffer {
        match self {
            Storage::Rocm(buf) => buf,
            Storage::Host(_) => panic!("internal: device buffer requested for host storage"),
            Storage::RocmBf16(_) => {
                panic!("internal: f32 device buffer requested for bf16 storage")
            }
        }
    }

    /// Mutable buffer access for a freshly allocated, uniquely owned
    /// output storage (kernel launch target). Panics if shared — op
    /// outputs must be fresh allocations, never aliases of inputs.
    #[cfg(feature = "rocm")]
    pub(crate) fn buffer_mut(&mut self) -> &mut crate::rocm::DeviceBuffer {
        match self {
            Storage::Rocm(rc) => Rc::get_mut(rc)
                .expect("internal: kernel output storage must be uniquely owned"),
            Storage::Host(_) => panic!("internal: device buffer requested for host storage"),
            Storage::RocmBf16(_) => {
                panic!("internal: f32 device buffer requested for bf16 storage")
            }
        }
    }

    #[cfg(feature = "rocm")]
    pub(crate) fn buffer_u16(&self) -> &crate::rocm::DeviceBufferU16 {
        match self {
            Storage::RocmBf16(buf) => buf,
            _ => panic!("internal: bf16 device buffer requested for non-bf16 storage"),
        }
    }

    #[cfg(feature = "rocm")]
    pub(crate) fn buffer_u16_mut(&mut self) -> &mut crate::rocm::DeviceBufferU16 {
        match self {
            Storage::RocmBf16(rc) => Rc::get_mut(rc)
                .expect("internal: kernel output storage must be uniquely owned"),
            _ => panic!("internal: bf16 device buffer requested for non-bf16 storage"),
        }
    }
}

struct Inner {
    shape: Vec<usize>,
    storage: RefCell<Storage>,
    dtype: Cell<DType>,
    requires_grad: Cell<bool>,
    /// In-place mutation counter (PyTorch `tensor._version` analogue):
    /// bumped by every in-place write path (optimizer step,
    /// `with_data_mut`, `set_data_host`, device migration). The bf16
    /// weight cache keys on (tensor id, version), so any bump
    /// invalidates the cached cast. Direct device writes that bypass
    /// the Tensor layer (raw `crate::rocm` calls on a borrowed
    /// buffer) must call `Tensor::bump_version` themselves.
    version: Cell<u64>,
    /// Accumulated gradient as a tensor on the same device (device
    /// resident for ROCm parameters, so backward never syncs).
    grad: RefCell<Option<Tensor>>,
    grad_fn: RefCell<Option<Rc<GradFn>>>,
}

/// A dense f32 tensor with optional autograd history. See module docs.
#[derive(Clone)]
pub struct Tensor {
    inner: Rc<Inner>,
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // NOTE: for ROCm tensors this synchronizes and downloads an
        // 8-element preview (not the whole tensor).
        let preview = self.inner.storage.borrow().preview(8);
        write!(
            f,
            "Tensor(shape={:?}, device={:?}, dtype={:?}, requires_grad={}, data={:?}{})",
            self.inner.shape,
            self.device(),
            self.dtype(),
            self.requires_grad(),
            preview,
            if self.numel() > 8 { ", ..." } else { "" }
        )
    }
}

pub(crate) fn numel_of(shape: &[usize]) -> usize {
    shape.iter().product()
}

pub(crate) fn strides_of(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Normalize a possibly-negative dim against `ndim`; panics like PyTorch.
pub(crate) fn norm_dim(dim: i32, ndim: usize, op: &str) -> usize {
    let d = if dim < 0 { dim + ndim as i32 } else { dim };
    assert!(
        d >= 0 && (d as usize) < ndim,
        "{op}: dimension {dim} out of range for tensor with {ndim} dims"
    );
    d as usize
}

fn not_implemented(what: String) -> ! {
    panic!("NotImplemented: {what}")
}

/// HIP Graph whole-step capture: preconditions + state machine.
///
/// Pure logic (CPU-tested); the HIP calls live in `crate::rocm`
/// (`capture_graph`). Capture is only sound when every address and
/// launch config inside the region repeats exactly on replay:
/// static batch/seq/accum shapes, ids/targets pre-uploaded
/// ([`PreuploadedBatch`], updated outside capture), allocator
/// warmed by identical warmup steps (cache-only allocation during
/// capture), no host synchronization or downloads inside the region
/// (loss `.item()`, clip-norm readback stay outside), and packed
/// optimizer descriptors already uploaded (their pointer tables
/// must not change). Violations are explicit errors at plan
/// validation or capture time — never a silent fallback to
/// uncaptured execution.
pub mod graph_capture {
    use crate::error::{Error, Result};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct GraphCapturePlan {
        pub batch: usize,
        pub seq: usize,
        pub accum: usize,
        /// Identical-shape warmup steps run before capture (>= 1 so
        /// the caching allocator holds every block the step needs).
        pub warmup_steps: usize,
        /// ids/targets come from a `PreuploadedBatch`.
        pub preuploaded_ids: bool,
        /// Caller asserts no `.item()`/`.data()`/sync inside region.
        pub host_sync_in_region: bool,
        /// Clip norm readback inside region (must be false).
        pub clip_readback_in_region: bool,
    }

    impl GraphCapturePlan {
        pub fn validate(&self) -> Result<()> {
            if self.batch == 0 || self.seq == 0 || self.accum == 0 {
                return Err(Error::InvalidArgument(format!(
                    "graph capture plan: batch/seq/accum must be non-zero, got \
                     {}/{}/{}",
                    self.batch, self.seq, self.accum
                )));
            }
            if self.warmup_steps == 0 {
                return Err(Error::InvalidArgument(
                    "graph capture plan: warmup_steps >= 1 required (allocator \
                     must hold every block before cache-only capture)"
                        .into(),
                ));
            }
            if !self.preuploaded_ids {
                return Err(Error::InvalidArgument(
                    "graph capture plan: ids/targets must be pre-uploaded \
                     (PreuploadedBatch); per-call host uploads are illegal \
                     inside capture"
                        .into(),
                ));
            }
            if self.host_sync_in_region {
                return Err(Error::InvalidArgument(
                    "graph capture plan: host sync/download inside the captured \
                     region is illegal; move loss/clip readback outside"
                        .into(),
                ));
            }
            if self.clip_readback_in_region {
                return Err(Error::InvalidArgument(
                    "graph capture plan: clip norm readback must stay outside \
                     the captured region"
                        .into(),
                ));
            }
            Ok(())
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum GraphState {
        Idle,
        Warming,
        Ready,
        Capturing,
        Captured,
        Failed,
    }

    /// Capture lifecycle: Idle -> Warming -> Ready -> Capturing ->
    /// Captured (replayable) or Failed (explicit; reset to retry).
    /// Illegal transitions error, they never no-op.
    #[derive(Clone, Debug)]
    pub struct GraphCaptureMachine {
        state: GraphState,
        warmups_done: usize,
        warmups_required: usize,
    }

    impl GraphCaptureMachine {
        pub fn new(plan: &GraphCapturePlan) -> Result<GraphCaptureMachine> {
            plan.validate()?;
            Ok(GraphCaptureMachine {
                state: GraphState::Idle,
                warmups_done: 0,
                warmups_required: plan.warmup_steps,
            })
        }

        pub fn state(&self) -> GraphState {
            self.state
        }

        pub fn mark_warmup(&mut self) -> Result<()> {
            match self.state {
                GraphState::Idle | GraphState::Warming => {
                    self.warmups_done += 1;
                    self.state = if self.warmups_done >= self.warmups_required {
                        GraphState::Ready
                    } else {
                        GraphState::Warming
                    };
                    Ok(())
                }
                s => Err(Error::InvalidArgument(format!(
                    "graph capture: warmup in state {s:?}"
                ))),
            }
        }

        pub fn begin_capture(&mut self) -> Result<()> {
            if self.state != GraphState::Ready {
                return Err(Error::InvalidArgument(format!(
                    "graph capture: begin_capture requires Ready ({} warmups \
                     done), state is {:?}",
                    self.warmups_done, self.state
                )));
            }
            self.state = GraphState::Capturing;
            Ok(())
        }

        pub fn finish_capture(&mut self) -> Result<()> {
            if self.state != GraphState::Capturing {
                return Err(Error::InvalidArgument(format!(
                    "graph capture: finish_capture in state {:?}",
                    self.state
                )));
            }
            self.state = GraphState::Captured;
            Ok(())
        }

        /// Record a capture failure. The machine stays Failed until
        /// `reset`; replaying a failed capture is an error.
        pub fn fail(&mut self) {
            self.state = GraphState::Failed;
        }

        pub fn check_replayable(&self) -> Result<()> {
            if self.state == GraphState::Captured {
                Ok(())
            } else {
                Err(Error::InvalidArgument(format!(
                    "graph capture: replay requires Captured, state is {:?} \
                     (no silent uncaptured fallback)",
                    self.state
                )))
            }
        }

        pub fn reset(&mut self) {
            self.state = GraphState::Idle;
            self.warmups_done = 0;
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn plan() -> GraphCapturePlan {
            GraphCapturePlan {
                batch: 8,
                seq: 2048,
                accum: 16,
                warmup_steps: 2,
                preuploaded_ids: true,
                host_sync_in_region: false,
                clip_readback_in_region: false,
            }
        }

        #[test]
        fn plan_validation_rejects_each_blocker() {
            assert!(plan().validate().is_ok());
            for bad in [
                GraphCapturePlan { batch: 0, ..plan() },
                GraphCapturePlan { warmup_steps: 0, ..plan() },
                GraphCapturePlan { preuploaded_ids: false, ..plan() },
                GraphCapturePlan { host_sync_in_region: true, ..plan() },
                GraphCapturePlan { clip_readback_in_region: true, ..plan() },
            ] {
                assert!(bad.validate().is_err(), "{bad:?}");
            }
        }

        #[test]
        fn state_machine_transitions() {
            let mut m = GraphCaptureMachine::new(&plan()).unwrap();
            assert!(m.begin_capture().is_err(), "capture before warmup");
            assert!(m.check_replayable().is_err());
            m.mark_warmup().unwrap();
            assert_eq!(m.state(), GraphState::Warming);
            assert!(m.begin_capture().is_err());
            m.mark_warmup().unwrap();
            assert_eq!(m.state(), GraphState::Ready);
            m.begin_capture().unwrap();
            assert!(m.mark_warmup().is_err());
            m.finish_capture().unwrap();
            m.check_replayable().unwrap();
            // Failure is sticky until reset.
            m.reset();
            m.mark_warmup().unwrap();
            m.mark_warmup().unwrap();
            m.begin_capture().unwrap();
            m.fail();
            assert_eq!(m.state(), GraphState::Failed);
            assert!(m.check_replayable().is_err());
            assert!(m.begin_capture().is_err());
            m.reset();
            assert_eq!(m.state(), GraphState::Idle);
        }
    }
}

/// Token ids/targets uploaded once into a persistent device buffer
/// and reused by embedding / cross-entropy forward *and* backward.
///
/// This is the pre-upload interface the data pipeline (double
/// buffering) and HIP Graph capture align on:
///
/// ```text
/// let mut batch = PreuploadedBatch::new(&ids, &targets, batch, seq, device);
/// // per micro-batch, OUTSIDE any graph capture:
/// batch.update(&next_ids, &next_targets);
/// let (logits, loss) = model.forward_with_loss_preuploaded(&batch);
/// ```
///
/// Contract: length is fixed at construction (static shape for
/// graph capture); `update` rewrites the same device allocation in
/// place (address stable across replays) and must happen outside
/// capture — during capture it errors explicitly, never silently.
/// A double-buffered data loader owns two `PreuploadedBatch`es,
/// fills the inactive one with `update`, and swaps; the compute
/// side only ever reads the active batch. On CPU the ids stay host
/// resident (oracle path, same math).
/// How a [`PreuploadedIds`] update reaches the device. Reported
/// honestly: pageable is never dressed up as pinned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdsStaging {
    /// CPU host-resident (oracle path, no copy at all).
    Host,
    /// Synchronous pageable `hipMemcpy` per update.
    Pageable,
    /// Pinned staging + async H2D on the current stream.
    Pinned,
}

#[derive(Clone)]
pub struct PreuploadedIds {
    host: Vec<usize>,
    device: Device,
    #[cfg(feature = "rocm")]
    buffer: Option<Rc<crate::rocm::DeviceBufferU32>>,
    /// Pinned staging reused by `update` (ROCm + pinned enabled).
    /// Shared across clones; the Trainer double-buffer owns two
    /// batches so a slot's staging is rewritten only after the
    /// per-micro-batch sync (see `update` contract).
    #[cfg(feature = "rocm")]
    pinned: Option<Rc<std::cell::RefCell<crate::rocm::PinnedBufferU32>>>,
}

impl PreuploadedIds {
    /// Upload `ids` once (blocking H2D for ROCm, counted in the
    /// launch profile; do this at setup, not per step).
    pub fn new(ids: &[usize], device: Device) -> PreuploadedIds {
        if device == Device::Rocm && !cfg!(feature = "rocm") {
            not_implemented(
                "PreuploadedIds on Device::Rocm requested but this build has no \
                 `rocm` feature; rebuild with --features rocm (no silent CPU fallback)"
                    .to_string(),
            );
        }
        #[cfg(feature = "rocm")]
        let buffer = if device == Device::Rocm {
            let u32_ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
            launch_profile::record_sync();
            launch_profile::record(
                launch_profile::Category::CopySync,
                1,
                (u32_ids.len() * 4) as u64,
            );
            Some(Rc::new(
                crate::rocm::DeviceBufferU32::from_host(&u32_ids)
                    .unwrap_or_else(|e| panic!("PreuploadedIds upload failed: {e}")),
            ))
        } else {
            None
        };
        #[cfg(feature = "rocm")]
        let pinned = if device == Device::Rocm && crate::rocm::pinned_memory_enabled() {
            match crate::rocm::PinnedBufferU32::new(ids.len()) {
                Ok(buf) => Some(Rc::new(std::cell::RefCell::new(buf))),
                // Allocation failure is explicit in the staging
                // kind (Pageable), never silently claimed pinned.
                Err(_) => None,
            }
        } else {
            None
        };
        PreuploadedIds {
            host: ids.to_vec(),
            device,
            #[cfg(feature = "rocm")]
            buffer,
            #[cfg(feature = "rocm")]
            pinned,
        }
    }

    /// Staging actually in use for updates (see [`IdsStaging`]).
    pub fn staging(&self) -> IdsStaging {
        #[cfg(feature = "rocm")]
        {
            if self.pinned.is_some() {
                return IdsStaging::Pinned;
            }
        }
        match self.device {
            Device::Cpu => IdsStaging::Host,
            Device::Rocm => IdsStaging::Pageable,
        }
    }

    /// Rewrite contents in place (same length, same device address).
    /// Must be called outside HIP Graph capture; inside capture the
    /// underlying copy errors and this panics with that error —
    /// explicit, no silent fallback to a stale batch.
    pub fn update(&mut self, ids: &[usize]) {
        assert_eq!(
            ids.len(),
            self.host.len(),
            "PreuploadedIds::update: {} ids for a buffer of {} (static shape; \
             construct a new PreuploadedIds for a new shape)",
            ids.len(),
            self.host.len()
        );
        self.host.copy_from_slice(ids);
        #[cfg(feature = "rocm")]
        if let Some(buffer) = &self.buffer {
            if let Some(pinned) = &self.pinned {
                // Pinned staging + async H2D on the current
                // stream: host does not block. Contract: the
                // previous copy from this staging must have
                // completed before this rewrite — the Trainer
                // double-buffer guarantees it via the
                // per-micro-batch loss sync before slot reuse.
                let mut staging = pinned.borrow_mut();
                for (dst, &id) in staging.as_mut_slice().iter_mut().zip(ids) {
                    *dst = u32::try_from(id).unwrap_or_else(|_| {
                        panic!("PreuploadedIds::update: token id {id} does not fit u32")
                    });
                }
                launch_profile::record(
                    launch_profile::Category::CopySync,
                    1,
                    (ids.len() * 4) as u64,
                );
                buffer
                    .copy_from_pinned_async_current(&staging)
                    .unwrap_or_else(|e| {
                        panic!(
                            "PreuploadedIds::update (pinned) failed ({e}); \
                             update outside graph capture, before replay"
                        )
                    });
            } else {
                let u32_ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
                launch_profile::record_sync();
                launch_profile::record(
                    launch_profile::Category::CopySync,
                    1,
                    (u32_ids.len() * 4) as u64,
                );
                buffer.copy_from_host(&u32_ids).unwrap_or_else(|e| {
                    panic!(
                        "PreuploadedIds::update failed ({e}); update outside graph \
                         capture, before replay"
                    )
                });
            }
        }
    }

    pub fn len(&self) -> usize {
        self.host.len()
    }

    pub fn is_empty(&self) -> bool {
        self.host.is_empty()
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Host mirror (CPU path / validation; not a download).
    pub fn host_ids(&self) -> &[usize] {
        &self.host
    }

    #[cfg(feature = "rocm")]
    pub(crate) fn device_buffer(&self) -> &crate::rocm::DeviceBufferU32 {
        self.buffer
            .as_deref()
            .expect("PreuploadedIds: ROCm buffer requested for a CPU batch")
    }
}

/// One micro-batch of pre-uploaded ids + targets at a static
/// `[batch, seq]` shape. See [`PreuploadedIds`] for the contract.
pub struct PreuploadedBatch {
    pub ids: PreuploadedIds,
    pub targets: PreuploadedIds,
    pub batch: usize,
    pub seq: usize,
}

impl PreuploadedBatch {
    pub fn new(
        ids: &[usize],
        targets: &[usize],
        batch: usize,
        seq: usize,
        device: Device,
    ) -> PreuploadedBatch {
        assert_eq!(ids.len(), batch * seq, "PreuploadedBatch ids length");
        assert_eq!(
            targets.len(),
            batch * seq,
            "PreuploadedBatch targets length"
        );
        PreuploadedBatch {
            ids: PreuploadedIds::new(ids, device),
            targets: PreuploadedIds::new(targets, device),
            batch,
            seq,
        }
    }

    /// Rewrite both buffers in place (outside graph capture).
    pub fn update(&mut self, ids: &[usize], targets: &[usize]) {
        self.ids.update(ids);
        self.targets.update(targets);
    }

    pub fn device(&self) -> Device {
        self.ids.device()
    }

    /// Staging in use for both buffers (ids kind; targets match
    /// by construction).
    pub fn staging(&self) -> IdsStaging {
        self.ids.staging()
    }
}

impl Tensor {
    // ---- constructors -------------------------------------------------

    fn from_storage(
        shape: Vec<usize>,
        storage: Storage,
        dtype: DType,
        requires_grad: bool,
        grad_fn: Option<Rc<GradFn>>,
    ) -> Tensor {
        debug_assert_eq!(
            numel_of(&shape),
            storage.numel(),
            "internal shape/storage mismatch"
        );
        // True bf16 storage dictates the dtype tag.
        let dtype = if storage.is_bf16() { DType::Bf16 } else { dtype };
        Tensor {
            inner: Rc::new(Inner {
                shape,
                storage: RefCell::new(storage),
                dtype: Cell::new(dtype),
                requires_grad: Cell::new(requires_grad),
                version: Cell::new(0),
                grad: RefCell::new(None),
                grad_fn: RefCell::new(grad_fn),
            }),
        }
    }

    fn from_parts(
        shape: Vec<usize>,
        data: Vec<f32>,
        device: Device,
        dtype: DType,
        requires_grad: bool,
        grad_fn: Option<Rc<GradFn>>,
    ) -> Tensor {
        debug_assert_eq!(numel_of(&shape), data.len(), "internal shape/data mismatch");
        Self::from_storage(
            shape,
            Storage::from_host_on_device(&data, device),
            dtype,
            requires_grad,
            grad_fn,
        )
    }

    pub(crate) fn leaf(shape: Vec<usize>, data: Vec<f32>, device: Device) -> Tensor {
        Self::from_parts(shape, data, device, DType::F32, false, None)
    }

    /// Leaf tensor directly from storage (device-resident construction
    /// for the functional layer).
    pub(crate) fn leaf_storage(shape: Vec<usize>, storage: Storage) -> Tensor {
        Self::from_storage(shape, storage, DType::F32, false, None)
    }

    /// Shared handle to this tensor's storage (views, saved tensors).
    pub(crate) fn storage_clone(&self) -> Storage {
        self.inner.storage.borrow().clone()
    }

    pub fn zeros(shape: &[usize]) -> Tensor {
        Self::leaf(shape.to_vec(), vec![0.0; numel_of(shape)], Device::Cpu)
    }

    pub fn ones(shape: &[usize]) -> Tensor {
        Self::leaf(shape.to_vec(), vec![1.0; numel_of(shape)], Device::Cpu)
    }

    /// Constant-filled tensor.
    pub fn full(shape: &[usize], value: f32) -> Tensor {
        Self::leaf(shape.to_vec(), vec![value; numel_of(shape)], Device::Cpu)
    }

    /// Zero tensor directly on `device` (device allocation + memset
    /// for ROCm; no host buffer is built or uploaded). Panics
    /// `NotImplemented` for ROCm without the `rocm` feature.
    pub fn zeros_on(shape: &[usize], device: Device) -> Tensor {
        match device {
            Device::Cpu => Self::zeros(shape),
            Device::Rocm => Self::leaf_storage(
                shape.to_vec(),
                Storage::alloc_device(numel_of(shape), true),
            ),
        }
    }

    /// 0-dim scalar tensor.
    pub fn scalar(value: f32) -> Tensor {
        Self::leaf(vec![], vec![value], Device::Cpu)
    }

    /// Copy `data` (row-major) into a tensor of `shape`. Panics on length
    /// mismatch.
    pub fn from_slice(data: &[f32], shape: &[usize]) -> Tensor {
        assert_eq!(
            data.len(),
            numel_of(shape),
            "from_slice: {} elements do not fill shape {:?}",
            data.len(),
            shape
        );
        Self::leaf(shape.to_vec(), data.to_vec(), Device::Cpu)
    }

    /// Standard-normal samples, reproducible for a given `seed`
    /// (splitmix64 + Box-Muller; zero dependencies).
    pub fn randn(shape: &[usize], seed: u64) -> Tensor {
        let n = numel_of(shape);
        let mut rng = Rng::new(seed);
        let data: Vec<f32> = (0..n).map(|_| rng.next_normal()).collect();
        Self::leaf(shape.to_vec(), data, Device::Cpu)
    }

    /// Uniform samples in `[0, 1)`, reproducible for a given `seed`.
    pub fn rand(shape: &[usize], seed: u64) -> Tensor {
        let n = numel_of(shape);
        let mut rng = Rng::new(seed);
        let data: Vec<f32> = (0..n).map(|_| rng.next_f32()).collect();
        Self::leaf(shape.to_vec(), data, Device::Cpu)
    }

    // ---- metadata / accessors ----------------------------------------

    pub fn shape(&self) -> &[usize] {
        &self.inner.shape
    }

    pub fn ndim(&self) -> usize {
        self.inner.shape.len()
    }

    pub fn numel(&self) -> usize {
        numel_of(&self.inner.shape)
    }

    pub fn device(&self) -> Device {
        self.inner.storage.borrow().device()
    }

    pub fn dtype(&self) -> DType {
        self.inner.dtype.get()
    }

    pub fn requires_grad(&self) -> bool {
        self.inner.requires_grad.get()
    }

    /// Copy of the data on host, row-major. For a ROCm tensor this is
    /// an explicit host access: it synchronizes the device and
    /// downloads the whole tensor (`hipMemcpy` D2H). Ops never do
    /// this implicitly; call it only when host values are needed
    /// (logging, loss readout, state-dict saving).
    pub fn data(&self) -> Vec<f32> {
        self.inner.storage.borrow().to_host()
    }

    /// The single element of a 1-element tensor. Panics otherwise.
    /// For ROCm this synchronizes and downloads the scalar.
    pub fn item(&self) -> f32 {
        assert_eq!(self.numel(), 1, "item: tensor has {} elements", self.numel());
        self.data()[0]
    }

    /// Set `requires_grad` in place (shared across clones, PyTorch-style)
    /// and return a clone handle for chaining.
    pub fn requires_grad_(&self, value: bool) -> Tensor {
        self.inner.requires_grad.set(value);
        self.clone()
    }

    /// Alias for [`Tensor::requires_grad_`] that returns nothing.
    pub fn set_requires_grad(&self, value: bool) {
        self.inner.requires_grad.set(value);
    }

    /// Accumulated gradient, if `backward()` has reached this tensor.
    /// The returned tensor shares storage with the accumulated grad
    /// (PyTorch `.grad` semantics) and lives on the same device — for
    /// a ROCm parameter it is device-resident; reading its `.data()`
    /// is the explicit sync/download.
    pub fn grad(&self) -> Option<Tensor> {
        self.inner.grad.borrow().clone()
    }

    /// Clear the accumulated gradient (releases its device buffer).
    pub fn zero_grad(&self) {
        *self.inner.grad.borrow_mut() = None;
    }

    /// Fresh tensor sharing no history: data copied (device-to-device
    /// on ROCm, no host round-trip), `requires_grad=false`.
    pub fn detach(&self) -> Tensor {
        Self::from_storage(
            self.inner.shape.clone(),
            self.inner.storage.borrow().copy(),
            self.dtype(),
            false,
            None,
        )
    }

    /// Always contiguous in this framework; returns a shared clone.
    pub fn contiguous(&self) -> Tensor {
        self.clone()
    }

    // ---- device / dtype movement --------------------------------------

    /// Move to `device` (PyTorch `.to(device)`). Same device returns a
    /// shared clone. Otherwise the contents are really copied
    /// (`hipMemcpy` host->device or device->host) into a fresh
    /// allocation on the target device. Moving to ROCm without the
    /// `rocm` feature panics `NotImplemented` — it never silently
    /// stays on CPU; with the feature but no GPU, the allocation
    /// panics with the raw hipError_t code. The result is a leaf
    /// (history and accumulated grad are not carried across devices)
    /// but keeps the `requires_grad` flag, so parameters stay
    /// trainable-flagged.
    pub fn to(&self, device: Device) -> Tensor {
        if device == self.device() {
            return self.clone();
        }
        if device == Device::Rocm && !cfg!(feature = "rocm") {
            not_implemented(
                "Device::Rocm requested but this build has no `rocm` feature; \
                 rebuild with --features rocm (no silent CPU fallback)"
                    .to_string(),
            );
        }
        Self::from_storage(
            self.inner.shape.clone(),
            self.inner.storage.borrow().migrate(device),
            self.dtype(),
            self.requires_grad(),
            None,
        )
    }

    /// Tag as `dtype`, rounding values when converting to bf16
    /// precision (on device via a unary kernel for ROCm tensors).
    /// Storage stays f32 (see module docs). The result is a leaf
    /// sharing no storage with the input.
    pub fn to_dtype(&self, dtype: DType) -> Tensor {
        let storage = if self.device() == Device::Rocm {
            match (self.is_bf16_storage(), dtype) {
                (false, DType::Bf16) => rocm_dispatch::cast_to_bf16(self),
                (true, DType::F32) => rocm_dispatch::cast_to_f32(self),
                _ => self.inner.storage.borrow().copy(),
            }
        } else {
            let mut data = self.data();
            if dtype == DType::Bf16 {
                for v in data.iter_mut() {
                    *v = f32_to_bf16_rounded(*v);
                }
            }
            Storage::host(data)
        };
        Self::from_storage(
            self.inner.shape.clone(),
            storage,
            dtype,
            self.requires_grad(),
            None,
        )
    }

    /// True bf16 device storage (ROCm autocast compute dtype). CPU
    /// bf16 tensors keep rounded f32 storage with a Bf16 tag.
    pub fn is_bf16_storage(&self) -> bool {
        self.inner.storage.borrow().is_bf16()
    }

    /// Explicit gap for ops without a bf16 kernel yet: never a
    /// silent widening or CPU fallback.
    pub(crate) fn ensure_f32_storage(&self, op: &str) {
        if self.is_bf16_storage() {
            not_implemented(format!(
                "ROCm bf16 {op}: cast to f32 first (bf16 compute path currently \
                 covers cast, rms_norm, silu_mul, fused_add_rms_norm and the \
                 bf16 Linear GEMM path via functional::linear_bf16)"
            ));
        }
    }

    /// Differentiable cast to bf16 (autocast conversion point).
    /// ROCm: true bf16 storage via cast kernel; backward widens the
    /// bf16 grad to f32 (master-weight grads stay f32). CPU: rounded
    /// f32 storage, straight-through backward.
    pub fn to_bf16(&self) -> Tensor {
        if self.is_bf16_storage() {
            return self.clone();
        }
        if self.device() == Device::Rocm {
            let storage = rocm_dispatch::cast_to_bf16(self);
            let grad_fn = if grad_enabled() && self.requires_grad() {
                Some(Rc::new(GradFn {
                    parents: vec![self.clone()],
                    backward: Box::new(|g: &Tensor| {
                        vec![Some(if g.is_bf16_storage() {
                            Tensor::from_storage(
                                g.inner.shape.clone(),
                                rocm_dispatch::cast_to_f32(g),
                                DType::F32,
                                false,
                                None,
                            )
                        } else {
                            g.clone()
                        })]
                    }),
                }))
            } else {
                None
            };
            Self::from_storage(
                self.inner.shape.clone(),
                storage,
                DType::Bf16,
                self.requires_grad(),
                grad_fn,
            )
        } else {
            let src = self.data();
            let mut bits = vec![0u16; src.len()];
            crate::cpu::cast_f32_to_bf16(&src, &mut bits).expect("cast_f32_to_bf16");
            let mut data = vec![0.0f32; src.len()];
            crate::cpu::cast_bf16_to_f32(&bits, &mut data).expect("cast_bf16_to_f32");
            // Preserve NaN payloads exactly as f32_to_bf16_rounded did
            // (it returns NaN inputs unchanged).
            for (d, &v) in data.iter_mut().zip(&src) {
                if v.is_nan() {
                    *d = v;
                }
            }
            let out = Self::op_output(
                self.shape().to_vec(),
                data,
                Device::Cpu,
                vec![self.clone()],
                Box::new(|g| vec![Some(g.to_vec())]),
            );
            out.inner.dtype.set(DType::Bf16);
            out
        }
    }

    /// Differentiable widening cast to f32. Backward casts the f32
    /// grad back to bf16 storage.
    pub fn to_f32(&self) -> Tensor {
        if self.device() == Device::Rocm && self.is_bf16_storage() {
            let storage = rocm_dispatch::cast_to_f32(self);
            let grad_fn = if grad_enabled() && self.requires_grad() {
                Some(Rc::new(GradFn {
                    parents: vec![self.clone()],
                    backward: Box::new(|g: &Tensor| {
                        vec![Some(Tensor::from_storage(
                            g.inner.shape.clone(),
                            rocm_dispatch::cast_to_bf16(g),
                            DType::Bf16,
                            false,
                            None,
                        ))]
                    }),
                }))
            } else {
                None
            };
            Self::from_storage(
                self.inner.shape.clone(),
                storage,
                DType::F32,
                self.requires_grad(),
                grad_fn,
            )
        } else if self.dtype() == DType::Bf16 {
            // CPU bf16 tag over f32 storage: identity values, F32 tag.
            let out = Self::op_output(
                self.shape().to_vec(),
                self.data(),
                Device::Cpu,
                vec![self.clone()],
                Box::new(|g| vec![Some(g.to_vec())]),
            );
            out.inner.dtype.set(DType::F32);
            out
        } else {
            self.clone()
        }
    }

    // ---- crate-internal mutation (optimizer / load_state_dict) --------

    /// Migrate this tensor's storage to `device` in place (all clones
    /// see it; `Module::to` path). The accumulated grad, if any, is
    /// migrated too. Autograd parents of an existing graph are *not*
    /// migrated — move modules before building the graph, as in
    /// PyTorch.
    pub(crate) fn set_device_inplace(&self, device: Device) {
        if device == self.device() {
            return;
        }
        if device == Device::Rocm && !cfg!(feature = "rocm") {
            not_implemented(
                "Device::Rocm requested but this build has no `rocm` feature; \
                 rebuild with --features rocm (no silent CPU fallback)"
                    .to_string(),
            );
        }
        let migrated = self.inner.storage.borrow().migrate(device);
        // A bf16-tagged CPU tensor migrating to ROCm gets true bf16
        // storage (migrate alone would upload f32).
        let migrated = if device == Device::Rocm
            && self.dtype() == DType::Bf16
            && !migrated.is_bf16()
        {
            let leaf = Tensor::leaf_storage(self.inner.shape.clone(), migrated);
            rocm_dispatch::cast_to_bf16(&leaf)
        } else {
            migrated
        };
        *self.inner.storage.borrow_mut() = migrated;
        self.bump_version();
        if let Some(grad) = self.inner.grad.borrow().as_ref() {
            grad.set_device_inplace(device);
        }
    }

    /// Host-side in-place edit. For ROCm tensors this is the explicit
    /// priced path: synchronize + download, edit, re-upload. The
    /// optimizer and `load_state_dict` use it; if `f` panics, the
    /// device contents are left unchanged.
    pub(crate) fn with_data_mut<R>(&self, f: impl FnOnce(&mut [f32]) -> R) -> R {
        self.bump_version();
        let storage = self.inner.storage.borrow();
        match &*storage {
            Storage::Host(v) => f(&mut v.borrow_mut()),
            Storage::Rocm(_) | Storage::RocmBf16(_) => {
                let mut host = storage.to_host();
                let result = f(&mut host);
                storage.write_host(&host);
                result
            }
        }
    }

    /// Overwrite contents from host data without downloading first
    /// (load_state_dict path; uploads for ROCm tensors).
    pub(crate) fn set_data_host(&self, data: &[f32]) {
        self.bump_version();
        self.inner.storage.borrow().write_host(data);
    }

    /// In-place mutation counter (see `Inner::version`). The bf16
    /// weight cache invalidates whenever this changes.
    pub(crate) fn version(&self) -> u64 {
        self.inner.version.get()
    }

    /// Record an in-place mutation. Called by every Tensor-layer
    /// write path and by the optimizers after a step; raw device
    /// writes bypassing the Tensor layer must call this too, or the
    /// bf16 weight cache would serve a stale cast.
    pub(crate) fn bump_version(&self) {
        self.inner.version.set(self.inner.version.get().wrapping_add(1));
    }

    /// Accumulated gradient downloaded to host (optimizer path;
    /// synchronizes for ROCm parameters).
    pub(crate) fn grad_data(&self) -> Option<Vec<f32>> {
        self.inner.grad.borrow().as_ref().map(|g| g.data())
    }

    fn id(&self) -> usize {
        Rc::as_ptr(&self.inner) as usize
    }

    /// Whether a gradient flowing into this tensor is needed at all
    /// (it requires grad itself, or it has history to propagate to).
    /// Lets backward kernels skip unneeded outputs.
    pub(crate) fn needs_grad(&self) -> bool {
        self.requires_grad() || self.inner.grad_fn.borrow().is_some()
    }

    // ---- autograd engine ----------------------------------------------

    /// Build an op output from storage, recording history iff grad is
    /// enabled and some parent requires grad.
    fn op_output_storage(
        shape: Vec<usize>,
        storage: Storage,
        parents: Vec<Tensor>,
        backward: BackwardFn,
    ) -> Tensor {
        let track = grad_enabled() && parents.iter().any(|p| p.requires_grad());
        let grad_fn = if track {
            Some(Rc::new(GradFn { parents, backward }))
        } else {
            None
        };
        Self::from_storage(shape, storage, DType::F32, track, grad_fn)
    }

    /// CPU op output: forward data and a slice-level backward closure,
    /// wrapped into the tensor-level autograd. CPU only — ROCm ops use
    /// [`Tensor::op_output_storage`] with device kernels.
    fn op_output(
        shape: Vec<usize>,
        data: Vec<f32>,
        device: Device,
        parents: Vec<Tensor>,
        backward: Box<dyn Fn(&[f32]) -> Vec<Option<Vec<f32>>>>,
    ) -> Tensor {
        debug_assert_eq!(device, Device::Cpu, "op_output is the CPU path");
        let parent_shapes: Vec<Vec<usize>> =
            parents.iter().map(|p| p.shape().to_vec()).collect();
        Self::op_output_storage(
            shape,
            Storage::host(data),
            parents,
            Box::new(move |g: &Tensor| {
                let g_data = g.data();
                backward(&g_data)
                    .into_iter()
                    .zip(parent_shapes.iter())
                    .map(|(grad, shape)| {
                        grad.map(|data| Tensor::from_slice(&data, shape))
                    })
                    .collect()
            }),
        )
    }

    /// ROCm op output from a device storage + tensor-level backward.
    // -- fused ROCm operators (30k path; composed forms remain the
    // default/reference in models) -----------------------------------

    /// Fused delta chunkwise (single HIP kernel fwd+bwd; see
    /// `kernels/hip/morel_flow_kernels.h` for the math). q/k/v
    /// `[B,H,T,dh]`, beta `[B,T]`, alpha `[B,H,T]`; returns `[B,H,T,dh]`.
    /// ROCm only: on CPU the caller uses the composed form (models
    /// gates the switch on device), never a silent fallback here.
    pub(crate) fn delta_chunkwise_fused(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        beta: &Tensor,
        alpha: &Tensor,
        chunk: usize,
    ) -> Tensor {
        let shape = q.shape();
        assert_eq!(shape.len(), 4, "delta_chunkwise_fused q must be [B,H,T,dh]");
        let (batch, heads, seq, dh) = (shape[0], shape[1], shape[2], shape[3]);
        assert_eq!(k.shape(), shape);
        assert_eq!(v.shape(), shape);
        assert_eq!(beta.shape(), &[batch, seq]);
        assert_eq!(alpha.shape(), &[batch, heads, seq]);
        if q.device() != Device::Rocm {
            not_implemented(
                "delta_chunkwise_fused is ROCm-only; CPU uses the composed \
                 chunkwise form in models"
                    .to_string(),
            );
        }
        let (out, e_saved, state_snap) = rocm_dispatch::delta_chunkwise(
            q, k, v, beta, alpha, batch, heads, seq, chunk, dh,
        );
        let parents = vec![q.clone(), k.clone(), v.clone(), beta.clone(), alpha.clone()];
        let (q_c, k_c, v_c, beta_c, alpha_c) = (
            q.clone(),
            k.clone(),
            v.clone(),
            beta.clone(),
            alpha.clone(),
        );
        let shape_owned = shape.to_vec();
        let nchunk = seq.div_ceil(chunk);
        Self::rocm_output(
            shape_owned.clone(),
            out,
            parents,
            Box::new(move |g| {
                let e_t = Tensor::leaf_storage(shape_owned.clone(), e_saved.clone());
                let s_t = Tensor::leaf_storage(
                    vec![batch, heads, nchunk, dh, dh],
                    state_snap.clone(),
                );
                let (dq, dk, dv, dbeta, dalpha) = rocm_dispatch::delta_chunkwise_backward(
                    &q_c, &k_c, &v_c, &beta_c, &alpha_c, &e_t, &s_t, g, batch, heads,
                    seq, chunk, dh,
                );
                vec![
                    Some(Tensor::leaf_storage(shape_owned.clone(), dq)),
                    Some(Tensor::leaf_storage(shape_owned.clone(), dk)),
                    Some(Tensor::leaf_storage(shape_owned.clone(), dv)),
                    Some(Tensor::leaf_storage(vec![batch, seq], dbeta)),
                    Some(Tensor::leaf_storage(vec![batch, heads, seq], dalpha)),
                ]
            }),
        )
    }

    /// FlashAttention-style blocked causal attention (single HIP
    /// kernel fwd+bwd, online softmax, no `[T,T]` materialization).
    /// q/k/v `[B,H,T,dh]`, dh <= 64. ROCm only, as above.
    pub(crate) fn flash_attention_fused(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
    ) -> Tensor {
        let shape = q.shape();
        assert_eq!(shape.len(), 4, "flash_attention_fused q must be [B,H,T,dh]");
        let (batch, heads, seq, dh) = (shape[0], shape[1], shape[2], shape[3]);
        assert_eq!(k.shape(), shape);
        assert_eq!(v.shape(), shape);
        if q.device() != Device::Rocm {
            not_implemented(
                "flash_attention_fused is ROCm-only; CPU uses composed SDPA"
                    .to_string(),
            );
        }
        let (out, lse) =
            rocm_dispatch::flash_attention(q, k, v, batch, heads, seq, dh, scale);
        let parents = vec![q.clone(), k.clone(), v.clone()];
        let (q_c, k_c, v_c) = (q.clone(), k.clone(), v.clone());
        let shape_owned = shape.to_vec();
        Self::rocm_output(
            shape_owned.clone(),
            out.clone(),
            parents,
            Box::new(move |g| {
                let out_t = Tensor::leaf_storage(shape_owned.clone(), out.clone());
                let lse_t =
                    Tensor::leaf_storage(vec![batch, heads, seq], lse.clone());
                let (dq, dk, dv) = rocm_dispatch::flash_attention_backward(
                    &q_c, &k_c, &v_c, &out_t, &lse_t, g, batch, heads, seq, dh, scale,
                );
                vec![
                    Some(Tensor::leaf_storage(shape_owned.clone(), dq)),
                    Some(Tensor::leaf_storage(shape_owned.clone(), dk)),
                    Some(Tensor::leaf_storage(shape_owned.clone(), dv)),
                ]
            }),
        )
    }

    /// Fused cross-entropy (online logsumexp, no probs tensor):
    /// logits `[rows, cols]`, targets host slice; returns scalar mean
    /// loss. Backward recomputes softmax from logits+lse. ROCm only;
    /// CPU uses `functional::cross_entropy` (composed reference).
    pub(crate) fn cross_entropy_fused(logits: &Tensor, targets: &[usize]) -> Tensor {
        let shape = logits.shape();
        assert_eq!(shape.len(), 2, "cross_entropy_fused logits must be [rows, cols]");
        let (rows, cols) = (shape[0], shape[1]);
        assert_eq!(targets.len(), rows);
        if logits.device() != Device::Rocm {
            not_implemented(
                "cross_entropy_fused is ROCm-only; CPU uses functional::cross_entropy"
                    .to_string(),
            );
        }
        let (lse, row_loss) = rocm_dispatch::cross_entropy_fused(logits, targets, rows, cols);
        // Mean over rows in ONE reduce launch (was sum_all +
        // mul_scalar = 2 launches on a rows-sized tensor).
        let row_loss_t = Tensor::leaf_storage(vec![rows], row_loss);
        let mean = row_loss_t.mean(0, false);
        // Rewire: mean's grad flows to row_loss (detached leaf), not
        // logits; replace with a node whose backward is the fused CE
        // backward seeded by the scalar grad.
        let logits_c = logits.clone();
        let targets_owned = targets.to_vec();
        let shape_owned = shape.to_vec();
        Self::rocm_output(
            vec![],
            mean.storage_clone(),
            vec![logits.clone()],
            Box::new(move |g| {
                let lse_t = Tensor::leaf_storage(vec![rows], lse.clone());
                let d = rocm_dispatch::cross_entropy_fused_backward(
                    &logits_c, &lse_t, &targets_owned, g, rows, cols,
                );
                vec![Some(Tensor::leaf_storage(shape_owned.clone(), d))]
            }),
        )
    }

    /// Fused CE with pre-uploaded targets: no H2D upload in forward
    /// or backward (graph-capture legal). ROCm only, as above.
    pub(crate) fn cross_entropy_fused_preuploaded(
        logits: &Tensor,
        targets: &PreuploadedIds,
    ) -> Tensor {
        let shape = logits.shape();
        assert_eq!(shape.len(), 2, "cross_entropy_fused logits must be [rows, cols]");
        let (rows, cols) = (shape[0], shape[1]);
        assert_eq!(targets.len(), rows);
        if logits.device() != Device::Rocm {
            not_implemented(
                "cross_entropy_fused_preuploaded is ROCm-only; CPU uses                  functional::cross_entropy_preuploaded"
                    .to_string(),
            );
        }
        let (lse, row_loss) =
            rocm_dispatch::cross_entropy_fused_preuploaded(logits, targets, rows, cols);
        let row_loss_t = Tensor::leaf_storage(vec![rows], row_loss);
        let mean = row_loss_t.mean(0, false);
        let logits_c = logits.clone();
        let targets_owned = targets.clone();
        let shape_owned = shape.to_vec();
        Self::rocm_output(
            vec![],
            mean.storage_clone(),
            vec![logits.clone()],
            Box::new(move |g| {
                let lse_t = Tensor::leaf_storage(vec![rows], lse.clone());
                let d = rocm_dispatch::cross_entropy_fused_backward_preuploaded(
                    &logits_c, &lse_t, &targets_owned, g, rows, cols,
                );
                vec![Some(Tensor::leaf_storage(shape_owned.clone(), d))]
            }),
        )
    }

    fn rocm_output(
        shape: Vec<usize>,
        storage: Storage,
        parents: Vec<Tensor>,
        backward: BackwardFn,
    ) -> Tensor {
        debug_assert_eq!(storage.device(), Device::Rocm);
        Self::op_output_storage(shape, storage, parents, backward)
    }

    fn check_same_device(&self, other: &Tensor, op: &str) {
        assert_eq!(
            self.device(),
            other.device(),
            "{op}: device mismatch ({:?} vs {:?}); move tensors with .to(device) first",
            self.device(),
            other.device()
        );
    }

    /// Panic `NotImplemented` if this tensor's shape exceeds what the
    /// generic ROCm kernels support (ndim > 6).
    fn ensure_rocm_ndim(&self, op: &str) {
        if self.device() == Device::Rocm && self.ndim() > 6 {
            not_implemented(format!(
                "ROCm {op}: ndim {} exceeds the generic HIP kernel limit of 6",
                self.ndim()
            ));
        }
    }

    /// Backpropagate from a scalar tensor (seed gradient 1.0, created
    /// on this tensor's device).
    pub fn backward(&self) {
        assert_eq!(
            self.numel(),
            1,
            "backward: grad can be implicitly created only for scalar outputs, \
             got shape {:?}; use backward_with_grad_output",
            self.shape()
        );
        self.backward_with_grad(&[1.0]);
    }

    /// Backpropagate with an explicit gradient seed tensor (must be
    /// on the same device).
    pub fn backward_with_grad_output(&self, grad_output: &Tensor) {
        assert_eq!(
            grad_output.shape(),
            self.shape(),
            "backward_with_grad_output: seed shape {:?} != output shape {:?}",
            grad_output.shape(),
            self.shape()
        );
        self.check_same_device(grad_output, "backward_with_grad_output");
        self.backward_tensor(grad_output.clone());
    }

    /// Backpropagate with an explicit gradient seed slice (uploaded
    /// to this tensor's device).
    pub fn backward_with_grad(&self, grad_output: &[f32]) {
        assert_eq!(
            grad_output.len(),
            self.numel(),
            "backward_with_grad: seed has {} elements, output has {}",
            grad_output.len(),
            self.numel()
        );
        let seed = Self::from_storage(
            self.inner.shape.clone(),
            Storage::from_host_on_device(grad_output, self.device()),
            DType::F32,
            false,
            None,
        );
        self.backward_tensor(seed);
    }

    fn backward_tensor(&self, seed: Tensor) {
        // Reverse topological order via iterative post-order DFS.
        let mut order: Vec<Tensor> = Vec::new();
        let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut stack: Vec<(Tensor, bool)> = vec![(self.clone(), false)];
        while let Some((node, expanded)) = stack.pop() {
            if expanded {
                order.push(node);
                continue;
            }
            if !seen.insert(node.id()) {
                continue;
            }
            stack.push((node.clone(), true));
            if let Some(gf) = node.inner.grad_fn.borrow().as_ref() {
                for parent in &gf.parents {
                    stack.push((parent.clone(), false));
                }
            }
        }
        // Gradients accumulate as tensors on each node's device;
        // combining two contributions is a device add, never a host
        // round-trip.
        let mut grads: HashMap<usize, Tensor> = HashMap::new();
        grads.insert(self.id(), seed);
        // Leaf grad accumulation is deferred and packed: one
        // packed-add launch for all parameters instead of one add
        // launch per parameter per micro-batch (201 at decayaf
        // scale, x15 accum steps). Accumulation is in place into
        // the existing .grad buffer, which also keeps grad-slot
        // addresses stable for packed optimizer descriptors and
        // graph capture. Intermediate fan-out adds stay as-is.
        let mut deferred_leaf_accum: Vec<(Tensor, Tensor)> = Vec::new();
        for node in order.iter().rev() {
            let Some(g) = grads.get(&node.id()).cloned() else {
                continue;
            };
            if node.requires_grad() {
                let mut slot = node.inner.grad.borrow_mut();
                match slot.as_ref() {
                    Some(existing)
                        if existing.storage_identity() != g.storage_identity()
                            && !existing.is_bf16_storage()
                            && !g.is_bf16_storage() =>
                    {
                        deferred_leaf_accum.push((existing.clone(), g.clone()));
                    }
                    Some(existing) => {
                        // Grad aliases the slot storage (degenerate);
                        // fall back to a fresh add tensor.
                        let existing = existing.clone();
                        *slot = Some(no_grad(|| existing.add(&g)));
                    }
                    None => *slot = Some(g.clone()),
                }
            }
            let grad_fn = node.inner.grad_fn.borrow().clone();
            if let Some(gf) = grad_fn {
                // Backward closures run under no_grad so they may
                // compose Tensor ops (permute/cat/matmul...) without
                // recording a second-order graph.
                let parent_grads = no_grad(|| (gf.backward)(&g));
                assert_eq!(
                    parent_grads.len(),
                    gf.parents.len(),
                    "internal: backward returned wrong number of parent grads"
                );
                for (parent, pg) in gf.parents.iter().zip(parent_grads) {
                    if let Some(pg) = pg {
                        debug_assert_eq!(pg.shape(), parent.shape());
                        debug_assert_eq!(pg.device(), parent.device());
                        match grads.remove(&parent.id()) {
                            Some(existing) => {
                                grads.insert(parent.id(), no_grad(|| existing.add(&pg)));
                            }
                            None => {
                                grads.insert(parent.id(), pg);
                            }
                        }
                    }
                }
            }
        }
        if !deferred_leaf_accum.is_empty() {
            match deferred_leaf_accum[0].0.device() {
                Device::Rocm => rocm_dispatch::packed_grad_add(&deferred_leaf_accum),
                Device::Cpu => {
                    for (dst, src) in &deferred_leaf_accum {
                        let src_data = src.data();
                        dst.with_data_mut(|d| {
                            for (a, b) in d.iter_mut().zip(&src_data) {
                                *a += b;
                            }
                        });
                    }
                }
            }
        }
    }

    /// Identity of the underlying storage allocation (alias check
    /// for in-place grad accumulation).
    pub(crate) fn storage_identity(&self) -> usize {
        match &*self.inner.storage.borrow() {
            Storage::Host(v) => Rc::as_ptr(v) as usize,
            Storage::Rocm(buf) => Rc::as_ptr(buf) as usize,
            Storage::RocmBf16(buf) => Rc::as_ptr(buf) as usize,
        }
    }

    /// A reusable scalar backward seed on `device` (e.g. `1/accum`
    /// for gradient accumulation). Create once, pass to
    /// [`Tensor::backward_with_seed`] every micro-batch: the
    /// accumulation scale folds into the seed, replacing
    /// `loss.mul_scalar(1/accum).backward()` (2 kernel launches +
    /// a blocking seed upload per micro-batch) with zero launches.
    /// The seed buffer address is stable, so it is graph-capture
    /// legal as a captured input.
    pub fn seed_scalar(value: f32, device: Device) -> Tensor {
        Tensor::scalar(value).to(device)
    }

    /// Backpropagate with a pre-created seed tensor (see
    /// [`Tensor::seed_scalar`]). Seed shape must match `self`.
    pub fn backward_with_seed(&self, seed: &Tensor) {
        self.backward_with_grad_output(seed);
    }
}

/// Small deterministic RNG (splitmix64) for reproducible init.
pub(crate) struct Rng {
    state: u64,
    spare: Option<f32>,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng {
            state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_f32(&mut self) -> f32 {
        // 24-bit mantissa uniform in [0, 1).
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn next_normal(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        // Box-Muller.
        let u1 = self.next_f32().max(1e-12);
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}

// ---- broadcasting helpers ------------------------------------------------

/// PyTorch broadcast shape of two shapes; panics if incompatible.
pub(crate) fn broadcast_shape(a: &[usize], b: &[usize], op: &str) -> Vec<usize> {
    let ndim = a.len().max(b.len());
    let mut out = vec![1usize; ndim];
    for i in 0..ndim {
        let da = if i + a.len() >= ndim { a[i + a.len() - ndim] } else { 1 };
        let db = if i + b.len() >= ndim { b[i + b.len() - ndim] } else { 1 };
        assert!(
            da == db || da == 1 || db == 1,
            "{op}: shapes {a:?} and {b:?} are not broadcast-compatible"
        );
        out[i] = da.max(db);
    }
    out
}

/// Strides of `shape` aligned to a broadcast `out_shape` (0 where the dim
/// is broadcast or missing).
fn broadcast_strides(shape: &[usize], out_shape: &[usize]) -> Vec<usize> {
    let offset = out_shape.len() - shape.len();
    let strides = strides_of(shape);
    (0..out_shape.len())
        .map(|i| {
            if i < offset || shape[i - offset] == 1 {
                0
            } else {
                strides[i - offset]
            }
        })
        .collect()
}

fn unravel(mut flat: usize, shape: &[usize]) -> Vec<usize> {
    let mut idx = vec![0usize; shape.len()];
    for i in (0..shape.len()).rev() {
        idx[i] = flat % shape[i];
        flat /= shape[i];
    }
    idx
}

/// Sum `grad` (of `grad_shape`) down to `target_shape`, undoing broadcast:
/// leading extra dims and size-1 dims are summed away.
/// Backward formula for every broadcast binary op.
pub(crate) fn reduce_grad_to(grad: &[f32], grad_shape: &[usize], target_shape: &[usize]) -> Vec<f32> {
    // CPU fast path (parallel row-block reduction) in crate::cpu.
    let mut out = vec![0.0f32; numel_of(target_shape)];
    crate::cpu::reduce_to_shape(grad, grad_shape, &mut out, target_shape)
        .expect("reduce_to_shape");
    out
}

/// Expand `data` of `shape` to `out_shape` by broadcasting (copy).
pub(crate) fn broadcast_to_data(data: &[f32], shape: &[usize], out_shape: &[usize]) -> Vec<f32> {
    // CPU fast path (row-repeat / odometer, parallel) in crate::cpu.
    let mut out = vec![0.0f32; numel_of(out_shape)];
    crate::cpu::broadcast_to(data, shape, out_shape, &mut out);
    out
}

impl Tensor {
    /// Broadcast to `shape` (PyTorch `expand`/`broadcast_to`),
    /// differentiable. Backward sums grad over broadcast dims.
    /// ROCm: strided-copy kernel forward, reduce-to-shape backward.
    pub fn broadcast_to(&self, shape: &[usize]) -> Tensor {
        self.ensure_f32_storage("broadcast_to");
        let merged = broadcast_shape(self.shape(), shape, "broadcast_to");
        assert_eq!(
            merged, shape,
            "broadcast_to: cannot broadcast {:?} to {:?}",
            self.shape(),
            shape
        );
        if self.device() == Device::Rocm {
            self.ensure_rocm_ndim("broadcast_to");
            let src_strides = broadcast_strides(self.shape(), shape);
            let dst_strides = strides_of(shape);
            let storage = rocm_dispatch::strided_copy(
                self,
                shape,
                &src_strides,
                &dst_strides,
                0,
                0,
                1.0,
                numel_of(shape),
            );
            let in_shape = self.shape().to_vec();
            return Self::rocm_output(
                shape.to_vec(),
                storage,
                vec![self.clone()],
                Box::new(move |g| {
                    vec![Some(Tensor::leaf_storage(
                        in_shape.clone(),
                        rocm_dispatch::reduce_to(g, &in_shape),
                    ))]
                }),
            );
        }
        let out = broadcast_to_data(&self.data(), self.shape(), shape);
        let in_shape = self.shape().to_vec();
        let out_shape = shape.to_vec();
        Self::op_output(
            shape.to_vec(),
            out,
            self.device(),
            vec![self.clone()],
            Box::new(move |g| vec![Some(reduce_grad_to(g, &out_shape, &in_shape))]),
        )
    }

    // ---- elementwise binary (broadcasting) -----------------------------
    //
    // CPU: full autograd. ROCm: generic broadcast-binary HIP kernel
    // forward + backward (broadcast-shape grads reduced to operand
    // shapes on device), all four ops, all broadcast forms ndim <= 6.

    fn binary(
        &self,
        other: &Tensor,
        op: &'static str,
        fwd: impl Fn(f32, f32) -> f32,
        // (a, b, grad_out) -> (grad_a, grad_b) elementwise, pre-broadcast-reduce
        bwd: impl Fn(f32, f32, f32) -> (f32, f32) + 'static,
    ) -> Tensor {
        self.ensure_f32_storage("binary op");
        other.ensure_f32_storage("binary op");
        self.check_same_device(other, op);
        let out_shape = broadcast_shape(self.shape(), other.shape(), op);
        if self.device() == Device::Rocm {
            self.ensure_rocm_ndim(op);
            let code = match op {
                "add" => crate::cpu::BIN_ADD,
                "sub" => crate::cpu::BIN_SUB,
                "mul" => crate::cpu::BIN_MUL,
                "div" => crate::cpu::BIN_DIV,
                _ => unreachable!("binary op {op}"),
            };
            let a_strides = broadcast_strides(self.shape(), &out_shape);
            let b_strides = broadcast_strides(other.shape(), &out_shape);
            let storage =
                rocm_dispatch::broadcast_binary(code, self, other, &out_shape, &a_strides, &b_strides);
            let (a, b) = (self.clone(), other.clone());
            let (a_shape, b_shape) = (self.shape().to_vec(), other.shape().to_vec());
            let (need_a, need_b) = (self.needs_grad(), other.needs_grad());
            let out_shape_bwd = out_shape.clone();
            return Self::rocm_output(
                out_shape,
                storage,
                vec![self.clone(), other.clone()],
                Box::new(move |g| {
                    let (da_full, db_full) = rocm_dispatch::broadcast_binary_backward(
                        code,
                        &a,
                        &b,
                        g,
                        &out_shape_bwd,
                        &a_strides,
                        &b_strides,
                        need_a,
                        need_b,
                    );
                    let da = da_full.map(|full| {
                        let full_t = Tensor::leaf_storage(out_shape_bwd.clone(), full);
                        Tensor::leaf_storage(
                            a_shape.clone(),
                            rocm_dispatch::reduce_to(&full_t, &a_shape),
                        )
                    });
                    let db = db_full.map(|full| {
                        let full_t = Tensor::leaf_storage(out_shape_bwd.clone(), full);
                        Tensor::leaf_storage(
                            b_shape.clone(),
                            rocm_dispatch::reduce_to(&full_t, &b_shape),
                        )
                    });
                    vec![da, db]
                }),
            );
        }
        // CPU: fused broadcast binary (no materialized broadcast
        // copies of either operand); fwd/bwd closures are superseded
        // by the op code, exactly as on the ROCm path above.
        let _ = (fwd, bwd);
        let code = match op {
            "add" => crate::cpu::BIN_ADD,
            "sub" => crate::cpu::BIN_SUB,
            "mul" => crate::cpu::BIN_MUL,
            "div" => crate::cpu::BIN_DIV,
            _ => unreachable!("binary op {op}"),
        };
        let a = self.data();
        let b = other.data();
        let a_strides = broadcast_strides(self.shape(), &out_shape);
        let b_strides = broadcast_strides(other.shape(), &out_shape);
        let mut out = vec![0.0f32; numel_of(&out_shape)];
        crate::cpu::broadcast_binary(&a, &b, &mut out, &out_shape, &a_strides, &b_strides, code)
            .expect("broadcast_binary");
        let (a_shape, b_shape) = (self.shape().to_vec(), other.shape().to_vec());
        let os = out_shape.clone();
        Self::op_output(
            out_shape,
            out,
            self.device(),
            vec![self.clone(), other.clone()],
            Box::new(move |g| {
                let mut ga = vec![0.0f32; g.len()];
                let mut gb = vec![0.0f32; g.len()];
                crate::cpu::broadcast_binary_backward(
                    &a,
                    &b,
                    g,
                    Some(&mut ga),
                    Some(&mut gb),
                    &os,
                    &a_strides,
                    &b_strides,
                    code,
                )
                .expect("broadcast_binary_backward");
                vec![
                    Some(reduce_grad_to(&ga, &os, &a_shape)),
                    Some(reduce_grad_to(&gb, &os, &b_shape)),
                ]
            }),
        )
    }

    /// `self + other`, PyTorch broadcasting. Backward: grad flows to both
    /// sides, summed over broadcast dims.
    pub fn add(&self, other: &Tensor) -> Tensor {
        self.binary(other, "add", |a, b| a + b, |_, _, g| (g, g))
    }

    /// `self - other`, broadcasting. Backward: `+g` / `-g`.
    pub fn sub(&self, other: &Tensor) -> Tensor {
        self.binary(other, "sub", |a, b| a - b, |_, _, g| (g, -g))
    }

    /// `self * other`, broadcasting. Backward: `g*b` / `g*a`.
    pub fn mul(&self, other: &Tensor) -> Tensor {
        self.binary(other, "mul", |a, b| a * b, |a, b, g| (g * b, g * a))
    }

    /// `self / other`, broadcasting. Backward: `g/b` / `-g*a/b^2`.
    pub fn div(&self, other: &Tensor) -> Tensor {
        self.binary(other, "div", |a, b| a / b, |a, b, g| (g / b, -g * a / (b * b)))
    }

    /// `silu(self) * other` (SwiGLU). ROCm: hand-written HIP
    /// `silu_mul` forward + backward kernels. CPU backward:
    /// `d_gate = g*up*silu'(gate)`, `d_up = g*silu(gate)`.
    pub fn silu_mul(&self, other: &Tensor) -> Tensor {
        self.check_same_device(other, "silu_mul");
        assert_eq!(
            self.shape(),
            other.shape(),
            "silu_mul: shapes {:?} and {:?} must match",
            self.shape(),
            other.shape()
        );
        if self.device() == Device::Rocm && (self.is_bf16_storage() || other.is_bf16_storage()) {
            assert!(
                self.is_bf16_storage() && other.is_bf16_storage(),
                "silu_mul: mixed f32/bf16 storage; cast both operands"
            );
            let storage = rocm_dispatch::silu_mul_bf16(self, other);
            let (gate, up) = (self.clone(), other.clone());
            let shape = self.shape().to_vec();
            let (need_gate, need_up) = (self.needs_grad(), other.needs_grad());
            return Self::rocm_output(
                shape.clone(),
                storage,
                vec![self.clone(), other.clone()],
                Box::new(move |g| {
                    // bf16 backward kernel: f32 grad_out -> f32 grads
                    // (autocast shape). A bf16-storage grad seed is
                    // widened first.
                    let g_f32 = if g.is_bf16_storage() {
                        Tensor::leaf_storage(
                            shape.clone(),
                            rocm_dispatch::cast_to_f32(g),
                        )
                    } else {
                        g.clone()
                    };
                    let (dgate, dup) = rocm_dispatch::silu_mul_bf16_backward(
                        &gate, &up, &g_f32, need_gate, need_up,
                    );
                    vec![
                        dgate.map(|s| Tensor::leaf_storage(shape.clone(), s)),
                        dup.map(|s| Tensor::leaf_storage(shape.clone(), s)),
                    ]
                }),
            );
        }
        if self.device() == Device::Rocm {
            let storage = rocm_dispatch::silu_mul(self, other);
            let (gate, up) = (self.clone(), other.clone());
            let shape = self.shape().to_vec();
            let (need_gate, need_up) = (self.needs_grad(), other.needs_grad());
            return Self::rocm_output(
                shape.clone(),
                storage,
                vec![self.clone(), other.clone()],
                Box::new(move |g| {
                    let (dgate, dup) =
                        rocm_dispatch::silu_mul_backward(&gate, &up, g, need_gate, need_up);
                    vec![
                        dgate.map(|s| Tensor::leaf_storage(shape.clone(), s)),
                        dup.map(|s| Tensor::leaf_storage(shape.clone(), s)),
                    ]
                }),
            );
        }
        let gate = self.data();
        let up = other.data();
        let mut out = vec![0.0f32; gate.len()];
        crate::cpu::silu_mul(&gate, &up, &mut out).expect("silu_mul");
        Self::op_output(
            self.shape().to_vec(),
            out,
            self.device(),
            vec![self.clone(), other.clone()],
            Box::new(move |g| {
                let mut dg = vec![0.0f32; g.len()];
                let mut du = vec![0.0f32; g.len()];
                crate::cpu::silu_mul_backward(
                    &gate,
                    &up,
                    g,
                    Some(&mut dg),
                    Some(&mut du),
                )
                .expect("silu_mul_backward");
                vec![Some(dg), Some(du)]
            }),
        )
    }

    // ---- scalar / unary ops ----------------------------------------------
    // CPU autograd; ROCm: generic unary HIP kernel + backward kernel
    // (op codes in crate::cpu, mirroring the kernel header).

    fn scalar_op(
        &self,
        op: &'static str,
        code: u32,
        param: f32,
        param2: f32,
        fwd: impl Fn(f32) -> f32,
        deriv: impl Fn(f32, f32) -> f32 + 'static, // (x, y) -> dy/dx
    ) -> Tensor {
        self.scalar_op3(op, code, param, param2, 0.0, fwd, deriv)
    }

    #[allow(clippy::too_many_arguments)]
    fn scalar_op3(
        &self,
        op: &'static str,
        code: u32,
        param: f32,
        param2: f32,
        param3: f32,
        fwd: impl Fn(f32) -> f32,
        deriv: impl Fn(f32, f32) -> f32 + 'static,
    ) -> Tensor {
        self.ensure_f32_storage(op);
        if self.device() == Device::Rocm {
            let storage = rocm_dispatch::unary(code, self, param, param2, param3);
            // Saved output alias for the backward kernel (shares the
            // allocation; the returned tensor is a separate handle).
            let y = Tensor::leaf_storage(self.shape().to_vec(), storage.clone());
            let x = self.clone();
            let shape = self.shape().to_vec();
            return Self::rocm_output(
                shape.clone(),
                storage,
                vec![self.clone()],
                Box::new(move |g| {
                    vec![Some(Tensor::leaf_storage(
                        shape.clone(),
                        rocm_dispatch::unary_backward(code, &x, &y, g, param, param2, param3),
                    ))]
                }),
            );
        }
        let _ = op;
        // CPU: same op-code dispatch as ROCm (fast-exp SIMD unary);
        // fwd/deriv closures are superseded by the code.
        let _ = (fwd, deriv);
        let x = self.data();
        let mut y = vec![0.0f32; x.len()];
        crate::cpu::unary(&x, &mut y, code, param, param2, param3).expect("unary");
        let y_clone = y.clone();
        Self::op_output(
            self.shape().to_vec(),
            y,
            self.device(),
            vec![self.clone()],
            Box::new(move |g| {
                let mut dx = vec![0.0f32; g.len()];
                crate::cpu::unary_backward(
                    &x, &y_clone, g, &mut dx, code, param, param2, param3,
                )
                .expect("unary_backward");
                vec![Some(dx)]
            }),
        )
    }

    pub fn add_scalar(&self, s: f32) -> Tensor {
        self.scalar_op("add_scalar", crate::cpu::UN_ADD_SCALAR, s, 0.0, |x| x + s, |_, _| 1.0)
    }

    pub fn sub_scalar(&self, s: f32) -> Tensor {
        self.scalar_op("sub_scalar", crate::cpu::UN_SUB_SCALAR, s, 0.0, |x| x - s, |_, _| 1.0)
    }

    pub fn mul_scalar(&self, s: f32) -> Tensor {
        self.scalar_op(
            "mul_scalar",
            crate::cpu::UN_MUL_SCALAR,
            s,
            0.0,
            |x| x * s,
            move |_, _| s,
        )
    }

    pub fn div_scalar(&self, s: f32) -> Tensor {
        self.scalar_op(
            "div_scalar",
            crate::cpu::UN_DIV_SCALAR,
            s,
            0.0,
            |x| x / s,
            move |_, _| 1.0 / s,
        )
    }

    /// `self ^ p` elementwise. Backward: `g * p * x^(p-1)`.
    pub fn pow_scalar(&self, p: f32) -> Tensor {
        self.scalar_op(
            "pow_scalar",
            crate::cpu::UN_POW_SCALAR,
            p,
            0.0,
            |x| x.powf(p),
            move |x, _| p * x.powf(p - 1.0),
        )
    }

    // ---- unary activations / math ---------------------------------------

    /// `-self`. Backward: `-g`.
    pub fn neg(&self) -> Tensor {
        self.scalar_op("neg", crate::cpu::UN_NEG, 0.0, 0.0, |x| -x, |_, _| -1.0)
    }

    /// `|self|`. Backward: `g * sign(x)` (0 at 0).
    pub fn abs(&self) -> Tensor {
        self.scalar_op("abs", crate::cpu::UN_ABS, 0.0, 0.0, |x| x.abs(), |x, _| x.signum())
    }

    /// `tanh(self)`. Backward: `g * (1 - y^2)`.
    pub fn tanh(&self) -> Tensor {
        self.scalar_op(
            "tanh",
            crate::cpu::UN_TANH,
            0.0,
            0.0,
            |x| x.tanh(),
            |_, y| 1.0 - y * y,
        )
    }

    /// `sigmoid(self)`. Backward: `g * y * (1 - y)`.
    pub fn sigmoid(&self) -> Tensor {
        self.scalar_op(
            "sigmoid",
            crate::cpu::UN_SIGMOID,
            0.0,
            0.0,
            sigmoid_scalar,
            |_, y| y * (1.0 - y),
        )
    }

    /// Fused gate transform `offset + scale * sigmoid(x + add)` in
    /// one kernel launch (beta/alpha gate chains: replaces
    /// add_scalar -> sigmoid -> mul_scalar -> add_scalar, 4 launches
    /// and 3 intermediate HBM round-trips).
    pub fn sigmoid_affine(&self, add: f32, scale: f32, offset: f32) -> Tensor {
        self.scalar_op3(
            "sigmoid_affine",
            crate::cpu::UN_SIGMOID_AFFINE,
            add,
            scale,
            offset,
            |x| offset + scale * sigmoid_scalar(x + add),
            move |x, _| {
                let s = sigmoid_scalar(x + add);
                scale * s * (1.0 - s)
            },
        )
    }

    /// `silu(self) = x * sigmoid(x)`.
    /// Backward: `g * (sigmoid(x) + x*sigmoid(x)*(1-sigmoid(x)))`.
    pub fn silu(&self) -> Tensor {
        self.scalar_op(
            "silu",
            crate::cpu::UN_SILU,
            0.0,
            0.0,
            silu_scalar,
            |x, _| silu_deriv(x),
        )
    }

    /// `relu(self)`. Backward: `g` where `x > 0`, else 0.
    pub fn relu(&self) -> Tensor {
        self.scalar_op(
            "relu",
            crate::cpu::UN_RELU,
            0.0,
            0.0,
            |x| x.max(0.0),
            |x, _| if x > 0.0 { 1.0 } else { 0.0 },
        )
    }

    /// Exact (erf) GELU. Backward via the analytic derivative.
    pub fn gelu(&self) -> Tensor {
        self.scalar_op(
            "gelu",
            crate::cpu::UN_GELU,
            0.0,
            0.0,
            |x| 0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2)),
            |x, _| {
                let cdf = 0.5 * (1.0 + erf(x / std::f32::consts::SQRT_2));
                let pdf = (-0.5 * x * x).exp() / (2.0 * std::f32::consts::PI).sqrt();
                cdf + x * pdf
            },
        )
    }

    /// `exp(self)`. Backward: `g * y`.
    pub fn exp(&self) -> Tensor {
        self.scalar_op("exp", crate::cpu::UN_EXP, 0.0, 0.0, |x| x.exp(), |_, y| y)
    }

    /// `log(self)`. Backward: `g / x`.
    pub fn log(&self) -> Tensor {
        self.scalar_op("log", crate::cpu::UN_LOG, 0.0, 0.0, |x| x.ln(), |x, _| 1.0 / x)
    }

    /// `sqrt(self)`. Backward: `g / (2y)`.
    pub fn sqrt(&self) -> Tensor {
        self.scalar_op(
            "sqrt",
            crate::cpu::UN_SQRT,
            0.0,
            0.0,
            |x| x.sqrt(),
            |_, y| 0.5 / y,
        )
    }

    /// `1/sqrt(self)`. Backward: `-0.5 * g * y^3`.
    pub fn rsqrt(&self) -> Tensor {
        self.scalar_op(
            "rsqrt",
            crate::cpu::UN_RSQRT,
            0.0,
            0.0,
            |x| 1.0 / x.sqrt(),
            |_, y| -0.5 * y * y * y,
        )
    }

    /// Clamp to `[min, max]`. Backward: `g` inside the range, else 0.
    pub fn clamp(&self, min: f32, max: f32) -> Tensor {
        self.scalar_op(
            "clamp",
            crate::cpu::UN_CLAMP,
            min,
            max,
            |x| x.clamp(min, max),
            move |x, _| if x >= min && x <= max { 1.0 } else { 0.0 },
        )
    }
}

pub(crate) fn sigmoid_scalar(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

pub(crate) fn silu_scalar(x: f32) -> f32 {
    x * sigmoid_scalar(x)
}

pub(crate) fn silu_deriv(x: f32) -> f32 {
    let s = sigmoid_scalar(x);
    s + x * s * (1.0 - s)
}

/// Abramowitz-Stegun erf approximation (|err| < 1.5e-7), enough for GELU.
fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    sign * y
}

// Operator trait sugar: `&a + &b`, `a + b`, `-&a`, etc. all route to the
// methods above (same broadcasting / device rules).
macro_rules! impl_binop {
    ($trait:ident, $method:ident) => {
        impl std::ops::$trait for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                Tensor::$method(self, rhs)
            }
        }
        impl std::ops::$trait for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                Tensor::$method(&self, &rhs)
            }
        }
        impl std::ops::$trait<&Tensor> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                Tensor::$method(&self, rhs)
            }
        }
        impl std::ops::$trait<Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                Tensor::$method(self, &rhs)
            }
        }
    };
}
impl_binop!(Add, add);
impl_binop!(Sub, sub);
impl_binop!(Mul, mul);
impl_binop!(Div, div);

impl std::ops::Neg for &Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::neg(self)
    }
}
impl std::ops::Neg for Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::neg(&self)
    }
}

// ---- reductions, normalization -------------------------------------------
//
// ROCm: reduce_dim/cumsum-style kernels + strided-copy broadcast
// backward; row kernels for softmax/log_softmax/rms_norm/l2_normalize
// on the last dim (other dims permute-compose). All with hand-written
// HIP backwards.

impl Tensor {
    fn reduce_dim(&self, dim: i32, keepdim: bool, mean: bool, op: &'static str) -> Tensor {
        self.ensure_f32_storage(op);
        let d = norm_dim(dim, self.ndim(), op);
        let shape = self.shape().to_vec();
        let n = shape[d] as f32;
        let mut out_shape = shape.clone();
        out_shape[d] = 1;
        let final_shape = if keepdim {
            out_shape.clone()
        } else {
            let mut s = out_shape.clone();
            s.remove(d);
            s
        };
        if self.device() == Device::Rocm {
            self.ensure_rocm_ndim(op);
            if shape[d] == 0 && mean {
                not_implemented(
                    "ROCm mean over an empty dim (CPU gives NaN; refusing to diverge silently)"
                        .to_string(),
                );
            }
            let (outer, inner) = split_outer_inner(&shape, d);
            let storage = rocm_dispatch::reduce_dim(self, outer, shape[d], inner, mean);
            // Backward: broadcast grad back along the reduced dim
            // (strided copy with stride 0 there, scaled for mean).
            let scale = if mean { 1.0 / n } else { 1.0 };
            let keep_strides = strides_of(&out_shape);
            let src_strides: Vec<usize> = (0..shape.len())
                .map(|i| if i == d { 0 } else { keep_strides[i] })
                .collect();
            let dst_strides = strides_of(&shape);
            let in_shape = shape.clone();
            return Self::rocm_output(
                final_shape,
                storage,
                vec![self.clone()],
                Box::new(move |g| {
                    vec![Some(Tensor::leaf_storage(
                        in_shape.clone(),
                        rocm_dispatch::strided_copy(
                            g,
                            &in_shape,
                            &src_strides,
                            &dst_strides,
                            0,
                            0,
                            scale,
                            numel_of(&in_shape),
                        ),
                    ))]
                }),
            );
        }
        let x = self.data();
        let mut out = vec![0.0f32; numel_of(&out_shape)];
        let (outer, inner) = split_outer_inner(&shape, d);
        crate::cpu::reduce_dim(&x, &mut out, outer, shape[d], inner, mean)
            .expect("reduce_dim");
        let scale = if mean { 1.0 / n } else { 1.0 };
        Self::op_output(
            final_shape,
            out,
            self.device(),
            vec![self.clone()],
            Box::new(move |g| {
                // Backward: broadcast grad back along the reduced dim
                // (divided by n for mean).
                let mut g_full = broadcast_to_data(g, &out_shape, &shape);
                if scale != 1.0 {
                    crate::cpu::mul_scalar_inplace(&mut g_full, scale);
                }
                vec![Some(g_full)]
            }),
        )
    }

    /// Sum over `dim`. Backward broadcasts grad along `dim`.
    pub fn sum(&self, dim: i32, keepdim: bool) -> Tensor {
        self.reduce_dim(dim, keepdim, false, "sum")
    }

    /// Mean over `dim`. Backward broadcasts `grad / size(dim)`.
    pub fn mean(&self, dim: i32, keepdim: bool) -> Tensor {
        self.reduce_dim(dim, keepdim, true, "mean")
    }

    /// Sum of all elements -> scalar. Backward fills grad everywhere.
    /// ROCm: composed from per-dim reductions (backward flows).
    pub fn sum_all(&self) -> Tensor {
        if self.device() == Device::Rocm {
            if self.ndim() == 0 {
                return self.clone();
            }
            let mut result = self.clone();
            for dim in (0..self.ndim()).rev() {
                result = result.sum(dim as i32, false);
            }
            return result;
        }
        let total: f32 = crate::cpu::sum_all(&self.data());
        let n = self.numel();
        Self::op_output(
            vec![],
            vec![total],
            self.device(),
            vec![self.clone()],
            Box::new(move |g| vec![Some(vec![g[0]; n])]),
        )
    }

    /// Mean of all elements -> scalar. Backward fills `grad / numel`.
    pub fn mean_all(&self) -> Tensor {
        if self.device() == Device::Rocm {
            let n = self.numel();
            return self.sum_all().mul_scalar(1.0 / n as f32);
        }
        let n = self.numel();
        let total: f32 = crate::cpu::sum_all(&self.data()) / n as f32;
        Self::op_output(
            vec![],
            vec![total],
            self.device(),
            vec![self.clone()],
            Box::new(move |g| vec![Some(vec![g[0] / n as f32; n])]),
        )
    }

    /// Permute `dim` to last, apply `f`, permute back (ROCm row-kernel
    /// composition for non-last dims; autograd flows through permutes).
    fn via_last_dim(&self, d: usize, f: impl Fn(&Tensor) -> Tensor) -> Tensor {
        let mut dims: Vec<usize> = (0..self.ndim()).filter(|&i| i != d).collect();
        dims.push(d);
        let permuted = self.permute(&dims);
        let out = f(&permuted);
        let mut inv = vec![0usize; self.ndim()];
        for (new_pos, &old_pos) in dims.iter().enumerate() {
            inv[old_pos] = new_pos;
        }
        out.permute(&inv)
    }

    /// Softmax over `dim` (max-subtracted). Backward:
    /// `dx = y * (g - sum(g*y, dim, keepdim))`.
    /// ROCm: last-dim HIP kernel + backward; other dims permute-compose.
    pub fn softmax(&self, dim: i32) -> Tensor {
        self.ensure_f32_storage("softmax");
        let d = norm_dim(dim, self.ndim(), "softmax");
        if self.device() == Device::Rocm {
            if d != self.ndim() - 1 {
                return self.via_last_dim(d, |t| t.softmax(-1));
            }
            let cols = self.shape()[d];
            let rows = self.numel() / cols;
            let storage = rocm_dispatch::softmax_rows(self, rows, cols);
            let y = Tensor::leaf_storage(self.shape().to_vec(), storage.clone());
            let shape = self.shape().to_vec();
            return Self::rocm_output(
                shape.clone(),
                storage,
                vec![self.clone()],
                Box::new(move |g| {
                    vec![Some(Tensor::leaf_storage(
                        shape.clone(),
                        rocm_dispatch::softmax_backward(&y, g, rows, cols),
                    ))]
                }),
            );
        }
        let shape = self.shape().to_vec();
        let x = self.data();
        if d == shape.len() - 1 {
            // CPU last-dim fast path (parallel rows, fast exp).
            let cols = shape[d];
            let rows = x.len() / cols;
            let mut y = vec![0.0f32; x.len()];
            crate::cpu::softmax_rows(&x, &mut y, rows, cols).expect("softmax_rows");
            let y_clone = y.clone();
            return Self::op_output(
                shape,
                y,
                self.device(),
                vec![self.clone()],
                Box::new(move |g| {
                    let mut dx = vec![0.0f32; g.len()];
                    crate::cpu::softmax_backward(&y_clone, g, &mut dx, rows, cols)
                        .expect("softmax_backward");
                    vec![Some(dx)]
                }),
            );
        }
        let y = softmax_data(&x, &shape, d);
        let y_clone = y.clone();
        Self::op_output(
            shape.clone(),
            y,
            self.device(),
            vec![self.clone()],
            Box::new(move |g| {
                // dot = sum(g*y) along dim, kept broadcastable
                let mut keep = shape.clone();
                keep[d] = 1;
                let gy: Vec<f32> = g.iter().zip(y_clone.iter()).map(|(a, b)| a * b).collect();
                let mut dot = vec![0.0f32; numel_of(&keep)];
                let rs: Vec<usize> = {
                    let os = strides_of(&keep);
                    (0..shape.len()).map(|i| if i == d { 0 } else { os[i] }).collect()
                };
                for (flat, v) in gy.iter().enumerate() {
                    let idx = unravel(flat, &shape);
                    let pos: usize = idx.iter().zip(rs.iter()).map(|(i, s)| i * s).sum();
                    dot[pos] += v;
                }
                let dot_full = broadcast_to_data(&dot, &keep, &shape);
                vec![Some(
                    (0..g.len())
                        .map(|i| y_clone[i] * (g[i] - dot_full[i]))
                        .collect(),
                )]
            }),
        )
    }

    /// Log-softmax over `dim`. Backward: `dx = g - y * sum(g, dim, keepdim)`
    /// where `y = softmax(x)`.
    /// ROCm: last-dim HIP kernel + backward; other dims permute-compose.
    pub fn log_softmax(&self, dim: i32) -> Tensor {
        self.ensure_f32_storage("log_softmax");
        let d = norm_dim(dim, self.ndim(), "log_softmax");
        if self.device() == Device::Rocm {
            if d != self.ndim() - 1 {
                return self.via_last_dim(d, |t| t.log_softmax(-1));
            }
            let cols = self.shape()[d];
            let rows = self.numel() / cols;
            let storage = rocm_dispatch::log_softmax_rows(self, rows, cols);
            let y = Tensor::leaf_storage(self.shape().to_vec(), storage.clone());
            let shape = self.shape().to_vec();
            return Self::rocm_output(
                shape.clone(),
                storage,
                vec![self.clone()],
                Box::new(move |g| {
                    vec![Some(Tensor::leaf_storage(
                        shape.clone(),
                        rocm_dispatch::log_softmax_backward(&y, g, rows, cols),
                    ))]
                }),
            );
        }
        let shape = self.shape().to_vec();
        let x = self.data();
        if d == shape.len() - 1 {
            let cols = shape[d];
            let rows = x.len() / cols;
            let mut out = vec![0.0f32; x.len()];
            crate::cpu::log_softmax_rows(&x, &mut out, rows, cols)
                .expect("log_softmax_rows");
            let y_clone = out.clone();
            return Self::op_output(
                shape,
                out,
                self.device(),
                vec![self.clone()],
                Box::new(move |g| {
                    let mut dx = vec![0.0f32; g.len()];
                    crate::cpu::log_softmax_backward(&y_clone, g, &mut dx, rows, cols)
                        .expect("log_softmax_backward");
                    vec![Some(dx)]
                }),
            );
        }
        let y = softmax_data(&x, &shape, d);
        let out: Vec<f32> = y.iter().map(|v| v.max(1e-45).ln()).collect();
        Self::op_output(
            shape.clone(),
            out,
            self.device(),
            vec![self.clone()],
            Box::new(move |g| {
                let mut keep = shape.clone();
                keep[d] = 1;
                let mut sum_g = vec![0.0f32; numel_of(&keep)];
                let rs: Vec<usize> = {
                    let os = strides_of(&keep);
                    (0..shape.len()).map(|i| if i == d { 0 } else { os[i] }).collect()
                };
                for (flat, v) in g.iter().enumerate() {
                    let idx = unravel(flat, &shape);
                    let pos: usize = idx.iter().zip(rs.iter()).map(|(i, s)| i * s).sum();
                    sum_g[pos] += v;
                }
                let sum_full = broadcast_to_data(&sum_g, &keep, &shape);
                vec![Some(
                    (0..g.len()).map(|i| g[i] - y[i] * sum_full[i]).collect(),
                )]
            }),
        )
    }

    /// RMSNorm over the last dim: `y = x / sqrt(mean(x^2) + eps) * weight`,
    /// `weight` shape `[last_dim]`.
    /// Backward (per row, `r = 1/sqrt(mean(x^2)+eps)`, `h = g*weight`):
    /// `dweight += g * x * r` summed over rows;
    /// `dx = r*h - x * r^3 / D * sum(h*x)`.
    /// ROCm: HIP forward + backward kernels (dweight deterministic,
    /// no atomics).
    pub fn rms_norm(&self, weight: &Tensor, eps: f32) -> Tensor {
        self.check_same_device(weight, "rms_norm");
        assert!(self.ndim() >= 1, "rms_norm: need at least 1 dim");
        let cols = *self.shape().last().unwrap();
        assert_eq!(
            weight.shape(),
            [cols],
            "rms_norm: weight shape {:?} != [{cols}]",
            weight.shape()
        );
        assert!(eps.is_finite() && eps >= 0.0, "rms_norm: invalid eps {eps}");
        assert!(cols > 0, "rms_norm: last dim must be > 0");
        let rows = self.numel() / cols;
        if self.device() == Device::Rocm && (self.is_bf16_storage() || weight.is_bf16_storage()) {
            assert!(
                self.is_bf16_storage() && weight.is_bf16_storage(),
                "rms_norm: mixed f32/bf16 storage; cast both operands \
                 (autocast keeps norm weight f32 in PyTorch; here cast explicitly)"
            );
            let storage = rocm_dispatch::rms_norm_bf16(self, weight, rows, cols, eps);
            let (x, w) = (self.clone(), weight.clone());
            let shape = self.shape().to_vec();
            let (need_dx, need_dw) = (self.needs_grad(), weight.needs_grad());
            return Self::rocm_output(
                shape.clone(),
                storage,
                vec![self.clone(), weight.clone()],
                Box::new(move |g| {
                    // bf16 backward kernel: f32 grad_out -> f32
                    // dx/dweight (autocast shape).
                    let g_f32 = if g.is_bf16_storage() {
                        Tensor::leaf_storage(
                            shape.clone(),
                            rocm_dispatch::cast_to_f32(g),
                        )
                    } else {
                        g.clone()
                    };
                    let (dx, dw) = rocm_dispatch::rms_norm_bf16_backward(
                        &x, &w, &g_f32, rows, cols, eps, need_dx, need_dw,
                    );
                    vec![
                        dx.map(|s| Tensor::leaf_storage(shape.clone(), s)),
                        dw.map(|s| Tensor::leaf_storage(vec![cols], s)),
                    ]
                }),
            );
        }
        if self.device() == Device::Rocm {
            let storage = rocm_dispatch::rms_norm(self, weight, rows, cols, eps);
            let (x, w) = (self.clone(), weight.clone());
            let shape = self.shape().to_vec();
            let (need_dx, need_dw) = (self.needs_grad(), weight.needs_grad());
            return Self::rocm_output(
                shape.clone(),
                storage,
                vec![self.clone(), weight.clone()],
                Box::new(move |g| {
                    let (dx, dw) = rocm_dispatch::rms_norm_backward(
                        &x, &w, g, rows, cols, eps, need_dx, need_dw,
                    );
                    vec![
                        dx.map(|s| Tensor::leaf_storage(shape.clone(), s)),
                        dw.map(|s| Tensor::leaf_storage(vec![cols], s)),
                    ]
                }),
            );
        }
        let x = self.data();
        let w = weight.data();
        let mut out = vec![0.0f32; x.len()];
        crate::cpu::rms_norm(&x, &w, &mut out, rows, cols, eps).expect("rms_norm");
        Self::op_output(
            self.shape().to_vec(),
            out,
            self.device(),
            vec![self.clone(), weight.clone()],
            Box::new(move |g| {
                let mut dx = vec![0.0f32; x.len()];
                let mut dw = vec![0.0f32; cols];
                crate::cpu::rms_norm_backward(
                    &x,
                    &w,
                    g,
                    Some(&mut dx),
                    Some(&mut dw),
                    rows,
                    cols,
                    eps,
                )
                .expect("rms_norm_backward");
                vec![Some(dx), Some(dw)]
            }),
        )
    }

    /// L2-normalize over `dim`: `y = x / max(||x||_2, eps)`, eps=1e-12.
    /// Backward: `dx = (g - y*(g·y)) / ||x||` along `dim`.
    /// ROCm: last-dim HIP kernel + backward; other dims permute-compose.
    pub fn l2_normalize(&self, dim: i32) -> Tensor {
        self.ensure_f32_storage("l2_normalize");
        let d = norm_dim(dim, self.ndim(), "l2_normalize");
        if self.device() == Device::Rocm {
            if d != self.ndim() - 1 {
                return self.via_last_dim(d, |t| t.l2_normalize(-1));
            }
            let cols = self.shape()[d];
            let rows = self.numel() / cols;
            let storage = rocm_dispatch::l2_normalize_rows(self, rows, cols);
            let y = Tensor::leaf_storage(self.shape().to_vec(), storage.clone());
            let x = self.clone();
            let shape = self.shape().to_vec();
            return Self::rocm_output(
                shape.clone(),
                storage,
                vec![self.clone()],
                Box::new(move |g| {
                    vec![Some(Tensor::leaf_storage(
                        shape.clone(),
                        rocm_dispatch::l2_normalize_backward(&x, &y, g, rows, cols),
                    ))]
                }),
            );
        }
        let shape = self.shape().to_vec();
        let x = self.data();
        if d == shape.len() - 1 {
            let cols = shape[d];
            let rows = x.len() / cols;
            let mut out = vec![0.0f32; x.len()];
            crate::cpu::l2_normalize_rows(&x, &mut out, rows, cols)
                .expect("l2_normalize_rows");
            let y = out.clone();
            return Self::op_output(
                shape,
                out,
                self.device(),
                vec![self.clone()],
                Box::new(move |g| {
                    let mut dx = vec![0.0f32; g.len()];
                    crate::cpu::l2_normalize_backward(&x, &y, g, &mut dx, rows, cols)
                        .expect("l2_normalize_backward");
                    vec![Some(dx)]
                }),
            );
        }
        // Move dim to last via index math: iterate slices along dim.
        let (outer, inner) = split_outer_inner(&shape, d);
        let n = shape[d];
        let mut out = vec![0.0f32; x.len()];
        let mut norms = vec![0.0f32; outer * inner];
        for o in 0..outer {
            for i in 0..inner {
                let base = o * n * inner + i;
                let norm = (0..n)
                    .map(|k| x[base + k * inner] * x[base + k * inner])
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-12);
                norms[o * inner + i] = norm;
                for k in 0..n {
                    out[base + k * inner] = x[base + k * inner] / norm;
                }
            }
        }
        let y = out.clone();
        Self::op_output(
            shape,
            out,
            self.device(),
            vec![self.clone()],
            Box::new(move |g| {
                let mut dx = vec![0.0f32; g.len()];
                for o in 0..outer {
                    for i in 0..inner {
                        let base = o * n * inner + i;
                        let norm = norms[o * inner + i];
                        let dot: f32 = (0..n)
                            .map(|k| g[base + k * inner] * y[base + k * inner])
                            .sum();
                        for k in 0..n {
                            dx[base + k * inner] =
                                (g[base + k * inner] - y[base + k * inner] * dot) / norm;
                        }
                    }
                }
                vec![Some(dx)]
            }),
        )
    }
}

pub(crate) fn split_outer_inner(shape: &[usize], d: usize) -> (usize, usize) {
    let outer: usize = shape[..d].iter().product();
    let inner: usize = shape[d + 1..].iter().product();
    (outer, inner)
}

pub(crate) fn softmax_data(x: &[f32], shape: &[usize], d: usize) -> Vec<f32> {
    let (outer, inner) = split_outer_inner(shape, d);
    let n = shape[d];
    let mut out = vec![0.0f32; x.len()];
    if inner == 1 {
        crate::cpu::softmax_rows(x, &mut out, outer, n).expect("softmax_rows");
        return out;
    }
    for o in 0..outer {
        for i in 0..inner {
            let base = o * n * inner + i;
            let max = (0..n)
                .map(|k| x[base + k * inner])
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for k in 0..n {
                let e = (x[base + k * inner] - max).exp();
                out[base + k * inner] = e;
                sum += e;
            }
            for k in 0..n {
                out[base + k * inner] /= sum;
            }
        }
    }
    out
}

// ---- shape / indexing ops --------------------------------------------------
//
// reshape/view/unsqueeze/squeeze are views sharing storage on both
// devices. permute/narrow/cat/shift materialize via the strided-copy
// HIP kernel on ROCm (backward: inverse permute / scatter into zeros /
// narrow / inverse shift). cumsum and tril_masked_fill have dedicated
// kernels + backwards.

impl Tensor {
    /// Reshape (row-major view, shares storage). All dims must be
    /// positive and multiply to numel; for a `-1` dim use
    /// [`Tensor::reshape_signed`]. Backward: reshape grad back (view).
    pub fn reshape(&self, shape: &[usize]) -> Tensor {
        assert_eq!(
            numel_of(shape),
            self.numel(),
            "reshape: shape {shape:?} has {} elements, tensor has {}",
            numel_of(shape),
            self.numel()
        );
        if shape == self.shape() {
            return self.clone();
        }
        let in_shape = self.shape().to_vec();
        Self::op_output_storage(
            shape.to_vec(),
            self.storage_clone(),
            vec![self.clone()],
            Box::new(move |g| {
                vec![Some(Tensor::leaf_storage(
                    in_shape.clone(),
                    g.storage_clone(),
                ))]
            }),
        )
    }

    /// Reshape allowing one `-1` dim to be inferred (PyTorch style).
    pub fn reshape_signed(&self, shape: &[i64]) -> Tensor {
        let mut known = 1usize;
        let mut infer_at: Option<usize> = None;
        for (i, &d) in shape.iter().enumerate() {
            if d == -1 {
                assert!(infer_at.is_none(), "reshape_signed: at most one -1 dim");
                infer_at = Some(i);
            } else {
                assert!(d > 0, "reshape_signed: invalid dim {d}");
                known *= d as usize;
            }
        }
        let mut out: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        if let Some(i) = infer_at {
            assert!(
                known > 0 && self.numel() % known == 0,
                "reshape_signed: cannot infer -1 for shape {shape:?} with {} elements",
                self.numel()
            );
            out[i] = self.numel() / known;
        }
        self.reshape(&out)
    }

    /// Alias for [`Tensor::reshape`] (storage is always contiguous here).
    pub fn view(&self, shape: &[usize]) -> Tensor {
        self.reshape(shape)
    }

    /// Permute dims (materialized copy). Backward: inverse permutation.
    pub fn permute(&self, dims: &[usize]) -> Tensor {
        self.ensure_f32_storage("permute");
        assert_eq!(
            dims.len(),
            self.ndim(),
            "permute: {} dims for {}-dim tensor",
            dims.len(),
            self.ndim()
        );
        let mut seen = vec![false; self.ndim()];
        for &d in dims {
            assert!(d < self.ndim() && !seen[d], "permute: invalid dims {dims:?}");
            seen[d] = true;
        }
        let in_shape = self.shape().to_vec();
        let out_shape: Vec<usize> = dims.iter().map(|&d| in_shape[d]).collect();
        if self.device() == Device::Rocm {
            self.ensure_rocm_ndim("permute");
            let in_strides = strides_of(&in_shape);
            let src_strides: Vec<usize> = dims.iter().map(|&d| in_strides[d]).collect();
            let dst_strides = strides_of(&out_shape);
            let storage = rocm_dispatch::strided_copy(
                self,
                &out_shape,
                &src_strides,
                &dst_strides,
                0,
                0,
                1.0,
                self.numel(),
            );
            let dims_owned = dims.to_vec();
            return Self::rocm_output(
                out_shape,
                storage,
                vec![self.clone()],
                Box::new(move |g| {
                    let mut inv = vec![0usize; dims_owned.len()];
                    for (new_pos, &old_pos) in dims_owned.iter().enumerate() {
                        inv[old_pos] = new_pos;
                    }
                    vec![Some(g.permute(&inv))]
                }),
            );
        }
        let out = permute_data(&self.data(), &in_shape, dims);
        let dims_owned = dims.to_vec();
        let out_shape_clone = out_shape.clone();
        Self::op_output(
            out_shape,
            out,
            self.device(),
            vec![self.clone()],
            Box::new(move |g| {
                // Inverse permutation.
                let mut inv = vec![0usize; dims_owned.len()];
                for (new_pos, &old_pos) in dims_owned.iter().enumerate() {
                    inv[old_pos] = new_pos;
                }
                vec![Some(permute_data(g, &out_shape_clone, &inv))]
            }),
        )
    }

    /// Swap two dims. Backward: same transpose.
    pub fn transpose(&self, d0: i32, d1: i32) -> Tensor {
        let a = norm_dim(d0, self.ndim(), "transpose");
        let b = norm_dim(d1, self.ndim(), "transpose");
        let mut dims: Vec<usize> = (0..self.ndim()).collect();
        dims.swap(a, b);
        self.permute(&dims)
    }

    /// Transpose the last two dims (PyTorch `mT` for matrices/batches).
    /// Materializes a copy; `functional::linear` avoids this on ROCm
    /// via the GEMM trans_b path.
    pub fn transpose_last2(&self) -> Tensor {
        assert!(self.ndim() >= 2, "transpose_last2: need at least 2 dims");
        self.transpose(-2, -1)
    }

    /// Slice `len` elements of `dim` starting at `start`.
    /// Backward: scatter grad into zeros at the same slice.
    pub fn narrow(&self, dim: i32, start: usize, len: usize) -> Tensor {
        let d = norm_dim(dim, self.ndim(), "narrow");
        let shape = self.shape().to_vec();
        assert!(
            start + len <= shape[d],
            "narrow: start {start} + len {len} exceeds dim {dim} of size {}",
            shape[d]
        );
        let (outer, inner) = split_outer_inner(&shape, d);
        let n = shape[d];
        let mut out_shape = shape.clone();
        out_shape[d] = len;
        if self.device() == Device::Rocm {
            self.ensure_rocm_ndim("narrow");
            let src_strides = strides_of(&shape);
            let dst_strides = strides_of(&out_shape);
            let storage = rocm_dispatch::strided_copy(
                self,
                &out_shape,
                &src_strides,
                &dst_strides,
                start * inner,
                0,
                1.0,
                numel_of(&out_shape),
            );
            let in_shape = shape.clone();
            let out_shape_bwd = out_shape.clone();
            return Self::rocm_output(
                out_shape,
                storage,
                vec![self.clone()],
                Box::new(move |g| {
                    // Scatter grad into a zeroed input-shaped buffer.
                    let mut dx = rocm_dispatch::zeros(numel_of(&in_shape));
                    rocm_dispatch::strided_copy_into(
                        g,
                        &mut dx,
                        &out_shape_bwd,
                        &dst_strides,
                        &src_strides,
                        0,
                        start * inner,
                        1.0,
                    );
                    vec![Some(Tensor::leaf_storage(in_shape.clone(), dx))]
                }),
            );
        }
        let x = self.data();
        let mut out = vec![0.0f32; outer * len * inner];
        for o in 0..outer {
            for k in 0..len {
                let src = o * n * inner + (start + k) * inner;
                let dst = o * len * inner + k * inner;
                out[dst..dst + inner].copy_from_slice(&x[src..src + inner]);
            }
        }
        let total = self.numel();
        Self::op_output(
            out_shape,
            out,
            self.device(),
            vec![self.clone()],
            Box::new(move |g| {
                let mut dx = vec![0.0f32; total];
                for o in 0..outer {
                    for k in 0..len {
                        let dst = o * n * inner + (start + k) * inner;
                        let src = o * len * inner + k * inner;
                        dx[dst..dst + inner].copy_from_slice(&g[src..src + inner]);
                    }
                }
                vec![Some(dx)]
            }),
        )
    }

    /// Select index `index` along `dim`, dropping that dim.
    pub fn select(&self, dim: i32, index: usize) -> Tensor {
        let d = norm_dim(dim, self.ndim(), "select");
        assert!(
            index < self.shape()[d],
            "select: index {index} out of range for dim {dim} of size {}",
            self.shape()[d]
        );
        let narrowed = self.narrow(dim, index, 1);
        let mut shape = self.shape().to_vec();
        shape.remove(d);
        narrowed.reshape(&shape)
    }

    /// Split into at most `n` chunks along `dim` (PyTorch `chunk`:
    /// chunk size = ceil(size/n), last chunk may be smaller).
    pub fn chunk(&self, n: usize, dim: i32) -> Vec<Tensor> {
        assert!(n >= 1, "chunk: n must be >= 1");
        let d = norm_dim(dim, self.ndim(), "chunk");
        let size = self.shape()[d];
        let chunk_size = size.div_ceil(n);
        let mut out = Vec::new();
        let mut start = 0;
        while start < size {
            let len = chunk_size.min(size - start);
            out.push(self.narrow(dim, start, len));
            start += len;
        }
        out
    }

    /// Split along `dim` into pieces of the given sizes.
    pub fn split(&self, sizes: &[usize], dim: i32) -> Vec<Tensor> {
        let d = norm_dim(dim, self.ndim(), "split");
        assert_eq!(
            sizes.iter().sum::<usize>(),
            self.shape()[d],
            "split: sizes {sizes:?} do not sum to dim size {}",
            self.shape()[d]
        );
        let mut out = Vec::new();
        let mut start = 0;
        for &len in sizes {
            out.push(self.narrow(dim, start, len));
            start += len;
        }
        out
    }

    /// Concatenate tensors along `dim`. Backward: split grad back out.
    pub fn cat(tensors: &[Tensor], dim: i32) -> Tensor {
        for t in tensors { t.ensure_f32_storage("cat"); }
        assert!(!tensors.is_empty(), "cat: no tensors given");
        let first = &tensors[0];
        let d = norm_dim(dim, first.ndim(), "cat");
        let mut out_shape = first.shape().to_vec();
        let mut total = 0usize;
        for t in tensors {
            first.check_same_device(t, "cat");
            assert_eq!(t.ndim(), first.ndim(), "cat: ndim mismatch");
            for i in 0..t.ndim() {
                if i != d {
                    assert_eq!(
                        t.shape()[i],
                        first.shape()[i],
                        "cat: shape mismatch {:?} vs {:?}",
                        t.shape(),
                        first.shape()
                    );
                }
            }
            total += t.shape()[d];
        }
        out_shape[d] = total;
        let sizes: Vec<usize> = tensors.iter().map(|t| t.shape()[d]).collect();
        if first.device() == Device::Rocm {
            first.ensure_rocm_ndim("cat");
            let (_, inner) = split_outer_inner(&out_shape, d);
            let dst_strides = strides_of(&out_shape);
            let mut storage = rocm_dispatch::zeros(numel_of(&out_shape));
            let mut offset = 0usize;
            for t in tensors {
                let src_strides = strides_of(t.shape());
                rocm_dispatch::strided_copy_into(
                    t,
                    &mut storage,
                    t.shape(),
                    &src_strides,
                    &dst_strides,
                    0,
                    offset * inner,
                    1.0,
                );
                offset += t.shape()[d];
            }
            return Self::rocm_output(
                out_shape,
                storage,
                tensors.to_vec(),
                Box::new(move |g| {
                    let mut start = 0usize;
                    sizes
                        .iter()
                        .map(|&len| {
                            let piece = g.narrow(dim, start, len);
                            start += len;
                            Some(piece)
                        })
                        .collect()
                }),
            );
        }
        let (outer, inner) = split_outer_inner(&out_shape, d);
        let mut out = vec![0.0f32; numel_of(&out_shape)];
        let mut offsets = Vec::new();
        let mut offset = 0usize;
        for t in tensors {
            offsets.push(offset);
            let n = t.shape()[d];
            let data = t.data();
            for o in 0..outer {
                for k in 0..n {
                    let src = o * n * inner + k * inner;
                    let dst = o * total * inner + (offset + k) * inner;
                    out[dst..dst + inner].copy_from_slice(&data[src..src + inner]);
                }
            }
            offset += n;
        }
        Self::op_output(
            out_shape,
            out,
            first.device(),
            tensors.to_vec(),
            Box::new(move |g| {
                sizes
                    .iter()
                    .zip(offsets.iter())
                    .map(|(&n, &off)| {
                        let mut dx = vec![0.0f32; outer * n * inner];
                        for o in 0..outer {
                            for k in 0..n {
                                let src = o * total * inner + (off + k) * inner;
                                let dst = o * n * inner + k * inner;
                                dx[dst..dst + inner].copy_from_slice(&g[src..src + inner]);
                            }
                        }
                        Some(dx)
                    })
                    .collect()
            }),
        )
    }

    /// Zero-padded shift along `dim`: `out[..., t, ...] = x[..., t - lag, ...]`
    /// (0 where `t - lag` is out of range). Positive `lag` delays the
    /// sequence — the tap operation the MoreL recurrence needs.
    /// Backward: shift by `-lag`.
    pub fn shift_lag(&self, dim: i32, lag: i32) -> Tensor {
        self.ensure_f32_storage("shift_lag");
        let d = norm_dim(dim, self.ndim(), "shift_lag");
        let shape = self.shape().to_vec();
        if self.device() == Device::Rocm {
            self.ensure_rocm_ndim("shift_lag");
            let (_, inner) = split_outer_inner(&shape, d);
            let n = shape[d] as i32;
            let mut storage = rocm_dispatch::zeros(self.numel());
            // Copy the overlapping window into the zeroed output.
            let (src_start, dst_start, len) = if lag >= 0 {
                (0usize, lag as usize, (n - lag).max(0) as usize)
            } else {
                ((-lag) as usize, 0usize, (n + lag).max(0) as usize)
            };
            if len > 0 {
                let mut window_shape = shape.clone();
                window_shape[d] = len;
                let strides = strides_of(&shape);
                rocm_dispatch::strided_copy_into(
                    self,
                    &mut storage,
                    &window_shape,
                    &strides,
                    &strides,
                    src_start * inner,
                    dst_start * inner,
                    1.0,
                );
            }
            return Self::rocm_output(
                shape,
                storage,
                vec![self.clone()],
                Box::new(move |g| vec![Some(g.shift_lag(dim, -lag))]),
            );
        }
        let out = shift_data(&self.data(), &shape, d, lag);
        Self::op_output(
            shape.clone(),
            out,
            self.device(),
            vec![self.clone()],
            Box::new(move |g| vec![Some(shift_data(g, &shape, d, -lag))]),
        )
    }

    /// Cumulative sum along `dim`. Backward: reverse cumulative sum of grad.
    pub fn cumsum(&self, dim: i32) -> Tensor {
        self.ensure_f32_storage("cumsum");
        let d = norm_dim(dim, self.ndim(), "cumsum");
        let shape = self.shape().to_vec();
        let (outer, inner) = split_outer_inner(&shape, d);
        let n = shape[d];
        if self.device() == Device::Rocm {
            let storage = rocm_dispatch::cumsum(self, outer, n, inner, false);
            let shape_bwd = shape.clone();
            return Self::rocm_output(
                shape,
                storage,
                vec![self.clone()],
                Box::new(move |g| {
                    vec![Some(Tensor::leaf_storage(
                        shape_bwd.clone(),
                        rocm_dispatch::cumsum(g, outer, n, inner, true),
                    ))]
                }),
            );
        }
        let x = self.data();
        let mut out = vec![0.0f32; x.len()];
        crate::cpu::cumsum(&x, &mut out, outer, n, inner, false).expect("cumsum");
        Self::op_output(
            shape,
            out,
            self.device(),
            vec![self.clone()],
            Box::new(move |g| {
                let mut dx = vec![0.0f32; g.len()];
                crate::cpu::cumsum(g, &mut dx, outer, n, inner, true).expect("cumsum bwd");
                vec![Some(dx)]
            }),
        )
    }

    /// Fill positions strictly above the `diagonal`-th diagonal of the last
    /// two dims with `value` (causal masking: `diagonal=0` keeps `j <= i`).
    /// Backward: grad zeroed at filled positions.
    pub fn tril_masked_fill(&self, diagonal: i32, value: f32) -> Tensor {
        self.ensure_f32_storage("tril_masked_fill");
        assert!(self.ndim() >= 2, "tril_masked_fill: need at least 2 dims");
        let (rows, cols) = (self.shape()[self.ndim() - 2], self.shape()[self.ndim() - 1]);
        let batch = self.numel() / (rows * cols);
        if self.device() == Device::Rocm {
            let storage =
                rocm_dispatch::tril_mask(self, batch, rows, cols, diagonal, value, 0);
            let shape = self.shape().to_vec();
            return Self::rocm_output(
                shape.clone(),
                storage,
                vec![self.clone()],
                Box::new(move |g| {
                    vec![Some(Tensor::leaf_storage(
                        shape.clone(),
                        rocm_dispatch::tril_mask(g, batch, rows, cols, diagonal, 0.0, 1),
                    ))]
                }),
            );
        }
        let x = self.data();
        let mut out = vec![0.0f32; x.len()];
        crate::cpu::tril_mask(&x, &mut out, batch, rows, cols, diagonal, value, 0)
            .expect("tril_mask");
        Self::op_output(
            self.shape().to_vec(),
            out,
            self.device(),
            vec![self.clone()],
            Box::new(move |g| {
                let mut dx = vec![0.0f32; g.len()];
                crate::cpu::tril_mask(g, &mut dx, batch, rows, cols, diagonal, 0.0, 1)
                    .expect("tril_mask bwd");
                vec![Some(dx)]
            }),
        )
    }

    /// Insert a size-1 dim at `dim` (may be negative, PyTorch range).
    pub fn unsqueeze(&self, dim: i32) -> Tensor {
        let nd = self.ndim() as i32;
        let d = if dim < 0 { dim + nd + 1 } else { dim };
        assert!(
            (0..=nd).contains(&d),
            "unsqueeze: dim {dim} out of range for {}-dim tensor",
            self.ndim()
        );
        let mut shape = self.shape().to_vec();
        shape.insert(d as usize, 1);
        self.reshape(&shape)
    }

    /// Remove a size-1 dim at `dim`.
    pub fn squeeze(&self, dim: i32) -> Tensor {
        let d = norm_dim(dim, self.ndim(), "squeeze");
        assert_eq!(
            self.shape()[d],
            1,
            "squeeze: dim {dim} has size {}, not 1",
            self.shape()[d]
        );
        let mut shape = self.shape().to_vec();
        shape.remove(d);
        self.reshape(&shape)
    }
}

pub(crate) fn permute_data(data: &[f32], shape: &[usize], dims: &[usize]) -> Vec<f32> {
    let out_shape: Vec<usize> = dims.iter().map(|&d| shape[d]).collect();
    let in_strides = strides_of(shape);
    let mut out = vec![0.0f32; data.len()];
    if dims.len() <= 4 {
        // CPU fast path: parallel odometer strided copy.
        let strides: Vec<usize> = dims.iter().map(|&d| in_strides[d]).collect();
        crate::cpu::permute_copy(data, &mut out, &out_shape, &strides)
            .expect("permute_copy");
        return out;
    }
    for (flat, slot) in out.iter_mut().enumerate() {
        let idx = unravel(flat, &out_shape);
        let mut pos = 0usize;
        for (new_pos, &old_pos) in dims.iter().enumerate() {
            pos += idx[new_pos] * in_strides[old_pos];
        }
        *slot = data[pos];
    }
    out
}

fn shift_data(data: &[f32], shape: &[usize], d: usize, lag: i32) -> Vec<f32> {
    let (outer, inner) = split_outer_inner(shape, d);
    let n = shape[d] as i32;
    let mut out = vec![0.0f32; data.len()];
    for o in 0..outer {
        for t in 0..n {
            let src_t = t - lag;
            if src_t >= 0 && src_t < n {
                let src = o * (n as usize) * inner + (src_t as usize) * inner;
                let dst = o * (n as usize) * inner + (t as usize) * inner;
                out[dst..dst + inner].copy_from_slice(&data[src..src + inner]);
            }
        }
    }
    out
}

// ---- matmul / triangular solve ---------------------------------------------

/// Batched matmul on raw data: a `[..., M, K]`, b `[..., K, N]`, batch dims
/// broadcast. Returns (data, out_shape).
pub(crate) fn matmul_data(
    a: &[f32],
    a_shape: &[usize],
    b: &[f32],
    b_shape: &[usize],
) -> (Vec<f32>, Vec<usize>) {
    let (m, k) = (a_shape[a_shape.len() - 2], a_shape[a_shape.len() - 1]);
    let (k2, n) = (b_shape[b_shape.len() - 2], b_shape[b_shape.len() - 1]);
    assert_eq!(k, k2, "matmul: inner dims {k} and {k2} differ");
    let batch = broadcast_shape(&a_shape[..a_shape.len() - 2], &b_shape[..b_shape.len() - 2], "matmul");
    let batch_numel = numel_of(&batch);
    // Batch strides in elements for the packed SIMD GEMM. Note: the
    // old loop skipped exact-zero A entries; the GEMM does not, so
    // 0 * inf/nan in B now propagates (standard matmul semantics).
    let a_batch_strides: Vec<usize> = broadcast_strides(&a_shape[..a_shape.len() - 2], &batch)
        .iter()
        .map(|s| s * m * k)
        .collect();
    let b_batch_strides: Vec<usize> = broadcast_strides(&b_shape[..b_shape.len() - 2], &batch)
        .iter()
        .map(|s| s * k * n)
        .collect();
    let mut out = vec![0.0f32; batch_numel * m * n];
    crate::cpu::gemm_ex(
        a,
        b,
        &mut out,
        m,
        n,
        k,
        false,
        false,
        &batch,
        &a_batch_strides,
        &b_batch_strides,
    )
    .expect("gemm_ex");
    let mut out_shape = batch;
    out_shape.push(m);
    out_shape.push(n);
    (out, out_shape)
}

/// Transpose last two dims of raw data.
pub(crate) fn transpose_last2_data(data: &[f32], shape: &[usize]) -> (Vec<f32>, Vec<usize>) {
    let nd = shape.len();
    let mut dims: Vec<usize> = (0..nd).collect();
    dims.swap(nd - 2, nd - 1);
    let out_shape: Vec<usize> = dims.iter().map(|&d| shape[d]).collect();
    (permute_data(data, shape, &dims), out_shape)
}

impl Tensor {
    /// Matrix multiply with PyTorch semantics: 2D `[M,K]@[K,N]`, batched
    /// 3D/4D with broadcast batch dims, plus 1D cases (`[K]@[K]` dot,
    /// `[M,K]@[K]`, `[K]@[K,N]`).
    /// Backward: `dA = dOut @ B^T`, `dB = A^T @ dOut`, summed over
    /// broadcast batch dims.
    /// ROCm: hand-written tiled GEMM with trans_a/trans_b and
    /// broadcast batch strides; backward reuses it (dA via trans_b,
    /// dB via trans_a) plus reduce-to-shape over broadcast batch dims.
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        self.ensure_f32_storage("matmul");
        other.ensure_f32_storage("matmul");
        self.check_same_device(other, "matmul");
        // Normalize 1D cases to 2D, remember to squeeze back. Reshape
        // is a view on both devices, so this costs no copy.
        let (a, a_squeeze) = if self.ndim() == 1 {
            (self.reshape(&[1, self.shape()[0]]), true)
        } else {
            (self.clone(), false)
        };
        let (b, b_squeeze) = if other.ndim() == 1 {
            (other.reshape(&[other.shape()[0], 1]), true)
        } else {
            (other.clone(), false)
        };
        assert!(
            a.ndim() >= 2 && b.ndim() >= 2,
            "matmul: unsupported shapes {:?} @ {:?}",
            self.shape(),
            other.shape()
        );
        let result = if self.device() == Device::Rocm {
            a.matmul_rocm(&b)
        } else {
            let a_data = a.data();
            let b_data = b.data();
            let a_shape = a.shape().to_vec();
            let b_shape = b.shape().to_vec();
            let (out, out_shape) = matmul_data(&a_data, &a_shape, &b_data, &b_shape);
            Self::op_output(
                out_shape,
                out,
                self.device(),
                vec![a.clone(), b.clone()],
                Box::new(move |g| {
                    let g_shape = {
                        let batch = broadcast_shape(
                            &a_shape[..a_shape.len() - 2],
                            &b_shape[..b_shape.len() - 2],
                            "matmul",
                        );
                        let mut s = batch;
                        s.push(a_shape[a_shape.len() - 2]);
                        s.push(b_shape[b_shape.len() - 1]);
                        s
                    };
                    let (bt, bt_shape) = transpose_last2_data(&b_data, &b_shape);
                    let (da_full, _) = matmul_data(g, &g_shape, &bt, &bt_shape);
                    let (at, at_shape) = transpose_last2_data(&a_data, &a_shape);
                    let (db_full, _) = matmul_data(&at, &at_shape, g, &g_shape);
                    vec![
                        Some(reduce_grad_to(
                            &da_full,
                            &g_shape[..g_shape.len() - 2]
                                .iter()
                                .chain(&a_shape[a_shape.len() - 2..])
                                .copied()
                                .collect::<Vec<_>>(),
                            &a_shape,
                        )),
                        Some(reduce_grad_to(
                            &db_full,
                            &g_shape[..g_shape.len() - 2]
                                .iter()
                                .chain(&b_shape[b_shape.len() - 2..])
                                .copied()
                                .collect::<Vec<_>>(),
                            &b_shape,
                        )),
                    ]
                }),
            )
        };
        // Squeeze back the dims that 1D inputs introduced. Note: when both
        // are 1D the result is a scalar; reshape handles it, and autograd
        // flows through reshape into the 2D op, then into the 1D leaves
        // (their grads arrive via the reshape nodes created above).
        let mut shape = result.shape().to_vec();
        if b_squeeze {
            shape.pop();
        }
        if a_squeeze {
            let pos = shape.len() - if b_squeeze { 1 } else { 2 };
            shape.remove(pos);
        }
        if shape == result.shape() {
            result
        } else {
            result.reshape(&shape)
        }
    }

    /// Batch strides (elements) for an operand whose batch dims are
    /// `operand_batch`, aligned to the broadcast `batch` shape; 0 for
    /// broadcast/missing dims. `matrix_numel` is one matrix's size.
    fn batch_strides(operand_batch: &[usize], batch: &[usize], matrix_numel: usize) -> Vec<usize> {
        let offset = batch.len() - operand_batch.len();
        let strides = strides_of(operand_batch);
        (0..batch.len())
            .map(|i| {
                if i < offset || operand_batch[i - offset] == 1 {
                    0
                } else {
                    strides[i - offset] * matrix_numel
                }
            })
            .collect()
    }

    fn matmul_rocm(&self, other: &Tensor) -> Tensor {
        let (m, k) = (self.shape()[self.ndim() - 2], self.shape()[self.ndim() - 1]);
        let (k2, n) = (other.shape()[other.ndim() - 2], other.shape()[other.ndim() - 1]);
        assert_eq!(k, k2, "matmul: inner dims {k} and {k2} differ");
        let a_batch = &self.shape()[..self.ndim() - 2];
        let b_batch = &other.shape()[..other.ndim() - 2];
        let batch = broadcast_shape(a_batch, b_batch, "matmul");
        if batch.len() > 4 {
            not_implemented(format!(
                "ROCm matmul with {} batch dims exceeds the GEMM kernel limit of 4",
                batch.len()
            ));
        }
        let a_bs = Self::batch_strides(a_batch, &batch, m * k);
        let b_bs = Self::batch_strides(b_batch, &batch, k * n);
        let storage = rocm_dispatch::gemm(
            self, other, m, n, k, false, false, &batch, &a_bs, &b_bs,
        );
        let mut out_shape = batch.clone();
        out_shape.push(m);
        out_shape.push(n);
        let (a, b) = (self.clone(), other.clone());
        let (a_shape, b_shape) = (self.shape().to_vec(), other.shape().to_vec());
        let (need_a, need_b) = (self.needs_grad(), other.needs_grad());
        Self::rocm_output(
            out_shape,
            storage,
            vec![self.clone(), other.clone()],
            Box::new(move |g| {
                // dA = G @ B^T (batch strides: G contiguous, B as-is),
                // then sum over broadcast batch dims to A's shape.
                let da = if need_a {
                    let g_bs = Self::batch_strides(&batch, &batch, m * n);
                    let full = rocm_dispatch::gemm(
                        g, &b, m, k, n, false, true, &batch, &g_bs, &b_bs,
                    );
                    let mut full_shape = batch.clone();
                    full_shape.push(m);
                    full_shape.push(k);
                    let full_t = Tensor::leaf_storage(full_shape, full);
                    Some(Tensor::leaf_storage(
                        a_shape.clone(),
                        rocm_dispatch::reduce_to(&full_t, &a_shape),
                    ))
                } else {
                    None
                };
                // dB = A^T @ G, likewise.
                let db = if need_b {
                    let g_bs = Self::batch_strides(&batch, &batch, m * n);
                    let full = rocm_dispatch::gemm(
                        &a, g, k, n, m, true, false, &batch, &a_bs, &g_bs,
                    );
                    let mut full_shape = batch.clone();
                    full_shape.push(k);
                    full_shape.push(n);
                    let full_t = Tensor::leaf_storage(full_shape, full);
                    Some(Tensor::leaf_storage(
                        b_shape.clone(),
                        rocm_dispatch::reduce_to(&full_t, &b_shape),
                    ))
                } else {
                    None
                };
                vec![da, db]
            }),
        )
    }

    /// `self @ other^T` where `other` is a 2D `[N, K]` weight and
    /// `self` is `[..., M, K]` — the Linear shape. On ROCm this goes
    /// straight to the GEMM trans_b path (no materialized transpose
    /// copy of the weight each forward); backward is
    /// `dA = G @ W`, `dW = G^T @ A` summed over batch dims.
    pub(crate) fn matmul_trans_b(&self, other: &Tensor) -> Tensor {
        self.check_same_device(other, "matmul_trans_b");
        assert_eq!(other.ndim(), 2, "matmul_trans_b: weight must be 2D [N, K]");
        assert!(self.ndim() >= 2, "matmul_trans_b: input must be >= 2D");
        if self.device() != Device::Rocm {
            // CPU: direct trans_b GEMM (no materialized weight
            // transpose per forward/backward, mirroring the ROCm
            // path below). dA = G @ W, dW = G^T @ A summed over batch.
            let (m, k) = (self.shape()[self.ndim() - 2], self.shape()[self.ndim() - 1]);
            let (n, k2) = (other.shape()[0], other.shape()[1]);
            assert_eq!(k, k2, "matmul_trans_b: inner dims {k} and {k2} differ");
            let batch = self.shape()[..self.ndim() - 2].to_vec();
            let batch_numel = numel_of(&batch);
            let a_data = self.data();
            let w_data = other.data();
            let a_bs = Self::batch_strides(&batch, &batch, m * k);
            let w_bs = vec![0usize; batch.len()];
            let mut out = vec![0.0f32; batch_numel * m * n];
            crate::cpu::gemm_ex(
                &a_data,
                &w_data,
                &mut out,
                m,
                n,
                k,
                false,
                true,
                &batch,
                &a_bs,
                &w_bs,
            )
            .expect("gemm_ex trans_b");
            let mut out_shape = batch.clone();
            out_shape.push(m);
            out_shape.push(n);
            return Self::op_output(
                out_shape,
                out,
                self.device(),
                vec![self.clone(), other.clone()],
                Box::new(move |g| {
                    let g_bs = Self::batch_strides(&batch, &batch, m * n);
                    let mut da = vec![0.0f32; batch_numel * m * k];
                    crate::cpu::gemm_ex(
                        g,
                        &w_data,
                        &mut da,
                        m,
                        k,
                        n,
                        false,
                        false,
                        &batch,
                        &g_bs,
                        &w_bs,
                    )
                    .expect("gemm_ex dA");
                    let mut dw_full = vec![0.0f32; batch_numel * n * k];
                    crate::cpu::gemm_ex(
                        g,
                        &a_data,
                        &mut dw_full,
                        n,
                        k,
                        m,
                        true,
                        false,
                        &batch,
                        &g_bs,
                        &a_bs,
                    )
                    .expect("gemm_ex dW");
                    let mut full_shape = batch.clone();
                    full_shape.push(n);
                    full_shape.push(k);
                    let dw = reduce_grad_to(&dw_full, &full_shape, &[n, k]);
                    vec![Some(da), Some(dw)]
                }),
            );
        }
        let (m, k) = (self.shape()[self.ndim() - 2], self.shape()[self.ndim() - 1]);
        let (n, k2) = (other.shape()[0], other.shape()[1]);
        assert_eq!(k, k2, "matmul_trans_b: inner dims {k} and {k2} differ");
        let batch = self.shape()[..self.ndim() - 2].to_vec();
        if batch.len() > 4 {
            not_implemented(format!(
                "ROCm matmul_trans_b with {} batch dims exceeds the GEMM kernel limit of 4",
                batch.len()
            ));
        }
        let a_bs = Self::batch_strides(&batch, &batch, m * k);
        let w_bs = vec![0usize; batch.len()];
        let storage = rocm_dispatch::gemm(
            self, other, m, n, k, false, true, &batch, &a_bs, &w_bs,
        );
        let mut out_shape = batch.clone();
        out_shape.push(m);
        out_shape.push(n);
        let (a, w) = (self.clone(), other.clone());
        let a_shape = self.shape().to_vec();
        let (need_a, need_w) = (self.needs_grad(), other.needs_grad());
        Self::rocm_output(
            out_shape,
            storage,
            vec![self.clone(), other.clone()],
            Box::new(move |g| {
                let g_bs = Self::batch_strides(&batch, &batch, m * n);
                let da = if need_a {
                    // dA = G @ W
                    let full = rocm_dispatch::gemm(
                        g, &w, m, k, n, false, false, &batch, &g_bs, &w_bs,
                    );
                    Some(Tensor::leaf_storage(a_shape.clone(), full))
                } else {
                    None
                };
                let dw = if need_w {
                    // dW_full[batch, N, K] = G^T @ A, summed over batch.
                    let full = rocm_dispatch::gemm(
                        g, &a, n, k, m, true, false, &batch, &g_bs, &a_bs,
                    );
                    let mut full_shape = batch.clone();
                    full_shape.push(n);
                    full_shape.push(k);
                    let full_t = Tensor::leaf_storage(full_shape, full);
                    Some(Tensor::leaf_storage(
                        vec![n, k],
                        rocm_dispatch::reduce_to(&full_t, &[n, k]),
                    ))
                } else {
                    None
                };
                vec![da, dw]
            }),
        )
    }

    /// bf16-autocast Linear matmul: `self @ other^T` where `self` is
    /// `[..., M, K]` f32 and `other` is the f32 master weight
    /// `[N, K]`. Both operands are cast to bf16 storage and multiplied
    /// by the bf16 GEMM dispatch (WMMA on gfx1100 / MFMA on gfx942 /
    /// tiled fallback, f32 accumulation, f32 output) — the PyTorch
    /// autocast shape: master weights, grads and optimizer state stay
    /// f32, only the GEMM operands are bf16.
    ///
    /// Backward is composed from bf16 GEMMs, not a dedicated kernel:
    /// `dA = G_bf16 @ W_bf16` (grad cast to bf16, f32 out, treated as
    /// the grad wrt the f32 input — straight-through at the cast, as
    /// autocast does) and `dW = G^T_bf16 @ A_bf16` accumulated in f32
    /// (the master-weight grad), computed with the trans_a bf16 GEMM
    /// directly on the cast grad — no transposed grad copy. The
    /// weight cast is cached per (tensor, version) and invalidated
    /// by optimizer steps / in-place writes (see the bf16 weight
    /// cache notes); the activation/grad casts repeat per
    /// micro-batch by design (they are new tensors every forward).
    ///
    /// CPU: the same math with bf16-rounded f32 operands (oracle;
    /// grads flow through the straight-through casts).
    pub(crate) fn matmul_trans_b_bf16(&self, other: &Tensor) -> Tensor {
        self.ensure_f32_storage("matmul_trans_b_bf16");
        other.ensure_f32_storage("matmul_trans_b_bf16");
        self.check_same_device(other, "matmul_trans_b_bf16");
        assert_eq!(
            other.ndim(),
            2,
            "matmul_trans_b_bf16: weight must be 2D [N, K]"
        );
        assert!(
            self.ndim() >= 2,
            "matmul_trans_b_bf16: input must be >= 2D"
        );
        let (m, k) = (self.shape()[self.ndim() - 2], self.shape()[self.ndim() - 1]);
        let (n, k2) = (other.shape()[0], other.shape()[1]);
        assert_eq!(k, k2, "matmul_trans_b_bf16: inner dims {k} and {k2} differ");
        if self.device() != Device::Rocm {
            // CPU oracle: round both operands to bf16 (straight-through
            // backward), then the f32 trans_b matmul.
            return self.to_bf16().matmul_trans_b(&other.to_bf16());
        }
        // Flatten leading dims into the GEMM row count.
        let batch_numel: usize = self.shape()[..self.ndim() - 2].iter().product();
        let rows = batch_numel * m;
        assert!(rows > 0, "matmul_trans_b_bf16: empty input");
        let a2 = self.reshape(&[rows, k]);
        let a_bf16 = Tensor::from_storage(
            vec![rows, k],
            rocm_dispatch::cast_to_bf16(&a2),
            DType::Bf16,
            false,
            None,
        );
        // Cached cast: reused across micro-batches until the weight
        // version bumps (optimizer step / in-place write).
        let w_bf16 = Tensor::from_storage(
            vec![n, k],
            other.bf16_weight_cached(),
            DType::Bf16,
            false,
            None,
        );
        let storage = rocm_dispatch::gemm_bf16(&a_bf16, &w_bf16, rows, n, k, true);
        let mut out_shape = self.shape()[..self.ndim() - 2].to_vec();
        out_shape.push(m);
        out_shape.push(n);
        let (need_a, need_w) = (self.needs_grad(), other.needs_grad());
        let x_shape = self.shape().to_vec();
        Self::rocm_output(
            out_shape,
            storage,
            vec![self.clone(), other.clone()],
            Box::new(move |g| {
                // g is [..., M, N] f32; flatten to [rows, N].
                let g2 = g.reshape(&[rows, n]);
                let g_bf16 = Tensor::from_storage(
                    vec![rows, n],
                    rocm_dispatch::cast_to_bf16(&g2),
                    DType::Bf16,
                    false,
                    None,
                );
                let da = if need_a {
                    // dA[rows, K] = G_bf16[rows, N] @ W_bf16[N, K]
                    let s = rocm_dispatch::gemm_bf16(&g_bf16, &w_bf16, rows, k, n, false);
                    Some(Tensor::leaf_storage(x_shape.clone(), s))
                } else {
                    None
                };
                let dw = if need_w {
                    // dW[N, K] = G^T_bf16 @ A_bf16 via trans_a GEMM
                    // on the [rows, N] cast grad in place — no
                    // transposed copy of the grad.
                    let s = rocm_dispatch::gemm_bf16_ex(
                        &g_bf16,
                        &a_bf16,
                        n,
                        k,
                        rows,
                        true,
                        false,
                        &[],
                        &[],
                        &[],
                    );
                    Some(Tensor::leaf_storage(vec![n, k], s))
                } else {
                    None
                };
                vec![da, dw]
            }),
        )
    }

    /// bf16-autocast Linear GEMM with fused epilogue:
    /// `out = self @ weight^T (+ residual) (+ bias)`.
    /// `residual` must match the output shape exactly; `bias` is
    /// `[N]`. With `bf16_out` the output is bf16 storage on ROCm
    /// (bf16-tagged rounded f32 on CPU) for a bf16 consumer;
    /// otherwise f32. Backward is the composed bf16-GEMM backward
    /// of [`Tensor::matmul_trans_b_bf16`] plus identity into
    /// `residual` and a row-sum into `bias` — the epilogue adds no
    /// backward kernel. CPU is the composed oracle (bf16-rounded
    /// operands, straight-through), numerically matching
    /// `linear_bf16 + residual + bias`.
    pub(crate) fn matmul_trans_b_bf16_epilogue(
        &self,
        weight: &Tensor,
        residual: Option<&Tensor>,
        bias: Option<&Tensor>,
        bf16_out: bool,
    ) -> Tensor {
        // Input may already be bf16 storage (bf16-out epilogue
        // chain: gate_up -> split_silu_mul_bf16 -> ffn_down).
        if !(self.device() == Device::Rocm && self.is_bf16_storage()) {
            self.ensure_f32_storage("matmul_trans_b_bf16_epilogue");
        }
        weight.ensure_f32_storage("matmul_trans_b_bf16_epilogue");
        self.check_same_device(weight, "matmul_trans_b_bf16_epilogue");
        assert_eq!(
            weight.ndim(),
            2,
            "matmul_trans_b_bf16_epilogue: weight must be 2D [N, K]"
        );
        assert!(self.ndim() >= 2, "matmul_trans_b_bf16_epilogue: input >= 2D");
        let (m, k) = (self.shape()[self.ndim() - 2], self.shape()[self.ndim() - 1]);
        let (n, k2) = (weight.shape()[0], weight.shape()[1]);
        assert_eq!(k, k2, "matmul_trans_b_bf16_epilogue: inner dims {k} != {k2}");
        let mut out_shape = self.shape()[..self.ndim() - 2].to_vec();
        out_shape.push(m);
        out_shape.push(n);
        if let Some(r) = residual {
            r.ensure_f32_storage("matmul_trans_b_bf16_epilogue residual");
            self.check_same_device(r, "matmul_trans_b_bf16_epilogue residual");
            assert_eq!(
                r.shape(),
                out_shape.as_slice(),
                "matmul_trans_b_bf16_epilogue: residual shape {:?} != output {:?}",
                r.shape(),
                out_shape
            );
        }
        if let Some(b) = bias {
            b.ensure_f32_storage("matmul_trans_b_bf16_epilogue bias");
            self.check_same_device(b, "matmul_trans_b_bf16_epilogue bias");
            assert_eq!(b.shape(), [n], "matmul_trans_b_bf16_epilogue: bias [N]");
        }
        if self.device() != Device::Rocm {
            let mut y = self.matmul_trans_b_bf16(weight);
            if let Some(r) = residual {
                y = y.add(r);
            }
            if let Some(b) = bias {
                y = y.add(b);
            }
            return if bf16_out { y.to_bf16() } else { y };
        }
        let batch_numel: usize = self.shape()[..self.ndim() - 2].iter().product();
        let rows = batch_numel * m;
        assert!(rows > 0, "matmul_trans_b_bf16_epilogue: empty input");
        let a2 = self.reshape(&[rows, k]);
        let a_bf16 = if a2.is_bf16_storage() {
            a2.clone()
        } else {
            Tensor::from_storage(
                vec![rows, k],
                rocm_dispatch::cast_to_bf16(&a2),
                DType::Bf16,
                false,
                None,
            )
        };
        let w_bf16 = Tensor::from_storage(
            vec![n, k],
            weight.bf16_weight_cached(),
            DType::Bf16,
            false,
            None,
        );
        let residual2 = residual.map(|r| r.reshape(&[rows, n]));
        let storage = if bf16_out {
            rocm_dispatch::gemm_bf16_epilogue_bf16_out(
                &a_bf16,
                &w_bf16,
                rows,
                n,
                k,
                residual2.as_ref(),
                bias,
            )
        } else {
            rocm_dispatch::gemm_bf16_epilogue(
                &a_bf16,
                &w_bf16,
                rows,
                n,
                k,
                residual2.as_ref(),
                bias,
            )
        };
        let (need_a, need_w) = (self.needs_grad(), weight.needs_grad());
        let need_r = residual.map(|r| r.needs_grad()).unwrap_or(false);
        let need_b = bias.map(|b| b.needs_grad()).unwrap_or(false);
        let (has_r, has_b) = (residual.is_some(), bias.is_some());
        let x_shape = self.shape().to_vec();
        let mut parents = vec![self.clone(), weight.clone()];
        if let Some(r) = residual {
            parents.push(r.clone());
        }
        if let Some(b) = bias {
            parents.push(b.clone());
        }
        Self::rocm_output(
            out_shape.clone(),
            storage,
            parents,
            Box::new(move |g| {
                // bf16-storage grad seed widens to f32 first (the
                // autocast backward shape used elsewhere).
                let g_f32 = if g.is_bf16_storage() {
                    Tensor::leaf_storage(
                        g.shape().to_vec(),
                        rocm_dispatch::cast_to_f32(g),
                    )
                } else {
                    g.clone()
                };
                let g2 = g_f32.reshape(&[rows, n]);
                let g_bf16 = Tensor::from_storage(
                    vec![rows, n],
                    rocm_dispatch::cast_to_bf16(&g2),
                    DType::Bf16,
                    false,
                    None,
                );
                let da = if need_a {
                    let s = rocm_dispatch::gemm_bf16(&g_bf16, &w_bf16, rows, k, n, false);
                    Some(Tensor::leaf_storage(x_shape.clone(), s))
                } else {
                    None
                };
                let dw = if need_w {
                    let s = rocm_dispatch::gemm_bf16_ex(
                        &g_bf16,
                        &a_bf16,
                        n,
                        k,
                        rows,
                        true,
                        false,
                        &[],
                        &[],
                        &[],
                    );
                    Some(Tensor::leaf_storage(vec![n, k], s))
                } else {
                    None
                };
                let mut out = vec![da, dw];
                if has_r {
                    out.push(if need_r {
                        Some(Tensor::leaf_storage(
                            out_shape.clone(),
                            g_f32.storage_clone(),
                        ))
                    } else {
                        None
                    });
                }
                if has_b {
                    out.push(if need_b {
                        // dbias = column sum of grad over rows.
                        Some(g2.sum(0, false))
                    } else {
                        None
                    });
                }
                out
            }),
        )
    }

    /// Solve `A X = B` for lower-triangular `A` `[..., C, C]`,
    /// `B` `[..., C, D]` (batch dims broadcast). Forward substitution.
    /// Backward: `dB = A^{-T} G` (upper-triangular solve with `A^T`), and
    /// `dA = -dB X^T` masked to the lower triangle (diagonal included).
    /// ROCm: batched triangular-solve HIP kernel; backward composes
    /// the upper solve + GEMM + mask on device.
    pub fn solve_triangular_lower(&self, b: &Tensor) -> Tensor {
        self.ensure_f32_storage("solve_triangular");
        b.ensure_f32_storage("solve_triangular");
        self.check_same_device(b, "solve_triangular_lower");
        assert!(self.ndim() >= 2 && b.ndim() >= 2, "solve_triangular_lower: need >= 2 dims");
        let c = self.shape()[self.ndim() - 1];
        assert_eq!(
            self.shape()[self.ndim() - 2],
            c,
            "solve_triangular_lower: A must be square, got {:?}",
            self.shape()
        );
        assert_eq!(
            b.shape()[b.ndim() - 2],
            c,
            "solve_triangular_lower: B rows {} != C {c}",
            b.shape()[b.ndim() - 2]
        );
        let d = b.shape()[b.ndim() - 1];
        let batch = broadcast_shape(
            &self.shape()[..self.ndim() - 2],
            &b.shape()[..b.ndim() - 2],
            "solve_triangular_lower",
        );
        let mut out_shape = batch.clone();
        out_shape.push(c);
        out_shape.push(d);
        if self.device() == Device::Rocm {
            // Materialize broadcast operands (no_grad: the custom
            // backward below reduces grads to the original shapes).
            let a_full_shape: Vec<usize> =
                batch.iter().chain([c, c].iter()).copied().collect();
            let b_full_shape: Vec<usize> =
                batch.iter().chain([c, d].iter()).copied().collect();
            let (a_full, b_full) = no_grad(|| {
                (
                    self.broadcast_to(&a_full_shape),
                    b.broadcast_to(&b_full_shape),
                )
            });
            let batch_numel = numel_of(&batch);
            let storage =
                rocm_dispatch::triangular_solve(&a_full, &b_full, batch_numel, c, d, true, false);
            let x = Tensor::leaf_storage(out_shape.clone(), storage.clone());
            let (a_shape, b_shape) = (self.shape().to_vec(), b.shape().to_vec());
            let (need_a, need_b) = (self.needs_grad(), b.needs_grad());
            return Self::rocm_output(
                out_shape,
                storage,
                vec![self.clone(), b.clone()],
                Box::new(move |g| {
                    // dB_full = A^{-T} G: upper solve with A^T.
                    let db_full_storage = rocm_dispatch::triangular_solve(
                        &a_full, g, batch_numel, c, d, false, true,
                    );
                    let db_full =
                        Tensor::leaf_storage(b_full_shape.clone(), db_full_storage);
                    let db = if need_b {
                        Some(Tensor::leaf_storage(
                            b_shape.clone(),
                            rocm_dispatch::reduce_to(&db_full, &b_shape),
                        ))
                    } else {
                        None
                    };
                    let da = if need_a {
                        // dA = -tril(dB @ X^T), composed on device
                        // (this closure runs under no_grad).
                        let da_full = db_full
                            .matmul(&x.transpose_last2())
                            .tril_masked_fill(0, 0.0)
                            .neg();
                        Some(Tensor::leaf_storage(
                            a_shape.clone(),
                            rocm_dispatch::reduce_to(&da_full, &a_shape),
                        ))
                    } else {
                        None
                    };
                    vec![da, db]
                }),
            );
        }
        let a_full = broadcast_to_data(
            &self.data(),
            self.shape(),
            &batch.iter().chain([c, c].iter()).copied().collect::<Vec<_>>(),
        );
        let b_full = broadcast_to_data(
            &b.data(),
            b.shape(),
            &batch.iter().chain([c, d].iter()).copied().collect::<Vec<_>>(),
        );
        let batch_numel = numel_of(&batch);
        let x = solve_lower_data(&a_full, &b_full, batch_numel, c, d);
        let a_shape = self.shape().to_vec();
        let b_shape = b.shape().to_vec();
        Self::op_output(
            out_shape.clone(),
            x.clone(),
            self.device(),
            vec![self.clone(), b.clone()],
            Box::new(move |g| {
                // dB = A^{-T} G : solve with A^T (upper triangular).
                let (at, _) = transpose_last2_data(
                    &a_full,
                    &batch.iter().chain([c, c].iter()).copied().collect::<Vec<_>>(),
                );
                let db = solve_upper_data(&at, g, batch_numel, c, d);
                // dA = -dB @ X^T, lower triangle only.
                let (xt, xt_shape) = transpose_last2_data(&x, &out_shape);
                let db_shape: Vec<usize> =
                    batch.iter().chain([c, d].iter()).copied().collect();
                let (mut da, _) = matmul_data(&db, &db_shape, &xt, &xt_shape);
                for bi in 0..batch_numel {
                    for i in 0..c {
                        for j in 0..c {
                            let idx = bi * c * c + i * c + j;
                            da[idx] = if j <= i { -da[idx] } else { 0.0 };
                        }
                    }
                }
                let a_full_shape: Vec<usize> =
                    batch.iter().chain([c, c].iter()).copied().collect();
                vec![
                    Some(reduce_grad_to(&da, &a_full_shape, &a_shape)),
                    Some(reduce_grad_to(&db, &db_shape, &b_shape)),
                ]
            }),
        )
    }
}

/// Forward substitution, batched: A `[batch, C, C]` lower, B `[batch, C, D]`.
pub(crate) fn solve_lower_data(a: &[f32], b: &[f32], batch: usize, c: usize, d: usize) -> Vec<f32> {
    for bi in 0..batch {
        for i in 0..c {
            assert!(
                a[bi * c * c + i * c + i] != 0.0,
                "solve_triangular_lower: zero diagonal at row {i}"
            );
        }
    }
    let mut x = vec![0.0f32; batch * c * d];
    crate::cpu::triangular_solve(a, b, &mut x, batch, c, d, true, false)
        .expect("triangular_solve lower");
    x
}

/// Back substitution, batched: A `[batch, C, C]` upper, B `[batch, C, D]`.
pub(crate) fn solve_upper_data(a: &[f32], b: &[f32], batch: usize, c: usize, d: usize) -> Vec<f32> {
    for bi in 0..batch {
        for i in 0..c {
            assert!(
                a[bi * c * c + i * c + i] != 0.0,
                "solve_triangular: zero diagonal at row {i}"
            );
        }
    }
    let mut x = vec![0.0f32; batch * c * d];
    crate::cpu::triangular_solve(a, b, &mut x, batch, c, d, false, false)
        .expect("triangular_solve upper");
    x
}


// ---- bf16 weight cache -------------------------------------------------------
//
// `matmul_trans_b_bf16` used to cast the f32 master weight to bf16 on
// every forward (and read it back in backward): at the default config
// that is ~290M elements cast per micro-batch, ~1.7 GB of HBM traffic
// per micro-batch for zero math. The cache keeps the bf16 cast of a
// weight tensor keyed by (tensor id, version): repeated micro-batches
// at the same version reuse it; any in-place mutation (optimizer
// step, load_state_dict, host edit, device migration) bumps the
// version and the next forward re-casts. Entries are evicted only by
// `clear_bf16_weight_cache` or version replacement — the intended
// steady state holds one bf16 copy of every Linear weight
// (~0.58 GB at the default config, vs 1.16 GB f32 masters).
// Thread-local because Tensor storage is Rc-based (single-threaded
// framework layer, like PyTorch's per-thread autocast cache).

thread_local! {
    static BF16_WEIGHT_CACHE: RefCell<HashMap<usize, (u64, Storage)>> =
        RefCell::new(HashMap::new());
    static BF16_CACHE_STATS: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// (hits, misses) of the bf16 weight cache on this thread.
pub fn bf16_weight_cache_stats() -> (u64, u64) {
    BF16_CACHE_STATS.with(|s| s.get())
}

/// Drop every cached bf16 weight cast (frees the device blocks back
/// to the caching allocator). Next bf16 Linear forward re-casts.
pub fn clear_bf16_weight_cache() {
    BF16_WEIGHT_CACHE.with(|c| c.borrow_mut().clear());
}

impl Tensor {
    /// Cached bf16 cast of this (f32, ROCm) weight tensor. See the
    /// cache notes above for invalidation semantics.
    fn bf16_weight_cached(&self) -> Storage {
        let key = self.id();
        let version = self.version();
        let hit = BF16_WEIGHT_CACHE.with(|c| {
            c.borrow()
                .get(&key)
                .filter(|(v, _)| *v == version)
                .map(|(_, storage)| storage.clone())
        });
        let (hits, misses) = BF16_CACHE_STATS.with(|s| s.get());
        match hit {
            Some(storage) => {
                BF16_CACHE_STATS.with(|s| s.set((hits + 1, misses)));
                storage
            }
            None => {
                BF16_CACHE_STATS.with(|s| s.set((hits, misses + 1)));
                let storage = rocm_dispatch::cast_to_bf16(self);
                BF16_WEIGHT_CACHE.with(|c| {
                    c.borrow_mut().insert(key, (version, storage.clone()));
                });
                storage
            }
        }
    }
}

// ---- ROCm dispatch -----------------------------------------------------------
//
// Thin wrappers over the hand-written HIP kernels in crate::rocm,
// operating directly on persistent device storages: inputs are read
// from their device buffers, outputs are fresh device allocations.
// No host staging, no synchronization. Compiled only with feature
// `rocm`; without it, every entry panics NotImplemented (a ROCm tensor
// cannot even be constructed then, so these are unreachable in a
// default build — the panic is belt-and-braces against silent CPU
// fallback). Kernel launch/allocation failures panic with the raw
// hipError_t code.

pub(crate) mod rocm_dispatch {
    #[cfg(not(feature = "rocm"))]
    use super::not_implemented;
    use super::{Storage, Tensor};

    #[cfg(feature = "rocm")]
    fn run<T>(op: &str, f: impl FnOnce() -> crate::Result<T>) -> T {
        // Launch accounting (docs/BENCHMARK.md audit): one dispatch
        // call = one kernel launch, except the multi-launch packed
        // ops, which record their extra launches explicitly.
        let cat = super::launch_profile::category_of(op);
        super::launch_profile::record(cat, 1, 0);
        match super::launch_profile::timed(cat, f) {
            Ok(v) => v,
            Err(e) => panic!("ROCm {op} failed: {e}"),
        }
    }

    /// HBM-traffic estimate for a dispatch whose sizes are known at
    /// the call site (bytes read+written, cache reuse ignored).
    #[cfg(feature = "rocm")]
    fn record_bytes(op: &str, bytes: u64) {
        super::launch_profile::record(super::launch_profile::category_of(op), 0, bytes);
    }

    #[cfg(feature = "rocm")]
    fn alloc(numel: usize) -> Storage {
        Storage::alloc_device(numel, false)
    }

    #[cfg(feature = "rocm")]
    fn alloc_zeros(numel: usize) -> Storage {
        Storage::alloc_device(numel, true)
    }

    // -- bf16 autocast conversion + bf16 fused ops --

    pub fn cast_to_bf16(x: &Tensor) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = Storage::alloc_device_bf16(x.numel());
            run("cast_f32_to_bf16", || {
                crate::rocm::cast_f32_to_bf16(
                    x.storage_clone().buffer(),
                    out.buffer_u16_mut(),
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = x;
            not_implemented("ROCm cast_to_bf16: build has no `rocm` feature".into())
        }
    }

    pub fn cast_to_f32(x: &Tensor) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(x.numel());
            run("cast_bf16_to_f32", || {
                crate::rocm::cast_bf16_to_f32(
                    x.storage_clone().buffer_u16(),
                    out.buffer_mut(),
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = x;
            not_implemented("ROCm cast_to_f32: build has no `rocm` feature".into())
        }
    }

    /// bf16 GEMM `a[m,k] @ b[k,n]` (or `b[n,k]` with `trans_b`) ->
    /// f32 storage. Kernel selection (WMMA/MFMA/tiled) and the
    /// unsupported-arch fallback live in `crate::rocm::gemm_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16(
        a: &Tensor,
        b: &Tensor,
        m: usize,
        n: usize,
        k: usize,
        trans_b: bool,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            record_bytes("gemm_bf16", ((m * k + k * n) * 2 + m * n * 4) as u64);
            let mut out = alloc(m * n);
            run("gemm_bf16", || {
                crate::rocm::gemm_bf16(
                    a.storage_clone().buffer_u16(),
                    b.storage_clone().buffer_u16(),
                    out.buffer_mut(),
                    m,
                    n,
                    k,
                    trans_b,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (a, b, m, n, k, trans_b);
            not_implemented("ROCm gemm_bf16: build has no `rocm` feature".into())
        }
    }

    /// Fused device AdamW step in place on param/moment storages.
    /// Superseded by `adamw_packed` in the optimizer; kept as the
    /// per-parameter reference dispatch.
    /// Caller (`optim::AdamW`) guarantees all four tensors are
    /// ROCm f32 of equal length.
    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub fn adamw(
        param: &Tensor,
        grad: &Tensor,
        exp_avg: &Tensor,
        exp_avg_sq: &Tensor,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        bias_correction1: f32,
        bias_correction2: f32,
    ) {
        #[cfg(feature = "rocm")]
        {
            run("adamw_f32", || {
                crate::rocm::adamw_f32(
                    param.storage_clone().buffer(),
                    grad.storage_clone().buffer(),
                    exp_avg.storage_clone().buffer(),
                    exp_avg_sq.storage_clone().buffer(),
                    lr,
                    beta1,
                    beta2,
                    eps,
                    weight_decay,
                    bias_correction1,
                    bias_correction2,
                )
            });
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (
                param,
                grad,
                exp_avg,
                exp_avg_sq,
                lr,
                beta1,
                beta2,
                eps,
                weight_decay,
                bias_correction1,
                bias_correction2,
            );
            not_implemented("ROCm adamw: build has no `rocm` feature".into())
        }
    }

    pub fn rms_norm_bf16(
        x: &Tensor,
        weight: &Tensor,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = Storage::alloc_device_bf16(x.numel());
            run("rms_norm_bf16", || {
                crate::rocm::rms_norm_bf16(
                    x.storage_clone().buffer_u16(),
                    weight.storage_clone().buffer_u16(),
                    out.buffer_u16_mut(),
                    rows,
                    cols,
                    eps,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (x, weight, rows, cols, eps);
            not_implemented("ROCm rms_norm_bf16: build has no `rocm` feature".into())
        }
    }

    pub fn fused_add_rms_norm_bf16(
        x: &Tensor,
        residual: &Tensor,
        weight: &Tensor,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> (Storage, Storage) {
        #[cfg(feature = "rocm")]
        {
            let mut summed = residual.storage_clone().copy();
            let mut out = Storage::alloc_device_bf16(x.numel());
            run("fused_add_rms_norm_bf16", || {
                crate::rocm::fused_add_rms_norm_bf16(
                    x.storage_clone().buffer_u16(),
                    summed.buffer_u16_mut(),
                    weight.storage_clone().buffer_u16(),
                    out.buffer_u16_mut(),
                    rows,
                    cols,
                    eps,
                )
            });
            (summed, out)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (x, residual, weight, rows, cols, eps);
            not_implemented(
                "ROCm fused_add_rms_norm_bf16: build has no `rocm` feature".into(),
            )
        }
    }

    pub fn silu_mul_bf16(gate: &Tensor, up: &Tensor) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = Storage::alloc_device_bf16(gate.numel());
            run("silu_mul_bf16", || {
                crate::rocm::silu_mul_bf16(
                    gate.storage_clone().buffer_u16(),
                    up.storage_clone().buffer_u16(),
                    out.buffer_u16_mut(),
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (gate, up);
            not_implemented("ROCm silu_mul_bf16: build has no `rocm` feature".into())
        }
    }

    // -- 30k path: bf16 GEMM ex, bf16 backwards, fused CE, FlashAttention,
    // fused delta chunkwise, grad clip --

    /// bf16 GEMM with trans_a/trans_b + broadcast batch -> f32 storage.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_ex(
        a: &Tensor,
        b: &Tensor,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
        batch_shape: &[usize],
        a_batch_strides: &[usize],
        b_batch_strides: &[usize],
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let batch_numel: usize = batch_shape.iter().product();
            let mut out = alloc(batch_numel * m * n);
            run("gemm_bf16_ex", || {
                crate::rocm::gemm_bf16_ex(
                    a.storage_clone().buffer_u16(),
                    b.storage_clone().buffer_u16(),
                    out.buffer_mut(),
                    m,
                    n,
                    k,
                    trans_a,
                    trans_b,
                    batch_shape,
                    a_batch_strides,
                    b_batch_strides,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (
                a,
                b,
                m,
                n,
                k,
                trans_a,
                trans_b,
                batch_shape,
                a_batch_strides,
                b_batch_strides,
            );
            not_implemented("ROCm gemm_bf16_ex: build has no `rocm` feature".into())
        }
    }

    /// bf16 GEMM (trans_b Linear layout) with fused epilogue:
    /// `out = a @ b^T (+ residual) (+ bias)`, f32 storage. Matrix
    /// path adds residual/bias in the GEMM store; fallback composes
    /// GEMM + adds in `crate::rocm` (same values, more traffic).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_epilogue(
        a: &Tensor,
        b: &Tensor,
        m: usize,
        n: usize,
        k: usize,
        residual: Option<&Tensor>,
        bias: Option<&Tensor>,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            record_bytes("gemm_bf16_epilogue", ((m * k + k * n) * 2 + m * n * 4) as u64);
            let mut out = alloc(m * n);
            let res = residual.map(|r| r.storage_clone());
            let bia = bias.map(|r| r.storage_clone());
            run("gemm_bf16_epilogue", || {
                crate::rocm::gemm_bf16_epilogue(
                    a.storage_clone().buffer_u16(),
                    b.storage_clone().buffer_u16(),
                    out.buffer_mut(),
                    m,
                    n,
                    k,
                    true,
                    res.as_ref().map(|s| s.buffer()),
                    bia.as_ref().map(|s| s.buffer()),
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (a, b, m, n, k, residual, bias);
            not_implemented("ROCm gemm_bf16_epilogue: build has no `rocm` feature".into())
        }
    }

    /// [`gemm_bf16_epilogue`] writing bf16 storage (halves the
    /// epilogue write; consumer must accept bf16 storage).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_epilogue_bf16_out(
        a: &Tensor,
        b: &Tensor,
        m: usize,
        n: usize,
        k: usize,
        residual: Option<&Tensor>,
        bias: Option<&Tensor>,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            record_bytes(
                "gemm_bf16_epilogue_bf16_out",
                ((m * k + k * n + m * n) * 2) as u64,
            );
            let mut out = Storage::alloc_device_bf16(m * n);
            let res = residual.map(|r| r.storage_clone());
            let bia = bias.map(|r| r.storage_clone());
            run("gemm_bf16_epilogue_bf16_out", || {
                crate::rocm::gemm_bf16_epilogue_bf16_out(
                    a.storage_clone().buffer_u16(),
                    b.storage_clone().buffer_u16(),
                    out.buffer_u16_mut(),
                    m,
                    n,
                    k,
                    true,
                    res.as_ref().map(|s| s.buffer()),
                    bia.as_ref().map(|s| s.buffer()),
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (a, b, m, n, k, residual, bias);
            not_implemented(
                "ROCm gemm_bf16_epilogue_bf16_out: build has no `rocm` feature".into(),
            )
        }
    }

    /// bf16 RMSNorm backward: f32 grads out. `None` for unneeded sides.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_bf16_backward(
        x: &Tensor,
        weight: &Tensor,
        grad_out: &Tensor,
        rows: usize,
        cols: usize,
        eps: f32,
        need_dx: bool,
        need_dw: bool,
    ) -> (Option<Storage>, Option<Storage>) {
        #[cfg(feature = "rocm")]
        {
            let mut dx = if need_dx { Some(alloc(rows * cols)) } else { None };
            let mut dw = if need_dw { Some(alloc(cols)) } else { None };
            let mut scratch = if need_dw { Some(alloc(rows)) } else { None };
            run("rms_norm_bf16_backward", || {
                crate::rocm::rms_norm_bf16_backward(
                    x.storage_clone().buffer_u16(),
                    weight.storage_clone().buffer_u16(),
                    grad_out.storage_clone().buffer(),
                    dx.as_mut().map(|s| s.buffer_mut()),
                    dw.as_mut().map(|s| s.buffer_mut()),
                    scratch.as_mut().map(|s| s.buffer_mut()),
                    rows,
                    cols,
                    eps,
                )
            });
            (dx, dw)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (x, weight, grad_out, rows, cols, eps, need_dx, need_dw);
            not_implemented(
                "ROCm rms_norm_bf16_backward: build has no `rocm` feature".into(),
            )
        }
    }

    /// bf16 silu_mul backward: f32 grads out.
    pub fn silu_mul_bf16_backward(
        gate: &Tensor,
        up: &Tensor,
        grad_out: &Tensor,
        need_gate: bool,
        need_up: bool,
    ) -> (Option<Storage>, Option<Storage>) {
        #[cfg(feature = "rocm")]
        {
            let mut dgate = if need_gate {
                Some(alloc(gate.numel()))
            } else {
                None
            };
            let mut dup = if need_up { Some(alloc(up.numel())) } else { None };
            run("silu_mul_bf16_backward", || {
                crate::rocm::silu_mul_bf16_backward(
                    gate.storage_clone().buffer_u16(),
                    up.storage_clone().buffer_u16(),
                    grad_out.storage_clone().buffer(),
                    dgate.as_mut().map(|s| s.buffer_mut()),
                    dup.as_mut().map(|s| s.buffer_mut()),
                )
            });
            (dgate, dup)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (gate, up, grad_out, need_gate, need_up);
            not_implemented(
                "ROCm silu_mul_bf16_backward: build has no `rocm` feature".into(),
            )
        }
    }

    /// Fused CE forward: returns (lse, row_loss) storages; targets are
    /// a host slice uploaded per call (pre-upload is the HIP Graph
    /// capture follow-up, documented in crate::rocm).
    pub fn cross_entropy_fused(
        logits: &Tensor,
        targets: &[usize],
        rows: usize,
        cols: usize,
    ) -> (Storage, Storage) {
        #[cfg(feature = "rocm")]
        {
            let targets_u32: Vec<u32> = targets.iter().map(|&t| t as u32).collect();
            let mut lse = alloc(rows);
            let mut row_loss = alloc(rows);
            run("cross_entropy_fused", || {
                super::launch_profile::record_sync();
                super::launch_profile::record(
                    super::launch_profile::Category::CopySync,
                    1,
                    (targets_u32.len() * 4) as u64,
                );
                let dt = crate::rocm::DeviceBufferU32::from_host(&targets_u32)?;
                crate::rocm::cross_entropy_fused(
                    logits.storage_clone().buffer(),
                    &dt,
                    lse.buffer_mut(),
                    row_loss.buffer_mut(),
                    rows,
                    cols,
                )
            });
            (lse, row_loss)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (logits, targets, rows, cols);
            not_implemented(
                "ROCm cross_entropy_fused: build has no `rocm` feature".into(),
            )
        }
    }

    pub fn cross_entropy_fused_backward(
        logits: &Tensor,
        lse: &Tensor,
        targets: &[usize],
        grad_scalar: &Tensor,
        rows: usize,
        cols: usize,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let targets_u32: Vec<u32> = targets.iter().map(|&t| t as u32).collect();
            let mut out = alloc(rows * cols);
            run("cross_entropy_fused_backward", || {
                super::launch_profile::record_sync();
                super::launch_profile::record(
                    super::launch_profile::Category::CopySync,
                    1,
                    (targets_u32.len() * 4) as u64,
                );
                let dt = crate::rocm::DeviceBufferU32::from_host(&targets_u32)?;
                crate::rocm::cross_entropy_fused_backward(
                    logits.storage_clone().buffer(),
                    lse.storage_clone().buffer(),
                    &dt,
                    grad_scalar.storage_clone().buffer(),
                    out.buffer_mut(),
                    rows,
                    cols,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (logits, lse, targets, grad_scalar, rows, cols);
            not_implemented(
                "ROCm cross_entropy_fused_backward: build has no `rocm` feature"
                    .into(),
            )
        }
    }

    /// FlashAttention forward: returns (out, lse) storages.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        b: usize,
        h: usize,
        t: usize,
        dh: usize,
        scale: f32,
    ) -> (Storage, Storage) {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(q.numel());
            let mut lse = alloc(b * h * t);
            run("flash_attention", || {
                crate::rocm::flash_attention(
                    q.storage_clone().buffer(),
                    k.storage_clone().buffer(),
                    v.storage_clone().buffer(),
                    out.buffer_mut(),
                    Some(lse.buffer_mut()),
                    b,
                    h,
                    t,
                    dh,
                    scale,
                )
            });
            (out, lse)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (q, k, v, b, h, t, dh, scale);
            not_implemented("ROCm flash_attention: build has no `rocm` feature".into())
        }
    }

    /// FlashAttention backward: returns (dq, dk, dv); dq starts zeroed
    /// (atomic accumulation in-kernel).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_backward(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        out: &Tensor,
        lse: &Tensor,
        dout: &Tensor,
        b: usize,
        h: usize,
        t: usize,
        dh: usize,
        scale: f32,
    ) -> (Storage, Storage, Storage) {
        #[cfg(feature = "rocm")]
        {
            let mut dq = alloc_zeros(q.numel());
            let mut dk = alloc(q.numel());
            let mut dv = alloc(q.numel());
            run("flash_attention_backward", || {
                crate::rocm::flash_attention_backward(
                    q.storage_clone().buffer(),
                    k.storage_clone().buffer(),
                    v.storage_clone().buffer(),
                    out.storage_clone().buffer(),
                    lse.storage_clone().buffer(),
                    dout.storage_clone().buffer(),
                    dq.buffer_mut(),
                    dk.buffer_mut(),
                    dv.buffer_mut(),
                    b,
                    h,
                    t,
                    dh,
                    scale,
                )
            });
            (dq, dk, dv)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (q, k, v, out, lse, dout, b, h, t, dh, scale);
            not_implemented(
                "ROCm flash_attention_backward: build has no `rocm` feature".into(),
            )
        }
    }

    /// Fused delta chunkwise forward: returns (out, e_saved,
    /// state_snap) storages for the backward.
    #[allow(clippy::too_many_arguments)]
    pub fn delta_chunkwise(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        beta: &Tensor,
        alpha: &Tensor,
        batch: usize,
        heads: usize,
        seq: usize,
        chunk: usize,
        dh: usize,
    ) -> (Storage, Storage, Storage) {
        #[cfg(feature = "rocm")]
        {
            let nchunk = seq.div_ceil(chunk);
            let mut out = alloc(q.numel());
            let mut e_saved = alloc(q.numel());
            let mut state_snap = alloc(batch * heads * nchunk * dh * dh);
            run("delta_chunkwise", || {
                crate::rocm::delta_chunkwise(
                    q.storage_clone().buffer(),
                    k.storage_clone().buffer(),
                    v.storage_clone().buffer(),
                    beta.storage_clone().buffer(),
                    alpha.storage_clone().buffer(),
                    out.buffer_mut(),
                    Some(e_saved.buffer_mut()),
                    Some(state_snap.buffer_mut()),
                    batch,
                    heads,
                    seq,
                    chunk,
                    dh,
                )
            });
            (out, e_saved, state_snap)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (q, k, v, beta, alpha, batch, heads, seq, chunk, dh);
            not_implemented("ROCm delta_chunkwise: build has no `rocm` feature".into())
        }
    }

    /// Fused delta chunkwise backward: returns (dq, dk, dv, dbeta,
    /// dalpha); dbeta starts zeroed (atomic over heads in-kernel).
    #[allow(clippy::too_many_arguments)]
    pub fn delta_chunkwise_backward(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        beta: &Tensor,
        alpha: &Tensor,
        e_saved: &Tensor,
        state_snap: &Tensor,
        dout: &Tensor,
        batch: usize,
        heads: usize,
        seq: usize,
        chunk: usize,
        dh: usize,
    ) -> (Storage, Storage, Storage, Storage, Storage) {
        #[cfg(feature = "rocm")]
        {
            let mut dq = alloc(q.numel());
            let mut dk = alloc(q.numel());
            let mut dv = alloc(q.numel());
            let mut dbeta = alloc_zeros(batch * seq);
            let mut dalpha = alloc(batch * heads * seq);
            let mut workspace =
                alloc(batch * heads * crate::rocm::delta_chunkwise_workspace_len(chunk, dh));
            run("delta_chunkwise_backward", || {
                crate::rocm::delta_chunkwise_backward(
                    q.storage_clone().buffer(),
                    k.storage_clone().buffer(),
                    v.storage_clone().buffer(),
                    beta.storage_clone().buffer(),
                    alpha.storage_clone().buffer(),
                    e_saved.storage_clone().buffer(),
                    state_snap.storage_clone().buffer(),
                    dout.storage_clone().buffer(),
                    dq.buffer_mut(),
                    dk.buffer_mut(),
                    dv.buffer_mut(),
                    dbeta.buffer_mut(),
                    dalpha.buffer_mut(),
                    workspace.buffer_mut(),
                    batch,
                    heads,
                    seq,
                    chunk,
                    dh,
                )
            });
            (dq, dk, dv, dbeta, dalpha)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (
                q, k, v, beta, alpha, e_saved, state_snap, dout, batch, heads, seq,
                chunk, dh,
            );
            not_implemented(
                "ROCm delta_chunkwise_backward: build has no `rocm` feature".into(),
            )
        }
    }

    /// Device grad clip over `grads` (all ROCm f32): squared-norm
    /// partials per buffer + reduce + in-place scale, all device
    /// launches on the current stream (capture-legal). Returns the
    /// total-norm storage (1 float, squared) for optional readback;
    /// clipping itself never syncs.
    #[allow(dead_code)] // superseded by grad_clip_packed; reference dispatch
    pub fn grad_clip(grads: &[Tensor], max_norm: f32) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let partials = alloc(grads.len() * crate::rocm::GRAD_NORM_BLOCKS);
            for (i, grad) in grads.iter().enumerate() {
                run("grad_norm_sq_partials", || {
                    // SAFETY: view borrows `partials`, alive and
                    // stream-ordered for the whole clip sequence.
                    let slice = unsafe {
                        partials
                            .buffer()
                            .view(i * crate::rocm::GRAD_NORM_BLOCKS, crate::rocm::GRAD_NORM_BLOCKS)
                    };
                    let mut slice = slice;
                    crate::rocm::grad_norm_sq_partials(
                        grad.storage_clone().buffer(),
                        &mut slice,
                    )
                });
            }
            let mut total_sq = alloc(1);
            run("grad_norm_reduce", || {
                crate::rocm::grad_norm_reduce(partials.buffer(), total_sq.buffer_mut())
            });
            for grad in grads {
                run("grad_clip_scale", || {
                    crate::rocm::grad_clip_scale(
                        grad.storage_clone().buffer(),
                        total_sq.buffer(),
                        max_norm,
                    )
                });
            }
            total_sq
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (grads, max_norm);
            not_implemented("ROCm grad_clip: build has no `rocm` feature".into())
        }
    }

    /// Packed grad accumulation: `dst[i] += src[i]` for every
    /// (dst, src) pair in ONE launch (vs one add per parameter per
    /// micro-batch: 201 launches at decayaf scale). All tensors
    /// ROCm f32, pairwise equal numel, dst != src storage.
    pub fn packed_grad_add(pairs: &[(Tensor, Tensor)]) {
        #[cfg(feature = "rocm")]
        {
            let mut descs = Vec::with_capacity(pairs.len());
            let mut offset = 0i64;
            for (dst, src) in pairs {
                assert_eq!(dst.numel(), src.numel(), "packed_grad_add numel");
                descs.push(crate::rocm::PackedAddDesc {
                    dst: dst.storage_clone().buffer().as_ptr() as *mut f32,
                    src: src.storage_clone().buffer().as_ptr(),
                    n: dst.numel() as i64,
                    offset,
                });
                offset += dst.numel() as i64;
            }
            record_bytes("packed_grad_add", (offset * 12) as u64);
            run("packed_grad_add", || crate::rocm::packed_add(&descs, offset));
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = pairs;
            not_implemented("ROCm packed_grad_add: build has no `rocm` feature".into())
        }
    }

    /// Packed AdamW over all (param, grad, m, v, weight_decay)
    /// tuples in ONE launch. Caller guarantees all ROCm f32.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_packed(
        items: &[(Tensor, Tensor, Tensor, Tensor, f32)],
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        bias_correction1: f32,
        bias_correction2: f32,
    ) {
        #[cfg(feature = "rocm")]
        {
            let mut descs = Vec::with_capacity(items.len());
            let mut offset = 0i64;
            for (param, grad, m, v, wd) in items {
                descs.push(crate::rocm::PackedAdamwDesc {
                    param: param.storage_clone().buffer().as_ptr() as *mut f32,
                    grad: grad.storage_clone().buffer().as_ptr(),
                    exp_avg: m.storage_clone().buffer().as_ptr() as *mut f32,
                    exp_avg_sq: v.storage_clone().buffer().as_ptr() as *mut f32,
                    n: param.numel() as i64,
                    offset,
                    weight_decay: *wd,
                    _pad: 0.0,
                });
                offset += param.numel() as i64;
            }
            // param/m/v read+write, grad read: 7 f32 touches/elem.
            record_bytes("adamw_packed", (offset * 28) as u64);
            run("adamw_packed", || {
                crate::rocm::adamw_packed(
                    &descs,
                    offset,
                    lr,
                    beta1,
                    beta2,
                    eps,
                    bias_correction1,
                    bias_correction2,
                )
            });
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (items, lr, beta1, beta2, eps, bias_correction1, bias_correction2);
            not_implemented("ROCm adamw_packed: build has no `rocm` feature".into())
        }
    }

    /// Packed grad clip over all grads: 3 launches total (norm
    /// partials + reduce + scale) vs 2 per grad buffer. Returns
    /// total-norm-squared storage for optional readback.
    pub fn grad_clip_packed(grads: &[Tensor], max_norm: f32) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut descs = Vec::with_capacity(grads.len());
            let mut offset = 0i64;
            for grad in grads {
                descs.push(crate::rocm::PackedGradDesc {
                    grad: grad.storage_clone().buffer().as_ptr() as *mut f32,
                    n: grad.numel() as i64,
                    offset,
                });
                offset += grad.numel() as i64;
            }
            record_bytes("grad_clip_packed", (offset * 12) as u64);
            let mut partials = alloc(crate::rocm::GRAD_NORM_BLOCKS);
            let mut total_sq = alloc(1);
            // Three kernel launches; run() counts the first, record
            // the other two explicitly.
            super::launch_profile::record(
                super::launch_profile::Category::Optimizer,
                2,
                0,
            );
            run("grad_clip_packed", || {
                crate::rocm::grad_clip_packed(
                    &descs,
                    offset,
                    partials.buffer_mut(),
                    total_sq.buffer_mut(),
                    max_norm,
                )
            });
            total_sq
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (grads, max_norm);
            not_implemented("ROCm grad_clip_packed: build has no `rocm` feature".into())
        }
    }

    /// Caching-allocator statistics (for bench/train reporting) as
    /// (allocations, cache_hits, hip_malloc_calls, bytes_live,
    /// bytes_cached, bytes_peak_live); `None` without the feature.
    #[allow(dead_code)]
    pub fn allocator_stats() -> Option<(u64, u64, u64, u64, u64, u64)> {
        #[cfg(feature = "rocm")]
        {
            let s = crate::rocm::allocator_stats();
            Some((
                s.allocations,
                s.cache_hits,
                s.hip_malloc_calls,
                s.bytes_live as u64,
                s.bytes_cached as u64,
                s.bytes_peak_live as u64,
            ))
        }
        #[cfg(not(feature = "rocm"))]
        {
            None
        }
    }

    // -- generic elementwise / shape / reduction kernels --

    pub fn unary(op: u32, x: &Tensor, param: f32, param2: f32, param3: f32) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(x.numel());
            run("unary", || {
                crate::rocm::unary(op, x.storage_clone().buffer(), out.buffer_mut(), param, param2, param3)
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (op, x, param, param2, param3);
            not_implemented("ROCm unary: build has no `rocm` feature".into())
        }
    }

    pub fn unary_backward(
        op: u32,
        x: &Tensor,
        y: &Tensor,
        grad_out: &Tensor,
        param: f32,
        param2: f32,
        param3: f32,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(x.numel());
            run("unary_backward", || {
                crate::rocm::unary_backward(
                    op,
                    x.storage_clone().buffer(),
                    y.storage_clone().buffer(),
                    grad_out.storage_clone().buffer(),
                    out.buffer_mut(),
                    param,
                    param2,
                    param3,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (op, x, y, grad_out, param, param2, param3);
            not_implemented("ROCm unary_backward: build has no `rocm` feature".into())
        }
    }

    pub fn broadcast_binary(
        op: u32,
        a: &Tensor,
        b: &Tensor,
        out_shape: &[usize],
        a_strides: &[usize],
        b_strides: &[usize],
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let total: usize = out_shape.iter().product();
            let mut out = alloc(total);
            run("broadcast_binary", || {
                crate::rocm::broadcast_binary(
                    op,
                    a.storage_clone().buffer(),
                    b.storage_clone().buffer(),
                    out.buffer_mut(),
                    out_shape,
                    a_strides,
                    b_strides,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (op, a, b, out_shape, a_strides, b_strides);
            not_implemented("ROCm broadcast_binary: build has no `rocm` feature".into())
        }
    }

    /// Broadcast-shape grads (before reduce-to-operand-shape); `None`
    /// for a side that needs no gradient.
    #[allow(clippy::too_many_arguments)]
    pub fn broadcast_binary_backward(
        op: u32,
        a: &Tensor,
        b: &Tensor,
        grad_out: &Tensor,
        out_shape: &[usize],
        a_strides: &[usize],
        b_strides: &[usize],
        need_a: bool,
        need_b: bool,
    ) -> (Option<Storage>, Option<Storage>) {
        #[cfg(feature = "rocm")]
        {
            let total: usize = out_shape.iter().product();
            let mut da = if need_a { Some(alloc(total)) } else { None };
            let mut db = if need_b { Some(alloc(total)) } else { None };
            run("broadcast_binary_backward", || {
                crate::rocm::broadcast_binary_backward(
                    op,
                    a.storage_clone().buffer(),
                    b.storage_clone().buffer(),
                    grad_out.storage_clone().buffer(),
                    da.as_mut().map(|s| s.buffer_mut()),
                    db.as_mut().map(|s| s.buffer_mut()),
                    out_shape,
                    a_strides,
                    b_strides,
                )
            });
            (da, db)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (op, a, b, grad_out, out_shape, a_strides, b_strides, need_a, need_b);
            not_implemented("ROCm broadcast_binary_backward: build has no `rocm` feature".into())
        }
    }

    /// Sum a broadcast-shape grad down to `target_shape`. Identity
    /// (same shape) shares storage — grads are never mutated in place.
    pub fn reduce_to(grad: &Tensor, target_shape: &[usize]) -> Storage {
        #[cfg(feature = "rocm")]
        {
            if grad.shape() == target_shape {
                return grad.storage_clone();
            }
            let target_numel: usize = target_shape.iter().product();
            let mut out = alloc(target_numel);
            run("reduce_to_shape", || {
                crate::rocm::reduce_to_shape(
                    grad.storage_clone().buffer(),
                    out.buffer_mut(),
                    grad.shape(),
                    target_shape,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (grad, target_shape);
            not_implemented("ROCm reduce_to_shape: build has no `rocm` feature".into())
        }
    }

    /// Strided copy into a fresh (uninitialized) storage; the caller
    /// must cover every output element.
    #[allow(clippy::too_many_arguments)]
    pub fn strided_copy(
        src: &Tensor,
        shape: &[usize],
        src_strides: &[usize],
        dst_strides: &[usize],
        src_offset: usize,
        dst_offset: usize,
        scale: f32,
        dst_numel: usize,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(dst_numel);
            strided_copy_into(
                src,
                &mut out,
                shape,
                src_strides,
                dst_strides,
                src_offset,
                dst_offset,
                scale,
            );
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (
                src, shape, src_strides, dst_strides, src_offset, dst_offset, scale, dst_numel,
            );
            not_implemented("ROCm strided_copy: build has no `rocm` feature".into())
        }
    }

    /// Strided copy into an existing uniquely-owned storage (cat
    /// pieces, shift/narrow backward into zeros).
    #[allow(clippy::too_many_arguments)]
    pub fn strided_copy_into(
        src: &Tensor,
        dst: &mut Storage,
        shape: &[usize],
        src_strides: &[usize],
        dst_strides: &[usize],
        src_offset: usize,
        dst_offset: usize,
        scale: f32,
    ) {
        #[cfg(feature = "rocm")]
        {
            run("strided_copy", || {
                crate::rocm::strided_copy(
                    src.storage_clone().buffer(),
                    dst.buffer_mut(),
                    shape,
                    src_strides,
                    dst_strides,
                    src_offset,
                    dst_offset,
                    scale,
                )
            });
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (
                src, dst, shape, src_strides, dst_strides, src_offset, dst_offset, scale,
            );
            not_implemented("ROCm strided_copy: build has no `rocm` feature".into())
        }
    }

    pub fn zeros(numel: usize) -> Storage {
        #[cfg(feature = "rocm")]
        {
            alloc_zeros(numel)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = numel;
            not_implemented("ROCm zeros: build has no `rocm` feature".into())
        }
    }

    pub fn reduce_dim(
        x: &Tensor,
        outer: usize,
        n: usize,
        inner: usize,
        mean: bool,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            // Sum over an empty dim is zeros (mean-of-empty is
            // rejected in the Tensor layer).
            let mut out = if n == 0 {
                alloc_zeros(outer * inner)
            } else {
                alloc(outer * inner)
            };
            run("reduce_dim", || {
                crate::rocm::reduce_dim(
                    x.storage_clone().buffer(),
                    out.buffer_mut(),
                    outer,
                    n,
                    inner,
                    mean,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (x, outer, n, inner, mean);
            not_implemented("ROCm reduce_dim: build has no `rocm` feature".into())
        }
    }

    pub fn cumsum(x: &Tensor, outer: usize, n: usize, inner: usize, reverse: bool) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(x.numel());
            run("cumsum", || {
                crate::rocm::cumsum(
                    x.storage_clone().buffer(),
                    out.buffer_mut(),
                    outer,
                    n,
                    inner,
                    reverse,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (x, outer, n, inner, reverse);
            not_implemented("ROCm cumsum: build has no `rocm` feature".into())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tril_mask(
        x: &Tensor,
        batch: usize,
        rows: usize,
        cols: usize,
        diagonal: i32,
        value: f32,
        mode: u32,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(x.numel());
            run("tril_mask", || {
                crate::rocm::tril_mask(
                    x.storage_clone().buffer(),
                    out.buffer_mut(),
                    batch,
                    rows,
                    cols,
                    diagonal,
                    value,
                    mode,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (x, batch, rows, cols, diagonal, value, mode);
            not_implemented("ROCm tril_mask: build has no `rocm` feature".into())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn triangular_solve(
        a: &Tensor,
        b: &Tensor,
        batch: usize,
        c: usize,
        d: usize,
        lower: bool,
        trans_a: bool,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(batch * c * d);
            run("triangular_solve", || {
                crate::rocm::triangular_solve(
                    a.storage_clone().buffer(),
                    b.storage_clone().buffer(),
                    out.buffer_mut(),
                    batch,
                    c,
                    d,
                    lower,
                    trans_a,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (a, b, batch, c, d, lower, trans_a);
            not_implemented("ROCm triangular_solve: build has no `rocm` feature".into())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        a: &Tensor,
        b: &Tensor,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
        batch_shape: &[usize],
        a_batch_strides: &[usize],
        b_batch_strides: &[usize],
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let batch_numel: usize = batch_shape.iter().product();
            record_bytes(
                "gemm",
                (batch_numel * (m * k + k * n + m * n) * 4) as u64,
            );
            let mut out = alloc(batch_numel * m * n);
            run("gemm", || {
                crate::rocm::gemm_f32_ex(
                    a.storage_clone().buffer(),
                    b.storage_clone().buffer(),
                    out.buffer_mut(),
                    m,
                    n,
                    k,
                    trans_a,
                    trans_b,
                    batch_shape,
                    a_batch_strides,
                    b_batch_strides,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (
                a, b, m, n, k, trans_a, trans_b, batch_shape, a_batch_strides, b_batch_strides,
            );
            not_implemented("ROCm gemm: build has no `rocm` feature".into())
        }
    }

    // -- dedicated forward/backward kernels --

    pub fn rms_norm(x: &Tensor, weight: &Tensor, rows: usize, cols: usize, eps: f32) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(x.numel());
            run("rms_norm", || {
                crate::rocm::rms_norm(
                    x.storage_clone().buffer(),
                    weight.storage_clone().buffer(),
                    out.buffer_mut(),
                    rows,
                    cols,
                    eps,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (x, weight, rows, cols, eps);
            not_implemented("ROCm rms_norm: build has no `rocm` feature".into())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_backward(
        x: &Tensor,
        weight: &Tensor,
        grad_out: &Tensor,
        rows: usize,
        cols: usize,
        eps: f32,
        need_dx: bool,
        need_dw: bool,
    ) -> (Option<Storage>, Option<Storage>) {
        #[cfg(feature = "rocm")]
        {
            let mut dx = if need_dx { Some(alloc(x.numel())) } else { None };
            let mut dw = if need_dw { Some(alloc(cols)) } else { None };
            run("rms_norm_backward", || {
                crate::rocm::rms_norm_backward(
                    x.storage_clone().buffer(),
                    weight.storage_clone().buffer(),
                    grad_out.storage_clone().buffer(),
                    dx.as_mut().map(|s| s.buffer_mut()),
                    dw.as_mut().map(|s| s.buffer_mut()),
                    rows,
                    cols,
                    eps,
                )
            });
            (dx, dw)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (x, weight, grad_out, rows, cols, eps, need_dx, need_dw);
            not_implemented("ROCm rms_norm_backward: build has no `rocm` feature".into())
        }
    }

    /// Fused residual-add + RMSNorm: copies `residual` to a fresh
    /// storage, adds `x` in place there, returns (summed, normed).
    pub fn fused_add_rms_norm(
        x: &Tensor,
        residual: &Tensor,
        weight: &Tensor,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> (Storage, Storage) {
        #[cfg(feature = "rocm")]
        {
            let mut summed = residual.storage_clone().copy();
            let mut out = alloc(x.numel());
            run("fused_add_rms_norm", || {
                crate::rocm::fused_add_rms_norm(
                    x.storage_clone().buffer(),
                    summed.buffer_mut(),
                    weight.storage_clone().buffer(),
                    out.buffer_mut(),
                    rows,
                    cols,
                    eps,
                )
            });
            (summed, out)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (x, residual, weight, rows, cols, eps);
            not_implemented("ROCm fused_add_rms_norm: build has no `rocm` feature".into())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_add_rms_norm_backward(
        summed: &Tensor,
        weight: &Tensor,
        grad_out: &Tensor,
        rows: usize,
        cols: usize,
        eps: f32,
        need_dx: bool,
        need_dresidual: bool,
        need_dw: bool,
    ) -> (Option<Storage>, Option<Storage>, Option<Storage>) {
        #[cfg(feature = "rocm")]
        {
            let mut dx = if need_dx { Some(alloc(summed.numel())) } else { None };
            let mut dres = if need_dresidual {
                Some(alloc(summed.numel()))
            } else {
                None
            };
            let mut dw = if need_dw { Some(alloc(cols)) } else { None };
            run("fused_add_rms_norm_backward", || {
                crate::rocm::fused_add_rms_norm_backward(
                    summed.storage_clone().buffer(),
                    weight.storage_clone().buffer(),
                    grad_out.storage_clone().buffer(),
                    dx.as_mut().map(|s| s.buffer_mut()),
                    dres.as_mut().map(|s| s.buffer_mut()),
                    dw.as_mut().map(|s| s.buffer_mut()),
                    rows,
                    cols,
                    eps,
                )
            });
            (dx, dres, dw)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (
                summed, weight, grad_out, rows, cols, eps, need_dx, need_dresidual, need_dw,
            );
            not_implemented(
                "ROCm fused_add_rms_norm_backward: build has no `rocm` feature".into(),
            )
        }
    }

    pub fn silu_mul(gate: &Tensor, up: &Tensor) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(gate.numel());
            run("silu_mul", || {
                crate::rocm::silu_mul(
                    gate.storage_clone().buffer(),
                    up.storage_clone().buffer(),
                    out.buffer_mut(),
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (gate, up);
            not_implemented("ROCm silu_mul: build has no `rocm` feature".into())
        }
    }

    pub fn silu_mul_backward(
        gate: &Tensor,
        up: &Tensor,
        grad_out: &Tensor,
        need_dgate: bool,
        need_dup: bool,
    ) -> (Option<Storage>, Option<Storage>) {
        #[cfg(feature = "rocm")]
        {
            let mut dgate = if need_dgate { Some(alloc(gate.numel())) } else { None };
            let mut dup = if need_dup { Some(alloc(gate.numel())) } else { None };
            run("silu_mul_backward", || {
                crate::rocm::silu_mul_backward(
                    gate.storage_clone().buffer(),
                    up.storage_clone().buffer(),
                    grad_out.storage_clone().buffer(),
                    dgate.as_mut().map(|s| s.buffer_mut()),
                    dup.as_mut().map(|s| s.buffer_mut()),
                )
            });
            (dgate, dup)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (gate, up, grad_out, need_dgate, need_dup);
            not_implemented("ROCm silu_mul_backward: build has no `rocm` feature".into())
        }
    }

    pub fn softmax_rows(x: &Tensor, rows: usize, cols: usize) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(x.numel());
            run("softmax_rows", || {
                crate::rocm::softmax_rows(
                    x.storage_clone().buffer(),
                    out.buffer_mut(),
                    rows,
                    cols,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (x, rows, cols);
            not_implemented("ROCm softmax: build has no `rocm` feature".into())
        }
    }

    pub fn softmax_backward(y: &Tensor, grad_out: &Tensor, rows: usize, cols: usize) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(y.numel());
            run("softmax_backward", || {
                crate::rocm::softmax_backward(
                    y.storage_clone().buffer(),
                    grad_out.storage_clone().buffer(),
                    out.buffer_mut(),
                    rows,
                    cols,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (y, grad_out, rows, cols);
            not_implemented("ROCm softmax_backward: build has no `rocm` feature".into())
        }
    }

    pub fn log_softmax_rows(x: &Tensor, rows: usize, cols: usize) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(x.numel());
            run("log_softmax_rows", || {
                crate::rocm::log_softmax_rows(
                    x.storage_clone().buffer(),
                    out.buffer_mut(),
                    rows,
                    cols,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (x, rows, cols);
            not_implemented("ROCm log_softmax: build has no `rocm` feature".into())
        }
    }

    pub fn log_softmax_backward(
        y: &Tensor,
        grad_out: &Tensor,
        rows: usize,
        cols: usize,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(y.numel());
            run("log_softmax_backward", || {
                crate::rocm::log_softmax_backward(
                    y.storage_clone().buffer(),
                    grad_out.storage_clone().buffer(),
                    out.buffer_mut(),
                    rows,
                    cols,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (y, grad_out, rows, cols);
            not_implemented("ROCm log_softmax_backward: build has no `rocm` feature".into())
        }
    }

    pub fn l2_normalize_rows(x: &Tensor, rows: usize, cols: usize) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(x.numel());
            run("l2_normalize_rows", || {
                crate::rocm::l2_normalize_rows(
                    x.storage_clone().buffer(),
                    out.buffer_mut(),
                    rows,
                    cols,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (x, rows, cols);
            not_implemented("ROCm l2_normalize: build has no `rocm` feature".into())
        }
    }

    pub fn l2_normalize_backward(
        x: &Tensor,
        y: &Tensor,
        grad_out: &Tensor,
        rows: usize,
        cols: usize,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(x.numel());
            run("l2_normalize_backward", || {
                crate::rocm::l2_normalize_backward(
                    x.storage_clone().buffer(),
                    y.storage_clone().buffer(),
                    grad_out.storage_clone().buffer(),
                    out.buffer_mut(),
                    rows,
                    cols,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (x, y, grad_out, rows, cols);
            not_implemented("ROCm l2_normalize_backward: build has no `rocm` feature".into())
        }
    }

    /// Embedding gather. `ids` is a host slice (the framework API);
    /// it is uploaded per call — ids are tiny next to the table.
    pub fn embedding(table: &Tensor, ids: &[usize], vocab: usize, dim: usize) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let ids_u32: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
            let mut out = alloc(ids.len() * dim);
            run("embedding", || {
                super::launch_profile::record_sync();
                super::launch_profile::record(
                    super::launch_profile::Category::CopySync,
                    1,
                    (ids_u32.len() * 4) as u64,
                );
                let di = crate::rocm::DeviceBufferU32::from_host(&ids_u32)?;
                crate::rocm::embedding(
                    table.storage_clone().buffer(),
                    &di,
                    out.buffer_mut(),
                    vocab,
                    dim,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (table, ids, vocab, dim);
            not_implemented("ROCm embedding: build has no `rocm` feature".into())
        }
    }

    /// Embedding scatter-add backward into a fresh zeroed dweight.
    /// Atomic accumulation: repeated ids are nondeterministic in
    /// last-bit rounding (documented tradeoff).
    pub fn embedding_backward(
        grad_out: &Tensor,
        ids: &[usize],
        vocab: usize,
        dim: usize,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let ids_u32: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
            let mut dweight = alloc_zeros(vocab * dim);
            run("embedding_backward", || {
                super::launch_profile::record_sync();
                super::launch_profile::record(
                    super::launch_profile::Category::CopySync,
                    1,
                    (ids_u32.len() * 4) as u64,
                );
                let di = crate::rocm::DeviceBufferU32::from_host(&ids_u32)?;
                crate::rocm::embedding_backward(
                    grad_out.storage_clone().buffer(),
                    &di,
                    dweight.buffer_mut(),
                    vocab,
                    dim,
                )
            });
            dweight
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (grad_out, ids, vocab, dim);
            not_implemented("ROCm embedding_backward: build has no `rocm` feature".into())
        }
    }

    /// Cross-entropy forward: returns (probs, row_loss) storages.
    /// Targets are a host slice, uploaded per call.
    pub fn cross_entropy(
        logits: &Tensor,
        targets: &[usize],
        rows: usize,
        cols: usize,
    ) -> (Storage, Storage) {
        #[cfg(feature = "rocm")]
        {
            let targets_u32: Vec<u32> = targets.iter().map(|&t| t as u32).collect();
            let mut probs = alloc(rows * cols);
            let mut row_loss = alloc(rows);
            run("cross_entropy", || {
                super::launch_profile::record_sync();
                super::launch_profile::record(
                    super::launch_profile::Category::CopySync,
                    1,
                    (targets_u32.len() * 4) as u64,
                );
                let dt = crate::rocm::DeviceBufferU32::from_host(&targets_u32)?;
                crate::rocm::cross_entropy(
                    logits.storage_clone().buffer(),
                    &dt,
                    probs.buffer_mut(),
                    row_loss.buffer_mut(),
                    rows,
                    cols,
                )
            });
            (probs, row_loss)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (logits, targets, rows, cols);
            not_implemented("ROCm cross_entropy: build has no `rocm` feature".into())
        }
    }

    pub fn cross_entropy_backward(
        probs: &Tensor,
        targets: &[usize],
        grad_scalar: &Tensor,
        rows: usize,
        cols: usize,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let targets_u32: Vec<u32> = targets.iter().map(|&t| t as u32).collect();
            let mut out = alloc(rows * cols);
            run("cross_entropy_backward", || {
                super::launch_profile::record_sync();
                super::launch_profile::record(
                    super::launch_profile::Category::CopySync,
                    1,
                    (targets_u32.len() * 4) as u64,
                );
                let dt = crate::rocm::DeviceBufferU32::from_host(&targets_u32)?;
                crate::rocm::cross_entropy_backward(
                    probs.storage_clone().buffer(),
                    &dt,
                    grad_scalar.storage_clone().buffer(),
                    out.buffer_mut(),
                    rows,
                    cols,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (probs, targets, grad_scalar, rows, cols);
            not_implemented("ROCm cross_entropy_backward: build has no `rocm` feature".into())
        }
    }

    // -- pre-uploaded ids/targets (no per-call H2D; graph-capture legal) --

    pub fn embedding_preuploaded(
        table: &Tensor,
        ids: &super::PreuploadedIds,
        vocab: usize,
        dim: usize,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(ids.len() * dim);
            run("embedding", || {
                crate::rocm::embedding(
                    table.storage_clone().buffer(),
                    ids.device_buffer(),
                    out.buffer_mut(),
                    vocab,
                    dim,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (table, ids, vocab, dim);
            not_implemented("ROCm embedding_preuploaded: build has no `rocm` feature".into())
        }
    }

    pub fn embedding_backward_preuploaded(
        grad_out: &Tensor,
        ids: &super::PreuploadedIds,
        vocab: usize,
        dim: usize,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut dweight = alloc_zeros(vocab * dim);
            run("embedding_backward", || {
                crate::rocm::embedding_backward(
                    grad_out.storage_clone().buffer(),
                    ids.device_buffer(),
                    dweight.buffer_mut(),
                    vocab,
                    dim,
                )
            });
            dweight
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (grad_out, ids, vocab, dim);
            not_implemented(
                "ROCm embedding_backward_preuploaded: build has no `rocm` feature".into(),
            )
        }
    }

    pub fn cross_entropy_preuploaded(
        logits: &Tensor,
        targets: &super::PreuploadedIds,
        rows: usize,
        cols: usize,
    ) -> (Storage, Storage) {
        #[cfg(feature = "rocm")]
        {
            record_bytes("cross_entropy", (rows * cols * 8) as u64);
            let mut probs = alloc(rows * cols);
            let mut row_loss = alloc(rows);
            run("cross_entropy", || {
                crate::rocm::cross_entropy(
                    logits.storage_clone().buffer(),
                    targets.device_buffer(),
                    probs.buffer_mut(),
                    row_loss.buffer_mut(),
                    rows,
                    cols,
                )
            });
            (probs, row_loss)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (logits, targets, rows, cols);
            not_implemented(
                "ROCm cross_entropy_preuploaded: build has no `rocm` feature".into(),
            )
        }
    }

    pub fn cross_entropy_backward_preuploaded(
        probs: &Tensor,
        targets: &super::PreuploadedIds,
        grad_scalar: &Tensor,
        rows: usize,
        cols: usize,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            record_bytes("cross_entropy_backward", (rows * cols * 8) as u64);
            let mut out = alloc(rows * cols);
            run("cross_entropy_backward", || {
                crate::rocm::cross_entropy_backward(
                    probs.storage_clone().buffer(),
                    targets.device_buffer(),
                    grad_scalar.storage_clone().buffer(),
                    out.buffer_mut(),
                    rows,
                    cols,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (probs, targets, grad_scalar, rows, cols);
            not_implemented(
                "ROCm cross_entropy_backward_preuploaded: build has no `rocm` feature"
                    .into(),
            )
        }
    }

    pub fn cross_entropy_fused_preuploaded(
        logits: &Tensor,
        targets: &super::PreuploadedIds,
        rows: usize,
        cols: usize,
    ) -> (Storage, Storage) {
        #[cfg(feature = "rocm")]
        {
            record_bytes("cross_entropy_fused", (rows * cols * 4) as u64);
            let mut lse = alloc(rows);
            let mut row_loss = alloc(rows);
            run("cross_entropy_fused", || {
                crate::rocm::cross_entropy_fused(
                    logits.storage_clone().buffer(),
                    targets.device_buffer(),
                    lse.buffer_mut(),
                    row_loss.buffer_mut(),
                    rows,
                    cols,
                )
            });
            (lse, row_loss)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (logits, targets, rows, cols);
            not_implemented(
                "ROCm cross_entropy_fused_preuploaded: build has no `rocm` feature".into(),
            )
        }
    }

    pub fn cross_entropy_fused_backward_preuploaded(
        logits: &Tensor,
        lse: &Tensor,
        targets: &super::PreuploadedIds,
        grad_scalar: &Tensor,
        rows: usize,
        cols: usize,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            record_bytes("cross_entropy_fused_backward", (rows * cols * 8) as u64);
            let mut out = alloc(rows * cols);
            run("cross_entropy_fused_backward", || {
                crate::rocm::cross_entropy_fused_backward(
                    logits.storage_clone().buffer(),
                    lse.storage_clone().buffer(),
                    targets.device_buffer(),
                    grad_scalar.storage_clone().buffer(),
                    out.buffer_mut(),
                    rows,
                    cols,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (logits, lse, targets, grad_scalar, rows, cols);
            not_implemented(
                "ROCm cross_entropy_fused_backward_preuploaded: build has no \
                 `rocm` feature"
                    .into(),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        x: &Tensor,
        rows: usize,
        heads: usize,
        seq_len: usize,
        head_dim: usize,
        pos_offset: usize,
        sign: i32,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(x.numel());
            run("rope", || {
                crate::rocm::rope_ex(
                    x.storage_clone().buffer(),
                    out.buffer_mut(),
                    rows,
                    heads,
                    seq_len,
                    head_dim,
                    pos_offset,
                    sign,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (x, rows, heads, seq_len, head_dim, pos_offset, sign);
            not_implemented("ROCm rope: build has no `rocm` feature".into())
        }
    }


    // -- fused elementwise chains --

    #[allow(clippy::too_many_arguments)]
    pub fn qkv_tanh_split_heads(
        x: &Tensor,
        batch: usize,
        seq: usize,
        heads: usize,
        dh: usize,
    ) -> (Storage, Storage, Storage) {
        #[cfg(feature = "rocm")]
        {
            let n = batch * heads * seq * dh;
            let (mut q, mut k, mut v) = (alloc(n), alloc(n), alloc(n));
            run("qkv_tanh_split_heads", || {
                crate::rocm::qkv_tanh_split_heads(
                    x.storage_clone().buffer(),
                    q.buffer_mut(),
                    k.buffer_mut(),
                    v.buffer_mut(),
                    batch,
                    seq,
                    heads,
                    dh,
                )
            });
            (q, k, v)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (x, batch, seq, heads, dh);
            not_implemented("ROCm qkv_tanh_split_heads: build has no `rocm` feature".into())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qkv_tanh_split_heads_backward(
        dq: &Tensor,
        dk: &Tensor,
        dv: &Tensor,
        q: &Tensor,
        k: &Tensor,
        batch: usize,
        seq: usize,
        heads: usize,
        dh: usize,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut dx = alloc(batch * seq * 3 * heads * dh);
            run("qkv_tanh_split_heads_backward", || {
                crate::rocm::qkv_tanh_split_heads_backward(
                    dq.storage_clone().buffer(),
                    dk.storage_clone().buffer(),
                    dv.storage_clone().buffer(),
                    q.storage_clone().buffer(),
                    k.storage_clone().buffer(),
                    dx.buffer_mut(),
                    batch,
                    seq,
                    heads,
                    dh,
                )
            });
            dx
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (dq, dk, dv, q, k, batch, seq, heads, dh);
            not_implemented(
                "ROCm qkv_tanh_split_heads_backward: build has no `rocm` feature".into(),
            )
        }
    }

    pub fn split_silu_mul(gu: &Tensor, rows: usize, hidden: usize) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(rows * hidden);
            run("split_silu_mul", || {
                crate::rocm::split_silu_mul(
                    gu.storage_clone().buffer(),
                    out.buffer_mut(),
                    rows,
                    hidden,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (gu, rows, hidden);
            not_implemented("ROCm split_silu_mul: build has no `rocm` feature".into())
        }
    }

    pub fn split_silu_mul_backward(
        gu: &Tensor,
        grad_out: &Tensor,
        rows: usize,
        hidden: usize,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut dgu = alloc(rows * 2 * hidden);
            run("split_silu_mul_backward", || {
                crate::rocm::split_silu_mul_backward(
                    gu.storage_clone().buffer(),
                    grad_out.storage_clone().buffer(),
                    dgu.buffer_mut(),
                    rows,
                    hidden,
                )
            });
            dgu
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (gu, grad_out, rows, hidden);
            not_implemented(
                "ROCm split_silu_mul_backward: build has no `rocm` feature".into(),
            )
        }
    }

    pub fn split_silu_mul_bf16(gu: &Tensor, rows: usize, hidden: usize) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = Storage::alloc_device_bf16(rows * hidden);
            run("split_silu_mul_bf16", || {
                crate::rocm::split_silu_mul_bf16(
                    gu.storage_clone().buffer_u16(),
                    out.buffer_u16_mut(),
                    rows,
                    hidden,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (gu, rows, hidden);
            not_implemented("ROCm split_silu_mul_bf16: build has no `rocm` feature".into())
        }
    }

    pub fn split_silu_mul_bf16_backward(
        gu: &Tensor,
        grad_out: &Tensor,
        rows: usize,
        hidden: usize,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(rows * 2 * hidden);
            run("split_silu_mul_bf16_backward", || {
                crate::rocm::split_silu_mul_bf16_backward(
                    gu.storage_clone().buffer_u16(),
                    grad_out.storage_clone().buffer(),
                    out.buffer_mut(),
                    rows,
                    hidden,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (gu, grad_out, rows, hidden);
            not_implemented(
                "ROCm split_silu_mul_bf16_backward: build has no `rocm` feature".into(),
            )
        }
    }

    pub fn tap_conv(
        v: &Tensor,
        taps: &Tensor,
        batch: usize,
        seq: usize,
        dim: usize,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(v.numel());
            run("tap_conv", || {
                crate::rocm::tap_conv(
                    v.storage_clone().buffer(),
                    taps.storage_clone().buffer(),
                    out.buffer_mut(),
                    batch,
                    seq,
                    dim,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (v, taps, batch, seq, dim);
            not_implemented("ROCm tap_conv: build has no `rocm` feature".into())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tap_conv_backward(
        v: &Tensor,
        taps: &Tensor,
        grad_out: &Tensor,
        batch: usize,
        seq: usize,
        dim: usize,
        need_dv: bool,
        need_dtaps: bool,
    ) -> (Option<Storage>, Option<Storage>) {
        #[cfg(feature = "rocm")]
        {
            let mut dv = if need_dv { Some(alloc(v.numel())) } else { None };
            let mut dtaps = if need_dtaps {
                Some(alloc(3 * dim))
            } else {
                None
            };
            run("tap_conv_backward", || {
                crate::rocm::tap_conv_backward(
                    v.storage_clone().buffer(),
                    taps.storage_clone().buffer(),
                    grad_out.storage_clone().buffer(),
                    dv.as_mut().map(|s| s.buffer_mut()),
                    dtaps.as_mut().map(|s| s.buffer_mut()),
                    batch,
                    seq,
                    dim,
                )
            });
            (dv, dtaps)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (v, taps, grad_out, batch, seq, dim, need_dv, need_dtaps);
            not_implemented("ROCm tap_conv_backward: build has no `rocm` feature".into())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_bhtd(
        x: &Tensor,
        batch: usize,
        heads: usize,
        seq: usize,
        dh: usize,
        pos_offset: usize,
        sign: i32,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(x.numel());
            run("rope_bhtd", || {
                crate::rocm::rope_bhtd(
                    x.storage_clone().buffer(),
                    out.buffer_mut(),
                    batch,
                    heads,
                    seq,
                    dh,
                    pos_offset,
                    sign,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (x, batch, heads, seq, dh, pos_offset, sign);
            not_implemented("ROCm rope_bhtd: build has no `rocm` feature".into())
        }
    }

    pub fn delta_chunk_prepare(
        logd: &Tensor,
        gram: &Tensor,
        beta: &Tensor,
        batch: usize,
        heads: usize,
        chunk: usize,
    ) -> (Storage, Storage) {
        #[cfg(feature = "rocm")]
        {
            let n = batch * heads * chunk * chunk;
            let (mut l_out, mut ratio_out) = (alloc(n), alloc(n));
            run("delta_chunk_prepare", || {
                crate::rocm::delta_chunk_prepare(
                    logd.storage_clone().buffer(),
                    gram.storage_clone().buffer(),
                    beta.storage_clone().buffer(),
                    l_out.buffer_mut(),
                    ratio_out.buffer_mut(),
                    batch,
                    heads,
                    chunk,
                )
            });
            (l_out, ratio_out)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (logd, gram, beta, batch, heads, chunk);
            not_implemented("ROCm delta_chunk_prepare: build has no `rocm` feature".into())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn delta_chunk_prepare_backward(
        logd: &Tensor,
        gram: &Tensor,
        beta: &Tensor,
        dl: &Tensor,
        dratio: &Tensor,
        batch: usize,
        heads: usize,
        chunk: usize,
        need_dgram: bool,
        need_dlogd: bool,
        need_dbeta: bool,
    ) -> (Option<Storage>, Option<Storage>, Option<Storage>) {
        #[cfg(feature = "rocm")]
        {
            let mut dgram = if need_dgram {
                Some(alloc(gram.numel()))
            } else {
                None
            };
            let mut dlogd = if need_dlogd {
                Some(alloc(logd.numel()))
            } else {
                None
            };
            let mut dbeta = if need_dbeta {
                Some(alloc(beta.numel()))
            } else {
                None
            };
            run("delta_chunk_prepare_backward", || {
                crate::rocm::delta_chunk_prepare_backward(
                    logd.storage_clone().buffer(),
                    gram.storage_clone().buffer(),
                    beta.storage_clone().buffer(),
                    dl.storage_clone().buffer(),
                    dratio.storage_clone().buffer(),
                    dgram.as_mut().map(|s| s.buffer_mut()),
                    dlogd.as_mut().map(|s| s.buffer_mut()),
                    dbeta.as_mut().map(|s| s.buffer_mut()),
                    batch,
                    heads,
                    chunk,
                )
            });
            (dgram, dlogd, dbeta)
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (
                logd, gram, beta, dl, dratio, batch, heads, chunk, need_dgram,
                need_dlogd, need_dbeta,
            );
            not_implemented(
                "ROCm delta_chunk_prepare_backward: build has no `rocm` feature".into(),
            )
        }
    }

    /// Fused causal attention (forward only; used under no_grad —
    /// training differentiates the composed SDPA form).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_causal(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        b: usize,
        h: usize,
        t: usize,
        dh: usize,
        scale: f32,
    ) -> Storage {
        #[cfg(feature = "rocm")]
        {
            let mut out = alloc(q.numel());
            run("attention_causal", || {
                crate::rocm::attention_causal(
                    q.storage_clone().buffer(),
                    k.storage_clone().buffer(),
                    v.storage_clone().buffer(),
                    out.buffer_mut(),
                    b,
                    h,
                    t,
                    dh,
                    scale,
                )
            });
            out
        }
        #[cfg(not(feature = "rocm"))]
        {
            let _ = (q, k, v, b, h, t, dh, scale);
            not_implemented("ROCm attention_causal: build has no `rocm` feature".into())
        }
    }
}

impl Tensor {
    /// Custom op hook for `functional` (embedding, cross-entropy,
    /// RoPE, fused norm, fused attention): caller supplies the output
    /// storage and the tensor-level backward.
    pub(crate) fn custom_op_storage(
        parents: Vec<Tensor>,
        shape: Vec<usize>,
        storage: Storage,
        backward: BackwardFn,
    ) -> Tensor {
        Self::op_output_storage(shape, storage, parents, backward)
    }

    /// CPU custom single-parent op: forward data + slice backward.
    pub(crate) fn custom_op(
        parent: &Tensor,
        shape: Vec<usize>,
        data: Vec<f32>,
        backward: impl Fn(&[f32]) -> Vec<f32> + 'static,
    ) -> Tensor {
        Self::op_output(
            shape,
            data,
            parent.device(),
            vec![parent.clone()],
            Box::new(move |g| vec![Some(backward(g))]),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf(shape: &[usize], seed: u64) -> Tensor {
        Tensor::randn(shape, seed)
            .mul_scalar(0.7)
            .detach()
            .requires_grad_(true)
    }

    /// Central-difference gradcheck: `f` maps leaves to a scalar loss.
    fn gradcheck(name: &str, leaves: &[Tensor], f: impl Fn(&[Tensor]) -> Tensor) {
        for leaf in leaves {
            leaf.zero_grad();
        }
        let loss = f(leaves);
        assert_eq!(loss.numel(), 1, "{name}: loss must be scalar");
        loss.backward();
        let analytic: Vec<Vec<f32>> = leaves
            .iter()
            .map(|l| l.grad().expect("grad missing").data())
            .collect();
        let eps = 2e-3f32;
        for (li, leaf) in leaves.iter().enumerate() {
            for i in 0..leaf.numel() {
                let orig = leaf.data()[i];
                leaf.with_data_mut(|d| d[i] = orig + eps);
                let plus = f(leaves).item();
                leaf.with_data_mut(|d| d[i] = orig - eps);
                let minus = f(leaves).item();
                leaf.with_data_mut(|d| d[i] = orig);
                let numeric = (plus - minus) / (2.0 * eps);
                let a = analytic[li][i];
                assert!(
                    (a - numeric).abs() <= 3e-3 + 2e-2 * numeric.abs(),
                    "{name}: leaf {li} elem {i}: analytic {a} vs numeric {numeric}"
                );
            }
        }
    }

    #[test]
    fn seed_folded_accum_and_packed_leaf_accumulation() {
        // loss/accum via reused seed == mul_scalar path, and leaf
        // grad accumulation across micro-batches (packed in-place)
        // sums exactly.
        let run = |seeded: bool| -> Vec<f32> {
            let w = leaf(&[3, 4], 401);
            let seed = Tensor::seed_scalar(0.25, Device::Cpu);
            for i in 0..4 {
                let x = Tensor::randn(&[2, 3], 410 + i);
                let loss = x.matmul(&w).sum_all();
                if seeded {
                    loss.backward_with_seed(&seed);
                } else {
                    loss.mul_scalar(0.25).backward();
                }
            }
            w.grad().unwrap().data()
        };
        let a = run(true);
        let b = run(false);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-6, "seeded {x} vs mul_scalar {y}");
        }
        // In-place accumulation keeps the grad buffer identity.
        let w = leaf(&[2], 402);
        w.mul_scalar(1.0).sum_all().backward();
        let id1 = w.grad().unwrap().storage_identity();
        w.mul_scalar(2.0).sum_all().backward();
        let g = w.grad().unwrap();
        assert_eq!(g.storage_identity(), id1);
        assert_eq!(g.data(), vec![3.0, 3.0]);
    }

    fn weighted_sum(x: &Tensor, seed: u64) -> Tensor {
        let coeff = Tensor::randn(x.shape(), seed).mul_scalar(0.5);
        x.mul(&coeff).sum_all()
    }

    #[test]
    fn gradcheck_matmul_2d_and_batched_broadcast() {
        let a = leaf(&[3, 4], 1);
        let b = leaf(&[4, 2], 2);
        gradcheck("matmul2d", &[a, b], |l| weighted_sum(&l[0].matmul(&l[1]), 3));
        // Batch broadcast: [1,2,3] @ [4,3,2] -> [4,2,2]
        let a = leaf(&[1, 2, 3], 4);
        let b = leaf(&[4, 3, 2], 5);
        gradcheck("matmul_batched", &[a, b], |l| {
            weighted_sum(&l[0].matmul(&l[1]), 6)
        });
        // 1D cases
        let a = leaf(&[4], 7);
        let b = leaf(&[4, 3], 8);
        gradcheck("matmul_1d_2d", &[a, b], |l| weighted_sum(&l[0].matmul(&l[1]), 9));
    }

    #[test]
    fn gradcheck_broadcast_binary_ops() {
        let a = leaf(&[2, 1, 3], 10);
        let b = leaf(&[4, 3], 11);
        gradcheck("add_broadcast", &[a.clone(), b.clone()], |l| {
            weighted_sum(&l[0].add(&l[1]), 12)
        });
        gradcheck("mul_broadcast", &[a.clone(), b.clone()], |l| {
            weighted_sum(&l[0].mul(&l[1]), 13)
        });
        // div with denominator bounded away from 0
        let denom = Tensor::rand(&[4, 3], 14)
            .add_scalar(1.5)
            .detach()
            .requires_grad_(true);
        gradcheck("div_broadcast", &[a, denom], |l| {
            weighted_sum(&l[0].div(&l[1]), 15)
        });
        let c = leaf(&[3, 3], 16);
        let d = leaf(&[3], 17);
        gradcheck("sub_broadcast", &[c, d], |l| weighted_sum(&l[0].sub(&l[1]), 18));
    }

    #[test]
    fn gradcheck_unary_ops() {
        let x = leaf(&[3, 4], 20);
        gradcheck("tanh", &[x.clone()], |l| weighted_sum(&l[0].tanh(), 21));
        gradcheck("silu", &[x.clone()], |l| weighted_sum(&l[0].silu(), 22));
        gradcheck("sigmoid", &[x.clone()], |l| weighted_sum(&l[0].sigmoid(), 23));
        gradcheck("exp_log_sqrt", &[x.clone()], |l| {
            let pos = l[0].mul(&l[0]).add_scalar(0.5);
            weighted_sum(&pos.log().add(&pos.sqrt()).add(&pos.rsqrt()), 24)
        });
        let gate = leaf(&[3, 4], 25);
        let up = leaf(&[3, 4], 26);
        gradcheck("silu_mul", &[gate, up], |l| {
            weighted_sum(&l[0].silu_mul(&l[1]), 27)
        });
    }

    #[test]
    fn gradcheck_rms_norm_softmax_l2() {
        let x = leaf(&[3, 5], 30);
        let w = leaf(&[5], 31);
        gradcheck("rms_norm", &[x, w], |l| {
            weighted_sum(&l[0].rms_norm(&l[1], 1e-6), 32)
        });
        let x = leaf(&[2, 3, 4], 33);
        gradcheck("softmax_last", &[x.clone()], |l| {
            weighted_sum(&l[0].softmax(-1), 34)
        });
        gradcheck("softmax_mid", &[x.clone()], |l| {
            weighted_sum(&l[0].softmax(1), 35)
        });
        gradcheck("log_softmax", &[x.clone()], |l| {
            weighted_sum(&l[0].log_softmax(-1), 36)
        });
        gradcheck("l2_normalize", &[x], |l| {
            weighted_sum(&l[0].l2_normalize(-1), 37)
        });
    }

    #[test]
    fn gradcheck_reductions_and_shape_ops() {
        let x = leaf(&[2, 3, 4], 40);
        gradcheck("sum_mean_dim", &[x.clone()], |l| {
            weighted_sum(&l[0].sum(1, false), 41)
                .add(&weighted_sum(&l[0].mean(-1, true), 42))
        });
        gradcheck("cumsum_shift", &[x.clone()], |l| {
            weighted_sum(&l[0].cumsum(1).add(&l[0].shift_lag(1, 1)), 43)
        });
        gradcheck("permute_narrow_cat", &[x.clone()], |l| {
            let p = l[0].permute(&[0, 2, 1]);
            let joined = Tensor::cat(&[p.narrow(2, 0, 2), p.narrow(2, 2, 1)], 2);
            weighted_sum(&joined.reshape(&[2, 12]), 44)
        });
        gradcheck("tril_masked_fill", &[x.clone()], |l| {
            weighted_sum(&l[0].reshape(&[6, 4]).tril_masked_fill(0, -3.0), 45)
        });
        gradcheck("chunk", &[x], |l| {
            let parts = l[0].chunk(2, 1);
            weighted_sum(&parts[0], 46).add(&weighted_sum(&parts[1], 47))
        });
    }

    #[test]
    fn gradcheck_solve_triangular_lower() {
        // Lower-triangular A with healthy diagonal, batched.
        let base = Tensor::randn(&[2, 4, 4], 50).mul_scalar(0.4);
        let lower = base.tril_masked_fill(0, 0.0);
        let diag = Tensor::from_slice(
            &[
                1.5, 0.0, 0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 0.0, 1.8, 0.0, 0.0, 0.0, 0.0, 1.1,
            ],
            &[4, 4],
        );
        let a = lower.add(&diag).detach().requires_grad_(true);
        let b = leaf(&[2, 4, 3], 51);
        gradcheck("solve_triangular_lower", &[a, b], |l| {
            weighted_sum(&l[0].solve_triangular_lower(&l[1]), 52)
        });
        // Forward sanity: A @ X == B.
        let a2 = Tensor::from_slice(&[2.0, 0.0, 1.0, 3.0], &[2, 2]);
        let b2 = Tensor::from_slice(&[4.0, 11.0], &[2, 1]);
        let x2 = a2.solve_triangular_lower(&b2);
        assert!((x2.data()[0] - 2.0).abs() < 1e-6);
        assert!((x2.data()[1] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn broadcast_semantics_values() {
        let a = Tensor::from_slice(&[1.0, 2.0, 3.0], &[3]);
        let b = Tensor::from_slice(&[10.0, 20.0], &[2, 1]);
        let c = a.add(&b);
        assert_eq!(c.shape(), [2, 3]);
        assert_eq!(c.data(), vec![11.0, 12.0, 13.0, 21.0, 22.0, 23.0]);
        // Operator sugar agrees.
        assert_eq!((&a + &b).data(), c.data());
    }

    #[test]
    fn no_grad_detach_clone_and_accumulation() {
        let x = leaf(&[3], 60);
        let y = no_grad(|| x.mul_scalar(2.0));
        assert!(!y.requires_grad());
        assert!(grad_enabled());
        // Nested no_grad restores correctly.
        no_grad(|| {
            assert!(!grad_enabled());
            no_grad(|| assert!(!grad_enabled()));
            assert!(!grad_enabled());
        });
        assert!(grad_enabled());

        let d = x.detach();
        assert!(!d.requires_grad());
        assert_eq!(d.data(), x.data());

        // Clone shares storage.
        let c = x.clone();
        c.with_data_mut(|data| data[0] = 99.0);
        assert_eq!(x.data()[0], 99.0);

        // Grad accumulates across backward calls; zero_grad clears.
        x.zero_grad();
        x.mul_scalar(3.0).sum_all().backward();
        assert_eq!(x.grad().unwrap().data(), vec![3.0, 3.0, 3.0]);
        x.mul_scalar(3.0).sum_all().backward();
        assert_eq!(x.grad().unwrap().data(), vec![6.0, 6.0, 6.0]);
        x.zero_grad();
        assert!(x.grad().is_none());

        // Explicit grad output.
        let z = x.mul_scalar(2.0);
        z.backward_with_grad_output(&Tensor::from_slice(&[1.0, 0.0, -1.0], &[3]));
        assert_eq!(x.grad().unwrap().data(), vec![2.0, 0.0, -2.0]);
    }

    #[test]
    fn constructors_and_metadata() {
        assert_eq!(Tensor::zeros(&[2, 2]).data(), vec![0.0; 4]);
        assert_eq!(Tensor::ones(&[3]).data(), vec![1.0; 3]);
        assert_eq!(Tensor::scalar(2.5).item(), 2.5);
        assert_eq!(Tensor::scalar(2.5).shape(), [] as [usize; 0]);
        // randn reproducible per seed, different across seeds.
        assert_eq!(Tensor::randn(&[8], 42).data(), Tensor::randn(&[8], 42).data());
        assert_ne!(Tensor::randn(&[8], 42).data(), Tensor::randn(&[8], 43).data());
        // reshape_signed with -1.
        let x = Tensor::randn(&[2, 6], 1);
        assert_eq!(x.reshape_signed(&[3, -1]).shape(), [3, 4]);
        assert_eq!(x.view(&[12]).shape(), [12]);
        // chunk sizes follow PyTorch.
        let y = Tensor::randn(&[7, 2], 2);
        let parts = y.chunk(3, 0);
        assert_eq!(
            parts.iter().map(|p| p.shape()[0]).collect::<Vec<_>>(),
            vec![3, 3, 1]
        );
        // shift_lag zero-pads.
        let s = Tensor::from_slice(&[1.0, 2.0, 3.0], &[3]);
        assert_eq!(s.shift_lag(0, 1).data(), vec![0.0, 1.0, 2.0]);
        assert_eq!(s.shift_lag(0, -1).data(), vec![2.0, 3.0, 0.0]);
        // bf16 rounding tag + values.
        let b = Tensor::from_slice(&[1.1], &[1]).to_dtype(DType::Bf16);
        assert_eq!(b.dtype(), DType::Bf16);
        assert_eq!(b.data()[0], bf16_bits_to_f32(f32_to_bf16_bits(1.1)));
    }

    #[test]
    fn storage_sharing_view_detach_and_grad_device() {
        // Clone and reshape are views: mutation is visible through both.
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let view = x.reshape(&[4]);
        view.with_data_mut(|d| d[0] = 99.0);
        assert_eq!(x.data()[0], 99.0);
        let clone = x.clone();
        clone.with_data_mut(|d| d[1] = 88.0);
        assert_eq!(view.data()[1], 88.0);

        // Detach copies: mutation does not leak back.
        let detached = x.detach();
        detached.with_data_mut(|d| d[0] = -1.0);
        assert_eq!(x.data()[0], 99.0);
        assert_eq!(detached.device(), Device::Cpu);

        // Grad is a tensor on the same device, sharing accumulated
        // storage; zero_grad releases it.
        let leaf = Tensor::from_slice(&[1.0, 2.0], &[2]).requires_grad_(true);
        leaf.mul_scalar(3.0).sum_all().backward();
        let grad = leaf.grad().unwrap();
        assert_eq!(grad.device(), leaf.device());
        assert_eq!(grad.shape(), [2]);
        assert_eq!(grad.data(), vec![3.0, 3.0]);
        leaf.zero_grad();
        assert!(leaf.grad().is_none());

        // Empty tensors: elementwise/shape ops are no-ops, not panics.
        let empty = Tensor::zeros(&[0, 3]);
        assert_eq!(empty.numel(), 0);
        assert_eq!(empty.add(&empty).shape(), [0, 3]);
        assert_eq!(empty.reshape(&[0]).numel(), 0);
        assert_eq!(empty.data(), Vec::<f32>::new());
    }

    #[test]
    fn gradcheck_matmul_trans_b_and_broadcast_reduce() {
        // Linear shape: x [2,3,4] @ W^T, W [5,4] (CPU composition path;
        // ROCm uses the GEMM trans_b kernel + backward).
        let x = leaf(&[2, 3, 4], 110);
        let w = leaf(&[5, 4], 111);
        gradcheck("matmul_trans_b", &[x, w], |l| {
            weighted_sum(&l[0].matmul_trans_b(&l[1]), 112)
        });
        // Broadcast forms the model actually uses: [B,1,C,1] gate,
        // [C,C] mask over [B,H,C,C], [d] tap over [B,T,d].
        let gate = leaf(&[2, 1, 3, 1], 113);
        let e = leaf(&[2, 4, 3, 5], 114);
        gradcheck("broadcast_gate", &[gate, e], |l| {
            weighted_sum(&l[0].mul(&l[1]), 115)
        });
        let mask = leaf(&[3, 3], 116);
        let gram = leaf(&[2, 2, 3, 3], 117);
        gradcheck("broadcast_mask", &[mask, gram], |l| {
            weighted_sum(&l[1].mul(&l[0]), 118)
        });
    }

    #[cfg(not(feature = "rocm"))]
    #[test]
    #[should_panic(expected = "NotImplemented")]
    fn to_rocm_without_feature_panics_not_silent() {
        let _ = Tensor::zeros(&[2]).to(Device::Rocm);
    }

    #[cfg(not(feature = "rocm"))]
    #[test]
    #[should_panic(expected = "NotImplemented")]
    fn set_device_inplace_rocm_without_feature_panics() {
        // Module::to path: in-place migration must also fail loudly,
        // never silently stay on CPU.
        Tensor::zeros(&[2]).set_device_inplace(Device::Rocm);
    }

    #[test]
    #[should_panic(expected = "not broadcast-compatible")]
    fn broadcast_mismatch_panics() {
        let _ = Tensor::zeros(&[3]).add(&Tensor::zeros(&[4]));
    }
}
