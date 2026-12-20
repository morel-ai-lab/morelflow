// Descriptor tables are cached by content (thread-local, LRU,
// last 32): parameter/moment/grad-slot addresses repeat every step,
// so the steady state uploads nothing and launches exactly one
// kernel per packed op. A cache miss uploads once (blocking copy,
// setup-time cost, counted in the launch profile); a miss during
// graph capture is an explicit error — pre-warm until descriptors
// are resident before capturing, exactly like allocator blocks.
//
// Why LRU + buffer reuse: the grad-accumulation table's src
// pointers are intermediate grad buffers, whose addresses drift
// while the allocator is still growing, so early steps each upload
// a fresh table. If those tables were retained without bound,
// live descriptor blocks would grow every step, perturbing the
// allocator sequence further and guaranteeing a capture-time
// cache miss (reproduced on host with stub kernels: capture
// missed the allocator cache in backward, then the descriptor
// cache). Evicting the LRU table and rewriting its buffer in
// place (only when the cache solely owns it) keeps the live
// descriptor-block count constant once the cache is full, the
// allocation sequence stabilizes, src addresses repeat, and the
// table starts hitting. LRU touch-on-hit protects the stable
// clip/AdamW tables from grad-accumulation churn (16 micro-batch
// tables per optimizer step at the default config; cap 32 leaves
// headroom). Warmup before capture must therefore run enough
// identical steps to fill the cache and stabilize addresses —
// graph-check uses 40 capture-shaped warmups for this reason.
// Do not churn more than the cap in distinct tables while a
// captured graph referencing one is live: eviction rewrites the
// buffer, and a live graph capturing that address would read the
// new table.

//! ROCm backend: thin Rust FFI over the hand-written HIP kernels in
//! `kernels/hip/`. No operator logic lives here; this module only validates
//! shapes, owns device buffers, and launches kernels.
//!
//! Backward status: the f32 framework ops have hand-written backward
//! kernels (rms_norm, fused_add_rms_norm, silu_mul, softmax,
//! log_softmax, l2_normalize, embedding scatter-add, cross_entropy,
//! RoPE inverse, broadcast binary/unary, reductions/shape ops via
//! strided copy + reduce-to-shape; matmul backward reuses the GEMM
//! with trans_a/trans_b). bf16 GEMM dispatch ([`gemm_bf16`]) selects
//! the hand-written WMMA (gfx1100) / MFMA (gfx942) matrix kernels via
//! [`crate::gemm_select`] with the tiled bf16 GEMM as fallback, and
//! [`adamw_f32`] is the fused device AdamW. Still forward-only,
//! explicitly: the bf16 norm/silu kernels, the fused causal-attention
//! kernel and the delta-rule recurrent kernel (the Tensor layer
//! differentiates attention and the delta rule through their composed
//! forms instead; the bf16 Linear path differentiates through bf16
//! GEMM compositions). Nothing is silently substituted.
//!
//! All launches are asynchronous on the current stream (default:
//! legacy default stream); call [`synchronize`] before reading
//! results back to host. Tensor storage is persistent device
//! allocation (see `tensor` module docs); this module's buffers are
//! the RAII owner of that allocation, served by a caching allocator
//! (size-class buckets, block reuse across steps, statistics via
//! [`allocator_stats`]) so a steady-state training step performs zero
//! `hipMalloc`/`hipFree` and reuses the same addresses — the
//! precondition for HIP Graph capture of the whole step
//! ([`Stream::begin_capture`]; allocations during capture are served
//! from cache only and fail loudly on a miss, never silently).

use std::ffi::c_void;
use std::ptr;

use crate::bf16::Bf16;
use crate::error::{check_eps, check_len, Error, Result};

type HipError = i32;
const HIP_SUCCESS: HipError = 0;
// hipMemcpyKind values from hip_runtime_api.h.
const HIP_MEMCPY_HOST_TO_DEVICE: i32 = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: i32 = 2;
const HIP_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;

/// Elementwise op codes, shared with the kernel header
/// (`MOREL_BIN_*`/`MOREL_UN_*`) via the CPU reference definitions.
pub use crate::cpu::{
    BIN_ADD, BIN_DIV, BIN_MUL, BIN_SUB, UN_ABS, UN_ADD_SCALAR, UN_BF16_ROUND, UN_CLAMP, UN_SIGMOID_AFFINE,
    UN_DIV_SCALAR, UN_EXP, UN_GELU, UN_LOG, UN_MUL_SCALAR, UN_NEG, UN_POW_SCALAR, UN_RELU,
    UN_RSQRT, UN_SIGMOID, UN_SILU, UN_SQRT, UN_SUB_SCALAR, UN_TANH,
};

/// Max ndim for the generic descriptor-driven kernels.
pub const MAX_NDIM: usize = 6;

/// GPU arch the HIP kernels were compiled for (`MOREL_FLOW_ARCH` at
/// build time, injected by build.rs; default `gfx1100`). GEMM dispatch
/// keys off this rather than a runtime `hipGetDeviceProperties` query:
/// the kernels only launch correctly on the arch they were compiled
/// for anyway, so build arch and device arch must agree, and using
/// the build string keeps selection consistent with the compiled
/// matrix-core macro. The matrix kernels additionally check the
/// runtime device arch themselves and return
/// [`MATRIX_ERR_UNSUPPORTED_ARCH`] on mismatch, which dispatch treats
/// as "fall back to tiled" — so a build/device arch mismatch degrades
/// to the tiled GEMM loudly (debug log), never to wrong results.
pub const BUILD_ARCH: &str = match option_env!("MOREL_FLOW_BUILD_ARCH") {
    Some(arch) => arch,
    None => "gfx1100",
};

/// `MOREL_FLOW_MATRIX_ERR_UNSUPPORTED_ARCH` (morel_flow_matrix.h):
/// matrix GEMM not available for this arch; caller falls back to the
/// tiled bf16 GEMM. Distinct from hipError_t values.
pub const MATRIX_ERR_UNSUPPORTED_ARCH: i32 = 10001;
/// `MOREL_FLOW_MATRIX_ERR_INVALID_ARG` / `MOREL_FLOW_ADAMW_ERR_INVALID_ARG`:
/// bad pointer/shape/hyperparameter; a caller bug, never a fallback.
pub const KERNEL_ERR_INVALID_ARG: i32 = 10002;

#[repr(C)]
#[derive(Clone, Copy)]
struct BroadcastDesc {
    ndim: i32,
    shape: [i32; MAX_NDIM],
    a_strides: [i32; MAX_NDIM],
    b_strides: [i32; MAX_NDIM],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StridedCopyDesc {
    ndim: i32,
    shape: [i32; MAX_NDIM],
    src_strides: [i32; MAX_NDIM],
    dst_strides: [i32; MAX_NDIM],
    src_offset: i64,
    dst_offset: i64,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ReduceToDesc {
    ndim: i32,
    grad_shape: [i32; MAX_NDIM],
    target_shape: [i32; MAX_NDIM],
    target_strides: [i32; MAX_NDIM],
    target_numel: i64,
}

/// Packed multi-tensor optimizer descriptors; layouts are
/// repr(C)-identical to kernels/hip/morel_flow_adamw.h.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PackedAddDesc {
    pub dst: *mut f32,
    pub src: *const f32,
    pub n: i64,
    pub offset: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PackedAdamwDesc {
    pub param: *mut f32,
    pub grad: *const f32,
    pub exp_avg: *mut f32,
    pub exp_avg_sq: *mut f32,
    pub n: i64,
    pub offset: i64,
    pub weight_decay: f32,
    pub _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PackedGradDesc {
    pub grad: *mut f32,
    pub n: i64,
    pub offset: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmBatchDesc {
    batch_ndim: i32,
    batch_shape: [i32; 4],
    a_batch_strides: [i32; 4],
    b_batch_strides: [i32; 4],
}

extern "C" {
    fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> HipError;
    fn hipFree(ptr: *mut c_void) -> HipError;
    fn hipHostMalloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> HipError;
    fn hipHostFree(ptr: *mut c_void) -> HipError;
    fn hipMemcpy(dst: *mut c_void, src: *const c_void, size: usize, kind: i32) -> HipError;
    fn hipMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        kind: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn hipMemset(ptr: *mut c_void, value: i32, size: usize) -> HipError;
    fn hipMemsetAsync(
        ptr: *mut c_void,
        value: i32,
        size: usize,
        stream: *mut c_void,
    ) -> HipError;
    fn hipDeviceSynchronize() -> HipError;
    fn hipStreamCreate(stream: *mut *mut c_void) -> HipError;
    fn hipStreamDestroy(stream: *mut c_void) -> HipError;
    fn hipStreamSynchronize(stream: *mut c_void) -> HipError;
    fn hipStreamBeginCapture(stream: *mut c_void, mode: i32) -> HipError;
    fn hipStreamEndCapture(stream: *mut c_void, graph: *mut *mut c_void) -> HipError;
    fn hipGraphInstantiate(
        exec: *mut *mut c_void,
        graph: *mut c_void,
        node: *mut c_void,
        log: *mut u8,
        log_size: usize,
    ) -> HipError;
    fn hipGraphLaunch(exec: *mut c_void, stream: *mut c_void) -> HipError;
    fn hipGraphExecDestroy(exec: *mut c_void) -> HipError;
    fn hipGraphDestroy(graph: *mut c_void) -> HipError;

    fn morel_flow_rms_norm_f32(
        x: *const f32,
        weight: *const f32,
        out: *mut f32,
        rows: i32,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_fused_add_rms_norm_f32(
        x: *const f32,
        residual: *mut f32,
        weight: *const f32,
        out: *mut f32,
        rows: i32,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_silu_mul_f32(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n: i64,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_softmax_rows_f32(
        x: *const f32,
        out: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> HipError;

    fn morel_flow_rms_norm_bf16(
        x: *const u16,
        weight: *const u16,
        out: *mut u16,
        rows: i32,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_fused_add_rms_norm_bf16(
        x: *const u16,
        residual: *mut u16,
        weight: *const u16,
        out: *mut u16,
        rows: i32,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_silu_mul_bf16(
        gate: *const u16,
        up: *const u16,
        out: *mut u16,
        n: i64,
        stream: *mut c_void,
    ) -> HipError;

    fn morel_flow_gemm_f32(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        trans_b: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_gemm_bf16(
        a: *const u16,
        b: *const u16,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        trans_b: i32,
        stream: *mut c_void,
    ) -> HipError;
    // Matrix-core bf16 GEMM (kernels/hip/morel_flow_matrix.hip).
    // Return 10001 = unsupported arch (fall back to tiled), 10002 =
    // invalid argument, otherwise a hipError_t. A nonzero return means
    // `out` was not written.
    fn morel_flow_gemm_mfma_bf16(
        a: *const u16,
        b: *const u16,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        trans_b: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_gemm_wmma_bf16(
        a: *const u16,
        b: *const u16,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        trans_b: i32,
        stream: *mut c_void,
    ) -> HipError;
    // Matrix-core *_ex: trans_a + flat batch (element strides, 0 =
    // broadcast) + block-tile config code (gemm_select::GemmConfig).
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_gemm_mfma_bf16_ex(
        a: *const u16,
        b: *const u16,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: i32,
        trans_b: i32,
        batch: i32,
        a_stride: i64,
        b_stride: i64,
        config: i32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_gemm_wmma_bf16_ex(
        a: *const u16,
        b: *const u16,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: i32,
        trans_b: i32,
        batch: i32,
        a_stride: i64,
        b_stride: i64,
        config: i32,
        stream: *mut c_void,
    ) -> HipError;
    // Matrix-core *_ex2: split-K partials + residual/bias epilogue
    // (+ optional bf16 out). Same return-code contract as *_ex;
    // epilogue args with split > 1 return 10002.
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_gemm_mfma_bf16_ex2(
        a: *const u16,
        b: *const u16,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: i32,
        trans_b: i32,
        batch: i32,
        a_stride: i64,
        b_stride: i64,
        config: i32,
        split: i32,
        residual: *const f32,
        bias: *const f32,
        out_bf16: i32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_gemm_wmma_bf16_ex2(
        a: *const u16,
        b: *const u16,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: i32,
        trans_b: i32,
        batch: i32,
        a_stride: i64,
        b_stride: i64,
        config: i32,
        split: i32,
        residual: *const f32,
        bias: *const f32,
        out_bf16: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_gemm_splitk_reduce(
        partials: *const f32,
        out: *mut f32,
        batch: i32,
        mn: i64,
        split: i32,
        stream: *mut c_void,
    ) -> HipError;
    // Tiled bf16 GEMM with trans_a + broadcast batch (fallback).
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_gemm_bf16_ex(
        a: *const u16,
        b: *const u16,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: i32,
        trans_b: i32,
        batch: GemmBatchDesc,
        stream: *mut c_void,
    ) -> HipError;
    // Fused AdamW (kernels/hip/morel_flow_adamw.hip). Return 10002 =
    // invalid argument, otherwise a hipError_t.
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_adamw_f32(
        param: *mut f32,
        grad: *const f32,
        exp_avg: *mut f32,
        exp_avg_sq: *mut f32,
        n: i64,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        bias_correction1: f32,
        bias_correction2: f32,
        stream: *mut c_void,
    ) -> HipError;

    fn morel_flow_packed_add_f32(
        descs: *const PackedAddDesc,
        ndesc: i32,
        total: i64,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_adamw_packed_f32(
        descs: *const PackedAdamwDesc,
        ndesc: i32,
        total: i64,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        bias_correction1: f32,
        bias_correction2: f32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_grad_norm_packed_f32(
        descs: *const PackedGradDesc,
        ndesc: i32,
        total: i64,
        partials: *mut f32,
        nblocks: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_grad_norm_reduce_packed_f32(
        partials: *const f32,
        n: i32,
        total_sq: *mut f32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_grad_scale_packed_f32(
        descs: *const PackedGradDesc,
        ndesc: i32,
        total: i64,
        total_sq: *const f32,
        max_norm: f32,
        stream: *mut c_void,
    ) -> HipError;

    fn morel_flow_embedding_f32(
        table: *const f32,
        ids: *const u32,
        out: *mut f32,
        rows: i32,
        dim: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_rope_f32(
        x: *mut f32,
        rows: i32,
        heads: i32,
        seq_len: i32,
        head_dim: i32,
        pos_offset: i32,
        stream: *mut c_void,
    ) -> HipError;

    fn morel_flow_add_f32(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        n: i64,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_mul_f32(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        n: i64,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_tanh_f32(
        x: *const f32,
        out: *mut f32,
        n: i64,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_sigmoid_f32(
        x: *const f32,
        out: *mut f32,
        n: i64,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_permute_copy_f32(
        x: *const f32,
        out: *mut f32,
        total: i64,
        ndim: i32,
        s0: i32,
        s1: i32,
        s2: i32,
        s3: i32,
        t0: i32,
        t1: i32,
        t2: i32,
        t3: i32,
        stream: *mut c_void,
    ) -> HipError;

    #[allow(clippy::too_many_arguments)]
    fn morel_flow_attention_causal_f32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        b: i32,
        h: i32,
        t: i32,
        dh: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_delta_recurrent_f32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        alpha: *const f32,
        beta: *const f32,
        out: *mut f32,
        state: *mut f32,
        b: i32,
        h: i32,
        t: i32,
        dh: i32,
        stream: *mut c_void,
    ) -> HipError;

    // --- framework ops + backwards (persistent device buffers) ---
    fn morel_flow_broadcast_binary_f32(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        total: i64,
        op: i32,
        desc: BroadcastDesc,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_broadcast_binary_backward_f32(
        a: *const f32,
        b: *const f32,
        grad_out: *const f32,
        da_full: *mut f32,
        db_full: *mut f32,
        total: i64,
        op: i32,
        desc: BroadcastDesc,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_unary_f32(
        x: *const f32,
        out: *mut f32,
        n: i64,
        op: i32,
        param: f32,
        param2: f32,
        param3: f32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_unary_backward_f32(
        x: *const f32,
        y: *const f32,
        grad_out: *const f32,
        dx: *mut f32,
        n: i64,
        op: i32,
        param: f32,
        param2: f32,
        param3: f32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_strided_copy_f32(
        src: *const f32,
        dst: *mut f32,
        total: i64,
        desc: StridedCopyDesc,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_reduce_to_shape_f32(
        grad: *const f32,
        out: *mut f32,
        desc: ReduceToDesc,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_reduce_dim_f32(
        x: *const f32,
        out: *mut f32,
        outer: i64,
        n: i32,
        inner: i64,
        mean: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_cumsum_f32(
        x: *const f32,
        out: *mut f32,
        outer: i64,
        n: i32,
        inner: i64,
        reverse: i32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_tril_mask_f32(
        x: *const f32,
        out: *mut f32,
        batch: i64,
        rows: i32,
        cols: i32,
        diagonal: i32,
        value: f32,
        mode: i32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_triangular_solve_f32(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        batch: i32,
        c: i32,
        d: i32,
        lower: i32,
        trans_a: i32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_gemm_f32_ex(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: i32,
        trans_b: i32,
        batch: GemmBatchDesc,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_rms_norm_backward_f32(
        x: *const f32,
        weight: *const f32,
        grad_out: *const f32,
        dx: *mut f32,
        dweight: *mut f32,
        inv_rms_scratch: *mut f32,
        rows: i32,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_fused_add_rms_norm_backward_f32(
        summed: *const f32,
        weight: *const f32,
        grad_out: *const f32,
        dx: *mut f32,
        dresidual: *mut f32,
        dweight: *mut f32,
        inv_rms_scratch: *mut f32,
        rows: i32,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_silu_mul_backward_f32(
        gate: *const f32,
        up: *const f32,
        grad_out: *const f32,
        dgate: *mut f32,
        dup: *mut f32,
        n: i64,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_softmax_backward_f32(
        y: *const f32,
        grad_out: *const f32,
        dx: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_log_softmax_rows_f32(
        x: *const f32,
        out: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_log_softmax_backward_f32(
        y: *const f32,
        grad_out: *const f32,
        dx: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_l2_normalize_rows_f32(
        x: *const f32,
        out: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_l2_normalize_backward_f32(
        x: *const f32,
        y: *const f32,
        grad_out: *const f32,
        dx: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_embedding_backward_f32(
        grad_out: *const f32,
        ids: *const u32,
        dweight: *mut f32,
        rows: i32,
        dim: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_cross_entropy_f32(
        logits: *const f32,
        targets: *const u32,
        probs: *mut f32,
        row_loss: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_cross_entropy_backward_f32(
        probs: *const f32,
        targets: *const u32,
        grad_scalar: *const f32,
        dlogits: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_qkv_tanh_split_heads_f32(
        x: *const f32,
        q: *mut f32,
        k: *mut f32,
        v: *mut f32,
        batch: i32,
        seq: i32,
        heads: i32,
        dh: i32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_qkv_tanh_split_heads_backward_f32(
        dq: *const f32,
        dk: *const f32,
        dv: *const f32,
        q: *const f32,
        k: *const f32,
        dx: *mut f32,
        batch: i32,
        seq: i32,
        heads: i32,
        dh: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_split_silu_mul_f32(
        gu: *const f32,
        out: *mut f32,
        rows: i32,
        hidden: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_split_silu_mul_backward_f32(
        gu: *const f32,
        grad_out: *const f32,
        dgu: *mut f32,
        rows: i32,
        hidden: i32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_tap_conv_f32(
        v: *const f32,
        taps: *const f32,
        out: *mut f32,
        batch: i32,
        seq: i32,
        dim: i32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_tap_conv_backward_f32(
        v: *const f32,
        taps: *const f32,
        grad_out: *const f32,
        dv: *mut f32,
        dtaps: *mut f32,
        batch: i32,
        seq: i32,
        dim: i32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_rope_bhtd_f32(
        x: *const f32,
        out: *mut f32,
        batch: i32,
        heads: i32,
        seq: i32,
        dh: i32,
        pos_offset: i32,
        sign: i32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_delta_chunk_prepare_f32(
        logd: *const f32,
        gram: *const f32,
        beta: *const f32,
        l_out: *mut f32,
        ratio_out: *mut f32,
        batch: i32,
        heads: i32,
        chunk: i32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_delta_chunk_prepare_backward_f32(
        logd: *const f32,
        gram: *const f32,
        beta: *const f32,
        dl: *const f32,
        dratio: *const f32,
        dgram: *mut f32,
        dlogd: *mut f32,
        dbeta: *mut f32,
        batch: i32,
        heads: i32,
        chunk: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_cast_f32_to_bf16(
        x: *const f32,
        out: *mut u16,
        n: i64,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_cast_bf16_to_f32(
        x: *const u16,
        out: *mut f32,
        n: i64,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_rope_f32_ex(
        x: *const f32,
        out: *mut f32,
        rows: i32,
        heads: i32,
        seq_len: i32,
        head_dim: i32,
        pos_offset: i32,
        sign: i32,
        stream: *mut c_void,
    ) -> HipError;
    // --- 30k path: bf16 backwards, fused CE, FlashAttention, fused
    // delta chunkwise, grad clip (kernels/hip/morel_flow_kernels.h) ---
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_rms_norm_bf16_backward(
        x: *const u16,
        weight: *const u16,
        grad_out: *const f32,
        dx: *mut f32,
        dweight: *mut f32,
        inv_rms_scratch: *mut f32,
        rows: i32,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_fused_add_rms_norm_bf16_backward(
        summed: *const u16,
        weight: *const u16,
        grad_out: *const f32,
        dx: *mut f32,
        dresidual: *mut f32,
        dweight: *mut f32,
        inv_rms_scratch: *mut f32,
        rows: i32,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_silu_mul_bf16_backward(
        gate: *const u16,
        up: *const u16,
        grad_out: *const f32,
        dgate: *mut f32,
        dup: *mut f32,
        n: i64,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_split_silu_mul_bf16(
        gu: *const u16,
        out: *mut u16,
        rows: i32,
        hidden: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_split_silu_mul_bf16_backward(
        gu: *const u16,
        grad_out: *const f32,
        dgu: *mut f32,
        rows: i32,
        hidden: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_cross_entropy_fused_f32(
        logits: *const f32,
        targets: *const u32,
        lse: *mut f32,
        row_loss: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_cross_entropy_fused_backward_f32(
        logits: *const f32,
        lse: *const f32,
        targets: *const u32,
        grad_scalar: *const f32,
        dlogits: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_cross_entropy_fused_bf16(
        logits: *const u16,
        targets: *const u32,
        lse: *mut f32,
        row_loss: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_cross_entropy_fused_backward_bf16(
        logits: *const u16,
        lse: *const f32,
        targets: *const u32,
        grad_scalar: *const f32,
        dlogits: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_flash_attention_f32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        lse: *mut f32,
        b: i32,
        h: i32,
        t: i32,
        dh: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_flash_attention_backward_f32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *const f32,
        lse: *const f32,
        dout: *const f32,
        dq: *mut f32,
        dk: *mut f32,
        dv: *mut f32,
        b: i32,
        h: i32,
        t: i32,
        dh: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_delta_chunkwise_f32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        beta: *const f32,
        alpha: *const f32,
        out: *mut f32,
        e_saved: *mut f32,
        state_snap: *mut f32,
        batch: i32,
        heads: i32,
        seq: i32,
        chunk: i32,
        dh: i32,
        stream: *mut c_void,
    ) -> HipError;
    #[allow(clippy::too_many_arguments)]
    fn morel_flow_delta_chunkwise_backward_f32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        beta: *const f32,
        alpha: *const f32,
        e_saved: *const f32,
        state_snap: *const f32,
        dout: *const f32,
        dq: *mut f32,
        dk: *mut f32,
        dv: *mut f32,
        dbeta: *mut f32,
        dalpha: *mut f32,
        workspace: *mut f32,
        batch: i32,
        heads: i32,
        seq: i32,
        chunk: i32,
        dh: i32,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_grad_norm_sq_partials_f32(
        grad: *const f32,
        partials: *mut f32,
        n: i64,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_grad_norm_reduce_f32(
        partials: *const f32,
        total_sq: *mut f32,
        count: i64,
        stream: *mut c_void,
    ) -> HipError;
    fn morel_flow_grad_clip_scale_f32(
        grad: *mut f32,
        total_sq: *const f32,
        max_norm: f32,
        n: i64,
        stream: *mut c_void,
    ) -> HipError;

}

fn check(code: HipError) -> Result<()> {
    if code == HIP_SUCCESS {
        Ok(())
    } else {
        Err(Error::Hip(code))
    }
}


// --- caching allocator -------------------------------------------------------
//
// Every DeviceBuffer allocation goes through here. Blocks are bucketed
// by size class (tensor::alloc_policy::size_class: 512B rounding for
// small, 1MiB for large) and returned to the bucket on drop instead
// of hipFree, so a steady-state training step — same shapes every
// micro-batch — performs zero hipMalloc/hipFree and reuses the same
// addresses in the same order. That address stability is also the
// precondition for HIP Graph capture of a whole step: during capture
// (`Stream::begin_capture`) allocations are served from cache only; a
// cache miss is a loud error naming the size, never a hipMalloc
// inside the captured region (which HIP forbids) and never a silent
// fallback. Warm up one step first, then capture.
//
// Safety: a cached block is only handed out again after its previous
// owner dropped, and all launches are stream-ordered on the current
// stream, so reuse cannot race prior kernels on that stream. Mixing
// streams with shared buffers remains the caller's synchronization
// contract, as documented for every launch in this module.
// `MOREL_FLOW_NO_CACHE=1` disables reuse (every alloc hipMalloc,
// every drop hipFree) for debugging allocator-sensitive bugs.
// `empty_cache()` returns cached blocks to HIP (e.g. between phases
// with very different shape sets); it must not run during capture.
//
// Fragmentation policy (audit 2026-12-18): no block splitting or
// coalescing — a cached block is reused whole or not at all, which
// keeps addresses deterministic for graph capture. On top of exact
// size-class reuse there is bounded best-fit (smallest cached block
// within a tight slack of the class; `MOREL_FLOW_ALLOC_BEST_FIT=0`
// disables), an optional cache-size cap enforced largest-first on
// free (`MOREL_FLOW_ALLOC_CACHE_LIMIT_BYTES`, 0/unset = unlimited;
// the default stays unlimited because a steady-state step's cached
// intermediates — logits alone can be ~2GiB — must not be evicted
// between micro-batches), `trim_cache(limit)` for phase changes,
// and a one-shot OOM retry that drains the cache after a device
// sync before giving up. Statistics distinguish allocated / live
// capacity / reserved and report fragmentation (see
// `AllocatorStats`); shape churn still strands blocks in classes
// the new shapes never request — that is what the cap/trim and
// the fragmentation ratio exist to surface, not hide.

/// Snapshot of caching-allocator counters (see module notes above).
///
/// Byte accounting, three distinct numbers (do not conflate):
/// - `bytes_allocated`: bytes callers actually requested and still
///   hold (sum of `len * elem_size` over live buffers).
/// - `bytes_live`: capacity checked out (sum of size classes of
///   live blocks; >= `bytes_allocated`, the difference is internal
///   fragmentation from size-class rounding / oversized reuse).
/// - `bytes_reserved()` = `bytes_live + bytes_cached`: everything
///   the allocator holds from HIP. This is the VRAM footprint
///   number; `fragmentation_ratio()` compares allocated to it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AllocatorStats {
    /// Total allocation requests served.
    pub allocations: u64,
    /// Requests served from a cached block (no hipMalloc).
    pub cache_hits: u64,
    /// Requests that needed a fresh hipMalloc.
    pub cache_misses: u64,
    /// hipMalloc calls made (== cache_misses + OOM retries).
    pub hip_malloc_calls: u64,
    /// hipFree calls made (empty_cache / trim / eviction / no-cache).
    pub hip_free_calls: u64,
    /// Cache hits served by a block larger than the size class
    /// (bounded best-fit reuse; see `reuse_max_capacity`).
    pub oversized_reuses: u64,
    /// Cached blocks returned to HIP by the cache-size limit,
    /// `trim_cache`, or the OOM retry path.
    pub evictions: u64,
    /// Bytes returned to HIP by those evictions.
    pub bytes_evicted: usize,
    /// hipMalloc failures retried after draining the cache.
    pub oom_retries: u64,
    /// Requested bytes currently checked out.
    pub bytes_allocated: usize,
    /// Capacity bytes currently checked out (sum of size classes).
    pub bytes_live: usize,
    /// Bytes sitting in cache buckets.
    pub bytes_cached: usize,
    /// High-water mark of bytes_live.
    pub bytes_peak_live: usize,
    /// High-water mark of bytes_reserved (live + cached).
    pub bytes_peak_reserved: usize,
    /// Blocks currently checked out.
    pub live_blocks: usize,
    /// Blocks sitting in cache buckets.
    pub cached_blocks: usize,
    /// Largest single cached block (0 when the cache is empty);
    /// a big value next to small `bytes_allocated` is the classic
    /// shape-churn fragmentation signature.
    pub largest_cached_block: usize,
    /// Configured cache-size limit in bytes (0 = unlimited).
    pub cache_limit_bytes: usize,
    /// Whether HIP Graph capture is currently active (allocations
    /// are cache-only).
    pub capturing: bool,
}

impl AllocatorStats {
    /// Total bytes held from HIP: live capacity + cached.
    pub fn bytes_reserved(&self) -> usize {
        self.bytes_live + self.bytes_cached
    }

    /// Live capacity wasted by size-class rounding / oversized
    /// reuse (`bytes_live - bytes_allocated`).
    pub fn internal_fragmentation_bytes(&self) -> usize {
        self.bytes_live.saturating_sub(self.bytes_allocated)
    }

    /// `1 - bytes_allocated / bytes_reserved`, in `[0, 1)`: the
    /// share of reserved VRAM not holding requested data (cached
    /// idle blocks + internal rounding). Near 0 in steady state
    /// with a warm cache matched to the step's shapes; sustained
    /// growth across steps means shape churn is stranding blocks
    /// (consider `trim_cache` between phases). 0 when nothing is
    /// reserved.
    pub fn fragmentation_ratio(&self) -> f64 {
        let reserved = self.bytes_reserved();
        if reserved == 0 {
            0.0
        } else {
            1.0 - self.bytes_allocated as f64 / reserved as f64
        }
    }
}

/// Parse an on/off env value: `1|true|on|yes` / `0|false|off|no`
/// (case-insensitive). `None` for anything else — callers decide
/// whether an unparseable value is an explicit error (graph mode)
/// or falls back to the default with the raw value logged.
fn parse_env_bool(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

/// Largest cached capacity that may serve a request of size class
/// `class` under bounded best-fit reuse: exact class preferred,
/// otherwise the smallest cached block within a slack of
/// `clamp(class/4, 4KiB, 1MiB)`. The bound is deliberately tight:
/// without block splitting, handing a much larger block to a small
/// request strands the difference and can starve the next large
/// request into a fresh hipMalloc (raising peak reserved). The
/// slack only absorbs minor shape jitter between neighbouring
/// size classes. Deterministic for a repeating allocation
/// sequence, so graph-capture address stability is preserved.
fn reuse_max_capacity(class: usize) -> usize {
    let slack = (class / 4).clamp(4096, 1 << 20);
    class.saturating_add(slack)
}

/// Free-block buckets keyed by capacity. Pure logic (no HIP calls)
/// so the reuse/trim policy is CPU-testable; the allocator state
/// below owns one and performs the actual hipMalloc/hipFree.
#[derive(Default)]
struct CacheBuckets {
    free: std::collections::HashMap<usize, Vec<usize>>, // capacity -> addrs
    bytes_cached: usize,
    blocks: usize,
}

impl CacheBuckets {
    fn put(&mut self, addr: usize, capacity: usize) {
        self.free.entry(capacity).or_default().push(addr);
        self.bytes_cached += capacity;
        self.blocks += 1;
    }

    /// Take the smallest cached block with capacity in
    /// `[class, max_capacity]` (exact class wins by construction).
    fn take_best_fit(&mut self, class: usize, max_capacity: usize) -> Option<(usize, usize)> {
        let capacity = self
            .free
            .iter()
            .filter(|(cap, addrs)| **cap >= class && **cap <= max_capacity && !addrs.is_empty())
            .map(|(cap, _)| *cap)
            .min()?;
        let addr = self.free.get_mut(&capacity)?.pop()?;
        if self.free.get(&capacity).is_some_and(|v| v.is_empty()) {
            self.free.remove(&capacity);
        }
        self.bytes_cached -= capacity;
        self.blocks -= 1;
        Some((addr, capacity))
    }

    fn largest_block(&self) -> usize {
        self.free
            .iter()
            .filter(|(_, addrs)| !addrs.is_empty())
            .map(|(cap, _)| *cap)
            .max()
            .unwrap_or(0)
    }

    /// Remove every cached block; returns (addr, capacity) pairs.
    fn drain_all(&mut self) -> Vec<(usize, usize)> {
        let mut all = Vec::with_capacity(self.blocks);
        for (capacity, addrs) in self.free.drain() {
            all.extend(addrs.into_iter().map(|addr| (addr, capacity)));
        }
        self.bytes_cached = 0;
        self.blocks = 0;
        all
    }

    /// Evict largest-first until `bytes_cached <= limit_bytes`;
    /// returns the evicted (addr, capacity) pairs. Largest-first
    /// frees the most VRAM per hipFree and targets the stranded
    /// big blocks shape churn leaves behind; the small blocks a
    /// steady-state step reuses every micro-batch stay cached.
    fn trim_to(&mut self, limit_bytes: usize) -> Vec<(usize, usize)> {
        let mut evicted = Vec::new();
        while self.bytes_cached > limit_bytes {
            let Some(capacity) = self
                .free
                .iter()
                .filter(|(_, addrs)| !addrs.is_empty())
                .map(|(cap, _)| *cap)
                .max()
            else {
                break;
            };
            let addr = self.free.get_mut(&capacity).unwrap().pop().unwrap();
            if self.free.get(&capacity).is_some_and(|v| v.is_empty()) {
                self.free.remove(&capacity);
            }
            self.bytes_cached -= capacity;
            self.blocks -= 1;
            evicted.push((addr, capacity));
        }
        evicted
    }
}

struct AllocatorConfig {
    cache_enabled: bool,
    best_fit: bool,
    /// 0 = unlimited.
    cache_limit_bytes: usize,
}

fn allocator_config() -> &'static AllocatorConfig {
    static CONFIG: std::sync::OnceLock<AllocatorConfig> = std::sync::OnceLock::new();
    CONFIG.get_or_init(|| {
        let best_fit = std::env::var("MOREL_FLOW_ALLOC_BEST_FIT")
            .ok()
            .and_then(|v| parse_env_bool(&v))
            .unwrap_or(true);
        let cache_limit_bytes = match std::env::var("MOREL_FLOW_ALLOC_CACHE_LIMIT_BYTES") {
            Ok(v) => v.trim().parse::<usize>().unwrap_or_else(|_| {
                panic!(
                    "MOREL_FLOW_ALLOC_CACHE_LIMIT_BYTES={v:?} is not a byte count \
                     (0 = unlimited)"
                )
            }),
            Err(_) => 0,
        };
        AllocatorConfig {
            cache_enabled: std::env::var_os("MOREL_FLOW_NO_CACHE").is_none(),
            best_fit,
            cache_limit_bytes,
        }
    })
}

struct AllocatorState {
    buckets: CacheBuckets,
    stats: AllocatorStats,
}

impl AllocatorState {
    /// Refresh the derived snapshot fields from the buckets/config
    /// and the reserved high-water mark.
    fn sync_derived(&mut self) {
        self.stats.bytes_cached = self.buckets.bytes_cached;
        self.stats.cached_blocks = self.buckets.blocks;
        self.stats.largest_cached_block = self.buckets.largest_block();
        self.stats.cache_limit_bytes = allocator_config().cache_limit_bytes;
        let reserved = self.stats.bytes_reserved();
        self.stats.bytes_peak_reserved = self.stats.bytes_peak_reserved.max(reserved);
    }
}

fn allocator() -> &'static std::sync::Mutex<AllocatorState> {
    static ALLOC: std::sync::OnceLock<std::sync::Mutex<AllocatorState>> =
        std::sync::OnceLock::new();
    ALLOC.get_or_init(|| {
        std::sync::Mutex::new(AllocatorState {
            buckets: CacheBuckets::default(),
            stats: AllocatorStats::default(),
        })
    })
}

/// Current allocator counters.
pub fn allocator_stats() -> AllocatorStats {
    let mut state = allocator().lock().unwrap();
    state.sync_derived();
    state.stats
}

/// hipFree a batch of evicted blocks outside the allocator lock,
/// then account for the calls. First error wins (blocks after it
/// are still freed — leaking them would be worse).
fn hip_free_blocks(blocks: &[(usize, usize)]) -> Result<()> {
    let mut first_err = None;
    for &(addr, _) in blocks {
        if let Err(e) = check(unsafe { hipFree(addr as *mut c_void) }) {
            if first_err.is_none() {
                first_err = Some(e);
            }
        }
    }
    if !blocks.is_empty() {
        let mut state = allocator().lock().unwrap();
        state.stats.hip_free_calls += blocks.len() as u64;
    }
    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Return all cached (free) blocks to HIP via hipFree. Live blocks
/// are untouched. Errors during HIP Graph capture (hipFree inside a
/// captured region is illegal); synchronize first if kernels may
/// still be reading cached blocks on other streams.
pub fn empty_cache() -> Result<()> {
    let blocks = {
        let mut state = allocator().lock().unwrap();
        if state.stats.capturing {
            return Err(Error::InvalidArgument(
                "empty_cache during HIP Graph capture".into(),
            ));
        }
        let blocks = state.buckets.drain_all();
        state.stats.evictions += blocks.len() as u64;
        state.stats.bytes_evicted += blocks.iter().map(|(_, cap)| cap).sum::<usize>();
        state.sync_derived();
        blocks
    };
    hip_free_blocks(&blocks)
}

/// Evict cached blocks (largest first) until at most `limit_bytes`
/// remain cached; returns bytes freed. The between-phases
/// counterpart to `empty_cache` when the next phase still wants
/// the small steady-state blocks. Errors during capture.
pub fn trim_cache(limit_bytes: usize) -> Result<usize> {
    let blocks = {
        let mut state = allocator().lock().unwrap();
        if state.stats.capturing {
            return Err(Error::InvalidArgument(
                "trim_cache during HIP Graph capture".into(),
            ));
        }
        let blocks = state.buckets.trim_to(limit_bytes);
        state.stats.evictions += blocks.len() as u64;
        state.stats.bytes_evicted += blocks.iter().map(|(_, cap)| cap).sum::<usize>();
        state.sync_derived();
        blocks
    };
    let freed: usize = blocks.iter().map(|(_, cap)| cap).sum();
    hip_free_blocks(&blocks)?;
    Ok(freed)
}

fn set_capturing(active: bool) -> Result<()> {
    let mut state = allocator().lock().unwrap();
    if active && state.stats.capturing {
        return Err(Error::InvalidArgument(
            "nested HIP Graph capture: a capture is already active".into(),
        ));
    }
    state.stats.capturing = active;
    Ok(())
}

fn capture_active() -> bool {
    allocator().lock().unwrap().stats.capturing
}

/// Allocate `bytes` device bytes; returns (ptr, capacity_bytes).
/// Capacity is the block capacity actually held (>= bytes; the
/// size class, or a slightly larger cached block under best-fit).
fn alloc_bytes(bytes: usize) -> Result<(*mut c_void, usize)> {
    let class = crate::tensor::alloc_policy::size_class(bytes);
    let config = allocator_config();
    {
        let mut state = allocator().lock().unwrap();
        state.stats.allocations += 1;
        if config.cache_enabled {
            let max_capacity = if config.best_fit {
                reuse_max_capacity(class)
            } else {
                class
            };
            if let Some((addr, capacity)) = state.buckets.take_best_fit(class, max_capacity) {
                state.stats.cache_hits += 1;
                if capacity > class {
                    state.stats.oversized_reuses += 1;
                }
                state.stats.bytes_live += capacity;
                state.stats.bytes_allocated += bytes;
                state.stats.live_blocks += 1;
                state.stats.bytes_peak_live =
                    state.stats.bytes_peak_live.max(state.stats.bytes_live);
                state.sync_derived();
                return Ok((addr as *mut c_void, capacity));
            }
        }
        if state.stats.capturing {
            return Err(Error::InvalidArgument(format!(
                "device allocation of {bytes} bytes (size class {class}) \
                 during HIP Graph capture missed the cache; run warmup \
                 steps with identical shapes before capturing so every \
                 block is cached (refusing hipMalloc inside the \
                 captured region)"
            )));
        }
        state.stats.cache_misses += 1;
        state.stats.hip_malloc_calls += 1;
    }
    let mut raw: *mut c_void = ptr::null_mut();
    let malloc_result = check(unsafe { hipMalloc(&mut raw, class) });
    if let Err(first_err) = malloc_result {
        // OOM recovery (PyTorch-style): the cache may be stranding
        // the VRAM this allocation needs. Drain it (after a device
        // sync, since cached blocks may still be read by kernels
        // on other streams) and retry exactly once. No cache to
        // drain = the original error, unchanged.
        let blocks = {
            let mut state = allocator().lock().unwrap();
            if state.stats.capturing || state.buckets.blocks == 0 {
                Vec::new()
            } else {
                let blocks = state.buckets.drain_all();
                state.stats.evictions += blocks.len() as u64;
                state.stats.bytes_evicted +=
                    blocks.iter().map(|(_, cap)| cap).sum::<usize>();
                state.stats.oom_retries += 1;
                state.stats.hip_malloc_calls += 1;
                state.sync_derived();
                blocks
            }
        };
        if blocks.is_empty() {
            return Err(first_err);
        }
        crate::log_warn!(
            "rocm",
            "hipMalloc failed; drained allocator cache and retrying once",
            class_bytes = class,
            evicted_blocks = blocks.len()
        );
        let _ = synchronize();
        hip_free_blocks(&blocks)?;
        check(unsafe { hipMalloc(&mut raw, class) })?;
    }
    {
        let mut state = allocator().lock().unwrap();
        state.stats.bytes_live += class;
        state.stats.bytes_allocated += bytes;
        state.stats.live_blocks += 1;
        state.stats.bytes_peak_live =
            state.stats.bytes_peak_live.max(state.stats.bytes_live);
        state.sync_derived();
    }
    Ok((raw, class))
}

fn free_bytes(raw: *mut c_void, capacity: usize, requested: usize) {
    if raw.is_null() || capacity == 0 {
        return;
    }
    let config = allocator_config();
    let to_free: Vec<(usize, usize)> = {
        let mut state = allocator().lock().unwrap();
        state.stats.bytes_live -= capacity;
        state.stats.bytes_allocated -= requested.min(capacity);
        state.stats.live_blocks -= 1;
        // Park in cache when reuse is on — and also during capture
        // even with the cache disabled, because hipFree inside a
        // captured region is illegal; the block is reclaimed by
        // the next empty_cache/trim or reused by a later alloc.
        if config.cache_enabled || state.stats.capturing {
            state.buckets.put(raw as usize, capacity);
            // Enforce the configured cache-size limit by evicting
            // largest-first. Never during capture (hipFree); the
            // cache may sit over the limit until the next free
            // outside capture enforces it again.
            let limit = config.cache_limit_bytes;
            let evicted = if limit > 0 && !state.stats.capturing {
                state.buckets.trim_to(limit)
            } else {
                Vec::new()
            };
            state.stats.evictions += evicted.len() as u64;
            state.stats.bytes_evicted +=
                evicted.iter().map(|(_, cap)| cap).sum::<usize>();
            state.sync_derived();
            evicted
        } else {
            state.sync_derived();
            vec![(raw as usize, capacity)]
        }
    };
    let _ = hip_free_blocks(&to_free);
}

/// Owned device allocation of `len` elements of `T`. Freed on drop.
/// `DeviceBuffer` (f32) is the original API; `DeviceBufferU16` holds bf16
/// bits and `DeviceBufferU32` holds embedding ids.
macro_rules! device_buffer {
    ($name:ident, $elem:ty, $doc:expr) => {
        #[doc = $doc]
        pub struct $name {
            ptr: *mut $elem,
            len: usize,
            /// Size-class capacity actually allocated (allocator
            /// bucket key on drop); 0 for the empty allocation.
            capacity: usize,
        }

        impl $name {
            /// Allocate `len` elements (uninitialized). `len == 0` is a
            /// valid empty allocation (null pointer, no hipMalloc) so
            /// empty tensors can live on device; kernel wrappers guard
            /// zero-size launches. A hipMalloc failure (e.g. no GPU, out
            /// of memory) returns `Err(Error::Hip(code))` with the raw
            /// hipError_t — callers in the Tensor layer panic with that
            /// code rather than falling back to CPU.
            pub fn new(len: usize) -> Result<Self> {
                if len == 0 {
                    return Ok(Self {
                        ptr: ptr::null_mut(),
                        len: 0,
                        capacity: 0,
                    });
                }
                let bytes = len
                    .checked_mul(std::mem::size_of::<$elem>())
                    .ok_or_else(|| {
                        Error::InvalidArgument(format!(
                            "device buffer of {len} elements overflows byte size"
                        ))
                    })?;
                let (raw, capacity) = alloc_bytes(bytes)?;
                Ok(Self {
                    ptr: raw as *mut $elem,
                    len,
                    capacity,
                })
            }

            /// Allocate `len` zero-initialized elements (hipMemset).
            pub fn zeros(len: usize) -> Result<Self> {
                let buf = Self::new(len)?;
                buf.fill_zero()?;
                Ok(buf)
            }

            /// Zero the whole allocation in place (hipMemsetAsync on
            /// the current stream, so it is stream-ordered with the
            /// kernels that read it and legal inside HIP Graph
            /// capture; synchronize before reading from host).
            pub fn fill_zero(&self) -> Result<()> {
                if self.len == 0 {
                    return Ok(());
                }
                check(unsafe {
                    hipMemsetAsync(
                        self.ptr as *mut c_void,
                        0,
                        self.len * std::mem::size_of::<$elem>(),
                        current_stream_ptr(),
                    )
                })
            }

            /// Device-to-device copy from `src` (same length), via
            /// hipMemcpyAsync on the current stream (stream-ordered,
            /// capture-legal; synchronize before host reads).
            pub fn copy_from_device(&self, src: &Self) -> Result<()> {
                check_len(self.len, src.len)?;
                if self.len == 0 {
                    return Ok(());
                }
                check(unsafe {
                    hipMemcpyAsync(
                        self.ptr as *mut c_void,
                        src.ptr as *const c_void,
                        self.len * std::mem::size_of::<$elem>(),
                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                        current_stream_ptr(),
                    )
                })
            }

            pub fn from_host(host: &[$elem]) -> Result<Self> {
                let buf = Self::new(host.len())?;
                buf.copy_from_host(host)?;
                Ok(buf)
            }

            pub fn len(&self) -> usize {
                self.len
            }

            /// Non-owning offset view into this buffer (capacity 0;
            /// Drop returns nothing to the allocator). The caller
            /// must keep the owner alive and stream-ordered with
            /// every use of the view. Used to slice one grad-clip
            /// partials allocation per grad buffer without copies.
            ///
            /// # Safety
            /// Owner must outlive the view and all launches on it.
            pub unsafe fn view(&self, offset: usize, len: usize) -> Self {
                assert!(
                    offset.checked_add(len).is_some_and(|end| end <= self.len),
                    "buffer view out of range"
                );
                Self {
                    ptr: unsafe { self.ptr.add(offset) },
                    len,
                    capacity: 0,
                }
            }

            pub fn is_empty(&self) -> bool {
                self.len == 0
            }

            pub fn as_ptr(&self) -> *const $elem {
                self.ptr
            }

            pub fn as_mut_ptr(&mut self) -> *mut $elem {
                self.ptr
            }

            pub fn copy_from_host(&self, host: &[$elem]) -> Result<()> {
                if capture_active() {
                    return Err(Error::InvalidArgument(
                        "host-to-device copy during HIP Graph capture;                          pre-upload into a persistent buffer before                          capturing and copy device-to-device inside"
                            .into(),
                    ));
                }
                check_len(self.len, host.len())?;
                if self.len == 0 {
                    return Ok(());
                }
                check(unsafe {
                    hipMemcpy(
                        self.ptr as *mut c_void,
                        host.as_ptr() as *const c_void,
                        self.len * std::mem::size_of::<$elem>(),
                        HIP_MEMCPY_HOST_TO_DEVICE,
                    )
                })
            }

            /// Copy `host` into the first `host.len()` elements
            /// (buffer may be larger; tail untouched). Used to
            /// rewrite a cached descriptor table in place.
            pub fn copy_prefix_from_host(&self, host: &[$elem]) -> Result<()> {
                if capture_active() {
                    return Err(Error::InvalidArgument(
                        "host-to-device copy during HIP Graph capture".into(),
                    ));
                }
                if host.len() > self.len {
                    return Err(Error::InvalidArgument(format!(
                        "copy_prefix_from_host: {} elements into {}-element buffer",
                        host.len(),
                        self.len
                    )));
                }
                if host.is_empty() {
                    return Ok(());
                }
                check(unsafe {
                    hipMemcpy(
                        self.ptr as *mut c_void,
                        host.as_ptr() as *const c_void,
                        host.len() * std::mem::size_of::<$elem>(),
                        HIP_MEMCPY_HOST_TO_DEVICE,
                    )
                })
            }

            /// Copy only the first `host.len()` elements to host
            /// (debug previews without downloading a whole tensor).
            pub fn copy_prefix_to_host(&self, host: &mut [$elem]) -> Result<()> {
                if capture_active() {
                    return Err(Error::InvalidArgument(
                        "device-to-host copy during HIP Graph capture".into(),
                    ));
                }
                if host.len() > self.len {
                    return Err(Error::ShapeMismatch {
                        expected: self.len,
                        got: host.len(),
                    });
                }
                if host.is_empty() {
                    return Ok(());
                }
                check(unsafe {
                    hipMemcpy(
                        host.as_mut_ptr() as *mut c_void,
                        self.ptr as *const c_void,
                        host.len() * std::mem::size_of::<$elem>(),
                        HIP_MEMCPY_DEVICE_TO_HOST,
                    )
                })
            }

            pub fn copy_to_host(&self, host: &mut [$elem]) -> Result<()> {
                if capture_active() {
                    return Err(Error::InvalidArgument(
                        "device-to-host copy during HIP Graph capture"
                            .into(),
                    ));
                }
                check_len(self.len, host.len())?;
                if self.len == 0 {
                    return Ok(());
                }
                check(unsafe {
                    hipMemcpy(
                        host.as_mut_ptr() as *mut c_void,
                        self.ptr as *const c_void,
                        self.len * std::mem::size_of::<$elem>(),
                        HIP_MEMCPY_DEVICE_TO_HOST,
                    )
                })
            }
        }

        impl Drop for $name {
            fn drop(&mut self) {
                // Return the block to the caching allocator bucket
                // (or hipFree when MOREL_FLOW_NO_CACHE=1).
                free_bytes(
                    self.ptr as *mut c_void,
                    self.capacity,
                    self.len * std::mem::size_of::<$elem>(),
                );
            }
        }

        // SAFETY: plain device allocation; moving between threads is fine
        // as long as launches on it are externally synchronized, which is
        // the caller's contract for every function below.
        unsafe impl Send for $name {}
    };
}

device_buffer!(DeviceBuffer, f32, "Owned device allocation of f32 elements.");
device_buffer!(
    DeviceBufferU16,
    u16,
    "Owned device allocation of u16 elements (bf16 bits)."
);
device_buffer!(
    DeviceBufferU32,
    u32,
    "Owned device allocation of u32 elements (embedding ids)."
);

impl DeviceBufferU16 {
    /// Upload bf16 values (bit-identical to the u16 storage).
    pub fn from_host_bf16(host: &[Bf16]) -> Result<Self> {
        // SAFETY: Bf16 is #[repr(transparent)] over u16.
        let bits: &[u16] =
            unsafe { std::slice::from_raw_parts(host.as_ptr() as *const u16, host.len()) };
        Self::from_host(bits)
    }

    pub fn copy_from_host_bf16(&self, host: &[Bf16]) -> Result<()> {
        let bits: &[u16] =
            unsafe { std::slice::from_raw_parts(host.as_ptr() as *const u16, host.len()) };
        self.copy_from_host(bits)
    }

    pub fn copy_to_host_bf16(&self, host: &mut [Bf16]) -> Result<()> {
        let bits: &mut [u16] = unsafe {
            std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u16, host.len())
        };
        self.copy_to_host(bits)
    }
}

// --- pinned (page-locked) host memory ---------------------------------------
//
// Signature provenance: `hipHostMalloc(ptr, size, flags)` /
// `hipHostFree(ptr)` are already declared in the FFI block above
// and used by the capture-descriptor staging ring (flags=0); this
// section only exposes them as a general API, exactly the shape
// `data::PinnedStaging` documents as requested. No new FFI
// signatures are introduced. Pinned memory is what makes
// `hipMemcpyAsync` H2D actually asynchronous (pageable async
// copies stage through a driver buffer and can block), so the ids
// pre-upload path can overlap the next micro-batch's upload with
// compute instead of synchronizing per batch.
//
// Switch: `MOREL_FLOW_PINNED` (default on; `0|false|off|no`
// disables). Disabled means `PinnedBufferU32::new` errors
// explicitly — callers who want the pageable path use
// `data::PageableStaging` / `DeviceBufferU32::copy_from_host`
// by name, never a silent downgrade. An unparseable value panics
// at first use rather than guessing. NOTE: not yet run on GPU;
// the stub verifies plumbing only.

/// Whether pinned-memory allocation is enabled
/// (`MOREL_FLOW_PINNED`, default on).
pub fn pinned_memory_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("MOREL_FLOW_PINNED") {
        Ok(v) => parse_env_bool(&v).unwrap_or_else(|| {
            panic!("MOREL_FLOW_PINNED={v:?} is not on/off (1|true|on|yes|0|false|off|no)")
        }),
        Err(_) => true,
    })
}

/// Owned pinned host allocation of `u32` elements (token ids /
/// targets staging). Freed with `hipHostFree` on drop; drop must
/// not race an in-flight async copy reading it (stream-order the
/// copy's completion first — see `PinnedIdsUploader::wait`).
pub struct PinnedBufferU32 {
    ptr: *mut u32,
    len: usize,
}

impl PinnedBufferU32 {
    /// Allocate `len` pinned elements (uninitialized). `len == 0`
    /// is a valid empty allocation. Errors explicitly when pinned
    /// memory is disabled via `MOREL_FLOW_PINNED=0`, during HIP
    /// Graph capture (hipHostMalloc is illegal inside), or when
    /// HIP refuses the allocation.
    pub fn new(len: usize) -> Result<Self> {
        if len == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                len: 0,
            });
        }
        if !pinned_memory_enabled() {
            return Err(Error::InvalidArgument(
                "pinned memory disabled by MOREL_FLOW_PINNED=0; use the \
                 pageable staging path explicitly"
                    .into(),
            ));
        }
        if capture_active() {
            return Err(Error::InvalidArgument(
                "hipHostMalloc during HIP Graph capture; preallocate \
                 pinned staging before capturing"
                    .into(),
            ));
        }
        let bytes = len.checked_mul(std::mem::size_of::<u32>()).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "pinned buffer of {len} elements overflows byte size"
            ))
        })?;
        let mut raw: *mut c_void = ptr::null_mut();
        check(unsafe { hipHostMalloc(&mut raw, bytes, 0) })?;
        if raw.is_null() {
            return Err(Error::InvalidArgument(
                "hipHostMalloc returned null with success status".into(),
            ));
        }
        Ok(Self {
            ptr: raw as *mut u32,
            len,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u32] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: ptr is a live hipHostMalloc allocation of
            // len u32s owned by self.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u32] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: as as_slice; &mut self excludes other access.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    /// Grow (never shrink) to at least `len` elements, preserving
    /// nothing (staging contents are rewritten wholesale). The
    /// address may change on growth; same-shape reuse keeps it
    /// stable, which is the graph/warmup contract.
    pub fn ensure_capacity(&mut self, len: usize) -> Result<()> {
        if len <= self.len {
            return Ok(());
        }
        *self = Self::new(len)?;
        Ok(())
    }
}

impl Drop for PinnedBufferU32 {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = hipHostFree(self.ptr as *mut c_void);
            }
        }
    }
}

// SAFETY: plain host allocation; moving between threads is fine as
// long as async copies reading it are stream-ordered by the caller.
unsafe impl Send for PinnedBufferU32 {}

/// The pinned implementation of the data path's staging seam:
/// swap for `data::PageableStaging` where a `PinnedStaging` is
/// accepted. `stage` grows the pinned allocation on shape change
/// and reuses it (stable address) for same-shape batches.
impl crate::data::PinnedStaging for PinnedBufferU32 {
    fn stage(&mut self, ids: &[u32]) -> Result<&[u32]> {
        self.ensure_capacity(ids.len())?;
        self.as_mut_slice()[..ids.len()].copy_from_slice(ids);
        Ok(&self.as_slice()[..ids.len()])
    }

    fn is_pinned(&self) -> bool {
        true
    }
}

impl DeviceBufferU32 {
    /// Async H2D copy from pinned staging on `stream`
    /// (`hipMemcpyAsync`). The copy is stream-ordered: kernels on
    /// the same stream see the new ids; kernels on another stream
    /// need the caller to synchronize/order first. The pinned
    /// buffer must not be rewritten or dropped until the copy
    /// completes on its stream. Errors during graph capture: ids
    /// updates belong outside the captured region (the graph
    /// replays against the persistent device buffer).
    pub fn copy_from_pinned_async(&self, src: &PinnedBufferU32, stream: &Stream) -> Result<()> {
        if capture_active() {
            return Err(Error::InvalidArgument(
                "pinned H2D copy during HIP Graph capture; update ids \
                 outside the captured region"
                    .into(),
            ));
        }
        check_len(self.len(), src.len())?;
        if self.len() == 0 {
            return Ok(());
        }
        check(unsafe {
            hipMemcpyAsync(
                self.as_ptr() as *mut c_void,
                src.as_slice().as_ptr() as *const c_void,
                self.len() * std::mem::size_of::<u32>(),
                HIP_MEMCPY_HOST_TO_DEVICE,
                stream.ptr,
            )
        })
    }
}

impl DeviceBufferU32 {
    /// Async H2D from pinned staging on the *current* stream:
    /// stream-ordered with compute launched before/after it on
    /// this thread, host returns immediately. This is the
    /// Trainer double-buffer path (`PreuploadedIds` pinned
    /// staging): upload of micro-batch N+1 is enqueued before
    /// compute of N is waited on, without a cross-stream event
    /// (none is bound yet — the copy itself serializes on the
    /// compute stream, the saving is the removed host sync).
    /// The pinned buffer must not be rewritten until the copy
    /// has completed; the Trainer's per-micro-batch `loss.item()`
    /// sync is that guarantee for slot reuse.
    pub fn copy_from_pinned_async_current(&self, src: &PinnedBufferU32) -> Result<()> {
        if capture_active() {
            return Err(Error::InvalidArgument(
                "pinned H2D copy during HIP Graph capture; update ids \
                 outside the captured region"
                    .into(),
            ));
        }
        check_len(self.len(), src.len())?;
        if self.len() == 0 {
            return Ok(());
        }
        check(unsafe {
            hipMemcpyAsync(
                self.as_ptr() as *mut c_void,
                src.as_slice().as_ptr() as *const c_void,
                self.len() * std::mem::size_of::<u32>(),
                HIP_MEMCPY_HOST_TO_DEVICE,
                current_stream_ptr(),
            )
        })
    }
}

/// Handle from [`PinnedIdsUploader`]: slot + stable device pointers.
#[derive(Clone, Copy, Debug)]
pub struct PinnedIdsHandle {
    pub slot: usize,
    pub ids: *const u32,
    pub targets: *const u32,
    pub len: usize,
}

struct PinnedSlot {
    ids_dev: DeviceBufferU32,
    targets_dev: DeviceBufferU32,
    ids_pin: PinnedBufferU32,
    targets_pin: PinnedBufferU32,
}

/// Double-buffered ids pre-uploader over pinned staging + async
/// H2D: the pinned counterpart of `data::RocmIdsUploader` (which
/// copies synchronously from pageable memory), implementing the
/// same `data::IdsUploader` trait so `data::DoubleBufferUploader`
/// and a `PrefetchSampler`-fed loop can consume it unchanged:
/// sample a batch, `preupload_next(x, y)`, compute on the handle.
///
/// Ordering contract: uploads run on this uploader's own stream.
/// Compute launched on that same stream (make it current via
/// [`PinnedIdsUploader::stream`]) is automatically ordered after
/// the upload; compute on any other stream must call
/// [`PinnedIdsUploader::wait`] (or otherwise order) first.
/// Rewriting a slot whose previous upload may still be in flight
/// is the caller's synchronization responsibility, exactly as
/// with `DoubleBufferUploader` slot alternation: with two slots,
/// slot s is rewritten only after slot 1-s was consumed, and
/// `wait` before reuse is the conservative pattern.
pub struct PinnedIdsUploader {
    slots: [Option<PinnedSlot>; 2],
    stream: Stream,
}

impl PinnedIdsUploader {
    pub fn new() -> Result<Self> {
        Ok(PinnedIdsUploader {
            slots: [None, None],
            stream: Stream::new()?,
        })
    }

    /// The upload stream (make current for compute that should be
    /// ordered after uploads without an explicit wait).
    pub fn stream(&self) -> &Stream {
        &self.stream
    }

    /// Block until all queued uploads complete.
    pub fn wait(&self) -> Result<()> {
        self.stream.synchronize()
    }

    /// The persistent device buffers of a slot, for compute-side
    /// consumers that take `&DeviceBufferU32`.
    pub fn slot_buffers(&self, slot: usize) -> Option<(&DeviceBufferU32, &DeviceBufferU32)> {
        self.slots[slot % 2]
            .as_ref()
            .map(|s| (&s.ids_dev, &s.targets_dev))
    }

    /// Whether the staging memory is actually pinned (always true
    /// for this uploader; construction of a slot errors explicitly
    /// when `MOREL_FLOW_PINNED=0` instead of downgrading).
    pub fn is_pinned(&self) -> bool {
        true
    }
}

impl crate::data::IdsUploader for PinnedIdsUploader {
    type Handle = PinnedIdsHandle;

    fn preupload(&mut self, slot: usize, x: &[usize], y: &[usize]) -> Result<PinnedIdsHandle> {
        if x.len() != y.len() {
            return Err(Error::InvalidArgument(format!(
                "preupload: x len {} != y len {}",
                x.len(),
                y.len()
            )));
        }
        if capture_active() {
            return Err(Error::InvalidArgument(
                "ids pre-upload during HIP Graph capture; update ids \
                 outside the captured region"
                    .into(),
            ));
        }
        let slot = slot % 2;
        let len = x.len();
        // (Re)allocate only on shape change; same-shape uploads
        // reuse the slot so device (and pinned) addresses stay
        // stable across micro-batches.
        let needs_alloc = match &self.slots[slot] {
            Some(s) => s.ids_dev.len() != len,
            None => true,
        };
        if needs_alloc {
            self.slots[slot] = Some(PinnedSlot {
                ids_dev: DeviceBufferU32::new(len)?,
                targets_dev: DeviceBufferU32::new(len)?,
                ids_pin: PinnedBufferU32::new(len)?,
                targets_pin: PinnedBufferU32::new(len)?,
            });
        }
        let s = self.slots[slot].as_mut().expect("slot allocated");
        for (dst, &id) in s.ids_pin.as_mut_slice().iter_mut().zip(x) {
            *dst = u32::try_from(id).map_err(|_| {
                Error::InvalidArgument(format!("token id {id} does not fit u32"))
            })?;
        }
        for (dst, &id) in s.targets_pin.as_mut_slice().iter_mut().zip(y) {
            *dst = u32::try_from(id).map_err(|_| {
                Error::InvalidArgument(format!("token id {id} does not fit u32"))
            })?;
        }
        s.ids_dev.copy_from_pinned_async(&s.ids_pin, &self.stream)?;
        s.targets_dev
            .copy_from_pinned_async(&s.targets_pin, &self.stream)?;
        Ok(PinnedIdsHandle {
            slot,
            ids: s.ids_dev.as_ptr(),
            targets: s.targets_dev.as_ptr(),
            len,
        })
    }
}

/// Block until all work on the current device finishes.
pub fn synchronize() -> Result<()> {
    check(unsafe { hipDeviceSynchronize() })
}

// --- streams + HIP Graph capture ---------------------------------------------
//
// Every kernel launch in this module goes to the *current stream*
// (thread-local; default = the legacy default stream, null). This is
// the stream plumbing HIP Graph capture of a training step needs:
// run the step on a capture stream and replay the graph, replacing
// thousands of host launches per step with one graph launch.
//
// Capture requirements and where we stand (30k path):
// - Stable buffer addresses across replays: persistent tensor
//   storage covers parameters/grads/saved tensors, and the caching
//   allocator (above) reuses intermediate blocks at the same
//   addresses when the allocation sequence repeats. During capture
//   the allocator is cache-only and fails loudly on a miss, so a
//   captured step can never contain a hipMalloc. Warm up one
//   identical step before capturing.
// - No host synchronization/downloads inside the captured region:
//   DeviceBuffer host copies check the capture flag and error
//   explicitly; `.item()`/`.data()` syncs must stay outside.
//   Remaining blocker for a *whole* training step: embedding ids /
//   CE targets are still uploaded per call from host slices
//   (functional::embedding / cross_entropy) — pre-upload them into
//   persistent buffers and copy device-to-device inside the capture
//   (copy_from_device is async/current-stream and capture-legal),
//   or capture fwd+bwd+clip+optimizer with ids/targets already
//   resident. The matrix GEMM arch check is cached after first use,
//   so it no longer calls hipGetDeviceProperties per launch.
// - Shapes/launch configs fixed across replays (true for a fixed
//   batch/seq training step); grad clip and AdamW are pure device
//   launches on the current stream and capture as-is (clip's norm
//   readback for logging must stay outside).
//
// Nothing here claims a captured training step has run on GPU yet;
// examples/rocm_bench.rs carries a capture/replay alignment check
// for a small op chain, and the training-step capture is verified
// by comparing loss/grads of a replayed step vs an uncaptured one.

thread_local! {
    static CURRENT_STREAM: std::cell::Cell<*mut c_void> =
        const { std::cell::Cell::new(ptr::null_mut()) };
}

fn current_stream_ptr() -> *mut c_void {
    CURRENT_STREAM.with(|s| s.get())
}

/// An owned HIP stream. Launches from this module go to the current
/// stream; use [`Stream::make_current`] (RAII guard) to redirect.
pub struct Stream {
    ptr: *mut c_void,
}

impl Stream {
    pub fn new() -> Result<Stream> {
        let mut raw: *mut c_void = ptr::null_mut();
        check(unsafe { hipStreamCreate(&mut raw) })?;
        Ok(Stream { ptr: raw })
    }

    /// Make this the current stream for launches on this thread
    /// until the returned guard drops (restores the previous one).
    pub fn make_current(&self) -> CurrentStreamGuard {
        let prev = CURRENT_STREAM.with(|s| s.replace(self.ptr));
        CurrentStreamGuard { prev }
    }

    pub fn synchronize(&self) -> Result<()> {
        check(unsafe { hipStreamSynchronize(self.ptr) })
    }

    /// Begin graph capture on this stream (global capture mode).
    /// Everything launched on the current stream until
    /// [`Stream::end_capture`] is recorded, not executed. See the
    /// module notes above for the address-stability requirements —
    /// capturing allocations/host syncs will fail at capture or
    /// replay time, loudly, from HIP.
    pub fn begin_capture(&self) -> Result<()> {
        set_capturing(true)?;
        // hipStreamCaptureModeGlobal = 0.
        let result = check(unsafe { hipStreamBeginCapture(self.ptr, 0) });
        if result.is_err() {
            let _ = set_capturing(false);
        }
        result
    }

    /// End capture and instantiate the graph for replay.
    pub fn end_capture(&self) -> Result<GraphExec> {
        let mut graph: *mut c_void = ptr::null_mut();
        let end_result = check(unsafe { hipStreamEndCapture(self.ptr, &mut graph) });
        // Capture is over either way; allocations may hipMalloc again.
        let _ = set_capturing(false);
        end_result?;
        let mut exec: *mut c_void = ptr::null_mut();
        let result = check(unsafe {
            hipGraphInstantiate(
                &mut exec,
                graph,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
            )
        });
        unsafe {
            let _ = hipGraphDestroy(graph);
        }
        result?;
        Ok(GraphExec { ptr: exec })
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = hipStreamDestroy(self.ptr);
            }
        }
    }
}

/// RAII guard restoring the previous current stream on drop.
pub struct CurrentStreamGuard {
    prev: *mut c_void,
}

impl Drop for CurrentStreamGuard {
    fn drop(&mut self) {
        CURRENT_STREAM.with(|s| s.set(self.prev));
    }
}

/// An instantiated HIP graph, replayable on any stream. Buffer
/// addresses captured in the graph must stay alive and unchanged
/// across replays (see notes above).
pub struct GraphExec {
    ptr: *mut c_void,
}

impl GraphExec {
    pub fn launch(&self, stream: &Stream) -> Result<()> {
        check(unsafe { hipGraphLaunch(self.ptr, stream.ptr) })
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = hipGraphExecDestroy(self.ptr);
            }
        }
    }
}

/// Validate a gridDim.y block count (HIP limit 65535).
fn check_grid_y(op: &str, blocks_y: usize) -> Result<()> {
    if blocks_y > 65535 {
        return Err(Error::NotImplemented(format!(
            "ROCm {op} gridDim.y {blocks_y} exceeds limit 65535"
        )));
    }
    Ok(())
}

fn dim_i32(name: &'static str, v: usize) -> Result<i32> {
    if v == 0 {
        return Err(Error::EmptyDimension { name });
    }
    i32::try_from(v).map_err(|_| Error::ShapeMismatch {
        expected: i32::MAX as usize,
        got: v,
    })
}

/// Rows/cols as i32 with rows allowed to be 0 (empty tensor): the
/// kernel launch is skipped / writes only dweight zeros.
fn check_rows_cols_allow_zero_rows(rows: usize, cols: usize) -> Result<(i32, i32)> {
    Ok((i32_of("rows", rows)?, dim_i32("cols", cols)?))
}

// --- f32 core --------------------------------------------------------------

/// Launch hand-written RMSNorm on device buffers.
/// Backward: [`rms_norm_backward`].
pub fn rms_norm(
    x: &DeviceBuffer,
    weight: &DeviceBuffer,
    out: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, x.len())?;
    check_len(rows * cols, out.len())?;
    check_len(cols, weight.len())?;
    check_eps(eps)?;
    check(unsafe {
        morel_flow_rms_norm_f32(
            x.as_ptr(),
            weight.as_ptr(),
            out.as_mut_ptr(),
            rows_i,
            cols_i,
            eps,
            current_stream_ptr(),
        )
    })
}

/// Launch fused residual-add + RMSNorm (one kernel). `residual` is updated
/// in place; `out` receives the normalized result.
/// Backward: [`fused_add_rms_norm_backward`] (takes the post-add
/// residual, so save it before it is overwritten again).
pub fn fused_add_rms_norm(
    x: &DeviceBuffer,
    residual: &mut DeviceBuffer,
    weight: &DeviceBuffer,
    out: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, x.len())?;
    check_len(rows * cols, residual.len())?;
    check_len(rows * cols, out.len())?;
    check_len(cols, weight.len())?;
    check_eps(eps)?;
    check(unsafe {
        morel_flow_fused_add_rms_norm_f32(
            x.as_ptr(),
            residual.as_mut_ptr(),
            weight.as_ptr(),
            out.as_mut_ptr(),
            rows_i,
            cols_i,
            eps,
            current_stream_ptr(),
        )
    })
}

/// Launch SwiGLU `silu(gate) * up` elementwise.
/// Backward: [`silu_mul_backward`].
pub fn silu_mul(gate: &DeviceBuffer, up: &DeviceBuffer, out: &mut DeviceBuffer) -> Result<()> {
    check_len(gate.len(), up.len())?;
    check_len(gate.len(), out.len())?;
    check(unsafe {
        morel_flow_silu_mul_f32(
            gate.as_ptr(),
            up.as_ptr(),
            out.as_mut_ptr(),
            gate.len() as i64,
            current_stream_ptr(),
        )
    })
}

/// Launch row-wise softmax.
/// Backward: [`softmax_backward`].
pub fn softmax_rows(
    x: &DeviceBuffer,
    out: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, x.len())?;
    check_len(rows * cols, out.len())?;
    check(unsafe {
        morel_flow_softmax_rows_f32(
            x.as_ptr(),
            out.as_mut_ptr(),
            rows_i,
            cols_i,
            current_stream_ptr(),
        )
    })
}

// --- bf16 (f32 accumulation) -----------------------------------------------

/// bf16 RMSNorm: bf16 in/out, f32 accumulation (see `cpu::rms_norm_bf16`).
/// Backward: not implemented (bf16 backward is future work).
pub fn rms_norm_bf16(
    x: &DeviceBufferU16,
    weight: &DeviceBufferU16,
    out: &mut DeviceBufferU16,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, x.len())?;
    check_len(rows * cols, out.len())?;
    check_len(cols, weight.len())?;
    check_eps(eps)?;
    check(unsafe {
        morel_flow_rms_norm_bf16(
            x.as_ptr(),
            weight.as_ptr(),
            out.as_mut_ptr(),
            rows_i,
            cols_i,
            eps,
            current_stream_ptr(),
        )
    })
}

/// bf16 fused residual-add + RMSNorm; `residual` updated in place with the
/// bf16-rounded sum (semantics in `cpu::fused_add_rms_norm_bf16`).
/// Backward: not implemented (bf16 backward is future work).
pub fn fused_add_rms_norm_bf16(
    x: &DeviceBufferU16,
    residual: &mut DeviceBufferU16,
    weight: &DeviceBufferU16,
    out: &mut DeviceBufferU16,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, x.len())?;
    check_len(rows * cols, residual.len())?;
    check_len(rows * cols, out.len())?;
    check_len(cols, weight.len())?;
    check_eps(eps)?;
    check(unsafe {
        morel_flow_fused_add_rms_norm_bf16(
            x.as_ptr(),
            residual.as_mut_ptr(),
            weight.as_ptr(),
            out.as_mut_ptr(),
            rows_i,
            cols_i,
            eps,
            current_stream_ptr(),
        )
    })
}

/// bf16 SwiGLU `silu(gate) * up`, f32 math, bf16 out.
/// Backward: not implemented (bf16 backward is future work).
pub fn silu_mul_bf16(
    gate: &DeviceBufferU16,
    up: &DeviceBufferU16,
    out: &mut DeviceBufferU16,
) -> Result<()> {
    check_len(gate.len(), up.len())?;
    check_len(gate.len(), out.len())?;
    check(unsafe {
        morel_flow_silu_mul_bf16(
            gate.as_ptr(),
            up.as_ptr(),
            out.as_mut_ptr(),
            gate.len() as i64,
            current_stream_ptr(),
        )
    })
}

// --- GEMM ------------------------------------------------------------------

/// Hand-written tiled GEMM: `out[m,n] = sum_k a[m,k] * b[k,n]`, or with
/// `trans_b` the `b` operand is `[n,k]` (Linear weight, `out = a @ b^T`).
/// Arbitrary m/n/k. (Matrix-core MFMA/WMMA is bf16-only: [`gemm_bf16`].)
/// Backward: dA = G @ B^T and dB = A^T @ G via [`gemm_f32_ex`]
/// (trans_b / trans_a), as the Tensor layer does.
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32(
    a: &DeviceBuffer,
    b: &DeviceBuffer,
    out: &mut DeviceBuffer,
    m: usize,
    n: usize,
    k: usize,
    trans_b: bool,
) -> Result<()> {
    let (m_i, n_i, k_i) = (dim_i32("m", m)?, dim_i32("n", n)?, dim_i32("k", k)?);
    check_len(m * k, a.len())?;
    check_len(k * n, b.len())?;
    check_len(m * n, out.len())?;
    check(unsafe {
        morel_flow_gemm_f32(
            a.as_ptr(),
            b.as_ptr(),
            out.as_mut_ptr(),
            m_i,
            n_i,
            k_i,
            trans_b as i32,
            current_stream_ptr(),
        )
    })
}

/// bf16-input GEMM with f32 accumulation and f32 output; same layout
/// contract as [`gemm_f32`]. Thin wrapper over [`gemm_bf16_ex`]
/// (single batch, no trans_a).
#[allow(clippy::too_many_arguments)]
pub fn gemm_bf16(
    a: &DeviceBufferU16,
    b: &DeviceBufferU16,
    out: &mut DeviceBuffer,
    m: usize,
    n: usize,
    k: usize,
    trans_b: bool,
) -> Result<()> {
    check_len(m * k, a.len())?;
    check_len(k * n, b.len())?;
    check_len(m * n, out.len())?;
    gemm_bf16_ex(a, b, out, m, n, k, false, trans_b, &[], &[], &[])
}

/// Flatten broadcast batch strides to a single per-batch element
/// stride for the matrix kernels, when the layout allows it: either
/// the operand broadcasts over the whole batch (stride 0), or its
/// strides are exactly `flat * prod(batch_shape[d+1..])` on every
/// dim with shape > 1 (the contiguous case, e.g. [B,H] batch with
/// strides [H*matrix, matrix] flattens to `matrix`). Returns None
/// for genuinely strided broadcast layouts, which take the tiled
/// path (correct, just not matrix-core).
fn flatten_batch_stride(batch_shape: &[usize], strides: &[usize]) -> Option<usize> {
    if batch_shape.is_empty() {
        return Some(0);
    }
    // Candidate flat stride from the last dim with shape > 1.
    let mut flat: Option<usize> = None;
    for d in (0..batch_shape.len()).rev() {
        if batch_shape[d] > 1 {
            let inner: usize = batch_shape[d + 1..].iter().product();
            if strides[d] % inner != 0 {
                return None;
            }
            flat = Some(strides[d] / inner);
            break;
        }
    }
    let flat = flat.unwrap_or(0);
    for d in 0..batch_shape.len() {
        if batch_shape[d] > 1 {
            let inner: usize = batch_shape[d + 1..].iter().product();
            if strides[d] != flat * inner {
                return None;
            }
        }
    }
    Some(flat)
}

/// bf16 GEMM with trans_a/trans_b and broadcast batch dims (batch
/// strides in elements, 0 = broadcast), f32 accumulation/output.
/// Dispatch: [`crate::gemm_select::select_gemm_ex`] on [`BUILD_ARCH`]
/// picks the hand-written WMMA (gfx1100) / MFMA (gfx942) matrix
/// kernel — with the block-tile config from
/// [`crate::gemm_select::select_gemm_config`], double-buffered LDS
/// panels and vectorized panel loads — for aligned, large-enough
/// shapes whose batch layout flattens to one stride per operand;
/// otherwise the shared-memory tiled bf16 GEMM (64x64 tile, 4x4
/// register micro-tile, double-buffered, coalesced trans loads).
/// trans_a is what lets the bf16 Linear backward compute
/// dW = G^T @ A without materializing a transposed grad copy, and
/// batched is what attention/delta GEMMs need to stay bf16.
/// If a matrix kernel returns [`MATRIX_ERR_UNSUPPORTED_ARCH`] (10001
/// — compiled for another arch family, or the runtime device does
/// not match), dispatch falls back to the tiled GEMM and logs it in
/// debug builds; any other nonzero code is a loud error and `out`
/// is not written by the failed call.
#[allow(clippy::too_many_arguments)]
pub fn gemm_bf16_ex(
    a: &DeviceBufferU16,
    b: &DeviceBufferU16,
    out: &mut DeviceBuffer,
    m: usize,
    n: usize,
    k: usize,
    trans_a: bool,
    trans_b: bool,
    batch_shape: &[usize],
    a_batch_strides: &[usize],
    b_batch_strides: &[usize],
) -> Result<()> {
    let (m_i, n_i, k_i) = (dim_i32("m", m)?, dim_i32("n", n)?, dim_i32("k", k)?);
    if batch_shape.len() > 4 {
        return Err(Error::NotImplemented(format!(
            "ROCm batched GEMM supports <= 4 batch dims, got {}",
            batch_shape.len()
        )));
    }
    let batch_numel: usize = batch_shape.iter().product();
    if batch_numel > 65535 {
        return Err(Error::NotImplemented(format!(
            "ROCm batched GEMM batch {batch_numel} exceeds gridDim.z limit 65535"
        )));
    }
    check_grid_y("gemm", m.div_ceil(64))?;
    check_len(batch_numel * m * n, out.len())?;
    let a_max = max_offset(batch_shape, a_batch_strides, 0) + m * k;
    if a_max > a.len() {
        return Err(Error::ShapeMismatch {
            expected: a.len(),
            got: a_max,
        });
    }
    let b_max = max_offset(batch_shape, b_batch_strides, 0) + k * n;
    if b_max > b.len() {
        return Err(Error::ShapeMismatch {
            expected: b.len(),
            got: b_max,
        });
    }
    let path = crate::gemm_select::select_gemm_ex(
        BUILD_ARCH,
        true,
        m,
        n,
        k,
        batch_numel.max(1),
    );
    if path != crate::gemm_select::GemmPath::Tiled {
        if let (Some(a_flat), Some(b_flat)) = (
            flatten_batch_stride(batch_shape, a_batch_strides),
            flatten_batch_stride(batch_shape, b_batch_strides),
        ) {
            let config_enum = crate::gemm_select::select_gemm_config(BUILD_ARCH, m, n, k);
            let config = config_enum.code();
            let batch_i = batch_numel.max(1) as i32;
            // Split-K (MOREL_FLOW_GEMM_SPLITK, default off): when
            // the output grid starves the device on a long-k shape
            // (dW), slice k across blocks into a partials workspace
            // and reduce deterministically. The workspace comes from
            // the caching allocator like every intermediate, so
            // steady-state steps reuse the block (and graph capture
            // sees the same allocation sequence after warmup).
            let grid_blocks = crate::gemm_select::gemm_grid_blocks(
                config_enum,
                m,
                n,
                batch_numel.max(1),
            );
            let split = crate::gemm_select::resolve_splitk(
                splitk_override(),
                grid_blocks,
                k,
            );
            let split = if batch_numel.max(1) * split > 65535 {
                1
            } else {
                split
            };
            let mut partials = if split > 1 {
                Some(DeviceBuffer::new(batch_numel.max(1) * split * m * n)?)
            } else {
                None
            };
            let out_ptr = match partials.as_mut() {
                Some(p) => p.as_mut_ptr(),
                None => out.as_mut_ptr(),
            };
            let code = launch_matrix_gemm_ex2(
                path,
                a,
                b,
                out_ptr,
                m_i,
                n_i,
                k_i,
                trans_a,
                trans_b,
                batch_i,
                a_flat,
                b_flat,
                config,
                split as i32,
                None,
                None,
                false,
            );
            let code = if code == HIP_SUCCESS && split > 1 {
                let partials = partials.as_ref().expect("split > 1 workspace");
                unsafe {
                    morel_flow_gemm_splitk_reduce(
                        partials.as_ptr(),
                        out.as_mut_ptr(),
                        batch_i,
                        (m * n) as i64,
                        split as i32,
                        current_stream_ptr(),
                    )
                }
            } else {
                code
            };
            match code {
                HIP_SUCCESS => return Ok(()),
                MATRIX_ERR_UNSUPPORTED_ARCH => {
                    #[cfg(debug_assertions)]
                    eprintln!(
                        "MoreLFlow gemm_bf16_ex: {path:?} kernel reports \
                         unsupported arch (build arch {BUILD_ARCH}, shape \
                         {m}x{n}x{k} batch {batch_numel}); falling back to \
                         tiled bf16 GEMM"
                    );
                }
                other => return Err(Error::Hip(other)),
            }
        }
    }
    let mut desc = GemmBatchDesc {
        batch_ndim: batch_shape.len() as i32,
        batch_shape: [1; 4],
        a_batch_strides: [0; 4],
        b_batch_strides: [0; 4],
    };
    for i in 0..batch_shape.len() {
        desc.batch_shape[i] = i32_of("batch", batch_shape[i])?;
        desc.a_batch_strides[i] = i32_of("a_batch_stride", a_batch_strides[i])?;
        desc.b_batch_strides[i] = i32_of("b_batch_stride", b_batch_strides[i])?;
    }
    check(unsafe {
        morel_flow_gemm_bf16_ex(
            a.as_ptr(),
            b.as_ptr(),
            out.as_mut_ptr(),
            m_i,
            n_i,
            k_i,
            trans_a as i32,
            trans_b as i32,
            desc,
            current_stream_ptr(),
        )
    })
}

/// `MOREL_FLOW_GEMM_SPLITK` override, read once per process
/// (dispatch calls selection per GEMM). Default off: split-K is an
/// on-card A/B until hardware numbers exist (`auto` = the
/// grid-starvation heuristic in `gemm_select::splitk_auto`, aimed
/// at the dW shapes; `2`..=`16` forces a factor, capped by k).
fn splitk_override() -> crate::gemm_select::SplitkOverride {
    static OVERRIDE: std::sync::OnceLock<crate::gemm_select::SplitkOverride> =
        std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| match std::env::var("MOREL_FLOW_GEMM_SPLITK") {
        Ok(v) => match crate::gemm_select::parse_splitk_env(&v) {
            Ok(o) => o,
            Err(msg) => {
                eprintln!("MoreLFlow: {msg}");
                crate::gemm_select::SplitkOverride::Off
            }
        },
        Err(_) => crate::gemm_select::SplitkOverride::Off,
    })
}

/// Launch a matrix GEMM via the *_ex2 entry (split-K + epilogue).
/// Returns the raw kernel code: HIP_SUCCESS, MATRIX_ERR_UNSUPPORTED_ARCH
/// (caller falls back), or another hipError_t.
#[allow(clippy::too_many_arguments)]
fn launch_matrix_gemm_ex2(
    path: crate::gemm_select::GemmPath,
    a: &DeviceBufferU16,
    b: &DeviceBufferU16,
    out_ptr: *mut f32,
    m_i: i32,
    n_i: i32,
    k_i: i32,
    trans_a: bool,
    trans_b: bool,
    batch_i: i32,
    a_flat: usize,
    b_flat: usize,
    config: i32,
    split: i32,
    residual: Option<&DeviceBuffer>,
    bias: Option<&DeviceBuffer>,
    out_bf16: bool,
) -> HipError {
    let residual_ptr = residual.map_or(ptr::null(), |r| r.as_ptr());
    let bias_ptr = bias.map_or(ptr::null(), |r| r.as_ptr());
    unsafe {
        match path {
            crate::gemm_select::GemmPath::Mfma => morel_flow_gemm_mfma_bf16_ex2(
                a.as_ptr(),
                b.as_ptr(),
                out_ptr,
                m_i,
                n_i,
                k_i,
                trans_a as i32,
                trans_b as i32,
                batch_i,
                a_flat as i64,
                b_flat as i64,
                config,
                split,
                residual_ptr,
                bias_ptr,
                out_bf16 as i32,
                current_stream_ptr(),
            ),
            crate::gemm_select::GemmPath::Wmma => morel_flow_gemm_wmma_bf16_ex2(
                a.as_ptr(),
                b.as_ptr(),
                out_ptr,
                m_i,
                n_i,
                k_i,
                trans_a as i32,
                trans_b as i32,
                batch_i,
                a_flat as i64,
                b_flat as i64,
                config,
                split,
                residual_ptr,
                bias_ptr,
                out_bf16 as i32,
                current_stream_ptr(),
            ),
            crate::gemm_select::GemmPath::Tiled => unreachable!(),
        }
    }
}

/// bf16 GEMM with fused epilogue: `out = a @ b^T (+ residual) (+ bias)`
/// (trans_b selects the Linear weight layout; single batch, no
/// trans_a — the Linear-forward shape). On the matrix path the
/// residual/bias add happens in the GEMM store, saving a full
/// read+write pass over the [m, n] stream; otherwise dispatch falls
/// back to plain GEMM + elementwise/broadcast adds (same values,
/// more traffic). Split-K never applies here (the epilogue would
/// be added once per slice; the HIP entry rejects that combination
/// loudly).
#[allow(clippy::too_many_arguments)]
pub fn gemm_bf16_epilogue(
    a: &DeviceBufferU16,
    b: &DeviceBufferU16,
    out: &mut DeviceBuffer,
    m: usize,
    n: usize,
    k: usize,
    trans_b: bool,
    residual: Option<&DeviceBuffer>,
    bias: Option<&DeviceBuffer>,
) -> Result<()> {
    check_len(m * k, a.len())?;
    check_len(k * n, b.len())?;
    check_len(m * n, out.len())?;
    if let Some(r) = residual {
        check_len(m * n, r.len())?;
    }
    if let Some(bias) = bias {
        check_len(n, bias.len())?;
    }
    let path = crate::gemm_select::select_gemm_ex(BUILD_ARCH, true, m, n, k, 1);
    if path != crate::gemm_select::GemmPath::Tiled {
        let config = crate::gemm_select::select_gemm_config(BUILD_ARCH, m, n, k).code();
        let code = launch_matrix_gemm_ex2(
            path,
            a,
            b,
            out.as_mut_ptr(),
            dim_i32("m", m)?,
            dim_i32("n", n)?,
            dim_i32("k", k)?,
            false,
            trans_b,
            1,
            0,
            0,
            config,
            1,
            residual,
            bias,
            false,
        );
        match code {
            HIP_SUCCESS => return Ok(()),
            MATRIX_ERR_UNSUPPORTED_ARCH => {}
            other => return Err(Error::Hip(other)),
        }
    }
    gemm_bf16_ex(a, b, out, m, n, k, false, trans_b, &[], &[], &[])?;
    if let Some(r) = residual {
        // In-place elementwise add: same index read/write, safe.
        let out_ptr = out.as_mut_ptr();
        check(unsafe {
            morel_flow_add_f32(
                out_ptr,
                r.as_ptr(),
                out_ptr,
                (m * n) as i64,
                current_stream_ptr(),
            )
        })?;
    }
    if let Some(bias) = bias {
        // In-place broadcast add via a non-owning view (the kernel
        // reads and writes the same index per element).
        let out_view = unsafe { out.view(0, m * n) };
        broadcast_binary(BIN_ADD, &out_view, bias, out, &[m, n], &[n, 1], &[0, 1])?;
    }
    Ok(())
}

/// [`gemm_bf16_epilogue`] writing bf16 output: halves the epilogue
/// write traffic and removes the separate f32->bf16 cast before
/// the next GEMM (e.g. head logits feeding fused CE, or gate_up
/// feeding split-SwiGLU). Fallback is f32 epilogue into a temporary
/// plus the cast kernel.
#[allow(clippy::too_many_arguments)]
pub fn gemm_bf16_epilogue_bf16_out(
    a: &DeviceBufferU16,
    b: &DeviceBufferU16,
    out: &mut DeviceBufferU16,
    m: usize,
    n: usize,
    k: usize,
    trans_b: bool,
    residual: Option<&DeviceBuffer>,
    bias: Option<&DeviceBuffer>,
) -> Result<()> {
    check_len(m * k, a.len())?;
    check_len(k * n, b.len())?;
    check_len(m * n, out.len())?;
    if let Some(r) = residual {
        check_len(m * n, r.len())?;
    }
    if let Some(bias) = bias {
        check_len(n, bias.len())?;
    }
    let path = crate::gemm_select::select_gemm_ex(BUILD_ARCH, true, m, n, k, 1);
    if path != crate::gemm_select::GemmPath::Tiled {
        let config = crate::gemm_select::select_gemm_config(BUILD_ARCH, m, n, k).code();
        let code = launch_matrix_gemm_ex2(
            path,
            a,
            b,
            out.as_mut_ptr() as *mut f32,
            dim_i32("m", m)?,
            dim_i32("n", n)?,
            dim_i32("k", k)?,
            false,
            trans_b,
            1,
            0,
            0,
            config,
            1,
            residual,
            bias,
            true,
        );
        match code {
            HIP_SUCCESS => return Ok(()),
            MATRIX_ERR_UNSUPPORTED_ARCH => {}
            other => return Err(Error::Hip(other)),
        }
    }
    let mut tmp = DeviceBuffer::new(m * n)?;
    gemm_bf16_epilogue(a, b, &mut tmp, m, n, k, trans_b, residual, bias)?;
    cast_f32_to_bf16(&tmp, out)
}

/// Fused AdamW step on device buffers (hand-written HIP, f32):
/// decoupled weight decay first, bias-corrected moments, eps outside
/// the square root — exactly `optim::AdamW` / `adamw_ref` semantics.
/// `bias_correction{1,2}` are precomputed by the host
/// (`adamw_ref::bias_corrections`) for the 1-based step. All four
/// buffers must have the same length; `param`, `exp_avg` and
/// `exp_avg_sq` are updated in place (written through the shared
/// buffer handle, like `fill_zero`/`copy_from_host`; the caller owns
/// synchronization, as for every launch here). A grad-less parameter
/// must not be passed at all (the optimizer skips it, decay included).
#[allow(clippy::too_many_arguments)]
pub fn adamw_f32(
    param: &DeviceBuffer,
    grad: &DeviceBuffer,
    exp_avg: &DeviceBuffer,
    exp_avg_sq: &DeviceBuffer,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    bias_correction1: f32,
    bias_correction2: f32,
) -> Result<()> {
    let n = param.len();
    check_len(n, grad.len())?;
    check_len(n, exp_avg.len())?;
    check_len(n, exp_avg_sq.len())?;
    if n == 0 {
        return Ok(());
    }
    check(unsafe {
        morel_flow_adamw_f32(
            param.as_ptr() as *mut f32,
            grad.as_ptr(),
            exp_avg.as_ptr() as *mut f32,
            exp_avg_sq.as_ptr() as *mut f32,
            n as i64,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            bias_correction1,
            bias_correction2,
            current_stream_ptr(),
        )
    })
}

// --- embedding / RoPE ------------------------------------------------------

/// Embedding lookup `out[r,:] = table[ids[r],:]`; `table` is
/// `[vocab, dim]`, `out` is `[ids.len(), dim]`. Ids must be `< vocab`
/// (checked on host only for shape; the kernel gathers unchecked).
/// Backward: [`embedding_backward`] (scatter-add).
pub fn embedding(
    table: &DeviceBuffer,
    ids: &DeviceBufferU32,
    out: &mut DeviceBuffer,
    vocab: usize,
    dim: usize,
) -> Result<()> {
    let rows_i = i32_of("rows", ids.len())?;
    let dim_i = dim_i32("dim", dim)?;
    let _ = dim_i32("vocab", vocab)?;
    check_len(vocab * dim, table.len())?;
    check_len(ids.len() * dim, out.len())?;
    if ids.is_empty() {
        return Ok(());
    }
    check(unsafe {
        morel_flow_embedding_f32(
            table.as_ptr(),
            ids.as_ptr(),
            out.as_mut_ptr(),
            rows_i,
            dim_i,
            current_stream_ptr(),
        )
    })
}

/// RoPE in place, even/odd pairing (model.py `TransformerBlock`).
/// `x` is `[rows, head_dim]`, rows flattening `[B, T, H]`; position of a
/// row is `pos_offset + (row / heads) % seq_len`, with `seq_len == 1`
/// meaning every row is at `pos_offset` (KV-cache decode). `head_dim`
/// must be even. See `cpu::rope` for the exact formula.
/// Backward: [`rope_ex`] with `sign = -1` (inverse rotation).
pub fn rope(
    x: &mut DeviceBuffer,
    rows: usize,
    heads: usize,
    seq_len: usize,
    head_dim: usize,
    pos_offset: usize,
) -> Result<()> {
    let rows_i = i32_of("rows", rows)?;
    let heads_i = dim_i32("heads", heads)?;
    let seq_i = dim_i32("seq_len", seq_len)?;
    let dh_i = dim_i32("head_dim", head_dim)?;
    let pos_i = i32::try_from(pos_offset).map_err(|_| Error::ShapeMismatch {
        expected: i32::MAX as usize,
        got: pos_offset,
    })?;
    if head_dim % 2 != 0 {
        return Err(Error::ShapeMismatch {
            expected: head_dim + 1,
            got: head_dim,
        });
    }
    if seq_len > 1 && rows % (heads * seq_len) != 0 {
        return Err(Error::ShapeMismatch {
            expected: heads * seq_len,
            got: rows,
        });
    }
    check_len(rows * head_dim, x.len())?;
    check(unsafe {
        morel_flow_rope_f32(
            x.as_mut_ptr(),
            rows_i,
            heads_i,
            seq_i,
            dh_i,
            pos_i,
            current_stream_ptr(),
        )
    })
}

// --- elementwise / permute -------------------------------------------------

/// Elementwise `out = a + b`. Backward: identity (see
/// [`broadcast_binary_backward`] for the framework form).
pub fn add(a: &DeviceBuffer, b: &DeviceBuffer, out: &mut DeviceBuffer) -> Result<()> {
    check_len(a.len(), b.len())?;
    check_len(a.len(), out.len())?;
    check(unsafe {
        morel_flow_add_f32(
            a.as_ptr(),
            b.as_ptr(),
            out.as_mut_ptr(),
            a.len() as i64,
            current_stream_ptr(),
        )
    })
}

/// Elementwise `out = a * b`. Backward: see
/// [`broadcast_binary_backward`].
pub fn mul(a: &DeviceBuffer, b: &DeviceBuffer, out: &mut DeviceBuffer) -> Result<()> {
    check_len(a.len(), b.len())?;
    check_len(a.len(), out.len())?;
    check(unsafe {
        morel_flow_mul_f32(
            a.as_ptr(),
            b.as_ptr(),
            out.as_mut_ptr(),
            a.len() as i64,
            current_stream_ptr(),
        )
    })
}

/// Elementwise `out = tanh(x)`. Backward: [`unary_backward`].
pub fn tanh(x: &DeviceBuffer, out: &mut DeviceBuffer) -> Result<()> {
    check_len(x.len(), out.len())?;
    check(unsafe {
        morel_flow_tanh_f32(x.as_ptr(), out.as_mut_ptr(), x.len() as i64, current_stream_ptr())
    })
}

/// Elementwise `out = sigmoid(x)`. Backward: [`unary_backward`].
pub fn sigmoid(x: &DeviceBuffer, out: &mut DeviceBuffer) -> Result<()> {
    check_len(x.len(), out.len())?;
    check(unsafe {
        morel_flow_sigmoid_f32(x.as_ptr(), out.as_mut_ptr(), x.len() as i64, current_stream_ptr())
    })
}

/// Generic strided copy / permute materialization, ndim <= 4: `out` is
/// contiguous with `shape`, source offset `sum(coord_d * strides[d])`
/// (strides in elements). See `cpu::permute_copy`.
/// Backward: the inverse permute, via [`strided_copy`].
pub fn permute_copy(
    x: &DeviceBuffer,
    out: &mut DeviceBuffer,
    shape: &[usize],
    strides: &[usize],
) -> Result<()> {
    if shape.is_empty() || shape.len() > 4 || shape.len() != strides.len() {
        return Err(Error::ShapeMismatch {
            expected: shape.len(),
            got: strides.len(),
        });
    }
    let total: usize = shape.iter().product();
    check_len(total, out.len())?;
    let max_off: usize = shape
        .iter()
        .zip(strides)
        .map(|(&s, &st)| if s == 0 { 0 } else { (s - 1) * st })
        .sum();
    if total > 0 && max_off >= x.len() {
        return Err(Error::ShapeMismatch {
            expected: x.len(),
            got: max_off + 1,
        });
    }
    // Pad to 4D with shape 1 / stride 0 on the right; the kernel's
    // coordinate decomposition then yields 0 for padded dims.
    let mut s = [1i32; 4];
    let mut t = [0i32; 4];
    for d in 0..shape.len() {
        s[d] = i32::try_from(shape[d]).map_err(|_| Error::ShapeMismatch {
            expected: i32::MAX as usize,
            got: shape[d],
        })?;
        t[d] = i32::try_from(strides[d]).map_err(|_| Error::ShapeMismatch {
            expected: i32::MAX as usize,
            got: strides[d],
        })?;
        if s[d] == 0 {
            return Err(Error::EmptyDimension { name: "shape" });
        }
    }
    check(unsafe {
        morel_flow_permute_copy_f32(
            x.as_ptr(),
            out.as_mut_ptr(),
            total as i64,
            shape.len() as i32,
            s[0],
            s[1],
            s[2],
            s[3],
            t[0],
            t[1],
            t[2],
            t[3],
            current_stream_ptr(),
        )
    })
}

// --- attention / delta rule ------------------------------------------------

/// Causal attention, naive online-softmax kernel: `q`/`k`/`v`/`out` are
/// `[b, h, t, dh]`, scores multiplied by `scale`, `dh <= 256`.
/// FlashAttention-style tiling is future work.
/// Backward: not implemented for this fused kernel (forward only);
/// the Tensor layer differentiates SDPA through its composed
/// matmul/softmax form and uses this kernel only under `no_grad`.
#[allow(clippy::too_many_arguments)]
pub fn attention_causal(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    b: usize,
    h: usize,
    t: usize,
    dh: usize,
    scale: f32,
) -> Result<()> {
    let (b_i, h_i, t_i, dh_i) = (
        dim_i32("b", b)?,
        dim_i32("h", h)?,
        dim_i32("t", t)?,
        dim_i32("dh", dh)?,
    );
    if dh > 256 {
        return Err(Error::ShapeMismatch {
            expected: 256,
            got: dh,
        });
    }
    let _ = dim_i32("b*h*t", b * h * t)?; // grid size must fit i32
    let total = b * h * t * dh;
    check_len(total, q.len())?;
    check_len(total, k.len())?;
    check_len(total, v.len())?;
    check_len(total, out.len())?;
    check(unsafe {
        morel_flow_attention_causal_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            out.as_mut_ptr(),
            b_i,
            h_i,
            t_i,
            dh_i,
            scale,
            current_stream_ptr(),
        )
    })
}

/// Delta-rule recurrence over a whole sequence (MoreL Flash memory):
/// `q`/`k`/`v`/`out` are `[b, h, t, dh]`, `alpha`/`beta` are `[b, h, t]`,
/// `dh <= 64`. Per step: `u = normalize(k)`, `e = v - alpha*(S^T u)`,
/// `S = alpha*S + beta*u e^T`, `o = S^T q` (read-after-write). See
/// `cpu::delta_step` for the exact semantics and the ~1e-4-relative
/// difference vs model.py's chunkwise form (1.0001 diagonal fudge).
///
/// `state` is `[b, h, dh, dh]`: pass `Some` to start from it and receive
/// the final state back (chunked continuation / decode), or `None` for a
/// zero initial state with no writeback.
/// Backward: not implemented for this recurrent kernel (forward
/// only; the recurrent backward is the hard one and is explicitly
/// future work). The Tensor layer differentiates the chunkwise
/// delta form instead, which is the model's actual forward.
#[allow(clippy::too_many_arguments)]
pub fn delta_recurrent(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    alpha: &DeviceBuffer,
    beta: &DeviceBuffer,
    out: &mut DeviceBuffer,
    state: Option<&mut DeviceBuffer>,
    b: usize,
    h: usize,
    t: usize,
    dh: usize,
) -> Result<()> {
    let (b_i, h_i, t_i, dh_i) = (
        dim_i32("b", b)?,
        dim_i32("h", h)?,
        dim_i32("t", t)?,
        dim_i32("dh", dh)?,
    );
    if dh > 64 {
        return Err(Error::ShapeMismatch {
            expected: 64,
            got: dh,
        });
    }
    let total = b * h * t * dh;
    check_len(total, q.len())?;
    check_len(total, k.len())?;
    check_len(total, v.len())?;
    check_len(total, out.len())?;
    check_len(b * h * t, alpha.len())?;
    check_len(b * h * t, beta.len())?;
    let state_ptr = match state {
        Some(s) => {
            check_len(b * h * dh * dh, s.len())?;
            s.as_mut_ptr()
        }
        None => ptr::null_mut(),
    };
    check(unsafe {
        morel_flow_delta_recurrent_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            alpha.as_ptr(),
            beta.as_ptr(),
            out.as_mut_ptr(),
            state_ptr,
            b_i,
            h_i,
            t_i,
            dh_i,
            current_stream_ptr(),
        )
    })
}

/// Single delta-rule step for `bh` independent heads (decode path):
/// `q`/`k`/`v`/`out` are `[bh, dh]`, `alpha`/`beta` are `[bh]`, `state`
/// is `[bh, dh, dh]` updated in place. Same math as [`delta_recurrent`]
/// with t = 1. Backward: not implemented (forward only).
#[allow(clippy::too_many_arguments)]
pub fn delta_step(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    alpha: &DeviceBuffer,
    beta: &DeviceBuffer,
    out: &mut DeviceBuffer,
    state: &mut DeviceBuffer,
    bh: usize,
    dh: usize,
) -> Result<()> {
    delta_recurrent(q, k, v, alpha, beta, out, Some(state), bh, 1, 1, dh)
}

// --- framework ops + backwards ----------------------------------------------
//
// Wrappers for the descriptor-driven generic kernels and the dedicated
// backward kernels. Shape/strides are validated here; zero-size
// launches are no-ops (empty tensors). CPU oracles: `crate::cpu`.

fn i32_of(name: &'static str, v: usize) -> Result<i32> {
    i32::try_from(v).map_err(|_| Error::ShapeMismatch {
        expected: i32::MAX as usize,
        got: v,
    })
    .map(|x| {
        let _ = name;
        x
    })
}

fn desc_array(values: &[usize]) -> Result<[i32; MAX_NDIM]> {
    if values.len() > MAX_NDIM {
        return Err(Error::NotImplemented(format!(
            "ROCm generic kernels support ndim <= {MAX_NDIM}, got {}",
            values.len()
        )));
    }
    let mut out = [0i32; MAX_NDIM];
    for (i, &v) in values.iter().enumerate() {
        out[i] = i32_of("dim", v)?;
    }
    Ok(out)
}

/// Highest offset a strided view touches (for bounds validation).
fn max_offset(shape: &[usize], strides: &[usize], offset: usize) -> usize {
    offset
        + shape
            .iter()
            .zip(strides)
            .map(|(&s, &st)| if s == 0 { 0 } else { (s - 1) * st })
            .sum::<usize>()
}

fn check_view(buf_len: usize, shape: &[usize], strides: &[usize], offset: usize) -> Result<()> {
    let total: usize = shape.iter().product();
    if total > 0 && max_offset(shape, strides, offset) >= buf_len {
        return Err(Error::ShapeMismatch {
            expected: buf_len,
            got: max_offset(shape, strides, offset) + 1,
        });
    }
    Ok(())
}

fn broadcast_desc(
    out_shape: &[usize],
    a_strides: &[usize],
    b_strides: &[usize],
) -> Result<BroadcastDesc> {
    if out_shape.len() != a_strides.len() || out_shape.len() != b_strides.len() {
        return Err(Error::ShapeMismatch {
            expected: out_shape.len(),
            got: a_strides.len().max(b_strides.len()),
        });
    }
    Ok(BroadcastDesc {
        ndim: out_shape.len() as i32,
        shape: desc_array(out_shape)?,
        a_strides: desc_array(a_strides)?,
        b_strides: desc_array(b_strides)?,
    })
}

/// Broadcast binary op (`op` = `BIN_*`): `out` contiguous with
/// `out_shape`, operand strides aligned to it (0 = broadcast dim).
#[allow(clippy::too_many_arguments)]
pub fn broadcast_binary(
    op: u32,
    a: &DeviceBuffer,
    b: &DeviceBuffer,
    out: &mut DeviceBuffer,
    out_shape: &[usize],
    a_strides: &[usize],
    b_strides: &[usize],
) -> Result<()> {
    let total: usize = out_shape.iter().product();
    check_len(total, out.len())?;
    check_view(a.len(), out_shape, a_strides, 0)?;
    check_view(b.len(), out_shape, b_strides, 0)?;
    if total == 0 {
        return Ok(());
    }
    let desc = broadcast_desc(out_shape, a_strides, b_strides)?;
    check(unsafe {
        morel_flow_broadcast_binary_f32(
            a.as_ptr(),
            b.as_ptr(),
            out.as_mut_ptr(),
            total as i64,
            op as i32,
            desc,
            current_stream_ptr(),
        )
    })
}

/// Backward of [`broadcast_binary`] at the broadcast shape; either
/// output may be `None`. Reduce each result to its operand shape with
/// [`reduce_to_shape`].
#[allow(clippy::too_many_arguments)]
pub fn broadcast_binary_backward(
    op: u32,
    a: &DeviceBuffer,
    b: &DeviceBuffer,
    grad_out: &DeviceBuffer,
    da_full: Option<&mut DeviceBuffer>,
    db_full: Option<&mut DeviceBuffer>,
    out_shape: &[usize],
    a_strides: &[usize],
    b_strides: &[usize],
) -> Result<()> {
    let total: usize = out_shape.iter().product();
    check_len(total, grad_out.len())?;
    check_view(a.len(), out_shape, a_strides, 0)?;
    check_view(b.len(), out_shape, b_strides, 0)?;
    if let Some(d) = &da_full {
        check_len(total, d.len())?;
    }
    if let Some(d) = &db_full {
        check_len(total, d.len())?;
    }
    if total == 0 {
        return Ok(());
    }
    let desc = broadcast_desc(out_shape, a_strides, b_strides)?;
    check(unsafe {
        morel_flow_broadcast_binary_backward_f32(
            a.as_ptr(),
            b.as_ptr(),
            grad_out.as_ptr(),
            da_full.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            db_full.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            total as i64,
            op as i32,
            desc,
            current_stream_ptr(),
        )
    })
}

/// Elementwise unary op (`op` = `UN_*`); `param`/`param2` carry the
/// scalar operand where needed.
pub fn unary(
    op: u32,
    x: &DeviceBuffer,
    out: &mut DeviceBuffer,
    param: f32,
    param2: f32,
    param3: f32,
) -> Result<()> {
    check_len(x.len(), out.len())?;
    if x.is_empty() {
        return Ok(());
    }
    check(unsafe {
        morel_flow_unary_f32(
            x.as_ptr(),
            out.as_mut_ptr(),
            x.len() as i64,
            op as i32,
            param,
            param2,
            param3,
            current_stream_ptr(),
        )
    })
}

/// `dx = grad_out * dy/dx` for [`unary`], given forward input/output.
pub fn unary_backward(
    op: u32,
    x: &DeviceBuffer,
    y: &DeviceBuffer,
    grad_out: &DeviceBuffer,
    dx: &mut DeviceBuffer,
    param: f32,
    param2: f32,
    param3: f32,
) -> Result<()> {
    check_len(x.len(), y.len())?;
    check_len(x.len(), grad_out.len())?;
    check_len(x.len(), dx.len())?;
    if x.is_empty() {
        return Ok(());
    }
    check(unsafe {
        morel_flow_unary_backward_f32(
            x.as_ptr(),
            y.as_ptr(),
            grad_out.as_ptr(),
            dx.as_mut_ptr(),
            x.len() as i64,
            op as i32,
            param,
            param2,
            param3,
            current_stream_ptr(),
        )
    })
}

/// Generic strided copy (permute/narrow/cat/shift/broadcast/reduction
/// backward). `dst` is written at the strided positions only; other
/// elements keep their previous values (zero it first for cat/shift).
#[allow(clippy::too_many_arguments)]
pub fn strided_copy(
    src: &DeviceBuffer,
    dst: &mut DeviceBuffer,
    shape: &[usize],
    src_strides: &[usize],
    dst_strides: &[usize],
    src_offset: usize,
    dst_offset: usize,
    scale: f32,
) -> Result<()> {
    if shape.len() != src_strides.len() || shape.len() != dst_strides.len() {
        return Err(Error::ShapeMismatch {
            expected: shape.len(),
            got: src_strides.len().max(dst_strides.len()),
        });
    }
    check_view(src.len(), shape, src_strides, src_offset)?;
    check_view(dst.len(), shape, dst_strides, dst_offset)?;
    let total: usize = shape.iter().product();
    if total == 0 {
        return Ok(());
    }
    let desc = StridedCopyDesc {
        ndim: shape.len() as i32,
        shape: desc_array(shape)?,
        src_strides: desc_array(src_strides)?,
        dst_strides: desc_array(dst_strides)?,
        src_offset: src_offset as i64,
        dst_offset: dst_offset as i64,
        scale,
    };
    check(unsafe {
        morel_flow_strided_copy_f32(
            src.as_ptr(),
            dst.as_mut_ptr(),
            total as i64,
            desc,
            current_stream_ptr(),
        )
    })
}

/// Sum `grad` down to `target_shape`, undoing broadcasting.
/// Deterministic (one thread per target element, no atomics).
pub fn reduce_to_shape(
    grad: &DeviceBuffer,
    out: &mut DeviceBuffer,
    grad_shape: &[usize],
    target_shape: &[usize],
) -> Result<()> {
    let grad_numel: usize = grad_shape.iter().product();
    check_len(grad_numel, grad.len())?;
    let target_numel: usize = target_shape.iter().product();
    check_len(target_numel, out.len())?;
    if grad_shape.len() > MAX_NDIM {
        return Err(Error::NotImplemented(format!(
            "ROCm reduce_to_shape supports ndim <= {MAX_NDIM}, got {}",
            grad_shape.len()
        )));
    }
    assert!(
        target_shape.len() <= grad_shape.len(),
        "reduce_to_shape: target {target_shape:?} has more dims than grad {grad_shape:?}"
    );
    if target_numel == 0 {
        return Ok(());
    }
    // Aligned target shape/strides (1 / 0 where broadcast or missing).
    let offset = grad_shape.len() - target_shape.len();
    let mut t_strides = vec![1usize; target_shape.len()];
    for i in (0..target_shape.len().saturating_sub(1)).rev() {
        t_strides[i] = t_strides[i + 1] * target_shape[i + 1];
    }
    let mut aligned_shape = vec![1usize; grad_shape.len()];
    let mut aligned_strides = vec![0usize; grad_shape.len()];
    for i in 0..grad_shape.len() {
        if i >= offset {
            aligned_shape[i] = target_shape[i - offset];
            aligned_strides[i] = if target_shape[i - offset] == 1 {
                0
            } else {
                t_strides[i - offset]
            };
            assert!(
                aligned_shape[i] == 1 || aligned_shape[i] == grad_shape[i],
                "reduce_to_shape: target {target_shape:?} is not a broadcast of {grad_shape:?}"
            );
        }
    }
    let desc = ReduceToDesc {
        ndim: grad_shape.len() as i32,
        grad_shape: desc_array(grad_shape)?,
        target_shape: desc_array(&aligned_shape)?,
        target_strides: desc_array(&aligned_strides)?,
        target_numel: target_numel as i64,
    };
    check(unsafe {
        morel_flow_reduce_to_shape_f32(grad.as_ptr(), out.as_mut_ptr(), desc, current_stream_ptr())
    })
}

/// Sum/mean over the middle dim of an `[outer, n, inner]` view.
pub fn reduce_dim(
    x: &DeviceBuffer,
    out: &mut DeviceBuffer,
    outer: usize,
    n: usize,
    inner: usize,
    mean: bool,
) -> Result<()> {
    check_len(outer * n * inner, x.len())?;
    check_len(outer * inner, out.len())?;
    if outer * inner == 0 || n == 0 {
        return Ok(());
    }
    check(unsafe {
        morel_flow_reduce_dim_f32(
            x.as_ptr(),
            out.as_mut_ptr(),
            outer as i64,
            i32_of("n", n)?,
            inner as i64,
            mean as i32,
            current_stream_ptr(),
        )
    })
}

/// Cumulative sum over the middle dim of `[outer, n, inner]`;
/// `reverse` computes the reverse cumsum (the backward).
pub fn cumsum(
    x: &DeviceBuffer,
    out: &mut DeviceBuffer,
    outer: usize,
    n: usize,
    inner: usize,
    reverse: bool,
) -> Result<()> {
    check_len(outer * n * inner, x.len())?;
    check_len(x.len(), out.len())?;
    if x.is_empty() {
        return Ok(());
    }
    check(unsafe {
        morel_flow_cumsum_f32(
            x.as_ptr(),
            out.as_mut_ptr(),
            outer as i64,
            i32_of("n", n)?,
            inner as i64,
            reverse as i32,
            current_stream_ptr(),
        )
    })
}

/// Triangular mask over `[batch, rows, cols]`: `mode` 0 fills masked
/// positions with `value` (forward), 1 zeros them (backward).
#[allow(clippy::too_many_arguments)]
pub fn tril_mask(
    x: &DeviceBuffer,
    out: &mut DeviceBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    diagonal: i32,
    value: f32,
    mode: u32,
) -> Result<()> {
    check_len(batch * rows * cols, x.len())?;
    check_len(x.len(), out.len())?;
    if x.is_empty() {
        return Ok(());
    }
    check(unsafe {
        morel_flow_tril_mask_f32(
            x.as_ptr(),
            out.as_mut_ptr(),
            batch as i64,
            i32_of("rows", rows)?,
            i32_of("cols", cols)?,
            diagonal,
            value,
            mode as i32,
            current_stream_ptr(),
        )
    })
}

/// Batched triangular solve: `a` `[batch, c, c]`, `b`/`out`
/// `[batch, c, d]`. Diagonal must be non-zero (unchecked on device).
#[allow(clippy::too_many_arguments)]
pub fn triangular_solve(
    a: &DeviceBuffer,
    b: &DeviceBuffer,
    out: &mut DeviceBuffer,
    batch: usize,
    c: usize,
    d: usize,
    lower: bool,
    trans_a: bool,
) -> Result<()> {
    check_len(batch * c * c, a.len())?;
    check_len(batch * c * d, b.len())?;
    check_len(b.len(), out.len())?;
    if batch > 65535 {
        return Err(Error::NotImplemented(format!(
            "ROCm triangular_solve batch {batch} exceeds gridDim.y limit 65535"
        )));
    }
    if batch == 0 || c == 0 || d == 0 {
        return Ok(());
    }
    check(unsafe {
        morel_flow_triangular_solve_f32(
            a.as_ptr(),
            b.as_ptr(),
            out.as_mut_ptr(),
            i32_of("batch", batch)?,
            i32_of("c", c)?,
            i32_of("d", d)?,
            lower as i32,
            trans_a as i32,
            current_stream_ptr(),
        )
    })
}

/// GEMM with trans_a/trans_b and broadcast batch dims (batch strides
/// in elements, 0 = broadcast). `out` is `[batch..., m, n]`
/// contiguous. Batch product must be <= 65535 (gridDim.z).
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32_ex(
    a: &DeviceBuffer,
    b: &DeviceBuffer,
    out: &mut DeviceBuffer,
    m: usize,
    n: usize,
    k: usize,
    trans_a: bool,
    trans_b: bool,
    batch_shape: &[usize],
    a_batch_strides: &[usize],
    b_batch_strides: &[usize],
) -> Result<()> {
    let (m_i, n_i, k_i) = (dim_i32("m", m)?, dim_i32("n", n)?, dim_i32("k", k)?);
    if batch_shape.len() > 4 {
        return Err(Error::NotImplemented(format!(
            "ROCm batched GEMM supports <= 4 batch dims, got {}",
            batch_shape.len()
        )));
    }
    let batch_numel: usize = batch_shape.iter().product();
    if batch_numel > 65535 {
        return Err(Error::NotImplemented(format!(
            "ROCm batched GEMM batch {batch_numel} exceeds gridDim.z limit 65535"
        )));
    }
    check_grid_y("gemm", m.div_ceil(64))?;
    check_len(batch_numel * m * n, out.len())?;
    // Operand bounds via the batch view: highest batch offset + matrix.
    let a_max = max_offset(batch_shape, a_batch_strides, 0) + m * k;
    if a_max > a.len() {
        return Err(Error::ShapeMismatch {
            expected: a.len(),
            got: a_max,
        });
    }
    let b_max = max_offset(batch_shape, b_batch_strides, 0) + k * n;
    if b_max > b.len() {
        return Err(Error::ShapeMismatch {
            expected: b.len(),
            got: b_max,
        });
    }
    let mut desc = GemmBatchDesc {
        batch_ndim: batch_shape.len() as i32,
        batch_shape: [1; 4],
        a_batch_strides: [0; 4],
        b_batch_strides: [0; 4],
    };
    for i in 0..batch_shape.len() {
        desc.batch_shape[i] = i32_of("batch", batch_shape[i])?;
        desc.a_batch_strides[i] = i32_of("a_batch_stride", a_batch_strides[i])?;
        desc.b_batch_strides[i] = i32_of("b_batch_stride", b_batch_strides[i])?;
    }
    check(unsafe {
        morel_flow_gemm_f32_ex(
            a.as_ptr(),
            b.as_ptr(),
            out.as_mut_ptr(),
            m_i,
            n_i,
            k_i,
            trans_a as i32,
            trans_b as i32,
            desc,
            current_stream_ptr(),
        )
    })
}

/// RMSNorm backward; either output may be `None`. Deterministic
/// (dweight loops over rows, no atomics).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_backward(
    x: &DeviceBuffer,
    weight: &DeviceBuffer,
    grad_out: &DeviceBuffer,
    dx: Option<&mut DeviceBuffer>,
    dweight: Option<&mut DeviceBuffer>,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, x.len())?;
    check_len(rows * cols, grad_out.len())?;
    check_len(cols, weight.len())?;
    check_eps(eps)?;
    if let Some(d) = &dx {
        check_len(rows * cols, d.len())?;
    }
    if let Some(d) = &dweight {
        check_len(cols, d.len())?;
    }
    // inv_rms scratch keeps the dweight pass at rows*cols work.
    let mut scratch = if dweight.is_some() {
        Some(DeviceBuffer::new(rows)?)
    } else {
        None
    };
    check(unsafe {
        morel_flow_rms_norm_backward_f32(
            x.as_ptr(),
            weight.as_ptr(),
            grad_out.as_ptr(),
            dx.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            dweight.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            scratch
                .as_mut()
                .map(|d| d.as_mut_ptr())
                .unwrap_or(ptr::null_mut()),
            rows_i,
            cols_i,
            eps,
            current_stream_ptr(),
        )
    })
}

/// Fused-add-RMSNorm backward. `summed` is the post-add residual the
/// forward normalized; `dx == dresidual`. Any output may be `None`.
#[allow(clippy::too_many_arguments)]
pub fn fused_add_rms_norm_backward(
    summed: &DeviceBuffer,
    weight: &DeviceBuffer,
    grad_out: &DeviceBuffer,
    dx: Option<&mut DeviceBuffer>,
    dresidual: Option<&mut DeviceBuffer>,
    dweight: Option<&mut DeviceBuffer>,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, summed.len())?;
    check_len(rows * cols, grad_out.len())?;
    check_len(cols, weight.len())?;
    check_eps(eps)?;
    for d in [&dx, &dresidual] {
        if let Some(d) = d {
            check_len(rows * cols, d.len())?;
        }
    }
    if let Some(d) = &dweight {
        check_len(cols, d.len())?;
    }
    let mut scratch = if dweight.is_some() {
        Some(DeviceBuffer::new(rows)?)
    } else {
        None
    };
    check(unsafe {
        morel_flow_fused_add_rms_norm_backward_f32(
            summed.as_ptr(),
            weight.as_ptr(),
            grad_out.as_ptr(),
            dx.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            dresidual.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            dweight.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            scratch
                .as_mut()
                .map(|d| d.as_mut_ptr())
                .unwrap_or(ptr::null_mut()),
            rows_i,
            cols_i,
            eps,
            current_stream_ptr(),
        )
    })
}

/// silu_mul backward; either output may be `None`.
pub fn silu_mul_backward(
    gate: &DeviceBuffer,
    up: &DeviceBuffer,
    grad_out: &DeviceBuffer,
    dgate: Option<&mut DeviceBuffer>,
    dup: Option<&mut DeviceBuffer>,
) -> Result<()> {
    check_len(gate.len(), up.len())?;
    check_len(gate.len(), grad_out.len())?;
    if gate.is_empty() {
        return Ok(());
    }
    check(unsafe {
        morel_flow_silu_mul_backward_f32(
            gate.as_ptr(),
            up.as_ptr(),
            grad_out.as_ptr(),
            dgate.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            dup.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            gate.len() as i64,
            current_stream_ptr(),
        )
    })
}

/// Softmax backward given forward output `y`.
pub fn softmax_backward(
    y: &DeviceBuffer,
    grad_out: &DeviceBuffer,
    dx: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, y.len())?;
    check_len(rows * cols, grad_out.len())?;
    check_len(rows * cols, dx.len())?;
    check(unsafe {
        morel_flow_softmax_backward_f32(
            y.as_ptr(),
            grad_out.as_ptr(),
            dx.as_mut_ptr(),
            rows_i,
            cols_i,
            current_stream_ptr(),
        )
    })
}

/// Row-wise log-softmax.
pub fn log_softmax_rows(
    x: &DeviceBuffer,
    out: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, x.len())?;
    check_len(rows * cols, out.len())?;
    check(unsafe {
        morel_flow_log_softmax_rows_f32(
            x.as_ptr(),
            out.as_mut_ptr(),
            rows_i,
            cols_i,
            current_stream_ptr(),
        )
    })
}

/// Log-softmax backward given `y = log_softmax(x)`.
pub fn log_softmax_backward(
    y: &DeviceBuffer,
    grad_out: &DeviceBuffer,
    dx: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, y.len())?;
    check_len(rows * cols, grad_out.len())?;
    check_len(rows * cols, dx.len())?;
    check(unsafe {
        morel_flow_log_softmax_backward_f32(
            y.as_ptr(),
            grad_out.as_ptr(),
            dx.as_mut_ptr(),
            rows_i,
            cols_i,
            current_stream_ptr(),
        )
    })
}

/// Row-wise L2-normalize: `y = x / max(||x||, 1e-12)`.
pub fn l2_normalize_rows(
    x: &DeviceBuffer,
    out: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, x.len())?;
    check_len(rows * cols, out.len())?;
    check(unsafe {
        morel_flow_l2_normalize_rows_f32(
            x.as_ptr(),
            out.as_mut_ptr(),
            rows_i,
            cols_i,
            current_stream_ptr(),
        )
    })
}

/// L2-normalize backward given forward input/output.
pub fn l2_normalize_backward(
    x: &DeviceBuffer,
    y: &DeviceBuffer,
    grad_out: &DeviceBuffer,
    dx: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, x.len())?;
    check_len(rows * cols, y.len())?;
    check_len(rows * cols, grad_out.len())?;
    check_len(rows * cols, dx.len())?;
    check(unsafe {
        morel_flow_l2_normalize_backward_f32(
            x.as_ptr(),
            y.as_ptr(),
            grad_out.as_ptr(),
            dx.as_mut_ptr(),
            rows_i,
            cols_i,
            current_stream_ptr(),
        )
    })
}

/// Embedding backward scatter-add into a zero-initialized `dweight`
/// (`[vocab, dim]`). Uses atomicAdd: repeated ids accumulate in
/// nondeterministic order (last-bit rounding may vary run to run) —
/// the standard scatter-add tradeoff, documented in the kernel header.
pub fn embedding_backward(
    grad_out: &DeviceBuffer,
    ids: &DeviceBufferU32,
    dweight: &mut DeviceBuffer,
    vocab: usize,
    dim: usize,
) -> Result<()> {
    let rows_i = i32_of("rows", ids.len())?;
    let dim_i = dim_i32("dim", dim)?;
    let _ = dim_i32("vocab", vocab)?;
    check_len(ids.len() * dim, grad_out.len())?;
    check_len(vocab * dim, dweight.len())?;
    if ids.is_empty() {
        return Ok(());
    }
    check(unsafe {
        morel_flow_embedding_backward_f32(
            grad_out.as_ptr(),
            ids.as_ptr(),
            dweight.as_mut_ptr(),
            rows_i,
            dim_i,
            current_stream_ptr(),
        )
    })
}

/// Cross-entropy forward: `probs = softmax(logits)` (saved for
/// backward), `row_loss[r] = logsumexp(logits[r]) - logits[r, target]`.
pub fn cross_entropy(
    logits: &DeviceBuffer,
    targets: &DeviceBufferU32,
    probs: &mut DeviceBuffer,
    row_loss: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, logits.len())?;
    check_len(rows * cols, probs.len())?;
    check_len(rows, targets.len())?;
    check_len(rows, row_loss.len())?;
    check(unsafe {
        morel_flow_cross_entropy_f32(
            logits.as_ptr(),
            targets.as_ptr(),
            probs.as_mut_ptr(),
            row_loss.as_mut_ptr(),
            rows_i,
            cols_i,
            current_stream_ptr(),
        )
    })
}

/// Cross-entropy backward: `dlogits = (probs - one_hot) *
/// grad_scalar[0] / rows`, with the upstream scalar gradient read from
/// device memory so backward never syncs to host.
pub fn cross_entropy_backward(
    probs: &DeviceBuffer,
    targets: &DeviceBufferU32,
    grad_scalar: &DeviceBuffer,
    dlogits: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, probs.len())?;
    check_len(rows * cols, dlogits.len())?;
    check_len(rows, targets.len())?;
    check_len(1, grad_scalar.len())?;
    check(unsafe {
        morel_flow_cross_entropy_backward_f32(
            probs.as_ptr(),
            targets.as_ptr(),
            grad_scalar.as_ptr(),
            dlogits.as_mut_ptr(),
            rows_i,
            cols_i,
            current_stream_ptr(),
        )
    })
}

/// RoPE out of place with a sign (`+1` forward, `-1` inverse/backward).
/// Layout/position rules identical to [`rope`].
#[allow(clippy::too_many_arguments)]
pub fn rope_ex(
    x: &DeviceBuffer,
    out: &mut DeviceBuffer,
    rows: usize,
    heads: usize,
    seq_len: usize,
    head_dim: usize,
    pos_offset: usize,
    sign: i32,
) -> Result<()> {
    let rows_i = i32_of("rows", rows)?;
    let heads_i = dim_i32("heads", heads)?;
    let seq_i = dim_i32("seq_len", seq_len)?;
    let dh_i = dim_i32("head_dim", head_dim)?;
    let pos_i = i32_of("pos_offset", pos_offset)?;
    if head_dim % 2 != 0 {
        return Err(Error::ShapeMismatch {
            expected: head_dim + 1,
            got: head_dim,
        });
    }
    if seq_len > 1 && rows % (heads * seq_len) != 0 {
        return Err(Error::ShapeMismatch {
            expected: heads * seq_len,
            got: rows,
        });
    }
    check_len(rows * head_dim, x.len())?;
    check_len(rows * head_dim, out.len())?;
    check(unsafe {
        morel_flow_rope_f32_ex(
            x.as_ptr(),
            out.as_mut_ptr(),
            rows_i,
            heads_i,
            seq_i,
            dh_i,
            pos_i,
            sign,
            current_stream_ptr(),
        )
    })
}

// --- bf16 cast (autocast conversion points) ----------------------------------

/// Cast f32 device buffer to bf16 bits (round-to-nearest-even).
pub fn cast_f32_to_bf16(x: &DeviceBuffer, out: &mut DeviceBufferU16) -> Result<()> {
    check_len(x.len(), out.len())?;
    if x.is_empty() {
        return Ok(());
    }
    check(unsafe {
        morel_flow_cast_f32_to_bf16(
            x.as_ptr(),
            out.as_mut_ptr(),
            x.len() as i64,
            current_stream_ptr(),
        )
    })
}

/// Widen bf16 bits to f32 (exact).
pub fn cast_bf16_to_f32(x: &DeviceBufferU16, out: &mut DeviceBuffer) -> Result<()> {
    check_len(x.len(), out.len())?;
    if x.is_empty() {
        return Ok(());
    }
    check(unsafe {
        morel_flow_cast_bf16_to_f32(
            x.as_ptr(),
            out.as_mut_ptr(),
            x.len() as i64,
            current_stream_ptr(),
        )
    })
}

// --- fused elementwise chains ------------------------------------------------

/// x [B,T,3*heads*dh] -> q,k,v [B,H,T,dh], q/k tanh.
#[allow(clippy::too_many_arguments)]
pub fn qkv_tanh_split_heads(
    x: &DeviceBuffer,
    q: &mut DeviceBuffer,
    k: &mut DeviceBuffer,
    v: &mut DeviceBuffer,
    batch: usize,
    seq: usize,
    heads: usize,
    dh: usize,
) -> Result<()> {
    check_len(batch * seq * 3 * heads * dh, x.len())?;
    check_len(batch * heads * seq * dh, q.len())?;
    check_len(q.len(), k.len())?;
    check_len(q.len(), v.len())?;
    check(unsafe {
        morel_flow_qkv_tanh_split_heads_f32(
            x.as_ptr(),
            q.as_mut_ptr(),
            k.as_mut_ptr(),
            v.as_mut_ptr(),
            i32_of("batch", batch)?,
            i32_of("seq", seq)?,
            dim_i32("heads", heads)?,
            dim_i32("dh", dh)?,
            current_stream_ptr(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn qkv_tanh_split_heads_backward(
    dq: &DeviceBuffer,
    dk: &DeviceBuffer,
    dv: &DeviceBuffer,
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    dx: &mut DeviceBuffer,
    batch: usize,
    seq: usize,
    heads: usize,
    dh: usize,
) -> Result<()> {
    check_len(batch * seq * 3 * heads * dh, dx.len())?;
    check_len(batch * heads * seq * dh, dq.len())?;
    check_len(dq.len(), dk.len())?;
    check_len(dq.len(), dv.len())?;
    check_len(dq.len(), q.len())?;
    check_len(dq.len(), k.len())?;
    check(unsafe {
        morel_flow_qkv_tanh_split_heads_backward_f32(
            dq.as_ptr(),
            dk.as_ptr(),
            dv.as_ptr(),
            q.as_ptr(),
            k.as_ptr(),
            dx.as_mut_ptr(),
            i32_of("batch", batch)?,
            i32_of("seq", seq)?,
            dim_i32("heads", heads)?,
            dim_i32("dh", dh)?,
            current_stream_ptr(),
        )
    })
}

/// gu [rows, 2*hidden] -> silu(gate) * up [rows, hidden].
pub fn split_silu_mul(
    gu: &DeviceBuffer,
    out: &mut DeviceBuffer,
    rows: usize,
    hidden: usize,
) -> Result<()> {
    check_len(rows * 2 * hidden, gu.len())?;
    check_len(rows * hidden, out.len())?;
    check(unsafe {
        morel_flow_split_silu_mul_f32(
            gu.as_ptr(),
            out.as_mut_ptr(),
            i32_of("rows", rows)?,
            dim_i32("hidden", hidden)?,
            current_stream_ptr(),
        )
    })
}

pub fn split_silu_mul_backward(
    gu: &DeviceBuffer,
    grad_out: &DeviceBuffer,
    dgu: &mut DeviceBuffer,
    rows: usize,
    hidden: usize,
) -> Result<()> {
    check_len(rows * 2 * hidden, gu.len())?;
    check_len(rows * hidden, grad_out.len())?;
    check_len(gu.len(), dgu.len())?;
    check(unsafe {
        morel_flow_split_silu_mul_backward_f32(
            gu.as_ptr(),
            grad_out.as_ptr(),
            dgu.as_mut_ptr(),
            i32_of("rows", rows)?,
            dim_i32("hidden", hidden)?,
            current_stream_ptr(),
        )
    })
}

/// Tap local conv: out[b,t,i] = sum_tap taps[tap,i] * v[b,t-tap,i].
pub fn tap_conv(
    v: &DeviceBuffer,
    taps: &DeviceBuffer,
    out: &mut DeviceBuffer,
    batch: usize,
    seq: usize,
    dim: usize,
) -> Result<()> {
    check_len(batch * seq * dim, v.len())?;
    check_len(3 * dim, taps.len())?;
    check_len(v.len(), out.len())?;
    check(unsafe {
        morel_flow_tap_conv_f32(
            v.as_ptr(),
            taps.as_ptr(),
            out.as_mut_ptr(),
            i32_of("batch", batch)?,
            i32_of("seq", seq)?,
            dim_i32("dim", dim)?,
            current_stream_ptr(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn tap_conv_backward(
    v: &DeviceBuffer,
    taps: &DeviceBuffer,
    grad_out: &DeviceBuffer,
    dv: Option<&mut DeviceBuffer>,
    dtaps: Option<&mut DeviceBuffer>,
    batch: usize,
    seq: usize,
    dim: usize,
) -> Result<()> {
    check_len(batch * seq * dim, v.len())?;
    check_len(3 * dim, taps.len())?;
    check_len(v.len(), grad_out.len())?;
    if let Some(d) = &dv {
        check_len(v.len(), d.len())?;
    }
    if let Some(d) = &dtaps {
        check_len(3 * dim, d.len())?;
    }
    check(unsafe {
        morel_flow_tap_conv_backward_f32(
            v.as_ptr(),
            taps.as_ptr(),
            grad_out.as_ptr(),
            dv.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            dtaps.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            i32_of("batch", batch)?,
            i32_of("seq", seq)?,
            dim_i32("dim", dim)?,
            current_stream_ptr(),
        )
    })
}

/// RoPE on [B,H,T,dh]; sign -1 = inverse (backward).
#[allow(clippy::too_many_arguments)]
pub fn rope_bhtd(
    x: &DeviceBuffer,
    out: &mut DeviceBuffer,
    batch: usize,
    heads: usize,
    seq: usize,
    dh: usize,
    pos_offset: usize,
    sign: i32,
) -> Result<()> {
    check_len(batch * heads * seq * dh, x.len())?;
    check_len(x.len(), out.len())?;
    check(unsafe {
        morel_flow_rope_bhtd_f32(
            x.as_ptr(),
            out.as_mut_ptr(),
            i32_of("batch", batch)?,
            i32_of("heads", heads)?,
            i32_of("seq", seq)?,
            dim_i32("dh", dh)?,
            i32_of("pos_offset", pos_offset)?,
            sign,
            current_stream_ptr(),
        )
    })
}

/// Delta chunk L/ratio construction in one kernel (see header).
#[allow(clippy::too_many_arguments)]
pub fn delta_chunk_prepare(
    logd: &DeviceBuffer,
    gram: &DeviceBuffer,
    beta: &DeviceBuffer,
    l_out: &mut DeviceBuffer,
    ratio_out: &mut DeviceBuffer,
    batch: usize,
    heads: usize,
    chunk: usize,
) -> Result<()> {
    check_len(batch * heads * chunk, logd.len())?;
    check_len(batch * heads * chunk * chunk, gram.len())?;
    check_len(batch * chunk, beta.len())?;
    check_len(gram.len(), l_out.len())?;
    check_len(gram.len(), ratio_out.len())?;
    check(unsafe {
        morel_flow_delta_chunk_prepare_f32(
            logd.as_ptr(),
            gram.as_ptr(),
            beta.as_ptr(),
            l_out.as_mut_ptr(),
            ratio_out.as_mut_ptr(),
            i32_of("batch", batch)?,
            dim_i32("heads", heads)?,
            dim_i32("chunk", chunk)?,
            current_stream_ptr(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn delta_chunk_prepare_backward(
    logd: &DeviceBuffer,
    gram: &DeviceBuffer,
    beta: &DeviceBuffer,
    dl: &DeviceBuffer,
    dratio: &DeviceBuffer,
    dgram: Option<&mut DeviceBuffer>,
    dlogd: Option<&mut DeviceBuffer>,
    dbeta: Option<&mut DeviceBuffer>,
    batch: usize,
    heads: usize,
    chunk: usize,
) -> Result<()> {
    check_len(batch * heads * chunk, logd.len())?;
    check_len(batch * heads * chunk * chunk, gram.len())?;
    check_len(batch * chunk, beta.len())?;
    check_len(gram.len(), dl.len())?;
    check_len(gram.len(), dratio.len())?;
    if let Some(d) = &dgram {
        check_len(gram.len(), d.len())?;
    }
    if let Some(d) = &dlogd {
        check_len(logd.len(), d.len())?;
    }
    if let Some(d) = &dbeta {
        check_len(beta.len(), d.len())?;
    }
    check(unsafe {
        morel_flow_delta_chunk_prepare_backward_f32(
            logd.as_ptr(),
            gram.as_ptr(),
            beta.as_ptr(),
            dl.as_ptr(),
            dratio.as_ptr(),
            dgram.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            dlogd.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            dbeta.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            i32_of("batch", batch)?,
            dim_i32("heads", heads)?,
            dim_i32("chunk", chunk)?,
            current_stream_ptr(),
        )
    })
}

// --- 30k path wrappers: bf16 backwards, fused CE, FlashAttention,
// fused delta chunkwise, grad clip ------------------------------------------

/// bf16 RMSNorm backward: x/weight bf16, grad_out/dx/dweight f32
/// (autocast shape). Either output may be `None`; `inv_rms_scratch`
/// (rows floats) is required when dweight is requested.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_bf16_backward(
    x: &DeviceBufferU16,
    weight: &DeviceBufferU16,
    grad_out: &DeviceBuffer,
    dx: Option<&mut DeviceBuffer>,
    dweight: Option<&mut DeviceBuffer>,
    inv_rms_scratch: Option<&mut DeviceBuffer>,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, x.len())?;
    check_len(cols, weight.len())?;
    check_len(rows * cols, grad_out.len())?;
    check_eps(eps)?;
    if let Some(d) = &dx {
        check_len(rows * cols, d.len())?;
    }
    if let Some(d) = &dweight {
        check_len(cols, d.len())?;
        match &inv_rms_scratch {
            Some(s) => check_len(rows, s.len())?,
            None => {
                return Err(Error::InvalidArgument(
                    "rms_norm_bf16_backward: dweight needs inv_rms_scratch".into(),
                ))
            }
        }
    }
    check(unsafe {
        morel_flow_rms_norm_bf16_backward(
            x.as_ptr(),
            weight.as_ptr(),
            grad_out.as_ptr(),
            dx.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            dweight.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            inv_rms_scratch
                .map(|d| d.as_mut_ptr())
                .unwrap_or(ptr::null_mut()),
            rows_i,
            cols_i,
            eps,
            current_stream_ptr(),
        )
    })
}

/// bf16 fused-add-RMSNorm backward; see header contract. `summed` is
/// the post-add bf16 residual. Any output may be `None`.
#[allow(clippy::too_many_arguments)]
pub fn fused_add_rms_norm_bf16_backward(
    summed: &DeviceBufferU16,
    weight: &DeviceBufferU16,
    grad_out: &DeviceBuffer,
    dx: Option<&mut DeviceBuffer>,
    dresidual: Option<&mut DeviceBuffer>,
    dweight: Option<&mut DeviceBuffer>,
    inv_rms_scratch: Option<&mut DeviceBuffer>,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, summed.len())?;
    check_len(cols, weight.len())?;
    check_len(rows * cols, grad_out.len())?;
    check_eps(eps)?;
    for d in [&dx, &dresidual] {
        if let Some(d) = d {
            check_len(rows * cols, d.len())?;
        }
    }
    if let Some(d) = &dweight {
        check_len(cols, d.len())?;
        match &inv_rms_scratch {
            Some(s) => check_len(rows, s.len())?,
            None => {
                return Err(Error::InvalidArgument(
                    "fused_add_rms_norm_bf16_backward: dweight needs \
                     inv_rms_scratch"
                        .into(),
                ))
            }
        }
    }
    check(unsafe {
        morel_flow_fused_add_rms_norm_bf16_backward(
            summed.as_ptr(),
            weight.as_ptr(),
            grad_out.as_ptr(),
            dx.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            dresidual.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            dweight.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            inv_rms_scratch
                .map(|d| d.as_mut_ptr())
                .unwrap_or(ptr::null_mut()),
            rows_i,
            cols_i,
            eps,
            current_stream_ptr(),
        )
    })
}

/// bf16 silu_mul backward: gate/up bf16, grads f32. Either output
/// may be `None`.
pub fn silu_mul_bf16_backward(
    gate: &DeviceBufferU16,
    up: &DeviceBufferU16,
    grad_out: &DeviceBuffer,
    dgate: Option<&mut DeviceBuffer>,
    dup: Option<&mut DeviceBuffer>,
) -> Result<()> {
    check_len(gate.len(), up.len())?;
    check_len(gate.len(), grad_out.len())?;
    for d in [&dgate, &dup] {
        if let Some(d) = d {
            check_len(gate.len(), d.len())?;
        }
    }
    check(unsafe {
        morel_flow_silu_mul_bf16_backward(
            gate.as_ptr(),
            up.as_ptr(),
            grad_out.as_ptr(),
            dgate.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            dup.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            gate.len() as i64,
            current_stream_ptr(),
        )
    })
}

/// bf16 split SwiGLU forward: gu [rows, 2*hidden] -> bf16 out.
pub fn split_silu_mul_bf16(
    gu: &DeviceBufferU16,
    out: &mut DeviceBufferU16,
    rows: usize,
    hidden: usize,
) -> Result<()> {
    check_len(rows * 2 * hidden, gu.len())?;
    check_len(rows * hidden, out.len())?;
    check(unsafe {
        morel_flow_split_silu_mul_bf16(
            gu.as_ptr(),
            out.as_mut_ptr(),
            i32_of("rows", rows)?,
            dim_i32("hidden", hidden)?,
            current_stream_ptr(),
        )
    })
}

/// bf16 split SwiGLU backward: f32 grad_out -> f32 dgu.
pub fn split_silu_mul_bf16_backward(
    gu: &DeviceBufferU16,
    grad_out: &DeviceBuffer,
    dgu: &mut DeviceBuffer,
    rows: usize,
    hidden: usize,
) -> Result<()> {
    check_len(rows * 2 * hidden, gu.len())?;
    check_len(rows * hidden, grad_out.len())?;
    check_len(gu.len(), dgu.len())?;
    check(unsafe {
        morel_flow_split_silu_mul_bf16_backward(
            gu.as_ptr(),
            grad_out.as_ptr(),
            dgu.as_mut_ptr(),
            i32_of("rows", rows)?,
            dim_i32("hidden", hidden)?,
            current_stream_ptr(),
        )
    })
}

/// Fused cross-entropy forward (online logsumexp, no probs tensor):
/// writes `lse[rows]` (saved for backward) and `row_loss[rows]`.
pub fn cross_entropy_fused(
    logits: &DeviceBuffer,
    targets: &DeviceBufferU32,
    lse: &mut DeviceBuffer,
    row_loss: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, logits.len())?;
    check_len(rows, targets.len())?;
    check_len(rows, lse.len())?;
    check_len(rows, row_loss.len())?;
    check(unsafe {
        morel_flow_cross_entropy_fused_f32(
            logits.as_ptr(),
            targets.as_ptr(),
            lse.as_mut_ptr(),
            row_loss.as_mut_ptr(),
            rows_i,
            cols_i,
            current_stream_ptr(),
        )
    })
}

/// Fused CE backward: recomputes softmax from logits+lse in blocks;
/// `dlogits = (softmax - one_hot) * grad_scalar[0] / rows`.
#[allow(clippy::too_many_arguments)]
pub fn cross_entropy_fused_backward(
    logits: &DeviceBuffer,
    lse: &DeviceBuffer,
    targets: &DeviceBufferU32,
    grad_scalar: &DeviceBuffer,
    dlogits: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, logits.len())?;
    check_len(rows * cols, dlogits.len())?;
    check_len(rows, lse.len())?;
    check_len(rows, targets.len())?;
    check_len(1, grad_scalar.len())?;
    check(unsafe {
        morel_flow_cross_entropy_fused_backward_f32(
            logits.as_ptr(),
            lse.as_ptr(),
            targets.as_ptr(),
            grad_scalar.as_ptr(),
            dlogits.as_mut_ptr(),
            rows_i,
            cols_i,
            current_stream_ptr(),
        )
    })
}

/// Fused CE forward with bf16 logits (lse/row_loss f32).
pub fn cross_entropy_fused_bf16(
    logits: &DeviceBufferU16,
    targets: &DeviceBufferU32,
    lse: &mut DeviceBuffer,
    row_loss: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, logits.len())?;
    check_len(rows, targets.len())?;
    check_len(rows, lse.len())?;
    check_len(rows, row_loss.len())?;
    check(unsafe {
        morel_flow_cross_entropy_fused_bf16(
            logits.as_ptr(),
            targets.as_ptr(),
            lse.as_mut_ptr(),
            row_loss.as_mut_ptr(),
            rows_i,
            cols_i,
            current_stream_ptr(),
        )
    })
}

/// Fused CE backward with bf16 logits, f32 dlogits out.
#[allow(clippy::too_many_arguments)]
pub fn cross_entropy_fused_backward_bf16(
    logits: &DeviceBufferU16,
    lse: &DeviceBuffer,
    targets: &DeviceBufferU32,
    grad_scalar: &DeviceBuffer,
    dlogits: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let (rows_i, cols_i) = check_rows_cols_allow_zero_rows(rows, cols)?;
    check_len(rows * cols, logits.len())?;
    check_len(rows * cols, dlogits.len())?;
    check_len(rows, lse.len())?;
    check_len(rows, targets.len())?;
    check_len(1, grad_scalar.len())?;
    check(unsafe {
        morel_flow_cross_entropy_fused_backward_bf16(
            logits.as_ptr(),
            lse.as_ptr(),
            targets.as_ptr(),
            grad_scalar.as_ptr(),
            dlogits.as_mut_ptr(),
            rows_i,
            cols_i,
            current_stream_ptr(),
        )
    })
}

/// FlashAttention-style blocked causal attention forward (f32):
/// q/k/v/out [b,h,t,dh], dh <= 64; `lse` [b*h*t] saved for backward
/// (may be `None` for inference-only).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    lse: Option<&mut DeviceBuffer>,
    b: usize,
    h: usize,
    t: usize,
    dh: usize,
    scale: f32,
) -> Result<()> {
    if dh == 0 || dh > 64 {
        return Err(Error::NotImplemented(format!(
            "flash_attention dh {dh} outside supported 1..=64"
        )));
    }
    check_grid_y("flash_attention", b.checked_mul(h).unwrap_or(usize::MAX))?;
    check_len(b * h * t * dh, q.len())?;
    check_len(q.len(), k.len())?;
    check_len(q.len(), v.len())?;
    check_len(q.len(), out.len())?;
    if let Some(l) = &lse {
        check_len(b * h * t, l.len())?;
    }
    check(unsafe {
        morel_flow_flash_attention_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            out.as_mut_ptr(),
            lse.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            i32_of("batch", b)?,
            dim_i32("heads", h)?,
            i32_of("seq", t)?,
            dim_i32("dh", dh)?,
            scale,
            current_stream_ptr(),
        )
    })
}

/// FlashAttention backward. `dq` accumulates via atomicAdd and must
/// be zero-initialized by the caller; `dk`/`dv` are fully written.
/// `out`/`lse` are the forward outputs.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_backward(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    out: &DeviceBuffer,
    lse: &DeviceBuffer,
    dout: &DeviceBuffer,
    dq: &mut DeviceBuffer,
    dk: &mut DeviceBuffer,
    dv: &mut DeviceBuffer,
    b: usize,
    h: usize,
    t: usize,
    dh: usize,
    scale: f32,
) -> Result<()> {
    if dh == 0 || dh > 64 {
        return Err(Error::NotImplemented(format!(
            "flash_attention_backward dh {dh} outside supported 1..=64"
        )));
    }
    check_grid_y(
        "flash_attention_backward",
        b.checked_mul(h).unwrap_or(usize::MAX),
    )?;
    check_len(b * h * t * dh, q.len())?;
    for buf in [k, v, out, dout] {
        check_len(q.len(), buf.len())?;
    }
    check_len(b * h * t, lse.len())?;
    for buf in [&dq, &dk, &dv] {
        check_len(q.len(), buf.len())?;
    }
    check(unsafe {
        morel_flow_flash_attention_backward_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            out.as_ptr(),
            lse.as_ptr(),
            dout.as_ptr(),
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dv.as_mut_ptr(),
            i32_of("batch", b)?,
            dim_i32("heads", h)?,
            i32_of("seq", t)?,
            dim_i32("dh", dh)?,
            scale,
            current_stream_ptr(),
        )
    })
}

/// Workspace floats per (batch, head) for
/// [`delta_chunkwise_backward`]: 3*chunk*dh + 3*chunk*chunk +
/// 2*chunk (see kernel header layout).
pub fn delta_chunkwise_workspace_len(chunk: usize, dh: usize) -> usize {
    3 * chunk * dh + 3 * chunk * chunk + 2 * chunk
}

/// Complete fused delta chunkwise forward (see kernel header for the
/// math and equivalence notes). q/k/v/out [batch,heads,seq,dh],
/// beta [batch,seq], alpha [batch,heads,seq], dh <= 64,
/// chunk <= 128. `e_saved`/`state_snap` optionally save backward
/// state (either may be `None` for inference).
#[allow(clippy::too_many_arguments)]
pub fn delta_chunkwise(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    beta: &DeviceBuffer,
    alpha: &DeviceBuffer,
    out: &mut DeviceBuffer,
    e_saved: Option<&mut DeviceBuffer>,
    state_snap: Option<&mut DeviceBuffer>,
    batch: usize,
    heads: usize,
    seq: usize,
    chunk: usize,
    dh: usize,
) -> Result<()> {
    if dh == 0 || dh > 64 || chunk == 0 || chunk > 128 {
        return Err(Error::NotImplemented(format!(
            "delta_chunkwise dh {dh} / chunk {chunk} outside supported \
             dh 1..=64, chunk 1..=128"
        )));
    }
    check_len(batch * heads * seq * dh, q.len())?;
    check_len(q.len(), k.len())?;
    check_len(q.len(), v.len())?;
    check_len(q.len(), out.len())?;
    check_len(batch * seq, beta.len())?;
    check_len(batch * heads * seq, alpha.len())?;
    if let Some(e) = &e_saved {
        check_len(q.len(), e.len())?;
    }
    if let Some(s) = &state_snap {
        let nchunk = seq.div_ceil(chunk);
        check_len(batch * heads * nchunk * dh * dh, s.len())?;
    }
    check(unsafe {
        morel_flow_delta_chunkwise_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            beta.as_ptr(),
            alpha.as_ptr(),
            out.as_mut_ptr(),
            e_saved.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            state_snap.map(|d| d.as_mut_ptr()).unwrap_or(ptr::null_mut()),
            i32_of("batch", batch)?,
            dim_i32("heads", heads)?,
            i32_of("seq", seq)?,
            dim_i32("chunk", chunk)?,
            dim_i32("dh", dh)?,
            current_stream_ptr(),
        )
    })
}

/// Fused delta chunkwise backward. Requires `e_saved`/`state_snap`
/// from the forward; `dbeta` [batch,seq] accumulates over heads via
/// atomicAdd and must be zero-initialized by the caller;
/// dq/dk/dv/dalpha are fully written. `workspace` must hold
/// `batch*heads*delta_chunkwise_workspace_len(chunk, dh)` floats.
#[allow(clippy::too_many_arguments)]
pub fn delta_chunkwise_backward(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    beta: &DeviceBuffer,
    alpha: &DeviceBuffer,
    e_saved: &DeviceBuffer,
    state_snap: &DeviceBuffer,
    dout: &DeviceBuffer,
    dq: &mut DeviceBuffer,
    dk: &mut DeviceBuffer,
    dv: &mut DeviceBuffer,
    dbeta: &mut DeviceBuffer,
    dalpha: &mut DeviceBuffer,
    workspace: &mut DeviceBuffer,
    batch: usize,
    heads: usize,
    seq: usize,
    chunk: usize,
    dh: usize,
) -> Result<()> {
    if dh == 0 || dh > 64 || chunk == 0 || chunk > 128 {
        return Err(Error::NotImplemented(format!(
            "delta_chunkwise_backward dh {dh} / chunk {chunk} outside \
             supported dh 1..=64, chunk 1..=128"
        )));
    }
    check_len(batch * heads * seq * dh, q.len())?;
    for buf in [k, v, e_saved, dout] {
        check_len(q.len(), buf.len())?;
    }
    check_len(batch * seq, beta.len())?;
    check_len(batch * seq, dbeta.len())?;
    check_len(batch * heads * seq, alpha.len())?;
    check_len(alpha.len(), dalpha.len())?;
    let nchunk = seq.div_ceil(chunk);
    check_len(batch * heads * nchunk * dh * dh, state_snap.len())?;
    for buf in [&dq, &dk, &dv] {
        check_len(q.len(), buf.len())?;
    }
    check_len(
        batch * heads * delta_chunkwise_workspace_len(chunk, dh),
        workspace.len(),
    )?;
    check(unsafe {
        morel_flow_delta_chunkwise_backward_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            beta.as_ptr(),
            alpha.as_ptr(),
            e_saved.as_ptr(),
            state_snap.as_ptr(),
            dout.as_ptr(),
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dv.as_mut_ptr(),
            dbeta.as_mut_ptr(),
            dalpha.as_mut_ptr(),
            workspace.as_mut_ptr(),
            i32_of("batch", batch)?,
            dim_i32("heads", heads)?,
            i32_of("seq", seq)?,
            dim_i32("chunk", chunk)?,
            dim_i32("dh", dh)?,
            current_stream_ptr(),
        )
    })
}

/// Grad-clip squared-norm partials for one grad buffer:
/// `partials` must hold [`GRAD_NORM_BLOCKS`] floats.
pub const GRAD_NORM_BLOCKS: usize = 256;

pub fn grad_norm_sq_partials(
    grad: &DeviceBuffer,
    partials: &mut DeviceBuffer,
) -> Result<()> {
    check_len(GRAD_NORM_BLOCKS, partials.len())?;
    check(unsafe {
        morel_flow_grad_norm_sq_partials_f32(
            grad.as_ptr(),
            partials.as_mut_ptr(),
            grad.len() as i64,
            current_stream_ptr(),
        )
    })
}

/// Reduce grad-norm partials (any count) to `total_sq[0]`.
pub fn grad_norm_reduce(
    partials: &DeviceBuffer,
    total_sq: &mut DeviceBuffer,
) -> Result<()> {
    check_len(1, total_sq.len())?;
    check(unsafe {
        morel_flow_grad_norm_reduce_f32(
            partials.as_ptr(),
            total_sq.as_mut_ptr(),
            partials.len() as i64,
            current_stream_ptr(),
        )
    })
}

/// In-place grad clip scale: multiplies `grad` by
/// min(1, max_norm/(sqrt(total_sq[0])+1e-6)), computed on device.
pub fn grad_clip_scale(
    grad: &DeviceBuffer,
    total_sq: &DeviceBuffer,
    max_norm: f32,
) -> Result<()> {
    check_len(1, total_sq.len())?;
    if !(max_norm > 0.0) || !max_norm.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "grad_clip_scale max_norm {max_norm} must be positive finite"
        )));
    }
    check(unsafe {
        morel_flow_grad_clip_scale_f32(
            grad.as_ptr() as *mut f32,
            total_sq.as_ptr(),
            max_norm,
            grad.len() as i64,
            current_stream_ptr(),
        )
    })
}

// --- packed multi-tensor optimizer ops + graph capture ---------------------
//
// Descriptor tables are cached by content (thread-local, last 64):
// parameter/moment/grad-slot addresses repeat every step, so the
// steady state uploads nothing and launches exactly one kernel per
// packed op. A cache miss uploads once (blocking copy, setup-time
// cost, counted in the launch profile); a miss during graph
// capture is an explicit error — pre-warm one step so descriptors
// are resident before capturing, exactly like allocator blocks.
// Cache holds the last 64 tables; do not churn more than that many
// distinct tables while a captured graph referencing one is live
// (training uses 3: grad-accum, clip, AdamW; the headroom exists so
// unrelated packed ops earlier in the process — e.g. the --check
// suite's packed-optimizer cases — cannot evict the training tables
// between graph warmup and capture, which a last-8 cache allowed).
// Eviction drops the Rc, returning the block to the caching
// allocator for reuse; a live graph capturing that address would
// then read whatever reuses it, hence the churn limit.

thread_local! {
    static DESC_CACHE: std::cell::RefCell<Vec<(Vec<u8>, std::rc::Rc<DeviceBufferU32>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Descriptor table that missed during graph capture, stashed
    /// so the caller can upload it after aborting capture and
    /// retry: the retry's allocation sequence repeats, so the
    /// same table is requested and now hits. This two-pass
    /// capture is necessary because grad-accumulation src
    /// addresses cycle through allocator blocks with a period
    /// longer than the descriptor cache, so no amount of warmup
    /// guarantees the capture-time table is already resident
    /// (reproduced on host with stub kernels).
    static PENDING_DESC: std::cell::RefCell<Option<Vec<u8>>> =
        const { std::cell::RefCell::new(None) };
}

/// Upload a descriptor table stashed by a capture-time miss
/// (see PENDING_DESC). Call after aborting the failed capture,
/// before retrying it. Returns whether a table was pending.
pub fn flush_pending_descriptor() -> Result<bool> {
    let pending = PENDING_DESC.with(|p| p.borrow_mut().take());
    match pending {
        None => Ok(false),
        Some(bytes) => {
            ensure_capture_desc_staging(bytes.len())?;
            upload_descriptor_bytes(bytes)?;
            Ok(true)
        }
    }
}

// Capture-time descriptor staging: grad-accumulation descriptor
// src addresses cycle through allocator blocks with a period
// longer than the descriptor cache, so the capture-time table is
// generally NOT resident even after warmup, and retrying capture
// does not repeat the table (unwind free order permutes the
// allocator buckets; 40 retries all missed on host with stub
// kernels). Instead, a capture-time miss copies the table into a
// pinned staging slot and records an async H2D copy into a
// preallocated device buffer as part of the graph; replay
// re-executes the copy and the packed kernel against the same
// intermediate addresses, so the table stays correct. Each
// captured copy needs its own pinned slot (the copy node reads
// pinned memory at replay time), hence a ring of slots; the
// device buffer is shared because copies and kernels are
// stream-ordered. Slots are preallocated outside capture
// (hipHostMalloc is illegal inside); overwriting a slot still
// referenced by a live graph corrupts its replay, so a live
// graph may contain at most CAPTURE_DESC_SLOTS capture-miss
// tables (whole-step graph at accum 16 needs 16).
const CAPTURE_DESC_SLOTS: usize = 32;
const CAPTURE_DESC_SLOT_BYTES: usize = 64 * 1024;

struct CaptureDescStaging {
    pinned: Vec<*mut u8>,
    next_slot: usize,
    device: std::rc::Rc<DeviceBufferU32>,
}

thread_local! {
    static CAPTURE_DESC: std::cell::RefCell<Option<CaptureDescStaging>> =
        const { std::cell::RefCell::new(None) };
}

/// Preallocate capture descriptor staging (pinned ring + device
/// buffer) sized for tables up to `bytes`. Outside capture only;
/// called on every non-capture descriptor upload so staging is
/// ready before any capture starts.
fn ensure_capture_desc_staging(bytes: usize) -> Result<()> {
    if capture_active() {
        return Ok(());
    }
    let need_words = bytes.div_ceil(4).max(CAPTURE_DESC_SLOT_BYTES / 4);
    CAPTURE_DESC.with(|c| {
        let mut slot = c.borrow_mut();
        let ready = slot
            .as_ref()
            .is_some_and(|st| st.device.len() >= need_words);
        if ready {
            return Ok(());
        }
        let mut pinned = Vec::with_capacity(CAPTURE_DESC_SLOTS);
        for _ in 0..CAPTURE_DESC_SLOTS {
            let mut raw: *mut c_void = ptr::null_mut();
            check(unsafe {
                hipHostMalloc(&mut raw, need_words * 4, 0)
            })?;
            pinned.push(raw as *mut u8);
        }
        if let Some(old) = slot.take() {
            for p in old.pinned {
                unsafe {
                    let _ = hipHostFree(p as *mut c_void);
                }
            }
        }
        *slot = Some(CaptureDescStaging {
            pinned,
            next_slot: 0,
            device: std::rc::Rc::new(DeviceBufferU32::new(need_words)?),
        });
        Ok(())
    })
}

/// Capture-time descriptor miss: stage the table through pinned
/// memory and record the H2D copy in the graph. Errors (with the
/// table stashed for flush + retry) only if staging was never
/// preallocated or the table exceeds the slot size.
fn capture_descriptor_bytes(bytes: &[u8]) -> Result<std::rc::Rc<DeviceBufferU32>> {
    CAPTURE_DESC.with(|c| {
        let mut slot = c.borrow_mut();
        let Some(st) = slot.as_mut() else {
            return Err(Error::InvalidArgument(
                "descriptor staging not preallocated before capture".into(),
            ));
        };
        if bytes.len() > st.device.len() * 4 {
            return Err(Error::InvalidArgument(format!(
                "descriptor table {} bytes exceeds capture staging {} bytes",
                bytes.len(),
                st.device.len() * 4
            )));
        }
        let pinned = st.pinned[st.next_slot];
        st.next_slot = (st.next_slot + 1) % CAPTURE_DESC_SLOTS;
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), pinned, bytes.len());
            check(hipMemcpyAsync(
                st.device.as_ptr() as *mut c_void,
                pinned as *const c_void,
                bytes.len(),
                HIP_MEMCPY_HOST_TO_DEVICE,
                current_stream_ptr(),
            ))?;
        }
        crate::tensor::launch_profile::record(
            crate::tensor::launch_profile::Category::CopySync,
            1,
            bytes.len() as u64,
        );
        Ok(st.device.clone())
    })
}

fn upload_descriptors<T: Copy>(descs: &[T]) -> Result<std::rc::Rc<DeviceBufferU32>> {
    let bytes: Vec<u8> = unsafe {
        std::slice::from_raw_parts(
            descs.as_ptr() as *const u8,
            std::mem::size_of_val(descs),
        )
    }
    .to_vec();
    upload_descriptor_bytes(bytes)
}

fn upload_descriptor_bytes(bytes: Vec<u8>) -> Result<std::rc::Rc<DeviceBufferU32>> {
    if let Some(hit) = DESC_CACHE.with(|c| {
        let mut cache = c.borrow_mut();
        cache
            .iter()
            .position(|(b, _)| *b == bytes)
            .map(|pos| {
                let entry = cache.remove(pos);
                let buf = entry.1.clone();
                cache.push(entry); // LRU touch
                buf
            })
    }) {
        return Ok(hit);
    }
    if capture_active() {
        return match capture_descriptor_bytes(&bytes) {
            Ok(buf) => Ok(buf),
            Err(e) => {
                PENDING_DESC.with(|p| *p.borrow_mut() = Some(bytes));
                Err(Error::InvalidArgument(format!(
                    "packed optimizer descriptor table not resident during \
                     HIP Graph capture and staging unavailable ({e}); table \
                     stashed for flush_pending_descriptor() + capture retry"
                )))
            }
        };
    }
    ensure_capture_desc_staging(bytes.len())?;
    let words: Vec<u32> = bytes
        .chunks(4)
        .map(|c| {
            let mut w = [0u8; 4];
            w[..c.len()].copy_from_slice(c);
            u32::from_ne_bytes(w)
        })
        .collect();
    crate::tensor::launch_profile::record_sync();
    crate::tensor::launch_profile::record(
        crate::tensor::launch_profile::Category::CopySync,
        1,
        bytes.len() as u64,
    );
    // Evict LRU first and reuse its buffer in place when solely
    // owned and large enough, so the live descriptor-block count
    // (and thus the allocator sequence) stays constant.
    let evicted = DESC_CACHE.with(|c| {
        let mut cache = c.borrow_mut();
        if cache.len() >= 32 {
            Some(cache.remove(0).1)
        } else {
            None
        }
    });
    let buf = match evicted {
        Some(old)
            if std::rc::Rc::strong_count(&old) == 1 && old.len() >= words.len() =>
        {
            old.copy_prefix_from_host(&words)?;
            old
        }
        _ => std::rc::Rc::new(DeviceBufferU32::from_host(&words)?),
    };
    DESC_CACHE.with(|c| {
        c.borrow_mut().push((bytes, buf.clone()));
    });
    Ok(buf)
}

/// Validate one packed descriptor plan: offsets contiguous from 0,
/// every `n > 0`, sum == `total`. `ptr_ok[i]` is the non-null check
/// for descriptor i's pointers (collected by the caller, which knows
/// the descriptor type).
fn packed_plan_ok(plan: &[(i64, i64, bool)], total: i64) -> Result<()> {
    let mut expect = 0i64;
    for (i, &(offset, n, ptr_ok)) in plan.iter().enumerate() {
        if !ptr_ok {
            return Err(Error::InvalidArgument(format!(
                "packed op descriptor {i}: null device pointer"
            )));
        }
        if n <= 0 || offset != expect {
            return Err(Error::InvalidArgument(format!(
                "packed op descriptor {i}: offset {offset} n {n}, \
                 expected contiguous offset {expect} with n > 0"
            )));
        }
        expect = expect.checked_add(n).ok_or_else(|| {
            Error::InvalidArgument("packed op: total overflow".into())
        })?;
    }
    if expect != total {
        return Err(Error::InvalidArgument(format!(
            "packed op: descriptors cover {expect} elements, total is {total}"
        )));
    }
    Ok(())
}

fn packed_total_ok(ndesc: usize, total: i64) -> Result<i32> {
    if ndesc == 0 || total <= 0 {
        return Err(Error::InvalidArgument(format!(
            "packed op: ndesc {ndesc} / total {total} must be positive"
        )));
    }
    i32::try_from(ndesc).map_err(|_| Error::InvalidArgument("packed op: too many descriptors".into()))
}

/// `dst[i] += src[i]` over all descriptors in one launch.
pub fn packed_add(descs: &[PackedAddDesc], total: i64) -> Result<()> {
    let ndesc = packed_total_ok(descs.len(), total)?;
    packed_plan_ok(
        &descs
            .iter()
            .map(|d| (d.offset, d.n, !d.dst.is_null() && !d.src.is_null()))
            .collect::<Vec<_>>(),
        total,
    )?;
    let buf = upload_descriptors(descs)?;
    check(unsafe {
        morel_flow_packed_add_f32(
            buf.as_ptr() as *const PackedAddDesc,
            ndesc,
            total,
            current_stream_ptr(),
        )
    })
}

/// AdamW over all descriptors (per-descriptor weight decay) in one
/// launch. Semantics identical to [`adamw_f32`] per tensor.
#[allow(clippy::too_many_arguments)]
pub fn adamw_packed(
    descs: &[PackedAdamwDesc],
    total: i64,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bias_correction1: f32,
    bias_correction2: f32,
) -> Result<()> {
    let ndesc = packed_total_ok(descs.len(), total)?;
    packed_plan_ok(
        &descs
            .iter()
            .map(|d| {
                (
                    d.offset,
                    d.n,
                    !d.param.is_null()
                        && !d.grad.is_null()
                        && !d.exp_avg.is_null()
                        && !d.exp_avg_sq.is_null(),
                )
            })
            .collect::<Vec<_>>(),
        total,
    )?;
    let buf = upload_descriptors(descs)?;
    check(unsafe {
        morel_flow_adamw_packed_f32(
            buf.as_ptr() as *const PackedAdamwDesc,
            ndesc,
            total,
            lr,
            beta1,
            beta2,
            eps,
            bias_correction1,
            bias_correction2,
            current_stream_ptr(),
        )
    })
}

/// Packed grad clip: norm partials + reduce + scale = 3 launches
/// total (vs 2 per grad buffer), all device-side and capture-legal.
/// Returns nothing; `total_sq` (1 float) holds the squared norm for
/// optional readback outside capture.
pub fn grad_clip_packed(
    descs: &[PackedGradDesc],
    total: i64,
    partials: &mut DeviceBuffer,
    total_sq: &mut DeviceBuffer,
    max_norm: f32,
) -> Result<()> {
    let ndesc = packed_total_ok(descs.len(), total)?;
    packed_plan_ok(
        &descs
            .iter()
            .map(|d| (d.offset, d.n, !d.grad.is_null()))
            .collect::<Vec<_>>(),
        total,
    )?;
    check_len(1, total_sq.len())?;
    if partials.is_empty() {
        return Err(Error::InvalidArgument(
            "grad_clip_packed: partials buffer empty".into(),
        ));
    }
    if !(max_norm > 0.0) || !max_norm.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "grad_clip_packed max_norm {max_norm} must be positive finite"
        )));
    }
    let buf = upload_descriptors(descs)?;
    let nblocks = partials.len() as i32;
    check(unsafe {
        morel_flow_grad_norm_packed_f32(
            buf.as_ptr() as *const PackedGradDesc,
            ndesc,
            total,
            partials.as_mut_ptr(),
            nblocks,
            current_stream_ptr(),
        )
    })?;
    check(unsafe {
        morel_flow_grad_norm_reduce_packed_f32(
            partials.as_ptr(),
            nblocks,
            total_sq.as_mut_ptr(),
            current_stream_ptr(),
        )
    })?;
    check(unsafe {
        morel_flow_grad_scale_packed_f32(
            buf.as_ptr() as *const PackedGradDesc,
            ndesc,
            total,
            total_sq.as_ptr(),
            max_norm,
            current_stream_ptr(),
        )
    })
}

// --- whole-step HIP Graph: when may it be on by default? --------------------
//
// Default-on criteria (ALL must hold; `graph_decision` is the
// executable form, this comment is the rationale):
// 1. Static shape: batch/seq/accum (and therefore every launch
//    config and allocation size) identical on every replay.
// 2. ids/targets pre-uploaded into persistent device buffers and
//    updated OUTSIDE the graph (PreuploadedBatch / pinned
//    pre-upload); no per-step host upload inside the region.
// 3. Enough identical capture-shaped warmup steps that the caching
//    allocator holds every block the step needs (capture is
//    cache-only; a miss is a loud error) and the packed-descriptor
//    cache has stabilized. Default minimum 40: the descriptor LRU
//    holds 32 tables and grad-accumulation src addresses cycle
//    while the allocator grows, which host stub runs showed needs
//    tens of identical steps to settle (graph-check uses 40).
//    Fewer warmups may work; the default does not gamble card time
//    on it, and the minimum is a field, not a constant, so a
//    validated shorter warmup can be adopted explicitly.
// 4. No host synchronization or readback inside the region: loss
//    `.item()`, clip-norm readback, and logging stay outside
//    (clip/AdamW themselves are pure device launches and capture
//    as-is).
// Failure policy: capture/replay failure is ALWAYS an explicit
// error (`capture_graph` tears down and returns it). There is no
// silent fallback to uncaptured execution in any mode — a caller
// that chooses to continue uncaptured after a failure must do so
// as a visible, logged decision, because silently losing the
// graph also silently loses the launch-overhead budget the
// throughput target assumes. `MOREL_FLOW_GRAPH=off` is the
// explicit opt-out; `=on` forces graph use and turns any unmet
// criterion into an error instead of a skip; unset/`auto` uses
// the graph exactly when the criteria hold and logs the blockers
// when they do not. NOTE: whole-step graph has not run on GPU
// yet; these criteria gate the attempt, they do not claim it.

/// Default minimum capture-shaped warmup steps before whole-step
/// graph capture (see criteria above).
pub const GRAPH_MIN_WARMUP_STEPS: usize = 40;

/// `MOREL_FLOW_GRAPH` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphMode {
    /// Use the graph iff every criterion holds; log blockers and
    /// run uncaptured otherwise.
    Auto,
    /// Force graph use; unmet criteria are an explicit error.
    On,
    /// Never capture (explicit opt-out).
    Off,
}

impl GraphMode {
    pub fn parse(value: &str) -> Result<GraphMode> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(GraphMode::Auto),
            "on" | "1" | "true" | "force" => Ok(GraphMode::On),
            "off" | "0" | "false" | "never" => Ok(GraphMode::Off),
            other => Err(Error::InvalidArgument(format!(
                "MOREL_FLOW_GRAPH={other:?} is not auto|on|off"
            ))),
        }
    }

    /// From `MOREL_FLOW_GRAPH` (unset = Auto). An unparseable
    /// value is an explicit error, never a guessed default.
    pub fn from_env() -> Result<GraphMode> {
        match std::env::var("MOREL_FLOW_GRAPH") {
            Ok(v) => GraphMode::parse(&v),
            Err(_) => Ok(GraphMode::Auto),
        }
    }
}

/// The whole-step graph criteria as data (see section notes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphEligibility {
    /// batch/seq/accum fixed across replays.
    pub static_shape: bool,
    /// ids/targets in persistent buffers, updated outside capture.
    pub preuploaded_ids: bool,
    /// Identical capture-shaped warmup steps already run.
    pub warmup_steps_done: usize,
    /// Required warmups (default `GRAPH_MIN_WARMUP_STEPS`).
    pub min_warmup_steps: usize,
    /// Caller asserts no `.item()`/`.data()`/sync inside region.
    pub host_sync_in_region: bool,
    /// Clip norm readback inside region (must be false).
    pub clip_readback_in_region: bool,
}

impl GraphEligibility {
    /// Eligibility from a validated capture plan plus the two
    /// facts a plan cannot prove: shapes really are static across
    /// replays, and how many capture-shaped warmups actually ran.
    pub fn from_plan(
        plan: &crate::tensor::graph_capture::GraphCapturePlan,
        static_shape: bool,
        warmup_steps_done: usize,
    ) -> GraphEligibility {
        GraphEligibility {
            static_shape,
            preuploaded_ids: plan.preuploaded_ids,
            warmup_steps_done,
            min_warmup_steps: GRAPH_MIN_WARMUP_STEPS,
            host_sync_in_region: plan.host_sync_in_region,
            clip_readback_in_region: plan.clip_readback_in_region,
        }
    }

    /// Every unmet criterion, named. Empty = eligible.
    pub fn blockers(&self) -> Vec<String> {
        let mut blockers = Vec::new();
        if !self.static_shape {
            blockers.push(
                "shape is not static across replays (batch/seq/accum must be fixed)".into(),
            );
        }
        if !self.preuploaded_ids {
            blockers.push(
                "ids/targets are not pre-uploaded into persistent buffers".into(),
            );
        }
        if self.warmup_steps_done < self.min_warmup_steps {
            blockers.push(format!(
                "only {} capture-shaped warmup steps run, {} required \
                 (allocator + descriptor cache stabilization)",
                self.warmup_steps_done, self.min_warmup_steps
            ));
        }
        if self.host_sync_in_region {
            blockers.push("host sync/readback inside the captured region".into());
        }
        if self.clip_readback_in_region {
            blockers.push("clip norm readback inside the captured region".into());
        }
        blockers
    }

    pub fn is_eligible(&self) -> bool {
        self.blockers().is_empty()
    }
}

/// Outcome of `graph_decision`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphDecision {
    UseGraph,
    /// Run uncaptured; reasons are for the log, never silent.
    SkipGraph { reasons: Vec<String> },
}

/// Pure decision: mode + eligibility -> use/skip/error.
/// `On` + any blocker = explicit error listing every blocker.
pub fn graph_decision(mode: GraphMode, eligibility: &GraphEligibility) -> Result<GraphDecision> {
    match mode {
        GraphMode::Off => Ok(GraphDecision::SkipGraph {
            reasons: vec!["MOREL_FLOW_GRAPH=off".into()],
        }),
        GraphMode::On => {
            let blockers = eligibility.blockers();
            if blockers.is_empty() {
                Ok(GraphDecision::UseGraph)
            } else {
                Err(Error::InvalidArgument(format!(
                    "MOREL_FLOW_GRAPH=on but whole-step graph criteria are \
                     unmet: {}",
                    blockers.join("; ")
                )))
            }
        }
        GraphMode::Auto => {
            let blockers = eligibility.blockers();
            if blockers.is_empty() {
                Ok(GraphDecision::UseGraph)
            } else {
                Ok(GraphDecision::SkipGraph { reasons: blockers })
            }
        }
    }
}

/// `graph_decision` with the mode from the environment, logging
/// the outcome either way (a skipped graph is a visible decision,
/// not a silent one).
pub fn decide_graph(eligibility: &GraphEligibility) -> Result<GraphDecision> {
    let mode = GraphMode::from_env()?;
    let decision = graph_decision(mode, eligibility)?;
    match &decision {
        GraphDecision::UseGraph => crate::log_info!(
            "rocm",
            "whole-step HIP Graph enabled",
            mode = format!("{mode:?}"),
            warmup_steps = eligibility.warmup_steps_done
        ),
        GraphDecision::SkipGraph { reasons } => crate::log_warn!(
            "rocm",
            "whole-step HIP Graph not used; running uncaptured",
            mode = format!("{mode:?}"),
            reasons = reasons.join("; ")
        ),
    }
    Ok(decision)
}

/// Capture `region` (one training micro-batch or step) into a
/// replayable HIP graph under a validated plan. The region runs on
/// `stream` (made current for the call); everything it launches is
/// recorded, not executed. On any error — plan validation, region
/// failure, HIP capture failure — the capture is torn down and the
/// error returned explicitly. There is no silent fallback to
/// uncaptured execution: the caller decides whether to retry
/// uncaptured, loudly.
///
/// Preconditions (see `tensor::graph_capture::GraphCapturePlan`):
/// identical warmup steps already run, ids/targets pre-uploaded and
/// updated outside capture, no host sync/readback inside, packed
/// descriptors resident. Replay with [`GraphExec::launch`] after
/// updating the pre-uploaded batch contents outside the graph.
/// NOTE: not yet run on GPU; verify replay-vs-uncaptured loss/grad
/// equality on hardware before trusting tok/s from replay.
pub fn capture_graph<F>(
    stream: &Stream,
    plan: &crate::tensor::graph_capture::GraphCapturePlan,
    machine: &mut crate::tensor::graph_capture::GraphCaptureMachine,
    region: F,
) -> Result<GraphExec>
where
    F: FnOnce() -> Result<()>,
{
    plan.validate()?;
    machine.begin_capture()?;
    let _guard = stream.make_current();
    if let Err(e) = stream.begin_capture() {
        machine.fail();
        return Err(e);
    }
    // Tensor ops panic on dispatch failure; a panic inside capture
    // must still tear the capture down before propagating.
    let region_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(region));
    let region_result = match region_result {
        Ok(r) => r,
        Err(payload) => {
            let _ = stream.end_capture();
            machine.fail();
            std::panic::resume_unwind(payload);
        }
    };
    match region_result {
        Ok(()) => match stream.end_capture() {
            Ok(exec) => {
                machine.finish_capture()?;
                Ok(exec)
            }
            Err(e) => {
                machine.fail();
                Err(e)
            }
        },
        Err(e) => {
            // Tear the capture down (discard the partial graph) so
            // the stream/allocator return to a clean state, then
            // surface the region's error unchanged.
            let _ = stream.end_capture();
            machine.fail();
            Err(e)
        }
    }
}

#[cfg(test)]
mod system_layer_tests {
    //! Pure-logic tests for the allocator policy, pinned switch
    //! parsing, and graph decision. No HIP calls: these run on
    //! any host that can link the crate (stub libamdhip64 counts).
    use super::*;

    #[test]
    fn best_fit_prefers_exact_then_smallest_within_slack() {
        let mut buckets = CacheBuckets::default();
        buckets.put(0x1000, 8192);
        buckets.put(0x2000, 4096);
        buckets.put(0x3000, 1 << 20);
        // Exact class wins even though larger blocks exist.
        assert_eq!(buckets.take_best_fit(4096, reuse_max_capacity(4096)), Some((0x2000, 4096)));
        // No exact: smallest block within slack (4096+4096 slack
        // reaches 8192, not 1MiB).
        assert_eq!(buckets.take_best_fit(4096, reuse_max_capacity(4096)), Some((0x1000, 8192)));
        // 1MiB block is beyond slack for a 4096 request: miss, and
        // the block stays cached for a request that fits it.
        assert_eq!(buckets.take_best_fit(4096, reuse_max_capacity(4096)), None);
        assert_eq!(buckets.bytes_cached, 1 << 20);
        assert_eq!(buckets.largest_block(), 1 << 20);
        // Exact-only mode (best_fit off) passes max == class.
        assert_eq!(buckets.take_best_fit(4096, 4096), None);
        assert_eq!(buckets.take_best_fit(1 << 20, 1 << 20), Some((0x3000, 1 << 20)));
        assert_eq!(buckets.blocks, 0);
    }

    #[test]
    fn reuse_slack_is_bounded() {
        assert_eq!(reuse_max_capacity(512), 512 + 4096);
        assert_eq!(reuse_max_capacity(1 << 20), (1 << 20) + (256 << 10));
        // Large classes: slack capped at 1MiB so a logits-sized
        // block is never handed to a much smaller request.
        assert_eq!(reuse_max_capacity(64 << 20), (64 << 20) + (1 << 20));
    }

    #[test]
    fn trim_evicts_largest_first() {
        let mut buckets = CacheBuckets::default();
        buckets.put(0x1000, 4096);
        buckets.put(0x2000, 1 << 20);
        buckets.put(0x3000, 8192);
        buckets.put(0x4000, 2 << 20);
        let evicted = buckets.trim_to(16 << 10);
        assert_eq!(evicted, vec![(0x4000, 2 << 20), (0x2000, 1 << 20)]);
        assert_eq!(buckets.bytes_cached, 4096 + 8192);
        // Already under the limit: no-op.
        assert!(buckets.trim_to(16 << 10).is_empty());
        // Trim to zero drains everything.
        assert_eq!(buckets.trim_to(0).len(), 2);
        assert_eq!(buckets.bytes_cached, 0);
    }

    #[test]
    fn stats_fragmentation_accounting() {
        let stats = AllocatorStats {
            bytes_allocated: 900,
            bytes_live: 1000,
            bytes_cached: 1000,
            ..AllocatorStats::default()
        };
        assert_eq!(stats.bytes_reserved(), 2000);
        assert_eq!(stats.internal_fragmentation_bytes(), 100);
        assert!((stats.fragmentation_ratio() - 0.55).abs() < 1e-12);
        assert_eq!(AllocatorStats::default().fragmentation_ratio(), 0.0);
    }

    #[test]
    fn env_bool_parsing() {
        for (v, want) in [
            ("1", Some(true)),
            ("ON", Some(true)),
            (" true ", Some(true)),
            ("0", Some(false)),
            ("off", Some(false)),
            ("No", Some(false)),
            ("maybe", None),
            ("", None),
        ] {
            assert_eq!(parse_env_bool(v), want, "{v:?}");
        }
    }

    fn eligible() -> GraphEligibility {
        GraphEligibility {
            static_shape: true,
            preuploaded_ids: true,
            warmup_steps_done: GRAPH_MIN_WARMUP_STEPS,
            min_warmup_steps: GRAPH_MIN_WARMUP_STEPS,
            host_sync_in_region: false,
            clip_readback_in_region: false,
        }
    }

    #[test]
    fn graph_decision_modes() {
        assert_eq!(
            graph_decision(GraphMode::Auto, &eligible()).unwrap(),
            GraphDecision::UseGraph
        );
        assert_eq!(
            graph_decision(GraphMode::On, &eligible()).unwrap(),
            GraphDecision::UseGraph
        );
        // Off skips even when eligible, with the reason named.
        match graph_decision(GraphMode::Off, &eligible()).unwrap() {
            GraphDecision::SkipGraph { reasons } => {
                assert!(reasons[0].contains("MOREL_FLOW_GRAPH=off"))
            }
            other => panic!("expected skip, got {other:?}"),
        }
        // Auto + blockers: skip with every blocker named.
        let mut bad = eligible();
        bad.static_shape = false;
        bad.warmup_steps_done = 3;
        bad.clip_readback_in_region = true;
        match graph_decision(GraphMode::Auto, &bad).unwrap() {
            GraphDecision::SkipGraph { reasons } => assert_eq!(reasons.len(), 3),
            other => panic!("expected skip, got {other:?}"),
        }
        // On + blockers: explicit error, never a silent skip.
        let err = graph_decision(GraphMode::On, &bad).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("MOREL_FLOW_GRAPH=on"), "{msg}");
        assert!(msg.contains("warmup"), "{msg}");
    }

    #[test]
    fn graph_mode_parsing_is_explicit() {
        assert_eq!(GraphMode::parse("auto").unwrap(), GraphMode::Auto);
        assert_eq!(GraphMode::parse(" ON ").unwrap(), GraphMode::On);
        assert_eq!(GraphMode::parse("off").unwrap(), GraphMode::Off);
        assert!(GraphMode::parse("sometimes").is_err());
    }
}
