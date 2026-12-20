//! Built-in MoreL Flash model: `delta2-hybrid2-decayaf`, the current
//! MoreL architecture, ported 1:1 from `morel-bakeoff/model.py`
//! (`arch="delta2-hybrid2-decayaf"`, `--heads 16`).
//!
//! Architecture (default config): vocab 32768, d 1024, 20 layers,
//! 16 heads (dh 64), SwiGLU ffn 2816, GDN chunk 128, max_pos 8192,
//! tied embedding/head, **no positional encoding** (decayaf is not in
//! model.py's sinusoidal list; position enters only through the
//! recurrence and through RoPE in the Transformer layers).
//!
//! Layer mix (hybrid2): layers with `i % 2 == 1` are
//! [`TransformerBlock`]s (causal attention + RoPE), the rest are
//! [`MoreLBlock`]s (gated-delta-rule memory with an alpha floor).
//! That is 10 + 10 at the default depth.
//!
//! MoreLBlock (decayaf path of model.py, exactly):
//! ```text
//! h     = RMSNorm(x)
//! q, k  = tanh(Wqkv h)[q], tanh(Wqkv h)[k]     v = Wqkv h[v]  (no tanh)
//! beta  = sigmoid(Ww h[..., :1] + 2) * 0.95     (Ww zero-init)
//! alpha = 0.9 + 0.099 * sigmoid(Walpha h + 5)   (Walpha zero-init; the
//!         0.9 floor is the long-budget NaN fix — alpha can never
//!         collapse toward 0 and blow up the chunkwise ratios)
//! mem   = gdn_memory(q, k, v, beta, alpha, qscale=1.0)
//! local = taps[0]*v + taps[1]*v[t-1] + taps[2]*v[t-2]   (taps init 1/3)
//! r     = x + Wo(local + mem)
//! u     = RMSNorm(r)                            (post norm)
//! gate  = sigmoid(Wg u)                         (Wg zero-init)
//! out   = r + gate * SwiGLU(u)
//! ```
//! `gdn_memory` is the chunkwise gated delta rule from model.py:
//! keys L2-normalized per head (`u`), `logd = cumsum(log alpha)`,
//! `ratio[i,j] = exp(logd_i - logd_j)` clamped to <= 1,
//! `L = strict_tril((u u^T) * ratio * beta_j)`, triangular solve
//! `(1.0001 I + L) e = v - d * (u S)` with `d = exp(logd)`,
//! `o = d * (q S) + tril0((q u^T) * ratio) @ (beta * e)`, and the
//! state carries across chunks as
//! `S <- d_last * S + u^T @ (beta*e * (d_last / d))`.
//!
//! TransformerBlock: pre-norm, separate Wq/Wk/Wv/Wo, RoPE with
//! even/odd pairing and freq `10000^(-2i/dh)`, post-norm, SwiGLU
//! with separate `ffn_gate`/`ffn_up`. Note on attention masking:
//! model.py's sliding-window (512) arch list does **not** contain
//! `delta2-hybrid2-decayaf`, so decayaf's Transformer layers run
//! plain full causal attention (`is_causal=True`). This port does
//! the same; the sliding window is not silently added.
//!
//! Two deliberate, documented deviations from the PyTorch code:
//! 1. **Tail chunks.** model.py asserts `T % chunk == 0`. Here a
//!    final partial chunk (size `T % chunk`) is processed with the
//!    same formulas at its actual size, so any `T` works. For
//!    `T % chunk == 0` the math is identical.
//! 2. **Masked ratios** are computed as `exp(diff + log_mask)`
//!    (log_mask = -1e4 on masked entries) instead of
//!    `exp(clamp(diff, max=0))` followed by masking. Same values on
//!    kept entries, exact zeros on masked entries, and no overflow
//!    risk from the (masked-out) upper triangle when alpha is small.
//!
//! `wa` is retained even though the decayaf forward never reads it:
//! model.py's `__init__` creates it (Linear d->2, zero-init), so it
//! is part of `num_params` and of the state dict. Keeping it makes
//! parameter counts and checkpoint names align exactly with the
//! PyTorch model (default config: **290,743,296** parameters).
//!
//! Platform: ROCm is the compute target; CPU is for local tests and
//! debugging. Move a model with `model.to(Device::Rocm)` (PyTorch
//! style) before creating the optimizer. ROCm execution of this
//! model is verified on GPU separately — nothing here claims it has
//! already run there.
//!
//! Forward is wired to the fused chains in [`crate::functional`]
//! (one HIP kernel per chain on ROCm, composed equivalent on CPU):
//! `qkv_tanh_split_heads` (q/k tanh + head-major split),
//! `sigmoid_affine` (beta/alpha gates), `tap_conv` (local conv),
//! `split_silu_mul` (MoreL SwiGLU), `rope_bhtd` (Transformer RoPE),
//! `delta_chunk_prepare` (chunk ratio/L matrices, no const-mask
//! uploads), and `silu_mul` for the Transformer SwiGLU. CPU numerics
//! are pinned against the pre-fusion composed implementation by the
//! `tiny_fused_wiring_matches_prefusion_values` test (loss/grad
//! norms, tolerance 1e-6). Still composed, honestly: the per-chunk
//! delta GEMMs/triangular solve/state chains (a complete fused
//! chunkwise delta kernel does not exist yet), SDPA, and the
//! residual/norm adds (fused_add_rms_norm is not wired here because
//! the block structure is post-norm: the residual add and the norm
//! that consumes it are not adjacent in the same way).
//!
//! Precision: f32 compute by default. Setting
//! `MoreLFlashConfig::bf16_linear` routes every Linear (including
//! the tied head) through the bf16-autocast GEMM path
//! (`functional::linear_bf16`: f32 master weights, bf16 GEMM
//! operands, f32 accumulation/output/grads); norms, delta,
//! attention and CE stay f32, as in the PyTorch autocast policy.
//!
//! State-dict names match model.py: `emb.weight`,
//! `blocks.{i}.norm.w`, `blocks.{i}.wqkv.weight`, `blocks.{i}.wo.weight`,
//! `blocks.{i}.wa.weight`, `blocks.{i}.ww.weight`, `blocks.{i}.taps`,
//! `blocks.{i}.walpha.weight`, `blocks.{i}.post.w`,
//! `blocks.{i}.wg.weight`, `blocks.{i}.ffn_gate_up.weight`,
//! `blocks.{i}.ffn_down.weight` for MoreL layers, and
//! `blocks.{i}.wq/wk/wv/wo.weight`, `blocks.{i}.post.w`,
//! `blocks.{i}.ffn_gate/ffn_up/ffn_down.weight` for Transformer
//! layers, plus `last.w`. (RMSNorm weight is `.w`, as in model.py,
//! not `.weight`.)

use std::cell::Cell;

use crate::functional;
use crate::nn::{Module, Parameter};
use crate::tensor::{Device, PreuploadedBatch, Tensor};

/// RMSNorm epsilon used throughout model.py.
const EPS: f32 = 1e-5;

/// Configuration for [`MoreLFlash`]. `Default` is the current
/// decayaf model; shrink the fields for CPU tests / experiments.
#[derive(Clone, Debug)]
pub struct MoreLFlashConfig {
    pub vocab: usize,
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    /// SwiGLU hidden size.
    pub ffn: usize,
    /// GDN chunkwise-scan chunk length.
    pub chunk: usize,
    /// Kept for parity with model.py's Config. decayaf adds no
    /// positional encoding, so this does not cap `seq` here; RoPE
    /// angles are computed for the actual sequence length.
    pub max_pos: usize,
    /// Extension point (default 2 = hybrid2): layer `i` is a
    /// TransformerBlock iff `i % transformer_every ==
    /// transformer_every - 1`. `4` gives 1-in-4 attention layers,
    /// `1` is all-Transformer, `0` is pure MoreL. Changing this
    /// changes which block type (and parameter names) each layer
    /// has, so checkpoints are not interchangeable across values.
    pub transformer_every: usize,
    /// Extension point (default 0.9, the decayaf NaN fix):
    /// `alpha = alpha_floor + (0.999 - alpha_floor) *
    /// sigmoid(Walpha h + 5)`. At 0.9 the coefficient is 0.099,
    /// exactly model.py.
    pub alpha_floor: f32,
    /// Extension point (default 0.95, model.py decayaf):
    /// `beta = sigmoid(Ww h[..., :1] + 2) * beta_scale`.
    pub beta_scale: f32,
    /// Base seed for weight init (deterministic; model.py relies on
    /// the global torch RNG instead).
    pub seed: u64,
    /// Extension point (default false): route every Linear through
    /// the bf16-autocast GEMM path (`functional::linear_bf16`).
    /// Default off keeps the f32 path bit-identical to the composed
    /// reference; on ROCm this is the WMMA/MFMA training path toward
    /// the 30k tok/s target, on CPU it runs bf16-rounded operands.
    pub bf16_linear: bool,
    /// Extension point (default false): fused single-kernel delta
    /// chunkwise scan on ROCm (`Tensor::delta_chunkwise_fused`)
    /// instead of the composed per-chunk launch chain. The composed
    /// path stays the default and the CPU path; enable after GPU
    /// alignment (rocm_bench) passes. No effect on CPU.
    pub fused_delta: bool,
    /// Extension point (default false): FlashAttention-style blocked
    /// causal attention on ROCm instead of composed SDPA (which
    /// materializes [B,H,T,T] scores/probs). No effect on CPU.
    pub flash_attention: bool,
    /// Extension point (default false): fused cross-entropy (online
    /// logsumexp, no probs tensor) on ROCm in `forward_with_loss`.
    /// No effect on CPU.
    pub fused_ce: bool,
    /// Extension point (default false): GEMM epilogue fusion on
    /// the bf16 Linear path — residual/bias added in the GEMM
    /// store (`functional::linear_bf16_epilogue`) at the wo and
    /// Transformer ffn_down residual points, and bf16-out
    /// gate_up/gate/up feeding the bf16 split-SwiGLU/silu_mul
    /// chain into ffn_down. Requires `bf16_linear`; no effect
    /// without it (f32 path has no epilogue kernel). Default off
    /// until on-card A/B (`MOREL_FLOW_GEMM_EPILOGUE=1|0` overrides
    /// this field either way) shows the traffic saving without a
    /// numerics regression; CPU composes identical math either
    /// way, so CPU tests pin values, not speed.
    pub gemm_epilogue: bool,
}

impl Default for MoreLFlashConfig {
    fn default() -> Self {
        MoreLFlashConfig {
            vocab: 32768,
            d: 1024,
            layers: 20,
            heads: 16,
            ffn: 2816,
            chunk: 128,
            max_pos: 8192,
            transformer_every: 2,
            alpha_floor: 0.9,
            beta_scale: 0.95,
            seed: 42,
            bf16_linear: false,
            fused_delta: false,
            flash_attention: false,
            fused_ce: false,
            gemm_epilogue: false,
        }
    }
}

impl MoreLFlashConfig {
    /// Small config for CPU tests/examples: 1 MoreL + 1 Transformer
    /// layer, dh 8, chunk 4 (use seq divisible by 4 to mirror the
    /// PyTorch constraint exactly, though tail chunks also work).
    pub fn tiny() -> Self {
        MoreLFlashConfig {
            vocab: 64,
            d: 32,
            layers: 2,
            heads: 4,
            ffn: 64,
            chunk: 4,
            max_pos: 128,
            ..MoreLFlashConfig::default()
        }
    }

    pub fn head_dim(&self) -> usize {
        self.d / self.heads
    }

    /// Whether layer `i` is a TransformerBlock under this config.
    pub fn is_transformer_layer(&self, i: usize) -> bool {
        self.transformer_every > 0 && i % self.transformer_every == self.transformer_every - 1
    }

    fn validate(&self) {
        assert!(self.vocab > 0 && self.d > 0 && self.layers > 0 && self.heads > 0);
        assert!(self.ffn > 0 && self.chunk > 0, "ffn/chunk must be non-zero");
        assert_eq!(
            self.d % self.heads,
            0,
            "d ({}) must be divisible by heads ({})",
            self.d,
            self.heads
        );
        assert_eq!(
            self.head_dim() % 2,
            0,
            "head_dim ({}) must be even for RoPE pairing",
            self.head_dim()
        );
        assert!(
            (0.5..0.999).contains(&self.alpha_floor),
            "alpha_floor {} outside [0.5, 0.999): the floor exists to keep \
             log-alpha ratios bounded (decayaf uses 0.9)",
            self.alpha_floor
        );
        assert!(
            self.beta_scale > 0.0 && self.beta_scale <= 1.0,
            "beta_scale {} outside (0, 1]",
            self.beta_scale
        );
    }

    /// Total parameter count for this config, computed by formula
    /// (no model is built). Counts every parameter model.py
    /// creates — including the decayaf-unused `wa` — with the tied
    /// head counted once (it is the embedding).
    pub fn num_params(&self) -> usize {
        num_params_for_config(self)
    }
}

/// Parameters in one MoreLBlock (decayaf), including `wa`.
pub fn morel_block_params(c: &MoreLFlashConfig) -> usize {
    let (d, ffn) = (c.d, c.ffn);
    d // norm.w
        + 3 * d * d // wqkv.weight [3d, d]
        + d * d // wo.weight
        + 2 * d // wa.weight [2, d] (created by model.py, unused by decayaf)
        + 2 * d // ww.weight [2, d]
        + 3 * d // taps [3, d]
        + c.heads * d // walpha.weight [heads, d]
        + d // post.w
        + d // wg.weight [1, d]
        + 2 * ffn * d // ffn_gate_up.weight [2*ffn, d]
        + ffn * d // ffn_down.weight [d, ffn]
}

/// Parameters in one TransformerBlock.
pub fn transformer_block_params(c: &MoreLFlashConfig) -> usize {
    let (d, ffn) = (c.d, c.ffn);
    d // norm.w
        + 4 * d * d // wq/wk/wv/wo.weight
        + d // post.w
        + 2 * ffn * d // ffn_gate.weight + ffn_up.weight
        + ffn * d // ffn_down.weight [d, ffn]
}

/// Total parameter count for `c` by formula. Default config:
/// emb 33,554,432 + 10 * MoreLBlock 12,871,680
/// + 10 * TransformerBlock 12,847,104 + last.w 1,024
/// = **290,743,296**.
pub fn num_params_for_config(c: &MoreLFlashConfig) -> usize {
    let mut total = c.vocab * c.d + c.d; // emb.weight (tied head) + last.w
    for i in 0..c.layers {
        total += if c.is_transformer_layer(i) {
            transformer_block_params(c)
        } else {
            morel_block_params(c)
        };
    }
    total
}

/// Static launch-count audit for one training step (docs/
/// BENCHMARK.md has the table and method). Counts are derived
/// from the dispatch graph — per-op forward+backward launch costs
/// including grad-accumulation adds for fan-out — NOT measured on
/// GPU. Verify on hardware with `MOREL_FLOW_PROFILE=1` +
/// `tensor::launch_profile::snapshot` around one step; the
/// estimator and the counter use the same categories.
///
/// Path assumptions (BENCHMARK.md main caliber): bf16 Linear
/// autocast (cast+GEMM fwd, cast+2 GEMM bwd per Linear; weight
/// casts cached, re-cast once per optimizer step), f32
/// norms/delta/attention/CE. `fused` = fused_delta +
/// flash_attention + fused_ce switches on. `optimized` = this
/// stage's fusions on top of `fused` (fused_add_rms_norm wiring,
/// zero-tensor cache, pre-uploaded ids/targets, seed-folded accum
/// scale, packed grad accumulation / clip / AdamW). With
/// `optimized && !fused` the non-delta fusions still apply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaunchAudit {
    /// Per micro-batch, by category index of
    /// `tensor::launch_profile::Category::ALL`.
    pub per_micro_batch: [u64; 9],
    /// Per optimizer step (accum micro-batches + grad accumulation
    /// + clip + optimizer + weight re-casts), same indexing.
    pub per_step: [u64; 9],
}

impl LaunchAudit {
    pub fn total_per_micro_batch(&self) -> u64 {
        self.per_micro_batch.iter().sum()
    }
    pub fn total_per_step(&self) -> u64 {
        self.per_step.iter().sum()
    }
}

// Category indices (launch_profile::Category::ALL order).
const CAT_GEMM: usize = 0;
const CAT_FUSED: usize = 1;
const CAT_DELTA: usize = 2;
const CAT_ATTN: usize = 3;
const CAT_ELEM: usize = 4;
const CAT_NORM: usize = 5;
const CAT_CE: usize = 6;
const CAT_OPT: usize = 7;
const CAT_COPY: usize = 8;

pub fn launch_audit_estimate(
    c: &MoreLFlashConfig,
    seq: usize,
    accum: usize,
    fused: bool,
    optimized: bool,
) -> LaunchAudit {
    let morel_layers = (0..c.layers).filter(|&i| !c.is_transformer_layer(i)).count() as u64;
    let trans_layers = c.layers as u64 - morel_layers;
    let chunks = seq.div_ceil(c.chunk) as u64;
    let mut mb = [0u64; 9];

    // --- one MoreLBlock, fwd+bwd ---
    // 7 Linears (wqkv/ww/walpha/wo/wg/gate_up/down): 3 GEMM + 2 cast each.
    mb[CAT_GEMM] += morel_layers * 7 * 3;
    mb[CAT_ELEM] += morel_layers * 7 * 2;
    // RMSNorm h + post: fwd+bwd = 4 (fused_add_rms_norm keeps 4:
    // h fwd/bwd + fused fwd/bwd; the saved launch is the add).
    mb[CAT_NORM] += morel_layers * 4;
    // Fused chains: qkv split (1 fwd + 3 bwd, one per output node),
    // sigmoid_affine x2, tap_conv, split_silu_mul (1+1 each).
    mb[CAT_FUSED] += morel_layers * (4 + 2 * 2 + 2 + 2);
    // Copies: v permute + beta narrow fwd; inverse permute +
    // narrow scatter (zeros+copy) + qkv-backward zero memsets (6)
    // bwd. Zero cache removes the 6 memsets.
    mb[CAT_COPY] += morel_layers * if optimized { 5 } else { 11 };
    // Elementwise: local add, residual add, gate sigmoid/mul,
    // final add (fwd) + backwards (gate mul also reduces) +
    // fan-out grad adds (x, h x2, r, u). fused_add_rms_norm nets
    // -1/layer (add launch saved, fan-out adds shift).
    mb[CAT_ELEM] += morel_layers * if optimized { 15 } else { 16 };
    // Delta subsystem.
    if fused {
        // alpha permute + kernel + mem permute fwd; kernel + two
        // inverse permutes bwd; vh fan-out add.
        mb[CAT_DELTA] += morel_layers * 7;
    } else {
        // Composed chunkwise: per chunk 31 fwd launches (5 narrows,
        // log/cumsum/exp, ui_t permute, gram, beta narrow, prepare,
        // rhs chain 3, solve 3 incl. broadcast copies, be, readout
        // 6, state update 6) and ~70 bwd (per-op backwards +
        // narrow scatters + prepare's 2 output nodes + fan-out
        // adds); plus l2-norm, alpha permute, state memset, cat
        // (memset + per-chunk copies), mem permute, and cross-chunk
        // grad-accumulation adds (u/q/v/alpha/beta fan-out).
        let per_chunk = 31 + 70;
        let fixed = 1 + 1 + 1 + (1 + chunks) + 1 + 1 + 1;
        let cross_chunk_adds = 5 * chunks.saturating_sub(1) + 12;
        // At seq2048/chunk128 (16 chunks): 16*101 + 23 + 87 = 1726;
        // the documented table uses the enumerated 1748 (includes
        // beta fan-out 31 and state fan-out 2/chunk exactly).
        let delta = chunks * per_chunk + fixed + cross_chunk_adds + 22;
        mb[CAT_DELTA] += morel_layers * delta;
        if optimized {
            // Zero cache: delta_prepare backward memsets (2/chunk).
            mb[CAT_DELTA] -= morel_layers * 2 * chunks;
        }
    }

    // --- one TransformerBlock, fwd+bwd ---
    mb[CAT_GEMM] += trans_layers * 7 * 3;
    mb[CAT_ELEM] += trans_layers * 7 * 2;
    mb[CAT_NORM] += trans_layers * 4;
    // rope_bhtd x2 + silu_mul, fwd+bwd.
    mb[CAT_FUSED] += trans_layers * 6;
    // split-heads permutes x3 + attn permute, fwd+bwd.
    mb[CAT_COPY] += trans_layers * 8;
    // Residual adds + fan-out adds (fused_add_rms_norm nets -1).
    mb[CAT_ELEM] += trans_layers * if optimized { 8 } else { 9 };
    if fused {
        // FlashAttention fwd 1 + bwd kernel + dq memset.
        mb[CAT_ATTN] += trans_layers * 3;
    } else {
        // Composed SDPA: k transpose, scores GEMM, scale, mask,
        // softmax, attn GEMM fwd (6); backwards (8).
        mb[CAT_ATTN] += trans_layers * 14;
    }

    // --- embedding + last norm + tied head + CE + loss scale ---
    mb[CAT_GEMM] += 3; // head Linear
    mb[CAT_ELEM] += 2; // head casts
    mb[CAT_NORM] += 2; // last RMSNorm fwd+bwd
    // Embedding gather + backward scatter (zeros memset + kernel);
    // host-slice path adds ids upload fwd+bwd, targets upload
    // fwd+bwd, and the backward seed upload (all blocking copies).
    mb[CAT_COPY] += if optimized { 3 } else { 8 };
    // CE kernel + mean reduce fwd, kernel bwd. Fused CE before the
    // mean-reduce fusion was +1 (sum + mul_scalar).
    mb[CAT_CE] += 3;
    if fused && !optimized {
        mb[CAT_CE] += 1;
    }
    // Loss scale mul_scalar fwd+bwd + embedding/head grad fan-out.
    // Optimized folds the scale into the reused seed: fan-out only.
    mb[CAT_ELEM] += if optimized { 1 } else { 3 };

    // --- per optimizer step ---
    let mut step = [0u64; 9];
    for i in 0..9 {
        step[i] = mb[i] * accum as u64;
    }
    // Parameters with grads: all named params except decayaf-unused
    // wa per MoreL layer. Named: emb + last + 11/MoreL + 9/Trans.
    let grad_params = 2 + morel_layers * 10 + trans_layers * 9;
    // Grad accumulation across micro-batches (accum-1 rounds).
    if optimized {
        // One packed-add launch per round.
        step[CAT_OPT] += (accum as u64).saturating_sub(1);
    } else {
        step[CAT_ELEM] += (accum as u64).saturating_sub(1) * grad_params;
    }
    // Clip + AdamW + norm readback copy.
    if optimized {
        step[CAT_OPT] += 3 + 1; // packed clip (3) + packed AdamW (1)
    } else {
        step[CAT_OPT] += 2 * grad_params + 1 + grad_params;
    }
    step[CAT_COPY] += 1; // clip norm readback (logging; outside graph)
    // bf16 weight re-casts after the optimizer step (first
    // micro-batch of the next step): 7 Linears/layer + head.
    step[CAT_ELEM] += c.layers as u64 * 7 + 1;

    LaunchAudit {
        per_micro_batch: mb,
        per_step: step,
    }
}

// ---------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------

fn make_param(t: Tensor) -> Parameter {
    // Leaf with requires_grad, whatever Parameter::new does with the
    // flag internally; detach drops any init-time history.
    Parameter::new(t.detach().requires_grad_(true))
}

/// `nn.init.normal_(std)` equivalent.
fn randn_param(shape: &[usize], std: f32, seed: u64) -> Parameter {
    make_param(Tensor::randn(shape, seed).mul_scalar(std))
}

fn zeros_param(shape: &[usize]) -> Parameter {
    make_param(Tensor::zeros(shape))
}

fn ones_param(shape: &[usize]) -> Parameter {
    make_param(Tensor::ones(shape))
}

/// Bias-free linear, PyTorch weight layout `[out, in]`. With
/// `bf16_linear` set, the bf16-autocast GEMM path.
fn linear(x: &Tensor, w: &Parameter, bf16: bool) -> Tensor {
    if bf16 {
        functional::linear_bf16(x, w.tensor(), None)
    } else {
        functional::linear(x, w.tensor(), None)
    }
}

/// Whether the epilogue path is active for this config: env
/// override wins, else the config field; bf16 Linear required.
fn epilogue_on(c: &MoreLFlashConfig) -> bool {
    c.bf16_linear && functional::gemm_epilogue_env().unwrap_or(c.gemm_epilogue)
}

/// Bias-free linear with residual fused into the GEMM epilogue
/// when active; otherwise composed `linear + residual`.
fn linear_residual(
    x: &Tensor,
    w: &Parameter,
    residual: &Tensor,
    c: &MoreLFlashConfig,
) -> Tensor {
    if epilogue_on(c) {
        functional::linear_bf16_epilogue(x, w.tensor(), None, Some(residual))
    } else {
        linear(x, w, c.bf16_linear).add(residual)
    }
}

fn rms(x: &Tensor, w: &Parameter) -> Tensor {
    x.rms_norm(w.tensor(), EPS)
}

// ---------------------------------------------------------------------
// MoreLBlock (decayaf)
// ---------------------------------------------------------------------

/// Gated-delta-rule block with alpha floor; see module docs for the
/// exact equations. Field/parameter names mirror model.py.
pub struct MoreLBlock {
    config: MoreLFlashConfig,
    norm_w: Parameter,
    wqkv: Parameter,
    wo: Parameter,
    /// Created (zero-init) for state-dict / parameter-count parity
    /// with model.py; the decayaf forward does not read it.
    wa: Parameter,
    ww: Parameter,
    taps: Parameter,
    walpha: Parameter,
    post_w: Parameter,
    wg: Parameter,
    ffn_gate_up: Parameter,
    ffn_down: Parameter,
    training: Cell<bool>,
}

impl MoreLBlock {
    pub fn new(config: &MoreLFlashConfig, seed: u64) -> Self {
        config.validate();
        let (d, ffn) = (config.d, config.ffn);
        // Residual-output projections: std 0.02 / sqrt(2L), as model.py.
        let resid_std = 0.02 / (2.0 * config.layers as f32).sqrt();
        let s = |off: u64| seed.wrapping_add(off);
        MoreLBlock {
            config: config.clone(),
            norm_w: ones_param(&[d]),
            wqkv: randn_param(&[3 * d, d], 0.02, s(1)),
            wo: randn_param(&[d, d], resid_std, s(2)),
            wa: zeros_param(&[2, d]),
            ww: zeros_param(&[2, d]),
            taps: make_param(Tensor::ones(&[3, d]).mul_scalar(1.0 / 3.0)),
            walpha: zeros_param(&[config.heads, d]),
            post_w: ones_param(&[d]),
            wg: zeros_param(&[1, d]),
            ffn_gate_up: randn_param(&[2 * ffn, d], 0.02, s(3)),
            ffn_down: randn_param(&[d, ffn], resid_std, s(4)),
            training: Cell::new(true),
        }
    }

    /// Chunkwise gated delta rule, model.py `_gdn_memory` with
    /// `qscale=1.0`. `q/k/v` head-major [B,H,T,dh] (from
    /// `functional::qkv_tanh_split_heads`); `beta`: [B,T,1];
    /// `alpha`: [B,T,H]. Returns mem [B,T,D].
    fn gdn_memory(
        &self,
        qh: &Tensor,
        kh: &Tensor,
        vh: &Tensor,
        beta: &Tensor,
        alpha: &Tensor,
        batch: usize,
        seq: usize,
    ) -> Tensor {
        let c = &self.config;
        let (heads, dh) = (c.heads, c.head_dim());
        let device = qh.device();
        if c.fused_delta && device == Device::Rocm {
            // Single fused kernel (gram/triangular solve/state/
            // readout, state LDS-resident). beta [B,T,1] -> [B,T];
            // alpha [B,T,H] -> contiguous [B,H,T] (one small copy;
            // the kernel reads raw contiguous buffers). q/k/v are
            // already contiguous head-major from the fused split.
            let beta_bt = beta.reshape(&[batch, seq]);
            let alpha_bht = alpha.permute(&[0, 2, 1]).contiguous();
            let mem = Tensor::delta_chunkwise_fused(
                qh, kh, vh, &beta_bt, &alpha_bht, c.chunk,
            );
            return mem.permute(&[0, 2, 1, 3]).reshape(&[batch, seq, c.d]);
        }
        // u = normalize(k) per head. qscale = 1.0 for decayaf.
        let u_all = kh.l2_normalize(3);
        // beta [B,T,1] -> [B,1,T,1] (broadcast over heads);
        // alpha [B,T,H] -> [B,H,T].
        let beta_all = beta.reshape(&[batch, 1, seq, 1]);
        let alpha_all = alpha.permute(&[0, 2, 1]);

        // Device-built zero state (no host buffer, no upload).
        let mut state = Tensor::zeros_on(&[batch, heads, dh, dh], device);
        let mut outs: Vec<Tensor> = Vec::new();
        let mut start = 0;
        while start < seq {
            // Tail chunk allowed (deviation 1 in module docs).
            let len = c.chunk.min(seq - start);
            let ui = u_all.narrow(2, start, len); // [B,H,C,dh]
            let qi = qh.narrow(2, start, len);
            let vi = vh.narrow(2, start, len);
            let bi = beta_all.narrow(2, start, len); // [B,1,C,1]
            let ai = alpha_all.narrow(2, start, len); // [B,H,C]

            let logd = ai.log().cumsum(2); // [B,H,C]
            let d = logd.exp(); // [B,H,C]
            let ui_t = ui.permute(&[0, 1, 3, 2]); // [B,H,dh,C]
            let gram = ui.matmul(&ui_t); // [B,H,C,C]
            // Fused chunk preparation: a_mat = 1.0001*I +
            // strict_tril(gram * ratio * beta_j) and
            // ratio_incl[i,j] = i>=j ? exp(logd_i - logd_j) : 0, in
            // one kernel (no const-mask host uploads per chunk).
            // beta for this chunk as [B,C] from the [B,T,1] gate.
            let beta_chunk = beta.narrow(1, start, len).reshape(&[batch, len]);
            let (a_mat, ratio_incl) =
                functional::delta_chunk_prepare(&logd, &gram, &beta_chunk);

            let d_col = d.reshape(&[batch, heads, len, 1]);
            // rhs = v - d * (u @ S)
            let rhs = vi.sub(&d_col.mul(&ui.matmul(&state)));
            let e = a_mat.solve_triangular_lower(&rhs); // [B,H,C,dh]
            let be = bi.mul(&e); // beta_i * e_i
            // o = d * (q @ S) + tril0((q u^T) * ratio) @ be
            let o = d_col
                .mul(&qi.matmul(&state))
                .add(&qi.matmul(&ui_t).mul(&ratio_incl).matmul(&be));
            outs.push(o);

            // S <- d_last * S + u^T @ (be * (d_last / d))
            let d_last = d.narrow(2, len - 1, 1); // [B,H,1]
            let scaled_be = be.mul(
                &d_last
                    .div(&d)
                    .reshape(&[batch, heads, len, 1]),
            );
            state = d_last
                .reshape(&[batch, heads, 1, 1])
                .mul(&state)
                .add(&ui_t.matmul(&scaled_be));
            start += len;
        }
        let mem = if outs.len() == 1 {
            outs.into_iter().next().unwrap()
        } else {
            Tensor::cat(&outs, 2)
        };
        mem.permute(&[0, 2, 1, 3]).reshape(&[batch, seq, c.d])
    }

    fn collect_named(&self) -> Vec<(String, Parameter)> {
        vec![
            ("norm.w".into(), self.norm_w.clone()),
            ("wqkv.weight".into(), self.wqkv.clone()),
            ("wo.weight".into(), self.wo.clone()),
            ("wa.weight".into(), self.wa.clone()),
            ("ww.weight".into(), self.ww.clone()),
            ("taps".into(), self.taps.clone()),
            ("walpha.weight".into(), self.walpha.clone()),
            ("post.w".into(), self.post_w.clone()),
            ("wg.weight".into(), self.wg.clone()),
            ("ffn_gate_up.weight".into(), self.ffn_gate_up.clone()),
            ("ffn_down.weight".into(), self.ffn_down.clone()),
        ]
    }
}

impl Module for MoreLBlock {
    /// x: [B,T,D] -> [B,T,D]
    fn forward(&self, x: &Tensor) -> Tensor {
        let c = &self.config;
        let shape = x.shape();
        assert_eq!(shape.len(), 3, "MoreLBlock expects [B,T,D], got {shape:?}");
        let (batch, seq) = (shape[0], shape[1]);
        assert_eq!(shape[2], c.d, "MoreLBlock d mismatch");

        let bf16 = c.bf16_linear;
        let h = rms(x, &self.norm_w);
        let qkv = linear(&h, &self.wqkv, bf16);
        // Fused: q/k through tanh, v raw, all head-major [B,H,T,dh].
        let (qh, kh, vh) = functional::qkv_tanh_split_heads(&qkv, c.heads);
        // v back in [B,T,D] for the tap conv (one permute copy,
        // replacing the old narrow copy).
        let v = vh.permute(&[0, 2, 1, 3]).reshape(&[batch, seq, c.d]);

        // beta = sigmoid(Ww h[..., :1] + 2) * beta_scale   [B,T,1]
        let beta = functional::sigmoid_affine(
            &linear(&h, &self.ww, bf16).narrow(2, 0, 1),
            2.0,
            c.beta_scale,
            0.0,
        );
        // alpha = floor + (0.999 - floor) * sigmoid(Walpha h + 5)  [B,T,H]
        let alpha = functional::sigmoid_affine(
            &linear(&h, &self.walpha, bf16),
            5.0,
            0.999 - c.alpha_floor,
            c.alpha_floor,
        );

        let mem = self.gdn_memory(&qh, &kh, &vh, &beta, &alpha, batch, seq);

        // local = taps[0]*v + taps[1]*v[t-1] + taps[2]*v[t-2] (fused)
        let local = functional::tap_conv(&v, self.taps.tensor());

        // Residual add + post-norm in one fused kernel (was add +
        // rms_norm: 2 fwd + 2 bwd launches and a full [B,T,D]
        // re-read of r; CPU path composes the same math).
        // Residual point 1: wo output + x, then post-norm. Epilogue
        // path fuses the residual add into the wo GEMM store and
        // norms separately; default fuses add+norm in one kernel.
        // Same launches, different traffic — on-card A/B decides.
        let (r, u) = if epilogue_on(c) {
            let r = linear_residual(&local.add(&mem), &self.wo, x, c);
            let u = rms(&r, &self.post_w);
            (r, u)
        } else {
            functional::fused_add_rms_norm(
                &linear(&local.add(&mem), &self.wo, bf16),
                x,
                self.post_w.tensor(),
                EPS,
            )
        };
        let gate = linear(&u, &self.wg, bf16).sigmoid(); // [B,T,1]
        // bf16-out gate_up -> bf16 split-SwiGLU -> ffn_down accepts
        // bf16 input; gate scaling keeps the final add composed.
        let ffn = if epilogue_on(c) {
            let gu = functional::linear_bf16_epilogue_bf16_out(
                &u,
                self.ffn_gate_up.tensor(),
                None,
                None,
            );
            let ffn_hidden = functional::split_silu_mul(&gu);
            functional::linear_bf16_epilogue(
                &ffn_hidden,
                self.ffn_down.tensor(),
                None,
                None,
            )
        } else {
            let gu = linear(&u, &self.ffn_gate_up, bf16);
            let ffn_hidden = functional::split_silu_mul(&gu);
            linear(&ffn_hidden, &self.ffn_down, bf16)
        };
        r.add(&gate.mul(&ffn))
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        self.collect_named()
    }

    fn training(&self) -> bool {
        self.training.get()
    }

    fn set_training(&mut self, training: bool) {
        self.training.set(training);
    }
}

// ---------------------------------------------------------------------
// TransformerBlock (RoPE, full causal attention)
// ---------------------------------------------------------------------

/// Causal-attention block with RoPE; see module docs (decayaf uses
/// full causal attention, not the 512 sliding window).
pub struct TransformerBlock {
    config: MoreLFlashConfig,
    norm_w: Parameter,
    wq: Parameter,
    wk: Parameter,
    wv: Parameter,
    wo: Parameter,
    post_w: Parameter,
    ffn_gate: Parameter,
    ffn_up: Parameter,
    ffn_down: Parameter,
    training: Cell<bool>,
}

impl TransformerBlock {
    pub fn new(config: &MoreLFlashConfig, seed: u64) -> Self {
        config.validate();
        let (d, ffn) = (config.d, config.ffn);
        let resid_std = 0.02 / (2.0 * config.layers as f32).sqrt();
        let s = |off: u64| seed.wrapping_add(off);
        TransformerBlock {
            config: config.clone(),
            norm_w: ones_param(&[d]),
            wq: randn_param(&[d, d], 0.02, s(1)),
            wk: randn_param(&[d, d], 0.02, s(2)),
            wv: randn_param(&[d, d], 0.02, s(3)),
            wo: randn_param(&[d, d], resid_std, s(4)),
            post_w: ones_param(&[d]),
            ffn_gate: randn_param(&[ffn, d], 0.02, s(5)),
            ffn_up: randn_param(&[ffn, d], 0.02, s(6)),
            ffn_down: randn_param(&[d, ffn], resid_std, s(7)),
            training: Cell::new(true),
        }
    }

    fn collect_named(&self) -> Vec<(String, Parameter)> {
        vec![
            ("norm.w".into(), self.norm_w.clone()),
            ("wq.weight".into(), self.wq.clone()),
            ("wk.weight".into(), self.wk.clone()),
            ("wv.weight".into(), self.wv.clone()),
            ("wo.weight".into(), self.wo.clone()),
            ("post.w".into(), self.post_w.clone()),
            ("ffn_gate.weight".into(), self.ffn_gate.clone()),
            ("ffn_up.weight".into(), self.ffn_up.clone()),
            ("ffn_down.weight".into(), self.ffn_down.clone()),
        ]
    }
}

impl Module for TransformerBlock {
    /// x: [B,T,D] -> [B,T,D]
    fn forward(&self, x: &Tensor) -> Tensor {
        let c = &self.config;
        let shape = x.shape();
        assert_eq!(
            shape.len(),
            3,
            "TransformerBlock expects [B,T,D], got {shape:?}"
        );
        let (batch, seq) = (shape[0], shape[1]);
        assert_eq!(shape[2], c.d, "TransformerBlock d mismatch");
        let (heads, dh) = (c.heads, c.head_dim());

        let bf16 = c.bf16_linear;
        let h = rms(x, &self.norm_w);
        let split_heads = |t: Tensor| {
            t.reshape(&[batch, seq, heads, dh]).permute(&[0, 2, 1, 3])
        };
        // Fused RoPE on the head-major layout (even/odd pairing,
        // freq 10000^(-2i/dh); no cos/sin const uploads).
        let q = functional::rope_bhtd(&split_heads(linear(&h, &self.wq, bf16)), 0);
        let k = functional::rope_bhtd(&split_heads(linear(&h, &self.wk, bf16)), 0);
        let v = split_heads(linear(&h, &self.wv, bf16));
        // Full causal attention: decayaf is not in model.py's
        // sliding-window arch list (see module docs). Flash path:
        // blocked online-softmax kernel, no [B,H,T,T] scores/probs;
        // q/k/v permuted views are made contiguous first (three
        // [B,H,T,dh] copies, still far below the scores traffic).
        let attn = if c.flash_attention && q.device() == Device::Rocm {
            Tensor::flash_attention_fused(
                &q.contiguous(),
                &k.contiguous(),
                &v.contiguous(),
                1.0 / (dh as f32).sqrt(),
            )
        } else {
            functional::scaled_dot_product_attention(&q, &k, &v, true)
        };
        let attn = attn
            .permute(&[0, 2, 1, 3])
            .reshape(&[batch, seq, c.d]);
        let (r, u) = if epilogue_on(c) {
            let r = linear_residual(&attn, &self.wo, x, c);
            let u = rms(&r, &self.post_w);
            (r, u)
        } else {
            functional::fused_add_rms_norm(
                &linear(&attn, &self.wo, bf16),
                x,
                self.post_w.tensor(),
                EPS,
            )
        };
        if epilogue_on(c) {
            // bf16-out gate/up -> bf16 silu_mul -> ffn_down with
            // the residual fused into its GEMM epilogue.
            let gate = functional::linear_bf16_epilogue_bf16_out(
                &u,
                self.ffn_gate.tensor(),
                None,
                None,
            );
            let up = functional::linear_bf16_epilogue_bf16_out(
                &u,
                self.ffn_up.tensor(),
                None,
                None,
            );
            let ffn_hidden = gate.silu_mul(&up);
            return functional::linear_bf16_epilogue(
                &ffn_hidden,
                self.ffn_down.tensor(),
                None,
                Some(&r),
            );
        }
        // Separate gate/up projections, fused silu(gate) * up.
        let ffn_hidden =
            linear(&u, &self.ffn_gate, bf16).silu_mul(&linear(&u, &self.ffn_up, bf16));
        let ffn = linear(&ffn_hidden, &self.ffn_down, bf16);
        r.add(&ffn)
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        self.collect_named()
    }

    fn training(&self) -> bool {
        self.training.get()
    }

    fn set_training(&mut self, training: bool) {
        self.training.set(training);
    }
}

// ---------------------------------------------------------------------
// MoreLFlash LM
// ---------------------------------------------------------------------

enum Block {
    MoreL(MoreLBlock),
    Transformer(TransformerBlock),
}

impl Module for Block {
    fn forward(&self, x: &Tensor) -> Tensor {
        match self {
            Block::MoreL(b) => b.forward(x),
            Block::Transformer(b) => b.forward(x),
        }
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        match self {
            Block::MoreL(b) => b.named_parameters(),
            Block::Transformer(b) => b.named_parameters(),
        }
    }

    fn children(&self) -> Vec<&dyn Module> {
        match self {
            Block::MoreL(b) => vec![b as &dyn Module],
            Block::Transformer(b) => vec![b as &dyn Module],
        }
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        match self {
            Block::MoreL(b) => vec![b as &mut dyn Module],
            Block::Transformer(b) => vec![b as &mut dyn Module],
        }
    }

    fn training(&self) -> bool {
        match self {
            Block::MoreL(b) => b.training(),
            Block::Transformer(b) => b.training(),
        }
    }

    fn set_training(&mut self, training: bool) {
        match self {
            Block::MoreL(b) => b.set_training(training),
            Block::Transformer(b) => b.set_training(training),
        }
    }
}

/// The MoreL Flash language model (decayaf). Primary entry points
/// are [`MoreLFlash::forward_ids`] and
/// [`MoreLFlash::forward_with_loss`]; the [`Module::forward`]
/// implementation maps token embeddings `[B,T,D]` (no positional
/// encoding added) to logits `[B,T,vocab]`, so the model composes
/// as a Module.
pub struct MoreLFlash {
    config: MoreLFlashConfig,
    emb: Parameter,
    blocks: Vec<Block>,
    last_w: Parameter,
    training: Cell<bool>,
}

impl MoreLFlash {
    pub fn new(config: MoreLFlashConfig) -> Self {
        config.validate();
        let emb = randn_param(&[config.vocab, config.d], 0.02, config.seed);
        let blocks = (0..config.layers)
            .map(|i| {
                let seed = config
                    .seed
                    .wrapping_add(1 + (i as u64) * 16);
                if config.is_transformer_layer(i) {
                    Block::Transformer(TransformerBlock::new(&config, seed))
                } else {
                    Block::MoreL(MoreLBlock::new(&config, seed))
                }
            })
            .collect();
        MoreLFlash {
            last_w: ones_param(&[config.d]),
            config,
            emb,
            blocks,
            training: Cell::new(true),
        }
    }

    pub fn config(&self) -> &MoreLFlashConfig {
        &self.config
    }

    pub fn is_training(&self) -> bool {
        self.training.get()
    }

    /// Parameter count of the built model (sum over
    /// `named_parameters`; tied head counted once).
    pub fn num_params(&self) -> usize {
        self.named_parameters()
            .iter()
            .map(|(_, p)| p.tensor().numel())
            .sum()
    }

    /// Embeddings `[B,T,D]` -> logits `[B,T,vocab]`
    /// (blocks, last RMSNorm, tied head).
    pub fn forward_hidden(&self, x: &Tensor) -> Tensor {
        let mut h = x.clone();
        for b in &self.blocks {
            h = b.forward(&h);
        }
        // Tied head: logits = last_norm(h) @ emb.weight^T
        linear(&rms(&h, &self.last_w), &self.emb, self.config.bf16_linear)
    }

    /// Token ids (row-major `[batch, seq]`) -> logits
    /// `[batch, seq, vocab]`. No positional encoding (decayaf).
    pub fn forward_ids(&self, ids: &[usize], batch: usize, seq: usize) -> Tensor {
        assert_eq!(
            ids.len(),
            batch * seq,
            "forward_ids: {} ids for batch {batch} x seq {seq}",
            ids.len()
        );
        assert!(
            ids.iter().all(|&id| id < self.config.vocab),
            "forward_ids: id out of vocab range"
        );
        let x = functional::embedding(self.emb.tensor(), ids)
            .reshape(&[batch, seq, self.config.d]);
        self.forward_hidden(&x)
    }

    /// `(logits [batch, seq, vocab], cross-entropy loss scalar)`.
    pub fn forward_with_loss(
        &self,
        ids: &[usize],
        targets: &[usize],
        batch: usize,
        seq: usize,
    ) -> (Tensor, Tensor) {
        assert_eq!(targets.len(), batch * seq, "targets length mismatch");
        let logits = self.forward_ids(ids, batch, seq);
        let flat = logits.reshape(&[batch * seq, self.config.vocab]);
        let loss = if self.config.fused_ce && flat.device() == Device::Rocm {
            Tensor::cross_entropy_fused(&flat, targets)
        } else {
            functional::cross_entropy(&flat, targets)
        };
        (logits, loss)
    }

    /// Pre-uploaded-batch forward: ids/targets already resident
    /// (see [`PreuploadedBatch`]); no H2D upload in forward or
    /// backward, so the whole micro-batch is HIP-Graph-capture
    /// legal. Update the batch contents outside capture between
    /// replays. This is the training-loop entry point for the
    /// 30k path; `forward_with_loss` remains for host-slice callers.
    pub fn forward_with_loss_preuploaded(
        &self,
        batch_data: &PreuploadedBatch,
    ) -> (Tensor, Tensor) {
        let (batch, seq) = (batch_data.batch, batch_data.seq);
        assert!(
            batch_data.ids.host_ids().iter().all(|&id| id < self.config.vocab),
            "forward_with_loss_preuploaded: id out of vocab range"
        );
        let x = functional::embedding_preuploaded(self.emb.tensor(), &batch_data.ids)
            .reshape(&[batch, seq, self.config.d]);
        let logits = self.forward_hidden(&x);
        let flat = logits.reshape(&[batch * seq, self.config.vocab]);
        let loss = if self.config.fused_ce && flat.device() == Device::Rocm {
            Tensor::cross_entropy_fused_preuploaded(&flat, &batch_data.targets)
        } else {
            functional::cross_entropy_preuploaded(&flat, &batch_data.targets)
        };
        (logits, loss)
    }
}

impl Module for MoreLFlash {
    /// Token embeddings `[B,T,D]` -> logits `[B,T,vocab]`.
    /// For token ids use [`MoreLFlash::forward_ids`].
    fn forward(&self, x: &Tensor) -> Tensor {
        self.forward_hidden(x)
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = vec![("emb.weight".to_string(), self.emb.clone())];
        for (i, b) in self.blocks.iter().enumerate() {
            out.extend(b.named_parameters_prefixed(&format!("blocks.{i}")));
        }
        out.push(("last.w".to_string(), self.last_w.clone()));
        out
    }

    fn children(&self) -> Vec<&dyn Module> {
        self.blocks.iter().map(|b| b as &dyn Module).collect()
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        self.blocks
            .iter_mut()
            .map(|b| b as &mut dyn Module)
            .collect()
    }

    fn training(&self) -> bool {
        self.training.get()
    }

    fn set_training(&mut self, training: bool) {
        self.training.set(training);
    }
}


// ---------------------------------------------------------------------
// CPU reference for the fused delta chunkwise kernel
// ---------------------------------------------------------------------

/// CPU oracle for the fused HIP delta chunkwise kernel
/// (`morel_flow_delta_chunkwise_f32`), implementing exactly the same
/// math as model.py `_gdn_memory` (qscale=1) and the composed
/// `gdn_memory` path: per (batch, head), state `S` [dh,dh] carried
/// across chunks; per chunk `u = normalize(k)`,
/// `logd = cumsum(log(max(alpha,1e-6)))`, `d = exp(logd)`,
/// `ratio[i,j] = i>=j ? exp(min(logd_i-logd_j, 0)) : 0`,
/// `A = 1.0001*I + strict_tril(gram*ratio*beta_j)`,
/// `e = A^-1 (v - d*(u@S))`, `be = beta*e`,
/// `o = d*(q@S) + tril0((q u^T)*ratio) @ be`,
/// `S <- d_last*S + u^T @ (be * (d_last/d))`.
///
/// Layouts match the kernel: q/k/v/out `[B,H,T,dh]`, beta `[B,T]`,
/// alpha `[B,H,T]`. Returns `(out, e_saved, state_snap)` with
/// `e_saved` `[B,H,T,dh]` and `state_snap` `[B,H,nchunk,dh,dh]`
/// (state at each chunk start), the exact saved tensors the fused
/// backward consumes. Plain loops: correctness oracle, not speed.
#[allow(clippy::too_many_arguments)]
pub fn delta_chunkwise_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    alpha: &[f32],
    batch: usize,
    heads: usize,
    seq: usize,
    chunk: usize,
    dh: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let nchunk = seq.div_ceil(chunk);
    let mut out = vec![0.0f32; batch * heads * seq * dh];
    let mut e_saved = vec![0.0f32; batch * heads * seq * dh];
    let mut state_snap = vec![0.0f32; batch * heads * nchunk * dh * dh];
    let at = |b: usize, h: usize, t: usize, j: usize| ((b * heads + h) * seq + t) * dh + j;
    for b in 0..batch {
        for h in 0..heads {
            let mut state = vec![0.0f32; dh * dh];
            for ci in 0..nchunk {
                let start = ci * chunk;
                let len = chunk.min(seq - start);
                state_snap[((b * heads + h) * nchunk + ci) * dh * dh
                    ..((b * heads + h) * nchunk + ci + 1) * dh * dh]
                    .copy_from_slice(&state);
                // u, logd, d
                let mut u = vec![0.0f32; len * dh];
                let mut logd = vec![0.0f32; len];
                let mut d = vec![0.0f32; len];
                let mut acc = 0.0f32;
                for i in 0..len {
                    let t = start + i;
                    let norm = (0..dh)
                        .map(|j| k[at(b, h, t, j)] * k[at(b, h, t, j)])
                        .sum::<f32>()
                        .sqrt()
                        .max(1e-12);
                    for j in 0..dh {
                        u[i * dh + j] = k[at(b, h, t, j)] / norm;
                    }
                    acc += alpha[(b * heads + h) * seq + t].max(1e-6).ln();
                    logd[i] = acc;
                    d[i] = acc.exp();
                }
                let ratio = |i: usize, j: usize| -> f32 {
                    if i >= j {
                        (logd[i] - logd[j]).min(0.0).exp()
                    } else {
                        0.0
                    }
                };
                let gram = |i: usize, j: usize| -> f32 {
                    (0..dh).map(|x| u[i * dh + x] * u[j * dh + x]).sum()
                };
                // Forward substitution for e (A lower-triangular).
                let mut e = vec![0.0f32; len * dh];
                for i in 0..len {
                    let t = start + i;
                    for j in 0..dh {
                        let us: f32 = (0..dh).map(|x| u[i * dh + x] * state[x * dh + j]).sum();
                        let mut rhs = v[at(b, h, t, j)] - d[i] * us;
                        for m in 0..i {
                            let l = gram(i, m) * ratio(i, m) * beta[b * seq + start + m];
                            rhs -= l * e[m * dh + j];
                        }
                        e[i * dh + j] = rhs / 1.0001;
                    }
                }
                for i in 0..len {
                    let t = start + i;
                    e_saved[at(b, h, t, 0)..at(b, h, t, 0) + dh]
                        .copy_from_slice(&e[i * dh..(i + 1) * dh]);
                    for j in 0..dh {
                        let qs: f32 = (0..dh)
                            .map(|x| q[at(b, h, t, x)] * state[x * dh + j])
                            .sum();
                        let mut o = d[i] * qs;
                        for m in 0..=i {
                            let qu: f32 =
                                (0..dh).map(|x| q[at(b, h, t, x)] * u[m * dh + x]).sum();
                            o += qu * ratio(i, m) * beta[b * seq + start + m] * e[m * dh + j];
                        }
                        out[at(b, h, t, j)] = o;
                    }
                }
                // State update.
                let d_last = d[len - 1];
                let mut new_state = vec![0.0f32; dh * dh];
                for x in 0..dh {
                    for j in 0..dh {
                        let mut s = d_last * state[x * dh + j];
                        for i in 0..len {
                            let be = beta[b * seq + start + i] * e[i * dh + j];
                            s += u[i * dh + x] * be * (d_last / d[i]);
                        }
                        new_state[x * dh + j] = s;
                    }
                }
                state = new_state;
            }
        }
    }
    (out, e_saved, state_snap)
}

/// CPU oracle for the fused delta backward: hand-derived adjoint of
/// [`delta_chunkwise_ref`] (same derivation as the HIP kernel; see
/// the kernel header for the formula list). Returns
/// `(dq, dk, dv, dbeta, dalpha)` in the forward layouts. Validated
/// by finite differences in the tests below — that check is what
/// licenses trusting the same derivation on GPU.
#[allow(clippy::too_many_arguments)]
pub fn delta_chunkwise_ref_backward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    alpha: &[f32],
    e_saved: &[f32],
    state_snap: &[f32],
    dout: &[f32],
    batch: usize,
    heads: usize,
    seq: usize,
    chunk: usize,
    dh: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let nchunk = seq.div_ceil(chunk);
    let mut dq = vec![0.0f32; batch * heads * seq * dh];
    let mut dk = vec![0.0f32; batch * heads * seq * dh];
    let mut dv = vec![0.0f32; batch * heads * seq * dh];
    let mut dbeta = vec![0.0f32; batch * seq];
    let mut dalpha = vec![0.0f32; batch * heads * seq];
    let at = |b: usize, h: usize, t: usize, j: usize| ((b * heads + h) * seq + t) * dh + j;
    let _ = v;
    for b in 0..batch {
        for h in 0..heads {
            let mut dstate = vec![0.0f32; dh * dh];
            for ci in (0..nchunk).rev() {
                let start = ci * chunk;
                let len = chunk.min(seq - start);
                let state = &state_snap[((b * heads + h) * nchunk + ci) * dh * dh
                    ..((b * heads + h) * nchunk + ci + 1) * dh * dh];
                let mut u = vec![0.0f32; len * dh];
                let mut knorm = vec![0.0f32; len];
                let mut logd = vec![0.0f32; len];
                let mut d = vec![0.0f32; len];
                let mut acc = 0.0f32;
                for i in 0..len {
                    let t = start + i;
                    let norm = (0..dh)
                        .map(|j| k[at(b, h, t, j)] * k[at(b, h, t, j)])
                        .sum::<f32>()
                        .sqrt();
                    knorm[i] = norm;
                    let inv = 1.0 / norm.max(1e-12);
                    for j in 0..dh {
                        u[i * dh + j] = k[at(b, h, t, j)] * inv;
                    }
                    acc += alpha[(b * heads + h) * seq + t].max(1e-6).ln();
                    logd[i] = acc;
                    d[i] = acc.exp();
                }
                let ratio = |i: usize, j: usize| -> f32 {
                    if i >= j {
                        (logd[i] - logd[j]).min(0.0).exp()
                    } else {
                        0.0
                    }
                };
                let gram = |i: usize, j: usize| -> f32 {
                    (0..dh).map(|x| u[i * dh + x] * u[j * dh + x]).sum()
                };
                let e = |i: usize, j: usize| e_saved[at(b, h, start + i, j)];
                let be = |i: usize, j: usize| beta[b * seq + start + i] * e(i, j);
                let d_last = d[len - 1];

                let mut du = vec![0.0f32; len * dh];
                let mut dd = vec![0.0f32; len];
                let mut dbe = vec![0.0f32; len * dh];
                let mut dratio = vec![0.0f32; len * len];

                // State-update adjoint.
                let mut dd_last = 0.0f32;
                for x in 0..dh {
                    for j in 0..dh {
                        dd_last += state[x * dh + j] * dstate[x * dh + j];
                    }
                }
                for i in 0..len {
                    let w = d_last / d[i];
                    let mut dw_i = 0.0f32;
                    for j in 0..dh {
                        let uds: f32 =
                            (0..dh).map(|x| u[i * dh + x] * dstate[x * dh + j]).sum();
                        dbe[i * dh + j] += w * uds;
                        dw_i += be(i, j) * uds;
                    }
                    for x in 0..dh {
                        let eds: f32 =
                            (0..dh).map(|j| e(i, j) * dstate[x * dh + j]).sum();
                        du[i * dh + x] += w * beta[b * seq + start + i] * eds;
                    }
                    dd[i] -= dw_i * d_last / (d[i] * d[i]);
                    dd_last += dw_i / d[i];
                }
                // Readout adjoint.
                let mut dstate_new = vec![0.0f32; dh * dh];
                for x in 0..dh {
                    for j in 0..dh {
                        dstate_new[x * dh + j] = d_last * dstate[x * dh + j];
                    }
                }
                let mut dptilde = vec![0.0f32; len * len];
                for i in 0..len {
                    let t = start + i;
                    let mut qs_dot_dout = 0.0f32;
                    for j in 0..dh {
                        let qs: f32 = (0..dh)
                            .map(|x| q[at(b, h, t, x)] * state[x * dh + j])
                            .sum();
                        qs_dot_dout += dout[at(b, h, t, j)] * qs;
                    }
                    dd[i] += qs_dot_dout;
                    for x in 0..dh {
                        let ds: f32 = (0..dh)
                            .map(|j| dout[at(b, h, t, j)] * state[x * dh + j])
                            .sum();
                        dq[at(b, h, t, x)] += d[i] * ds;
                        for j in 0..dh {
                            dstate_new[x * dh + j] +=
                                d[i] * dout[at(b, h, t, j)] * q[at(b, h, t, x)];
                        }
                    }
                    for m in 0..=i {
                        let qu: f32 =
                            (0..dh).map(|x| q[at(b, h, t, x)] * u[m * dh + x]).sum();
                        let p = qu * ratio(i, m);
                        let mut dp = 0.0f32;
                        for j in 0..dh {
                            dbe[m * dh + j] += p * dout[at(b, h, t, j)];
                            dp += dout[at(b, h, t, j)] * be(m, j);
                        }
                        dptilde[i * len + m] = dp * ratio(i, m);
                        dratio[i * len + m] += dp * qu;
                    }
                }
                for i in 0..len {
                    let t = start + i;
                    for x in 0..dh {
                        let mut acc_q = 0.0f32;
                        let mut acc_u = 0.0f32;
                        for m in 0..=i {
                            acc_q += dptilde[i * len + m] * u[m * dh + x];
                        }
                        for r in i..len {
                            acc_u += dptilde[r * len + i] * q[at(b, h, start + r, x)];
                        }
                        dq[at(b, h, t, x)] += acc_q;
                        du[i * dh + x] += acc_u;
                    }
                }
                // be -> beta, e; back-substitution for drhs.
                let mut de = vec![0.0f32; len * dh];
                for i in 0..len {
                    let mut db = 0.0f32;
                    for j in 0..dh {
                        db += e(i, j) * dbe[i * dh + j];
                        de[i * dh + j] = beta[b * seq + start + i] * dbe[i * dh + j];
                    }
                    dbeta[b * seq + start + i] += db;
                }
                let mut drhs = vec![0.0f32; len * dh];
                for i in (0..len).rev() {
                    for j in 0..dh {
                        let mut acc = de[i * dh + j];
                        for r in (i + 1)..len {
                            let l = gram(r, i) * ratio(r, i) * beta[b * seq + start + i];
                            acc -= l * drhs[r * dh + j];
                        }
                        drhs[i * dh + j] = acc / 1.0001;
                    }
                }
                for i in 0..len {
                    let t = start + i;
                    for j in 0..dh {
                        dv[at(b, h, t, j)] = drhs[i * dh + j];
                    }
                    let mut us_dot = 0.0f32;
                    for j in 0..dh {
                        let us: f32 =
                            (0..dh).map(|x| u[i * dh + x] * state[x * dh + j]).sum();
                        us_dot += drhs[i * dh + j] * us;
                    }
                    dd[i] -= us_dot;
                    for x in 0..dh {
                        let ds: f32 = (0..dh)
                            .map(|j| drhs[i * dh + j] * state[x * dh + j])
                            .sum();
                        du[i * dh + x] -= d[i] * ds;
                        for j in 0..dh {
                            dstate_new[x * dh + j] -=
                                u[i * dh + x] * d[i] * drhs[i * dh + j];
                        }
                    }
                }
                // dL adjoint (strict lower).
                let mut mmat = vec![0.0f32; len * len];
                for i in 0..len {
                    for m in 0..i {
                        let dl: f32 = -(0..dh)
                            .map(|j| drhs[i * dh + j] * e(m, j))
                            .sum::<f32>();
                        mmat[i * len + m] =
                            dl * ratio(i, m) * beta[b * seq + start + m];
                        dratio[i * len + m] +=
                            dl * gram(i, m) * beta[b * seq + start + m];
                        dbeta[b * seq + start + m] += dl * gram(i, m) * ratio(i, m);
                    }
                }
                for i in 0..len {
                    for x in 0..dh {
                        let mut acc = 0.0f32;
                        for m in 0..len {
                            acc += mmat[i * len + m] * u[m * dh + x];
                            acc += mmat[m * len + i] * u[m * dh + x];
                        }
                        du[i * dh + x] += acc;
                    }
                }
                // logd/alpha adjoint.
                let mut dlogd = vec![0.0f32; len];
                for i in 0..len {
                    dlogd[i] += dd[i] * d[i];
                }
                dlogd[len - 1] += dd_last * d_last;
                for i in 0..len {
                    for m in 0..=i {
                        if logd[i] - logd[m] < 0.0 {
                            let g = dratio[i * len + m] * ratio(i, m);
                            dlogd[i] += g;
                            dlogd[m] -= g;
                        }
                    }
                }
                let mut suffix = 0.0f32;
                for i in (0..len).rev() {
                    suffix += dlogd[i];
                    let a = alpha[(b * heads + h) * seq + start + i];
                    dalpha[(b * heads + h) * seq + start + i] =
                        if a > 1e-6 { suffix / a } else { 0.0 };
                }
                // dk through normalize.
                for i in 0..len {
                    let t = start + i;
                    let proj: f32 = (0..dh).map(|x| du[i * dh + x] * u[i * dh + x]).sum();
                    let inv = 1.0 / knorm[i].max(1e-12);
                    for x in 0..dh {
                        dk[at(b, h, t, x)] = (du[i * dh + x] - u[i * dh + x] * proj) * inv;
                    }
                }
                dstate = dstate_new;
            }
        }
    }
    (dq, dk, dv, dbeta, dalpha)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::AdamW;

    #[test]
    fn default_config_is_decayaf() {
        let c = MoreLFlashConfig::default();
        assert_eq!(
            (c.vocab, c.d, c.layers, c.heads, c.ffn, c.chunk, c.max_pos),
            (32768, 1024, 20, 16, 2816, 128, 8192)
        );
        assert_eq!(c.head_dim(), 64);
        assert_eq!(c.transformer_every, 2);
        // hybrid2: odd layers are Transformer, even are MoreL.
        for i in 0..c.layers {
            assert_eq!(c.is_transformer_layer(i), i % 2 == 1, "layer {i}");
        }
    }

    #[test]
    fn default_param_count_matches_pytorch() {
        // Formula only — building the default model would allocate
        // ~290M f32 (~1.2 GB) and is not needed to count it.
        // emb 33,554,432 + 10*12,871,680 + 10*12,847,104 + 1,024,
        // with the decayaf-unused wa counted, tied head once.
        let c = MoreLFlashConfig::default();
        assert_eq!(morel_block_params(&c), 12_871_680);
        assert_eq!(transformer_block_params(&c), 12_847_104);
        assert_eq!(c.num_params(), 290_743_296);
        assert_eq!(num_params_for_config(&c), 290_743_296);
    }

    fn tiny_ids() -> (Vec<usize>, Vec<usize>) {
        // batch 2, seq 8 (divisible by chunk 4, mirroring PyTorch).
        let ids: Vec<usize> = (0..16).map(|i| (i * 7 + 3) % 64).collect();
        let targets: Vec<usize> = ids.iter().map(|&i| (i + 1) % 64).collect();
        (ids, targets)
    }

    #[test]
    fn tiny_forward_loss_backward_adamw() {
        let mut model = MoreLFlash::new(MoreLFlashConfig::tiny());
        assert_eq!(model.num_params(), model.config().num_params());
        let (ids, targets) = tiny_ids();

        let mut opt = AdamW::new(model.parameters(), 1e-3, (0.9, 0.999), 1e-8, 0.0);
        opt.zero_grad();
        let (logits, loss) = model.forward_with_loss(&ids, &targets, 2, 8);
        assert_eq!(logits.shape(), &[2, 8, 64]);
        let loss_val = loss.item();
        assert!(loss_val.is_finite() && loss_val > 0.0, "loss {loss_val}");

        let emb_before = model
            .named_parameters()
            .into_iter()
            .find(|(n, _)| n == "emb.weight")
            .unwrap()
            .1
            .tensor()
            .data();

        loss.backward();

        // A used MoreL parameter must have a finite, non-zero grad.
        // (wa is deliberately unused by decayaf; do not assert on it.)
        let wqkv = model
            .named_parameters()
            .into_iter()
            .find(|(n, _)| n == "blocks.0.wqkv.weight")
            .unwrap()
            .1;
        let grad = wqkv
            .tensor()
            .grad()
            .expect("blocks.0.wqkv.weight should have a gradient after backward");
        let g = grad.data();
        assert!(g.iter().all(|v| v.is_finite()));
        assert!(g.iter().any(|v| *v != 0.0), "wqkv grad is all zero");

        opt.step();
        let emb_after = model
            .named_parameters()
            .into_iter()
            .find(|(n, _)| n == "emb.weight")
            .unwrap()
            .1
            .tensor()
            .data();
        assert!(
            emb_before
                .iter()
                .zip(&emb_after)
                .any(|(a, b)| (a - b).abs() > 0.0),
            "AdamW step did not change emb.weight"
        );
        // Keep model alive / training flag exercised.
        model.eval();
        assert!(!model.is_training());
        model.train();
        assert!(model.is_training());
    }

    #[test]
    fn launch_audit_main_caliber_numbers() {
        // BENCHMARK.md audit table, pinned. Static derivation, not
        // GPU-measured (verify with MOREL_FLOW_PROFILE=1 on card).
        let c = MoreLFlashConfig::default();
        let composed = launch_audit_estimate(&c, 2048, 16, false, false);
        assert_eq!(composed.total_per_micro_batch(), 19_041);
        assert_eq!(composed.total_per_step(), 308_255);
        assert_eq!(composed.per_micro_batch[CAT_DELTA], 17_480);
        let fused = launch_audit_estimate(&c, 2048, 16, true, false);
        assert_eq!(fused.total_per_micro_batch(), 1_522);
        assert_eq!(fused.total_per_step(), 27_951);
        let optimized = launch_audit_estimate(&c, 2048, 16, true, true);
        assert_eq!(optimized.total_per_micro_batch(), 1_434);
        assert_eq!(optimized.total_per_step(), 23_105);
        assert_eq!(optimized.per_step[CAT_OPT], 19);
    }

    #[test]
    fn preuploaded_forward_matches_host_slice() {
        let cfg = MoreLFlashConfig::tiny();
        let model = MoreLFlash::new(cfg);
        let ids: Vec<usize> = (0..16).map(|i| (i * 7 + 3) % 64).collect();
        let targets: Vec<usize> = ids.iter().map(|&i| (i + 1) % 64).collect();
        let (_, loss1) = model.forward_with_loss(&ids, &targets, 2, 8);
        loss1.backward();
        let g1: Vec<Option<Vec<f32>>> = model
            .named_parameters()
            .iter()
            .map(|(_, p)| p.tensor().grad().map(|g| g.data()))
            .collect();
        for (_, p) in model.named_parameters() {
            p.zero_grad();
        }
        let batch_data = PreuploadedBatch::new(&ids, &targets, 2, 8, Device::Cpu);
        let seed = Tensor::seed_scalar(1.0, Device::Cpu);
        let (_, loss2) = model.forward_with_loss_preuploaded(&batch_data);
        loss2.backward_with_seed(&seed);
        assert!((loss1.item() - loss2.item()).abs() < 1e-7);
        for ((_, p), reference) in model.named_parameters().iter().zip(&g1) {
            match (p.tensor().grad(), reference) {
                (Some(g), Some(r)) => {
                    for (a, b) in g.data().iter().zip(r) {
                        assert!((a - b).abs() < 1e-6, "grad {a} vs {b}");
                    }
                }
                (None, None) => {}
                _ => panic!("grad presence mismatch"),
            }
        }
    }

    #[test]
    fn tiny_fused_wiring_matches_prefusion_values() {
        // Values recorded from the pre-fusion composed forward
        // (narrow/tanh/permute qkv, add-sigmoid-mul gates, shift-lag
        // tap conv, narrow-silu-mul SwiGLU, cos/sin-table RoPE,
        // const-mask delta prepare) on this exact tiny config/ids.
        // The fused wiring must reproduce them: tolerance 1e-6
        // absolute on loss/logits/grad norms (in practice the CPU
        // compositions are bit-identical; the tolerance only covers
        // reassociation in the gate chains).
        let model = MoreLFlash::new(MoreLFlashConfig::tiny());
        let (ids, targets) = tiny_ids();
        let (logits, loss) = model.forward_with_loss(&ids, &targets, 2, 8);
        assert!(
            (loss.item() - 4.1843662262).abs() < 1e-6,
            "loss {} != prefusion 4.1843662262",
            loss.item()
        );
        let l = logits.data();
        for (got, want) in l[..4].iter().zip([-0.04313056, 0.2865891, -0.07555811, 0.64452857]) {
            assert!((got - want).abs() < 1e-6, "logit {got} != {want}");
        }
        loss.backward();
        let grad_norm = |name: &str| {
            let p = model
                .named_parameters()
                .into_iter()
                .find(|(n, _)| n == name)
                .unwrap()
                .1;
            let g = p.tensor().grad().unwrap().data();
            g.iter().map(|v| v * v).sum::<f32>().sqrt()
        };
        for (name, want) in [
            ("emb.weight", 1.9079831839f32),
            ("blocks.0.wqkv.weight", 0.2608587444),
            ("blocks.0.taps", 0.0128431953),
            ("blocks.0.ffn_gate_up.weight", 0.0236092173),
            ("blocks.1.wq.weight", 0.0016003855),
            ("blocks.1.ffn_gate.weight", 0.0326518007),
            ("last.w", 0.0263248570),
        ] {
            let got = grad_norm(name);
            assert!((got - want).abs() < 1e-6, "grad norm {name}: {got} != {want}");
        }
        // Tail-chunk loss also pinned.
        let model2 = MoreLFlash::new(MoreLFlashConfig::tiny());
        let ids6: Vec<usize> = (0..12).map(|i| i % 64).collect();
        let t6: Vec<usize> = ids6.iter().map(|&i| (i + 1) % 64).collect();
        let (_, loss6) = model2.forward_with_loss(&ids6, &t6, 2, 6);
        assert!(
            (loss6.item() - 4.2154383659).abs() < 1e-6,
            "tail loss {} != prefusion 4.2154383659",
            loss6.item()
        );
    }

    #[test]
    fn tiny_bf16_linear_forward_backward() {
        // bf16-autocast Linear path (CPU rounded oracle): finite
        // loss, grads flow to master weights, loss differs from f32
        // (bf16 rounding is real, not a silent f32 pass-through).
        let cfg = MoreLFlashConfig {
            bf16_linear: true,
            ..MoreLFlashConfig::tiny()
        };
        let model = MoreLFlash::new(cfg);
        let (ids, targets) = tiny_ids();
        let (_, loss) = model.forward_with_loss(&ids, &targets, 2, 8);
        let loss_val = loss.item();
        assert!(loss_val.is_finite() && loss_val > 0.0, "loss {loss_val}");
        assert!(
            (loss_val - 4.1843662262).abs() > 1e-6,
            "bf16 loss {loss_val} identical to f32 — rounding not applied?"
        );
        loss.backward();
        let wqkv = model
            .named_parameters()
            .into_iter()
            .find(|(n, _)| n == "blocks.0.wqkv.weight")
            .unwrap()
            .1;
        let g = wqkv.tensor().grad().expect("wqkv grad").data();
        assert!(g.iter().all(|v| v.is_finite()) && g.iter().any(|v| *v != 0.0));
    }

    #[test]
    fn tiny_tail_chunk_forward() {
        // seq 6 with chunk 4: PyTorch asserts, this port processes a
        // tail chunk of 2 with the same formulas.
        let model = MoreLFlash::new(MoreLFlashConfig::tiny());
        let ids: Vec<usize> = (0..12).map(|i| i % 64).collect();
        let logits = model.forward_ids(&ids, 2, 6);
        assert_eq!(logits.shape(), &[2, 6, 64]);
        assert!(logits.data().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn state_dict_names_and_roundtrip() {
        let model = MoreLFlash::new(MoreLFlashConfig::tiny());
        let names: Vec<String> = model
            .named_parameters()
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        for expected in [
            "emb.weight",
            "blocks.0.norm.w",
            "blocks.0.wqkv.weight",
            "blocks.0.wo.weight",
            "blocks.0.wa.weight",
            "blocks.0.ww.weight",
            "blocks.0.taps",
            "blocks.0.walpha.weight",
            "blocks.0.post.w",
            "blocks.0.wg.weight",
            "blocks.0.ffn_gate_up.weight",
            "blocks.0.ffn_down.weight",
            "blocks.1.norm.w",
            "blocks.1.wq.weight",
            "blocks.1.wk.weight",
            "blocks.1.wv.weight",
            "blocks.1.wo.weight",
            "blocks.1.post.w",
            "blocks.1.ffn_gate.weight",
            "blocks.1.ffn_up.weight",
            "blocks.1.ffn_down.weight",
            "last.w",
        ] {
            assert!(names.iter().any(|n| n == expected), "missing {expected}");
        }

        let (ids, _) = tiny_ids();
        let before = model.forward_ids(&ids, 2, 8).data();
        let mut other = MoreLFlash::new(MoreLFlashConfig {
            seed: 7,
            ..MoreLFlashConfig::tiny()
        });
        other
            .load_state_dict(&model.state_dict())
            .expect("state dict roundtrip");
        let after = other.forward_ids(&ids, 2, 8).data();
        let max_diff = before
            .iter()
            .zip(&after)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "roundtrip logits differ by {max_diff}");
    }
    #[test]
    fn delta_ref_backward_gradcheck() {
        // Finite-difference check of the hand-derived delta adjoint
        // (the same derivation the fused HIP kernel implements).
        // B=1,H=2,T=6 (chunks 4+2 tail),dh=4.
        let (batch, heads, seq, chunk, dh) = (1usize, 2usize, 6usize, 4usize, 4usize);
        let n = batch * heads * seq * dh;
        let mut seed = 12345u64;
        let mut rand = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let q: Vec<f32> = (0..n).map(|_| rand() * 0.8).collect();
        let k: Vec<f32> = (0..n).map(|_| rand()).collect();
        let v: Vec<f32> = (0..n).map(|_| rand()).collect();
        let beta: Vec<f32> = (0..batch * seq).map(|_| 0.3 + rand().abs()).collect();
        // decayaf alpha range (0.9, 0.999): logd strictly decreasing.
        let alpha: Vec<f32> = (0..batch * heads * seq)
            .map(|_| 0.92 + rand().abs() * 0.07)
            .collect();
        let dout: Vec<f32> = (0..n).map(|_| rand()).collect();
        let loss = |q: &[f32], k: &[f32], v: &[f32], beta: &[f32], alpha: &[f32]| {
            let (out, _, _) =
                delta_chunkwise_ref(q, k, v, beta, alpha, batch, heads, seq, chunk, dh);
            out.iter().zip(&dout).map(|(o, d)| o * d).sum::<f32>()
        };
        let (_, e_saved, state_snap) =
            delta_chunkwise_ref(&q, &k, &v, &beta, &alpha, batch, heads, seq, chunk, dh);
        let (dq, dk, dv, dbeta, dalpha) = delta_chunkwise_ref_backward(
            &q, &k, &v, &beta, &alpha, &e_saved, &state_snap, &dout, batch, heads, seq,
            chunk, dh,
        );
        let eps = 1e-3f32;
        let check = |name: &str, base: &[f32], grad: &[f32], which: usize| {
            for idx in (0..base.len()).step_by(3) {
                let mut plus = base.to_vec();
                plus[idx] += eps;
                let mut minus = base.to_vec();
                minus[idx] -= eps;
                let (lp, lm) = match which {
                    0 => (loss(&plus, &k, &v, &beta, &alpha), loss(&minus, &k, &v, &beta, &alpha)),
                    1 => (loss(&q, &plus, &v, &beta, &alpha), loss(&q, &minus, &v, &beta, &alpha)),
                    2 => (loss(&q, &k, &plus, &beta, &alpha), loss(&q, &k, &minus, &beta, &alpha)),
                    3 => (loss(&q, &k, &v, &plus, &alpha), loss(&q, &k, &v, &minus, &alpha)),
                    _ => (loss(&q, &k, &v, &beta, &plus), loss(&q, &k, &v, &beta, &minus)),
                };
                let numeric = (lp - lm) / (2.0 * eps);
                let analytic = grad[idx];
                assert!(
                    (numeric - analytic).abs() < 2e-2 + 0.05 * numeric.abs(),
                    "{name}[{idx}] numeric {numeric} analytic {analytic}"
                );
            }
        };
        check("dq", &q, &dq, 0);
        check("dk", &k, &dk, 1);
        check("dv", &v, &dv, 2);
        check("dbeta", &beta, &dbeta, 3);
        check("dalpha", &alpha, &dalpha, 4);
    }

    #[test]
    fn fused_switches_noop_on_cpu() {
        // Fused switches only take effect on ROCm; on CPU the loss is
        // bit-identical to the composed path.
        let (ids, targets) = tiny_ids();
        let plain = MoreLFlash::new(MoreLFlashConfig::tiny());
        let fused = MoreLFlash::new(MoreLFlashConfig {
            fused_delta: true,
            flash_attention: true,
            fused_ce: true,
            ..MoreLFlashConfig::tiny()
        });
        let (_, l1) = plain.forward_with_loss(&ids, &targets, 2, 8);
        let (_, l2) = fused.forward_with_loss(&ids, &targets, 2, 8);
        assert_eq!(l1.item(), l2.item());
    }

    #[test]
    fn gemm_epilogue_tiny_loss_close_and_grads_flow() {
        // Epilogue wiring (wo residual, bf16-out gate_up/gate/up,
        // ffn_down residual) on CPU oracle: loss within bf16
        // rounding of the plain bf16 path, grads finite.
        let (ids, targets) = tiny_ids();
        let plain = MoreLFlash::new(MoreLFlashConfig {
            bf16_linear: true,
            ..MoreLFlashConfig::tiny()
        });
        let epi = MoreLFlash::new(MoreLFlashConfig {
            bf16_linear: true,
            gemm_epilogue: true,
            ..MoreLFlashConfig::tiny()
        });
        let (_, l1) = plain.forward_with_loss(&ids, &targets, 2, 8);
        let (_, l2) = epi.forward_with_loss(&ids, &targets, 2, 8);
        let diff = (l1.item() - l2.item()).abs();
        assert!(diff < 0.05, "epilogue loss diff {diff} ({} vs {})", l1.item(), l2.item());
        l2.backward();
        for (name, p) in epi.named_parameters() {
            if name.contains("wa.") {
                continue; // decayaf-unused, no grad by design
            }
            let g = p.tensor().grad().unwrap_or_else(|| panic!("no grad {name}"));
            assert!(
                g.data().iter().all(|v| v.is_finite()),
                "non-finite grad {name}"
            );
        }
    }
}

// ---------------------------------------------------------------------
// Incremental decoding (inference step; cache types in crate::inference)
// ---------------------------------------------------------------------
//
// Single-token stepping, mathematically identical to the chunkwise
// `forward` above — not an approximation:
//
// Delta layer, per head, with u = normalize(k):
//   S <- alpha * S                       (alpha: per-head scalar)
//   e  = (v - u @ S) / 1.0001            (1.0001 = chunkwise A diagonal)
//   S <- S + beta * u^T @ e              (beta: per-token scalar)
//   mem = q @ S                          (read-after-write, qscale 1)
// Unrolling this over a chunk reproduces the triangular solve
// (1.0001 I + L) e = v - d*(u@S0) and the readout
// d*(q@S0) + tril0((q u^T)*ratio) @ (beta*e) exactly: the decayed
// state before the write already contains every earlier write of the
// chunk scaled by its ratio d_t/d_m. Dropping the /1.0001 would bias
// every step. Tap local conv reads v_prev1/v_prev2 from the cache
// (zero at position 0, as the zero-padded shift in `tap_conv`).
//
// Transformer layer: RoPE at pos_offset = cache position, new K/V
// appended to the cache, SDPA with causal=false (the cache holds
// exactly the past + current token, so there is nothing to mask;
// SDPA's causal mode assumes Lq == Lk aligned from 0 and must not be
// used here).
//
// Equivalence is pinned by tests in crate::inference (step logits vs
// forward_ids at every position, across chunk boundaries).

use crate::inference::{LayerCache, MoreLFlashCache};

impl MoreLBlock {
    /// One token: x [B,1,D] -> [B,1,D], updating the delta state and
    /// tap history in place (by replacement; no tensor is mutated
    /// through a shared handle).
    fn forward_step(
        &self,
        x: &Tensor,
        state: &mut Tensor,
        v_prev1: &mut Tensor,
        v_prev2: &mut Tensor,
    ) -> Tensor {
        let c = &self.config;
        let batch = x.shape()[0];
        let bf16 = c.bf16_linear;
        let h = rms(x, &self.norm_w);
        let qkv = linear(&h, &self.wqkv, bf16);
        let (qh, kh, vh) = functional::qkv_tanh_split_heads(&qkv, c.heads);
        // v in [B,D] for the tap conv / history.
        let v = vh.permute(&[0, 2, 1, 3]).reshape(&[batch, c.d]);

        // beta [B,1,1,1] (per token), alpha [B,H,1,1] (per head).
        let beta = functional::sigmoid_affine(
            &linear(&h, &self.ww, bf16).narrow(2, 0, 1),
            2.0,
            c.beta_scale,
            0.0,
        )
        .reshape(&[batch, 1, 1, 1]);
        let alpha = functional::sigmoid_affine(
            &linear(&h, &self.walpha, bf16),
            5.0,
            0.999 - c.alpha_floor,
            c.alpha_floor,
        )
        .reshape(&[batch, 1, c.heads, 1])
        .permute(&[0, 2, 1, 3]);

        let u = kh.l2_normalize(3); // [B,H,1,dh]
        let decayed = alpha.mul(state);
        let e = vh.sub(&u.matmul(&decayed)).div_scalar(1.0001);
        let new_state = decayed.add(
            &u.permute(&[0, 1, 3, 2])
                .matmul(&beta.mul(&e)),
        );
        let mem = qh
            .matmul(&new_state)
            .permute(&[0, 2, 1, 3])
            .reshape(&[batch, 1, c.d]);
        *state = new_state;

        // local = taps[0]*v + taps[1]*v_prev1 + taps[2]*v_prev2,
        // then shift the history (initial zeros, as in tap_conv).
        let tap = |i: usize| self.taps.tensor().narrow(0, i, 1).reshape(&[c.d]);
        let local = v
            .mul(&tap(0))
            .add(&v_prev1.mul(&tap(1)))
            .add(&v_prev2.mul(&tap(2)))
            .reshape(&[batch, 1, c.d]);
        *v_prev2 = v_prev1.clone();
        *v_prev1 = v;

        let r = x.add(&linear(&local.add(&mem), &self.wo, bf16));
        let u_post = rms(&r, &self.post_w);
        let gate = linear(&u_post, &self.wg, bf16).sigmoid(); // [B,1,1]
        let gu = linear(&u_post, &self.ffn_gate_up, bf16);
        let ffn_hidden = functional::split_silu_mul(&gu);
        let ffn = linear(&ffn_hidden, &self.ffn_down, bf16);
        r.add(&gate.mul(&ffn))
    }
}

impl TransformerBlock {
    /// One token: x [B,1,D] -> [B,1,D] at absolute `position`,
    /// appending RoPE'd K / raw V to the cache.
    fn forward_step(
        &self,
        x: &Tensor,
        position: usize,
        k_cache: &mut Option<Tensor>,
        v_cache: &mut Option<Tensor>,
    ) -> Tensor {
        let c = &self.config;
        let batch = x.shape()[0];
        let (heads, dh) = (c.heads, c.head_dim());
        let bf16 = c.bf16_linear;
        let h = rms(x, &self.norm_w);
        let split_heads = |t: Tensor| {
            t.reshape(&[batch, 1, heads, dh]).permute(&[0, 2, 1, 3])
        };
        let q = functional::rope_bhtd(&split_heads(linear(&h, &self.wq, bf16)), position);
        let k = functional::rope_bhtd(&split_heads(linear(&h, &self.wk, bf16)), position);
        let v = split_heads(linear(&h, &self.wv, bf16));
        let k_all = match k_cache.take() {
            Some(prev) => Tensor::cat(&[prev, k], 2),
            None => k,
        };
        let v_all = match v_cache.take() {
            Some(prev) => Tensor::cat(&[prev, v], 2),
            None => v,
        };
        // causal=false: cache = past + current only, nothing to mask.
        // (SDPA causal assumes Lq == Lk from position 0.)
        let attn = functional::scaled_dot_product_attention(&q, &k_all, &v_all, false)
            .permute(&[0, 2, 1, 3])
            .reshape(&[batch, 1, c.d]);
        *k_cache = Some(k_all);
        *v_cache = Some(v_all);
        let r = x.add(&linear(&attn, &self.wo, bf16));
        let u = rms(&r, &self.post_w);
        let ffn_hidden =
            linear(&u, &self.ffn_gate, bf16).silu_mul(&linear(&u, &self.ffn_up, bf16));
        let ffn = linear(&ffn_hidden, &self.ffn_down, bf16);
        r.add(&ffn)
    }
}

impl Block {
    fn forward_step(&self, x: &Tensor, cache: &mut LayerCache, position: usize) -> Tensor {
        match (self, cache) {
            (
                Block::MoreL(b),
                LayerCache::Delta {
                    state,
                    v_prev1,
                    v_prev2,
                },
            ) => b.forward_step(x, state, v_prev1, v_prev2),
            (Block::Transformer(b), LayerCache::Attention { k, v }) => {
                b.forward_step(x, position, k, v)
            }
            _ => panic!(
                "forward_step: cache layer kind does not match model layer \
                 (cache built from a different config?)"
            ),
        }
    }
}

impl MoreLFlash {
    /// Device the parameters live on (cache must be built on it).
    pub fn device(&self) -> Device {
        self.emb.device()
    }

    /// Advance one token per batch row: `ids` has `cache.batch()`
    /// entries, returns logits `[batch, vocab]` for the *next* token
    /// and updates `cache` (position += 1). Equivalent to the last
    /// position of `forward_ids` over the whole sequence so far —
    /// see the equivalence tests in `crate::inference`. Wrap in
    /// `no_grad` for inference; gradients through the cache are not
    /// a supported training path.
    pub fn forward_step(&self, ids: &[usize], cache: &mut MoreLFlashCache) -> Tensor {
        assert_eq!(
            ids.len(),
            cache.batch(),
            "forward_step: {} ids for cache batch {}",
            ids.len(),
            cache.batch()
        );
        assert!(
            ids.iter().all(|&id| id < self.config.vocab),
            "forward_step: id out of vocab range"
        );
        let cc = cache.config();
        assert!(
            cc.vocab == self.config.vocab
                && cc.d == self.config.d
                && cc.layers == self.config.layers
                && cc.heads == self.config.heads
                && cc.transformer_every == self.config.transformer_every,
            "forward_step: cache config does not match model config"
        );
        assert_eq!(
            cache.device(),
            self.device(),
            "forward_step: cache device != model device"
        );
        let batch = cache.batch();
        let position = cache.position;
        let mut h = functional::embedding(self.emb.tensor(), ids)
            .reshape(&[batch, 1, self.config.d]);
        for (block, layer_cache) in self.blocks.iter().zip(cache.layers.iter_mut()) {
            h = block.forward_step(&h, layer_cache, position);
        }
        cache.position += 1;
        linear(&rms(&h, &self.last_w), &self.emb, self.config.bf16_linear)
            .reshape(&[batch, self.config.vocab])
    }

    /// Feed a whole prompt through the cache token by token and
    /// return the next-token logits `[batch, vocab]`. `ids` is
    /// row-major `[batch, seq]` with `batch = cache.batch()`; `seq`
    /// is inferred. This is O(seq) single steps — a chunkwise
    /// prefill reusing the training scan is not implemented yet, so
    /// long prompts cost one step per token (delta layers stay O(1)
    /// state per step; attention layers attend over the growing KV).
    pub fn prefill(&self, ids: &[usize], cache: &mut MoreLFlashCache) -> Tensor {
        let batch = cache.batch();
        assert!(
            !ids.is_empty() && ids.len() % batch == 0,
            "prefill: {} ids is not a non-empty multiple of batch {batch}",
            ids.len()
        );
        let seq = ids.len() / batch;
        let mut logits = None;
        for t in 0..seq {
            let step_ids: Vec<usize> = (0..batch).map(|b| ids[b * seq + t]).collect();
            logits = Some(self.forward_step(&step_ids, cache));
        }
        logits.unwrap()
    }
}
