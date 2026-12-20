//! Training loop for [`MoreLFlash`]: config, LR schedule, gradient
//! accumulation, clipping, non-finite skip, evaluation, and
//! checkpoint save/resume — the Rust counterpart of the bakeoff
//! PyTorch trainer (`morel-bakeoff/train.py`) and, in shape, of
//! HF `Trainer` (see `docs/TRAINING.md` for the对照 table and the
//! honest unimplemented list).
//!
//! Beyond bakeoff parity, this module carries the training-side
//! completions: Muon/AdamW hybrid optimizer selection
//! ([`OptimizerKind`]), per-layer gradient checkpointing
//! ([`GradCheckpoint`], `TrainConfig::grad_checkpoint`), epoch-shuffle
//! sampling (`data::SamplingMode`), a data-parallel gradient
//! all-reduce seam ([`GradAllReduce`] + CPU [`LocalAllReduce`]
//! simulation; RCCL is *not* bound -- see its docs), parallel CPU
//! eval ([`Trainer::eval_parallel`]), and the bf16 grad-scaler
//! non-requirement argument (docs/TRAINING.md: bf16 has f32's
//! exponent range and master weights/grads stay f32, and there is
//! no f16 dtype/path in this crate, so no scaler is implemented).
//!
//! Bakeoff semantics kept exactly:
//! - AdamW betas (0.9, 0.95), eps 1e-8; decay group = params with
//!   `ndim >= 2` at `weight_decay` (0.1), no-decay group = the rest
//!   at 0. Two [`AdamW`] instances stand in for PyTorch param
//!   groups (same math, same per-group lr).
//! - LR: linear warmup `lr*(step+1)/warmup`, then cosine decay to
//!   `min_lr_ratio * lr` over `total_steps`.
//! - `total_steps = total_tokens / (micro_batch*accum*seq)`
//!   (integer division), optionally capped by `max_steps`.
//! - Grad accumulation: `(loss/accum).backward()` per micro-batch,
//!   then one clip + one optimizer step.
//! - Non-finite loss or grad norm: skip the update, zero grads,
//!   but `step`/`tokens_seen` still advance (bakeoff `continue`s
//!   after counting). The log line is marked `skipped`.
//! - Eval: fixed-seed sampler (999), 20 batches, `no_grad`, mean
//!   loss. Perplexity = `exp(loss)` is reported alongside.
//!
//! Log steps, skipped steps, eval, and checkpoint save/load also
//! emit structured lines through [`crate::log`] (target `"train"`)
//! in addition to the `on_log` callback; control them with
//! `MOREL_LOG` / `MOREL_LOG_FORMAT` / `MOREL_LOG_FILE`.
//!
//! Deliberate differences:
//! - The logged `lr` is the lr *used for that step's update*;
//!   bakeoff logs `lr_at(step)` after incrementing, i.e. the next
//!   step's lr. Same schedule, one-step label shift in the log.
//! - Checkpoints are this crate's own format (`MFCK`, below), not
//!   `torch.save`. Bakeoff `ckpt.pt` moves through the MFTE
//!   intermediate format: `scripts/convert_torch_ckpt.py export`
//!   (ckpt.pt -> MFTE), then [`Trainer::load_torch_export`] or
//!   `torch_import::convert_torch_export_to_mfck`; rollback is
//!   MFCK -> MFTE -> ckpt.pt. See `src/torch_import.rs` and
//!   docs/TRAINING.md for the known differences (sampler RNG reseed,
//!   wa moments zero-filled, schedule supplied by the operator).
//! - bf16: bakeoff wraps forward in `autocast(bf16)` on GPU. Here
//!   `TrainConfig::bf16` maps to `MoreLFlashConfig::bf16_linear`
//!   (bf16 GEMM path; on ROCm the WMMA/MFMA route, on CPU
//!   bf16-rounded operands as a numerics yardstick). Master
//!   weights/grads/optimizer state stay f32 either way.

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::data::{
    eval_sampler, BatchSampler, EpochSampler, PrefetchSampler, SamplingMode, TokenDataset,
    DEFAULT_EVAL_BATCHES, DEFAULT_EVAL_SEED,
};
use crate::error::{Error, Result};
use crate::models::{MoreLFlash, MoreLFlashConfig};
use crate::nn::Module;
use crate::optim::{clip_grad_norm_, split_muon_adam, AdamW, MuonAdamW};
use crate::stability::{
    cleanup_stale_tmps, commit_tmp_file, discard_tmp_file, is_disk_full,
    list_checkpoint_backups, preflight_checkpoint, prune_checkpoint_backups,
    rotate_current_to_backup, shutdown_requested, write_tmp_file, AlertLevel, AlertSink,
    CheckpointSaveOutcome, GuardAction, GuardStats, Heartbeat, NumericGuard, PreflightDecision,
    StabilityAlert, StabilityConfig, StabilityMonitor,
};
use crate::tensor::{no_grad, Device, IdsStaging, PreuploadedBatch, Tensor};

// ---------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------

/// Training hyperparameters. `Default` mirrors bakeoff's CLI
/// defaults (lr 6e-4, warmup 200, min_lr_ratio 0.1, wd 0.1,
/// betas (0.9, 0.95), eps 1e-8, clip 1.0, micro 32, accum 4,
/// seq 2048, seed 1337) except `total_tokens`, which bakeoff
/// defaults to 6e9 — here it is `None` so a bare `TrainConfig`
/// cannot accidentally launch a 6B-token run; set `total_tokens`
/// or `max_steps` explicitly.
#[derive(Clone, Debug)]
pub struct TrainConfig {
    /// Peak learning rate (end of warmup).
    pub lr: f32,
    /// Linear-warmup length in optimizer steps. 0 = no warmup.
    pub warmup_steps: usize,
    /// Cosine floor as a fraction of `lr` (bakeoff 0.1).
    pub min_lr_ratio: f32,
    /// Weight decay for the `ndim >= 2` group (bakeoff 0.1).
    pub weight_decay: f32,
    pub betas: (f32, f32),
    pub eps: f32,
    /// Global grad-norm clip (bakeoff 1.0). `f32::INFINITY` is
    /// rejected by validation — use a huge finite value to
    /// effectively disable, so the norm is still measured/logged.
    pub grad_clip: f32,
    /// Sequences per micro-batch (per forward/backward).
    pub micro_batch: usize,
    /// Micro-batches per optimizer step.
    pub accum_steps: usize,
    pub seq_len: usize,
    /// Hard cap on optimizer steps; `train()` stops here even if
    /// `total_tokens` allows more (bakeoff `--max-steps`).
    pub max_steps: Option<usize>,
    /// Token budget; `total_steps = total_tokens / tokens_per_step`.
    pub total_tokens: Option<u64>,
    /// Log every N steps (step 1 always logs, like bakeoff).
    /// The callback still fires only on log steps; use
    /// `log_every = 1` to observe every step.
    pub log_every: usize,
    /// If set, save a checkpoint to this path every
    /// `ckpt_every_steps` steps (and the caller decides about a
    /// final save). Atomic write (tmp + rename).
    pub ckpt_path: Option<PathBuf>,
    pub ckpt_every_steps: Option<usize>,
    /// Route Linears through the bf16 path
    /// (`MoreLFlashConfig::bf16_linear`). Applied when the model is
    /// built by [`Trainer::new`]; if you pass a prebuilt model to
    /// [`Trainer::with_model`], set it on the model config yourself
    /// — the trainer checks and errors on mismatch rather than
    /// silently training in the wrong precision.
    pub bf16: bool,
    /// Training sampler seed (bakeoff 1337).
    pub seed: u64,
    pub device: Device,
    /// Optimizer recipe: bakeoff AdamW decay/nodecay groups
    /// (default, parity path) or the Muon/AdamW hybrid
    /// (bakeoff `--muon`, with the embedding exclusion fixed --
    /// see `optim::is_muon_param`).
    pub optimizer: OptimizerKind,
    /// Per-layer gradient checkpointing (bakeoff `--grad-ckpt`):
    /// block activations are not saved; each block is recomputed
    /// in backward from its saved input. Trades ~one extra block
    /// forward per micro-batch for O(layers) -> O(1) saved block
    /// activations (see [`activation_bytes_estimate`]). Gradients
    /// are identical to the uncheckpointed path for deterministic
    /// blocks (this model has no dropout/RNG in blocks).
    pub grad_checkpoint: bool,
    /// Batch sampling semantics: bakeoff random windows (default)
    /// or epoch shuffle. Not interchangeable mid-run; checkpoint
    /// state is mode-specific and a mode mismatch on resume is an
    /// `Err`.
    pub sampling: SamplingMode,
    /// Fused single-kernel delta chunkwise scan on ROCm
    /// (`MoreLFlashConfig::fused_delta`). Default off until
    /// on-card alignment passes; no effect on CPU. Applied by
    /// [`Trainer::new`]; [`Trainer::with_model`] errors on
    /// mismatch, same contract as `bf16`.
    pub fused_delta: bool,
    /// FlashAttention blocked causal attention on ROCm
    /// (`MoreLFlashConfig::flash_attention`). Default off,
    /// same contract as `fused_delta`.
    pub flash_attention: bool,
    /// Fused cross-entropy on ROCm (`MoreLFlashConfig::fused_ce`).
    /// Default off, same contract as `fused_delta`.
    pub fused_ce: bool,
    /// GEMM epilogue fusion on the bf16 path
    /// (`MoreLFlashConfig::gemm_epilogue`; env
    /// `MOREL_FLOW_GEMM_EPILOGUE` overrides at runtime).
    /// Default off until on-card A/B; requires `bf16`.
    pub gemm_epilogue: bool,
    /// Double-buffered ids/targets pre-upload in the training
    /// loop: two persistent [`PreuploadedBatch`] slots alternate,
    /// micro-batch N+1 is staged/uploaded (pinned + async H2D on
    /// ROCm when available, pageable sync otherwise — see
    /// [`Trainer::ids_staging`]) before micro-batch N computes.
    /// Default on: same math and sampler sequence, removes the
    /// per-micro-batch host-slice uploads the launch audit's
    /// optimized column assumes. Off restores the host-slice
    /// path for A/B.
    pub preupload_ids: bool,
}

/// Optimizer recipe selection for [`Trainer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OptimizerKind {
    /// AdamW, ndim>=2 decay / rest no-decay (bakeoff default).
    #[default]
    AdamW,
    /// Muon for matrix weights (33x base lr), AdamW (wd 0) for
    /// embeddings/head/norms/biases (bakeoff `--muon` recipe).
    Muon,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            lr: 6e-4,
            warmup_steps: 200,
            min_lr_ratio: 0.1,
            weight_decay: 0.1,
            betas: (0.9, 0.95),
            eps: 1e-8,
            grad_clip: 1.0,
            micro_batch: 32,
            accum_steps: 4,
            seq_len: 2048,
            max_steps: None,
            total_tokens: None,
            log_every: 10,
            ckpt_path: None,
            ckpt_every_steps: None,
            bf16: false,
            seed: 1337,
            device: Device::Cpu,
            optimizer: OptimizerKind::AdamW,
            grad_checkpoint: false,
            sampling: SamplingMode::RandomWindow,
            fused_delta: false,
            flash_attention: false,
            fused_ce: false,
            gemm_epilogue: false,
            preupload_ids: true,
        }
    }
}

impl TrainConfig {
    /// Tokens consumed per optimizer step:
    /// `micro_batch * accum_steps * seq_len`.
    pub fn tokens_per_step(&self) -> u64 {
        self.micro_batch as u64 * self.accum_steps as u64 * self.seq_len as u64
    }

    /// Total optimizer steps implied by the config:
    /// `total_tokens / tokens_per_step`, capped by `max_steps`.
    /// `None` when neither bound is set (open-ended; `train()`
    /// errors, `train_steps(n)` still works). Note the cosine
    /// schedule needs a horizon: with only `max_steps` set, that
    /// is the horizon; with neither, the scheduler falls back to
    /// warmup-then-constant-peak (documented on [`LrScheduler`]).
    pub fn total_steps(&self) -> Option<usize> {
        let by_tokens = self
            .total_tokens
            .map(|t| (t / self.tokens_per_step().max(1)) as usize);
        match (by_tokens, self.max_steps) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// Reject nonsense up front with `Err`, not a panic mid-run.
    /// Every rule here corresponds to a real bakeoff footgun or a
    /// downstream assert (AdamW's, clip's, the sampler's).
    pub fn validate(&self) -> Result<()> {
        fn bad(msg: String) -> Error {
            Error::InvalidArgument(format!("TrainConfig: {msg}"))
        }
        if !self.lr.is_finite() || self.lr <= 0.0 {
            return Err(bad(format!("lr must be positive finite, got {}", self.lr)));
        }
        if !self.min_lr_ratio.is_finite() || !(0.0..=1.0).contains(&self.min_lr_ratio) {
            return Err(bad(format!(
                "min_lr_ratio must be in [0, 1], got {}",
                self.min_lr_ratio
            )));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(bad(format!(
                "weight_decay must be >= 0 finite, got {}",
                self.weight_decay
            )));
        }
        if !(0.0..1.0).contains(&self.betas.0) || !(0.0..1.0).contains(&self.betas.1) {
            return Err(bad(format!(
                "betas must be in [0, 1), got {:?}",
                self.betas
            )));
        }
        if !self.eps.is_finite() || self.eps < 0.0 {
            return Err(bad(format!("eps must be >= 0 finite, got {}", self.eps)));
        }
        if !self.grad_clip.is_finite() || self.grad_clip <= 0.0 {
            return Err(bad(format!(
                "grad_clip must be positive finite, got {}",
                self.grad_clip
            )));
        }
        if self.micro_batch == 0 {
            return Err(bad("micro_batch must be >= 1".into()));
        }
        if self.accum_steps == 0 {
            return Err(bad("accum_steps must be >= 1".into()));
        }
        if self.seq_len == 0 {
            return Err(bad("seq_len must be >= 1".into()));
        }
        if self.log_every == 0 {
            return Err(bad("log_every must be >= 1".into()));
        }
        if let Some(0) = self.max_steps {
            return Err(bad("max_steps must be >= 1 when set".into()));
        }
        if let Some(t) = self.total_tokens {
            if t < self.tokens_per_step() {
                return Err(bad(format!(
                    "total_tokens {t} is less than one step's {} tokens \
                     (micro {} x accum {} x seq {}): total_steps would be 0",
                    self.tokens_per_step(),
                    self.micro_batch,
                    self.accum_steps,
                    self.seq_len
                )));
            }
        }
        if let Some(total) = self.total_steps() {
            if self.warmup_steps > total {
                return Err(bad(format!(
                    "warmup_steps {} exceeds total_steps {total}: \
                     lr would never reach peak",
                    self.warmup_steps
                )));
            }
        }
        if self.ckpt_every_steps.is_some() && self.ckpt_path.is_none() {
            return Err(bad(
                "ckpt_every_steps set but ckpt_path is None".into(),
            ));
        }
        if let Some(0) = self.ckpt_every_steps {
            return Err(bad("ckpt_every_steps must be >= 1 when set".into()));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------
// LR schedule
// ---------------------------------------------------------------------

/// Warmup + cosine LR schedule, bakeoff's `lr_at` as a pure
/// function of step (0-based: `lr_at(0)` is the first update's lr).
///
/// ```text
/// step < warmup:  lr * (step+1)/warmup
/// else:           p = (step-warmup)/max(1,total-warmup)
///                 lr * (min_ratio + (1-min_ratio)*0.5*(1+cos(pi*min(p,1))))
/// ```
///
/// If `total_steps` is unknown (`None`, open-ended training), the
/// cosine phase holds peak lr — there is no horizon to decay over.
/// That is a deliberate, documented choice, not a silent default:
/// set `total_tokens`/`max_steps` for real runs.
#[derive(Clone, Copy, Debug)]
pub struct LrScheduler {
    pub peak_lr: f32,
    pub warmup_steps: usize,
    pub min_lr_ratio: f32,
    pub total_steps: Option<usize>,
}

impl LrScheduler {
    pub fn from_config(config: &TrainConfig) -> LrScheduler {
        LrScheduler {
            peak_lr: config.lr,
            warmup_steps: config.warmup_steps,
            min_lr_ratio: config.min_lr_ratio,
            total_steps: config.total_steps(),
        }
    }

    /// LR for the update at 0-based `step`.
    pub fn lr_at(&self, step: usize) -> f32 {
        if step < self.warmup_steps {
            // warmup_steps >= 1 here (step < warmup implies it).
            return self.peak_lr * (step + 1) as f32 / self.warmup_steps as f32;
        }
        let Some(total) = self.total_steps else {
            return self.peak_lr;
        };
        let denom = total.saturating_sub(self.warmup_steps).max(1) as f64;
        let p = ((step - self.warmup_steps) as f64 / denom).min(1.0);
        let cos = 0.5 * (1.0 + (std::f64::consts::PI * p).cos());
        (self.peak_lr as f64
            * (self.min_lr_ratio as f64 + (1.0 - self.min_lr_ratio as f64) * cos))
            as f32
    }
}

// ---------------------------------------------------------------------
// Logs / eval report
// ---------------------------------------------------------------------

/// One training log record (bakeoff's JSONL fields, plus
/// `grad_norm`/`skipped`, which bakeoff only prints on warnings).
#[derive(Clone, Debug)]
pub struct TrainLog {
    /// Completed optimizer steps (1-based count, bakeoff's `step`
    /// after increment).
    pub step: usize,
    /// Mean loss over the accumulation window.
    pub loss: f32,
    /// LR used for this step's update.
    pub lr: f32,
    /// Pre-clip global grad norm.
    pub grad_norm: f32,
    pub tokens_seen: u64,
    /// Tokens/sec since the previous log line (bakeoff's windowed
    /// rate; first line measures from trainer start / last resume).
    pub tok_per_s: f64,
    /// Seconds since the trainer started this `train*` call.
    pub elapsed_s: f64,
    /// True when the update was skipped for non-finite loss/grad
    /// (step/tokens still counted, bakeoff semantics).
    pub skipped: bool,
}

impl TrainLog {
    /// JSON-ish one-liner, field-compatible with bakeoff's log
    /// records (`step/loss/lr/tokens/tok_per_s/elapsed_s`) plus
    /// `grad_norm`/`skipped`. Hand-formatted; no serde in this
    /// zero-dependency crate.
    pub fn to_json_line(&self) -> String {
        format!(
            "{{\"step\": {}, \"loss\": {:.4}, \"lr\": {:.6e}, \"grad_norm\": {:.4}, \
             \"tokens\": {}, \"tok_per_s\": {:.0}, \"elapsed_s\": {:.1}, \"skipped\": {}}}",
            self.step,
            self.loss,
            self.lr,
            self.grad_norm,
            self.tokens_seen,
            self.tok_per_s,
            self.elapsed_s,
            self.skipped
        )
    }
}

/// Result of [`Trainer::eval`].
#[derive(Clone, Copy, Debug)]
pub struct EvalReport {
    /// Mean cross-entropy over the eval batches (nats/token).
    pub loss: f32,
    /// `exp(loss)`.
    pub perplexity: f32,
    pub batches: usize,
    pub tokens: u64,
}

// ---------------------------------------------------------------------
// Trainer
// ---------------------------------------------------------------------

/// Owns the model, the two AdamW groups, the schedule and the
/// training sampler, and runs optimizer steps. Generic over the
/// dataset so `MemoryTokens`/`BinTokens`/`SyntheticTokens` (or a
/// future mmap backend) plug in without boxing.
///
/// Construction order matters and is handled here: build model
/// (applying `bf16` to its config) → move to device → split
/// decay/no-decay → create optimizers (moments land on the
/// parameter device). Moving the model after optimizer creation
/// would strand moments on the old device; the trainer never does
/// that, and neither should callers via `model_mut()`.
pub struct Trainer<'a, D: TokenDataset> {
    config: TrainConfig,
    model: MoreLFlash,
    optimizer: TrainOptimizer,
    scheduler: LrScheduler,
    sampler: TrainSampler<'a, D>,
    /// Data-parallel gradient all-reduce seam (None = single
    /// process). Set via [`Trainer::set_all_reduce`].
    all_reduce: Option<std::sync::Arc<dyn GradAllReduce>>,
    step: usize,
    tokens_seen: u64,
    /// Torch CPU generator state (`gen_state`) preserved verbatim
    /// from a PyTorch import, for rollback. The sampler cannot
    /// consume it (splitmix64 vs torch MT19937) and training does
    /// not advance it; it round-trips through MFCK's MFEX extension
    /// so it is never silently dropped. `None` for native runs.
    torch_gen_state: Option<Vec<u8>>,
    /// Timing window for tok/s: reset at each log line.
    window_start: Instant,
    window_tokens: u64,
    /// Start of the current `train*` call, for `elapsed_s`.
    run_start: Instant,
    // -- long-run stability layer (src/stability.rs, docs/STABILITY.md)
    stability: StabilityConfig,
    guard: NumericGuard,
    monitor: StabilityMonitor,
    /// Alert callback; `RefCell` because checkpoint saving takes
    /// `&self` (existing API) and must still be able to alert.
    alert_sink: RefCell<Option<AlertSink>>,
    /// Guard asked for a rollback after the current step.
    pending_rollback: bool,
    /// Last measured tok/s (log steps only), for heartbeats.
    last_tok_per_s: f64,
    last_save_outcome: RefCell<Option<CheckpointSaveOutcome>>,
    /// Fault-injection hook: next N checkpoint write attempts
    /// fail mid-stream. Test/soak use only.
    injected_write_failures: Cell<usize>,
    /// Double-buffered pre-upload slots (lazily built on first
    /// step when `config.preupload_ids`).
    upload_slots: Option<[PreuploadedBatch; 2]>,
    upload_next_slot: usize,
    upload_count: u64,
}

impl<'a, D: TokenDataset> Trainer<'a, D> {
    /// Build the model from `model_config` (with `config.bf16`
    /// applied to `bf16_linear`), move it to `config.device`, and
    /// set up optimizer groups + sampler.
    ///
    /// Errors: invalid `TrainConfig`, dataset too short for
    /// `seq_len`, dataset `max_token` outside the model vocab
    /// (when the dataset knows it), ROCm requested in a non-ROCm
    /// build. The ROCm check happens *before* model construction
    /// so the failure is a clean `Err`, not a panic inside
    /// `Module::to` after allocating 290M parameters.
    pub fn new(
        config: TrainConfig,
        mut model_config: MoreLFlashConfig,
        data: &'a D,
    ) -> Result<Trainer<'a, D>> {
        config.validate()?;
        check_device_build(config.device)?;
        model_config.bf16_linear = config.bf16;
        model_config.fused_delta = config.fused_delta;
        model_config.flash_attention = config.flash_attention;
        model_config.fused_ce = config.fused_ce;
        model_config.gemm_epilogue = config.gemm_epilogue;
        let model = MoreLFlash::new(model_config);
        Trainer::with_model(config, model, data)
    }

    /// Wrap a prebuilt model. The model's `bf16_linear` must match
    /// `config.bf16` (checked, `Err` on mismatch — precision is
    /// never silently different from the config), and the model is
    /// moved to `config.device` here, before optimizers exist.
    pub fn with_model(
        config: TrainConfig,
        mut model: MoreLFlash,
        data: &'a D,
    ) -> Result<Trainer<'a, D>> {
        config.validate()?;
        check_device_build(config.device)?;
        if model.config().bf16_linear != config.bf16 {
            return Err(Error::InvalidArgument(format!(
                "TrainConfig.bf16={} but model config bf16_linear={}: \
                 set them consistently (Trainer::new applies it for you)",
                config.bf16,
                model.config().bf16_linear
            )));
        }
        for (name, train_v, model_v) in [
            ("fused_delta", config.fused_delta, model.config().fused_delta),
            (
                "flash_attention",
                config.flash_attention,
                model.config().flash_attention,
            ),
            ("fused_ce", config.fused_ce, model.config().fused_ce),
            ("gemm_epilogue", config.gemm_epilogue, model.config().gemm_epilogue),
        ] {
            if train_v != model_v {
                return Err(Error::InvalidArgument(format!(
                    "TrainConfig.{name}={train_v} but model config {name}={model_v}: \
                     set them consistently (Trainer::new applies it for you)"
                )));
            }
        }
        if let Some(max_token) = data.max_token() {
            if max_token as usize >= model.config().vocab {
                return Err(Error::InvalidArgument(format!(
                    "dataset max token {max_token} >= model vocab {}: \
                     wrong corpus or wrong model config",
                    model.config().vocab
                )));
            }
        }
        let sampler = match config.sampling {
            SamplingMode::RandomWindow => {
                TrainSampler::Random(BatchSampler::new(data, config.seq_len, config.seed)?)
            }
            SamplingMode::EpochShuffle => {
                TrainSampler::Epoch(EpochSampler::new(data, config.seq_len, config.seed)?)
            }
        };
        model.to(config.device);
        let optimizer = match config.optimizer {
            OptimizerKind::AdamW => {
                // Bakeoff param groups: ndim>=2 decays, the rest
                // doesn't. (Embeddings are 2-D and decay, as in
                // bakeoff's non-Muon path.)
                let (mut decay, mut nodecay) = (Vec::new(), Vec::new());
                for (_, p) in model.named_parameters() {
                    if p.shape().len() >= 2 {
                        decay.push(p);
                    } else {
                        nodecay.push(p);
                    }
                }
                TrainOptimizer::AdamW {
                    decay: AdamW::new(
                        decay,
                        config.lr,
                        config.betas,
                        config.eps,
                        config.weight_decay,
                    ),
                    nodecay: AdamW::new(
                        nodecay,
                        config.lr,
                        config.betas,
                        config.eps,
                        0.0,
                    ),
                }
            }
            OptimizerKind::Muon => {
                let (muon_params, adam_params) =
                    split_muon_adam(&model.named_parameters());
                TrainOptimizer::Muon(MuonAdamW::new(
                    muon_params,
                    adam_params,
                    config.lr,
                    config.betas,
                    config.eps,
                    config.weight_decay,
                ))
            }
        };
        let scheduler = LrScheduler::from_config(&config);
        model.train();
        Ok(Trainer {
            config,
            model,
            optimizer,
            scheduler,
            sampler,
            all_reduce: None,
            step: 0,
            tokens_seen: 0,
            torch_gen_state: None,
            window_start: Instant::now(),
            window_tokens: 0,
            run_start: Instant::now(),
            stability: StabilityConfig::default(),
            guard: NumericGuard::new(Default::default()),
            monitor: StabilityMonitor::new(Default::default()),
            alert_sink: RefCell::new(None),
            pending_rollback: false,
            last_tok_per_s: 0.0,
            last_save_outcome: RefCell::new(None),
            injected_write_failures: Cell::new(0),
            upload_slots: None,
            upload_next_slot: 0,
            upload_count: 0,
        })
    }

    pub fn config(&self) -> &TrainConfig {
        &self.config
    }

    /// Ids staging actually in use by the double-buffered
    /// pre-upload path (`None` before the first step or when
    /// `preupload_ids` is off). Pinned is reported only when
    /// pinned staging really allocated; otherwise pageable/host
    /// is named as such.
    pub fn ids_staging(&self) -> Option<IdsStaging> {
        self.upload_slots.as_ref().map(|slots| slots[0].staging())
    }

    /// Micro-batches staged through the double buffer so far.
    pub fn preupload_count(&self) -> u64 {
        self.upload_count
    }

    /// Static launch audit for this trainer's actual path
    /// (docs/BENCHMARK.md method): `fused` column only when all
    /// three fused switches are on, `optimized` only when
    /// pre-upload is on (packed clip/AdamW/accum are always in
    /// the Trainer path). Partial switch sets land between
    /// columns; this returns the nearest honest column, not a
    /// measured count.
    pub fn launch_audit_estimate(&self) -> crate::models::LaunchAudit {
        let fused =
            self.config.fused_delta && self.config.flash_attention && self.config.fused_ce;
        crate::models::launch_audit_estimate(
            self.model.config(),
            self.config.seq_len,
            self.config.accum_steps,
            fused,
            self.config.preupload_ids,
        )
    }

    pub fn model(&self) -> &MoreLFlash {
        &self.model
    }

    /// Mutable model access (e.g. toggling ROCm extension switches
    /// before training). Do not move devices or rebuild parameters
    /// through this — optimizer moments/params are already bound.
    pub fn model_mut(&mut self) -> &mut MoreLFlash {
        &mut self.model
    }

    pub fn scheduler(&self) -> &LrScheduler {
        &self.scheduler
    }

    /// Completed optimizer steps (including skipped ones).
    pub fn step(&self) -> usize {
        self.step
    }

    pub fn tokens_seen(&self) -> u64 {
        self.tokens_seen
    }

    /// Preserved torch `gen_state` bytes, if this trainer was
    /// imported from (or resumed from a checkpoint imported from)
    /// PyTorch. Verbatim and not advanced by MoreLFlow training;
    /// exists so a rollback to PyTorch can restore the exact RNG
    /// state the checkpoint was saved with.
    pub fn torch_gen_state(&self) -> Option<&[u8]> {
        self.torch_gen_state.as_deref()
    }

    /// LR the next update will use.
    pub fn current_lr(&self) -> f32 {
        self.scheduler.lr_at(self.step)
    }

    // -- long-run stability API (docs/STABILITY.md) ----------------

    pub fn stability_config(&self) -> &StabilityConfig {
        &self.stability
    }

    /// Replace the stability configuration (checkpoint policy,
    /// numeric guard, resource monitor, heartbeat, shutdown).
    /// Validated up front; on `Err` the old config stays.
    pub fn set_stability_config(&mut self, config: StabilityConfig) -> Result<()> {
        config
            .validate()
            .map_err(|e| Error::InvalidArgument(format!("StabilityConfig: {e}")))?;
        self.guard.set_config(config.guard.clone());
        self.monitor.set_config(config.monitor.clone());
        self.stability = config;
        Ok(())
    }

    /// Install the alert callback (checkpoint skipped/failed,
    /// non-finite steps, rollbacks, resource warnings, shutdown).
    /// Default sink prints to stderr. This is the integration
    /// point for the crate log module.
    pub fn set_alert_sink(&self, sink: AlertSink) {
        *self.alert_sink.borrow_mut() = Some(sink);
    }

    fn emit_alert(&self, alert: StabilityAlert) {
        let mut slot = self.alert_sink.borrow_mut();
        match slot.as_mut() {
            Some(sink) => sink(&alert),
            None => eprintln!("{alert}"),
        }
    }

    /// Numeric-guard counters (non-finite steps, spikes, rollbacks).
    pub fn guard_stats(&self) -> GuardStats {
        self.guard.stats()
    }

    /// Outcome of the most recent guarded checkpoint save.
    pub fn last_save_outcome(&self) -> Option<CheckpointSaveOutcome> {
        self.last_save_outcome.borrow().clone()
    }

    /// Reset the resource monitor's baseline to the next sample
    /// (call after warmup, when shapes/RSS have stabilized).
    pub fn reset_monitor_baseline(&mut self) {
        self.monitor.reset_baseline();
    }

    /// Install SIGTERM/SIGINT handlers and honor them between
    /// steps: on signal, save a checkpoint (if `ckpt_path` set and
    /// `save_on_shutdown`) and stop training cleanly instead of
    /// dying mid-write. Opt-in because a library must not hijack
    /// the host process's signals unasked. Returns whether the
    /// handlers were installed (false on non-Unix).
    pub fn enable_shutdown_handling(&mut self) -> bool {
        self.stability.honor_shutdown_signal = true;
        crate::stability::install_shutdown_handlers()
    }

    /// Fault-injection hook for tests/soak: make the next `n`
    /// checkpoint write attempts fail mid-stream. Production code
    /// never calls this.
    pub fn inject_checkpoint_write_failures(&self, n: usize) {
        self.injected_write_failures.set(n);
    }

    /// Roll back to the last good checkpoint after the guard's
    /// consecutive-non-finite threshold fired. Returns true when
    /// state was actually restored. A missing/unloadable
    /// checkpoint alerts and returns false — training continues
    /// skipping non-finite steps rather than crashing.
    fn attempt_rollback(&mut self) -> Result<bool> {
        let max = self.stability.guard.max_rollbacks;
        if max > 0 && self.guard.stats().rollbacks_done >= max {
            return Err(Error::InvalidArgument(format!(
                "numeric guard: {max} rollbacks already done and loss/grad went \
                 non-finite again; stopping loudly instead of loop-rolling-back \
                 (inspect the run, then resume manually from the last checkpoint)"
            )));
        }
        let path = self
            .stability
            .rollback_ckpt_path
            .clone()
            .or_else(|| self.config.ckpt_path.clone());
        let Some(path) = path else {
            self.emit_alert(StabilityAlert::new(
                AlertLevel::Error,
                "rollback_unavailable",
                Some(self.step),
                "repeated non-finite steps but no rollback checkpoint configured \
                 (set ckpt_path or StabilityConfig.rollback_ckpt_path); \
                 continuing to skip non-finite steps"
                    .into(),
            ));
            self.guard.note_rollback_attempt(false);
            return Ok(false);
        };
        if !path.exists() {
            self.emit_alert(StabilityAlert::new(
                AlertLevel::Error,
                "rollback_unavailable",
                Some(self.step),
                format!(
                    "repeated non-finite steps but rollback checkpoint {} does not \
                     exist yet; continuing to skip non-finite steps",
                    path.display()
                ),
            ));
            self.guard.note_rollback_attempt(false);
            return Ok(false);
        }
        match self.load_checkpoint(&path) {
            Ok(info) => {
                self.guard.note_rollback_attempt(true);
                self.emit_alert(StabilityAlert::new(
                    AlertLevel::Error,
                    "rollback",
                    Some(info.step),
                    format!(
                        "rolled back to checkpoint {} at step {} after repeated \
                         non-finite steps (rollback {} of {})",
                        path.display(),
                        info.step,
                        self.guard.stats().rollbacks_done,
                        if max == 0 {
                            "unlimited".to_string()
                        } else {
                            max.to_string()
                        }
                    ),
                ));
                Ok(true)
            }
            Err(e) => {
                self.guard.note_rollback_attempt(false);
                self.emit_alert(StabilityAlert::new(
                    AlertLevel::Error,
                    "rollback_failed",
                    Some(self.step),
                    format!(
                        "rollback load from {} failed: {e}; continuing to skip \
                         non-finite steps",
                        path.display()
                    ),
                ));
                Ok(false)
            }
        }
    }

    /// Shutdown requested and honored: save (guarded, never
    /// crashes) and report. Returns true when training should stop.
    fn handle_shutdown_if_requested(&mut self) -> bool {
        if !(self.stability.honor_shutdown_signal && shutdown_requested()) {
            return false;
        }
        self.emit_alert(StabilityAlert::new(
            AlertLevel::Warning,
            "shutdown",
            Some(self.step),
            "shutdown signal received; saving checkpoint and stopping at step boundary"
                .into(),
        ));
        if self.stability.save_on_shutdown {
            if let Some(path) = self.config.ckpt_path.clone() {
                let outcome = self.save_checkpoint_guarded(&path);
                self.emit_alert(StabilityAlert::new(
                    if outcome.is_saved() {
                        AlertLevel::Info
                    } else {
                        AlertLevel::Error
                    },
                    "shutdown_save",
                    Some(self.step),
                    outcome.summary(),
                ));
            } else {
                self.emit_alert(StabilityAlert::new(
                    AlertLevel::Warning,
                    "shutdown_save",
                    Some(self.step),
                    "no ckpt_path configured; stopping without a shutdown checkpoint"
                        .into(),
                ));
            }
        }
        true
    }

    fn zero_grads(&self) {
        self.optimizer.zero_grad();
    }

    /// Attach a data-parallel gradient all-reduce (see
    /// [`GradAllReduce`]). After gradient accumulation and before
    /// clipping, every parameter's grad is replaced by the mean
    /// across ranks, so clip + optimizer step see the large-batch
    /// gradient. Each rank must run its own `Trainer` over its own
    /// data shard (different sampler seed, or epoch-shuffle shards)
    /// with identical config; this hook only averages grads, it
    /// does not shard data or broadcast weights (construct ranks
    /// from the same seed/checkpoint so weights start identical,
    /// and identical averaged grads keep them in lockstep).
    pub fn set_all_reduce(&mut self, all_reduce: std::sync::Arc<dyn GradAllReduce>) {
        self.all_reduce = Some(all_reduce);
    }

    fn all_params(&self) -> Vec<crate::nn::Parameter> {
        self.model.parameters()
    }

    /// Run `n` optimizer steps, invoking `on_log` on log steps
    /// (step 1 and every `log_every`). Returns the last step's log
    /// record (whether or not it was a log step), or `None` for
    /// `n == 0` (or a shutdown honored before the first step).
    ///
    /// Long-run stability (docs/STABILITY.md): periodic checkpoint
    /// saving per `ckpt_every_steps` is *guarded* — disk preflight,
    /// rotation, bounded retries; a skipped/failed save alerts and
    /// training continues, it never aborts the run. Repeated
    /// non-finite steps roll back to the last good checkpoint
    /// (guard config); heartbeat and resource-monitor checks run
    /// on their configured cadences; a honored shutdown signal
    /// saves and stops at a step boundary.
    pub fn train_steps(
        &mut self,
        n: usize,
        on_log: impl FnMut(&TrainLog),
    ) -> Result<Option<TrainLog>> {
        Ok(self.train_steps_impl(n, on_log, None)?.0)
    }

    /// Like [`Trainer::train_steps`], but micro-batches are sampled
    /// by a background thread (`depth` batches queued; 2 = double
    /// buffering, 0 = synchronous) so host sampling overlaps device
    /// compute and the next batch is ready for ids pre-upload
    /// (`data::IdsUploader`). The window sequence, checkpoint RNG
    /// state and resume semantics are identical to synchronous
    /// sampling (see `data::PrefetchSampler`); a numeric-guard
    /// rollback disables prefetch for the rest of the call (the
    /// queued windows predate the rollback) and training continues
    /// synchronously from the restored state. On `Err` the sampler
    /// RNG state is left at the last checkpoint sync point.
    pub fn train_steps_prefetch(
        &mut self,
        n: usize,
        depth: usize,
        on_log: impl FnMut(&TrainLog),
    ) -> Result<Option<TrainLog>>
    where
        D: Sync,
    {
        if n == 0 || depth == 0 {
            return self.train_steps(n, on_log);
        }
        if matches!(self.sampler, TrainSampler::Epoch(_)) {
            return Err(Error::InvalidArgument(
                "train_steps_prefetch: prefetch sampler implements random-window                  sampling only; epoch-shuffle mode trains synchronously                  (use train_steps)".into(),
            ));
        }
        let (micro, seq) = (self.config.micro_batch, self.config.seq_len);
        let start_state = self.sampler.state();
        let data = self.sampler.dataset();
        std::thread::scope(|scope| {
            let mut pf = PrefetchSampler::spawn(scope, data, seq, start_state, micro, depth)?;
            let result = self.train_steps_impl(n, on_log, Some(&mut pf));
            let stop_state = pf.stop();
            match result {
                Ok((last, prefetch_dead)) => {
                    if !prefetch_dead {
                        self.sampler.set_state(stop_state?);
                    }
                    Ok(last)
                }
                Err(e) => Err(e),
            }
        })
    }

    /// Shared step loop. `prefetch` (data-prefetch integration)
    /// supplies micro-batches from the background sampler; returns
    /// `(last_log, prefetch_dead)` where `prefetch_dead` means a
    /// rollback invalidated the queue and the caller must not apply
    /// the prefetcher's stop state.
    fn train_steps_impl(
        &mut self,
        n: usize,
        mut on_log: impl FnMut(&TrainLog),
        mut prefetch: Option<&mut PrefetchSampler<'_>>,
    ) -> Result<(Option<TrainLog>, bool)> {
        self.run_start = Instant::now();
        self.window_start = Instant::now();
        self.window_tokens = 0;
        let mut last = None;
        let mut prefetch_dead = false;
        for _ in 0..n {
            // A shutdown save must checkpoint the prefetcher's
            // next-unconsumed-batch state, not the stale sampler.
            if self.stability.honor_shutdown_signal && shutdown_requested() && !prefetch_dead {
                if let Some(pf) = prefetch.as_deref_mut() {
                    self.sampler.set_state(pf.checkpoint_state()?);
                }
            }
            if self.handle_shutdown_if_requested() {
                break;
            }
            let log = match prefetch.as_deref_mut() {
                Some(pf) if !prefetch_dead => self.train_one_step_with(&mut || {
                    pf.next_batch().map(|b| (b.x, b.y))
                })?,
                _ => self.train_one_step()?,
            };
            if log.tok_per_s > 0.0 {
                self.last_tok_per_s = log.tok_per_s;
            }
            if log.step == 1 || log.step % self.config.log_every == 0 {
                on_log(&log);
                // Structured log line alongside the callback; silence
                // with log::set_level(Warn) or MOREL_LOG=warn.
                crate::log_info!(
                    "train",
                    "step",
                    step = log.step,
                    loss = format!("{:.4}", log.loss),
                    lr = format!("{:.6e}", log.lr),
                    grad_norm = format!("{:.4}", log.grad_norm),
                    tokens = log.tokens_seen,
                    tok_per_s = format!("{:.0}", log.tok_per_s),
                    elapsed_s = format!("{:.1}", log.elapsed_s),
                    skipped = log.skipped
                );
            }
            // Numeric-guard rollback: state rewinds to the last
            // good checkpoint; the log above still describes the
            // step that triggered it.
            let mut rolled_back = false;
            if self.pending_rollback {
                self.pending_rollback = false;
                rolled_back = self.attempt_rollback()?;
                if rolled_back && prefetch.is_some() {
                    // Queued windows predate the rollback; continue
                    // synchronously from the restored sampler state.
                    prefetch_dead = true;
                }
            }
            if !rolled_back {
                if let (Some(every), Some(path)) =
                    (self.config.ckpt_every_steps, self.config.ckpt_path.clone())
                {
                    if log.step % every == 0 {
                        // Checkpoint the prefetcher's
                        // next-unconsumed-batch RNG state.
                        if !prefetch_dead {
                            if let Some(pf) = prefetch.as_deref_mut() {
                                if let Ok(state) = pf.checkpoint_state() {
                                    self.sampler.set_state(state);
                                }
                            }
                        }
                        // Guarded: alerts on skip/failure, never
                        // aborts training (the 2026-12-16 disk-full
                        // lesson). Outcome also kept in
                        // last_save_outcome().
                        let _ = self.save_checkpoint_guarded(&path);
                    }
                }
            }
            // Heartbeat for the watchdog (atomic replace).
            if let Some(hb_path) = self.stability.heartbeat_path.clone() {
                if log.step % self.stability.heartbeat_every_steps == 0 {
                    let hb = Heartbeat::now(
                        self.step,
                        log.loss,
                        self.last_tok_per_s,
                        self.tokens_seen,
                    );
                    if let Err(e) = hb.write(&hb_path) {
                        self.emit_alert(StabilityAlert::new(
                            AlertLevel::Warning,
                            "heartbeat_failed",
                            Some(log.step),
                            format!("heartbeat write to {} failed: {e}", hb_path.display()),
                        ));
                    }
                }
            }
            // Periodic resource check (RSS / fds / device allocator).
            if let Some(every) = self.stability.monitor_every_steps {
                if log.step % every == 0 {
                    let report = self.monitor.check(log.step);
                    for warning in &report.warnings {
                        self.emit_alert(warning.to_alert(log.step));
                    }
                }
            }
            last = Some(log);
            if self.stability.honor_shutdown_signal && shutdown_requested() && !prefetch_dead {
                if let Some(pf) = prefetch.as_deref_mut() {
                    self.sampler.set_state(pf.checkpoint_state()?);
                }
            }
            if self.handle_shutdown_if_requested() {
                break;
            }
        }
        Ok((last, prefetch_dead))
    }

    /// Train until `total_steps()` (from `total_tokens` /
    /// `max_steps`). Errors if neither bound is set — open-ended
    /// runs must say so via repeated `train_steps` calls. If the
    /// trainer was resumed past the horizon, this is a no-op
    /// returning `None`.
    pub fn train(&mut self, on_log: impl FnMut(&TrainLog)) -> Result<Option<TrainLog>> {
        let Some(total) = self.config.total_steps() else {
            return Err(Error::InvalidArgument(
                "Trainer::train needs total_tokens or max_steps in TrainConfig \
                 (or call train_steps(n) for an explicit count)"
                    .into(),
            ));
        };
        let remaining = total.saturating_sub(self.step);
        self.train_steps(remaining, on_log)
    }

    fn train_one_step(&mut self) -> Result<TrainLog> {
        // Draw the whole accumulation window up front, then run the
        // shared body. The window sequence and sampler-state
        // advancement are identical to drawing lazily per
        // micro-batch (nothing else consumes the sampler mid-step).
        let (micro, seq) = (self.config.micro_batch, self.config.seq_len);
        let mut batches: Vec<(Vec<usize>, Vec<usize>)> =
            Vec::with_capacity(self.config.accum_steps);
        for _ in 0..self.config.accum_steps {
            batches.push(self.sampler.next_batch(micro, seq));
        }
        let mut iter = batches.into_iter();
        self.train_one_step_with(&mut || {
            iter.next()
                .ok_or_else(|| Error::InvalidArgument("train_one_step: batch underflow".into()))
        })
    }

    fn train_one_step_with(
        &mut self,
        next_batch: &mut dyn FnMut() -> Result<(Vec<usize>, Vec<usize>)>,
    ) -> Result<TrainLog> {
        // Copy the scalars used below: micro_batch_backward needs
        // &mut self, so no config borrow may live across the loop.
        let (accum_steps, grad_clip, tokens_per_step) = (
            self.config.accum_steps,
            self.config.grad_clip,
            self.config.tokens_per_step(),
        );
        let lr = self.scheduler.lr_at(self.step);
        self.optimizer.set_lr(lr);
        self.zero_grads();

        let mut loss_acc = 0.0f32;
        if self.config.preupload_ids {
            // Double-buffered pre-upload with one-batch lookahead:
            // stage micro-batch N+1 into the idle slot (pinned +
            // async H2D on ROCm, pageable/host otherwise) before
            // computing N, so the upload is enqueued ahead of the
            // compute that consumes it. Slot reuse is safe because
            // micro_batch_backward syncs on loss.item() before the
            // slot is rewritten two micro-batches later. Sampler
            // sequence is unchanged (draw order identical).
            let (micro, seq) = (self.config.micro_batch, self.config.seq_len);
            let device = self.config.device;
            if self.upload_slots.is_none() {
                let zeros = vec![0usize; micro * seq];
                self.upload_slots = Some([
                    PreuploadedBatch::new(&zeros, &zeros, micro, seq, device),
                    PreuploadedBatch::new(&zeros, &zeros, micro, seq, device),
                ]);
            }
            let (x, y) = next_batch()?;
            let mut slot = self.upload_next_slot;
            self.stage_upload(slot, &x, &y);
            for i in 0..accum_steps {
                if i + 1 < accum_steps {
                    let (nx, ny) = next_batch()?;
                    self.stage_upload(1 - slot, &nx, &ny);
                }
                loss_acc +=
                    self.micro_batch_backward_preuploaded(slot) / accum_steps as f32;
                slot = 1 - slot;
            }
            self.upload_next_slot = slot;
        } else {
            for _ in 0..accum_steps {
                let (x, y) = next_batch()?;
                // item() before backward inside: bakeoff accumulates
                // loss.item()/accum the same way. On ROCm this syncs
                // per micro-batch — bakeoff pays the same sync; a
                // device-side loss accumulator is future work.
                loss_acc += self.micro_batch_backward(&x, &y) / accum_steps as f32;
            }
        }

        // Data-parallel: average grads across ranks before clip so
        // the clip norm and the update are the large-batch ones.
        if let Some(all_reduce) = &self.all_reduce {
            average_grads(&self.all_params(), all_reduce.as_ref())?;
        }
        let grad_norm = clip_grad_norm_(&self.all_params(), grad_clip);
        // Numeric guard: same skip semantics as bakeoff (non-finite
        // loss/grad => no update, grads zeroed, step/tokens still
        // count), plus consecutive-failure counting toward a
        // rollback and grad-spike recording (docs/STABILITY.md).
        let observation = self.guard.observe(self.step + 1, loss_acc, grad_norm);
        let skipped = observation.action != GuardAction::Proceed;
        debug_assert_eq!(skipped, !(loss_acc.is_finite() && grad_norm.is_finite()));
        if let GuardAction::Rollback { .. } = observation.action {
            self.pending_rollback = true;
        }
        if let Some(spike) = observation.spike {
            self.emit_alert(StabilityAlert::new(
                AlertLevel::Warning,
                "grad_spike",
                Some(spike.step),
                format!(
                    "grad norm {:.4} is {:.1}x the EMA baseline {:.4} \
                     (step proceeded; clipping bounds the update)",
                    spike.grad_norm,
                    spike.grad_norm / spike.baseline.max(f32::MIN_POSITIVE),
                    spike.baseline
                ),
            ));
        }
        if skipped {
            // Bakeoff: warn, zero grads, count step+tokens, no update.
            self.zero_grads();
            let stats = self.guard.stats();
            self.emit_alert(StabilityAlert::new(
                AlertLevel::Warning,
                "nonfinite_step",
                Some(self.step + 1),
                format!(
                    "non-finite loss/grad (loss {loss_acc}, grad_norm {grad_norm}); \
                     update skipped, {} consecutive, {} total{}",
                    stats.consecutive_nonfinite,
                    stats.total_nonfinite,
                    if self.pending_rollback {
                        "; rollback to last good checkpoint triggered"
                    } else {
                        ""
                    }
                ),
            ));
        } else {
            self.optimizer.step();
        }
        self.step += 1;
        self.tokens_seen += tokens_per_step;
        self.window_tokens += tokens_per_step;
        if skipped {
            // Warn on every skip, not just log steps (bakeoff does).
            crate::log_warn!(
                "train",
                "step skipped: non-finite loss or grad norm",
                step = self.step,
                loss = format!("{:.4}", loss_acc),
                grad_norm = format!("{:.4}", grad_norm)
            );
        }

        let is_log_step = self.step == 1 || self.step % self.config.log_every == 0;
        let tok_per_s = if is_log_step {
            let dt = self.window_start.elapsed().as_secs_f64();
            let tps = if dt > 0.0 {
                self.window_tokens as f64 / dt
            } else {
                0.0
            };
            self.window_start = Instant::now();
            self.window_tokens = 0;
            tps
        } else {
            0.0
        };
        Ok(TrainLog {
            step: self.step,
            loss: loss_acc,
            lr,
            grad_norm,
            tokens_seen: self.tokens_seen,
            tok_per_s,
            elapsed_s: self.run_start.elapsed().as_secs_f64(),
            skipped,
        })
    }

    /// Evaluate on `data` with a fresh fixed-seed sampler
    /// (bakeoff: seed 999, 20 batches, `micro_batch`×`seq_len`
    /// windows): mean loss + perplexity under `no_grad`, model in
    /// eval mode, previous train/eval mode restored afterwards.
    /// The training sampler is untouched.
    pub fn eval(
        &mut self,
        data: &dyn TokenDataset,
        batches: usize,
        seed: u64,
    ) -> Result<EvalReport> {
        if batches == 0 {
            return Err(Error::InvalidArgument("eval: batches must be >= 1".into()));
        }
        if let Some(max_token) = data.max_token() {
            if max_token as usize >= self.model.config().vocab {
                return Err(Error::InvalidArgument(format!(
                    "eval dataset max token {max_token} >= model vocab {}",
                    self.model.config().vocab
                )));
            }
        }
        let mut sampler = eval_sampler(data, self.config.seq_len, seed)?;
        let was_training = self.model.is_training();
        self.model.eval();
        let (micro, seq) = (self.config.micro_batch, self.config.seq_len);
        let total_loss = no_grad(|| {
            let mut sum = 0.0f64;
            for _ in 0..batches {
                let (x, y) = sampler.next_batch(micro, seq);
                let (_, loss) = self.model.forward_with_loss(&x, &y, micro, seq);
                sum += loss.item() as f64;
            }
            sum
        });
        if was_training {
            self.model.train();
        }
        let loss = (total_loss / batches as f64) as f32;
        let report = EvalReport {
            loss,
            perplexity: loss.exp(),
            batches,
            tokens: batches as u64 * micro as u64 * seq as u64,
        };
        crate::log_info!(
            "train",
            "eval",
            loss = format!("{:.4}", report.loss),
            perplexity = format!("{:.4}", report.perplexity),
            batches = report.batches,
            tokens = report.tokens
        );
        Ok(report)
    }

    /// Bakeoff-default evaluation: seed 999, 20 batches.
    pub fn eval_default(&mut self, data: &dyn TokenDataset) -> Result<EvalReport> {
        self.eval(data, DEFAULT_EVAL_BATCHES, DEFAULT_EVAL_SEED)
    }


    /// Parallel CPU evaluation: same windows, same mean as
    /// [`Trainer::eval`], computed across `threads` std threads.
    ///
    /// How: batches are pre-sampled serially with the identical
    /// fixed-seed sampler (window sequence unchanged), then each
    /// worker builds a replica model from the current weights
    /// (host copies -- `Tensor` is `Rc`-based and not `Send`, so
    /// the live model cannot be shared across threads) and scores
    /// its slice of batches under `no_grad`. Per-batch losses are
    /// summed in batch order, so the result matches serial eval
    /// bit-for-bit on CPU (same math, same summation order).
    ///
    /// Limits, plainly: CPU only (a ROCm trainer errors instead of
    /// silently evaluating replicas on CPU -- device replicas and
    /// multi-stream eval are not implemented); replica construction
    /// copies all weights per worker, so this pays off when
    /// `batches * micro * seq` compute dominates the copy (large
    /// eval sets), not for the 20-batch default on a big model.
    /// The live model's train/eval mode and sampler are untouched.
    pub fn eval_parallel(
        &mut self,
        data: &dyn TokenDataset,
        batches: usize,
        seed: u64,
        threads: usize,
    ) -> Result<EvalReport> {
        if batches == 0 {
            return Err(Error::InvalidArgument("eval_parallel: batches must be >= 1".into()));
        }
        if threads == 0 {
            return Err(Error::InvalidArgument("eval_parallel: threads must be >= 1".into()));
        }
        if self.config.device != Device::Cpu {
            return Err(Error::InvalidArgument(
                "eval_parallel: CPU only (replica models are host-built; ROCm \
                 multi-stream eval is not implemented) -- use eval() on device".into(),
            ));
        }
        if let Some(max_token) = data.max_token() {
            if max_token as usize >= self.model.config().vocab {
                return Err(Error::InvalidArgument(format!(
                    "eval dataset max token {max_token} >= model vocab {}",
                    self.model.config().vocab
                )));
            }
        }
        let (micro, seq) = (self.config.micro_batch, self.config.seq_len);
        let mut sampler = eval_sampler(data, seq, seed)?;
        let windows: Vec<(Vec<usize>, Vec<usize>)> =
            (0..batches).map(|_| sampler.next_batch(micro, seq)).collect();
        // Host weight snapshot for replicas.
        let weights: Vec<(String, Vec<usize>, Vec<f32>)> = self
            .model
            .state_dict()
            .iter()
            .map(|(name, t)| (name.clone(), t.shape().to_vec(), t.data()))
            .collect();
        let model_config = self.model.config().clone();
        let workers = threads.min(batches);
        let losses: Vec<f64> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for worker in 0..workers {
                let windows = &windows;
                let weights = &weights;
                let model_config = &model_config;
                handles.push(scope.spawn(move || {
                    let mut replica = MoreLFlash::new(model_config.clone());
                    let state: Vec<(String, Tensor)> = weights
                        .iter()
                        .map(|(name, shape, data)| {
                            (name.clone(), Tensor::from_slice(data, shape))
                        })
                        .collect();
                    replica
                        .load_state_dict(&state)
                        .expect("replica weights come from the live model");
                    replica.eval();
                    let mut out: Vec<(usize, f64)> = Vec::new();
                    no_grad(|| {
                        // Strided assignment balances equal-cost batches.
                        let mut idx = worker;
                        while idx < windows.len() {
                            let (x, y) = &windows[idx];
                            let (_, loss) = replica.forward_with_loss(x, y, micro, seq);
                            out.push((idx, loss.item() as f64));
                            idx += workers;
                        }
                    });
                    out
                }));
            }
            let mut losses = vec![0.0f64; batches];
            for handle in handles {
                for (idx, loss) in handle.join().expect("eval worker panicked") {
                    losses[idx] = loss;
                }
            }
            losses
        });
        // Sum in batch order: identical to serial eval.
        let loss = (losses.iter().sum::<f64>() / batches as f64) as f32;
        Ok(EvalReport {
            loss,
            perplexity: loss.exp(),
            batches,
            tokens: batches as u64 * micro as u64 * seq as u64,
        })
    }

    /// One micro-batch forward + `(loss/accum).backward()`, returning
    /// the unscaled loss value. With `grad_checkpoint`, the forward
    /// is replayed block-by-block through [`GradCheckpoint`]
    /// (mirroring `MoreLFlash::forward_with_loss`: embedding ->
    /// blocks -> last RMSNorm (eps 1e-5, models::EPS) -> tied head
    /// -> cross-entropy, bf16/fused-CE switches honored) and the
    /// checkpoint chain is backpropagated right after the loss
    /// backward, before returning.
    fn stage_upload(&mut self, slot: usize, x: &[usize], y: &[usize]) {
        let slots = self.upload_slots.as_mut().expect("upload slots built");
        slots[slot].update(x, y);
        self.upload_count += 1;
    }

    /// Pre-uploaded twin of [`Trainer::micro_batch_backward`]:
    /// ids/targets already resident in double-buffer `slot`.
    fn micro_batch_backward_preuploaded(&mut self, slot: usize) -> f32 {
        let (micro, seq, accum) = (
            self.config.micro_batch,
            self.config.seq_len,
            self.config.accum_steps,
        );
        if !self.config.grad_checkpoint {
            let batch = &self.upload_slots.as_ref().expect("slots")[slot];
            let (_, loss) = self.model.forward_with_loss_preuploaded(batch);
            let value = loss.item();
            loss.div_scalar(accum as f32).backward();
            return value;
        }
        // Grad-checkpoint replay over pre-uploaded embedding/CE.
        let named = self.model.named_parameters();
        let emb = named
            .iter()
            .find(|(n, _)| n == "emb.weight")
            .expect("MoreLFlash always has emb.weight")
            .1
            .clone();
        let last_w = named
            .iter()
            .find(|(n, _)| n == "last.w")
            .expect("MoreLFlash always has last.w")
            .1
            .clone();
        let d = self.model.config().d;
        let vocab = self.model.config().vocab;
        let bf16 = self.model.config().bf16_linear;
        let fused_ce = self.model.config().fused_ce;
        let batch = &self.upload_slots.as_ref().expect("slots")[slot];
        let h0 = crate::functional::embedding_preuploaded(emb.tensor(), &batch.ids)
            .reshape(&[micro, seq, d]);
        let mut chain = GradCheckpoint::new();
        let mut h = h0.clone();
        for block in self.model.children() {
            h = chain.run(&h, move |input| block.forward(input));
        }
        let normed = h.rms_norm(last_w.tensor(), 1e-5);
        let logits = if bf16 {
            crate::functional::linear_bf16(&normed, emb.tensor(), None)
        } else {
            crate::functional::linear(&normed, emb.tensor(), None)
        };
        let flat = logits.reshape(&[micro * seq, vocab]);
        let batch = &self.upload_slots.as_ref().expect("slots")[slot];
        let loss = if fused_ce && flat.device() == Device::Rocm {
            Tensor::cross_entropy_fused_preuploaded(&flat, &batch.targets)
        } else {
            crate::functional::cross_entropy_preuploaded(&flat, &batch.targets)
        };
        let value = loss.item();
        loss.div_scalar(accum as f32).backward();
        if let Some(grad_h0) = chain.backward() {
            inject_grad(&h0, &grad_h0);
        }
        value
    }

    fn micro_batch_backward(&mut self, x: &[usize], y: &[usize]) -> f32 {
        let (micro, seq, accum) = (
            self.config.micro_batch,
            self.config.seq_len,
            self.config.accum_steps,
        );
        if !self.config.grad_checkpoint {
            let (_, loss) = self.model.forward_with_loss(x, y, micro, seq);
            let value = loss.item();
            loss.div_scalar(accum as f32).backward();
            return value;
        }
        let named = self.model.named_parameters();
        let emb = named
            .iter()
            .find(|(n, _)| n == "emb.weight")
            .expect("MoreLFlash always has emb.weight")
            .1
            .clone();
        let last_w = named
            .iter()
            .find(|(n, _)| n == "last.w")
            .expect("MoreLFlash always has last.w")
            .1
            .clone();
        let d = self.model.config().d;
        let vocab = self.model.config().vocab;
        let bf16 = self.model.config().bf16_linear;
        let fused_ce = self.model.config().fused_ce;
        let h0 = crate::functional::embedding(emb.tensor(), x).reshape(&[micro, seq, d]);
        let mut chain = GradCheckpoint::new();
        let mut h = h0.clone();
        for block in self.model.children() {
            h = chain.run(&h, move |input| block.forward(input));
        }
        let normed = h.rms_norm(last_w.tensor(), 1e-5);
        let logits = if bf16 {
            crate::functional::linear_bf16(&normed, emb.tensor(), None)
        } else {
            crate::functional::linear(&normed, emb.tensor(), None)
        };
        let flat = logits.reshape(&[micro * seq, vocab]);
        let loss = if fused_ce && flat.device() == Device::Rocm {
            Tensor::cross_entropy_fused(&flat, y)
        } else {
            crate::functional::cross_entropy(&flat, y)
        };
        let value = loss.item();
        loss.div_scalar(accum as f32).backward();
        // Recompute blocks in reverse; the returned input grad seeds
        // the embedding output (its only consumer was block 0).
        if let Some(grad_h0) = chain.backward() {
            inject_grad(&h0, &grad_h0);
        }
        value
    }
}



// ---------------------------------------------------------------------
// Optimizer / sampler selection (internal enums)
// ---------------------------------------------------------------------

/// The two optimizer recipes behind one step/zero-grad/lr surface.
enum TrainOptimizer {
    AdamW { decay: AdamW, nodecay: AdamW },
    Muon(MuonAdamW),
}

impl TrainOptimizer {
    fn zero_grad(&self) {
        match self {
            TrainOptimizer::AdamW { decay, nodecay } => {
                decay.zero_grad();
                nodecay.zero_grad();
            }
            TrainOptimizer::Muon(opt) => opt.zero_grad(),
        }
    }
    fn set_lr(&mut self, lr: f32) {
        match self {
            TrainOptimizer::AdamW { decay, nodecay } => {
                decay.set_lr(lr);
                nodecay.set_lr(lr);
            }
            // MuonAdamW::set_lr takes the base lr (Muon at 33x).
            TrainOptimizer::Muon(opt) => opt.set_lr(lr),
        }
    }
    fn step(&mut self) {
        match self {
            TrainOptimizer::AdamW { decay, nodecay } => {
                decay.step();
                nodecay.step();
            }
            TrainOptimizer::Muon(opt) => opt.step(),
        }
    }
    fn step_counts(&self) -> (usize, usize) {
        match self {
            TrainOptimizer::AdamW { decay, nodecay } => {
                (decay.step_count(), nodecay.step_count())
            }
            TrainOptimizer::Muon(opt) => {
                (opt.muon().step_count(), opt.adam().step_count())
            }
        }
    }
}

/// The two sampling modes behind one state surface. `state()` is
/// the single `u64` MFCK persists; its meaning is mode-specific
/// (splitmix64 state vs packed epoch/cursor), which is why resume
/// validates the mode (MFTR extension) before restoring it.
enum TrainSampler<'a, D: TokenDataset> {
    Random(BatchSampler<'a, D>),
    Epoch(EpochSampler<'a, D>),
}

impl<'a, D: TokenDataset> TrainSampler<'a, D> {
    fn dataset(&self) -> &'a D {
        match self {
            TrainSampler::Random(s) => s.dataset(),
            TrainSampler::Epoch(s) => s.dataset(),
        }
    }
    fn state(&self) -> u64 {
        match self {
            TrainSampler::Random(s) => s.rng_state(),
            TrainSampler::Epoch(s) => s.state(),
        }
    }
    fn set_state(&mut self, state: u64) {
        match self {
            TrainSampler::Random(s) => s.set_rng_state(state),
            TrainSampler::Epoch(s) => s.set_state(state),
        }
    }
    fn next_batch(&mut self, micro: usize, seq: usize) -> (Vec<usize>, Vec<usize>) {
        match self {
            TrainSampler::Random(s) => s.next_batch(micro, seq),
            TrainSampler::Epoch(s) => s.next_batch(micro, seq),
        }
    }
}

// ---------------------------------------------------------------------
// Gradient checkpointing (activation recomputation)
// ---------------------------------------------------------------------

struct CheckpointSegment<'a> {
    /// Detached copy of the segment input: the only activation
    /// retained per segment (plus the output leaf below).
    saved_input: Tensor,
    /// Detached segment output re-attached as a grad leaf; the
    /// downstream graph is built on this, so backward deposits the
    /// segment's grad-output here instead of flowing into saved
    /// intermediates (there are none).
    output_leaf: Tensor,
    recompute: Box<dyn Fn(&Tensor) -> Tensor + 'a>,
}

/// Per-segment gradient checkpointing (PyTorch
/// `torch.utils.checkpoint`, non-reentrant semantics): forward
/// runs each segment under `no_grad` and retains only its input
/// (and output leaf); backward recomputes each segment once with
/// grad enabled and backpropagates the deposited grad-output
/// through the recomputed graph, accumulating parameter grads and
/// producing the segment's input grad for the previous segment.
///
/// Why this shape: this crate's autograd has no public custom-node
/// API, so the checkpoint boundary is a detached leaf and the
/// chain is driven explicitly -- `run` per segment in forward,
/// then one [`GradCheckpoint::backward`] after the loss backward.
/// [`Trainer`] wires exactly that per micro-batch when
/// `TrainConfig::grad_checkpoint` is set (one segment per
/// MoreLFlash block, mirroring bakeoff `--grad-ckpt`).
///
/// Contract / limits, plainly:
/// - Segments must be deterministic functions of input + parameters
///   (no dropout/RNG, no in-place parameter mutation between
///   forward and backward). MoreLFlash blocks satisfy this; a
///   stochastic segment would recompute a *different* function
///   than forward evaluated (PyTorch checkpoint saves/restores RNG
///   state; this does not).
/// - One backward per chain; no retained-graph / double-backward.
/// - Memory: two boundary tensors per segment are retained here
///   (saved input + output leaf, which duplicate adjacent
///   boundaries) vs one in an ideal implementation; intermediates
///   inside the segment are freed after forward. See
///   [`activation_bytes_estimate`].
/// - Compute: +1 segment forward per micro-batch in backward
///   (forward becomes ~2x; total step ~ +33% at the usual
///   fwd:bwd = 1:2 ratio, before kernel-launch effects).
/// - Not GPU-validated: the mechanism is device-agnostic tensor
///   ops, but it has only been exercised on CPU.
pub struct GradCheckpoint<'a> {
    segments: Vec<CheckpointSegment<'a>>,
}

impl<'a> GradCheckpoint<'a> {
    pub fn new() -> GradCheckpoint<'a> {
        GradCheckpoint { segments: Vec::new() }
    }

    pub fn num_segments(&self) -> usize {
        self.segments.len()
    }

    /// Run one segment checkpointed. Under `no_grad` (eval) this is
    /// just `f(input)` and records nothing.
    pub fn run<F>(&mut self, input: &Tensor, f: F) -> Tensor
    where
        F: Fn(&Tensor) -> Tensor + 'a,
    {
        if !crate::tensor::grad_enabled() {
            return f(input);
        }
        let output = no_grad(|| f(input));
        let output_leaf = output.detach().requires_grad_(true);
        self.segments.push(CheckpointSegment {
            saved_input: input.detach(),
            output_leaf: output_leaf.clone(),
            recompute: Box::new(f),
        });
        output_leaf
    }

    /// Recompute segments in reverse, accumulating parameter grads.
    /// Call after the downstream loss backward has deposited
    /// grad-outputs on the segment leaves. Returns the gradient
    /// w.r.t. the first segment's input (inject it into whatever
    /// produced that input), or `None` if no segments ran.
    pub fn backward(self) -> Option<Tensor> {
        let mut carry: Option<Tensor> = None;
        for segment in self.segments.into_iter().rev() {
            if let Some(grad) = carry.take() {
                inject_grad(&segment.output_leaf, &grad);
            }
            let grad_output = segment.output_leaf.grad().unwrap_or_else(|| {
                Tensor::zeros_on(segment.output_leaf.shape(), segment.output_leaf.device())
            });
            let input_leaf = segment.saved_input.detach().requires_grad_(true);
            let recomputed = (segment.recompute)(&input_leaf);
            recomputed.backward_with_grad_output(&grad_output);
            carry = Some(input_leaf.grad().unwrap_or_else(|| {
                Tensor::zeros_on(segment.saved_input.shape(), segment.saved_input.device())
            }));
        }
        carry
    }
}

impl Default for GradCheckpoint<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// Accumulate `grad` into `leaf`'s grad slot via a scalar
/// surrogate `(leaf * grad).sum()`. The autograd engine has no
/// public "set grad" API; this composes existing ops and works on
/// CPU and ROCm tensors alike.
fn inject_grad(leaf: &Tensor, grad: &Tensor) {
    debug_assert_eq!(leaf.shape(), grad.shape());
    leaf.mul(grad).sum_all().backward();
}

/// Rough saved-activation bytes for one micro-batch, for the
/// checkpointing trade-off discussion -- an estimate with stated
/// assumptions, not a measurement:
///
/// - Per block, uncheckpointed backward retains on the order of
///   `B*T*(8*D + 2*FFN)` f32 elements (hidden states, norm
///   inputs/outputs, qkv/gate projections, SwiGLU intermediates;
///   attention scores for transformer layers and delta-rule chunk
///   state are *not* counted, so transformer-heavy configs retain
///   more than this).
/// - Checkpointed retains two boundary tensors per block
///   (`2*B*T*D`, this implementation's saved input + output leaf)
///   plus one block's full intermediates transiently during its
///   recompute in backward.
///
/// bf16 paths halve some of these tensors in practice; master
/// activations here are f32. Use for relative comparison
/// (checkpointed vs not, scaling in layers/micro/seq), not as a
/// capacity guarantee.
pub fn activation_bytes_estimate(
    layers: usize,
    micro_batch: usize,
    seq: usize,
    d: usize,
    ffn: usize,
    checkpointed: bool,
) -> u64 {
    let bt = (micro_batch * seq) as u64;
    let per_block_elems = bt * (8 * d as u64 + 2 * ffn as u64);
    let elems = if checkpointed {
        layers as u64 * 2 * bt * d as u64 + per_block_elems
    } else {
        layers as u64 * per_block_elems
    };
    elems * 4 // f32
}

// ---------------------------------------------------------------------
// Data-parallel gradient all-reduce (DDP seam)
// ---------------------------------------------------------------------

/// Rank/world identity for data-parallel training. Validation
/// only; transport lives behind [`GradAllReduce`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DistConfig {
    pub world_size: usize,
    pub rank: usize,
}

impl DistConfig {
    pub fn validate(&self) -> Result<()> {
        if self.world_size == 0 || self.rank >= self.world_size {
            return Err(Error::InvalidArgument(format!(
                "DistConfig: rank {} / world_size {} invalid",
                self.rank, self.world_size
            )));
        }
        Ok(())
    }
}

/// Gradient all-reduce seam for single-node multi-GPU / multi-rank
/// data parallelism: every rank calls `all_reduce_mean` with its
/// per-parameter grad buffers (same shapes/order on all ranks) and
/// gets back the elementwise mean across ranks. Collective
/// semantics: all ranks must call the same number of times with
/// matching shapes; a rank that stops calling deadlocks the rest
/// (same contract as NCCL/RCCL collectives).
///
/// **What is not implemented, plainly:** there is no RCCL (or NCCL)
/// binding in this crate -- `src/rocm.rs` has no communicator API
/// and no multi-device context management, so device-resident
/// all-reduce across GPUs does not exist yet. [`LocalAllReduce`]
/// is a CPU multi-thread simulation of the collective for
/// correctness testing and single-process experiments. A real
/// RCCL backend would implement this trait over device buffers;
/// the current `Vec<f32>` signature is host-shaped, so that
/// backend would either stage through host (priced sync per step)
/// or the trait grows a device-buffer method -- a design decision
/// for when a second GPU is actually available to validate on.
/// Nothing here has run on GPU.
pub trait GradAllReduce: Send + Sync {
    fn world_size(&self) -> usize;
    fn rank(&self) -> usize;
    /// Replace each buffer with the mean across ranks.
    fn all_reduce_mean(&self, grads: &mut [Vec<f32>]) -> Result<()>;
}

struct LocalAllReduceShared {
    state: std::sync::Mutex<LocalAllReduceState>,
    ready: std::sync::Condvar,
}

struct LocalAllReduceState {
    round: u64,
    arrived: usize,
    taken: usize,
    contribs: Vec<Option<Vec<Vec<f32>>>>,
    result: Option<std::result::Result<Vec<Vec<f32>>, String>>,
}

/// CPU simulation of the all-reduce collective: `world` handles
/// sharing one barrier, one per rank/thread. Reusable across
/// rounds (training steps). Shape mismatches across ranks are
/// reported as `Err` to every rank instead of deadlocking or
/// silently averaging garbage.
pub struct LocalAllReduce {
    rank: usize,
    world: usize,
    shared: std::sync::Arc<LocalAllReduceShared>,
    next_round: std::sync::Mutex<u64>,
}

impl LocalAllReduce {
    /// Create one handle per rank for a `world`-rank group.
    pub fn group(world: usize) -> Vec<std::sync::Arc<LocalAllReduce>> {
        assert!(world >= 1, "LocalAllReduce::group: world must be >= 1");
        let shared = std::sync::Arc::new(LocalAllReduceShared {
            state: std::sync::Mutex::new(LocalAllReduceState {
                round: 0,
                arrived: 0,
                taken: 0,
                contribs: (0..world).map(|_| None).collect(),
                result: None,
            }),
            ready: std::sync::Condvar::new(),
        });
        (0..world)
            .map(|rank| {
                std::sync::Arc::new(LocalAllReduce {
                    rank,
                    world,
                    shared: shared.clone(),
                    next_round: std::sync::Mutex::new(0),
                })
            })
            .collect()
    }
}

impl GradAllReduce for LocalAllReduce {
    fn world_size(&self) -> usize {
        self.world
    }
    fn rank(&self) -> usize {
        self.rank
    }

    fn all_reduce_mean(&self, grads: &mut [Vec<f32>]) -> Result<()> {
        if self.world == 1 {
            return Ok(());
        }
        let my_round = {
            let mut next = self.next_round.lock().unwrap();
            let round = *next;
            *next += 1;
            round
        };
        let mut state = self.shared.state.lock().unwrap();
        while state.round < my_round {
            state = self.shared.ready.wait(state).unwrap();
        }
        debug_assert_eq!(state.round, my_round);
        state.contribs[self.rank] = Some(grads.to_vec());
        state.arrived += 1;
        if state.arrived == self.world {
            // Last arrival computes the mean (f64 accumulation,
            // divided once) and publishes it for everyone.
            let reference = state.contribs[0].as_ref().unwrap();
            let mut error: Option<String> = None;
            for (rank, contrib) in state.contribs.iter().enumerate() {
                let contrib = contrib.as_ref().unwrap();
                if contrib.len() != reference.len()
                    || contrib
                        .iter()
                        .zip(reference.iter())
                        .any(|(a, b)| a.len() != b.len())
                {
                    error = Some(format!(
                        "all_reduce_mean: rank {rank} buffer shapes differ from rank 0 \
                         ({} buffers vs {})",
                        contrib.len(),
                        reference.len()
                    ));
                    break;
                }
            }
            state.result = Some(match error {
                Some(e) => Err(e),
                None => {
                    let mut mean: Vec<Vec<f32>> = reference
                        .iter()
                        .map(|buf| vec![0.0f32; buf.len()])
                        .collect();
                    for (i, buf) in mean.iter_mut().enumerate() {
                        for (j, slot) in buf.iter_mut().enumerate() {
                            let sum: f64 = state
                                .contribs
                                .iter()
                                .map(|c| c.as_ref().unwrap()[i][j] as f64)
                                .sum();
                            *slot = (sum / self.world as f64) as f32;
                        }
                    }
                    Ok(mean)
                }
            });
            self.shared.ready.notify_all();
        }
        while state.result.is_none() {
            state = self.shared.ready.wait(state).unwrap();
        }
        let result = state.result.clone().unwrap();
        state.taken += 1;
        if state.taken == self.world {
            // Last taker resets for the next round.
            state.round += 1;
            state.arrived = 0;
            state.taken = 0;
            state.contribs = (0..self.world).map(|_| None).collect();
            state.result = None;
            self.shared.ready.notify_all();
        }
        drop(state);
        match result {
            Ok(mean) => {
                for (dst, src) in grads.iter_mut().zip(mean) {
                    *dst = src;
                }
                Ok(())
            }
            Err(e) => Err(Error::InvalidArgument(e)),
        }
    }
}

/// Average parameter grads across ranks in place (the DDP step
/// [`Trainer`] runs between accumulation and clipping).
///
/// Semantics: parameters with no grad on a rank contribute zeros;
/// after averaging, a parameter receives the averaged grad if *any*
/// rank had one (so ranks stay in lockstep even under uneven
/// grad presence), and stays grad-less if no rank had one (so
/// never-trained parameters like decayaf `wa` do not suddenly
/// start decaying from a zero grad). Presence is itself
/// all-reduced as a flag buffer.
///
/// Host-path cost, plainly: grads are downloaded to host vectors
/// (a sync per parameter on ROCm) and written back via a surrogate
/// backward. Correctness seam, not a performance path; device
/// all-reduce awaits an RCCL binding (see [`GradAllReduce`]).
pub fn average_grads(
    params: &[crate::nn::Parameter],
    all_reduce: &dyn GradAllReduce,
) -> Result<()> {
    if all_reduce.world_size() <= 1 {
        return Ok(());
    }
    let mut buffers: Vec<Vec<f32>> = Vec::with_capacity(params.len() + 1);
    let mut presence = vec![0.0f32; params.len()];
    for (i, p) in params.iter().enumerate() {
        match p.tensor().grad_data() {
            Some(grad) => {
                presence[i] = 1.0;
                buffers.push(grad);
            }
            None => buffers.push(vec![0.0; p.tensor().numel()]),
        }
    }
    buffers.push(presence);
    all_reduce.all_reduce_mean(&mut buffers)?;
    let presence = buffers.pop().unwrap();
    for ((p, avg), present) in params.iter().zip(buffers).zip(presence) {
        if present > 0.0 {
            p.zero_grad();
            let avg_tensor = Tensor::from_slice(&avg, p.shape()).to(p.tensor().device());
            inject_grad(p.tensor(), &avg_tensor);
        }
    }
    Ok(())
}

/// ROCm requested without the `rocm` feature is a clean `Err` at
/// trainer construction, never a silent CPU run. (With the feature
/// but no GPU, `Module::to` panics with the HIP code — that path
/// is the framework's documented behavior and needs a card to
/// exercise; see docs/TRAINING.md verification commands.)
fn check_device_build(device: Device) -> Result<()> {
    if device == Device::Rocm && !cfg!(feature = "rocm") {
        return Err(Error::RocmNotBuilt);
    }
    Ok(())
}

// ---------------------------------------------------------------------
// Checkpoint (MFCK format)
// ---------------------------------------------------------------------
//
// Self-describing binary format, all integers little-endian:
//
//   magic "MFCK" | version u32 (=1)
//   header: step u64, tokens_seen u64, sampler_rng_state u64
//   config block: lr f32, warmup u64, min_lr_ratio f32,
//                 weight_decay f32, beta1 f32, beta2 f32, eps f32,
//                 grad_clip f32, micro_batch u64, accum u64,
//                 seq_len u64, max_steps u64 (u64::MAX = None),
//                 total_tokens u64 (u64::MAX = None), seed u64,
//                 bf16 u8
//   model config block: vocab/d/layers/heads/ffn/chunk/max_pos/
//                 transformer_every u64 x8, alpha_floor f32,
//                 beta_scale f32, model_seed u64
//   tensors: count u32; per tensor: name_len u32, name bytes,
//            ndim u32, dims ndim*u64, numel f32 values
//            (model state_dict entries, by name)
//   optimizer groups x2 (decay, nodecay): step_count u64,
//            count u32; per param: numel u64, m f32[numel],
//            v f32[numel]   (construction order, matching the
//            ndim>=2 / ndim<2 split of the model config above)
//   optimizer groups under Muon (MFTR flag set): group 0 = Muon
//            momentum buffers (m = buffer, v = zeros), group 1 =
//            AdamW moments of the non-matrix group. Step counts
//            are the two groups' own counts.
//   optional extension (only when a torch gen_state was imported):
//            magic "MFEX" | version u32 (=1) | gen_state_len u64 |
//            gen_state bytes   (torch CPU generator state, preserved
//            verbatim for rollback to PyTorch; the MoreLFlow sampler
//            cannot consume it and does not advance it -- see
//            src/torch_import.rs. Older MFCK readers reject files
//            carrying the extension as trailing bytes.)
//   trailer: crc32 u32 over every preceding byte
//
// Size: weights + m + v = 3 x params x 4 bytes. The default
// 290.7M-param model => ~3.5 GB per checkpoint. That is the honest
// cost of exact resume (bakeoff's ckpt.pt is the same order);
// budget disk accordingly and don't checkpoint every step.
//
// Writes are guarded and atomic (docs/STABILITY.md): disk-space
// preflight before writing, old backups pruned first if that makes
// room, skip-with-alert if it still cannot fit, streaming write to
// a tmp sibling + fsync + rotate previous latest to
// `<name>.bak-<step>` + rename + directory fsync, bounded retries
// on IO error. A crash or a full disk mid-save leaves the previous
// checkpoint intact and never crashes training — the failure mode
// that cost ~77 steps on 2026-12-16 night.

pub(crate) const CKPT_MAGIC: &[u8; 4] = b"MFCK";
pub(crate) const CKPT_VERSION: u32 = 1;
pub(crate) const CKPT_EXT_MAGIC: &[u8; 4] = b"MFEX";
pub(crate) const CKPT_EXT_VERSION: u32 = 1;
/// MFTR extension: training-runtime modes (optimizer kind, sampling
/// mode, grad-checkpoint flag), written only when non-default so
/// plain AdamW/random-window checkpoints stay byte-compatible with
/// older readers. Older readers reject MFTR files as trailing
/// bytes (same contract as MFEX).
pub(crate) const CKPT_RUNTIME_MAGIC: &[u8; 4] = b"MFTR";
pub(crate) const CKPT_RUNTIME_VERSION: u32 = 1;

/// CRC-32 (IEEE, reflected) table, built at compile time.
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

pub(crate) fn crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        crc = CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

/// CRC-32 (IEEE, reflected) — hand-written, no deps. Detects
/// truncation/corruption; not a security MAC.
pub(crate) fn crc32(bytes: &[u8]) -> u32 {
    crc32_update(0xFFFF_FFFF, bytes) ^ 0xFFFF_FFFF
}

/// Streaming checkpoint writer: serializes straight to the tmp
/// file with an incremental CRC, instead of materializing a
/// ~3.5 GB `Vec<u8>` first. (The `state_dict()`/`moments()` host
/// copies still exist — those APIs belong to nn/optim; see
/// docs/STABILITY.md limitations.)
pub(crate) struct Writer<'w> {
    inner: &'w mut dyn std::io::Write,
    crc: u32,
}

impl<'w> Writer<'w> {
    pub(crate) fn new(inner: &'w mut dyn std::io::Write) -> Writer<'w> {
        Writer {
            inner,
            crc: 0xFFFF_FFFF,
        }
    }
    pub(crate) fn raw(&mut self, b: &[u8]) -> std::io::Result<()> {
        self.crc = crc32_update(self.crc, b);
        self.inner.write_all(b)
    }
    pub(crate) fn u8(&mut self, v: u8) -> std::io::Result<()> {
        self.raw(&[v])
    }
    pub(crate) fn u32(&mut self, v: u32) -> std::io::Result<()> {
        self.raw(&v.to_le_bytes())
    }
    pub(crate) fn u64(&mut self, v: u64) -> std::io::Result<()> {
        self.raw(&v.to_le_bytes())
    }
    pub(crate) fn f32(&mut self, v: f32) -> std::io::Result<()> {
        self.raw(&v.to_le_bytes())
    }
    pub(crate) fn bytes(&mut self, b: &[u8]) -> std::io::Result<()> {
        self.raw(b)
    }
    pub(crate) fn f32_slice(&mut self, s: &[f32]) -> std::io::Result<()> {
        // Chunk through a stack buffer: per-element write_all
        // would drown in call overhead at 290M elements.
        let mut buf = [0u8; 4096];
        for chunk in s.chunks(1024) {
            for (i, &v) in chunk.iter().enumerate() {
                buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            self.raw(&buf[..chunk.len() * 4])?;
        }
        Ok(())
    }
    /// Write the CRC trailer (not itself covered by the CRC).
    pub(crate) fn finish_crc(&mut self) -> std::io::Result<()> {
        let crc = self.crc ^ 0xFFFF_FFFF;
        self.inner.write_all(&crc.to_le_bytes())
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            return Err(Error::InvalidArgument(
                "checkpoint: truncated file".into(),
            ));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32_vec(&mut self, n: usize) -> Result<Vec<f32>> {
        let raw = self.take(n.checked_mul(4).ok_or_else(|| {
            Error::InvalidArgument("checkpoint: tensor size overflow".into())
        })?)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
}

/// What [`Trainer::load_checkpoint`] restored, for logging.
#[derive(Clone, Copy, Debug)]
pub struct ResumeInfo {
    pub step: usize,
    pub tokens_seen: u64,
}

impl<'a, D: TokenDataset> Trainer<'a, D> {
    /// Serialize full training state (model, both optimizer
    /// groups' moments + step counts, trainer step/tokens, sampler
    /// RNG state, configs) to `path`, guarded and atomically
    /// (docs/STABILITY.md): disk preflight, backup pruning if
    /// needed for space, rotation of the previous checkpoint,
    /// bounded IO retries. Returns `Err` when the save was skipped
    /// (disk cannot fit it) or failed after retries — the previous
    /// checkpoint is intact either way. Callers inside a training
    /// loop should prefer [`save_checkpoint_guarded`]
    /// (Trainer::save_checkpoint_guarded), which never propagates
    /// a save failure into training.
    pub fn save_checkpoint(&self, path: &Path) -> Result<()> {
        match self.save_checkpoint_guarded(path) {
            CheckpointSaveOutcome::Saved { .. } => Ok(()),
            outcome => Err(Error::Io(format!("save_checkpoint: {}", outcome.summary()))),
        }
    }

    /// Guarded checkpoint save: the long-run path. Never panics,
    /// never destroys the previous checkpoint, and reports
    /// skip/failure as an outcome + alert instead of an error, so
    /// training continues. See `docs/STABILITY.md` for the disk
    /// budget formula and rotation layout.
    pub fn save_checkpoint_guarded(&self, path: &Path) -> CheckpointSaveOutcome {
        let outcome = self.save_checkpoint_inner(path);
        match &outcome {
            CheckpointSaveOutcome::Saved { bytes, .. } => {
                crate::log_info!(
                    "train",
                    "checkpoint saved",
                    path = path.display(),
                    step = self.step,
                    tokens = self.tokens_seen,
                    bytes = bytes
                );
                self.emit_alert(StabilityAlert::new(
                    AlertLevel::Info,
                    "checkpoint_saved",
                    Some(self.step),
                    outcome.summary(),
                ));
            }
            CheckpointSaveOutcome::Skipped { .. } => {
                self.emit_alert(StabilityAlert::new(
                    AlertLevel::Error,
                    "checkpoint_skipped",
                    Some(self.step),
                    format!(
                        "{}; training continues, previous checkpoint intact — free disk space or lower keep_last/safety margin",
                        outcome.summary()
                    ),
                ));
            }
            CheckpointSaveOutcome::Failed { .. } => {
                self.emit_alert(StabilityAlert::new(
                    AlertLevel::Error,
                    "checkpoint_failed",
                    Some(self.step),
                    format!(
                        "{}; training continues, previous checkpoint intact",
                        outcome.summary()
                    ),
                ));
            }
        }
        *self.last_save_outcome.borrow_mut() = Some(outcome.clone());
        outcome
    }

    fn save_checkpoint_inner(&self, path: &Path) -> CheckpointSaveOutcome {
        let policy = &self.stability.checkpoint;
        // Parent directory: create it (a missing runs/ dir must not
        // kill a checkpoint at step 10000).
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = std::fs::create_dir_all(parent) {
                    return CheckpointSaveOutcome::Failed {
                        path: path.to_path_buf(),
                        reason: format!("create checkpoint dir {}: {e}", parent.display()),
                        attempts: 0,
                    };
                }
            }
        }
        let stale = cleanup_stale_tmps(path);
        if stale > 0 {
            self.emit_alert(StabilityAlert::new(
                AlertLevel::Warning,
                "checkpoint_stale_tmp",
                Some(self.step),
                format!("removed {stale} stale tmp file(s) from a crashed save of {}", path.display()),
            ));
        }
        // Preflight: can the new checkpoint + safety margin fit?
        let estimated = self.estimated_checkpoint_bytes();
        let backups = list_checkpoint_backups(path);
        let backup_sizes: Vec<u64> = backups.iter().map(|b| b.bytes).collect();
        let free = policy
            .free_space_override
            .or_else(|| crate::stability::available_space_bytes(path));
        let preflight = preflight_checkpoint(free, estimated, policy, &backup_sizes);
        let mut pruned_backups = 0usize;
        match preflight.decision {
            PreflightDecision::Proceed => {}
            PreflightDecision::ProceedUnknownSpace => {
                self.emit_alert(StabilityAlert::new(
                    AlertLevel::Warning,
                    "checkpoint_space_unknown",
                    Some(self.step),
                    format!(
                        "available disk space for {} unknown; writing anyway per UnknownSpacePolicy::ProceedWithWarning (atomic write still protects the previous checkpoint)",
                        path.display()
                    ),
                ));
            }
            PreflightDecision::SkipUnknownSpace => {
                return CheckpointSaveOutcome::Skipped {
                    path: path.to_path_buf(),
                    reason: "available disk space unknown and policy is Skip".into(),
                };
            }
            PreflightDecision::SkipInsufficient { shortfall_bytes } => {
                return CheckpointSaveOutcome::Skipped {
                    path: path.to_path_buf(),
                    reason: format!(
                        "insufficient disk space: need {:.2} GiB free (checkpoint ~{:.2} GiB + {:.2} GiB margin), have {:.2} GiB, short {:.2} GiB even after pruning all {} backup(s)",
                        preflight.required_free_bytes as f64 / (1u64 << 30) as f64,
                        estimated as f64 / (1u64 << 30) as f64,
                        crate::stability::effective_safety_margin(estimated, policy) as f64 / (1u64 << 30) as f64,
                        free.unwrap_or(0) as f64 / (1u64 << 30) as f64,
                        shortfall_bytes as f64 / (1u64 << 30) as f64,
                        backups.len(),
                    ),
                };
            }
            PreflightDecision::PruneThenProceed {
                backups_to_prune,
                prune_bytes,
            } => {
                // Free space by deleting oldest backups first; the
                // current latest is never deleted before its
                // replacement is safely in place.
                let keep_baks = backups.len().saturating_sub(backups_to_prune);
                match prune_checkpoint_backups(path, keep_baks) {
                    Ok(report) => {
                        pruned_backups += report.removed.len();
                        self.emit_alert(StabilityAlert::new(
                            AlertLevel::Warning,
                            "checkpoint_pruned_for_space",
                            Some(self.step),
                            format!(
                                "pruned {} oldest backup(s) ({:.2} GiB) to make room for the step-{} checkpoint",
                                report.removed.len(),
                                prune_bytes as f64 / (1u64 << 30) as f64,
                                self.step
                            ),
                        ));
                        if report.removed.len() < backups_to_prune {
                            return CheckpointSaveOutcome::Skipped {
                                path: path.to_path_buf(),
                                reason: "could not prune enough old checkpoints to fit the new one"
                                    .into(),
                            };
                        }
                    }
                    Err(e) => {
                        return CheckpointSaveOutcome::Skipped {
                            path: path.to_path_buf(),
                            reason: format!("pruning old checkpoints for space failed: {e}"),
                        };
                    }
                }
            }
        }

        // Bounded-retry streaming write to tmp, then rotate +
        // commit. ENOSPC does not retry (it will not fix itself).
        let mut last_err: Option<std::io::Error> = None;
        for attempt in 1..=policy.max_attempts {
            let inject_failure = self.injected_write_failures.get() > 0;
            if inject_failure {
                self.injected_write_failures
                    .set(self.injected_write_failures.get() - 1);
            }
            let write_result = write_tmp_file(path, |w| {
                if inject_failure {
                    // Fault injection: die mid-stream like a real
                    // interrupted write.
                    w.write_all(&[0u8; 1024])?;
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::Other,
                        "injected checkpoint write failure",
                    ));
                }
                self.write_checkpoint(w)
            });
            match write_result {
                Ok((tmp, bytes)) => {
                    // Replacement is complete and fsynced; now
                    // rotate the previous latest to a backup and
                    // rename the tmp into place.
                    let mut rotated_backup = None;
                    if policy.keep_last >= 2 {
                        match rotate_current_to_backup(path, None) {
                            Ok(bak) => rotated_backup = bak,
                            Err(e) => {
                                self.emit_alert(StabilityAlert::new(
                                    AlertLevel::Warning,
                                    "checkpoint_rotate_failed",
                                    Some(self.step),
                                    format!(
                                        "rotating previous checkpoint {} to backup failed: {e}; overwriting in place",
                                        path.display()
                                    ),
                                ));
                            }
                        }
                    }
                    match commit_tmp_file(&tmp, path) {
                        Ok(()) => {
                            // Retention: keep_last total including
                            // the new latest.
                            let keep_baks = policy.keep_last - 1;
                            if let Ok(report) = prune_checkpoint_backups(path, keep_baks) {
                                pruned_backups += report.removed.len();
                            }
                            return CheckpointSaveOutcome::Saved {
                                path: path.to_path_buf(),
                                bytes,
                                attempts: attempt,
                                rotated_backup,
                                pruned_backups,
                            };
                        }
                        Err(e) => {
                            discard_tmp_file(&tmp);
                            // If rotation already moved the old
                            // latest aside, put it back so `path`
                            // still holds a loadable checkpoint.
                            if let Some(bak) = &rotated_backup {
                                if !path.exists() {
                                    let _ = std::fs::rename(bak, path);
                                }
                            }
                            if is_disk_full(&e) {
                                return CheckpointSaveOutcome::Skipped {
                                    path: path.to_path_buf(),
                                    reason: format!("disk full during commit: {e}"),
                                };
                            }
                            last_err = Some(e);
                        }
                    }
                }
                Err(e) => {
                    if is_disk_full(&e) {
                        return CheckpointSaveOutcome::Skipped {
                            path: path.to_path_buf(),
                            reason: format!(
                                "disk full during checkpoint write (attempt {attempt}): {e}; previous checkpoint intact"
                            ),
                        };
                    }
                    last_err = Some(e);
                }
            }
            if attempt < policy.max_attempts {
                self.emit_alert(StabilityAlert::new(
                    AlertLevel::Warning,
                    "checkpoint_retry",
                    Some(self.step),
                    format!(
                        "checkpoint write attempt {attempt} failed ({}); retrying",
                        last_err.as_ref().map(|e| e.to_string()).unwrap_or_default()
                    ),
                ));
                let backoff = policy.retry_backoff_ms.saturating_mul(attempt as u64);
                if backoff > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(backoff));
                }
            }
        }
        CheckpointSaveOutcome::Failed {
            path: path.to_path_buf(),
            reason: last_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "unknown IO error".into()),
            attempts: policy.max_attempts,
        }
    }

    /// Upper-bound size of the next checkpoint file, for the disk
    /// preflight: weights + m + v (3 x params x 4B) plus names and
    /// headers, with slack. The default model: ~3.5 GB.
    pub fn estimated_checkpoint_bytes(&self) -> u64 {
        let params = self.model.config().num_params() as u64;
        let names: u64 = self
            .model
            .named_parameters()
            .iter()
            .map(|(name, _)| name.len() as u64 + 64)
            .sum();
        3 * params * 4 + names + 8192
    }

    /// Stream the MFCK serialization to `out` (see format comment
    /// above). Split from the guarded-save machinery so the write
    /// can be retried / fault-injected as a unit.
    fn write_checkpoint(&self, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        let cfg = &self.config;
        let mc = self.model.config();
        let mut w = Writer::new(out);
        w.bytes(CKPT_MAGIC)?;
        w.u32(CKPT_VERSION)?;
        w.u64(self.step as u64)?;
        w.u64(self.tokens_seen)?;
        w.u64(self.sampler.state())?;
        // TrainConfig (device/log/ckpt fields are runtime choices,
        // deliberately not persisted).
        w.f32(cfg.lr)?;
        w.u64(cfg.warmup_steps as u64)?;
        w.f32(cfg.min_lr_ratio)?;
        w.f32(cfg.weight_decay)?;
        w.f32(cfg.betas.0)?;
        w.f32(cfg.betas.1)?;
        w.f32(cfg.eps)?;
        w.f32(cfg.grad_clip)?;
        w.u64(cfg.micro_batch as u64)?;
        w.u64(cfg.accum_steps as u64)?;
        w.u64(cfg.seq_len as u64)?;
        w.u64(cfg.max_steps.map(|v| v as u64).unwrap_or(u64::MAX))?;
        w.u64(cfg.total_tokens.unwrap_or(u64::MAX))?;
        w.u64(cfg.seed)?;
        w.u8(cfg.bf16 as u8)?;
        // Model config (shape-defining fields; extension switches
        // fused_delta/flash_attention/fused_ce are runtime choices).
        for v in [
            mc.vocab,
            mc.d,
            mc.layers,
            mc.heads,
            mc.ffn,
            mc.chunk,
            mc.max_pos,
            mc.transformer_every,
        ] {
            w.u64(v as u64)?;
        }
        w.f32(mc.alpha_floor)?;
        w.f32(mc.beta_scale)?;
        w.u64(mc.seed)?;
        // Model weights by name.
        let state = self.model.state_dict();
        w.u32(state.len() as u32)?;
        for (name, tensor) in &state {
            w.u32(name.len() as u32)?;
            w.bytes(name.as_bytes())?;
            w.u32(tensor.ndim() as u32)?;
            for &d in tensor.shape() {
                w.u64(d as u64)?;
            }
            w.f32_slice(&tensor.data())?;
        }
        // Optimizer groups: AdamW decay/nodecay, or under Muon
        // (MFTR flag) Muon buffers / AdamW moments -- same slot
        // layout either way (see format comment).
        let groups: Vec<(usize, Vec<(Vec<f32>, Vec<f32>)>)> = match &self.optimizer {
            TrainOptimizer::AdamW { decay, nodecay } => vec![
                (decay.step_count(), decay.moments()),
                (nodecay.step_count(), nodecay.moments()),
            ],
            TrainOptimizer::Muon(opt) => vec![
                (
                    opt.muon().step_count(),
                    opt.muon()
                        .buffers()
                        .into_iter()
                        .map(|buf| {
                            let zeros = vec![0.0; buf.len()];
                            (buf, zeros)
                        })
                        .collect(),
                ),
                (opt.adam().step_count(), opt.adam().moments()),
            ],
        };
        for (step_count, moments) in &groups {
            w.u64(*step_count as u64)?;
            w.u32(moments.len() as u32)?;
            for (m, v) in moments {
                w.u64(m.len() as u64)?;
                w.f32_slice(m)?;
                w.f32_slice(v)?;
            }
        }
        // Optional MFEX extension: preserved torch gen_state.
        if let Some(gen_state) = &self.torch_gen_state {
            w.bytes(CKPT_EXT_MAGIC)?;
            w.u32(CKPT_EXT_VERSION)?;
            w.u64(gen_state.len() as u64)?;
            w.bytes(gen_state)?;
        }
        // Optional MFTR extension: non-default runtime modes.
        if cfg.optimizer != OptimizerKind::AdamW
            || cfg.sampling != SamplingMode::RandomWindow
            || cfg.grad_checkpoint
        {
            w.bytes(CKPT_RUNTIME_MAGIC)?;
            w.u32(CKPT_RUNTIME_VERSION)?;
            w.u8(match cfg.optimizer {
                OptimizerKind::AdamW => 0,
                OptimizerKind::Muon => 1,
            })?;
            w.u8(match cfg.sampling {
                SamplingMode::RandomWindow => 0,
                SamplingMode::EpochShuffle => 1,
            })?;
            w.u8(cfg.grad_checkpoint as u8)?;
        }
        w.finish_crc()
    }

    /// Restore a checkpoint written by [`Trainer::save_checkpoint`]
    /// into this trainer. The trainer must already be constructed
    /// with the same model config and the same shape-defining
    /// training fields (`micro_batch`/`accum_steps`/`seq_len` —
    /// they define tokens/step and the sampler windows); mismatch
    /// is an `Err` naming the field, and nothing is mutated unless
    /// the whole file validates (magic, version, CRC, shapes,
    /// counts). LR-schedule fields in the file are *not* forced
    /// onto the live config: resuming with a different lr/horizon
    /// is a legitimate move (bakeoff allows it too), the schedule
    /// simply follows the live config from the restored step.
    pub fn load_checkpoint(&mut self, path: &Path) -> Result<ResumeInfo> {
        let bytes = std::fs::read(path)
            .map_err(|e| Error::Io(format!("load_checkpoint {}: {e}", path.display())))?;
        let info = self.load_checkpoint_bytes(&bytes)?;
        crate::log_info!(
            "train",
            "checkpoint loaded",
            path = path.display(),
            step = info.step,
            tokens = info.tokens_seen
        );
        Ok(info)
    }

    fn load_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<ResumeInfo> {
        fn bad(msg: String) -> Error {
            Error::InvalidArgument(format!("checkpoint: {msg}"))
        }
        if bytes.len() < 12 {
            return Err(bad("file too short".into()));
        }
        let (body, trailer) = bytes.split_at(bytes.len() - 4);
        let stored_crc = u32::from_le_bytes(trailer.try_into().unwrap());
        if crc32(body) != stored_crc {
            return Err(bad(
                "CRC32 mismatch (corrupt or truncated file)".into(),
            ));
        }
        let mut r = Reader { buf: body, pos: 0 };
        if r.take(4)? != CKPT_MAGIC {
            return Err(bad("bad magic (not an MFCK file)".into()));
        }
        let version = r.u32()?;
        if version != CKPT_VERSION {
            return Err(bad(format!("unsupported version {version}")));
        }
        let step = r.u64()? as usize;
        let tokens_seen = r.u64()?;
        let rng_state = r.u64()?;
        // Stored TrainConfig: parse all, enforce shape-defining.
        let _lr = r.f32()?;
        let _warmup = r.u64()?;
        let _min_ratio = r.f32()?;
        let _wd = r.f32()?;
        let _beta1 = r.f32()?;
        let _beta2 = r.f32()?;
        let _eps = r.f32()?;
        let _clip = r.f32()?;
        let micro = r.u64()? as usize;
        let accum = r.u64()? as usize;
        let seq = r.u64()? as usize;
        let _max_steps = r.u64()?;
        let _total_tokens = r.u64()?;
        let _seed = r.u64()?;
        let _bf16 = r.u8()?;
        for (name, stored, live) in [
            ("micro_batch", micro, self.config.micro_batch),
            ("accum_steps", accum, self.config.accum_steps),
            ("seq_len", seq, self.config.seq_len),
        ] {
            if stored != live {
                return Err(bad(format!(
                    "{name} mismatch: checkpoint has {stored}, trainer config has {live} \
                     (tokens/step and sampler windows must match for exact resume)"
                )));
            }
        }
        // Stored model config vs live model.
        let mc = self.model.config().clone();
        let stored_dims = [
            ("vocab", r.u64()? as usize, mc.vocab),
            ("d", r.u64()? as usize, mc.d),
            ("layers", r.u64()? as usize, mc.layers),
            ("heads", r.u64()? as usize, mc.heads),
            ("ffn", r.u64()? as usize, mc.ffn),
            ("chunk", r.u64()? as usize, mc.chunk),
            ("max_pos", r.u64()? as usize, mc.max_pos),
            ("transformer_every", r.u64()? as usize, mc.transformer_every),
        ];
        for (name, stored, live) in stored_dims {
            if stored != live {
                return Err(bad(format!(
                    "model config {name} mismatch: checkpoint {stored}, model {live}"
                )));
            }
        }
        let _alpha_floor = r.f32()?;
        let _beta_scale = r.f32()?;
        let _model_seed = r.u64()?;
        // Model weights.
        let count = r.u32()? as usize;
        let mut state: Vec<(String, crate::tensor::Tensor)> = Vec::with_capacity(count);
        for _ in 0..count {
            let name_len = r.u32()? as usize;
            let name = String::from_utf8(r.take(name_len)?.to_vec())
                .map_err(|_| bad("parameter name is not valid UTF-8".into()))?;
            let ndim = r.u32()? as usize;
            let mut shape = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                shape.push(r.u64()? as usize);
            }
            let numel: usize = shape.iter().product();
            let data = r.f32_vec(numel)?;
            state.push((name, crate::tensor::Tensor::from_slice(&data, &shape)));
        }
        // Optimizer groups.
        let mut groups: Vec<(usize, Vec<(Vec<f32>, Vec<f32>)>)> = Vec::with_capacity(2);
        for _ in 0..2 {
            let opt_step = r.u64()? as usize;
            let n = r.u32()? as usize;
            let mut moments = Vec::with_capacity(n);
            for _ in 0..n {
                let numel = r.u64()? as usize;
                let m = r.f32_vec(numel)?;
                let v = r.f32_vec(numel)?;
                moments.push((m, v));
            }
            groups.push((opt_step, moments));
        }
        // Optional extensions: MFEX (preserved torch gen_state)
        // and/or MFTR (runtime modes), in write order.
        let mut torch_gen_state: Option<Vec<u8>> = None;
        let mut runtime: Option<(OptimizerKind, SamplingMode)> = None;
        while r.pos < body.len() {
            let magic = r.take(4)?;
            if magic == CKPT_EXT_MAGIC {
                let ext_version = r.u32()?;
                if ext_version != CKPT_EXT_VERSION {
                    return Err(bad(format!(
                        "unsupported MFCK extension version {ext_version}"
                    )));
                }
                let gen_len = r.u64()? as usize;
                torch_gen_state = Some(r.take(gen_len)?.to_vec());
            } else if magic == CKPT_RUNTIME_MAGIC {
                let rt_version = r.u32()?;
                if rt_version != CKPT_RUNTIME_VERSION {
                    return Err(bad(format!(
                        "unsupported MFTR extension version {rt_version}"
                    )));
                }
                let optimizer = match r.u8()? {
                    0 => OptimizerKind::AdamW,
                    1 => OptimizerKind::Muon,
                    other => return Err(bad(format!("MFTR: unknown optimizer kind {other}"))),
                };
                let sampling = match r.u8()? {
                    0 => SamplingMode::RandomWindow,
                    1 => SamplingMode::EpochShuffle,
                    other => return Err(bad(format!("MFTR: unknown sampling mode {other}"))),
                };
                let _grad_checkpoint = r.u8()?; // compute strategy; may differ on resume
                runtime = Some((optimizer, sampling));
            } else {
                return Err(bad(format!(
                    "{} trailing bytes after checkpoint body (not an MFEX/MFTR extension)",
                    body.len() - r.pos + 4
                )));
            }
        }
        // Mode validation before mutating anything: absent MFTR
        // means the defaults (AdamW + random-window).
        let (file_optimizer, file_sampling) =
            runtime.unwrap_or((OptimizerKind::AdamW, SamplingMode::RandomWindow));
        if file_optimizer != self.config.optimizer {
            return Err(bad(format!(
                "optimizer mismatch: checkpoint is {file_optimizer:?}, trainer config is                  {:?} (optimizer state semantics differ; construct the trainer to match)",
                self.config.optimizer
            )));
        }
        if file_sampling != self.config.sampling {
            return Err(bad(format!(
                "sampling mismatch: checkpoint is {file_sampling:?}, trainer config is                  {:?} (sampler state semantics differ; construct the trainer to match)",
                self.config.sampling
            )));
        }
        // Everything parsed; now mutate. load_state_dict and
        // load_moments each validate before writing, so a shape
        // error here still leaves prior state intact per-component.
        self.model.load_state_dict(&state)?;
        match &mut self.optimizer {
            TrainOptimizer::AdamW { decay, nodecay } => {
                decay.load_moments(&groups[0].1, groups[0].0)?;
                nodecay.load_moments(&groups[1].1, groups[1].0)?;
            }
            TrainOptimizer::Muon(opt) => {
                // Group 0 m-slots are Muon momentum buffers (v is
                // zero padding); group 1 is AdamW moments.
                let buffers: Vec<Vec<f32>> =
                    groups[0].1.iter().map(|(m, _)| m.clone()).collect();
                opt.muon_mut().load_buffers(&buffers, groups[0].0)?;
                opt.adam_mut().load_moments(&groups[1].1, groups[1].0)?;
            }
        }
        self.step = step;
        self.tokens_seen = tokens_seen;
        self.torch_gen_state = torch_gen_state;
        self.sampler.set_state(rng_state);
        self.zero_grads();
        // Fresh state: the consecutive-non-finite run that may have
        // triggered this load (rollback) is over.
        self.guard.reset_consecutive();
        self.pending_rollback = false;
        self.window_start = Instant::now();
        self.window_tokens = 0;
        Ok(ResumeInfo { step, tokens_seen })
    }

    /// Optimizer step counts: AdamW (decay, nodecay) or Muon
    /// (muon, adam) -- restored by checkpoint/torch import.
    pub fn optimizer_step_counts(&self) -> (usize, usize) {
        self.optimizer.step_counts()
    }

    /// Import a bakeoff PyTorch checkpoint (via MFTE, produced by
    /// `scripts/convert_torch_ckpt.py export`) directly into this
    /// trainer and continue training from it: weights, AdamW
    /// moments, optimizer step count, trainer step and tokens_seen
    /// carry over exactly; absent moments (decayaf `wa.weight`, no
    /// gradient in PyTorch) are zero-filled and named in the report.
    ///
    /// The trainer must already be constructed with the matching
    /// model config and the operator-supplied schedule/shape fields
    /// (peak lr, warmup, total_tokens, micro/accum/seq, bf16 -- none
    /// of these are in ckpt.pt; verify them against the training
    /// plan). The report's warnings cross-check the supplied
    /// schedule against the lr stored in the checkpoint.
    ///
    /// Known difference: the sampler RNG is reseeded from
    /// `config.seed` (torch `gen_state` cannot drive the splitmix64
    /// sampler), so data window order will not match a PyTorch
    /// continuation batch-for-batch.
    ///
    /// Memory: model + moments resident (~3.5 GB at default size)
    /// plus one tensor transiently (largest 128 MiB). For a
    /// streaming file-to-file conversion that never builds the
    /// model, use `torch_import::convert_torch_export_to_mfck`.
    /// Validation (CRC, exact parameter set/shapes, model config)
    /// completes before anything is mutated.
    pub fn load_torch_export(
        &mut self,
        path: &Path,
    ) -> Result<crate::torch_import::TorchImportReport> {
        self.load_torch_export_with_options(
            path,
            crate::torch_import::TorchImportOptions::default(),
        )
    }

    /// [`Trainer::load_torch_export`] with explicit LR-schedule
    /// cross-check tolerance / strictness. With `strict_lr`, a
    /// schedule whose lr at the imported step deviates from the
    /// checkpoint's stored lr by more than `lr_tolerance`
    /// (relative) is an error before anything is mutated -- proof
    /// the supplied peak/warmup/horizon is not the plan the run
    /// was on.
    pub fn load_torch_export_with_options(
        &mut self,
        path: &Path,
        options: crate::torch_import::TorchImportOptions,
    ) -> Result<crate::torch_import::TorchImportReport> {
        use crate::torch_import::{import_warnings, lr_schedule_check, MfteReader};
        if self.config.optimizer == OptimizerKind::Muon {
            return Err(Error::InvalidArgument(
                "torch import: trainer optimizer is Muon, but MFTE carries AdamW                  moments (bakeoff MuonAdamW.state_dict() is empty, so a bakeoff                  Muon checkpoint has no optimizer state to import); construct an                  AdamW trainer for torch import".into(),
            ));
        }
        if self.config.sampling == SamplingMode::EpochShuffle {
            return Err(Error::InvalidArgument(
                "torch import: epoch-shuffle sampling has no torch gen_state                  counterpart to reseed from; construct a random-window trainer                  for torch import".into(),
            ));
        }
        let mut reader = MfteReader::open(path)?;
        let header = reader.header.clone();
        if !header.has_optimizer || header.opt_step.is_none() {
            return Err(Error::InvalidArgument(format!(
                "torch import {}: MFTE has no optimizer state; refusing                  to fabricate moments for a training resume",
                path.display()
            )));
        }
        let opt_step = header.opt_step.unwrap() as usize;
        // Model config must match the live model exactly (shape and
        // forward-defining fields); bf16 is a runtime choice already
        // checked at construction.
        let mc = self.model.config().clone();
        for (name, stored, live) in [
            ("vocab", header.vocab, mc.vocab),
            ("d", header.d, mc.d),
            ("layers", header.layers, mc.layers),
            ("heads", header.heads, mc.heads),
            ("ffn", header.ffn, mc.ffn),
            ("chunk", header.chunk, mc.chunk),
            ("max_pos", header.max_pos, mc.max_pos),
            ("transformer_every", header.transformer_every, mc.transformer_every),
        ] {
            if stored != live {
                return Err(Error::InvalidArgument(format!(
                    "torch import {}: model config {name} mismatch:                      checkpoint {stored}, model {live}",
                    path.display()
                )));
            }
        }
        if header.alpha_floor != mc.alpha_floor || header.beta_scale != mc.beta_scale {
            return Err(Error::InvalidArgument(format!(
                "torch import {}: alpha_floor/beta_scale mismatch:                  checkpoint ({}, {}), model ({}, {}) -- these define                  the forward, build the model to match",
                path.display(),
                header.alpha_floor,
                header.beta_scale,
                mc.alpha_floor,
                mc.beta_scale
            )));
        }
        // Exact parameter set/shape validation against the live model
        // (authoritative), before mutating anything.
        let named = self.model.named_parameters();
        let expected: Vec<(String, Vec<usize>)> = named
            .iter()
            .map(|(n, p)| (n.clone(), p.shape().to_vec()))
            .collect();
        reader.validate_against(&expected)?;
        let moments_absent = reader.moments_absent();
        let lr_check = lr_schedule_check(&header, &self.config, options.lr_tolerance);
        if options.strict_lr && !lr_check.within_tolerance {
            return Err(Error::InvalidArgument(format!(
                "torch import {}: LR schedule cross-check failed:                  stored lr {:.6e} at step {}, supplied schedule gives                  lr_at(step)={:.6e} / lr_at(step-1)={:.6e} (relative                  deviation {:.4} > tolerance {:.4}); verify peak lr /                  warmup / total_tokens / min_lr_ratio against the                  training plan",
                path.display(),
                lr_check.stored_lr,
                header.step,
                lr_check.lr_at_step,
                lr_check.lr_at_prev_step,
                lr_check.rel_deviation,
                options.lr_tolerance
            )));
        }
        let warnings =
            import_warnings(&header, &self.config, &moments_absent, options.lr_tolerance);
        let total_params = reader.total_params();
        // Preserve torch gen_state verbatim (rollback); the sampler
        // cannot consume it -- see torch_import module docs.
        let torch_gen_state = if header.has_gen_state {
            Some(reader.read_gen_state()?)
        } else {
            None
        };

        // Mutate: weights by name, one tensor at a time.
        for (name, param) in &named {
            let entry = reader.entry(name).expect("validated above").clone();
            let data = reader.read_f32(entry.weight_offset, entry.numel)?;
            param.tensor().set_data_host(&data);
        }
        // Moments in decay/nodecay construction order (ndim split of
        // named_parameters, matching Trainer::with_model).
        let decay_names: Vec<&String> = named
            .iter()
            .filter(|(_, p)| p.shape().len() >= 2)
            .map(|(n, _)| n)
            .collect();
        let nodecay_names: Vec<&String> = named
            .iter()
            .filter(|(_, p)| p.shape().len() < 2)
            .map(|(n, _)| n)
            .collect();
        let TrainOptimizer::AdamW { decay, nodecay } = &mut self.optimizer else {
            unreachable!("Muon guarded above");
        };
        for (opt, names) in [(decay, &decay_names), (nodecay, &nodecay_names)] {
            for (index, name) in names.iter().enumerate() {
                let entry = reader.entry(name).expect("validated above").clone();
                match (entry.m_offset, entry.v_offset) {
                    (Some(m_off), Some(v_off)) => {
                        let m = reader.read_f32(m_off, entry.numel)?;
                        let v = reader.read_f32(v_off, entry.numel)?;
                        opt.load_moment(index, &m, &v)?;
                    }
                    _ => {
                        // Absent in PyTorch (wa): zero-filled.
                        let zeros = vec![0.0f32; entry.numel];
                        opt.load_moment(index, &zeros, &zeros)?;
                    }
                }
            }
            opt.set_step_count(opt_step);
        }
        self.step = header.step as usize;
        self.tokens_seen = header.tokens_seen;
        self.torch_gen_state = torch_gen_state;
        // Sampler RNG cannot be restored from torch gen_state:
        // reseed from the configured seed (documented difference).
        self.sampler.set_state(self.config.seed);
        self.zero_grads();
        self.guard.reset_consecutive();
        self.pending_rollback = false;
        self.window_start = Instant::now();
        self.window_tokens = 0;
        crate::log_info!(
            "train",
            "torch checkpoint imported",
            path = path.display(),
            step = self.step,
            tokens = self.tokens_seen
        );
        Ok(crate::torch_import::TorchImportReport {
            step: self.step,
            tokens_seen: self.tokens_seen,
            opt_step,
            arch: header.arch.clone(),
            param_count: expected.len(),
            total_params,
            moments_present: expected.len() - moments_absent.len(),
            moments_absent,
            gen_state_len: header.gen_state_len as usize,
            lr_check,
            warnings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{MemoryTokens, SyntheticTokens};

    fn tiny_train_config() -> TrainConfig {
        TrainConfig {
            lr: 3e-3,
            warmup_steps: 2,
            min_lr_ratio: 0.1,
            micro_batch: 2,
            accum_steps: 2,
            seq_len: 16,
            log_every: 1,
            seed: 42,
            ..TrainConfig::default()
        }
    }

    fn synthetic() -> SyntheticTokens {
        SyntheticTokens::new(200_000, 64, 3)
    }

    #[test]
    fn scheduler_known_values() {
        // lr=1, warmup=10, total=110, min_ratio=0.1.
        let s = LrScheduler {
            peak_lr: 1.0,
            warmup_steps: 10,
            min_lr_ratio: 0.1,
            total_steps: Some(110),
        };
        // Warmup: (step+1)/10.
        assert!((s.lr_at(0) - 0.1).abs() < 1e-7);
        assert!((s.lr_at(4) - 0.5).abs() < 1e-7, "warmup midpoint");
        assert!((s.lr_at(9) - 1.0).abs() < 1e-7, "warmup end = peak");
        // Cosine start (p=0): peak.
        assert!((s.lr_at(10) - 1.0).abs() < 1e-7);
        // Cosine midpoint p=0.5: 0.1 + 0.9*0.5 = 0.55.
        assert!((s.lr_at(60) - 0.55).abs() < 1e-6, "cosine midpoint {}", s.lr_at(60));
        // End (p=1) and beyond: min lr.
        assert!((s.lr_at(110) - 0.1).abs() < 1e-7, "end = min_lr");
        assert!((s.lr_at(500) - 0.1).abs() < 1e-7, "past end stays min_lr");
        // No warmup: step 0 is already cosine start = peak.
        let s0 = LrScheduler { warmup_steps: 0, ..s };
        assert!((s0.lr_at(0) - 1.0).abs() < 1e-7);
        // Unknown horizon: peak held after warmup.
        let s_open = LrScheduler { total_steps: None, ..s };
        assert!((s_open.lr_at(1000) - 1.0).abs() < 1e-7);
    }

    #[test]
    fn total_steps_from_tokens_and_cap() {
        // Bakeoff arithmetic: micro 32 x accum 4 x seq 2048 = 262144
        // tokens/step; 4.76B tokens (2 epochs of 2.38B) -> 18157 steps.
        let cfg = TrainConfig {
            total_tokens: Some(4_760_000_000),
            ..TrainConfig::default()
        };
        assert_eq!(cfg.tokens_per_step(), 262_144);
        assert_eq!(cfg.total_steps(), Some(18_157));
        // max_steps caps below the token budget.
        let capped = TrainConfig {
            max_steps: Some(100),
            ..cfg.clone()
        };
        assert_eq!(capped.total_steps(), Some(100));
        // Neither bound: open-ended.
        assert_eq!(TrainConfig::default().total_steps(), None);
    }

    #[test]
    fn invalid_configs_error_not_panic() {
        let base = tiny_train_config();
        assert!(base.validate().is_ok());
        let cases: Vec<TrainConfig> = vec![
            TrainConfig { lr: 0.0, ..base.clone() },
            TrainConfig { lr: f32::NAN, ..base.clone() },
            TrainConfig { min_lr_ratio: 1.5, ..base.clone() },
            TrainConfig { weight_decay: -0.1, ..base.clone() },
            TrainConfig { betas: (0.9, 1.0), ..base.clone() },
            TrainConfig { eps: -1e-8, ..base.clone() },
            TrainConfig { grad_clip: 0.0, ..base.clone() },
            TrainConfig { grad_clip: f32::INFINITY, ..base.clone() },
            TrainConfig { micro_batch: 0, ..base.clone() },
            TrainConfig { accum_steps: 0, ..base.clone() },
            TrainConfig { seq_len: 0, ..base.clone() },
            TrainConfig { log_every: 0, ..base.clone() },
            TrainConfig { max_steps: Some(0), ..base.clone() },
            // total_tokens below one step (2*2*16=64).
            TrainConfig { total_tokens: Some(63), ..base.clone() },
            // warmup beyond horizon.
            TrainConfig {
                warmup_steps: 50,
                max_steps: Some(10),
                ..base.clone()
            },
            TrainConfig {
                ckpt_every_steps: Some(5),
                ckpt_path: None,
                ..base.clone()
            },
        ];
        for (i, cfg) in cases.iter().enumerate() {
            assert!(cfg.validate().is_err(), "case {i} should be invalid: {cfg:?}");
        }
        // Trainer construction surfaces the same errors, plus
        // dataset/vocab/device mismatches.
        let data = synthetic();
        assert!(Trainer::new(
            TrainConfig { lr: -1.0, ..base.clone() },
            MoreLFlashConfig::tiny(),
            &data
        )
        .is_err());
        let short = MemoryTokens::new(vec![1, 2, 3]);
        assert!(Trainer::new(base.clone(), MoreLFlashConfig::tiny(), &short).is_err());
        let wrong_vocab = MemoryTokens::new((0..10000).map(|i| (i % 1000) as u32).collect());
        assert!(Trainer::new(base.clone(), MoreLFlashConfig::tiny(), &wrong_vocab).is_err());
        #[cfg(not(feature = "rocm"))]
        assert!(matches!(
            Trainer::new(
                TrainConfig { device: Device::Rocm, ..base.clone() },
                MoreLFlashConfig::tiny(),
                &data
            ),
            Err(Error::RocmNotBuilt)
        ));
        // bf16 mismatch between config and prebuilt model.
        let model = MoreLFlash::new(MoreLFlashConfig::tiny());
        assert!(Trainer::with_model(
            TrainConfig { bf16: true, ..base.clone() },
            model,
            &data
        )
        .is_err());
        // train() without a horizon errors; train_steps works.
        let mut trainer = Trainer::new(base.clone(), MoreLFlashConfig::tiny(), &data).unwrap();
        assert!(trainer.train(|_| {}).is_err());
    }

    #[test]
    fn tiny_training_loss_decreases() {
        let data = synthetic();
        let mut trainer =
            Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        let mut losses = Vec::new();
        trainer
            .train_steps(30, |log| {
                assert!(!log.skipped, "step {} skipped", log.step);
                assert!(log.grad_norm.is_finite() && log.grad_norm > 0.0);
                losses.push(log.loss);
            })
            .unwrap();
        assert_eq!(trainer.step(), 30);
        assert_eq!(trainer.tokens_seen(), 30 * 64);
        let first = losses[..5].iter().sum::<f32>() / 5.0;
        let last = losses[25..].iter().sum::<f32>() / 5.0;
        assert!(
            last < first - 0.5,
            "loss should drop materially: first5 {first:.3} last5 {last:.3} all {losses:?}"
        );
    }

    #[test]
    fn fused_switches_propagate_and_mismatch_errors() {
        let data = synthetic();
        let cfg = TrainConfig {
            bf16: true,
            fused_delta: true,
            flash_attention: true,
            fused_ce: true,
            gemm_epilogue: true,
            ..tiny_train_config()
        };
        let trainer = Trainer::new(cfg.clone(), MoreLFlashConfig::tiny(), &data).unwrap();
        let mc = trainer.model().config();
        assert!(mc.bf16_linear && mc.fused_delta && mc.flash_attention);
        assert!(mc.fused_ce && mc.gemm_epilogue);
        // Launch audit reaches the fused+optimized column only
        // with all switches + pre-upload on (seq16/accum2 here).
        let audit = trainer.launch_audit_estimate();
        let expect = crate::models::launch_audit_estimate(mc, 16, 2, true, true);
        assert_eq!(audit, expect);
        // Prebuilt model without the switches: explicit error.
        let model = MoreLFlash::new(MoreLFlashConfig {
            bf16_linear: true,
            ..MoreLFlashConfig::tiny()
        });
        assert!(Trainer::with_model(cfg, model, &data).is_err());
    }

    #[test]
    fn preupload_double_buffer_matches_host_path_and_prefetch() {
        let data = synthetic();
        let run = |preupload: bool, prefetch: bool| {
            let cfg = TrainConfig {
                preupload_ids: preupload,
                ..tiny_train_config()
            };
            let mut trainer =
                Trainer::new(cfg, MoreLFlashConfig::tiny(), &data).unwrap();
            let mut losses = Vec::new();
            if prefetch {
                trainer
                    .train_steps_prefetch(6, 2, |log| losses.push(log.loss))
                    .unwrap();
            } else {
                trainer
                    .train_steps(6, |log| losses.push(log.loss))
                    .unwrap();
            }
            (losses, trainer.preupload_count(), trainer.ids_staging())
        };
        let (host, host_count, host_staging) = run(false, false);
        let (pre, pre_count, pre_staging) = run(true, false);
        let (pre_pf, pre_pf_count, _) = run(true, true);
        // Same sampler sequence + same math: losses identical.
        assert_eq!(host, pre);
        assert_eq!(host, pre_pf);
        assert_eq!(host_count, 0);
        assert_eq!(host_staging, None);
        // 6 steps x accum 2 micro-batches staged.
        assert_eq!(pre_count, 12);
        assert_eq!(pre_pf_count, 12);
        // CPU staging is named Host, never dressed as pinned.
        assert_eq!(pre_staging, Some(IdsStaging::Host));
    }

    #[test]
    fn eval_perplexity_is_exp_loss_and_restores_mode() {
        let data = synthetic();
        let mut trainer =
            Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        trainer.train_steps(3, |_| {}).unwrap();
        assert!(trainer.model().is_training());
        let report = trainer.eval(&data, 4, DEFAULT_EVAL_SEED).unwrap();
        assert_eq!(report.batches, 4);
        assert_eq!(report.tokens, 4 * 2 * 16);
        assert!(
            (report.perplexity - report.loss.exp()).abs() < 1e-4,
            "ppl {} vs exp(loss) {}",
            report.perplexity,
            report.loss.exp()
        );
        assert!(trainer.model().is_training(), "train mode restored");
        // Fixed seed: identical repeat eval, bit for bit.
        let again = trainer.eval(&data, 4, DEFAULT_EVAL_SEED).unwrap();
        assert_eq!(report.loss, again.loss);
        assert!(trainer.eval(&data, 0, DEFAULT_EVAL_SEED).is_err());
    }

    #[test]
    fn checkpoint_roundtrip_and_resume_matches_uninterrupted() {
        let dir =
            std::env::temp_dir().join(format!("morel-flow-ckpt-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ckpt.mfck");
        let data = synthetic();
        let cfg = tiny_train_config();

        // Reference: 12 uninterrupted steps.
        let mut reference =
            Trainer::new(cfg.clone(), MoreLFlashConfig::tiny(), &data).unwrap();
        let mut ref_losses = Vec::new();
        reference
            .train_steps(12, |log| ref_losses.push(log.loss))
            .unwrap();
        let ref_weights: Vec<Vec<f32>> = reference
            .model()
            .state_dict()
            .into_iter()
            .map(|(_, t)| t.data())
            .collect();

        // Interrupted: 5 steps, checkpoint, fresh trainer (different
        // sampler seed on purpose — RNG state must come from the
        // file), resume, 7 more steps.
        let mut first = Trainer::new(cfg.clone(), MoreLFlashConfig::tiny(), &data).unwrap();
        first.train_steps(5, |_| {}).unwrap();
        first.save_checkpoint(&path).unwrap();
        assert!(!path.with_extension("tmp").exists(), "tmp renamed away");

        let resume_cfg = TrainConfig { seed: 777, ..cfg.clone() };
        let mut resumed =
            Trainer::new(resume_cfg, MoreLFlashConfig::tiny(), &data).unwrap();
        let info = resumed.load_checkpoint(&path).unwrap();
        assert_eq!(info.step, 5);
        assert_eq!(info.tokens_seen, 5 * 64);
        assert_eq!(resumed.step(), 5);
        // Optimizer step counts restored (5 updates each group).
        assert_eq!(resumed.optimizer_step_counts(), (5, 5));
        let mut resumed_losses = Vec::new();
        resumed
            .train_steps(7, |log| resumed_losses.push(log.loss))
            .unwrap();
        // Exact resume: same windows, same moments, same bias
        // correction => losses and weights match to f32 noise.
        // (In practice bit-identical on CPU; 1e-6 tolerance leaves
        // room for future parallel-reduction nondeterminism.)
        for (i, (a, b)) in resumed_losses.iter().zip(&ref_losses[5..]).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "step {} loss resumed {a} vs uninterrupted {b}",
                i + 6
            );
        }
        for ((_, t), expected) in resumed.model().state_dict().into_iter().zip(&ref_weights) {
            for (a, b) in t.data().iter().zip(expected) {
                assert!((a - b).abs() < 1e-6, "weight drift {a} vs {b}");
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn checkpoint_rejects_corruption_and_mismatch() {
        let dir =
            std::env::temp_dir().join(format!("morel-flow-ckpt-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ckpt.mfck");
        let data = synthetic();
        let cfg = tiny_train_config();
        let mut trainer =
            Trainer::new(cfg.clone(), MoreLFlashConfig::tiny(), &data).unwrap();
        trainer.train_steps(2, |_| {}).unwrap();
        trainer.save_checkpoint(&path).unwrap();
        let good = std::fs::read(&path).unwrap();

        let mut fresh = Trainer::new(cfg.clone(), MoreLFlashConfig::tiny(), &data).unwrap();
        // Flipped byte -> CRC mismatch.
        let mut corrupt = good.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 0xFF;
        std::fs::write(&path, &corrupt).unwrap();
        assert!(fresh.load_checkpoint(&path).is_err());
        assert_eq!(fresh.step(), 0, "failed load mutates nothing");
        // Truncated.
        std::fs::write(&path, &good[..good.len() / 2]).unwrap();
        assert!(fresh.load_checkpoint(&path).is_err());
        // Missing file.
        assert!(fresh.load_checkpoint(&dir.join("nope.mfck")).is_err());
        // Shape-defining config mismatch (seq_len).
        std::fs::write(&path, &good).unwrap();
        let mut wrong_seq = Trainer::new(
            TrainConfig { seq_len: 32, ..cfg.clone() },
            MoreLFlashConfig::tiny(),
            &data,
        )
        .unwrap();
        let err = wrong_seq.load_checkpoint(&path).unwrap_err();
        assert!(
            format!("{err}").contains("seq_len"),
            "error names the field: {err}"
        );
        // Model config mismatch (vocab).
        let mut wrong_model = Trainer::new(
            cfg.clone(),
            MoreLFlashConfig { vocab: 128, ..MoreLFlashConfig::tiny() },
            &data,
        )
        .unwrap();
        assert!(wrong_model.load_checkpoint(&path).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn crc32_known_value() {
        // Standard check value for "123456789".
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn log_json_line_shape() {
        let log = TrainLog {
            step: 10,
            loss: 2.5,
            lr: 6e-4,
            grad_norm: 0.75,
            tokens_seen: 12345,
            tok_per_s: 999.0,
            elapsed_s: 12.0,
            skipped: false,
        };
        let line = log.to_json_line();
        for field in ["\"step\": 10", "\"loss\": 2.5000", "\"tokens\": 12345", "\"skipped\": false"] {
            assert!(line.contains(field), "missing {field} in {line}");
        }
    }
    #[test]
    fn prefetch_training_matches_synchronous() {
        // Data-prefetch integration: same seed => identical losses
        // and identical sampler continuation as synchronous sampling.
        let data = synthetic();
        let cfg = tiny_train_config();
        let mut sync_trainer =
            Trainer::new(cfg.clone(), MoreLFlashConfig::tiny(), &data).unwrap();
        let mut sync_losses = Vec::new();
        sync_trainer
            .train_steps(10, |log| sync_losses.push(log.loss))
            .unwrap();

        let mut pf_trainer =
            Trainer::new(cfg.clone(), MoreLFlashConfig::tiny(), &data).unwrap();
        let mut pf_losses = Vec::new();
        pf_trainer
            .train_steps_prefetch(10, 2, |log| pf_losses.push(log.loss))
            .unwrap();
        assert_eq!(pf_losses, sync_losses);
        assert_eq!(pf_trainer.step(), sync_trainer.step());
        // Continuation after prefetch stop matches too.
        let mut sync_more = Vec::new();
        sync_trainer
            .train_steps(3, |log| sync_more.push(log.loss))
            .unwrap();
        let mut pf_more = Vec::new();
        pf_trainer
            .train_steps_prefetch(3, 2, |log| pf_more.push(log.loss))
            .unwrap();
        assert_eq!(pf_more, sync_more);
        // depth 0 is the synchronous path.
        let mut zero_trainer =
            Trainer::new(cfg, MoreLFlashConfig::tiny(), &data).unwrap();
        let mut zero_losses = Vec::new();
        zero_trainer
            .train_steps_prefetch(10, 0, |log| zero_losses.push(log.loss))
            .unwrap();
        assert_eq!(zero_losses, sync_losses);
    }

    // -- long-run stability fault injection (docs/STABILITY.md) --

    fn stability_test_dir(tag: &str) -> PathBuf {
        // Workspace volume, not /tmp (small tmpfs; disk assertions).
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/tmp")
            .join(format!("morel-flow-train-stability-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn quiet_stability() -> crate::stability::StabilityConfig {
        // Small margin + no monitor noise for tiny checkpoints.
        let mut cfg = crate::stability::StabilityConfig::default();
        cfg.checkpoint.safety_margin_bytes = 0;
        cfg.checkpoint.retry_backoff_ms = 0;
        cfg.monitor_every_steps = None;
        cfg
    }

    #[test]
    fn checkpoint_disk_full_skips_and_training_continues() {
        let dir = stability_test_dir("diskfull");
        let path = dir.join("ckpt.mfck");
        let data = synthetic();
        let cfg = TrainConfig {
            ckpt_path: Some(path.clone()),
            ckpt_every_steps: Some(2),
            ..tiny_train_config()
        };
        let mut trainer = Trainer::new(cfg, MoreLFlashConfig::tiny(), &data).unwrap();
        trainer.set_stability_config(quiet_stability()).unwrap();
        trainer.train_steps(2, |_| {}).unwrap();
        assert!(path.exists(), "first periodic save lands");
        let good_bytes = std::fs::read(&path).unwrap();
        // Simulate a full disk: preflight must skip, alert, and
        // training must continue past the checkpoint step.
        let mut cfg = quiet_stability();
        cfg.checkpoint.free_space_override = Some(0);
        trainer.set_stability_config(cfg).unwrap();
        trainer.train_steps(4, |_| {}).unwrap();
        assert_eq!(trainer.step(), 6, "training continued despite full disk");
        assert!(
            matches!(
                trainer.last_save_outcome(),
                Some(CheckpointSaveOutcome::Skipped { .. })
            ),
            "save was skipped, not crashed: {:?}",
            trainer.last_save_outcome()
        );
        assert_eq!(
            std::fs::read(&path).unwrap(),
            good_bytes,
            "previous checkpoint untouched"
        );
        // And it still loads.
        let mut fresh =
            Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        assert_eq!(fresh.load_checkpoint(&path).unwrap().step, 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn checkpoint_prunes_oldest_backup_to_fit() {
        let dir = stability_test_dir("prune");
        let path = dir.join("ckpt.mfck");
        let data = synthetic();
        let mut trainer =
            Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        trainer.set_stability_config(quiet_stability()).unwrap();
        trainer.train_steps(2, |_| {}).unwrap();
        trainer.save_checkpoint(&path).unwrap();
        let ckpt_size = std::fs::metadata(&path).unwrap().len();
        // Two dummy backups, each one checkpoint in size.
        for step in [1usize, 2] {
            std::fs::write(
                dir.join(format!("ckpt.mfck.bak-{step}")),
                vec![7u8; ckpt_size as usize],
            )
            .unwrap();
        }
        // Free space is half a checkpoint short; pruning the
        // oldest backup must make room, then rotation keeps
        // keep_last=2 total (latest + one backup).
        let mut cfg = quiet_stability();
        cfg.checkpoint.free_space_override =
            Some(trainer.estimated_checkpoint_bytes() - ckpt_size / 2);
        trainer.set_stability_config(cfg).unwrap();
        trainer.train_steps(1, |_| {}).unwrap();
        let outcome = trainer.save_checkpoint_guarded(&path);
        assert!(outcome.is_saved(), "prune-then-save: {}", outcome.summary());
        let backups = list_checkpoint_backups(&path);
        assert_eq!(backups.len(), 1, "keep_last=2 after rotation: {backups:?}");
        assert_eq!(backups[0].step, Some(2), "backup is the previous latest");
        let mut fresh =
            Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        assert_eq!(fresh.load_checkpoint(&path).unwrap().step, 3);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn checkpoint_write_failure_retries_and_preserves_old() {
        let dir = stability_test_dir("retry");
        let path = dir.join("ckpt.mfck");
        let data = synthetic();
        let mut trainer =
            Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        trainer.set_stability_config(quiet_stability()).unwrap();
        trainer.train_steps(2, |_| {}).unwrap();
        trainer.save_checkpoint(&path).unwrap();
        let good_bytes = std::fs::read(&path).unwrap();
        // One injected mid-write failure: retry succeeds.
        trainer.train_steps(1, |_| {}).unwrap();
        trainer.inject_checkpoint_write_failures(1);
        let outcome = trainer.save_checkpoint_guarded(&path);
        match outcome {
            CheckpointSaveOutcome::Saved { attempts, .. } => assert_eq!(attempts, 2),
            other => panic!("expected saved after retry, got {}", other.summary()),
        }
        // Failures beyond max_attempts: outcome Failed, old file
        // (the step-3 checkpoint) intact and loadable, no tmp left.
        let step3_bytes = std::fs::read(&path).unwrap();
        assert_ne!(step3_bytes, good_bytes);
        trainer.inject_checkpoint_write_failures(10);
        let outcome = trainer.save_checkpoint_guarded(&path);
        assert!(
            matches!(outcome, CheckpointSaveOutcome::Failed { attempts: 3, .. }),
            "{}",
            outcome.summary()
        );
        assert_eq!(std::fs::read(&path).unwrap(), step3_bytes);
        assert!(
            !crate::stability::tmp_path_for(&path).exists(),
            "no tmp residue after failed save"
        );
        let mut fresh =
            Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        assert_eq!(fresh.load_checkpoint(&path).unwrap().step, 3);
        // A stale tmp from a crashed save does not affect loading
        // the real checkpoint, and the next save cleans it up.
        std::fs::write(crate::stability::tmp_path_for(&path), b"garbage").unwrap();
        assert_eq!(fresh.load_checkpoint(&path).unwrap().step, 3);
        trainer.inject_checkpoint_write_failures(0);
        assert!(trainer.save_checkpoint_guarded(&path).is_saved());
        assert!(!crate::stability::tmp_path_for(&path).exists());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn nan_step_skips_without_param_change_then_rollback_recovers() {
        let dir = stability_test_dir("rollback");
        let path = dir.join("ckpt.mfck");
        let data = synthetic();
        let cfg = TrainConfig {
            ckpt_path: Some(path.clone()),
            ..tiny_train_config()
        };
        let mut trainer = Trainer::new(cfg, MoreLFlashConfig::tiny(), &data).unwrap();
        let mut stab = quiet_stability();
        stab.guard.max_consecutive_nonfinite = 2;
        trainer.set_stability_config(stab).unwrap();
        trainer.train_steps(3, |_| {}).unwrap();
        trainer.save_checkpoint(&path).unwrap();
        // Corrupt one 1-D parameter (a norm weight) to NaN: every
        // forward now produces non-finite loss/grads.
        let mut state = trainer.model().state_dict();
        let victim = state
            .iter()
            .position(|(_, t)| t.ndim() == 1)
            .expect("tiny model has a 1-D parameter");
        let (name, tensor) = &state[victim];
        let nan_data = vec![f32::NAN; tensor.data().len()];
        state[victim] = (
            name.clone(),
            crate::tensor::Tensor::from_slice(&nan_data, tensor.shape()),
        );
        trainer.model_mut().load_state_dict(&state).unwrap();
        let params_before: Vec<Vec<u32>> = trainer
            .model()
            .state_dict()
            .into_iter()
            .map(|(_, t)| t.data().iter().map(|v| v.to_bits()).collect())
            .collect();
        // First NaN step: skipped, parameters bit-identical.
        let log = trainer.train_steps(1, |_| {}).unwrap().unwrap();
        assert!(log.skipped, "NaN step skipped");
        let params_after: Vec<Vec<u32>> = trainer
            .model()
            .state_dict()
            .into_iter()
            .map(|(_, t)| t.data().iter().map(|v| v.to_bits()).collect())
            .collect();
        assert_eq!(params_before, params_after, "skipped step must not move parameters");
        assert_eq!(trainer.guard_stats().total_nonfinite, 1);
        // Second consecutive NaN step: rollback to step-3 checkpoint.
        let log = trainer.train_steps(1, |_| {}).unwrap().unwrap();
        assert!(log.skipped);
        assert_eq!(trainer.step(), 3, "rolled back to checkpoint step");
        assert_eq!(trainer.guard_stats().rollbacks_done, 1);
        assert!(
            trainer
                .model()
                .state_dict()
                .iter()
                .all(|(_, t)| t.data().iter().all(|v| v.is_finite())),
            "parameters finite again after rollback"
        );
        // Training proceeds normally from the restored state.
        let log = trainer.train_steps(1, |_| {}).unwrap().unwrap();
        assert!(!log.skipped && log.loss.is_finite());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn shutdown_saves_checkpoint_and_stops() {
        let dir = stability_test_dir("shutdown");
        let path = dir.join("ckpt.mfck");
        let data = synthetic();
        let cfg = TrainConfig {
            ckpt_path: Some(path.clone()),
            ..tiny_train_config()
        };
        let mut trainer = Trainer::new(cfg, MoreLFlashConfig::tiny(), &data).unwrap();
        let mut stab = quiet_stability();
        stab.honor_shutdown_signal = true;
        trainer.set_stability_config(stab).unwrap();
        trainer.train_steps(2, |_| {}).unwrap();
        crate::stability::request_shutdown();
        let last = trainer.train_steps(10, |_| {}).unwrap();
        crate::stability::clear_shutdown_request();
        assert!(last.is_none(), "stopped before running more steps");
        assert_eq!(trainer.step(), 2);
        assert!(path.exists(), "shutdown checkpoint saved");
        let mut fresh =
            Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        assert_eq!(fresh.load_checkpoint(&path).unwrap().step, 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    // ---- Muon / grad-checkpoint / epoch / DDP / parallel eval ----

    fn weights_of<D: TokenDataset>(trainer: &Trainer<'_, D>) -> Vec<Vec<f32>> {
        trainer
            .model()
            .state_dict()
            .into_iter()
            .map(|(_, t)| t.data())
            .collect()
    }

    fn max_weight_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
        a.iter()
            .zip(b)
            .flat_map(|(x, y)| x.iter().zip(y).map(|(u, v)| (u - v).abs()))
            .fold(0.0, f32::max)
    }

    #[test]
    fn muon_trainer_loss_decreases_and_checkpoint_resumes_exactly() {
        let dir = std::env::temp_dir().join(format!("morel-flow-muon-ckpt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("muon.mfck");
        let data = synthetic();
        let cfg = TrainConfig {
            optimizer: OptimizerKind::Muon,
            ..tiny_train_config()
        };
        // Uninterrupted reference.
        let mut reference = Trainer::new(cfg.clone(), MoreLFlashConfig::tiny(), &data).unwrap();
        let mut losses = Vec::new();
        reference.train_steps(30, |l| losses.push(l.loss)).unwrap();
        assert!(
            losses[29] < losses[0],
            "muon trainer loss {} -> {}",
            losses[0],
            losses[29]
        );
        assert_eq!(reference.optimizer_step_counts(), (30, 30));
        let ref_weights = weights_of(&reference);

        // Interrupted + resumed (Muon buffers must carry over --
        // the state bakeoff's empty state_dict drops).
        let mut first = Trainer::new(cfg.clone(), MoreLFlashConfig::tiny(), &data).unwrap();
        first.train_steps(12, |_| {}).unwrap();
        first.save_checkpoint(&path).unwrap();
        let mut resumed = Trainer::new(cfg.clone(), MoreLFlashConfig::tiny(), &data).unwrap();
        resumed.load_checkpoint(&path).unwrap();
        assert_eq!(resumed.optimizer_step_counts(), (12, 12));
        resumed.train_steps(18, |_| {}).unwrap();
        let diff = max_weight_diff(&weights_of(&resumed), &ref_weights);
        assert!(diff < 1e-6, "muon resume weight diff {diff}");

        // Mode mismatch on resume is an Err, not silent reinterpretation.
        let mut adam = Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        let err = adam.load_checkpoint(&path).unwrap_err();
        assert!(format!("{err}").contains("optimizer mismatch"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn grad_checkpoint_gradients_match_uncheckpointed() {
        // Unit level: stacked Linear+silu segments, checkpointed vs
        // plain graph, parameter + input grads compared.
        use crate::nn::Linear;
        let build = || {
            (
                Linear::new(8, 16, true, 21),
                Linear::new(16, 16, true, 22),
                Linear::new(16, 4, true, 23),
            )
        };
        let x_data = Tensor::randn(&[3, 8], 24).data();
        let target = Tensor::randn(&[3, 4], 25);
        // Plain.
        let (a1, a2, a3) = build();
        let xa = Tensor::from_slice(&x_data, &[3, 8]).requires_grad_(true);
        let ha = a1.forward(&xa).silu();
        let ha = a2.forward(&ha).silu();
        let out_a = a3.forward(&ha);
        let diff_a = out_a.sub(&target);
        diff_a.mul(&diff_a).sum_all().backward();
        // Checkpointed (same seeds => same weights).
        let (b1, b2, b3) = build();
        let xb = Tensor::from_slice(&x_data, &[3, 8]).requires_grad_(true);
        let mut chain = GradCheckpoint::new();
        let hb = chain.run(&xb, |h| b1.forward(h).silu());
        let hb = chain.run(&hb, |h| b2.forward(h).silu());
        let out_b = b3.forward(&hb);
        assert_eq!(out_a.data(), out_b.data(), "forward values identical");
        let diff_b = out_b.sub(&target);
        diff_b.mul(&diff_b).sum_all().backward();
        let grad_xb = chain.backward().expect("segments ran");
        inject_grad(&xb, &grad_xb);
        let params_a: Vec<Vec<f32>> = [&a1, &a2, &a3]
            .iter()
            .flat_map(|m| m.parameters())
            .map(|p| p.tensor().grad().unwrap().data())
            .collect();
        let params_b: Vec<Vec<f32>> = [&b1, &b2, &b3]
            .iter()
            .flat_map(|m| m.parameters())
            .map(|p| p.tensor().grad().unwrap().data())
            .collect();
        let diff = max_weight_diff(&params_a, &params_b);
        assert!(diff < 1e-5, "checkpointed param grad diff {diff}");
        let gx_diff = max_weight_diff(
            &[xa.grad().unwrap().data()],
            &[xb.grad().unwrap().data()],
        );
        assert!(gx_diff < 1e-5, "checkpointed input grad diff {gx_diff}");

        // Trainer level: same seed/config, checkpointing on vs off,
        // several steps (accum 2) must track to f32 noise.
        let data = synthetic();
        let mut plain = Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        let cfg_ckpt = TrainConfig {
            grad_checkpoint: true,
            ..tiny_train_config()
        };
        let mut ckpt = Trainer::new(cfg_ckpt, MoreLFlashConfig::tiny(), &data).unwrap();
        let mut plain_losses = Vec::new();
        let mut ckpt_losses = Vec::new();
        plain.train_steps(4, |l| plain_losses.push(l.loss)).unwrap();
        ckpt.train_steps(4, |l| ckpt_losses.push(l.loss)).unwrap();
        for (a, b) in plain_losses.iter().zip(&ckpt_losses) {
            assert!((a - b).abs() < 1e-5, "loss plain {a} ckpt {b}");
        }
        let diff = max_weight_diff(&weights_of(&plain), &weights_of(&ckpt));
        assert!(diff < 1e-5, "trainer checkpointed weight diff {diff}");

        // Activation estimate: checkpointing wins and the win grows
        // with layers (decayaf-ish shape).
        let plain_bytes = activation_bytes_estimate(20, 8, 2048, 1024, 2816, false);
        let ckpt_bytes = activation_bytes_estimate(20, 8, 2048, 1024, 2816, true);
        assert!(ckpt_bytes < plain_bytes / 3, "{ckpt_bytes} vs {plain_bytes}");
    }

    #[test]
    fn epoch_sampling_trainer_resumes_and_rejects_prefetch() {
        let dir = std::env::temp_dir().join(format!("morel-flow-epoch-ckpt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("epoch.mfck");
        let data = synthetic();
        let cfg = TrainConfig {
            sampling: SamplingMode::EpochShuffle,
            ..tiny_train_config()
        };
        let mut reference = Trainer::new(cfg.clone(), MoreLFlashConfig::tiny(), &data).unwrap();
        reference.train_steps(10, |_| {}).unwrap();
        let ref_weights = weights_of(&reference);

        let mut first = Trainer::new(cfg.clone(), MoreLFlashConfig::tiny(), &data).unwrap();
        first.train_steps(4, |_| {}).unwrap();
        first.save_checkpoint(&path).unwrap();
        let mut resumed = Trainer::new(cfg.clone(), MoreLFlashConfig::tiny(), &data).unwrap();
        resumed.load_checkpoint(&path).unwrap();
        resumed.train_steps(6, |_| {}).unwrap();
        let diff = max_weight_diff(&weights_of(&resumed), &ref_weights);
        assert!(diff < 1e-6, "epoch resume weight diff {diff}");

        // Sampling-mode mismatch + prefetch in epoch mode: Err.
        let mut random = Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        assert!(format!("{}", random.load_checkpoint(&path).unwrap_err())
            .contains("sampling mismatch"));
        assert!(first.train_steps_prefetch(1, 2, |_| {}).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn local_all_reduce_mean_matches_large_batch() {
        // Collective correctness over multiple rounds.
        let handles = LocalAllReduce::group(4);
        let results: Vec<Vec<Vec<Vec<f32>>>> = std::thread::scope(|scope| {
            let mut joins = Vec::new();
            for (rank, handle) in handles.iter().enumerate() {
                joins.push(scope.spawn(move || {
                    let mut out = Vec::new();
                    for round in 0..3 {
                        let mut grads = vec![
                            vec![rank as f32 + round as f32, 1.0],
                            vec![(rank * rank) as f32],
                        ];
                        handle.all_reduce_mean(&mut grads).unwrap();
                        out.push(grads);
                    }
                    out
                }));
            }
            joins.into_iter().map(|j| j.join().unwrap()).collect()
        });
        for rank_results in &results {
            // mean of ranks 0..4 = 1.5; +round; squares mean = 3.5.
            assert_eq!(rank_results[0], vec![vec![1.5, 1.0], vec![3.5]]);
            assert_eq!(rank_results[2][0][0], 3.5);
        }

        // Large-batch equivalence: quadratic loss over 4 shards,
        // mean of shard grads == grad of the pooled batch.
        // f_r(w) = mean_i (w - t_{r,i})^2 / 2, grad = w - mean(t_r).
        let targets: Vec<Vec<f32>> = vec![
            vec![1.0, 2.0, 3.0],
            vec![-1.0, 0.5],
            vec![4.0, -2.0, 1.0, 0.0],
            vec![2.5],
        ];
        // Equal shard sizes are required for plain mean == pooled
        // mean; use per-shard means weighted equally by construction
        // here via equal counts after padding to 4 each with the
        // shard mean (documented DDP assumption: equal micro-batch
        // per rank, which Trainer enforces by identical config).
        let shard_means: Vec<f32> = targets
            .iter()
            .map(|t| t.iter().sum::<f32>() / t.len() as f32)
            .collect();
        let w = 0.7f32;
        let handles = LocalAllReduce::group(4);
        let averaged: Vec<f32> = std::thread::scope(|scope| {
            let mut joins = Vec::new();
            for (rank, handle) in handles.iter().enumerate() {
                let grad = w - shard_means[rank];
                joins.push(scope.spawn(move || {
                    let mut grads = vec![vec![grad]];
                    handle.all_reduce_mean(&mut grads).unwrap();
                    grads[0][0]
                }));
            }
            joins.into_iter().map(|j| j.join().unwrap()).collect()
        });
        let want = w - shard_means.iter().sum::<f32>() / 4.0;
        for got in averaged {
            assert!((got - want).abs() < 1e-7, "averaged {got} want {want}");
        }

        // Shape mismatch: Err on every rank, no deadlock.
        let handles = LocalAllReduce::group(2);
        let errs: Vec<bool> = std::thread::scope(|scope| {
            let mut joins = Vec::new();
            for (rank, handle) in handles.iter().enumerate() {
                joins.push(scope.spawn(move || {
                    let mut grads = if rank == 0 {
                        vec![vec![1.0, 2.0]]
                    } else {
                        vec![vec![1.0]]
                    };
                    handle.all_reduce_mean(&mut grads).is_err()
                }));
            }
            joins.into_iter().map(|j| j.join().unwrap()).collect()
        });
        assert!(errs.iter().all(|e| *e));
        assert!(DistConfig { world_size: 4, rank: 4 }.validate().is_err());
        assert!(DistConfig { world_size: 4, rank: 3 }.validate().is_ok());
    }

    #[test]
    fn average_grads_presence_semantics() {
        use crate::nn::Parameter;
        // Rank 0 has grads on both params; rank 1 only on the
        // first. After averaging: param0 = mean, param1 = rank0/2
        // on BOTH ranks (lockstep), and a never-grad param stays
        // grad-less.
        let handles = LocalAllReduce::group(2);
        let outcomes: Vec<(Vec<f32>, Vec<f32>, bool)> = std::thread::scope(|scope| {
            let mut joins = Vec::new();
            for (rank, handle) in handles.iter().enumerate() {
                joins.push(scope.spawn(move || {
                    let p0 = Parameter::new(Tensor::from_slice(&[1.0, 2.0], &[2]));
                    let p1 = Parameter::new(Tensor::from_slice(&[3.0], &[1]));
                    let p2 = Parameter::new(Tensor::from_slice(&[4.0], &[1]));
                    if rank == 0 {
                        p0.tensor().mul_scalar(2.0).sum_all().backward();
                        p1.tensor().mul_scalar(4.0).sum_all().backward();
                    } else {
                        p0.tensor().mul_scalar(6.0).sum_all().backward();
                    }
                    average_grads(&[p0.clone(), p1.clone(), p2.clone()], handle.as_ref())
                        .unwrap();
                    (
                        p0.tensor().grad().unwrap().data(),
                        p1.tensor().grad().unwrap().data(),
                        p2.tensor().grad().is_none(),
                    )
                }));
            }
            joins.into_iter().map(|j| j.join().unwrap()).collect()
        });
        for (g0, g1, p2_none) in outcomes {
            assert_eq!(g0, vec![4.0, 4.0]); // mean(2, 6) per element
            assert_eq!(g1, vec![2.0]); // mean(4, 0)
            assert!(p2_none, "never-grad param must stay grad-less");
        }
    }

    #[test]
    fn eval_parallel_matches_serial() {
        let data = synthetic();
        let mut trainer = Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        trainer.train_steps(2, |_| {}).unwrap();
        let serial = trainer.eval(&data, 12, 999).unwrap();
        for threads in [1usize, 3, 12, 64] {
            let parallel = trainer.eval_parallel(&data, 12, 999, threads).unwrap();
            assert_eq!(parallel.loss, serial.loss, "threads {threads}");
            assert_eq!(parallel.perplexity, serial.perplexity);
            assert_eq!(parallel.batches, serial.batches);
            assert_eq!(parallel.tokens, serial.tokens);
        }
        assert!(trainer.eval_parallel(&data, 0, 999, 2).is_err());
        assert!(trainer.eval_parallel(&data, 4, 999, 0).is_err());
    }

    #[test]
    fn bf16_range_needs_no_grad_scaler() {
        // The no-scaler argument in one assertion set: bf16 keeps
        // f32's 8-bit exponent, so its max finite value is f32-scale
        // (unlike f16's 65504), and this crate has no f16 dtype at
        // all -- master weights/grads/moments are f32, bf16 only
        // rounds GEMM operands. See docs/TRAINING.md.
        let bf16_max = crate::bf16::Bf16::MAX.to_f32();
        assert!(bf16_max > 1e38, "bf16 max {bf16_max:e}");
        assert!(bf16_max.is_finite());
        // Small grads: bf16 rounding of a tiny f32 grad is relative,
        // not an underflow-to-zero cliff at f16's ~6e-5 normal floor.
        let tiny = crate::tensor::f32_to_bf16_rounded(1e-30);
        assert!(tiny > 0.0, "bf16 keeps 1e-30 representable: {tiny:e}");
    }

}
