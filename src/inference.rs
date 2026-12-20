//! Inference for [`MoreLFlash`]: incremental (cached) decoding,
//! sampling, generation loops and tokenizers.
//!
//! # Why the cache looks the way it does
//!
//! MoreL Flash is a hybrid: delta-rule layers carry a **constant-size**
//! recurrent state `S [B,H,dh,dh]` (plus two tap-conv history vectors),
//! while Transformer layers carry a KV cache that grows linearly with
//! sequence length. [`MoreLFlashCache`] mirrors that split per layer
//! ([`LayerCache::Delta`] vs [`LayerCache::Attention`]), so the memory
//! story is visible in the types: at the default config a delta layer
//! costs 256 KiB of state per sequence *regardless of length*, an
//! attention layer costs 8 KiB per token per sequence. See
//! `docs/INFERENCE.md` for the full comparison and
//! [`MoreLFlashCache::estimate_memory_bytes`] for exact numbers.
//!
//! # Equivalence contract
//!
//! [`MoreLFlash::forward_step`] is mathematically identical to
//! [`MoreLFlash::forward_ids`] (the chunkwise training forward), not an
//! approximation: the single-step delta recurrence
//! `S <- alpha*S; e = (v - u@S)/1.0001; S <- S + beta*u^T@e; mem = q@S`
//! is the chunkwise triangular solve unrolled one token at a time (the
//! `1.0001` is the chunkwise matrix diagonal — dropping it biases every
//! step). The tests in this module pin step-vs-full logits to
//! `<= 1e-4` across chunk boundaries, for the hybrid, pure-delta and
//! pure-Transformer mixes.
//!
//! Prefill is token-by-token stepping (correctness first); a chunkwise
//! prefill that reuses the training scan is **not** implemented yet.
//!
//! # Generation semantics (read before relying on them)
//!
//! - [`generate`] returns **only the newly generated tokens**, unlike
//!   HF `generate` which returns prompt + new. [`generate_full`]
//!   returns prompt + new for HF-shaped call sites.
//! - An EOS token, when sampled, **is included** in the output and
//!   generation stops after it (the streaming callback also sees it).
//! - The callback runs per generated token (EOS included); returning
//!   `false` stops generation after that token, which stays included.
//! - Device and bf16 behaviour come from the model itself
//!   (`model.device()`, `config.bf16_linear`); [`GenerateConfig`]
//!   deliberately has no device/dtype fields to disagree with it.
//! - Generation runs under [`no_grad`]. It does **not** flip the
//!   model's training flag: it takes `&MoreLFlash`, and MoreLFlash has
//!   no train/eval-dependent op (no dropout), so the flag cannot
//!   change the math. Callers who want the flag flipped for their own
//!   bookkeeping can `model.eval()` before and restore after.

use std::collections::HashMap;

use crate::error::{Error, Result};
use crate::models::{MoreLFlash, MoreLFlashConfig};
use crate::tensor::{no_grad, Device, Tensor};

// ---------------------------------------------------------------------
// Cache
// ---------------------------------------------------------------------

/// Per-layer inference cache. Delta layers hold constant-size state;
/// attention layers hold a growing KV cache (`None` before the first
/// token). Fields are crate-private: mutate them only through
/// [`MoreLFlash::forward_step`], inspect via
/// [`MoreLFlashCache::memory_bytes`] / `position()`.
pub enum LayerCache {
    Delta {
        /// Recurrent delta state `[B,H,dh,dh]`.
        state: Tensor,
        /// Previous token's `v` `[B,D]` (tap 1 history).
        v_prev1: Tensor,
        /// `v` from two tokens ago `[B,D]` (tap 2 history).
        v_prev2: Tensor,
    },
    Attention {
        /// Cached keys `[B,H,T,dh]` (RoPE already applied), `T` =
        /// tokens seen so far.
        k: Option<Tensor>,
        /// Cached values `[B,H,T,dh]`.
        v: Option<Tensor>,
    },
}

impl Clone for LayerCache {
    /// Deep copy. `Tensor::clone` shares storage and
    /// `Tensor::contiguous` is a shared handle in this framework, so
    /// the copy goes through `detach()` (a real data copy,
    /// device-to-device on ROCm) — a cloned cache can be stepped
    /// independently without aliasing the original.
    fn clone(&self) -> Self {
        let deep = |t: &Tensor| t.detach().contiguous();
        match self {
            LayerCache::Delta {
                state,
                v_prev1,
                v_prev2,
            } => LayerCache::Delta {
                state: deep(state),
                v_prev1: deep(v_prev1),
                v_prev2: deep(v_prev2),
            },
            LayerCache::Attention { k, v } => LayerCache::Attention {
                k: k.as_ref().map(deep),
                v: v.as_ref().map(deep),
            },
        }
    }
}

/// Cache memory breakdown from
/// [`MoreLFlashCache::estimate_memory_bytes`]. All values are bytes of
/// f32 storage (the framework's storage dtype; bf16-linear still keeps
/// cache/state in f32).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheMemoryEstimate {
    /// Delta recurrent states, all delta layers, whole batch.
    /// Independent of sequence length.
    pub delta_state_bytes: usize,
    /// Tap-conv history vectors (`v_prev1`/`v_prev2`), all delta
    /// layers. Also length-independent.
    pub delta_tap_bytes: usize,
    /// KV cache at the requested sequence length, all attention
    /// layers, whole batch. Linear in `seq_len`.
    pub kv_bytes: usize,
    /// `delta_state + delta_tap + kv`.
    pub total_bytes: usize,
    /// KV growth per additional token (whole batch, all attention
    /// layers). Zero for a pure-delta model
    /// (`transformer_every == 0`): total cache is then constant.
    pub kv_bytes_per_token: usize,
}

/// Incremental-decoding cache for one fixed batch size. Construct with
/// the model's config and the model's device
/// (`MoreLFlashCache::new(model.config(), batch, model.device())`),
/// then feed tokens through [`MoreLFlash::forward_step`] /
/// [`MoreLFlash::prefill`]. Batch size is fixed at construction (no
/// continuous batching / row insertion yet).
pub struct MoreLFlashCache {
    pub(crate) layers: Vec<LayerCache>,
    pub(crate) position: usize,
    batch: usize,
    device: Device,
    config: MoreLFlashConfig,
}

impl Clone for MoreLFlashCache {
    /// Deep copy (see [`LayerCache`]'s `Clone`): the clone shares no
    /// storage with the original and can be stepped independently —
    /// the building block for branching / speculative-style search.
    fn clone(&self) -> Self {
        MoreLFlashCache {
            layers: self.layers.clone(),
            position: self.position,
            batch: self.batch,
            device: self.device,
            config: self.config.clone(),
        }
    }
}

impl MoreLFlashCache {
    pub fn new(config: &MoreLFlashConfig, batch: usize, device: Device) -> Self {
        assert!(batch > 0, "MoreLFlashCache: batch must be >= 1");
        let mut cache = MoreLFlashCache {
            layers: Vec::new(),
            position: 0,
            batch,
            device,
            config: config.clone(),
        };
        cache.reset();
        cache
    }

    /// Back to the empty state: zero delta states / tap histories,
    /// empty KV, position 0. Same batch/device/config.
    pub fn reset(&mut self) {
        let c = &self.config;
        let dh = c.head_dim();
        self.layers = (0..c.layers)
            .map(|i| {
                if c.is_transformer_layer(i) {
                    LayerCache::Attention { k: None, v: None }
                } else {
                    LayerCache::Delta {
                        state: Tensor::zeros_on(&[self.batch, c.heads, dh, dh], self.device),
                        v_prev1: Tensor::zeros_on(&[self.batch, c.d], self.device),
                        v_prev2: Tensor::zeros_on(&[self.batch, c.d], self.device),
                    }
                }
            })
            .collect();
        self.position = 0;
    }

    /// Tokens stepped into this cache so far (= position of the next
    /// token, and the RoPE offset the next Transformer step will use).
    pub fn position(&self) -> usize {
        self.position
    }

    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn config(&self) -> &MoreLFlashConfig {
        &self.config
    }

    /// Bytes actually held right now (f32 storage), summed over the
    /// live tensors. Delta part is constant; KV part reflects the
    /// current `position()`.
    pub fn memory_bytes(&self) -> usize {
        let mut bytes = 0usize;
        for layer in &self.layers {
            match layer {
                LayerCache::Delta {
                    state,
                    v_prev1,
                    v_prev2,
                } => {
                    bytes += (state.numel() + v_prev1.numel() + v_prev2.numel()) * 4;
                }
                LayerCache::Attention { k, v } => {
                    if let Some(k) = k {
                        bytes += k.numel() * 4;
                    }
                    if let Some(v) = v {
                        bytes += v.numel() * 4;
                    }
                }
            }
        }
        bytes
    }

    /// Exact cache size for `config` at `seq_len` tokens, without
    /// building anything. Default config, batch 1: delta state
    /// 10 layers x 16 heads x 64x64 f32 = 2.5 MiB constant, tap
    /// history 80 KiB constant, KV 80 KiB per token (10 attention
    /// layers x 2 x 1024 f32) — 640 MiB at seq 8192. A pure-delta
    /// config (`transformer_every == 0`) has `kv_bytes == 0` at every
    /// length.
    pub fn estimate_memory_bytes(
        config: &MoreLFlashConfig,
        batch: usize,
        seq_len: usize,
    ) -> CacheMemoryEstimate {
        let dh = config.head_dim();
        let (mut delta_layers, mut attn_layers) = (0usize, 0usize);
        for i in 0..config.layers {
            if config.is_transformer_layer(i) {
                attn_layers += 1;
            } else {
                delta_layers += 1;
            }
        }
        let delta_state_bytes = batch * delta_layers * config.heads * dh * dh * 4;
        let delta_tap_bytes = batch * delta_layers * 2 * config.d * 4;
        let kv_bytes_per_token = batch * attn_layers * 2 * config.d * 4;
        let kv_bytes = kv_bytes_per_token * seq_len;
        CacheMemoryEstimate {
            delta_state_bytes,
            delta_tap_bytes,
            kv_bytes,
            total_bytes: delta_state_bytes + delta_tap_bytes + kv_bytes,
            kv_bytes_per_token,
        }
    }
}

// ---------------------------------------------------------------------
// RNG (splitmix64, state exportable)
// ---------------------------------------------------------------------

/// Splitmix64 PRNG for sampling: tiny, deterministic, and its whole
/// state is one `u64` that can be exported/restored
/// ([`SamplerRng::state`] / [`SamplerRng::from_state`]) to resume a
/// sampling stream exactly. Not cryptographic; not the tensor-init
/// RNG (that one lives in `tensor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerRng {
    state: u64,
}

impl SamplerRng {
    pub fn new(seed: u64) -> Self {
        SamplerRng { state: seed }
    }

    /// Current raw state; pass to [`SamplerRng::from_state`] to
    /// resume the identical stream.
    pub fn state(&self) -> u64 {
        self.state
    }

    pub fn from_state(state: u64) -> Self {
        SamplerRng { state }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)` with 24-bit granularity.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / (1u64 << 24) as f32)
    }
}

// ---------------------------------------------------------------------
// Sampler
// ---------------------------------------------------------------------

/// Sampling parameters, HF `GenerationConfig`-shaped.
///
/// Defaults are greedy (`temperature = 0`), mirroring HF's
/// `do_sample = false` default; use [`SamplerConfig::sampling`] for
/// stochastic decoding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerConfig {
    /// `0.0` = greedy argmax. Otherwise logits are divided by this
    /// before softmax. Must be finite and `>= 0`.
    pub temperature: f32,
    /// Keep only the `top_k` highest logits. `0` = disabled,
    /// `1` = greedy. (HF uses `0` for disabled too.)
    pub top_k: usize,
    /// Nucleus: keep the smallest set of highest-probability tokens
    /// whose cumulative probability reaches `top_p`, renormalize.
    /// `1.0` = disabled. Must be in `(0, 1]`.
    pub top_p: f32,
    /// HF repetition penalty: for tokens already in the history,
    /// positive logits are divided by the penalty, negative logits
    /// multiplied by it. `None` (or `1.0`) = disabled. Must be
    /// finite and `> 0`. Applied once per distinct history token,
    /// before temperature/top-k/top-p (HF processor order).
    pub repetition_penalty: Option<f32>,
    /// Stop token for [`generate`]/[`generate_batch`]. The sampler
    /// itself does not treat it specially.
    pub eos: Option<usize>,
    /// Seed for the per-`generate`-call [`SamplerRng`]. Same seed +
    /// same model/prompt/config = same output.
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        SamplerConfig::greedy()
    }
}

impl SamplerConfig {
    pub fn greedy() -> Self {
        SamplerConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: None,
            eos: None,
            seed: 0,
        }
    }

    pub fn sampling(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> Self {
        SamplerConfig {
            temperature,
            top_k,
            top_p,
            ..SamplerConfig::greedy()
        }
        .with_seed(seed)
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn with_eos(mut self, eos: Option<usize>) -> Self {
        self.eos = eos;
        self
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0 || self.top_k == 1
    }

    fn validate(&self) {
        assert!(
            self.temperature.is_finite() && self.temperature >= 0.0,
            "SamplerConfig: temperature {} must be finite and >= 0",
            self.temperature
        );
        assert!(
            self.top_p.is_finite() && self.top_p > 0.0 && self.top_p <= 1.0,
            "SamplerConfig: top_p {} must be in (0, 1]",
            self.top_p
        );
        if let Some(p) = self.repetition_penalty {
            assert!(
                p.is_finite() && p > 0.0,
                "SamplerConfig: repetition_penalty {p} must be finite and > 0"
            );
        }
    }
}

/// The exact probability distribution [`sample`] draws from, exposed
/// for testing/inspection: repetition penalty -> (greedy one-hot if
/// `temperature == 0` or `top_k == 1`) -> temperature scaling ->
/// top-k truncation -> softmax -> top-p nucleus -> renormalize.
/// Truncated tokens get exactly `0.0`; the vector sums to 1.
/// History tokens outside the vocab are ignored. Panics on empty
/// logits, NaN/`+inf` logits, all-`-inf` logits, or invalid config.
pub fn sampling_distribution(
    logits: &[f32],
    history: &[usize],
    cfg: &SamplerConfig,
) -> Vec<f32> {
    cfg.validate();
    assert!(!logits.is_empty(), "sampling_distribution: empty logits");
    assert!(
        logits.iter().all(|&x| !x.is_nan() && x != f32::INFINITY),
        "sampling_distribution: NaN/+inf logit"
    );
    let vocab = logits.len();
    let mut scores = logits.to_vec();
    if let Some(penalty) = cfg.repetition_penalty {
        if penalty != 1.0 {
            let mut seen = vec![false; vocab];
            for &tok in history {
                if tok < vocab {
                    seen[tok] = true;
                }
            }
            for (tok, &was_seen) in seen.iter().enumerate() {
                if was_seen {
                    // HF semantics: positive divided, negative
                    // multiplied (both move away from being picked
                    // when penalty > 1).
                    if scores[tok] > 0.0 {
                        scores[tok] /= penalty;
                    } else {
                        scores[tok] *= penalty;
                    }
                }
            }
        }
    }

    if cfg.is_greedy() {
        let best = argmax(&scores);
        assert!(
            scores[best] != f32::NEG_INFINITY,
            "sampling_distribution: all logits are -inf"
        );
        let mut probs = vec![0.0f32; vocab];
        probs[best] = 1.0;
        return probs;
    }

    for s in scores.iter_mut() {
        *s /= cfg.temperature;
    }

    // Top-k truncation (ties broken toward the lower token id, so the
    // kept set is deterministic and exactly k large).
    if cfg.top_k > 0 && cfg.top_k < vocab {
        let mut order: Vec<usize> = (0..vocab).collect();
        order.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap()
                .then(a.cmp(&b))
        });
        let mut keep = vec![false; vocab];
        for &tok in &order[..cfg.top_k] {
            keep[tok] = true;
        }
        for (tok, s) in scores.iter_mut().enumerate() {
            if !keep[tok] {
                *s = f32::NEG_INFINITY;
            }
        }
    }

    // Softmax over the kept set.
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(
        max != f32::NEG_INFINITY,
        "sampling_distribution: all logits are -inf"
    );
    let mut probs: Vec<f32> = scores
        .iter()
        .map(|&s| if s == f32::NEG_INFINITY { 0.0 } else { (s - max).exp() })
        .collect();
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() {
        *p /= sum;
    }

    // Top-p nucleus: smallest highest-probability set reaching top_p
    // (the token that crosses the threshold is kept), then
    // renormalize.
    if cfg.top_p < 1.0 {
        let mut order: Vec<usize> = (0..vocab).filter(|&t| probs[t] > 0.0).collect();
        order.sort_by(|&a, &b| {
            probs[b]
                .partial_cmp(&probs[a])
                .unwrap()
                .then(a.cmp(&b))
        });
        let mut keep = vec![false; vocab];
        let mut cumulative = 0.0f32;
        for &tok in &order {
            keep[tok] = true;
            cumulative += probs[tok];
            if cumulative >= cfg.top_p {
                break;
            }
        }
        let kept_sum: f32 = (0..vocab)
            .filter(|&t| keep[t])
            .map(|t| probs[t])
            .sum();
        for (tok, p) in probs.iter_mut().enumerate() {
            *p = if keep[tok] { *p / kept_sum } else { 0.0 };
        }
    }
    probs
}

fn argmax(xs: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..xs.len() {
        if xs[i] > xs[best] {
            best = i;
        }
    }
    best
}

/// Draw one token from [`sampling_distribution`]. Greedy configs
/// return the argmax **without advancing `rng`** (so toggling greedy
/// does not perturb a resumed sampling stream).
pub fn sample(
    logits: &[f32],
    history: &[usize],
    cfg: &SamplerConfig,
    rng: &mut SamplerRng,
) -> usize {
    let probs = sampling_distribution(logits, history, cfg);
    if cfg.is_greedy() {
        return argmax(&probs);
    }
    let u = rng.next_f32();
    let mut cumulative = 0.0f32;
    let mut last_nonzero = 0usize;
    for (tok, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = tok;
            cumulative += p;
            if u < cumulative {
                return tok;
            }
        }
    }
    // Float rounding: u fell past the accumulated sum.
    last_nonzero
}

// ---------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------

/// Generation parameters. Device and bf16 come from the model (see
/// module docs); there is deliberately no device/dtype field here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GenerateConfig {
    /// Maximum number of new tokens (EOS, if sampled, counts as one
    /// and ends generation early).
    pub max_new_tokens: usize,
    pub sampler: SamplerConfig,
    /// `true`: incremental decoding through [`MoreLFlashCache`]
    /// (prefill is token-by-token stepping; chunkwise prefill is not
    /// implemented). `false`: recompute the full sequence with
    /// `forward_ids` at every step — the reference path, kept for
    /// cross-checking; greedy results of the two paths agree.
    pub use_cache: bool,
    /// Fill token for finished rows in [`generate_batch`] after EOS.
    /// `None` = fill with the EOS token itself. Ignored by
    /// single-sequence [`generate`].
    pub pad_token_id: Option<usize>,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        GenerateConfig {
            max_new_tokens: 32,
            sampler: SamplerConfig::default(),
            use_cache: true,
            pad_token_id: None,
        }
    }
}

fn check_prompt(model: &MoreLFlash, prompt: &[usize]) {
    assert!(
        !prompt.is_empty(),
        "generate: prompt must contain at least one token (no BOS is assumed)"
    );
    let vocab = model.config().vocab;
    assert!(
        prompt.iter().all(|&t| t < vocab),
        "generate: prompt token out of vocab range {vocab}"
    );
}

/// Generate up to `cfg.max_new_tokens` new tokens after `prompt`,
/// returning **only the new tokens** (see module docs for EOS /
/// callback semantics). `on_token` is called with each generated
/// token as it is produced (streaming); return `false` to stop after
/// that token. Runs under `no_grad`; the model's training flag is
/// left untouched (no train/eval-dependent op exists in the model).
pub fn generate(
    model: &MoreLFlash,
    prompt: &[usize],
    cfg: &GenerateConfig,
    on_token: &mut dyn FnMut(usize) -> bool,
) -> Vec<usize> {
    check_prompt(model, prompt);
    let mut rng = SamplerRng::new(cfg.sampler.seed);
    let mut history: Vec<usize> = prompt.to_vec();
    let mut out: Vec<usize> = Vec::new();
    if cfg.max_new_tokens == 0 {
        return out;
    }
    no_grad(|| {
        // `next_logits` always holds the distribution for the token
        // after `history`.
        let mut cache = cfg.use_cache.then(|| {
            MoreLFlashCache::new(model.config(), 1, model.device())
        });
        let mut next_logits: Vec<f32> = match &mut cache {
            Some(cache) => model.prefill(prompt, cache).data(),
            None => last_position_logits(model, &history, 1),
        };
        loop {
            let tok = sample(&next_logits, &history, &cfg.sampler, &mut rng);
            out.push(tok);
            history.push(tok);
            let keep_going = on_token(tok);
            if !keep_going
                || cfg.sampler.eos == Some(tok)
                || out.len() >= cfg.max_new_tokens
            {
                break;
            }
            next_logits = match &mut cache {
                Some(cache) => model.forward_step(&[tok], cache).data(),
                None => last_position_logits(model, &history, 1),
            };
        }
    });
    out
}

/// [`generate`] without a streaming callback.
pub fn generate_simple(
    model: &MoreLFlash,
    prompt: &[usize],
    cfg: &GenerateConfig,
) -> Vec<usize> {
    generate(model, prompt, cfg, &mut |_| true)
}

/// HF-shaped variant: returns `prompt + new_tokens`.
pub fn generate_full(
    model: &MoreLFlash,
    prompt: &[usize],
    cfg: &GenerateConfig,
    on_token: &mut dyn FnMut(usize) -> bool,
) -> Vec<usize> {
    let mut full = prompt.to_vec();
    full.extend(generate(model, prompt, cfg, on_token));
    full
}

/// Logits of the last position for a `[batch, seq]` id block
/// (row-major), as `[batch * vocab]` host values. Reference
/// (no-cache) path only.
fn last_position_logits(model: &MoreLFlash, ids: &[usize], batch: usize) -> Vec<f32> {
    let seq = ids.len() / batch;
    let vocab = model.config().vocab;
    let logits = model.forward_ids(ids, batch, seq).data();
    let mut out = Vec::with_capacity(batch * vocab);
    for b in 0..batch {
        let start = (b * seq + (seq - 1)) * vocab;
        out.extend_from_slice(&logits[start..start + vocab]);
    }
    out
}

/// Batched generation. **All prompts must have equal length** (no
/// padding/attention-mask support yet — pad on the caller side with a
/// model that tolerates it, or generate rows separately). Each row
/// samples independently; row `i`'s RNG is seeded
/// `cfg.sampler.seed + i`, so row 0 matches single-sequence
/// [`generate`] with the same config.
///
/// Returns one `Vec` of new tokens per row, all of the same length:
/// generation runs until every row has emitted EOS or
/// `max_new_tokens` is reached. A row that emitted EOS keeps that EOS
/// and is filled for the remaining steps with `pad_token_id` (or the
/// EOS token itself when no pad is configured); the fill token is
/// still stepped through the cache / appended to the sequence to keep
/// rows aligned, but its logits are discarded. With no EOS configured
/// every row runs the full `max_new_tokens`.
pub fn generate_batch(
    model: &MoreLFlash,
    prompts: &[Vec<usize>],
    cfg: &GenerateConfig,
) -> Vec<Vec<usize>> {
    assert!(!prompts.is_empty(), "generate_batch: no prompts");
    let prompt_len = prompts[0].len();
    assert!(
        prompts.iter().all(|p| p.len() == prompt_len),
        "generate_batch: prompts must all have equal length (got lengths {:?})",
        prompts.iter().map(|p| p.len()).collect::<Vec<_>>()
    );
    for p in prompts {
        check_prompt(model, p);
    }
    let batch = prompts.len();
    let vocab = model.config().vocab;
    let fill = cfg.pad_token_id.or(cfg.sampler.eos).unwrap_or(0);
    assert!(fill < vocab, "generate_batch: pad/eos token {fill} out of vocab");
    let mut histories: Vec<Vec<usize>> = prompts.to_vec();
    let mut outs: Vec<Vec<usize>> = vec![Vec::new(); batch];
    let mut finished = vec![false; batch];
    let mut rngs: Vec<SamplerRng> = (0..batch)
        .map(|i| SamplerRng::new(cfg.sampler.seed.wrapping_add(i as u64)))
        .collect();
    if cfg.max_new_tokens == 0 {
        return outs;
    }
    no_grad(|| {
        let mut cache = cfg
            .use_cache
            .then(|| MoreLFlashCache::new(model.config(), batch, model.device()));
        let flat: Vec<usize> = prompts.iter().flatten().copied().collect();
        let mut next_logits: Vec<f32> = match &mut cache {
            Some(cache) => model.prefill(&flat, cache).data(),
            None => last_position_logits(model, &flat, batch),
        };
        for step in 0..cfg.max_new_tokens {
            let mut fed: Vec<usize> = Vec::with_capacity(batch);
            for row in 0..batch {
                let tok = if finished[row] {
                    fill
                } else {
                    let row_logits = &next_logits[row * vocab..(row + 1) * vocab];
                    let tok = sample(row_logits, &histories[row], &cfg.sampler, &mut rngs[row]);
                    if cfg.sampler.eos == Some(tok) {
                        finished[row] = true;
                    }
                    tok
                };
                outs[row].push(tok);
                histories[row].push(tok);
                fed.push(tok);
            }
            if finished.iter().all(|&f| f) || step + 1 >= cfg.max_new_tokens {
                break;
            }
            next_logits = match &mut cache {
                Some(cache) => model.forward_step(&fed, cache).data(),
                None => {
                    let flat: Vec<usize> =
                        histories.iter().flatten().copied().collect();
                    last_position_logits(model, &flat, batch)
                }
            };
        }
    });
    outs
}

// ---------------------------------------------------------------------
// Tokenizers
// ---------------------------------------------------------------------

/// Minimal tokenizer interface. The real SporePiece 32K BPE tokenizer
/// is **not** implemented in this crate yet (no merge table, no byte
/// fallback, no special-token handling); this trait is the hook it
/// will plug into. What exists today: [`ByteTokenizer`] (debug/demo)
/// and [`VocabFileTokenizer`] (longest-match over a plain vocab list).
pub trait Tokenizer {
    fn encode(&self, text: &str) -> Result<Vec<usize>>;
    fn decode(&self, ids: &[usize]) -> Result<String>;
    fn vocab_size(&self) -> usize;
}

/// UTF-8 bytes as token ids `0..=255`. **Does not match the 32K
/// SporePiece vocab** of the default model — it exists for demos and
/// debugging (and pairs with a `vocab = 256` config). Decoding
/// arbitrary generated ids usually yields invalid UTF-8 and errors;
/// use `String::from_utf8_lossy` on the raw bytes if you want a
/// lossy preview instead.
#[derive(Clone, Copy, Debug, Default)]
pub struct ByteTokenizer;

impl Tokenizer for ByteTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<usize>> {
        Ok(text.bytes().map(|b| b as usize).collect())
    }

    fn decode(&self, ids: &[usize]) -> Result<String> {
        let mut bytes = Vec::with_capacity(ids.len());
        for &id in ids {
            if id > 255 {
                return Err(Error::InvalidArgument(format!(
                    "ByteTokenizer::decode: id {id} > 255"
                )));
            }
            bytes.push(id as u8);
        }
        String::from_utf8(bytes).map_err(|e| {
            Error::InvalidArgument(format!("ByteTokenizer::decode: invalid UTF-8: {e}"))
        })
    }

    fn vocab_size(&self) -> usize {
        256
    }
}

/// Longest-match tokenizer over a plain vocab list: one token per
/// line in a text file (line *i* = token id *i*, taken verbatim
/// except a trailing `\r`; empty or duplicate tokens are rejected).
/// Encoding greedily takes the longest vocab entry matching at each
/// position and errors on text no entry covers (no unknown-token
/// fallback). This is **not BPE** — there are no merges — so it only
/// reproduces a real BPE encoding if the vocab already contains the
/// exact pieces and longest-match happens to agree. It is a stopgap
/// for small hand-written vocabs until SporePiece BPE lands behind
/// the [`Tokenizer`] trait.
pub struct VocabFileTokenizer {
    tokens: Vec<String>,
    /// Candidate token ids by first byte, longest first.
    by_first_byte: HashMap<u8, Vec<usize>>,
}

impl VocabFileTokenizer {
    pub fn from_tokens(tokens: Vec<String>) -> Result<Self> {
        if tokens.is_empty() {
            return Err(Error::InvalidArgument(
                "VocabFileTokenizer: empty vocab".into(),
            ));
        }
        let mut by_first_byte: HashMap<u8, Vec<usize>> = HashMap::new();
        let mut seen: HashMap<&str, usize> = HashMap::new();
        for (id, tok) in tokens.iter().enumerate() {
            if tok.is_empty() {
                return Err(Error::InvalidArgument(format!(
                    "VocabFileTokenizer: token {id} is empty"
                )));
            }
            if let Some(&prev) = seen.get(tok.as_str()) {
                return Err(Error::InvalidArgument(format!(
                    "VocabFileTokenizer: duplicate token {tok:?} at ids {prev} and {id}"
                )));
            }
            seen.insert(tok.as_str(), id);
            by_first_byte.entry(tok.as_bytes()[0]).or_default().push(id);
        }
        for ids in by_first_byte.values_mut() {
            ids.sort_by(|&a, &b| {
                tokens[b]
                    .len()
                    .cmp(&tokens[a].len())
                    .then(a.cmp(&b))
            });
        }
        Ok(VocabFileTokenizer {
            tokens,
            by_first_byte,
        })
    }

    /// Load the one-token-per-line format described above. A final
    /// trailing newline does not create an extra token.
    pub fn load(path: &std::path::Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            Error::Io(format!("VocabFileTokenizer::load {}: {e}", path.display()))
        })?;
        let tokens: Vec<String> = text
            .lines()
            .map(|line| line.strip_suffix('\r').unwrap_or(line).to_string())
            .collect();
        Self::from_tokens(tokens)
    }

    pub fn tokens(&self) -> &[String] {
        &self.tokens
    }
}

impl Tokenizer for VocabFileTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<usize>> {
        let bytes = text.as_bytes();
        let mut ids = Vec::new();
        let mut pos = 0usize;
        while pos < bytes.len() {
            let candidates = self.by_first_byte.get(&bytes[pos]);
            let matched = candidates.and_then(|ids| {
                ids.iter()
                    .copied()
                    .find(|&id| bytes[pos..].starts_with(self.tokens[id].as_bytes()))
            });
            match matched {
                Some(id) => {
                    ids.push(id);
                    pos += self.tokens[id].len();
                }
                None => {
                    return Err(Error::InvalidArgument(format!(
                        "VocabFileTokenizer::encode: no token matches at byte {pos} \
                         of {text:?} (no unknown-token fallback; this is longest-match, \
                         not SporePiece BPE)"
                    )));
                }
            }
        }
        Ok(ids)
    }

    fn decode(&self, ids: &[usize]) -> Result<String> {
        let mut out = String::new();
        for &id in ids {
            match self.tokens.get(id) {
                Some(tok) => out.push_str(tok),
                None => {
                    return Err(Error::InvalidArgument(format!(
                        "VocabFileTokenizer::decode: id {id} out of vocab {}",
                        self.tokens.len()
                    )));
                }
            }
        }
        Ok(out)
    }

    fn vocab_size(&self) -> usize {
        self.tokens.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::no_grad;

    fn tiny_model() -> MoreLFlash {
        MoreLFlash::new(MoreLFlashConfig::tiny())
    }

    /// Deterministic pseudo-random ids in vocab range.
    fn rand_ids(n: usize, vocab: usize, seed: u64) -> Vec<usize> {
        let mut rng = SamplerRng::new(seed);
        (0..n).map(|_| (rng.next_u64() % vocab as u64) as usize).collect()
    }

    /// Step-vs-full equivalence: every position's step logits against
    /// `forward_ids` at that position. Returns the max abs diff.
    fn step_vs_full_max_diff(config: MoreLFlashConfig, batch: usize, seq: usize) -> f32 {
        let model = MoreLFlash::new(config);
        let vocab = model.config().vocab;
        let ids = rand_ids(batch * seq, vocab, 1234);
        no_grad(|| {
            let full = model.forward_ids(&ids, batch, seq).data();
            let mut cache =
                MoreLFlashCache::new(model.config(), batch, Device::Cpu);
            let mut max_diff = 0.0f32;
            for t in 0..seq {
                let step_ids: Vec<usize> =
                    (0..batch).map(|b| ids[b * seq + t]).collect();
                let step = model.forward_step(&step_ids, &mut cache).data();
                assert_eq!(step.len(), batch * vocab);
                for b in 0..batch {
                    for v in 0..vocab {
                        let diff = (step[b * vocab + v]
                            - full[(b * seq + t) * vocab + v])
                            .abs();
                        max_diff = max_diff.max(diff);
                    }
                }
            }
            assert_eq!(cache.position(), seq);
            max_diff
        })
    }

    #[test]
    fn cache_step_matches_full_forward_across_chunks() {
        // tiny: chunk 4, seq 13 crosses three chunk boundaries and
        // ends in a tail chunk; batch 2.
        let diff = step_vs_full_max_diff(MoreLFlashConfig::tiny(), 2, 13);
        println!("hybrid step-vs-full max diff: {diff:e}");
        assert!(diff <= 1e-4, "max diff {diff:e} > 1e-4");
    }

    #[test]
    fn cache_step_matches_full_forward_pure_delta_and_pure_transformer() {
        let pure_delta = MoreLFlashConfig {
            layers: 3,
            transformer_every: 0,
            ..MoreLFlashConfig::tiny()
        };
        let diff = step_vs_full_max_diff(pure_delta, 2, 13);
        println!("pure-delta step-vs-full max diff: {diff:e}");
        assert!(diff <= 1e-4, "pure delta max diff {diff:e} > 1e-4");

        let pure_attn = MoreLFlashConfig {
            layers: 2,
            transformer_every: 1,
            ..MoreLFlashConfig::tiny()
        };
        let diff = step_vs_full_max_diff(pure_attn, 2, 13);
        println!("pure-transformer step-vs-full max diff: {diff:e}");
        assert!(diff <= 1e-4, "pure transformer max diff {diff:e} > 1e-4");
    }

    #[test]
    fn cache_reset_restores_fresh_state() {
        let model = tiny_model();
        no_grad(|| {
            let mut cache = MoreLFlashCache::new(model.config(), 1, Device::Cpu);
            for &id in &[3usize, 17, 42, 5] {
                model.forward_step(&[id], &mut cache);
            }
            assert_eq!(cache.position(), 4);
            cache.reset();
            assert_eq!(cache.position(), 0);
            let after_reset = model.forward_step(&[9], &mut cache).data();
            let mut fresh = MoreLFlashCache::new(model.config(), 1, Device::Cpu);
            let fresh_logits = model.forward_step(&[9], &mut fresh).data();
            assert_eq!(after_reset, fresh_logits);
            assert_eq!(cache.memory_bytes(), fresh.memory_bytes());
        });
    }

    #[test]
    fn cache_clone_is_independent() {
        let model = tiny_model();
        no_grad(|| {
            let mut cache = MoreLFlashCache::new(model.config(), 1, Device::Cpu);
            model.prefill(&[3, 17, 42], &mut cache);
            let mut cloned = cache.clone();
            assert_eq!(cloned.position(), 3);
            assert_eq!(cloned.memory_bytes(), cache.memory_bytes());
            // Step the original; the clone must not move.
            let orig_logits = model.forward_step(&[5], &mut cache).data();
            assert_eq!(cache.position(), 4);
            assert_eq!(cloned.position(), 3);
            // Stepping the clone with the same token reproduces the
            // original's logits exactly (state was intact)...
            let clone_logits = model.forward_step(&[5], &mut cloned).data();
            assert_eq!(orig_logits, clone_logits);
            // ...and diverging afterwards does not cross-contaminate:
            // each continuation matches a from-scratch prefill.
            let a = model.forward_step(&[8], &mut cache).data();
            let mut scratch = MoreLFlashCache::new(model.config(), 1, Device::Cpu);
            let a_ref = model.prefill(&[3, 17, 42, 5, 8], &mut scratch).data();
            assert_eq!(a, a_ref);
            let b = model.forward_step(&[9], &mut cloned).data();
            let mut scratch = MoreLFlashCache::new(model.config(), 1, Device::Cpu);
            let b_ref = model.prefill(&[3, 17, 42, 5, 9], &mut scratch).data();
            assert_eq!(b, b_ref);
        });
    }

    #[test]
    fn cache_memory_estimate_default_config() {
        let c = MoreLFlashConfig::default();
        let est = MoreLFlashCache::estimate_memory_bytes(&c, 1, 8192);
        // 10 delta layers x 16 heads x 64x64 f32 = 2.5 MiB constant.
        assert_eq!(est.delta_state_bytes, 10 * 16 * 64 * 64 * 4);
        assert_eq!(est.delta_state_bytes, 2_621_440);
        // Tap history: 10 x 2 x 1024 f32.
        assert_eq!(est.delta_tap_bytes, 81_920);
        // KV: 10 attn layers x 2 x 1024 f32 = 80 KiB per token.
        assert_eq!(est.kv_bytes_per_token, 81_920);
        assert_eq!(est.kv_bytes, 81_920 * 8192);
        assert_eq!(
            est.total_bytes,
            est.delta_state_bytes + est.delta_tap_bytes + est.kv_bytes
        );
        // Pure delta: no KV growth at any length.
        let pure = MoreLFlashConfig {
            transformer_every: 0,
            ..MoreLFlashConfig::default()
        };
        let est = MoreLFlashCache::estimate_memory_bytes(&pure, 1, 1_000_000);
        assert_eq!(est.kv_bytes, 0);
        assert_eq!(est.kv_bytes_per_token, 0);
        // Live cache agrees with the estimate at its position.
        let model = tiny_model();
        let mut cache = MoreLFlashCache::new(model.config(), 2, Device::Cpu);
        no_grad(|| {
            model.prefill(&[1, 2, 3, 4, 5, 6], &mut cache); // batch2 seq3
        });
        let est = MoreLFlashCache::estimate_memory_bytes(model.config(), 2, 3);
        assert_eq!(cache.memory_bytes(), est.total_bytes);
    }

    #[test]
    fn sampler_distribution_topk_topp_truncation() {
        let logits = [3.0f32, 2.0, 1.0, 0.0, -1.0];
        // Top-k = 2: only tokens 0,1 survive, probs sum to 1.
        let cfg = SamplerConfig::sampling(1.0, 2, 1.0, 0);
        let probs = sampling_distribution(&logits, &[], &cfg);
        assert!(probs[2..].iter().all(|&p| p == 0.0), "{probs:?}");
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(probs[0] > probs[1] && probs[1] > 0.0);
        // Top-p: softmax of [3,2,1,0,-1] ~ [0.64,0.23,0.09,...];
        // nucleus 0.7 keeps {0,1} (0.64 < 0.7 <= 0.64+0.23).
        let cfg = SamplerConfig::sampling(1.0, 0, 0.7, 0);
        let probs = sampling_distribution(&logits, &[], &cfg);
        assert!(probs[0] > 0.0 && probs[1] > 0.0, "{probs:?}");
        assert!(probs[2..].iter().all(|&p| p == 0.0), "{probs:?}");
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        // Renormalized ratio preserved: p0/p1 = e^(3-2) = e.
        assert!((probs[0] / probs[1] - std::f32::consts::E).abs() < 1e-5);
        // Temperature flattens: hotter -> closer to uniform.
        let hot = sampling_distribution(
            &logits,
            &[],
            &SamplerConfig::sampling(10.0, 0, 1.0, 0),
        );
        let cold = sampling_distribution(
            &logits,
            &[],
            &SamplerConfig::sampling(0.5, 0, 1.0, 0),
        );
        assert!(hot[0] < cold[0] && hot[0] > 0.2);
    }

    #[test]
    fn sampler_greedy_and_seed_reproducibility() {
        let logits = [0.1f32, 2.0, 1.0, -3.0];
        // Greedy: argmax, RNG untouched.
        let mut rng = SamplerRng::new(42);
        let before = rng.state();
        assert_eq!(sample(&logits, &[], &SamplerConfig::greedy(), &mut rng), 1);
        assert_eq!(rng.state(), before);
        // top_k = 1 is greedy even with temperature set.
        let cfg = SamplerConfig::sampling(0.8, 1, 0.9, 0);
        assert_eq!(sample(&logits, &[], &cfg, &mut rng), 1);
        // Same seed -> same stream; state export/resume continues it.
        let cfg = SamplerConfig::sampling(1.0, 0, 1.0, 0);
        let draw = |rng: &mut SamplerRng| -> Vec<usize> {
            (0..16).map(|_| sample(&logits, &[], &cfg, rng)).collect()
        };
        let mut a = SamplerRng::new(7);
        let seq_a = draw(&mut a);
        let mut b = SamplerRng::new(7);
        assert_eq!(seq_a, draw(&mut b));
        let mut c = SamplerRng::new(7);
        let head: Vec<usize> = (0..6).map(|_| sample(&logits, &[], &cfg, &mut c)).collect();
        let mut resumed = SamplerRng::from_state(c.state());
        let tail: Vec<usize> =
            (0..10).map(|_| sample(&logits, &[], &cfg, &mut resumed)).collect();
        assert_eq!([head, tail].concat(), seq_a);
        // Sampling actually explores (not stuck on argmax).
        assert!(seq_a.iter().any(|&t| t != 1), "{seq_a:?}");
    }

    #[test]
    fn sampler_repetition_penalty_hf_semantics() {
        // Positive logit divided, negative multiplied.
        let logits = [4.0f32, 1.0, -2.0];
        let mut cfg = SamplerConfig::sampling(1.0, 0, 1.0, 0);
        cfg.repetition_penalty = Some(2.0);
        let penalized = sampling_distribution(&logits, &[0, 2], &cfg);
        // Equivalent to plain softmax of [2.0, 1.0, -4.0].
        let reference = sampling_distribution(
            &[2.0, 1.0, -4.0],
            &[],
            &SamplerConfig::sampling(1.0, 0, 1.0, 0),
        );
        for (p, r) in penalized.iter().zip(&reference) {
            assert!((p - r).abs() < 1e-6, "{penalized:?} vs {reference:?}");
        }
        // Greedy + penalty can dethrone a repeated token.
        let mut greedy = SamplerConfig::greedy();
        greedy.repetition_penalty = Some(10.0);
        let mut rng = SamplerRng::new(0);
        assert_eq!(sample(&logits, &[0], &greedy, &mut rng), 1);
        assert_eq!(sample(&logits, &[], &greedy, &mut rng), 0);
    }

    #[test]
    fn generate_greedy_reproducible_eos_and_callback_stop() {
        let model = tiny_model();
        let cfg = GenerateConfig {
            max_new_tokens: 12,
            ..GenerateConfig::default()
        };
        let a = generate_simple(&model, &[3, 17, 42], &cfg);
        let b = generate_simple(&model, &[3, 17, 42], &cfg);
        assert_eq!(a.len(), 12);
        assert_eq!(a, b);
        // EOS = first greedy token: output is exactly [eos], included.
        let mut cfg_eos = cfg;
        cfg_eos.sampler.eos = Some(a[0]);
        let stopped = generate_simple(&model, &[3, 17, 42], &cfg_eos);
        assert_eq!(stopped, vec![a[0]]);
        // Callback returning false after 2 tokens stops there, and
        // the streamed tokens match the returned ones.
        let mut streamed = Vec::new();
        let out = generate(&model, &[3, 17, 42], &cfg, &mut |tok| {
            streamed.push(tok);
            streamed.len() < 2
        });
        assert_eq!(out.len(), 2);
        assert_eq!(out, streamed);
        assert_eq!(out, a[..2]);
        // Sampling with a fixed seed reproduces too.
        let cfg_sample = GenerateConfig {
            max_new_tokens: 16,
            sampler: SamplerConfig::sampling(0.9, 10, 0.95, 123),
            ..GenerateConfig::default()
        };
        assert_eq!(
            generate_simple(&model, &[3, 17, 42], &cfg_sample),
            generate_simple(&model, &[3, 17, 42], &cfg_sample)
        );
        // generate_full prepends the prompt.
        let full = generate_full(&model, &[3, 17, 42], &cfg, &mut |_| true);
        assert_eq!(&full[..3], &[3, 17, 42]);
        assert_eq!(&full[3..], &a[..]);
    }

    #[test]
    fn generate_cache_and_no_cache_greedy_agree() {
        let model = tiny_model();
        let prompt = [3usize, 17, 42, 5, 60];
        let cached = GenerateConfig {
            max_new_tokens: 20,
            use_cache: true,
            ..GenerateConfig::default()
        };
        let recomputed = GenerateConfig {
            use_cache: false,
            ..cached
        };
        assert_eq!(
            generate_simple(&model, &prompt, &cached),
            generate_simple(&model, &prompt, &recomputed)
        );
    }

    #[test]
    fn generate_batch_shapes_fill_and_row0_matches_single() {
        let model = tiny_model();
        let prompts = vec![vec![3, 17, 42], vec![1, 2, 3], vec![60, 61, 62]];
        let cfg = GenerateConfig {
            max_new_tokens: 8,
            ..GenerateConfig::default()
        };
        let outs = generate_batch(&model, &prompts, &cfg);
        assert_eq!(outs.len(), 3);
        assert!(outs.iter().all(|row| row.len() == 8), "{outs:?}");
        assert_eq!(outs[0], generate_simple(&model, &prompts[0], &cfg));
        // No-cache batch agrees greedily.
        let cfg_nc = GenerateConfig {
            use_cache: false,
            ..cfg
        };
        assert_eq!(generate_batch(&model, &prompts, &cfg_nc), outs);
        // EOS fill: set EOS to row 0's first token and pad to 63;
        // row 0 is [eos, 63, 63, ...] while other rows keep going
        // (unless they also hit EOS, after which they fill too).
        let eos = outs[0][0];
        let mut cfg_fill = cfg;
        cfg_fill.sampler.eos = Some(eos);
        cfg_fill.pad_token_id = Some(63);
        let filled = generate_batch(&model, &prompts, &cfg_fill);
        assert_eq!(filled[0][0], eos);
        assert!(
            filled[0][1..].iter().all(|&t| t == 63),
            "{:?}",
            filled[0]
        );
        for row in &filled {
            if let Some(pos) = row.iter().position(|&t| t == eos) {
                assert!(
                    row[pos + 1..].iter().all(|&t| t == 63),
                    "row not pad-filled after EOS: {row:?}"
                );
            }
        }
    }

    #[test]
    fn byte_tokenizer_roundtrip() {
        let tok = ByteTokenizer;
        assert_eq!(tok.vocab_size(), 256);
        let text = "MoreL 墨理AI — delta!";
        let ids = tok.encode(text).unwrap();
        assert_eq!(ids.len(), text.len());
        assert_eq!(tok.decode(&ids).unwrap(), text);
        assert!(tok.decode(&[256]).is_err());
        assert!(tok.decode(&[0xFF, 0xFE]).is_err()); // invalid UTF-8
    }

    #[test]
    fn vocab_file_tokenizer_longest_match() {
        let tok = VocabFileTokenizer::from_tokens(vec![
            "a".into(),
            "ab".into(),
            "abc".into(),
            " ".into(),
            "墨".into(),
            "墨理".into(),
        ])
        .unwrap();
        assert_eq!(tok.vocab_size(), 6);
        // Longest match wins at each position.
        assert_eq!(tok.encode("abcab a").unwrap(), vec![2, 1, 3, 0]);
        assert_eq!(tok.encode("墨理墨").unwrap(), vec![5, 4]);
        assert_eq!(tok.decode(&[2, 1, 3, 0]).unwrap(), "abcab a");
        // No coverage -> explicit error, no silent unknown token.
        assert!(tok.encode("abx").is_err());
        assert!(tok.decode(&[6]).is_err());
        // Duplicate / empty tokens rejected at construction.
        assert!(VocabFileTokenizer::from_tokens(vec!["a".into(), "a".into()]).is_err());
        assert!(VocabFileTokenizer::from_tokens(vec!["".into()]).is_err());
    }
}
