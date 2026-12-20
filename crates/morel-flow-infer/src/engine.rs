//! Inference engine: a quantized model plus a thread pool, and
//! per-sequence [`Session`]s that step it token by token.
//!
//! The single-step math is exactly the main crate's
//! `MoreLFlash::forward_step` (see `src/models.rs` in morel-flow):
//!
//! - MoreL layer: `h = rmsnorm(x)`; `q,k = tanh(Wqkv h)`, `v` raw;
//!   `beta = sigmoid(ww·h + 2) * beta_scale`;
//!   `alpha_h = alpha_floor + (0.999 - alpha_floor) *
//!   sigmoid(walpha_h·h + 5)`; per head with `u = normalize(k)`:
//!   `S = alpha*S`, `e = (v - u@S)/1.0001`, `S += beta*uᵀe`,
//!   `mem = q@S`; `local = taps0*v + taps1*v_prev1 + taps2*v_prev2`
//!   (history then shifts); `r = x + Wo(local + mem)`;
//!   `u2 = rmsnorm(r)`; `out = r + sigmoid(wg·u2) *
//!   ffn_down(silu_mul(ffn_gate_up u2))`.
//! - Transformer layer: `h = rmsnorm(x)`; RoPE (even/odd pairing,
//!   freq `10000^(-2i/dh)`, angle offset by absolute position) on
//!   q/k; k/v appended to the KV cache; attention with scale
//!   `1/sqrt(dh)` over the whole cache; `r = x + Wo(attn)`;
//!   `out = r + ffn_down(silu(ffn_gate u) * ffn_up u)`,
//!   `u = rmsnorm(r)`.
//! - Logits: `emb @ rmsnorm(x, last.w)` (tied head). RMSNorm eps
//!   is 1e-5 throughout.
//!
//! With f32 weights the engine's logits match the main crate's
//! cached stepping to rounding error (pinned by tests at 1e-4);
//! quantization and int8 KV are the only intentional deviations,
//! and their error is measured in the tests too.
//!
//! Sessions preallocate every scratch buffer once and reuse it for
//! the life of the session: decode does not allocate per token
//! except the returned logits vector. The only state that grows
//! with sequence length is the Transformer layers' KV cache (the
//! delta state is constant-size), which [`Session::cache_bytes`]
//! reports exactly. Prefill processes the prompt in chunks of
//! [`PREFILL_CHUNK`] tokens, batching the projection matmuls while
//! still stepping the recurrence/KV appends token by token inside
//! each chunk, so causality and state updates are identical to
//! stepping.

use std::path::Path;
use std::time::Instant;

use morel_flow::inference::{sample, SamplerConfig, SamplerRng};
use morel_flow::models::{MoreLFlash, MoreLFlashConfig};
use morel_flow::{Error, Result, Tensor};

use crate::model::{LayerWeights, Linear, QuantConfig, QuantizedModel};
use crate::quant::ActScratch;
use crate::pool::ThreadPool;

/// Prompt tokens per prefill chunk (projection matmuls are batched
/// over the chunk; state updates stay sequential within it).
pub(crate) const PREFILL_CHUNK: usize = 128;

const RMS_EPS: f32 = 1e-5;

/// Engine construction settings.
#[derive(Clone, Copy, Debug)]
pub struct EngineConfig {
    /// Worker threads for large matvecs/matmuls. Clamped to >= 1;
    /// 1 runs everything on the calling thread.
    pub threads: usize,
    pub quant: QuantConfig,
    /// Store the KV cache as int8 with one scale per (token, head)
    /// for K and V separately (~4x smaller KV, small attention
    /// error; measured in tests). Delta state stays f32 either way.
    pub kv_int8: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            threads: 4,
            quant: QuantConfig::default(),
            kv_int8: false,
        }
    }
}

/// One generation request.
#[derive(Clone, Copy, Debug)]
pub struct GenerateOptions {
    pub max_new_tokens: usize,
    pub sampler: SamplerConfig,
    /// Enable speculative decoding (n-gram drafting, or the draft
    /// engine passed to [`Engine::generate_with_draft`]). Greedy
    /// output is token-identical with speculation on or off;
    /// sampling uses rejection sampling and keeps the target
    /// distribution exact (see `crate::speculative`).
    pub speculative: bool,
    /// Initial draft length when speculative; adapted up/down at
    /// runtime within [1, 16] based on acceptance.
    pub draft_len: usize,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        GenerateOptions {
            max_new_tokens: 32,
            sampler: SamplerConfig::default(),
            speculative: false,
            draft_len: 4,
        }
    }
}

/// Measured facts about one generation. `prefill_ms` covers prompt
/// processing (including a draft engine's prefill when speculative
/// with a draft), `decode_ms` everything after it. The draft
/// counters are zero when speculation is off.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub proposed_draft_tokens: usize,
    pub accepted_draft_tokens: usize,
    pub verify_steps: usize,
}

impl GenerateStats {
    /// Accepted / proposed draft tokens, 0 when nothing proposed.
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed_draft_tokens == 0 {
            0.0
        } else {
            self.accepted_draft_tokens as f64 / self.proposed_draft_tokens as f64
        }
    }

    /// Generated tokens per decode second, 0 when unmeasured.
    pub fn decode_tok_per_sec(&self) -> f64 {
        if self.decode_ms <= 0.0 {
            0.0
        } else {
            self.generated_tokens as f64 / (self.decode_ms / 1000.0)
        }
    }
}

/// Generation result: only the newly generated tokens (prompt not
/// included; an EOS token, if sampled, is included and ends
/// generation, mirroring the main crate).
#[derive(Clone, Debug)]
pub struct GenerateOutput {
    pub tokens: Vec<usize>,
    pub stats: GenerateStats,
}

/// A quantized model ready to run, plus its thread pool. Cheap to
/// share by reference; each sequence gets its own [`Session`].
pub struct Engine {
    pub(crate) model: QuantizedModel,
    pub(crate) pool: ThreadPool,
    pub(crate) kv_int8: bool,
}

impl Engine {
    pub(crate) fn new(model: QuantizedModel, threads: usize, kv_int8: bool) -> Self {
        Engine {
            model,
            pool: ThreadPool::new(threads.max(1)),
            kv_int8,
        }
    }

    pub fn from_model(model: &MoreLFlash, cfg: EngineConfig) -> Result<Self> {
        Ok(Self::new(
            QuantizedModel::from_model(model, &cfg.quant)?,
            cfg.threads,
            cfg.kv_int8,
        ))
    }

    pub fn from_state_dict(
        state: &[(String, Tensor)],
        config: MoreLFlashConfig,
        cfg: EngineConfig,
    ) -> Result<Self> {
        Ok(Self::new(
            QuantizedModel::from_state_dict(state, config, &cfg.quant)?,
            cfg.threads,
            cfg.kv_int8,
        ))
    }

    /// Load a main-crate MFSD state-dict file and quantize it per
    /// `cfg` (the config must be supplied: MFSD stores tensors
    /// only, like the main crate's format).
    pub fn load_mfsd(path: &Path, config: MoreLFlashConfig, cfg: EngineConfig) -> Result<Self> {
        let state = morel_flow::nn::load_state_dict_file(path)?;
        Self::from_state_dict(&state, config, cfg)
    }

    /// Load an MFQI quantized model file (config and quantization
    /// come from the file). KV cache is f32; build via
    /// [`Engine::from_state_dict`] if int8 KV is wanted with a
    /// quantized checkpoint, or note the limitation.
    pub fn load_quantized(path: &Path, threads: usize) -> Result<Self> {
        let engine = Self::new(QuantizedModel::load_quantized(path)?, threads, false);
        morel_flow::log_info!(
            "morel_flow_infer::engine",
            "loaded quantized model",
            path = path.display(),
            weight_bytes = engine.model.weight_bytes(),
            threads = threads
        );
        Ok(engine)
    }

    pub fn save_quantized(&self, path: &Path) -> Result<()> {
        self.model.save_quantized(path)?;
        morel_flow::log_info!(
            "morel_flow_infer::engine",
            "saved quantized model",
            path = path.display(),
            weight_bytes = self.model.weight_bytes()
        );
        Ok(())
    }

    pub fn config(&self) -> &MoreLFlashConfig {
        self.model.config()
    }

    /// Resident memory estimate, with this exact accounting:
    /// weight bytes ([`QuantizedModel::weight_bytes`]) + one
    /// session's constant state (delta states and tap histories)
    /// + one session's scratch buffers (single-step and prefill,
    /// at their allocated sizes). Excludes KV-cache growth (see
    /// [`Session::cache_bytes`], linear in sequence length for
    /// Transformer layers), thread stacks, and allocator overhead.
    pub fn memory_bytes(&self) -> usize {
        let c = self.config();
        let (d, ffn, dh) = (c.d, c.ffn, c.head_dim());
        let delta_layers = (0..c.layers).filter(|&i| !c.is_transformer_layer(i)).count();
        let state = delta_layers * (c.heads * dh * dh + 2 * d) * 4;
        // Single-step scratch (see Scratch::new): 10 d-vectors +
        // qkv(3d) + gu(2*ffn) + hidden(ffn) + alpha + e(dh) +
        // logits(vocab) + rope tables(dh), plus VNNI activation
        // scratch sized by the widest GEMV input (ffn int8 values
        // + per-group scales/sums at group >= 1 worst case is
        // bounded by the ffn term used here).
        let step = (13 * d + 3 * ffn + c.heads + c.vocab + 2 * dh) * 4 + 2 * ffn;
        // Prefill scratch (see PrefillScratch::new), chunk-sized:
        // 8 d-rows + qkv(3d) + gu(2*ffn) + hidden(ffn) + small +
        // rope tables(dh) per chunk token.
        let chunk = PREFILL_CHUNK;
        let prefill = chunk * (11 * d + 3 * ffn + c.heads.max(2) + dh) * 4;
        self.model.weight_bytes() + state + step + prefill
    }

    /// A fresh decoding session (zero state, position 0).
    pub fn session(&self) -> Session<'_> {
        Session::new(self)
    }

    /// Generate up to `opts.max_new_tokens` tokens after `prompt`.
    /// `on_token` is called with each generated token as it is
    /// committed; returning `false` stops after that token (it
    /// stays in the output). With `opts.speculative` set, drafting
    /// is n-gram based; use [`Engine::generate_with_draft`] for a
    /// draft model. An empty prompt or an out-of-vocab prompt token
    /// is an `Err`; `max_new_tokens == 0` returns empty output
    /// without running the model.
    pub fn generate(
        &self,
        prompt: &[usize],
        opts: &GenerateOptions,
        on_token: &mut dyn FnMut(usize) -> bool,
    ) -> Result<GenerateOutput> {
        self.generate_with_draft(prompt, opts, None, on_token)
    }

    /// [`Engine::generate`] with an optional draft engine for
    /// speculative decoding. The draft is only used when
    /// `opts.speculative` is set; its vocab must match this
    /// engine's (a smaller/faster config with the same vocab is
    /// the intended shape). Without a draft, speculation falls
    /// back to n-gram/prompt-lookup drafting.
    pub fn generate_with_draft(
        &self,
        prompt: &[usize],
        opts: &GenerateOptions,
        draft: Option<&Engine>,
        on_token: &mut dyn FnMut(usize) -> bool,
    ) -> Result<GenerateOutput> {
        validate_prompt(prompt, self.config().vocab)?;
        validate_sampler(&opts.sampler)?;
        if opts.max_new_tokens == 0 {
            return Ok(GenerateOutput {
                tokens: Vec::new(),
                stats: GenerateStats {
                    prompt_tokens: prompt.len(),
                    ..GenerateStats::default()
                },
            });
        }
        let output = if opts.speculative {
            crate::speculative::generate_speculative(self, draft, prompt, opts, on_token)?
        } else {
            self.generate_plain(prompt, opts, on_token)?
        };
        log_generate_stats(&output.stats, opts.speculative);
        Ok(output)
    }

    fn generate_plain(
        &self,
        prompt: &[usize],
        opts: &GenerateOptions,
        on_token: &mut dyn FnMut(usize) -> bool,
    ) -> Result<GenerateOutput> {
        let mut session = self.session();
        session.reserve_kv(prompt.len() + opts.max_new_tokens);
        let t0 = Instant::now();
        session.prefill_in_place(prompt)?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let mut rng = SamplerRng::new(opts.sampler.seed);
        let mut history: Vec<usize> = prompt.to_vec();
        // Seen-set for the greedy repetition-penalty fast path,
        // maintained incrementally (sample() rebuilds it and
        // materializes a full-vocab probability vector per token).
        let greedy = opts.sampler.is_greedy();
        let mut seen = vec![false; self.config().vocab];
        if greedy && opts.sampler.repetition_penalty.is_some() {
            for &tok in prompt {
                seen[tok] = true;
            }
        }
        let mut out: Vec<usize> = Vec::with_capacity(opts.max_new_tokens);
        loop {
            let tok = if greedy {
                match greedy_argmax(
                    session.logits(),
                    &seen,
                    opts.sampler.repetition_penalty,
                ) {
                    Some(tok) => tok,
                    // NaN / all -inf logits: defer to sample(),
                    // which asserts with the main crate's message.
                    None => sample(session.logits(), &history, &opts.sampler, &mut rng),
                }
            } else {
                sample(session.logits(), &history, &opts.sampler, &mut rng)
            };
            out.push(tok);
            history.push(tok);
            if tok < seen.len() {
                seen[tok] = true;
            }
            morel_flow::log_debug!(
                "morel_flow_infer::engine",
                "generated token",
                token = tok,
                index = out.len()
            );
            let keep_going = on_token(tok);
            if !keep_going || opts.sampler.eos == Some(tok) || out.len() >= opts.max_new_tokens {
                break;
            }
            session.step_in_place(tok)?;
        }
        Ok(GenerateOutput {
            stats: GenerateStats {
                prompt_tokens: prompt.len(),
                generated_tokens: out.len(),
                prefill_ms,
                decode_ms: t1.elapsed().as_secs_f64() * 1000.0,
                ..GenerateStats::default()
            },
            tokens: out,
        })
    }
}

/// Streaming greedy argmax with HF repetition-penalty semantics,
/// exactly matching `sample()` on a greedy config (first maximum
/// wins ties; positive scores divided by the penalty, negative
/// multiplied) without materializing scores/probabilities over
/// the vocabulary. Returns `None` on NaN or all-`-inf` logits so
/// the caller can defer to `sample()`'s assertions. `seen` is
/// only consulted when `penalty` is `Some`.
fn greedy_argmax(logits: &[f32], seen: &[bool], penalty: Option<f32>) -> Option<usize> {
    let mut best = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &logit) in logits.iter().enumerate() {
        if logit.is_nan() {
            return None;
        }
        let val = match penalty {
            Some(p) if seen.get(i) == Some(&true) => {
                if logit > 0.0 {
                    logit / p
                } else {
                    logit * p
                }
            }
            _ => logit,
        };
        if val > best_val {
            best_val = val;
            best = i;
        }
    }
    if best_val == f32::NEG_INFINITY {
        None
    } else {
        Some(best)
    }
}

pub(crate) fn validate_prompt(prompt: &[usize], vocab: usize) -> Result<()> {
    if prompt.is_empty() {
        return Err(Error::InvalidArgument(
            "generate: prompt must contain at least one token (no BOS is assumed)".into(),
        ));
    }
    if let Some(&tok) = prompt.iter().find(|&&t| t >= vocab) {
        return Err(Error::InvalidArgument(format!(
            "generate: prompt token {tok} out of vocab range {vocab}"
        )));
    }
    Ok(())
}

/// The main crate's sampler asserts on invalid configs; validate
/// here so generation returns `Err` instead of panicking.
pub(crate) fn validate_sampler(cfg: &SamplerConfig) -> Result<()> {
    if !cfg.temperature.is_finite() || cfg.temperature < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "SamplerConfig: temperature {} must be finite and >= 0",
            cfg.temperature
        )));
    }
    if !cfg.top_p.is_finite() || cfg.top_p <= 0.0 || cfg.top_p > 1.0 {
        return Err(Error::InvalidArgument(format!(
            "SamplerConfig: top_p {} must be in (0, 1]",
            cfg.top_p
        )));
    }
    if let Some(p) = cfg.repetition_penalty {
        if !p.is_finite() || p <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "SamplerConfig: repetition_penalty {p} must be finite and > 0"
            )));
        }
    }
    Ok(())
}

/// One structured summary line per generation (never per token at
/// info level; per-token lines are debug). Level filtering happens
/// inside the log macros before formatting.
pub(crate) fn log_generate_stats(stats: &GenerateStats, speculative: bool) {
    morel_flow::log_info!(
        "morel_flow_infer::engine",
        "generate finished",
        prompt_tokens = stats.prompt_tokens,
        generated_tokens = stats.generated_tokens,
        prefill_ms = stats.prefill_ms,
        decode_ms = stats.decode_ms,
        decode_tok_per_sec = stats.decode_tok_per_sec(),
        speculative = speculative,
        proposed_draft_tokens = stats.proposed_draft_tokens,
        accepted_draft_tokens = stats.accepted_draft_tokens,
        acceptance_rate = stats.acceptance_rate(),
        verify_steps = stats.verify_steps
    );
}

// ---------------------------------------------------------------------
// Small math helpers (exact f32; the main crate's polynomial
// approximations differ by ~1e-7 relative, far inside tolerance)
// ---------------------------------------------------------------------

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Cached AVX512F detection for the serial-section kernels.
/// (The GEMV kernels in `quant` do their own dispatch.)
fn has_avx512() -> bool {
    #[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
    {
        use std::sync::OnceLock;
        static HAS: OnceLock<bool> = OnceLock::new();
        *HAS.get_or_init(|| std::is_x86_feature_detected!("avx512f"))
    }
    #[cfg(not(all(target_arch = "x86_64", morel_flow_avx512_stable)))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Dot product. AVX512/AVX2+FMA where available (reassociation vs
/// the scalar order is fp-rounding only, well inside the engine's
/// 1e-4 logits tolerance vs the main crate), scalar elsewhere.
/// The serial sections (delta state, attention, gates, norms) run
/// on one thread while pool workers idle, so their vectorization
/// directly cuts decode latency.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
    {
        if has_avx512() {
            // SAFETY: detected avx512f above.
            return unsafe { dot_avx512(a, b) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: detected avx2+fma above.
            return unsafe { dot_avx2(a, b) };
        }
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
#[target_feature(enable = "avx512f,fma")]
unsafe fn dot_avx512(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        acc0 = _mm512_fmadd_ps(
            _mm512_loadu_ps(a.as_ptr().add(i)),
            _mm512_loadu_ps(b.as_ptr().add(i)),
            acc0,
        );
        acc1 = _mm512_fmadd_ps(
            _mm512_loadu_ps(a.as_ptr().add(i + 16)),
            _mm512_loadu_ps(b.as_ptr().add(i + 16)),
            acc1,
        );
        i += 32;
    }
    if i + 16 <= n {
        acc0 = _mm512_fmadd_ps(
            _mm512_loadu_ps(a.as_ptr().add(i)),
            _mm512_loadu_ps(b.as_ptr().add(i)),
            acc0,
        );
        i += 16;
    }
    let acc = _mm512_add_ps(acc0, acc1);
    let s256 = _mm256_add_ps(
        _mm512_castps512_ps256(acc),
        _mm512_extractf32x8_ps::<1>(acc),
    );
    let s128 = _mm_add_ps(
        _mm256_castps256_ps128(s256),
        _mm256_extractf128_ps::<1>(s256),
    );
    let s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    let mut total = _mm_cvtss_f32(_mm_add_ss(s128, _mm_shuffle_ps::<1>(s128, s128)));
    while i < n {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i)),
            _mm256_loadu_ps(b.as_ptr().add(i)),
            acc0,
        );
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i + 8)),
            _mm256_loadu_ps(b.as_ptr().add(i + 8)),
            acc1,
        );
        i += 16;
    }
    if i + 8 <= n {
        acc0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i)),
            _mm256_loadu_ps(b.as_ptr().add(i)),
            acc0,
        );
        i += 8;
    }
    let s = _mm256_add_ps(acc0, acc1);
    let s128 = _mm_add_ps(
        _mm256_castps256_ps128(s),
        _mm256_extractf128_ps::<1>(s),
    );
    let s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    let mut total = _mm_cvtss_f32(_mm_add_ss(s128, _mm_shuffle_ps::<1>(s128, s128)));
    while i < n {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

/// `dst += alpha * src` (delta-state write, attention accumulate).
#[inline]
fn axpy(dst: &mut [f32], alpha: f32, src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
    {
        if has_avx512() {
            // SAFETY: detected avx512f above.
            unsafe { axpy_avx512(dst, alpha, src) };
            return;
        }
    }
    for (d, &v) in dst.iter_mut().zip(src) {
        *d += alpha * v;
    }
}

#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
#[target_feature(enable = "avx512f,fma")]
unsafe fn axpy_avx512(dst: &mut [f32], alpha: f32, src: &[f32]) {
    let n = dst.len();
    let av = _mm512_set1_ps(alpha);
    let mut i = 0usize;
    while i + 16 <= n {
        let d = _mm512_loadu_ps(dst.as_ptr().add(i));
        let v = _mm512_fmadd_ps(av, _mm512_loadu_ps(src.as_ptr().add(i)), d);
        _mm512_storeu_ps(dst.as_mut_ptr().add(i), v);
        i += 16;
    }
    while i < n {
        dst[i] += alpha * src[i];
        i += 1;
    }
}

/// `dst *= alpha` (delta decay, attention rescale).
#[inline]
fn scale_in_place(dst: &mut [f32], alpha: f32) {
    #[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
    {
        if has_avx512() {
            // SAFETY: detected avx512f above.
            unsafe {
                let av = _mm512_set1_ps(alpha);
                let n = dst.len();
                let mut i = 0usize;
                while i + 16 <= n {
                    let v = _mm512_mul_ps(_mm512_loadu_ps(dst.as_ptr().add(i)), av);
                    _mm512_storeu_ps(dst.as_mut_ptr().add(i), v);
                    i += 16;
                }
                while i < n {
                    dst[i] *= alpha;
                    i += 1;
                }
            }
            return;
        }
    }
    for d in dst.iter_mut() {
        *d *= alpha;
    }
}

/// `dst = a + alpha * b` (residual adds).
#[inline]
fn add_scaled_into(dst: &mut [f32], a: &[f32], alpha: f32, b: &[f32]) {
    debug_assert_eq!(dst.len(), a.len());
    debug_assert_eq!(dst.len(), b.len());
    #[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
    {
        if has_avx512() {
            // SAFETY: detected avx512f above.
            unsafe {
                let av = _mm512_set1_ps(alpha);
                let n = dst.len();
                let mut i = 0usize;
                while i + 16 <= n {
                    let v = _mm512_fmadd_ps(
                        av,
                        _mm512_loadu_ps(b.as_ptr().add(i)),
                        _mm512_loadu_ps(a.as_ptr().add(i)),
                    );
                    _mm512_storeu_ps(dst.as_mut_ptr().add(i), v);
                    i += 16;
                }
                while i < n {
                    dst[i] = a[i] + alpha * b[i];
                    i += 1;
                }
            }
            return;
        }
    }
    for i in 0..dst.len() {
        dst[i] = a[i] + alpha * b[i];
    }
}

fn rmsnorm(x: &[f32], w: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), w.len());
    debug_assert_eq!(x.len(), out.len());
    let inv = 1.0 / (dot(x, x) / x.len() as f32 + RMS_EPS).sqrt();
    #[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
    {
        if has_avx512() {
            // SAFETY: detected avx512f above.
            unsafe {
                let iv = _mm512_set1_ps(inv);
                let n = x.len();
                let mut i = 0usize;
                while i + 16 <= n {
                    let v = _mm512_mul_ps(
                        _mm512_mul_ps(
                            _mm512_loadu_ps(x.as_ptr().add(i)),
                            iv,
                        ),
                        _mm512_loadu_ps(w.as_ptr().add(i)),
                    );
                    _mm512_storeu_ps(out.as_mut_ptr().add(i), v);
                    i += 16;
                }
                while i < n {
                    out[i] = x[i] * inv * w[i];
                    i += 1;
                }
            }
            return;
        }
    }
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

fn rmsnorm_rows(x: &[f32], w: &[f32], out: &mut [f32], rows: usize, d: usize) {
    for t in 0..rows {
        rmsnorm(&x[t * d..(t + 1) * d], w, &mut out[t * d..(t + 1) * d]);
    }
}

/// Vectorized exp (Cephes-style range reduction + degree-5
/// polynomial), relative error ~1e-7 over the clamped range —
/// far inside the engine's logits tolerance, and it replaces
/// thousands of scalar libm `expf`/`tanhf` calls per token in
/// the silu/tanh elementwise sections. AVX512 only; other
/// machines keep the exact scalar libm path.
#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
#[target_feature(enable = "avx512f,fma")]
unsafe fn exp_avx512(x: __m512) -> __m512 {
    let x = _mm512_max_ps(
        _mm512_set1_ps(-87.336_544),
        _mm512_min_ps(_mm512_set1_ps(87.336_544), x),
    );
    // k = round(x / ln2), r = x - k*ln2 (hi/lo split).
    let k = _mm512_cvtps_epi32(_mm512_mul_ps(x, _mm512_set1_ps(1.442_695)));
    let kf = _mm512_cvtepi32_ps(k);
    let r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693_145_75), x);
    let r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(1.428_606_8e-6), r);
    // exp(r) = 1 + r + r^2 * P(r), Cephes coefficients.
    let mut y = _mm512_set1_ps(1.987_569_15e-4);
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.398_199_95e-3));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(8.333_451_9e-3));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(4.166_579_6e-2));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(0.166_666_67));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(0.5));
    y = _mm512_fmadd_ps(
        _mm512_mul_ps(y, r),
        r,
        _mm512_add_ps(r, _mm512_set1_ps(1.0)),
    );
    // Multiply by 2^k via exponent-field construction.
    let pow2k = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(
        k,
        _mm512_set1_epi32(127),
    )));
    _mm512_mul_ps(y, pow2k)
}

#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
#[target_feature(enable = "avx512f,fma")]
unsafe fn sigmoid_avx512(x: __m512) -> __m512 {
    let e = exp_avx512(_mm512_sub_ps(_mm512_setzero_ps(), x));
    _mm512_div_ps(
        _mm512_set1_ps(1.0),
        _mm512_add_ps(_mm512_set1_ps(1.0), e),
    )
}

/// `v[i] = tanh(v[i])` in place (q/k squashing, 2d per MoreL layer).
fn tanh_in_place(v: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
    {
        if has_avx512() {
            // SAFETY: detected avx512f above.
            unsafe {
                let n = v.len();
                let mut i = 0usize;
                while i + 16 <= n {
                    let x = _mm512_loadu_ps(v.as_ptr().add(i));
                    let x = _mm512_max_ps(
                        _mm512_set1_ps(-9.0),
                        _mm512_min_ps(_mm512_set1_ps(9.0), x),
                    );
                    let e = exp_avx512(_mm512_add_ps(x, x));
                    let t = _mm512_div_ps(
                        _mm512_sub_ps(e, _mm512_set1_ps(1.0)),
                        _mm512_add_ps(e, _mm512_set1_ps(1.0)),
                    );
                    _mm512_storeu_ps(v.as_mut_ptr().add(i), t);
                    i += 16;
                }
                while i < n {
                    v[i] = v[i].tanh();
                    i += 1;
                }
            }
            return;
        }
    }
    for x in v.iter_mut() {
        *x = x.tanh();
    }
}

/// `hidden[i] = silu(gu[i]) * gu[ffn + i]` (FFN gate-up product).
fn silu_mul(gu: &[f32], ffn: usize, hidden: &mut [f32]) {
    debug_assert!(gu.len() >= 2 * ffn);
    debug_assert_eq!(hidden.len(), ffn);
    #[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
    {
        if has_avx512() {
            // SAFETY: detected avx512f above.
            unsafe {
                let mut i = 0usize;
                while i + 16 <= ffn {
                    let g = _mm512_loadu_ps(gu.as_ptr().add(i));
                    let u = _mm512_loadu_ps(gu.as_ptr().add(ffn + i));
                    let h = _mm512_mul_ps(_mm512_mul_ps(g, sigmoid_avx512(g)), u);
                    _mm512_storeu_ps(hidden.as_mut_ptr().add(i), h);
                    i += 16;
                }
                while i < ffn {
                    hidden[i] = silu(gu[i]) * gu[ffn + i];
                    i += 1;
                }
            }
            return;
        }
    }
    for i in 0..ffn {
        hidden[i] = silu(gu[i]) * gu[ffn + i];
    }
}

/// Fill `sin`/`cos` (length `dh/2`) with the RoPE table for one
/// absolute position: freq `10000^(-2i/dh)`, angle `position*freq`.
/// Computed once per token and shared by every Transformer layer
/// and head (previously `powf`+`sin_cos` ran per pair per head
/// per layer — thousands of libm calls per token).
fn rope_table(position: usize, dh: usize, sin: &mut [f32], cos: &mut [f32]) {
    debug_assert_eq!(sin.len(), dh / 2);
    debug_assert_eq!(cos.len(), dh / 2);
    for pair in 0..dh / 2 {
        let freq = 10000f32.powf(-2.0 * pair as f32 / dh as f32);
        let (s, c) = (position as f32 * freq).sin_cos();
        sin[pair] = s;
        cos[pair] = c;
    }
}

/// In-place RoPE on one token's q or k vector (`heads` heads of
/// `dh`, even/odd pairing) using a precomputed [`rope_table`],
/// matching the main crate's `rope_bhtd`.
fn rope_apply(v: &mut [f32], heads: usize, dh: usize, sin: &[f32], cos: &[f32]) {
    for head in 0..heads {
        let slice = &mut v[head * dh..(head + 1) * dh];
        for pair in 0..dh / 2 {
            let (s, c) = (sin[pair], cos[pair]);
            let (x0, x1) = (slice[2 * pair], slice[2 * pair + 1]);
            slice[2 * pair] = x0 * c - x1 * s;
            slice[2 * pair + 1] = x0 * s + x1 * c;
        }
    }
}

/// One delta-rule step for all heads. `state` is stored transposed
/// per head (`state[head][j*dh + i] = S[i][j]`, i = key dim,
/// j = value dim) so every access — decay, `u@S`, rank-1 write,
/// `q@S` — walks contiguous rows. `q`/`k` must already be through
/// tanh; `e` is `dh` scratch.
#[allow(clippy::too_many_arguments)]
fn delta_step(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: &[f32],
    beta: f32,
    heads: usize,
    dh: usize,
    mem: &mut [f32],
    e: &mut [f32],
) {
    for head in 0..heads {
        let off = head * dh;
        let (q_h, k_h, v_h) = (&q[off..off + dh], &k[off..off + dh], &v[off..off + dh]);
        let st = &mut state[head * dh * dh..(head + 1) * dh * dh];
        let a = alpha[head];
        // u = k / max(||k||, 1e-12), as the main crate's l2_normalize.
        let inv_norm = 1.0 / dot(k_h, k_h).sqrt().max(1e-12);
        // Decay + error in one pass over the state rows (rows are
        // independent, so this is bitwise identical to decaying
        // the whole state first): e_j = (v_j - sum_i u_i S[i][j])
        // / 1.0001 = (v_j - inv_norm * dot(k_h, st_row_j)) / 1.0001
        // with st_row_j already decayed by alpha.
        for j in 0..dh {
            let row = &mut st[j * dh..(j + 1) * dh];
            scale_in_place(row, a);
            e[j] = (v_h[j] - inv_norm * dot(k_h, row)) / 1.0001;
        }
        // Write + readout in one pass: S[i][j] += beta * u_i * e_j
        // <=> st_row_j += beta*e_j*inv_norm*k_h, then
        // mem_j = sum_i q_i S[i][j] = dot(q_h, st_row_j) (read
        // after write, per row).
        for j in 0..dh {
            let coeff = beta * e[j] * inv_norm;
            let row = &mut st[j * dh..(j + 1) * dh];
            axpy(row, coeff, k_h);
            mem[off + j] = dot(q_h, row);
        }
    }
}

// ---------------------------------------------------------------------
// KV cache
// ---------------------------------------------------------------------

/// Token-major KV storage for one Transformer layer: token `t`'s
/// vector is `k[t*d..(t+1)*d]` (heads contiguous inside it). The
/// int8 variant stores one scale per (token, head) for K and V;
/// values are symmetric-quantized to [-127, 127] and dequantized
/// on the fly inside attention.
enum KvCache {
    F32 { k: Vec<f32>, v: Vec<f32> },
    Int8 {
        k: Vec<i8>,
        v: Vec<i8>,
        k_scales: Vec<f32>,
        v_scales: Vec<f32>,
    },
}

impl KvCache {
    fn new(int8: bool) -> Self {
        if int8 {
            KvCache::Int8 {
                k: Vec::new(),
                v: Vec::new(),
                k_scales: Vec::new(),
                v_scales: Vec::new(),
            }
        } else {
            KvCache::F32 {
                k: Vec::new(),
                v: Vec::new(),
            }
        }
    }

    fn tokens(&self, d: usize) -> usize {
        match self {
            KvCache::F32 { k, .. } => k.len() / d,
            KvCache::Int8 { k, .. } => k.len() / d,
        }
    }

    fn append(&mut self, k_row: &[f32], v_row: &[f32], heads: usize, dh: usize) {
        match self {
            KvCache::F32 { k, v } => {
                k.extend_from_slice(k_row);
                v.extend_from_slice(v_row);
            }
            KvCache::Int8 {
                k,
                v,
                k_scales,
                v_scales,
            } => {
                quantize_kv_row(k_row, heads, dh, k, k_scales);
                quantize_kv_row(v_row, heads, dh, v, v_scales);
            }
        }
    }

    /// Preallocate capacity for `tokens` total tokens (no length
    /// change), so appends during a generation of known length
    /// never realloc/copy the cache mid-decode.
    fn reserve(&mut self, tokens: usize, d: usize, heads: usize) {
        match self {
            KvCache::F32 { k, v } => {
                k.reserve(tokens.saturating_mul(d).saturating_sub(k.len()));
                v.reserve(tokens.saturating_mul(d).saturating_sub(v.len()));
            }
            KvCache::Int8 {
                k,
                v,
                k_scales,
                v_scales,
            } => {
                k.reserve(tokens.saturating_mul(d).saturating_sub(k.len()));
                v.reserve(tokens.saturating_mul(d).saturating_sub(v.len()));
                k_scales
                    .reserve(tokens.saturating_mul(heads).saturating_sub(k_scales.len()));
                v_scales
                    .reserve(tokens.saturating_mul(heads).saturating_sub(v_scales.len()));
            }
        }
    }

    fn truncate(&mut self, tokens: usize, d: usize, heads: usize) {
        match self {
            KvCache::F32 { k, v } => {
                k.truncate(tokens * d);
                v.truncate(tokens * d);
            }
            KvCache::Int8 {
                k,
                v,
                k_scales,
                v_scales,
            } => {
                k.truncate(tokens * d);
                v.truncate(tokens * d);
                k_scales.truncate(tokens * heads);
                v_scales.truncate(tokens * heads);
            }
        }
    }

    /// Bytes of live data (lengths, not capacities).
    fn bytes(&self) -> usize {
        match self {
            KvCache::F32 { k, v } => (k.len() + v.len()) * 4,
            KvCache::Int8 {
                k,
                v,
                k_scales,
                v_scales,
            } => k.len() + v.len() + (k_scales.len() + v_scales.len()) * 4,
        }
    }
}

fn quantize_kv_row(row: &[f32], heads: usize, dh: usize, out: &mut Vec<i8>, scales: &mut Vec<f32>) {
    for head in 0..heads {
        let slice = &row[head * dh..(head + 1) * dh];
        let max_abs = slice.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        scales.push(scale);
        let inv = 1.0 / scale;
        out.extend(
            slice
                .iter()
                .map(|x| (x * inv).round().clamp(-127.0, 127.0) as i8),
        );
    }
}

/// Attention for one query token over the whole cache (which must
/// already include the current token), online-softmax form so no
/// scores buffer grows with sequence length. `acc` is `d` scratch.
fn attention(q: &[f32], kv: &KvCache, heads: usize, dh: usize, out: &mut [f32], acc: &mut [f32]) {
    let d = heads * dh;
    let tokens = kv.tokens(d);
    debug_assert!(tokens > 0);
    let scale = 1.0 / (dh as f32).sqrt();
    for head in 0..heads {
        let off = head * dh;
        let q_h = &q[off..off + dh];
        let acc_h = &mut acc[off..off + dh];
        acc_h.fill(0.0);
        let mut m = f32::NEG_INFINITY;
        let mut l = 0.0f32;
        for t in 0..tokens {
            let (score, v_scale) = match kv {
                KvCache::F32 { k, .. } => {
                    (dot(q_h, &k[t * d + off..t * d + off + dh]) * scale, 1.0)
                }
                KvCache::Int8 { k, k_scales, v_scales, .. } => {
                    let k_row = &k[t * d + off..t * d + off + dh];
                    let raw: f32 = q_h
                        .iter()
                        .zip(k_row)
                        .map(|(qv, kv)| qv * *kv as f32)
                        .sum();
                    (
                        raw * k_scales[t * heads + head] * scale,
                        v_scales[t * heads + head],
                    )
                }
            };
            if score > m {
                let rescale = (m - score).exp();
                l *= rescale;
                scale_in_place(acc_h, rescale);
                m = score;
            }
            let exp_score = (score - m).exp();
            let w = exp_score * v_scale;
            l += exp_score;
            match kv {
                KvCache::F32 { v, .. } => {
                    let v_row = &v[t * d + off..t * d + off + dh];
                    axpy(acc_h, w, v_row);
                }
                KvCache::Int8 { v, .. } => {
                    let v_row = &v[t * d + off..t * d + off + dh];
                    for j in 0..dh {
                        acc_h[j] += w * v_row[j] as f32;
                    }
                }
            }
        }
        let inv_l = 1.0 / l;
        for j in 0..dh {
            out[off + j] = acc_h[j] * inv_l;
        }
    }
}

// ---------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------

enum LayerState {
    Delta {
        /// Transposed per head, see `delta_step`.
        state: Vec<f32>,
        v_prev1: Vec<f32>,
        v_prev2: Vec<f32>,
    },
    Attn(KvCache),
}

/// Single-step scratch, allocated once per session and reused for
/// every token (no per-token allocation in decode).
struct Scratch {
    x: Vec<f32>,
    h: Vec<f32>,
    r: Vec<f32>,
    u: Vec<f32>,
    tmp: Vec<f32>,
    mem: Vec<f32>,
    local: Vec<f32>,
    attn: Vec<f32>,
    acc: Vec<f32>,
    qkv: Vec<f32>,
    gu: Vec<f32>,
    hidden: Vec<f32>,
    ffn_out: Vec<f32>,
    alpha: Vec<f32>,
    e: Vec<f32>,
    logits: Vec<f32>,
    /// RoPE sin/cos table for the current token (`dh/2` each),
    /// shared by all Transformer layers.
    rope_sin: Vec<f32>,
    rope_cos: Vec<f32>,
    /// Reusable VNNI activation-quantization buffers.
    act: ActScratch,
}

impl Scratch {
    fn new(c: &MoreLFlashConfig) -> Self {
        let (d, ffn) = (c.d, c.ffn);
        Scratch {
            x: vec![0.0; d],
            h: vec![0.0; d],
            r: vec![0.0; d],
            u: vec![0.0; d],
            tmp: vec![0.0; d],
            mem: vec![0.0; d],
            local: vec![0.0; d],
            attn: vec![0.0; d],
            acc: vec![0.0; d],
            qkv: vec![0.0; 3 * d],
            gu: vec![0.0; 2 * ffn],
            hidden: vec![0.0; ffn],
            ffn_out: vec![0.0; d],
            alpha: vec![0.0; c.heads],
            e: vec![0.0; c.head_dim()],
            logits: vec![0.0; c.vocab],
            rope_sin: vec![0.0; c.head_dim() / 2],
            rope_cos: vec![0.0; c.head_dim() / 2],
            act: ActScratch::new(),
        }
    }

    #[cfg(test)]
    fn capacities(&self) -> Vec<usize> {
        vec![
            self.x.capacity(),
            self.h.capacity(),
            self.r.capacity(),
            self.u.capacity(),
            self.tmp.capacity(),
            self.mem.capacity(),
            self.local.capacity(),
            self.attn.capacity(),
            self.acc.capacity(),
            self.qkv.capacity(),
            self.gu.capacity(),
            self.hidden.capacity(),
            self.ffn_out.capacity(),
            self.alpha.capacity(),
            self.e.capacity(),
            self.logits.capacity(),
            self.rope_sin.capacity(),
            self.rope_cos.capacity(),
        ]
    }
}

/// Chunked-prefill scratch, allocated lazily on first prefill at
/// fixed [`PREFILL_CHUNK`] size and reused thereafter.
struct PrefillScratch {
    x: Vec<f32>,
    h: Vec<f32>,
    r: Vec<f32>,
    u: Vec<f32>,
    tmp: Vec<f32>,
    combined: Vec<f32>,
    attn: Vec<f32>,
    qkv: Vec<f32>,
    gu: Vec<f32>,
    hidden: Vec<f32>,
    ffn_out: Vec<f32>,
    /// Per-token small values: alpha rows / gates.
    small: Vec<f32>,
    /// RoPE sin/cos tables for the chunk: `[chunk, dh/2]` each,
    /// computed once per chunk, shared by all Transformer layers.
    rope_sin: Vec<f32>,
    rope_cos: Vec<f32>,
}

impl PrefillScratch {
    fn new(c: &MoreLFlashConfig) -> Self {
        let (d, ffn, chunk) = (c.d, c.ffn, PREFILL_CHUNK);
        let cd = chunk * d;
        PrefillScratch {
            x: vec![0.0; cd],
            h: vec![0.0; cd],
            r: vec![0.0; cd],
            u: vec![0.0; cd],
            tmp: vec![0.0; cd],
            combined: vec![0.0; cd],
            attn: vec![0.0; cd],
            qkv: vec![0.0; chunk * 3 * d],
            gu: vec![0.0; chunk * 2 * ffn],
            hidden: vec![0.0; chunk * ffn],
            ffn_out: vec![0.0; cd],
            small: vec![0.0; chunk * c.heads.max(2)],
            rope_sin: vec![0.0; chunk * c.head_dim() / 2],
            rope_cos: vec![0.0; chunk * c.head_dim() / 2],
        }
    }
}

/// A snapshot of everything that determines a session's future:
/// delta states, tap histories, KV length and position. Restoring
/// it rolls the session back exactly (KV entries past the snapshot
/// length are truncated away). This is the speculative-decoding
/// rollback primitive; buffers are reused across captures when the
/// same snapshot value is passed to `snapshot_into`.
pub struct SessionSnapshot {
    position: usize,
    delta: Vec<f32>,
    taps: Vec<f32>,
    kv_tokens: usize,
}

impl SessionSnapshot {
    pub(crate) fn empty() -> Self {
        SessionSnapshot {
            position: 0,
            delta: Vec::new(),
            taps: Vec::new(),
            kv_tokens: 0,
        }
    }

    pub fn position(&self) -> usize {
        self.position
    }
}

/// Accumulated wall-time breakdown of single-token decode steps
/// (`forward_token`), collected only while profiling is enabled on
/// a [`Session`] (see [`Session::set_profiling`]). Segments are
/// measured on the calling thread, so `gemv_ns`/`head_ns` include
/// thread-pool dispatch + completion synchronization, and the
/// serial segments (`delta_ns`, `attn_ns`, `small_ns`) are time
/// the pool workers spend idle. Prefill is not profiled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeProfile {
    /// Decode steps measured.
    pub tokens: u64,
    /// Whole `forward_token` wall time.
    pub total_ns: u64,
    /// Layer projection GEMVs (qkv/wo/gate-up/down and the
    /// Transformer equivalents), including pool synchronization.
    pub gemv_ns: u64,
    /// Number of projection GEMV calls (pool dispatches when the
    /// matrix is large enough to fan out).
    pub gemv_calls: u64,
    /// Tied-head GEMV (embedding matrix as output head).
    pub head_ns: u64,
    /// Delta-rule state updates (MoreL layers, serial).
    pub delta_ns: u64,
    /// Attention over the KV cache (Transformer layers, serial).
    pub attn_ns: u64,
    /// Everything else serial: embedding lookup, RMSNorms, gates,
    /// tanh/silu elementwise, taps, residuals, RoPE, KV append.
    pub small_ns: u64,
}

impl DecodeProfile {
    fn add(&mut self, other: &DecodeProfile) {
        self.tokens += other.tokens;
        self.total_ns += other.total_ns;
        self.gemv_ns += other.gemv_ns;
        self.gemv_calls += other.gemv_calls;
        self.head_ns += other.head_ns;
        self.delta_ns += other.delta_ns;
        self.attn_ns += other.attn_ns;
        self.small_ns += other.small_ns;
    }

    /// Time inside `forward_token` not attributed to a segment
    /// (timer overhead, loop bookkeeping).
    pub fn unattributed_ns(&self) -> u64 {
        self.total_ns.saturating_sub(
            self.gemv_ns + self.head_ns + self.delta_ns + self.attn_ns + self.small_ns,
        )
    }
}

/// One sequence's decoding state against an [`Engine`]: constant
/// delta state per MoreL layer, growing KV per Transformer layer,
/// and reused scratch. Not thread-safe; use one session per
/// sequence (sessions on the same engine are independent).
pub struct Session<'a> {
    engine: &'a Engine,
    layers: Vec<LayerState>,
    position: usize,
    scratch: Scratch,
    prefill_scratch: Option<PrefillScratch>,
    profiling: bool,
    profile: DecodeProfile,
}

impl<'a> Session<'a> {
    fn new(engine: &'a Engine) -> Self {
        let c = engine.config();
        let dh = c.head_dim();
        let layers = (0..c.layers)
            .map(|i| {
                if c.is_transformer_layer(i) {
                    LayerState::Attn(KvCache::new(engine.kv_int8))
                } else {
                    LayerState::Delta {
                        state: vec![0.0; c.heads * dh * dh],
                        v_prev1: vec![0.0; c.d],
                        v_prev2: vec![0.0; c.d],
                    }
                }
            })
            .collect();
        Session {
            engine,
            layers,
            position: 0,
            scratch: Scratch::new(c),
            prefill_scratch: None,
            profiling: false,
            profile: DecodeProfile::default(),
        }
    }

    /// Enable/disable decode segment profiling (see
    /// [`DecodeProfile`]). Off by default; when off, decode pays
    /// one predictable branch per segment. When on, each segment
    /// is timed with `Instant::now()` (~tens of ns per segment,
    /// dozens of segments per token), which slightly inflates the
    /// serial segments — use it for shares, not absolute tok/s.
    pub fn set_profiling(&mut self, on: bool) {
        self.profiling = on;
    }

    /// Profile accumulated since creation or the last
    /// [`Session::reset_profile`].
    pub fn profile(&self) -> DecodeProfile {
        self.profile
    }

    pub fn reset_profile(&mut self) {
        self.profile = DecodeProfile::default();
    }

    /// Tokens stepped into this session so far (the absolute
    /// position, and RoPE offset, of the next token).
    pub fn position(&self) -> usize {
        self.position
    }

    /// Back to the empty state: zero delta state/taps, empty KV,
    /// position 0. Allocated capacities are kept for reuse.
    pub fn reset(&mut self) {
        let c = self.engine.config();
        for layer in &mut self.layers {
            match layer {
                LayerState::Delta {
                    state,
                    v_prev1,
                    v_prev2,
                } => {
                    state.fill(0.0);
                    v_prev1.fill(0.0);
                    v_prev2.fill(0.0);
                }
                LayerState::Attn(kv) => kv.truncate(0, c.d, c.heads),
            }
        }
        self.position = 0;
    }

    /// Bytes of live session state: delta states + tap histories
    /// (constant) + KV data at the current position (linear in
    /// position for Transformer layers; int8 KV counts packed
    /// bytes plus scales). Scratch buffers are excluded.
    pub fn cache_bytes(&self) -> usize {
        let mut total = 0usize;
        for layer in &self.layers {
            match layer {
                LayerState::Delta {
                    state,
                    v_prev1,
                    v_prev2,
                } => total += (state.len() + v_prev1.len() + v_prev2.len()) * 4,
                LayerState::Attn(kv) => total += kv.bytes(),
            }
        }
        total
    }

    /// Capture the full session state (see [`SessionSnapshot`]).
    pub fn snapshot(&self) -> SessionSnapshot {
        let mut snap = SessionSnapshot::empty();
        self.snapshot_into(&mut snap);
        snap
    }

    /// Capture into an existing snapshot value, reusing its
    /// buffers (the speculative loop captures once per verify
    /// round and must not allocate each time).
    pub(crate) fn snapshot_into(&self, snap: &mut SessionSnapshot) {
        let c = self.engine.config();
        snap.position = self.position;
        snap.delta.clear();
        snap.taps.clear();
        snap.kv_tokens = 0;
        for layer in &self.layers {
            match layer {
                LayerState::Delta {
                    state,
                    v_prev1,
                    v_prev2,
                } => {
                    snap.delta.extend_from_slice(state);
                    snap.taps.extend_from_slice(v_prev1);
                    snap.taps.extend_from_slice(v_prev2);
                }
                LayerState::Attn(kv) => snap.kv_tokens = kv.tokens(c.d),
            }
        }
    }

    /// Roll back to a snapshot taken from a session on the same
    /// engine config. Delta state, tap histories, KV length and
    /// position are all restored; stepping afterwards is
    /// indistinguishable from never having stepped past it.
    pub fn restore(&mut self, snap: &SessionSnapshot) -> Result<()> {
        let c = self.engine.config();
        let (mut d_off, mut t_off) = (0usize, 0usize);
        // Validate sizes first so a foreign snapshot cannot leave
        // the session half-restored.
        let (mut need_delta, mut need_taps) = (0usize, 0usize);
        for layer in &self.layers {
            if let LayerState::Delta {
                state,
                v_prev1,
                v_prev2,
            } = layer
            {
                need_delta += state.len();
                need_taps += v_prev1.len() + v_prev2.len();
            }
        }
        if snap.delta.len() != need_delta || snap.taps.len() != need_taps {
            return Err(Error::InvalidArgument(
                "restore: snapshot was taken from a different model config".into(),
            ));
        }
        for layer in &mut self.layers {
            match layer {
                LayerState::Delta {
                    state,
                    v_prev1,
                    v_prev2,
                } => {
                    let n = state.len();
                    state.copy_from_slice(&snap.delta[d_off..d_off + n]);
                    d_off += n;
                    let n = v_prev1.len();
                    v_prev1.copy_from_slice(&snap.taps[t_off..t_off + n]);
                    t_off += n;
                    let n = v_prev2.len();
                    v_prev2.copy_from_slice(&snap.taps[t_off..t_off + n]);
                    t_off += n;
                }
                LayerState::Attn(kv) => kv.truncate(snap.kv_tokens, c.d, c.heads),
            }
        }
        self.position = snap.position;
        Ok(())
    }

    /// Preallocate KV-cache capacity for `tokens` total tokens
    /// (prompt + generation) so decode appends never realloc.
    /// Capacity only; position and contents are unchanged. Delta
    /// state is constant-size and needs no reservation.
    pub fn reserve_kv(&mut self, tokens: usize) {
        let c = self.engine.config();
        for layer in &mut self.layers {
            if let LayerState::Attn(kv) = layer {
                kv.reserve(tokens, c.d, c.heads);
            }
        }
    }

    /// Next-token logits from the last prefill/step, borrowed
    /// from scratch (no clone). Valid until the next step.
    pub(crate) fn logits(&self) -> &[f32] {
        &self.scratch.logits
    }

    /// Feed a prompt (in [`PREFILL_CHUNK`]-token chunks with
    /// batched projection matmuls) and return the next-token
    /// logits. May be called on a session that already holds
    /// tokens; the prompt is appended at the current position.
    /// Empty input or an out-of-vocab token is an `Err` and leaves
    /// the session untouched.
    pub fn prefill(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        self.prefill_in_place(ids)?;
        Ok(self.scratch.logits.clone())
    }

    /// [`Session::prefill`] leaving logits in scratch; read them
    /// with `logits()` instead of paying a vocab-sized clone.
    pub(crate) fn prefill_in_place(&mut self, ids: &[usize]) -> Result<()> {
        let vocab = self.engine.config().vocab;
        if ids.is_empty() {
            return Err(Error::InvalidArgument(
                "prefill: ids must contain at least one token".into(),
            ));
        }
        if let Some(&tok) = ids.iter().find(|&&t| t >= vocab) {
            return Err(Error::InvalidArgument(format!(
                "prefill: token {tok} out of vocab range {vocab}"
            )));
        }
        if self.prefill_scratch.is_none() {
            self.prefill_scratch = Some(PrefillScratch::new(self.engine.config()));
        }
        self.reserve_kv(self.position + ids.len());
        for chunk in ids.chunks(PREFILL_CHUNK) {
            self.prefill_chunk(chunk);
        }
        Ok(())
    }

    /// Step one token and return the next-token logits.
    /// Out-of-vocab tokens are an `Err` and do not advance state.
    pub fn decode_step(&mut self, token: usize) -> Result<Vec<f32>> {
        self.step_in_place(token)?;
        Ok(self.scratch.logits.clone())
    }

    /// [`Session::decode_step`] leaving logits in scratch.
    pub(crate) fn step_in_place(&mut self, token: usize) -> Result<()> {
        let vocab = self.engine.config().vocab;
        if token >= vocab {
            return Err(Error::InvalidArgument(format!(
                "decode_step: token {token} out of vocab range {vocab}"
            )));
        }
        self.forward_token(token);
        Ok(())
    }
}

impl Session<'_> {
    /// One token through every layer; leaves next-token logits in
    /// `scratch.logits` and advances `position` by one. Caller has
    /// validated the token.
    fn forward_token(&mut self, token: usize) {
        let engine = self.engine;
        let model = &engine.model;
        let c = model.config();
        let (d, ffn, heads, dh) = (c.d, c.ffn, c.heads, c.head_dim());
        let pool = &engine.pool;
        let position = self.position;
        let prof = self.profiling;
        let t_total = if prof { Some(Instant::now()) } else { None };
        let mut acc = DecodeProfile::default();
        // Time one segment into a DecodeProfile field when profiling;
        // a single predictable branch when not. The body runs exactly
        // once either way and may assign to outer variables.
        macro_rules! seg {
            (gemv, $body:block) => {{
                acc.gemv_calls += 1;
                seg!(gemv_ns, $body)
            }};
            ($field:ident, $body:block) => {{
                if prof {
                    let t = Instant::now();
                    $body
                    acc.$field += t.elapsed().as_nanos() as u64;
                } else {
                    $body
                }
            }};
        }
        let Session {
            layers,
            scratch: s,
            position: pos_field,
            profile: profile_field,
            ..
        } = self;
        seg!(small_ns, {
            model.emb.dequantize_row(token, &mut s.x);
            if c.transformer_every > 0 {
                rope_table(position, dh, &mut s.rope_sin, &mut s.rope_cos);
            }
        });
        for (layer, state) in model.layers.iter().zip(layers.iter_mut()) {
            match (layer, state) {
                (
                    LayerWeights::MoreL {
                        norm,
                        wqkv,
                        wo,
                        ww,
                        taps,
                        walpha,
                        post,
                        wg,
                        ffn_gate_up,
                        ffn_down,
                        ..
                    },
                    LayerState::Delta {
                        state,
                        v_prev1,
                        v_prev2,
                    },
                ) => {
                    seg!(small_ns, {
                        rmsnorm(&s.x, norm, &mut s.h);
                    });
                    seg!(gemv, {
                        wqkv.matvec(&s.h, &mut s.qkv, pool, &mut s.act);
                    });
                    let beta: f32;
                    seg!(small_ns, {
                        tanh_in_place(&mut s.qkv[..2 * d]);
                        beta = sigmoid(dot(&ww[..d], &s.h) + 2.0) * c.beta_scale;
                        for head in 0..heads {
                            let gate =
                                sigmoid(dot(&walpha[head * d..(head + 1) * d], &s.h) + 5.0);
                            s.alpha[head] = c.alpha_floor + (0.999 - c.alpha_floor) * gate;
                        }
                    });
                    let (q, rest) = s.qkv.split_at(d);
                    let (k, v) = rest.split_at(d);
                    seg!(delta_ns, {
                        delta_step(
                            state, q, k, v, &s.alpha, beta, heads, dh, &mut s.mem, &mut s.e,
                        );
                    });
                    seg!(small_ns, {
                        for j in 0..d {
                            s.local[j] = taps[j] * v[j]
                                + taps[d + j] * v_prev1[j]
                                + taps[2 * d + j] * v_prev2[j];
                        }
                        v_prev2.copy_from_slice(v_prev1);
                        v_prev1.copy_from_slice(v);
                        for j in 0..d {
                            s.tmp[j] = s.local[j] + s.mem[j];
                        }
                    });
                    seg!(gemv, {
                        wo.matvec(&s.tmp, &mut s.attn, pool, &mut s.act);
                    });
                    let gate: f32;
                    seg!(small_ns, {
                        add_scaled_into(&mut s.r, &s.x, 1.0, &s.attn);
                        rmsnorm(&s.r, post, &mut s.u);
                        gate = sigmoid(dot(wg, &s.u));
                    });
                    seg!(gemv, {
                        ffn_gate_up.matvec(&s.u, &mut s.gu, pool, &mut s.act);
                    });
                    seg!(small_ns, {
                        silu_mul(&s.gu, ffn, &mut s.hidden);
                    });
                    seg!(gemv, {
                        ffn_down.matvec(&s.hidden, &mut s.ffn_out, pool, &mut s.act);
                    });
                    seg!(small_ns, {
                        add_scaled_into(&mut s.x, &s.r, gate, &s.ffn_out);
                    });
                }
                (
                    LayerWeights::Transformer {
                        norm,
                        wq,
                        wk,
                        wv,
                        wo,
                        post,
                        ffn_gate,
                        ffn_up,
                        ffn_down,
                    },
                    LayerState::Attn(kv),
                ) => {
                    seg!(small_ns, {
                        rmsnorm(&s.x, norm, &mut s.h);
                    });
                    seg!(gemv, {
                        Linear::matvec_multi(
                            &[wq, wk, wv],
                            &s.h,
                            &mut s.qkv,
                            pool,
                            &mut s.act,
                        );
                    });
                    seg!(small_ns, {
                        rope_apply(&mut s.qkv[..d], heads, dh, &s.rope_sin, &s.rope_cos);
                        rope_apply(
                            &mut s.qkv[d..2 * d],
                            heads,
                            dh,
                            &s.rope_sin,
                            &s.rope_cos,
                        );
                        kv.append(&s.qkv[d..2 * d], &s.qkv[2 * d..3 * d], heads, dh);
                    });
                    seg!(attn_ns, {
                        attention(&s.qkv[..d], kv, heads, dh, &mut s.attn, &mut s.acc);
                    });
                    seg!(gemv, {
                        wo.matvec(&s.attn, &mut s.tmp, pool, &mut s.act);
                    });
                    seg!(small_ns, {
                        add_scaled_into(&mut s.r, &s.x, 1.0, &s.tmp);
                        rmsnorm(&s.r, post, &mut s.u);
                    });
                    seg!(gemv, {
                        Linear::matvec_multi(
                            &[ffn_gate, ffn_up],
                            &s.u,
                            &mut s.gu,
                            pool,
                            &mut s.act,
                        );
                    });
                    seg!(small_ns, {
                        silu_mul(&s.gu, ffn, &mut s.hidden);
                    });
                    seg!(gemv, {
                        ffn_down.matvec(&s.hidden, &mut s.ffn_out, pool, &mut s.act);
                    });
                    seg!(small_ns, {
                        add_scaled_into(&mut s.x, &s.r, 1.0, &s.ffn_out);
                    });
                }
                _ => unreachable!("layer weights/state kind mismatch (built from same config)"),
            }
        }
        seg!(small_ns, {
            rmsnorm(&s.x, &model.last_w, &mut s.h);
        });
        seg!(head_ns, {
            model.emb.matvec(&s.h, &mut s.logits, pool, &mut s.act);
        });
        *pos_field += 1;
        if let Some(t) = t_total {
            acc.tokens = 1;
            acc.total_ns = t.elapsed().as_nanos() as u64;
            profile_field.add(&acc);
        }
    }

    /// One prefill chunk (`tokens.len() <= PREFILL_CHUNK`):
    /// projection matmuls batched over the chunk, recurrence and
    /// KV appends stepped token by token in order. Leaves the
    /// last token's next-token logits in `scratch.logits`.
    fn prefill_chunk(&mut self, tokens: &[usize]) {
        let engine = self.engine;
        let model = &engine.model;
        let c = model.config();
        let (d, ffn, heads, dh) = (c.d, c.ffn, c.heads, c.head_dim());
        let pool = &engine.pool;
        let base_position = self.position;
        let t = tokens.len();
        let Session {
            layers,
            scratch: s,
            prefill_scratch,
            position: pos_field,
            ..
        } = self;
        let p = prefill_scratch
            .as_mut()
            .expect("prefill scratch allocated by prefill()");
        for (i, &token) in tokens.iter().enumerate() {
            model.emb.dequantize_row(token, &mut p.x[i * d..(i + 1) * d]);
        }
        if c.transformer_every > 0 {
            for i in 0..t {
                let half = dh / 2;
                rope_table(
                    base_position + i,
                    dh,
                    &mut p.rope_sin[i * half..(i + 1) * half],
                    &mut p.rope_cos[i * half..(i + 1) * half],
                );
            }
        }
        for (layer, state) in model.layers.iter().zip(layers.iter_mut()) {
            match (layer, state) {
                (
                    LayerWeights::MoreL {
                        norm,
                        wqkv,
                        wo,
                        ww,
                        taps,
                        walpha,
                        post,
                        wg,
                        ffn_gate_up,
                        ffn_down,
                        ..
                    },
                    LayerState::Delta {
                        state,
                        v_prev1,
                        v_prev2,
                    },
                ) => {
                    rmsnorm_rows(&p.x[..t * d], norm, &mut p.h[..t * d], t, d);
                    wqkv.matmul(&p.h[..t * d], t, &mut p.qkv[..t * 3 * d], pool);
                    for i in 0..t {
                        tanh_in_place(&mut p.qkv[i * 3 * d..i * 3 * d + 2 * d]);
                        let h_row = &p.h[i * d..(i + 1) * d];
                        let beta = sigmoid(dot(&ww[..d], h_row) + 2.0) * c.beta_scale;
                        for head in 0..heads {
                            let gate =
                                sigmoid(dot(&walpha[head * d..(head + 1) * d], h_row) + 5.0);
                            s.alpha[head] = c.alpha_floor + (0.999 - c.alpha_floor) * gate;
                        }
                        let (q, rest) = p.qkv[i * 3 * d..(i + 1) * 3 * d].split_at(d);
                        let (k, v) = rest.split_at(d);
                        delta_step(
                            state,
                            q,
                            k,
                            v,
                            &s.alpha,
                            beta,
                            heads,
                            dh,
                            &mut p.combined[i * d..(i + 1) * d],
                            &mut s.e,
                        );
                        for j in 0..d {
                            p.combined[i * d + j] += taps[j] * v[j]
                                + taps[d + j] * v_prev1[j]
                                + taps[2 * d + j] * v_prev2[j];
                        }
                        v_prev2.copy_from_slice(v_prev1);
                        v_prev1.copy_from_slice(v);
                    }
                    wo.matmul(&p.combined[..t * d], t, &mut p.tmp[..t * d], pool);
                    add_scaled_into(&mut p.r[..t * d], &p.x[..t * d], 1.0, &p.tmp[..t * d]);
                    rmsnorm_rows(&p.r[..t * d], post, &mut p.u[..t * d], t, d);
                    for i in 0..t {
                        p.small[i] = sigmoid(dot(wg, &p.u[i * d..(i + 1) * d]));
                    }
                    ffn_gate_up.matmul(&p.u[..t * d], t, &mut p.gu[..t * 2 * ffn], pool);
                    for i in 0..t {
                        silu_mul(
                            &p.gu[i * 2 * ffn..(i + 1) * 2 * ffn],
                            ffn,
                            &mut p.hidden[i * ffn..(i + 1) * ffn],
                        );
                    }
                    ffn_down.matmul(&p.hidden[..t * ffn], t, &mut p.ffn_out[..t * d], pool);
                    for i in 0..t {
                        let gate = p.small[i];
                        for j in 0..d {
                            p.x[i * d + j] = p.r[i * d + j] + gate * p.ffn_out[i * d + j];
                        }
                    }
                }
                (
                    LayerWeights::Transformer {
                        norm,
                        wq,
                        wk,
                        wv,
                        wo,
                        post,
                        ffn_gate,
                        ffn_up,
                        ffn_down,
                    },
                    LayerState::Attn(kv),
                ) => {
                    rmsnorm_rows(&p.x[..t * d], norm, &mut p.h[..t * d], t, d);
                    Linear::matmul_multi(
                        &[wq, wk, wv],
                        &p.h[..t * d],
                        t,
                        &mut p.qkv[..t * 3 * d],
                        pool,
                    );
                    for i in 0..t {
                        let half = dh / 2;
                        let (sin, cos) = (
                            &p.rope_sin[i * half..(i + 1) * half],
                            &p.rope_cos[i * half..(i + 1) * half],
                        );
                        // Copy the table row: rope_apply needs &mut
                        // qkv while sin/cos borrow other fields of p;
                        // field-disjoint borrows do not extend
                        // through the p reference here, and dh/2 is
                        // tiny next to the attention that follows.
                        let mut sin_buf = [0.0f32; 256];
                        let mut cos_buf = [0.0f32; 256];
                        let (sin_owned, cos_owned);
                        let (sin, cos): (&[f32], &[f32]) = if half <= 256 {
                            sin_buf[..half].copy_from_slice(sin);
                            cos_buf[..half].copy_from_slice(cos);
                            (&sin_buf[..half], &cos_buf[..half])
                        } else {
                            sin_owned = sin.to_vec();
                            cos_owned = cos.to_vec();
                            (&sin_owned, &cos_owned)
                        };
                        rope_apply(&mut p.qkv[i * 3 * d..i * 3 * d + d], heads, dh, sin, cos);
                        rope_apply(
                            &mut p.qkv[i * 3 * d + d..i * 3 * d + 2 * d],
                            heads,
                            dh,
                            sin,
                            cos,
                        );
                        kv.append(
                            &p.qkv[i * 3 * d + d..i * 3 * d + 2 * d],
                            &p.qkv[i * 3 * d + 2 * d..(i + 1) * 3 * d],
                            heads,
                            dh,
                        );
                        attention(
                            &p.qkv[i * 3 * d..i * 3 * d + d],
                            kv,
                            heads,
                            dh,
                            &mut p.attn[i * d..(i + 1) * d],
                            &mut s.acc,
                        );
                    }
                    wo.matmul(&p.attn[..t * d], t, &mut p.tmp[..t * d], pool);
                    add_scaled_into(&mut p.r[..t * d], &p.x[..t * d], 1.0, &p.tmp[..t * d]);
                    rmsnorm_rows(&p.r[..t * d], post, &mut p.u[..t * d], t, d);
                    Linear::matmul_multi(
                        &[ffn_gate, ffn_up],
                        &p.u[..t * d],
                        t,
                        &mut p.gu[..t * 2 * ffn],
                        pool,
                    );
                    for i in 0..t {
                        silu_mul(
                            &p.gu[i * 2 * ffn..(i + 1) * 2 * ffn],
                            ffn,
                            &mut p.hidden[i * ffn..(i + 1) * ffn],
                        );
                    }
                    ffn_down.matmul(&p.hidden[..t * ffn], t, &mut p.ffn_out[..t * d], pool);
                    add_scaled_into(
                        &mut p.x[..t * d],
                        &p.r[..t * d],
                        1.0,
                        &p.ffn_out[..t * d],
                    );
                }
                _ => unreachable!("layer weights/state kind mismatch (built from same config)"),
            }
        }
        rmsnorm(&p.x[(t - 1) * d..t * d], &model.last_w, &mut s.h);
        model.emb.matvec(&s.h, &mut s.logits, pool, &mut s.act);
        *pos_field += t;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::QuantKind;
    use morel_flow::inference::{generate_simple, GenerateConfig, MoreLFlashCache};
    use morel_flow::tensor::{no_grad, Device};

    fn tiny_model() -> MoreLFlash {
        MoreLFlash::new(MoreLFlashConfig::tiny())
    }

    fn f32_engine(model: &MoreLFlash) -> Engine {
        Engine::from_model(
            model,
            EngineConfig {
                threads: 1,
                quant: QuantConfig::f32(),
                kv_int8: false,
            },
        )
        .unwrap()
    }

    fn rand_ids(n: usize, vocab: usize, seed: u64) -> Vec<usize> {
        let mut rng = SamplerRng::new(seed);
        (0..n).map(|_| (rng.next_u64() % vocab as u64) as usize).collect()
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn f32_engine_matches_main_crate_stepping() {
        // Hybrid tiny, plus pure-delta and pure-Transformer mixes.
        for config in [
            MoreLFlashConfig::tiny(),
            MoreLFlashConfig {
                layers: 3,
                transformer_every: 0,
                ..MoreLFlashConfig::tiny()
            },
            MoreLFlashConfig {
                layers: 2,
                transformer_every: 1,
                ..MoreLFlashConfig::tiny()
            },
        ] {
            let model = MoreLFlash::new(config);
            let engine = f32_engine(&model);
            let ids = rand_ids(24, model.config().vocab, 99);
            no_grad(|| {
                let mut cache = MoreLFlashCache::new(model.config(), 1, Device::Cpu);
                let mut session = engine.session();
                // Prefill 10, then decode the rest one by one,
                // comparing logits at every position.
                let reference = model.prefill(&ids[..10], &mut cache).data();
                let got = session.prefill(&ids[..10]).unwrap();
                let mut worst = max_diff(&got, &reference);
                for &id in &ids[10..] {
                    let reference = model.forward_step(&[id], &mut cache).data();
                    let got = session.decode_step(id).unwrap();
                    worst = worst.max(max_diff(&got, &reference));
                }
                assert_eq!(session.position(), ids.len());
                println!(
                    "f32 engine vs main crate (transformer_every={}): max logits diff {worst:e}",
                    model.config().transformer_every
                );
                assert!(worst <= 1e-4, "max diff {worst:e} > 1e-4");
            });
        }
    }

    #[test]
    fn prefill_across_chunks_matches_main_crate() {
        // 200 tokens crosses the 128-token prefill chunk boundary.
        let model = tiny_model();
        let engine = f32_engine(&model);
        let ids = rand_ids(200, model.config().vocab, 7);
        no_grad(|| {
            let mut cache = MoreLFlashCache::new(model.config(), 1, Device::Cpu);
            let reference = model.prefill(&ids, &mut cache).data();
            let mut session = engine.session();
            let got = session.prefill(&ids).unwrap();
            let diff = max_diff(&got, &reference);
            println!("chunked prefill (200 tokens) max logits diff {diff:e}");
            assert!(diff <= 1e-4, "max diff {diff:e} > 1e-4");
            // And stepping on from there still agrees.
            let reference = model.forward_step(&[5], &mut cache).data();
            let got = session.decode_step(5).unwrap();
            assert!(max_diff(&got, &reference) <= 1e-4);
        });
    }

    #[test]
    fn quantized_logits_error_is_bounded() {
        // Report-style: print the measured error, assert a bound
        // with headroom over it. Tiny random weights, group 64
        // clamped to d=32 (one group per row).
        let model = tiny_model();
        let ids = rand_ids(16, model.config().vocab, 3);
        let reference = {
            let engine = f32_engine(&model);
            let mut session = engine.session();
            session.prefill(&ids).unwrap()
        };
        for (name, kind, bound) in [
            ("int8", QuantKind::Int8, 0.01f32),
            ("int4", QuantKind::Int4, 0.15f32),
        ] {
            let engine = Engine::from_model(
                &model,
                EngineConfig {
                    threads: 1,
                    quant: QuantConfig {
                        kind: Some(kind),
                        ..QuantConfig::default()
                    },
                    kv_int8: false,
                },
            )
            .unwrap();
            let mut session = engine.session();
            let got = session.prefill(&ids).unwrap();
            let diff = max_diff(&got, &reference);
            println!("{name} tiny max logits diff vs f32: {diff:e} (bound {bound})");
            assert!(diff <= bound, "{name} max diff {diff:e} > bound {bound}");
        }
    }

    #[test]
    fn kv_int8_error_is_bounded_and_cache_shrinks() {
        let model = tiny_model();
        let ids = rand_ids(48, model.config().vocab, 11);
        let run = |kv_int8: bool| {
            let engine = Engine::from_model(
                &model,
                EngineConfig {
                    threads: 1,
                    quant: QuantConfig::f32(),
                    kv_int8,
                },
            )
            .unwrap();
            let mut session = engine.session();
            let logits = session.prefill(&ids).unwrap();
            (logits, session.cache_bytes())
        };
        let (reference, f32_bytes) = run(false);
        let (got, int8_bytes) = run(true);
        let diff = max_diff(&got, &reference);
        println!(
            "kv_int8 tiny max logits diff {diff:e}; cache_bytes f32={f32_bytes} int8={int8_bytes}"
        );
        assert!(diff <= 0.005, "kv_int8 max diff {diff:e} > 0.005");
        assert!(int8_bytes < f32_bytes);
    }

    #[test]
    fn snapshot_restore_rolls_back_exactly() {
        let model = tiny_model();
        let engine = f32_engine(&model);
        let mut session = engine.session();
        session.prefill(&[3, 17, 42, 5]).unwrap();
        let snap = session.snapshot();
        let bytes_at_snap = session.cache_bytes();
        // Step away, then roll back: state, position and KV length
        // must all return, and the next logits must be identical
        // to a session that never took the detour.
        session.decode_step(9).unwrap();
        session.decode_step(10).unwrap();
        assert_eq!(session.position(), 6);
        session.restore(&snap).unwrap();
        assert_eq!(session.position(), 4);
        assert_eq!(session.cache_bytes(), bytes_at_snap);
        let after_restore = session.decode_step(9).unwrap();
        let mut fresh = engine.session();
        fresh.prefill(&[3, 17, 42, 5]).unwrap();
        let fresh_logits = fresh.decode_step(9).unwrap();
        assert_eq!(after_restore, fresh_logits);
        // Reset also returns to the fresh state.
        session.reset();
        assert_eq!(session.position(), 0);
        let mut fresh2 = engine.session();
        assert_eq!(
            session.decode_step(9).unwrap(),
            fresh2.decode_step(9).unwrap()
        );
    }

    #[test]
    fn invalid_inputs_error_without_panicking() {
        let model = tiny_model();
        let engine = f32_engine(&model);
        let mut session = engine.session();
        assert!(session.prefill(&[]).is_err());
        assert!(session.prefill(&[64]).is_err()); // vocab is 64
        assert!(session.decode_step(64).is_err());
        assert_eq!(session.position(), 0, "failed calls must not advance state");
        let opts = GenerateOptions::default();
        assert!(engine.generate(&[], &opts, &mut |_| true).is_err());
        assert!(engine.generate(&[1000], &opts, &mut |_| true).is_err());
        // Zero-token generation is a defined no-op.
        let out = engine
            .generate(
                &[1, 2, 3],
                &GenerateOptions {
                    max_new_tokens: 0,
                    ..opts
                },
                &mut |_| true,
            )
            .unwrap();
        assert!(out.tokens.is_empty());
        assert_eq!(out.stats.prompt_tokens, 3);
        assert_eq!(out.stats.generated_tokens, 0);
        // Invalid sampler config errors instead of panicking.
        let bad = GenerateOptions {
            sampler: SamplerConfig::sampling(-1.0, 0, 1.0, 0),
            ..opts
        };
        assert!(engine.generate(&[1, 2], &bad, &mut |_| true).is_err());
    }

    #[test]
    fn generate_greedy_matches_main_crate() {
        let model = tiny_model();
        let engine = f32_engine(&model);
        let prompt = [3usize, 17, 42, 5, 60];
        let out = engine
            .generate(
                &prompt,
                &GenerateOptions {
                    max_new_tokens: 20,
                    ..GenerateOptions::default()
                },
                &mut |_| true,
            )
            .unwrap();
        let reference = generate_simple(
            &model,
            &prompt,
            &GenerateConfig {
                max_new_tokens: 20,
                ..GenerateConfig::default()
            },
        );
        assert_eq!(out.tokens, reference);
        assert_eq!(out.stats.generated_tokens, 20);
        assert!(out.stats.prefill_ms >= 0.0 && out.stats.decode_ms >= 0.0);
        // EOS and callback stop mirror the main crate.
        let eos = out.tokens[0];
        let mut opts = GenerateOptions {
            max_new_tokens: 20,
            ..GenerateOptions::default()
        };
        opts.sampler.eos = Some(eos);
        let stopped = engine.generate(&prompt, &opts, &mut |_| true).unwrap();
        assert_eq!(stopped.tokens, vec![eos]);
        let mut seen = 0;
        let stopped = engine
            .generate(
                &prompt,
                &GenerateOptions {
                    max_new_tokens: 20,
                    ..GenerateOptions::default()
                },
                &mut |_| {
                    seen += 1;
                    seen < 3
                },
            )
            .unwrap();
        assert_eq!(stopped.tokens.len(), 3);
        assert_eq!(stopped.tokens, out.tokens[..3]);
    }

    #[test]
    fn scratch_buffers_do_not_grow_during_decode() {
        let model = tiny_model();
        let engine = f32_engine(&model);
        let mut session = engine.session();
        session.prefill(&[1, 2, 3]).unwrap();
        let caps_before = session.scratch.capacities();
        let prefill_caps_before = session
            .prefill_scratch
            .as_ref()
            .map(|p| (p.x.capacity(), p.qkv.capacity(), p.gu.capacity()));
        for i in 0..64 {
            session.decode_step(i % 64).unwrap();
        }
        assert_eq!(session.scratch.capacities(), caps_before);
        assert_eq!(
            session
                .prefill_scratch
                .as_ref()
                .map(|p| (p.x.capacity(), p.qkv.capacity(), p.gu.capacity())),
            prefill_caps_before
        );
        assert_eq!(session.position(), 3 + 64);
    }

    #[test]
    fn engine_mfqi_roundtrip_preserves_logits() {
        let model = tiny_model();
        let engine = Engine::from_model(
            &model,
            EngineConfig {
                threads: 2,
                ..EngineConfig::default()
            },
        )
        .unwrap();
        let path = std::env::temp_dir().join(format!(
            "morel_flow_infer_engine_mfqi_{}.mfqi",
            std::process::id()
        ));
        engine.save_quantized(&path).unwrap();
        let loaded = Engine::load_quantized(&path, 1).unwrap();
        let ids = [3usize, 17, 42, 5, 60, 1];
        let mut a = engine.session();
        let mut b = loaded.session();
        assert_eq!(a.prefill(&ids).unwrap(), b.prefill(&ids).unwrap());
        assert_eq!(a.decode_step(9).unwrap(), b.decode_step(9).unwrap());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn multithreaded_engine_matches_single_thread() {
        let model = tiny_model();
        let ids = rand_ids(32, model.config().vocab, 5);
        let run = |threads: usize| {
            let engine = Engine::from_model(
                &model,
                EngineConfig {
                    threads,
                    quant: QuantConfig::f32(),
                    kv_int8: false,
                },
            )
            .unwrap();
            let mut session = engine.session();
            session.prefill(&ids).unwrap()
        };
        // Tiny matrices stay under the threading threshold, so this
        // pins the wiring; large-matrix threading is covered by
        // the quant/pool tests and benches.
        assert_eq!(run(1), run(4));
    }

    #[test]
    fn greedy_argmax_matches_sample() {
        // Streaming argmax must pick exactly what sample() picks
        // on greedy configs, with and without repetition penalty,
        // including ties (first maximum wins).
        let mut rng = SamplerRng::new(1234);
        for trial in 0..200 {
            let vocab = 257;
            let mut logits: Vec<f32> = (0..vocab)
                .map(|_| (rng.next_u64() % 2000) as f32 / 250.0 - 4.0)
                .collect();
            if trial % 3 == 0 {
                // Force an exact tie at the top.
                logits[10] = 99.0;
                logits[200] = 99.0;
            }
            let history: Vec<usize> = (0..30)
                .map(|_| (rng.next_u64() % vocab as u64) as usize)
                .collect();
            for penalty in [None, Some(1.0f32), Some(1.3), Some(0.7)] {
                let mut seen = vec![false; vocab];
                for &tok in &history {
                    seen[tok] = true;
                }
                let cfg = SamplerConfig {
                    temperature: 0.0,
                    repetition_penalty: penalty,
                    ..SamplerConfig::default()
                };
                let mut sample_rng = SamplerRng::new(9);
                let expected = sample(&logits, &history, &cfg, &mut sample_rng);
                let got = greedy_argmax(&logits, &seen, penalty).unwrap();
                assert_eq!(got, expected, "trial {trial} penalty {penalty:?}");
            }
        }
        // Degenerate logits defer to sample()'s assertions.
        assert_eq!(greedy_argmax(&[f32::NAN, 1.0], &[false; 2], None), None);
        assert_eq!(
            greedy_argmax(&[f32::NEG_INFINITY; 3], &[false; 3], None),
            None
        );
        assert_eq!(
            greedy_argmax(&[f32::NEG_INFINITY, -2.0], &[false; 2], None),
            Some(1)
        );
    }

    #[test]
    fn vectorized_elementwise_matches_libm() {
        // tanh_in_place / silu_mul / dot / axpy against scalar
        // references over awkward lengths (tails included).
        let mut rng = SamplerRng::new(77);
        for n in [1usize, 15, 16, 17, 63, 64, 100, 512, 1408] {
            let xs: Vec<f32> = (0..n)
                .map(|_| (rng.next_u64() % 4000) as f32 / 200.0 - 10.0)
                .collect();
            let mut got = xs.clone();
            tanh_in_place(&mut got);
            for (g, &x) in got.iter().zip(&xs) {
                assert!((g - x.tanh()).abs() <= 1e-6, "tanh({x}): {g} vs {}", x.tanh());
            }
            let gu: Vec<f32> = (0..2 * n)
                .map(|_| (rng.next_u64() % 4000) as f32 / 200.0 - 10.0)
                .collect();
            let mut hidden = vec![0.0f32; n];
            silu_mul(&gu, n, &mut hidden);
            for i in 0..n {
                let expected = silu(gu[i]) * gu[n + i];
                assert!(
                    (hidden[i] - expected).abs() <= 1e-5 * (1.0 + expected.abs()),
                    "silu_mul[{i}]: {} vs {expected}",
                    hidden[i]
                );
            }
            let ys: Vec<f32> = (0..n)
                .map(|_| (rng.next_u64() % 2000) as f32 / 1000.0 - 1.0)
                .collect();
            let expected: f32 = xs.iter().zip(&ys).map(|(a, b)| a * b).sum();
            assert!(
                (dot(&xs, &ys) - expected).abs() <= 1e-3 * (1.0 + expected.abs()),
                "dot n={n}"
            );
            let mut dst = ys.clone();
            axpy(&mut dst, 0.375, &xs);
            for i in 0..n {
                assert!((dst[i] - (ys[i] + 0.375 * xs[i])).abs() <= 1e-6);
            }
        }
    }

    #[test]
    fn profile_counts_decode_segments() {
        let model = tiny_model();
        let engine = f32_engine(&model);
        let mut session = engine.session();
        session.set_profiling(true);
        session.prefill(&[1, 2, 3]).unwrap();
        // Prefill is not profiled.
        assert_eq!(session.profile().tokens, 0);
        for tok in [4usize, 5, 6] {
            session.decode_step(tok).unwrap();
        }
        let prof = session.profile();
        assert_eq!(prof.tokens, 3);
        assert!(prof.gemv_calls > 0);
        assert!(prof.total_ns >= prof.gemv_ns + prof.head_ns);
        session.reset_profile();
        assert_eq!(session.profile(), DecodeProfile::default());
    }
}
