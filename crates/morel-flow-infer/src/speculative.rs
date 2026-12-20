//! Speculative decoding for [`crate::engine::Engine`].
//!
//! Two draft sources:
//!
//! - **n-gram / prompt lookup** ([`ngram_draft`]): find the longest
//!   suffix of the history that occurred before and propose what
//!   followed it last time. No extra model, works when the output
//!   repeats the prompt or itself.
//! - **draft engine**: a second, smaller [`Engine`] with the same
//!   vocab proposes tokens one step at a time.
//!
//! Verification steps the target model over the draft tokens,
//! collecting the logits at every draft position, then:
//!
//! - **Greedy**: accept the longest draft prefix that matches the
//!   target's argmax (repetition penalty included, via the main
//!   crate's sampler) at each position, plus one correction/bonus
//!   token from the target. Output is therefore token-identical
//!   to plain greedy generation — pinned by tests for both draft
//!   sources.
//! - **Sampling**: standard rejection sampling. Draft token `x`
//!   proposed from distribution `q` is accepted with probability
//!   `min(1, p(x)/q(x))` where `p` is the target distribution
//!   (temperature/top-k/top-p/repetition-penalty applied exactly
//!   as in plain sampling, with the history extended by the draft
//!   prefix). On rejection the correction token is drawn from
//!   `norm(max(0, p - q))`; if every draft token is accepted the
//!   bonus token is drawn from the target distribution after the
//!   last draft token. This keeps the emitted distribution
//!   exactly `p` at every position. For n-gram drafting `q` is the
//!   one-hot distribution at the proposed token, which the same
//!   formulas handle.
//!
//! Rollback: before verification the target session is snapshotted
//! (delta state, tap histories, KV length, position). If a draft
//! token is rejected, the snapshot is restored and only the
//! accepted prefix plus correction token are re-stepped, so the
//! session state is exactly as if the rejected tokens had never
//! been fed. The draft session is rolled back the same way and
//! re-synced with the committed tokens (when the whole draft is
//! accepted it is simply stepped forward instead).
//!
//! Draft length adapts between 1 and 16: +1 after a fully accepted
//! round, halved after a round with zero acceptance, -1 when less
//! than half was accepted. Stats (proposed/accepted/verify rounds)
//! are reported in [`crate::engine::GenerateStats`] and logged at
//! info level by the engine; per-round detail is debug level.

use std::time::Instant;

use morel_flow::inference::{sample, sampling_distribution, SamplerRng};
use morel_flow::{Error, Result};

use crate::engine::{
    Engine, GenerateOptions, GenerateOutput, GenerateStats, SessionSnapshot,
};

/// Longest n-gram suffix considered, and how far back occurrences
/// are searched (bounds the per-round search cost on long
/// histories; the suffix itself is always at the very end).
const MAX_NGRAM: usize = 10;
const NGRAM_SEARCH_WINDOW: usize = 8192;
const MIN_DRAFT_LEN: usize = 1;
const MAX_DRAFT_LEN: usize = 16;

/// Propose up to `max_len` continuation tokens by prompt lookup:
/// the longest suffix of `history` (up to [`MAX_NGRAM`] tokens)
/// that occurred earlier in the last [`NGRAM_SEARCH_WINDOW`]
/// tokens wins; among its occurrences the most recent one with a
/// following token is used, and the tokens that followed it are
/// the proposal. Returns an empty vec when nothing matches (the
/// caller then takes a plain target step).
pub fn ngram_draft(history: &[usize], max_len: usize) -> Vec<usize> {
    if max_len == 0 || history.len() < 2 {
        return Vec::new();
    }
    let len = history.len();
    let window_start = len.saturating_sub(NGRAM_SEARCH_WINDOW);
    let max_n = MAX_NGRAM.min(len - 1);
    for n in (1..=max_n).rev() {
        let suffix = &history[len - n..];
        // Occurrence must start early enough to have a following
        // token: s + n < len. Most recent first.
        let last_start = len - n - 1;
        if last_start < window_start {
            continue;
        }
        for s in (window_start..=last_start).rev() {
            if &history[s..s + n] == suffix {
                let start = s + n;
                let end = (start + max_len).min(len);
                return history[start..end].to_vec();
            }
        }
    }
    Vec::new()
}

/// Adaptive draft length within [MIN, MAX].
struct AdaptiveDraft {
    len: usize,
}

impl AdaptiveDraft {
    fn new(initial: usize) -> Self {
        AdaptiveDraft {
            len: initial.clamp(MIN_DRAFT_LEN, MAX_DRAFT_LEN),
        }
    }

    fn observe(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 {
            return;
        }
        if accepted == proposed {
            self.len = (self.len + 1).min(MAX_DRAFT_LEN);
        } else if accepted == 0 {
            self.len = (self.len / 2).max(MIN_DRAFT_LEN);
        } else if accepted * 2 < proposed {
            self.len = self.len.saturating_sub(1).max(MIN_DRAFT_LEN);
        }
    }
}

/// Draw an index from a probability vector (sums to ~1).
fn draw_from_probs(probs: &[f32], rng: &mut SamplerRng) -> usize {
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
    last_nonzero
}

/// Correction token after a rejection: draw from
/// `norm(max(0, p - q))`, the residual distribution that makes
/// rejection sampling exact.
fn sample_residual(p: &[f32], q: &[f32], rng: &mut SamplerRng) -> usize {
    let residual: Vec<f32> = p
        .iter()
        .zip(q)
        .map(|(pv, qv)| (pv - qv).max(0.0))
        .collect();
    let sum: f32 = residual.iter().sum();
    if sum <= 0.0 {
        // p == q up to float error; rejection was a rounding
        // artifact, drawing from p keeps the distribution right.
        return draw_from_probs(p, rng);
    }
    let u = rng.next_f32() * sum;
    let mut cumulative = 0.0f32;
    let mut last_nonzero = 0usize;
    for (tok, &r) in residual.iter().enumerate() {
        if r > 0.0 {
            last_nonzero = tok;
            cumulative += r;
            if u < cumulative {
                return tok;
            }
        }
    }
    last_nonzero
}

/// Speculative generation; see module docs. Called by
/// [`Engine::generate_with_draft`] after prompt/sampler validation
/// and the `max_new_tokens == 0` shortcut.
pub(crate) fn generate_speculative(
    engine: &Engine,
    draft: Option<&Engine>,
    prompt: &[usize],
    opts: &GenerateOptions,
    on_token: &mut dyn FnMut(usize) -> bool,
) -> Result<GenerateOutput> {
    let vocab = engine.config().vocab;
    if let Some(draft_engine) = draft {
        if draft_engine.config().vocab != vocab {
            return Err(Error::InvalidArgument(format!(
                "generate_with_draft: draft vocab {} != target vocab {vocab}",
                draft_engine.config().vocab
            )));
        }
    }
    let cfg = &opts.sampler;
    let greedy = cfg.is_greedy();

    let t0 = Instant::now();
    let mut session = engine.session();
    let mut logits = session.prefill(prompt)?;
    // Draft session plus its current next-token logits, kept in
    // sync with the committed history at every round boundary.
    let mut draft_state = match draft {
        Some(draft_engine) => {
            let mut draft_session = draft_engine.session();
            let draft_logits = draft_session.prefill(prompt)?;
            Some((draft_session, draft_logits))
        }
        None => None,
    };
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();

    let mut rng = SamplerRng::new(cfg.seed);
    let mut history: Vec<usize> = prompt.to_vec();
    let mut out: Vec<usize> = Vec::with_capacity(opts.max_new_tokens);
    let mut stats = GenerateStats {
        prompt_tokens: prompt.len(),
        prefill_ms,
        ..GenerateStats::default()
    };
    let mut adaptive = AdaptiveDraft::new(opts.draft_len);

    // Reused round buffers (no per-round allocation growth).
    let mut draft_tokens: Vec<usize> = Vec::with_capacity(MAX_DRAFT_LEN);
    let mut q_dists: Vec<Vec<f32>> = Vec::new();
    let mut verify_logits: Vec<Vec<f32>> = Vec::new();
    let mut committed: Vec<usize> = Vec::with_capacity(MAX_DRAFT_LEN + 1);
    let mut target_snap = SessionSnapshot::empty();
    let mut draft_snap = SessionSnapshot::empty();

    'generate: while out.len() < opts.max_new_tokens {
        let remaining = opts.max_new_tokens - out.len();
        if remaining == 1 {
            // One token left: drafting cannot pay, sample directly.
            let tok = sample(&logits, &history, cfg, &mut rng);
            out.push(tok);
            history.push(tok);
            on_token(tok);
            break;
        }
        let k_want = adaptive.len.min(remaining - 1);

        // ---- Propose ----
        // Draft tokens are appended to `history` itself during the
        // round (so history_i slices are just prefixes), then
        // truncated back before the committed tokens are emitted.
        let base = history.len();
        draft_tokens.clear();
        match &mut draft_state {
            Some((draft_session, draft_logits)) => {
                draft_session.snapshot_into(&mut draft_snap);
                for i in 0..k_want {
                    let tok = if greedy {
                        sample(draft_logits, &history, cfg, &mut rng)
                    } else {
                        let q = sampling_distribution(draft_logits, &history, cfg);
                        let tok = draw_from_probs(&q, &mut rng);
                        store_dist(&mut q_dists, i, &q);
                        tok
                    };
                    draft_tokens.push(tok);
                    history.push(tok);
                    if i + 1 < k_want {
                        *draft_logits = draft_session.decode_step(tok)?;
                    }
                }
            }
            None => {
                draft_tokens.extend(ngram_draft(&history, k_want));
                history.extend_from_slice(&draft_tokens);
                if !greedy {
                    // n-gram proposal distribution is one-hot.
                    for (i, &tok) in draft_tokens.iter().enumerate() {
                        if i >= q_dists.len() {
                            q_dists.push(vec![0.0; vocab]);
                        }
                        q_dists[i].fill(0.0);
                        q_dists[i][tok] = 1.0;
                    }
                }
            }
        }
        let k = draft_tokens.len();

        if k == 0 {
            // No proposal: one plain target step, draft re-synced.
            let tok = sample(&logits, &history, cfg, &mut rng);
            out.push(tok);
            history.push(tok);
            let keep_going = on_token(tok);
            if !keep_going || cfg.eos == Some(tok) || out.len() >= opts.max_new_tokens {
                break;
            }
            logits = session.decode_step(tok)?;
            if let Some((draft_session, draft_logits)) = &mut draft_state {
                *draft_logits = draft_session.decode_step(tok)?;
            }
            continue;
        }

        // ---- Verify ----
        stats.proposed_draft_tokens += k;
        stats.verify_steps += 1;
        session.snapshot_into(&mut target_snap);
        for (i, &tok) in draft_tokens.iter().enumerate() {
            let step_logits = session.decode_step(tok)?;
            if i >= verify_logits.len() {
                verify_logits.push(step_logits);
            } else {
                verify_logits[i].copy_from_slice(&step_logits);
            }
        }

        let mut accepted = 0usize;
        let mut correction: Option<usize> = None;
        for i in 0..k {
            let logits_i: &[f32] = if i == 0 { &logits } else { &verify_logits[i - 1] };
            let history_i = &history[..base + i];
            if greedy {
                let target_tok = sample(logits_i, history_i, cfg, &mut rng);
                if target_tok == draft_tokens[i] {
                    accepted += 1;
                } else {
                    correction = Some(target_tok);
                    break;
                }
            } else {
                let p = sampling_distribution(logits_i, history_i, cfg);
                let q = &q_dists[i];
                let x = draft_tokens[i];
                let accept_prob = if q[x] > 0.0 {
                    (p[x] / q[x]).min(1.0)
                } else {
                    // A sampled draft token always has q[x] > 0 and
                    // the n-gram one-hot has q[x] = 1; this is only
                    // a float-safety fallback.
                    1.0
                };
                if rng.next_f32() < accept_prob {
                    accepted += 1;
                } else {
                    correction = Some(sample_residual(&p, q, &mut rng));
                    break;
                }
            }
        }
        stats.accepted_draft_tokens += accepted;
        adaptive.observe(k, accepted);
        morel_flow::log_debug!(
            "morel_flow_infer::speculative",
            "verify round",
            proposed = k,
            accepted = accepted,
            draft_len = adaptive.len
        );

        // Committed = accepted prefix + correction (rejection) or
        // bonus token from after the last draft token (all accept).
        committed.clear();
        committed.extend_from_slice(&draft_tokens[..accepted]);
        let bonus_or_correction = match correction {
            Some(tok) => tok,
            None => sample(&verify_logits[k - 1], &history, cfg, &mut rng),
        };
        committed.push(bonus_or_correction);

        if correction.is_some() {
            // Roll the target back and re-step only what committed.
            session.restore(&target_snap)?;
            for &tok in &committed {
                logits = session.decode_step(tok)?;
            }
        }
        // All-accepted: the target session already consumed the
        // draft tokens; the bonus token is stepped after emitting
        // (and only if generation continues).

        // ---- Emit ----
        history.truncate(base);
        let mut stop = false;
        for &tok in &committed {
            out.push(tok);
            history.push(tok);
            morel_flow::log_debug!(
                "morel_flow_infer::speculative",
                "generated token",
                token = tok,
                index = out.len()
            );
            let keep_going = on_token(tok);
            if !keep_going || cfg.eos == Some(tok) || out.len() >= opts.max_new_tokens {
                stop = true;
                break;
            }
        }
        if stop {
            break 'generate;
        }

        // ---- Re-sync sessions with committed history ----
        if correction.is_none() {
            logits = session.decode_step(bonus_or_correction)?;
        }
        if let Some((draft_session, draft_logits)) = &mut draft_state {
            if correction.is_none() {
                // Draft session consumed draft_tokens[..k-1] while
                // proposing; step the last draft token and bonus.
                draft_session.decode_step(draft_tokens[k - 1])?;
                *draft_logits = draft_session.decode_step(bonus_or_correction)?;
            } else {
                draft_session.restore(&draft_snap)?;
                for &tok in &committed {
                    *draft_logits = draft_session.decode_step(tok)?;
                }
            }
        }
    }

    stats.generated_tokens = out.len();
    stats.decode_ms = t1.elapsed().as_secs_f64() * 1000.0;
    Ok(GenerateOutput {
        tokens: out,
        stats,
    })
}

/// Store a draft distribution into the reused per-position buffer.
fn store_dist(q_dists: &mut Vec<Vec<f32>>, i: usize, q: &[f32]) {
    if i >= q_dists.len() {
        q_dists.push(q.to_vec());
    } else {
        q_dists[i].copy_from_slice(q);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::EngineConfig;
    use crate::model::QuantConfig;
    use morel_flow::inference::SamplerConfig;
    use morel_flow::models::{MoreLFlash, MoreLFlashConfig};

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

    fn greedy_opts(max_new_tokens: usize, speculative: bool) -> GenerateOptions {
        GenerateOptions {
            max_new_tokens,
            speculative,
            draft_len: 4,
            ..GenerateOptions::default()
        }
    }

    #[test]
    fn ngram_draft_finds_longest_recent_continuation() {
        // Longest matching suffix is [2,3,1,2] at index 1,
        // followed by [3,1,2].
        assert_eq!(ngram_draft(&[1, 2, 3, 1, 2, 3, 1, 2], 4), vec![3, 1, 2]);
        // Repetition: propose the cycle continuing.
        assert_eq!(ngram_draft(&[5, 6, 5, 6, 5, 6], 3), vec![5, 6]);
        // No earlier occurrence of any suffix.
        assert!(ngram_draft(&[1, 2, 3], 4).is_empty());
        assert!(ngram_draft(&[7], 4).is_empty());
        assert!(ngram_draft(&[7, 7], 0).is_empty());
        // max_len caps the proposal.
        assert_eq!(ngram_draft(&[1, 2, 3, 4, 1, 2], 2), vec![3, 4]);
    }

    #[test]
    fn adaptive_draft_len_bounds() {
        let mut a = AdaptiveDraft::new(4);
        for _ in 0..20 {
            a.observe(4, 4);
        }
        assert_eq!(a.len, MAX_DRAFT_LEN);
        for _ in 0..20 {
            a.observe(8, 0);
        }
        assert_eq!(a.len, MIN_DRAFT_LEN);
        let mut b = AdaptiveDraft::new(0);
        assert_eq!(b.len, MIN_DRAFT_LEN);
        b.observe(0, 0);
        assert_eq!(b.len, MIN_DRAFT_LEN);
    }

    #[test]
    fn greedy_ngram_speculative_matches_plain() {
        let model = MoreLFlash::new(MoreLFlashConfig::tiny());
        let engine = f32_engine(&model);
        // Repetitive prompt so n-gram drafting actually proposes.
        let prompt: Vec<usize> = [3usize, 17, 42, 5].repeat(4);
        let plain = engine
            .generate(&prompt, &greedy_opts(32, false), &mut |_| true)
            .unwrap();
        let spec = engine
            .generate(&prompt, &greedy_opts(32, true), &mut |_| true)
            .unwrap();
        assert_eq!(spec.tokens, plain.tokens);
        println!(
            "ngram speculative (tiny random weights): proposed={} accepted={} verify_steps={} acceptance={:.2}",
            spec.stats.proposed_draft_tokens,
            spec.stats.accepted_draft_tokens,
            spec.stats.verify_steps,
            spec.stats.acceptance_rate()
        );
        assert!(spec.stats.proposed_draft_tokens > 0);
        assert!(spec.stats.accepted_draft_tokens <= spec.stats.proposed_draft_tokens);
        assert!(spec.stats.verify_steps > 0);
        // Random prompt too (drafts mostly rejected, still exact).
        let prompt = [60usize, 1, 33, 9, 21];
        let plain = engine
            .generate(&prompt, &greedy_opts(24, false), &mut |_| true)
            .unwrap();
        let spec = engine
            .generate(&prompt, &greedy_opts(24, true), &mut |_| true)
            .unwrap();
        assert_eq!(spec.tokens, plain.tokens);
    }

    #[test]
    fn greedy_draft_engine_speculative_matches_plain() {
        let model = MoreLFlash::new(MoreLFlashConfig::tiny());
        let engine = f32_engine(&model);
        let prompt = [3usize, 17, 42, 5, 60];
        let plain = engine
            .generate(&prompt, &greedy_opts(32, false), &mut |_| true)
            .unwrap();

        // Draft = same model: every draft token must be accepted.
        let same_draft = f32_engine(&model);
        let spec = engine
            .generate_with_draft(&prompt, &greedy_opts(32, true), Some(&same_draft), &mut |_| {
                true
            })
            .unwrap();
        assert_eq!(spec.tokens, plain.tokens);
        println!(
            "same-model draft: proposed={} accepted={} verify_steps={}",
            spec.stats.proposed_draft_tokens,
            spec.stats.accepted_draft_tokens,
            spec.stats.verify_steps
        );
        assert!(spec.stats.proposed_draft_tokens > 0);
        assert_eq!(
            spec.stats.accepted_draft_tokens,
            spec.stats.proposed_draft_tokens
        );

        // Draft = smaller different model, same vocab: acceptance
        // is whatever it is, output must still be exact.
        let small = MoreLFlash::new(MoreLFlashConfig {
            d: 16,
            heads: 2,
            ffn: 32,
            seed: 1234,
            ..MoreLFlashConfig::tiny()
        });
        let small_draft = f32_engine(&small);
        let spec = engine
            .generate_with_draft(&prompt, &greedy_opts(32, true), Some(&small_draft), &mut |_| {
                true
            })
            .unwrap();
        assert_eq!(spec.tokens, plain.tokens);
        println!(
            "small-model draft (tiny random weights): proposed={} accepted={} acceptance={:.2}",
            spec.stats.proposed_draft_tokens,
            spec.stats.accepted_draft_tokens,
            spec.stats.acceptance_rate()
        );

        // Draft vocab mismatch is an error, not a panic.
        let wrong_vocab = MoreLFlash::new(MoreLFlashConfig {
            vocab: 32,
            ..MoreLFlashConfig::tiny()
        });
        let wrong_draft = f32_engine(&wrong_vocab);
        assert!(engine
            .generate_with_draft(&prompt, &greedy_opts(8, true), Some(&wrong_draft), &mut |_| {
                true
            })
            .is_err());
    }

    #[test]
    fn sampling_speculative_runs_and_stays_in_vocab() {
        // Distribution exactness is by construction (rejection
        // sampling); this pins the wiring: lengths, vocab range,
        // EOS/callback behaviour, stats sanity, both draft sources.
        let model = MoreLFlash::new(MoreLFlashConfig::tiny());
        let engine = f32_engine(&model);
        let draft = f32_engine(&model);
        let prompt: Vec<usize> = [3usize, 17, 42, 5].repeat(3);
        let opts = GenerateOptions {
            max_new_tokens: 24,
            sampler: SamplerConfig::sampling(0.9, 10, 0.95, 42),
            speculative: true,
            draft_len: 4,
        };
        for draft_arg in [None, Some(&draft)] {
            let out = engine
                .generate_with_draft(&prompt, &opts, draft_arg, &mut |_| true)
                .unwrap();
            assert_eq!(out.tokens.len(), 24);
            assert!(out.tokens.iter().all(|&t| t < 64));
            assert_eq!(out.stats.generated_tokens, 24);
            assert!(out.stats.accepted_draft_tokens <= out.stats.proposed_draft_tokens);
            println!(
                "sampling speculative draft={}: proposed={} accepted={}",
                draft_arg.is_some(),
                out.stats.proposed_draft_tokens,
                out.stats.accepted_draft_tokens
            );
        }
        // Callback stop inside a committed block truncates cleanly.
        let mut seen = 0;
        let out = engine
            .generate(&prompt, &opts, &mut |_| {
                seen += 1;
                seen < 5
            })
            .unwrap();
        assert_eq!(out.tokens.len(), 5);
    }

    #[test]
    fn rollback_after_rejected_draft_matches_unstepped_state() {
        // The exact sequence speculative verification performs on
        // rejection: snapshot, step draft tokens, restore, step the
        // correction. Result must equal a session that only ever
        // stepped the correction (delta state, taps, KV, position).
        let model = MoreLFlash::new(MoreLFlashConfig::tiny());
        for kv_int8 in [false, true] {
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
            session.prefill(&[3, 17, 42, 5, 60]).unwrap();
            let snap = session.snapshot();
            for tok in [9usize, 10, 11, 12] {
                session.decode_step(tok).unwrap();
            }
            session.restore(&snap).unwrap();
            assert_eq!(session.position(), 5);
            let after = session.decode_step(7).unwrap();
            let mut fresh = engine.session();
            fresh.prefill(&[3, 17, 42, 5, 60]).unwrap();
            assert_eq!(after, fresh.decode_step(7).unwrap());
            assert_eq!(session.cache_bytes(), fresh.cache_bytes());
        }
    }
    #[test]
    fn greedy_speculative_with_repetition_penalty_matches_plain() {
        // Plain tiny greedy falls into a fixed point (same token
        // forever), which makes every draft accept and never
        // exercises rejection/rollback. A repetition penalty
        // forces varied tokens; both draft sources must still
        // match plain generation exactly, now with real rejects.
        let model = MoreLFlash::new(MoreLFlashConfig::tiny());
        let engine = f32_engine(&model);
        let small = MoreLFlash::new(MoreLFlashConfig {
            d: 16,
            heads: 2,
            ffn: 32,
            seed: 1234,
            ..MoreLFlashConfig::tiny()
        });
        let small_draft = f32_engine(&small);
        let prompt: Vec<usize> = [3usize, 17, 42, 5].repeat(3);
        let mut opts = greedy_opts(40, false);
        opts.sampler.repetition_penalty = Some(5.0);
        let plain = engine.generate(&prompt, &opts, &mut |_| true).unwrap();
        assert!(
            plain.tokens.windows(2).any(|w| w[0] != w[1]),
            "penalty should break the fixed point: {:?}",
            plain.tokens
        );
        opts.speculative = true;
        for draft_arg in [None, Some(&small_draft)] {
            let spec = engine
                .generate_with_draft(&prompt, &opts, draft_arg, &mut |_| true)
                .unwrap();
            assert_eq!(spec.tokens, plain.tokens);
            println!(
                "penalty greedy speculative draft={}: proposed={} accepted={} verify_steps={}",
                draft_arg.is_some(),
                spec.stats.proposed_draft_tokens,
                spec.stats.accepted_draft_tokens,
                spec.stats.verify_steps
            );
            assert!(spec.stats.proposed_draft_tokens > 0);
        }
    }

}
