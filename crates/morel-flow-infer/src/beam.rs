//! Beam search over the public [`Engine`]/[`Session`] API.
//!
//! Scoring: hypotheses accumulate log-probabilities; ranking uses
//! the HF-style length penalty `score = sum_logprob / len^alpha`
//! where `len` is the number of generated tokens (EOS included
//! when present) and `alpha = length_penalty` (0 = raw
//! log-probability, 1 = mean log-probability). EOS hypotheses move
//! to a finished pool; the search stops at `max_new_tokens`, when
//! no live hypotheses remain, or — with `early_stopping` — once
//! `beam_width` hypotheses have finished. Without early stopping
//! it still stops early when the best finished score can no longer
//! be beaten by any live hypothesis (live scores only decrease as
//! tokens are appended, modulo the length-penalty denominator,
//! which is accounted for by comparing against the live score at
//! `max_new_tokens` length).
//!
//! # Session branching, and the API it wants
//!
//! Each live hypothesis owns a [`Session`]. When a hypothesis
//! expands, its first surviving child reuses the parent session
//! (one `decode_step`); additional children get a fresh session
//! and replay `prompt + generated` through `prefill`. Replay is
//! exact (prefill state updates are identical to stepping) but
//! costs O(sequence length) per extra child, so wide beams over
//! long prompts pay quadratic-ish prefill work. The clean fix is
//! an engine API this module deliberately does not reach into
//! `engine.rs` to add:
//!
//! - `Session::fork(&self) -> Session` (or a snapshot that also
//!   copies KV bytes): today's `SessionSnapshot` captures delta
//!   state/taps/position but only the KV *length* — restoring it
//!   into a session that has not itself stepped the same prefix
//!   truncates to a length whose KV rows were never written, so
//!   it cannot branch a sequence. It is a rollback primitive for
//!   one session (speculative decoding), not a fork.
//!
//! Until that exists, replay is the correct-by-construction
//! branch, and it is what is implemented and tested here.

use morel_flow::{Error, Result};

use crate::engine::Session;
use crate::Engine;

/// Beam search settings.
#[derive(Clone, Copy, Debug)]
pub struct BeamOptions {
    /// Number of live hypotheses kept per step. `1` is exactly
    /// greedy decoding (pinned by test against `Engine::generate`).
    pub beam_width: usize,
    pub max_new_tokens: usize,
    /// Length-penalty exponent alpha (see module docs). Must be
    /// finite and >= 0.
    pub length_penalty: f64,
    /// Stop token; hypotheses emitting it finish (it is included
    /// in their tokens, mirroring `Engine::generate`).
    pub eos: Option<usize>,
    /// Stop as soon as `beam_width` hypotheses have finished,
    /// instead of searching for a better finished score.
    pub early_stopping: bool,
}

impl Default for BeamOptions {
    fn default() -> Self {
        BeamOptions {
            beam_width: 4,
            max_new_tokens: 32,
            length_penalty: 1.0,
            eos: None,
            early_stopping: false,
        }
    }
}

/// One completed (or length-capped) hypothesis.
#[derive(Clone, Debug)]
pub struct BeamHypothesis {
    /// Generated tokens only (prompt excluded; EOS included when
    /// the hypothesis ended on it).
    pub tokens: Vec<usize>,
    /// Sum of per-token log-probabilities.
    pub sum_logprob: f64,
    /// `sum_logprob / len^length_penalty` — the ranking score.
    pub score: f64,
    pub finished_eos: bool,
}

/// Beam search result: the best hypothesis plus every finished /
/// capped hypothesis found, best first (for n-best inspection).
#[derive(Clone, Debug)]
pub struct BeamOutput {
    pub tokens: Vec<usize>,
    pub score: f64,
    pub sum_logprob: f64,
    pub finished_eos: bool,
    pub hypotheses: Vec<BeamHypothesis>,
    /// Decoder steps actually run (<= max_new_tokens).
    pub steps: usize,
}

struct Live<'a> {
    tokens: Vec<usize>,
    sum_logprob: f64,
    session: Session<'a>,
    /// Logits for the next token (from prefill / last decode_step).
    logits: Vec<f32>,
}

fn normalized(sum_logprob: f64, len: usize, alpha: f64) -> f64 {
    if len == 0 || alpha == 0.0 {
        sum_logprob
    } else {
        sum_logprob / (len as f64).powf(alpha)
    }
}

/// Log-softmax in f64 (logits are f32; accumulation over a beam
/// wants the wider type).
fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x)) as f64;
    let sum: f64 = logits.iter().map(|&x| (x as f64 - max).exp()).sum();
    let log_denom = max + sum.ln();
    logits.iter().map(|&x| x as f64 - log_denom).collect()
}

/// Indices of the `k` largest values, best first; ties go to the
/// lower token id (matching greedy argmax in the sampler, which is
/// what makes beam_width=1 identical to greedy).
fn top_k(values: &[f64], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    let k = k.min(idx.len());
    idx.select_nth_unstable_by(k.saturating_sub(1).max(0), |&a, &b| {
        values[b]
            .partial_cmp(&values[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(k);
    idx.sort_by(|&a, &b| {
        values[b]
            .partial_cmp(&values[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx
}

/// Run beam search for one prompt.
pub fn beam_search(engine: &Engine, prompt: &[usize], opts: &BeamOptions) -> Result<BeamOutput> {
    let vocab = engine.config().vocab;
    if prompt.is_empty() {
        return Err(Error::InvalidArgument(
            "beam_search: prompt must contain at least one token".into(),
        ));
    }
    if let Some(&tok) = prompt.iter().find(|&&t| t >= vocab) {
        return Err(Error::InvalidArgument(format!(
            "beam_search: prompt token {tok} out of vocab range {vocab}"
        )));
    }
    if opts.beam_width == 0 {
        return Err(Error::InvalidArgument(
            "beam_search: beam_width must be >= 1".into(),
        ));
    }
    if !opts.length_penalty.is_finite() || opts.length_penalty < 0.0 {
        return Err(Error::InvalidArgument(
            "beam_search: length_penalty must be finite and >= 0".into(),
        ));
    }
    if let Some(eos) = opts.eos {
        if eos >= vocab {
            return Err(Error::InvalidArgument(format!(
                "beam_search: eos {eos} out of vocab range {vocab}"
            )));
        }
    }
    if opts.max_new_tokens == 0 {
        return Ok(BeamOutput {
            tokens: Vec::new(),
            score: 0.0,
            sum_logprob: 0.0,
            finished_eos: false,
            hypotheses: Vec::new(),
            steps: 0,
        });
    }

    let width = opts.beam_width;
    let mut session = engine.session();
    let logits = session.prefill(prompt)?;
    let mut live: Vec<Live> = vec![Live {
        tokens: Vec::new(),
        sum_logprob: 0.0,
        session,
        logits,
    }];
    let mut finished: Vec<BeamHypothesis> = Vec::new();
    let mut steps = 0usize;

    while steps < opts.max_new_tokens && !live.is_empty() {
        steps += 1;
        // Candidate pool: (score_for_ranking, parent index, token,
        // child sum_logprob). Ranking live candidates by raw
        // sum_logprob within a step is equivalent to ranking by
        // normalized score (same length for all children), except
        // EOS children, which compete for finished slots by their
        // final normalized score — handled by taking a pool of
        // 2*width like HF and sorting EOS by normalized score.
        struct Cand {
            parent: usize,
            token: usize,
            sum_logprob: f64,
        }
        let mut cands: Vec<Cand> = Vec::new();
        for (parent, hyp) in live.iter().enumerate() {
            let logp = log_softmax(&hyp.logits);
            // Per parent, width candidates suffice: a parent can
            // contribute at most width children to the next live
            // set, and its best EOS candidate is its argmax EOS
            // entry, included whenever EOS is in its top-width or
            // is the single best token overall. To not miss a
            // finished hypothesis when EOS ranks below width, add
            // it explicitly.
            let mut taken = top_k(&logp, width);
            if let Some(eos) = opts.eos {
                if !taken.contains(&eos) {
                    taken.push(eos);
                }
            }
            for token in taken {
                cands.push(Cand {
                    parent,
                    token,
                    sum_logprob: hyp.sum_logprob + logp[token],
                });
            }
        }
        // Best raw score first; ties: lower parent, lower token
        // (deterministic, and greedy-consistent at width 1).
        cands.sort_by(|a, b| {
            b.sum_logprob
                .partial_cmp(&a.sum_logprob)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.parent.cmp(&b.parent))
                .then(a.token.cmp(&b.token))
        });

        let child_len = live[0].tokens.len() + 1;
        let last_step = steps == opts.max_new_tokens;
        let mut next: Vec<(usize, usize, f64)> = Vec::new(); // (parent, token, sum)
        for cand in cands {
            let is_eos = opts.eos == Some(cand.token);
            if is_eos {
                let mut tokens = live[cand.parent].tokens.clone();
                tokens.push(cand.token);
                finished.push(BeamHypothesis {
                    score: normalized(cand.sum_logprob, child_len, opts.length_penalty),
                    tokens,
                    sum_logprob: cand.sum_logprob,
                    finished_eos: true,
                });
            } else if next.len() < width {
                // Non-EOS candidates fill the live set in raw-score
                // order; EOS candidates later in the pool are still
                // recorded above (a short finished hypothesis can
                // win on normalized score under alpha > 0).
                next.push((cand.parent, cand.token, cand.sum_logprob));
            }
        }

        if last_step {
            for (parent, token, sum) in next {
                let mut tokens = live[parent].tokens.clone();
                tokens.push(token);
                finished.push(BeamHypothesis {
                    score: normalized(sum, child_len, opts.length_penalty),
                    tokens,
                    sum_logprob: sum,
                    finished_eos: false,
                });
            }
            live.clear();
            break;
        }

        // Materialize child sessions. First child of each parent
        // reuses the parent session (one decode_step); extra
        // children replay prompt + parent tokens + child token
        // through prefill on a fresh session (see module docs for
        // why replay, and the fork API that would replace it).
        let parent_tokens: Vec<Vec<usize>> =
            live.iter().map(|h| h.tokens.clone()).collect();
        let mut parents: Vec<Option<Live>> = live.into_iter().map(Some).collect();
        let mut new_live: Vec<Live> = Vec::with_capacity(next.len());
        for (parent, token, sum) in next {
            let mut tokens = parent_tokens[parent].clone();
            tokens.push(token);
            let (session, logits) = if let Some(hyp) = parents[parent].take() {
                let mut session = hyp.session;
                let logits = session.decode_step(token)?;
                (session, logits)
            } else {
                let mut session = engine.session();
                let mut replay = prompt.to_vec();
                replay.extend_from_slice(&tokens);
                let logits = session.prefill(&replay)?;
                (session, logits)
            };
            new_live.push(Live {
                tokens,
                sum_logprob: sum,
                session,
                logits,
            });
        }
        live = new_live;

        // Stopping rules.
        if finished.len() >= width {
            if opts.early_stopping {
                break;
            }
            // Can any live hypothesis still beat the best finished?
            // Its sum_logprob only decreases; its normalized score
            // is maximized at the longest allowed length.
            let best_finished = finished
                .iter()
                .map(|h| h.score)
                .fold(f64::NEG_INFINITY, f64::max);
            let best_possible_live = live
                .iter()
                .map(|h| {
                    normalized(h.sum_logprob, opts.max_new_tokens, opts.length_penalty)
                })
                .fold(f64::NEG_INFINITY, f64::max);
            if best_finished >= best_possible_live {
                break;
            }
        }
    }

    // Any live hypotheses left when we stopped early (early
    // stopping / unbeatable finished) join the n-best list as
    // capped hypotheses so callers can inspect them; they cannot
    // outrank the finished winner in the unbeatable case, and in
    // the early-stopping case HF likewise returns the best
    // finished. To keep that contract, when finished is non-empty
    // the winner is chosen among finished only.
    let live_hyps: Vec<BeamHypothesis> = live
        .into_iter()
        .map(|h| BeamHypothesis {
            score: normalized(h.sum_logprob, h.tokens.len(), opts.length_penalty),
            tokens: h.tokens,
            sum_logprob: h.sum_logprob,
            finished_eos: false,
        })
        .collect();

    let mut hypotheses = finished.clone();
    hypotheses.extend(live_hyps);
    hypotheses.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.tokens.cmp(&b.tokens))
    });
    let winner = if !finished.is_empty() {
        finished
            .iter()
            .max_by(|a, b| {
                a.score
                    .partial_cmp(&b.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(b.tokens.cmp(&a.tokens))
            })
            .unwrap()
            .clone()
    } else {
        hypotheses
            .first()
            .cloned()
            .ok_or_else(|| Error::InvalidArgument("beam_search: no hypotheses produced".into()))?
    };
    Ok(BeamOutput {
        tokens: winner.tokens,
        score: winner.score,
        sum_logprob: winner.sum_logprob,
        finished_eos: winner.finished_eos,
        hypotheses,
        steps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EngineConfig, GenerateOptions, QuantConfig};
    use morel_flow::inference::SamplerConfig;
    use morel_flow::models::{MoreLFlash, MoreLFlashConfig};

    fn tiny_engine() -> Engine {
        let cfg = MoreLFlashConfig {
            vocab: 256,
            d: 32,
            layers: 3,
            heads: 4,
            ffn: 64,
            chunk: 4,
            transformer_every: 2,
            ..MoreLFlashConfig::default()
        };
        let model = MoreLFlash::new(cfg);
        Engine::from_model(
            &model,
            EngineConfig {
                threads: 1,
                quant: QuantConfig::f32(),
                kv_int8: false,
            },
        )
        .unwrap()
    }

    #[test]
    fn beam_width_one_matches_greedy() {
        let engine = tiny_engine();
        let prompt = [10usize, 20, 30, 40];
        let greedy = engine
            .generate(
                &prompt,
                &GenerateOptions {
                    max_new_tokens: 16,
                    sampler: SamplerConfig::greedy(),
                    ..GenerateOptions::default()
                },
                &mut |_| true,
            )
            .unwrap();
        let beam = beam_search(
            &engine,
            &prompt,
            &BeamOptions {
                beam_width: 1,
                max_new_tokens: 16,
                length_penalty: 1.0,
                eos: None,
                early_stopping: false,
            },
        )
        .unwrap();
        assert_eq!(beam.tokens, greedy.tokens);
        assert_eq!(beam.steps, 16);
    }

    #[test]
    fn beam_width_one_with_eos_matches_greedy_eos() {
        let engine = tiny_engine();
        let prompt = [5usize, 6, 7];
        // Find greedy's 4th token and use it as EOS: both must stop
        // there, EOS included.
        let greedy = engine
            .generate(
                &prompt,
                &GenerateOptions {
                    max_new_tokens: 12,
                    sampler: SamplerConfig::greedy(),
                    ..GenerateOptions::default()
                },
                &mut |_| true,
            )
            .unwrap();
        let eos = greedy.tokens[3];
        let mut sampler = SamplerConfig::greedy();
        sampler.eos = Some(eos);
        let greedy_eos = engine
            .generate(
                &prompt,
                &GenerateOptions {
                    max_new_tokens: 12,
                    sampler,
                    ..GenerateOptions::default()
                },
                &mut |_| true,
            )
            .unwrap();
        let beam = beam_search(
            &engine,
            &prompt,
            &BeamOptions {
                beam_width: 1,
                max_new_tokens: 12,
                length_penalty: 0.0,
                eos: Some(eos),
                early_stopping: false,
            },
        )
        .unwrap();
        assert_eq!(beam.tokens, greedy_eos.tokens);
        assert!(beam.finished_eos);
    }

    #[test]
    fn wider_beam_score_at_least_greedy() {
        let engine = tiny_engine();
        let prompt = [1usize, 2, 3, 4, 5];
        for alpha in [0.0, 1.0] {
            let greedy = beam_search(
                &engine,
                &prompt,
                &BeamOptions {
                    beam_width: 1,
                    max_new_tokens: 12,
                    length_penalty: alpha,
                    eos: None,
                    early_stopping: false,
                },
            )
            .unwrap();
            let wide = beam_search(
                &engine,
                &prompt,
                &BeamOptions {
                    beam_width: 4,
                    max_new_tokens: 12,
                    length_penalty: alpha,
                    eos: None,
                    early_stopping: false,
                },
            )
            .unwrap();
            // Same length (no EOS), so normalized and raw agree in
            // ordering: the wider search must not do worse.
            assert!(
                wide.sum_logprob >= greedy.sum_logprob - 1e-9,
                "alpha {alpha}: wide {} < greedy {}",
                wide.sum_logprob,
                greedy.sum_logprob
            );
            assert_eq!(wide.tokens.len(), 12);
            assert!(!wide.hypotheses.is_empty());
            // Hypotheses are sorted best-first.
            for pair in wide.hypotheses.windows(2) {
                assert!(pair[0].score >= pair[1].score);
            }
        }
    }

    #[test]
    fn length_penalty_changes_ranking_math() {
        // Direct check of the scoring function: a short hypothesis
        // with worse raw score wins under alpha=1, loses at alpha=0.
        let short = normalized(-2.0, 2, 1.0);
        let long = normalized(-3.0, 6, 1.0);
        assert!(long > short);
        assert!(normalized(-2.0, 2, 0.0) > normalized(-3.0, 6, 0.0));
    }

    #[test]
    fn beam_validation_errors() {
        let engine = tiny_engine();
        assert!(beam_search(&engine, &[], &BeamOptions::default()).is_err());
        assert!(beam_search(&engine, &[9999], &BeamOptions::default()).is_err());
        assert!(beam_search(
            &engine,
            &[1],
            &BeamOptions { beam_width: 0, ..BeamOptions::default() }
        )
        .is_err());
        assert!(beam_search(
            &engine,
            &[1],
            &BeamOptions { length_penalty: -1.0, ..BeamOptions::default() }
        )
        .is_err());
        let empty = beam_search(
            &engine,
            &[1],
            &BeamOptions { max_new_tokens: 0, ..BeamOptions::default() },
        )
        .unwrap();
        assert!(empty.tokens.is_empty());
    }
}
