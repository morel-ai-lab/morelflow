//! Continuous batching (iteration-level scheduling) and chunkwise
//! prefill, built on the public [`Engine`]/[`Session`] API.
//!
//! The scheduler owns a queue of requests and a set of active
//! sequences (one [`Session`] each). Every [`step`](ContinuousBatcher::step)
//! is one scheduler iteration:
//!
//! 1. **Admit** queued requests while fewer than `max_active`
//!    sequences are active. Requests submitted between steps join
//!    at the next step — a finishing sequence frees its slot
//!    immediately, a new arrival never waits for a whole batch to
//!    drain (that is the "continuous" part).
//! 2. **Prefill** newly admitted sequences. With
//!    `prefill_chunk_tokens` set, a prompt is fed in chunks of at
//!    most that many tokens per step (bounded further by
//!    `max_prefill_tokens_per_step` across all sequences), so a
//!    long prompt cannot stall decoding of the sequences already
//!    running — chunkwise prefill. Without it, the whole prompt is
//!    prefilled in the admission step.
//! 3. **Decode**: every active sequence that has finished prefill
//!    generates exactly one token. Sequences that hit EOS or their
//!    length cap finish and leave; the rest step their token.
//!
//! Correctness contract (pinned by tests): a request's tokens are
//! identical to running it alone through `Engine::generate` with
//! the same sampler — batching changes scheduling, never math.
//! Each sequence has its own session, RNG (seeded from its
//! sampler config, like `generate`), and history. Chunkwise
//! prefill feeds the same tokens through `Session::prefill`
//! (which appends at the current position); state updates are
//! identical to one-shot prefill, logits agree to floating-point
//! reassociation in the batched projection matmuls.
//!
//! What this is *not*: sequences still run one `decode_step` at a
//! time on the calling thread — there is no fused batched decode
//! kernel, so this buys scheduling fairness / admission latency,
//! not decode throughput. A batched GEMV over sequences (weights
//! read once for N sequences) is the engine-level follow-up; it
//! needs a `Session`-external batched step API in `engine.rs`,
//! which this module does not reach into. The HTTP server does
//! not use this scheduler yet (it serializes on an engine mutex);
//! wiring it in means replacing that mutex with a scheduler thread
//! owning the engine and per-request reply channels — library API
//! first, server integration as its own change.

use std::collections::VecDeque;

use morel_flow::inference::{sample, SamplerConfig, SamplerRng};
use morel_flow::{Error, Result};

use crate::engine::Session;
use crate::Engine;

/// Feed `ids` into `session` in chunks of at most `chunk_tokens`,
/// returning the next-token logits after the last chunk.
/// Equivalent to one `session.prefill(ids)` call (see module
/// docs); `chunk_tokens == 0` is an error, as is empty `ids`.
pub fn prefill_chunked(
    session: &mut Session<'_>,
    ids: &[usize],
    chunk_tokens: usize,
) -> Result<Vec<f32>> {
    if chunk_tokens == 0 {
        return Err(Error::InvalidArgument(
            "prefill_chunked: chunk_tokens must be >= 1".into(),
        ));
    }
    if ids.is_empty() {
        return Err(Error::InvalidArgument(
            "prefill_chunked: ids must contain at least one token".into(),
        ));
    }
    let mut logits = Vec::new();
    for chunk in ids.chunks(chunk_tokens) {
        logits = session.prefill(chunk)?;
    }
    Ok(logits)
}

/// Scheduler settings.
#[derive(Clone, Copy, Debug)]
pub struct BatchConfig {
    /// Maximum simultaneously active sequences (admission cap).
    pub max_active: usize,
    /// Chunkwise prefill: prompt tokens fed per sequence per step.
    /// `None` prefills the whole prompt in the admission step.
    pub prefill_chunk_tokens: Option<usize>,
    /// Total prefill tokens fed across all sequences per step
    /// (the per-step prefill budget). `None` = unbounded.
    pub max_prefill_tokens_per_step: Option<usize>,
}

impl Default for BatchConfig {
    fn default() -> Self {
        BatchConfig {
            max_active: 4,
            prefill_chunk_tokens: None,
            max_prefill_tokens_per_step: None,
        }
    }
}

/// One generation request for the scheduler.
#[derive(Clone, Debug)]
pub struct BatchRequest {
    pub prompt: Vec<usize>,
    pub max_new_tokens: usize,
    pub sampler: SamplerConfig,
}

impl BatchRequest {
    pub fn greedy(prompt: Vec<usize>, max_new_tokens: usize) -> Self {
        BatchRequest {
            prompt,
            max_new_tokens,
            sampler: SamplerConfig::greedy(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Eos,
    Length,
    Cancelled,
}

/// A completed request.
#[derive(Clone, Debug)]
pub struct BatchResult {
    pub id: u64,
    /// Generated tokens only (EOS included when reason is `Eos`).
    pub tokens: Vec<usize>,
    pub prompt_tokens: usize,
    pub finish_reason: FinishReason,
    /// Scheduler step at which the request was admitted (1-based;
    /// 0 if it was cancelled while still queued).
    pub admitted_step: u64,
    /// Scheduler step at which it finished.
    pub finished_step: u64,
}

/// What happened during one scheduler step, in order.
#[derive(Clone, Debug)]
pub enum BatchEvent {
    Admitted { id: u64 },
    Token { id: u64, token: usize },
    Finished(BatchResult),
}

struct Active<'a> {
    id: u64,
    session: Session<'a>,
    prompt: Vec<usize>,
    /// Prompt tokens already fed; == prompt.len() once prefilled.
    prefill_pos: usize,
    /// Next-token logits once prefill is complete.
    logits: Option<Vec<f32>>,
    generated: Vec<usize>,
    history: Vec<usize>,
    max_new_tokens: usize,
    sampler: SamplerConfig,
    rng: SamplerRng,
    admitted_step: u64,
}

/// Iteration-level scheduler over one engine. Not thread-safe:
/// drive it from one thread (submit between steps, or wrap it in
/// a mutex/channel in front of a scheduler thread).
pub struct ContinuousBatcher<'a> {
    engine: &'a Engine,
    cfg: BatchConfig,
    pending: VecDeque<(u64, BatchRequest)>,
    active: Vec<Active<'a>>,
    next_id: u64,
    step_count: u64,
    completed: u64,
}

impl<'a> ContinuousBatcher<'a> {
    pub fn new(engine: &'a Engine, cfg: BatchConfig) -> Result<Self> {
        if cfg.max_active == 0 {
            return Err(Error::InvalidArgument(
                "ContinuousBatcher: max_active must be >= 1".into(),
            ));
        }
        if cfg.prefill_chunk_tokens == Some(0)
            || cfg.max_prefill_tokens_per_step == Some(0)
        {
            return Err(Error::InvalidArgument(
                "ContinuousBatcher: prefill chunk/budget must be >= 1 when set".into(),
            ));
        }
        Ok(ContinuousBatcher {
            engine,
            cfg,
            pending: VecDeque::new(),
            active: Vec::new(),
            next_id: 1,
            step_count: 0,
            completed: 0,
        })
    }

    /// Queue a request; returns its id. It becomes eligible for
    /// admission at the next step. Validation happens here so a
    /// bad request fails at submit time, not mid-schedule.
    pub fn submit(&mut self, request: BatchRequest) -> Result<u64> {
        let vocab = self.engine.config().vocab;
        if request.prompt.is_empty() {
            return Err(Error::InvalidArgument(
                "ContinuousBatcher::submit: prompt must contain at least one token".into(),
            ));
        }
        if let Some(&tok) = request.prompt.iter().find(|&&t| t >= vocab) {
            return Err(Error::InvalidArgument(format!(
                "ContinuousBatcher::submit: prompt token {tok} out of vocab range {vocab}"
            )));
        }
        if request.max_new_tokens == 0 {
            return Err(Error::InvalidArgument(
                "ContinuousBatcher::submit: max_new_tokens must be >= 1".into(),
            ));
        }
        let s = &request.sampler;
        if !s.temperature.is_finite() || s.temperature < 0.0 {
            return Err(Error::InvalidArgument(
                "ContinuousBatcher::submit: temperature must be finite and >= 0".into(),
            ));
        }
        if !(s.top_p > 0.0 && s.top_p <= 1.0) {
            return Err(Error::InvalidArgument(
                "ContinuousBatcher::submit: top_p must be in (0, 1]".into(),
            ));
        }
        if let Some(p) = s.repetition_penalty {
            if !p.is_finite() || p <= 0.0 {
                return Err(Error::InvalidArgument(
                    "ContinuousBatcher::submit: repetition_penalty must be finite and > 0".into(),
                ));
            }
        }
        if let Some(eos) = s.eos {
            if eos >= vocab {
                return Err(Error::InvalidArgument(format!(
                    "ContinuousBatcher::submit: eos {eos} out of vocab range {vocab}"
                )));
            }
        }
        let id = self.next_id;
        self.next_id += 1;
        self.pending.push_back((id, request));
        Ok(id)
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }
    pub fn active_count(&self) -> usize {
        self.active.len()
    }
    pub fn is_idle(&self) -> bool {
        self.pending.is_empty() && self.active.is_empty()
    }
    pub fn step_count(&self) -> u64 {
        self.step_count
    }
    pub fn completed_count(&self) -> u64 {
        self.completed
    }

    /// Cancel a queued or active request. Returns its result
    /// (reason `Cancelled`, tokens generated so far) or `None` if
    /// the id is unknown / already finished.
    pub fn cancel(&mut self, id: u64) -> Option<BatchResult> {
        if let Some(pos) = self.pending.iter().position(|(pid, _)| *pid == id) {
            let (_, req) = self.pending.remove(pos).unwrap();
            self.completed += 1;
            return Some(BatchResult {
                id,
                tokens: Vec::new(),
                prompt_tokens: req.prompt.len(),
                finish_reason: FinishReason::Cancelled,
                admitted_step: 0,
                finished_step: self.step_count,
            });
        }
        if let Some(pos) = self.active.iter().position(|a| a.id == id) {
            let seq = self.active.remove(pos);
            self.completed += 1;
            return Some(BatchResult {
                id,
                tokens: seq.generated,
                prompt_tokens: seq.prompt.len(),
                finish_reason: FinishReason::Cancelled,
                admitted_step: seq.admitted_step,
                finished_step: self.step_count,
            });
        }
        None
    }

    /// One scheduler iteration: admit, prefill (chunkwise if
    /// configured), decode one token per ready sequence. Returns
    /// the events in the order they happened.
    pub fn step(&mut self) -> Result<Vec<BatchEvent>> {
        self.step_count += 1;
        let step = self.step_count;
        let mut events = Vec::new();

        // 1. Admit.
        while self.active.len() < self.cfg.max_active {
            let Some((id, req)) = self.pending.pop_front() else {
                break;
            };
            events.push(BatchEvent::Admitted { id });
            self.active.push(Active {
                id,
                session: self.engine.session(),
                history: req.prompt.clone(),
                prompt: req.prompt,
                prefill_pos: 0,
                logits: None,
                generated: Vec::new(),
                max_new_tokens: req.max_new_tokens,
                rng: SamplerRng::new(req.sampler.seed),
                sampler: req.sampler,
                admitted_step: step,
            });
        }

        // 2. Prefill (chunkwise within the per-step budget).
        let mut budget = self
            .cfg
            .max_prefill_tokens_per_step
            .unwrap_or(usize::MAX);
        for seq in &mut self.active {
            if seq.logits.is_some() || budget == 0 {
                continue;
            }
            let remaining = seq.prompt.len() - seq.prefill_pos;
            let chunk = remaining
                .min(self.cfg.prefill_chunk_tokens.unwrap_or(remaining))
                .min(budget);
            if chunk == 0 {
                continue;
            }
            let logits = seq
                .session
                .prefill(&seq.prompt[seq.prefill_pos..seq.prefill_pos + chunk])?;
            seq.prefill_pos += chunk;
            budget -= chunk;
            if seq.prefill_pos == seq.prompt.len() {
                seq.logits = Some(logits);
            }
        }

        // 3. Decode one token per ready sequence.
        let mut i = 0;
        while i < self.active.len() {
            if self.active[i].logits.is_none() {
                i += 1;
                continue;
            }
            let seq = &mut self.active[i];
            let logits = seq.logits.take().unwrap();
            let token = sample(&logits, &seq.history, &seq.sampler, &mut seq.rng);
            seq.generated.push(token);
            seq.history.push(token);
            events.push(BatchEvent::Token {
                id: seq.id,
                token,
            });
            let reason = if seq.sampler.eos == Some(token) {
                Some(FinishReason::Eos)
            } else if seq.generated.len() >= seq.max_new_tokens {
                Some(FinishReason::Length)
            } else {
                None
            };
            match reason {
                Some(finish_reason) => {
                    let seq = self.active.remove(i);
                    self.completed += 1;
                    events.push(BatchEvent::Finished(BatchResult {
                        id: seq.id,
                        tokens: seq.generated,
                        prompt_tokens: seq.prompt.len(),
                        finish_reason,
                        admitted_step: seq.admitted_step,
                        finished_step: step,
                    }));
                    // Do not advance i: next sequence shifted down.
                }
                None => {
                    let seq = &mut self.active[i];
                    seq.logits = Some(seq.session.decode_step(token)?);
                    i += 1;
                }
            }
        }
        Ok(events)
    }

    /// Step until no pending or active requests remain, returning
    /// every result in finish order. `max_steps` bounds the loop
    /// (a request needing more steps is left active/pending and
    /// simply absent from the results). For streaming tokens, use
    /// [`step`](Self::step) directly.
    pub fn run_until_idle(&mut self, max_steps: usize) -> Result<Vec<BatchResult>> {
        let mut results = Vec::new();
        for _ in 0..max_steps {
            if self.is_idle() {
                break;
            }
            for event in self.step()? {
                if let BatchEvent::Finished(result) = event {
                    results.push(result);
                }
            }
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EngineConfig, GenerateOptions, QuantConfig};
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

    fn single(engine: &Engine, prompt: &[usize], max_new: usize) -> Vec<usize> {
        engine
            .generate(
                prompt,
                &GenerateOptions {
                    max_new_tokens: max_new,
                    sampler: SamplerConfig::greedy(),
                    ..GenerateOptions::default()
                },
                &mut |_| true,
            )
            .unwrap()
            .tokens
    }

    #[test]
    fn batched_greedy_matches_single_sequence() {
        let engine = tiny_engine();
        let prompts: Vec<Vec<usize>> = vec![
            vec![10, 20, 30],
            vec![1, 2, 3, 4, 5, 6, 7],
            vec![200, 201],
            vec![42],
        ];
        let mut batcher = ContinuousBatcher::new(
            &engine,
            BatchConfig {
                max_active: 2,
                ..BatchConfig::default()
            },
        )
        .unwrap();
        let mut ids = Vec::new();
        for prompt in &prompts {
            ids.push(batcher.submit(BatchRequest::greedy(prompt.clone(), 10)).unwrap());
        }
        let results = batcher.run_until_idle(1000).unwrap();
        assert_eq!(results.len(), prompts.len());
        assert!(batcher.is_idle());
        for (id, prompt) in ids.iter().zip(&prompts) {
            let result = results.iter().find(|r| r.id == *id).unwrap();
            assert_eq!(result.tokens, single(&engine, prompt, 10), "prompt {prompt:?}");
            assert_eq!(result.finish_reason, FinishReason::Length);
        }
    }

    #[test]
    fn staggered_submission_and_slot_reuse() {
        let engine = tiny_engine();
        let mut batcher = ContinuousBatcher::new(
            &engine,
            BatchConfig {
                max_active: 1,
                ..BatchConfig::default()
            },
        )
        .unwrap();
        let first = batcher.submit(BatchRequest::greedy(vec![10, 20], 3)).unwrap();
        // Two steps: first request admitted and decoding.
        let events = batcher.step().unwrap();
        assert!(matches!(events[0], BatchEvent::Admitted { id } if id == first));
        batcher.step().unwrap();
        // Submit while busy: queues, admitted only after first finishes.
        let second = batcher.submit(BatchRequest::greedy(vec![30, 40, 50], 4)).unwrap();
        assert_eq!(batcher.pending_count(), 1);
        let results = batcher.run_until_idle(100).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].id, first);
        assert_eq!(results[1].id, second);
        assert!(results[1].admitted_step > results[0].finished_step - 1);
        assert_eq!(results[0].tokens, single(&engine, &[10, 20], 3));
        assert_eq!(results[1].tokens, single(&engine, &[30, 40, 50], 4));
    }

    #[test]
    fn eos_finishes_early_and_frees_slot() {
        let engine = tiny_engine();
        let prompt = vec![7usize, 8, 9];
        let greedy = single(&engine, &prompt, 12);
        // EOS = first greedy token: the request must finish after
        // one token (EOS included) despite max_new_tokens=12, and
        // the queued second request then runs to completion.
        let mut sampler = SamplerConfig::greedy();
        sampler.eos = Some(greedy[0]);
        let mut batcher = ContinuousBatcher::new(
            &engine,
            BatchConfig {
                max_active: 1,
                ..BatchConfig::default()
            },
        )
        .unwrap();
        let first = batcher
            .submit(BatchRequest {
                prompt: prompt.clone(),
                max_new_tokens: 12,
                sampler,
            })
            .unwrap();
        let second = batcher
            .submit(BatchRequest::greedy(vec![3, 4], 5))
            .unwrap();
        let results = batcher.run_until_idle(100).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].id, first);
        assert_eq!(results[0].tokens, greedy[..1]);
        assert_eq!(results[0].finish_reason, FinishReason::Eos);
        assert_eq!(results[1].id, second);
        assert_eq!(results[1].tokens, single(&engine, &[3, 4], 5));
    }

    #[test]
    fn chunkwise_prefill_matches_one_shot() {
        let engine = tiny_engine();
        let prompt: Vec<usize> = (0..40).map(|i| (i * 37 + 11) % 256).collect();
        let mut a = engine.session();
        let logits_a = a.prefill(&prompt).unwrap();
        for chunk in [1usize, 7, 16, 40, 100] {
            let mut b = engine.session();
            let logits_b = prefill_chunked(&mut b, &prompt, chunk).unwrap();
            let max_diff = logits_a
                .iter()
                .zip(&logits_b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-3, "chunk {chunk}: logits diff {max_diff}");
            assert_eq!(a.position(), b.position());
        }
        assert!(prefill_chunked(&mut a, &prompt, 0).is_err());
        assert!(prefill_chunked(&mut a, &[], 4).is_err());
    }

    #[test]
    fn chunkwise_prefill_in_scheduler_matches_single() {
        let engine = tiny_engine();
        let long_prompt: Vec<usize> = (0..35).map(|i| (i * 13 + 5) % 256).collect();
        let short_prompt = vec![3usize, 4];
        let mut batcher = ContinuousBatcher::new(
            &engine,
            BatchConfig {
                max_active: 2,
                prefill_chunk_tokens: Some(8),
                max_prefill_tokens_per_step: Some(10),
            },
        )
        .unwrap();
        let long_id = batcher
            .submit(BatchRequest::greedy(long_prompt.clone(), 8))
            .unwrap();
        let short_id = batcher
            .submit(BatchRequest::greedy(short_prompt.clone(), 8))
            .unwrap();
        // First step: prefill budget 10 feeds 8 of long + 2 of
        // short; short is ready and decodes while long still
        // prefills — the chunkwise property.
        let events = batcher.step().unwrap();
        let short_decoded = events
            .iter()
            .any(|e| matches!(e, BatchEvent::Token { id, .. } if *id == short_id));
        let long_decoded = events
            .iter()
            .any(|e| matches!(e, BatchEvent::Token { id, .. } if *id == long_id));
        assert!(short_decoded, "short request should decode in step 1: {events:?}");
        assert!(!long_decoded, "long request still prefilling in step 1");
        let mut results = Vec::new();
        for event in events {
            if let BatchEvent::Finished(r) = event {
                results.push(r);
            }
        }
        results.extend(batcher.run_until_idle(1000).unwrap());
        let long = results.iter().find(|r| r.id == long_id).unwrap();
        let short = results.iter().find(|r| r.id == short_id).unwrap();
        assert_eq!(long.tokens, single(&engine, &long_prompt, 8));
        assert_eq!(short.tokens, single(&engine, &short_prompt, 8));
    }

    #[test]
    fn cancel_queued_and_active() {
        let engine = tiny_engine();
        let mut batcher = ContinuousBatcher::new(
            &engine,
            BatchConfig {
                max_active: 1,
                ..BatchConfig::default()
            },
        )
        .unwrap();
        let a = batcher.submit(BatchRequest::greedy(vec![1, 2], 20)).unwrap();
        let b = batcher.submit(BatchRequest::greedy(vec![3, 4], 20)).unwrap();
        batcher.step().unwrap();
        let cancelled_b = batcher.cancel(b).unwrap();
        assert_eq!(cancelled_b.finish_reason, FinishReason::Cancelled);
        assert!(cancelled_b.tokens.is_empty());
        let cancelled_a = batcher.cancel(a).unwrap();
        assert_eq!(cancelled_a.tokens.len(), 1);
        assert!(batcher.cancel(9999).is_none());
        assert!(batcher.is_idle());
    }

    #[test]
    fn submit_validation() {
        let engine = tiny_engine();
        let mut batcher = ContinuousBatcher::new(&engine, BatchConfig::default()).unwrap();
        assert!(batcher.submit(BatchRequest::greedy(vec![], 4)).is_err());
        assert!(batcher.submit(BatchRequest::greedy(vec![9999], 4)).is_err());
        assert!(batcher.submit(BatchRequest::greedy(vec![1], 0)).is_err());
        assert!(ContinuousBatcher::new(
            &engine,
            BatchConfig { max_active: 0, ..BatchConfig::default() }
        )
        .is_err());
    }
}
