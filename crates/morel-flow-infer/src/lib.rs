//! morel-flow-infer — full-stack CPU inference sub-library for
//! MoreLFlow: load a model, quantize it, generate fast on a small
//! host, serve it.
//!
//! Hand-written quantized kernels and runtime for decode-heavy LLM
//! inference, zero dependencies beyond the parent `morel-flow` crate:
//!
//! - [`quant`]: symmetric group-wise int8/int4 weight quantization with
//!   decode-optimized GEMV (scalar / AVX2+FMA / AVX512 / AVX512-VNNI,
//!   runtime dispatched) and batched GEMM.
//! - [`pool`]: resident worker thread pool; work is fanned out over
//!   contiguous index ranges with a blocking completion guarantee.
//! - [`model`]: quantized model representation + MFQI file format.
//! - [`engine`]: generation engine (prefill/decode, delta-state + KV
//!   caches) over [`model`].
//! - [`speculative`]: speculative decoding (n-gram + draft model)
//!   with exact delta-state/KV rollback.
//! - [`bpe`]: SporePiece BPE tokenizer (HF `tokenizer.json`,
//!   ByteLevel + GPT-2/GPT-4 pre-tokenization, zero dependencies).
//! - [`beam`]: beam search with length penalty over the public
//!   session API.
//! - [`batch`]: continuous batching (iteration-level scheduling)
//!   and chunkwise prefill.
//! - [`config`]: layered configuration (file < env < CLI).
//! - [`server`]: hand-written HTTP service, OpenAI-compatible
//!   `/v1/chat/completions` + `/v1/completions` with SSE streaming.
//!
//! The `morel-infer` binary (generate / quantize / bench / serve /
//! info) sits on top of these. Target: 0.3B MoreLFlash quantized
//! decode >= 100 tok/s on a 4-core / 4 GB host, ahead of llama.cpp
//! under matched conditions — a target, not yet a measured claim;
//! see the crate README for the bandwidth accounting and the
//! comparison protocol.

pub mod batch;
pub mod beam;
pub mod bpe;
pub mod config;
pub mod engine;
pub mod model;
pub mod pool;
pub mod quant;
pub mod server;
pub mod speculative;

pub use batch::{BatchConfig, BatchEvent, BatchRequest, BatchResult, ContinuousBatcher, FinishReason};
pub use beam::{beam_search, BeamHypothesis, BeamOptions, BeamOutput};
pub use bpe::{BpeIncrementalDecoder, BpeTokenizer, PreTokenizer};
pub use engine::{Engine, EngineConfig, GenerateOptions, GenerateOutput, GenerateStats, Session};
pub use model::{QuantConfig, QuantizedModel};
pub use pool::ThreadPool;
pub use quant::{QuantKind, QuantizedMatrix};
