//! # MoreLFlow
//!
//! Hand-written, ROCm-first high-performance operators, driven from Rust.
//!
//! The bet: on AMD GPUs, a small set of fused, hand-written HIP kernels for
//! the operators a transformer actually spends its time in (RMSNorm with the
//! residual add fused in, SwiGLU, softmax, and eventually MFMA GEMM and the
//! MoreL Flash delta-rule recurrence) can beat the same operators dispatched
//! op-by-op through PyTorch on ROCm, because fusion removes whole passes
//! over HBM and whole kernel launches that a framework cannot remove for you.
//!
//! Ground rules, enforced by the layout of this crate:
//! - **Pure hand-written operators.** Core ops live in `kernels/hip/` and are
//!   written by hand. No Triton, no rocBLAS/MIOpen delegation, no ATen.
//! - **ROCm first.** Wavefront-aware reductions (wave32 RDNA / wave64 CDNA),
//!   float4 vectorized access, arch selected at build time
//!   (`MOREL_FLOW_ARCH`, default `gfx1100`).
//! - **Correctness oracle included.** [`cpu`] holds plain reference
//!   implementations; every GPU kernel must match them.
//! - **No silent fallback.** Building with `--features rocm` without hipcc
//!   is a hard error, and performance claims require the protocol in
//!   `docs/BENCHMARK.md` (same shapes, same dtype, warmed up, synchronized).
//!
//! On top of the kernels sits a PyTorch-shaped framework layer
//! ([`tensor`]/[`nn`]/[`functional`]/[`optim`]) so architectures can be
//! written and improved the PyTorch way, with the current MoreL Flash
//! (decayaf) built in as [`models::MoreLFlash`]. ROCm is the primary
//! compute platform; CPU is the local test/correctness oracle only.
//! See `docs/FRAMEWORK.md`.
//!
//! Status: framework + built-in model + expanded hand-written HIP kernels
//! (persistent device buffers, device backward, fused chains wired into
//! the model, WMMA/MFMA bf16 GEMM dispatch, fused device AdamW) are in
//! and CPU-tested, plus a training module ([`train`]/[`data`]: Trainer,
//! warmup+cosine schedule, .bin token data, checkpoint/resume, eval)
//! and an inference module ([`inference`]: generate with delta-state /
//! KV caches, samplers, tokenizer trait). HIP kernels compile with real
//! hipcc for gfx1100 but have not run on GPU yet; no GPU benchmark
//! numbers against PyTorch-ROCm are claimed.

pub mod adamw_ref;
pub mod bf16;
pub mod cpu;

pub(crate) mod cpu_simd;
pub mod data;
pub mod error;
pub mod functional;
pub mod gemm_select;
pub mod inference;
pub mod log;
pub mod models;
pub mod nn;
pub mod optim;
pub mod safetensors;
pub mod stability;
pub mod tensor;
pub mod torch_compat;
pub mod torch_import;
pub mod train;

#[cfg(feature = "rocm")]
pub mod rocm;

pub use error::{Error, Result};
pub use nn::{Module, Parameter};
pub use tensor::{no_grad, DType, Device, Tensor};
