<div align="center">

# MoreLFlow

### Hand-written kernels. ROCm-first. PyTorch-shaped. Pure Rust.

**A deep-learning framework where every core operator is written by hand —**
no Triton, no rocBLAS, no MIOpen, no ATen delegation in the hot path.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-zero--dependency-orange.svg)](Cargo.toml)
[![ROCm](https://img.shields.io/badge/ROCm-hand--written%20HIP-red.svg)](kernels/hip)
[![MoreL AI](https://img.shields.io/badge/by-MoreL%20AI%20%2F%20%E5%A2%A8%E7%90%86AI-brightgreen.svg)](https://morel.run)

[Architecture](#architecture) · [Quick start](#quick-start) · [Status](#status--honest-version) · [Docs](#documentation) · [MoreL Flash](https://github.com/morel-ai-lab/morel-flash)

</div>

---

## Why MoreLFlow

Most frameworks are wrappers around vendor libraries. MoreLFlow is the
opposite bet: **write the kernels yourself, fuse aggressively, and own
every byte that crosses HBM.**

| | MoreLFlow | Typical framework |
|---|---|---|
| Core kernels | Hand-written HIP (`kernels/hip/`) | Vendor libraries / Triton |
| Fusion | Delta-rule, FlashAttention, CE, AdamW fused by hand | Compiler-generated, opaque |
| API shape | PyTorch-like: `Tensor` · autograd · `nn.Module` · `functional` · `optim` | — |
| Dependencies | **Zero Rust dependencies** | Hundreds |
| Built-in model | MoreL Flash (decayaf, 290.7M params) | Bring your own |
| Inference | int4/int8/FP8 quant, speculative decoding, HTTP/SSE server | Separate stack |
| Failure mode | Hard error if hipcc is missing — never silent CPU fallback | Silent fallbacks |

Write your own architecture the way you would in PyTorch, or improve the
built-in MoreL Flash — the low-level operators, the `nn` layer, and the
high-level model/trainer are all yours to mix.

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│  High level    MoreL Flash (decayaf) · Trainer · Engine      │
├──────────────────────────────────────────────────────────────┤
│  Mid level     nn.Module · Parameter · functional · optim    │
├──────────────────────────────────────────────────────────────┤
│  Low level     Tensor · autograd · Device dispatch           │
├───────────────────────────────┬──────────────────────────────┤
│  ROCm (primary)               │  CPU (optimized)             │
│  hand-written HIP kernels     │  SIMD + multithread          │
│  WMMA/MFMA GEMM · fused AdamW │  int4 VNNI inference         │
│  delta chunkwise · FlashAttn  │  mmap zero-copy weights      │
└───────────────────────────────┴──────────────────────────────┘
        crates/morel-flow-infer — full-stack inference:
        quantization · speculative decoding · CLI · OpenAI-style HTTP/SSE
```

**Design rules**

- **No delegation in the hot path.** If it runs per-token, we wrote it.
- **Stability is a feature.** Checkpoint preflight, NaN guards, watchdog,
  atomic writes with CRC — built for multi-day training runs that must
  not die at 3 a.m.
- **Honest numbers.** Targets are labelled targets; measured numbers
  carry their configuration. See [Status](#status--honest-version).

## Highlights

- **Hand-written HIP kernels** — vectorized (`float4`/`bf162`), wavefront
  reductions, WMMA/MFMA/tiled GEMM dispatch, fused epilogues
  (residual/bias/bf16-out), caching allocator, HIP Graph path.
- **Delta-rule memory, fused** — the chunkwise delta update at the heart
  of [MoreL Flash](https://github.com/morel-ai-lab/morel-flash), plus
  FlashAttention and fused cross-entropy.
- **PyTorch-shaped API** — `Tensor`, autograd, `nn.Module`, `Parameter`,
  `functional`, AdamW/SGD/Muon, `state_dict`, safetensors interop, and a
  PyTorch compatibility layer for porting Transformer LMs.
- **Training module** — gradient accumulation, clipping, non-finite step
  skipping, warmup+cosine schedules, mmap `.bin` datasets, MFCK
  checkpoints (weights + optimizer + RNG + step), and bidirectional
  PyTorch checkpoint conversion — verified byte-identical on a real
  290.7M-parameter checkpoint, optimizer moments included.
- **Inference sub-library** — int4/int8/FP8 quantization, SporePiece BPE,
  beam search, continuous batching, chunkwise prefill, speculative
  decoding with delta-state rollback, CLI and OpenAI-compatible HTTP/SSE.
  The 0.3B model quantizes to a 157 MB int4 file, loads in ~144 ms, and
  peaks at ~186 MiB RSS.
- **CPU taken seriously** — SIMD/multithread kernels; on a shared VM the
  int4 decoder runs ~36 tok/s for the 0.3B model (absolute numbers are
  machine-dependent; the 100 tok/s on 4-core/4 GB target is not yet met).

## Quick start

```bash
git clone https://github.com/morel-ai-lab/morelflow.git
cd morelflow

cargo test -p morel-flow                    # CPU test suite
cargo run --example custom_arch             # write your own architecture, train it
cargo run --example improve_morel           # improve the built-in MoreL Flash
cargo run --release --example train_morel   # tiny real training + checkpoint resume
cargo run --release --example generate      # incremental-state generation, streaming
```

### ROCm

Requires ROCm and an AMD GPU (W7900D = `gfx1100` by default,
MI300X = `gfx942`):

```bash
MOREL_FLOW_ARCH=gfx1100 cargo run --release --features rocm --example rocm_bench
MOREL_FLOW_ARCH=gfx1100 cargo run --release --features rocm --example rocm_train_step -- --check
MOREL_FLOW_ARCH=gfx1100 cargo run --release --features rocm --example rocm_train_step -- --train
python benchmarks/pytorch_rocm_baseline.py --mode train --compile   # baseline column
```

Enabling the `rocm` feature without hipcc is a **hard error** — MoreLFlow
never silently falls back to CPU.

## Status — honest version

> **ROCm kernels compile with real hipcc on a W7900D (gfx1100), but have
> not yet run end-to-end on a GPU.** No GPU throughput numbers are
> claimed. The hard target — **≥30,000 tok/s training MoreL Flash
> (seq 2048, micro-batch 8, accum 16, bf16) on W7900D**, vs. a
> PyTorch-ROCm baseline of ~18k tok/s — is an acceptance line, not a
> result. First GPU step when a card is free: `rocm_train_step --check`
> for loss/grad/AdamW alignment, then `--train` for the first tok/s.

What *is* verified today:

- 326 tests passing (2026-12-18), zero Rust dependencies.
- Loss alignment with PyTorch on identical tokens: **11.692370 vs
  11.692376** (diff 6e-6).
- Checkpoint conversion byte-identical in both directions, including
  384 optimizer-moment tensors.
- CPU inference, quantization, speculative decoding, and the HTTP
  server running end to end.

## Documentation

| Doc | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Overall design |
| [docs/FRAMEWORK.md](docs/FRAMEWORK.md) | Platform positioning, PyTorch comparison, not-yet list |
| [docs/LAYERS.md](docs/LAYERS.md) | Three-layer API |
| [docs/TRAINING.md](docs/TRAINING.md) | Trainer, data, checkpoints, takeover |
| [docs/INFERENCE.md](docs/INFERENCE.md) | Generation and the inference sub-library |
| [docs/BENCHMARK.md](docs/BENCHMARK.md) | Fair-comparison protocol, launch audit |
| [docs/ROCM_VALIDATION.md](docs/ROCM_VALIDATION.md) | On-card validation checklist and criteria |
| [docs/STABILITY.md](docs/STABILITY.md) | Long-run stability checklist |
| [docs/TORCH_COMPAT.md](docs/TORCH_COMPAT.md) | PyTorch compatibility layer |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Roadmap |

## The MoreL ecosystem

- **[MoreL Flash](https://github.com/morel-ai-lab/morel-flash)** — linear-time
  language-model research: delta-rule matrix memory with decay, ~93%
  synthetic recall flat to T128, real-text seq-4096 loss essentially tied
  with a same-spec Transformer.
- **SporePiece** — byte-level BPE tokenizers (32K / 128K), trained from scratch.
- **SporeChat** — Chinese–English SFT data.
- **[morel.run](https://morel.run)** — paper, blog, live training panel.

## License

MIT — see [LICENSE](LICENSE). Built by **MoreL AI / 墨理AI**.
Questions: hello@morel.run
