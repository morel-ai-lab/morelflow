//! CPU benchmark: `cargo run --release --example cpu_bench`
//!
//! Adaptive timing: one probe run; if it is fast (<200ms) we warm up and
//! take the median of enough reps to cover ~0.5s; if a single run is slow
//! (>1.5s, e.g. the pre-optimization naive GEMM) it is reported as-is
//! with reps=1. Same code before/after optimization = same protocol.
//! Env: MOREL_FLOW_THREADS controls library thread count (reported).

use std::hint::black_box;
use std::time::Instant;

use morel_flow::cpu;
use morel_flow::models::{MoreLFlash, MoreLFlashConfig};
use morel_flow::optim::AdamW;
use morel_flow::{Module, Tensor};

fn fill(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

/// Returns (median seconds, reps).
fn bench<F: FnMut()>(mut f: F) -> (f64, usize) {
    let t = Instant::now();
    f();
    let probe = t.elapsed().as_secs_f64();
    if probe > 1.5 {
        return (probe, 1);
    }
    // warmup
    f();
    let reps = ((0.5 / probe.max(1e-6)).ceil() as usize).clamp(3, 200);
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        f();
        times.push(t.elapsed().as_secs_f64());
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (times[reps / 2], reps)
}

fn row(name: &str, secs: f64, reps: usize, gflops: Option<f64>, extra: &str) {
    match gflops {
        Some(g) => println!(
            "{name:<44} {:>9.3} ms  reps={reps:<3} {:>8.2} GFLOPS  {extra}",
            secs * 1e3,
            g / secs
        ),
        None => println!("{name:<44} {:>9.3} ms  reps={reps:<3} {extra}", secs * 1e3),
    }
}

fn gemm_bench(name: &str, m: usize, n: usize, k: usize, trans_b: bool) {
    let a = fill(m * k, 11);
    let b = fill(k * n, 22);
    let mut out = vec![0.0f32; m * n];
    let (secs, reps) = bench(|| {
        cpu::gemm(&a, &b, &mut out, m, n, k, trans_b).unwrap();
        black_box(&out);
    });
    row(name, secs, reps, Some(2.0 * m as f64 * n as f64 * k as f64 / 1e9), "");
}

fn main() {
    let threads = std::env::var("MOREL_FLOW_THREADS").unwrap_or_else(|_| "auto".into());
    println!(
        "cpu_bench: MOREL_FLOW_THREADS={threads} available_parallelism={:?}",
        std::thread::available_parallelism().map(|v| v.get())
    );

    let only = std::env::var("MOREL_BENCH_ONLY").unwrap_or_default();
    let want = |name: &str| only.is_empty() || only.split(',').any(|w| w == name);
    if want("gemm") {
    // ---- GEMM / matmul (cpu::gemm; M x K @ K x N, or trans_b: K x N stored [N,K])
    gemm_bench("gemm 512x1024x1024", 512, 1024, 1024, false);
    gemm_bench("gemm 2048x1024x2816 (gate_up-ish)", 2048, 2816, 1024, false);
    gemm_bench("gemm 2048x2816x1024 (down-ish)", 2048, 1024, 2816, false);
    gemm_bench("gemm 512x1024x8192 (logits, shrunk vocab)", 512, 8192, 1024, false);
    gemm_bench("gemm trans_b 2048x1024x2816 (Linear)", 2048, 2816, 1024, true);
    gemm_bench("gemm trans_b 2048x2816x1024 (Linear)", 2048, 1024, 2816, true);
    gemm_bench("gemm trans_b 512x1024x8192 (head, shrunk)", 512, 8192, 1024, true);

    // Tensor-level matmul (the path models actually take on CPU).
    {
        let a = Tensor::from_slice(&fill(512 * 1024, 33), &[512, 1024]);
        let b = Tensor::from_slice(&fill(1024 * 1024, 44), &[1024, 1024]);
        let (secs, reps) = bench(|| {
            black_box(a.matmul(&b).data()[0]);
        });
        row("Tensor::matmul 512x1024x1024 (no_grad-ish)", secs, reps,
            Some(2.0 * 512.0 * 1024.0 * 1024.0 / 1e9), "");
    }

    }
    if want("bf16") {
    // ---- bf16 GEMM
    {
        let (m, n, k) = (2048, 2816, 1024);
        let a = cpu::bf16::from_f32_slice(&fill(m * k, 55));
        let b = cpu::bf16::from_f32_slice(&fill(k * n, 66));
        let mut out = vec![0.0f32; m * n];
        let (secs, reps) = bench(|| {
            cpu::gemm_bf16(&a, &b, &mut out, m, n, k, true).unwrap();
            black_box(&out);
        });
        row("gemm_bf16 trans_b 2048x1024x2816", secs, reps,
            Some(2.0 * m as f64 * n as f64 * k as f64 / 1e9), "");
        // conversion
        let src = fill(4_194_304, 77);
        let (secs, reps) = bench(|| {
            black_box(cpu::bf16::from_f32_slice(&src).len());
        });
        row("bf16 from_f32_slice 4M", secs, reps, None,
            &format!("{:.0} Melem/s", 4_194_304.0 / secs / 1e6));
    }

    }
    if want("ops") {
    // ---- norms / elementwise / softmax / CE
    for (rows, cols) in [(512usize, 1024usize), (2048, 1024)] {
        let x = fill(rows * cols, 88);
        let w = fill(cols, 99);
        let mut out = vec![0.0f32; rows * cols];
        let (secs, reps) = bench(|| {
            cpu::rms_norm(&x, &w, &mut out, rows, cols, 1e-5).unwrap();
            black_box(&out);
        });
        row(&format!("rms_norm {rows}x{cols}"), secs, reps, None,
            &format!("{:.2} GB/s", (rows * cols * 4 * 2) as f64 / secs / 1e9));
        let mut residual = x.clone();
        let (secs, reps) = bench(|| {
            cpu::fused_add_rms_norm(&x, &mut residual, &w, &mut out, rows, cols, 1e-5).unwrap();
            black_box(&out);
        });
        row(&format!("fused_add_rms_norm {rows}x{cols}"), secs, reps, None,
            &format!("{:.2} GB/s", (rows * cols * 4 * 3) as f64 / secs / 1e9));
    }
    {
        let n = 2048 * 2816;
        let gate = fill(n, 111);
        let up = fill(n, 222);
        let mut out = vec![0.0f32; n];
        let (secs, reps) = bench(|| {
            cpu::silu_mul(&gate, &up, &mut out).unwrap();
            black_box(&out);
        });
        row("silu_mul 2048x2816", secs, reps, None,
            &format!("{:.0} Melem/s", n as f64 / secs / 1e6));
    }
    {
        let (rows, cols) = (512usize, 8192usize);
        let x = fill(rows * cols, 333);
        let mut out = vec![0.0f32; rows * cols];
        let (secs, reps) = bench(|| {
            cpu::softmax_rows(&x, &mut out, rows, cols).unwrap();
            black_box(&out);
        });
        row("softmax_rows 512x8192", secs, reps, None,
            &format!("{:.0} Melem/s", (rows * cols) as f64 / secs / 1e6));
        let targets: Vec<u32> = (0..rows).map(|i| (i * 37 % cols) as u32).collect();
        let mut probs = vec![0.0f32; rows * cols];
        let mut loss = vec![0.0f32; rows];
        let (secs, reps) = bench(|| {
            cpu::cross_entropy(&x, &targets, &mut probs, &mut loss, rows, cols).unwrap();
            black_box(&loss);
        });
        row("cross_entropy 512x8192", secs, reps, None,
            &format!("{:.0} Melem/s", (rows * cols) as f64 / secs / 1e6));
    }

    }
    if want("model") {
    // ---- model forward / train step
    model_bench("tiny", MoreLFlashConfig::tiny(), 8, 128);
    model_bench(
        "medium",
        MoreLFlashConfig {
            vocab: 8192,
            d: 256,
            layers: 4,
            heads: 8,
            ffn: 704,
            chunk: 32,
            ..MoreLFlashConfig::default()
        },
        2,
        256,
    );
    }
}

fn model_bench(name: &str, cfg: MoreLFlashConfig, batch: usize, seq: usize) {
    let tokens = batch * seq;
    let model = MoreLFlash::new(cfg.clone());
    let ids: Vec<usize> = (0..tokens).map(|i| (i * 7919) % cfg.vocab).collect();
    let targets: Vec<usize> = (0..tokens).map(|i| (i * 104729 + 1) % cfg.vocab).collect();
    println!(
        "-- model {name}: vocab={} d={} layers={} heads={} ffn={} chunk={} batch={batch} seq={seq} params={}",
        cfg.vocab, cfg.d, cfg.layers, cfg.heads, cfg.ffn, cfg.chunk, model.num_params()
    );
    let (secs, reps) = bench(|| {
        morel_flow::no_grad(|| {
            let (_logits, loss) = model.forward_with_loss(&ids, &targets, batch, seq);
            black_box(loss.item());
        });
    });
    row(&format!("model {name} forward (no_grad)"), secs, reps, None,
        &format!("{:.0} tok/s", tokens as f64 / secs));
    let (secs, reps) = bench(|| {
        let (_logits, loss) = model.forward_with_loss(&ids, &targets, batch, seq);
        black_box(loss.item());
    });
    row(&format!("model {name} forward (grad graph)"), secs, reps, None,
        &format!("{:.0} tok/s", tokens as f64 / secs));
    // train step: fwd + bwd + AdamW
    let mut opt = AdamW::new(model.parameters(), 1e-3, (0.9, 0.999), 1e-8, 0.0);
    let (secs, reps) = bench(|| {
        opt.zero_grad();
        let (_logits, loss) = model.forward_with_loss(&ids, &targets, batch, seq);
        loss.backward();
        opt.step();
        black_box(loss.item());
    });
    row(&format!("model {name} train step fwd+bwd+adamw"), secs, reps, None,
        &format!("{:.0} tok/s", tokens as f64 / secs));
}
