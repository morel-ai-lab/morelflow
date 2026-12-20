//! ROCm correctness + benchmark suite, run on the GPU machine:
//!
//! ```text
//! MOREL_FLOW_ARCH=gfx1100 cargo run --release --features rocm \
//!     --example rocm_bench        # gfx942 for MI300X
//! ```
//!
//! Part 1 checks every kernel against the CPU reference in `src/cpu.rs`
//! (odd sizes included, to hit scalar/boundary paths) and prints
//! max-abs-error PASS/FAIL per op. Part 2 times the shapes in
//! `benchmarks/pytorch_rocm_baseline.py` under the protocol in
//! `docs/BENCHMARK.md`: warmup >= 25, >= 100 timed iterations, median,
//! end-to-end synchronized timing (launch overhead included).
//! Exit code is non-zero if any correctness check fails.
//! `--check-only` runs Part 1 (correctness) and skips all timing —
//! that is the gate scripts/rocm_validate.sh uses before throughput;
//! the full timing suite is opt-in there (`--with-bench-timing`)
//! because the 30k-shape timing loops are long. Either way the last
//! line is a JSON summary {"mode":"rocm_bench",...} for scripts.
//! `MOREL_FLOW_GEMM_CFG` / `MOREL_FLOW_DELTA_CFG` are read once per
//! process by dispatch/the HIP host entries, so tier sweeps run one
//! process per value; the values in force are printed at startup.
//!
//! Without `--features rocm` this example is a stub that says so; it
//! never silently falls back to CPU numbers.

#[cfg(feature = "rocm")]
mod bench {
    use std::time::Instant;

    use morel_flow::bf16::{from_f32_slice, to_f32_slice, Bf16};
    use morel_flow::{cpu, rocm};

    const WARMUP: usize = 25;
    const ITERS: usize = 100;

    /// Deterministic pseudo-random values in [-1, 1).
    fn rand_vec(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
            })
            .collect()
    }

    fn dev(host: &[f32]) -> rocm::DeviceBuffer {
        rocm::DeviceBuffer::from_host(host).expect("hipMalloc/copy f32")
    }

    fn dev_bf16(host: &[Bf16]) -> rocm::DeviceBufferU16 {
        rocm::DeviceBufferU16::from_host_bf16(host).expect("hipMalloc/copy bf16")
    }

    fn host(buf: &rocm::DeviceBuffer) -> Vec<f32> {
        rocm::synchronize().expect("synchronize");
        let mut v = vec![0.0f32; buf.len()];
        buf.copy_to_host(&mut v).expect("copy to host");
        v
    }

    fn host_bf16(buf: &rocm::DeviceBufferU16) -> Vec<f32> {
        rocm::synchronize().expect("synchronize");
        let mut v = vec![Bf16::ZERO; buf.len()];
        buf.copy_to_host_bf16(&mut v).expect("copy bf16 to host");
        to_f32_slice(&v)
    }

    fn check(name: &str, got: &[f32], want: &[f32], tol: f32, failures: &mut usize) {
        assert_eq!(got.len(), want.len(), "{name}: length mismatch");
        let mut max_err = 0.0f32;
        let mut bad = false;
        for (g, w) in got.iter().zip(want) {
            if !g.is_finite() && w.is_finite() {
                bad = true;
            }
            max_err = max_err.max((g - w).abs());
        }
        let pass = !bad && max_err <= tol;
        if !pass {
            *failures += 1;
        }
        println!(
            "check {name:<44} max_abs_err {max_err:.3e} tol {tol:.0e} {}",
            if pass { "PASS" } else { "FAIL" }
        );
    }

    fn bench(name: &str, mut launch: impl FnMut()) {
        for _ in 0..WARMUP {
            launch();
        }
        rocm::synchronize().expect("synchronize warmup");
        let mut samples = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            rocm::synchronize().expect("synchronize");
            let t0 = Instant::now();
            launch();
            rocm::synchronize().expect("synchronize");
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("{name:<44} median {:9.2} us", samples[samples.len() / 2]);
    }

    fn correctness(failures: &mut usize) {
        println!("== correctness vs CPU reference ==");

        // rms_norm / fused / silu / softmax, odd cols hit scalar paths.
        for &(rows, cols) in &[(3usize, 37usize), (4, 64)] {
            let x = rand_vec(rows * cols, 11);
            let w = rand_vec(cols, 12);
            let (dx, dw) = (dev(&x), dev(&w));
            let mut dout = dev(&vec![0.0; rows * cols]);
            rocm::rms_norm(&dx, &dw, &mut dout, rows, cols, 1e-6).unwrap();
            let mut want = vec![0.0; rows * cols];
            cpu::rms_norm(&x, &w, &mut want, rows, cols, 1e-6).unwrap();
            check(&format!("rms_norm f32 {rows}x{cols}"), &host(&dout), &want, 1e-5, failures);

            let residual = rand_vec(rows * cols, 13);
            let mut dres = dev(&residual);
            rocm::fused_add_rms_norm(&dx, &mut dres, &dw, &mut dout, rows, cols, 1e-6).unwrap();
            let mut want_res = residual.clone();
            cpu::fused_add_rms_norm(&x, &mut want_res, &w, &mut want, rows, cols, 1e-6).unwrap();
            check(&format!("fused_add_rms_norm f32 {rows}x{cols}"), &host(&dout), &want, 1e-5, failures);
            check(&format!("fused residual {rows}x{cols}"), &host(&dres), &want_res, 1e-6, failures);

            rocm::softmax_rows(&dx, &mut dout, rows, cols).unwrap();
            cpu::softmax_rows(&x, &mut want, rows, cols).unwrap();
            check(&format!("softmax_rows f32 {rows}x{cols}"), &host(&dout), &want, 1e-6, failures);
        }
        {
            let n = 999;
            let gate = rand_vec(n, 14);
            let up = rand_vec(n, 15);
            let mut dout = dev(&vec![0.0; n]);
            rocm::silu_mul(&dev(&gate), &dev(&up), &mut dout).unwrap();
            let mut want = vec![0.0; n];
            cpu::silu_mul(&gate, &up, &mut want).unwrap();
            check("silu_mul f32 n=999", &host(&dout), &want, 1e-5, failures);
        }

        // bf16 trio vs bf16 CPU reference (same rounding, near-exact).
        for &(rows, cols) in &[(3usize, 37usize), (4, 64)] {
            let x = from_f32_slice(&rand_vec(rows * cols, 21));
            let w = from_f32_slice(&rand_vec(cols, 22));
            let (dx, dw) = (dev_bf16(&x), dev_bf16(&w));
            let mut dout = dev_bf16(&vec![Bf16::ZERO; rows * cols]);
            rocm::rms_norm_bf16(&dx, &dw, &mut dout, rows, cols, 1e-6).unwrap();
            let mut want = vec![Bf16::ZERO; rows * cols];
            cpu::rms_norm_bf16(&x, &w, &mut want, rows, cols, 1e-6).unwrap();
            check(&format!("rms_norm bf16 {rows}x{cols}"), &host_bf16(&dout), &to_f32_slice(&want), 1e-2, failures);

            let residual = from_f32_slice(&rand_vec(rows * cols, 23));
            let mut dres = dev_bf16(&residual);
            rocm::fused_add_rms_norm_bf16(&dx, &mut dres, &dw, &mut dout, rows, cols, 1e-6).unwrap();
            let mut want_res = residual.clone();
            cpu::fused_add_rms_norm_bf16(&x, &mut want_res, &w, &mut want, rows, cols, 1e-6).unwrap();
            check(&format!("fused_add_rms_norm bf16 {rows}x{cols}"), &host_bf16(&dout), &to_f32_slice(&want), 1e-2, failures);
            check(&format!("fused residual bf16 {rows}x{cols}"), &host_bf16(&dres), &to_f32_slice(&want_res), 1e-2, failures);
        }
        {
            let n = 1000;
            let gate = from_f32_slice(&rand_vec(n, 24));
            let up = from_f32_slice(&rand_vec(n, 25));
            let mut dout = dev_bf16(&vec![Bf16::ZERO; n]);
            rocm::silu_mul_bf16(&dev_bf16(&gate), &dev_bf16(&up), &mut dout).unwrap();
            let mut want = vec![Bf16::ZERO; n];
            cpu::silu_mul_bf16(&gate, &up, &mut want).unwrap();
            check("silu_mul bf16 n=1000", &host_bf16(&dout), &to_f32_slice(&want), 1e-2, failures);
        }

        // GEMM odd sizes, both trans_b modes, f32 + bf16.
        for &trans_b in &[false, true] {
            let (m, n, k) = (37usize, 29usize, 53usize);
            let a = rand_vec(m * k, 31);
            let b = rand_vec(k * n, 32);
            let mut dout = dev(&vec![0.0; m * n]);
            rocm::gemm_f32(&dev(&a), &dev(&b), &mut dout, m, n, k, trans_b).unwrap();
            let mut want = vec![0.0; m * n];
            cpu::gemm(&a, &b, &mut want, m, n, k, trans_b).unwrap();
            check(&format!("gemm f32 37x29x53 trans_b={trans_b}"), &host(&dout), &want, 1e-3, failures);

            let (a16, b16) = (from_f32_slice(&a), from_f32_slice(&b));
            rocm::gemm_bf16(&dev_bf16(&a16), &dev_bf16(&b16), &mut dout, m, n, k, trans_b).unwrap();
            cpu::gemm_bf16(&a16, &b16, &mut want, m, n, k, trans_b).unwrap();
            check(&format!("gemm bf16->f32 37x29x53 trans_b={trans_b}"), &host(&dout), &want, 1e-3, failures);
        }

        // Embedding.
        {
            let (vocab, dim, rows) = (100usize, 37usize, 13usize);
            let table = rand_vec(vocab * dim, 41);
            let ids: Vec<u32> = (0..rows).map(|i| ((i * 37 + 5) % vocab) as u32).collect();
            let dids = rocm::DeviceBufferU32::from_host(&ids).unwrap();
            let mut dout = dev(&vec![0.0; rows * dim]);
            rocm::embedding(&dev(&table), &dids, &mut dout, vocab, dim).unwrap();
            let mut want = vec![0.0; rows * dim];
            cpu::embedding(&table, &ids, &mut want, vocab, dim).unwrap();
            check("embedding vocab=100 dim=37 rows=13", &host(&dout), &want, 0.0, failures);
        }

        // RoPE: full sequence + decode offset.
        {
            let (rows, heads, seq, dh) = (30usize, 3usize, 5usize, 16usize);
            let x = rand_vec(rows * dh, 51);
            let mut dx = dev(&x);
            rocm::rope(&mut dx, rows, heads, seq, dh, 0).unwrap();
            let mut want = x.clone();
            cpu::rope(&mut want, rows, heads, seq, dh, 0).unwrap();
            check("rope B=2 T=5 H=3 dh=16", &host(&dx), &want, 1e-5, failures);

            let mut dx = dev(&x[..heads * dh]);
            rocm::rope(&mut dx, heads, heads, 1, dh, 7).unwrap();
            let mut want = x[..heads * dh].to_vec();
            cpu::rope(&mut want, heads, heads, 1, dh, 7).unwrap();
            check("rope decode pos_offset=7", &host(&dx), &want, 1e-5, failures);
        }

        // Elementwise + permute.
        {
            let n = 999;
            let a = rand_vec(n, 61);
            let b = rand_vec(n, 62);
            let (da, db) = (dev(&a), dev(&b));
            let mut dout = dev(&vec![0.0; n]);
            let mut want = vec![0.0; n];
            rocm::add(&da, &db, &mut dout).unwrap();
            cpu::add(&a, &b, &mut want).unwrap();
            check("add n=999", &host(&dout), &want, 1e-6, failures);
            rocm::mul(&da, &db, &mut dout).unwrap();
            cpu::mul(&a, &b, &mut want).unwrap();
            check("mul n=999", &host(&dout), &want, 1e-6, failures);
            rocm::tanh(&da, &mut dout).unwrap();
            cpu::tanh(&a, &mut want).unwrap();
            check("tanh n=999", &host(&dout), &want, 1e-6, failures);
            rocm::sigmoid(&da, &mut dout).unwrap();
            cpu::sigmoid(&a, &mut want).unwrap();
            check("sigmoid n=999", &host(&dout), &want, 1e-6, failures);

            // [B=2,T=3,H=2,dh=4] -> [B,H,T,dh]
            let x = rand_vec(48, 63);
            let mut dout = dev(&vec![0.0; 48]);
            rocm::permute_copy(&dev(&x), &mut dout, &[2, 2, 3, 4], &[24, 4, 8, 1]).unwrap();
            let mut want = vec![0.0; 48];
            cpu::permute_copy(&x, &mut want, &[2, 2, 3, 4], &[24, 4, 8, 1]).unwrap();
            check("permute_copy [2,2,3,4]", &host(&dout), &want, 0.0, failures);
        }

        // Causal attention.
        {
            let (b, h, t, dh) = (2usize, 3usize, 17usize, 32usize);
            let total = b * h * t * dh;
            let q = rand_vec(total, 71);
            let k = rand_vec(total, 72);
            let v = rand_vec(total, 73);
            let scale = 1.0 / (dh as f32).sqrt();
            let mut dout = dev(&vec![0.0; total]);
            rocm::attention_causal(&dev(&q), &dev(&k), &dev(&v), &mut dout, b, h, t, dh, scale).unwrap();
            let mut want = vec![0.0; total];
            cpu::attention_causal(&q, &k, &v, &mut want, b, h, t, dh, scale).unwrap();
            check("attention_causal B=2 H=3 T=17 dh=32", &host(&dout), &want, 1e-5, failures);
        }

        // Delta recurrence + single step + state continuation.
        {
            let (b, h, t, dh) = (2usize, 3usize, 19usize, 32usize);
            let total = b * h * t * dh;
            let q = rand_vec(total, 81);
            let k = rand_vec(total, 82);
            let v = rand_vec(total, 83);
            let alpha: Vec<f32> = rand_vec(b * h * t, 84).iter().map(|x| 0.5 + 0.499 * x).collect();
            let beta: Vec<f32> = rand_vec(b * h * t, 85).iter().map(|x| 0.5 + 0.5 * x).collect();
            let mut dout = dev(&vec![0.0; total]);
            let mut dstate = dev(&vec![0.0; b * h * dh * dh]);
            rocm::delta_recurrent(
                &dev(&q), &dev(&k), &dev(&v), &dev(&alpha), &dev(&beta),
                &mut dout, Some(&mut dstate), b, h, t, dh,
            )
            .unwrap();
            let mut want = vec![0.0; total];
            let mut want_state = vec![0.0; b * h * dh * dh];
            cpu::delta_recurrent(&q, &k, &v, &alpha, &beta, &mut want, &mut want_state, b, h, t, dh).unwrap();
            check("delta_recurrent B=2 H=3 T=19 dh=32", &host(&dout), &want, 1e-4, failures);
            check("delta final state", &host(&dstate), &want_state, 1e-4, failures);

            // None state == zero initial state.
            let mut dout2 = dev(&vec![0.0; total]);
            rocm::delta_recurrent(
                &dev(&q), &dev(&k), &dev(&v), &dev(&alpha), &dev(&beta),
                &mut dout2, None, b, h, t, dh,
            )
            .unwrap();
            check("delta_recurrent state=None", &host(&dout2), &want, 1e-4, failures);

            // Single step, bh heads.
            let (bh, dh) = (6usize, 16usize);
            let q = rand_vec(bh * dh, 86);
            let k = rand_vec(bh * dh, 87);
            let v = rand_vec(bh * dh, 88);
            let alpha: Vec<f32> = rand_vec(bh, 89).iter().map(|x| 0.5 + 0.499 * x).collect();
            let beta: Vec<f32> = rand_vec(bh, 90).iter().map(|x| 0.5 + 0.5 * x).collect();
            let state0 = rand_vec(bh * dh * dh, 91);
            let mut dout = dev(&vec![0.0; bh * dh]);
            let mut dstate = dev(&state0);
            rocm::delta_step(
                &dev(&q), &dev(&k), &dev(&v), &dev(&alpha), &dev(&beta),
                &mut dout, &mut dstate, bh, dh,
            )
            .unwrap();
            let mut want = vec![0.0; bh * dh];
            let mut want_state = state0.clone();
            for head in 0..bh {
                let mut o = vec![0.0; dh];
                cpu::delta_step(
                    &mut want_state[head * dh * dh..(head + 1) * dh * dh],
                    &q[head * dh..(head + 1) * dh],
                    &k[head * dh..(head + 1) * dh],
                    &v[head * dh..(head + 1) * dh],
                    alpha[head],
                    beta[head],
                    &mut o,
                    dh,
                )
                .unwrap();
                want[head * dh..(head + 1) * dh].copy_from_slice(&o);
            }
            check("delta_step bh=6 dh=16", &host(&dout), &want, 1e-5, failures);
            check("delta_step state", &host(&dstate), &want_state, 1e-5, failures);
        }
    }

    fn timing() {
        println!("== timing (warmup {WARMUP}, iters {ITERS}, median, synchronized) ==");

        for &(rows, cols) in &[(1usize, 1024usize), (32, 1024), (512, 1024), (512, 4096)] {
            let x = dev(&rand_vec(rows * cols, 101));
            let mut residual = dev(&rand_vec(rows * cols, 102));
            let w = dev(&rand_vec(cols, 103));
            let mut out = dev(&vec![0.0; rows * cols]);
            bench(&format!("morel fused_add_rms_norm f32 {rows}x{cols}"), || {
                rocm::fused_add_rms_norm(&x, &mut residual, &w, &mut out, rows, cols, 1e-6).unwrap();
            });
            let gate = dev(&rand_vec(rows * cols, 104));
            let up = dev(&rand_vec(rows * cols, 105));
            bench(&format!("morel silu_mul f32 {rows}x{cols}"), || {
                rocm::silu_mul(&gate, &up, &mut out).unwrap();
            });
            bench(&format!("morel softmax_rows f32 {rows}x{cols}"), || {
                rocm::softmax_rows(&x, &mut out, rows, cols).unwrap();
            });

            let x16 = dev_bf16(&from_f32_slice(&rand_vec(rows * cols, 106)));
            let mut res16 = dev_bf16(&from_f32_slice(&rand_vec(rows * cols, 107)));
            let w16 = dev_bf16(&from_f32_slice(&rand_vec(cols, 108)));
            let mut out16 = dev_bf16(&vec![Bf16::ZERO; rows * cols]);
            bench(&format!("morel fused_add_rms_norm bf16 {rows}x{cols}"), || {
                rocm::fused_add_rms_norm_bf16(&x16, &mut res16, &w16, &mut out16, rows, cols, 1e-6).unwrap();
            });
            let gate16 = dev_bf16(&from_f32_slice(&rand_vec(rows * cols, 109)));
            let up16 = dev_bf16(&from_f32_slice(&rand_vec(rows * cols, 110)));
            bench(&format!("morel silu_mul bf16 {rows}x{cols}"), || {
                rocm::silu_mul_bf16(&gate16, &up16, &mut out16).unwrap();
            });
        }

        for &(m, n, k) in &[(32usize, 4096usize, 1024usize), (512, 1024, 1024)] {
            let a = dev(&rand_vec(m * k, 111));
            let b = dev(&rand_vec(n * k, 112)); // [n,k] Linear weight
            let mut out = dev(&vec![0.0; m * n]);
            bench(&format!("morel gemm f32 m={m} n={n} k={k} trans_b"), || {
                rocm::gemm_f32(&a, &b, &mut out, m, n, k, true).unwrap();
            });
            let a16 = dev_bf16(&from_f32_slice(&rand_vec(m * k, 113)));
            let b16 = dev_bf16(&from_f32_slice(&rand_vec(n * k, 114)));
            bench(&format!("morel gemm bf16->f32 m={m} n={n} k={k} trans_b"), || {
                rocm::gemm_bf16(&a16, &b16, &mut out, m, n, k, true).unwrap();
            });
        }

        {
            let (vocab, dim, rows) = (32000usize, 1024usize, 512usize);
            let table = dev(&rand_vec(vocab * dim, 121));
            let ids: Vec<u32> = (0..rows).map(|i| ((i * 7919) % vocab) as u32).collect();
            let dids = rocm::DeviceBufferU32::from_host(&ids).unwrap();
            let mut out = dev(&vec![0.0; rows * dim]);
            bench("morel embedding vocab=32000 dim=1024 rows=512", || {
                rocm::embedding(&table, &dids, &mut out, vocab, dim).unwrap();
            });
        }

        {
            // RoPE B=2 T=512 H=8 dh=64 -> rows=8192
            let (rows, heads, seq, dh) = (8192usize, 8usize, 512usize, 64usize);
            let mut x = dev(&rand_vec(rows * dh, 131));
            bench("morel rope B=2 T=512 H=8 dh=64", || {
                rocm::rope(&mut x, rows, heads, seq, dh, 0).unwrap();
            });
        }

        {
            let n = 512 * 4096;
            let a = dev(&rand_vec(n, 141));
            let b = dev(&rand_vec(n, 142));
            let mut out = dev(&vec![0.0; n]);
            bench("morel add n=512x4096", || {
                rocm::add(&a, &b, &mut out).unwrap();
            });
            bench("morel tanh n=512x4096", || {
                rocm::tanh(&a, &mut out).unwrap();
            });
            // Transpose copy [512,4096] -> [4096,512]
            bench("morel permute_copy transpose 512x4096", || {
                rocm::permute_copy(&a, &mut out, &[4096, 512], &[1, 4096]).unwrap();
            });
        }

        {
            let (b, h, t, dh) = (2usize, 8usize, 512usize, 64usize);
            let total = b * h * t * dh;
            let q = dev(&rand_vec(total, 151));
            let k = dev(&rand_vec(total, 152));
            let v = dev(&rand_vec(total, 153));
            let mut out = dev(&vec![0.0; total]);
            let scale = 1.0 / (dh as f32).sqrt();
            bench("morel attention_causal B=2 H=8 T=512 dh=64", || {
                rocm::attention_causal(&q, &k, &v, &mut out, b, h, t, dh, scale).unwrap();
            });
        }

        {
            let (b, h, t, dh) = (2usize, 8usize, 128usize, 64usize);
            let total = b * h * t * dh;
            let q = dev(&rand_vec(total, 161));
            let k = dev(&rand_vec(total, 162));
            let v = dev(&rand_vec(total, 163));
            let alpha = dev(&rand_vec(b * h * t, 164).iter().map(|x| 0.5 + 0.499 * x).collect::<Vec<_>>());
            let beta = dev(&rand_vec(b * h * t, 165).iter().map(|x| 0.5 + 0.5 * x).collect::<Vec<_>>());
            let mut out = dev(&vec![0.0; total]);
            let mut state = dev(&vec![0.0; b * h * dh * dh]);
            bench("morel delta_recurrent B=2 H=8 T=128 dh=64", || {
                rocm::delta_recurrent(&q, &k, &v, &alpha, &beta, &mut out, Some(&mut state), b, h, t, dh).unwrap();
            });

            let bh = b * h;
            let q1 = dev(&rand_vec(bh * dh, 166));
            let k1 = dev(&rand_vec(bh * dh, 167));
            let v1 = dev(&rand_vec(bh * dh, 168));
            let a1 = dev(&vec![0.99; bh]);
            let b1 = dev(&vec![0.5; bh]);
            let mut out1 = dev(&vec![0.0; bh * dh]);
            bench("morel delta_step bh=16 dh=64", || {
                rocm::delta_step(&q1, &k1, &v1, &a1, &b1, &mut out1, &mut state, bh, dh).unwrap();
            });
        }
    }

    // -- 30k path: fused delta / FlashAttention / fused CE / bf16
    // backwards / batched+trans_a bf16 GEMM / grad clip / allocator /
    // HIP Graph. References are plain host math (delta uses the
    // models CPU oracle, itself finite-difference gradchecked).
    fn correctness_30k(failures: &mut usize) {
        println!("== correctness: 30k fused path ==");

        // bf16 GEMM ex: trans_a (dW shape), batched broadcast.
        {
            let (m, n, k) = (37usize, 53usize, 29usize);
            let a = rand_vec(k * m, 201); // stored [k,m], trans_a
            let b = rand_vec(k * n, 202);
            let a16 = dev_bf16(&from_f32_slice(&a));
            let b16 = dev_bf16(&from_f32_slice(&b));
            let mut out = dev(&vec![0.0; m * n]);
            rocm::gemm_bf16_ex(&a16, &b16, &mut out, m, n, k, true, false, &[], &[], &[])
                .unwrap();
            let af = to_f32_slice(&from_f32_slice(&a));
            let bf = to_f32_slice(&from_f32_slice(&b));
            let mut want = vec![0.0f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    want[i * n + j] = (0..k).map(|x| af[x * m + i] * bf[x * n + j]).sum();
                }
            }
            check("gemm bf16 ex trans_a 37x53x29", &host(&out), &want, 5e-3, failures);

            // Batched [2,3] with b broadcast over first dim.
            let (m, n, k) = (16usize, 16usize, 16usize);
            let a = rand_vec(2 * 3 * m * k, 203);
            let b = rand_vec(3 * k * n, 204);
            let a16 = dev_bf16(&from_f32_slice(&a));
            let b16 = dev_bf16(&from_f32_slice(&b));
            let mut out = dev(&vec![0.0; 2 * 3 * m * n]);
            rocm::gemm_bf16_ex(
                &a16,
                &b16,
                &mut out,
                m,
                n,
                k,
                false,
                false,
                &[2, 3],
                &[3 * m * k, m * k],
                &[0, k * n],
            )
            .unwrap();
            let af = to_f32_slice(&from_f32_slice(&a));
            let bf = to_f32_slice(&from_f32_slice(&b));
            let mut want = vec![0.0f32; 2 * 3 * m * n];
            for batch in 0..6 {
                let bb = batch % 3;
                for i in 0..m {
                    for j in 0..n {
                        want[batch * m * n + i * n + j] = (0..k)
                            .map(|x| {
                                af[batch * m * k + i * k + x] * bf[bb * k * n + x * n + j]
                            })
                            .sum();
                    }
                }
            }
            check("gemm bf16 ex batched bcast [2,3] 16^3", &host(&out), &want, 5e-3, failures);
        }

        // bf16 rms_norm / silu_mul backward vs host formulas.
        {
            let (rows, cols) = (5usize, 64usize);
            let x = rand_vec(rows * cols, 211);
            let w = rand_vec(cols, 212);
            let g = rand_vec(rows * cols, 213);
            let x16 = dev_bf16(&from_f32_slice(&x));
            let w16 = dev_bf16(&from_f32_slice(&w));
            let dg = dev(&g);
            let mut dx = dev(&vec![0.0; rows * cols]);
            let mut dw = dev(&vec![0.0; cols]);
            let mut scratch = dev(&vec![0.0; rows]);
            rocm::rms_norm_bf16_backward(
                &x16,
                &w16,
                &dg,
                Some(&mut dx),
                Some(&mut dw),
                Some(&mut scratch),
                rows,
                cols,
                1e-6,
            )
            .unwrap();
            let xf = to_f32_slice(&from_f32_slice(&x));
            let wf = to_f32_slice(&from_f32_slice(&w));
            let mut want_dx = vec![0.0f32; rows * cols];
            let mut want_dw = vec![0.0f32; cols];
            for r in 0..rows {
                let ms = (0..cols).map(|j| xf[r * cols + j].powi(2)).sum::<f32>() / cols as f32;
                let inv = 1.0 / (ms + 1e-6).sqrt();
                let dot: f32 = (0..cols)
                    .map(|j| g[r * cols + j] * wf[j] * xf[r * cols + j])
                    .sum();
                for j in 0..cols {
                    want_dx[r * cols + j] = inv * g[r * cols + j] * wf[j]
                        - xf[r * cols + j] * inv.powi(3) * dot / cols as f32;
                    want_dw[j] += g[r * cols + j] * xf[r * cols + j] * inv;
                }
            }
            check("rms_norm bf16 backward dx", &host(&dx), &want_dx, 1e-4, failures);
            check("rms_norm bf16 backward dw", &host(&dw), &want_dw, 1e-4, failures);

            let n = 1000usize;
            let gate = rand_vec(n, 214);
            let up = rand_vec(n, 215);
            let g = rand_vec(n, 216);
            let gate16 = dev_bf16(&from_f32_slice(&gate));
            let up16 = dev_bf16(&from_f32_slice(&up));
            let dg = dev(&g);
            let mut dgate = dev(&vec![0.0; n]);
            let mut dup = dev(&vec![0.0; n]);
            rocm::silu_mul_bf16_backward(&gate16, &up16, &dg, Some(&mut dgate), Some(&mut dup))
                .unwrap();
            let gf = to_f32_slice(&from_f32_slice(&gate));
            let uf = to_f32_slice(&from_f32_slice(&up));
            let silu = |x: f32| x / (1.0 + (-x).exp());
            let want_dup: Vec<f32> = (0..n).map(|i| g[i] * silu(gf[i])).collect();
            let want_dgate: Vec<f32> = (0..n)
                .map(|i| {
                    let s = 1.0 / (1.0 + (-gf[i]).exp());
                    g[i] * uf[i] * s * (1.0 + gf[i] * (1.0 - s))
                })
                .collect();
            check("silu_mul bf16 backward dgate", &host(&dgate), &want_dgate, 1e-4, failures);
            check("silu_mul bf16 backward dup", &host(&dup), &want_dup, 1e-4, failures);
        }

        // Fused CE fwd/bwd vs host softmax.
        {
            let (rows, cols) = (7usize, 130usize);
            let logits = rand_vec(rows * cols, 221)
                .iter()
                .map(|x| x * 3.0)
                .collect::<Vec<_>>();
            let targets: Vec<u32> = (0..rows).map(|i| ((i * 37) % cols) as u32).collect();
            let dl = dev(&logits);
            let dt = rocm::DeviceBufferU32::from_host(&targets).unwrap();
            let mut lse = dev(&vec![0.0; rows]);
            let mut row_loss = dev(&vec![0.0; rows]);
            rocm::cross_entropy_fused(&dl, &dt, &mut lse, &mut row_loss, rows, cols).unwrap();
            let mut want_loss = vec![0.0f32; rows];
            let mut want_dl = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let row = &logits[r * cols..(r + 1) * cols];
                let mx = row.iter().cloned().fold(f32::MIN, f32::max);
                let sum: f32 = row.iter().map(|x| (x - mx).exp()).sum();
                let l = mx + sum.ln();
                want_loss[r] = l - row[targets[r] as usize];
                for j in 0..cols {
                    let p = (row[j] - l).exp();
                    want_dl[r * cols + j] =
                        (p - if j == targets[r] as usize { 1.0 } else { 0.0 }) / rows as f32;
                }
            }
            check("fused CE row_loss 7x130", &host(&row_loss), &want_loss, 1e-5, failures);
            let grad_scalar = dev(&[1.0f32]);
            let mut dlogits = dev(&vec![0.0; rows * cols]);
            rocm::cross_entropy_fused_backward(
                &dl,
                &lse,
                &dt,
                &grad_scalar,
                &mut dlogits,
                rows,
                cols,
            )
            .unwrap();
            check("fused CE backward dlogits", &host(&dlogits), &want_dl, 1e-6, failures);
        }

        // FlashAttention fwd/bwd vs host naive causal attention.
        {
            let (b, h, t, dh) = (2usize, 3usize, 37usize, 32usize);
            let total = b * h * t * dh;
            let q = rand_vec(total, 231);
            let k = rand_vec(total, 232);
            let v = rand_vec(total, 233);
            let dout = rand_vec(total, 234);
            let scale = 1.0 / (dh as f32).sqrt();
            let (dq_, dk_, dv_, ddout) = (dev(&q), dev(&k), dev(&v), dev(&dout));
            let mut out = dev(&vec![0.0; total]);
            let mut lse = dev(&vec![0.0; b * h * t]);
            rocm::flash_attention(&dq_, &dk_, &dv_, &mut out, Some(&mut lse), b, h, t, dh, scale)
                .unwrap();
            // Host reference with probs retained for backward.
            let mut want = vec![0.0f32; total];
            let mut probs = vec![0.0f32; b * h * t * t];
            let at = |bb: usize, hh: usize, tt: usize, j: usize| {
                ((bb * h + hh) * t + tt) * dh + j
            };
            for bb in 0..b {
                for hh in 0..h {
                    for i in 0..t {
                        let mut scores = vec![f32::MIN; t];
                        for j in 0..=i {
                            scores[j] = (0..dh)
                                .map(|x| q[at(bb, hh, i, x)] * k[at(bb, hh, j, x)])
                                .sum::<f32>()
                                * scale;
                        }
                        let mx = scores[..=i].iter().cloned().fold(f32::MIN, f32::max);
                        let sum: f32 = scores[..=i].iter().map(|s| (s - mx).exp()).sum();
                        for j in 0..=i {
                            let p = (scores[j] - mx).exp() / sum;
                            probs[((bb * h + hh) * t + i) * t + j] = p;
                            for x in 0..dh {
                                want[at(bb, hh, i, x)] += p * v[at(bb, hh, j, x)];
                            }
                        }
                    }
                }
            }
            check("flash_attention fwd B2 H3 T37 dh32", &host(&out), &want, 1e-5, failures);
            let mut dq = dev(&vec![0.0; total]);
            let mut dk = dev(&vec![0.0; total]);
            let mut dv = dev(&vec![0.0; total]);
            rocm::flash_attention_backward(
                &dq_, &dk_, &dv_, &out, &lse, &ddout, &mut dq, &mut dk, &mut dv, b, h, t, dh,
                scale,
            )
            .unwrap();
            let mut want_dq = vec![0.0f32; total];
            let mut want_dk = vec![0.0f32; total];
            let mut want_dv = vec![0.0f32; total];
            for bb in 0..b {
                for hh in 0..h {
                    for i in 0..t {
                        let di: f32 = (0..dh)
                            .map(|x| dout[at(bb, hh, i, x)] * want[at(bb, hh, i, x)])
                            .sum();
                        for j in 0..=i {
                            let p = probs[((bb * h + hh) * t + i) * t + j];
                            let dp: f32 = (0..dh)
                                .map(|x| dout[at(bb, hh, i, x)] * v[at(bb, hh, j, x)])
                                .sum();
                            let ds = p * (dp - di) * scale;
                            for x in 0..dh {
                                want_dv[at(bb, hh, j, x)] += p * dout[at(bb, hh, i, x)];
                                want_dq[at(bb, hh, i, x)] += ds * k[at(bb, hh, j, x)];
                                want_dk[at(bb, hh, j, x)] += ds * q[at(bb, hh, i, x)];
                            }
                        }
                    }
                }
            }
            check("flash_attention bwd dq", &host(&dq), &want_dq, 1e-4, failures);
            check("flash_attention bwd dk", &host(&dk), &want_dk, 1e-4, failures);
            check("flash_attention bwd dv", &host(&dv), &want_dv, 1e-4, failures);
        }

        // Fused delta chunkwise fwd/bwd vs models CPU oracle.
        {
            let (batch, heads, seq, chunk, dh) = (2usize, 4usize, 40usize, 16usize, 32usize);
            let n = batch * heads * seq * dh;
            let q = rand_vec(n, 241);
            let k = rand_vec(n, 242);
            let v = rand_vec(n, 243);
            let beta: Vec<f32> = rand_vec(batch * seq, 244)
                .iter()
                .map(|x| 0.5 + 0.45 * x)
                .collect();
            let alpha: Vec<f32> = rand_vec(batch * heads * seq, 245)
                .iter()
                .map(|x| 0.95 + 0.049 * x)
                .collect();
            let dout = rand_vec(n, 246);
            let (want, want_e, want_snap) = morel_flow::models::delta_chunkwise_ref(
                &q, &k, &v, &beta, &alpha, batch, heads, seq, chunk, dh,
            );
            let (dq_, dk_, dv_, dbeta_, dalpha_) =
                (dev(&q), dev(&k), dev(&v), dev(&beta), dev(&alpha));
            let mut out = dev(&vec![0.0; n]);
            let mut e_saved = dev(&vec![0.0; n]);
            let nchunk = seq.div_ceil(chunk);
            let mut snap = dev(&vec![0.0; batch * heads * nchunk * dh * dh]);
            rocm::delta_chunkwise(
                &dq_,
                &dk_,
                &dv_,
                &dbeta_,
                &dalpha_,
                &mut out,
                Some(&mut e_saved),
                Some(&mut snap),
                batch,
                heads,
                seq,
                chunk,
                dh,
            )
            .unwrap();
            check("delta fused fwd B2 H4 T40 C16 dh32", &host(&out), &want, 1e-4, failures);
            check("delta fused e_saved", &host(&e_saved), &want_e, 1e-4, failures);
            check("delta fused state_snap", &host(&snap), &want_snap, 1e-4, failures);

            let (want_dq, want_dk, want_dv, want_dbeta, want_dalpha) =
                morel_flow::models::delta_chunkwise_ref_backward(
                    &q, &k, &v, &beta, &alpha, &want_e, &want_snap, &dout, batch, heads, seq,
                    chunk, dh,
                );
            let ddout = dev(&dout);
            let mut dq = dev(&vec![0.0; n]);
            let mut dk = dev(&vec![0.0; n]);
            let mut dv = dev(&vec![0.0; n]);
            let mut dbeta = dev(&vec![0.0; batch * seq]);
            let mut dalpha = dev(&vec![0.0; batch * heads * seq]);
            let mut workspace =
                dev(&vec![0.0; batch * heads * rocm::delta_chunkwise_workspace_len(chunk, dh)]);
            rocm::delta_chunkwise_backward(
                &dq_,
                &dk_,
                &dv_,
                &dbeta_,
                &dalpha_,
                &e_saved,
                &snap,
                &ddout,
                &mut dq,
                &mut dk,
                &mut dv,
                &mut dbeta,
                &mut dalpha,
                &mut workspace,
                batch,
                heads,
                seq,
                chunk,
                dh,
            )
            .unwrap();
            check("delta fused bwd dq", &host(&dq), &want_dq, 1e-3, failures);
            check("delta fused bwd dk", &host(&dk), &want_dk, 1e-3, failures);
            check("delta fused bwd dv", &host(&dv), &want_dv, 1e-3, failures);
            check("delta fused bwd dbeta", &host(&dbeta), &want_dbeta, 1e-3, failures);
            check("delta fused bwd dalpha", &host(&dalpha), &want_dalpha, 1e-3, failures);
        }

        // Grad clip: norm partials/reduce/scale vs host.
        {
            let g1 = rand_vec(1000, 251);
            let g2 = rand_vec(37, 252);
            let dg1 = dev(&g1);
            let dg2 = dev(&g2);
            let partials = dev(&vec![0.0; 2 * rocm::GRAD_NORM_BLOCKS]);
            {
                // SAFETY: views borrow partials, alive through reduce.
                let mut s1 = unsafe { partials.view(0, rocm::GRAD_NORM_BLOCKS) };
                let mut s2 =
                    unsafe { partials.view(rocm::GRAD_NORM_BLOCKS, rocm::GRAD_NORM_BLOCKS) };
                rocm::grad_norm_sq_partials(&dg1, &mut s1).unwrap();
                rocm::grad_norm_sq_partials(&dg2, &mut s2).unwrap();
            }
            let mut total_sq = dev(&[0.0f32]);
            rocm::grad_norm_reduce(&partials, &mut total_sq).unwrap();
            let want_sq: f32 = g1.iter().chain(&g2).map(|x| x * x).sum();
            check("grad clip total_sq", &host(&total_sq), &[want_sq], 1e-3, failures);
            let max_norm = want_sq.sqrt() / 2.0;
            rocm::grad_clip_scale(&dg1, &total_sq, max_norm).unwrap();
            rocm::grad_clip_scale(&dg2, &total_sq, max_norm).unwrap();
            let coef = max_norm / (want_sq.sqrt() + 1e-6);
            let want1: Vec<f32> = g1.iter().map(|x| x * coef).collect();
            check("grad clip scaled g1", &host(&dg1), &want1, 1e-5, failures);
            let _ = &dg2;
        }

        // Caching allocator: repeat allocation reuses (no new
        // hipMalloc), stats move.
        {
            rocm::synchronize().unwrap();
            let before = rocm::allocator_stats();
            for _ in 0..8 {
                let buf = dev(&vec![1.0f32; 12345]);
                std::hint::black_box(buf.len());
            }
            rocm::synchronize().unwrap();
            let after = rocm::allocator_stats();
            println!(
                "allocator: allocations {} -> {}, cache_hits {} -> {}, hip_malloc {} -> {}, cached {} bytes",
                before.allocations,
                after.allocations,
                before.cache_hits,
                after.cache_hits,
                before.hip_malloc_calls,
                after.hip_malloc_calls,
                after.bytes_cached
            );
            if after.cache_hits <= before.cache_hits {
                println!("check allocator reuse                     FAIL (no cache hits)");
                *failures += 1;
            } else {
                println!("check allocator reuse                     PASS");
            }
        }

        // HIP Graph: capture a small chain, replay, compare.
        {
            let n = 4096usize;
            let a = dev(&rand_vec(n, 261));
            let b = dev(&rand_vec(n, 262));
            let mut tmp = dev(&vec![0.0; n]);
            let mut out = dev(&vec![0.0; n]);
            let stream = rocm::Stream::new().unwrap();
            // Warm up (allocator + any lazy init) outside capture.
            {
                let _g = stream.make_current();
                rocm::add(&a, &b, &mut tmp).unwrap();
                rocm::tanh(&tmp, &mut out).unwrap();
            }
            stream.synchronize().unwrap();
            let graph = {
                let _g = stream.make_current();
                stream.begin_capture().unwrap();
                rocm::add(&a, &b, &mut tmp).unwrap();
                rocm::tanh(&tmp, &mut out).unwrap();
                stream.end_capture().unwrap()
            };
            // Poison out, replay, verify recomputed.
            out.fill_zero().unwrap();
            rocm::synchronize().unwrap();
            graph.launch(&stream).unwrap();
            stream.synchronize().unwrap();
            let want: Vec<f32> = host(&a)
                .iter()
                .zip(host(&b).iter())
                .map(|(x, y)| (x + y).tanh())
                .collect();
            check("hip graph capture/replay add+tanh", &host(&out), &want, 1e-6, failures);
        }
    }

    fn timing_30k() {
        println!("== timing: 30k fused path (training shapes, mb8 seq2048) ==");
        // GEMM training shapes: qkv [16384,1024]x[3072,1024]^T etc.
        for &(m, n, k, name) in &[
            (16384usize, 3072usize, 1024usize, "qkv"),
            (16384, 5632, 1024, "ffn_gate_up"),
            (16384, 1024, 2816, "ffn_down"),
            (16384, 32768, 1024, "lm_head"),
            (3072, 1024, 16384, "dw_qkv trans_a"),
        ] {
            let trans_a = name.contains("trans_a");
            let (a_elems, b_elems) = if trans_a { (k * m, k * n) } else { (m * k, n * k) };
            let a16 = dev_bf16(&from_f32_slice(&rand_vec(a_elems, 301)));
            let b16 = dev_bf16(&from_f32_slice(&rand_vec(b_elems, 302)));
            let mut out = dev(&vec![0.0; m * n]);
            bench(&format!("morel gemm bf16 {name} m={m} n={n} k={k}"), || {
                rocm::gemm_bf16_ex(
                    &a16,
                    &b16,
                    &mut out,
                    m,
                    n,
                    k,
                    trans_a,
                    !trans_a,
                    &[],
                    &[],
                    &[],
                )
                .unwrap();
            });
        }
        // Fused delta layer shape: B8 H16 T2048 dh64 chunk128.
        {
            let (batch, heads, seq, chunk, dh) = (8usize, 16usize, 2048usize, 128usize, 64usize);
            let n = batch * heads * seq * dh;
            let q = dev(&rand_vec(n, 311));
            let k = dev(&rand_vec(n, 312));
            let v = dev(&rand_vec(n, 313));
            let beta = dev(&vec![0.5f32; batch * seq]);
            let alpha = dev(&vec![0.99f32; batch * heads * seq]);
            let mut out = dev(&vec![0.0; n]);
            let mut e_saved = dev(&vec![0.0; n]);
            let mut snap = dev(&vec![0.0; batch * heads * (seq / chunk) * dh * dh]);
            bench("morel delta fused fwd B8 H16 T2048 dh64", || {
                rocm::delta_chunkwise(
                    &q,
                    &k,
                    &v,
                    &beta,
                    &alpha,
                    &mut out,
                    Some(&mut e_saved),
                    Some(&mut snap),
                    batch,
                    heads,
                    seq,
                    chunk,
                    dh,
                )
                .unwrap();
            });
            let dout = dev(&rand_vec(n, 314));
            let mut dq = dev(&vec![0.0; n]);
            let mut dk = dev(&vec![0.0; n]);
            let mut dv = dev(&vec![0.0; n]);
            let mut dbeta = dev(&vec![0.0; batch * seq]);
            let mut dalpha = dev(&vec![0.0; batch * heads * seq]);
            let mut workspace =
                dev(&vec![0.0; batch * heads * rocm::delta_chunkwise_workspace_len(chunk, dh)]);
            bench("morel delta fused bwd B8 H16 T2048 dh64", || {
                dbeta.fill_zero().unwrap();
                rocm::delta_chunkwise_backward(
                    &q,
                    &k,
                    &v,
                    &beta,
                    &alpha,
                    &e_saved,
                    &snap,
                    &dout,
                    &mut dq,
                    &mut dk,
                    &mut dv,
                    &mut dbeta,
                    &mut dalpha,
                    &mut workspace,
                    batch,
                    heads,
                    seq,
                    chunk,
                    dh,
                )
                .unwrap();
            });
        }
        // FlashAttention layer shape.
        {
            let (b, h, t, dh) = (8usize, 16usize, 2048usize, 64usize);
            let total = b * h * t * dh;
            let q = dev(&rand_vec(total, 321));
            let k = dev(&rand_vec(total, 322));
            let v = dev(&rand_vec(total, 323));
            let mut out = dev(&vec![0.0; total]);
            let mut lse = dev(&vec![0.0; b * h * t]);
            let scale = 1.0 / (dh as f32).sqrt();
            bench("morel flash_attention fwd B8 H16 T2048 dh64", || {
                rocm::flash_attention(&q, &k, &v, &mut out, Some(&mut lse), b, h, t, dh, scale)
                    .unwrap();
            });
            let dout = dev(&rand_vec(total, 324));
            let mut dq = dev(&vec![0.0; total]);
            let mut dk = dev(&vec![0.0; total]);
            let mut dv = dev(&vec![0.0; total]);
            bench("morel flash_attention bwd B8 H16 T2048 dh64", || {
                dq.fill_zero().unwrap();
                rocm::flash_attention_backward(
                    &q, &k, &v, &out, &lse, &dout, &mut dq, &mut dk, &mut dv, b, h, t, dh,
                    scale,
                )
                .unwrap();
            });
        }
        // Fused CE vocab shape.
        {
            let (rows, cols) = (16384usize, 32768usize);
            let logits = dev(&rand_vec(rows * cols, 331));
            let targets: Vec<u32> = (0..rows).map(|i| (i % cols) as u32).collect();
            let dt = rocm::DeviceBufferU32::from_host(&targets).unwrap();
            let mut lse = dev(&vec![0.0; rows]);
            let mut row_loss = dev(&vec![0.0; rows]);
            bench("morel fused CE fwd 16384x32768", || {
                rocm::cross_entropy_fused(&logits, &dt, &mut lse, &mut row_loss, rows, cols)
                    .unwrap();
            });
            let grad_scalar = dev(&[1.0f32]);
            let mut dlogits = dev(&vec![0.0; rows * cols]);
            bench("morel fused CE bwd 16384x32768", || {
                rocm::cross_entropy_fused_backward(
                    &logits,
                    &lse,
                    &dt,
                    &grad_scalar,
                    &mut dlogits,
                    rows,
                    cols,
                )
                .unwrap();
            });
        }
    }

    pub fn run(check_only: bool) -> i32 {
        println!(
            "rocm_bench: build_arch={} gemm_cfg_env={} delta_cfg_env={} check_only={check_only}",
            rocm::BUILD_ARCH,
            std::env::var("MOREL_FLOW_GEMM_CFG").unwrap_or_else(|_| "auto(unset)".into()),
            std::env::var("MOREL_FLOW_DELTA_CFG").unwrap_or_else(|_| "default(unset)".into()),
        );
        let mut failures = 0usize;
        correctness(&mut failures);
        correctness_30k(&mut failures);
        if failures > 0 {
            println!("{failures} correctness check(s) FAILED{}", if check_only { "" } else { "; timing anyway, do not trust numbers" });
        } else {
            println!("all correctness checks PASS");
        }
        if !check_only {
            timing();
            timing_30k();
        }
        println!(
            "{{\"mode\":\"rocm_bench\",\"check_only\":{check_only},\"failures\":{failures}}}"
        );
        if failures > 0 {
            1
        } else {
            0
        }
    }
}

fn main() {
    let check_only = std::env::args().skip(1).any(|a| match a.as_str() {
        "--check-only" => true,
        other => panic!("unknown argument {other} (only --check-only)"),
    });
    #[cfg(feature = "rocm")]
    std::process::exit(bench::run(check_only));
    #[cfg(not(feature = "rocm"))]
    {
        let _ = check_only;
        println!(
            "rocm_bench needs the ROCm backend: \
             MOREL_FLOW_ARCH=gfx1100 cargo run --release --features rocm --example rocm_bench"
        );
        // A validation script must never read this stub as a pass.
        std::process::exit(2);
    }
}
