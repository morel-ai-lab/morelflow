//! End-to-end MoreLFlash training step: correctness check + throughput.
//!
//! Tonight, one command each (W7900D = gfx1100; MI300X = gfx942):
//!
//! ```text
//! # 1. Correctness: tiny config, ROCm vs CPU loss/grad/AdamW-step
//! MOREL_FLOW_ARCH=gfx1100 cargo run --release --features rocm \
//!     --example rocm_train_step -- --check
//!
//! # 2. Throughput, BENCHMARK.md main caliber (seq2048 mb8 accum16,
//! #    bf16 Linear autocast path, synthetic tokens, warmup 3 + timed 10)
//! MOREL_FLOW_ARCH=gfx1100 cargo run --release --features rocm \
//!     --example rocm_train_step -- --train
//!
//! # PyTorch side, same caliber, for the comparison table:
//! python benchmarks/pytorch_rocm_baseline.py --mode train
//! python benchmarks/pytorch_rocm_baseline.py --mode train --compile --warmup-steps 5
//! ```
//!
//! Modes:
//! - `--check` (default): structured correctness suite. Tiny-model
//!   loss/grads/AdamW (two steps, so the bf16 weight re-cast after an
//!   optimizer step is exercised) for f32 / bf16-Linear /
//!   bf16-Linear+fused vs the CPU composed reference, fused-vs-composed
//!   on device, then per-kernel CPU-oracle checks (norms, GEMM incl.
//!   the `MOREL_FLOW_GEMM_CFG` tier in force, delta chunkwise under
//!   the `MOREL_FLOW_DELTA_CFG` in force, FlashAttention, fused CE,
//!   bf16 backwards, packed AdamW/clip/grad-accum, allocator reuse,
//!   HIP Graph replay). Human lines per case plus one final JSON line
//!   `{"mode":"check",...,"summary":{...},"cases":[...]}`; any FAIL
//!   exits 1 and names the failed ops on stderr. The GEMM/delta env
//!   overrides are read once per process, so sweeping tiers means one
//!   process per value (scripts/rocm_validate.sh does that). Without
//!   `--features rocm` every GPU case is `not_run` — never a faked
//!   PASS — and the exit code stays 0 for local smoke use;
//!   `--require-rocm` turns any `not_run` (or a missing feature) into
//!   exit 2, which is what the validation script uses on hardware.
//! - `--check-self-test`: pure-logic self-test of the case/JSON
//!   machinery (pass/fail/not_run accounting, non-finite and
//!   length-mismatch detection, JSON escaping). No GPU, no model;
//!   runs anywhere, exits non-zero if the machinery itself is wrong.
//! - `--train`: steady-state training throughput at the default
//!   (per-step structured log line on stderr via the log module:
//!   step/phase/loss/grad_norm/tok_per_s; loss is the mean over
//!   micro-batches, accumulated on device from detached scalars
//!   and read back once per step after the clip sync, so the only
//!   added sync is that one scalar download; a non-finite loss in
//!   any phase exits 1 after the JSON line — a short run must
//!   prove finite loss, not just tok/s)
//!   (290M) config, seq 2048 / micro_batch 8 / accum 16 unless
//!   overridden (`--seq/--micro-batch/--accum/--warmup-steps/
//!   --timed-steps/--segment-steps/--lr/--seed`, `--f32` to disable
//!   the bf16 Linear path). This is the only mode that builds the
//!   default-scale model, and only because `--train` was passed
//!   explicitly. Output is one JSON line with the field set
//!   `docs/BENCHMARK.md` specifies for the Rust side (same names as
//!   `benchmarks/pytorch_rocm_baseline.py --mode train`), plus
//!   segmented fwd/bwd/optimizer medians from extra sync-boundary
//!   steps (indicative only, like the Python script).
//! - `--train --tiny`: same plumbing on the tiny config; runs on CPU
//!   without the rocm feature as a smoke test. Its tok/s is a CPU
//!   smoke number, explicitly not a GPU result.
//! - `--train --profile`: additionally prints one profile JSON line
//!   (per-category launches, host dispatch ms, HBM-traffic
//!   estimate, segment medians; see docs/BENCHMARK.md).
//! - `--audit`: static launch-count estimate for the main caliber
//!   (no model built, no GPU touched; derived, not measured).
//! - `--graph-check`: tiny HIP Graph capture+replay vs uncaptured
//!   grads (ROCm only; NOT RUN without the feature).
//!
//! Honest differences vs the PyTorch baseline, printed in the JSON
//! `notes`: synthetic token ids are pre-uploaded once and reused
//! every step (no per-micro-batch H2D; real data would update the
//! buffers between steps). Grad clipping (clip 1.0, packed device
//! norm+scale, 3 launches) is included in the optimizer segment
//! like PyTorch; its returned norm is read back (one-float sync,
//! priced in notes). `--fused` enables the fused
//! delta/FlashAttention/fused-CE kernels (default: composed
//! reference path). Weight-decay grouping mirrors PyTorch
//! (ndim>=2 decay 0.1, else 0) via per-parameter decay in ONE
//! packed AdamW launch; betas (0.9, 0.95), lr 6e-4. Accumulation
//! scale folds into a reused backward seed.

use std::time::Instant;

use morel_flow::models::{launch_audit_estimate, MoreLFlash, MoreLFlashConfig};
use morel_flow::nn::Module;
use morel_flow::optim::{clip_grad_norm_, AdamW};
#[cfg(feature = "rocm")]
use morel_flow::tensor::graph_capture::{GraphCaptureMachine, GraphCapturePlan};
use morel_flow::tensor::{launch_profile, Device, PreuploadedBatch, Tensor};

#[derive(Clone, Debug)]
struct Args {
    train: bool,
    audit: bool,
    profile: bool,
    graph_check: bool,
    require_rocm: bool,
    check_self_test: bool,
    tiny: bool,
    f32_path: bool,
    fused: bool,
    seq: usize,
    micro_batch: usize,
    accum: usize,
    warmup_steps: usize,
    timed_steps: usize,
    segment_steps: usize,
    lr: f32,
    seed: u64,
}

impl Default for Args {
    fn default() -> Self {
        Args {
            train: false,
            audit: false,
            profile: false,
            graph_check: false,
            require_rocm: false,
            check_self_test: false,
            tiny: false,
            f32_path: false,
            fused: false,
            seq: 2048,
            micro_batch: 8,
            accum: 16,
            warmup_steps: 3,
            timed_steps: 10,
            segment_steps: 3,
            lr: 6e-4,
            seed: 1337,
        }
    }
}

fn parse_args() -> Args {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        fn value<T: std::str::FromStr>(
            it: &mut impl Iterator<Item = String>,
            name: &str,
        ) -> T {
            it.next()
                .unwrap_or_else(|| panic!("{name} needs a value"))
                .parse()
                .unwrap_or_else(|_| panic!("{name}: bad numeric value"))
        }
        match a.as_str() {
            "--check" => args.train = false,
            "--train" => args.train = true,
            "--audit" => args.audit = true,
            "--profile" => args.profile = true,
            "--graph-check" => args.graph_check = true,
            "--require-rocm" => args.require_rocm = true,
            "--check-self-test" => args.check_self_test = true,
            "--tiny" => args.tiny = true,
            "--f32" => args.f32_path = true,
            "--fused" => args.fused = true,
            "--seq" => args.seq = value(&mut it, "--seq"),
            "--micro-batch" => args.micro_batch = value(&mut it, "--micro-batch"),
            "--accum" => args.accum = value(&mut it, "--accum"),
            "--warmup-steps" => args.warmup_steps = value(&mut it, "--warmup-steps"),
            "--timed-steps" => args.timed_steps = value(&mut it, "--timed-steps"),
            "--segment-steps" => args.segment_steps = value(&mut it, "--segment-steps"),
            "--lr" => args.lr = value(&mut it, "--lr"),
            "--seed" => args.seed = value(&mut it, "--seed"),
            other => panic!(
                "unknown argument {other} (see the header of examples/rocm_train_step.rs)"
            ),
        }
    }
    args
}

/// Deterministic synthetic token ids in `[0, vocab)`.
fn synthetic_ids(n: usize, vocab: usize, seed: u64) -> Vec<usize> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % vocab as u64) as usize
        })
        .collect()
}

fn sync(device: Device) {
    #[cfg(feature = "rocm")]
    if device == Device::Rocm {
        morel_flow::rocm::synchronize().expect("hipDeviceSynchronize");
    }
    #[cfg(not(feature = "rocm"))]
    let _ = device;
}

// ---------------------------------------------------------------------
// --check: tiny CPU vs ROCm
// ---------------------------------------------------------------------

#[cfg_attr(not(feature = "rocm"), allow(dead_code))] // compared only in rocm build
struct CheckResult {
    loss: f32,
    /// (name, grad data) for every parameter that got a grad.
    grads: Vec<(String, Vec<f32>)>,
    /// blocks.0.wqkv.weight after one AdamW step.
    wqkv_after_step: Vec<f32>,
    /// Loss of a second forward after the first AdamW step. On the
    /// bf16 path this is what proves the cached bf16 weights were
    /// re-cast after the optimizer moved the f32 masters (a stale
    /// cache would reproduce the first loss exactly).
    loss_after_step: f32,
    /// blocks.0.wqkv.weight after the second AdamW step.
    wqkv_after_step2: Vec<f32>,
}

fn run_check_once(bf16_linear: bool, fused: bool, device: Device) -> CheckResult {
    let cfg = MoreLFlashConfig {
        bf16_linear,
        fused_delta: fused,
        flash_attention: fused,
        fused_ce: fused,
        ..MoreLFlashConfig::tiny()
    };
    let mut model = MoreLFlash::new(cfg);
    model.to(device);
    let ids: Vec<usize> = (0..16).map(|i| (i * 7 + 3) % 64).collect();
    let targets: Vec<usize> = ids.iter().map(|&i| (i + 1) % 64).collect();
    let mut opt = AdamW::new(model.parameters(), 1e-3, (0.9, 0.95), 1e-8, 0.1);
    opt.zero_grad();
    let (_, loss) = model.forward_with_loss(&ids, &targets, 2, 8);
    let loss_val = loss.item();
    loss.backward();
    let grads = model
        .named_parameters()
        .into_iter()
        .filter_map(|(name, p)| p.tensor().grad().map(|g| (name, g.data())))
        .collect();
    opt.step();
    let wqkv_after_step = model
        .named_parameters()
        .into_iter()
        .find(|(n, _)| n == "blocks.0.wqkv.weight")
        .unwrap()
        .1
        .tensor()
        .data();
    // Second step on the same batch: forward (bf16 weight re-cast),
    // backward, AdamW again.
    opt.zero_grad();
    let (_, loss2) = model.forward_with_loss(&ids, &targets, 2, 8);
    let loss_after_step = loss2.item();
    loss2.backward();
    opt.step();
    let wqkv_after_step2 = model
        .named_parameters()
        .into_iter()
        .find(|(n, _)| n == "blocks.0.wqkv.weight")
        .unwrap()
        .1
        .tensor()
        .data();
    CheckResult {
        loss: loss_val,
        grads,
        wqkv_after_step,
        loss_after_step,
        wqkv_after_step2,
    }
}

#[cfg_attr(not(feature = "rocm"), allow(dead_code))]
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

// ---------------------------------------------------------------------
// --check framework: pure case/JSON logic (locally testable, no GPU)
// ---------------------------------------------------------------------
//
// Tolerance table (max-abs-error vs the CPU oracle unless noted).
// These are alignment tolerances for a first on-card run, chosen from
// the arithmetic each kernel does, NOT measured on hardware:
//   model loss/grads f32+bf16+fused   1e-3  reduction-order noise
//   model AdamW step (wqkv)           1e-5  one step, lr 1e-3
//   fused vs composed (device)        2e-3  both bf16-Linear; only
//                                           delta/flash/CE differ
//   elementwise / softmax / permute   1e-6  exact or one rounding
//   norms / silu / rope / attention   1e-5  one block reduction
//   bf16 norm/silu fwd                1e-2  bf16 output quantization
//   bf16 backwards                    1e-4  f32 grads from bf16 inputs
//   GEMM odd shapes (k<=53)           1e-3  f32 accumulation
//   GEMM aligned 128..256, k=64..128  5e-3  longer dot products
//   delta recurrent/chunkwise fwd     1e-4  sequential state updates
//   delta chunkwise backward          1e-3  adjoint chain, atomics
//   fused CE fwd / bwd                1e-5 / 1e-6
//   packed AdamW vs adamw_ref         1e-6  same formula, FMA only
//   packed clip total_sq (relative)   1e-5  double accumulation
//   graph replay vs uncaptured        1e-3  same kernels, replayed
// A case that misses its tolerance is a FAIL to investigate, not a
// tolerance to widen silently: record the observed error, decide
// whether the kernel or the tolerance is wrong, and say which.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CheckStatus {
    Pass,
    Fail,
    NotRun,
}

impl CheckStatus {
    fn as_str(self) -> &'static str {
        match self {
            CheckStatus::Pass => "pass",
            CheckStatus::Fail => "fail",
            CheckStatus::NotRun => "not_run",
        }
    }
}

#[derive(Clone, Debug)]
struct CheckCase {
    name: String,
    category: &'static str,
    status: CheckStatus,
    tol: f32,
    max_abs_err: Option<f32>,
    detail: String,
}

/// Evaluate one numeric comparison. Non-finite `got` where `want` is
/// finite, and length mismatches, are FAILs with the reason in
/// `detail` — never a panic that would lose the rest of the report.
fn eval_case(
    name: impl Into<String>,
    category: &'static str,
    got: &[f32],
    want: &[f32],
    tol: f32,
    detail: impl Into<String>,
) -> CheckCase {
    let name = name.into();
    let mut detail = detail.into();
    if got.len() != want.len() {
        detail = format!(
            "{detail} length mismatch: got {} want {}",
            got.len(),
            want.len()
        );
        return CheckCase {
            name,
            category,
            status: CheckStatus::Fail,
            tol,
            max_abs_err: None,
            detail,
        };
    }
    let mut err = 0.0f32;
    let mut non_finite = false;
    for (g, w) in got.iter().zip(want) {
        if !g.is_finite() && w.is_finite() {
            non_finite = true;
        }
        err = err.max((g - w).abs());
    }
    if non_finite {
        detail = format!("{detail} non-finite output where reference is finite");
        err = f32::INFINITY;
    }
    CheckCase {
        name,
        category,
        status: if err <= tol {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        tol,
        max_abs_err: Some(err),
        detail,
    }
}

fn bool_case(
    name: impl Into<String>,
    category: &'static str,
    ok: bool,
    detail: impl Into<String>,
) -> CheckCase {
    CheckCase {
        name: name.into(),
        category,
        status: if ok {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        tol: 0.0,
        max_abs_err: None,
        detail: detail.into(),
    }
}

fn not_run_case(
    name: impl Into<String>,
    category: &'static str,
    tol: f32,
    detail: impl Into<String>,
) -> CheckCase {
    CheckCase {
        name: name.into(),
        category,
        status: CheckStatus::NotRun,
        tol,
        max_abs_err: None,
        detail: detail.into(),
    }
}

/// (pass, fail, not_run)
fn summarize(cases: &[CheckCase]) -> (usize, usize, usize) {
    let mut counts = (0usize, 0usize, 0usize);
    for c in cases {
        match c.status {
            CheckStatus::Pass => counts.0 += 1,
            CheckStatus::Fail => counts.1 += 1,
            CheckStatus::NotRun => counts.2 += 1,
        }
    }
    counts
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn json_num(v: f32) -> String {
    if v.is_finite() {
        format!("{v:.6e}")
    } else if v.is_nan() {
        "\"NaN\"".into()
    } else if v > 0.0 {
        "\"+inf\"".into()
    } else {
        "\"-inf\"".into()
    }
}

/// The one-line structured report. Schema (stable; scripts parse it):
/// {"mode":"check","rocm_feature":bool,"build_arch":str,
///  "gemm_cfg_env":str,"delta_cfg_env":str,
///  "summary":{"pass":n,"fail":n,"not_run":n,"total":n},
///  "cases":[{"name":str,"category":str,"status":"pass|fail|not_run",
///             "tol":num,"max_abs_err":num|null,"detail":str}]}
fn check_report_json(
    cases: &[CheckCase],
    rocm_feature: bool,
    build_arch: &str,
    gemm_cfg_env: &str,
    delta_cfg_env: &str,
) -> String {
    let (pass, fail, not_run) = summarize(cases);
    let case_json: Vec<String> = cases
        .iter()
        .map(|c| {
            format!(
                "{{\"name\":\"{}\",\"category\":\"{}\",\"status\":\"{}\",\
                 \"tol\":{},\"max_abs_err\":{},\"detail\":\"{}\"}}",
                json_escape(&c.name),
                c.category,
                c.status.as_str(),
                json_num(c.tol),
                c.max_abs_err.map(json_num).unwrap_or_else(|| "null".into()),
                json_escape(&c.detail),
            )
        })
        .collect();
    format!(
        "{{\"mode\":\"check\",\"rocm_feature\":{rocm_feature},\
         \"build_arch\":\"{}\",\"gemm_cfg_env\":\"{}\",\
         \"delta_cfg_env\":\"{}\",\"summary\":{{\"pass\":{pass},\
         \"fail\":{fail},\"not_run\":{not_run},\"total\":{}}},\
         \"cases\":[{}]}}",
        json_escape(build_arch),
        json_escape(gemm_cfg_env),
        json_escape(delta_cfg_env),
        cases.len(),
        case_json.join(","),
    )
}

fn push_case(cases: &mut Vec<CheckCase>, case: CheckCase) {
    let err = case
        .max_abs_err
        .map(|e| format!("{e:.3e}"))
        .unwrap_or_else(|| "-".into());
    println!(
        "check {:<52} {:<7} err {:>10} tol {:.0e} {}",
        case.name,
        case.status.as_str().to_uppercase(),
        err,
        case.tol,
        case.detail,
    );
    cases.push(case);
}

/// Pure-logic self-test: proves the accounting/JSON machinery on any
/// machine (this is the part of --check that can be verified without
/// a GPU; it claims nothing about kernels).
fn check_self_test() -> i32 {
    let cases = vec![
        eval_case("self.pass", "self", &[1.0, 2.0], &[1.0, 2.000_001], 1e-3, ""),
        eval_case("self.fail", "self", &[1.0], &[2.0], 1e-3, ""),
        eval_case(
            "self.non_finite",
            "self",
            &[f32::NAN],
            &[1.0],
            1e-3,
            "",
        ),
        eval_case("self.len", "self", &[1.0, 2.0], &[1.0], 1e-3, ""),
        not_run_case("self.not_run", "self", 1e-3, "no gpu"),
        bool_case("self.bool", "self", true, "detail with \"quotes\""),
    ];
    let (pass, fail, not_run) = summarize(&cases);
    let json = check_report_json(&cases, false, "self-test", "auto", "default");
    println!("{json}");
    let ok = (pass, fail, not_run) == (2, 3, 1)
        && json.contains("\"summary\":{\"pass\":2,\"fail\":3,\"not_run\":1,\"total\":6}")
        && json.contains("\\\"quotes\\\"")
        && json.contains("\"max_abs_err\":null")
        && json.contains("\"status\":\"not_run\"");
    if ok {
        println!("check-self-test: PASS (pure logic only; no kernel claim)");
        0
    } else {
        eprintln!("check-self-test: FAIL summary=({pass},{fail},{not_run})");
        1
    }
}

#[cfg(test)]
mod check_logic_tests {
    use super::*;

    #[test]
    fn eval_pass_fail_nonfinite_len() {
        assert_eq!(
            eval_case("a", "t", &[1.0], &[1.0], 0.0, "").status,
            CheckStatus::Pass
        );
        assert_eq!(
            eval_case("a", "t", &[1.1], &[1.0], 0.01, "").status,
            CheckStatus::Fail
        );
        assert_eq!(
            eval_case("a", "t", &[f32::INFINITY], &[1.0], 1e9, "").status,
            CheckStatus::Fail
        );
        assert_eq!(
            eval_case("a", "t", &[1.0, 2.0], &[1.0], 1e9, "").status,
            CheckStatus::Fail
        );
    }

    #[test]
    fn summary_and_json_schema() {
        let cases = vec![
            bool_case("x", "t", true, ""),
            not_run_case("y", "t", 1e-3, "why"),
        ];
        assert_eq!(summarize(&cases), (1, 0, 1));
        let json = check_report_json(&cases, true, "gfx1100", "64x64", "lean");
        assert!(json.contains("\"gemm_cfg_env\":\"64x64\""));
        assert!(json.contains("\"delta_cfg_env\":\"lean\""));
        assert!(json.contains("\"total\":2"));
    }

    #[test]
    fn json_escaping() {
        assert_eq!(json_escape("a\"b\\c\nd"), "a\\\"b\\\\c\\nd");
    }
}

// ---------------------------------------------------------------------
// --check: per-kernel CPU-oracle cases (ROCm build only)
// ---------------------------------------------------------------------

#[cfg(feature = "rocm")]
fn rand_vec(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
        })
        .collect()
}

#[cfg(feature = "rocm")]
fn kernel_checks(cases: &mut Vec<CheckCase>) {
    use morel_flow::bf16::{from_f32_slice, to_f32_slice, Bf16};
    use morel_flow::{cpu, gemm_select, rocm};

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

    // Norms / silu / softmax, odd cols hit scalar paths.
    for &(rows, cols) in &[(3usize, 37usize), (4, 64)] {
        let x = rand_vec(rows * cols, 11);
        let w = rand_vec(cols, 12);
        let (dx, dw) = (dev(&x), dev(&w));
        let mut dout = dev(&vec![0.0; rows * cols]);
        rocm::rms_norm(&dx, &dw, &mut dout, rows, cols, 1e-6).unwrap();
        let mut want = vec![0.0; rows * cols];
        cpu::rms_norm(&x, &w, &mut want, rows, cols, 1e-6).unwrap();
        push_case(cases, eval_case(format!("rms_norm.f32.{rows}x{cols}"), "norm", &host(&dout), &want, 1e-5, ""));

        let residual = rand_vec(rows * cols, 13);
        let mut dres = dev(&residual);
        rocm::fused_add_rms_norm(&dx, &mut dres, &dw, &mut dout, rows, cols, 1e-6).unwrap();
        let mut want_res = residual.clone();
        cpu::fused_add_rms_norm(&x, &mut want_res, &w, &mut want, rows, cols, 1e-6).unwrap();
        push_case(cases, eval_case(format!("fused_add_rms_norm.f32.{rows}x{cols}"), "norm", &host(&dout), &want, 1e-5, ""));
        push_case(cases, eval_case(format!("fused_add_rms_norm.residual.{rows}x{cols}"), "norm", &host(&dres), &want_res, 1e-6, ""));

        rocm::softmax_rows(&dx, &mut dout, rows, cols).unwrap();
        cpu::softmax_rows(&x, &mut want, rows, cols).unwrap();
        push_case(cases, eval_case(format!("softmax_rows.{rows}x{cols}"), "norm", &host(&dout), &want, 1e-6, ""));

        let xb = from_f32_slice(&x);
        let wb = from_f32_slice(&w);
        let (dxb, dwb) = (dev_bf16(&xb), dev_bf16(&wb));
        let mut doutb = dev_bf16(&vec![Bf16::ZERO; rows * cols]);
        rocm::rms_norm_bf16(&dxb, &dwb, &mut doutb, rows, cols, 1e-6).unwrap();
        let mut wantb = vec![Bf16::ZERO; rows * cols];
        cpu::rms_norm_bf16(&xb, &wb, &mut wantb, rows, cols, 1e-6).unwrap();
        push_case(cases, eval_case(format!("rms_norm.bf16.{rows}x{cols}"), "norm", &host_bf16(&doutb), &to_f32_slice(&wantb), 1e-2, "bf16 out"));
    }
    {
        let n = 999;
        let gate = rand_vec(n, 14);
        let up = rand_vec(n, 15);
        let mut dout = dev(&vec![0.0; n]);
        rocm::silu_mul(&dev(&gate), &dev(&up), &mut dout).unwrap();
        let mut want = vec![0.0; n];
        cpu::silu_mul(&gate, &up, &mut want).unwrap();
        push_case(cases, eval_case("silu_mul.f32.n999", "elementwise", &host(&dout), &want, 1e-5, ""));
        let (g16, u16) = (from_f32_slice(&gate), from_f32_slice(&up));
        let mut dout16 = dev_bf16(&vec![Bf16::ZERO; n]);
        rocm::silu_mul_bf16(&dev_bf16(&g16), &dev_bf16(&u16), &mut dout16).unwrap();
        let mut want16 = vec![Bf16::ZERO; n];
        cpu::silu_mul_bf16(&g16, &u16, &mut want16).unwrap();
        push_case(cases, eval_case("silu_mul.bf16.n999", "elementwise", &host_bf16(&dout16), &to_f32_slice(&want16), 1e-2, "bf16 out"));
    }

    // Elementwise + permute + embedding + rope.
    {
        let n = 999;
        let a = rand_vec(n, 61);
        let b = rand_vec(n, 62);
        let (da, db) = (dev(&a), dev(&b));
        let mut dout = dev(&vec![0.0; n]);
        let mut want = vec![0.0; n];
        rocm::add(&da, &db, &mut dout).unwrap();
        cpu::add(&a, &b, &mut want).unwrap();
        push_case(cases, eval_case("add.n999", "elementwise", &host(&dout), &want, 1e-6, ""));
        rocm::mul(&da, &db, &mut dout).unwrap();
        cpu::mul(&a, &b, &mut want).unwrap();
        push_case(cases, eval_case("mul.n999", "elementwise", &host(&dout), &want, 1e-6, ""));
        rocm::tanh(&da, &mut dout).unwrap();
        cpu::tanh(&a, &mut want).unwrap();
        push_case(cases, eval_case("tanh.n999", "elementwise", &host(&dout), &want, 1e-6, ""));
        rocm::sigmoid(&da, &mut dout).unwrap();
        cpu::sigmoid(&a, &mut want).unwrap();
        push_case(cases, eval_case("sigmoid.n999", "elementwise", &host(&dout), &want, 1e-6, ""));
        let x = rand_vec(48, 63);
        let mut dout = dev(&vec![0.0; 48]);
        rocm::permute_copy(&dev(&x), &mut dout, &[2, 2, 3, 4], &[24, 4, 8, 1]).unwrap();
        let mut want = vec![0.0; 48];
        cpu::permute_copy(&x, &mut want, &[2, 2, 3, 4], &[24, 4, 8, 1]).unwrap();
        push_case(cases, eval_case("permute_copy.2x2x3x4", "shape", &host(&dout), &want, 0.0, "exact"));
    }
    {
        let (vocab, dim, rows) = (100usize, 37usize, 13usize);
        let table = rand_vec(vocab * dim, 41);
        let ids: Vec<u32> = (0..rows).map(|i| ((i * 37 + 5) % vocab) as u32).collect();
        let dids = rocm::DeviceBufferU32::from_host(&ids).unwrap();
        let mut dout = dev(&vec![0.0; rows * dim]);
        rocm::embedding(&dev(&table), &dids, &mut dout, vocab, dim).unwrap();
        let mut want = vec![0.0; rows * dim];
        cpu::embedding(&table, &ids, &mut want, vocab, dim).unwrap();
        push_case(cases, eval_case("embedding.100x37.r13", "embedding", &host(&dout), &want, 0.0, "exact"));
        let (rows, heads, seq, dh) = (30usize, 3usize, 5usize, 16usize);
        let x = rand_vec(rows * dh, 51);
        let mut dx = dev(&x);
        rocm::rope(&mut dx, rows, heads, seq, dh, 0).unwrap();
        let mut want = x.clone();
        cpu::rope(&mut want, rows, heads, seq, dh, 0).unwrap();
        push_case(cases, eval_case("rope.b2t5h3dh16", "rope", &host(&dx), &want, 1e-5, ""));
    }

    // GEMM: odd (tiled), aligned (matrix tier in force), trans_a,
    // batched broadcast. The detail records the dispatch decision so
    // a sweep log proves which kernel actually ran.
    let gemm_detail = |m: usize, n: usize, k: usize, batch: usize| {
        format!(
            "path={:?} cfg={:?} override={:?}",
            gemm_select::select_gemm_ex(rocm::BUILD_ARCH, true, m, n, k, batch),
            gemm_select::select_gemm_config(rocm::BUILD_ARCH, m, n, k),
            gemm_select::gemm_cfg_env_override(),
        )
    };
    for &trans_b in &[false, true] {
        let (m, n, k) = (37usize, 29usize, 53usize);
        let a = rand_vec(m * k, 31);
        let b = rand_vec(k * n, 32);
        let mut dout = dev(&vec![0.0; m * n]);
        rocm::gemm_f32(&dev(&a), &dev(&b), &mut dout, m, n, k, trans_b).unwrap();
        let mut want = vec![0.0; m * n];
        cpu::gemm(&a, &b, &mut want, m, n, k, trans_b).unwrap();
        push_case(cases, eval_case(format!("gemm.f32.37x29x53.trans_b{trans_b}"), "gemm", &host(&dout), &want, 1e-3, "tiled"));
        let (a16, b16) = (from_f32_slice(&a), from_f32_slice(&b));
        rocm::gemm_bf16(&dev_bf16(&a16), &dev_bf16(&b16), &mut dout, m, n, k, trans_b).unwrap();
        cpu::gemm_bf16(&a16, &b16, &mut want, m, n, k, trans_b).unwrap();
        push_case(cases, eval_case(format!("gemm.bf16.37x29x53.trans_b{trans_b}"), "gemm", &host(&dout), &want, 1e-3, gemm_detail(m, n, k, 1)));
    }
    for &(m, n, k, trans_a, trans_b, label) in &[
        (128usize, 128usize, 64usize, false, true, "128x128x64.trans_b"),
        (256, 256, 64, false, true, "256x256x64.trans_b"),
        (128, 64, 128, true, false, "128x64x128.trans_a"),
        (64, 128, 64, false, false, "64x128x64"),
    ] {
        let a = rand_vec(m * k, 201);
        let b = rand_vec(k * n, 202);
        let (a16, b16) = (from_f32_slice(&a), from_f32_slice(&b));
        let mut dout = dev(&vec![0.0; m * n]);
        rocm::gemm_bf16_ex(&dev_bf16(&a16), &dev_bf16(&b16), &mut dout, m, n, k, trans_a, trans_b, &[], &[], &[]).unwrap();
        let af = to_f32_slice(&a16);
        let bf = to_f32_slice(&b16);
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                want[i * n + j] = (0..k)
                    .map(|x| {
                        let av = if trans_a { af[x * m + i] } else { af[i * k + x] };
                        let bv = if trans_b { bf[j * k + x] } else { bf[x * n + j] };
                        av * bv
                    })
                    .sum();
            }
        }
        push_case(cases, eval_case(format!("gemm.bf16_ex.{label}"), "gemm", &host(&dout), &want, 5e-3, gemm_detail(m, n, k, 1)));
    }
    {
        // Batched with b broadcast over the first batch dim.
        let (m, n, k) = (16usize, 16usize, 16usize);
        let a = rand_vec(2 * 3 * m * k, 203);
        let b = rand_vec(3 * k * n, 204);
        let (a16, b16) = (from_f32_slice(&a), from_f32_slice(&b));
        let mut dout = dev(&vec![0.0; 2 * 3 * m * n]);
        rocm::gemm_bf16_ex(&dev_bf16(&a16), &dev_bf16(&b16), &mut dout, m, n, k, false, false, &[2, 3], &[3 * m * k, m * k], &[0, k * n]).unwrap();
        let af = to_f32_slice(&a16);
        let bf = to_f32_slice(&b16);
        let mut want = vec![0.0f32; 2 * 3 * m * n];
        for batch in 0..6 {
            let bb = batch % 3;
            for i in 0..m {
                for j in 0..n {
                    want[batch * m * n + i * n + j] = (0..k)
                        .map(|x| af[batch * m * k + i * k + x] * bf[bb * k * n + x * n + j])
                        .sum();
                }
            }
        }
        push_case(cases, eval_case("gemm.bf16_ex.batched_bcast.2x3x16", "gemm", &host(&dout), &want, 5e-3, gemm_detail(m, n, k, 6)));
    }

    // Attention: naive causal vs CPU, flash vs CPU + backward.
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
        push_case(cases, eval_case("attention_causal.b2h3t17dh32", "attention", &host(&dout), &want, 1e-5, ""));
    }
    {
        let (b, h, t, dh) = (2usize, 3usize, 37usize, 32usize);
        let total = b * h * t * dh;
        let q = rand_vec(total, 231);
        let k = rand_vec(total, 232);
        let v = rand_vec(total, 233);
        let dout_h = rand_vec(total, 234);
        let scale = 1.0 / (dh as f32).sqrt();
        let (dq_, dk_, dv_, ddout) = (dev(&q), dev(&k), dev(&v), dev(&dout_h));
        let mut out = dev(&vec![0.0; total]);
        let mut lse = dev(&vec![0.0; b * h * t]);
        rocm::flash_attention(&dq_, &dk_, &dv_, &mut out, Some(&mut lse), b, h, t, dh, scale).unwrap();
        let mut want = vec![0.0; total];
        cpu::attention_causal(&q, &k, &v, &mut want, b, h, t, dh, scale).unwrap();
        push_case(cases, eval_case("flash_attention.fwd.b2h3t37dh32", "attention", &host(&out), &want, 1e-5, ""));
        let mut dq = dev(&vec![0.0; total]);
        let mut dk = dev(&vec![0.0; total]);
        let mut dv = dev(&vec![0.0; total]);
        rocm::flash_attention_backward(&dq_, &dk_, &dv_, &out, &lse, &ddout, &mut dq, &mut dk, &mut dv, b, h, t, dh, scale).unwrap();
        // Host adjoint from naive probs (same math as rocm_bench).
        let at = |bb: usize, hh: usize, tt: usize, j: usize| ((bb * h + hh) * t + tt) * dh + j;
        let mut probs = vec![0.0f32; b * h * t * t];
        for bb in 0..b {
            for hh in 0..h {
                for i in 0..t {
                    let mut scores = vec![f32::MIN; t];
                    for j in 0..=i {
                        scores[j] = (0..dh).map(|x| q[at(bb, hh, i, x)] * k[at(bb, hh, j, x)]).sum::<f32>() * scale;
                    }
                    let mx = scores[..=i].iter().cloned().fold(f32::MIN, f32::max);
                    let sum: f32 = scores[..=i].iter().map(|s| (s - mx).exp()).sum();
                    for j in 0..=i {
                        probs[((bb * h + hh) * t + i) * t + j] = (scores[j] - mx).exp() / sum;
                    }
                }
            }
        }
        let (mut want_dq, mut want_dk, mut want_dv) =
            (vec![0.0f32; total], vec![0.0f32; total], vec![0.0f32; total]);
        for bb in 0..b {
            for hh in 0..h {
                for i in 0..t {
                    let di: f32 = (0..dh).map(|x| dout_h[at(bb, hh, i, x)] * want[at(bb, hh, i, x)]).sum();
                    for j in 0..=i {
                        let p = probs[((bb * h + hh) * t + i) * t + j];
                        let dp: f32 = (0..dh).map(|x| dout_h[at(bb, hh, i, x)] * v[at(bb, hh, j, x)]).sum();
                        let ds = p * (dp - di) * scale;
                        for x in 0..dh {
                            want_dv[at(bb, hh, j, x)] += p * dout_h[at(bb, hh, i, x)];
                            want_dq[at(bb, hh, i, x)] += ds * k[at(bb, hh, j, x)];
                            want_dk[at(bb, hh, j, x)] += ds * q[at(bb, hh, i, x)];
                        }
                    }
                }
            }
        }
        push_case(cases, eval_case("flash_attention.bwd.dq", "attention", &host(&dq), &want_dq, 1e-4, "atomic dq"));
        push_case(cases, eval_case("flash_attention.bwd.dk", "attention", &host(&dk), &want_dk, 1e-4, ""));
        push_case(cases, eval_case("flash_attention.bwd.dv", "attention", &host(&dv), &want_dv, 1e-4, ""));
    }

    // Delta recurrent + chunkwise (config label from the env in force;
    // lean/default is chosen inside the HIP host entry per process).
    let delta_label = std::env::var("MOREL_FLOW_DELTA_CFG")
        .unwrap_or_else(|_| "default(unset)".into());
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
        rocm::delta_recurrent(&dev(&q), &dev(&k), &dev(&v), &dev(&alpha), &dev(&beta), &mut dout, Some(&mut dstate), b, h, t, dh).unwrap();
        let mut want = vec![0.0; total];
        let mut want_state = vec![0.0; b * h * dh * dh];
        cpu::delta_recurrent(&q, &k, &v, &alpha, &beta, &mut want, &mut want_state, b, h, t, dh).unwrap();
        push_case(cases, eval_case("delta_recurrent.b2h3t19dh32", "delta", &host(&dout), &want, 1e-4, ""));
        push_case(cases, eval_case("delta_recurrent.state", "delta", &host(&dstate), &want_state, 1e-4, ""));
    }
    {
        let (batch, heads, seq, chunk, dh) = (2usize, 4usize, 40usize, 16usize, 32usize);
        let n = batch * heads * seq * dh;
        let q = rand_vec(n, 241);
        let k = rand_vec(n, 242);
        let v = rand_vec(n, 243);
        let beta: Vec<f32> = rand_vec(batch * seq, 244).iter().map(|x| 0.5 + 0.45 * x).collect();
        let alpha: Vec<f32> = rand_vec(batch * heads * seq, 245).iter().map(|x| 0.95 + 0.049 * x).collect();
        let dout_h = rand_vec(n, 246);
        let (want, want_e, want_snap) = morel_flow::models::delta_chunkwise_ref(
            &q, &k, &v, &beta, &alpha, batch, heads, seq, chunk, dh,
        );
        let (dq_, dk_, dv_, dbeta_, dalpha_) = (dev(&q), dev(&k), dev(&v), dev(&beta), dev(&alpha));
        let mut out = dev(&vec![0.0; n]);
        let mut e_saved = dev(&vec![0.0; n]);
        let nchunk = seq.div_ceil(chunk);
        let mut snap = dev(&vec![0.0; batch * heads * nchunk * dh * dh]);
        rocm::delta_chunkwise(&dq_, &dk_, &dv_, &dbeta_, &dalpha_, &mut out, Some(&mut e_saved), Some(&mut snap), batch, heads, seq, chunk, dh).unwrap();
        let detail = format!("delta_cfg={delta_label}");
        push_case(cases, eval_case("delta_chunkwise.fwd.b2h4t40c16dh32", "delta", &host(&out), &want, 1e-4, &detail));
        push_case(cases, eval_case("delta_chunkwise.e_saved", "delta", &host(&e_saved), &want_e, 1e-4, &detail));
        push_case(cases, eval_case("delta_chunkwise.state_snap", "delta", &host(&snap), &want_snap, 1e-4, &detail));
        let (want_dq, want_dk, want_dv, want_dbeta, want_dalpha) =
            morel_flow::models::delta_chunkwise_ref_backward(
                &q, &k, &v, &beta, &alpha, &want_e, &want_snap, &dout_h, batch, heads, seq, chunk, dh,
            );
        let ddout = dev(&dout_h);
        let mut dq = dev(&vec![0.0; n]);
        let mut dk = dev(&vec![0.0; n]);
        let mut dv = dev(&vec![0.0; n]);
        let mut dbeta = dev(&vec![0.0; batch * seq]);
        let mut dalpha = dev(&vec![0.0; batch * heads * seq]);
        let mut workspace = dev(&vec![0.0; batch * heads * rocm::delta_chunkwise_workspace_len(chunk, dh)]);
        rocm::delta_chunkwise_backward(&dq_, &dk_, &dv_, &dbeta_, &dalpha_, &e_saved, &snap, &ddout, &mut dq, &mut dk, &mut dv, &mut dbeta, &mut dalpha, &mut workspace, batch, heads, seq, chunk, dh).unwrap();
        push_case(cases, eval_case("delta_chunkwise.bwd.dq", "delta", &host(&dq), &want_dq, 1e-3, &detail));
        push_case(cases, eval_case("delta_chunkwise.bwd.dk", "delta", &host(&dk), &want_dk, 1e-3, &detail));
        push_case(cases, eval_case("delta_chunkwise.bwd.dv", "delta", &host(&dv), &want_dv, 1e-3, &detail));
        push_case(cases, eval_case("delta_chunkwise.bwd.dbeta", "delta", &host(&dbeta), &want_dbeta, 1e-3, "atomic over heads"));
        push_case(cases, eval_case("delta_chunkwise.bwd.dalpha", "delta", &host(&dalpha), &want_dalpha, 1e-3, &detail));
    }

    // Fused CE f32 + bf16, bf16 backwards, casts.
    {
        let (rows, cols) = (7usize, 130usize);
        let logits: Vec<f32> = rand_vec(rows * cols, 221).iter().map(|x| x * 3.0).collect();
        let targets: Vec<u32> = (0..rows).map(|i| ((i * 37) % cols) as u32).collect();
        let dt = rocm::DeviceBufferU32::from_host(&targets).unwrap();
        let host_ce = |logits: &[f32]| {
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
            (want_loss, want_dl)
        };
        let dl = dev(&logits);
        let mut lse = dev(&vec![0.0; rows]);
        let mut row_loss = dev(&vec![0.0; rows]);
        rocm::cross_entropy_fused(&dl, &dt, &mut lse, &mut row_loss, rows, cols).unwrap();
        let (want_loss, want_dl) = host_ce(&logits);
        push_case(cases, eval_case("cross_entropy_fused.fwd.7x130", "ce", &host(&row_loss), &want_loss, 1e-5, ""));
        let grad_scalar = dev(&[1.0f32]);
        let mut dlogits = dev(&vec![0.0; rows * cols]);
        rocm::cross_entropy_fused_backward(&dl, &lse, &dt, &grad_scalar, &mut dlogits, rows, cols).unwrap();
        push_case(cases, eval_case("cross_entropy_fused.bwd.7x130", "ce", &host(&dlogits), &want_dl, 1e-6, ""));
        let logits16 = from_f32_slice(&logits);
        let dl16 = dev_bf16(&logits16);
        let mut lse16 = dev(&vec![0.0; rows]);
        let mut row_loss16 = dev(&vec![0.0; rows]);
        rocm::cross_entropy_fused_bf16(&dl16, &dt, &mut lse16, &mut row_loss16, rows, cols).unwrap();
        let (want_loss16, want_dl16) = host_ce(&to_f32_slice(&logits16));
        push_case(cases, eval_case("cross_entropy_fused_bf16.fwd.7x130", "ce", &host(&row_loss16), &want_loss16, 1e-4, "bf16 logits"));
        let mut dlogits16 = dev(&vec![0.0; rows * cols]);
        rocm::cross_entropy_fused_backward_bf16(&dl16, &lse16, &dt, &grad_scalar, &mut dlogits16, rows, cols).unwrap();
        push_case(cases, eval_case("cross_entropy_fused_bf16.bwd.7x130", "ce", &host(&dlogits16), &want_dl16, 1e-5, "bf16 logits"));
    }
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
        rocm::rms_norm_bf16_backward(&x16, &w16, &dg, Some(&mut dx), Some(&mut dw), Some(&mut scratch), rows, cols, 1e-6).unwrap();
        let xf = to_f32_slice(&from_f32_slice(&x));
        let wf = to_f32_slice(&from_f32_slice(&w));
        let mut want_dx = vec![0.0f32; rows * cols];
        let mut want_dw = vec![0.0f32; cols];
        for r in 0..rows {
            let ms = (0..cols).map(|j| xf[r * cols + j].powi(2)).sum::<f32>() / cols as f32;
            let inv = 1.0 / (ms + 1e-6).sqrt();
            let dot: f32 = (0..cols).map(|j| g[r * cols + j] * wf[j] * xf[r * cols + j]).sum();
            for j in 0..cols {
                want_dx[r * cols + j] = inv * g[r * cols + j] * wf[j]
                    - xf[r * cols + j] * inv.powi(3) * dot / cols as f32;
                want_dw[j] += g[r * cols + j] * xf[r * cols + j] * inv;
            }
        }
        push_case(cases, eval_case("rms_norm_bf16_backward.dx", "norm", &host(&dx), &want_dx, 1e-4, ""));
        push_case(cases, eval_case("rms_norm_bf16_backward.dw", "norm", &host(&dw), &want_dw, 1e-4, ""));
        let n = 1000usize;
        let gate = rand_vec(n, 214);
        let up = rand_vec(n, 215);
        let g = rand_vec(n, 216);
        let mut dgate = dev(&vec![0.0; n]);
        let mut dup = dev(&vec![0.0; n]);
        rocm::silu_mul_bf16_backward(&dev_bf16(&from_f32_slice(&gate)), &dev_bf16(&from_f32_slice(&up)), &dev(&g), Some(&mut dgate), Some(&mut dup)).unwrap();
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
        push_case(cases, eval_case("silu_mul_bf16_backward.dgate", "elementwise", &host(&dgate), &want_dgate, 1e-4, ""));
        push_case(cases, eval_case("silu_mul_bf16_backward.dup", "elementwise", &host(&dup), &want_dup, 1e-4, ""));
        // Cast roundtrip is exactly bf16 rounding.
        let x = rand_vec(1000, 217);
        let dx = dev(&x);
        let mut d16 = dev_bf16(&vec![Bf16::ZERO; 1000]);
        rocm::cast_f32_to_bf16(&dx, &mut d16).unwrap();
        let mut back = dev(&vec![0.0; 1000]);
        rocm::cast_bf16_to_f32(&d16, &mut back).unwrap();
        push_case(cases, eval_case("cast.f32_bf16_f32.n1000", "cast", &host(&back), &to_f32_slice(&from_f32_slice(&x)), 0.0, "exact"));
    }

    packed_optimizer_checks(cases);
    allocator_and_graph_checks(cases);
}

/// Packed optimizer kernels vs host references: the launch-reduction
/// path (one launch per op over ~201 descriptors at training scale;
/// here odd sizes + mixed weight decay + clip active/inactive +
/// repeated packed_add as grad accumulation).
#[cfg(feature = "rocm")]
fn packed_optimizer_checks(cases: &mut Vec<CheckCase>) {
    use morel_flow::rocm;
    fn dev(host: &[f32]) -> rocm::DeviceBuffer {
        rocm::DeviceBuffer::from_host(host).expect("hipMalloc/copy f32")
    }
    fn host(buf: &rocm::DeviceBuffer) -> Vec<f32> {
        rocm::synchronize().expect("synchronize");
        let mut v = vec![0.0f32; buf.len()];
        buf.copy_to_host(&mut v).expect("copy to host");
        v
    }

    let sizes = [1usize, 3, 37, 1024, 4097];
    let total: i64 = sizes.iter().sum::<usize>() as i64;

    // packed_add + accumulation (two rounds into the same dst).
    {
        let mut dsts: Vec<rocm::DeviceBuffer> = Vec::new();
        let mut srcs: Vec<rocm::DeviceBuffer> = Vec::new();
        let mut want: Vec<Vec<f32>> = Vec::new();
        for (i, &n) in sizes.iter().enumerate() {
            let d0 = rand_vec(n, 401 + i as u32);
            let s1 = rand_vec(n, 411 + i as u32);
            let s2 = rand_vec(n, 421 + i as u32);
            want.push(d0.iter().zip(&s1).zip(&s2).map(|((d, a), b)| d + a + b).collect());
            dsts.push(dev(&d0));
            srcs.push(dev(&s1));
            // second source stashed in want computation only; upload below
            let _ = s2;
        }
        let mut offset = 0i64;
        let descs: Vec<rocm::PackedAddDesc> = dsts
            .iter()
            .zip(&srcs)
            .zip(&sizes)
            .map(|((d, s), &n)| {
                let desc = rocm::PackedAddDesc {
                    dst: d.as_ptr() as *mut f32,
                    src: s.as_ptr(),
                    n: n as i64,
                    offset,
                };
                offset += n as i64;
                desc
            })
            .collect();
        rocm::packed_add(&descs, total).unwrap();
        // Round 2 with fresh sources (accumulation semantics).
        let srcs2: Vec<rocm::DeviceBuffer> = sizes
            .iter()
            .enumerate()
            .map(|(i, &n)| dev(&rand_vec(n, 421 + i as u32)))
            .collect();
        let mut offset = 0i64;
        let descs2: Vec<rocm::PackedAddDesc> = dsts
            .iter()
            .zip(&srcs2)
            .zip(&sizes)
            .map(|((d, s), &n)| {
                let desc = rocm::PackedAddDesc {
                    dst: d.as_ptr() as *mut f32,
                    src: s.as_ptr(),
                    n: n as i64,
                    offset,
                };
                offset += n as i64;
                desc
            })
            .collect();
        rocm::packed_add(&descs2, total).unwrap();
        let got: Vec<f32> = dsts.iter().flat_map(|d| host(d)).collect();
        let want_flat: Vec<f32> = want.into_iter().flatten().collect();
        push_case(cases, eval_case("packed_add.accum2.odd_sizes", "optimizer", &got, &want_flat, 1e-6, "sizes 1,3,37,1024,4097"));
    }

    // adamw_packed vs adamw_ref, mixed per-descriptor weight decay.
    {
        let (lr, b1, b2, eps) = (1e-3f32, 0.9f32, 0.95f32, 1e-8f32);
        let wds = [0.1f32, 0.0, 0.1, 0.0, 0.1];
        let mut params = Vec::new();
        let mut grads = Vec::new();
        let mut avgs = Vec::new();
        let mut sqs = Vec::new();
        let (mut want_p, mut want_m, mut want_v) = (Vec::new(), Vec::new(), Vec::new());
        for (i, &n) in sizes.iter().enumerate() {
            let mut p = rand_vec(n, 431 + i as u32);
            let g: Vec<f32> = rand_vec(n, 441 + i as u32).iter().map(|x| x * 0.1).collect();
            let mut m: Vec<f32> = rand_vec(n, 451 + i as u32).iter().map(|x| x * 0.01).collect();
            let mut v: Vec<f32> = rand_vec(n, 461 + i as u32).iter().map(|x| x * x * 0.001).collect();
            params.push(dev(&p));
            grads.push(dev(&g));
            avgs.push(dev(&m));
            sqs.push(dev(&v));
            morel_flow::adamw_ref::adamw_step_ref(&mut p, &g, &mut m, &mut v, lr, b1, b2, eps, wds[i], 3);
            want_p.extend(p);
            want_m.extend(m);
            want_v.extend(v);
        }
        let mut offset = 0i64;
        let descs: Vec<rocm::PackedAdamwDesc> = (0..sizes.len())
            .map(|i| {
                let desc = rocm::PackedAdamwDesc {
                    param: params[i].as_ptr() as *mut f32,
                    grad: grads[i].as_ptr(),
                    exp_avg: avgs[i].as_ptr() as *mut f32,
                    exp_avg_sq: sqs[i].as_ptr() as *mut f32,
                    n: sizes[i] as i64,
                    offset,
                    weight_decay: wds[i],
                    _pad: 0.0,
                };
                offset += sizes[i] as i64;
                desc
            })
            .collect();
        let (bc1, bc2) = morel_flow::adamw_ref::bias_corrections(b1, b2, 3);
        rocm::adamw_packed(&descs, total, lr, b1, b2, eps, bc1, bc2).unwrap();
        let got_p: Vec<f32> = params.iter().flat_map(|d| host(d)).collect();
        let got_m: Vec<f32> = avgs.iter().flat_map(|d| host(d)).collect();
        let got_v: Vec<f32> = sqs.iter().flat_map(|d| host(d)).collect();
        push_case(cases, eval_case("adamw_packed.param.step3", "optimizer", &got_p, &want_p, 1e-6, "mixed wd 0/0.1"));
        push_case(cases, eval_case("adamw_packed.exp_avg", "optimizer", &got_m, &want_m, 1e-7, ""));
        push_case(cases, eval_case("adamw_packed.exp_avg_sq", "optimizer", &got_v, &want_v, 1e-9, ""));
        // Single-tensor adamw_f32 against the same reference.
        let n = 4097usize;
        let mut p = rand_vec(n, 471);
        let g: Vec<f32> = rand_vec(n, 472).iter().map(|x| x * 0.1).collect();
        let mut m = vec![0.0f32; n];
        let mut v = vec![0.0f32; n];
        let (dp, dg, dm, dv) = (dev(&p), dev(&g), dev(&m), dev(&v));
        let (bc1, bc2) = morel_flow::adamw_ref::bias_corrections(b1, b2, 1);
        rocm::adamw_f32(&dp, &dg, &dm, &dv, lr, b1, b2, eps, 0.1, bc1, bc2).unwrap();
        morel_flow::adamw_ref::adamw_step_ref(&mut p, &g, &mut m, &mut v, lr, b1, b2, eps, 0.1, 1);
        push_case(cases, eval_case("adamw_f32.param.step1.n4097", "optimizer", &host(&dp), &p, 1e-6, ""));
    }

    // grad_clip_packed: active clip and inactive clip.
    for &(max_norm, label) in &[(0.5f32, "active"), (1e9f32, "inactive")] {
        let grads_h: Vec<Vec<f32>> = sizes
            .iter()
            .enumerate()
            .map(|(i, &n)| rand_vec(n, 481 + i as u32))
            .collect();
        let want_sq: f64 = grads_h.iter().flatten().map(|x| (*x as f64) * (*x as f64)).sum();
        let coef = (max_norm as f64 / (want_sq.sqrt() + 1e-6)).min(1.0);
        let grads: Vec<rocm::DeviceBuffer> = grads_h.iter().map(|g| dev(g)).collect();
        let mut offset = 0i64;
        let descs: Vec<rocm::PackedGradDesc> = grads
            .iter()
            .zip(&sizes)
            .map(|(g, &n)| {
                let desc = rocm::PackedGradDesc {
                    grad: g.as_ptr() as *mut f32,
                    n: n as i64,
                    offset,
                };
                offset += n as i64;
                desc
            })
            .collect();
        let mut partials = dev(&vec![0.0; 256]);
        let mut total_sq = dev(&[0.0f32]);
        rocm::grad_clip_packed(&descs, total, &mut partials, &mut total_sq, max_norm).unwrap();
        let got_sq = host(&total_sq)[0] as f64;
        let rel = ((got_sq - want_sq) / want_sq).abs() as f32;
        push_case(cases, eval_case(format!("grad_clip_packed.total_sq.{label}"), "optimizer", &[rel], &[0.0], 1e-5, "relative err"));
        let got: Vec<f32> = grads.iter().flat_map(|d| host(d)).collect();
        let want: Vec<f32> = grads_h.iter().flatten().map(|x| (*x as f64 * coef) as f32).collect();
        push_case(cases, eval_case(format!("grad_clip_packed.scaled.{label}"), "optimizer", &got, &want, 1e-5, &format!("coef={coef:.6}")));
    }
}

#[cfg(feature = "rocm")]
fn allocator_and_graph_checks(cases: &mut Vec<CheckCase>) {
    use morel_flow::rocm;
    // Caching allocator: same-size repeat allocation must hit cache.
    rocm::synchronize().unwrap();
    let before = rocm::allocator_stats();
    for _ in 0..8 {
        let buf = rocm::DeviceBuffer::from_host(&vec![1.0f32; 12345]).unwrap();
        std::hint::black_box(buf.len());
    }
    rocm::synchronize().unwrap();
    let after = rocm::allocator_stats();
    push_case(
        cases,
        bool_case(
            "allocator.cache_reuse",
            "allocator",
            after.cache_hits > before.cache_hits,
            format!(
                "hits {}->{}, hip_malloc {}->{}, cached {}B peak_live {}B",
                before.cache_hits, after.cache_hits, before.hip_malloc_calls,
                after.hip_malloc_calls, after.bytes_cached, after.bytes_peak_live
            ),
        ),
    );

    // Allocator statistics self-consistency: reserved = live +
    // cached, allocated <= live capacity, fragmentation in [0,1).
    push_case(
        cases,
        bool_case(
            "allocator.stats_consistency",
            "allocator",
            after.bytes_reserved() == after.bytes_live + after.bytes_cached
                && after.bytes_allocated <= after.bytes_live
                && (0.0..1.0).contains(&after.fragmentation_ratio()),
            format!(
                "allocated {}B live {}B cached {}B reserved {}B peak_reserved {}B \
                 frag {:.3} largest_cached {}B oversized_reuses {} evictions {}",
                after.bytes_allocated,
                after.bytes_live,
                after.bytes_cached,
                after.bytes_reserved(),
                after.bytes_peak_reserved,
                after.fragmentation_ratio(),
                after.largest_cached_block,
                after.oversized_reuses,
                after.evictions
            ),
        ),
    );

    // Pinned staging + async H2D + double-buffered ids uploader
    // (the PrefetchSampler-facing IdsUploader path). Explicitly
    // not_run when MOREL_FLOW_PINNED=0 — never a faked pass.
    if !rocm::pinned_memory_enabled() {
        push_case(
            cases,
            not_run_case(
                "pinned.ids_preupload",
                "pinned",
                0.0,
                "MOREL_FLOW_PINNED=0 disables pinned memory",
            ),
        );
    } else {
        use morel_flow::data::DoubleBufferUploader;
        let ids_h: Vec<u32> = (0..1024u32).map(|i| (i * 31 + 7) % 32000).collect();
        let mut pinned = rocm::PinnedBufferU32::new(ids_h.len()).unwrap();
        pinned.as_mut_slice().copy_from_slice(&ids_h);
        let stream = rocm::Stream::new().unwrap();
        let dev_ids = rocm::DeviceBufferU32::new(ids_h.len()).unwrap();
        dev_ids.copy_from_pinned_async(&pinned, &stream).unwrap();
        stream.synchronize().unwrap();
        let mut got = vec![0u32; ids_h.len()];
        dev_ids.copy_to_host(&mut got).unwrap();
        push_case(
            cases,
            bool_case(
                "pinned.async_h2d_roundtrip",
                "pinned",
                got == ids_h,
                format!("{} ids via hipHostMalloc + hipMemcpyAsync", ids_h.len()),
            ),
        );
        // Two batches through alternating slots; contents must land
        // in the right slot buffers after wait().
        let mut uploader =
            DoubleBufferUploader::new(rocm::PinnedIdsUploader::new().unwrap());
        let x1: Vec<usize> = (0..64).map(|i| i % 97).collect();
        let y1: Vec<usize> = x1.iter().map(|v| v + 1).collect();
        let x2: Vec<usize> = (0..64).map(|i| (i * 3) % 89).collect();
        let y2: Vec<usize> = x2.iter().map(|v| v + 2).collect();
        let h1 = uploader.preupload_next(&x1, &y1).unwrap();
        let h2 = uploader.preupload_next(&x2, &y2).unwrap();
        uploader.inner().wait().unwrap();
        let read_slot = |slot: usize| {
            let (ids, targets) = uploader.inner().slot_buffers(slot).unwrap();
            let (mut a, mut b) = (vec![0u32; 64], vec![0u32; 64]);
            ids.copy_to_host(&mut a).unwrap();
            targets.copy_to_host(&mut b).unwrap();
            (a, b)
        };
        let (s0_ids, s0_tg) = read_slot(h1.slot);
        let (s1_ids, s1_tg) = read_slot(h2.slot);
        let as_u32 = |v: &[usize]| v.iter().map(|&i| i as u32).collect::<Vec<_>>();
        push_case(
            cases,
            bool_case(
                "pinned.ids_preupload",
                "pinned",
                h1.slot != h2.slot
                    && s0_ids == as_u32(&x1)
                    && s0_tg == as_u32(&y1)
                    && s1_ids == as_u32(&x2)
                    && s1_tg == as_u32(&y2),
                "DoubleBufferUploader<PinnedIdsUploader>, 2 slots x 64 ids",
            ),
        );
    }

    // HIP Graph small chain: capture add+tanh, poison, replay, and
    // replay again after updating inputs outside the graph.
    let n = 4096usize;
    let a_h = rand_vec(n, 261);
    let b_h = rand_vec(n, 262);
    let a = rocm::DeviceBuffer::from_host(&a_h).unwrap();
    let b = rocm::DeviceBuffer::from_host(&b_h).unwrap();
    let mut tmp = rocm::DeviceBuffer::from_host(&vec![0.0; n]).unwrap();
    let mut out = rocm::DeviceBuffer::from_host(&vec![0.0; n]).unwrap();
    let stream = rocm::Stream::new().unwrap();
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
    out.fill_zero().unwrap();
    rocm::synchronize().unwrap();
    graph.launch(&stream).unwrap();
    stream.synchronize().unwrap();
    let want: Vec<f32> = a_h.iter().zip(&b_h).map(|(x, y)| (x + y).tanh()).collect();
    let mut got = vec![0.0f32; n];
    out.copy_to_host(&mut got).unwrap();
    push_case(cases, eval_case("hip_graph.replay.add_tanh", "graph", &got, &want, 1e-6, ""));
    // Update inputs in place (same addresses), replay: new result.
    let a2 = rand_vec(n, 263);
    a.copy_from_host(&a2).unwrap();
    graph.launch(&stream).unwrap();
    stream.synchronize().unwrap();
    let want2: Vec<f32> = a2.iter().zip(&b_h).map(|(x, y)| (x + y).tanh()).collect();
    out.copy_to_host(&mut got).unwrap();
    push_case(cases, eval_case("hip_graph.replay_after_input_update", "graph", &got, &want2, 1e-6, ""));
}

fn check(require_rocm: bool) -> i32 {
    let mut cases: Vec<CheckCase> = Vec::new();
    // Model-level: f32 / bf16-Linear / bf16+fused vs CPU composed.
    #[cfg(feature = "rocm")]
    let mut gpu_results: Vec<(bool, bool, CheckResult)> = Vec::new();
    for (bf16_linear, fused) in [(false, false), (true, false), (true, true)] {
        let label = match (bf16_linear, fused) {
            (false, _) => "f32",
            (true, false) => "bf16_linear",
            (true, true) => "bf16_linear_fused",
        };
        let cpu = run_check_once(bf16_linear, fused, Device::Cpu);
        println!(
            "check model.{label}: CPU reference loss {:.6} -> after step {:.6} ({} params with grad)",
            cpu.loss,
            cpu.loss_after_step,
            cpu.grads.len()
        );
        #[cfg(not(feature = "rocm"))]
        {
            push_case(
                &mut cases,
                not_run_case(
                    format!("model.{label}"),
                    "model",
                    1e-3,
                    "no rocm feature in this build; rebuild --features rocm on the GPU machine",
                ),
            );
        }
        #[cfg(feature = "rocm")]
        {
            let gpu = run_check_once(bf16_linear, fused, Device::Rocm);
            push_case(&mut cases, eval_case(format!("model.{label}.loss"), "model", &[gpu.loss], &[cpu.loss], 1e-3, ""));
            push_case(&mut cases, eval_case(format!("model.{label}.loss_after_step"), "model", &[gpu.loss_after_step], &[cpu.loss_after_step], 1e-3, "bf16 weight re-cast"));
            if gpu.grads.len() != cpu.grads.len() {
                push_case(&mut cases, bool_case(format!("model.{label}.grads"), "model", false, format!("grad param count gpu {} cpu {}", gpu.grads.len(), cpu.grads.len())));
            } else {
                let mut worst = (0.0f32, String::new());
                for ((name, g_gpu), (_, g_cpu)) in gpu.grads.iter().zip(&cpu.grads) {
                    let d = max_abs_diff(g_gpu, g_cpu);
                    if d > worst.0 {
                        worst = (d, name.clone());
                    }
                }
                push_case(&mut cases, eval_case(format!("model.{label}.grads"), "model", &[worst.0], &[0.0], 1e-3, format!("worst param {}", worst.1)));
            }
            push_case(&mut cases, eval_case(format!("model.{label}.adamw_step"), "model", &gpu.wqkv_after_step, &cpu.wqkv_after_step, 1e-5, "blocks.0.wqkv.weight"));
            push_case(&mut cases, eval_case(format!("model.{label}.adamw_step2"), "model", &gpu.wqkv_after_step2, &cpu.wqkv_after_step2, 1e-5, "blocks.0.wqkv.weight"));
            gpu_results.push((bf16_linear, fused, gpu));
        }
    }
    #[cfg(feature = "rocm")]
    {
        // Fused vs composed on device (both bf16-Linear): isolates the
        // fused delta/flash/CE kernels from bf16 rounding.
        let composed = &gpu_results[1].2;
        let fused = &gpu_results[2].2;
        push_case(&mut cases, eval_case("model.fused_vs_composed.loss", "model", &[fused.loss], &[composed.loss], 2e-3, ""));
        let mut worst = 0.0f32;
        for ((_, g_f), (_, g_c)) in fused.grads.iter().zip(&composed.grads) {
            worst = worst.max(max_abs_diff(g_f, g_c));
        }
        push_case(&mut cases, eval_case("model.fused_vs_composed.grads", "model", &[worst], &[0.0], 2e-3, "worst param"));
        kernel_checks(&mut cases);
        // Whole-micro-batch graph capture/replay vs uncaptured grads.
        // catch_unwind so a capture panic becomes a named FAIL case
        // in the JSON instead of losing the whole report.
        let graph_result = std::panic::catch_unwind(|| graph_check(false));
        match graph_result {
            Ok(0) => push_case(&mut cases, bool_case("hip_graph.model_microbatch_replay", "graph", true, "see graph-check lines above")),
            Ok(code) => push_case(&mut cases, bool_case("hip_graph.model_microbatch_replay", "graph", false, format!("graph-check exit {code}"))),
            Err(_) => push_case(&mut cases, bool_case("hip_graph.model_microbatch_replay", "graph", false, "graph-check panicked (see stderr)")),
        }
    }
    #[cfg(not(feature = "rocm"))]
    {
        for (name, category) in [
            ("kernels.per_op_cpu_oracle", "kernel"),
            ("gemm.tiers_env_sweep", "gemm"),
            ("delta.default_lean_env_sweep", "delta"),
            ("optimizer.packed_adamw_clip_accum", "optimizer"),
            ("allocator.cache_reuse", "allocator"),
            ("pinned.ids_preupload", "pinned"),
            ("hip_graph.replay", "graph"),
        ] {
            push_case(
                &mut cases,
                not_run_case(name, category, 0.0, "no rocm feature in this build"),
            );
        }
    }

    let (pass, fail, not_run) = summarize(&cases);
    let build_arch = if cfg!(feature = "rocm") {
        #[cfg(feature = "rocm")]
        {
            morel_flow::rocm::BUILD_ARCH
        }
        #[cfg(not(feature = "rocm"))]
        {
            "n/a"
        }
    } else {
        "n/a"
    };
    let gemm_cfg = std::env::var("MOREL_FLOW_GEMM_CFG")
        .unwrap_or_else(|_| "auto(unset)".into());
    let delta_cfg = std::env::var("MOREL_FLOW_DELTA_CFG")
        .unwrap_or_else(|_| "default(unset)".into());
    println!(
        "{}",
        check_report_json(
            &cases,
            cfg!(feature = "rocm"),
            build_arch,
            &gemm_cfg,
            &delta_cfg,
        )
    );
    println!("check: {pass} pass, {fail} fail, {not_run} not_run");
    if fail > 0 {
        let names: Vec<&str> = cases
            .iter()
            .filter(|c| c.status == CheckStatus::Fail)
            .map(|c| c.name.as_str())
            .collect();
        eprintln!("check FAILED ops: {}", names.join(", "));
        return 1;
    }
    if require_rocm && (not_run > 0 || !cfg!(feature = "rocm")) {
        eprintln!(
            "check: --require-rocm but {not_run} case(s) not_run \
             (rocm_feature={}); refusing to call this validated",
            cfg!(feature = "rocm")
        );
        return 2;
    }
    0
}

// ---------------------------------------------------------------------
// --train: throughput
// ---------------------------------------------------------------------

fn train(args: &Args) -> i32 {
    // Structured per-step lines go through the log module (stderr,
    // MOREL_LOG / MOREL_LOG_FORMAT=json honored); stdout keeps the
    // one-line JSON report the validation script parses.
    morel_flow::log::init_from_env();
    let (cfg, device) = if args.tiny {
        let cfg = MoreLFlashConfig {
            bf16_linear: !args.f32_path,
            fused_delta: args.fused,
            flash_attention: args.fused,
            fused_ce: args.fused,
            ..MoreLFlashConfig::tiny()
        };
        // Tiny smoke runs wherever; ROCm if built, else CPU.
        let device = if cfg!(feature = "rocm") {
            Device::Rocm
        } else {
            Device::Cpu
        };
        (cfg, device)
    } else {
        if !cfg!(feature = "rocm") {
            eprintln!(
                "--train at default scale needs the ROCm build: \
                 MOREL_FLOW_ARCH=gfx1100 cargo run --release --features rocm \
                 --example rocm_train_step -- --train\n\
                 (or --train --tiny for the CPU smoke). Not faking GPU numbers."
            );
            return 2;
        }
        let cfg = MoreLFlashConfig {
            bf16_linear: !args.f32_path,
            fused_delta: args.fused,
            flash_attention: args.fused,
            fused_ce: args.fused,
            seed: args.seed,
            ..MoreLFlashConfig::default()
        };
        (cfg, Device::Rocm)
    };
    let (seq, micro_batch, accum) = if args.tiny {
        (8, 2, 2)
    } else {
        (args.seq, args.micro_batch, args.accum)
    };
    let params = cfg.num_params();
    let heads = cfg.heads;
    let chunk = cfg.chunk;
    let vocab = cfg.vocab;
    let bf16_linear = cfg.bf16_linear;

    let mut model = MoreLFlash::new(cfg);
    model.to(device);
    // Weight-decay grouping mirrors the PyTorch baseline: ndim>=2
    // decays, the rest does not; ONE AdamW instance with
    // per-parameter decay, so a step is one packed launch.
    let named = model.named_parameters();
    let weight_decays: Vec<f32> = named
        .iter()
        .map(|(_, p)| if p.shape().len() >= 2 { 0.1 } else { 0.0 })
        .collect();
    let all_params: Vec<_> = named.into_iter().map(|(_, p)| p).collect();
    let mut opt = AdamW::new_with_weight_decays(
        all_params.clone(),
        args.lr,
        (0.9, 0.95),
        1e-8,
        weight_decays,
    );

    // Synthetic tokens pre-uploaded once per micro-batch slot and
    // reused every step (no per-micro-batch H2D; graph-capture
    // legal). Real data would update() the buffers between steps.
    let batches: Vec<PreuploadedBatch> = (0..accum)
        .map(|i| {
            PreuploadedBatch::new(
                &synthetic_ids(micro_batch * seq, vocab, args.seed + 2 * i as u64),
                &synthetic_ids(micro_batch * seq, vocab, args.seed + 2 * i as u64 + 1),
                micro_batch,
                seq,
                device,
            )
        })
        .collect();
    // Accumulation scale folded into a reused backward seed.
    let seed = Tensor::seed_scalar(1.0 / accum as f32, device);
    let tokens_per_step = micro_batch * accum * seq;

    // One optimizer step; returns (fwd_s, bwd_s, opt_s, mean_loss,
    // grad_norm). Loss scalars are detached and summed on device
    // (two tiny launches per micro-batch, counted in the profile)
    // so the host readback is one scalar per step, taken after the
    // clip readback has already synchronized the step's fwd/bwd.
    let mut step = |segmented: bool| -> (f64, f64, f64, f32, f32) {
        opt.zero_grad();
        let (mut fwd, mut bwd) = (0.0f64, 0.0f64);
        let mut loss_sum: Option<Tensor> = None;
        for batch_data in &batches {
            if segmented {
                sync(device);
            }
            let t0 = Instant::now();
            let (_, loss) = model.forward_with_loss_preuploaded(batch_data);
            let detached = morel_flow::tensor::no_grad(|| loss.detach());
            loss_sum = Some(match loss_sum {
                None => detached,
                Some(acc) => morel_flow::tensor::no_grad(|| acc.add(&detached)),
            });
            if segmented {
                sync(device);
                fwd += t0.elapsed().as_secs_f64();
            }
            let t0 = Instant::now();
            loss.backward_with_seed(&seed);
            if segmented {
                sync(device);
                bwd += t0.elapsed().as_secs_f64();
            }
        }
        let t0 = Instant::now();
        // Clip 1.0 like the PyTorch baseline (device norm+scale;
        // returned norm readback syncs once per step, priced).
        let grad_norm = clip_grad_norm_(&all_params, 1.0);
        let mean_loss = loss_sum.expect("accum >= 1").item() / accum as f32;
        opt.step();
        if segmented {
            sync(device);
        }
        (fwd, bwd, t0.elapsed().as_secs_f64(), mean_loss, grad_norm)
    };

    println!(
        "train: device={device:?} params={params} heads={heads} seq={seq} \
         micro_batch={micro_batch} accum={accum} chunk={chunk} \
         bf16_linear={bf16_linear} tokens_per_step={tokens_per_step} \
         data=synthetic-preuploaded-ids-reused warmup={} timed={}",
        args.warmup_steps, args.timed_steps
    );
    // Per-step structured log line (stderr via log module):
    // step/phase/loss/grad_norm/tok_per_s. tok_per_s here is the
    // step's wall rate (the clip+loss readbacks sync each step, so
    // it tracks device time closely); the headline tok_per_s in
    // the JSON below remains the timed-phase aggregate.
    let mut step_no = 0usize;
    let mut last_loss = f32::NAN;
    let mut last_grad_norm = f32::NAN;
    let mut non_finite_loss = false;
    let mut log_step = |phase: &str, loss: f32, grad_norm: f32, wall_s: f64| {
        step_no += 1;
        last_loss = loss;
        last_grad_norm = grad_norm;
        if !loss.is_finite() {
            non_finite_loss = true;
        }
        morel_flow::log_info!(
            "train",
            "step",
            step = step_no,
            phase = phase,
            loss = format!("{loss:.4}"),
            grad_norm = format!("{grad_norm:.4}"),
            tok_per_s = format!("{:.0}", tokens_per_step as f64 / wall_s.max(1e-9)),
            tokens = tokens_per_step
        );
    };
    for _ in 0..args.warmup_steps {
        let t0 = Instant::now();
        let (_, _, _, loss, grad_norm) = step(false);
        log_step("warmup", loss, grad_norm, t0.elapsed().as_secs_f64());
    }
    sync(device);
    if args.profile {
        launch_profile::set_enabled(true);
        launch_profile::reset();
    }
    let profile_before = launch_profile::snapshot();
    let mut timed_loss_sum = 0.0f64;
    let t0 = Instant::now();
    for _ in 0..args.timed_steps {
        let step_t0 = Instant::now();
        let (_, _, _, loss, grad_norm) = step(false);
        timed_loss_sum += loss as f64;
        log_step("timed", loss, grad_norm, step_t0.elapsed().as_secs_f64());
    }
    sync(device);
    let dt = t0.elapsed().as_secs_f64();
    let tok_per_s = tokens_per_step as f64 * args.timed_steps as f64 / dt;
    let ms_per_step = dt / args.timed_steps as f64 * 1e3;
    let loss_mean_timed = if args.timed_steps > 0 {
        timed_loss_sum / args.timed_steps as f64
    } else {
        f64::NAN
    };

    let mut segs: Vec<(f64, f64, f64)> = Vec::new();
    for _ in 0..args.segment_steps {
        let step_t0 = Instant::now();
        let (fwd, bwd, opt_s, loss, grad_norm) = step(true);
        segs.push((fwd, bwd, opt_s));
        log_step("segmented", loss, grad_norm, step_t0.elapsed().as_secs_f64());
    }
    let median_ms = |idx: usize, segs: &mut Vec<(f64, f64, f64)>| {
        let mut v: Vec<f64> = segs
            .iter()
            .map(|s| [s.0, s.1, s.2][idx] * 1e3)
            .collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if v.is_empty() {
            0.0
        } else {
            v[v.len() / 2]
        }
    };
    let (seg_fwd, seg_bwd, seg_opt) = (
        median_ms(0, &mut segs),
        median_ms(1, &mut segs),
        median_ms(2, &mut segs),
    );
    let eff_tflops = 6.0 * params as f64 * tok_per_s / 1e12;
    let gfx_arch = if cfg!(feature = "rocm") {
        #[cfg(feature = "rocm")]
        {
            morel_flow::rocm::BUILD_ARCH
        }
        #[cfg(not(feature = "rocm"))]
        {
            "n/a"
        }
    } else {
        "n/a"
    };
    let commit = std::env::var("MOREL_FLOW_COMMIT").unwrap_or_else(|_| "unknown".into());
    println!(
        "tok/s {tok_per_s:.0}  ms/step {ms_per_step:.1}  \
         fwd {seg_fwd:.1}ms bwd {seg_bwd:.1}ms opt {seg_opt:.1}ms \
         (segmented, sync boundaries, clip 1.0 included)  eff {eff_tflops:.1} TFLOPS (6N)"
    );
    // One JSON line, BENCHMARK.md Rust-side field set, plus
    // loss/grad-norm so the short run proves finite loss itself.
    let loss_last_json = json_num(last_loss);
    let loss_mean_json = json_num(loss_mean_timed as f32);
    let grad_norm_json = json_num(last_grad_norm);
    println!(
        "{{\"mode\": \"train\", \"arch\": \"delta2-hybrid2-decayaf\", \
         \"params\": {params}, \"heads\": {heads}, \"seq\": {seq}, \
         \"micro_batch\": {micro_batch}, \"accum\": {accum}, \"chunk\": {chunk}, \
         \"precision\": \"{}\", \"data\": \"synthetic-preuploaded-ids-reused\", \
         \"tokens_per_step\": {tokens_per_step}, \
         \"warmup_steps\": {}, \"timed_steps\": {}, \
         \"tok_per_s\": {tok_per_s:.0}, \"ms_per_step\": {ms_per_step:.1}, \
         \"loss_last\": {loss_last_json}, \"loss_mean_timed\": {loss_mean_json}, \
         \"grad_norm_last\": {grad_norm_json}, \
         \"segment_ms\": {{\"forward\": {seg_fwd:.1}, \"backward\": {seg_bwd:.1}, \
         \"clip+optimizer\": {seg_opt:.1}}}, \
         \"effective_tflops_6N\": {eff_tflops:.1}, \
         \"gpu\": \"{}\", \"gfx_arch\": \"{gfx_arch}\", \"commit\": \"{commit}\", \
         \"notes\": \"clip 1.0 device kernels included, norm+loss readback syncs \
         once/step; ids/targets pre-uploaded, seed-folded accum scale, packed clip/adamw; fused={}\"}}",
        if bf16_linear {
            "bf16-linear-autocast(f32 params/grads/adam, norms/delta/attn/CE f32)"
        } else {
            "f32"
        },
        args.warmup_steps,
        args.timed_steps,
        if device == Device::Rocm {
            "unknown (not queried)"
        } else {
            "cpu (tiny smoke only, not a GPU number)"
        },
        args.fused,
    );
    if args.profile {
        // Per-category launches / host dispatch time / HBM-traffic
        // estimate over the timed+segmented steps, plus segment
        // medians. host_dispatch_ms is enqueue time, NOT GPU
        // kernel time (rocprof template in docs/BENCHMARK.md).
        let snap = launch_profile::snapshot().delta_since(&profile_before);
        let steps = (args.timed_steps + args.segment_steps) as f64;
        println!(
            "{{\"mode\": \"profile\", \"steps\": {},              \"per_step\": {}, \"segment_ms\": {{\"forward\": {seg_fwd:.1},              \"backward\": {seg_bwd:.1}, \"clip+optimizer\": {seg_opt:.1}}},              \"notes\": \"host_dispatch_ms is enqueue time not kernel time;              hbm_bytes_est is a lower-bound estimate where dispatch reports sizes\"}}",
            steps as usize,
            {
                let mut per = snap;
                for i in 0..9 {
                    per.launches[i] = (per.launches[i] as f64 / steps).round() as u64;
                    per.host_dispatch_ns[i] =
                        (per.host_dispatch_ns[i] as f64 / steps).round() as u64;
                    per.hbm_bytes_est[i] =
                        (per.hbm_bytes_est[i] as f64 / steps).round() as u64;
                }
                per.to_json()
            },
        );
        // Reserved log-module integration point: emit through the
        // sink trait instead of printing (no-op sink here).
        launch_profile::emit_to_sink(&|_label: &str, _snap: &launch_profile::Snapshot| {}, "train");
    }
    #[cfg(feature = "rocm")]
    if device == Device::Rocm {
        let a = morel_flow::rocm::allocator_stats();
        morel_flow::log_info!(
            "rocm",
            "allocator",
            bytes_allocated = a.bytes_allocated,
            bytes_live = a.bytes_live,
            bytes_cached = a.bytes_cached,
            bytes_reserved = a.bytes_reserved(),
            bytes_peak_reserved = a.bytes_peak_reserved,
            fragmentation = format!("{:.3}", a.fragmentation_ratio()),
            cache_hits = a.cache_hits,
            hip_malloc_calls = a.hip_malloc_calls,
            oversized_reuses = a.oversized_reuses,
            evictions = a.evictions
        );
    }
    if non_finite_loss {
        eprintln!(
            "train: non-finite loss observed (last loss {last_loss}); \
             throughput number above is NOT a stability pass"
        );
        return 1;
    }
    0
}

/// --audit: static launch-count estimate for the BENCHMARK main
/// caliber (no model built, no GPU touched). Numbers are derived,
/// not measured; verify with --train --profile on hardware.
fn audit() -> i32 {
    let cfg = MoreLFlashConfig::default();
    for (label, fused, optimized) in [
        ("composed", false, false),
        ("fused", true, false),
        ("fused+optimized", true, true),
    ] {
        let a = launch_audit_estimate(&cfg, 2048, 16, fused, optimized);
        let cats: Vec<String> = launch_profile::Category::ALL
            .iter()
            .enumerate()
            .map(|(i, c)| {
                format!(
                    "\"{}\": {{\"per_micro_batch\": {}, \"per_step\": {}}}",
                    c.name(),
                    a.per_micro_batch[i],
                    a.per_step[i]
                )
            })
            .collect();
        println!(
            "{{\"mode\": \"launch_audit_estimate\", \"path\": \"{label}\",              \"seq\": 2048, \"micro_batch\": 8, \"accum\": 16,              \"total_per_micro_batch\": {}, \"total_per_step\": {},              \"categories\": {{{}}}, \"notes\": \"static derivation, not GPU-measured\"}}",
            a.total_per_micro_batch(),
            a.total_per_step(),
            cats.join(", ")
        );
    }
    0
}

/// --graph-check: capture one tiny micro-batch (fwd+bwd) into a
/// HIP graph and replay it, comparing grads vs uncaptured.
/// ROCm only; without the feature this prints NOT RUN, never PASS.
fn graph_check(require_rocm: bool) -> i32 {
    #[cfg(not(feature = "rocm"))]
    {
        println!(
            "graph-check: NOT RUN (build has no `rocm` feature; rebuild with              --features rocm on the GPU machine). No PASS claimed."
        );
        if require_rocm {
            eprintln!("graph-check: --require-rocm but no rocm feature");
            2
        } else {
            0
        }
    }
    #[cfg(feature = "rocm")]
    {
        let _ = require_rocm;
        let cfg = MoreLFlashConfig {
            bf16_linear: true,
            fused_delta: true,
            flash_attention: true,
            fused_ce: true,
            ..MoreLFlashConfig::tiny()
        };
        let mut model = MoreLFlash::new(cfg);
        model.to(Device::Rocm);
        let ids: Vec<usize> = (0..16).map(|i| (i * 7 + 3) % 64).collect();
        let targets: Vec<usize> = ids.iter().map(|&i| (i + 1) % 64).collect();
        let mut batch_data = PreuploadedBatch::new(&ids, &targets, 2, 8, Device::Rocm);
        let seed = Tensor::seed_scalar(1.0, Device::Rocm);
        let params = model.parameters();
        let plan = GraphCapturePlan {
            batch: 2,
            seq: 8,
            accum: 1,
            warmup_steps: 2,
            preuploaded_ids: true,
            host_sync_in_region: false,
            clip_readback_in_region: false,
        };
        let mut machine = GraphCaptureMachine::new(&plan).expect("graph plan");
        // Warmup: identical micro-batches (allocator + descriptors).
        for _ in 0..2 {
            for p in &params {
                p.zero_grad();
            }
            let (_, loss) = model.forward_with_loss_preuploaded(&batch_data);
            loss.backward_with_seed(&seed);
            machine.mark_warmup().expect("warmup");
        }
        morel_flow::rocm::synchronize().expect("sync after warmup");
        // Uncaptured reference grads. Scoped so the loss (and its
        // autograd saved tensors) drops before capture warmup —
        // a live reference graph holds allocator blocks hostage
        // and shifts the capture allocation sequence.
        for p in &params {
            p.zero_grad();
        }
        {
            let (_, loss) = model.forward_with_loss_preuploaded(&batch_data);
            loss.backward_with_seed(&seed);
        }
        morel_flow::rocm::synchronize().expect("sync reference");
        let reference: Vec<Option<Vec<f32>>> =
            params.iter().map(|p| p.tensor().grad().map(|g| g.data())).collect();
        // Capture-shaped warmups: fwd+bwd WITHOUT zero_grad,
        // exactly like the captured region. This matters twice:
        // (1) with grad slots live (not freed by zero_grad) the
        // intermediate allocation sequence and the
        // packed-accumulation descriptor tables differ from a
        // zero_grad step, and capture is cache-only for both;
        // (2) the grad-accumulation descriptor src addresses drift
        // while the allocator/descriptor cache are still growing,
        // so warmup must run enough identical steps to fill the
        // descriptor cache (cap 32) and stabilize addresses
        // before capture can hit both caches. Both failure modes
        // were reproduced on host with stub kernels (allocator
        // miss in backward, then descriptor miss). Grads now hold
        // (1 + WARMUPS)x reference; replay adds one more copy.
        const CAPTURE_WARMUPS: usize = 40;
        for _ in 0..CAPTURE_WARMUPS {
            let (_, loss) = model.forward_with_loss_preuploaded(&batch_data);
            loss.backward_with_seed(&seed);
        }
        morel_flow::rocm::synchronize().expect("sync capture-shaped warmup");
        // Capture the same micro-batch. NOTE: autograd graph
        // construction is host work; capture records the launches
        // it issues. Grad slots must be pre-populated (they are,
        // from warmup/reference) so packed accumulation addresses
        // are stable.
        // Whole-step graph gate: static tiny shape, pre-uploaded
        // ids, CAPTURE_WARMUPS capture-shaped warmups done, no
        // host sync/readback in region. MOREL_FLOW_GRAPH=off makes
        // this an explicit failure here (graph-check was asked
        // for), =on with unmet criteria errors in decide_graph.
        let eligibility = morel_flow::rocm::GraphEligibility::from_plan(
            &plan,
            true,
            CAPTURE_WARMUPS,
        );
        match morel_flow::rocm::decide_graph(&eligibility) {
            Ok(morel_flow::rocm::GraphDecision::UseGraph) => {}
            Ok(morel_flow::rocm::GraphDecision::SkipGraph { reasons }) => {
                eprintln!(
                    "graph-check: graph decision is SkipGraph ({}); \
                     refusing to report a graph pass",
                    reasons.join("; ")
                );
                return 2;
            }
            Err(e) => {
                eprintln!("graph-check: graph decision error: {e}");
                return 2;
            }
        }
        let stream = morel_flow::rocm::Stream::new().expect("stream");
        // Two-pass capture: grad-accumulation descriptor src
        // addresses cycle through allocator blocks with a period
        // longer than the descriptor cache, so the capture-time
        // table may not be resident even after warmup. On a
        // descriptor miss the table is stashed; abort, upload it
        // outside capture, and retry — the retry repeats the
        // allocation sequence and hits. Bounded retries; any
        // other failure propagates.
        let mut exec = None;
        for attempt in 0..4 {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                morel_flow::rocm::capture_graph(&stream, &plan, &mut machine, || {
                    let (_, loss) = model.forward_with_loss_preuploaded(&batch_data);
                    loss.backward_with_seed(&seed);
                    Ok(())
                })
            }));
            match result {
                Ok(Ok(e)) => {
                    exec = Some(e);
                    break;
                }
                Ok(Err(e)) => panic!("graph capture failed: {e}"),
                Err(payload) => {
                    let flushed = morel_flow::rocm::flush_pending_descriptor()
                        .expect("flush pending descriptor");
                    if !flushed || attempt == 3 {
                        std::panic::resume_unwind(payload);
                    }
                    eprintln!(
                        "graph-check: descriptor miss on capture attempt {}, \
                         uploaded stashed table, retrying",
                        attempt + 1
                    );
                    machine.reset();
                    for _ in 0..plan.warmup_steps {
                        machine.mark_warmup().expect("re-warmup bookkeeping");
                    }
                }
            }
        }
        let exec = exec.expect("graph capture (explicit failure, no fallback)");
        machine.check_replayable().expect("replayable");
        // Zero grads in place is not available; replay accumulates
        // on top of reference + capture-shaped warmups, so expect
        // ~(2 + CAPTURE_WARMUPS)x reference. Compare per-copy
        // (divide by the factor) so the tolerance stays 1e-3 per
        // micro-batch grad.
        exec.launch(&stream).expect("graph replay");
        stream.synchronize().expect("sync replay");
        let mut worst = 0.0f32;
        for (p, reference) in params.iter().zip(&reference) {
            if let (Some(g), Some(r)) = (p.tensor().grad(), reference) {
                for (a, b) in g.data().iter().zip(r) {
                    let factor = (2 + CAPTURE_WARMUPS) as f32;
                    worst = worst.max((a - factor * b).abs() / factor);
                }
            }
        }
        // Update batch contents outside capture and replay again:
        // proves the pre-upload unlock (new data, same graph).
        batch_data.update(&targets, &ids);
        exec.launch(&stream).expect("graph replay after update");
        stream.synchronize().expect("sync replay 2");
        println!(
            "graph-check: capture+replay done, worst per-copy |replay/factor - reference|              grad diff {worst:.3e} {}",
            if worst < 1e-3 { "PASS" } else { "FAIL" }
        );
        if worst < 1e-3 {
            0
        } else {
            1
        }
    }
}

fn main() {
    let args = parse_args();
    let code = if args.check_self_test {
        check_self_test()
    } else if args.audit {
        audit()
    } else if args.graph_check {
        graph_check(args.require_rocm)
    } else if args.train {
        train(&args)
    } else {
        check(args.require_rocm)
    };
    std::process::exit(code);
}
