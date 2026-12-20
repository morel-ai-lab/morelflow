//! Convert a bakeoff PyTorch checkpoint export (MFTE) into a
//! MoreLFlow MFCK checkpoint that `Trainer::load_checkpoint` can
//! resume from. Streaming: the full-size state is never loaded into
//! memory. See docs/TRAINING.md "接替 PyTorch 训练" for the full
//! procedure and the known differences (RNG reseed, wa moments,
//! schedule supplied by the operator).
//!
//! ```bash
//! # 1) ckpt.pt -> MFTE (pure stdlib, no torch needed)
//! python3 scripts/convert_torch_ckpt.py export ckpt.pt ckpt.mfte
//!
//! # 2) MFTE -> MFCK. Schedule/shape hyperparameters are NOT in
//! #    ckpt.pt: every one below must be supplied explicitly and
//! #    verified against the actual training plan. The values shown
//! #    are the current 0.3B plan's shape (2 epochs / 4.76B tokens,
//! #    seq 2048, micro 8, accum 16) with bakeoff-default lr/warmup --
//! #    confirm peak lr and warmup with the training session, do not
//! #    trust them blindly. The converter cross-checks the resulting
//! #    lr at the imported step against the lr stored in the
//! #    checkpoint and warns loudly on mismatch.
//! cargo run --release --example import_torch_ckpt -- \
//!     --mfte ckpt.mfte --out runs/ckpt.mfck \
//!     --lr 6e-4 --warmup 200 --total-tokens 4760000000 \
//!     --min-lr-ratio 0.1 --micro-batch 8 --accum 16 --seq-len 2048 \
//!     --bf16
//!
//! # Inspect only (no hyperparameters needed):
//! cargo run --release --example import_torch_ckpt -- \
//!     --mfte ckpt.mfte --inspect
//! ```

use std::path::PathBuf;
use std::process::ExitCode;

use morel_flow::torch_import::{
    convert_torch_export_to_mfck_with_options, inspect_torch_export, TorchImportOptions,
};
use morel_flow::train::TrainConfig;
use morel_flow::Device;

struct Args {
    mfte: Option<PathBuf>,
    out: Option<PathBuf>,
    inspect: bool,
    // Schedule/shape fields: no defaults, by design. ckpt.pt does
    // not contain them; silently defaulting would fabricate a
    // training plan.
    lr: Option<f32>,
    warmup: Option<usize>,
    total_tokens: Option<u64>,
    max_steps: Option<usize>,
    min_lr_ratio: Option<f32>,
    micro_batch: Option<usize>,
    accum: Option<usize>,
    seq_len: Option<usize>,
    bf16: Option<bool>,
    // Optimizer fields with bakeoff defaults (cross-checked against
    // the checkpoint's stored values; mismatches warn).
    weight_decay: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    grad_clip: f32,
    seed: u64,
    lr_tolerance: f64,
    strict_lr: bool,
}

impl Default for Args {
    fn default() -> Self {
        Args {
            mfte: None,
            out: None,
            inspect: false,
            lr: None,
            warmup: None,
            total_tokens: None,
            max_steps: None,
            min_lr_ratio: None,
            micro_batch: None,
            accum: None,
            seq_len: None,
            bf16: None,
            weight_decay: 0.1,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            grad_clip: 1.0,
            seed: 1337,
            lr_tolerance: 0.01,
            strict_lr: false,
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = |flag: &str| -> Result<String, String> {
            it.next()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag.as_str() {
            "--mfte" => args.mfte = Some(PathBuf::from(value(&flag)?)),
            "--out" => args.out = Some(PathBuf::from(value(&flag)?)),
            "--inspect" => args.inspect = true,
            "--lr" => args.lr = Some(parse(&flag, &value(&flag)?)?),
            "--warmup" => args.warmup = Some(parse(&flag, &value(&flag)?)?),
            "--total-tokens" => {
                args.total_tokens = Some(parse(&flag, &value(&flag)?)?)
            }
            "--max-steps" => {
                args.max_steps = Some(parse(&flag, &value(&flag)?)?)
            }
            "--min-lr-ratio" => {
                args.min_lr_ratio = Some(parse(&flag, &value(&flag)?)?)
            }
            "--micro-batch" => {
                args.micro_batch = Some(parse(&flag, &value(&flag)?)?)
            }
            "--accum" => args.accum = Some(parse(&flag, &value(&flag)?)?),
            "--seq-len" => args.seq_len = Some(parse(&flag, &value(&flag)?)?),
            "--bf16" => args.bf16 = Some(true),
            "--no-bf16" => args.bf16 = Some(false),
            "--weight-decay" => {
                args.weight_decay = parse(&flag, &value(&flag)?)?
            }
            "--beta1" => args.beta1 = parse(&flag, &value(&flag)?)?,
            "--beta2" => args.beta2 = parse(&flag, &value(&flag)?)?,
            "--eps" => args.eps = parse(&flag, &value(&flag)?)?,
            "--grad-clip" => args.grad_clip = parse(&flag, &value(&flag)?)?,
            "--seed" => args.seed = parse(&flag, &value(&flag)?)?,
            "--lr-tolerance" => {
                args.lr_tolerance = parse(&flag, &value(&flag)?)?
            }
            "--strict-lr" => args.strict_lr = true,
            "--help" | "-h" => return Err(USAGE.to_string()),
            other => return Err(format!("unknown flag {other}\n\n{USAGE}")),
        }
    }
    Ok(args)
}

fn parse<T: std::str::FromStr>(flag: &str, v: &str) -> Result<T, String> {
    v.parse::<T>()
        .map_err(|_| format!("{flag}: cannot parse {v:?}"))
}

const USAGE: &str = "\
usage: import_torch_ckpt --mfte <ckpt.mfte> --out <ckpt.mfck> \
--lr <peak> --warmup <steps> --total-tokens <n> --min-lr-ratio <r> \
--micro-batch <n> --accum <n> --seq-len <n> (--bf16 | --no-bf16)
       import_torch_ckpt --mfte <ckpt.mfte> --inspect

Schedule/shape hyperparameters are required explicitly: they are not
stored in ckpt.pt and must be verified against the training plan.
Optional: --max-steps --weight-decay (0.1) --beta1 (0.9) --beta2 (0.95)
--eps (1e-8) --grad-clip (1.0) --seed (1337, sampler reseed)
--lr-tolerance (0.01 relative) --strict-lr (error instead of warn when
the supplied schedule does not reproduce the checkpoint stored lr).";

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let mfte = args
        .mfte
        .clone()
        .ok_or_else(|| format!("--mfte is required\n\n{USAGE}"))?;

    let info = inspect_torch_export(&mfte).map_err(|e| e.to_string())?;
    let h = &info.header;
    println!("MFTE {}", mfte.display());
    println!(
        "  arch={} step={} tokens_seen={} opt_step={:?}",
        h.arch, h.step, h.tokens_seen, h.opt_step
    );
    println!(
        "  model vocab={} d={} layers={} heads={} ffn={} chunk={} \
         max_pos={} transformer_every={} seq_len(trained)={}",
        h.vocab, h.d, h.layers, h.heads, h.ffn, h.chunk, h.max_pos,
        h.transformer_every, h.seq_len
    );
    println!(
        "  parameters={} total_params={} moments {}/{} present, absent: {}",
        info.param_count,
        info.total_params,
        info.moments_present,
        info.param_count,
        if info.moments_absent.is_empty() {
            "none".to_string()
        } else {
            info.moments_absent.join(", ")
        }
    );
    println!(
        "  optimizer at save: lr={:.6e} betas={:?} eps={} wd_decay={} \
         wd_nodecay={} fused={} decoupled={}",
        h.opt_lr_at_save, h.betas, h.eps, h.wd_decay, h.wd_nodecay,
        h.fused, h.decoupled_weight_decay
    );
    if args.inspect {
        return Ok(());
    }

    // Every schedule/shape field must be explicit.
    let mut missing: Vec<&str> = Vec::new();
    if args.out.is_none() {
        missing.push("--out");
    }
    if args.lr.is_none() {
        missing.push("--lr");
    }
    if args.warmup.is_none() {
        missing.push("--warmup");
    }
    if args.total_tokens.is_none() && args.max_steps.is_none() {
        missing.push("--total-tokens (or --max-steps)");
    }
    if args.min_lr_ratio.is_none() {
        missing.push("--min-lr-ratio");
    }
    if args.micro_batch.is_none() {
        missing.push("--micro-batch");
    }
    if args.accum.is_none() {
        missing.push("--accum");
    }
    if args.seq_len.is_none() {
        missing.push("--seq-len");
    }
    if args.bf16.is_none() {
        missing.push("--bf16 or --no-bf16");
    }
    if !missing.is_empty() {
        return Err(format!(
            "missing required explicit hyperparameters: {}\n\
             These are not stored in ckpt.pt; supply the actual \
             training plan values (verify peak lr / warmup / horizon \
             with the training session).\n\n{USAGE}",
            missing.join(", ")
        ));
    }

    let train = TrainConfig {
        lr: args.lr.unwrap(),
        warmup_steps: args.warmup.unwrap(),
        min_lr_ratio: args.min_lr_ratio.unwrap(),
        weight_decay: args.weight_decay,
        betas: (args.beta1, args.beta2),
        eps: args.eps,
        grad_clip: args.grad_clip,
        micro_batch: args.micro_batch.unwrap(),
        accum_steps: args.accum.unwrap(),
        seq_len: args.seq_len.unwrap(),
        max_steps: args.max_steps,
        total_tokens: args.total_tokens,
        bf16: args.bf16.unwrap(),
        seed: args.seed,
        device: Device::Cpu,
        ..TrainConfig::default()
    };
    println!(
        "supplied plan: peak lr={:.6e} warmup={} total_tokens={:?} \
         max_steps={:?} total_steps={:?} min_lr_ratio={} micro={} \
         accum={} seq={} bf16={} seed={} (sampler reseed)",
        train.lr,
        train.warmup_steps,
        train.total_tokens,
        train.max_steps,
        train.total_steps(),
        train.min_lr_ratio,
        train.micro_batch,
        train.accum_steps,
        train.seq_len,
        train.bf16,
        train.seed
    );
    let out = args.out.unwrap();
    let report = convert_torch_export_to_mfck_with_options(
        &mfte,
        &out,
        &train,
        TorchImportOptions {
            lr_tolerance: args.lr_tolerance,
            strict_lr: args.strict_lr,
        },
    )
    .map_err(|e| e.to_string())?;
    println!("{}", report.summary());
    let bytes = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
    println!("wrote {} ({bytes} bytes)", out.display());
    println!(
        "next: resume with Trainer::load_checkpoint / train_morel \
         --resume. GPU correctness is NOT yet verified -- run \
         rocm_train_step --check and a short loss-curve comparison \
         before any long run (docs/TRAINING.md)."
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
