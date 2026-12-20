//! Train MoreL Flash end to end: data -> Trainer -> checkpoint ->
//! resume -> eval. The executable counterpart of `docs/TRAINING.md`.
//!
//! CPU smoke (default, synthetic data, tiny model, seconds):
//!   cargo run --release --example train_morel
//!
//! Real corpus (bakeoff-format .bin), still tiny model:
//!   cargo run --release --example train_morel -- \
//!       --data data/train.bin --dtype u16 --steps 100
//!
//! Full-size model on GPU (needs a free card + ROCm build; not yet
//! validated on hardware — see docs/TRAINING.md):
//!   cargo run --release --features rocm --example train_morel -- \
//!       --device rocm --no-tiny --bf16 \
//!       --data data/train.bin --seq 2048 --micro-batch 32 --accum 4 \
//!       --total-tokens 4760000000 --ckpt runs/ckpt.mfck
//!
//! `--device rocm` in a build without `--features rocm` is a hard
//! error with rebuild instructions — never a silent CPU fallback.

use std::path::PathBuf;
use std::process::ExitCode;

use morel_flow::data::{MmapTokens, SyntheticTokens, TokenDataset, TokenDtype};
use morel_flow::models::MoreLFlashConfig;
use morel_flow::train::{TrainConfig, Trainer};
use morel_flow::Device;

struct Args {
    steps: Option<usize>,
    total_tokens: Option<u64>,
    seq: usize,
    micro_batch: usize,
    accum: usize,
    lr: f32,
    warmup: usize,
    device: Device,
    bf16: bool,
    data: Option<PathBuf>,
    val_data: Option<PathBuf>,
    dtype: TokenDtype,
    ckpt: Option<PathBuf>,
    resume: bool,
    seed: u64,
    tiny: bool,
    log_every: usize,
    fused_delta: bool,
    flash_attention: bool,
    fused_ce: bool,
    gemm_epilogue: bool,
    preupload_ids: bool,
    prefetch: usize,
}

impl Default for Args {
    fn default() -> Self {
        Args {
            steps: None,
            total_tokens: None,
            seq: 64,
            micro_batch: 4,
            accum: 2,
            lr: 3e-3,
            warmup: 5,
            device: Device::Cpu,
            bf16: false,
            data: None,
            val_data: None,
            dtype: TokenDtype::U16,
            ckpt: None,
            resume: false,
            seed: 1337,
            tiny: true,
            log_every: 5,
            fused_delta: false,
            flash_attention: false,
            fused_ce: false,
            gemm_epilogue: false,
            preupload_ids: true,
            prefetch: 0,
        }
    }
}

const USAGE: &str = "\
usage: train_morel [options]
  --steps N           optimizer steps to run (default 40 tiny / until total-tokens)
  --total-tokens N    token budget (sets cosine horizon; e.g. 4760000000)
  --seq N             sequence length (default 64)
  --micro-batch N     sequences per micro-batch (default 4)
  --accum N           gradient accumulation steps (default 2)
  --lr F              peak learning rate (default 3e-3 tiny; use 6e-4 full-size)
  --warmup N          warmup steps (default 5)
  --device cpu|rocm   compute device (default cpu; rocm needs --features rocm)
  --bf16              bf16 Linear path (ROCm autocast route; CPU = rounded operands)
  --data PATH         train .bin (default: synthetic learnable pattern, smoke only)
  --val-data PATH     val .bin for fixed-seed eval (default: same as train)
  --dtype u16|u32     .bin token width (default u16, bakeoff format)
  --ckpt PATH         checkpoint path (saved at end of run; default runs/train_morel.mfck)
  --resume            load --ckpt before training and continue from its step
  --seed N            sampler seed (default 1337)
  --tiny / --no-tiny  tiny CPU model (default) / full 290M decayaf config
  --log-every N       log interval in steps (default 5)
  --fused             all fused switches (delta + flash-attention + CE; ROCm)
  --fused-delta       fused delta chunkwise kernel (ROCm)
  --flash-attention   FlashAttention kernel (ROCm)
  --fused-ce          fused cross-entropy kernel (ROCm)
  --gemm-epilogue     GEMM epilogue fusion (needs --bf16; env MOREL_FLOW_GEMM_EPILOGUE overrides)
  --no-preupload      disable double-buffered ids pre-upload (A/B)
  --prefetch N        background sampler queue depth (0 = synchronous, default)
  -h, --help          this text";

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = |name: &str| {
            it.next()
                .ok_or_else(|| format!("{name} needs a value\n\n{USAGE}"))
        };
        match flag.as_str() {
            "-h" | "--help" => return Err(USAGE.to_string()),
            "--steps" => args.steps = Some(parse(&value("--steps")?, "--steps")?),
            "--total-tokens" => {
                args.total_tokens = Some(parse(&value("--total-tokens")?, "--total-tokens")?)
            }
            "--seq" => args.seq = parse(&value("--seq")?, "--seq")?,
            "--micro-batch" => {
                args.micro_batch = parse(&value("--micro-batch")?, "--micro-batch")?
            }
            "--accum" => args.accum = parse(&value("--accum")?, "--accum")?,
            "--lr" => args.lr = parse(&value("--lr")?, "--lr")?,
            "--warmup" => args.warmup = parse(&value("--warmup")?, "--warmup")?,
            "--device" => {
                args.device = match value("--device")?.as_str() {
                    "cpu" => Device::Cpu,
                    "rocm" => Device::Rocm,
                    other => return Err(format!("--device: expected cpu|rocm, got '{other}'")),
                }
            }
            "--bf16" => args.bf16 = true,
            "--data" => args.data = Some(PathBuf::from(value("--data")?)),
            "--val-data" => args.val_data = Some(PathBuf::from(value("--val-data")?)),
            "--dtype" => {
                args.dtype =
                    TokenDtype::parse(&value("--dtype")?).map_err(|e| e.to_string())?
            }
            "--ckpt" => args.ckpt = Some(PathBuf::from(value("--ckpt")?)),
            "--resume" => args.resume = true,
            "--seed" => args.seed = parse(&value("--seed")?, "--seed")?,
            "--tiny" => args.tiny = true,
            "--no-tiny" => args.tiny = false,
            "--log-every" => args.log_every = parse(&value("--log-every")?, "--log-every")?,
            "--fused" => {
                args.fused_delta = true;
                args.flash_attention = true;
                args.fused_ce = true;
            }
            "--fused-delta" => args.fused_delta = true,
            "--flash-attention" => args.flash_attention = true,
            "--fused-ce" => args.fused_ce = true,
            "--gemm-epilogue" => args.gemm_epilogue = true,
            "--no-preupload" => args.preupload_ids = false,
            "--prefetch" => args.prefetch = parse(&value("--prefetch")?, "--prefetch")?,
            other => return Err(format!("unknown flag '{other}'\n\n{USAGE}")),
        }
    }
    Ok(args)
}

fn parse<T: std::str::FromStr>(s: &str, name: &str) -> Result<T, String> {
    s.parse::<T>()
        .map_err(|_| format!("{name}: cannot parse '{s}'"))
}

fn run() -> Result<(), String> {
    let args = parse_args()?;

    // Fail fast and loud on the ROCm-without-feature case, before
    // allocating anything (Trainer::new also checks; this message
    // is the user-facing one).
    if args.device == Device::Rocm && !cfg!(feature = "rocm") {
        return Err(
            "--device rocm requested but this binary was built without the rocm feature.\n\
             Rebuild with: cargo run --release --features rocm --example train_morel -- --device rocm ...\n\
             (No silent CPU fallback: a CPU run would not validate the GPU path.)"
                .to_string(),
        );
    }

    let model_config = if args.tiny {
        MoreLFlashConfig::tiny()
    } else {
        MoreLFlashConfig::default()
    };
    let vocab = model_config.vocab;

    // Dataset: real .bin if given (memory-mapped read-only, so a
    // corpus far larger than RAM costs page cache only), else the
    // synthetic learnable pattern (smoke only — loss dropping on
    // it proves the loop learns, nothing about model quality).
    enum Data {
        Bin(MmapTokens),
        Synthetic(SyntheticTokens),
    }
    impl TokenDataset for Data {
        fn len(&self) -> usize {
            match self {
                Data::Bin(d) => d.len(),
                Data::Synthetic(d) => d.len(),
            }
        }
        fn token(&self, index: usize) -> u32 {
            match self {
                Data::Bin(d) => d.token(index),
                Data::Synthetic(d) => d.token(index),
            }
        }
        fn max_token(&self) -> Option<u32> {
            match self {
                Data::Bin(d) => d.max_token(),
                Data::Synthetic(d) => d.max_token(),
            }
        }
    }
    let data = match &args.data {
        Some(path) => {
            let mmap = MmapTokens::open(path, args.dtype).map_err(|e| e.to_string())?;
            // max_token is None for the mmap backend by design:
            // knowing it would fault in the whole corpus, so it is
            // not scanned at open (see MmapTokens::scan_max_token).
            println!(
                "data: {} ({:.2}M tokens, {:?}, mmap-backed {}, max_token {:?} (not scanned))",
                path.display(),
                mmap.len() as f64 / 1e6,
                mmap.dtype(),
                mmap.is_mmap_backed(),
                mmap.max_token()
            );
            Data::Bin(mmap)
        }
        None => {
            println!("data: synthetic pattern (smoke only, not real data)");
            Data::Synthetic(SyntheticTokens::new(2_000_000, vocab as u32, args.seed))
        }
    };
    let val_data = match &args.val_data {
        Some(path) => Some(MmapTokens::open(path, args.dtype).map_err(|e| e.to_string())?),
        None => None,
    };

    let ckpt_path = args
        .ckpt
        .clone()
        .unwrap_or_else(|| PathBuf::from("runs/train_morel.mfck"));

    let config = TrainConfig {
        lr: args.lr,
        warmup_steps: args.warmup,
        micro_batch: args.micro_batch,
        accum_steps: args.accum,
        seq_len: args.seq,
        max_steps: args.steps,
        total_tokens: args.total_tokens,
        log_every: args.log_every,
        bf16: args.bf16,
        fused_delta: args.fused_delta,
        flash_attention: args.flash_attention,
        fused_ce: args.fused_ce,
        gemm_epilogue: args.gemm_epilogue,
        preupload_ids: args.preupload_ids,
        seed: args.seed,
        device: args.device,
        ..TrainConfig::default()
    };
    println!(
        "model: {} ({:.1}M params, vocab {vocab})  device {:?}  bf16 {}",
        if args.tiny { "tiny" } else { "MoreL Flash decayaf" },
        model_config.num_params() as f64 / 1e6,
        args.device,
        args.bf16
    );
    println!(
        "train: micro {} x accum {} x seq {} = {} tokens/step, lr {:e}, warmup {}, total_steps {:?}",
        config.micro_batch,
        config.accum_steps,
        config.seq_len,
        config.tokens_per_step(),
        config.lr,
        config.warmup_steps,
        config.total_steps()
    );

    let mut trainer = Trainer::new(config, model_config, &data).map_err(|e| e.to_string())?;

    if args.resume {
        let info = trainer
            .load_checkpoint(&ckpt_path)
            .map_err(|e| format!("--resume {}: {e}", ckpt_path.display()))?;
        println!(
            "resumed from {} at step {} ({:.2}B tokens)",
            ckpt_path.display(),
            info.step,
            info.tokens_seen as f64 / 1e9
        );
    }

    // Steps to run now: explicit --steps, else to the token-budget
    // horizon, else a 40-step smoke.
    let horizon = trainer.config().total_steps();
    let to_run = match (args.steps, horizon) {
        (Some(n), _) => n,
        (None, Some(total)) => total.saturating_sub(trainer.step()),
        (None, None) => 40,
    };
    println!("running {to_run} steps from step {}", trainer.step());
    println!(
        "switches: fused_delta {} flash_attention {} fused_ce {} gemm_epilogue {} preupload_ids {} prefetch {}",
        args.fused_delta,
        args.flash_attention,
        args.fused_ce,
        args.gemm_epilogue,
        args.preupload_ids,
        args.prefetch
    );
    if args.prefetch > 0 {
        trainer
            .train_steps_prefetch(to_run, args.prefetch, |log| {
                println!("{}", log.to_json_line())
            })
            .map_err(|e| e.to_string())?;
    } else {
        trainer
            .train_steps(to_run, |log| println!("{}", log.to_json_line()))
            .map_err(|e| e.to_string())?;
    }
    println!(
        "ids staging: {:?} ({} micro-batches pre-uploaded)",
        trainer.ids_staging(),
        trainer.preupload_count()
    );

    if let Some(parent) = ckpt_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
    }
    trainer
        .save_checkpoint(&ckpt_path)
        .map_err(|e| e.to_string())?;
    let ckpt_mb = std::fs::metadata(&ckpt_path)
        .map(|m| m.len() as f64 / 1e6)
        .unwrap_or(0.0);
    println!(
        "checkpoint saved: {} ({:.1} MB) at step {}",
        ckpt_path.display(),
        ckpt_mb,
        trainer.step()
    );

    // Prove resume works in-process: fresh trainer, load, a few
    // more steps. Skipped when the run was long/real (the point is
    // smoke verification; --resume covers real continuation).
    if args.data.is_none() && !args.resume {
        let cfg = trainer.config().clone();
        let mc = trainer.model().config().clone();
        let mut resumed = Trainer::new(cfg, mc, &data).map_err(|e| e.to_string())?;
        let info = resumed
            .load_checkpoint(&ckpt_path)
            .map_err(|e| e.to_string())?;
        println!("resume check: reloaded at step {}, continuing 5 steps", info.step);
        resumed
            .train_steps(5, |log| println!("{}", log.to_json_line()))
            .map_err(|e| e.to_string())?;
    }

    let eval_target: &dyn TokenDataset = match &val_data {
        Some(v) => v,
        None => &data,
    };
    let report = trainer
        .eval_default(eval_target)
        .map_err(|e| e.to_string())?;
    println!(
        "val (seed 999, {} batches): loss {:.4}  ppl {:.2}",
        report.batches, report.loss, report.perplexity
    );
    println!("done");
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
