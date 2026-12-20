//! Long-run stability soak: tiny CPU model, thousands of steps,
//! watching the things that kill multi-hour runs — host RSS
//! growth, fd leaks, non-finite loss, checkpoint save health.
//!
//! ```bash
//! cargo run --release --example soak                  # 1000 steps
//! cargo run --release --example soak -- --steps 5000 --ckpt-every 250
//! cargo run --release --example soak -- --steps 200 --out-dir /tmp/soak
//! ```
//!
//! Prints a JSON summary as the last line and exits non-zero if
//! any stability check fails (non-finite steps, RSS/fd growth past
//! thresholds, a checkpoint save that did not land). This is a
//! CPU soak of the *stability machinery*; it says nothing about
//! GPU throughput (see docs/BENCHMARK.md) and does not replace an
//! on-card long run. See docs/STABILITY.md.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use morel_flow::data::SyntheticTokens;
use morel_flow::models::MoreLFlashConfig;
use morel_flow::stability::{
    open_fd_count, process_rss_bytes, CheckpointSaveOutcome, StabilityConfig,
};
use morel_flow::train::{TrainConfig, Trainer};

struct Args {
    steps: usize,
    ckpt_every: usize,
    monitor_every: usize,
    out_dir: PathBuf,
    rss_growth_limit_mib: u64,
    fd_growth_limit: usize,
}

impl Default for Args {
    fn default() -> Self {
        Args {
            steps: 1000,
            ckpt_every: 250,
            monitor_every: 50,
            out_dir: PathBuf::from("target/tmp/soak"),
            rss_growth_limit_mib: 256,
            fd_growth_limit: 32,
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = |name: &str| {
            it.next()
                .ok_or_else(|| format!("{name} needs a value"))
        };
        match arg.as_str() {
            "--steps" => args.steps = value("--steps")?.parse().map_err(|_| "bad --steps")?,
            "--ckpt-every" => {
                args.ckpt_every = value("--ckpt-every")?.parse().map_err(|_| "bad --ckpt-every")?
            }
            "--monitor-every" => {
                args.monitor_every = value("--monitor-every")?
                    .parse()
                    .map_err(|_| "bad --monitor-every")?
            }
            "--out-dir" => args.out_dir = PathBuf::from(value("--out-dir")?),
            "--rss-growth-limit-mib" => {
                args.rss_growth_limit_mib = value("--rss-growth-limit-mib")?
                    .parse()
                    .map_err(|_| "bad --rss-growth-limit-mib")?
            }
            "--fd-growth-limit" => {
                args.fd_growth_limit = value("--fd-growth-limit")?
                    .parse()
                    .map_err(|_| "bad --fd-growth-limit")?
            }
            "--help" | "-h" => {
                println!(
                    "usage: soak [--steps N] [--ckpt-every N] [--monitor-every N] \
                     [--out-dir DIR] [--rss-growth-limit-mib N] [--fd-growth-limit N]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other} (try --help)")),
        }
    }
    if args.steps == 0 || args.ckpt_every == 0 || args.monitor_every == 0 {
        return Err("--steps/--ckpt-every/--monitor-every must be >= 1".into());
    }
    Ok(args)
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("soak: {e}");
            return ExitCode::from(2);
        }
    };
    if let Err(e) = std::fs::create_dir_all(&args.out_dir) {
        eprintln!("soak: cannot create {}: {e}", args.out_dir.display());
        return ExitCode::from(2);
    }
    let ckpt_path = args.out_dir.join("soak.mfck");
    let heartbeat_path = args.out_dir.join("heartbeat.json");

    let data = SyntheticTokens::new(200_000, 64, 3);
    let cfg = TrainConfig {
        lr: 3e-3,
        warmup_steps: 5,
        micro_batch: 2,
        accum_steps: 2,
        seq_len: 16,
        // Callback every step so loss finiteness is counted for
        // all steps; printing is throttled in the callback.
        log_every: 1,
        seed: 42,
        ckpt_path: Some(ckpt_path.clone()),
        ckpt_every_steps: Some(args.ckpt_every),
        ..TrainConfig::default()
    };
    let mut trainer = match Trainer::new(cfg, MoreLFlashConfig::tiny(), &data) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("soak: trainer construction failed: {e}");
            return ExitCode::from(2);
        }
    };

    // Stability layer fully on: guard, monitor, heartbeat,
    // shutdown handling (Ctrl-C / SIGTERM saves and stops).
    let mut stab = StabilityConfig::default();
    stab.checkpoint.safety_margin_bytes = 1 << 20;
    stab.heartbeat_path = Some(heartbeat_path.clone());
    stab.monitor_every_steps = Some(args.monitor_every);
    stab.monitor.rss_growth_warn_bytes = args.rss_growth_limit_mib << 20;
    stab.monitor.fd_growth_warn = args.fd_growth_limit;
    if let Err(e) = trainer.set_stability_config(stab) {
        eprintln!("soak: stability config rejected: {e}");
        return ExitCode::from(2);
    }
    let alerts = Arc::new(Mutex::new(Vec::<String>::new()));
    let alerts_sink = Arc::clone(&alerts);
    trainer.set_alert_sink(Box::new(move |alert| {
        eprintln!("{alert}");
        alerts_sink
            .lock()
            .unwrap()
            .push(format!("{}:{}", alert.level.as_str(), alert.kind));
    }));
    trainer.enable_shutdown_handling();

    // Warm up a few steps, then baseline RSS/fds so allocator
    // warmup is not mistaken for a leak.
    let warmup = 10.min(args.steps);
    if let Err(e) = trainer.train_steps(warmup, |_| {}) {
        eprintln!("soak: warmup failed: {e}");
        return ExitCode::from(1);
    }
    trainer.reset_monitor_baseline();
    let rss_start = process_rss_bytes();
    let fd_start = open_fd_count();

    let started = std::time::Instant::now();
    let mut losses_finite = 0usize;
    let mut losses_total = 0usize;
    let remaining = args.steps - warmup;
    let result = trainer.train_steps(remaining, |log| {
        losses_total += 1;
        if log.loss.is_finite() {
            losses_finite += 1;
        }
        if log.step % 100 == 0 || log.skipped {
            println!(
                "step {} loss {:.4} grad_norm {:.4} tok/s {:.0}",
                log.step, log.loss, log.grad_norm, log.tok_per_s
            );
        }
    });
    let elapsed_s = started.elapsed().as_secs_f64();
    if let Err(e) = result {
        eprintln!("soak: training failed: {e}");
        return ExitCode::from(1);
    }

    // Final explicit save must land; heartbeat must parse.
    let final_save = trainer.save_checkpoint_guarded(&ckpt_path);
    let heartbeat_ok = morel_flow::stability::Heartbeat::read(&heartbeat_path).is_ok();
    let rss_end = process_rss_bytes();
    let fd_end = open_fd_count();
    let rss_growth = match (rss_start, rss_end) {
        (Some(a), Some(b)) => b as i64 - a as i64,
        _ => 0,
    };
    let fd_growth = match (fd_start, fd_end) {
        (Some(a), Some(b)) => b as i64 - a as i64,
        _ => 0,
    };
    let guard = trainer.guard_stats();
    let alert_kinds = alerts.lock().unwrap().clone();
    let error_alerts = alert_kinds.iter().filter(|k| k.starts_with("error:")).count();

    let mut failures: Vec<String> = Vec::new();
    if guard.total_nonfinite > 0 {
        failures.push(format!("{} non-finite step(s)", guard.total_nonfinite));
    }
    if rss_growth > (args.rss_growth_limit_mib as i64) << 20 {
        failures.push(format!(
            "RSS grew {:.1} MiB (limit {} MiB)",
            rss_growth as f64 / (1u64 << 20) as f64,
            args.rss_growth_limit_mib
        ));
    }
    if fd_growth > args.fd_growth_limit as i64 {
        failures.push(format!(
            "fd count grew {fd_growth} (limit {})",
            args.fd_growth_limit
        ));
    }
    if !matches!(final_save, CheckpointSaveOutcome::Saved { .. }) {
        failures.push(format!("final checkpoint {}", final_save.summary()));
    }
    if !heartbeat_ok {
        failures.push("heartbeat file missing/unparseable".into());
    }
    if error_alerts > 0 {
        failures.push(format!("{error_alerts} error alert(s)"));
    }

    println!(
        "{{\"soak\": {{\"steps\": {}, \"elapsed_s\": {:.1}, \"loss_finite\": \"{}/{}\", \
         \"nonfinite_steps\": {}, \"grad_spikes\": {}, \"rollbacks\": {}, \
         \"rss_start_mib\": {:.1}, \"rss_end_mib\": {:.1}, \"rss_growth_mib\": {:.1}, \
         \"fd_start\": {}, \"fd_end\": {}, \"fd_growth\": {}, \
         \"final_checkpoint\": \"{}\", \"heartbeat_ok\": {}, \
         \"alerts\": {:?}, \"failures\": {:?}, \"ok\": {}}}}}",
        trainer.step(),
        elapsed_s,
        losses_finite,
        losses_total,
        guard.total_nonfinite,
        guard.total_spikes,
        guard.rollbacks_done,
        rss_start.unwrap_or(0) as f64 / (1u64 << 20) as f64,
        rss_end.unwrap_or(0) as f64 / (1u64 << 20) as f64,
        rss_growth as f64 / (1u64 << 20) as f64,
        fd_start.unwrap_or(0),
        fd_end.unwrap_or(0),
        fd_growth,
        if final_save.is_saved() { "saved" } else { "not_saved" },
        heartbeat_ok,
        alert_kinds,
        failures,
        failures.is_empty(),
    );
    if failures.is_empty() {
        ExitCode::SUCCESS
    } else {
        eprintln!("soak FAILED: {}", failures.join("; "));
        ExitCode::from(1)
    }
}
