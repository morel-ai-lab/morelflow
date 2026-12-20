//! bench_infer — CPU inference benchmark for the `morel-flow-infer` sub-library.
//!
//! Hand-written argument parsing, zero dependencies (same convention as the
//! main crate's examples). Weights are **randomly initialized** (seeded by
//! `MoreLFlashConfig::seed`): this measures machinery throughput, not model
//! quality. Greedy decoding, deterministic pseudo-random prompt ids.
//!
//! Usage:
//!   cargo run --release -p morel-flow-infer --example bench_infer
//!       # default: tiny + medium comparison table
//!   cargo run --release -p morel-flow-infer --example bench_infer -- \
//!       --config medium --quant int4 --group 64 --threads 4 \
//!       --prompt-len 128 --gen-len 64 --repeat 3
//!   cargo run --release -p morel-flow-infer --example bench_infer -- \
//!       --config default --quant int4        # 0.3B, short generation only
//!   ... --speculative --draft-len 4 --kv-int8
//!
//! Reported per run: prefill tok/s, decode tok/s, time-to-first-token
//! (prefill wall time; prefill produces the first logits), engine memory
//! bytes, and — with `--speculative` — draft acceptance rate. Summary rows
//! use the median across `--repeat` runs. One warmup round (generation
//! capped at 16 tokens) runs before timing and is discarded.

use std::time::Instant;

use morel_flow::inference::{sample, SamplerConfig, SamplerRng};
use morel_flow::models::{MoreLFlash, MoreLFlashConfig};
use morel_flow_infer::engine::DecodeProfile;
use morel_flow_infer::quant::QuantKind;
use morel_flow_infer::{Engine, EngineConfig, GenerateOptions, QuantConfig, QuantizedMatrix, ThreadPool};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BenchConfig {
    Tiny,
    Medium,
    Default,
}

impl BenchConfig {
    fn name(self) -> &'static str {
        match self {
            BenchConfig::Tiny => "tiny",
            BenchConfig::Medium => "medium",
            BenchConfig::Default => "default(0.3B)",
        }
    }

    fn model_config(self) -> MoreLFlashConfig {
        match self {
            BenchConfig::Tiny => MoreLFlashConfig::tiny(),
            // Bench-local mid-size config (not a shipped model size):
            // d=512, 8 layers (4 delta + 4 attention), 8 heads (dh=64),
            // ffn=1408, vocab=8192. ~29.9M params.
            BenchConfig::Medium => MoreLFlashConfig {
                vocab: 8192,
                d: 512,
                layers: 8,
                heads: 8,
                ffn: 1408,
                chunk: 64,
                max_pos: 4096,
                ..MoreLFlashConfig::default()
            },
            BenchConfig::Default => MoreLFlashConfig::default(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum QuantArg {
    None,
    Int8,
    Int4,
}

impl QuantArg {
    fn name(self) -> &'static str {
        match self {
            QuantArg::None => "none(f32)",
            QuantArg::Int8 => "int8",
            QuantArg::Int4 => "int4",
        }
    }
    fn kind(self) -> Option<QuantKind> {
        match self {
            QuantArg::None => None,
            QuantArg::Int8 => Some(QuantKind::Int8),
            QuantArg::Int4 => Some(QuantKind::Int4),
        }
    }
}

struct Args {
    /// `None` = default comparison (tiny + medium).
    config: Option<BenchConfig>,
    threads: usize,
    quant: QuantArg,
    group: usize,
    quantize_embedding: bool,
    prompt_len: Option<usize>,
    gen_len: Option<usize>,
    repeat: Option<usize>,
    speculative: bool,
    draft_len: usize,
    kv_int8: bool,
    profile: bool,
    cold_start: bool,
    save_mfqi: Option<String>,
    load_mfqi: Option<String>,
}

impl Default for Args {
    fn default() -> Self {
        Args {
            config: None,
            threads: 4, // simulate the 4-core target host
            quant: QuantArg::None,
            group: 64,
            quantize_embedding: true,
            prompt_len: None,
            gen_len: None,
            repeat: None,
            speculative: false,
            draft_len: 4,
            kv_int8: false,
            profile: false,
            cold_start: false,
            save_mfqi: None,
            load_mfqi: None,
        }
    }
}

const USAGE: &str = "\
bench_infer — morel-flow-infer CPU benchmark (random weights, greedy)

USAGE:
  cargo run --release -p morel-flow-infer --example bench_infer -- [OPTIONS]

OPTIONS:
  --config <tiny|medium|default>  model size; omit for tiny+medium table.
                                  default = 0.3B MoreLFlash (short gen only,
                                  mind RAM: f32 source model is ~1.16 GB)
  --threads <N>                   engine threads (default 4 = target host)
  --quant <none|int8|int4>        weight quantization (default none)
  --group <N>                     quantization group size (default 64)
  --no-quantize-embedding         keep tied embedding/head in f32
                                  (default: quantize it with the rest)
  --prompt-len <N>                prompt tokens (default 64; 16 for 0.3B)
  --gen-len <N>                   generated tokens (default 32; 8 for 0.3B)
  --repeat <N>                    timed repeats, median reported
                                  (default 3; 1 for 0.3B)
  --speculative                   enable speculative decoding
  --draft-len <N>                 draft tokens per verify step (default 4)
  --kv-int8                       int8 KV cache
  --profile                      decode segment breakdown (GEMV/head/
                                  delta/attention/small/sampling shares)
                                  + pool-dispatch and GEMV micro-benchmarks;
                                  shares only, profiling inflates absolutes
  --save-mfqi <path>             build engine, save MFQI, exit (pair with
                                  --load-mfqi for clean-process cold start)
  --load-mfqi <path>             load MFQI only (no f32 source model in
                                  process), prefill + decode, report RSS
  --cold-start                   save MFQI to a temp file, drop the engine,
                                  time load_quantized + prefill to first
                                  sampled token (page cache warm: the file
                                  was just written)
  -h, --help                      this text
";

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1).peekable();
    while let Some(raw) = it.next() {
        // Accept both `--key value` and `--key=value`.
        let (key, inline_val) = match raw.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k.to_string(), Some(v.to_string())),
            _ => (raw.clone(), None),
        };
        let mut value = |it: &mut std::iter::Peekable<std::iter::Skip<std::env::Args>>|
         -> Result<String, String> {
            if let Some(v) = &inline_val {
                return Ok(v.clone());
            }
            it.next()
                .ok_or_else(|| format!("missing value for {key}"))
        };
        let num = |s: String, what: &str| -> Result<usize, String> {
            s.parse::<usize>()
                .map_err(|_| format!("invalid {what}: {s:?} (want a non-negative integer)"))
        };
        match key.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            "--config" => {
                args.config = Some(match value(&mut it)?.as_str() {
                    "tiny" => BenchConfig::Tiny,
                    "medium" => BenchConfig::Medium,
                    "default" => BenchConfig::Default,
                    other => {
                        return Err(format!(
                            "invalid --config {other:?} (want tiny|medium|default)"
                        ))
                    }
                });
            }
            "--threads" => args.threads = num(value(&mut it)?, "--threads")?,
            "--quant" => {
                args.quant = match value(&mut it)?.as_str() {
                    "none" => QuantArg::None,
                    "int8" => QuantArg::Int8,
                    "int4" => QuantArg::Int4,
                    other => {
                        return Err(format!("invalid --quant {other:?} (want none|int8|int4)"))
                    }
                };
            }
            "--group" => args.group = num(value(&mut it)?, "--group")?,
            "--quantize-embedding" => args.quantize_embedding = true,
            "--no-quantize-embedding" => args.quantize_embedding = false,
            "--prompt-len" => args.prompt_len = Some(num(value(&mut it)?, "--prompt-len")?),
            "--gen-len" => args.gen_len = Some(num(value(&mut it)?, "--gen-len")?),
            "--repeat" => args.repeat = Some(num(value(&mut it)?, "--repeat")?),
            "--speculative" => args.speculative = true,
            "--draft-len" => args.draft_len = num(value(&mut it)?, "--draft-len")?,
            "--kv-int8" => args.kv_int8 = true,
            "--profile" => args.profile = true,
            "--cold-start" => args.cold_start = true,
            "--save-mfqi" => args.save_mfqi = Some(value(&mut it)?),
            "--load-mfqi" => args.load_mfqi = Some(value(&mut it)?),
            other => return Err(format!("unknown argument {other:?}\n\n{USAGE}")),
        }
    }
    if args.threads == 0 {
        return Err("--threads must be >= 1".into());
    }
    if args.group == 0 {
        return Err("--group must be >= 1".into());
    }
    if args.prompt_len == Some(0) || args.gen_len == Some(0) || args.repeat == Some(0) {
        return Err("--prompt-len/--gen-len/--repeat must be >= 1".into());
    }
    Ok(args)
}

/// Deterministic pseudo-random prompt ids in `[0, vocab)` (splitmix64).
/// Content is meaningless (random weights); only the shape matters.
fn make_prompt(len: usize, vocab: usize) -> Vec<usize> {
    let mut state: u64 = 0x6d6f_7265_6c21_0001; // "morel!"-ish seed, arbitrary
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) % vocab as u64) as usize
        })
        .collect()
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = xs.len();
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        0.5 * (xs[n / 2 - 1] + xs[n / 2])
    }
}

struct Row {
    config: BenchConfig,
    params: usize,
    prompt_len: usize,
    gen_len: usize,
    build_ms: f64,
    memory_bytes: usize,
    prefill_tok_s: f64,
    decode_tok_s: f64,
    decode_tok_s_best: f64,
    ttft_ms: f64,
    accept_rate: Option<f64>,
    tokens_per_verify: Option<f64>,
}

fn run_one(cfg: BenchConfig, args: &Args) -> Result<Row, String> {
    // Short defaults for the 0.3B config: local VMs are small and slow;
    // explicit flags always win.
    let big = cfg == BenchConfig::Default;
    let prompt_len = args.prompt_len.unwrap_or(if big { 16 } else { 64 });
    let gen_len = args.gen_len.unwrap_or(if big { 8 } else { 32 });
    let repeat = args.repeat.unwrap_or(if big { 1 } else { 3 });

    let model_config = cfg.model_config();
    let params = model_config.num_params();
    let vocab = model_config.vocab;
    let prompt = make_prompt(prompt_len, vocab);

    let t0 = Instant::now();
    let model = MoreLFlash::new(model_config);
    let engine = Engine::from_model(
        &model,
        EngineConfig {
            threads: args.threads,
            quant: QuantConfig {
                kind: args.quant.kind(),
                group_size: args.group,
                quantize_embedding: args.quantize_embedding,
            },
            kv_int8: args.kv_int8,
        },
    )
    .map_err(|e| format!("Engine::from_model({}): {e:?}", cfg.name()))?;
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;
    let memory_bytes = engine.memory_bytes();
    // Source f32 model is no longer needed once the engine owns its
    // (possibly quantized) weights; dropping it keeps peak RSS honest,
    // which matters for the 0.3B config on small machines.
    drop(model);

    let opts = |max_new_tokens: usize| GenerateOptions {
        max_new_tokens,
        sampler: SamplerConfig::greedy(),
        speculative: args.speculative,
        draft_len: args.draft_len,
    };

    // Warmup: same prompt/shape, capped generation; result discarded.
    engine
        .generate(&prompt, &opts(gen_len.min(16)), &mut |_| true)
        .map_err(|e| format!("warmup generate({}): {e:?}", cfg.name()))?;

    let mut prefill_rates = Vec::new();
    let mut decode_rates = Vec::new();
    let mut ttfts = Vec::new();
    let mut proposed = 0usize;
    let mut accepted = 0usize;
    let mut verify_steps = 0usize;
    let mut generated = 0usize;

    for r in 0..repeat {
        let out = engine
            .generate(&prompt, &opts(gen_len), &mut |_| true)
            .map_err(|e| format!("generate({}) repeat {r}: {e:?}", cfg.name()))?;
        let s = &out.stats;
        let prefill_tok_s = if s.prefill_ms > 0.0 {
            s.prompt_tokens as f64 / (s.prefill_ms / 1e3)
        } else {
            f64::INFINITY
        };
        let decode_tok_s = if s.decode_ms > 0.0 {
            s.generated_tokens as f64 / (s.decode_ms / 1e3)
        } else {
            f64::INFINITY
        };
        println!(
            "  [{} repeat {}/{}] prefill {:.1} tok/s | decode {:.1} tok/s | \
             ttft {:.2} ms | gen {} tok{}",
            cfg.name(),
            r + 1,
            repeat,
            prefill_tok_s,
            decode_tok_s,
            s.prefill_ms,
            s.generated_tokens,
            if args.speculative {
                format!(
                    " | draft accepted {}/{} in {} verify steps",
                    s.accepted_draft_tokens, s.proposed_draft_tokens, s.verify_steps
                )
            } else {
                String::new()
            }
        );
        prefill_rates.push(prefill_tok_s);
        decode_rates.push(decode_tok_s);
        ttfts.push(s.prefill_ms);
        proposed += s.proposed_draft_tokens;
        accepted += s.accepted_draft_tokens;
        verify_steps += s.verify_steps;
        generated += s.generated_tokens;
    }

    Ok(Row {
        config: cfg,
        params,
        prompt_len,
        gen_len,
        build_ms,
        memory_bytes,
        prefill_tok_s: median(prefill_rates),
        decode_tok_s: median(decode_rates.clone()),
        decode_tok_s_best: decode_rates.into_iter().fold(0.0f64, f64::max),
        ttft_ms: median(ttfts),
        accept_rate: (proposed > 0).then(|| accepted as f64 / proposed as f64),
        tokens_per_verify: (verify_steps > 0)
            .then(|| generated as f64 / verify_steps as f64),
    })
}

/// Peak/current RSS from /proc/self/status (Linux); None elsewhere.
fn rss_kib() -> Option<(u64, u64)> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let mut hwm = 0u64;
    let mut rss = 0u64;
    for line in status.lines() {
        if let Some(v) = line.strip_prefix("VmHWM:") {
            hwm = v.trim().trim_end_matches("kB").trim().parse().unwrap_or(0);
        }
        if let Some(v) = line.strip_prefix("VmRSS:") {
            rss = v.trim().trim_end_matches("kB").trim().parse().unwrap_or(0);
        }
    }
    Some((hwm, rss))
}

fn print_rss(tag: &str) {
    if let Some((hwm, rss)) = rss_kib() {
        println!(
            "  rss[{tag}]: peak(VmHWM) {:.1} MiB, current(VmRSS) {:.1} MiB",
            hwm as f64 / 1024.0,
            rss as f64 / 1024.0
        );
    }
}

fn build_engine(cfg: BenchConfig, args: &Args) -> Result<(Engine, f64), String> {
    let model_config = cfg.model_config();
    let t0 = Instant::now();
    let model = MoreLFlash::new(model_config);
    let engine = Engine::from_model(
        &model,
        EngineConfig {
            threads: args.threads,
            quant: QuantConfig {
                kind: args.quant.kind(),
                group_size: args.group,
                quantize_embedding: args.quantize_embedding,
            },
            kv_int8: args.kv_int8,
        },
    )
    .map_err(|e| format!("Engine::from_model({}): {e:?}", cfg.name()))?;
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;
    drop(model);
    Ok((engine, build_ms))
}

/// Segment profile: drive a Session directly so sampling is timed
/// separately from decode_step, exactly as generate_plain does it.
fn run_profile(cfg: BenchConfig, args: &Args) -> Result<(), String> {
    let big = cfg == BenchConfig::Default;
    let prompt_len = args.prompt_len.unwrap_or(if big { 16 } else { 128 });
    let gen_len = args.gen_len.unwrap_or(if big { 8 } else { 64 });
    let repeat = args.repeat.unwrap_or(if big { 1 } else { 3 });
    let (engine, build_ms) = build_engine(cfg, args)?;
    let vocab = engine.config().vocab;
    let prompt = make_prompt(prompt_len, vocab);
    println!(
        "== profile {} (prompt {prompt_len}, decode {gen_len} tok x {repeat} repeats, build+quantize {build_ms:.0} ms, engine {:.2} MiB) ==",
        cfg.name(),
        engine.memory_bytes() as f64 / (1024.0 * 1024.0)
    );
    // Warmup (also faults in weights / spawns pool activity).
    engine
        .generate(
            &prompt,
            &GenerateOptions {
                max_new_tokens: 8,
                sampler: SamplerConfig::greedy(),
                speculative: false,
                draft_len: 4,
            },
            &mut |_| true,
        )
        .map_err(|e| format!("warmup: {e:?}"))?;

    let mut agg = DecodeProfile::default();
    let mut sampling_ns = 0u64;
    let mut decode_wall_ns = 0u64;
    let mut prefill_ms = Vec::new();
    let mut decode_rates = Vec::new();
    for _ in 0..repeat {
        let mut session = engine.session();
        session.set_profiling(true);
        let t = Instant::now();
        let mut logits = session.prefill(&prompt).map_err(|e| format!("prefill: {e:?}"))?;
        prefill_ms.push(t.elapsed().as_secs_f64() * 1e3);
        let mut history = prompt.clone();
        let mut rng = SamplerRng::new(0);
        let sampler = SamplerConfig::greedy();
        let t_decode = Instant::now();
        for _ in 0..gen_len {
            let t = Instant::now();
            // Mirror generate_plain's greedy fast path (streaming
            // argmax, no full-vocab materialization); the bench
            // sampler has no repetition penalty.
            let _ = (&history, &sampler, &mut rng);
            let tok = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i)
                .unwrap_or(0);
            sampling_ns += t.elapsed().as_nanos() as u64;
            history.push(tok);
            let t = Instant::now();
            logits = session.decode_step(tok).map_err(|e| format!("decode: {e:?}"))?;
            decode_wall_ns += t.elapsed().as_nanos() as u64;
        }
        let wall = t_decode.elapsed().as_secs_f64();
        decode_rates.push(gen_len as f64 / wall);
        let prof = session.profile();
        agg.tokens += prof.tokens;
        agg.total_ns += prof.total_ns;
        agg.gemv_ns += prof.gemv_ns;
        agg.gemv_calls += prof.gemv_calls;
        agg.head_ns += prof.head_ns;
        agg.delta_ns += prof.delta_ns;
        agg.attn_ns += prof.attn_ns;
        agg.small_ns += prof.small_ns;
    }
    let toks = agg.tokens as f64;
    let total_ns = decode_wall_ns + sampling_ns;
    let seg = |name: &str, ns: u64| {
        println!(
            "  {name:<28} {:8.1} us/tok  {:5.1}%",
            ns as f64 / toks / 1e3,
            100.0 * ns as f64 / total_ns as f64
        );
    };
    println!(
        "  decode wall {:.1} us/tok ({:.1} tok/s median incl. sampling+logits clone; profiling on)",
        total_ns as f64 / toks / 1e3,
        median(decode_rates)
    );
    seg("gemv (projections+sync)", agg.gemv_ns);
    seg("head gemv", agg.head_ns);
    seg("delta (serial)", agg.delta_ns);
    seg("attention (serial)", agg.attn_ns);
    seg("small (norm/elem/gates)", agg.small_ns);
    seg("sampling (greedy argmax)", sampling_ns);
    seg(
        "other (clone/loop/timers)",
        total_ns.saturating_sub(
            agg.gemv_ns + agg.head_ns + agg.delta_ns + agg.attn_ns + agg.small_ns + sampling_ns,
        ),
    );
    println!(
        "  gemv calls/tok: {:.1} | prefill median {:.1} ms ({:.1} tok/s)",
        agg.gemv_calls as f64 / toks,
        median(prefill_ms.clone()),
        prompt_len as f64 / (median(prefill_ms) / 1e3)
    );
    print_rss("after profile");
    micro_benches(cfg, args);
    Ok(())
}

/// Pool dispatch cost and raw GEMV throughput at this config's
/// matrix shapes: separates synchronization from kernel speed.
fn micro_benches(cfg: BenchConfig, args: &Args) {
    let c = cfg.model_config();
    let pool = ThreadPool::new(args.threads);
    // Empty dispatch: pure publish/wake/complete synchronization.
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let iters = 20_000;
        let t = Instant::now();
        for _ in 0..iters {
            pool.run_ranges(args.threads, &|_| {});
        }
        best = best.min(t.elapsed().as_secs_f64() / iters as f64);
    }
    println!(
        "  micro: pool empty dispatch ({threads} threads) {:.2} us/call (best of 3x20000)",
        best * 1e6,
        threads = args.threads
    );
    let kind = args.quant.kind().unwrap_or(QuantKind::Int4);
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut rand = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * 0.1
    };
    for (name, rows, cols) in [
        ("gate_up", 2 * c.ffn, c.d),
        ("down", c.d, c.ffn),
        ("qkv", 3 * c.d, c.d),
        ("wo", c.d, c.d),
        ("head/emb", c.vocab, c.d),
    ] {
        let w: Vec<f32> = (0..rows * cols).map(|_| rand()).collect();
        let mut group = args.group.min(cols).max(1);
        while cols % group != 0 {
            group -= 1;
        }
        let m = QuantizedMatrix::quantize(&w, rows, cols, kind, group).unwrap();
        drop(w);
        let x: Vec<f32> = (0..cols).map(|_| rand()).collect();
        let mut out = vec![0.0f32; rows];
        let iters = (60_000_000 / (rows * cols)).clamp(30, 5000);
        let mut single = f64::INFINITY;
        let mut parallel = f64::INFINITY;
        for _ in 0..3 {
            let t = Instant::now();
            for _ in 0..iters {
                m.matvec(&x, &mut out);
            }
            single = single.min(t.elapsed().as_secs_f64() / iters as f64);
            let t = Instant::now();
            for _ in 0..iters {
                m.matvec_parallel(&x, &mut out, &pool);
            }
            parallel = parallel.min(t.elapsed().as_secs_f64() / iters as f64);
        }
        std::hint::black_box(&out);
        let bytes = m.byte_len() as f64;
        println!(
            "  micro: gemv {name:<8} {rows}x{cols} {kind:?} g{group}: 1thr {:7.1} us ({:.2} GB/s) | {threads}thr {:7.1} us ({:.2} GB/s, x{:.2})",
            single * 1e6,
            bytes / single / 1e9,
            parallel * 1e6,
            bytes / parallel / 1e9,
            single / parallel,
            threads = args.threads
        );
    }
}

/// Cold start: save MFQI, drop everything, load + first token.
fn run_cold_start(cfg: BenchConfig, args: &Args) -> Result<(), String> {
    let (engine, build_ms) = build_engine(cfg, args)?;
    let path = std::env::temp_dir().join(format!("morel_bench_cold_{}.mfqi", std::process::id()));
    let t = Instant::now();
    engine
        .save_quantized(&path)
        .map_err(|e| format!("save_quantized: {e:?}"))?;
    let save_ms = t.elapsed().as_secs_f64() * 1e3;
    let file_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    drop(engine);
    let prompt_len = args.prompt_len.unwrap_or(16);
    for round in 0..2 {
        let t = Instant::now();
        let engine = Engine::load_quantized(&path, args.threads)
            .map_err(|e| format!("load_quantized: {e:?}"))?;
        let load_ms = t.elapsed().as_secs_f64() * 1e3;
        let prompt = make_prompt(prompt_len, engine.config().vocab);
        let mut session = engine.session();
        let t = Instant::now();
        let logits = session.prefill(&prompt).map_err(|e| format!("prefill: {e:?}"))?;
        let mut rng = SamplerRng::new(0);
        let tok = sample(&logits, &prompt, &SamplerConfig::greedy(), &mut rng);
        let ttft_ms = t.elapsed().as_secs_f64() * 1e3;
        println!(
            "== cold-start {} round {}: file {:.2} MiB, save {:.0} ms (build+quantize {:.0} ms), load {:.1} ms, prefill({prompt_len})+first-token {:.1} ms (tok {tok}), load+ttft {:.1} ms ==",
            cfg.name(),
            round + 1,
            file_bytes as f64 / (1024.0 * 1024.0),
            save_ms,
            build_ms,
            load_ms,
            ttft_ms,
            load_ms + ttft_ms
        );
        print_rss("cold-start loaded");
        drop(session);
        drop(engine);
    }
    let _ = std::fs::remove_file(&path);
    Ok(())
}

fn run_save_mfqi(cfg: BenchConfig, args: &Args, path: &str) -> Result<(), String> {
    let (engine, build_ms) = build_engine(cfg, args)?;
    let t = Instant::now();
    engine
        .save_quantized(std::path::Path::new(path))
        .map_err(|e| format!("save_quantized: {e:?}"))?;
    let save_ms = t.elapsed().as_secs_f64() * 1e3;
    let file_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    println!(
        "== save-mfqi {}: file {:.2} MiB, save {:.0} ms (build+quantize {:.0} ms), engine {:.2} MiB ==",
        cfg.name(),
        file_bytes as f64 / (1024.0 * 1024.0),
        save_ms,
        build_ms,
        engine.memory_bytes() as f64 / (1024.0 * 1024.0)
    );
    print_rss("after save (f32 source was in process)");
    Ok(())
}

fn run_load_mfqi(args: &Args, path: &str) -> Result<(), String> {
    let prompt_len = args.prompt_len.unwrap_or(16);
    let gen_len = args.gen_len.unwrap_or(8);
    let t = Instant::now();
    let engine = Engine::load_quantized(std::path::Path::new(path), args.threads)
        .map_err(|e| format!("load_quantized: {e:?}"))?;
    let load_ms = t.elapsed().as_secs_f64() * 1e3;
    print_rss("after load (before first token)");
    let prompt = make_prompt(prompt_len, engine.config().vocab);
    let t = Instant::now();
    let out = engine
        .generate(
            &prompt,
            &GenerateOptions {
                max_new_tokens: gen_len,
                sampler: SamplerConfig::greedy(),
                speculative: false,
                draft_len: 4,
            },
            &mut |_| true,
        )
        .map_err(|e| format!("generate: {e:?}"))?;
    let gen_ms = t.elapsed().as_secs_f64() * 1e3;
    println!(
        "== load-mfqi: load {:.1} ms, engine {:.2} MiB, prefill({prompt_len}) {:.1} ms, decode {} tok {:.1} ms ({:.1} tok/s), load+prefill {:.1} ms, first tok {:?} ==",
        load_ms,
        engine.memory_bytes() as f64 / (1024.0 * 1024.0),
        out.stats.prefill_ms,
        out.stats.generated_tokens,
        gen_ms,
        out.stats.decode_tok_per_sec(),
        load_ms + out.stats.prefill_ms,
        out.tokens.first()
    );
    print_rss("after generate");
    Ok(())
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    let configs: Vec<BenchConfig> = match args.config {
        Some(c) => vec![c],
        None => vec![BenchConfig::Tiny, BenchConfig::Medium],
    };

    println!(
        "bench_infer: random weights (seeded init), greedy decode, \
         quant={} group={} quantize_embedding={} threads={} kv_int8={} speculative={}{}",
        args.quant.name(),
        args.group,
        args.quantize_embedding,
        args.threads,
        args.kv_int8,
        args.speculative,
        if args.speculative {
            format!(" draft_len={}", args.draft_len)
        } else {
            String::new()
        }
    );
    println!("note: throughput of the machinery only; random-weight output is meaningless.");

    if let Some(path) = &args.load_mfqi {
        if let Err(e) = run_load_mfqi(&args, path) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        print_rss("exit");
        return;
    }
    if let Some(path) = &args.save_mfqi {
        let cfg = args.config.unwrap_or(BenchConfig::Medium);
        if let Err(e) = run_save_mfqi(cfg, &args, path) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        print_rss("exit");
        return;
    }
    if args.profile || args.cold_start {
        for cfg in configs {
            let r = if args.profile {
                run_profile(cfg, &args)
            } else {
                run_cold_start(cfg, &args)
            };
            if let Err(e) = r {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        print_rss("exit");
        return;
    }

    let mut rows = Vec::new();
    for cfg in configs {
        println!("== {} ==", cfg.name());
        match run_one(cfg, &args) {
            Ok(row) => rows.push(row),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
    }

    println!();
    println!(
        "{:<14} {:>10} {:>6} {:>6} {:>12} {:>12} {:>10} {:>12} {:>9}",
        "config", "params", "prompt", "gen", "prefill tok/s", "decode tok/s",
        "ttft ms", "engine MiB", "accept"
    );
    for row in &rows {
        println!(
            "{:<14} {:>10} {:>6} {:>6} {:>12.1} {:>12.1} {:>10.2} {:>12.2} {:>9}",
            row.config.name(),
            row.params,
            row.prompt_len,
            row.gen_len,
            row.prefill_tok_s,
            row.decode_tok_s,
            row.ttft_ms,
            row.memory_bytes as f64 / (1024.0 * 1024.0),
            match row.accept_rate {
                Some(r) => format!("{:.1}%", r * 100.0),
                None => "n/a".to_string(),
            }
        );
        // Implied weight-read bandwidth if every engine byte were streamed
        // once per decoded token: an upper-bound diagnostic for judging how
        // close decode is to the memory-bandwidth roof (see README 算账).
        let implied_gb_s =
            row.memory_bytes as f64 * row.decode_tok_s / 1e9;
        println!(
            "               build+quantize {:.0} ms | decode best {:.1} tok/s | \
             implied stream {:.2} GB/s (engine bytes x decode tok/s, upper bound){}",
            row.build_ms,
            row.decode_tok_s_best,
            implied_gb_s,
            match row.tokens_per_verify {
                Some(t) => format!(" | {t:.2} tok/verify-step"),
                None => String::new(),
            }
        );
    }
    print_rss("exit");
}
