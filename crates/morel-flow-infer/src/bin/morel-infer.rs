//! `morel-infer` — command-line front end for the MoreLFlow CPU
//! inference sub-library.
//!
//! Subcommands: `generate`, `quantize`, `bench`, `serve`, `info`.
//! Configuration is layered (defaults < `--config` file <
//! `MOREL_INFER_*` environment < flags); see
//! `morel_flow_infer::config` for the full field list. Argument
//! parsing is hand-written, like everything else in this workspace:
//! `--key value`, `--key=value`, and boolean `--flag` / `--no-flag`
//! forms are accepted.
//!
//! Text prompts go through the SporePiece BPE tokenizer when
//! `--tokenizer <tokenizer.json>` is given (generate/serve), and
//! fall back to the byte tokenizer (UTF-8 bytes = ids 0–255)
//! otherwise; the fallback pairs with `--tiny` (vocab 256) or a
//! byte-vocab model. `--prompt-ids` always works. `--tiny` builds a
//! random-weight demo model — output is gibberish by construction,
//! it exists to exercise the machinery without a checkpoint.

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use morel_flow::inference::{ByteTokenizer, SamplerConfig, Tokenizer};
use morel_flow::models::MoreLFlash;
use morel_flow_infer::config::InferConfig;
use morel_flow_infer::server::{self, IncrementalDecoder};
use morel_flow_infer::{beam_search, BeamOptions, BpeTokenizer, Engine, GenerateOptions};

// ---------------------------------------------------------------------------
// Argument parsing
// ---------------------------------------------------------------------------

/// Exit-code-carrying error: 2 = usage, 1 = runtime.
struct CliError {
    code: u8,
    message: String,
}

impl CliError {
    fn usage(message: impl Into<String>) -> Self {
        CliError {
            code: 2,
            message: message.into(),
        }
    }
    fn runtime(message: impl Into<String>) -> Self {
        CliError {
            code: 1,
            message: message.into(),
        }
    }
}

type CliResult<T> = Result<T, CliError>;

impl From<morel_flow::Error> for CliError {
    fn from(e: morel_flow::Error) -> Self {
        CliError::runtime(e.to_string())
    }
}

/// Parsed flags in command-line order (order matters: later wins).
struct Args {
    flags: Vec<(String, Option<String>)>,
    positional: Vec<String>,
}

/// Flags that take no value.
const BOOL_FLAGS: &[&str] = &[
    "tiny",
    "kv-int8",
    "speculative",
    "no-speculative",
    "quantize-embedding",
    "no-quantize-embedding",
    "stream",
    "no-stream",
    "show-ids",
    "help",
];

fn parse_args(raw: &[String]) -> CliResult<Args> {
    let mut flags = Vec::new();
    let mut positional = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let arg = &raw[i];
        if arg == "-h" || arg == "--help" {
            flags.push(("help".to_string(), None));
        } else if let Some(rest) = arg.strip_prefix("--") {
            if let Some((key, value)) = rest.split_once('=') {
                flags.push((key.to_string(), Some(value.to_string())));
            } else if BOOL_FLAGS.contains(&rest) {
                flags.push((rest.to_string(), None));
            } else {
                let value = raw.get(i + 1).ok_or_else(|| {
                    CliError::usage(format!("flag --{rest} requires a value"))
                })?;
                if value.starts_with("--") {
                    return Err(CliError::usage(format!(
                        "flag --{rest} requires a value, got {value:?}"
                    )));
                }
                flags.push((rest.to_string(), Some(value.clone())));
                i += 1;
            }
        } else if arg.starts_with('-') && arg.len() > 1 {
            return Err(CliError::usage(format!(
                "unknown short flag {arg:?} (only -h/--help)"
            )));
        } else {
            positional.push(arg.clone());
        }
        i += 1;
    }
    Ok(Args { flags, positional })
}

impl Args {
    fn has(&self, key: &str) -> bool {
        self.flags.iter().any(|(k, _)| k == key)
    }
    fn get(&self, key: &str) -> Option<&str> {
        self.flags
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .and_then(|(_, v)| v.as_deref())
    }
    fn get_usize(&self, key: &str) -> CliResult<Option<usize>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v
                .parse::<usize>()
                .map(Some)
                .map_err(|_| CliError::usage(format!("--{key}: invalid number {v:?}"))),
        }
    }
    fn get_f32(&self, key: &str) -> CliResult<Option<f32>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v
                .parse::<f32>()
                .map(Some)
                .map_err(|_| CliError::usage(format!("--{key}: invalid number {v:?}"))),
        }
    }
    fn get_u64(&self, key: &str) -> CliResult<Option<u64>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v
                .parse::<u64>()
                .map(Some)
                .map_err(|_| CliError::usage(format!("--{key}: invalid number {v:?}"))),
        }
    }
    /// Reject flags this subcommand does not know, so typos fail
    /// loudly instead of being silently ignored.
    fn check_known(&self, known: &[&str]) -> CliResult<()> {
        for (key, _) in &self.flags {
            if !known.contains(&key.as_str()) {
                return Err(CliError::usage(format!(
                    "unknown flag --{key} (see --help)"
                )));
            }
        }
        if !self.positional.is_empty() {
            return Err(CliError::usage(format!(
                "unexpected positional argument {:?}",
                self.positional[0]
            )));
        }
        Ok(())
    }
}

/// Flags that feed the layered [`InferConfig`] (shared by all
/// subcommands). `--config` itself is handled separately.
const CONFIG_FLAGS: &[&str] = &[
    "model",
    "quantized",
    "tiny",
    "threads",
    "quant",
    "group",
    "quantize-embedding",
    "no-quantize-embedding",
    "kv-int8",
    "host",
    "port",
    "max-body-bytes",
    "request-timeout-ms",
    "default-max-tokens",
    "speculative",
    "no-speculative",
    "draft-len",
    "vocab",
    "d",
    "layers",
    "heads",
    "ffn",
    "chunk",
    "transformer-every",
    "seed",
];

/// Build the resolved config: defaults < file < env < flags.
/// `--tiny` is applied before other CLI flags so explicit
/// architecture flags override the preset regardless of order.
fn build_config(args: &Args) -> CliResult<InferConfig> {
    let mut cfg = InferConfig::default();
    if let Some(path) = args.get("config") {
        cfg.apply_file(&PathBuf::from(path))?;
    }
    cfg.apply_env()?;
    if args.has("tiny") {
        cfg.apply_tiny_preset();
    }
    for (key, value) in &args.flags {
        if !CONFIG_FLAGS.contains(&key.as_str()) || key == "tiny" {
            continue;
        }
        match (key.as_str(), value) {
            ("no-quantize-embedding", _) => {
                cfg.set_field("quantize_embedding", "false")?
            }
            ("no-speculative", _) => cfg.set_field("speculative", "false")?,
            ("kv-int8" | "speculative" | "quantize-embedding", None) => {
                cfg.set_field(key, "true")?
            }
            (_, Some(v)) => cfg.set_field(key, v)?,
            (_, None) => {
                return Err(CliError::usage(format!("flag --{key} requires a value")))
            }
        }
    }
    cfg.validate()?;
    Ok(cfg)
}

/// Construct an engine from the resolved config. Exactly one model
/// source is used, in priority order: quantized file > MFSD file >
/// tiny demo. Warnings go to stderr when set-but-ignored options
/// would otherwise surprise (e.g. `--kv-int8` with a quantized file,
/// whose loader does not take it).
fn build_engine(cfg: &InferConfig) -> CliResult<Engine> {
    if let Some(path) = &cfg.quantized_path {
        if cfg.model_path.is_some() {
            eprintln!("warning: both --model and --quantized given; using --quantized");
        }
        if cfg.kv_int8 {
            eprintln!(
                "warning: --kv-int8 is not applied when loading a quantized \
                 file (loader takes only path + threads)"
            );
        }
        if cfg.quant != "none" {
            eprintln!(
                "warning: --quant {} ignored; quantization is baked into {}",
                cfg.quant,
                path.display()
            );
        }
        let engine = Engine::load_quantized(path, cfg.resolved_threads())?;
        morel_flow::log_info!(
            "cli",
            "loaded quantized model",
            path = path.display(),
            memory_bytes = engine.memory_bytes()
        );
        return Ok(engine);
    }
    if let Some(path) = &cfg.model_path {
        let engine = Engine::load_mfsd(path, cfg.model_config(), cfg.engine_config())?;
        morel_flow::log_info!(
            "cli",
            "loaded MFSD model",
            path = path.display(),
            quant = cfg.quant,
            memory_bytes = engine.memory_bytes()
        );
        return Ok(engine);
    }
    if cfg.tiny {
        eprintln!(
            "note: --tiny random-weight demo model (vocab {}, d {}, {} layers); \
             output is gibberish by construction",
            cfg.vocab, cfg.d, cfg.layers
        );
        let model = MoreLFlash::new(cfg.model_config());
        let engine = Engine::from_model(&model, cfg.engine_config())?;
        return Ok(engine);
    }
    Err(CliError::usage(
        "no model source: pass --model <file.mfsd>, --quantized <file.mfqi>, \
         or --tiny for the random-weight demo",
    ))
}

fn sampler_from_args(args: &Args) -> CliResult<SamplerConfig> {
    let temperature = args.get_f32("temperature")?.unwrap_or(0.0);
    if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
        return Err(CliError::usage("--temperature must be in [0, 2]"));
    }
    let top_p = args.get_f32("top-p")?.unwrap_or(1.0);
    if !top_p.is_finite() || !(0.0 < top_p && top_p <= 1.0) {
        return Err(CliError::usage("--top-p must be in (0, 1]"));
    }
    let repetition_penalty = args.get_f32("repetition-penalty")?.unwrap_or(1.0);
    if !repetition_penalty.is_finite() || repetition_penalty <= 0.0 {
        return Err(CliError::usage(
            "--repetition-penalty must be finite and > 0",
        ));
    }
    Ok(SamplerConfig {
        temperature,
        top_k: args.get_usize("top-k")?.unwrap_or(0),
        top_p,
        repetition_penalty: Some(repetition_penalty),
        eos: args.get_usize("eos")?,
        seed: args.get_u64("seed")?.unwrap_or(0),
    })
}

const SAMPLER_FLAGS: &[&str] = &[
    "temperature",
    "top-k",
    "top-p",
    "repetition-penalty",
    "eos",
];

/// Load `--tokenizer <tokenizer.json>` if given, warning when its
/// vocab does not match the engine's (ids are range-checked later
/// either way; a mismatch almost always means the wrong file).
fn load_tokenizer(args: &Args, vocab: usize) -> CliResult<Option<BpeTokenizer>> {
    let Some(path) = args.get("tokenizer") else {
        return Ok(None);
    };
    let tok = BpeTokenizer::from_file(&PathBuf::from(path))?;
    if tok.vocab_size() != vocab {
        eprintln!(
            "warning: tokenizer vocab {} does not match model vocab {vocab}; \
             text prompts will likely be wrong",
            tok.vocab_size()
        );
    }
    Ok(Some(tok))
}

/// Streaming text decoder over whichever tokenizer is in use.
enum TextDecoder<'a> {
    Byte(IncrementalDecoder),
    Bpe(morel_flow_infer::BpeIncrementalDecoder<'a>),
}

impl<'a> TextDecoder<'a> {
    fn new(tokenizer: Option<&'a BpeTokenizer>) -> Self {
        match tokenizer {
            Some(tok) => TextDecoder::Bpe(tok.incremental_decoder(true)),
            None => TextDecoder::Byte(IncrementalDecoder::new()),
        }
    }
    fn push(&mut self, token: usize) -> String {
        match self {
            TextDecoder::Byte(d) => d.push(token),
            TextDecoder::Bpe(d) => d.push(token),
        }
    }
    fn finish(&mut self) -> String {
        match self {
            TextDecoder::Byte(d) => d.finish(),
            TextDecoder::Bpe(d) => d.finish(),
        }
    }
}
// Note: --seed is a config flag (model init seed) and doubles as the
// sampler seed; both read the same value, which is what a user
// passing one --seed expects.


/// Write to stdout ignoring errors (notably EPIPE when piped into
/// `head`): `println!` panics on a broken pipe, which is a rude
/// way for `morel-infer info | head` to die.
fn out(text: impl AsRef<str>) {
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    let _ = lock.write_all(text.as_ref().as_bytes());
}

fn outln(text: impl std::fmt::Display) {
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    let _ = writeln!(lock, "{text}");
}

// ---------------------------------------------------------------------------
// Subcommands
// ---------------------------------------------------------------------------

fn cmd_generate(args: &Args) -> CliResult<()> {
    let mut known: Vec<&str> = CONFIG_FLAGS.to_vec();
    known.extend([
        "config",
        "help",
        "prompt",
        "prompt-ids",
        "tokenizer",
        "beam-width",
        "length-penalty",
        "max-new",
        "stream",
        "no-stream",
        "show-ids",
    ]);
    known.extend(SAMPLER_FLAGS);
    args.check_known(&known)?;
    if args.has("help") {
        out(format!("{GENERATE_HELP}"));
        return Ok(());
    }
    let cfg = build_config(args)?;
    let engine = build_engine(&cfg)?;
    let vocab = engine.config().vocab;
    let tokenizer = load_tokenizer(args, vocab)?;

    let prompt_ids: Vec<usize> = if let Some(ids) = args.get("prompt-ids") {
        let mut out = Vec::new();
        for part in ids.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            out.push(
                part.parse::<usize>()
                    .map_err(|_| CliError::usage(format!("--prompt-ids: bad id {part:?}")))?,
            );
        }
        out
    } else if let Some(prompt) = args.get("prompt") {
        match &tokenizer {
            Some(tok) => tok.encode(prompt)?,
            None => {
                if vocab != 256 {
                    eprintln!(
                        "warning: text prompt is byte-tokenized (ids 0-255) but model \
                         vocab is {vocab}; pass --tokenizer <tokenizer.json> or --prompt-ids"
                    );
                }
                ByteTokenizer.encode(prompt)?
            }
        }
    } else {
        return Err(CliError::usage(
            "generate requires --prompt <text> or --prompt-ids <id,id,...>",
        ));
    };
    if prompt_ids.is_empty() {
        return Err(CliError::usage("prompt must not be empty"));
    }
    if let Some(&bad) = prompt_ids.iter().find(|&&id| id >= vocab) {
        return Err(CliError::usage(format!(
            "prompt token id {bad} out of range for vocab {vocab}"
        )));
    }

    let opts = GenerateOptions {
        max_new_tokens: args.get_usize("max-new")?.unwrap_or(128),
        sampler: sampler_from_args(args)?,
        speculative: cfg.speculative,
        draft_len: cfg.draft_len,
    };
    if let Some(beam_width) = args.get_usize("beam-width")? {
        if beam_width == 0 {
            return Err(CliError::usage("--beam-width must be >= 1"));
        }
        let length_penalty = args
            .get("length-penalty")
            .map(|v| {
                v.parse::<f64>()
                    .map_err(|_| CliError::usage(format!("--length-penalty: invalid number {v:?}")))
            })
            .transpose()?
            .unwrap_or(1.0);
        let out = beam_search(
            &engine,
            &prompt_ids,
            &BeamOptions {
                beam_width,
                max_new_tokens: opts.max_new_tokens,
                length_penalty,
                eos: opts.sampler.eos,
                early_stopping: false,
            },
        )?;
        let text = match &tokenizer {
            Some(tok) => tok.decode_lossy(&out.tokens, true),
            None => server::decode_lossy(&out.tokens),
        };
        outln(text);
        if args.has("show-ids") {
            eprintln!("token_ids: {:?}", out.tokens);
        }
        eprintln!(
            "[beam width {beam_width} | {} prompt + {} generated tokens | score {:.4} | {} steps]",
            prompt_ids.len(),
            out.tokens.len(),
            out.score,
            out.steps
        );
        return Ok(());
    }
    let streaming = !args.has("no-stream");
    let stdout = std::io::stdout();
    let mut decoder = TextDecoder::new(tokenizer.as_ref());
    let mut on_token = |tok: usize| -> bool {
        if streaming {
            let piece = decoder.push(tok);
            if !piece.is_empty() {
                let mut lock = stdout.lock();
                let _ = lock.write_all(piece.as_bytes());
                let _ = lock.flush();
            }
        }
        true
    };
    let out = engine.generate(&prompt_ids, &opts, &mut on_token)?;
    if streaming {
        let tail = decoder.finish();
        let mut lock = stdout.lock();
        let _ = lock.write_all(tail.as_bytes());
        let _ = lock.write_all(b"\n");
        let _ = lock.flush();
    } else {
        let text = match &tokenizer {
            Some(tok) => tok.decode_lossy(&out.tokens, true),
            None => server::decode_lossy(&out.tokens),
        };
        outln(text);
    }
    if args.has("show-ids") {
        eprintln!("token_ids: {:?}", out.tokens);
    }
    let s = &out.stats;
    eprintln!(
        "[{} prompt + {} generated tokens | prefill {:.1} ms | decode {:.1} tok/s{}]",
        s.prompt_tokens,
        s.generated_tokens,
        s.prefill_ms,
        s.decode_tok_per_sec(),
        if opts.speculative {
            format!(
                " | draft accepted {}/{} ({:.0}%) in {} verify steps",
                s.accepted_draft_tokens,
                s.proposed_draft_tokens,
                s.acceptance_rate() * 100.0,
                s.verify_steps
            )
        } else {
            String::new()
        }
    );
    Ok(())
}

fn cmd_quantize(args: &Args) -> CliResult<()> {
    let mut known: Vec<&str> = CONFIG_FLAGS.to_vec();
    known.extend(["config", "help", "out"]);
    args.check_known(&known)?;
    if args.has("help") {
        out(format!("{QUANTIZE_HELP}"));
        return Ok(());
    }
    let out_path = args
        .get("out")
        .ok_or_else(|| CliError::usage("quantize requires --out <file.mfqi>"))?
        .to_string();
    let mut cfg = build_config(args)?;
    if cfg.quantized_path.is_some() {
        return Err(CliError::usage(
            "quantize takes --model (MFSD) or --tiny as input, not --quantized",
        ));
    }
    if cfg.quant == "none" {
        // Quantizing to f32 is a no-op; default to the deployment
        // target instead of writing a pointless file.
        cfg.quant = "int4".to_string();
        eprintln!("note: --quant not given, defaulting to int4");
    }
    let engine = build_engine(&cfg)?;
    engine.save_quantized(&PathBuf::from(&out_path))?;
    let out_size = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    if let Some(model_path) = &cfg.model_path {
        let in_size = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0);
        outln(format!(
            "{} ({:.1} MiB) -> {} ({:.1} MiB), quant {} group {}",
            model_path.display(),
            in_size as f64 / 1048576.0,
            out_path,
            out_size as f64 / 1048576.0,
            cfg.quant,
            cfg.group
        ));
    } else {
        outln(format!(
            "tiny demo -> {} ({:.1} MiB), quant {} group {}",
            out_path,
            out_size as f64 / 1048576.0,
            cfg.quant,
            cfg.group
        ));
    }
    outln(format!(
        "engine resident memory: {:.1} MiB",
        engine.memory_bytes() as f64 / 1048576.0
    ));
    Ok(())
}

fn cmd_bench(args: &Args) -> CliResult<()> {
    let mut known: Vec<&str> = CONFIG_FLAGS.to_vec();
    known.extend(["config", "help", "prompt-len", "gen-len", "repeat"]);
    args.check_known(&known)?;
    if args.has("help") {
        out(format!("{BENCH_HELP}"));
        return Ok(());
    }
    let cfg = build_config(args)?;
    let engine = build_engine(&cfg)?;
    let vocab = engine.config().vocab;
    let prompt_len = args.get_usize("prompt-len")?.unwrap_or(64);
    let gen_len = args.get_usize("gen-len")?.unwrap_or(32);
    let repeat = args.get_usize("repeat")?.unwrap_or(3).max(1);
    if prompt_len == 0 || gen_len == 0 {
        return Err(CliError::usage("--prompt-len and --gen-len must be > 0"));
    }
    // Deterministic pseudo-random prompt in-vocab (LCG); content is
    // irrelevant to throughput, shape is what matters.
    let mut state: u64 = 0x9E3779B97F4A7C15;
    let prompt: Vec<usize> = (0..prompt_len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as usize) % vocab
        })
        .collect();
    let opts = |max_new_tokens: usize| GenerateOptions {
        max_new_tokens,
        sampler: SamplerConfig::greedy(),
        speculative: cfg.speculative,
        draft_len: cfg.draft_len,
    };
    // Warmup (capped), discarded — first-touch page faults and pool
    // spin-up should not land in the numbers.
    engine.generate(&prompt, &opts(gen_len.min(16)), &mut |_| true)?;

    let mut prefill_rates = Vec::new();
    let mut decode_rates = Vec::new();
    let mut ttfts = Vec::new();
    let (mut proposed, mut accepted) = (0usize, 0usize);
    for _ in 0..repeat {
        let out = engine.generate(&prompt, &opts(gen_len), &mut |_| true)?;
        let s = &out.stats;
        if s.prefill_ms > 0.0 {
            prefill_rates.push(s.prompt_tokens as f64 / (s.prefill_ms / 1e3));
            ttfts.push(s.prefill_ms);
        }
        decode_rates.push(s.decode_tok_per_sec());
        proposed += s.proposed_draft_tokens;
        accepted += s.accepted_draft_tokens;
    }
    outln(format!(
        "bench: vocab {} d {} layers {} | quant {} group {} | threads {} | \
         prompt {} gen {} repeat {}{}",
        vocab,
        engine.config().d,
        engine.config().layers,
        cfg.quant,
        cfg.group,
        cfg.resolved_threads(),
        prompt_len,
        gen_len,
        repeat,
        if cfg.speculative { " | speculative" } else { "" }
    ));
    outln(format!("  prefill  {:8.1} tok/s (median)", median(&mut prefill_rates)));
    outln(format!("  decode   {:8.1} tok/s (median)", median(&mut decode_rates)));
    outln(format!("  ttft     {:8.2} ms (median prefill)", median(&mut ttfts)));
    outln(format!(
        "  memory   {:8.1} MiB engine resident",
        engine.memory_bytes() as f64 / 1048576.0
    ));
    if proposed > 0 {
        outln(format!(
            "  draft acceptance {:.1}% ({}/{})",
            accepted as f64 / proposed as f64 * 100.0,
            accepted,
            proposed
        ));
    }
    outln(format!(
        "note: quick smoke bench; the full matrix (tiny/medium/0.3B, \
         bandwidth accounting) is examples/bench_infer"
    ));
    Ok(())
}

fn median(xs: &mut [f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = xs.len() / 2;
    if xs.len() % 2 == 1 {
        xs[mid]
    } else {
        0.5 * (xs[mid - 1] + xs[mid])
    }
}

fn cmd_serve(args: &Args) -> CliResult<()> {
    let mut known: Vec<&str> = CONFIG_FLAGS.to_vec();
    known.extend(["config", "help", "tokenizer"]);
    args.check_known(&known)?;
    if args.has("help") {
        out(format!("{SERVE_HELP}"));
        return Ok(());
    }
    let cfg = build_config(args)?;
    let engine = build_engine(&cfg)?;
    let tokenizer = load_tokenizer(args, engine.config().vocab)?;
    let loopback = matches!(cfg.host.as_str(), "127.0.0.1" | "::1" | "localhost");
    if !loopback {
        eprintln!(
            "warning: binding {}:{} — this server has NO authentication; \
             anyone who can reach it can generate. Use a reverse proxy \
             with auth for anything beyond localhost.",
            cfg.host, cfg.port
        );
    }
    eprintln!(
        "morel-infer serving on http://{}:{} \
         (POST /v1/chat/completions, POST /v1/completions, \
         GET /health, GET /metrics); Ctrl-C to stop",
        cfg.host, cfg.port
    );
    server::serve_with_tokenizer(engine, &cfg, tokenizer)?;
    Ok(())
}

fn cmd_info(args: &Args) -> CliResult<()> {
    let mut known: Vec<&str> = CONFIG_FLAGS.to_vec();
    known.extend(["config", "help"]);
    args.check_known(&known)?;
    if args.has("help") {
        out(format!("{INFO_HELP}"));
        return Ok(());
    }
    let cfg = build_config(args)?;
    outln(format!("== resolved configuration =="));
    outln(format!("{}", cfg.describe()));
    if cfg.model_path.is_none() && cfg.quantized_path.is_none() && !cfg.tiny {
        outln(format!("\n(no model source given; pass --model/--quantized/--tiny for engine info)"));
        return Ok(());
    }
    let engine = build_engine(&cfg)?;
    let mc = engine.config();
    outln(format!("\n== engine =="));
    outln(format!(
        "architecture: vocab {} d {} layers {} heads {} ffn {} chunk {} transformer_every {}",
        mc.vocab, mc.d, mc.layers, mc.heads, mc.ffn, mc.chunk, mc.transformer_every
    ));
    outln(format!("parameters: {}", mc.num_params()));
    outln(format!(
        "resident memory: {} bytes ({:.1} MiB; weights + constant state + scratch, \
         excludes KV growth)",
        engine.memory_bytes(),
        engine.memory_bytes() as f64 / 1048576.0
    ));
    for (label, path) in [
        ("model file", &cfg.model_path),
        ("quantized file", &cfg.quantized_path),
    ] {
        if let Some(path) = path {
            match std::fs::metadata(path) {
                Ok(m) => outln(format!(
                    "{label}: {} ({:.1} MiB)",
                    path.display(),
                    m.len() as f64 / 1048576.0
                )),
                Err(e) => outln(format!("{label}: {} (unreadable: {e})", path.display())),
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Help text
// ---------------------------------------------------------------------------

const TOP_HELP: &str = "\
morel-infer — MoreLFlow CPU inference CLI

USAGE:
    morel-infer <SUBCOMMAND> [FLAGS]

SUBCOMMANDS:
    generate    Generate text from a prompt (streaming by default)
    quantize    Convert an MFSD checkpoint to a quantized MFQI file
    bench       Quick prefill/decode throughput smoke test
    serve       OpenAI-compatible HTTP server (default 127.0.0.1:8080)
    info        Print resolved configuration and engine memory

MODEL SOURCE (one of, for every subcommand):
    --model <file.mfsd>      MFSD weights; architecture flags must match
    --quantized <file.mfqi>  Quantized weights (from `quantize`)
    --tiny                   Random-weight demo model (vocab 256, gibberish)

COMMON FLAGS:
    --config <file>          key=value config file (layered under env/flags)
    --threads <n>            CPU threads (0 = auto)
    --quant none|int8|int4|fp8   Weight quantization (default none)
    --group <n>              Quantization group size (default 64)
    --no-quantize-embedding  Keep tied embedding/head in f32
    --kv-int8                Int8 KV cache for attention layers
    --speculative            Speculative decoding (--draft-len <n>, default 4)
    --vocab/--d/--layers/--heads/--ffn/--chunk/--transformer-every/--seed <n>
                             Model architecture (must match the checkpoint)

Configuration layers: defaults < --config file < MOREL_INFER_* env < flags.
Logging: MOREL_LOG env (e.g. MOREL_LOG=info, MOREL_LOG=server=debug).

Text prompts use the SporePiece BPE tokenizer with
--tokenizer <tokenizer.json> (generate/serve); without it they are
byte-tokenized (ids 0-255, --tiny/byte-vocab only). --prompt-ids
always works.

Run `morel-infer <SUBCOMMAND> --help` for subcommand flags.
";

const GENERATE_HELP: &str = "\
morel-infer generate — generate text

USAGE:
    morel-infer generate --model <file.mfsd> --prompt <text> [FLAGS]
    morel-infer generate --tiny --prompt \"hello\" --max-new 64

FLAGS:
    --prompt <text>          Text prompt (BPE with --tokenizer, else bytes)
    --prompt-ids <id,id,..>  Token-id prompt (for non-byte vocabs)
    --tokenizer <file>       SporePiece tokenizer.json for text encode/decode
    --beam-width <n>         Beam search width (disables sampling/streaming)
    --length-penalty <f>     Beam length-penalty exponent (default 1)
    --max-new <n>            Max new tokens (default 128)
    --temperature <f>        0 = greedy (default), up to 2
    --top-k <n>              Top-k sampling (0 = off)
    --top-p <f>              Nucleus sampling in (0,1] (default 1)
    --repetition-penalty <f> HF repetition penalty > 0 (default 1 = off)
    --seed <n>               Sampler/model seed
    --eos <id>               Stop token id
    --no-stream              Print only at the end (default: stream)
    --show-ids               Also print generated token ids (stderr)
    plus common model/config flags (see `morel-infer --help`)

Generated text goes to stdout; timing stats go to stderr.
";

const QUANTIZE_HELP: &str = "\
morel-infer quantize — MFSD checkpoint -> quantized MFQI file

USAGE:
    morel-infer quantize --model <file.mfsd> --out <file.mfqi> --quant int4

FLAGS:
    --out <file.mfqi>        Output file (required)
    --quant int8|int4|fp8        Quantization (default int4)
    --group <n>              Group size (default 64)
    --no-quantize-embedding  Keep tied embedding/head in f32
    plus architecture flags matching the checkpoint, or --tiny

The MFQI file loads directly (`--quantized`) without an f32
intermediate copy.
";

const BENCH_HELP: &str = "\
morel-infer bench — quick throughput smoke test

USAGE:
    morel-infer bench --tiny --prompt-len 64 --gen-len 32
    morel-infer bench --quantized <file.mfqi> --threads 4

FLAGS:
    --prompt-len <n>   Prompt tokens (default 64)
    --gen-len <n>      Generated tokens per run (default 32)
    --repeat <n>       Timed runs, median reported (default 3)
    plus common model/config flags

Greedy decoding, deterministic pseudo-random prompt, one capped
warmup run discarded. This is a smoke test; the full benchmark
matrix with bandwidth accounting is examples/bench_infer.
";

const SERVE_HELP: &str = "\
morel-infer serve — OpenAI-compatible HTTP server

USAGE:
    morel-infer serve --quantized <file.mfqi> [--host 127.0.0.1] [--port 8080]
    morel-infer serve --tiny --port 8080

ENDPOINTS:
    POST /v1/chat/completions   messages[] -> chat.completion (SSE if stream)
    POST /v1/completions        prompt -> text_completion (SSE if stream)
    GET  /v1/models, /health, /metrics

FLAGS:
    --host <addr>              Bind address (default 127.0.0.1)
    --port <n>                 Bind port (default 8080)
    --max-body-bytes <n>       Request body cap (default 1048576)
    --request-timeout-ms <n>   Socket timeout (default 30000)
    --default-max-tokens <n>   Default and max generation length (default 256)
    --tokenizer <file>         SporePiece tokenizer.json for the text path
    plus common model/config flags

WARNING: no authentication. The default loopback bind is the safe
configuration; exposing a non-loopback host needs a reverse proxy
with auth in front. Text uses --tokenizer when given, else the byte
tokenizer (see top-level help); clients may send prompt_ids and
read token_ids instead.
";

const INFO_HELP: &str = "\
morel-infer info — resolved configuration + engine memory

USAGE:
    morel-infer info [--model <file.mfsd> | --quantized <file.mfqi> | --tiny]

Prints the layered configuration after defaults/file/env/flags are
merged, and — when a model source is given — architecture,
parameter count and resident memory accounting.
";

// ---------------------------------------------------------------------------

fn run() -> CliResult<()> {
    morel_flow::log::init_from_env();
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let Some(subcommand) = raw.first() else {
        out(format!("{TOP_HELP}"));
        return Err(CliError::usage("no subcommand given"));
    };
    match subcommand.as_str() {
        "--help" | "-h" | "help" => {
            out(format!("{TOP_HELP}"));
            Ok(())
        }
        "--version" | "-V" | "version" => {
            outln(format!("morel-infer {}", env!("CARGO_PKG_VERSION")));
            Ok(())
        }
        "generate" | "quantize" | "bench" | "serve" | "info" => {
            let args = parse_args(&raw[1..])?;
            match subcommand.as_str() {
                "generate" => cmd_generate(&args),
                "quantize" => cmd_quantize(&args),
                "bench" => cmd_bench(&args),
                "serve" => cmd_serve(&args),
                _ => cmd_info(&args),
            }
        }
        other => {
            eprint!("{TOP_HELP}");
            Err(CliError::usage(format!("unknown subcommand {other:?}")))
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::from(0),
        Err(e) => {
            eprintln!("error: {}", e.message);
            ExitCode::from(e.code)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(raw: &[&str]) -> Args {
        parse_args(&raw.iter().map(|s| s.to_string()).collect::<Vec<_>>())
            .unwrap_or_else(|e| panic!("{}", e.message))
    }

    #[test]
    fn repetition_penalty_defaults_to_one() {
        let cfg = sampler_from_args(&args(&[])).unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(cfg.repetition_penalty, Some(1.0));
    }

    #[test]
    fn repetition_penalty_parsed_from_flag() {
        let cfg = sampler_from_args(&args(&[
            "--temperature",
            "0.7",
            "--top-p",
            "0.9",
            "--repetition-penalty",
            "1.2",
            "--seed",
            "42",
        ]))
        .unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(cfg.temperature, 0.7);
        assert_eq!(cfg.top_p, 0.9);
        assert_eq!(cfg.repetition_penalty, Some(1.2));
        assert_eq!(cfg.seed, 42);
        assert!(SAMPLER_FLAGS.contains(&"repetition-penalty"));
        assert!(GENERATE_HELP.contains("--repetition-penalty"));
    }

    #[test]
    fn repetition_penalty_rejects_non_positive_and_non_finite() {
        for bad in ["0", "-1", "inf", "NaN"] {
            let err = sampler_from_args(&args(&["--repetition-penalty", bad]))
                .err()
                .expect("must reject");
            assert_eq!(err.code, 2);
            assert!(err.message.contains("--repetition-penalty"));
        }
    }
}
