//! Inference demo: incremental (cached) generation with a tiny
//! random-weight MoreLFlash, or a checkpoint loaded from a state-dict
//! file.
//!
//! ```text
//! cargo run --release --example generate -- --prompt-ids 3,17,42 --max-new 32
//! cargo run --release --example generate -- --prompt-text "MoreL" --temperature 0.8 --top-p 0.95
//! cargo run --release --example generate -- --prompt-ids 3,17,42 --no-cache
//! cargo run --release --example generate -- --ckpt model.mfsd --vocab 32768 --d 1024 \
//!     --layers 20 --heads 16 --ffn 2816 --prompt-ids 1,2,3
//! ```
//!
//! Notes:
//! - Default model is `MoreLFlashConfig::tiny()` with random weights
//!   (seed `--model-seed`): output tokens are gibberish, this demos
//!   the machinery, not a trained model.
//! - `--prompt-text` uses the byte tokenizer (ids 0..=255), so the
//!   model vocab is raised to 256 unless `--vocab` says otherwise.
//!   It does **not** match the SporePiece 32K vocab; real text
//!   generation waits on the BPE tokenizer (see docs/INFERENCE.md).
//! - `--ckpt` expects an MFSD state-dict file as written by
//!   `nn::save_state_dict` (parameter name -> f32 tensor), loaded via
//!   `nn::load_state_dict_file` + `Module::load_state_dict`. If the
//!   training checkpoint format wraps extra metadata (optimizer
//!   state, step, config), extract its state dict to MFSD first; the
//!   config flags must match the checkpoint's architecture.
//! - `--device rocm` moves the model to the GPU (needs a
//!   `--features rocm` build and a free GPU); default is CPU.

use std::io::Write;
use std::time::Instant;

use morel_flow::inference::{
    generate, ByteTokenizer, GenerateConfig, SamplerConfig, Tokenizer,
};
use morel_flow::models::{MoreLFlash, MoreLFlashConfig};
use morel_flow::nn::{load_state_dict_file, Module};
use morel_flow::tensor::Device;

struct Args {
    prompt_ids: Option<Vec<usize>>,
    prompt_text: Option<String>,
    max_new: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rep_penalty: Option<f32>,
    eos: Option<usize>,
    seed: u64,
    model_seed: u64,
    no_cache: bool,
    ckpt: Option<String>,
    device: Device,
    // Config overrides (for checkpoint architecture matching).
    vocab: Option<usize>,
    d: Option<usize>,
    layers: Option<usize>,
    heads: Option<usize>,
    ffn: Option<usize>,
    chunk: Option<usize>,
    transformer_every: Option<usize>,
    bf16_linear: bool,
}

fn usage() -> ! {
    eprintln!(
        "usage: generate [--prompt-ids 3,17,42 | --prompt-text TEXT]\n\
         \x20 [--max-new N] [--temperature F] [--top-k N] [--top-p F]\n\
         \x20 [--rep-penalty F] [--eos ID] [--seed N] [--model-seed N]\n\
         \x20 [--no-cache] [--ckpt PATH] [--device cpu|rocm] [--bf16]\n\
         \x20 [--vocab N] [--d N] [--layers N] [--heads N] [--ffn N]\n\
         \x20 [--chunk N] [--transformer-every N]"
    );
    std::process::exit(2);
}

fn parse_args() -> Args {
    let mut args = Args {
        prompt_ids: None,
        prompt_text: None,
        max_new: 32,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        rep_penalty: None,
        eos: None,
        seed: 0,
        model_seed: 42,
        no_cache: false,
        ckpt: None,
        device: Device::Cpu,
        vocab: None,
        d: None,
        layers: None,
        heads: None,
        ffn: None,
        chunk: None,
        transformer_every: None,
        bf16_linear: false,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let next = |i: &mut usize| -> String {
        *i += 1;
        argv.get(*i).cloned().unwrap_or_else(|| usage())
    };
    while i < argv.len() {
        match argv[i].as_str() {
            "--prompt-ids" => {
                let s = next(&mut i);
                args.prompt_ids = Some(
                    s.split(',')
                        .map(|p| p.trim().parse().unwrap_or_else(|_| usage()))
                        .collect(),
                );
            }
            "--prompt-text" => args.prompt_text = Some(next(&mut i)),
            "--max-new" => args.max_new = next(&mut i).parse().unwrap_or_else(|_| usage()),
            "--temperature" => {
                args.temperature = next(&mut i).parse().unwrap_or_else(|_| usage())
            }
            "--top-k" => args.top_k = next(&mut i).parse().unwrap_or_else(|_| usage()),
            "--top-p" => args.top_p = next(&mut i).parse().unwrap_or_else(|_| usage()),
            "--rep-penalty" => {
                args.rep_penalty = Some(next(&mut i).parse().unwrap_or_else(|_| usage()))
            }
            "--eos" => args.eos = Some(next(&mut i).parse().unwrap_or_else(|_| usage())),
            "--seed" => args.seed = next(&mut i).parse().unwrap_or_else(|_| usage()),
            "--model-seed" => {
                args.model_seed = next(&mut i).parse().unwrap_or_else(|_| usage())
            }
            "--no-cache" => args.no_cache = true,
            "--ckpt" => args.ckpt = Some(next(&mut i)),
            "--device" => {
                args.device = match next(&mut i).as_str() {
                    "cpu" => Device::Cpu,
                    "rocm" => Device::Rocm,
                    _ => usage(),
                }
            }
            "--bf16" => args.bf16_linear = true,
            "--vocab" => args.vocab = Some(next(&mut i).parse().unwrap_or_else(|_| usage())),
            "--d" => args.d = Some(next(&mut i).parse().unwrap_or_else(|_| usage())),
            "--layers" => {
                args.layers = Some(next(&mut i).parse().unwrap_or_else(|_| usage()))
            }
            "--heads" => args.heads = Some(next(&mut i).parse().unwrap_or_else(|_| usage())),
            "--ffn" => args.ffn = Some(next(&mut i).parse().unwrap_or_else(|_| usage())),
            "--chunk" => args.chunk = Some(next(&mut i).parse().unwrap_or_else(|_| usage())),
            "--transformer-every" => {
                args.transformer_every =
                    Some(next(&mut i).parse().unwrap_or_else(|_| usage()))
            }
            "--help" | "-h" => usage(),
            other => {
                eprintln!("unknown argument: {other}");
                usage();
            }
        }
        i += 1;
    }
    args
}

fn main() {
    let args = parse_args();

    let mut config = MoreLFlashConfig::tiny();
    config.seed = args.model_seed;
    config.bf16_linear = args.bf16_linear;
    if args.prompt_text.is_some() && args.vocab.is_none() {
        config.vocab = 256; // byte tokenizer ids
    }
    if let Some(v) = args.vocab {
        config.vocab = v;
    }
    if let Some(v) = args.d {
        config.d = v;
    }
    if let Some(v) = args.layers {
        config.layers = v;
    }
    if let Some(v) = args.heads {
        config.heads = v;
    }
    if let Some(v) = args.ffn {
        config.ffn = v;
    }
    if let Some(v) = args.chunk {
        config.chunk = v;
    }
    if let Some(v) = args.transformer_every {
        config.transformer_every = v;
    }

    let mut model = MoreLFlash::new(config);
    if let Some(path) = &args.ckpt {
        let state = load_state_dict_file(std::path::Path::new(path))
            .unwrap_or_else(|e| panic!("--ckpt {path}: {e}"));
        model
            .load_state_dict(&state)
            .unwrap_or_else(|e| panic!("--ckpt {path}: {e}"));
        println!("loaded checkpoint {path} ({} tensors)", state.len());
    }
    model.eval();
    if args.device != Device::Cpu {
        model.to(args.device);
    }

    let prompt: Vec<usize> = if let Some(ids) = &args.prompt_ids {
        ids.clone()
    } else if let Some(text) = &args.prompt_text {
        ByteTokenizer.encode(text).expect("byte encode")
    } else {
        vec![3, 17, 42]
    };
    assert!(
        prompt.iter().all(|&t| t < model.config().vocab),
        "prompt token out of vocab {} (byte text needs --vocab >= 256)",
        model.config().vocab
    );

    let cfg = GenerateConfig {
        max_new_tokens: args.max_new,
        sampler: SamplerConfig {
            temperature: args.temperature,
            top_k: args.top_k,
            top_p: args.top_p,
            repetition_penalty: args.rep_penalty,
            eos: args.eos,
            seed: args.seed,
        },
        use_cache: !args.no_cache,
        pad_token_id: None,
    };

    println!(
        "model: vocab={} d={} layers={} heads={} chunk={} transformer_every={} \
         device={:?} bf16_linear={} params={}",
        model.config().vocab,
        model.config().d,
        model.config().layers,
        model.config().heads,
        model.config().chunk,
        model.config().transformer_every,
        model.device(),
        model.config().bf16_linear,
        model.num_params(),
    );
    println!(
        "prompt ids: {prompt:?}\ngenerate: max_new={} temperature={} top_k={} \
         top_p={} rep_penalty={:?} eos={:?} seed={} use_cache={}",
        cfg.max_new_tokens,
        cfg.sampler.temperature,
        cfg.sampler.top_k,
        cfg.sampler.top_p,
        cfg.sampler.repetition_penalty,
        cfg.sampler.eos,
        cfg.sampler.seed,
        cfg.use_cache,
    );

    print!("generated ids (streaming):");
    std::io::stdout().flush().ok();
    let started = Instant::now();
    let out = generate(&model, &prompt, &cfg, &mut |tok| {
        print!(" {tok}");
        std::io::stdout().flush().ok();
        true
    });
    let elapsed = started.elapsed();
    println!();
    if args.prompt_text.is_some() {
        let bytes: Vec<u8> = out.iter().map(|&t| t as u8).collect();
        println!(
            "generated text (byte decode, lossy): {:?}",
            String::from_utf8_lossy(&bytes)
        );
    }
    let per_token_ms = if out.is_empty() {
        0.0
    } else {
        elapsed.as_secs_f64() * 1000.0 / out.len() as f64
    };
    println!(
        "{} new tokens in {:.1} ms ({:.3} ms/token, includes {}-token prefill)",
        out.len(),
        elapsed.as_secs_f64() * 1000.0,
        per_token_ms,
        prompt.len(),
    );
}
