//! Layered API, part 1: reproduce the *current* MoreL version
//! using only the middle and high layers — no kernel code, no
//! custom Module. If you just want to run / ship the built-in
//! model, this is the whole recipe:
//!
//! 1. [L2] `models::MoreLFlashConfig` + `MoreLFlash::new`
//!    (the built-in decayaf architecture);
//! 2. [L1] `nn::Module::state_dict` / `load_state_dict`
//!    round-trip (in memory and through an MFSD file);
//! 3. [L2] `morel_flow_infer::Engine` with int8 quantization,
//!    streaming generation, metrics via `morel_flow::log_info!`.
//!
//! Run: `cargo run --release -p morel-flow-infer --example layered_current`
//! Log level: `MOREL_LOG=debug cargo run ...` (see docs/LAYERS.md).
//!
//! The demo spells out a tiny config (vocab 64, d 32, 2 layers —
//! the same values as `MoreLFlashConfig::tiny()`) with random
//! seeded weights so it finishes in seconds on CPU; generated
//! ids are gibberish by construction.
//! The production model is `MoreLFlashConfig::default()`:
//! vocab 32768, d 1024, 20 layers (10 delta + 10 Transformer,
//! hybrid2), heads 16, ffn 2816, chunk 128, alpha_floor 0.9,
//! beta_scale 0.95 — 290,743,296 parameters. Swap `tiny()` for
//! `default()` (and load real weights via the state dict) and
//! nothing else in this file changes.
//!
//! Layer tags: `[L0]` low-level kernels / `Tensor` ops,
//! `[L1]` middle layer (`nn` + `functional`), `[L2]` high-level
//! built-ins (`models` / `train` / `inference` / this engine).
//! Part 2 (`layered_improved`) shows dropping to L0+L1 to change
//! the architecture itself.

use std::time::Instant;

use morel_flow::inference::SamplerConfig;
use morel_flow::models::{MoreLFlash, MoreLFlashConfig};
use morel_flow::nn::{load_state_dict_file, save_state_dict, Module};
use morel_flow_infer::quant::QuantKind;
use morel_flow_infer::{Engine, EngineConfig, GenerateOptions, QuantConfig};

fn run() -> Result<(), String> {
    // Structured logging: MOREL_LOG / MOREL_LOG_FORMAT / MOREL_LOG_FILE.
    morel_flow::log::init_from_env();
    // -------------------------------------------------------------
    // [L2] 1. Configure and build the current model.
    // -------------------------------------------------------------
    let default_config = MoreLFlashConfig::default();
    morel_flow::log_info!(
        "layered_current", "[L2] production default config",
        vocab = default_config.vocab, d = default_config.d,
        layers = default_config.layers, heads = default_config.heads,
        ffn = default_config.ffn, chunk = default_config.chunk,
        transformer_every = default_config.transformer_every,
        alpha_floor = default_config.alpha_floor,
        beta_scale = default_config.beta_scale,
        params = default_config.num_params()
    );

    // Tiny demo config: same architecture, shrunk for CPU seconds.
    // Fields not listed keep the production values (alpha_floor
    // 0.9, beta_scale 0.95, transformer_every 2 = hybrid2).
    let config = MoreLFlashConfig {
        vocab: 64,
        d: 32,
        layers: 2,
        heads: 4,
        ffn: 64,
        chunk: 4,
        max_pos: 128,
        seed: 42,
        ..MoreLFlashConfig::default()
    };
    let mut model = MoreLFlash::new(config.clone());
    model.eval();
    morel_flow::log_info!(
        "layered_current", "[L2] tiny demo model (random seeded weights)",
        params = model.num_params()
    );

    // -------------------------------------------------------------
    // [L1] 2. State-dict round-trip: memory, then MFSD file.
    // A fresh model with a different seed must reproduce the
    // original logits exactly after loading.
    // -------------------------------------------------------------
    let prompt = [3usize, 17, 42, 5];
    let logits_before = morel_flow::tensor::no_grad(|| model.forward_ids(&prompt, 1, prompt.len()));

    let state = model.state_dict();
    let state_elems: usize = state.iter().map(|(_, t)| t.numel()).sum();
    morel_flow::log_info!(
        "layered_current", "[L1] state_dict",
        tensors = state.len(), elements = state_elems,
        first = state.first().map(|(n, _)| n.as_str()).unwrap_or("-"),
        last = state.last().map(|(n, _)| n.as_str()).unwrap_or("-")
    );

    let mut restored = MoreLFlash::new(MoreLFlashConfig {
        seed: 7, // different init on purpose
        ..config.clone()
    });
    restored
        .load_state_dict(&state)
        .map_err(|e| format!("load_state_dict: {e}"))?;
    restored.eval();

    // Same weights through the MFSD binary file format.
    let path = std::env::temp_dir().join("morel_layered_current.mfsd");
    save_state_dict(&path, &state).map_err(|e| format!("save_state_dict: {e}"))?;
    let from_file =
        load_state_dict_file(&path).map_err(|e| format!("load_state_dict_file: {e}"))?;
    let _ = std::fs::remove_file(&path);
    let mut restored_file = MoreLFlash::new(MoreLFlashConfig {
        seed: 9,
        ..config.clone()
    });
    restored_file
        .load_state_dict(&from_file)
        .map_err(|e| format!("load_state_dict (file): {e}"))?;
    restored_file.eval();

    for (label, m) in [("memory", &restored), ("file", &restored_file)] {
        let logits = morel_flow::tensor::no_grad(|| m.forward_ids(&prompt, 1, prompt.len()));
        let max_diff = logits_before
            .data()
            .iter()
            .zip(logits.data())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        morel_flow::log_info!(
            "layered_current", "[L1] state_dict round-trip",
            via = label, max_logits_diff = format!("{max_diff:.2e}")
        );
        assert!(max_diff < 1e-6, "round-trip ({label}) changed the model: {max_diff}");
    }

    // -------------------------------------------------------------
    // [L2] 3. Quantized inference engine + streaming generation.
    // Engine::from_model copies (and here int8-quantizes) the
    // weights; the f32 source model can be dropped afterwards.
    // -------------------------------------------------------------
    let engine_config = |kind: Option<QuantKind>| EngineConfig {
        threads: 4,
        quant: QuantConfig {
            kind,
            group_size: 32,
            // The tied embedding/head is the largest matrix and is
            // read in full for logits every token: quantize it too.
            quantize_embedding: true,
        },
        kv_int8: false,
    };
    let engine_f32 = Engine::from_model(&restored, engine_config(None))
        .map_err(|e| format!("Engine::from_model (f32): {e:?}"))?;
    let engine = Engine::from_model(&restored, engine_config(Some(QuantKind::Int8)))
        .map_err(|e| format!("Engine::from_model (int8): {e:?}"))?;
    morel_flow::log_info!(
        "layered_current", "[L2] engine memory",
        f32_bytes = engine_f32.memory_bytes(),
        int8_bytes = engine.memory_bytes()
    );
    drop(engine_f32);
    drop(restored);
    drop(restored_file);
    drop(model);

    let opts = GenerateOptions {
        max_new_tokens: 16,
        sampler: SamplerConfig::greedy(),
        speculative: false,
        draft_len: 4,
    };
    let mut generated: Vec<usize> = Vec::new();
    let started = Instant::now();
    let out = engine
        .generate(&prompt, &opts, &mut |tok| {
            generated.push(tok);
            true // return false to stop early
        })
        .map_err(|e| format!("generate: {e:?}"))?;
    let wall_ms = started.elapsed().as_secs_f64() * 1e3;
    let s = &out.stats;
    let decode_tok_s = if s.decode_ms > 0.0 {
        s.generated_tokens as f64 / (s.decode_ms / 1e3)
    } else {
        f64::INFINITY
    };
    morel_flow::log_info!(
        "layered_current", "[L2] generation",
        prompt = format!("{prompt:?}"),
        generated = format!("{generated:?}")
    );
    morel_flow::log_info!(
        "layered_current", "[L2] generation metrics",
        prompt_tokens = s.prompt_tokens,
        prefill_ms = format!("{:.2}", s.prefill_ms),
        generated_tokens = s.generated_tokens,
        decode_ms = format!("{:.2}", s.decode_ms),
        decode_tok_s = format!("{decode_tok_s:.1}"),
        wall_ms = format!("{wall_ms:.2}")
    );
    assert_eq!(generated, out.tokens);
    assert_eq!(generated.len(), s.generated_tokens);
    assert!(!generated.is_empty(), "engine generated nothing");
    morel_flow::log_info!("layered_current", "[L2] done: current version runs end to end");
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
