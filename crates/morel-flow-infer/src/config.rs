//! Layered configuration for the `morel-infer` CLI and HTTP server.
//!
//! # Layers (lowest to highest precedence)
//!
//! 1. Built-in defaults ([`InferConfig::default`]).
//! 2. A config file: simple `key = value` lines (see below).
//! 3. Environment variables with the `MOREL_INFER_` prefix
//!    (e.g. `MOREL_INFER_PORT=8080`).
//! 4. Command-line flags (applied by the CLI through
//!    [`InferConfig::set_field`], the same funnel the file and
//!    environment layers use, so every layer parses values identically).
//!
//! # Config file format
//!
//! Deliberately *not* JSON/TOML — zero dependencies, and a flat
//! key/value list is all this surface needs:
//!
//! ```text
//! # comment lines and blank lines are ignored
//! model_path = /path/to/model.mfsd
//! threads    = 8
//! quant      = int8
//! kv_int8    = true
//! host       = 127.0.0.1
//! port       = 8080
//! ```
//!
//! Keys are the field names of [`InferConfig`] in `snake_case`
//! (`-` is accepted and treated as `_`, so CLI-style `max-body-bytes`
//! also works). Values are taken verbatim after trimming whitespace;
//! surrounding single/double quotes are stripped. There is no
//! interpolation, no sections, and unknown keys are an error (a typo
//! must not silently fall back to a default).
//!
//! # Fields
//!
//! | key | env var | default | meaning |
//! |---|---|---|---|
//! | `model_path` | `MOREL_INFER_MODEL_PATH` | *(none)* | MFSD weights file |
//! | `quantized_path` | `MOREL_INFER_QUANTIZED_PATH` | *(none)* | MFQI quantized weights file |
//! | `tiny` | `MOREL_INFER_TINY` | `false` | random-weight tiny demo model (no file needed) |
//! | `threads` | `MOREL_INFER_THREADS` | `0` (= auto) | CPU threads for the engine |
//! | `quant` | `MOREL_INFER_QUANT` | `none` | `none` \| `int8` \| `int4` \| `fp8` |
//! | `group` | `MOREL_INFER_GROUP` | `64` | quantization group size (int4/int8/fp8) |
//! | `quantize_embedding` | `MOREL_INFER_QUANTIZE_EMBEDDING` | `true` | quantize tied embedding/head too |
//! | `kv_int8` | `MOREL_INFER_KV_INT8` | `false` | int8 KV cache for attention layers |
//! | `host` | `MOREL_INFER_HOST` | `127.0.0.1` | HTTP bind address |
//! | `port` | `MOREL_INFER_PORT` | `8080` | HTTP bind port (`0` = ephemeral) |
//! | `max_body_bytes` | `MOREL_INFER_MAX_BODY_BYTES` | `1048576` | HTTP request body cap |
//! | `request_timeout_ms` | `MOREL_INFER_REQUEST_TIMEOUT_MS` | `30000` | socket read/write timeout |
//! | `default_max_tokens` | `MOREL_INFER_DEFAULT_MAX_TOKENS` | `256` | generation cap when a request omits `max_tokens` |
//! | `speculative` | `MOREL_INFER_SPECULATIVE` | `false` | speculative decoding by default |
//! | `draft_len` | `MOREL_INFER_DRAFT_LEN` | `4` | speculative draft length |
//! | `vocab`/`d`/`layers`/`heads`/`ffn`/`chunk`/`transformer_every`/`seed` | `MOREL_INFER_VOCAB` … | production defaults | model architecture (must match the MFSD file) |
//!
//! The architecture fields exist because an MFSD file stores tensors,
//! not the [`MoreLFlashConfig`] that produced them: loading weights
//! requires restating the shape. `--tiny` (or `tiny = true`) presets
//! a small `vocab = 256` architecture that pairs with the byte
//! tokenizer; explicit architecture keys still win over the preset
//! when they are applied after it (the CLI applies `--tiny` first).

use std::path::{Path, PathBuf};

use morel_flow::models::MoreLFlashConfig;
use morel_flow::{Error, Result};

/// Environment-variable prefix for the environment layer.
pub const ENV_PREFIX: &str = "MOREL_INFER_";

/// Fully-resolved configuration for CLI + server. Build it by starting
/// from [`InferConfig::default`] and applying layers in order:
/// [`apply_file`](InferConfig::apply_file) /
/// [`apply_str`](InferConfig::apply_str), then
/// [`apply_env`](InferConfig::apply_env), then CLI flags via
/// [`set_field`](InferConfig::set_field). Call
/// [`validate`](InferConfig::validate) before use.
#[derive(Clone, Debug)]
pub struct InferConfig {
    /// MFSD weights file (`--model`). Mutually exclusive in spirit
    /// with `quantized_path`; if both are set the quantized file wins
    /// (it is the more specific, already-processed artifact) and the
    /// CLI warns.
    pub model_path: Option<PathBuf>,
    /// MFQI quantized weights file (`--quantized`).
    pub quantized_path: Option<PathBuf>,
    /// Use a random-weight tiny model instead of a file. Demo/smoke
    /// only — output is gibberish by construction.
    pub tiny: bool,
    /// Engine CPU threads. `0` = auto (available parallelism).
    pub threads: usize,
    /// Weight quantization: `"none"`, `"int8"`, `"int4"` or `"fp8"` (e4m3)
    /// (aliases `q8`/`q4`/`fp32` accepted, normalized on set).
    /// Kept as a string here so config parsing never depends on the
    /// quant module's enum; convert with
    /// [`quant_kind`](InferConfig::quant_kind).
    pub quant: String,
    /// Quantization group size (elements per scale).
    pub group: usize,
    /// Quantize the tied embedding/head matrix too. Default true:
    /// it is the largest single matrix and the head GEMV reads it
    /// whole every token, so leaving it f32 forfeits most of the
    /// quantization bandwidth win.
    pub quantize_embedding: bool,
    /// Store attention KV cache as int8.
    pub kv_int8: bool,
    /// HTTP bind host. Defaults to loopback: the server has no auth,
    /// so exposing it is an explicit operator decision.
    pub host: String,
    /// HTTP bind port. `0` asks the OS for an ephemeral port
    /// (used by tests; the bound address is on the server handle).
    pub port: u16,
    /// Maximum HTTP request body size in bytes; larger requests get
    /// `413 Payload Too Large` before the body is read.
    pub max_body_bytes: usize,
    /// Socket read/write timeout for HTTP connections, milliseconds.
    /// Bounds slow-loris style stalls; it does not cap generation
    /// time (streaming writes reset it per token).
    pub request_timeout_ms: u64,
    /// `max_tokens` used when a request does not specify one. Also
    /// the hard cap: requests asking for more are clamped to this.
    pub default_max_tokens: usize,
    /// Enable speculative decoding unless a request says otherwise.
    pub speculative: bool,
    /// Speculative draft length (tokens drafted per verify step).
    pub draft_len: usize,
    // --- model architecture (must match the weights file) ---
    pub vocab: usize,
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn: usize,
    pub chunk: usize,
    pub transformer_every: usize,
    pub seed: u64,
}

impl Default for InferConfig {
    fn default() -> Self {
        let m = MoreLFlashConfig::default();
        InferConfig {
            model_path: None,
            quantized_path: None,
            tiny: false,
            threads: 0,
            quant: "none".to_string(),
            group: 64,
            quantize_embedding: true,
            kv_int8: false,
            host: "127.0.0.1".to_string(),
            port: 8080,
            max_body_bytes: 1024 * 1024,
            request_timeout_ms: 30_000,
            default_max_tokens: 256,
            speculative: false,
            draft_len: 4,
            vocab: m.vocab,
            d: m.d,
            layers: m.layers,
            heads: m.heads,
            ffn: m.ffn,
            chunk: m.chunk,
            transformer_every: m.transformer_every,
            seed: m.seed,
        }
    }
}

/// Every accepted config key, for error messages and `--help`.
pub const KEYS: &[&str] = &[
    "model_path",
    "quantized_path",
    "tiny",
    "threads",
    "quant",
    "group",
    "quantize_embedding",
    "kv_int8",
    "host",
    "port",
    "max_body_bytes",
    "request_timeout_ms",
    "default_max_tokens",
    "speculative",
    "draft_len",
    "vocab",
    "d",
    "layers",
    "heads",
    "ffn",
    "chunk",
    "transformer_every",
    "seed",
];

fn err(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(msg.into())
}

fn parse_bool(key: &str, v: &str) -> Result<bool> {
    match v.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(err(format!(
            "config {key}: expected a boolean (true/false), got {v:?}"
        ))),
    }
}

fn parse_num<T: std::str::FromStr>(key: &str, v: &str) -> Result<T> {
    v.parse::<T>()
        .map_err(|_| err(format!("config {key}: invalid number {v:?}")))
}

/// Normalize a quantization name; `None` if unrecognized.
pub fn normalize_quant(v: &str) -> Option<&'static str> {
    match v.to_ascii_lowercase().as_str() {
        "none" | "fp32" | "f32" | "off" => Some("none"),
        "int8" | "q8" | "i8" => Some("int8"),
        "int4" | "q4" | "i4" => Some("int4"),
        "fp8" | "e4m3" | "f8" => Some("fp8"),
        _ => None,
    }
}

impl InferConfig {
    /// Preset the tiny demo architecture (vocab 256 so the byte
    /// tokenizer's ids are in range; 2 layers, d 32). Does not touch
    /// non-architecture fields. Apply before explicit architecture
    /// keys so those win.
    pub fn apply_tiny_preset(&mut self) {
        self.tiny = true;
        self.vocab = 256;
        self.d = 32;
        self.layers = 2;
        self.heads = 4;
        self.ffn = 64;
        self.chunk = 4;
        self.transformer_every = 2;
    }

    /// Set one field from its string form. This is the single funnel
    /// for the file, environment and CLI layers. `key` may use `-`
    /// or `_`. Unknown keys and unparsable values are errors.
    pub fn set_field(&mut self, key: &str, value: &str) -> Result<()> {
        let key = key.replace('-', "_");
        let v = value.trim();
        match key.as_str() {
            "model_path" | "model" => {
                self.model_path = if v.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(v))
                }
            }
            "quantized_path" | "quantized" => {
                self.quantized_path = if v.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(v))
                }
            }
            "tiny" => {
                if parse_bool(&key, v)? {
                    self.apply_tiny_preset();
                } else {
                    self.tiny = false;
                }
            }
            "threads" => self.threads = parse_num(&key, v)?,
            "quant" => {
                self.quant = normalize_quant(v)
                    .ok_or_else(|| {
                        err(format!(
                            "config quant: expected none|int8|int4|fp8, got {v:?}"
                        ))
                    })?
                    .to_string()
            }
            "group" => self.group = parse_num(&key, v)?,
            "quantize_embedding" => self.quantize_embedding = parse_bool(&key, v)?,
            "kv_int8" => self.kv_int8 = parse_bool(&key, v)?,
            "host" => self.host = v.to_string(),
            "port" => self.port = parse_num(&key, v)?,
            "max_body_bytes" => self.max_body_bytes = parse_num(&key, v)?,
            "request_timeout_ms" => self.request_timeout_ms = parse_num(&key, v)?,
            "default_max_tokens" => self.default_max_tokens = parse_num(&key, v)?,
            "speculative" => self.speculative = parse_bool(&key, v)?,
            "draft_len" => self.draft_len = parse_num(&key, v)?,
            "vocab" => self.vocab = parse_num(&key, v)?,
            "d" => self.d = parse_num(&key, v)?,
            "layers" => self.layers = parse_num(&key, v)?,
            "heads" => self.heads = parse_num(&key, v)?,
            "ffn" => self.ffn = parse_num(&key, v)?,
            "chunk" => self.chunk = parse_num(&key, v)?,
            "transformer_every" => self.transformer_every = parse_num(&key, v)?,
            "seed" => self.seed = parse_num(&key, v)?,
            _ => {
                return Err(err(format!(
                    "unknown config key {key:?} (known keys: {})",
                    KEYS.join(", ")
                )))
            }
        }
        Ok(())
    }

    /// Apply a `key = value` config document (the file layer).
    /// Blank lines and `#` comments are skipped; a line without `=`
    /// is an error naming the line number.
    pub fn apply_str(&mut self, text: &str) -> Result<()> {
        for (i, raw) in text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (k, v) = line.split_once('=').ok_or_else(|| {
                err(format!(
                    "config line {}: expected `key = value`, got {raw:?}",
                    i + 1
                ))
            })?;
            let mut v = v.trim();
            // Strip one pair of surrounding quotes, if present.
            if v.len() >= 2
                && ((v.starts_with('"') && v.ends_with('"'))
                    || (v.starts_with('\'') && v.ends_with('\'')))
            {
                v = &v[1..v.len() - 1];
            }
            self.set_field(k.trim(), v)
                .map_err(|e| err(format!("config line {}: {e}", i + 1)))?;
        }
        Ok(())
    }

    /// Apply a config file from disk.
    pub fn apply_file(&mut self, path: &Path) -> Result<()> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            Error::Io(format!("reading config {}: {e}", path.display()))
        })?;
        self.apply_str(&text)
            .map_err(|e| err(format!("{}: {e}", path.display())))
    }

    /// Apply environment variables from an explicit iterator
    /// (testable core of [`apply_env`](InferConfig::apply_env)).
    /// Only `MOREL_INFER_*` names are considered; the remainder is
    /// lowercased to form the key. An unrecognized
    /// `MOREL_INFER_*` variable is an error, same as a typo'd file
    /// key — silently ignoring it would hide misconfiguration.
    pub fn apply_env_from<I>(&mut self, vars: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, String)>,
    {
        for (name, value) in vars {
            if let Some(rest) = name.strip_prefix(ENV_PREFIX) {
                let key = rest.to_ascii_lowercase();
                self.set_field(&key, &value)
                    .map_err(|e| err(format!("environment {name}: {e}")))?;
            }
        }
        Ok(())
    }

    /// Apply the process environment (`MOREL_INFER_*`).
    pub fn apply_env(&mut self) -> Result<()> {
        self.apply_env_from(std::env::vars())
    }

    /// Cross-field sanity checks. Run after all layers are applied.
    pub fn validate(&self) -> Result<()> {
        if self.host.trim().is_empty() {
            return Err(err("config host: must not be empty"));
        }
        if self.max_body_bytes == 0 {
            return Err(err("config max_body_bytes: must be > 0"));
        }
        if self.request_timeout_ms == 0 {
            return Err(err("config request_timeout_ms: must be > 0"));
        }
        if self.default_max_tokens == 0 {
            return Err(err("config default_max_tokens: must be > 0"));
        }
        if self.group == 0 {
            return Err(err("config group: must be > 0"));
        }
        if self.speculative && self.draft_len == 0 {
            return Err(err("config draft_len: must be > 0 when speculative is on"));
        }
        if normalize_quant(&self.quant).is_none() {
            return Err(err(format!(
                "config quant: expected none|int8|int4|fp8, got {:?}",
                self.quant
            )));
        }
        // Architecture sanity mirrors MoreLFlashConfig::validate so a
        // bad shape fails here with a config-flavored message instead
        // of panicking inside model construction.
        if self.vocab == 0 || self.d == 0 || self.layers == 0 || self.heads == 0 {
            return Err(err("config architecture: vocab/d/layers/heads must be > 0"));
        }
        if self.ffn == 0 || self.chunk == 0 {
            return Err(err("config architecture: ffn/chunk must be > 0"));
        }
        if self.d % self.heads != 0 {
            return Err(err(format!(
                "config architecture: d ({}) must be divisible by heads ({})",
                self.d, self.heads
            )));
        }
        if (self.d / self.heads) % 2 != 0 {
            return Err(err(format!(
                "config architecture: head_dim ({}) must be even",
                self.d / self.heads
            )));
        }
        Ok(())
    }

    /// The model architecture as a [`MoreLFlashConfig`]. Fields this
    /// config does not expose (alpha_floor, beta_scale, GPU flags…)
    /// keep their production defaults.
    pub fn model_config(&self) -> MoreLFlashConfig {
        MoreLFlashConfig {
            vocab: self.vocab,
            d: self.d,
            layers: self.layers,
            heads: self.heads,
            ffn: self.ffn,
            chunk: self.chunk,
            transformer_every: self.transformer_every,
            seed: self.seed,
            ..MoreLFlashConfig::default()
        }
    }

    /// Thread count with `0` (auto) resolved.
    pub fn resolved_threads(&self) -> usize {
        if self.threads > 0 {
            self.threads
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        }
    }

    /// The quantization kind as the quant module's enum
    /// (`None` = keep weights f32).
    pub fn quant_kind(&self) -> Option<crate::quant::QuantKind> {
        match self.quant.as_str() {
            "int8" => Some(crate::quant::QuantKind::Int8),
            "int4" => Some(crate::quant::QuantKind::Int4),
            "fp8" => Some(crate::quant::QuantKind::Fp8),
            _ => None,
        }
    }

    /// Engine construction settings derived from this config
    /// (threads resolved, quant/group/embedding, kv_int8).
    pub fn engine_config(&self) -> crate::EngineConfig {
        crate::EngineConfig {
            threads: self.resolved_threads(),
            quant: crate::QuantConfig {
                kind: self.quant_kind(),
                group_size: self.group,
                quantize_embedding: self.quantize_embedding,
            },
            kv_int8: self.kv_int8,
        }
    }

    /// Human-readable dump of the resolved configuration, one
    /// `key = value` per line (the `info` subcommand prints this).
    pub fn describe(&self) -> String {
        let path = |p: &Option<PathBuf>| match p {
            Some(p) => p.display().to_string(),
            None => "(none)".to_string(),
        };
        format!(
            "model_path = {}\n\
             quantized_path = {}\n\
             tiny = {}\n\
             threads = {} (resolved {})\n\
             quant = {}\n\
             group = {}\n\
             quantize_embedding = {}\n\
             kv_int8 = {}\n\
             host = {}\n\
             port = {}\n\
             max_body_bytes = {}\n\
             request_timeout_ms = {}\n\
             default_max_tokens = {}\n\
             speculative = {}\n\
             draft_len = {}\n\
             vocab = {}\n\
             d = {}\n\
             layers = {}\n\
             heads = {}\n\
             ffn = {}\n\
             chunk = {}\n\
             transformer_every = {}\n\
             seed = {}",
            path(&self.model_path),
            path(&self.quantized_path),
            self.tiny,
            self.threads,
            self.resolved_threads(),
            self.quant,
            self.group,
            self.quantize_embedding,
            self.kv_int8,
            self.host,
            self.port,
            self.max_body_bytes,
            self.request_timeout_ms,
            self.default_max_tokens,
            self.speculative,
            self.draft_len,
            self.vocab,
            self.d,
            self.layers,
            self.heads,
            self.ffn,
            self.chunk,
            self.transformer_every,
            self.seed,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layering_file_then_env_then_cli() {
        let mut c = InferConfig::default();
        assert_eq!(c.port, 8080);
        c.apply_str("# demo\nport = 9000\nquant = q8\nhost = \"0.0.0.0\"\n")
            .unwrap();
        assert_eq!(c.port, 9000);
        assert_eq!(c.quant, "int8");
        assert_eq!(c.host, "0.0.0.0");
        c.apply_env_from([
            ("MOREL_INFER_PORT".to_string(), "9100".to_string()),
            ("UNRELATED".to_string(), "x".to_string()),
        ])
        .unwrap();
        assert_eq!(c.port, 9100);
        // CLI layer = set_field last.
        c.set_field("port", "9200").unwrap();
        assert_eq!(c.port, 9200);
        c.validate().unwrap();
    }

    #[test]
    fn bad_input_is_an_error_not_a_default() {
        let mut c = InferConfig::default();
        assert!(c.apply_str("prot = 1").is_err()); // typo'd key
        assert!(c.apply_str("port 9000").is_err()); // missing =
        assert!(c.apply_str("port = soon").is_err());
        assert!(c.set_field("quant", "int3").is_err());
        assert!(c
            .apply_env_from([("MOREL_INFER_NOPE".to_string(), "1".to_string())])
            .is_err());
    }

    #[test]
    fn tiny_preset_and_override_order() {
        let mut c = InferConfig::default();
        c.set_field("tiny", "true").unwrap();
        assert!(c.tiny);
        assert_eq!(c.vocab, 256);
        c.set_field("layers", "4").unwrap();
        assert_eq!(c.layers, 4);
        assert_eq!(c.model_config().vocab, 256);
        c.validate().unwrap();
    }

    #[test]
    fn validate_catches_bad_shapes() {
        let mut c = InferConfig::default();
        c.set_field("d", "30").unwrap(); // 30 % 16 != 0
        assert!(c.validate().is_err());
        let mut c = InferConfig::default();
        c.max_body_bytes = 0;
        assert!(c.validate().is_err());
    }
}
