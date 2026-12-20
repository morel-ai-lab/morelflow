//! Zero-dependency HTTP/1.1 inference server (std `TcpListener` only).
//!
//! # Endpoints
//!
//! | method & path | purpose |
//! |---|---|
//! | `POST /v1/chat/completions` | OpenAI-compatible chat completion |
//! | `POST /v1/completions` | OpenAI-compatible text completion |
//! | `GET /v1/models` | model list (single entry) |
//! | `GET /health` | liveness + engine memory |
//! | `GET /metrics` | request/token/latency/acceptance counters (JSON) |
//!
//! # OpenAI compatibility scope — and its limits
//!
//! Implemented: `messages[]` (`role` + string `content`, or content
//! parts with `type:"text"`), `prompt` string, `max_tokens` /
//! `max_completion_tokens`, `temperature`, `top_k`, `top_p`, `seed`,
//! `stream` (SSE `data: {…delta…}` chunks terminated by
//! `data: [DONE]`), `stream_options.include_usage`, `usage` in
//! responses, and the OpenAI error envelope
//! (`{"error":{"message","type","code"}}`).
//!
//! Deliberate deviations / limits, stated plainly:
//!
//! * **Tokenizer**: with a SporePiece BPE tokenizer supplied via
//!   [`start_with_tokenizer`] / [`serve_with_tokenizer`] (CLI:
//!   `serve --tokenizer tokenizer.json`), text prompts encode and
//!   generated ids decode through it (special tokens skipped in
//!   output text, still present in `token_ids`). Without one, text
//!   falls back to the byte tokenizer (UTF-8 bytes = token ids
//!   0–255), which only matches a byte-vocab model; for a 32K-vocab
//!   checkpoint without a tokenizer file, use the `prompt_ids`
//!   extension field (array of token ids, accepted by both
//!   completion endpoints; on the chat endpoint it takes precedence
//!   over `messages`) and read the `token_ids` extension field in
//!   each choice. Decoded `content` / `text` is a lossy UTF-8
//!   rendering of the generated ids either way.
//! * **Chat template**: none. Messages are concatenated naively as
//!   `"{role}: {content}\n"` lines plus a trailing `"assistant:"`.
//!   There are no special tokens, no system-prompt handling, and no
//!   tool/function calling.
//! * **Defaults**: omitted `temperature` means greedy (0.0), not
//!   OpenAI's 1.0 — deterministic output is the safer default for a
//!   local research model. `max_tokens` is clamped to the configured
//!   `default_max_tokens` cap. `n != 1` is rejected with 400;
//!   unknown fields are ignored.
//! * **Extensions**: `prompt_ids`, `token_ids`, `speculative`,
//!   `draft_len`, `eos`, and a top-level `morel` object with
//!   prefill/decode timings and speculative-draft counters.
//!
//! # Concurrency & safety boundaries
//!
//! * Binds `127.0.0.1` by default and has **no authentication**.
//!   Binding a non-loopback host exposes an unauthenticated
//!   generation endpoint; that is an explicit operator decision
//!   (the CLI warns). Put a reverse proxy with auth in front for
//!   anything beyond localhost.
//! * A fixed worker pool handles connections, so `/health` and
//!   `/metrics` stay responsive during generation. Generation itself
//!   is serialized behind a `Mutex<Engine>`: `Engine::generate`
//!   takes `&self`, but whether concurrent sessions are safe/fast is
//!   the engine layer's contract to make, and one sequence at a time
//!   is also what the CPU bandwidth budget assumes. Concurrent
//!   completion requests queue on the mutex (bounded by the
//!   connection cap; excess connections get `503`).
//! * Request bodies are capped (`max_body_bytes`, default 1 MiB);
//!   an over-cap `Content-Length` is rejected `413` before the body
//!   is read. Headers are capped at 16 KiB. Chunked transfer
//!   encoding is not accepted (400). Sockets carry read/write
//!   timeouts (`request_timeout_ms`) so stalled clients cannot pin
//!   workers. Malformed JSON/requests get `400`, never a crash:
//!   connection handling and generation run under `catch_unwind`.
//! * One request per connection (`Connection: close`); no
//!   keep-alive, no TLS, no HTTP/2. This is a local inference
//!   endpoint, not a public web server.
//!
//! # Lifecycle
//!
//! [`start`] binds and spawns the accept loop + workers, returning a
//! [`ServerHandle`] with the bound address and a
//! [`shutdown`](ServerHandle::shutdown) that stops accepting, drains
//! in-flight connections (bounded by socket timeouts and any
//! in-progress generation), and joins every thread. [`serve`] is
//! the blocking form for the CLI.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use morel_flow::inference::{ByteTokenizer, SamplerConfig, Tokenizer};
use morel_flow::{Error, Result};

use crate::bpe::BpeTokenizer;
use crate::config::InferConfig;
use crate::{Engine, GenerateOptions};

/// Worker threads handling connections. Generation serializes on the
/// engine mutex anyway; the pool exists so health/metrics and queued
/// requests are handled while one generation runs.
const WORKERS: usize = 8;
/// Hard cap on simultaneous connections (queued + active). Beyond
/// this, new connections get an immediate `503`.
const MAX_CONNECTIONS: usize = 64;
/// Request header block cap.
const MAX_HEADER_BYTES: usize = 16 * 1024;
/// Model id reported by `/v1/models` and echoed when a request does
/// not name one.
pub const MODEL_ID: &str = "morel-flash";

// ---------------------------------------------------------------------------
// Minimal JSON (parser + serializer). Objects keep insertion order.
// ---------------------------------------------------------------------------

mod json {
    /// A JSON value. Numbers are `f64`; token ids / counts in this
    /// API are far below 2^53, so integer fidelity is not a concern.
    #[derive(Clone, Debug, PartialEq)]
    pub enum Json {
        Null,
        Bool(bool),
        Num(f64),
        Str(String),
        Arr(Vec<Json>),
        Obj(Vec<(String, Json)>),
    }

    impl Json {
        pub fn get(&self, key: &str) -> Option<&Json> {
            match self {
                Json::Obj(pairs) => pairs.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
                _ => None,
            }
        }
        pub fn as_str(&self) -> Option<&str> {
            match self {
                Json::Str(s) => Some(s),
                _ => None,
            }
        }
        pub fn as_arr(&self) -> Option<&[Json]> {
            match self {
                Json::Arr(a) => Some(a),
                _ => None,
            }
        }
        pub fn as_f64(&self) -> Option<f64> {
            match self {
                Json::Num(n) => Some(*n),
                _ => None,
            }
        }
        pub fn as_bool(&self) -> Option<bool> {
            match self {
                Json::Bool(b) => Some(*b),
                _ => None,
            }
        }
        /// Integer view: `Some` only for finite, integral, in-range
        /// numbers (so `1.5` as a token id is rejected, not floored).
        pub fn as_i64(&self) -> Option<i64> {
            let n = self.as_f64()?;
            if n.is_finite() && n.fract() == 0.0 && n.abs() <= 9.0e15 {
                Some(n as i64)
            } else {
                None
            }
        }

        pub fn to_string(&self) -> String {
            let mut out = String::new();
            self.write(&mut out);
            out
        }

        fn write(&self, out: &mut String) {
            match self {
                Json::Null => out.push_str("null"),
                Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
                Json::Num(n) => {
                    if !n.is_finite() {
                        out.push_str("null");
                    } else if n.fract() == 0.0 && n.abs() <= 9.0e15 {
                        out.push_str(&format!("{}", *n as i64));
                    } else {
                        out.push_str(&format!("{n}"));
                    }
                }
                Json::Str(s) => write_escaped(s, out),
                Json::Arr(items) => {
                    out.push('[');
                    for (i, item) in items.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        item.write(out);
                    }
                    out.push(']');
                }
                Json::Obj(pairs) => {
                    out.push('{');
                    for (i, (k, v)) in pairs.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        write_escaped(k, out);
                        out.push(':');
                        v.write(out);
                    }
                    out.push('}');
                }
            }
        }
    }

    fn write_escaped(s: &str, out: &mut String) {
        out.push('"');
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{08}' => out.push_str("\\b"),
                '\u{0c}' => out.push_str("\\f"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
    }

    /// Parse a complete JSON document. Errors are plain messages
    /// with a byte offset; the caller wraps them in a 400.
    pub fn parse(text: &str) -> std::result::Result<Json, String> {
        let bytes = text.as_bytes();
        let mut p = Parser { bytes, pos: 0 };
        p.skip_ws();
        let value = p.value(0)?;
        p.skip_ws();
        if p.pos != bytes.len() {
            return Err(format!("trailing data at byte {}", p.pos));
        }
        Ok(value)
    }

    const MAX_DEPTH: usize = 128;

    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }
        fn skip_ws(&mut self) {
            while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
                self.pos += 1;
            }
        }
        fn expect(&mut self, b: u8) -> std::result::Result<(), String> {
            if self.peek() == Some(b) {
                self.pos += 1;
                Ok(())
            } else {
                Err(format!("expected {:?} at byte {}", b as char, self.pos))
            }
        }
        fn literal(&mut self, lit: &str) -> std::result::Result<(), String> {
            if self.bytes[self.pos..].starts_with(lit.as_bytes()) {
                self.pos += lit.len();
                Ok(())
            } else {
                Err(format!("invalid literal at byte {}", self.pos))
            }
        }

        fn value(&mut self, depth: usize) -> std::result::Result<Json, String> {
            if depth > MAX_DEPTH {
                return Err("JSON nested too deeply".to_string());
            }
            match self.peek() {
                Some(b'{') => self.object(depth),
                Some(b'[') => self.array(depth),
                Some(b'"') => Ok(Json::Str(self.string()?)),
                Some(b't') => {
                    self.literal("true")?;
                    Ok(Json::Bool(true))
                }
                Some(b'f') => {
                    self.literal("false")?;
                    Ok(Json::Bool(false))
                }
                Some(b'n') => {
                    self.literal("null")?;
                    Ok(Json::Null)
                }
                Some(b'-' | b'0'..=b'9') => self.number(),
                _ => Err(format!("unexpected input at byte {}", self.pos)),
            }
        }

        fn object(&mut self, depth: usize) -> std::result::Result<Json, String> {
            self.expect(b'{')?;
            let mut pairs = Vec::new();
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(Json::Obj(pairs));
            }
            loop {
                self.skip_ws();
                let key = self.string()?;
                self.skip_ws();
                self.expect(b':')?;
                self.skip_ws();
                let val = self.value(depth + 1)?;
                pairs.push((key, val));
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(Json::Obj(pairs));
                    }
                    _ => return Err(format!("expected ',' or '}}' at byte {}", self.pos)),
                }
            }
        }

        fn array(&mut self, depth: usize) -> std::result::Result<Json, String> {
            self.expect(b'[')?;
            let mut items = Vec::new();
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(Json::Arr(items));
            }
            loop {
                self.skip_ws();
                items.push(self.value(depth + 1)?);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(Json::Arr(items));
                    }
                    _ => return Err(format!("expected ',' or ']' at byte {}", self.pos)),
                }
            }
        }

        fn string(&mut self) -> std::result::Result<String, String> {
            self.expect(b'"')?;
            let mut out = String::new();
            loop {
                let b = self
                    .peek()
                    .ok_or_else(|| "unterminated string".to_string())?;
                match b {
                    b'"' => {
                        self.pos += 1;
                        return Ok(out);
                    }
                    b'\\' => {
                        self.pos += 1;
                        let esc = self
                            .peek()
                            .ok_or_else(|| "unterminated escape".to_string())?;
                        self.pos += 1;
                        match esc {
                            b'"' => out.push('"'),
                            b'\\' => out.push('\\'),
                            b'/' => out.push('/'),
                            b'b' => out.push('\u{08}'),
                            b'f' => out.push('\u{0c}'),
                            b'n' => out.push('\n'),
                            b'r' => out.push('\r'),
                            b't' => out.push('\t'),
                            b'u' => {
                                let cp = self.hex4()?;
                                if (0xD800..0xDC00).contains(&cp) {
                                    // High surrogate: a low one must follow.
                                    if self.peek() == Some(b'\\')
                                        && self.bytes.get(self.pos + 1) == Some(&b'u')
                                    {
                                        self.pos += 2;
                                        let lo = self.hex4()?;
                                        if (0xDC00..0xE000).contains(&lo) {
                                            let c = 0x10000
                                                + ((cp - 0xD800) << 10)
                                                + (lo - 0xDC00);
                                            out.push(
                                                char::from_u32(c).unwrap_or('\u{FFFD}'),
                                            );
                                        } else {
                                            return Err(
                                                "invalid low surrogate".to_string()
                                            );
                                        }
                                    } else {
                                        return Err(
                                            "unpaired high surrogate".to_string()
                                        );
                                    }
                                } else if (0xDC00..0xE000).contains(&cp) {
                                    return Err("unpaired low surrogate".to_string());
                                } else {
                                    out.push(
                                        char::from_u32(cp).unwrap_or('\u{FFFD}'),
                                    );
                                }
                            }
                            _ => {
                                return Err(format!(
                                    "invalid escape at byte {}",
                                    self.pos - 1
                                ))
                            }
                        }
                    }
                    0x00..=0x1F => {
                        return Err(format!(
                            "control character in string at byte {}",
                            self.pos
                        ))
                    }
                    _ => {
                        // Copy one UTF-8 scalar verbatim. The input is
                        // a &str, so sequences are already valid; the
                        // length comes from the lead byte.
                        let len = if b < 0x80 {
                            1
                        } else if b >> 5 == 0b110 {
                            2
                        } else if b >> 4 == 0b1110 {
                            3
                        } else {
                            4
                        };
                        let end = (self.pos + len).min(self.bytes.len());
                        match std::str::from_utf8(&self.bytes[self.pos..end]) {
                            Ok(s) => out.push_str(s),
                            Err(_) => {
                                return Err(format!(
                                    "invalid UTF-8 in string at byte {}",
                                    self.pos
                                ))
                            }
                        }
                        self.pos = end;
                    }
                }
            }
        }

        fn hex4(&mut self) -> std::result::Result<u32, String> {
            let mut v: u32 = 0;
            for _ in 0..4 {
                let b = self
                    .peek()
                    .ok_or_else(|| "truncated \\u escape".to_string())?;
                let digit = (b as char)
                    .to_digit(16)
                    .ok_or_else(|| format!("bad hex digit at byte {}", self.pos))?;
                v = (v << 4) | digit;
                self.pos += 1;
            }
            Ok(v)
        }

        fn number(&mut self) -> std::result::Result<Json, String> {
            let start = self.pos;
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            // Integer part: 0 | [1-9][0-9]*
            match self.peek() {
                Some(b'0') => self.pos += 1,
                Some(b'1'..=b'9') => {
                    while matches!(self.peek(), Some(b'0'..=b'9')) {
                        self.pos += 1;
                    }
                }
                _ => return Err(format!("invalid number at byte {start}")),
            }
            if self.peek() == Some(b'.') {
                self.pos += 1;
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("invalid fraction at byte {}", self.pos));
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                self.pos += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("invalid exponent at byte {}", self.pos));
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            let text = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| "invalid number".to_string())?;
            text.parse::<f64>()
                .map(Json::Num)
                .map_err(|_| format!("invalid number {text:?}"))
        }
    }
}

use json::Json;

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Metrics {
    requests_total: AtomicU64,
    errors_total: AtomicU64,
    completions_total: AtomicU64,
    prompt_tokens_total: AtomicU64,
    generated_tokens_total: AtomicU64,
    proposed_draft_total: AtomicU64,
    accepted_draft_total: AtomicU64,
    latency_us_total: AtomicU64,
    latency_count: AtomicU64,
    last_latency_us: AtomicU64,
    active_connections: AtomicUsize,
}

impl Metrics {
    fn record_completion(
        &self,
        prompt_tokens: usize,
        generated_tokens: usize,
        proposed: usize,
        accepted: usize,
        latency: Duration,
    ) {
        self.completions_total.fetch_add(1, Ordering::Relaxed);
        self.prompt_tokens_total
            .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
        self.generated_tokens_total
            .fetch_add(generated_tokens as u64, Ordering::Relaxed);
        self.proposed_draft_total
            .fetch_add(proposed as u64, Ordering::Relaxed);
        self.accepted_draft_total
            .fetch_add(accepted as u64, Ordering::Relaxed);
        let us = latency.as_micros() as u64;
        self.latency_us_total.fetch_add(us, Ordering::Relaxed);
        self.latency_count.fetch_add(1, Ordering::Relaxed);
        self.last_latency_us.store(us, Ordering::Relaxed);
    }

    fn to_json(&self, uptime: Duration, memory_bytes: usize) -> Json {
        let proposed = self.proposed_draft_total.load(Ordering::Relaxed);
        let accepted = self.accepted_draft_total.load(Ordering::Relaxed);
        let latency_count = self.latency_count.load(Ordering::Relaxed);
        let avg_latency_ms = if latency_count > 0 {
            self.latency_us_total.load(Ordering::Relaxed) as f64 / latency_count as f64 / 1000.0
        } else {
            0.0
        };
        Json::Obj(vec![
            ("uptime_s".into(), Json::Num(uptime.as_secs_f64())),
            (
                "requests_total".into(),
                Json::Num(self.requests_total.load(Ordering::Relaxed) as f64),
            ),
            (
                "errors_total".into(),
                Json::Num(self.errors_total.load(Ordering::Relaxed) as f64),
            ),
            (
                "completions_total".into(),
                Json::Num(self.completions_total.load(Ordering::Relaxed) as f64),
            ),
            (
                "prompt_tokens_total".into(),
                Json::Num(self.prompt_tokens_total.load(Ordering::Relaxed) as f64),
            ),
            (
                "generated_tokens_total".into(),
                Json::Num(self.generated_tokens_total.load(Ordering::Relaxed) as f64),
            ),
            (
                "proposed_draft_tokens_total".into(),
                Json::Num(proposed as f64),
            ),
            (
                "accepted_draft_tokens_total".into(),
                Json::Num(accepted as f64),
            ),
            (
                "speculative_acceptance_rate".into(),
                if proposed > 0 {
                    Json::Num(accepted as f64 / proposed as f64)
                } else {
                    Json::Null
                },
            ),
            ("avg_completion_latency_ms".into(), Json::Num(avg_latency_ms)),
            (
                "last_completion_latency_ms".into(),
                Json::Num(self.last_latency_us.load(Ordering::Relaxed) as f64 / 1000.0),
            ),
            (
                "active_connections".into(),
                Json::Num(self.active_connections.load(Ordering::Relaxed) as f64),
            ),
            ("engine_memory_bytes".into(), Json::Num(memory_bytes as f64)),
        ])
    }
}

// ---------------------------------------------------------------------------
// Server lifecycle
// ---------------------------------------------------------------------------

struct Shared {
    engine: Mutex<Engine>,
    /// SporePiece BPE tokenizer for the text path; `None` falls
    /// back to the byte tokenizer (see module docs).
    tokenizer: Option<Arc<BpeTokenizer>>,
    cfg: InferConfig,
    metrics: Metrics,
    started: Instant,
    next_id: AtomicU64,
}

/// A running server. Dropping the handle signals shutdown but does
/// not join threads; call [`shutdown`](ServerHandle::shutdown) for a
/// clean, joined stop.
pub struct ServerHandle {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    accept_thread: Option<std::thread::JoinHandle<()>>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl ServerHandle {
    /// The address actually bound (resolves `port = 0`).
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Stop accepting, let in-flight connections finish (bounded by
    /// socket timeouts and any running generation), and join all
    /// server threads.
    pub fn shutdown(mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(t) = self.accept_thread.take() {
            let _ = t.join();
        }
        // The accept thread owned the only channel sender; with it
        // gone, workers exit once the queue drains.
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
        morel_flow::log_info!("server", "shutdown complete");
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
    }
}

/// Bind and start serving in background threads (byte-tokenizer
/// text path; see [`start_with_tokenizer`] for SporePiece BPE).
pub fn start(engine: Engine, cfg: &InferConfig) -> Result<ServerHandle> {
    start_with_tokenizer(engine, cfg, None)
}

/// [`start`] with a SporePiece BPE tokenizer for encoding text
/// prompts and decoding generated ids. The tokenizer vocab should
/// match the engine vocab; a mismatch is logged (ids are still
/// range-checked per request).
pub fn start_with_tokenizer(
    engine: Engine,
    cfg: &InferConfig,
    tokenizer: Option<BpeTokenizer>,
) -> Result<ServerHandle> {
    if let Some(tok) = &tokenizer {
        if tok.vocab_size() != engine.config().vocab {
            morel_flow::log_warn!(
                "server",
                "tokenizer vocab does not match engine vocab",
                tokenizer_vocab = tok.vocab_size(),
                engine_vocab = engine.config().vocab
            );
        }
    }
    cfg.validate()?;
    let listener = TcpListener::bind((cfg.host.as_str(), cfg.port)).map_err(|e| {
        Error::Io(format!("binding {}:{}: {e}", cfg.host, cfg.port))
    })?;
    listener
        .set_nonblocking(true)
        .map_err(|e| Error::Io(format!("set_nonblocking: {e}")))?;
    let addr = listener
        .local_addr()
        .map_err(|e| Error::Io(format!("local_addr: {e}")))?;

    let shared = Arc::new(Shared {
        engine: Mutex::new(engine),
        tokenizer: tokenizer.map(Arc::new),
        cfg: cfg.clone(),
        metrics: Metrics::default(),
        started: Instant::now(),
        next_id: AtomicU64::new(1),
    });
    let shutdown = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel::<TcpStream>();
    let rx = Arc::new(Mutex::new(rx));

    let mut workers = Vec::with_capacity(WORKERS);
    for i in 0..WORKERS {
        let shared = Arc::clone(&shared);
        let rx = Arc::clone(&rx);
        let handle = std::thread::Builder::new()
            .name(format!("morel-infer-worker-{i}"))
            .spawn(move || loop {
                let stream = {
                    let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                    guard.recv()
                };
                match stream {
                    Ok(stream) => handle_connection(stream, &shared),
                    Err(_) => break, // sender dropped: shutting down
                }
            })
            .map_err(|e| Error::Io(format!("spawning worker: {e}")))?;
        workers.push(handle);
    }

    let accept_shutdown = Arc::clone(&shutdown);
    let accept_shared = Arc::clone(&shared);
    let accept_thread = std::thread::Builder::new()
        .name("morel-infer-accept".to_string())
        .spawn(move || {
            while !accept_shutdown.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _peer)) => {
                        let active = accept_shared
                            .metrics
                            .active_connections
                            .fetch_add(1, Ordering::Relaxed)
                            + 1;
                        if active > MAX_CONNECTIONS {
                            accept_shared
                                .metrics
                                .active_connections
                                .fetch_sub(1, Ordering::Relaxed);
                            morel_flow::log_warn!(
                                "server",
                                "connection cap reached, rejecting",
                                cap = MAX_CONNECTIONS
                            );
                            reject_busy(stream);
                            continue;
                        }
                        if tx.send(stream).is_err() {
                            break;
                        }
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    Err(e) => {
                        morel_flow::log_warn!("server", "accept failed", error = e);
                        std::thread::sleep(Duration::from_millis(25));
                    }
                }
            }
            // Dropping `tx` here is what lets workers exit.
        })
        .map_err(|e| Error::Io(format!("spawning accept thread: {e}")))?;

    morel_flow::log_info!(
        "server",
        "listening",
        addr = addr,
        workers = WORKERS,
        max_body_bytes = cfg.max_body_bytes
    );
    Ok(ServerHandle {
        addr,
        shutdown,
        accept_thread: Some(accept_thread),
        workers,
    })
}

/// Blocking form for the CLI: start, then park until the process is
/// killed (SIGINT/SIGTERM). There is no signal-handler dependency,
/// so graceful drain on Ctrl-C is a library-level feature via
/// [`ServerHandle::shutdown`], not something `serve` can promise.
pub fn serve(engine: Engine, cfg: &InferConfig) -> Result<()> {
    serve_with_tokenizer(engine, cfg, None)
}

/// Blocking [`start_with_tokenizer`], for the CLI.
pub fn serve_with_tokenizer(
    engine: Engine,
    cfg: &InferConfig,
    tokenizer: Option<BpeTokenizer>,
) -> Result<()> {
    let handle = start_with_tokenizer(engine, cfg, tokenizer)?;
    morel_flow::log_info!(
        "server",
        "serving (Ctrl-C to stop)",
        addr = handle.addr()
    );
    loop {
        std::thread::park_timeout(Duration::from_secs(3600));
    }
}

/// Best-effort immediate 503 for over-cap connections.
fn reject_busy(mut stream: TcpStream) {
    let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
    let body = error_body("server busy: too many connections", "server_error", "busy");
    let _ = write_response(&mut stream, 503, "application/json", body.as_bytes());
    drain_and_close(&mut stream);
}

/// After responding without consuming the request body, half-close
/// and briefly drain so the response is not clobbered by a RST
/// caused by unread receive-buffer data.
fn drain_and_close(stream: &mut TcpStream) {
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
    let mut buf = [0u8; 4096];
    let mut drained = 0usize;
    while drained < 256 * 1024 {
        match stream.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => drained += n,
        }
    }
}

// ---------------------------------------------------------------------------
// HTTP layer
// ---------------------------------------------------------------------------

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

/// An error that maps directly onto an HTTP response.
struct HttpError {
    status: u16,
    message: String,
    /// True when the request body was not consumed and the
    /// connection needs a drain before close.
    unread_body: bool,
}

impl HttpError {
    fn new(status: u16, message: impl Into<String>) -> Self {
        HttpError {
            status,
            message: message.into(),
            unread_body: false,
        }
    }
    fn bad_request(message: impl Into<String>) -> Self {
        Self::new(400, message)
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}

fn error_body(message: &str, kind: &str, code: &str) -> String {
    Json::Obj(vec![(
        "error".into(),
        Json::Obj(vec![
            ("message".into(), Json::Str(message.to_string())),
            ("type".into(), Json::Str(kind.to_string())),
            ("code".into(), Json::Str(code.to_string())),
        ]),
    )])
    .to_string()
}

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} {}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n",
        reason(status),
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn write_json(stream: &mut TcpStream, status: u16, value: &Json) -> std::io::Result<()> {
    write_response(stream, status, "application/json", value.to_string().as_bytes())
}

fn write_error(stream: &mut TcpStream, err: &HttpError) {
    let (kind, code) = match err.status {
        400 | 404 | 405 | 413 | 431 => ("invalid_request_error", "invalid_request"),
        503 => ("server_error", "busy"),
        _ => ("server_error", "internal_error"),
    };
    let body = error_body(&err.message, kind, code);
    let _ = write_response(stream, err.status, "application/json", body.as_bytes());
    if err.unread_body {
        drain_and_close(stream);
    }
}

/// Read and parse one HTTP request. Every failure is an
/// [`HttpError`] the caller turns into a response; a client that
/// simply goes away yields a 400 that will fail to write, which is
/// fine.
fn read_request(stream: &mut TcpStream, cfg: &InferConfig) -> std::result::Result<Request, HttpError> {
    // --- header block ---
    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos + 4;
        }
        if let Some(pos) = find_subslice(&buf, b"\n\n") {
            break pos + 2;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err(HttpError {
                status: 431,
                message: "request headers too large".into(),
                unread_body: true,
            });
        }
        match stream.read(&mut chunk) {
            Ok(0) => {
                return Err(HttpError::bad_request(
                    "connection closed before request completed",
                ))
            }
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) => {
                return Err(HttpError::bad_request(format!(
                    "reading request: {e}"
                )))
            }
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.lines();
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_ascii_uppercase();
    let raw_path = parts.next().unwrap_or("");
    let version = parts.next().unwrap_or("");
    if method.is_empty() || raw_path.is_empty() || !version.starts_with("HTTP/") {
        return Err(HttpError {
            status: 400,
            message: format!("malformed request line: {request_line:?}"),
            unread_body: true,
        });
    }
    // Query strings carry nothing this API uses.
    let path = raw_path.split('?').next().unwrap_or("/").to_string();

    let mut content_length: Option<usize> = None;
    let mut expect_continue = false;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue; // tolerate junk header lines
        };
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim();
        match name.as_str() {
            "content-length" => {
                content_length = Some(value.parse::<usize>().map_err(|_| {
                    HttpError::bad_request(format!("invalid Content-Length: {value:?}"))
                })?);
            }
            "transfer-encoding" => {
                if value.to_ascii_lowercase().contains("chunked") {
                    return Err(HttpError {
                        status: 400,
                        message: "chunked transfer encoding is not supported; \
                                  send Content-Length"
                            .into(),
                        unread_body: true,
                    });
                }
            }
            "expect" => {
                expect_continue = value.eq_ignore_ascii_case("100-continue");
            }
            _ => {}
        }
    }

    let body_len = content_length.unwrap_or(0);
    if body_len > cfg.max_body_bytes {
        return Err(HttpError {
            status: 413,
            message: format!(
                "request body of {body_len} bytes exceeds limit of {} bytes",
                cfg.max_body_bytes
            ),
            unread_body: true,
        });
    }
    if expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    // --- body ---
    let mut body: Vec<u8> = buf.split_off(header_end);
    body.truncate(body_len.min(body.len()));
    while body.len() < body_len {
        let want = (body_len - body.len()).min(chunk.len());
        match stream.read(&mut chunk[..want]) {
            Ok(0) => {
                return Err(HttpError::bad_request(
                    "connection closed mid-body",
                ))
            }
            Ok(n) => body.extend_from_slice(&chunk[..n]),
            Err(e) => {
                return Err(HttpError::bad_request(format!(
                    "reading request body: {e}"
                )))
            }
        }
    }
    Ok(Request { method, path, body })
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|w| w == needle)
}

fn handle_connection(mut stream: TcpStream, shared: &Shared) {
    // Decrement the connection counter on every exit path.
    struct ConnGuard<'a>(&'a Metrics);
    impl Drop for ConnGuard<'_> {
        fn drop(&mut self) {
            self.0.active_connections.fetch_sub(1, Ordering::Relaxed);
        }
    }
    let _guard = ConnGuard(&shared.metrics);
    let started = Instant::now();
    shared.metrics.requests_total.fetch_add(1, Ordering::Relaxed);

    let timeout = Duration::from_millis(shared.cfg.request_timeout_ms);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let _ = stream.set_nodelay(true);

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        dispatch(&mut stream, shared)
    }));
    let (status, label) = match result {
        Ok(Ok((status, label))) => (status, label),
        Ok(Err(err)) => {
            shared.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
            morel_flow::log_warn!(
                "server",
                "request failed",
                status = err.status,
                message = err.message
            );
            let status = err.status;
            write_error(&mut stream, &err);
            (status, "error")
        }
        Err(_) => {
            shared.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
            morel_flow::log_error!("server", "handler panicked; returning 500");
            let err = HttpError::new(500, "internal error");
            write_error(&mut stream, &err);
            (500, "panic")
        }
    };
    morel_flow::log_debug!(
        "server",
        "request done",
        route = label,
        status = status,
        ms = started.elapsed().as_secs_f64() * 1e3
    );
    let _ = stream.shutdown(std::net::Shutdown::Both);
}

/// Route one parsed request. Returns (status, route label) on
/// success; errors are turned into responses by the caller.
fn dispatch(
    stream: &mut TcpStream,
    shared: &Shared,
) -> std::result::Result<(u16, &'static str), HttpError> {
    let req = read_request(stream, &shared.cfg)?;
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let memory = lock_engine(shared).memory_bytes();
            let body = Json::Obj(vec![
                ("status".into(), Json::Str("ok".into())),
                ("model".into(), Json::Str(MODEL_ID.into())),
                ("engine_memory_bytes".into(), Json::Num(memory as f64)),
                (
                    "uptime_s".into(),
                    Json::Num(shared.started.elapsed().as_secs_f64()),
                ),
            ]);
            write_json(stream, 200, &body).map_err(io_err)?;
            Ok((200, "health"))
        }
        ("GET", "/metrics") => {
            let memory = lock_engine(shared).memory_bytes();
            let body = shared
                .metrics
                .to_json(shared.started.elapsed(), memory);
            write_json(stream, 200, &body).map_err(io_err)?;
            Ok((200, "metrics"))
        }
        ("GET", "/v1/models") => {
            let body = Json::Obj(vec![
                ("object".into(), Json::Str("list".into())),
                (
                    "data".into(),
                    Json::Arr(vec![Json::Obj(vec![
                        ("id".into(), Json::Str(MODEL_ID.into())),
                        ("object".into(), Json::Str("model".into())),
                        ("created".into(), Json::Num(unix_now() as f64)),
                        ("owned_by".into(), Json::Str("morel-ai".into())),
                    ])]),
                ),
            ]);
            write_json(stream, 200, &body).map_err(io_err)?;
            Ok((200, "models"))
        }
        ("POST", "/v1/completions") => {
            completion(stream, shared, &req.body, false)?;
            Ok((200, "completions"))
        }
        ("POST", "/v1/chat/completions") => {
            completion(stream, shared, &req.body, true)?;
            Ok((200, "chat_completions"))
        }
        (_, "/health" | "/metrics" | "/v1/models" | "/v1/completions" | "/v1/chat/completions") => {
            Err(HttpError::new(
                405,
                format!("method {} not allowed on {}", req.method, req.path),
            ))
        }
        _ => Err(HttpError::new(
            404,
            format!("no such route: {} {}", req.method, req.path),
        )),
    }
}

fn io_err(e: std::io::Error) -> HttpError {
    HttpError::new(500, format!("writing response: {e}"))
}

fn lock_engine(shared: &Shared) -> std::sync::MutexGuard<'_, Engine> {
    // A poisoned mutex means a previous generation panicked; the
    // engine state after a panic is not trustworthy in general, but
    // refusing all future requests is worse for a local server, and
    // generate() is itself catch_unwind-wrapped. Recover and go on.
    shared.engine.lock().unwrap_or_else(|e| e.into_inner())
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Completion endpoints
// ---------------------------------------------------------------------------

struct GenRequest {
    prompt_ids: Vec<usize>,
    max_tokens: usize,
    sampler: SamplerConfig,
    stream: bool,
    include_usage: bool,
    speculative: bool,
    draft_len: usize,
    model: String,
}

fn parse_gen_request(
    body: &[u8],
    cfg: &InferConfig,
    chat: bool,
    tokenizer: Option<&BpeTokenizer>,
) -> std::result::Result<GenRequest, HttpError> {
    let text = std::str::from_utf8(body)
        .map_err(|_| HttpError::bad_request("request body is not valid UTF-8"))?;
    let root = json::parse(text)
        .map_err(|e| HttpError::bad_request(format!("invalid JSON: {e}")))?;
    if !matches!(root, Json::Obj(_)) {
        return Err(HttpError::bad_request("request body must be a JSON object"));
    }

    if let Some(n) = root.get("n") {
        if n.as_i64() != Some(1) {
            return Err(HttpError::bad_request(
                "n != 1 is not supported (single sequence only)",
            ));
        }
    }

    // --- prompt ---
    let prompt_ids = if let Some(ids) = root.get("prompt_ids") {
        parse_id_array(ids)?
    } else if chat {
        let messages = root
            .get("messages")
            .and_then(|m| m.as_arr())
            .ok_or_else(|| {
                HttpError::bad_request(
                    "chat completion requires a `messages` array (or `prompt_ids`)",
                )
            })?;
        if messages.is_empty() {
            return Err(HttpError::bad_request("`messages` must not be empty"));
        }
        let mut text = String::new();
        for msg in messages {
            let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("user");
            let content = message_content(msg)?;
            text.push_str(role);
            text.push_str(": ");
            text.push_str(&content);
            text.push('\n');
        }
        text.push_str("assistant:");
        encode_text(&text, tokenizer)?
    } else {
        match root.get("prompt") {
            Some(Json::Str(s)) => encode_text(s, tokenizer)?,
            Some(Json::Arr(_)) => parse_id_array(root.get("prompt").unwrap())?,
            _ => {
                return Err(HttpError::bad_request(
                    "completion requires a `prompt` string (or `prompt_ids`)",
                ))
            }
        }
    };
    if prompt_ids.is_empty() {
        return Err(HttpError::bad_request("prompt must not be empty"));
    }

    // --- sampling ---
    let temperature = opt_f64(&root, "temperature")?.unwrap_or(0.0);
    if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
        return Err(HttpError::bad_request(
            "temperature must be a number in [0, 2]",
        ));
    }
    let top_k = opt_usize(&root, "top_k")?.unwrap_or(0);
    let top_p = opt_f64(&root, "top_p")?.unwrap_or(1.0);
    if !top_p.is_finite() || !(0.0 < top_p && top_p <= 1.0) {
        return Err(HttpError::bad_request("top_p must be a number in (0, 1]"));
    }
    let seed = match root.get("seed") {
        Some(v) => v
            .as_i64()
            .filter(|s| *s >= 0)
            .ok_or_else(|| HttpError::bad_request("seed must be a non-negative integer"))?
            as u64,
        None => 0,
    };
    let eos = opt_usize(&root, "eos")?;
    let sampler = SamplerConfig {
        temperature: temperature as f32,
        top_k,
        top_p: top_p as f32,
        repetition_penalty: None,
        eos,
        seed,
    };

    // --- limits / streaming ---
    let requested_max = opt_usize(&root, "max_tokens")?
        .or(opt_usize(&root, "max_completion_tokens")?)
        .unwrap_or(cfg.default_max_tokens);
    if requested_max == 0 {
        return Err(HttpError::bad_request("max_tokens must be > 0"));
    }
    let max_tokens = requested_max.min(cfg.default_max_tokens);
    let stream = root
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let include_usage = root
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let speculative = root
        .get("speculative")
        .and_then(|v| v.as_bool())
        .unwrap_or(cfg.speculative);
    let draft_len = opt_usize(&root, "draft_len")?.unwrap_or(cfg.draft_len);
    if speculative && draft_len == 0 {
        return Err(HttpError::bad_request(
            "draft_len must be > 0 when speculative is on",
        ));
    }
    let model = root
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or(MODEL_ID)
        .to_string();

    Ok(GenRequest {
        prompt_ids,
        max_tokens,
        sampler,
        stream,
        include_usage,
        speculative,
        draft_len,
        model,
    })
}

fn message_content(msg: &Json) -> std::result::Result<String, HttpError> {
    match msg.get("content") {
        Some(Json::Str(s)) => Ok(s.clone()),
        Some(Json::Arr(parts)) => {
            let mut out = String::new();
            for part in parts {
                match part.get("type").and_then(|t| t.as_str()) {
                    Some("text") => {
                        if let Some(t) = part.get("text").and_then(|t| t.as_str()) {
                            out.push_str(t);
                        }
                    }
                    _ => {
                        return Err(HttpError::bad_request(
                            "only text content parts are supported",
                        ))
                    }
                }
            }
            Ok(out)
        }
        _ => Err(HttpError::bad_request(
            "each message requires string `content`",
        )),
    }
}

fn encode_text(
    text: &str,
    tokenizer: Option<&BpeTokenizer>,
) -> std::result::Result<Vec<usize>, HttpError> {
    // SporePiece BPE when supplied, byte tokenizer otherwise
    // (see module docs).
    match tokenizer {
        Some(tok) => tok.encode(text),
        None => ByteTokenizer.encode(text),
    }
    .map_err(|e| HttpError::bad_request(format!("encoding prompt: {e}")))
}

/// Lossy one-shot decode through the configured tokenizer.
fn decode_text(ids: &[usize], tokenizer: Option<&BpeTokenizer>) -> String {
    match tokenizer {
        Some(tok) => tok.decode_lossy(ids, true),
        None => decode_lossy(ids),
    }
}

fn parse_id_array(value: &Json) -> std::result::Result<Vec<usize>, HttpError> {
    let arr = value
        .as_arr()
        .ok_or_else(|| HttpError::bad_request("prompt_ids must be an array of integers"))?;
    let mut ids = Vec::with_capacity(arr.len());
    for item in arr {
        let id = item
            .as_i64()
            .filter(|i| *i >= 0)
            .ok_or_else(|| {
                HttpError::bad_request("prompt_ids entries must be non-negative integers")
            })?;
        ids.push(id as usize);
    }
    Ok(ids)
}

fn opt_f64(root: &Json, key: &str) -> std::result::Result<Option<f64>, HttpError> {
    match root.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| HttpError::bad_request(format!("{key} must be a number"))),
    }
}

fn opt_usize(root: &Json, key: &str) -> std::result::Result<Option<usize>, HttpError> {
    match root.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => v
            .as_i64()
            .filter(|i| *i >= 0)
            .map(|i| Some(i as usize))
            .ok_or_else(|| {
                HttpError::bad_request(format!("{key} must be a non-negative integer"))
            }),
    }
}

/// Incremental lossy decoder for generated token ids under the byte
/// tokenizer. Bytes accumulate until they form complete UTF-8;
/// invalid bytes and ids > 255 become U+FFFD. `finish` flushes any
/// held-back partial sequence as replacement characters. Public so
/// the CLI streams text exactly the way the server does.
pub struct IncrementalDecoder {
    pending: Vec<u8>,
}

impl IncrementalDecoder {
    pub fn new() -> Self {
        IncrementalDecoder { pending: Vec::new() }
    }

    pub fn push(&mut self, token: usize) -> String {
        if token <= 255 {
            self.pending.push(token as u8);
        } else {
            // Not a byte token (real vocab): no text rendering is
            // available without the BPE tokenizer; mark it.
            self.pending.extend_from_slice("\u{FFFD}".as_bytes());
        }
        self.drain(false)
    }

    pub fn finish(&mut self) -> String {
        self.drain(true)
    }

    fn drain(&mut self, flush: bool) -> String {
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        out.push_str(
                            std::str::from_utf8(&self.pending[..valid])
                                .expect("valid_up_to prefix is valid UTF-8"),
                        );
                        self.pending.drain(..valid);
                        continue;
                    }
                    match e.error_len() {
                        Some(len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..len);
                        }
                        None => {
                            // Incomplete sequence at the tail: hold it
                            // for the next token unless flushing.
                            if flush {
                                out.push('\u{FFFD}');
                                self.pending.clear();
                            }
                            break;
                        }
                    }
                }
            }
        }
        out
    }
}

/// Streaming decoder over whichever tokenizer is configured.
enum StreamDecoder<'a> {
    Byte(IncrementalDecoder),
    Bpe(crate::bpe::BpeIncrementalDecoder<'a>),
}

impl<'a> StreamDecoder<'a> {
    fn new(tokenizer: Option<&'a BpeTokenizer>) -> Self {
        match tokenizer {
            Some(tok) => StreamDecoder::Bpe(tok.incremental_decoder(true)),
            None => StreamDecoder::Byte(IncrementalDecoder::new()),
        }
    }
    fn push(&mut self, token: usize) -> String {
        match self {
            StreamDecoder::Byte(d) => d.push(token),
            StreamDecoder::Bpe(d) => d.push(token),
        }
    }
    fn finish(&mut self) -> String {
        match self {
            StreamDecoder::Byte(d) => d.finish(),
            StreamDecoder::Bpe(d) => d.finish(),
        }
    }
}

/// One-shot lossy decode of a token slice (non-streaming path).
pub fn decode_lossy(ids: &[usize]) -> String {
    let mut dec = IncrementalDecoder::new();
    let mut out = String::new();
    for &id in ids {
        out.push_str(&dec.push(id));
    }
    out.push_str(&dec.finish());
    out
}

fn completion(
    stream: &mut TcpStream,
    shared: &Shared,
    body: &[u8],
    chat: bool,
) -> std::result::Result<(), HttpError> {
    let req = parse_gen_request(body, &shared.cfg, chat, shared.tokenizer.as_deref())?;
    // Reject out-of-vocab ids up front with a precise message (the
    // classic failure is byte-tokenizer text sent to a 32K model, or
    // vice versa); the engine would reject them too, less clearly.
    {
        let vocab = lock_engine(shared).config().vocab;
        if let Some(&bad) = req.prompt_ids.iter().find(|&&id| id >= vocab) {
            return Err(HttpError::bad_request(format!(
                "prompt token id {bad} is out of range for vocab {vocab}"
            )));
        }
    }
    let id_num = shared.next_id.fetch_add(1, Ordering::Relaxed);
    let id = if chat {
        format!("chatcmpl-{id_num}")
    } else {
        format!("cmpl-{id_num}")
    };
    let created = unix_now();
    let opts = GenerateOptions {
        max_new_tokens: req.max_tokens,
        sampler: req.sampler,
        speculative: req.speculative,
        draft_len: req.draft_len,
    };
    let started = Instant::now();

    if req.stream {
        stream_completion(stream, shared, &req, &opts, &id, created, chat, started)
    } else {
        let engine = lock_engine(shared);
        let out = run_generate(&engine, &req.prompt_ids, &opts, &mut |_| true)?;
        drop(engine);
        let stats = &out.stats;
        shared.metrics.record_completion(
            stats.prompt_tokens,
            stats.generated_tokens,
            stats.proposed_draft_tokens,
            stats.accepted_draft_tokens,
            started.elapsed(),
        );
        let text = decode_text(&out.tokens, shared.tokenizer.as_deref());
        let finish = finish_reason(out.tokens.len(), req.max_tokens);
        let choice = if chat {
            Json::Obj(vec![
                ("index".into(), Json::Num(0.0)),
                (
                    "message".into(),
                    Json::Obj(vec![
                        ("role".into(), Json::Str("assistant".into())),
                        ("content".into(), Json::Str(text)),
                    ]),
                ),
                ("finish_reason".into(), Json::Str(finish.into())),
                ("token_ids".into(), id_array(&out.tokens)),
            ])
        } else {
            Json::Obj(vec![
                ("index".into(), Json::Num(0.0)),
                ("text".into(), Json::Str(text)),
                ("finish_reason".into(), Json::Str(finish.into())),
                ("token_ids".into(), id_array(&out.tokens)),
            ])
        };
        let body = Json::Obj(vec![
            ("id".into(), Json::Str(id)),
            (
                "object".into(),
                Json::Str(
                    if chat { "chat.completion" } else { "text_completion" }.into(),
                ),
            ),
            ("created".into(), Json::Num(created as f64)),
            ("model".into(), Json::Str(req.model.clone())),
            ("choices".into(), Json::Arr(vec![choice])),
            ("usage".into(), usage_json(stats.prompt_tokens, stats.generated_tokens)),
            ("morel".into(), morel_stats_json(stats)),
        ]);
        write_json(stream, 200, &body).map_err(io_err)
    }
}

#[allow(clippy::too_many_arguments)]
fn stream_completion(
    stream: &mut TcpStream,
    shared: &Shared,
    req: &GenRequest,
    opts: &GenerateOptions,
    id: &str,
    created: u64,
    chat: bool,
    started: Instant,
) -> std::result::Result<(), HttpError> {
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Cache-Control: no-cache\r\n\
                Connection: close\r\n\
                \r\n";
    stream.write_all(head.as_bytes()).map_err(io_err)?;
    stream.flush().map_err(io_err)?;

    let object = if chat {
        "chat.completion.chunk"
    } else {
        "text_completion"
    };
    let chunk = |choice: Json, usage: Option<Json>| -> String {
        let mut pairs = vec![
            ("id".to_string(), Json::Str(id.to_string())),
            ("object".to_string(), Json::Str(object.into())),
            ("created".to_string(), Json::Num(created as f64)),
            ("model".to_string(), Json::Str(req.model.clone())),
            ("choices".to_string(), Json::Arr(vec![choice])),
        ];
        if let Some(u) = usage {
            pairs.push(("usage".to_string(), u));
        }
        format!("data: {}\n\n", Json::Obj(pairs).to_string())
    };
    let delta_choice = |content: &str, role: bool| -> Json {
        if chat {
            let mut delta = Vec::new();
            if role {
                delta.push(("role".to_string(), Json::Str("assistant".into())));
            }
            delta.push(("content".to_string(), Json::Str(content.to_string())));
            Json::Obj(vec![
                ("index".into(), Json::Num(0.0)),
                ("delta".into(), Json::Obj(delta)),
                ("finish_reason".into(), Json::Null),
            ])
        } else {
            Json::Obj(vec![
                ("index".into(), Json::Num(0.0)),
                ("text".into(), Json::Str(content.to_string())),
                ("finish_reason".into(), Json::Null),
            ])
        }
    };

    // Opening chunk carries the assistant role (chat) like OpenAI.
    let opening = chunk(delta_choice("", true), None);
    if stream.write_all(opening.as_bytes()).is_err() {
        return Ok(()); // client already gone
    }
    let _ = stream.flush();

    let engine = lock_engine(shared);
    let mut decoder = StreamDecoder::new(shared.tokenizer.as_deref());
    let mut generated: Vec<usize> = Vec::new();
    let mut write_failed = false;
    let result = {
        let stream_ref = &mut *stream;
        let chunk_ref = &chunk;
        let delta_ref = &delta_choice;
        let mut on_token = |tok: usize| -> bool {
            generated.push(tok);
            let piece = decoder.push(tok);
            if !piece.is_empty() {
                let frame = chunk_ref(delta_ref(&piece, false), None);
                if stream_ref.write_all(frame.as_bytes()).is_err()
                    || stream_ref.flush().is_err()
                {
                    write_failed = true;
                    return false; // stop generating for a gone client
                }
            }
            true
        };
        run_generate(&engine, &req.prompt_ids, opts, &mut on_token)
    };
    drop(engine);

    match result {
        Ok(out) => {
            let stats = &out.stats;
            shared.metrics.record_completion(
                stats.prompt_tokens,
                stats.generated_tokens,
                stats.proposed_draft_tokens,
                stats.accepted_draft_tokens,
                started.elapsed(),
            );
            if write_failed {
                return Ok(());
            }
            // Flush any held-back partial UTF-8, then the final chunk.
            let tail = decoder.finish();
            if !tail.is_empty() {
                let _ = stream.write_all(chunk(delta_choice(&tail, false), None).as_bytes());
            }
            let finish = finish_reason(generated.len(), req.max_tokens);
            let final_choice = if chat {
                Json::Obj(vec![
                    ("index".into(), Json::Num(0.0)),
                    ("delta".into(), Json::Obj(vec![])),
                    ("finish_reason".into(), Json::Str(finish.into())),
                    ("token_ids".into(), id_array(&generated)),
                ])
            } else {
                Json::Obj(vec![
                    ("index".into(), Json::Num(0.0)),
                    ("text".into(), Json::Str(String::new())),
                    ("finish_reason".into(), Json::Str(finish.into())),
                    ("token_ids".into(), id_array(&generated)),
                ])
            };
            let usage = if req.include_usage {
                Some(usage_json(stats.prompt_tokens, stats.generated_tokens))
            } else {
                None
            };
            let _ = stream.write_all(chunk(final_choice, usage).as_bytes());
            let _ = stream.write_all(b"data: [DONE]\n\n");
            let _ = stream.flush();
            Ok(())
        }
        Err(err) => {
            // Headers are already sent; report in-band as an SSE
            // error event, then close the stream properly.
            shared.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
            let body = error_body(&err.message, "server_error", "generation_failed");
            let _ = stream.write_all(format!("data: {body}\n\n").as_bytes());
            let _ = stream.write_all(b"data: [DONE]\n\n");
            let _ = stream.flush();
            Ok(())
        }
    }
}

/// Run generation under `catch_unwind`, mapping engine errors onto
/// HTTP statuses: invalid arguments (e.g. token id out of vocab) are
/// the caller's fault (400); anything else is a 500.
fn run_generate(
    engine: &Engine,
    prompt_ids: &[usize],
    opts: &GenerateOptions,
    on_token: &mut dyn FnMut(usize) -> bool,
) -> std::result::Result<crate::GenerateOutput, HttpError> {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine.generate(prompt_ids, opts, on_token)
    }));
    match result {
        Ok(Ok(out)) => Ok(out),
        Ok(Err(Error::InvalidArgument(msg))) => {
            Err(HttpError::bad_request(format!("generation rejected: {msg}")))
        }
        Ok(Err(e)) => Err(HttpError::new(500, format!("generation failed: {e}"))),
        Err(_) => {
            morel_flow::log_error!("server", "engine.generate panicked");
            Err(HttpError::new(500, "generation panicked"))
        }
    }
}

fn finish_reason(generated: usize, max_tokens: usize) -> &'static str {
    // Heuristic: hitting the cap exactly is "length"; stopping early
    // means EOS (or a client disconnect, which never reads this).
    if generated >= max_tokens {
        "length"
    } else {
        "stop"
    }
}

fn id_array(ids: &[usize]) -> Json {
    Json::Arr(ids.iter().map(|&i| Json::Num(i as f64)).collect())
}

fn usage_json(prompt_tokens: usize, generated_tokens: usize) -> Json {
    Json::Obj(vec![
        ("prompt_tokens".into(), Json::Num(prompt_tokens as f64)),
        ("completion_tokens".into(), Json::Num(generated_tokens as f64)),
        (
            "total_tokens".into(),
            Json::Num((prompt_tokens + generated_tokens) as f64),
        ),
    ])
}

fn morel_stats_json(stats: &crate::GenerateStats) -> Json {
    Json::Obj(vec![
        ("prefill_ms".into(), Json::Num(stats.prefill_ms)),
        ("decode_ms".into(), Json::Num(stats.decode_ms)),
        (
            "proposed_draft_tokens".into(),
            Json::Num(stats.proposed_draft_tokens as f64),
        ),
        (
            "accepted_draft_tokens".into(),
            Json::Num(stats.accepted_draft_tokens as f64),
        ),
        ("verify_steps".into(), Json::Num(stats.verify_steps as f64)),
    ])
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use morel_flow::models::{MoreLFlash, MoreLFlashConfig};
    use crate::{EngineConfig, QuantConfig};

    fn tiny_engine() -> Engine {
        let cfg = MoreLFlashConfig {
            vocab: 256,
            d: 32,
            layers: 2,
            heads: 4,
            ffn: 64,
            chunk: 4,
            ..MoreLFlashConfig::default()
        };
        let model = MoreLFlash::new(cfg);
        Engine::from_model(
            &model,
            EngineConfig {
                threads: 2,
                quant: QuantConfig {
                    kind: None,
                    group_size: 64,
                    quantize_embedding: true,
                },
                kv_int8: false,
            },
        )
        .expect("tiny engine")
    }

    fn test_cfg() -> InferConfig {
        InferConfig {
            port: 0, // ephemeral
            ..InferConfig::default()
        }
    }

    /// Send a raw request, read the whole response (server closes).
    fn raw(addr: SocketAddr, request: &str) -> (u16, String) {
        let mut stream = TcpStream::connect(addr).expect("connect");
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        let status: u16 = resp
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let body = resp
            .split_once("\r\n\r\n")
            .map(|(_, b)| b.to_string())
            .unwrap_or_default();
        (status, body)
    }

    fn post(addr: SocketAddr, path: &str, body: &str) -> (u16, String) {
        raw(
            addr,
            &format!(
                "POST {path} HTTP/1.1\r\nHost: localhost\r\n\
                 Content-Type: application/json\r\n\
                 Content-Length: {}\r\n\r\n{body}",
                body.len()
            ),
        )
    }

    #[test]
    fn health_metrics_and_models() {
        let server = start(tiny_engine(), &test_cfg()).unwrap();
        let addr = server.addr();

        let (status, body) = raw(addr, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n");
        assert_eq!(status, 200, "{body}");
        let v = json::parse(&body).unwrap();
        assert_eq!(v.get("status").and_then(|s| s.as_str()), Some("ok"));

        let (status, body) = raw(addr, "GET /metrics HTTP/1.1\r\nHost: x\r\n\r\n");
        assert_eq!(status, 200, "{body}");
        let v = json::parse(&body).unwrap();
        assert!(v.get("requests_total").is_some());
        assert!(v.get("speculative_acceptance_rate").is_some());

        let (status, _) = raw(addr, "GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n");
        assert_eq!(status, 200);

        let (status, _) = raw(addr, "GET /nope HTTP/1.1\r\nHost: x\r\n\r\n");
        assert_eq!(status, 404);
        let (status, _) = raw(addr, "DELETE /health HTTP/1.1\r\nHost: x\r\n\r\n");
        assert_eq!(status, 405);

        server.shutdown();
        // After shutdown the listener is gone.
        assert!(TcpStream::connect(addr).is_err());
    }

    #[test]
    fn completions_non_streaming() {
        let server = start(tiny_engine(), &test_cfg()).unwrap();
        let addr = server.addr();

        let (status, body) = post(
            addr,
            "/v1/completions",
            r#"{"model":"morel-flash","prompt":"hi","max_tokens":4,"temperature":0}"#,
        );
        assert_eq!(status, 200, "{body}");
        let v = json::parse(&body).unwrap();
        assert_eq!(
            v.get("object").and_then(|s| s.as_str()),
            Some("text_completion")
        );
        let choice = &v.get("choices").unwrap().as_arr().unwrap()[0];
        assert_eq!(choice.get("token_ids").unwrap().as_arr().unwrap().len(), 4);
        let usage = v.get("usage").unwrap();
        assert_eq!(usage.get("prompt_tokens").unwrap().as_i64(), Some(2));
        assert_eq!(usage.get("completion_tokens").unwrap().as_i64(), Some(4));

        // prompt_ids extension.
        let (status, body) = post(
            addr,
            "/v1/completions",
            r#"{"prompt_ids":[104,105],"max_tokens":2}"#,
        );
        assert_eq!(status, 200, "{body}");

        server.shutdown();
    }

    #[test]
    fn completions_with_bpe_tokenizer() {
        // Tiny synthetic SporePiece-shaped tokenizer: "hello" is a
        // single merged token (id 12), so prompt_tokens proves the
        // BPE path (byte tokenizer would report 5).
        let tokens = [
            "<|endoftext|>", "a", "b", "c", "Ġ", "h", "e", "l", "o", "he", "hel", "hell",
            "hello", "Ġhello", "ab", "abc",
        ];
        let vocab: Vec<String> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| format!("{t:?}:{i}"))
            .collect();
        let doc = format!(
            r#"{{"added_tokens":[{{"id":0,"content":"<|endoftext|>","special":true}}],"normalizer":null,"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"use_regex":true}},"post_processor":null,"model":{{"type":"BPE","unk_token":null,"vocab":{{{}}},"merges":[["h","e"],["he","l"],["hel","l"],["hell","o"],["Ġ","hello"],["a","b"],["ab","c"]]}}}}"#,
            vocab.join(",")
        );
        let tokenizer = BpeTokenizer::from_json_str(&doc).unwrap();
        let server =
            start_with_tokenizer(tiny_engine(), &test_cfg(), Some(tokenizer)).unwrap();
        let addr = server.addr();
        let (status, body) = post(
            addr,
            "/v1/completions",
            r#"{"prompt":"hello","max_tokens":4,"temperature":0}"#,
        );
        assert_eq!(status, 200, "{body}");
        let v = json::parse(&body).unwrap();
        let usage = v.get("usage").unwrap();
        assert_eq!(usage.get("prompt_tokens").unwrap().as_i64(), Some(1));
        server.shutdown();
    }

    #[test]
    fn chat_completions_non_streaming() {
        let server = start(tiny_engine(), &test_cfg()).unwrap();
        let addr = server.addr();
        let (status, body) = post(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":3}"#,
        );
        assert_eq!(status, 200, "{body}");
        let v = json::parse(&body).unwrap();
        assert_eq!(
            v.get("object").and_then(|s| s.as_str()),
            Some("chat.completion")
        );
        let msg = v.get("choices").unwrap().as_arr().unwrap()[0]
            .get("message")
            .unwrap()
            .clone();
        assert_eq!(msg.get("role").and_then(|s| s.as_str()), Some("assistant"));
        assert!(msg.get("content").and_then(|s| s.as_str()).is_some());
        server.shutdown();
    }

    #[test]
    fn streaming_sse() {
        let server = start(tiny_engine(), &test_cfg()).unwrap();
        let addr = server.addr();
        let (status, body) = post(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stream":true,"stream_options":{"include_usage":true}}"#,
        );
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("data: {"), "{body}");
        assert!(body.contains("chat.completion.chunk"), "{body}");
        assert!(body.contains("\"delta\""), "{body}");
        assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
        // Every data frame except [DONE] must be valid JSON.
        for line in body.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                if data != "[DONE]" {
                    json::parse(data).unwrap_or_else(|e| panic!("bad SSE JSON {data}: {e}"));
                }
            }
        }
        server.shutdown();
    }

    #[test]
    fn bad_requests_do_not_kill_server() {
        let server = start(tiny_engine(), &test_cfg()).unwrap();
        let addr = server.addr();

        let (status, body) = post(addr, "/v1/completions", "{not json");
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("\"error\""));

        let (status, _) = post(addr, "/v1/completions", r#"{"max_tokens":4}"#);
        assert_eq!(status, 400); // no prompt

        let (status, _) = post(
            addr,
            "/v1/completions",
            r#"{"prompt":"hi","temperature":9}"#,
        );
        assert_eq!(status, 400);

        let (status, _) = raw(addr, "GARBAGE\r\n\r\n");
        assert_eq!(status, 400);

        // Still alive afterwards.
        let (status, _) = raw(addr, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n");
        assert_eq!(status, 200);
        server.shutdown();
    }

    #[test]
    fn oversized_body_is_413() {
        let mut cfg = test_cfg();
        cfg.max_body_bytes = 64;
        let server = start(tiny_engine(), &cfg).unwrap();
        let addr = server.addr();
        let big = format!(r#"{{"prompt":"{}","max_tokens":1}}"#, "x".repeat(500));
        let (status, body) = post(addr, "/v1/completions", &big);
        assert_eq!(status, 413, "{body}");
        // Server survives and keeps serving.
        let (status, _) = raw(addr, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n");
        assert_eq!(status, 200);
        server.shutdown();
    }

    #[test]
    fn json_roundtrip_and_rejects() {
        let v = json::parse(
            r#"{"a":[1,2.5,-3e2,true,false,null,"x\né😀"],"b":{"c":"d"}}"#,
        )
        .unwrap();
        let text = v.to_string();
        assert_eq!(json::parse(&text).unwrap(), v);
        assert!(json::parse("{").is_err());
        assert!(json::parse("[1,]").is_err());
        assert!(json::parse(r#""\ud800""#).is_err()); // unpaired surrogate
        assert!(json::parse("01").is_err()); // trailing data
        assert!(json::parse(&"[".repeat(500)).is_err()); // depth cap
    }

    #[test]
    fn incremental_decoder_holds_partial_utf8() {
        // "é" = 0xC3 0xA9, split across two tokens.
        let mut dec = IncrementalDecoder::new();
        assert_eq!(dec.push(0xC3), "");
        assert_eq!(dec.push(0xA9), "é");
        assert_eq!(dec.push(0xFF), "\u{FFFD}"); // invalid byte
        assert_eq!(dec.push(300), "\u{FFFD}"); // non-byte token
        assert_eq!(dec.push(0xC3), "");
        assert_eq!(dec.finish(), "\u{FFFD}"); // flushed partial
        assert_eq!(decode_lossy(&[104, 105]), "hi");
    }
}
