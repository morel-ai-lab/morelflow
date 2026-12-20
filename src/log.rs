//! Built-in structured logging for MoreLFlow (zero dependencies).
//!
//! One global logger: a level filter, a text-or-JSON line format, and
//! two sinks (console + optional append-only file) written under one
//! mutex so lines never interleave. Call sites use the crate-root
//! macros, which check the level *before* evaluating any argument, so
//! a filtered-out call costs one atomic load and formats nothing:
//!
//! ```ignore
//! morel_flow::log_info!("train", "step", step = 10, loss = 2.31, tok_s = 18000);
//! morel_flow::log_warn!("train", "step skipped", step = 11);
//! morel_flow::log_error!("rocm", "kernel launch failed", code = 5);
//! ```
//!
//! The first argument is the *target* (a string literal naming the
//! subsystem: `"train"`, `"rocm"`, `"engine"`, ...), the second is the
//! message, and the rest are optional `key = value` fields. Values are
//! rendered with `Display`; pass `format!(...)` when you need specific
//! precision (e.g. `lr = format!("{:.6e}", lr)`).
//!
//! # Configuration
//!
//! Defaults, with no setup at all: level [`Level::Info`], text format,
//! console only. The console sink is **stderr**, so stdout stays clean
//! for program output. Configure programmatically with [`init`] /
//! [`set_level`], or from the environment with [`init_from_env`]:
//!
//! - `MOREL_LOG` — global level and/or per-target filters, comma
//!   separated: `MOREL_LOG=info`, `MOREL_LOG=warn,train=debug`,
//!   `MOREL_LOG=train=debug,rocm=warn`. A bare level sets the global
//!   level; `target=level` overrides it for that target. A filter also
//!   matches sub-targets (`train` matches `train::ckpt` and
//!   `train.ckpt`); the longest matching filter wins. Level names are
//!   case-insensitive (`debug|info|warn|error`, plus `warning`).
//!   Unparseable tokens are ignored. There is no `off` level; use
//!   `error` to go near-silent.
//! - `MOREL_LOG_FORMAT` — `text` (default) or `json`.
//! - `MOREL_LOG_FILE` — path of a file to append every line to, in
//!   addition to the console (dual output). Created if missing.
//!
//! [`init`] reports a file-open failure as `Err` and leaves the
//! previous configuration untouched. [`init_from_env`] cannot fail, so
//! a bad `MOREL_LOG_FILE` prints one warning to stderr and continues
//! console-only. Write failures at log time (full disk, broken pipe)
//! are silently dropped: logging never crashes or blocks the caller
//! beyond the write itself, and never panics.
//!
//! # Formats
//!
//! Timestamps are **UTC**, rendered `2026-12-16T22:59:00.123Z` from
//! `SystemTime` with a hand-written civil-date conversion (no tz
//! database, no dependency). Convert at display time if you need local
//! time; the `Z` suffix makes the zone unambiguous in the file.
//!
//! Text (fields first, message last, level padded to 5 chars):
//!
//! ```text
//! 2026-12-16T22:59:00.123Z INFO  train step=10 loss=2.31 tok_s=18000 step
//! ```
//!
//! A field value that is empty or contains whitespace, `=`, `"` or `\`
//! is double-quoted with `\`/`"`/control escapes. The message is
//! emitted as-is and should be a single line.
//!
//! JSON (one object per line, JSONL-friendly):
//!
//! ```text
//! {"ts":"2026-12-16T22:59:00.123Z","level":"info","target":"train","msg":"step","step":10,"loss":2.31,"tok_s":18000}
//! ```
//!
//! Field values arrive as strings (the macros `Display`-format them);
//! a value that is a strict JSON number (`10`, `2.31`, `6.000000e-4`)
//! or `true`/`false` is emitted raw so numeric fields stay numeric,
//! anything else (`NaN`, `inf`, `01`, free text) becomes a properly
//! escaped JSON string. Field keys named `ts`, `level`, `target` or
//! `msg` would collide with the built-ins and are emitted with a `_`
//! prefix (`_msg`, ...).

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{Error, Result};

/// Log severity, ordered `Debug < Info < Warn < Error`. A record is
/// emitted when its level is `>=` the configured level (globally, or
/// for its target when a target filter matches).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u8)]
pub enum Level {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
}

impl Level {
    /// Lowercase name: `"debug"`, `"info"`, `"warn"`, `"error"`.
    pub fn as_str(&self) -> &'static str {
        match self {
            Level::Debug => "debug",
            Level::Info => "info",
            Level::Warn => "warn",
            Level::Error => "error",
        }
    }

    /// Parse a level name, case-insensitively, ignoring surrounding
    /// whitespace. Accepts `debug|info|warn|warning|error`. Same
    /// behavior as the [`std::str::FromStr`] impl (so `"info".parse()`
    /// also works); the inherent method exists so callers do not need
    /// the trait in scope.
    // Inherent from_str intentionally shadows the trait method with an
    // identical signature; see the doc comment above.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> std::result::Result<Level, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "debug" => Ok(Level::Debug),
            "info" => Ok(Level::Info),
            "warn" | "warning" => Ok(Level::Warn),
            "error" => Ok(Level::Error),
            other => Err(format!(
                "invalid log level {other:?} (expected debug|info|warn|error)"
            )),
        }
    }

    fn from_u8(v: u8) -> Level {
        match v {
            0 => Level::Debug,
            2 => Level::Warn,
            3 => Level::Error,
            _ => Level::Info,
        }
    }
}

impl std::fmt::Display for Level {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Level {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Level, String> {
        Level::from_str(s)
    }
}

// ---------------------------------------------------------------------
// Global state. Level/format/filter-presence are atomics so the hot
// path (a filtered-out macro call) is a single relaxed load; the
// filter list and the file sink sit behind mutexes that are only
// touched when filters exist / a record is actually emitted.
// ---------------------------------------------------------------------

static GLOBAL_LEVEL: AtomicU8 = AtomicU8::new(Level::Info as u8);
static FORMAT_JSON: AtomicBool = AtomicBool::new(false);
static HAS_FILTERS: AtomicBool = AtomicBool::new(false);
static FILTERS: Mutex<Vec<(String, Level)>> = Mutex::new(Vec::new());
static SINK: Mutex<Option<File>> = Mutex::new(None);

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    // A poisoned lock means some thread panicked while logging; the
    // state is still usable and logging must never panic the caller.
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Set the global level. Target filters (if any) still override it
/// for their targets.
pub fn set_level(level: Level) {
    GLOBAL_LEVEL.store(level as u8, Ordering::Relaxed);
}

/// The current global level (target filters not included).
pub fn level() -> Level {
    Level::from_u8(GLOBAL_LEVEL.load(Ordering::Relaxed))
}

/// Whether a record at `level` passes the *global* filter. This is
/// the cheap hot-path check; it does not consider target filters —
/// use [`log_enabled_for`] when the target is known (the macros do).
pub fn log_enabled(level: Level) -> bool {
    level as u8 >= GLOBAL_LEVEL.load(Ordering::Relaxed)
}

/// Whether a record at `level` for `target` would be emitted,
/// honoring per-target filters from `MOREL_LOG`. With no filters
/// configured this is exactly [`log_enabled`] (one atomic load).
pub fn log_enabled_for(level: Level, target: &str) -> bool {
    if !HAS_FILTERS.load(Ordering::Relaxed) {
        return log_enabled(level);
    }
    let filters = lock(&FILTERS);
    let mut best: Option<(usize, Level)> = None;
    for (filter_target, filter_level) in filters.iter() {
        if target_matches(filter_target, target) {
            let len = filter_target.len();
            if best.map_or(true, |(best_len, _)| len >= best_len) {
                best = Some((len, *filter_level));
            }
        }
    }
    match best {
        Some((_, effective)) => level >= effective,
        None => log_enabled(level),
    }
}

/// `filter` matches `target` exactly, or as a `::`/`.`-separated
/// prefix (`train` matches `train::ckpt`, not `trainer`).
fn target_matches(filter: &str, target: &str) -> bool {
    if target == filter {
        return true;
    }
    match target.strip_prefix(filter) {
        Some(rest) => rest.starts_with("::") || rest.starts_with('.'),
        None => false,
    }
}

/// Configure the logger programmatically: global `level`, text or
/// JSON lines, and an optional append-mode log `file` (dual output:
/// console stderr + file; `None` = console only). Clears any target
/// filters set from the environment. The file is opened first, so on
/// `Err` (unwritable path, missing directory, ...) the previous
/// configuration is left completely untouched.
pub fn init(level: Level, format_json: bool, file: Option<&Path>) -> Result<()> {
    let opened = match file {
        Some(path) => Some(open_append(path)?),
        None => None,
    };
    install(level, format_json, Vec::new(), opened);
    Ok(())
}

/// Configure from `MOREL_LOG` / `MOREL_LOG_FORMAT` / `MOREL_LOG_FILE`
/// (see the module docs). Only variables that are set change anything;
/// unset ones leave the current configuration alone. A `MOREL_LOG`
/// with only target filters leaves the global level as-is. A file
/// that cannot be opened prints one warning to stderr and logging
/// continues console-only — this function never fails or panics.
pub fn init_from_env() {
    if let Ok(spec) = std::env::var("MOREL_LOG") {
        let (global, filters) = parse_env_spec(&spec);
        if let Some(global) = global {
            set_level(global);
        }
        install_filters(filters);
    }
    if let Ok(format) = std::env::var("MOREL_LOG_FORMAT") {
        match format.trim().to_ascii_lowercase().as_str() {
            "json" => FORMAT_JSON.store(true, Ordering::Relaxed),
            "text" => FORMAT_JSON.store(false, Ordering::Relaxed),
            _ => {}
        }
    }
    if let Ok(path) = std::env::var("MOREL_LOG_FILE") {
        let path = path.trim();
        if !path.is_empty() {
            match open_append(Path::new(path)) {
                Ok(file) => *lock(&SINK) = Some(file),
                Err(e) => {
                    eprintln!("morel-flow log: {e}; continuing console-only");
                }
            }
        }
    }
}

fn open_append(path: &Path) -> Result<File> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| Error::Io(format!("log file {}: {e}", path.display())))
}

fn install(level: Level, format_json: bool, filters: Vec<(String, Level)>, file: Option<File>) {
    set_level(level);
    FORMAT_JSON.store(format_json, Ordering::Relaxed);
    install_filters(filters);
    *lock(&SINK) = file;
}

fn install_filters(filters: Vec<(String, Level)>) {
    let has = !filters.is_empty();
    *lock(&FILTERS) = filters;
    HAS_FILTERS.store(has, Ordering::Relaxed);
}

/// Parse a `MOREL_LOG` value: comma-separated bare levels (global,
/// last one wins) and `target=level` filters. Invalid tokens are
/// ignored rather than failing startup.
fn parse_env_spec(spec: &str) -> (Option<Level>, Vec<(String, Level)>) {
    let mut global = None;
    let mut filters = Vec::new();
    for token in spec.split(',') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        match token.split_once('=') {
            Some((target, level)) => {
                let target = target.trim();
                if !target.is_empty() {
                    if let Ok(level) = Level::from_str(level) {
                        filters.push((target.to_string(), level));
                    }
                }
            }
            None => {
                if let Ok(level) = Level::from_str(token) {
                    global = Some(level);
                }
            }
        }
    }
    (global, filters)
}

// ---------------------------------------------------------------------
// Emission
// ---------------------------------------------------------------------

/// Emit one record. This is the function the `log_*!` macros call
/// after their level check; it re-checks (cheaply) so direct callers
/// get the same filtering. `fields` are `(key, rendered_value)` pairs
/// — in JSON output, number/`true`/`false` values are emitted raw,
/// everything else as an escaped string (see module docs). Write
/// failures are dropped silently; this never panics.
pub fn log_record(level: Level, target: &str, msg: &str, fields: &[(&str, String)]) {
    if !log_enabled_for(level, target) {
        return;
    }
    let ts = format_timestamp_utc(now_unix_millis());
    let mut line = if FORMAT_JSON.load(Ordering::Relaxed) {
        format_json_line(&ts, level, target, msg, fields)
    } else {
        format_text_line(&ts, level, target, msg, fields)
    };
    line.push('\n');
    // One lock for both sinks: console and file lines stay whole and
    // in the same order across threads.
    let mut sink = lock(&SINK);
    let _ = std::io::stderr().write_all(line.as_bytes());
    if let Some(file) = sink.as_mut() {
        let _ = file.write_all(line.as_bytes());
    }
}

fn now_unix_millis() -> i64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_millis()).unwrap_or(i64::MAX),
        Err(e) => -i64::try_from(e.duration().as_millis()).unwrap_or(i64::MAX),
    }
}

/// `YYYY-MM-DDTHH:MM:SS.mmmZ` in UTC for a Unix-epoch millisecond
/// count. Civil-date conversion is Howard Hinnant's days-from-civil
/// inverse; no tz database (UTC only, hence the `Z`).
fn format_timestamp_utc(unix_millis: i64) -> String {
    let secs = unix_millis.div_euclid(1000);
    let millis = unix_millis.rem_euclid(1000);
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    let (hour, minute, second) = (tod / 3600, (tod % 3600) / 60, tod % 60);

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097); // day of era, [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // year of era
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // day of year, Mar-based
    let mp = (5 * doy + 2) / 153; // month index, Mar=0 .. Feb=11
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);

    format!(
        "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z"
    )
}

fn format_text_line(
    ts: &str,
    level: Level,
    target: &str,
    msg: &str,
    fields: &[(&str, String)],
) -> String {
    let mut out = format!("{ts} {:<5} {target}", level.as_str().to_ascii_uppercase());
    for (key, value) in fields {
        out.push(' ');
        out.push_str(key);
        out.push('=');
        push_text_value(&mut out, value);
    }
    if !msg.is_empty() {
        out.push(' ');
        out.push_str(msg);
    }
    out
}

fn push_text_value(out: &mut String, value: &str) {
    let needs_quote = value.is_empty()
        || value
            .chars()
            .any(|c| c.is_whitespace() || c == '=' || c == '"' || c == '\\');
    if !needs_quote {
        out.push_str(value);
        return;
    }
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn format_json_line(
    ts: &str,
    level: Level,
    target: &str,
    msg: &str,
    fields: &[(&str, String)],
) -> String {
    let mut out = String::with_capacity(96 + msg.len());
    out.push_str("{\"ts\":");
    push_json_string(&mut out, ts);
    out.push_str(",\"level\":");
    push_json_string(&mut out, level.as_str());
    out.push_str(",\"target\":");
    push_json_string(&mut out, target);
    out.push_str(",\"msg\":");
    push_json_string(&mut out, msg);
    for (key, value) in fields {
        out.push(',');
        if matches!(*key, "ts" | "level" | "target" | "msg") {
            // Reserved built-in names get a "_" prefix rather than
            // producing a duplicate JSON key.
            let prefixed = format!("_{key}");
            push_json_string(&mut out, &prefixed);
        } else {
            push_json_string(&mut out, key);
        }
        out.push(':');
        if value == "true" || value == "false" || is_json_number(value) {
            out.push_str(value);
        } else {
            push_json_string(&mut out, value);
        }
    }
    out.push('}');
    out
}

fn push_json_string(out: &mut String, s: &str) {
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
            c => out.push(c), // non-ASCII passes through as UTF-8
        }
    }
    out.push('"');
}

/// Strict JSON number grammar: `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`.
/// Rejects `01`, `+1`, `.5`, `1.`, `NaN`, `inf`, hex — those are
/// emitted as JSON strings instead of invalid raw tokens.
fn is_json_number(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = 0;
    if i < b.len() && b[i] == b'-' {
        i += 1;
    }
    // Integer part: single 0, or non-zero digit followed by digits.
    match b.get(i) {
        Some(b'0') => i += 1,
        Some(b'1'..=b'9') => {
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
        }
        _ => return false,
    }
    // Fraction part.
    if i < b.len() && b[i] == b'.' {
        i += 1;
        let start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return false;
        }
    }
    // Exponent part.
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        i += 1;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            i += 1;
        }
        let start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return false;
        }
    }
    i == b.len()
}

// ---------------------------------------------------------------------
// Macros. Exported at the crate root: morel_flow::log_info!(...).
// The level check runs before any argument expression is evaluated,
// so filtered-out calls neither format nor even compute field values.
// ---------------------------------------------------------------------

#[doc(hidden)]
#[macro_export]
macro_rules! __morel_log {
    ($level:expr, $target:literal, $msg:expr $(, $key:ident = $value:expr)* $(,)?) => {{
        if $crate::log::log_enabled_for($level, $target) {
            $crate::log::log_record(
                $level,
                $target,
                &format!("{}", $msg),
                &[$( (stringify!($key), format!("{}", $value)) ),*],
            );
        }
    }};
}

/// Log at [`Level::Debug`]: `log_debug!("train", "msg", key = value)`.
/// Arguments are not evaluated when debug is filtered out.
#[macro_export]
macro_rules! log_debug {
    ($target:literal, $msg:expr $(, $key:ident = $value:expr)* $(,)?) => {
        $crate::__morel_log!($crate::log::Level::Debug, $target, $msg $(, $key = $value)*)
    };
}

/// Log at [`Level::Info`]: `log_info!("train", "step", step = 10, loss = 2.31)`.
/// Arguments are not evaluated when info is filtered out.
#[macro_export]
macro_rules! log_info {
    ($target:literal, $msg:expr $(, $key:ident = $value:expr)* $(,)?) => {
        $crate::__morel_log!($crate::log::Level::Info, $target, $msg $(, $key = $value)*)
    };
}

/// Log at [`Level::Warn`]: `log_warn!("train", "step skipped", step = 11)`.
/// Arguments are not evaluated when warn is filtered out.
#[macro_export]
macro_rules! log_warn {
    ($target:literal, $msg:expr $(, $key:ident = $value:expr)* $(,)?) => {
        $crate::__morel_log!($crate::log::Level::Warn, $target, $msg $(, $key = $value)*)
    };
}

/// Log at [`Level::Error`]: `log_error!("rocm", "launch failed", code = 5)`.
/// Arguments are not evaluated when error is filtered out (never, at
/// any configured level — error is the maximum).
#[macro_export]
macro_rules! log_error {
    ($target:literal, $msg:expr $(, $key:ident = $value:expr)* $(,)?) => {
        $crate::__morel_log!($crate::log::Level::Error, $target, $msg $(, $key = $value)*)
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicUsize;

    /// Tests that mutate the global logger serialize on this lock and
    /// restore defaults (info/text/console-only, no env vars) before
    /// releasing it. Assertions on file contents are contains-based:
    /// other modules' tests may log concurrently.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn restore_defaults() {
        std::env::remove_var("MOREL_LOG");
        std::env::remove_var("MOREL_LOG_FORMAT");
        std::env::remove_var("MOREL_LOG_FILE");
        init(Level::Info, false, None).unwrap();
    }

    fn temp_log_path(tag: &str) -> PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "morel-flow-log-test-{}-{tag}-{n}.log",
            std::process::id()
        ))
    }

    #[test]
    fn level_ordering_parse_and_names() {
        assert!(Level::Debug < Level::Info);
        assert!(Level::Info < Level::Warn);
        assert!(Level::Warn < Level::Error);
        for (level, name) in [
            (Level::Debug, "debug"),
            (Level::Info, "info"),
            (Level::Warn, "warn"),
            (Level::Error, "error"),
        ] {
            assert_eq!(level.as_str(), name);
            assert_eq!(level.to_string(), name);
            assert_eq!(Level::from_str(name).unwrap(), level);
            assert_eq!(Level::from_str(&name.to_ascii_uppercase()).unwrap(), level);
            assert_eq!(name.parse::<Level>().unwrap(), level);
        }
        assert_eq!(Level::from_str(" Warning ").unwrap(), Level::Warn);
        assert_eq!(Level::from_str("DeBuG").unwrap(), Level::Debug);
        assert!(Level::from_str("off").is_err());
        assert!(Level::from_str("").is_err());
        assert!(Level::from_str("verbose").is_err());
    }

    #[test]
    fn timestamp_utc_known_values() {
        assert_eq!(format_timestamp_utc(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(
            format_timestamp_utc(1_700_000_000_123),
            "2023-11-14T22:13:20.123Z"
        );
        // Leap day.
        assert_eq!(
            format_timestamp_utc(1_709_210_096_000),
            "2024-02-29T12:34:56.000Z"
        );
        // Year boundary and pre-epoch.
        assert_eq!(
            format_timestamp_utc(1_797_433_140_000),
            "2026-12-16T14:59:00.000Z"
        );
        assert_eq!(format_timestamp_utc(-1_000), "1969-12-31T23:59:59.000Z");
        assert_eq!(format_timestamp_utc(-1), "1969-12-31T23:59:59.999Z");
    }

    #[test]
    fn text_format_shape_and_quoting() {
        let fields = vec![
            ("step".to_string(), "10".to_string()),
            ("loss".to_string(), "2.31".to_string()),
            ("tok_s".to_string(), "18000".to_string()),
        ];
        let fields: Vec<(&str, String)> =
            fields.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        assert_eq!(
            format_text_line("2026-12-16T22:59:00.123Z", Level::Info, "train", "step", &fields),
            "2026-12-16T22:59:00.123Z INFO  train step=10 loss=2.31 tok_s=18000 step"
        );
        // No fields, padded WARN, empty message.
        assert_eq!(
            format_text_line("T", Level::Warn, "rocm", "careful", &[]),
            "T WARN  rocm careful"
        );
        assert_eq!(format_text_line("T", Level::Error, "rocm", "", &[]), "T ERROR rocm");
        // Values with spaces / '=' / quotes / empty get quoted+escaped.
        let fields = vec![
            ("path", "/tmp/a b/ckpt".to_string()),
            ("note", "a=b\"c\\d".to_string()),
            ("empty", String::new()),
        ];
        assert_eq!(
            format_text_line("T", Level::Debug, "train", "m", &fields),
            "T DEBUG train path=\"/tmp/a b/ckpt\" note=\"a=b\\\"c\\\\d\" empty=\"\" m"
        );
    }

    #[test]
    fn json_format_escaping_and_raw_scalars() {
        let fields = vec![
            ("step", "10".to_string()),
            ("loss", "2.3100".to_string()),
            ("lr", "6.000000e-4".to_string()),
            ("skipped", "false".to_string()),
            ("path", "/tmp/a\"b\\c".to_string()),
            ("nan_loss", "NaN".to_string()),
            ("leading_zero", "01".to_string()),
            ("msg", "reserved".to_string()),
        ];
        let line = format_json_line(
            "2026-12-16T22:59:00.123Z",
            Level::Info,
            "train",
            "step \"done\"\n下一行\t\u{1}",
            &fields,
        );
        assert_eq!(
            line,
            "{\"ts\":\"2026-12-16T22:59:00.123Z\",\"level\":\"info\",\"target\":\"train\",\
             \"msg\":\"step \\\"done\\\"\\n下一行\\t\\u0001\",\"step\":10,\"loss\":2.3100,\
             \"lr\":6.000000e-4,\"skipped\":false,\"path\":\"/tmp/a\\\"b\\\\c\",\
             \"nan_loss\":\"NaN\",\"leading_zero\":\"01\",\"_msg\":\"reserved\"}"
        );
    }

    #[test]
    fn json_number_grammar() {
        for ok in ["0", "-0", "10", "-42", "2.31", "0.5", "1e9", "1E+09", "-1.5e-3", "6.000000e-4"] {
            assert!(is_json_number(ok), "{ok} should be a JSON number");
        }
        for bad in ["", "-", "01", "+1", ".5", "1.", "1e", "1e+", "NaN", "inf", "-inf", "0x10", "1_000", " 1", "1 "] {
            assert!(!is_json_number(bad), "{bad:?} should not be a JSON number");
        }
    }

    #[test]
    fn env_spec_parsing() {
        assert_eq!(parse_env_spec("info"), (Some(Level::Info), vec![]));
        assert_eq!(parse_env_spec(" WARN "), (Some(Level::Warn), vec![]));
        assert_eq!(
            parse_env_spec("warn,train=debug,rocm=error"),
            (
                Some(Level::Warn),
                vec![
                    ("train".to_string(), Level::Debug),
                    ("rocm".to_string(), Level::Error),
                ]
            )
        );
        // Filters only: global untouched. Case-insensitive targets kept as-is.
        assert_eq!(
            parse_env_spec("train=DEBUG"),
            (None, vec![("train".to_string(), Level::Debug)])
        );
        // Invalid tokens ignored, last bare level wins, empties skipped.
        assert_eq!(
            parse_env_spec("bogus,,info,=debug,train=nope,error,"),
            (Some(Level::Error), vec![])
        );
        assert_eq!(parse_env_spec(""), (None, vec![]));
    }

    #[test]
    fn target_filter_matching_rules() {
        assert!(target_matches("train", "train"));
        assert!(target_matches("train", "train::ckpt"));
        assert!(target_matches("train", "train.ckpt"));
        assert!(!target_matches("train", "trainer"));
        assert!(!target_matches("train", "rocm"));
        assert!(!target_matches("train::ckpt", "train"));
    }

    #[test]
    fn level_filtering_and_macro_laziness() {
        let _guard = serial();
        restore_defaults();
        set_level(Level::Warn);
        assert_eq!(level(), Level::Warn);
        assert!(!log_enabled(Level::Debug));
        assert!(!log_enabled(Level::Info));
        assert!(log_enabled(Level::Warn));
        assert!(log_enabled(Level::Error));

        // Filtered-out macro calls must not evaluate msg or fields.
        static EVALS: AtomicUsize = AtomicUsize::new(0);
        fn counted() -> usize {
            EVALS.fetch_add(1, Ordering::Relaxed)
        }
        crate::log_info!("log-test", counted(), step = counted());
        crate::log_debug!("log-test", "hidden", step = counted());
        assert_eq!(EVALS.load(Ordering::Relaxed), 0);
        crate::log_warn!("log-test", "visible", step = counted());
        assert_eq!(EVALS.load(Ordering::Relaxed), 1);
        // Trailing comma + no-field forms compile and emit.
        crate::log_error!("log-test", "boom",);
        crate::log_error!("log-test", "boom");
        restore_defaults();
        assert!(log_enabled(Level::Info));
    }

    #[test]
    fn target_filters_override_global() {
        let _guard = serial();
        restore_defaults();
        std::env::set_var("MOREL_LOG", "warn,train=debug,rocm=error");
        init_from_env();
        assert_eq!(level(), Level::Warn);
        assert!(log_enabled_for(Level::Debug, "train"));
        assert!(log_enabled_for(Level::Debug, "train::ckpt"));
        assert!(!log_enabled_for(Level::Info, "rocm"));
        assert!(log_enabled_for(Level::Error, "rocm"));
        // Unfiltered target follows the global level; plain
        // log_enabled stays global-only.
        assert!(!log_enabled_for(Level::Info, "engine"));
        assert!(log_enabled_for(Level::Warn, "engine"));
        assert!(!log_enabled(Level::Debug));
        restore_defaults();
        assert!(!log_enabled_for(Level::Debug, "train"));
    }

    #[test]
    fn file_output_roundtrip_text_and_json() {
        let _guard = serial();
        restore_defaults();
        let path = temp_log_path("roundtrip");
        let _ = std::fs::remove_file(&path);

        init(Level::Info, false, Some(&path)).unwrap();
        crate::log_info!("log-test", "hello-file-marker", step = 7, loss = 1.5);
        crate::log_debug!("log-test", "hidden-debug-marker", step = 8);
        let contents = std::fs::read_to_string(&path).unwrap();
        assert!(contents.contains("INFO  log-test step=7 loss=1.5 hello-file-marker"), "{contents}");
        assert!(!contents.contains("hidden-debug-marker"), "{contents}");

        // Re-init in JSON mode appends to the same file.
        init(Level::Debug, true, Some(&path)).unwrap();
        crate::log_debug!("log-test", "json-marker", step = 9, ok = true);
        let contents = std::fs::read_to_string(&path).unwrap();
        let json_line = contents
            .lines()
            .find(|l| l.contains("json-marker"))
            .expect("json line present");
        assert!(json_line.starts_with("{\"ts\":\""), "{json_line}");
        assert!(json_line.contains("\"level\":\"debug\""), "{json_line}");
        assert!(json_line.contains("\"step\":9"), "{json_line}");
        assert!(json_line.contains("\"ok\":true"), "{json_line}");

        restore_defaults();
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn init_file_failure_is_err_and_keeps_config() {
        let _guard = serial();
        restore_defaults();
        set_level(Level::Error);
        let bad = std::env::temp_dir()
            .join("morel-flow-no-such-dir-xyz")
            .join("x.log");
        let err = init(Level::Debug, true, Some(&bad)).unwrap_err();
        assert!(matches!(err, Error::Io(_)), "{err}");
        // Previous configuration untouched by the failed init.
        assert_eq!(level(), Level::Error);
        assert!(!FORMAT_JSON.load(Ordering::Relaxed));
        restore_defaults();
    }

    #[test]
    fn init_from_env_end_to_end() {
        let _guard = serial();
        restore_defaults();
        let path = temp_log_path("env");
        let _ = std::fs::remove_file(&path);
        std::env::set_var("MOREL_LOG", "error,train=info");
        std::env::set_var("MOREL_LOG_FORMAT", "json");
        std::env::set_var("MOREL_LOG_FILE", &path);
        init_from_env();
        assert_eq!(level(), Level::Error);
        assert!(log_enabled_for(Level::Info, "train"));
        assert!(!log_enabled_for(Level::Info, "engine"));
        crate::log_info!("train", "env-marker", step = 3);
        let contents = std::fs::read_to_string(&path).unwrap();
        assert!(contents.contains("\"msg\":\"env-marker\""), "{contents}");
        assert!(contents.contains("\"step\":3"), "{contents}");

        // Bad file path: warns, does not panic, keeps working.
        std::env::set_var(
            "MOREL_LOG_FILE",
            std::env::temp_dir().join("morel-flow-no-such-dir-xyz").join("x.log"),
        );
        init_from_env();
        crate::log_error!("train", "still-alive-marker");

        restore_defaults();
        let _ = std::fs::remove_file(&path);
    }
}
