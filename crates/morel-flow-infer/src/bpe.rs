//! SporePiece BPE tokenizer: a zero-dependency reader for Hugging
//! Face `tokenizers` `tokenizer.json` files with a ByteLevel
//! pre-tokenizer and a BPE model — exactly the shape of
//! `sporepiece/tokenizer.json` (32K vocab, ByteLevel +
//! GPT-2 regex) and `sporepiece-v2/out/tokenizer.json` (128K
//! vocab, GPT-4-style `Split` + ByteLevel). This replaces the byte
//! tokenizer on the text path when a tokenizer file is supplied;
//! the byte tokenizer remains the fallback for byte-vocab models.
//!
//! What is implemented, and what is deliberately not:
//!
//! - Hand-written JSON parser (full JSON grammar: objects, arrays,
//!   strings with `\uXXXX` + surrogate pairs, numbers, literals;
//!   depth-capped, byte-offset errors). It exists so this crate
//!   keeps its zero-dependency rule; it is not a general JSON API.
//! - ByteLevel byte<->unicode alphabet (the GPT-2 mapping: printable
//!   bytes map to themselves, the rest to U+0100.. in order).
//! - Pre-tokenization equivalent to the two regexes SporePiece
//!   ships, hand-written as scanners (no regex crate):
//!   GPT-2 `'s|'t|…| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
//!   (ByteLevel `use_regex: true`) and the GPT-4 pattern
//!   `(?i:'s|'t|…)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|…`
//!   (a `Sequence` of `Split` with that exact pattern followed by
//!   ByteLevel `use_regex: false`). Character classes use
//!   `char::is_alphabetic` / `is_numeric` / `is_whitespace`, which
//!   approximate `\p{L}` / `\p{N}` / `\s` (alphabetic also admits
//!   some combining marks; numeric admits a few `No`/`Nl` forms
//!   `\p{N}` already covers). For the text SporePiece was trained
//!   on (CJK, Latin, digits, punctuation, whitespace) the classes
//!   agree; exotic marks are the known divergence.
//! - BPE merges applied by rank, added/special tokens split out
//!   before pre-tokenization (longest match first; `lstrip` /
//!   `rstrip` / `single_word` honored), `add_prefix_space` honored.
//! - Rejected loudly at load time instead of silently mis-encoded:
//!   non-null normalizer or post-processor, non-BPE model,
//!   `byte_fallback`, `continuing_subword_prefix`,
//!   `end_of_word_suffix`, `ignore_merges`, dropout, an unknown
//!   pre-tokenizer shape or Split regex, duplicate/out-of-range
//!   vocab ids, merges whose pieces or product are not in vocab.
//!   An `unk_token` is accepted and used only if a byte-alphabet
//!   character is missing from vocab (SporePiece has none and its
//!   alphabet is complete, so encoding never produces unknowns).

use std::collections::HashMap;
use std::path::Path;

use morel_flow::inference::Tokenizer;
use morel_flow::{Error, Result};

fn err(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(format!("bpe tokenizer: {}", msg.into()))
}

// ---------------------------------------------------------------------
// Minimal JSON parser (enough for tokenizer.json, strict about syntax)
// ---------------------------------------------------------------------

mod json {
    #[derive(Clone, Debug, PartialEq)]
    pub enum Value {
        Null,
        Bool(bool),
        Num(f64),
        Str(String),
        Arr(Vec<Value>),
        Obj(Vec<(String, Value)>),
    }

    impl Value {
        pub fn get(&self, key: &str) -> Option<&Value> {
            match self {
                Value::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
                _ => None,
            }
        }
        pub fn as_str(&self) -> Option<&str> {
            match self {
                Value::Str(s) => Some(s),
                _ => None,
            }
        }
        pub fn as_arr(&self) -> Option<&[Value]> {
            match self {
                Value::Arr(a) => Some(a),
                _ => None,
            }
        }
        pub fn as_bool(&self) -> Option<bool> {
            match self {
                Value::Bool(b) => Some(*b),
                _ => None,
            }
        }
        /// Non-negative integer value, if this is a number with no
        /// fractional part in `usize` range.
        pub fn as_usize(&self) -> Option<usize> {
            match self {
                Value::Num(n) if *n >= 0.0 && n.fract() == 0.0 && *n <= usize::MAX as f64 => {
                    Some(*n as usize)
                }
                _ => None,
            }
        }
        pub fn is_null(&self) -> bool {
            matches!(self, Value::Null)
        }
    }

    const MAX_DEPTH: usize = 128;

    pub fn parse(text: &str) -> Result<Value, String> {
        let mut p = Parser {
            bytes: text.as_bytes(),
            pos: 0,
        };
        p.skip_ws();
        let value = p.value(0)?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(p.at("trailing characters after JSON value"));
        }
        Ok(value)
    }

    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn at(&self, msg: &str) -> String {
            format!("{msg} at byte {}", self.pos)
        }
        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }
        fn skip_ws(&mut self) {
            while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
                self.pos += 1;
            }
        }
        fn expect(&mut self, byte: u8) -> Result<(), String> {
            if self.peek() == Some(byte) {
                self.pos += 1;
                Ok(())
            } else {
                Err(self.at(&format!("expected {:?}", byte as char)))
            }
        }
        fn literal(&mut self, word: &str, value: Value) -> Result<Value, String> {
            if self.bytes[self.pos..].starts_with(word.as_bytes()) {
                self.pos += word.len();
                Ok(value)
            } else {
                Err(self.at(&format!("invalid literal, expected {word}")))
            }
        }
        fn value(&mut self, depth: usize) -> Result<Value, String> {
            if depth > MAX_DEPTH {
                return Err(self.at("JSON nesting too deep"));
            }
            match self.peek() {
                Some(b'{') => {
                    self.pos += 1;
                    let mut pairs = Vec::new();
                    self.skip_ws();
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                        return Ok(Value::Obj(pairs));
                    }
                    loop {
                        self.skip_ws();
                        let key = match self.value(depth + 1)? {
                            Value::Str(s) => s,
                            _ => return Err(self.at("object key must be a string")),
                        };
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
                                return Ok(Value::Obj(pairs));
                            }
                            _ => return Err(self.at("expected ',' or '}' in object")),
                        }
                    }
                }
                Some(b'[') => {
                    self.pos += 1;
                    let mut items = Vec::new();
                    self.skip_ws();
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        return Ok(Value::Arr(items));
                    }
                    loop {
                        self.skip_ws();
                        items.push(self.value(depth + 1)?);
                        self.skip_ws();
                        match self.peek() {
                            Some(b',') => self.pos += 1,
                            Some(b']') => {
                                self.pos += 1;
                                return Ok(Value::Arr(items));
                            }
                            _ => return Err(self.at("expected ',' or ']' in array")),
                        }
                    }
                }
                Some(b'"') => Ok(Value::Str(self.string()?)),
                Some(b't') => self.literal("true", Value::Bool(true)),
                Some(b'f') => self.literal("false", Value::Bool(false)),
                Some(b'n') => self.literal("null", Value::Null),
                Some(b'-' | b'0'..=b'9') => self.number(),
                _ => Err(self.at("unexpected character")),
            }
        }
        fn number(&mut self) -> Result<Value, String> {
            let start = self.pos;
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            match self.peek() {
                Some(b'0') => self.pos += 1,
                Some(b'1'..=b'9') => {
                    while matches!(self.peek(), Some(b'0'..=b'9')) {
                        self.pos += 1;
                    }
                }
                _ => return Err(self.at("invalid number")),
            }
            if self.peek() == Some(b'.') {
                self.pos += 1;
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.at("invalid number fraction"));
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
                    return Err(self.at("invalid number exponent"));
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            let text = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| self.at("invalid number"))?;
            text.parse::<f64>()
                .map(Value::Num)
                .map_err(|_| self.at("invalid number"))
        }
        fn hex4(&mut self) -> Result<u32, String> {
            let mut value = 0u32;
            for _ in 0..4 {
                let digit = match self.peek() {
                    Some(b @ b'0'..=b'9') => (b - b'0') as u32,
                    Some(b @ b'a'..=b'f') => (b - b'a' + 10) as u32,
                    Some(b @ b'A'..=b'F') => (b - b'A' + 10) as u32,
                    _ => return Err(self.at("invalid \\u escape")),
                };
                value = value * 16 + digit;
                self.pos += 1;
            }
            Ok(value)
        }
        fn string(&mut self) -> Result<String, String> {
            self.expect(b'"')?;
            let mut out = String::new();
            loop {
                let byte = self.peek().ok_or_else(|| self.at("unterminated string"))?;
                match byte {
                    b'"' => {
                        self.pos += 1;
                        return Ok(out);
                    }
                    b'\\' => {
                        self.pos += 1;
                        let esc = self.peek().ok_or_else(|| self.at("unterminated escape"))?;
                        self.pos += 1;
                        match esc {
                            b'"' => out.push('"'),
                            b'\\' => out.push('\\'),
                            b'/' => out.push('/'),
                            b'b' => out.push('\u{0008}'),
                            b'f' => out.push('\u{000C}'),
                            b'n' => out.push('\n'),
                            b'r' => out.push('\r'),
                            b't' => out.push('\t'),
                            b'u' => {
                                let hi = self.hex4()?;
                                if (0xD800..0xDC00).contains(&hi) {
                                    // High surrogate: a low one must follow.
                                    if self.peek() == Some(b'\\')
                                        && self.bytes.get(self.pos + 1) == Some(&b'u')
                                    {
                                        self.pos += 2;
                                        let lo = self.hex4()?;
                                        if !(0xDC00..0xE000).contains(&lo) {
                                            return Err(self.at("invalid low surrogate"));
                                        }
                                        let cp = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                                        out.push(
                                            char::from_u32(cp)
                                                .ok_or_else(|| self.at("invalid code point"))?,
                                        );
                                    } else {
                                        return Err(self.at("unpaired high surrogate"));
                                    }
                                } else if (0xDC00..0xE000).contains(&hi) {
                                    return Err(self.at("unpaired low surrogate"));
                                } else {
                                    out.push(
                                        char::from_u32(hi)
                                            .ok_or_else(|| self.at("invalid code point"))?,
                                    );
                                }
                            }
                            _ => return Err(self.at("invalid escape")),
                        }
                    }
                    0x00..=0x1F => return Err(self.at("control character in string")),
                    _ => {
                        // Copy one UTF-8 scalar verbatim. Input is
                        // &str (already valid); decode just this
                        // scalar — validating the whole remaining
                        // input per char would be O(n^2) on a
                        // multi-MB tokenizer.json.
                        let len = match byte {
                            0x00..=0x7F => 1,
                            0xC0..=0xDF => 2,
                            0xE0..=0xEF => 3,
                            _ => 4,
                        };
                        let end = (self.pos + len).min(self.bytes.len());
                        let ch = std::str::from_utf8(&self.bytes[self.pos..end])
                            .ok()
                            .and_then(|s| s.chars().next())
                            .ok_or_else(|| self.at("invalid UTF-8 in string"))?;
                        out.push(ch);
                        self.pos += ch.len_utf8();
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------
// ByteLevel alphabet (GPT-2 byte <-> unicode mapping)
// ---------------------------------------------------------------------

/// Byte -> unicode char, GPT-2 style: bytes `!..=~`, `¡..=¬`,
/// `®..=ÿ` map to themselves; every other byte maps to
/// U+0100 + n in increasing byte order (space -> `Ġ`, `\n` -> `Ċ`).
pub fn byte_to_unicode(byte: u8) -> char {
    // Build once per call site instead via tables below; this fn is
    // the readable definition and is used to fill them.
    let printable = (0x21..=0x7E).contains(&byte)
        || (0xA1..=0xAC).contains(&byte)
        || (0xAE..=0xFF).contains(&byte);
    if printable {
        byte as char
    } else {
        let mut n = 0u32;
        for b in 0..byte {
            let p = (0x21..=0x7E).contains(&b)
                || (0xA1..=0xAC).contains(&b)
                || (0xAE..=0xFF).contains(&b);
            if !p {
                n += 1;
            }
        }
        char::from_u32(0x100 + n).expect("byte alphabet fits in Latin Extended-A")
    }
}

fn byte_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    for (b, slot) in table.iter_mut().enumerate() {
        *slot = byte_to_unicode(b as u8);
    }
    table
}

// ---------------------------------------------------------------------
// Pre-tokenization scanners (hand-written regex equivalents)
// ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizer {
    /// ByteLevel with `use_regex: true` (GPT-2 pattern).
    Gpt2,
    /// `Sequence[Split(GPT-4 pattern, Isolated, invert), ByteLevel
    /// use_regex: false]` (SporePiece v2).
    Gpt4,
    /// ByteLevel with `use_regex: false` and no Split: the whole
    /// segment is one pre-token.
    None,
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}
fn is_number(c: char) -> bool {
    c.is_numeric()
}
fn is_space(c: char) -> bool {
    c.is_whitespace()
}

/// Length of a contraction match at `chars[i]`, GPT-2 style
/// (case-sensitive `'s 't 're 've 'm 'll 'd`), 0 if none.
fn contraction_len(chars: &[char], i: usize, case_insensitive: bool) -> usize {
    if chars[i] != '\'' {
        return 0;
    }
    let rest: String = chars[i + 1..].iter().take(2).collect();
    let rest = if case_insensitive {
        rest.to_ascii_lowercase()
    } else {
        rest
    };
    for suffix in ["re", "ve", "ll"] {
        if rest == suffix {
            return 3;
        }
    }
    for suffix in ["s", "t", "m", "d"] {
        if rest.starts_with(suffix) {
            return 2;
        }
    }
    0
}

/// `\s+(?!\S)|\s+` at `i` (chars[i] is whitespace): a whitespace run
/// not followed by non-whitespace matches whole; a run followed by
/// non-whitespace backtracks to all-but-the-last whitespace char
/// (leaving it to attach to the next word), and a single whitespace
/// char before non-whitespace matches via the plain `\s+` arm.
fn whitespace_len(chars: &[char], i: usize) -> usize {
    let mut j = i;
    while j < chars.len() && is_space(chars[j]) {
        j += 1;
    }
    if j == chars.len() {
        j - i
    } else if j - i >= 2 {
        j - i - 1
    } else {
        1
    }
}

/// One GPT-2 pre-token starting at `i`; returns its char length (>= 1).
fn gpt2_token_len(chars: &[char], i: usize) -> usize {
    let c = contraction_len(chars, i, false);
    if c > 0 {
        return c;
    }
    // ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`
    let start = if chars[i] == ' ' && i + 1 < chars.len() {
        i + 1
    } else {
        i
    };
    if start < chars.len() {
        let first = chars[start];
        let class: fn(char) -> bool = if is_letter(first) {
            is_letter
        } else if is_number(first) {
            is_number
        } else if !is_space(first) {
            |c| !is_space(c) && !is_letter(c) && !is_number(c)
        } else {
            // Optional space followed by other whitespace: the
            // ` ?…` arms fail, fall through to the \s arms.
            return whitespace_len(chars, i);
        };
        let mut j = start;
        while j < chars.len() && class(chars[j]) {
            j += 1;
        }
        return j - i;
    }
    whitespace_len(chars, i)
}

/// One GPT-4 pre-token starting at `i`; returns its char length.
fn gpt4_token_len(chars: &[char], i: usize) -> usize {
    let c = contraction_len(chars, i, true);
    if c > 0 {
        return c;
    }
    let first = chars[i];
    // `[^\r\n\p{L}\p{N}]?\p{L}+`
    let letter_start = if is_letter(first) {
        Some(i)
    } else if first != '\r' && first != '\n' && !is_number(first) {
        if i + 1 < chars.len() && is_letter(chars[i + 1]) {
            Some(i + 1)
        } else {
            None
        }
    } else {
        None
    };
    if let Some(start) = letter_start {
        let mut j = start;
        while j < chars.len() && is_letter(chars[j]) {
            j += 1;
        }
        return j - i;
    }
    // `\p{N}{1,3}`
    if is_number(first) {
        let mut j = i;
        while j < chars.len() && is_number(chars[j]) && j - i < 3 {
            j += 1;
        }
        return j - i;
    }
    // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
    let start = if first == ' ' && i + 1 < chars.len() {
        i + 1
    } else {
        i
    };
    if start < chars.len() {
        let c = chars[start];
        if !is_space(c) && !is_letter(c) && !is_number(c) {
            let mut j = start;
            while j < chars.len()
                && !is_space(chars[j])
                && !is_letter(chars[j])
                && !is_number(chars[j])
            {
                j += 1;
            }
            while j < chars.len() && (chars[j] == '\r' || chars[j] == '\n') {
                j += 1;
            }
            return j - i;
        }
    }
    // `\s*[\r\n]+`
    {
        let mut j = i;
        while j < chars.len() && is_space(chars[j]) && chars[j] != '\r' && chars[j] != '\n' {
            j += 1;
        }
        if j < chars.len() && (chars[j] == '\r' || chars[j] == '\n') {
            while j < chars.len() && (chars[j] == '\r' || chars[j] == '\n') {
                j += 1;
            }
            return j - i;
        }
    }
    // `\s+(?!\S)|\s+`
    whitespace_len(chars, i)
}

/// Split `text` into pre-tokens under `mode`. Exposed for tests and
/// debugging; encoding uses it internally.
pub fn pre_tokenize(text: &str, mode: PreTokenizer) -> Vec<String> {
    match mode {
        PreTokenizer::None => {
            if text.is_empty() {
                Vec::new()
            } else {
                vec![text.to_string()]
            }
        }
        PreTokenizer::Gpt2 | PreTokenizer::Gpt4 => {
            let chars: Vec<char> = text.chars().collect();
            let mut out = Vec::new();
            let mut i = 0;
            while i < chars.len() {
                let len = match mode {
                    PreTokenizer::Gpt2 => gpt2_token_len(&chars, i),
                    _ => gpt4_token_len(&chars, i),
                };
                debug_assert!(len >= 1 && i + len <= chars.len());
                out.push(chars[i..i + len].iter().collect());
                i += len;
            }
            out
        }
    }
}

// ---------------------------------------------------------------------
// The tokenizer
// ---------------------------------------------------------------------

/// One `added_tokens` entry from tokenizer.json.
#[derive(Clone, Debug)]
pub struct AddedToken {
    pub id: usize,
    pub content: String,
    pub special: bool,
    pub lstrip: bool,
    pub rstrip: bool,
    pub single_word: bool,
}

/// The GPT-4 split pattern SporePiece v2 ships; the only `Split`
/// regex this loader accepts (anything else is rejected rather
/// than approximated).
const GPT4_SPLIT_REGEX: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// A loaded SporePiece (HF ByteLevel BPE) tokenizer.
pub struct BpeTokenizer {
    /// id -> token string (ByteLevel alphabet form, except added
    /// tokens which keep their literal content).
    id_to_token: Vec<String>,
    token_to_id: HashMap<String, usize>,
    /// (left id, right id) -> (merge rank, merged id).
    merges: HashMap<(u32, u32), (u32, u32)>,
    added: Vec<AddedToken>, // longest content first
    byte_chars: [char; 256],
    char_to_byte: HashMap<char, u8>,
    /// Byte-alphabet char -> vocab id, when present.
    byte_char_id: [Option<usize>; 256],
    unk_id: Option<usize>,
    pre_tokenizer: PreTokenizer,
    add_prefix_space: bool,
}

impl BpeTokenizer {
    /// Load from a `tokenizer.json` file.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            Error::Io(format!("reading tokenizer {}: {e}", path.display()))
        })?;
        Self::from_json_str(&text)
            .map_err(|e| err(format!("{}: {e}", path.display())))
    }

    /// Parse a `tokenizer.json` document. Unsupported shapes are
    /// rejected with a message naming the unsupported piece (see
    /// module docs) instead of being silently approximated.
    pub fn from_json_str(text: &str) -> Result<Self> {
        let root = json::parse(text).map_err(|e| err(format!("invalid JSON: {e}")))?;
        if !matches!(root, json::Value::Obj(_)) {
            return Err(err("top level must be a JSON object"));
        }
        for section in ["normalizer", "post_processor"] {
            match root.get(section) {
                None => {}
                Some(v) if v.is_null() => {}
                Some(_) => {
                    return Err(err(format!(
                        "unsupported {section}: only null is implemented"
                    )))
                }
            }
        }
        let (pre_tokenizer, add_prefix_space) = parse_pre_tokenizer(root.get("pre_tokenizer"))?;
        // Decoder is informational: ByteLevel decode is the inverse
        // of the alphabet either way. Reject anything else.
        if let Some(decoder) = root.get("decoder") {
            if !decoder.is_null()
                && decoder.get("type").and_then(|t| t.as_str()) != Some("ByteLevel")
            {
                return Err(err("unsupported decoder: only ByteLevel is implemented"));
            }
        }

        let model = root
            .get("model")
            .ok_or_else(|| err("missing \"model\" section"))?;
        if model.get("type").and_then(|t| t.as_str()) != Some("BPE") {
            return Err(err("unsupported model type: only BPE is implemented"));
        }
        for (key, what) in [
            ("byte_fallback", "byte_fallback"),
            ("ignore_merges", "ignore_merges"),
            ("fuse_unk", "fuse_unk"),
        ] {
            if model.get(key).and_then(|v| v.as_bool()) == Some(true) {
                return Err(err(format!("unsupported model option: {what}=true")));
            }
        }
        for key in ["continuing_subword_prefix", "end_of_word_suffix"] {
            match model.get(key) {
                None => {}
                Some(v) if v.is_null() => {}
                Some(v) if v.as_str() == Some("") => {}
                Some(_) => return Err(err(format!("unsupported model option: {key}"))),
            }
        }
        match model.get("dropout") {
            None => {}
            Some(v) if v.is_null() => {}
            Some(_) => return Err(err("unsupported model option: dropout")),
        }

        // --- vocab ---
        let vocab = match model.get("vocab") {
            Some(json::Value::Obj(pairs)) => pairs,
            _ => return Err(err("model.vocab must be an object")),
        };
        if vocab.is_empty() {
            return Err(err("model.vocab is empty"));
        }
        let mut token_to_id: HashMap<String, usize> = HashMap::with_capacity(vocab.len());
        let mut max_id = 0usize;
        for (token, id_value) in vocab {
            let id = id_value
                .as_usize()
                .ok_or_else(|| err(format!("vocab id for {token:?} is not a non-negative integer")))?;
            if token_to_id.insert(token.clone(), id).is_some() {
                return Err(err(format!("duplicate vocab token {token:?}")));
            }
            max_id = max_id.max(id);
        }
        // Ids must be exactly 0..vocab_size: the engine indexes the
        // embedding by id, so a sparse vocab would be a bug farm.
        if max_id + 1 != vocab.len() {
            return Err(err(format!(
                "vocab ids are not contiguous 0..{} (max id {max_id})",
                vocab.len()
            )));
        }
        let mut id_to_token = vec![String::new(); vocab.len()];
        for (token, &id) in &token_to_id {
            if !id_to_token[id].is_empty() {
                return Err(err(format!("duplicate vocab id {id}")));
            }
            id_to_token[id] = token.clone();
        }

        // --- merges: list of [left, right] pairs (new format) or
        // "left right" strings (old format) ---
        let merges_json = model
            .get("merges")
            .and_then(|m| m.as_arr())
            .ok_or_else(|| err("model.merges must be an array"))?;
        let mut merges: HashMap<(u32, u32), (u32, u32)> =
            HashMap::with_capacity(merges_json.len());
        for (rank, entry) in merges_json.iter().enumerate() {
            let (left, right) = match entry {
                json::Value::Arr(pair) if pair.len() == 2 => (
                    pair[0].as_str().ok_or_else(|| err(format!("merge {rank}: left is not a string")))?,
                    pair[1].as_str().ok_or_else(|| err(format!("merge {rank}: right is not a string")))?,
                ),
                json::Value::Str(s) => s
                    .split_once(' ')
                    .ok_or_else(|| err(format!("merge {rank}: expected \"left right\", got {s:?}")))?,
                _ => return Err(err(format!("merge {rank}: expected [left, right] pair"))),
            };
            let left_id = token_to_id
                .get(left)
                .ok_or_else(|| err(format!("merge {rank}: left piece {left:?} not in vocab")))?;
            let right_id = token_to_id
                .get(right)
                .ok_or_else(|| err(format!("merge {rank}: right piece {right:?} not in vocab")))?;
            let merged = format!("{left}{right}");
            let merged_id = token_to_id.get(&merged).ok_or_else(|| {
                err(format!("merge {rank}: merged token {merged:?} not in vocab"))
            })?;
            let key = (*left_id as u32, *right_id as u32);
            if merges
                .insert(key, (rank as u32, *merged_id as u32))
                .is_some()
            {
                return Err(err(format!("merge {rank}: duplicate pair ({left:?}, {right:?})")));
            }
        }

        // --- added tokens ---
        let mut added = Vec::new();
        if let Some(list) = root.get("added_tokens") {
            let list = list
                .as_arr()
                .ok_or_else(|| err("added_tokens must be an array"))?;
            for entry in list {
                let id = entry
                    .get("id")
                    .and_then(|v| v.as_usize())
                    .ok_or_else(|| err("added token missing integer id"))?;
                let content = entry
                    .get("content")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| err("added token missing content"))?
                    .to_string();
                if content.is_empty() {
                    return Err(err("added token with empty content"));
                }
                if id >= id_to_token.len() {
                    return Err(err(format!(
                        "added token {content:?} id {id} out of vocab range {}",
                        id_to_token.len()
                    )));
                }
                if id_to_token[id] != content {
                    return Err(err(format!(
                        "added token {content:?} id {id} but vocab[{id}] is {:?}",
                        id_to_token[id]
                    )));
                }
                let flag = |key: &str| entry.get(key).and_then(|v| v.as_bool()).unwrap_or(false);
                added.push(AddedToken {
                    id,
                    content,
                    special: flag("special"),
                    lstrip: flag("lstrip"),
                    rstrip: flag("rstrip"),
                    single_word: flag("single_word"),
                });
            }
        }
        // Longest match wins at each position (HF behavior).
        added.sort_by(|a, b| b.content.len().cmp(&a.content.len()).then(a.id.cmp(&b.id)));

        let unk_id = match model.get("unk_token") {
            None => None,
            Some(v) if v.is_null() => None,
            Some(v) => {
                let name = v
                    .as_str()
                    .ok_or_else(|| err("model.unk_token must be a string or null"))?;
                Some(*token_to_id.get(name).ok_or_else(|| {
                    err(format!("unk_token {name:?} not in vocab"))
                })?)
            }
        };

        Ok(Self::assemble(
            id_to_token,
            token_to_id,
            merges,
            added,
            unk_id,
            pre_tokenizer,
            add_prefix_space,
        ))
    }

    fn assemble(
        id_to_token: Vec<String>,
        token_to_id: HashMap<String, usize>,
        merges: HashMap<(u32, u32), (u32, u32)>,
        added: Vec<AddedToken>,
        unk_id: Option<usize>,
        pre_tokenizer: PreTokenizer,
        add_prefix_space: bool,
    ) -> Self {
        let byte_chars = byte_table();
        let char_to_byte: HashMap<char, u8> = byte_chars
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        let mut byte_char_id = [None; 256];
        for (b, slot) in byte_char_id.iter_mut().enumerate() {
            let mut buf = [0u8; 4];
            *slot = token_to_id.get(byte_chars[b].encode_utf8(&mut buf) as &str).copied();
        }
        BpeTokenizer {
            id_to_token,
            token_to_id,
            merges,
            added,
            byte_chars,
            char_to_byte,
            byte_char_id,
            unk_id,
            pre_tokenizer,
            add_prefix_space,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }
    pub fn pre_tokenizer(&self) -> PreTokenizer {
        self.pre_tokenizer
    }
    pub fn added_tokens(&self) -> &[AddedToken] {
        &self.added
    }
    pub fn token_to_id(&self, token: &str) -> Option<usize> {
        self.token_to_id.get(token).copied()
    }
    pub fn id_to_token(&self, id: usize) -> Option<&str> {
        self.id_to_token.get(id).map(|s| s.as_str())
    }
    /// Id of a special/added token by literal content, e.g.
    /// `special_id("<|endoftext|>")`.
    pub fn special_id(&self, content: &str) -> Option<usize> {
        self.added
            .iter()
            .find(|a| a.content == content)
            .map(|a| a.id)
    }
    pub fn is_special(&self, id: usize) -> bool {
        self.added.iter().any(|a| a.id == id && a.special)
    }

    /// Encode text, splitting out added/special tokens wherever
    /// they appear literally (HF `tokenizers` behavior:
    /// `"<|endoftext|>"` in the input becomes id 0, not BPE pieces).
    pub fn encode(&self, text: &str) -> Result<Vec<usize>> {
        self.encode_inner(text, true)
    }

    /// Encode text treating added-token literals as ordinary text
    /// (tiktoken's `encode_ordinary`): for untrusted input where a
    /// literal `<|endoftext|>` must not become the special id.
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<usize>> {
        self.encode_inner(text, false)
    }

    fn encode_inner(&self, text: &str, parse_added: bool) -> Result<Vec<usize>> {
        let mut out = Vec::new();
        if !parse_added || self.added.is_empty() {
            self.encode_segment(text, &mut out)?;
            return Ok(out);
        }
        // Walk the text, carving out added tokens (longest match,
        // honoring single_word boundaries and lstrip/rstrip).
        let rest = text;
        let mut segment_start = 0usize; // byte offset in `rest` of pending plain text
        let mut i = 0usize;
        while i < rest.len() {
            if let Some(added) = self.match_added(rest, i) {
                let mut plain_end = i;
                if added.lstrip {
                    while plain_end > segment_start
                        && rest[..plain_end].ends_with(|c: char| c.is_whitespace())
                    {
                        plain_end -= rest[..plain_end].chars().last().unwrap().len_utf8();
                    }
                }
                self.encode_segment(&rest[segment_start..plain_end], &mut out)?;
                out.push(added.id);
                i += added.content.len();
                if added.rstrip {
                    while i < rest.len() {
                        let ch = rest[i..].chars().next().unwrap();
                        if !ch.is_whitespace() {
                            break;
                        }
                        i += ch.len_utf8();
                    }
                }
                segment_start = i;
            } else {
                i += rest[i..].chars().next().unwrap().len_utf8();
            }
        }
        self.encode_segment(&rest[segment_start..], &mut out)?;
        Ok(out)
    }

    fn match_added(&self, text: &str, at: usize) -> Option<&AddedToken> {
        self.added.iter().find(|added| {
            if !text[at..].starts_with(&added.content) {
                return false;
            }
            if added.single_word {
                let before_ok = text[..at]
                    .chars()
                    .last()
                    .map(|c| !(c.is_alphanumeric() || c == '_'))
                    .unwrap_or(true);
                let after = at + added.content.len();
                let after_ok = text[after..]
                    .chars()
                    .next()
                    .map(|c| !(c.is_alphanumeric() || c == '_'))
                    .unwrap_or(true);
                if !(before_ok && after_ok) {
                    return false;
                }
            }
            true
        })
    }

    /// Encode a segment with no added tokens in it.
    fn encode_segment(&self, text: &str, out: &mut Vec<usize>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let prefixed;
        let text = if self.add_prefix_space && !text.starts_with(' ') {
            prefixed = format!(" {text}");
            &prefixed
        } else {
            text
        };
        for piece in pre_tokenize(text, self.pre_tokenizer) {
            // ByteLevel: UTF-8 bytes -> alphabet chars -> initial ids.
            let mut ids: Vec<u32> = Vec::with_capacity(piece.len());
            for &byte in piece.as_bytes() {
                match self.byte_char_id[byte as usize] {
                    Some(id) => ids.push(id as u32),
                    None => match self.unk_id {
                        Some(unk) => ids.push(unk as u32),
                        None => {
                            return Err(err(format!(
                                "byte 0x{byte:02X} (alphabet char {:?}) missing from vocab and no unk_token",
                                self.byte_chars[byte as usize]
                            )))
                        }
                    },
                }
            }
            self.apply_merges(&mut ids);
            out.extend(ids.iter().map(|&id| id as usize));
        }
        Ok(())
    }

    /// Classic BPE: repeatedly merge the lowest-rank adjacent pair
    /// (all its occurrences, left to right) until no pair merges.
    fn apply_merges(&self, ids: &mut Vec<u32>) {
        while ids.len() > 1 {
            let mut best: Option<(u32, u32)> = None; // (rank, merged id) of best pair
            let mut best_pair: Option<(u32, u32)> = None;
            for pair in ids.windows(2) {
                if let Some(&(rank, merged)) = self.merges.get(&(pair[0], pair[1])) {
                    if best.map(|(r, _)| rank < r).unwrap_or(true) {
                        best = Some((rank, merged));
                        best_pair = Some((pair[0], pair[1]));
                    }
                }
            }
            let (Some((_, merged)), Some(pair)) = (best, best_pair) else {
                break;
            };
            let mut next = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == pair.0 && ids[i + 1] == pair.1 {
                    next.push(merged);
                    i += 2;
                } else {
                    next.push(ids[i]);
                    i += 1;
                }
            }
            *ids = next;
        }
    }

    /// Raw bytes for one token id: added/special tokens contribute
    /// their literal content; other tokens go through the inverse
    /// ByteLevel alphabet (chars outside the alphabet — which a
    /// well-formed ByteLevel vocab does not contain — pass through
    /// as their own UTF-8).
    pub fn token_bytes(&self, id: usize) -> Result<Vec<u8>> {
        let token = self
            .id_to_token
            .get(id)
            .ok_or_else(|| err(format!("token id {id} out of vocab range {}", self.vocab_size())))?;
        if self.added.iter().any(|a| a.id == id) {
            return Ok(token.clone().into_bytes());
        }
        let mut bytes = Vec::with_capacity(token.len());
        for ch in token.chars() {
            match self.char_to_byte.get(&ch) {
                Some(&byte) => bytes.push(byte),
                None => {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        Ok(bytes)
    }

    /// Decode ids to text. Special tokens render as their literal
    /// content unless `skip_special_tokens`. Invalid UTF-8 in the
    /// concatenated bytes is an error; use
    /// [`decode_lossy`](Self::decode_lossy) for generated text.
    pub fn decode(&self, ids: &[usize], skip_special_tokens: bool) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            if skip_special_tokens && self.is_special(id) {
                continue;
            }
            bytes.extend_from_slice(&self.token_bytes(id)?);
        }
        String::from_utf8(bytes)
            .map_err(|e| err(format!("decoded bytes are not valid UTF-8: {e}")))
    }

    /// Lossy decode for model output (partial UTF-8 becomes
    /// U+FFFD); out-of-vocab ids also become U+FFFD.
    pub fn decode_lossy(&self, ids: &[usize], skip_special_tokens: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if skip_special_tokens && self.is_special(id) {
                continue;
            }
            match self.token_bytes(id) {
                Ok(b) => bytes.extend_from_slice(&b),
                Err(_) => bytes.extend_from_slice("\u{FFFD}".as_bytes()),
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Streaming decoder: feed generated ids one at a time, get
    /// back the text that is complete so far (partial UTF-8 at a
    /// token boundary is held until the next token).
    pub fn incremental_decoder(&self, skip_special_tokens: bool) -> BpeIncrementalDecoder<'_> {
        BpeIncrementalDecoder {
            tokenizer: self,
            skip_special_tokens,
            pending: Vec::new(),
        }
    }
}

impl Tokenizer for BpeTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<usize>> {
        BpeTokenizer::encode(self, text)
    }
    fn decode(&self, ids: &[usize]) -> Result<String> {
        BpeTokenizer::decode(self, ids, false)
    }
    fn vocab_size(&self) -> usize {
        BpeTokenizer::vocab_size(self)
    }
}

/// See [`BpeTokenizer::incremental_decoder`].
pub struct BpeIncrementalDecoder<'a> {
    tokenizer: &'a BpeTokenizer,
    skip_special_tokens: bool,
    pending: Vec<u8>,
}

impl BpeIncrementalDecoder<'_> {
    pub fn push(&mut self, token: usize) -> String {
        if !(self.skip_special_tokens && self.tokenizer.is_special(token)) {
            match self.tokenizer.token_bytes(token) {
                Ok(bytes) => self.pending.extend_from_slice(&bytes),
                Err(_) => self.pending.extend_from_slice("\u{FFFD}".as_bytes()),
            }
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

fn parse_pre_tokenizer(value: Option<&json::Value>) -> Result<(PreTokenizer, bool)> {
    let Some(value) = value else {
        return Ok((PreTokenizer::None, false));
    };
    if value.is_null() {
        return Ok((PreTokenizer::None, false));
    }
    match value.get("type").and_then(|t| t.as_str()) {
        Some("ByteLevel") => {
            let use_regex = value
                .get("use_regex")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let add_prefix = value
                .get("add_prefix_space")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            Ok((
                if use_regex {
                    PreTokenizer::Gpt2
                } else {
                    PreTokenizer::None
                },
                add_prefix,
            ))
        }
        Some("Sequence") => {
            let parts = value
                .get("pretokenizers")
                .and_then(|p| p.as_arr())
                .ok_or_else(|| err("Sequence pre_tokenizer missing pretokenizers array"))?;
            if parts.len() != 2 {
                return Err(err(format!(
                    "unsupported Sequence pre_tokenizer with {} parts (only Split + ByteLevel)",
                    parts.len()
                )));
            }
            let (split, byte_level) = (&parts[0], &parts[1]);
            if split.get("type").and_then(|t| t.as_str()) != Some("Split")
                || byte_level.get("type").and_then(|t| t.as_str()) != Some("ByteLevel")
            {
                return Err(err(
                    "unsupported Sequence pre_tokenizer (only Split + ByteLevel)",
                ));
            }
            let pattern = split
                .get("pattern")
                .and_then(|p| p.get("Regex"))
                .and_then(|r| r.as_str())
                .ok_or_else(|| err("Split pre_tokenizer without a Regex pattern"))?;
            if pattern != GPT4_SPLIT_REGEX {
                return Err(err(format!(
                    "unsupported Split regex (only the GPT-4 pattern is implemented): {pattern}"
                )));
            }
            if split.get("behavior").and_then(|b| b.as_str()) != Some("Isolated")
                || split.get("invert").and_then(|b| b.as_bool()) != Some(true)
            {
                return Err(err(
                    "unsupported Split behavior (only Isolated + invert=true)",
                ));
            }
            if byte_level.get("use_regex").and_then(|v| v.as_bool()) != Some(false) {
                return Err(err(
                    "unsupported ByteLevel use_regex=true after Split (would double-split)",
                ));
            }
            let add_prefix = byte_level
                .get("add_prefix_space")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            Ok((PreTokenizer::Gpt4, add_prefix))
        }
        other => Err(err(format!(
            "unsupported pre_tokenizer type {other:?} (only ByteLevel, or Split+ByteLevel)"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Tiny synthetic tokenizer: byte alphabet subset + a few merges,
    /// so unit tests do not depend on the real 2.3 MB file.
    fn tiny_json() -> String {
        // Vocab: <|endoftext|>=0, then 'a','b','c','Ġ','h','e','l','o',
        // merges he, Ġh... ids assigned in listed order.
        let tokens = [
            "<|endoftext|>", "a", "b", "c", "Ġ", "h", "e", "l", "o", "he", "hel", "hell",
            "hello", "Ġhello", "ab", "abc",
        ];
        let vocab: Vec<String> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| format!("{t:?}:{i}"))
            .collect();
        format!(
            r#"{{"version":"1.0","added_tokens":[{{"id":0,"content":"<|endoftext|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}],"normalizer":null,"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}},"post_processor":null,"decoder":{{"type":"ByteLevel"}},"model":{{"type":"BPE","unk_token":null,"vocab":{{{}}},"merges":[["h","e"],["he","l"],["hel","l"],["hell","o"],["Ġ","hello"],["a","b"],["ab","c"]]}}}}"#,
            vocab.join(",")
        )
    }

    #[test]
    fn byte_alphabet_is_gpt2_mapping() {
        assert_eq!(byte_to_unicode(b' '), 'Ġ');
        assert_eq!(byte_to_unicode(b'\n'), 'Ċ');
        assert_eq!(byte_to_unicode(b'\t'), 'ĉ');
        assert_eq!(byte_to_unicode(b'!'), '!');
        assert_eq!(byte_to_unicode(b'~'), '~');
        assert_eq!(byte_to_unicode(0), 'Ā');
        assert_eq!(byte_to_unicode(0xAD), 'Ń'); // soft hyphen: first non-printable in A1.. range gap
        let table = byte_table();
        let mut seen = std::collections::HashSet::new();
        for ch in table {
            assert!(seen.insert(ch), "duplicate alphabet char {ch}");
        }
    }

    #[test]
    fn pre_tokenize_gpt2_cases() {
        let cases: &[(&str, &[&str])] = &[
            ("Hello world", &["Hello", " world"]),
            ("don't we're I'll", &["don", "'t", " we", "'re", " I", "'ll"]),
            ("a  b", &["a", " ", " b"]),
            ("a  ", &["a", "  "]),
            ("  hello", &[" ", " hello"]),
            ("123 4567", &["123", " 4567"]),
            ("hi!!! bye", &["hi", "!!!", " bye"]),
            ("a\n b", &["a", "\n", " b"]),
            ("中文 test", &["中文", " test"]),
            ("end.  Next", &["end", ".", " ", " Next"]),
        ];
        for (text, want) in cases {
            assert_eq!(pre_tokenize(text, PreTokenizer::Gpt2), *want, "{text:?}");
        }
    }

    #[test]
    fn pre_tokenize_gpt4_cases() {
        let cases: &[(&str, &[&str])] = &[
            ("Hello world", &["Hello", " world"]),
            ("DON'T", &["DON", "'T"]),
            ("1234567", &["123", "456", "7"]),
            ("a  b", &["a", " ", " b"]),
            ("hi!!!\nbye", &["hi", "!!!\n", "bye"]),
            ("line1\nline2", &["line", "1", "\n", "line", "2"]),
            ("  hello", &[" ", " hello"]),
            ("中文测试", &["中文测试"]),
        ];
        for (text, want) in cases {
            assert_eq!(pre_tokenize(text, PreTokenizer::Gpt4), *want, "{text:?}");
        }
    }

    #[test]
    fn tiny_encode_decode_roundtrip() {
        let tok = BpeTokenizer::from_json_str(&tiny_json()).unwrap();
        assert_eq!(tok.vocab_size(), 16);
        assert_eq!(tok.special_id("<|endoftext|>"), Some(0));
        assert_eq!(tok.encode("hello").unwrap(), vec![12]);
        assert_eq!(tok.encode(" hello").unwrap(), vec![13]);
        assert_eq!(tok.encode("abc").unwrap(), vec![15]);
        assert_eq!(tok.encode("<|endoftext|>").unwrap(), vec![0]);
        assert_eq!(tok.encode("a<|endoftext|>b").unwrap(), vec![1, 0, 2]);
        assert_eq!(tok.decode(&[13, 0, 15], false).unwrap(), " hello<|endoftext|>abc");
        assert_eq!(tok.decode(&[13, 0, 15], true).unwrap(), " helloabc");
        // Byte not in tiny vocab and no unk -> loud error, not a guess.
        assert!(tok.encode("z").is_err());
        assert!(tok.decode(&[999], false).is_err());
    }

    #[test]
    fn loader_rejects_unsupported_shapes() {
        let base = tiny_json();
        for (mutated, why) in [
            (base.replace("\"normalizer\":null", "\"normalizer\":{\"type\":\"Lowercase\"}"), "normalizer"),
            (base.replace("\"type\":\"BPE\"", "\"type\":\"WordPiece\""), "model type"),
            (base.replace("\"use_regex\":true", "\"use_regex\":false"), "use_regex false is fine actually"),
        ] {
            let result = BpeTokenizer::from_json_str(&mutated);
            if why.contains("fine") {
                assert!(result.is_ok(), "{why}");
            } else {
                assert!(result.is_err(), "{why} must be rejected");
            }
        }
        assert!(BpeTokenizer::from_json_str("{not json").is_err());
        assert!(BpeTokenizer::from_json_str("{}").is_err());
        // Merge product missing from vocab.
        let bad = base.replace("[\"a\",\"b\"]", "[\"a\",\"c\"]");
        assert!(BpeTokenizer::from_json_str(&bad).is_err());
    }

    fn real_tokenizer(rel: &str) -> Option<BpeTokenizer> {
        // Real SporePiece files live in the workspace next to the
        // morel-flow repo; in a standalone checkout they are absent
        // and these tests skip (the synthetic tests still cover the
        // machinery). Set MOREL_SPOREPIECE_DIR to point elsewhere.
        let dir = std::env::var_os("MOREL_SPOREPIECE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
            });
        let path = dir.join(rel);
        if !path.exists() {
            eprintln!("skipping real-tokenizer test: {} not found", path.display());
            return None;
        }
        Some(BpeTokenizer::from_file(&path).unwrap())
    }

    /// Reference ids generated by an independent Python
    /// implementation of the same spec (ByteLevel alphabet +
    /// GPT-2/GPT-4 pre-tokenize + rank merges) over the real files;
    /// see the C-line report. Round-trip alone would not catch a
    /// wrong-but-invertible encoding, these constants do.
    #[test]
    fn real_sporepiece_v1_reference_encodings() {
        let Some(tok) = real_tokenizer("sporepiece/tokenizer.json") else { return };
        assert_eq!(tok.vocab_size(), 32768);
        assert_eq!(tok.pre_tokenizer(), PreTokenizer::Gpt2);
        assert_eq!(tok.special_id("<|endoftext|>"), Some(0));
        assert_eq!(tok.token_to_id("Ġ"), Some(221));
        assert_eq!(tok.token_to_id("Ġthe"), Some(262));
        let cases: &[(&str, &[usize])] = &[
            ("Hello world", &[40, 16172, 1112]),
            ("Hello, world!", &[40, 16172, 12, 1112, 1]),
            (" the", &[262]),
            ("the", &[1293]),
            ("a", &[65]),
            (" ", &[221]),
            ("  hello  world  ", &[221, 19715, 79, 221, 1112, 2257]),
            ("don't", &[13993, 1800]),
            ("we're 12345", &[791, 4464, 2155, 31881]),
            ("1234567", &[22558, 3536, 8849]),
            ("中文测试", &[15983, 7159]),
            ("你好，世界！", &[1152, 1143, 363, 3507, 5682]),
            ("墨理AI 线性时间语言模型", &[7622, 931, 10035, 221, 20915, 2184, 5631, 6583]),
            ("Hello 世界 2026!", &[40, 16172, 221, 3507, 1534, 3481, 1]),
            ("line1\nline2\r\nline3", &[1723, 17, 199, 1723, 18, 202, 199, 1723, 19]),
            ("tabs\there", &[84, 11425, 198, 1886]),
            ("<|endoftext|>", &[0]),
            ("hi<|endoftext|>bye", &[6898, 0, 2463, 69]),
            ("The quick brown fox jumps over the lazy dog.",
             &[493, 3061, 7627, 19903, 636, 9130, 764, 262, 307, 26191, 3237, 14]),
            ("def main():\n    return 42", &[9926, 1376, 8, 2758, 199, 10457, 2883, 11938]),
            ("café naïve", &[67, 2373, 3244, 18423, 27994, 305]),
            ("😀 emoji test", &[5326, 247, 223, 914, 79, 12207, 1372]),
            ("   ", &[10457]),
            ("\n\n", &[10772]),
            ("end.  Next sentence.", &[550, 14, 221, 12333, 8169, 14]),
        ];
        for (text, want) in cases {
            let ids = tok.encode(text).unwrap();
            assert_eq!(ids, *want, "encode {text:?}");
            assert_eq!(tok.decode(&ids, false).unwrap(), *text, "roundtrip {text:?}");
        }
        // Ordinary encoding must not produce the special id.
        let ordinary = tok.encode_ordinary("<|endoftext|>").unwrap();
        assert!(!ordinary.contains(&0));
        assert_eq!(tok.decode(&ordinary, false).unwrap(), "<|endoftext|>");
    }

    #[test]
    fn real_sporepiece_v2_reference_encodings() {
        let Some(tok) = real_tokenizer("sporepiece-v2/out/tokenizer.json") else { return };
        assert_eq!(tok.vocab_size(), 131072);
        assert_eq!(tok.pre_tokenizer(), PreTokenizer::Gpt4);
        assert_eq!(tok.special_id("<|endoftext|>"), Some(0));
        assert_eq!(tok.special_id("<|im_start|>"), Some(4));
        let cases: &[(&str, &[usize])] = &[
            ("Hello world", &[82023, 3833]),
            ("Hello, world!", &[82023, 171, 3833, 160]),
            (" the", &[463]),
            ("1234567", &[20490, 56794, 182]),
            ("中文测试", &[15465, 15330]),
            ("你好，世界！", &[5420, 59389, 1099]),
            ("墨理AI 线性时间语言模型", &[13681, 1266, 30135, 380, 123024, 2695, 15966, 30267]),
            ("def main():\n    return 42", &[31431, 4076, 167, 21190, 6283, 7843, 380, 9215]),
            ("😀 emoji test", &[27621, 82383, 4915, 3638]),
            ("\n\n", &[358, 358]),
        ];
        for (text, want) in cases {
            let ids = tok.encode(text).unwrap();
            assert_eq!(ids, *want, "encode {text:?}");
            assert_eq!(tok.decode(&ids, false).unwrap(), *text, "roundtrip {text:?}");
        }
        let ids = tok.encode("<|im_start|>user").unwrap();
        assert_eq!(ids[0], 4);
        assert_eq!(tok.decode(&ids, true).unwrap(), "user");
    }

    #[test]
    fn incremental_decoder_holds_partial_utf8() {
        let Some(tok) = real_tokenizer("sporepiece/tokenizer.json") else { return };
        let ids = tok.encode("中文测试 hello").unwrap();
        let mut dec = tok.incremental_decoder(false);
        let mut text = String::new();
        for id in &ids {
            text.push_str(&dec.push(*id));
        }
        text.push_str(&dec.finish());
        assert_eq!(text, "中文测试 hello");
    }
}
