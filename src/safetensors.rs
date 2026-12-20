//! Hand-written, zero-dependency [safetensors] reader/writer.
//!
//! Format (all integers little-endian):
//!
//! ```text
//! header_len u64 | header JSON (header_len bytes) | tensor data
//! header JSON: {
//!   "__metadata__": { "<key>": "<value>", ... },          // optional
//!   "<name>": { "dtype": "F32", "shape": [..],
//!               "data_offsets": [start, end] },           // per tensor
//!   ...
//! }
//! ```
//!
//! `data_offsets` are relative to the start of the data section (the
//! byte right after the header). This module implements the format
//! from scratch — minimal strict JSON parser included — because the
//! crate has zero Rust dependencies on purpose (see `Cargo.toml`).
//!
//! [safetensors]: https://github.com/huggingface/safetensors
//!
//! # Relation to the crate's own formats
//!
//! - **MFSD** (`crate::nn::save_state_dict` /
//!   `crate::nn::load_state_dict_file`): the crate's own weights-only
//!   state-dict file, f32 only, no metadata. Safetensors is the
//!   interchange equivalent (HF/PyTorch ecosystem). The two convert
//!   through the shared in-memory form `Vec<(String, Tensor)>`;
//!   [`convert_mfsd_to_safetensors`] / [`convert_safetensors_to_mfsd`]
//!   do exactly that. Going safetensors -> MFSD widens bf16/f16/int
//!   tensors to f32 (MFSD cannot represent anything else).
//! - **MFCK** (`crate::train` checkpoints): a *training* checkpoint —
//!   weights plus AdamW moments, step/RNG/schedule state and a CRC.
//!   Safetensors carries none of that, so there is deliberately **no**
//!   direct MFCK <-> safetensors conversion: it would silently drop
//!   the optimizer state and make exact resume impossible. To export
//!   weights from a training run, take the model's `state_dict()`
//!   (see `crate::nn::Module::state_dict`) and
//!   [`save_safetensors`] it; to import weights, [`load_safetensors`]
//!   and feed the result to `Module::load_state_dict`. Resume always
//!   goes through MFCK (or MFTE for PyTorch, `crate::torch_import`).
//!
//! # Dtypes
//!
//! Reading supports F32/F64/BF16/F16/I64/I32/I16/I8/U64/U32/U16/U8/
//! BOOL at the raw level ([`SafeTensorsFile::get`] / [`RawTensor`],
//! byte-exact). Anything else (F8 variants, ...) is an explicit
//! `Err` naming the tensor and dtype, never a silent reinterpretation.
//!
//! Converting to the framework [`Tensor`] (which is f32-master with an
//! optional bf16 tag, see `crate::tensor::DType`) widens every dtype
//! to f32. F32/BF16/F16/I32/I16/I8/U16/U8/BOOL widen exactly;
//! F64/I64/U32/U64 values that are not exactly representable in f32
//! are an `Err` unless [`LoadOptions::allow_lossy`] is set — loading
//! a checkpoint must not silently change values. BOOL bytes other
//! than 0/1 are an `Err` on conversion (raw reads still return them).
//!
//! Writing a state dict writes F32 tensors as `F32` and bf16-tagged
//! tensors as `BF16`; [`SaveOptions::force_dtype`] can force
//! F32/BF16/F16 for the whole file. Other dtypes can be written via
//! the raw API ([`save_raw_safetensors`]).
//!
//! # Safety / long-run behaviour
//!
//! Every malformed input is an `Err`, never a panic: header length
//! cap ([`MAX_HEADER_LEN`]), header past EOF, invalid UTF-8/JSON,
//! duplicate keys (top level, per-tensor fields, metadata), unknown
//! dtype/fields, negative or non-integer shape/offset numbers, shape
//! product overflow, `data_offsets` out of bounds / length mismatch
//! with shape*dtype / overlapping tensor ranges, truncated data.
//! Gaps between tensor ranges and trailing bytes after the last
//! tensor are tolerated (some writers pad for alignment); overlaps
//! are not (shared tensors are not representable in safetensors).
//!
//! [`SafeTensorsFile::open`] memory-maps the file read-only on Unix
//! (same hand-written FFI approach as `crate::data::MmapTokens`);
//! tensor bytes are views into the mapping, zero-copy until a
//! conversion to [`Tensor`] copies them out. On non-Unix targets the
//! file is read into RAM instead — explicit via
//! [`SafeTensorsFile::IS_MMAP_BACKED`] /
//! [`SafeTensorsFile::is_mmap_backed`]. As with any mmap, the file
//! must not be truncated or rewritten while mapped (truncation is
//! `SIGBUS` on access, not an `Err`); `open` re-stats after mapping
//! to catch a size change during open.
//!
//! Writes are atomic: stream to a tmp sibling, fsync, rename over the
//! target, fsync the directory (via `crate::stability`, the same
//! commit path as MFCK checkpoints). A crash mid-save leaves the
//! previous file intact. Note the rename-replaces-existing guarantee
//! is the Unix one inherited from `crate::stability`.

use std::collections::HashSet;
use std::io::Write;
use std::path::Path;

use crate::bf16::Bf16;
use crate::error::{Error, Result};
use crate::tensor::{DType, Tensor};

/// Upper bound on the JSON header size accepted by the reader.
/// Real headers are kilobytes (one small object per tensor); 100 MiB
/// is far beyond any real model and stops a corrupt length prefix
/// from demanding a huge allocation. The writer enforces the same
/// bound so it never produces a file this reader would reject.
pub const MAX_HEADER_LEN: usize = 100 * 1024 * 1024;

/// Upper bound on tensor rank accepted by the reader/writer.
pub const MAX_NDIM: usize = 64;

fn bad(msg: String) -> Error {
    Error::InvalidArgument(format!("safetensors: {msg}"))
}

// ---------------------------------------------------------------------
// Dtypes
// ---------------------------------------------------------------------

/// A safetensors element type. Wider than the framework
/// [`crate::tensor::DType`] (F32/Bf16 only): files in the wild carry
/// f16 checkpoints, integer buffers (`num_batches_tracked`), bool
/// masks, and so on, and the raw API preserves all of them.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum SafeDType {
    F32,
    F64,
    BF16,
    F16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
}

impl SafeDType {
    /// The header spelling (`"F32"`, `"BF16"`, `"BOOL"`, ...).
    pub fn as_str(self) -> &'static str {
        match self {
            SafeDType::F32 => "F32",
            SafeDType::F64 => "F64",
            SafeDType::BF16 => "BF16",
            SafeDType::F16 => "F16",
            SafeDType::I64 => "I64",
            SafeDType::I32 => "I32",
            SafeDType::I16 => "I16",
            SafeDType::I8 => "I8",
            SafeDType::U64 => "U64",
            SafeDType::U32 => "U32",
            SafeDType::U16 => "U16",
            SafeDType::U8 => "U8",
            SafeDType::Bool => "BOOL",
        }
    }

    /// Parse a header dtype string. Unknown spellings (F8_E4M3,
    /// F8_E5M2, ...) are an explicit `Err`, never a guess.
    pub fn parse(s: &str) -> Result<SafeDType> {
        Ok(match s {
            "F32" => SafeDType::F32,
            "F64" => SafeDType::F64,
            "BF16" => SafeDType::BF16,
            "F16" => SafeDType::F16,
            "I64" => SafeDType::I64,
            "I32" => SafeDType::I32,
            "I16" => SafeDType::I16,
            "I8" => SafeDType::I8,
            "U64" => SafeDType::U64,
            "U32" => SafeDType::U32,
            "U16" => SafeDType::U16,
            "U8" => SafeDType::U8,
            "BOOL" => SafeDType::Bool,
            other => {
                return Err(bad(format!(
                    "unsupported dtype {other:?} (supported: F32 F64 BF16 F16 \
                     I64 I32 I16 I8 U64 U32 U16 U8 BOOL)"
                )))
            }
        })
    }

    pub fn byte_size(self) -> usize {
        match self {
            SafeDType::F64 | SafeDType::I64 | SafeDType::U64 => 8,
            SafeDType::F32 | SafeDType::I32 | SafeDType::U32 => 4,
            SafeDType::BF16 | SafeDType::F16 | SafeDType::I16 | SafeDType::U16 => 2,
            SafeDType::I8 | SafeDType::U8 | SafeDType::Bool => 1,
        }
    }
}

// ---------------------------------------------------------------------
// f16 <-> f32 (hand-written; subnormals, Inf, NaN, RNE)
// ---------------------------------------------------------------------

/// Widen an IEEE-754 binary16 bit pattern to f32. Exact for every
/// input, including subnormals; Inf stays Inf, NaN stays NaN with
/// sign and payload preserved (payload shifted into the f32 mantissa).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let out: u32 = if exp == 0x1f {
        // Inf (frac == 0) or NaN (payload preserved).
        (sign << 31) | 0x7f80_0000 | (frac << 13)
    } else if exp == 0 {
        if frac == 0 {
            sign << 31 // signed zero
        } else {
            // Subnormal: value = frac * 2^-24. Normalize by shifting
            // the leading 1 into the implicit-bit position.
            let mut e: i32 = -14;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff; // drop the now-implicit leading 1
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else {
        (sign << 31) | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

/// Narrow an f32 to IEEE-754 binary16 bits, round-to-nearest-even
/// (the PyTorch/hardware `float16` cast). Overflow rounds to Inf,
/// underflow to subnormal or signed zero; NaN becomes a quiet NaN
/// with sign preserved (never Inf).
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    if v.is_nan() {
        // Keep sign + top payload bits, force the quiet bit so the
        // result can never collapse to Inf.
        return sign | 0x7e00 | (((bits >> 13) & 0x1ff) as u16);
    }
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00; // Inf
    }
    let e = exp - 127; // unbiased exponent; value = 1.frac * 2^e
    if e >= 16 {
        return sign | 0x7c00; // >= 65536 always rounds to Inf
    }
    if e >= -14 {
        // Normal f16 (or rounding up into Inf at the top edge:
        // 65520 is the RNE threshold, handled by the carry below).
        let mut mant = frac >> 13;
        let rem = frac & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && mant & 1 == 1) {
            mant += 1;
            if mant == 0x400 {
                // Carried out of the mantissa: bump exponent. At
                // e == 15 this produces exp field 31 = Inf, which
                // is exactly the RNE overflow behaviour.
                return sign | (((e + 16) as u16) << 10);
            }
        }
        return sign | (((e + 15) as u16) << 10) | (mant as u16);
    }
    if e < -25 {
        // Below half of the smallest subnormal (2^-25): rounds to
        // signed zero. (e == -25 exactly is the tie, handled below
        // by the general subnormal path with shift 24.)
        return sign;
    }
    // Subnormal f16: value = (2^23 + frac) * 2^(e-23), and the f16
    // subnormal quantum is 2^-24, so the stored integer is
    // (2^23 + frac) >> (-e - 1) with RNE on the dropped bits.
    // e in [-25, -15] here, so shift in [14, 24].
    let m = 0x80_0000u32 | frac;
    let shift = (-e - 1) as u32;
    let mut out = m >> shift;
    let rem = m & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    if rem > half || (rem == half && out & 1 == 1) {
        out += 1; // may carry into the smallest normal (0x400): correct
    }
    sign | (out as u16)
}

// ---------------------------------------------------------------------
// Minimal strict JSON parser (objects / strings / numbers / arrays /
// true / false / null). Object key order and duplicates are preserved
// so the schema layer can reject duplicate keys explicitly.
// ---------------------------------------------------------------------

#[derive(Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    /// Raw number token, grammar-validated; interpreted by callers.
    Num(String),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn as_obj(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Obj(pairs) => Some(pairs),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    /// Strict non-negative integer: digits only (no sign, fraction or
    /// exponent), no overflow. Shape dims and offsets must be this.
    fn as_u64(&self) -> Option<u64> {
        let raw = match self {
            Json::Num(raw) => raw,
            _ => return None,
        };
        if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let mut v: u64 = 0;
        for b in raw.bytes() {
            v = v.checked_mul(10)?.checked_add((b - b'0') as u64)?;
        }
        Some(v)
    }
}

const MAX_JSON_DEPTH: usize = 32;

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn err(&self, what: &str) -> Error {
        bad(format!("header JSON error at byte {}: {what}", self.pos))
    }
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }
    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }
    fn expect(&mut self, byte: u8) -> Result<()> {
        self.skip_ws();
        if self.peek() == Some(byte) {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.err(&format!("expected {:?}", byte as char)))
        }
    }
    fn parse_document(&mut self) -> Result<Json> {
        let value = self.parse_value(0)?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(self.err("trailing bytes after JSON value"));
        }
        Ok(value)
    }
    fn parse_value(&mut self, depth: usize) -> Result<Json> {
        if depth > MAX_JSON_DEPTH {
            return Err(self.err("nesting too deep"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth),
            Some(b'[') => self.parse_array(depth),
            Some(b'"') => Ok(Json::Str(self.parse_string()?)),
            Some(b't') => self.parse_literal("true", Json::Bool(true)),
            Some(b'f') => self.parse_literal("false", Json::Bool(false)),
            Some(b'n') => self.parse_literal("null", Json::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            _ => Err(self.err("unexpected character")),
        }
    }
    fn parse_literal(&mut self, literal: &str, value: Json) -> Result<Json> {
        if self.bytes.len() - self.pos >= literal.len()
            && &self.bytes[self.pos..self.pos + literal.len()] == literal.as_bytes()
        {
            self.pos += literal.len();
            Ok(value)
        } else {
            Err(self.err("invalid literal"))
        }
    }
    fn parse_object(&mut self, depth: usize) -> Result<Json> {
        self.expect(b'{')?;
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Json::Obj(pairs));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("object key must be a string"));
            }
            let key = self.parse_string()?;
            self.expect(b':')?;
            let value = self.parse_value(depth + 1)?;
            pairs.push((key, value));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Json::Obj(pairs));
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
    }
    fn parse_array(&mut self, depth: usize) -> Result<Json> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.parse_value(depth + 1)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Json::Arr(items));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }
    fn parse_hex4(&mut self) -> Result<u32> {
        if self.bytes.len() - self.pos < 4 {
            return Err(self.err("truncated \\u escape"));
        }
        let mut v: u32 = 0;
        for i in 0..4 {
            let b = self.bytes[self.pos + i];
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (b - b'a' + 10) as u32,
                b'A'..=b'F' => (b - b'A' + 10) as u32,
                _ => return Err(self.err("invalid hex digit in \\u escape")),
            };
            v = (v << 4) | digit;
        }
        self.pos += 4;
        Ok(v)
    }
    fn parse_string(&mut self) -> Result<String> {
        // Caller checked the opening quote. The header was validated
        // as UTF-8 before parsing, so unescaped bytes can be copied
        // verbatim (multi-byte sequences stay intact); escapes are
        // decoded to chars and re-encoded.
        self.pos += 1; // opening quote
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(b) = self.peek() else {
                return Err(self.err("unterminated string"));
            };
            match b {
                b'"' => {
                    self.pos += 1;
                    return String::from_utf8(out)
                        .map_err(|_| self.err("string is not valid UTF-8"));
                }
                b'\\' => {
                    self.pos += 1;
                    let Some(esc) = self.peek() else {
                        return Err(self.err("unterminated escape"));
                    };
                    self.pos += 1;
                    let ch = match esc {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{0008}',
                        b'f' => '\u{000c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let first = self.parse_hex4()?;
                            if (0xd800..0xdc00).contains(&first) {
                                // High surrogate: a low one must follow.
                                if self.peek() == Some(b'\\')
                                    && self.bytes.get(self.pos + 1) == Some(&b'u')
                                {
                                    self.pos += 2;
                                    let second = self.parse_hex4()?;
                                    if !(0xdc00..0xe000).contains(&second) {
                                        return Err(
                                            self.err("high surrogate not followed by low surrogate")
                                        );
                                    }
                                    let cp = 0x10000
                                        + ((first - 0xd800) << 10)
                                        + (second - 0xdc00);
                                    char::from_u32(cp)
                                        .ok_or_else(|| self.err("invalid surrogate pair"))?
                                } else {
                                    return Err(self.err("lone high surrogate in string"));
                                }
                            } else if (0xdc00..0xe000).contains(&first) {
                                return Err(self.err("lone low surrogate in string"));
                            } else {
                                char::from_u32(first)
                                    .ok_or_else(|| self.err("invalid \\u escape"))?
                            }
                        }
                        _ => return Err(self.err("invalid escape")),
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                0x00..=0x1f => {
                    return Err(self.err("unescaped control character in string"));
                }
                _ => {
                    out.push(b);
                    self.pos += 1;
                }
            }
        }
    }
    fn parse_number(&mut self) -> Result<Json> {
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
            _ => return Err(self.err("invalid number")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("invalid number: fraction needs digits"));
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
                return Err(self.err("invalid number: exponent needs digits"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        // Number tokens are pure ASCII by construction.
        Ok(Json::Num(
            String::from_utf8_lossy(&self.bytes[start..self.pos]).into_owned(),
        ))
    }
}

/// Append `s` to `out` as a JSON string literal (quotes included).
/// Non-ASCII is emitted as raw UTF-8, which JSON allows and every
/// safetensors reader accepts.
fn write_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

// ---------------------------------------------------------------------
// Header schema
// ---------------------------------------------------------------------

/// One tensor's header entry: name, dtype, shape, and its byte range
/// within the data section (`data_offsets`, relative to the first
/// byte after the header).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: SafeDType,
    pub shape: Vec<usize>,
    pub data_offsets: (usize, usize),
}

impl TensorInfo {
    /// Element count (product of shape; 1 for a scalar `[]`, 0 if any
    /// dim is 0). Validated at parse time, so this cannot overflow.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn byte_len(&self) -> usize {
        self.data_offsets.1 - self.data_offsets.0
    }
}

fn check_no_dup_keys(pairs: &[(String, Json)], what: &str) -> Result<()> {
    let mut seen: HashSet<&str> = HashSet::with_capacity(pairs.len());
    for (key, _) in pairs {
        if !seen.insert(key.as_str()) {
            return Err(bad(format!("duplicate key {key:?} in {what}")));
        }
    }
    Ok(())
}

fn checked_numel(shape: &[usize], name: &str) -> Result<usize> {
    let mut numel: usize = 1;
    for &dim in shape {
        numel = numel.checked_mul(dim).ok_or_else(|| {
            bad(format!(
                "tensor {name:?}: shape {shape:?} element count overflows usize"
            ))
        })?;
    }
    Ok(numel)
}

/// Parse and fully validate a whole safetensors file held in memory
/// (or mapped). Returns `(tensor infos in header order, metadata,
/// data-section start offset)`. Every structural problem is an
/// `Err`; nothing here can panic on adversarial input.
fn parse_file(
    bytes: &[u8],
) -> Result<(Vec<TensorInfo>, Vec<(String, String)>, usize)> {
    if bytes.len() < 8 {
        return Err(bad(format!(
            "truncated file: {} bytes, need at least the 8-byte header length",
            bytes.len()
        )));
    }
    let header_len_u64 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    if header_len_u64 > MAX_HEADER_LEN as u64 {
        return Err(bad(format!(
            "header length {header_len_u64} exceeds limit {MAX_HEADER_LEN}"
        )));
    }
    let header_len = header_len_u64 as usize;
    let data_start = 8usize.checked_add(header_len).ok_or_else(|| {
        bad("header length overflows usize".into())
    })?;
    if data_start > bytes.len() {
        return Err(bad(format!(
            "truncated file: header claims {header_len} bytes but file is {} bytes",
            bytes.len()
        )));
    }
    let header_bytes = &bytes[8..data_start];
    let header_str = std::str::from_utf8(header_bytes)
        .map_err(|_| bad("header is not valid UTF-8".into()))?;
    let mut parser = JsonParser {
        bytes: header_str.as_bytes(),
        pos: 0,
    };
    let root = parser.parse_document()?;
    let pairs = root
        .as_obj()
        .ok_or_else(|| bad("header JSON must be an object".into()))?;
    check_no_dup_keys(pairs, "header")?;

    let data_len = bytes.len() - data_start;
    let mut infos: Vec<TensorInfo> = Vec::new();
    let mut metadata: Vec<(String, String)> = Vec::new();
    for (name, value) in pairs {
        if name == "__metadata__" {
            let meta_pairs = value.as_obj().ok_or_else(|| {
                bad("__metadata__ must be an object of string -> string".into())
            })?;
            check_no_dup_keys(meta_pairs, "__metadata__")?;
            for (key, val) in meta_pairs {
                let val = val.as_str().ok_or_else(|| {
                    bad(format!("__metadata__[{key:?}] must be a string"))
                })?;
                metadata.push((key.clone(), val.to_string()));
            }
            continue;
        }
        if name.is_empty() {
            return Err(bad("tensor name must not be empty".into()));
        }
        let fields = value.as_obj().ok_or_else(|| {
            bad(format!("tensor {name:?}: entry must be an object"))
        })?;
        check_no_dup_keys(fields, &format!("tensor {name:?} entry"))?;
        let mut dtype: Option<SafeDType> = None;
        let mut shape: Option<Vec<usize>> = None;
        let mut offsets: Option<(usize, usize)> = None;
        for (field, field_value) in fields {
            match field.as_str() {
                "dtype" => {
                    let s = field_value.as_str().ok_or_else(|| {
                        bad(format!("tensor {name:?}: dtype must be a string"))
                    })?;
                    dtype = Some(SafeDType::parse(s).map_err(|e| match e {
                        Error::InvalidArgument(m) => {
                            Error::InvalidArgument(format!("{m} (tensor {name:?})"))
                        }
                        other => other,
                    })?);
                }
                "shape" => {
                    let dims = match field_value {
                        Json::Arr(dims) => dims,
                        _ => {
                            return Err(bad(format!(
                                "tensor {name:?}: shape must be an array"
                            )))
                        }
                    };
                    if dims.len() > MAX_NDIM {
                        return Err(bad(format!(
                            "tensor {name:?}: rank {} exceeds limit {MAX_NDIM}",
                            dims.len()
                        )));
                    }
                    let mut parsed = Vec::with_capacity(dims.len());
                    for dim in dims {
                        let dim = dim.as_u64().ok_or_else(|| {
                            bad(format!(
                                "tensor {name:?}: shape dims must be non-negative integers"
                            ))
                        })?;
                        parsed.push(usize::try_from(dim).map_err(|_| {
                            bad(format!(
                                "tensor {name:?}: shape dim {dim} overflows usize"
                            ))
                        })?);
                    }
                    shape = Some(parsed);
                }
                "data_offsets" => {
                    let pair = match field_value {
                        Json::Arr(pair) if pair.len() == 2 => pair,
                        _ => {
                            return Err(bad(format!(
                                "tensor {name:?}: data_offsets must be [start, end]"
                            )))
                        }
                    };
                    let mut parsed = [0usize; 2];
                    for (slot, item) in parsed.iter_mut().zip(pair.iter()) {
                        let v = item.as_u64().ok_or_else(|| {
                            bad(format!(
                                "tensor {name:?}: data_offsets must be non-negative integers"
                            ))
                        })?;
                        *slot = usize::try_from(v).map_err(|_| {
                            bad(format!(
                                "tensor {name:?}: data_offset {v} overflows usize"
                            ))
                        })?;
                    }
                    offsets = Some((parsed[0], parsed[1]));
                }
                other => {
                    return Err(bad(format!(
                        "tensor {name:?}: unknown field {other:?} \
                         (expected dtype/shape/data_offsets)"
                    )));
                }
            }
        }
        let dtype = dtype
            .ok_or_else(|| bad(format!("tensor {name:?}: missing dtype")))?;
        let shape = shape
            .ok_or_else(|| bad(format!("tensor {name:?}: missing shape")))?;
        let (start, end) = offsets
            .ok_or_else(|| bad(format!("tensor {name:?}: missing data_offsets")))?;
        if start > end {
            return Err(bad(format!(
                "tensor {name:?}: data_offsets start {start} > end {end}"
            )));
        }
        if end > data_len {
            return Err(bad(format!(
                "tensor {name:?}: data_offsets end {end} exceeds data section \
                 length {data_len} (truncated file?)"
            )));
        }
        let numel = checked_numel(&shape, name)?;
        let expected = numel.checked_mul(dtype.byte_size()).ok_or_else(|| {
            bad(format!(
                "tensor {name:?}: shape {shape:?} x {} bytes overflows usize",
                dtype.as_str()
            ))
        })?;
        if end - start != expected {
            return Err(bad(format!(
                "tensor {name:?}: data_offsets span {} bytes but shape {shape:?} \
                 x {} needs {expected}",
                end - start,
                dtype.as_str()
            )));
        }
        infos.push(TensorInfo {
            name: name.clone(),
            dtype,
            shape,
            data_offsets: (start, end),
        });
    }

    // Overlap check over non-empty ranges (empty tensors may share
    // an offset freely). Gaps are tolerated; overlaps are not —
    // safetensors cannot represent shared storage, so an overlap
    // means a corrupt or hand-crafted file.
    let mut ranges: Vec<(usize, usize, &str)> = infos
        .iter()
        .filter(|info| info.data_offsets.0 < info.data_offsets.1)
        .map(|info| (info.data_offsets.0, info.data_offsets.1, info.name.as_str()))
        .collect();
    ranges.sort_by_key(|&(start, _, _)| start);
    for window in ranges.windows(2) {
        let (_, prev_end, prev_name) = window[0];
        let (start, _, name) = window[1];
        if start < prev_end {
            return Err(bad(format!(
                "tensors {prev_name:?} and {name:?} have overlapping data_offsets"
            )));
        }
    }
    Ok((infos, metadata, data_start))
}

// ---------------------------------------------------------------------
// Decode to f32 / encode from f32
// ---------------------------------------------------------------------

fn lossy_err(name: &str, dtype: SafeDType, index: usize) -> Error {
    bad(format!(
        "tensor {name:?}: {} value at index {index} is not exactly \
         representable in f32; set LoadOptions::allow_lossy to convert anyway",
        dtype.as_str()
    ))
}

/// Decode little-endian `bytes` of `dtype` to f32 values. Length was
/// validated against shape at parse time; re-checked here so the raw
/// API is safe standalone. See module docs for the exactness policy.
fn decode_to_f32(
    name: &str,
    dtype: SafeDType,
    bytes: &[u8],
    allow_lossy: bool,
) -> Result<Vec<f32>> {
    let size = dtype.byte_size();
    if bytes.len() % size != 0 {
        return Err(bad(format!(
            "tensor {name:?}: {} bytes is not a multiple of {} element size {size}",
            bytes.len(),
            dtype.as_str()
        )));
    }
    let numel = bytes.len() / size;
    let mut out: Vec<f32> = Vec::new();
    out.try_reserve_exact(numel).map_err(|_| {
        bad(format!(
            "tensor {name:?}: cannot allocate {numel} f32 values"
        ))
    })?;
    macro_rules! chunks {
        ($n:expr) => {
            bytes.chunks_exact($n)
        };
    }
    match dtype {
        SafeDType::F32 => {
            for c in chunks!(4) {
                out.push(f32::from_le_bytes(c.try_into().unwrap()));
            }
        }
        SafeDType::F64 => {
            for (i, c) in chunks!(8).enumerate() {
                let v = f64::from_le_bytes(c.try_into().unwrap());
                let narrowed = v as f32;
                if !allow_lossy && !(v.is_nan() && narrowed.is_nan()) && narrowed as f64 != v {
                    return Err(lossy_err(name, dtype, i));
                }
                out.push(narrowed);
            }
        }
        SafeDType::BF16 => {
            for c in chunks!(2) {
                out.push(Bf16::from_bits(u16::from_le_bytes(c.try_into().unwrap())).to_f32());
            }
        }
        SafeDType::F16 => {
            for c in chunks!(2) {
                out.push(f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())));
            }
        }
        SafeDType::I64 => {
            for (i, c) in chunks!(8).enumerate() {
                let v = i64::from_le_bytes(c.try_into().unwrap());
                let narrowed = v as f32;
                if !allow_lossy && narrowed as i64 != v {
                    return Err(lossy_err(name, dtype, i));
                }
                out.push(narrowed);
            }
        }
        SafeDType::U64 => {
            for (i, c) in chunks!(8).enumerate() {
                let v = u64::from_le_bytes(c.try_into().unwrap());
                let narrowed = v as f32;
                if !allow_lossy && narrowed as u64 != v {
                    return Err(lossy_err(name, dtype, i));
                }
                out.push(narrowed);
            }
        }
        SafeDType::I32 => {
            for c in chunks!(4) {
                out.push(i32::from_le_bytes(c.try_into().unwrap()) as f32);
            }
        }
        SafeDType::U32 => {
            for (i, c) in chunks!(4).enumerate() {
                let v = u32::from_le_bytes(c.try_into().unwrap());
                let narrowed = v as f32;
                if !allow_lossy && narrowed as u64 != v as u64 {
                    return Err(lossy_err(name, dtype, i));
                }
                out.push(narrowed);
            }
        }
        SafeDType::I16 => {
            for c in chunks!(2) {
                out.push(i16::from_le_bytes(c.try_into().unwrap()) as f32);
            }
        }
        SafeDType::U16 => {
            for c in chunks!(2) {
                out.push(u16::from_le_bytes(c.try_into().unwrap()) as f32);
            }
        }
        SafeDType::I8 => {
            for &b in bytes {
                out.push(b as i8 as f32);
            }
        }
        SafeDType::U8 => {
            for &b in bytes {
                out.push(b as f32);
            }
        }
        SafeDType::Bool => {
            for (i, &b) in bytes.iter().enumerate() {
                match b {
                    0 => out.push(0.0),
                    1 => out.push(1.0),
                    other => {
                        return Err(bad(format!(
                            "tensor {name:?}: BOOL byte at index {i} is {other}, \
                             expected 0 or 1"
                        )))
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Encode f32 values as little-endian `dtype` bytes appended to
/// `out`. Only F32/BF16/F16 are encodable from framework tensors;
/// callers validate that before streaming a file.
fn encode_from_f32(dtype: SafeDType, values: &[f32], out: &mut Vec<u8>) {
    match dtype {
        SafeDType::F32 => {
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        SafeDType::BF16 => {
            for &v in values {
                out.extend_from_slice(&Bf16::from_f32(v).to_bits().to_le_bytes());
            }
        }
        SafeDType::F16 => {
            for &v in values {
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        }
        _ => unreachable!("encode_from_f32 called with non-float dtype"),
    }
}

// ---------------------------------------------------------------------
// Raw tensor (byte-exact, any supported dtype)
// ---------------------------------------------------------------------

/// A tensor as stored in the file: dtype + shape + little-endian
/// bytes, no conversion. This is the lossless level of the API —
/// integer/bool/f16 tensors round-trip byte-for-byte through it even
/// though the framework [`Tensor`] cannot hold them natively.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawTensor {
    pub dtype: SafeDType,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl RawTensor {
    /// Validate `data.len() == numel(shape) * dtype.byte_size()`
    /// (with overflow checks) and build.
    pub fn new(dtype: SafeDType, shape: Vec<usize>, data: Vec<u8>) -> Result<RawTensor> {
        if shape.len() > MAX_NDIM {
            return Err(bad(format!(
                "rank {} exceeds limit {MAX_NDIM}",
                shape.len()
            )));
        }
        let numel = checked_numel(&shape, "<raw>")?;
        let expected = numel.checked_mul(dtype.byte_size()).ok_or_else(|| {
            bad(format!(
                "shape {shape:?} x {} bytes overflows usize",
                dtype.as_str()
            ))
        })?;
        if data.len() != expected {
            return Err(bad(format!(
                "raw tensor: {} data bytes but shape {shape:?} x {} needs {expected}",
                data.len(),
                dtype.as_str()
            )));
        }
        Ok(RawTensor { dtype, shape, data })
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Widen to f32 values (exactness policy: module docs).
    pub fn to_f32_vec(&self, allow_lossy: bool) -> Result<Vec<f32>> {
        decode_to_f32("<raw>", self.dtype, &self.data, allow_lossy)
    }

    /// Widen to a CPU framework tensor.
    pub fn to_tensor(&self, allow_lossy: bool) -> Result<Tensor> {
        let values = self.to_f32_vec(allow_lossy)?;
        Ok(Tensor::from_slice(&values, &self.shape))
    }
}

// ---------------------------------------------------------------------
// Name mapping
// ---------------------------------------------------------------------

/// Strip leading `_orig_mod.` prefixes (PyTorch `torch.compile`
/// wrapper) — repeatedly, since nested compilation stacks them.
/// Returns the input unchanged if there is no such prefix.
pub fn strip_orig_mod_prefix(name: &str) -> &str {
    let mut rest = name;
    while let Some(stripped) = rest.strip_prefix("_orig_mod.") {
        rest = stripped;
    }
    rest
}

/// Configurable state-dict name translation, applied in this order:
///
/// 1. strip any of `strip_prefixes` from the front, repeatedly
///    (longest match first each round) — e.g. `_orig_mod.`, `module.`
///    (DDP), `model.`;
/// 2. exact rename table lookup on the stripped name;
/// 3. substring replacements, in the order they were added;
/// 4. prepend `add_prefix` (joined with `.` unless it already ends
///    with one).
///
/// Empty strip/replace patterns are ignored (no-ops) rather than
/// panicking. Duplicate names *after* mapping are an `Err` at the
/// state-dict level ([`map_state_dict_names`] and the load/save
/// options), never a silent overwrite.
#[derive(Clone, Debug, Default)]
pub struct NameMapper {
    strip_prefixes: Vec<String>,
    renames: Vec<(String, String)>,
    replacements: Vec<(String, String)>,
    add_prefix: Option<String>,
}

impl NameMapper {
    pub fn new() -> NameMapper {
        NameMapper::default()
    }

    /// Mapper that only strips `_orig_mod.` (the `torch.compile`
    /// case, cf. `crate::torch_import` which strips it too).
    pub fn torch_compile() -> NameMapper {
        NameMapper::new().strip_prefix("_orig_mod.")
    }

    pub fn strip_prefix(mut self, prefix: impl Into<String>) -> NameMapper {
        let prefix = prefix.into();
        if !prefix.is_empty() {
            self.strip_prefixes.push(prefix);
        }
        self
    }

    pub fn rename(mut self, from: impl Into<String>, to: impl Into<String>) -> NameMapper {
        self.renames.push((from.into(), to.into()));
        self
    }

    pub fn replace(mut self, from: impl Into<String>, to: impl Into<String>) -> NameMapper {
        let from = from.into();
        if !from.is_empty() {
            self.replacements.push((from, to.into()));
        }
        self
    }

    pub fn add_prefix(mut self, prefix: impl Into<String>) -> NameMapper {
        let prefix = prefix.into();
        if !prefix.is_empty() {
            self.add_prefix = Some(prefix);
        }
        self
    }

    pub fn apply(&self, name: &str) -> String {
        let mut current: &str = name;
        loop {
            let longest = self
                .strip_prefixes
                .iter()
                .filter(|prefix| current.starts_with(prefix.as_str()))
                .max_by_key(|prefix| prefix.len());
            match longest {
                Some(prefix) => current = &current[prefix.len()..],
                None => break,
            }
        }
        let mut owned: String = match self.renames.iter().find(|(from, _)| from == current) {
            Some((_, to)) => to.clone(),
            None => current.to_string(),
        };
        for (from, to) in &self.replacements {
            if owned.contains(from.as_str()) {
                owned = owned.replace(from.as_str(), to);
            }
        }
        match &self.add_prefix {
            Some(prefix) if !owned.is_empty() => {
                if prefix.ends_with('.') {
                    format!("{prefix}{owned}")
                } else {
                    format!("{prefix}.{owned}")
                }
            }
            Some(prefix) => prefix.trim_end_matches('.').to_string(),
            None => owned,
        }
    }
}

/// Apply a [`NameMapper`] to every name in a state dict. Tensor
/// handles are cloned (shared storage, like `Tensor::clone` — call
/// `detach()` first if an independent copy is needed). Duplicate or
/// empty names after mapping are an `Err`.
pub fn map_state_dict_names(
    state: &[(String, Tensor)],
    mapper: &NameMapper,
) -> Result<Vec<(String, Tensor)>> {
    let mut seen: HashSet<String> = HashSet::with_capacity(state.len());
    let mut out = Vec::with_capacity(state.len());
    for (name, tensor) in state {
        let mapped = mapper.apply(name);
        if mapped.is_empty() {
            return Err(bad(format!(
                "name {name:?} maps to an empty name"
            )));
        }
        if !seen.insert(mapped.clone()) {
            return Err(bad(format!(
                "duplicate tensor name {mapped:?} after name mapping"
            )));
        }
        out.push((mapped, tensor.clone()));
    }
    Ok(out)
}

// ---------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------

/// Load-side options for converting a file to a framework state dict.
#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    /// Allow F64/I64/U32/U64 values that f32 cannot represent
    /// exactly to be rounded instead of erroring. Default `false`:
    /// a checkpoint load must not silently change values.
    pub allow_lossy: bool,
    /// Tag tensors loaded from BF16 entries with
    /// `crate::tensor::DType::Bf16` (values are the exact widened
    /// f32s; on CPU this is a tag over f32 storage, and re-saving
    /// writes BF16 again). Default `false`: loaded tensors are plain
    /// f32 master weights, matching `Module::load_state_dict`
    /// expectations. F16 has no framework tag and always loads as f32.
    pub preserve_bf16_tag: bool,
    /// Optional name translation applied to every tensor name.
    pub name_mapper: Option<NameMapper>,
}

/// Save-side options for writing a framework state dict.
#[derive(Clone, Debug, Default)]
pub struct SaveOptions {
    /// `__metadata__` entries (string -> string), written in order.
    /// Duplicate keys are an `Err`.
    pub metadata: Vec<(String, String)>,
    /// Force every tensor to this dtype (F32/BF16/F16 only) instead
    /// of per-tensor F32/BF16 by tag. Narrowing F32 -> BF16/F16 uses
    /// round-to-nearest-even.
    pub force_dtype: Option<SafeDType>,
    /// Optional name translation applied to every tensor name before
    /// writing (e.g. add a prefix the consumer expects).
    pub name_mapper: Option<NameMapper>,
}

// ---------------------------------------------------------------------
// Mmap-backed file reader
// ---------------------------------------------------------------------

#[cfg(unix)]
mod mmap_sys {
    use std::ffi::{c_int, c_void};

    pub const PROT_READ: c_int = 1;
    pub const MAP_PRIVATE: c_int = 2;
    /// `MADV_SEQUENTIAL` is 2 on Linux, macOS and the BSDs; weights
    /// are normally read front-to-back once at load. On other Unixes
    /// the madvise call is skipped rather than guessing a value.
    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    ))]
    pub const MADV_SEQUENTIAL: c_int = 2;

    extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
        #[cfg(any(
            target_os = "linux",
            target_os = "macos",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "dragonfly"
        ))]
        pub fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
}

enum Backing {
    #[cfg(unix)]
    Mapped {
        ptr: *const u8,
        byte_len: usize,
        // Held for the mapping's lifetime (same reasoning as
        // crate::data::MmapTokens).
        _file: std::fs::File,
    },
    Owned(Vec<u8>),
}

/// A parsed safetensors file. On Unix, [`SafeTensorsFile::open`]
/// memory-maps the file read-only (`PROT_READ | MAP_PRIVATE`, no
/// `MAP_POPULATE`): opening is O(header), tensor bytes fault in on
/// first touch and stay reclaimable page cache, and
/// [`TensorView::raw_bytes`] is a zero-copy view into the mapping.
/// On non-Unix targets the whole file is read into RAM (see
/// [`SafeTensorsFile::IS_MMAP_BACKED`]).
///
/// The header is fully validated at open (see module docs); tensor
/// data is validated structurally (offsets/shape/dtype agreement)
/// but not decoded until asked. The file must not be truncated or
/// rewritten while mapped — truncation is `SIGBUS` on access, as
/// with any mmap; write a new file and reopen to change weights.
pub struct SafeTensorsFile {
    backing: Backing,
    infos: Vec<TensorInfo>,
    metadata: Vec<(String, String)>,
    data_start: usize,
}

// SAFETY: read-only mapping, shared reads only, munmap only in Drop
// under exclusive ownership — same argument as crate::data::MmapTokens.
unsafe impl Send for SafeTensorsFile {}
unsafe impl Sync for SafeTensorsFile {}

impl std::fmt::Debug for SafeTensorsFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SafeTensorsFile")
            .field("tensors", &self.infos.len())
            .field("metadata", &self.metadata.len())
            .field("mmap_backed", &self.is_mmap_backed())
            .finish()
    }
}

impl Drop for SafeTensorsFile {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Backing::Mapped { ptr, byte_len, .. } = &self.backing {
            // SAFETY: ptr/byte_len are exactly the mapping created in
            // open; Drop runs once, under exclusive ownership, and no
            // reference into the mapping can outlive &self. A munmap
            // failure has no recovery path, so it is ignored.
            unsafe {
                mmap_sys::munmap(*ptr as *mut std::ffi::c_void, *byte_len);
            }
        }
    }
}

/// A zero-copy view of one tensor inside a [`SafeTensorsFile`].
#[derive(Clone, Copy, Debug)]
pub struct TensorView<'a> {
    info: &'a TensorInfo,
    bytes: &'a [u8],
}

impl<'a> TensorView<'a> {
    pub fn info(&self) -> &'a TensorInfo {
        self.info
    }
    pub fn name(&self) -> &'a str {
        &self.info.name
    }
    pub fn dtype(&self) -> SafeDType {
        self.info.dtype
    }
    pub fn shape(&self) -> &'a [usize] {
        &self.info.shape
    }
    /// The tensor's little-endian bytes as stored — a view into the
    /// mapping (Unix) or the owned buffer, never a copy.
    pub fn raw_bytes(&self) -> &'a [u8] {
        self.bytes
    }
    /// Copy out as a [`RawTensor`] (byte-exact).
    pub fn to_raw(&self) -> RawTensor {
        RawTensor {
            dtype: self.info.dtype,
            shape: self.info.shape.clone(),
            data: self.bytes.to_vec(),
        }
    }
    /// Widen to f32 values (exactness policy: module docs).
    pub fn to_f32_vec(&self, allow_lossy: bool) -> Result<Vec<f32>> {
        decode_to_f32(self.name(), self.dtype(), self.bytes, allow_lossy)
    }
    /// Widen to a CPU framework tensor.
    pub fn to_tensor(&self, allow_lossy: bool) -> Result<Tensor> {
        let values = self.to_f32_vec(allow_lossy)?;
        Ok(Tensor::from_slice(&values, self.shape()))
    }
}

impl SafeTensorsFile {
    /// Whether this build actually memory-maps (`true` on Unix).
    /// `false` means [`SafeTensorsFile::open`] reads the whole file
    /// into RAM — check this before assuming a multi-GB checkpoint
    /// is free on a non-Unix host.
    pub const IS_MMAP_BACKED: bool = cfg!(unix);

    /// Open and validate a safetensors file. Errors (never panics)
    /// on: unreadable/non-regular/empty file, any header/schema
    /// problem listed in the module docs, file changing size during
    /// open, or mmap failure.
    pub fn open(path: &Path) -> Result<SafeTensorsFile> {
        let file = std::fs::File::open(path)
            .map_err(|e| Error::Io(format!("safetensors open {}: {e}", path.display())))?;
        let meta = file
            .metadata()
            .map_err(|e| Error::Io(format!("safetensors open {}: {e}", path.display())))?;
        if !meta.is_file() {
            return Err(bad(format!("{}: not a regular file", path.display())));
        }
        if meta.len() == 0 {
            return Err(bad(format!("{}: empty file", path.display())));
        }
        let byte_len = usize::try_from(meta.len()).map_err(|_| {
            bad(format!(
                "{}: file size {} overflows usize",
                path.display(),
                meta.len()
            ))
        })?;

        #[cfg(unix)]
        let backing = {
            use std::os::unix::io::AsRawFd;
            // SAFETY: fd is a live regular file, len > 0 checked
            // above, PROT_READ/MAP_PRIVATE, offset 0. MAP_FAILED is
            // (void*)-1; null is also treated as failure defensively.
            let ptr = unsafe {
                mmap_sys::mmap(
                    std::ptr::null_mut(),
                    byte_len,
                    mmap_sys::PROT_READ,
                    mmap_sys::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr.is_null() || ptr as isize == -1 {
                let e = std::io::Error::last_os_error();
                return Err(Error::Io(format!(
                    "safetensors open {}: mmap of {byte_len} bytes failed: {e}",
                    path.display()
                )));
            }
            // Catch truncation/growth racing the open: if the size
            // moved, the mapping may extend past EOF (SIGBUS bait).
            let size_now = file.metadata().map(|m| m.len()).unwrap_or(u64::MAX);
            if size_now != meta.len() {
                // SAFETY: ptr/byte_len are exactly the mapping just
                // created; nothing has read through it yet.
                unsafe { mmap_sys::munmap(ptr, byte_len) };
                return Err(Error::Io(format!(
                    "safetensors open {}: file size changed during open \
                     ({} -> {size_now} bytes); file must be immutable while mapped",
                    path.display(),
                    meta.len()
                )));
            }
            // Best-effort: sequential weight loading. Failure only
            // costs page-cache efficiency, never correctness.
            // SAFETY: ptr/byte_len describe the live mapping.
            #[cfg(any(
                target_os = "linux",
                target_os = "macos",
                target_os = "freebsd",
                target_os = "netbsd",
                target_os = "openbsd",
                target_os = "dragonfly"
            ))]
            unsafe {
                mmap_sys::madvise(ptr, byte_len, mmap_sys::MADV_SEQUENTIAL);
            }
            Backing::Mapped {
                ptr: ptr as *const u8,
                byte_len,
                _file: file,
            }
        };
        #[cfg(not(unix))]
        let backing = {
            drop(file);
            let bytes = std::fs::read(path).map_err(|e| {
                Error::Io(format!("safetensors open {}: {e}", path.display()))
            })?;
            if bytes.len() != byte_len {
                return Err(Error::Io(format!(
                    "safetensors open {}: file size changed during open \
                     ({byte_len} -> {} bytes)",
                    path.display(),
                    bytes.len()
                )));
            }
            Backing::Owned(bytes)
        };

        let mut opened = SafeTensorsFile {
            backing,
            infos: Vec::new(),
            metadata: Vec::new(),
            data_start: 0,
        };
        let (infos, metadata, data_start) = parse_file(opened.as_bytes())
            .map_err(|e| match e {
                Error::InvalidArgument(m) => {
                    Error::InvalidArgument(format!("{m} [{}]", path.display()))
                }
                other => other,
            })?;
        opened.infos = infos;
        opened.metadata = metadata;
        opened.data_start = data_start;
        Ok(opened)
    }

    /// Parse from an owned byte buffer (no mmap). Same validation
    /// as [`SafeTensorsFile::open`].
    pub fn from_bytes(bytes: Vec<u8>) -> Result<SafeTensorsFile> {
        let (infos, metadata, data_start) = parse_file(&bytes)?;
        Ok(SafeTensorsFile {
            backing: Backing::Owned(bytes),
            infos,
            metadata,
            data_start,
        })
    }

    fn as_bytes(&self) -> &[u8] {
        match &self.backing {
            #[cfg(unix)]
            Backing::Mapped { ptr, byte_len, .. } => {
                // SAFETY: ptr/byte_len come from a successful mmap of
                // exactly byte_len bytes, validated against the file
                // size at open; the mapping outlives &self and is
                // PROT_READ, so shared byte reads are sound under
                // the immutability contract.
                unsafe { std::slice::from_raw_parts(*ptr, *byte_len) }
            }
            Backing::Owned(bytes) => bytes,
        }
    }

    /// Per-instance form of [`SafeTensorsFile::IS_MMAP_BACKED`].
    pub fn is_mmap_backed(&self) -> bool {
        match &self.backing {
            #[cfg(unix)]
            Backing::Mapped { .. } => true,
            Backing::Owned(_) => false,
        }
    }

    pub fn len(&self) -> usize {
        self.infos.len()
    }
    pub fn is_empty(&self) -> bool {
        self.infos.is_empty()
    }
    /// Tensor header entries, in file (header) order.
    pub fn infos(&self) -> &[TensorInfo] {
        &self.infos
    }
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.infos.iter().map(|info| info.name.as_str())
    }
    pub fn contains(&self, name: &str) -> bool {
        self.infos.iter().any(|info| info.name == name)
    }
    /// `__metadata__` entries, in file order.
    pub fn metadata(&self) -> &[(String, String)] {
        &self.metadata
    }
    pub fn metadata_get(&self, key: &str) -> Option<&str> {
        self.metadata
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    /// Zero-copy view of one tensor by name.
    pub fn get(&self, name: &str) -> Option<TensorView<'_>> {
        let info = self.infos.iter().find(|info| info.name == name)?;
        Some(self.view_of(info))
    }

    fn view_of<'a>(&'a self, info: &'a TensorInfo) -> TensorView<'a> {
        let start = self.data_start + info.data_offsets.0;
        let end = self.data_start + info.data_offsets.1;
        TensorView {
            info,
            bytes: &self.as_bytes()[start..end],
        }
    }

    /// All tensors as owned [`RawTensor`]s (byte-exact copies), in
    /// header order.
    pub fn to_raw(&self) -> Vec<(String, RawTensor)> {
        self.infos
            .iter()
            .map(|info| (info.name.clone(), self.view_of(info).to_raw()))
            .collect()
    }

    /// Convert to a framework state dict with default options
    /// (exact widening only, f32 tensors, names unchanged). The
    /// result feeds `crate::nn::Module::load_state_dict` directly.
    pub fn to_state_dict(&self) -> Result<Vec<(String, Tensor)>> {
        self.to_state_dict_with(&LoadOptions::default())
    }

    /// Convert to a framework state dict with explicit options
    /// (lossy widening, bf16 tag preservation, name mapping).
    /// Duplicate/empty names after mapping are an `Err`; nothing is
    /// returned partially.
    pub fn to_state_dict_with(
        &self,
        options: &LoadOptions,
    ) -> Result<Vec<(String, Tensor)>> {
        let mut seen: HashSet<String> = HashSet::with_capacity(self.infos.len());
        let mut out = Vec::with_capacity(self.infos.len());
        for info in &self.infos {
            let name = match &options.name_mapper {
                Some(mapper) => mapper.apply(&info.name),
                None => info.name.clone(),
            };
            if name.is_empty() {
                return Err(bad(format!(
                    "tensor name {:?} maps to an empty name",
                    info.name
                )));
            }
            if !seen.insert(name.clone()) {
                return Err(bad(format!(
                    "duplicate tensor name {name:?} after name mapping"
                )));
            }
            let view = self.view_of(info);
            let mut tensor = view.to_tensor(options.allow_lossy)?;
            if options.preserve_bf16_tag && info.dtype == SafeDType::BF16 {
                tensor = tensor.to_dtype(DType::Bf16);
            }
            out.push((name, tensor));
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------

struct EntrySpec {
    name: String,
    dtype: SafeDType,
    shape: Vec<usize>,
    byte_len: u64,
}

fn validate_names_and_metadata(
    names: &[String],
    metadata: &[(String, String)],
) -> Result<()> {
    let mut seen: HashSet<&str> = HashSet::with_capacity(names.len());
    for name in names {
        if name.is_empty() {
            return Err(bad("tensor name must not be empty".into()));
        }
        if name == "__metadata__" {
            return Err(bad(
                "tensor name \"__metadata__\" is reserved for metadata".into(),
            ));
        }
        if !seen.insert(name.as_str()) {
            return Err(bad(format!("duplicate tensor name {name:?}")));
        }
    }
    let mut seen_meta: HashSet<&str> = HashSet::with_capacity(metadata.len());
    for (key, _) in metadata {
        if key.is_empty() {
            return Err(bad("metadata key must not be empty".into()));
        }
        if !seen_meta.insert(key.as_str()) {
            return Err(bad(format!("duplicate metadata key {key:?}")));
        }
    }
    Ok(())
}

/// Build the `header_len prefix + padded JSON header` block.
/// Tensor data follows in entry order at contiguous offsets.
/// The JSON is space-padded to a multiple of 8 bytes (the alignment
/// convention of the reference writers; readers must skip the
/// padding as JSON whitespace).
fn build_header(
    entries: &[EntrySpec],
    metadata: &[(String, String)],
) -> Result<Vec<u8>> {
    let names: Vec<String> = entries.iter().map(|e| e.name.clone()).collect();
    validate_names_and_metadata(&names, metadata)?;
    let mut json = String::from("{");
    let mut first = true;
    if !metadata.is_empty() {
        json.push_str("\"__metadata__\":{");
        for (i, (key, value)) in metadata.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            write_json_string(&mut json, key);
            json.push(':');
            write_json_string(&mut json, value);
        }
        json.push('}');
        first = false;
    }
    let mut offset: u64 = 0;
    for entry in entries {
        if entry.shape.len() > MAX_NDIM {
            return Err(bad(format!(
                "tensor {:?}: rank {} exceeds limit {MAX_NDIM}",
                entry.name,
                entry.shape.len()
            )));
        }
        if !first {
            json.push(',');
        }
        first = false;
        write_json_string(&mut json, &entry.name);
        json.push_str(":{\"dtype\":");
        write_json_string(&mut json, entry.dtype.as_str());
        json.push_str(",\"shape\":[");
        for (i, dim) in entry.shape.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push_str(&dim.to_string());
        }
        let end = offset.checked_add(entry.byte_len).ok_or_else(|| {
            bad("total tensor data size overflows u64".into())
        })?;
        json.push_str(&format!("],\"data_offsets\":[{offset},{end}]}}"));
        offset = end;
    }
    json.push('}');
    while json.len() % 8 != 0 {
        json.push(' ');
    }
    if json.len() > MAX_HEADER_LEN {
        return Err(bad(format!(
            "header would be {} bytes, exceeding limit {MAX_HEADER_LEN}",
            json.len()
        )));
    }
    let mut out = Vec::with_capacity(8 + json.len());
    out.extend_from_slice(&(json.len() as u64).to_le_bytes());
    out.extend_from_slice(json.as_bytes());
    Ok(out)
}

/// Atomic commit: stream header + data to a tmp sibling, fsync,
/// rename over `path`, fsync the directory — the same
/// `crate::stability` path MFCK checkpoints use. On any error the
/// tmp file is discarded and whatever was at `path` is untouched.
fn write_atomic(
    path: &Path,
    header: &[u8],
    write_data: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
) -> Result<()> {
    let (tmp, _bytes) = crate::stability::write_tmp_file(path, |writer| {
        writer.write_all(header)?;
        write_data(writer)
    })
    .map_err(|e| Error::Io(format!("save_safetensors {}: {e}", path.display())))?;
    crate::stability::commit_tmp_file(&tmp, path).map_err(|e| {
        crate::stability::discard_tmp_file(&tmp);
        Error::Io(format!("save_safetensors {}: {e}", path.display()))
    })
}

fn state_dict_specs(
    state: &[(String, Tensor)],
    options: &SaveOptions,
) -> Result<(Vec<EntrySpec>, Vec<String>)> {
    if let Some(forced) = options.force_dtype {
        if !matches!(forced, SafeDType::F32 | SafeDType::BF16 | SafeDType::F16) {
            return Err(bad(format!(
                "force_dtype {} cannot be written from framework tensors \
                 (only F32/BF16/F16; use the raw API for other dtypes)",
                forced.as_str()
            )));
        }
    }
    let mut specs = Vec::with_capacity(state.len());
    let mut names = Vec::with_capacity(state.len());
    for (name, tensor) in state {
        let name = match &options.name_mapper {
            Some(mapper) => mapper.apply(name),
            None => name.clone(),
        };
        let dtype = options.force_dtype.unwrap_or(match tensor.dtype() {
            DType::F32 => SafeDType::F32,
            DType::Bf16 => SafeDType::BF16,
        });
        let numel = checked_numel(tensor.shape(), &name)?;
        let byte_len = numel
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| bad(format!("tensor {name:?}: byte size overflows usize")))?;
        names.push(name.clone());
        specs.push(EntrySpec {
            name,
            dtype,
            shape: tensor.shape().to_vec(),
            byte_len: byte_len as u64,
        });
    }
    Ok((specs, names))
}

/// Serialize a state dict to an in-memory safetensors file.
/// Prefer [`save_safetensors`] for large models: this materializes
/// the whole file (and fails cleanly instead of aborting if the
/// allocation is impossible).
pub fn serialize_state_dict(
    state: &[(String, Tensor)],
    metadata: &[(String, String)],
) -> Result<Vec<u8>> {
    serialize_state_dict_with(
        state,
        &SaveOptions {
            metadata: metadata.to_vec(),
            ..SaveOptions::default()
        },
    )
}

/// [`serialize_state_dict`] with explicit options.
pub fn serialize_state_dict_with(
    state: &[(String, Tensor)],
    options: &SaveOptions,
) -> Result<Vec<u8>> {
    let (specs, _names) = state_dict_specs(state, options)?;
    let header = build_header(&specs, &options.metadata)?;
    let total_data: u64 = specs.iter().map(|s| s.byte_len).sum();
    let total = (header.len() as u64)
        .checked_add(total_data)
        .and_then(|t| usize::try_from(t).ok())
        .ok_or_else(|| bad("serialized size overflows usize".into()))?;
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(total).map_err(|_| {
        bad(format!(
            "cannot allocate {total} bytes to serialize in memory; \
             use save_safetensors to stream to disk"
        ))
    })?;
    out.extend_from_slice(&header);
    let mut chunk: Vec<u8> = Vec::new();
    for ((_, tensor), spec) in state.iter().zip(specs.iter()) {
        // tensor.data() downloads ROCm tensors (synchronizing);
        // saving is an explicit host access, same as MFSD.
        let values = tensor.data();
        chunk.clear();
        encode_from_f32(spec.dtype, &values, &mut chunk);
        debug_assert_eq!(chunk.len() as u64, spec.byte_len);
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

/// Deserialize an in-memory safetensors file to
/// `(state_dict, metadata)` with default load options.
pub fn deserialize_state_dict(
    bytes: &[u8],
) -> Result<(Vec<(String, Tensor)>, Vec<(String, String)>)> {
    deserialize_state_dict_with(bytes, &LoadOptions::default())
}

/// [`deserialize_state_dict`] with explicit load options.
pub fn deserialize_state_dict_with(
    bytes: &[u8],
    options: &LoadOptions,
) -> Result<(Vec<(String, Tensor)>, Vec<(String, String)>)> {
    let file = SafeTensorsFile::from_bytes(bytes.to_vec())?;
    let state = file.to_state_dict_with(options)?;
    Ok((state, file.metadata().to_vec()))
}

/// Save a state dict as safetensors, atomically (tmp + fsync +
/// rename + dir fsync). Streams tensor by tensor; the whole file is
/// never materialized. ROCm tensors are downloaded via
/// `Tensor::data()` (explicit host access, synchronizing).
pub fn save_safetensors(
    path: &Path,
    state: &[(String, Tensor)],
    metadata: &[(String, String)],
) -> Result<()> {
    save_safetensors_with(
        path,
        state,
        &SaveOptions {
            metadata: metadata.to_vec(),
            ..SaveOptions::default()
        },
    )
}

/// [`save_safetensors`] with explicit options.
pub fn save_safetensors_with(
    path: &Path,
    state: &[(String, Tensor)],
    options: &SaveOptions,
) -> Result<()> {
    let (specs, _names) = state_dict_specs(state, options)?;
    let header = build_header(&specs, &options.metadata)?;
    write_atomic(path, &header, |writer| {
        let mut chunk: Vec<u8> = Vec::new();
        for ((_, tensor), spec) in state.iter().zip(specs.iter()) {
            let values = tensor.data();
            // Encode in blocks so a huge tensor does not need a
            // second full-size byte buffer next to its f32 copy.
            for block in values.chunks(1 << 16) {
                chunk.clear();
                encode_from_f32(spec.dtype, block, &mut chunk);
                writer.write_all(&chunk)?;
            }
        }
        Ok(())
    })
}

/// Load a safetensors file to a framework state dict with default
/// options. The file is mmap'd (Unix) and each tensor copied out
/// during conversion; the mapping is dropped before returning.
pub fn load_safetensors(path: &Path) -> Result<Vec<(String, Tensor)>> {
    load_safetensors_with(path, &LoadOptions::default())
}

/// [`load_safetensors`] with explicit options.
pub fn load_safetensors_with(
    path: &Path,
    options: &LoadOptions,
) -> Result<Vec<(String, Tensor)>> {
    SafeTensorsFile::open(path)?.to_state_dict_with(options)
}

/// Serialize raw tensors (any supported dtype, byte-exact) to an
/// in-memory safetensors file.
pub fn serialize_raw(
    entries: &[(String, RawTensor)],
    metadata: &[(String, String)],
) -> Result<Vec<u8>> {
    let specs: Vec<EntrySpec> = entries
        .iter()
        .map(|(name, raw)| EntrySpec {
            name: name.clone(),
            dtype: raw.dtype,
            shape: raw.shape.clone(),
            byte_len: raw.data.len() as u64,
        })
        .collect();
    let header = build_header(&specs, metadata)?;
    let total_data: u64 = specs.iter().map(|s| s.byte_len).sum();
    let total = (header.len() as u64)
        .checked_add(total_data)
        .and_then(|t| usize::try_from(t).ok())
        .ok_or_else(|| bad("serialized size overflows usize".into()))?;
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(total).map_err(|_| {
        bad(format!(
            "cannot allocate {total} bytes to serialize in memory; \
             use save_raw_safetensors to stream to disk"
        ))
    })?;
    out.extend_from_slice(&header);
    for (_, raw) in entries {
        out.extend_from_slice(&raw.data);
    }
    Ok(out)
}

/// Deserialize an in-memory safetensors file to raw tensors +
/// metadata (byte-exact, no dtype conversion).
pub fn deserialize_raw(
    bytes: &[u8],
) -> Result<(Vec<(String, RawTensor)>, Vec<(String, String)>)> {
    let file = SafeTensorsFile::from_bytes(bytes.to_vec())?;
    Ok((file.to_raw(), file.metadata().to_vec()))
}

/// Save raw tensors as safetensors, atomically, streaming.
pub fn save_raw_safetensors(
    path: &Path,
    entries: &[(String, RawTensor)],
    metadata: &[(String, String)],
) -> Result<()> {
    let specs: Vec<EntrySpec> = entries
        .iter()
        .map(|(name, raw)| EntrySpec {
            name: name.clone(),
            dtype: raw.dtype,
            shape: raw.shape.clone(),
            byte_len: raw.data.len() as u64,
        })
        .collect();
    let header = build_header(&specs, metadata)?;
    write_atomic(path, &header, |writer| {
        for (_, raw) in entries {
            writer.write_all(&raw.data)?;
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------
// MFSD interop (MFCK deliberately has no direct conversion: module docs)
// ---------------------------------------------------------------------

/// Convert an MFSD state-dict file (`crate::nn::save_state_dict`
/// format, f32 only) to safetensors, attaching `metadata`.
pub fn convert_mfsd_to_safetensors(
    mfsd_path: &Path,
    safetensors_path: &Path,
    metadata: &[(String, String)],
) -> Result<()> {
    let state = crate::nn::load_state_dict_file(mfsd_path)?;
    save_safetensors(safetensors_path, &state, metadata)
}

/// Convert a safetensors file to MFSD. MFSD is f32-only, so
/// bf16/f16/int tensors widen to f32 (exactness policy as in
/// [`LoadOptions::allow_lossy`], here strict); metadata is dropped
/// because MFSD cannot carry it.
pub fn convert_safetensors_to_mfsd(
    safetensors_path: &Path,
    mfsd_path: &Path,
) -> Result<()> {
    let state = load_safetensors(safetensors_path)?;
    crate::nn::save_state_dict(mfsd_path, &state)
}

// ---------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(values: &[f32], shape: &[usize]) -> Tensor {
        Tensor::from_slice(values, shape)
    }

    fn file_with_header(header: &str, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        out
    }

    fn temp_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "morel_flow_safetensors_{}_{}.safetensors",
            std::process::id(),
            tag
        ))
    }

    #[test]
    fn byte_exact_serialization() {
        let state = vec![("w".to_string(), tensor(&[1.0, -2.5], &[2]))];
        let metadata = vec![("format".to_string(), "pt".to_string())];
        let bytes = serialize_state_dict(&state, &metadata).unwrap();
        let json = "{\"__metadata__\":{\"format\":\"pt\"},\"w\":{\"dtype\":\"F32\",\
                    \"shape\":[2],\"data_offsets\":[0,8]}}";
        let mut padded = json.to_string();
        while padded.len() % 8 != 0 {
            padded.push(' ');
        }
        let mut expected = Vec::new();
        expected.extend_from_slice(&(padded.len() as u64).to_le_bytes());
        expected.extend_from_slice(padded.as_bytes());
        expected.extend_from_slice(&1.0f32.to_le_bytes());
        expected.extend_from_slice(&(-2.5f32).to_le_bytes());
        assert_eq!(bytes, expected);

        let (loaded, loaded_meta) = deserialize_state_dict(&bytes).unwrap();
        assert_eq!(loaded_meta, metadata);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].0, "w");
        assert_eq!(loaded[0].1.shape(), [2]);
        assert_eq!(loaded[0].1.data(), vec![1.0, -2.5]);
        // Re-serializing the loaded state is byte-identical.
        assert_eq!(serialize_state_dict(&loaded, &loaded_meta).unwrap(), bytes);
    }

    #[test]
    fn roundtrip_shapes_scalar_empty_and_order() {
        let state = vec![
            ("scalar".to_string(), tensor(&[3.25], &[])),
            ("empty".to_string(), tensor(&[], &[0, 3])),
            ("mat".to_string(), tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])),
        ];
        let bytes = serialize_state_dict(&state, &[]).unwrap();
        let file = SafeTensorsFile::from_bytes(bytes).unwrap();
        assert_eq!(file.len(), 3);
        assert_eq!(
            file.names().collect::<Vec<_>>(),
            vec!["scalar", "empty", "mat"]
        );
        assert_eq!(file.get("scalar").unwrap().shape(), &[] as &[usize]);
        assert_eq!(file.get("empty").unwrap().raw_bytes().len(), 0);
        assert!(file.get("nope").is_none());
        let loaded = file.to_state_dict().unwrap();
        for ((name, want), (got_name, got)) in state.iter().zip(loaded.iter()) {
            assert_eq!(name, got_name);
            assert_eq!(want.shape(), got.shape());
            assert_eq!(want.data(), got.data());
        }
        // Empty state dict + metadata only.
        let bytes = serialize_state_dict(
            &[],
            &[("k".to_string(), "v".to_string())],
        )
        .unwrap();
        let (loaded, meta) = deserialize_state_dict(&bytes).unwrap();
        assert!(loaded.is_empty());
        assert_eq!(meta, vec![("k".to_string(), "v".to_string())]);
    }

    #[test]
    fn bf16_tag_roundtrip_and_force_dtype() {
        let bf16_tensor = tensor(&[1.0, 1.1, -0.0], &[3]).to_dtype(DType::Bf16);
        let state = vec![("w".to_string(), bf16_tensor)];
        let bytes = serialize_state_dict(&state, &[]).unwrap();
        let file = SafeTensorsFile::from_bytes(bytes.clone()).unwrap();
        assert_eq!(file.infos()[0].dtype, SafeDType::BF16);
        // 1.1 in bf16 is 0x3f8d = 1.1015625.
        assert_eq!(
            file.get("w").unwrap().to_f32_vec(false).unwrap(),
            vec![1.0, 1.1015625, -0.0]
        );
        // Default load: plain f32. With preserve_bf16_tag: Bf16 tag,
        // and re-saving reproduces the file byte-for-byte.
        let plain = file.to_state_dict().unwrap();
        assert_eq!(plain[0].1.dtype(), DType::F32);
        let tagged = file
            .to_state_dict_with(&LoadOptions {
                preserve_bf16_tag: true,
                ..LoadOptions::default()
            })
            .unwrap();
        assert_eq!(tagged[0].1.dtype(), DType::Bf16);
        assert_eq!(serialize_state_dict(&tagged, &[]).unwrap(), bytes);
        // Force F16 on save.
        let f16_bytes = serialize_state_dict_with(
            &vec![("w".to_string(), tensor(&[1.5, -2.0], &[2]))],
            &SaveOptions {
                force_dtype: Some(SafeDType::F16),
                ..SaveOptions::default()
            },
        )
        .unwrap();
        let file = SafeTensorsFile::from_bytes(f16_bytes).unwrap();
        assert_eq!(file.infos()[0].dtype, SafeDType::F16);
        assert_eq!(
            file.get("w").unwrap().to_f32_vec(false).unwrap(),
            vec![1.5, -2.0]
        );
        // Forcing an integer dtype from framework tensors errors.
        assert!(serialize_state_dict_with(
            &state,
            &SaveOptions {
                force_dtype: Some(SafeDType::I32),
                ..SaveOptions::default()
            },
        )
        .is_err());
    }

    #[test]
    fn f16_conversion_values() {
        // (f32 value, f16 bits) exact pairs.
        let exact: &[(f32, u16)] = &[
            (0.0, 0x0000),
            (-0.0, 0x8000),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (65504.0, 0x7bff),               // max finite
            (6.103515625e-5, 0x0400),        // 2^-14, min normal
            (5.9604645e-8, 0x0001),          // 2^-24, min subnormal
            (3.0 * 5.9604645e-8, 0x0003),    // 3 * 2^-24
            (f32::INFINITY, 0x7c00),
            (f32::NEG_INFINITY, 0xfc00),
        ];
        for &(value, bits) in exact {
            assert_eq!(f32_to_f16(value), bits, "f32_to_f16({value})");
            assert_eq!(
                f16_to_f32(bits).to_bits(),
                value.to_bits(),
                "f16_to_f32({bits:#06x})"
            );
        }
        // Rounding: RNE ties and thresholds.
        assert_eq!(f32_to_f16(65520.0), 0x7c00); // tie at top -> Inf
        assert_eq!(f32_to_f16(65519.0), 0x7bff);
        assert_eq!(f32_to_f16(2.9802322e-8), 0x0000); // 2^-25 tie -> even zero
        assert_eq!(f32_to_f16(3.0 * 2.9802322e-8), 0x0002); // 1.5 ulp -> even 2
        assert_eq!(f32_to_f16(0.1), 0x2e66);
        assert_eq!(f32_to_f16(std::f32::consts::PI), 0x4248);
        // f16 ulp at 1.0 is 2^-10: 1 + 2^-11 is the tie between
        // 0x3c00/0x3c01 and rounds to even (0x3c00); 1 + 3*2^-11
        // ties between 0x3c01/0x3c02 and rounds to even (0x3c02).
        assert_eq!(f32_to_f16(1.0 + 0.00048828125), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 3.0 * 0.00048828125), 0x3c02);
    }

    #[test]
    fn f16_nan_and_bf16_nan() {
        let nan_bits = f32_to_f16(f32::NAN);
        assert!(f16_to_f32(nan_bits).is_nan());
        assert_eq!(nan_bits & 0x7c00, 0x7c00);
        assert_ne!(nan_bits & 0x3ff, 0);
        // Negative NaN keeps its sign both ways.
        let neg_nan = f32::from_bits(0xffc0_0000);
        assert_eq!(f32_to_f16(neg_nan) & 0x8000, 0x8000);
        assert!(f16_to_f32(0xfe00).is_nan());
        assert_eq!(f16_to_f32(0xfe00).to_bits() >> 31, 1);
        // bf16: known values through the raw path.
        let raw = RawTensor::new(
            SafeDType::BF16,
            vec![4],
            [0x3f80u16, 0xc000, 0x7f80, 0x7fc0]
                .iter()
                .flat_map(|b| b.to_le_bytes())
                .collect(),
        )
        .unwrap();
        let values = raw.to_f32_vec(false).unwrap();
        assert_eq!(values[0], 1.0);
        assert_eq!(values[1], -2.0);
        assert_eq!(values[2], f32::INFINITY);
        assert!(values[3].is_nan());
        // Writing a NaN f32 as BF16 must not collapse to Inf.
        let state = vec![("w".to_string(), tensor(&[f32::NAN], &[1]))];
        let bytes = serialize_state_dict_with(
            &state,
            &SaveOptions {
                force_dtype: Some(SafeDType::BF16),
                ..SaveOptions::default()
            },
        )
        .unwrap();
        let file = SafeTensorsFile::from_bytes(bytes).unwrap();
        assert!(file.get("w").unwrap().to_f32_vec(false).unwrap()[0].is_nan());
    }

    #[test]
    fn all_dtypes_raw_roundtrip() {
        fn raw(dtype: SafeDType, data: Vec<u8>) -> RawTensor {
            let numel = data.len() / dtype.byte_size();
            RawTensor::new(dtype, vec![numel], data).unwrap()
        }
        let entries: Vec<(String, RawTensor)> = vec![
            ("f64".into(), raw(SafeDType::F64, 1.5f64.to_le_bytes().to_vec())),
            ("i64".into(), raw(SafeDType::I64, (-7i64).to_le_bytes().to_vec())),
            ("i32".into(), raw(SafeDType::I32, 42i32.to_le_bytes().to_vec())),
            ("i16".into(), raw(SafeDType::I16, (-3i16).to_le_bytes().to_vec())),
            ("i8".into(), raw(SafeDType::I8, vec![0xfb])),
            ("u64".into(), raw(SafeDType::U64, 9u64.to_le_bytes().to_vec())),
            ("u32".into(), raw(SafeDType::U32, 10u32.to_le_bytes().to_vec())),
            ("u16".into(), raw(SafeDType::U16, 11u16.to_le_bytes().to_vec())),
            ("u8".into(), raw(SafeDType::U8, vec![12])),
            ("bool".into(), raw(SafeDType::Bool, vec![1, 0])),
            ("f16".into(), raw(SafeDType::F16, 0x3c00u16.to_le_bytes().to_vec())),
        ];
        let bytes = serialize_raw(&entries, &[]).unwrap();
        let (loaded, _) = deserialize_raw(&bytes).unwrap();
        assert_eq!(loaded, entries);
        // And they widen to a state dict exactly.
        let (state, _) = deserialize_state_dict(&bytes).unwrap();
        let get = |name: &str| {
            state.iter().find(|(n, _)| n == name).unwrap().1.data()
        };
        assert_eq!(get("f64"), vec![1.5]);
        assert_eq!(get("i64"), vec![-7.0]);
        assert_eq!(get("i8"), vec![-5.0]);
        assert_eq!(get("bool"), vec![1.0, 0.0]);
        assert_eq!(get("f16"), vec![1.0]);
    }

    #[test]
    fn lossy_widening_is_opt_in() {
        let big_i64 = RawTensor::new(
            SafeDType::I64,
            vec![1],
            (1i64 << 40 | 1).to_le_bytes().to_vec(),
        )
        .unwrap();
        assert!(big_i64.to_f32_vec(false).is_err());
        assert_eq!(big_i64.to_f32_vec(true).unwrap(), vec![1099511627776.0]);
        let big_f64 = RawTensor::new(
            SafeDType::F64,
            vec![1],
            0.1f64.to_le_bytes().to_vec(),
        )
        .unwrap();
        assert!(big_f64.to_f32_vec(false).is_err());
        assert!(big_f64.to_f32_vec(true).is_ok());
        // BOOL byte other than 0/1: raw ok, conversion errors.
        let bad_bool = RawTensor::new(SafeDType::Bool, vec![1], vec![2]).unwrap();
        assert!(bad_bool.to_f32_vec(true).is_err());
    }

    #[test]
    fn metadata_and_name_escapes_roundtrip() {
        let name = "块.\"quoted\"\\back\tslash".to_string();
        let state = vec![(name.clone(), tensor(&[1.0], &[1]))];
        let metadata = vec![
            ("note".to_string(), "line1\nline2 中文 \u{1f600}".to_string()),
            ("empty".to_string(), String::new()),
        ];
        let bytes = serialize_state_dict(&state, &metadata).unwrap();
        let (loaded, loaded_meta) = deserialize_state_dict(&bytes).unwrap();
        assert_eq!(loaded[0].0, name);
        assert_eq!(loaded_meta, metadata);
        // \u escapes incl. surrogate pairs parse correctly.
        let header = "{\"__metadata__\":{\"emoji\":\"\\ud83d\\ude00\"},\
                      \"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}";
        let file = SafeTensorsFile::from_bytes(file_with_header(header, &[7])).unwrap();
        assert_eq!(file.metadata_get("emoji"), Some("\u{1f600}"));
    }

    #[test]
    fn corrupt_files_error_not_panic() {
        let good_header =
            "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
        let good_data = [0u8; 8];
        let cases: Vec<Vec<u8>> = vec![
            vec![],                                   // empty
            vec![1, 2, 3],                            // < 8 bytes
            // header length over the cap
            (MAX_HEADER_LEN as u64 + 1).to_le_bytes().to_vec(),
            // header length past EOF
            file_with_header(good_header, &good_data)[..12].to_vec(),
            // header not UTF-8
            {
                let mut v = (2u64).to_le_bytes().to_vec();
                v.extend_from_slice(&[0xff, 0xfe]);
                v
            },
            file_with_header("not json", &[]),
            file_with_header("[]", &[]),              // top level not object
            file_with_header("{\"w\":{}} trailing", &[]),
            // duplicate tensor key
            file_with_header(
                "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},\
                  \"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[1,2]}}",
                &[0, 0],
            ),
            // duplicate field inside an entry
            file_with_header(
                "{\"w\":{\"dtype\":\"U8\",\"dtype\":\"U8\",\"shape\":[1],\
                  \"data_offsets\":[0,1]}}",
                &[0],
            ),
            // unknown dtype
            file_with_header(
                "{\"w\":{\"dtype\":\"F8_E4M3\",\"shape\":[1],\"data_offsets\":[0,1]}}",
                &[0],
            ),
            // missing / unknown fields
            file_with_header("{\"w\":{\"shape\":[1],\"data_offsets\":[0,1]}}", &[0]),
            file_with_header(
                "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1],\
                  \"extra\":1}}",
                &[0],
            ),
            // negative / fractional shape dims
            file_with_header(
                "{\"w\":{\"dtype\":\"U8\",\"shape\":[-1],\"data_offsets\":[0,1]}}",
                &[0],
            ),
            file_with_header(
                "{\"w\":{\"dtype\":\"U8\",\"shape\":[1.5],\"data_offsets\":[0,1]}}",
                &[0],
            ),
            // shape product overflow
            file_with_header(
                "{\"w\":{\"dtype\":\"U8\",\"shape\":[4294967296,4294967296],\
                  \"data_offsets\":[0,1]}}",
                &[0],
            ),
            // offsets: start > end, end past data, span != shape*dtype
            file_with_header(
                "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[8,0]}}",
                &good_data,
            ),
            file_with_header(
                "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}",
                &[0u8; 4], // truncated data
            ),
            file_with_header(
                "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,4]}}",
                &good_data,
            ),
            // overlapping ranges
            file_with_header(
                "{\"a\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},\
                  \"b\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[2,6]}}",
                &[0u8; 6],
            ),
            // metadata not string->string / duplicate metadata key
            file_with_header("{\"__metadata__\":{\"k\":1}}", &[]),
            file_with_header("{\"__metadata__\":{\"k\":\"a\",\"k\":\"b\"}}", &[]),
            // lone surrogate, unescaped control char, bad number
            file_with_header("{\"__metadata__\":{\"k\":\"\\ud83d\"}}", &[]),
            file_with_header("{\"__metadata__\":{\"k\":\"a\u{0001}b\"}}", &[]),
            file_with_header(
                "{\"w\":{\"dtype\":\"U8\",\"shape\":[01],\"data_offsets\":[0,1]}}",
                &[0],
            ),
            // empty tensor name
            file_with_header(
                "{\"\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
                &[0],
            ),
        ];
        for (i, bytes) in cases.iter().enumerate() {
            assert!(
                SafeTensorsFile::from_bytes(bytes.clone()).is_err(),
                "corrupt case {i} must error"
            );
        }
        // Gaps between tensors and trailing bytes are tolerated.
        let gapped = file_with_header(
            "{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},\
              \"b\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[4,5]}}",
            &[9, 0, 0, 0, 8, 0, 0],
        );
        let file = SafeTensorsFile::from_bytes(gapped).unwrap();
        assert_eq!(file.get("a").unwrap().raw_bytes(), [9]);
        assert_eq!(file.get("b").unwrap().raw_bytes(), [8]);
    }

    #[test]
    fn writer_validation() {
        let dup = vec![
            ("w".to_string(), tensor(&[1.0], &[1])),
            ("w".to_string(), tensor(&[2.0], &[1])),
        ];
        assert!(serialize_state_dict(&dup, &[]).is_err());
        let reserved = vec![("__metadata__".to_string(), tensor(&[1.0], &[1]))];
        assert!(serialize_state_dict(&reserved, &[]).is_err());
        let state = vec![("w".to_string(), tensor(&[1.0], &[1]))];
        let dup_meta = vec![
            ("k".to_string(), "a".to_string()),
            ("k".to_string(), "b".to_string()),
        ];
        assert!(serialize_state_dict(&state, &dup_meta).is_err());
        // RawTensor length mismatch.
        assert!(RawTensor::new(SafeDType::F32, vec![2], vec![0u8; 4]).is_err());
        assert!(SafeDType::parse("F8_E5M2").is_err());
        assert_eq!(SafeDType::parse("BOOL").unwrap(), SafeDType::Bool);
    }

    #[test]
    fn name_mapping() {
        assert_eq!(strip_orig_mod_prefix("_orig_mod.a.b"), "a.b");
        assert_eq!(
            strip_orig_mod_prefix("_orig_mod._orig_mod.a"),
            "a"
        );
        assert_eq!(strip_orig_mod_prefix("a.b"), "a.b");

        let mapper = NameMapper::torch_compile()
            .strip_prefix("module.")
            .rename("embed.weight", "tok_embeddings.weight")
            .replace("blocks.", "layers.")
            .add_prefix("model");
        assert_eq!(
            mapper.apply("_orig_mod.module.embed.weight"),
            "model.tok_embeddings.weight"
        );
        assert_eq!(
            mapper.apply("_orig_mod.blocks.0.attn.weight"),
            "model.layers.0.attn.weight"
        );
        assert_eq!(mapper.apply("head.weight"), "model.head.weight");

        // Mapping applied on load; duplicates after mapping error.
        let state = vec![
            ("_orig_mod.w".to_string(), tensor(&[1.0], &[1])),
            ("w".to_string(), tensor(&[2.0], &[1])),
        ];
        let bytes = serialize_state_dict(&state, &[]).unwrap();
        let file = SafeTensorsFile::from_bytes(bytes).unwrap();
        assert!(file
            .to_state_dict_with(&LoadOptions {
                name_mapper: Some(NameMapper::torch_compile()),
                ..LoadOptions::default()
            })
            .is_err());
        assert!(map_state_dict_names(&state, &NameMapper::torch_compile()).is_err());
        let mapped = map_state_dict_names(
            &state[..1],
            &NameMapper::torch_compile(),
        )
        .unwrap();
        assert_eq!(mapped[0].0, "w");
    }

    #[test]
    fn file_roundtrip_mmap_and_atomic_replace() {
        let path = temp_path("roundtrip");
        let _ = std::fs::remove_file(&path);
        // Pre-existing junk must be replaced atomically.
        std::fs::write(&path, b"junk junk junk").unwrap();
        let state = vec![
            ("a".to_string(), tensor(&[1.0, 2.0, 3.0], &[3])),
            ("b".to_string(), tensor(&[4.0], &[1]).to_dtype(DType::Bf16)),
        ];
        save_safetensors(&path, &state, &[("format".into(), "pt".into())]).unwrap();
        let file = SafeTensorsFile::open(&path).unwrap();
        assert_eq!(file.is_mmap_backed(), cfg!(unix));
        assert_eq!(SafeTensorsFile::IS_MMAP_BACKED, cfg!(unix));
        assert_eq!(file.metadata_get("format"), Some("pt"));
        assert_eq!(file.get("b").unwrap().dtype(), SafeDType::BF16);
        let loaded = load_safetensors(&path).unwrap();
        assert_eq!(loaded[0].1.data(), vec![1.0, 2.0, 3.0]);
        assert_eq!(loaded[1].1.data(), vec![4.0]);
        // No tmp sibling left behind.
        let parent = path.parent().unwrap();
        let file_name = path.file_name().unwrap().to_string_lossy().into_owned();
        let leftovers: Vec<_> = std::fs::read_dir(parent)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                name.contains(&file_name) && name != file_name
            })
            .collect();
        assert!(leftovers.is_empty(), "tmp leftovers: {leftovers:?}");
        let _ = std::fs::remove_file(&path);
        // Opening a missing file is an Io error, not a panic.
        assert!(SafeTensorsFile::open(&path).is_err());
    }

    #[test]
    fn mfsd_conversion_roundtrip() {
        let mfsd = temp_path("mfsd").with_extension("mfsd");
        let st = temp_path("mfsd_conv");
        let state = vec![("w".to_string(), tensor(&[1.0, -1.0], &[2]))];
        crate::nn::save_state_dict(&mfsd, &state).unwrap();
        convert_mfsd_to_safetensors(&mfsd, &st, &[("format".into(), "pt".into())])
            .unwrap();
        assert_eq!(load_safetensors(&st).unwrap()[0].1.data(), vec![1.0, -1.0]);
        let mfsd2 = temp_path("mfsd2").with_extension("mfsd");
        convert_safetensors_to_mfsd(&st, &mfsd2).unwrap();
        let back = crate::nn::load_state_dict_file(&mfsd2).unwrap();
        assert_eq!(back[0].1.data(), vec![1.0, -1.0]);
        for p in [&mfsd, &st, &mfsd2] {
            let _ = std::fs::remove_file(p);
        }
    }
}
