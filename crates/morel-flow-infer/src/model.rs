//! Quantized weight container for MoreL Flash inference.
//!
//! [`QuantizedModel`] holds every weight of a
//! [`morel_flow::models::MoreLFlash`] in inference layout: the large
//! projection matrices (embedding/tied head, qkv, attention and FFN
//! projections) are either plain f32 or group-quantized
//! ([`crate::quant::QuantizedMatrix`], Int8/Int4), while the small
//! vectors/matrices that gate the recurrence (RMSNorm weights, tap
//! conv, `ww`/`wg`/`walpha`, the decayaf-unused `wa`) always stay
//! f32 — together they are well under 1% of the bytes and their
//! precision directly moves beta/alpha/gate, so quantizing them
//! would buy nothing and cost stability.
//!
//! Weight names and shapes are exactly the main crate's state dict
//! (`emb.weight`, `blocks.{i}.…`, `last.w`; see
//! `morel_flow::models` module docs). The tied head is the embedding
//! matrix itself, quantized or not.
//!
//! # MFQI file format
//!
//! [`QuantizedModel::save_quantized`] /
//! [`QuantizedModel::load_quantized`] use a self-describing binary
//! format (all integers little-endian):
//!
//! ```text
//! magic "MFQI" | version u32 (= 2; version 1 files still load)
//! config: vocab,d,layers,heads,ffn,chunk,max_pos,transformer_every (u64 each)
//!         alpha_floor f32 | beta_scale f32 | seed u64
//!         bf16_linear,fused_delta,flash_attention,fused_ce (u8 each)
//!         gemm_epilogue u8 (version 2 only)
//! quant:  kind tag u8 (0 = none, 1 = Int8, 2 = Int4)
//!         group_size u64 | quantize_embedding u8
//! tensor count u32
//! per tensor:
//!   name_len u32 | name bytes | rows u64 | cols u64
//!   kind tag u8 (0 = f32, 1 = Int8, 2 = Int4) | group u64 (0 for f32)
//!   scales_len u64 | [v2: zero padding to 64-byte file alignment]
//!   scales f32 * scales_len
//!   data_len u64 | [v2: zero padding to 64-byte file alignment]
//!   data bytes (f32 little-endian, or packed quant data)
//! CRC32 (IEEE) u32 over every preceding byte
//! ```
//!
//! Small f32 tensors are stored with their logical 2-D shape
//! (norm/`last.w` as `[1, d]`, taps as `[3, d]`, …). Loading
//! validates the CRC, every length, the tensor set and every shape
//! against the stored config; a truncated/corrupt/foreign file is
//! an `Err`, never a panic. Saving streams to a temporary file in
//! the same directory (no whole-model buffer) and renames it over
//! the target, so a crash mid-save cannot leave a half-written
//! model at `path`.
//!
//! Version 2 aligns every scales/data payload to 64 bytes so the
//! loader can memory-map the file and point the large matrices
//! straight into the mapping (zero-copy; pages fault in on use).
//! Version 1 files (unaligned payloads) load through the copying
//! path. Small tensors are always copied (kilobytes).

use std::collections::HashMap;
use std::io::Write;
use std::ops::Range;
use std::path::Path;

use morel_flow::models::{MoreLFlash, MoreLFlashConfig};
use morel_flow::nn::Module;
use morel_flow::{Error, Result, Tensor};

use crate::pool::ThreadPool;
use crate::quant::{ActScratch, QuantKind, QuantizedMatrix, Storage};

/// How the large projection matrices are stored.
///
/// Default: Int4, group size 64, embedding quantized too. At the
/// default 0.3B config that is roughly 0.5 bytes/weight plus one f32
/// scale per 64 weights for every large matrix including the
/// 32768×1024 tied embedding/head (the single biggest matrix), so
/// the whole model lands near 160 MB instead of ~1.16 GB of f32.
/// Set `quantize_embedding: false` to keep the embedding/head in
/// f32 (better logits, +~115 MB at default config), or
/// `kind: None` for a pure-f32 engine (the correctness reference).
#[derive(Clone, Copy, Debug)]
pub struct QuantConfig {
    /// `None` = keep every matrix f32.
    pub kind: Option<QuantKind>,
    /// Weights per quantization group (along the input dimension).
    /// The quantizer requires the group to divide each matrix's
    /// column count, so per matrix the effective group is the
    /// largest divisor of `cols` not exceeding this value (a group
    /// larger than `d` therefore means one group per row). At the
    /// default config 64 divides both 1024 and 2816, so it is used
    /// as-is everywhere.
    pub group_size: usize,
    /// Quantize `emb.weight` (embedding lookup and tied head) too.
    pub quantize_embedding: bool,
}

impl Default for QuantConfig {
    fn default() -> Self {
        QuantConfig {
            kind: Some(QuantKind::Int4),
            group_size: 64,
            quantize_embedding: true,
        }
    }
}

impl QuantConfig {
    /// Pure f32 (no quantization anywhere).
    pub fn f32() -> Self {
        QuantConfig {
            kind: None,
            group_size: 64,
            quantize_embedding: false,
        }
    }
}

/// One projection matrix, `[rows, cols]` row-major, either f32 or
/// group-quantized. `y = W x` for `x: [cols]`, `y: [rows]`.
pub(crate) enum Linear {
    F32 {
        data: Storage<f32>,
        rows: usize,
        cols: usize,
    },
    Quant(QuantizedMatrix),
}

/// Raw output pointer shared across pool workers. Each worker only
/// writes the disjoint row range it was handed, which is what makes
/// the shared writes sound.
struct OutPtr(*mut f32);
// SAFETY: see above — disjoint ranges, joined before any read.
unsafe impl Sync for OutPtr {}

impl Linear {
    pub(crate) fn rows(&self) -> usize {
        match self {
            Linear::F32 { rows, .. } => *rows,
            Linear::Quant(q) => q.rows(),
        }
    }

    pub(crate) fn cols(&self) -> usize {
        match self {
            Linear::F32 { cols, .. } => *cols,
            Linear::Quant(q) => q.cols(),
        }
    }

    pub(crate) fn byte_len(&self) -> usize {
        match self {
            Linear::F32 { data, .. } => data.len() * 4,
            Linear::Quant(q) => q.byte_len(),
        }
    }

    /// `out = W x`. Uses the pool when the matrix is large enough
    /// for threading to pay; small gate matrices stay on the
    /// calling thread. `scratch` carries reusable VNNI activation
    /// buffers (quantized path only).
    pub(crate) fn matvec(
        &self,
        x: &[f32],
        out: &mut [f32],
        pool: &ThreadPool,
        scratch: &mut ActScratch,
    ) {
        debug_assert_eq!(x.len(), self.cols());
        debug_assert_eq!(out.len(), self.rows());
        match self {
            Linear::Quant(q) => {
                q.matvec_scratch(x, out, Some(pool), scratch);
            }
            Linear::F32 { data, rows, cols } => {
                let (rows, cols) = (*rows, *cols);
                let data = data.as_slice();
                let row_dot = |r: usize| -> f32 {
                    let row = &data[r * cols..(r + 1) * cols];
                    row.iter().zip(x).map(|(w, v)| w * v).sum()
                };
                let work = rows * cols;
                let max_parts = if work < 1 << 17 {
                    1
                } else if work < 1 << 20 {
                    2
                } else {
                    usize::MAX
                };
                if pool.threads() > 1 && max_parts > 1 {
                    let ptr = OutPtr(out.as_mut_ptr());
                    let ptr = &ptr;
                    pool.run_ranges_limited(rows, max_parts, &|range: Range<usize>| {
                        for r in range {
                            // SAFETY: disjoint row ranges per worker.
                            unsafe { *ptr.0.add(r) = row_dot(r) };
                        }
                    });
                } else {
                    for (r, o) in out.iter_mut().enumerate() {
                        *o = row_dot(r);
                    }
                }
            }
        }
    }

    /// `out[t] = W x[t]` for `batch` rows: `x` is `[batch, cols]`,
    /// `out` is `[batch, rows]` (prefill path).
    pub(crate) fn matmul(&self, x: &[f32], batch: usize, out: &mut [f32], pool: &ThreadPool) {
        debug_assert_eq!(x.len(), batch * self.cols());
        debug_assert_eq!(out.len(), batch * self.rows());
        match self {
            Linear::Quant(q) => {
                if pool.threads() > 1 && batch * self.rows() * self.cols() >= 1 << 16 {
                    q.matmul_parallel(x, batch, out, pool);
                } else {
                    q.matmul(x, batch, out);
                }
            }
            Linear::F32 { data, rows, cols } => {
                let (rows, cols) = (*rows, *cols);
                let data = data.as_slice();
                let work = |idx: usize| -> f32 {
                    let (t, r) = (idx / rows, idx % rows);
                    let row = &data[r * cols..(r + 1) * cols];
                    let xt = &x[t * cols..(t + 1) * cols];
                    row.iter().zip(xt).map(|(w, v)| w * v).sum()
                };
                let total = batch * rows;
                if pool.threads() > 1 && total * cols >= 1 << 16 {
                    let ptr = OutPtr(out.as_mut_ptr());
                    let ptr = &ptr;
                    pool.run_ranges(total, &|range: Range<usize>| {
                        for idx in range {
                            // SAFETY: disjoint output indices per worker.
                            unsafe { *ptr.0.add(idx) = work(idx) };
                        }
                    });
                } else {
                    for (idx, o) in out.iter_mut().enumerate() {
                        *o = work(idx);
                    }
                }
            }
        }
    }

    /// Fused GEMV over same-`cols` parts (q/k/v, gate/up):
    /// `out` is the concatenation of `parts[i] · x`, computed
    /// with one pool dispatch when the parts share storage kind
    /// (and quant kind/group). Falls back to per-part matvecs
    /// for mixed storage. Bitwise identical either way.
    pub(crate) fn matvec_multi(
        parts: &[&Linear],
        x: &[f32],
        out: &mut [f32],
        pool: &ThreadPool,
        scratch: &mut ActScratch,
    ) {
        debug_assert!(!parts.is_empty());
        let total_rows: usize = parts.iter().map(|p| p.rows()).sum();
        debug_assert_eq!(out.len(), total_rows);
        // Quantized fast path.
        let mut quants: Vec<&QuantizedMatrix> = Vec::with_capacity(parts.len());
        let mut all_quant = true;
        for part in parts {
            match part {
                Linear::Quant(q) => quants.push(q),
                Linear::F32 { .. } => {
                    all_quant = false;
                    break;
                }
            }
        }
        if all_quant
            && quants.iter().all(|q| {
                q.cols() == quants[0].cols()
                    && q.kind() == quants[0].kind()
                    && q.group_size() == quants[0].group_size()
            })
        {
            QuantizedMatrix::matvec_multi(&quants, x, out, pool, scratch);
            return;
        }
        // F32 fast path: one dispatch over total rows.
        if parts.iter().all(|p| matches!(p, Linear::F32 { .. })) {
            let cols = parts[0].cols();
            debug_assert!(parts.iter().all(|p| p.cols() == cols));
            let mut offsets = [0usize; 8];
            debug_assert!(parts.len() <= offsets.len());
            let mut acc = 0usize;
            for (i, part) in parts.iter().enumerate() {
                offsets[i] = acc;
                acc += part.rows();
            }
            let work = total_rows * cols;
            let max_parts = if work < 1 << 17 {
                1
            } else if work < 1 << 20 {
                2
            } else {
                usize::MAX
            };
            let ptr = OutPtr(out.as_mut_ptr());
            let ptr = &ptr;
            let compute = |range: Range<usize>| {
                for row in range {
                    let mut pi = 0usize;
                    while pi + 1 < parts.len() && row >= offsets[pi + 1] {
                        pi += 1;
                    }
                    let local = row - offsets[pi];
                    let value = match parts[pi] {
                        Linear::F32 { data, .. } => {
                            let data = data.as_slice();
                            data[local * cols..(local + 1) * cols]
                                .iter()
                                .zip(x)
                                .map(|(w, v)| w * v)
                                .sum()
                        }
                        Linear::Quant(_) => unreachable!("checked all-F32 above"),
                    };
                    // SAFETY: disjoint row ranges; see matvec.
                    unsafe { *ptr.0.add(row) = value };
                }
            };
            if pool.threads() > 1 && max_parts > 1 {
                pool.run_ranges_limited(total_rows, max_parts, &compute);
            } else {
                compute(0..total_rows);
            }
            return;
        }
        // Mixed storage: per-part segments.
        let mut offset = 0usize;
        for part in parts {
            let rows = part.rows();
            part.matvec(x, &mut out[offset..offset + rows], pool, scratch);
            offset += rows;
        }
    }

    /// Fused prefill GEMM: each part writes its column slice of
    /// the interleaved `[batch, total_rows]` output directly
    /// (strided), no temporary buffers or copies.
    pub(crate) fn matmul_multi(
        parts: &[&Linear],
        x: &[f32],
        batch: usize,
        out: &mut [f32],
        pool: &ThreadPool,
    ) {
        let total_rows: usize = parts.iter().map(|p| p.rows()).sum();
        debug_assert_eq!(out.len(), batch * total_rows);
        let mut offset = 0usize;
        for part in parts {
            let rows = part.rows();
            let cols = part.cols();
            match part {
                Linear::Quant(q) => {
                    q.matmul_strided(x, batch, out, total_rows, offset, pool);
                }
                Linear::F32 { data, .. } => {
                    let data = data.as_slice();
                    let ptr = OutPtr(out.as_mut_ptr());
                    let ptr = &ptr;
                    let compute = |range: Range<usize>| {
                        for row in range {
                            let wrow = &data[row * cols..(row + 1) * cols];
                            for b in 0..batch {
                                let xt = &x[b * cols..(b + 1) * cols];
                                let value: f32 =
                                    wrow.iter().zip(xt).map(|(w, v)| w * v).sum();
                                // SAFETY: disjoint (b, offset+row)
                                // slots per executor; see matmul.
                                unsafe { *ptr.0.add(b * total_rows + offset + row) = value };
                            }
                        }
                    };
                    if pool.threads() > 1 && batch * rows * cols >= 1 << 16 {
                        pool.run_ranges(rows, &compute);
                    } else {
                        compute(0..rows);
                    }
                }
            }
            offset += rows;
        }
    }

    /// Copy row `row` (dequantized if needed) into `out` — the
    /// embedding-lookup path.
    pub(crate) fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        debug_assert!(row < self.rows());
        debug_assert_eq!(out.len(), self.cols());
        match self {
            Linear::F32 { data, cols, .. } => {
                out.copy_from_slice(&data.as_slice()[row * cols..(row + 1) * cols]);
            }
            Linear::Quant(q) => q.dequantize_row(row, out),
        }
    }
}

/// Per-layer weights in inference layout. Small tensors are plain
/// f32 vectors; see the module docs for why. Transformer q/k/v
/// and gate/up stay separate matrices (so mmap-loaded weights are
/// never copied) but run through one fused dispatch per token
/// via `Linear::matvec_multi`.
pub(crate) enum LayerWeights {
    MoreL {
        norm: Vec<f32>,
        wqkv: Linear,
        wo: Linear,
        /// `[2, d]`, created by the reference model, unused by the
        /// decayaf forward; kept so state dicts round-trip exactly.
        wa: Vec<f32>,
        /// `[2, d]`; only row 0 feeds beta.
        ww: Vec<f32>,
        /// `[3, d]` tap-conv weights.
        taps: Vec<f32>,
        /// `[heads, d]` alpha gate.
        walpha: Vec<f32>,
        post: Vec<f32>,
        /// `[1, d]` FFN gate.
        wg: Vec<f32>,
        ffn_gate_up: Linear,
        ffn_down: Linear,
    },
    Transformer {
        norm: Vec<f32>,
        wq: Linear,
        wk: Linear,
        wv: Linear,
        wo: Linear,
        post: Vec<f32>,
        ffn_gate: Linear,
        ffn_up: Linear,
        ffn_down: Linear,
    },
}

/// A MoreL Flash model prepared for inference: config plus every
/// weight, large matrices optionally quantized. Build one from a
/// live model, from a state dict, or from an MFQI file; run it
/// through [`crate::engine::Engine`].
pub struct QuantizedModel {
    config: MoreLFlashConfig,
    quant: QuantConfig,
    pub(crate) emb: Linear,
    pub(crate) layers: Vec<LayerWeights>,
    pub(crate) last_w: Vec<f32>,
}

/// Whether a state-dict tensor is a large projection (quantizable)
/// or a small f32 tensor.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Big,
    Small,
}

struct Expected {
    name: String,
    /// State-dict shape.
    shape: Vec<usize>,
    rows: usize,
    cols: usize,
    class: Class,
}

/// The exact tensor set a config implies, in state-dict order.
fn expected_tensors(c: &MoreLFlashConfig) -> Vec<Expected> {
    let (d, ffn, heads) = (c.d, c.ffn, c.heads);
    let mut out = Vec::new();
    let mut push = |name: String, shape: Vec<usize>, rows: usize, cols: usize, class: Class| {
        out.push(Expected {
            name,
            shape,
            rows,
            cols,
            class,
        });
    };
    push("emb.weight".into(), vec![c.vocab, d], c.vocab, d, Class::Big);
    for i in 0..c.layers {
        let p = format!("blocks.{i}");
        if c.is_transformer_layer(i) {
            push(format!("{p}.norm.w"), vec![d], 1, d, Class::Small);
            push(format!("{p}.wq.weight"), vec![d, d], d, d, Class::Big);
            push(format!("{p}.wk.weight"), vec![d, d], d, d, Class::Big);
            push(format!("{p}.wv.weight"), vec![d, d], d, d, Class::Big);
            push(format!("{p}.wo.weight"), vec![d, d], d, d, Class::Big);
            push(format!("{p}.post.w"), vec![d], 1, d, Class::Small);
            push(format!("{p}.ffn_gate.weight"), vec![ffn, d], ffn, d, Class::Big);
            push(format!("{p}.ffn_up.weight"), vec![ffn, d], ffn, d, Class::Big);
            push(format!("{p}.ffn_down.weight"), vec![d, ffn], d, ffn, Class::Big);
        } else {
            push(format!("{p}.norm.w"), vec![d], 1, d, Class::Small);
            push(format!("{p}.wqkv.weight"), vec![3 * d, d], 3 * d, d, Class::Big);
            push(format!("{p}.wo.weight"), vec![d, d], d, d, Class::Big);
            push(format!("{p}.wa.weight"), vec![2, d], 2, d, Class::Small);
            push(format!("{p}.ww.weight"), vec![2, d], 2, d, Class::Small);
            push(format!("{p}.taps"), vec![3, d], 3, d, Class::Small);
            push(format!("{p}.walpha.weight"), vec![heads, d], heads, d, Class::Small);
            push(format!("{p}.post.w"), vec![d], 1, d, Class::Small);
            push(format!("{p}.wg.weight"), vec![1, d], 1, d, Class::Small);
            push(format!("{p}.ffn_gate_up.weight"), vec![2 * ffn, d], 2 * ffn, d, Class::Big);
            push(format!("{p}.ffn_down.weight"), vec![d, ffn], d, ffn, Class::Big);
        }
    }
    push("last.w".into(), vec![d], 1, d, Class::Small);
    out
}

/// Mirror of the main crate's config validation, as an `Err`
/// instead of a panic (a config can arrive from a file here).
fn validate_config(c: &MoreLFlashConfig) -> Result<()> {
    let bad = |msg: String| Error::InvalidArgument(format!("QuantizedModel config: {msg}"));
    if c.vocab == 0 || c.d == 0 || c.layers == 0 || c.heads == 0 || c.ffn == 0 || c.chunk == 0 {
        return Err(bad("vocab/d/layers/heads/ffn/chunk must be non-zero".into()));
    }
    if c.d % c.heads != 0 {
        return Err(bad(format!("d ({}) not divisible by heads ({})", c.d, c.heads)));
    }
    if c.head_dim() % 2 != 0 {
        return Err(bad(format!("head_dim ({}) must be even for RoPE", c.head_dim())));
    }
    if !(0.5..0.999).contains(&c.alpha_floor) {
        return Err(bad(format!("alpha_floor {} outside [0.5, 0.999)", c.alpha_floor)));
    }
    if !(c.beta_scale > 0.0 && c.beta_scale <= 1.0) {
        return Err(bad(format!("beta_scale {} outside (0, 1]", c.beta_scale)));
    }
    Ok(())
}

impl QuantizedModel {
    /// Build from an in-memory state dict (the main crate's names
    /// and shapes). Every expected tensor must be present with the
    /// exact shape; unknown or duplicate names are an error, so a
    /// config/checkpoint mismatch fails here instead of silently
    /// running the wrong weights.
    pub fn from_state_dict(
        state: &[(String, Tensor)],
        config: MoreLFlashConfig,
        quant: &QuantConfig,
    ) -> Result<Self> {
        validate_config(&config)?;
        if quant.kind.is_some() && quant.group_size == 0 {
            return Err(Error::InvalidArgument(
                "QuantConfig: group_size must be >= 1 when quantizing".into(),
            ));
        }
        let expected = expected_tensors(&config);
        let by_name: HashMap<&str, &Expected> =
            expected.iter().map(|e| (e.name.as_str(), e)).collect();
        let mut big: HashMap<String, Linear> = HashMap::new();
        let mut small: HashMap<String, Vec<f32>> = HashMap::new();
        for (name, tensor) in state {
            let Some(exp) = by_name.get(name.as_str()) else {
                return Err(Error::InvalidArgument(format!(
                    "from_state_dict: unknown tensor '{name}' for this config"
                )));
            };
            if tensor.shape() != exp.shape.as_slice() {
                return Err(Error::InvalidArgument(format!(
                    "from_state_dict: '{name}' shape {:?} != expected {:?}",
                    tensor.shape(),
                    exp.shape
                )));
            }
            let data = tensor.data();
            let duplicate = match exp.class {
                Class::Small => small.insert(name.clone(), data).is_some(),
                Class::Big => {
                    let quantize = quant.kind.is_some()
                        && (name != "emb.weight" || quant.quantize_embedding);
                    let linear = if quantize {
                        // Largest divisor of cols not exceeding the
                        // requested group (quantizer has no tail groups).
                        let mut group = quant.group_size.min(exp.cols).max(1);
                        while exp.cols % group != 0 {
                            group -= 1;
                        }
                        Linear::Quant(QuantizedMatrix::quantize(
                            &data,
                            exp.rows,
                            exp.cols,
                            quant.kind.unwrap(),
                            group,
                        )?)
                    } else {
                        Linear::F32 {
                            data: Storage::Owned(data),
                            rows: exp.rows,
                            cols: exp.cols,
                        }
                    };
                    big.insert(name.clone(), linear).is_some()
                }
            };
            if duplicate {
                return Err(Error::InvalidArgument(format!(
                    "from_state_dict: duplicate tensor '{name}'"
                )));
            }
        }
        Self::assemble(config, *quant, big, small)
    }

    /// Build from a live [`MoreLFlash`] (its config and state dict;
    /// weights are copied, the model is not modified).
    pub fn from_model(model: &MoreLFlash, quant: &QuantConfig) -> Result<Self> {
        Self::from_state_dict(&model.state_dict(), model.config().clone(), quant)
    }

    /// Assemble from already-validated parts, checking the tensor
    /// set is complete and contains nothing extra.
    fn assemble(
        config: MoreLFlashConfig,
        quant: QuantConfig,
        mut big: HashMap<String, Linear>,
        mut small: HashMap<String, Vec<f32>>,
    ) -> Result<Self> {
        validate_config(&config)?;
        let mut take_big = |name: &str, rows: usize, cols: usize| -> Result<Linear> {
            let linear = big.remove(name).ok_or_else(|| {
                Error::InvalidArgument(format!("missing tensor '{name}'"))
            })?;
            if linear.rows() != rows || linear.cols() != cols {
                return Err(Error::InvalidArgument(format!(
                    "tensor '{name}' is {}x{}, expected {rows}x{cols}",
                    linear.rows(),
                    linear.cols()
                )));
            }
            Ok(linear)
        };
        let mut take_small = |name: &str, len: usize| -> Result<Vec<f32>> {
            let v = small
                .remove(name)
                .ok_or_else(|| Error::InvalidArgument(format!("missing tensor '{name}'")))?;
            if v.len() != len {
                return Err(Error::InvalidArgument(format!(
                    "tensor '{name}' has {} elements, expected {len}",
                    v.len()
                )));
            }
            Ok(v)
        };
        let (d, ffn, heads) = (config.d, config.ffn, config.heads);
        let emb = take_big("emb.weight", config.vocab, d)?;
        let mut layers = Vec::with_capacity(config.layers);
        for i in 0..config.layers {
            let p = format!("blocks.{i}");
            if config.is_transformer_layer(i) {
                layers.push(LayerWeights::Transformer {
                    norm: take_small(&format!("{p}.norm.w"), d)?,
                    wq: take_big(&format!("{p}.wq.weight"), d, d)?,
                    wk: take_big(&format!("{p}.wk.weight"), d, d)?,
                    wv: take_big(&format!("{p}.wv.weight"), d, d)?,
                    wo: take_big(&format!("{p}.wo.weight"), d, d)?,
                    post: take_small(&format!("{p}.post.w"), d)?,
                    ffn_gate: take_big(&format!("{p}.ffn_gate.weight"), ffn, d)?,
                    ffn_up: take_big(&format!("{p}.ffn_up.weight"), ffn, d)?,
                    ffn_down: take_big(&format!("{p}.ffn_down.weight"), d, ffn)?,
                });
            } else {
                layers.push(LayerWeights::MoreL {
                    norm: take_small(&format!("{p}.norm.w"), d)?,
                    wqkv: take_big(&format!("{p}.wqkv.weight"), 3 * d, d)?,
                    wo: take_big(&format!("{p}.wo.weight"), d, d)?,
                    wa: take_small(&format!("{p}.wa.weight"), 2 * d)?,
                    ww: take_small(&format!("{p}.ww.weight"), 2 * d)?,
                    taps: take_small(&format!("{p}.taps"), 3 * d)?,
                    walpha: take_small(&format!("{p}.walpha.weight"), heads * d)?,
                    post: take_small(&format!("{p}.post.w"), d)?,
                    wg: take_small(&format!("{p}.wg.weight"), d)?,
                    ffn_gate_up: take_big(&format!("{p}.ffn_gate_up.weight"), 2 * ffn, d)?,
                    ffn_down: take_big(&format!("{p}.ffn_down.weight"), d, ffn)?,
                });
            }
        }
        let last_w = take_small("last.w", d)?;
        if let Some(name) = big.keys().next().or_else(|| small.keys().next()) {
            return Err(Error::InvalidArgument(format!(
                "unexpected extra tensor '{name}'"
            )));
        }
        Ok(QuantizedModel {
            config,
            quant,
            emb,
            layers,
            last_w,
        })
    }

    pub fn config(&self) -> &MoreLFlashConfig {
        &self.config
    }

    /// Whether the embedding matrix points into a memory mapping
    /// (zero-copy MFQI v2 load) rather than an owned buffer.
    #[cfg(test)]
    pub(crate) fn emb_is_mapped(&self) -> bool {
        match &self.emb {
            Linear::F32 { data, .. } => data.is_mapped(),
            Linear::Quant(q) => q.is_mapped(),
        }
    }

    /// The quantization settings this model was built/loaded with.
    pub fn quant_config(&self) -> QuantConfig {
        self.quant
    }

    /// Bytes held by the weights themselves: packed data + scales
    /// for quantized matrices, `4 * numel` for f32 tensors (small
    /// tensors and norms included, the unused `wa` included).
    /// Excludes session state and scratch buffers.
    pub fn weight_bytes(&self) -> usize {
        let mut total = self.emb.byte_len() + self.last_w.len() * 4;
        for layer in &self.layers {
            match layer {
                LayerWeights::MoreL {
                    norm,
                    wqkv,
                    wo,
                    wa,
                    ww,
                    taps,
                    walpha,
                    post,
                    wg,
                    ffn_gate_up,
                    ffn_down,
                } => {
                    total += wqkv.byte_len() + wo.byte_len();
                    total += ffn_gate_up.byte_len() + ffn_down.byte_len();
                    total += (norm.len() + wa.len() + ww.len() + taps.len()
                        + walpha.len() + post.len() + wg.len())
                        * 4;
                }
                LayerWeights::Transformer {
                    norm,
                    wq,
                    wk,
                    wv,
                    wo,
                    post,
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                } => {
                    total += wq.byte_len() + wk.byte_len() + wv.byte_len() + wo.byte_len();
                    total += ffn_gate.byte_len() + ffn_up.byte_len() + ffn_down.byte_len();
                    total += (norm.len() + post.len()) * 4;
                }
            }
        }
        total
    }
}

// ---------------------------------------------------------------------
// MFQI serialization
// ---------------------------------------------------------------------

const MFQI_MAGIC: &[u8; 4] = b"MFQI";
/// Version written by `save_quantized`.
const MFQI_VERSION: u32 = 2;
/// Payload alignment in version 2 files (cache line; also makes
/// every f32 payload naturally aligned for zero-copy mapping).
const MFQI_ALIGN: usize = 64;

fn kind_tag(kind: Option<QuantKind>) -> u8 {
    match kind {
        None => 0,
        Some(QuantKind::Int8) => 1,
        Some(QuantKind::Int4) => 2,
        Some(QuantKind::Fp8) => 3,
    }
}

fn tag_kind(tag: u8) -> Result<Option<QuantKind>> {
    match tag {
        0 => Ok(None),
        1 => Ok(Some(QuantKind::Int8)),
        2 => Ok(Some(QuantKind::Int4)),
        3 => Ok(Some(QuantKind::Fp8)),
        _ => Err(Error::InvalidArgument(format!(
            "load_quantized: unknown quant kind tag {tag}"
        ))),
    }
}

/// IEEE CRC32 slicing-by-8 tables, built at compile time.
/// The byte-at-a-time form cost ~0.5-1 s over a 160 MB model
/// file at load; slicing-by-8 runs several times faster, which
/// matters because CRC validation touches every byte even on
/// the mmap zero-copy path.
const CRC_TABLES: [[u32; 256]; 8] = {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }
    let mut k = 1;
    while k < 8 {
        let mut i = 0;
        while i < 256 {
            let crc = tables[k - 1][i];
            tables[k][i] = (crc >> 8) ^ tables[0][(crc & 0xFF) as usize];
            i += 1;
        }
        k += 1;
    }
    tables
};

/// Incremental CRC32: feed the running state (starting at
/// `0xFFFF_FFFF`) and xor with `0xFFFF_FFFF` at the end.
fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let x = crc ^ u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let y = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        crc = CRC_TABLES[0][(y >> 24) as usize]
            ^ CRC_TABLES[1][((y >> 16) & 0xFF) as usize]
            ^ CRC_TABLES[2][((y >> 8) & 0xFF) as usize]
            ^ CRC_TABLES[3][(y & 0xFF) as usize]
            ^ CRC_TABLES[4][(x >> 24) as usize]
            ^ CRC_TABLES[5][((x >> 16) & 0xFF) as usize]
            ^ CRC_TABLES[6][((x >> 8) & 0xFF) as usize]
            ^ CRC_TABLES[7][(x & 0xFF) as usize];
    }
    for &b in chunks.remainder() {
        crc = CRC_TABLES[0][((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

fn crc32(data: &[u8]) -> u32 {
    crc32_update(0xFFFF_FFFF, data) ^ 0xFFFF_FFFF
}

/// Streaming MFQI writer: tracks file position (for v2 payload
/// alignment) and the running CRC while writing through a
/// buffered file, so saving never materializes the whole model
/// in RAM.
struct CrcWriter {
    inner: std::io::BufWriter<std::fs::File>,
    crc: u32,
    pos: u64,
    path: std::path::PathBuf,
}

impl CrcWriter {
    fn write(&mut self, bytes: &[u8]) -> Result<()> {
        self.inner.write_all(bytes).map_err(|e| {
            Error::Io(format!("save_quantized {}: {e}", self.path.display()))
        })?;
        self.crc = crc32_update(self.crc, bytes);
        self.pos += bytes.len() as u64;
        Ok(())
    }

    fn write_f32s(&mut self, values: &[f32]) -> Result<()> {
        // Convert in stack chunks; on little-endian this is a
        // plain copy, but stay portable and explicit.
        let mut buf = [0u8; 8192];
        for chunk in values.chunks(buf.len() / 4) {
            for (i, v) in chunk.iter().enumerate() {
                buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            self.write(&buf[..chunk.len() * 4])?;
        }
        Ok(())
    }

    /// Zero-pad to the next `MFQI_ALIGN` file offset (v2 only).
    fn pad_align(&mut self) -> Result<()> {
        let rem = (self.pos % MFQI_ALIGN as u64) as usize;
        if rem != 0 {
            self.write(&[0u8; MFQI_ALIGN][..MFQI_ALIGN - rem])?;
        }
        Ok(())
    }

    /// Append the final CRC (not itself covered) and flush+sync.
    fn finish(mut self) -> Result<()> {
        let crc = self.crc ^ 0xFFFF_FFFF;
        self.inner
            .write_all(&crc.to_le_bytes())
            .map_err(|e| Error::Io(format!("save_quantized {}: {e}", self.path.display())))?;
        self.inner
            .flush()
            .map_err(|e| Error::Io(format!("save_quantized {}: {e}", self.path.display())))?;
        self.inner
            .get_ref()
            .sync_all()
            .map_err(|e| Error::Io(format!("save_quantized {}: {e}", self.path.display())))
    }
}

enum TensorRef<'a> {
    Linear(&'a Linear),
    Small(&'a [f32], usize, usize),
}

enum Payload<'a> {
    F32(&'a [f32]),
    Bytes(&'a [u8]),
}

impl Payload<'_> {
    fn byte_len(&self) -> usize {
        match self {
            Payload::F32(values) => values.len() * 4,
            Payload::Bytes(bytes) => bytes.len(),
        }
    }
}

impl QuantizedModel {
    /// Every tensor with its state-dict name, in state-dict order.
    fn collect_tensors(&self) -> Vec<(String, TensorRef<'_>)> {
        let c = &self.config;
        let mut out: Vec<(String, TensorRef<'_>)> = Vec::new();
        out.push(("emb.weight".into(), TensorRef::Linear(&self.emb)));
        for (i, layer) in self.layers.iter().enumerate() {
            let p = format!("blocks.{i}");
            match layer {
                LayerWeights::MoreL {
                    norm,
                    wqkv,
                    wo,
                    wa,
                    ww,
                    taps,
                    walpha,
                    post,
                    wg,
                    ffn_gate_up,
                    ffn_down,
                } => {
                    out.push((format!("{p}.norm.w"), TensorRef::Small(norm, 1, c.d)));
                    out.push((format!("{p}.wqkv.weight"), TensorRef::Linear(wqkv)));
                    out.push((format!("{p}.wo.weight"), TensorRef::Linear(wo)));
                    out.push((format!("{p}.wa.weight"), TensorRef::Small(wa, 2, c.d)));
                    out.push((format!("{p}.ww.weight"), TensorRef::Small(ww, 2, c.d)));
                    out.push((format!("{p}.taps"), TensorRef::Small(taps, 3, c.d)));
                    out.push((
                        format!("{p}.walpha.weight"),
                        TensorRef::Small(walpha, c.heads, c.d),
                    ));
                    out.push((format!("{p}.post.w"), TensorRef::Small(post, 1, c.d)));
                    out.push((format!("{p}.wg.weight"), TensorRef::Small(wg, 1, c.d)));
                    out.push((
                        format!("{p}.ffn_gate_up.weight"),
                        TensorRef::Linear(ffn_gate_up),
                    ));
                    out.push((format!("{p}.ffn_down.weight"), TensorRef::Linear(ffn_down)));
                }
                LayerWeights::Transformer {
                    norm,
                    wq,
                    wk,
                    wv,
                    wo,
                    post,
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                } => {
                    out.push((format!("{p}.norm.w"), TensorRef::Small(norm, 1, c.d)));
                    out.push((format!("{p}.wq.weight"), TensorRef::Linear(wq)));
                    out.push((format!("{p}.wk.weight"), TensorRef::Linear(wk)));
                    out.push((format!("{p}.wv.weight"), TensorRef::Linear(wv)));
                    out.push((format!("{p}.wo.weight"), TensorRef::Linear(wo)));
                    out.push((format!("{p}.post.w"), TensorRef::Small(post, 1, c.d)));
                    out.push((format!("{p}.ffn_gate.weight"), TensorRef::Linear(ffn_gate)));
                    out.push((format!("{p}.ffn_up.weight"), TensorRef::Linear(ffn_up)));
                    out.push((format!("{p}.ffn_down.weight"), TensorRef::Linear(ffn_down)));
                }
            }
        }
        out.push(("last.w".into(), TensorRef::Small(&self.last_w, 1, c.d)));
        out
    }

    /// Save in MFQI format (see module docs). Atomic: the payload
    /// streams to a temporary file next to `path` and is renamed
    /// over it, so `path` never holds a partial model, and peak
    /// memory during save is one buffered writer, not a second
    /// copy of the model.
    pub fn save_quantized(&self, path: &Path) -> Result<()> {
        self.save_quantized_version(path, MFQI_VERSION)
    }

    fn save_quantized_version(&self, path: &Path, version: u32) -> Result<()> {
        let file_name = path.file_name().ok_or_else(|| {
            Error::InvalidArgument(format!(
                "save_quantized: path {} has no file name",
                path.display()
            ))
        })?;
        let tmp_name = format!(
            "{}.tmp{}",
            file_name.to_string_lossy(),
            std::process::id()
        );
        let tmp_path = path.with_file_name(tmp_name);
        let result = self.write_mfqi(&tmp_path, version);
        if let Err(e) = result {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }
        std::fs::rename(&tmp_path, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            Error::Io(format!("save_quantized {}: {e}", path.display()))
        })
    }

    fn write_mfqi(&self, tmp_path: &Path, version: u32) -> Result<()> {
        let c = &self.config;
        let tensors = self.collect_tensors();
        let file = std::fs::File::create(tmp_path).map_err(|e| {
            Error::Io(format!("save_quantized {}: {e}", tmp_path.display()))
        })?;
        let mut w = CrcWriter {
            inner: std::io::BufWriter::with_capacity(1 << 20, file),
            crc: 0xFFFF_FFFF,
            pos: 0,
            path: tmp_path.to_path_buf(),
        };
        w.write(MFQI_MAGIC)?;
        w.write(&version.to_le_bytes())?;
        for v in [
            c.vocab,
            c.d,
            c.layers,
            c.heads,
            c.ffn,
            c.chunk,
            c.max_pos,
            c.transformer_every,
        ] {
            w.write(&(v as u64).to_le_bytes())?;
        }
        w.write(&c.alpha_floor.to_le_bytes())?;
        w.write(&c.beta_scale.to_le_bytes())?;
        w.write(&c.seed.to_le_bytes())?;
        for flag in [c.bf16_linear, c.fused_delta, c.flash_attention, c.fused_ce] {
            w.write(&[flag as u8])?;
        }
        if version >= 2 {
            w.write(&[c.gemm_epilogue as u8])?;
        }
        w.write(&[kind_tag(self.quant.kind)])?;
        w.write(&(self.quant.group_size as u64).to_le_bytes())?;
        w.write(&[self.quant.quantize_embedding as u8])?;
        w.write(&(tensors.len() as u32).to_le_bytes())?;
        for (name, tensor) in &tensors {
            w.write(&(name.len() as u32).to_le_bytes())?;
            w.write(name.as_bytes())?;
            // Normalize to (rows, cols, kind, group, scales, payload).
            let (rows, cols, kind, group, scales, payload): (
                usize,
                usize,
                Option<QuantKind>,
                usize,
                &[f32],
                Payload<'_>,
            ) = match tensor {
                TensorRef::Small(data, rows, cols) => {
                    (*rows, *cols, None, 0, &[], Payload::F32(data))
                }
                TensorRef::Linear(Linear::F32 { data, rows, cols }) => {
                    (*rows, *cols, None, 0, &[], Payload::F32(data.as_slice()))
                }
                TensorRef::Linear(Linear::Quant(q)) => (
                    q.rows(),
                    q.cols(),
                    Some(q.kind()),
                    q.group_size(),
                    q.scales(),
                    Payload::Bytes(q.data()),
                ),
            };
            w.write(&(rows as u64).to_le_bytes())?;
            w.write(&(cols as u64).to_le_bytes())?;
            w.write(&[kind_tag(kind)])?;
            w.write(&(group as u64).to_le_bytes())?;
            w.write(&(scales.len() as u64).to_le_bytes())?;
            if version >= 2 {
                w.pad_align()?;
            }
            w.write_f32s(scales)?;
            w.write(&(payload.byte_len() as u64).to_le_bytes())?;
            if version >= 2 {
                w.pad_align()?;
            }
            match payload {
                Payload::F32(values) => w.write_f32s(values)?,
                Payload::Bytes(bytes) => w.write(bytes)?,
            }
        }
        w.finish()
    }

    /// Load an MFQI file. The CRC, config, tensor set and every
    /// shape/length are validated; corrupt, truncated or foreign
    /// files return `Err` (never panic, never a partial model).
    /// Version 2 files are memory-mapped on Unix and the large
    /// matrices point into the mapping (zero-copy); version 1
    /// files and non-Unix targets copy payloads into owned
    /// buffers.
    pub fn load_quantized(path: &Path) -> Result<Self> {
        match crate::quant::Mmap::map_file(path) {
            Ok(map) => {
                // SAFETY (lifetime): the slice borrows the
                // mapping; parse_mfqi only retains payload
                // references through Storage::Mapped holding an
                // Arc clone of `map`, never through this slice.
                let buf = unsafe { &*(map.as_slice() as *const [u8]) };
                Self::parse_mfqi(buf, Some(map))
            }
            Err(_) => {
                let buf = std::fs::read(path).map_err(|e| {
                    Error::Io(format!("load_quantized {}: {e}", path.display()))
                })?;
                Self::parse_mfqi(&buf, None)
            }
        }
    }

    #[cfg(test)]
    fn from_mfqi_bytes(buf: &[u8]) -> Result<Self> {
        Self::parse_mfqi(buf, None)
    }

    fn parse_mfqi(buf: &[u8], map: Option<std::sync::Arc<crate::quant::Mmap>>) -> Result<Self> {
        let bad = |msg: &str| Error::InvalidArgument(format!("load_quantized: {msg}"));
        if buf.len() < 4 + 4 + 4 {
            return Err(bad("file too short (not an MFQI file)"));
        }
        let (body, crc_bytes) = buf.split_at(buf.len() - 4);
        let stored_crc = u32::from_le_bytes(crc_bytes.try_into().unwrap());
        if crc32(body) != stored_crc {
            return Err(bad("CRC32 mismatch (file is corrupt or truncated)"));
        }
        let mut r = Reader { buf: body, pos: 0 };
        if r.take(4)? != MFQI_MAGIC {
            return Err(bad("bad magic (not an MFQI file)"));
        }
        let version = r.u32()?;
        if version != 1 && version != MFQI_VERSION {
            return Err(Error::InvalidArgument(format!(
                "load_quantized: unsupported MFQI version {version}"
            )));
        }
        // Zero-copy payloads only from aligned v2 mappings.
        let zero_copy = version >= 2 && map.is_some();
        let mut dims = [0usize; 8];
        for dim in &mut dims {
            *dim = r.usize()?;
        }
        let config = MoreLFlashConfig {
            vocab: dims[0],
            d: dims[1],
            layers: dims[2],
            heads: dims[3],
            ffn: dims[4],
            chunk: dims[5],
            max_pos: dims[6],
            transformer_every: dims[7],
            alpha_floor: r.f32()?,
            beta_scale: r.f32()?,
            seed: r.u64()?,
            bf16_linear: r.u8()? != 0,
            fused_delta: r.u8()? != 0,
            flash_attention: r.u8()? != 0,
            fused_ce: r.u8()? != 0,
            // Stored from v2; v1 files predate the flag.
            gemm_epilogue: version >= 2 && r.u8()? != 0,
        };
        validate_config(&config)?;
        // Sanity caps so a hostile/corrupt header cannot demand
        // absurd allocations before shape validation runs. The
        // per-tensor payloads are additionally bounded by the file
        // size itself (Reader::take).
        if config.vocab > (1 << 22)
            || config.d > (1 << 15)
            || config.layers > 1024
            || config.ffn > (1 << 17)
        {
            return Err(bad("config dimensions implausibly large"));
        }
        let quant = QuantConfig {
            kind: tag_kind(r.u8()?)?,
            group_size: r.usize()?,
            quantize_embedding: r.u8()? != 0,
        };
        let count = r.u32()? as usize;
        let expected = expected_tensors(&config);
        if count != expected.len() {
            return Err(Error::InvalidArgument(format!(
                "load_quantized: {count} tensors, config implies {}",
                expected.len()
            )));
        }
        let by_name: HashMap<&str, &Expected> =
            expected.iter().map(|e| (e.name.as_str(), e)).collect();
        let mut big: HashMap<String, Linear> = HashMap::new();
        let mut small: HashMap<String, Vec<f32>> = HashMap::new();
        for _ in 0..count {
            let name_len = r.u32()? as usize;
            if name_len > 1024 {
                return Err(bad("tensor name implausibly long"));
            }
            let name = String::from_utf8(r.take(name_len)?.to_vec())
                .map_err(|_| bad("tensor name is not valid UTF-8"))?;
            let Some(exp) = by_name.get(name.as_str()) else {
                return Err(Error::InvalidArgument(format!(
                    "load_quantized: unknown tensor '{name}' for stored config"
                )));
            };
            let rows = r.usize()?;
            let cols = r.usize()?;
            if rows != exp.rows || cols != exp.cols {
                return Err(Error::InvalidArgument(format!(
                    "load_quantized: '{name}' is {rows}x{cols}, expected {}x{}",
                    exp.rows, exp.cols
                )));
            }
            let kind = tag_kind(r.u8()?)?;
            let group = r.usize()?;
            let scales_len = r.usize()?;
            if version >= 2 {
                r.align_to(MFQI_ALIGN)?;
            }
            let scales_offset = r.pos;
            let scales_bytes = r.take(scales_len.checked_mul(4).ok_or_else(|| {
                Error::InvalidArgument("load_quantized: scales length overflow".into())
            })?)?;
            let data_len = r.usize()?;
            if version >= 2 {
                r.align_to(MFQI_ALIGN)?;
            }
            let data_offset = r.pos;
            let data = r.take(data_len)?;
            match (exp.class, kind) {
                (Class::Small, None) => {
                    if group != 0 || scales_len != 0 {
                        return Err(bad("small f32 tensor carries quant metadata"));
                    }
                    let values = f32_vec_from_le(data, rows * cols, &name)?;
                    if small.insert(name.clone(), values).is_some() {
                        return Err(Error::InvalidArgument(format!(
                            "load_quantized: duplicate tensor '{name}'"
                        )));
                    }
                }
                (Class::Small, Some(_)) => {
                    return Err(Error::InvalidArgument(format!(
                        "load_quantized: small tensor '{name}' must be f32"
                    )));
                }
                (Class::Big, None) => {
                    if group != 0 || scales_len != 0 {
                        return Err(bad("f32 tensor carries quant metadata"));
                    }
                    if data.len() != rows * cols * 4 {
                        return Err(Error::InvalidArgument(format!(
                            "load_quantized: '{name}' f32 payload is {} bytes, expected {}",
                            data.len(),
                            rows * cols * 4
                        )));
                    }
                    let storage = if zero_copy {
                        Storage::mapped(map.clone().unwrap(), data_offset, rows * cols)?
                    } else {
                        Storage::Owned(f32_vec_from_le(data, rows * cols, &name)?)
                    };
                    let linear = Linear::F32 {
                        data: storage,
                        rows,
                        cols,
                    };
                    if big.insert(name.clone(), linear).is_some() {
                        return Err(Error::InvalidArgument(format!(
                            "load_quantized: duplicate tensor '{name}'"
                        )));
                    }
                }
                (Class::Big, Some(kind)) => {
                    if group == 0 {
                        return Err(bad("quantized tensor has group size 0"));
                    }
                    let matrix = if zero_copy {
                        QuantizedMatrix::from_mapped(
                            rows,
                            cols,
                            kind,
                            group,
                            map.clone().unwrap(),
                            data_offset,
                            data_len,
                            scales_offset,
                            scales_len,
                        )?
                    } else {
                        let scales = f32_vec_from_le(scales_bytes, scales_len, &name)?;
                        QuantizedMatrix::from_packed(
                            rows,
                            cols,
                            kind,
                            group,
                            data.to_vec(),
                            scales,
                        )?
                    };
                    if big.insert(name.clone(), Linear::Quant(matrix)).is_some() {
                        return Err(Error::InvalidArgument(format!(
                            "load_quantized: duplicate tensor '{name}'"
                        )));
                    }
                }
            }
        }
        if r.pos != body.len() {
            return Err(bad("trailing bytes after last tensor"));
        }
        Self::assemble(config, quant, big, small)
    }
}

fn f32_vec_from_le(data: &[u8], numel: usize, name: &str) -> Result<Vec<f32>> {
    if data.len() != numel * 4 {
        return Err(Error::InvalidArgument(format!(
            "load_quantized: '{name}' f32 payload is {} bytes, expected {}",
            data.len(),
            numel * 4
        )));
    }
    Ok(data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// Bounds-checked little-endian reader; every short read is an
/// `Err`, never a panic.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            Error::InvalidArgument("load_quantized: length overflow".into())
        })?;
        if end > self.buf.len() {
            return Err(Error::InvalidArgument(
                "load_quantized: truncated file".into(),
            ));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    /// Skip zero padding to the next `align`-byte file offset
    /// (MFQI v2 payload alignment).
    fn align_to(&mut self, align: usize) -> Result<()> {
        let rem = self.pos % align;
        if rem != 0 {
            self.take(align - rem)?;
        }
        Ok(())
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| {
            Error::InvalidArgument("load_quantized: value does not fit usize".into())
        })
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> MoreLFlash {
        MoreLFlash::new(MoreLFlashConfig::tiny())
    }

    #[test]
    fn crc32_known_vector() {
        // Standard check value for "123456789".
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn from_state_dict_validates_names_and_shapes() {
        let model = tiny();
        let state = model.state_dict();
        let cfg = model.config().clone();
        assert!(QuantizedModel::from_state_dict(&state, cfg.clone(), &QuantConfig::f32()).is_ok());
        // Missing tensor.
        assert!(QuantizedModel::from_state_dict(&state[1..], cfg.clone(), &QuantConfig::f32()).is_err());
        // Unknown tensor.
        let mut extra = state.clone();
        extra.push(("bogus".into(), Tensor::zeros(&[1])));
        assert!(QuantizedModel::from_state_dict(&extra, cfg.clone(), &QuantConfig::f32()).is_err());
        // Wrong shape.
        let mut wrong = state.clone();
        wrong[0].1 = Tensor::zeros(&[2, 2]);
        assert!(QuantizedModel::from_state_dict(&wrong, cfg.clone(), &QuantConfig::f32()).is_err());
        // Config mismatch (different layer count).
        let other = MoreLFlashConfig {
            layers: 4,
            ..cfg.clone()
        };
        assert!(QuantizedModel::from_state_dict(&state, other, &QuantConfig::f32()).is_err());
        // Duplicate tensor.
        let mut dup = state.clone();
        dup.push(state[0].clone());
        assert!(QuantizedModel::from_state_dict(&dup, cfg, &QuantConfig::f32()).is_err());
    }

    #[test]
    fn weight_bytes_shrink_with_quantization() {
        let model = tiny();
        let f32_model = QuantizedModel::from_model(&model, &QuantConfig::f32()).unwrap();
        let int8 = QuantizedModel::from_model(
            &model,
            &QuantConfig {
                kind: Some(QuantKind::Int8),
                ..QuantConfig::default()
            },
        )
        .unwrap();
        let int4 = QuantizedModel::from_model(&model, &QuantConfig::default()).unwrap();
        println!(
            "tiny weight_bytes f32={} int8={} int4={}",
            f32_model.weight_bytes(),
            int8.weight_bytes(),
            int4.weight_bytes()
        );
        assert!(int8.weight_bytes() < f32_model.weight_bytes());
        assert!(int4.weight_bytes() < int8.weight_bytes());
        // f32 bytes = 4 * parameter count (tied head counted once).
        assert_eq!(f32_model.weight_bytes(), model.num_params() * 4);
    }

    #[test]
    fn mfqi_roundtrip_and_corruption() {
        let model = tiny();
        for quant in [
            QuantConfig::f32(),
            QuantConfig {
                kind: Some(QuantKind::Int8),
                ..QuantConfig::default()
            },
            QuantConfig::default(),
        ] {
            let qm = QuantizedModel::from_model(&model, &quant).unwrap();
            let path = std::env::temp_dir().join(format!(
                "morel_flow_infer_mfqi_test_{}_{:?}.mfqi",
                std::process::id(),
                quant.kind
            ));
            qm.save_quantized(&path).unwrap();
            let loaded = QuantizedModel::load_quantized(&path).unwrap();
            assert_eq!(loaded.weight_bytes(), qm.weight_bytes());
            assert_eq!(loaded.config().vocab, qm.config().vocab);
            assert_eq!(loaded.config().layers, qm.config().layers);
            assert_eq!(loaded.config().alpha_floor, qm.config().alpha_floor);
            // Re-saving the loaded model reproduces the file exactly.
            let path2 = path.with_extension("mfqi2");
            loaded.save_quantized(&path2).unwrap();
            assert_eq!(std::fs::read(&path).unwrap(), std::fs::read(&path2).unwrap());

            let bytes = std::fs::read(&path).unwrap();
            // Bit flip in the payload -> CRC error.
            let mut corrupt = bytes.clone();
            let mid = corrupt.len() / 2;
            corrupt[mid] ^= 0xFF;
            assert!(QuantizedModel::from_mfqi_bytes(&corrupt).is_err());
            // Truncation -> error, not panic.
            assert!(QuantizedModel::from_mfqi_bytes(&bytes[..bytes.len() / 2]).is_err());
            assert!(QuantizedModel::from_mfqi_bytes(&bytes[..8]).is_err());
            assert!(QuantizedModel::from_mfqi_bytes(&[]).is_err());
            // Foreign content with a valid CRC -> bad magic error.
            let mut foreign = b"NOPE not a model at all........".to_vec();
            let crc = crc32(&foreign);
            foreign.extend_from_slice(&crc.to_le_bytes());
            assert!(QuantizedModel::from_mfqi_bytes(&foreign).is_err());
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_file(&path2);
        }
        // Missing file is an Io error.
        assert!(QuantizedModel::load_quantized(Path::new("/nonexistent/model.mfqi")).is_err());
    }

    #[test]
    fn mfqi_v1_loads_and_v2_mmaps() {
        let model = tiny();
        let qm = QuantizedModel::from_model(&model, &QuantConfig::default()).unwrap();
        let dir = std::env::temp_dir();
        let v1 = dir.join(format!("morel_mfqi_v1_{}.mfqi", std::process::id()));
        let v2 = dir.join(format!("morel_mfqi_v2_{}.mfqi", std::process::id()));
        // v1: unaligned payloads, copying load, byte-identical re-save.
        qm.save_quantized_version(&v1, 1).unwrap();
        let loaded_v1 = QuantizedModel::load_quantized(&v1).unwrap();
        assert_eq!(loaded_v1.weight_bytes(), qm.weight_bytes());
        assert!(!loaded_v1.emb_is_mapped(), "v1 load must copy");
        let v1_again = dir.join(format!("morel_mfqi_v1b_{}.mfqi", std::process::id()));
        loaded_v1.save_quantized_version(&v1_again, 1).unwrap();
        assert_eq!(std::fs::read(&v1).unwrap(), std::fs::read(&v1_again).unwrap());
        // v2: aligned payloads, mmap zero-copy on Unix, and the
        // loaded weights are identical to the v1-loaded ones.
        qm.save_quantized(&v2).unwrap();
        let loaded_v2 = QuantizedModel::load_quantized(&v2).unwrap();
        assert_eq!(loaded_v2.weight_bytes(), qm.weight_bytes());
        #[cfg(unix)]
        assert!(loaded_v2.emb_is_mapped(), "v2 load must mmap on Unix");
        // Re-saving the mmap-loaded model reproduces the v2 file.
        let v2_again = dir.join(format!("morel_mfqi_v2b_{}.mfqi", std::process::id()));
        loaded_v2.save_quantized(&v2_again).unwrap();
        assert_eq!(std::fs::read(&v2).unwrap(), std::fs::read(&v2_again).unwrap());
        for path in [&v1, &v2, &v1_again, &v2_again] {
            let _ = std::fs::remove_file(path);
        }
    }
}
