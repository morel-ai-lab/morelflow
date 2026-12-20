//! Import a bakeoff PyTorch checkpoint into MoreLFlow, via the MFTE
//! intermediate format produced by `scripts/convert_torch_ckpt.py`.
//!
//! Why an intermediate format: the Python converter parses the torch
//! zip + restricted pickle (no torch install needed, no pickle code
//! executed) and streams weights/moments into MFTE; this module then
//! either converts MFTE -> MFCK streaming (never materializing the
//! 3.5 GB state) or loads MFTE directly into a [`Trainer`]
//! (`Trainer::load_torch_export` in `src/train.rs`). The rollback
//! chain is MFCK -> MFTE (`convert_torch_ckpt.py from-mfck`) ->
//! ckpt.pt (`convert_torch_ckpt.py import`).
//!
//! MFTE format v1 (all integers little-endian; the Python side is
//! `scripts/convert_torch_ckpt.py` -- keep the two in sync):
//!
//! ```text
//! magic "MFTE" | version u32 (=1)
//! step u64 | tokens_seen u64 | opt_step u64 (u64::MAX if no optimizer)
//! flags u32   bit0: has optimizer, bit1: has gen_state
//! arch: name_len u32 + utf8
//! model config: vocab/d/layers/heads/ffn/seq_len/chunk/max_pos/
//!               transformer_every u64 x9, alpha_floor f32, beta_scale f32
//! optimizer hyper: lr f64, beta1 f64, beta2 f64, eps f64,
//!                  wd_decay f64, wd_nodecay f64, fused u8, decoupled u8
//!                  (lr is the lr at save time from param_groups, NOT
//!                  the schedule peak -- peak/warmup/horizon are not in
//!                  ckpt.pt and must be supplied by the operator)
//! gen_state len u64 | param_count u32 | gen_state raw bytes
//! entries (source order, "_orig_mod." stripped):
//!   name_len u32 + name | ndim u32 | dims u64[ndim] |
//!   flags u8 (bit0: moments present) |
//!   weight f32[numel] | exp_avg f32[numel] | exp_avg_sq f32[numel]
//! trailer: crc32 u32 over every preceding byte
//! ```
//!
//! Known differences vs a PyTorch resume (also in docs/TRAINING.md):
//! - Sampler RNG: torch `gen_state` (5056-byte CPU generator state)
//!   cannot drive MoreLFlow's splitmix64 sampler, so import reseeds
//!   the sampler from `TrainConfig::seed` and data window order will
//!   NOT match a PyTorch continuation batch-for-batch. The gen_state
//!   itself is never dropped: it is preserved verbatim in MFTE, in
//!   MFCK's MFEX extension segment, and through Trainer save/load,
//!   and written back byte-for-byte on rollback export to ckpt.pt,
//!   so PyTorch can restore the exact RNG state. It is not advanced
//!   by MoreLFlow training (it remains the state at import time).
//! - `wa.weight` (decayaf-unused, no gradient) has no AdamW state in
//!   PyTorch; absent moments are zero-filled here and named in the
//!   report. Since `wa` also gets no gradient in MoreLFlow, its
//!   moments staying zero is semantically identical.
//! - LR schedule: peak lr / warmup / total horizon are operator
//!   inputs. The importer cross-checks the schedule's lr at the
//!   imported step against the lr stored in the checkpoint and warns
//!   on mismatch -- a mismatch means the supplied schedule is not the
//!   one the run was actually on.
//!
//! Memory: [`convert_torch_export_to_mfck`] is fully streaming (index
//! of ~202 entries + bounded copy buffers). Loading into a `Trainer`
//! necessarily holds model + moments resident (~3.5 GB at default
//! size) plus one tensor at a time transiently (largest: the
//! 32768x1024 embedding, 128 MiB).

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::models::MoreLFlashConfig;
use crate::train::{
    crc32_update, LrScheduler, TrainConfig, Writer, CKPT_EXT_MAGIC, CKPT_EXT_VERSION,
    CKPT_MAGIC, CKPT_VERSION,
};

const MFTE_MAGIC: &[u8; 4] = b"MFTE";
const MFTE_VERSION: u32 = 1;
const COPY_CHUNK: usize = 1024 * 1024;

fn bad(msg: String) -> Error {
    Error::InvalidArgument(format!("torch import: {msg}"))
}

fn io_err(path: &Path, e: std::io::Error) -> Error {
    Error::Io(format!("torch import {}: {e}", path.display()))
}

/// Header of an MFTE file (see module docs for the byte layout).
#[derive(Clone, Debug)]
pub struct TorchExportHeader {
    pub step: u64,
    pub tokens_seen: u64,
    pub opt_step: Option<u64>,
    pub has_optimizer: bool,
    pub has_gen_state: bool,
    pub arch: String,
    pub vocab: usize,
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn: usize,
    /// Sequence length the PyTorch run trained at (from ckpt config).
    /// The operator's `TrainConfig::seq_len` may legitimately differ;
    /// the importer warns when it does.
    pub seq_len: usize,
    pub chunk: usize,
    pub max_pos: usize,
    pub transformer_every: usize,
    pub alpha_floor: f32,
    pub beta_scale: f32,
    /// lr stored in param_groups at save time (not the schedule peak).
    pub opt_lr_at_save: f64,
    pub betas: (f64, f64),
    pub eps: f64,
    pub wd_decay: f64,
    pub wd_nodecay: f64,
    pub fused: bool,
    pub decoupled_weight_decay: bool,
    pub gen_state_len: u64,
}

impl TorchExportHeader {
    /// Model config for building the MoreLFlash that this export
    /// belongs to. `bf16_linear` is a runtime choice, supplied by the
    /// operator's TrainConfig; extension switches stay off.
    pub fn model_config(&self, bf16_linear: bool) -> MoreLFlashConfig {
        MoreLFlashConfig {
            vocab: self.vocab,
            d: self.d,
            layers: self.layers,
            heads: self.heads,
            ffn: self.ffn,
            chunk: self.chunk,
            max_pos: self.max_pos,
            transformer_every: self.transformer_every,
            alpha_floor: self.alpha_floor,
            beta_scale: self.beta_scale,
            bf16_linear,
            ..MoreLFlashConfig::default()
        }
    }
}

/// What an import/conversion did, for operator logging. Warnings are
/// things the operator must consciously accept (RNG reseed, absent
/// moments, schedule cross-checks) -- never silently swallowed.
#[derive(Clone, Debug)]
pub struct TorchImportReport {
    pub step: usize,
    pub tokens_seen: u64,
    pub opt_step: usize,
    pub arch: String,
    pub param_count: usize,
    pub total_params: usize,
    pub moments_present: usize,
    /// Parameters whose moments were absent in the source and were
    /// zero-filled (the decayaf `wa.weight` set).
    pub moments_absent: Vec<String>,
    /// Bytes of torch gen_state preserved (0 if the source had none).
    pub gen_state_len: usize,
    /// LR-schedule position cross-check (stored lr vs supplied
    /// schedule at the imported step).
    pub lr_check: LrScheduleCheck,
    pub warnings: Vec<String>,
}

/// Result of cross-checking the operator-supplied LR schedule
/// against the lr stored in the checkpoint at save time. ckpt.pt
/// contains only the save-time lr and step -- peak/warmup/horizon
/// are operator inputs -- so this check is the evidence that the
/// supplied schedule position actually aligns with the run: a
/// candidate (peak, warmup, total, min_ratio) is self-consistent
/// iff its `lr_at(step)` (or `lr_at(step-1)`, depending on whether
/// the saver logged before/after incrementing) reproduces the
/// stored lr within tolerance.
#[derive(Clone, Copy, Debug)]
pub struct LrScheduleCheck {
    pub stored_lr: f64,
    pub lr_at_step: f64,
    pub lr_at_prev_step: f64,
    /// Min relative deviation over the two candidate positions.
    pub rel_deviation: f64,
    pub tolerance: f64,
    pub within_tolerance: bool,
}

/// Import options: LR cross-check tolerance and strictness.
#[derive(Clone, Copy, Debug)]
pub struct TorchImportOptions {
    /// Relative tolerance for the LR schedule cross-check.
    pub lr_tolerance: f64,
    /// Error (instead of warn) when the cross-check fails.
    pub strict_lr: bool,
}

impl Default for TorchImportOptions {
    fn default() -> Self {
        TorchImportOptions {
            lr_tolerance: 0.01,
            strict_lr: false,
        }
    }
}

/// Cross-check the supplied schedule against the stored lr.
pub fn lr_schedule_check(
    header: &TorchExportHeader,
    train: &TrainConfig,
    tolerance: f64,
) -> LrScheduleCheck {
    let scheduler = LrScheduler::from_config(train);
    let stored = header.opt_lr_at_save;
    let at_step = scheduler.lr_at(header.step as usize) as f64;
    let at_prev = scheduler.lr_at((header.step as usize).saturating_sub(1)) as f64;
    let rel = |a: f64| {
        if stored == 0.0 {
            a.abs()
        } else {
            (a - stored).abs() / stored.abs()
        }
    };
    let rel_deviation = rel(at_step).min(rel(at_prev));
    LrScheduleCheck {
        stored_lr: stored,
        lr_at_step: at_step,
        lr_at_prev_step: at_prev,
        rel_deviation,
        tolerance,
        within_tolerance: stored <= 0.0 || rel_deviation <= tolerance,
    }
}

impl TorchImportReport {
    pub fn summary(&self) -> String {
        let mut s = format!(
            "torch import: arch={} step={} tokens_seen={} opt_step={} \
             parameters={} total_params={} moments {}/{} present",
            self.arch,
            self.step,
            self.tokens_seen,
            self.opt_step,
            self.param_count,
            self.total_params,
            self.moments_present,
            self.param_count
        );
        if !self.moments_absent.is_empty() {
            s.push_str(&format!(
                "; moments absent (zero-filled): {}",
                self.moments_absent.join(", ")
            ));
        }
        s.push_str(&format!(
            "\n  lr schedule check: stored lr {:.6e} at step {},              supplied schedule lr_at(step)={:.6e} lr_at(step-1)={:.6e},              relative deviation {:.4}% (tolerance {:.2}%) -- {}",
            self.lr_check.stored_lr,
            self.step,
            self.lr_check.lr_at_step,
            self.lr_check.lr_at_prev_step,
            self.lr_check.rel_deviation * 100.0,
            self.lr_check.tolerance * 100.0,
            if self.lr_check.within_tolerance {
                "ALIGNED"
            } else {
                "MISMATCH: verify peak/warmup/total/min_lr_ratio"
            }
        ));
        s.push_str(&format!(
            "\n  torch gen_state: {} bytes preserved verbatim              (sampler reseeded; see warnings)",
            self.gen_state_len
        ));
        for w in &self.warnings {
            s.push_str(&format!("\n  warning: {w}"));
        }
        s
    }
}

/// Summary of an MFTE file without importing it.
#[derive(Clone, Debug)]
pub struct TorchExportInfo {
    pub header: TorchExportHeader,
    pub param_count: usize,
    pub total_params: usize,
    pub moments_present: usize,
    pub moments_absent: Vec<String>,
}

/// Expected `(name, shape)` list for a model config, in Rust
/// `named_parameters` order (src/models.rs). Derived by formula so
/// the full-size set can be validated without building a 290M-param
/// model; a unit test pins it against the tiny model's actual
/// `named_parameters` and the default config's 202 / 290,743,296.
pub fn expected_parameters(config: &MoreLFlashConfig) -> Vec<(String, Vec<usize>)> {
    let (d, ffn, heads) = (config.d, config.ffn, config.heads);
    let mut out = vec![("emb.weight".to_string(), vec![config.vocab, d])];
    for i in 0..config.layers {
        let p = format!("blocks.{i}.");
        if config.is_transformer_layer(i) {
            out.extend([
                (format!("{p}norm.w"), vec![d]),
                (format!("{p}wq.weight"), vec![d, d]),
                (format!("{p}wk.weight"), vec![d, d]),
                (format!("{p}wv.weight"), vec![d, d]),
                (format!("{p}wo.weight"), vec![d, d]),
                (format!("{p}post.w"), vec![d]),
                (format!("{p}ffn_gate.weight"), vec![ffn, d]),
                (format!("{p}ffn_up.weight"), vec![ffn, d]),
                (format!("{p}ffn_down.weight"), vec![d, ffn]),
            ]);
        } else {
            out.extend([
                (format!("{p}norm.w"), vec![d]),
                (format!("{p}wqkv.weight"), vec![3 * d, d]),
                (format!("{p}wo.weight"), vec![d, d]),
                (format!("{p}wa.weight"), vec![2, d]),
                (format!("{p}ww.weight"), vec![2, d]),
                (format!("{p}taps"), vec![3, d]),
                (format!("{p}walpha.weight"), vec![heads, d]),
                (format!("{p}post.w"), vec![d]),
                (format!("{p}wg.weight"), vec![1, d]),
                (format!("{p}ffn_gate_up.weight"), vec![2 * ffn, d]),
                (format!("{p}ffn_down.weight"), vec![d, ffn]),
            ]);
        }
    }
    out.push(("last.w".to_string(), vec![d]));
    out
}

#[derive(Clone, Debug)]
pub(crate) struct MfteEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub moments_present: bool,
    pub weight_offset: u64,
    pub m_offset: Option<u64>,
    pub v_offset: Option<u64>,
    pub numel: usize,
}

/// Streaming MFTE reader: verifies CRC, parses header + entry index
/// (offsets only), then serves tensor bytes by seek. The file itself
/// is never loaded whole.
pub(crate) struct MfteReader {
    path: PathBuf,
    file: File,
    gen_state_offset: u64,
    pub header: TorchExportHeader,
    pub entries: Vec<MfteEntry>,
    by_name: HashMap<String, usize>,
}

impl MfteReader {
    pub(crate) fn open(path: &Path) -> Result<MfteReader> {
        let file_size = std::fs::metadata(path)
            .map_err(|e| io_err(path, e))?
            .len();
        if file_size < 12 {
            return Err(bad(format!("{}: too short to be MFTE", path.display())));
        }
        // CRC pass (streaming) before trusting any offset in the file.
        {
            let mut f = File::open(path).map_err(|e| io_err(path, e))?;
            let mut crc = 0xFFFF_FFFFu32;
            let mut remaining = file_size - 4;
            let mut buf = vec![0u8; COPY_CHUNK];
            while remaining > 0 {
                let want = remaining.min(COPY_CHUNK as u64) as usize;
                f.read_exact(&mut buf[..want])
                    .map_err(|e| io_err(path, e))?;
                crc = crc32_update(crc, &buf[..want]);
                remaining -= want as u64;
            }
            let mut trailer = [0u8; 4];
            f.read_exact(&mut trailer).map_err(|e| io_err(path, e))?;
            let stored = u32::from_le_bytes(trailer);
            if crc ^ 0xFFFF_FFFF != stored {
                return Err(bad(format!(
                    "{}: MFTE CRC32 mismatch (computed {:#010x}, stored \
                     {:#010x}); file is corrupt or truncated",
                    path.display(),
                    crc ^ 0xFFFF_FFFF,
                    stored
                )));
            }
        }
        let mut file = File::open(path).map_err(|e| io_err(path, e))?;
        let body_end = file_size - 4;
        let mut cur = Cursor {
            file: &mut file,
            path,
        };
        if cur.take(4)? != MFTE_MAGIC {
            return Err(bad(format!("{}: bad magic, not MFTE", path.display())));
        }
        let version = cur.u32()?;
        if version != MFTE_VERSION {
            return Err(bad(format!(
                "{}: unsupported MFTE version {version}",
                path.display()
            )));
        }
        let step = cur.u64()?;
        let tokens_seen = cur.u64()?;
        let opt_step_raw = cur.u64()?;
        let flags = cur.u32()?;
        if flags & !0b11 != 0 {
            return Err(bad(format!(
                "{}: unknown MFTE header flags {flags:#x}",
                path.display()
            )));
        }
        let arch_len = cur.u32()? as usize;
        if arch_len > 4096 {
            return Err(bad(format!(
                "{}: implausible arch length {arch_len}",
                path.display()
            )));
        }
        let arch = String::from_utf8(cur.take(arch_len)?)
            .map_err(|_| bad(format!("{}: arch is not UTF-8", path.display())))?;
        let mut dims = [0usize; 9];
        for dim in &mut dims {
            *dim = cur.u64()? as usize;
        }
        let alpha_floor = cur.f32()?;
        let beta_scale = cur.f32()?;
        let opt_lr_at_save = cur.f64()?;
        let beta1 = cur.f64()?;
        let beta2 = cur.f64()?;
        let eps = cur.f64()?;
        let wd_decay = cur.f64()?;
        let wd_nodecay = cur.f64()?;
        let fused = cur.u8()? != 0;
        let decoupled = cur.u8()? != 0;
        let gen_state_len = cur.u64()?;
        let param_count = cur.u32()? as usize;
        let has_gen_state = flags & 2 != 0;
        if !has_gen_state && gen_state_len != 0 {
            return Err(bad(format!(
                "{}: gen_state length {gen_state_len} but flag unset",
                path.display()
            )));
        }
        // gen_state bytes follow (preserved verbatim for rollback;
        // the sampler cannot use them -- see module docs).
        let gen_state_offset = cur.position()?;
        cur.seek_relative(gen_state_len)?;
        let header = TorchExportHeader {
            step,
            tokens_seen,
            opt_step: if opt_step_raw == u64::MAX {
                None
            } else {
                Some(opt_step_raw)
            },
            has_optimizer: flags & 1 != 0,
            has_gen_state,
            arch,
            vocab: dims[0],
            d: dims[1],
            layers: dims[2],
            heads: dims[3],
            ffn: dims[4],
            seq_len: dims[5],
            chunk: dims[6],
            max_pos: dims[7],
            transformer_every: dims[8],
            alpha_floor,
            beta_scale,
            opt_lr_at_save,
            betas: (beta1, beta2),
            eps,
            wd_decay,
            wd_nodecay,
            fused,
            decoupled_weight_decay: decoupled,
            gen_state_len: if has_gen_state { gen_state_len } else { 0 },
        };
        let mut entries = Vec::with_capacity(param_count);
        let mut by_name = HashMap::with_capacity(param_count);
        for _ in 0..param_count {
            let name_len = cur.u32()? as usize;
            if name_len == 0 || name_len > 4096 {
                return Err(bad(format!(
                    "{}: implausible parameter name length {name_len}",
                    path.display()
                )));
            }
            let name = String::from_utf8(cur.take(name_len)?).map_err(|_| {
                bad(format!("{}: parameter name is not UTF-8", path.display()))
            })?;
            if by_name.contains_key(&name) {
                return Err(bad(format!(
                    "{}: duplicate parameter {name}",
                    path.display()
                )));
            }
            let ndim = cur.u32()? as usize;
            if ndim > 8 {
                return Err(bad(format!(
                    "{}: parameter {name} ndim {ndim} > 8",
                    path.display()
                )));
            }
            let mut shape = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                shape.push(cur.u64()? as usize);
            }
            let eflags = cur.u8()?;
            if eflags & !1 != 0 {
                return Err(bad(format!(
                    "{}: parameter {name} unknown entry flags {eflags:#x}",
                    path.display()
                )));
            }
            let moments_present = eflags & 1 != 0;
            let numel: usize = shape.iter().product();
            let nbytes = (numel as u64).checked_mul(4).ok_or_else(|| {
                bad(format!("parameter {name} size overflow"))
            })?;
            let weight_offset = cur.position()?;
            let m_offset = moments_present.then_some(weight_offset + nbytes);
            let v_offset = moments_present.then_some(weight_offset + 2 * nbytes);
            let end = weight_offset + nbytes * if moments_present { 3 } else { 1 };
            if end > body_end {
                return Err(bad(format!(
                    "{}: parameter {name} data overruns file (ends {end}, \
                     body ends {body_end})",
                    path.display()
                )));
            }
            by_name.insert(name.clone(), entries.len());
            entries.push(MfteEntry {
                name,
                shape,
                moments_present,
                weight_offset,
                m_offset,
                v_offset,
                numel,
            });
            cur.seek_absolute(end)?;
        }
        if cur.position()? != body_end {
            return Err(bad(format!(
                "{}: {} trailing bytes after last entry (before CRC)",
                path.display(),
                body_end - cur.position()?
            )));
        }
        Ok(MfteReader {
            path: path.to_path_buf(),
            file,
            gen_state_offset,
            header,
            entries,
            by_name,
        })
    }

    pub(crate) fn entry(&self, name: &str) -> Option<&MfteEntry> {
        self.by_name.get(name).map(|&i| &self.entries[i])
    }

    pub(crate) fn total_params(&self) -> usize {
        self.entries.iter().map(|e| e.numel).sum()
    }

    pub(crate) fn moments_absent(&self) -> Vec<String> {
        self.entries
            .iter()
            .filter(|e| !e.moments_present)
            .map(|e| e.name.clone())
            .collect()
    }

    /// Validate the entry set exactly against `expected` (missing /
    /// extra / shape mismatch are all named errors; nothing is
    /// silently skipped or zero-filled at this layer).
    pub(crate) fn validate_against(&self, expected: &[(String, Vec<usize>)]) -> Result<()> {
        let expected_map: HashMap<&str, &[usize]> = expected
            .iter()
            .map(|(n, s)| (n.as_str(), s.as_slice()))
            .collect();
        let missing: Vec<&str> = expected
            .iter()
            .map(|(n, _)| n.as_str())
            .filter(|n| !self.by_name.contains_key(*n))
            .collect();
        let extra: Vec<&str> = self
            .entries
            .iter()
            .map(|e| e.name.as_str())
            .filter(|n| !expected_map.contains_key(n))
            .collect();
        if !missing.is_empty() {
            return Err(bad(format!(
                "{}: missing {} expected parameters: {}{}",
                self.path.display(),
                missing.len(),
                missing[..missing.len().min(10)].join(", "),
                if missing.len() > 10 { ", ..." } else { "" }
            )));
        }
        if !extra.is_empty() {
            return Err(bad(format!(
                "{}: {} unexpected parameters: {}{}",
                self.path.display(),
                extra.len(),
                extra[..extra.len().min(10)].join(", "),
                if extra.len() > 10 { ", ..." } else { "" }
            )));
        }
        for e in &self.entries {
            let want = expected_map[e.name.as_str()];
            if e.shape != want {
                return Err(bad(format!(
                    "{}: parameter {} shape {:?} != expected {:?}",
                    self.path.display(),
                    e.name,
                    e.shape,
                    want
                )));
            }
        }
        Ok(())
    }

    /// Read one tensor's f32 values (transient, one tensor at a time).
    pub(crate) fn read_f32(&mut self, offset: u64, numel: usize) -> Result<Vec<f32>> {
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| io_err(&self.path, e))?;
        let mut bytes = vec![0u8; numel * 4];
        self.file
            .read_exact(&mut bytes)
            .map_err(|e| io_err(&self.path, e))?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Read the preserved torch gen_state bytes verbatim.
    pub(crate) fn read_gen_state(&mut self) -> Result<Vec<u8>> {
        let len = self.header.gen_state_len as usize;
        self.file
            .seek(SeekFrom::Start(self.gen_state_offset))
            .map_err(|e| io_err(&self.path, e))?;
        let mut buf = vec![0u8; len];
        self.file
            .read_exact(&mut buf)
            .map_err(|e| io_err(&self.path, e))?;
        Ok(buf)
    }

    /// Stream-copy `nbytes` from `offset` into an MFCK writer.
    fn copy_to(&mut self, offset: u64, nbytes: u64, w: &mut Writer) -> std::io::Result<()> {
        self.file.seek(SeekFrom::Start(offset))?;
        let mut remaining = nbytes;
        let mut buf = vec![0u8; COPY_CHUNK];
        while remaining > 0 {
            let want = remaining.min(COPY_CHUNK as u64) as usize;
            self.file.read_exact(&mut buf[..want])?;
            w.bytes(&buf[..want])?;
            remaining -= want as u64;
        }
        Ok(())
    }
}

struct Cursor<'a> {
    file: &'a mut File,
    path: &'a Path,
}

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; n];
        self.file
            .read_exact(&mut buf)
            .map_err(|e| io_err(self.path, e))?;
        Ok(buf)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn position(&mut self) -> Result<u64> {
        self.file
            .stream_position()
            .map_err(|e| io_err(self.path, e))
    }
    fn seek_relative(&mut self, n: u64) -> Result<()> {
        self.file
            .seek(SeekFrom::Current(n as i64))
            .map_err(|e| io_err(self.path, e))?;
        Ok(())
    }
    fn seek_absolute(&mut self, pos: u64) -> Result<()> {
        self.file
            .seek(SeekFrom::Start(pos))
            .map_err(|e| io_err(self.path, e))?;
        Ok(())
    }
}

/// Cross-checks shared by conversion and direct load: schedule lr at
/// the imported step vs the lr stored in the checkpoint, optimizer
/// hyper vs the operator's TrainConfig, seq_len, absent moments, RNG.
/// Returns operator-facing warnings (empty only if everything lines
/// up -- the RNG warning is unconditional, by design).
pub(crate) fn import_warnings(
    header: &TorchExportHeader,
    train: &TrainConfig,
    moments_absent: &[String],
    lr_tolerance: f64,
) -> Vec<String> {
    let mut warnings = Vec::new();
    // The stored lr is the lr the checkpoint's last step ran with
    // (bakeoff sets opt lr from lr_at(step) before stepping, then
    // saves after incrementing -- so compare against lr_at(step-1)
    // and lr_at(step); accept either, warn only if neither matches
    // within tolerance).
    let check = lr_schedule_check(header, train, lr_tolerance);
    if !check.within_tolerance {
        warnings.push(format!(
            "LR schedule cross-check FAILED: checkpoint stored lr \
             {:.6e} at step {}, but supplied schedule (peak {:.6e}, \
             warmup {}, total_steps {:?}, min_lr_ratio {}) gives \
             lr_at(step)={:.6e} / lr_at(step-1)={:.6e} (relative \
             deviation {:.4} > tolerance {:.4}). The peak/warmup/\
             horizon you supplied is probably not the plan this run \
             was on -- verify with the training session before \
             continuing.",
            check.stored_lr,
            header.step,
            train.lr,
            train.warmup_steps,
            train.total_steps(),
            train.min_lr_ratio,
            check.lr_at_step,
            check.lr_at_prev_step,
            check.rel_deviation,
            lr_tolerance
        ));
    }
    // Tolerances account for f32 storage in TrainConfig vs f64 in
    // the checkpoint (0.9f32 as f64 differs from 0.9 by ~2.4e-8).
    if (header.betas.0 - train.betas.0 as f64).abs() > 1e-6
        || (header.betas.1 - train.betas.1 as f64).abs() > 1e-6
    {
        warnings.push(format!(
            "betas mismatch: checkpoint {:?}, TrainConfig {:?}",
            header.betas, train.betas
        ));
    }
    if (header.eps - train.eps as f64).abs() > 1e-6 * header.eps.abs().max(1.0) {
        warnings.push(format!(
            "eps mismatch: checkpoint {}, TrainConfig {}",
            header.eps, train.eps
        ));
    }
    if (header.wd_decay - train.weight_decay as f64).abs() > 1e-6 {
        warnings.push(format!(
            "weight_decay mismatch: checkpoint decay group {}, \
             TrainConfig {}",
            header.wd_decay, train.weight_decay
        ));
    }
    if header.wd_nodecay != 0.0 {
        warnings.push(format!(
            "checkpoint nodecay group weight_decay is {} (MoreLFlow \
             nodecay group is always 0)",
            header.wd_nodecay
        ));
    }
    if header.seq_len != train.seq_len {
        warnings.push(format!(
            "seq_len change: PyTorch run trained at seq {}, supplied \
             TrainConfig seq_len {} (tokens/step changes accordingly)",
            header.seq_len, train.seq_len
        ));
    }
    if !moments_absent.is_empty() {
        warnings.push(format!(
            "{} parameters had no AdamW state in PyTorch (no gradient; \
             decayaf wa) and were zero-filled: {}",
            moments_absent.len(),
            moments_absent.join(", ")
        ));
    }
    warnings.push(
        "sampler RNG reseeded from TrainConfig.seed: torch gen_state \
         cannot drive the MoreLFlow sampler, so data window order \
         will not match a PyTorch continuation batch-for-batch \
         (weights/moments/step/tokens carry over exactly)"
            .to_string(),
    );
    warnings
}

fn require_optimizer(header: &TorchExportHeader, path: &Path) -> Result<usize> {
    if !header.has_optimizer {
        return Err(bad(format!(
            "{}: MFTE has no optimizer state; refusing to fabricate \
             moments for a training resume",
            path.display()
        )));
    }
    header.opt_step.map(|s| s as usize).ok_or_else(|| {
        bad(format!(
            "{}: MFTE optimizer present but opt_step absent",
            path.display()
        ))
    })
}

/// Inspect an MFTE file (CRC + structure + expected-set validation
/// against its own header config) without importing it.
pub fn inspect_torch_export(path: &Path) -> Result<TorchExportInfo> {
    let reader = MfteReader::open(path)?;
    let model_config = reader.header.model_config(false);
    reader.validate_against(&expected_parameters(&model_config))?;
    Ok(TorchExportInfo {
        param_count: reader.entries.len(),
        total_params: reader.total_params(),
        moments_present: reader
            .entries
            .iter()
            .filter(|e| e.moments_present)
            .count(),
        moments_absent: reader.moments_absent(),
        header: reader.header.clone(),
    })
}

/// Convert MFTE -> MFCK fully streaming: the output is a checkpoint
/// `Trainer::load_checkpoint` can resume from, with step/tokens/
/// moments restored and the sampler RNG reseeded from
/// `train.seed`. `train` supplies the schedule/shape fields ckpt.pt
/// does not contain (peak lr, warmup, total_tokens, micro/accum/seq,
/// bf16) -- they are written into the MFCK exactly as supplied, and
/// cross-checked against the checkpoint's stored lr (see
/// [`import_warnings`]). Atomic write (tmp sibling + rename).
pub fn convert_torch_export_to_mfck(
    mfte_path: &Path,
    mfck_path: &Path,
    train: &TrainConfig,
) -> Result<TorchImportReport> {
    convert_torch_export_to_mfck_with_options(
        mfte_path,
        mfck_path,
        train,
        TorchImportOptions::default(),
    )
}

/// [`convert_torch_export_to_mfck`] with explicit LR cross-check
/// options; `strict_lr` errors before writing anything when the
/// supplied schedule does not reproduce the stored lr.
pub fn convert_torch_export_to_mfck_with_options(
    mfte_path: &Path,
    mfck_path: &Path,
    train: &TrainConfig,
    options: TorchImportOptions,
) -> Result<TorchImportReport> {
    train.validate()?;
    let mut reader = MfteReader::open(mfte_path)?;
    let opt_step = require_optimizer(&reader.header, mfte_path)?;
    let model_config = reader.header.model_config(train.bf16);
    let expected = expected_parameters(&model_config);
    reader.validate_against(&expected)?;
    let total_params = reader.total_params();
    if total_params != model_config.num_params() {
        return Err(bad(format!(
            "total_params {total_params} != config formula {}",
            model_config.num_params()
        )));
    }
    let moments_absent = reader.moments_absent();
    let lr_check = lr_schedule_check(&reader.header, train, options.lr_tolerance);
    if options.strict_lr && !lr_check.within_tolerance {
        return Err(bad(format!(
            "LR schedule cross-check failed: stored lr {:.6e} at step \
             {}, supplied schedule gives lr_at(step)={:.6e} / \
             lr_at(step-1)={:.6e} (relative deviation {:.4} > \
             tolerance {:.4}); verify peak lr / warmup / total_tokens \
             / min_lr_ratio against the training plan -- nothing written",
            lr_check.stored_lr,
            reader.header.step,
            lr_check.lr_at_step,
            lr_check.lr_at_prev_step,
            lr_check.rel_deviation,
            options.lr_tolerance
        )));
    }
    let warnings =
        import_warnings(&reader.header, train, &moments_absent, options.lr_tolerance);
    let header = reader.header.clone();
    let gen_state_offset = reader.gen_state_offset;

    if let Some(parent) = mfck_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| io_err(mfck_path, e))?;
        }
    }
    let tmp_path = {
        let mut s = mfck_path.as_os_str().to_owned();
        s.push(".tmp");
        PathBuf::from(s)
    };
    let write_result = (|| -> std::io::Result<()> {
        let mut out = std::io::BufWriter::with_capacity(
            COPY_CHUNK,
            File::create(&tmp_path)?,
        );
        let mut w = Writer::new(&mut out);
        w.bytes(CKPT_MAGIC)?;
        w.u32(CKPT_VERSION)?;
        w.u64(header.step)?;
        w.u64(header.tokens_seen)?;
        // Sampler RNG: reseeded (splitmix64 initial state = seed).
        w.u64(train.seed)?;
        // TrainConfig block (same layout as train.rs write_checkpoint).
        w.f32(train.lr)?;
        w.u64(train.warmup_steps as u64)?;
        w.f32(train.min_lr_ratio)?;
        w.f32(train.weight_decay)?;
        w.f32(train.betas.0)?;
        w.f32(train.betas.1)?;
        w.f32(train.eps)?;
        w.f32(train.grad_clip)?;
        w.u64(train.micro_batch as u64)?;
        w.u64(train.accum_steps as u64)?;
        w.u64(train.seq_len as u64)?;
        w.u64(train.max_steps.map(|v| v as u64).unwrap_or(u64::MAX))?;
        w.u64(train.total_tokens.unwrap_or(u64::MAX))?;
        w.u64(train.seed)?;
        w.u8(train.bf16 as u8)?;
        // Model config block.
        for v in [
            model_config.vocab,
            model_config.d,
            model_config.layers,
            model_config.heads,
            model_config.ffn,
            model_config.chunk,
            model_config.max_pos,
            model_config.transformer_every,
        ] {
            w.u64(v as u64)?;
        }
        w.f32(model_config.alpha_floor)?;
        w.f32(model_config.beta_scale)?;
        w.u64(model_config.seed)?;
        // Weights in Rust named_parameters order.
        w.u32(expected.len() as u32)?;
        for (name, shape) in &expected {
            let entry = reader.entry(name).expect("validated above").clone();
            w.u32(name.len() as u32)?;
            w.bytes(name.as_bytes())?;
            w.u32(shape.len() as u32)?;
            for &dim in shape {
                w.u64(dim as u64)?;
            }
            reader.copy_to(entry.weight_offset, entry.numel as u64 * 4, &mut w)?;
        }
        // Optimizer groups in decay/nodecay construction order
        // (ndim>=2 first), matching Trainer::with_model.
        let zeros = vec![0u8; COPY_CHUNK];
        for decay_group in [true, false] {
            let group: Vec<&(String, Vec<usize>)> = expected
                .iter()
                .filter(|(_, shape)| (shape.len() >= 2) == decay_group)
                .collect();
            w.u64(opt_step as u64)?;
            w.u32(group.len() as u32)?;
            for (name, _) in group {
                let entry = reader.entry(name).expect("validated above").clone();
                w.u64(entry.numel as u64)?;
                for offset in [entry.m_offset, entry.v_offset] {
                    match offset {
                        Some(off) => {
                            reader.copy_to(off, entry.numel as u64 * 4, &mut w)?
                        }
                        None => {
                            // Absent moments (wa): zero-filled, and
                            // named in the report.
                            let mut remaining = entry.numel as u64 * 4;
                            while remaining > 0 {
                                let want = remaining.min(COPY_CHUNK as u64) as usize;
                                w.bytes(&zeros[..want])?;
                                remaining -= want as u64;
                            }
                        }
                    }
                }
            }
        }
        // MFEX extension: preserved torch gen_state, verbatim.
        if header.has_gen_state {
            w.bytes(CKPT_EXT_MAGIC)?;
            w.u32(CKPT_EXT_VERSION)?;
            w.u64(header.gen_state_len)?;
            reader.copy_to(gen_state_offset, header.gen_state_len, &mut w)?;
        }
        w.finish_crc()?;
        out.flush()?;
        out.get_ref().sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_result {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(io_err(mfck_path, e));
    }
    std::fs::rename(&tmp_path, mfck_path).map_err(|e| io_err(mfck_path, e))?;
    Ok(TorchImportReport {
        step: header.step as usize,
        tokens_seen: header.tokens_seen,
        opt_step,
        arch: header.arch.clone(),
        param_count: expected.len(),
        total_params,
        moments_present: expected.len() - moments_absent.len(),
        moments_absent,
        gen_state_len: header.gen_state_len as usize,
        lr_check,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::SyntheticTokens;
    use crate::models::MoreLFlash;
    use crate::nn::Module;
    use crate::train::Trainer;

    #[test]
    fn expected_parameters_matches_tiny_model_and_default_count() {
        let tiny = MoreLFlashConfig::tiny();
        let model = MoreLFlash::new(tiny.clone());
        let actual: Vec<(String, Vec<usize>)> = model
            .named_parameters()
            .into_iter()
            .map(|(n, p)| (n, p.shape().to_vec()))
            .collect();
        assert_eq!(expected_parameters(&tiny), actual);
        // Default decayaf config: 202 parameters, 290,743,296 total,
        // derived by formula without building the model.
        let default = MoreLFlashConfig::default();
        let expected = expected_parameters(&default);
        assert_eq!(expected.len(), 202);
        assert_eq!(
            expected.iter().map(|(_, s)| s.iter().product::<usize>()).sum::<usize>(),
            290_743_296
        );
        assert_eq!(default.num_params(), 290_743_296);
    }

    /// Build a tiny MFTE in torch definition order (taps first in the
    /// delta block) with known weights/moments; wa moments absent.
    fn tiny_mfte_bytes(step: u64) -> Vec<u8> {
        tiny_mfte_bytes_mode(step, false)
    }

    /// `weights_only`: same weights/step, moments zeroed and
    /// opt_step reset to 0 -- the loss-jump control group.
    fn tiny_mfte_bytes_mode(step: u64, weights_only: bool) -> Vec<u8> {
        let cfg = MoreLFlashConfig::tiny();
        let mut expected = expected_parameters(&cfg);
        // Torch order: move taps to the front of its block.
        let taps_pos = expected
            .iter()
            .position(|(n, _)| n == "blocks.0.taps")
            .unwrap();
        let taps = expected.remove(taps_pos);
        let norm_pos = expected
            .iter()
            .position(|(n, _)| n == "blocks.0.norm.w")
            .unwrap();
        expected.insert(norm_pos, taps);

        let mut b: Vec<u8> = Vec::new();
        let mut put = |bytes: &[u8]| b.extend_from_slice(bytes);
        put(MFTE_MAGIC);
        put(&MFTE_VERSION.to_le_bytes());
        put(&step.to_le_bytes());
        put(&(step * 64).to_le_bytes()); // tokens_seen
        put(&(if weights_only { 0 } else { step }).to_le_bytes()); // opt_step
        put(&3u32.to_le_bytes()); // flags: opt + gen_state
        let arch = b"delta2-hybrid2-decayaf";
        put(&(arch.len() as u32).to_le_bytes());
        put(arch);
        for v in [
            cfg.vocab, cfg.d, cfg.layers, cfg.heads, cfg.ffn, 16, cfg.chunk,
            cfg.max_pos, cfg.transformer_every,
        ] {
            put(&(v as u64).to_le_bytes());
        }
        put(&cfg.alpha_floor.to_le_bytes());
        put(&cfg.beta_scale.to_le_bytes());
        for v in [5.5e-4f64, 0.9, 0.95, 1e-8, 0.1, 0.0] {
            put(&v.to_le_bytes());
        }
        put(&[1u8, 1u8]); // fused, decoupled
        put(&5056u64.to_le_bytes()); // gen_state len
        put(&(expected.len() as u32).to_le_bytes());
        put(&vec![7u8; 5056]); // gen_state bytes
        for (name, shape) in &expected {
            let absent = name.ends_with(".wa.weight");
            put(&(name.len() as u32).to_le_bytes());
            put(name.as_bytes());
            put(&(shape.len() as u32).to_le_bytes());
            for &dim in shape {
                put(&(dim as u64).to_le_bytes());
            }
            put(&[if absent { 0u8 } else { 1u8 }]);
            let numel: usize = shape.iter().product();
            for i in 0..numel {
                let v = if name.ends_with("norm.w")
                    || name.ends_with("post.w")
                    || name == "last.w"
                {
                    1.0
                } else if name.ends_with(".taps") {
                    1.0 / 3.0
                } else if name.ends_with(".wa.weight")
                    || name.ends_with(".ww.weight")
                    || name.ends_with(".walpha.weight")
                    || name.ends_with(".wg.weight")
                {
                    0.0
                } else {
                    0.02 * ((i as f32 * 0.618_034) + name.len() as f32).sin()
                };
                put(&v.to_le_bytes());
            }
            if !absent {
                for i in 0..numel {
                    let v = if weights_only {
                        0.0
                    } else {
                        1e-4f32 * (1.0 + (i % 11) as f32 * 0.1)
                    };
                    put(&v.to_le_bytes());
                }
                for i in 0..numel {
                    let v = if weights_only {
                        0.0
                    } else {
                        1e-6f32 * (1.0 + (i % 11) as f32 * 0.1)
                    };
                    put(&v.to_le_bytes());
                }
            }
        }
        let crc = crate::train::crc32(&b);
        b.extend_from_slice(&crc.to_le_bytes());
        b
    }

    fn test_dir(tag: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/tmp")
            .join(format!("morel-flow-torch-import-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn tiny_train_config() -> TrainConfig {
        TrainConfig {
            lr: 3e-3,
            warmup_steps: 2,
            min_lr_ratio: 0.1,
            micro_batch: 2,
            accum_steps: 2,
            seq_len: 16,
            log_every: 1,
            seed: 42,
            total_tokens: Some(64 * 1000),
            ..TrainConfig::default()
        }
    }

    #[test]
    fn tiny_mfte_convert_load_train_roundtrip() {
        let dir = test_dir("roundtrip");
        let mfte = dir.join("tiny.mfte");
        std::fs::write(&mfte, tiny_mfte_bytes(7)).unwrap();

        let info = inspect_torch_export(&mfte).unwrap();
        assert_eq!(info.header.step, 7);
        assert_eq!(info.param_count, 22);
        assert_eq!(info.moments_present, 21);
        assert_eq!(info.moments_absent, vec!["blocks.0.wa.weight".to_string()]);

        // Streaming conversion to MFCK.
        let mfck = dir.join("tiny.mfck");
        let report =
            convert_torch_export_to_mfck(&mfte, &mfck, &tiny_train_config()).unwrap();
        assert_eq!(report.step, 7);
        assert_eq!(report.tokens_seen, 7 * 64);
        assert_eq!(report.opt_step, 7);
        assert_eq!(report.moments_absent.len(), 1);

        // Direct load into a Trainer + forward + continue training.
        let data = SyntheticTokens::new(200_000, 64, 3);
        let mut trainer =
            Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        let report = trainer.load_torch_export(&mfte).unwrap();
        assert_eq!(trainer.step(), 7);
        assert_eq!(trainer.tokens_seen(), 7 * 64);
        assert_eq!(trainer.optimizer_step_counts(), (7, 7));
        assert!(report
            .warnings
            .iter()
            .any(|w| w.contains("sampler RNG reseeded")));
        assert_eq!(report.gen_state_len, 5056);
        assert_eq!(trainer.torch_gen_state(), Some(vec![7u8; 5056].as_slice()));

        let ids: Vec<usize> = (0..32).map(|i| (i * 7 + 1) % 64).collect();
        let targets: Vec<usize> = (0..32).map(|i| (i * 7 + 8) % 64).collect();
        let loss_before = crate::tensor::no_grad(|| {
            trainer
                .model()
                .forward_with_loss(&ids, &targets, 2, 16)
                .1
                .item()
        });
        assert!(loss_before.is_finite(), "loss {loss_before}");

        // The MFCK from streaming conversion loads to the same state:
        // identical loss bit-for-bit on CPU.
        let mut from_mfck =
            Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        let info = from_mfck.load_checkpoint(&mfck).unwrap();
        assert_eq!(info.step, 7);
        assert_eq!(from_mfck.optimizer_step_counts(), (7, 7));
        // gen_state survived MFTE -> MFCK (MFEX) -> Trainer verbatim.
        assert_eq!(
            from_mfck.torch_gen_state(),
            Some(vec![7u8; 5056].as_slice())
        );
        let loss_mfck = crate::tensor::no_grad(|| {
            from_mfck
                .model()
                .forward_with_loss(&ids, &targets, 2, 16)
                .1
                .item()
        });
        assert_eq!(loss_before, loss_mfck);

        // Continue training: loss finite, parameters move, wa stays
        // zero (no gradient), optimizer steps advance from 7.
        let weights_before: Vec<Vec<f32>> = trainer
            .model()
            .state_dict()
            .into_iter()
            .map(|(_, t)| t.data())
            .collect();
        let mut losses = Vec::new();
        trainer
            .train_steps(3, |log| losses.push(log.loss))
            .unwrap();
        assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
        assert_eq!(trainer.step(), 10);
        assert_eq!(trainer.optimizer_step_counts(), (10, 10));
        let state_after = trainer.model().state_dict();
        let mut any_changed = false;
        for ((name, t), before) in state_after.iter().zip(&weights_before) {
            if name.ends_with(".wa.weight") {
                assert!(t.data().iter().all(|&v| v == 0.0), "wa stays zero");
            } else if t.data() != *before {
                any_changed = true;
            }
        }
        assert!(any_changed, "training must update parameters");

        // Save + reload MFCK: same loss.
        let saved = dir.join("after.mfck");
        trainer.save_checkpoint(&saved).unwrap();
        let mut reloaded =
            Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        reloaded.load_checkpoint(&saved).unwrap();
        assert_eq!(reloaded.step(), 10);
        // ...and through a Trainer save/load cycle.
        assert_eq!(reloaded.torch_gen_state(), Some(vec![7u8; 5056].as_slice()));
        let loss_a = crate::tensor::no_grad(|| {
            trainer.model().forward_with_loss(&ids, &targets, 2, 16).1.item()
        });
        let loss_b = crate::tensor::no_grad(|| {
            reloaded.model().forward_with_loss(&ids, &targets, 2, 16).1.item()
        });
        assert_eq!(loss_a, loss_b);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Resume loss-curve equivalence (local, Rust-side): continuing
    /// from the converted MFCK must reproduce continuing from the
    /// direct MFTE load step-for-step (same weights/moments/step/
    /// sampler seed/data), while a weights-only import (moments
    /// zeroed, opt step reset) must visibly jump -- quantifying why
    /// carrying optimizer state is a hard requirement. The PyTorch
    /// resume curve cannot be compared locally (no torch); that
    /// comparison is an on-card acceptance item (docs/TRAINING.md).
    #[test]
    fn resume_loss_curve_equivalence_and_weights_only_jump() {
        let dir = test_dir("loss-curve");
        let mfte = dir.join("tiny.mfte");
        std::fs::write(&mfte, tiny_mfte_bytes(7)).unwrap();
        let mfck = dir.join("tiny.mfck");
        convert_torch_export_to_mfck(&mfte, &mfck, &tiny_train_config()).unwrap();
        let data = SyntheticTokens::new(200_000, 64, 3);

        let run_curve = |trainer: &mut Trainer<SyntheticTokens>| -> Vec<f32> {
            let mut losses = Vec::new();
            trainer
                .train_steps(20, |log| losses.push(log.loss))
                .unwrap();
            losses
        };

        // Baseline: direct MFTE load, no MFCK conversion.
        let mut direct =
            Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        direct.load_torch_export(&mfte).unwrap();
        let direct_losses = run_curve(&mut direct);

        // Converted: MFTE -> MFCK -> load_checkpoint.
        let mut converted =
            Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        converted.load_checkpoint(&mfck).unwrap();
        let converted_losses = run_curve(&mut converted);

        let max_dev = direct_losses
            .iter()
            .zip(&converted_losses)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "loss curve direct vs converted (20 steps): max |dev| = {max_dev:e}; \
             direct[0]={:.6} direct[19]={:.6}",
            direct_losses[0], direct_losses[19]
        );
        assert!(
            max_dev <= 1e-7,
            "converted resume must match direct resume near-bitwise, \
             max dev {max_dev:e}: direct {direct_losses:?} vs \
             converted {converted_losses:?}"
        );

        // Control: weights-only (moments zeroed, opt step reset).
        let wo_mfte = dir.join("tiny-weights-only.mfte");
        std::fs::write(&wo_mfte, tiny_mfte_bytes_mode(7, true)).unwrap();
        let mut weights_only =
            Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        weights_only.load_torch_export(&wo_mfte).unwrap();
        assert_eq!(weights_only.optimizer_step_counts(), (0, 0));
        let wo_losses = run_curve(&mut weights_only);
        let wo_first = (wo_losses[0] - direct_losses[0]).abs();
        let wo_max = wo_losses
            .iter()
            .zip(&direct_losses)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let wo_final = (wo_losses[19] - direct_losses[19]).abs();
        println!(
            "loss curve weights-only vs full-state (20 steps): \
             first-step |dev| = {wo_first:.6}, max |dev| = {wo_max:.6}, \
             final |dev| = {wo_final:.6}; weights-only[0]={:.6} \
             weights-only[19]={:.6}",
            wo_losses[0], wo_losses[19]
        );
        assert!(
            wo_max > 10.0 * max_dev.max(1e-7) && wo_max > 1e-4,
            "weights-only import must measurably jump vs full-state \
             resume (max dev {wo_max})"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn strict_lr_schedule_check() {
        let dir = test_dir("strict-lr");
        let mfte = dir.join("tiny.mfte");
        std::fs::write(&mfte, tiny_mfte_bytes(7)).unwrap();
        let data = SyntheticTokens::new(200_000, 64, 3);
        // Stored lr is 5.5e-4; tiny_train_config peak 3e-3 schedule
        // gives ~3e-3 at step 7: strict mode must refuse.
        let mut trainer =
            Trainer::new(tiny_train_config(), MoreLFlashConfig::tiny(), &data).unwrap();
        let err = trainer
            .load_torch_export_with_options(
                &mfte,
                TorchImportOptions {
                    lr_tolerance: 0.01,
                    strict_lr: true,
                },
            )
            .unwrap_err();
        assert!(format!("{err}").contains("LR schedule"), "{err}");
        assert_eq!(trainer.step(), 0, "strict failure mutates nothing");
        // Aligned schedule: constant 5.5e-4 (peak = stored, no decay).
        let aligned = TrainConfig {
            lr: 5.5e-4,
            warmup_steps: 0,
            min_lr_ratio: 1.0,
            ..tiny_train_config()
        };
        let mut trainer =
            Trainer::new(aligned, MoreLFlashConfig::tiny(), &data).unwrap();
        let report = trainer
            .load_torch_export_with_options(
                &mfte,
                TorchImportOptions {
                    lr_tolerance: 0.01,
                    strict_lr: true,
                },
            )
            .unwrap();
        assert!(report.lr_check.within_tolerance);
        assert!(report.lr_check.rel_deviation < 1e-6);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tiny_mfte_negative_cases_error_loudly() {
        let dir = test_dir("negative");
        let good = tiny_mfte_bytes(7);

        // Corrupt byte -> CRC mismatch.
        let mut corrupt = good.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 0xFF;
        let path = dir.join("corrupt.mfte");
        std::fs::write(&path, &corrupt).unwrap();
        let err = inspect_torch_export(&path).unwrap_err();
        assert!(format!("{err}").contains("CRC"), "{err}");

        // Truncated.
        std::fs::write(&path, &good[..good.len() / 2]).unwrap();
        assert!(inspect_torch_export(&path).is_err());

        // Renamed parameter (missing + extra) with valid CRC.
        let mut renamed = good.clone();
        let pos = renamed
            .windows(b"last.w".len())
            .rposition(|w| w == b"last.w")
            .unwrap();
        renamed[pos] = b'X';
        let crc = crate::train::crc32(&renamed[..renamed.len() - 4]);
        let n = renamed.len();
        renamed[n - 4..].copy_from_slice(&crc.to_le_bytes());
        std::fs::write(&path, &renamed).unwrap();
        let err = inspect_torch_export(&path).unwrap_err();
        assert!(format!("{err}").contains("missing"), "{err}");

        // Model-config mismatch on direct load (vocab 128 trainer).
        std::fs::write(&path, &good).unwrap();
        let data = SyntheticTokens::new(200_000, 64, 3);
        let mut wrong = Trainer::new(
            tiny_train_config(),
            MoreLFlashConfig {
                vocab: 128,
                ..MoreLFlashConfig::tiny()
            },
            &data,
        )
        .unwrap();
        let err = wrong.load_torch_export(&path).unwrap_err();
        assert!(format!("{err}").contains("vocab"), "{err}");
        assert_eq!(wrong.step(), 0, "failed load mutates nothing");
        std::fs::remove_dir_all(&dir).ok();
    }
}
