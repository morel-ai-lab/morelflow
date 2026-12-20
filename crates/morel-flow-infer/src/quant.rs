//! Symmetric group-wise weight quantization (int8 / int4 / fp8) with
//! decode-optimized GEMV kernels.
//!
//! # Layout and semantics
//!
//! A weight matrix is `[rows = out_features, cols = in_features]`,
//! row-major. Each row is split along `cols` into groups of
//! `group_size` consecutive columns; **`group_size` must divide
//! `cols`** (construction fails otherwise — there is no tail group).
//! Every group has one f32 scale and symmetric quantization:
//!
//! - [`QuantKind::Int8`]: `scale = max_abs / 127`, values in
//!   `[-127, 127]` (`-128` is never produced), one byte per value.
//! - [`QuantKind::Fp8`]: `scale = max_abs / 448`, values are
//!   IEEE-style e4m3 bytes (1 sign / 4 exponent bias-7 / 3
//!   mantissa bits, subnormals included, max finite 448 =
//!   `0x7E`; the NaN codes `0x7F`/`0xFF` are never produced),
//!   one byte per value, round-to-nearest-even on encode.
//! - [`QuantKind::Int4`]: `scale = max_abs / 7`, values in
//!   `[-7, 7]` (`-8` is never produced), two values per byte: the
//!   low nibble holds the even column, the high nibble the odd
//!   column, each a 4-bit two's-complement integer. A row occupies
//!   `ceil(cols / 2)` bytes; when `cols` is odd the final high
//!   nibble is zero padding.
//!
//! An all-zero group gets `scale = 0.0` and zero values, so it
//! dequantizes to exact zeros. Dequantization is `q * scale`
//! (fp8: `e4m3_decode(byte) * scale`); round-trip error per
//! element is at most `scale / 2` for the integer kinds and
//! half an e4m3 ulp (relative, up to ~6% near binade
//! bottoms) for fp8.
//! `data` is row-major packed values, `scales` is
//! `[rows, cols / group_size]` row-major — exactly what
//! [`QuantizedMatrix::data`] / [`QuantizedMatrix::scales`] expose and
//! [`QuantizedMatrix::from_packed`] accepts back.
//!
//! # Kernels
//!
//! Activations stay f32. `matvec` (the decode GEMV) dispatches at
//! runtime, in order:
//!
//! 1. **AVX512-VNNI** (rustc >= 1.89 builds; int8 always, int4
//!    additionally needs AVX512-VBMI for nibble unpacking):
//!    activations are dynamically quantized per group and the dot
//!    product runs as integer `vpdpbusd`. See the numeric note
//!    below.
//! 2. **AVX512F** dequantize-to-f32 + FMA (rustc >= 1.89 builds,
//!    gated by `cfg(morel_flow_avx512_stable)` from build.rs).
//! 3. **AVX2+FMA** dequantize-to-f32 + FMA.
//! 4. **Scalar** fallback (also the only path on non-x86_64, and for
//!    int4 with an odd `group_size`, whose groups do not start on a
//!    nibble boundary).
//!
//! `matmul` (batched, prefill-shaped) uses paths 2–4 with the weight
//! row as the outer loop so each packed row is reused across the
//! batch; it never uses the VNNI path. The `*_parallel` variants
//! split output rows across a [`ThreadPool`] and produce bitwise
//! identical results to the single-threaded versions.
//!
//! # Numeric note: VNNI path
//!
//! `vpdpbusd` computes unsigned×signed byte products with pairwise
//! i16 saturation. Weights are biased to unsigned (`q + 128`, via
//! xor 0x80) and activations are quantized per group to signed
//! values clamped to `[-63, 63]` — not `[-127, 127]` — because
//! `2 * 255 * 63 = 32130 < 32767` guarantees the pairwise sums can
//! never saturate for any stored weight byte. The bias is removed
//! with the exact correction `-128 * sum(x_q)` per group, so the
//! integer dot itself is exact; the only added error versus the FMA
//! paths is the per-group activation quantization (step
//! `max_abs_x / 63`). Results therefore differ slightly from the FMA
//! paths — typically well under 1% relative on the dot product, but
//! callers comparing against an f32 reference should use a tolerance
//! that accounts for it (the tests in this module derive a rigorous
//! bound). AVX-VNNI (non-512) is deliberately not used: its
//! `target_feature` stabilization is less certain across the
//! toolchains this crate supports, and such CPUs take the AVX2+FMA
//! path instead.

use crate::pool::ThreadPool;
use morel_flow::{Error, Result};

/// Quantization width for a [`QuantizedMatrix`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantKind {
    /// 8 bits per weight, values in `[-127, 127]`.
    Int8,
    /// 4 bits per weight (two per byte), values in `[-7, 7]`.
    Int4,
    /// 8 bits per weight, e4m3 float values in `[-448, 448]`.
    Fp8,
}

impl QuantKind {
    /// Bits per stored weight value.
    pub fn bits(self) -> usize {
        match self {
            QuantKind::Int8 => 8,
            QuantKind::Int4 => 4,
            QuantKind::Fp8 => 8,
        }
    }

    /// Largest magnitude of a quantized value (symmetric range).
    fn qmax(self) -> i32 {
        match self {
            QuantKind::Int8 => 127,
            QuantKind::Int4 => 7,
            QuantKind::Fp8 => 448,
        }
    }

    /// Packed bytes per row for `cols` columns.
    fn row_bytes(self, cols: usize) -> usize {
        match self {
            QuantKind::Int8 => cols,
            QuantKind::Int4 => cols.div_ceil(2),
            QuantKind::Fp8 => cols,
        }
    }
}

/// Rows ahead to prefetch in GEMV loops (see `prefetch_row`).
const PREFETCH_ROWS: usize = 8;

/// A read-only memory mapping of a model file (Unix `mmap`,
/// hand-declared FFI — no libc crate, keeping the zero-dependency
/// rule). Quantized weights loaded from an MFQI v2 file point
/// straight into the mapping: no copy at load, pages fault in on
/// first use and are shared/evictable by the OS, so resident
/// memory tracks the working set instead of the file size.
pub(crate) struct Mmap {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the mapping is PROT_READ/MAP_PRIVATE and never mutated
// through this handle; sharing the bytes across threads is sound.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    /// Map `path` read-only. Errors (including non-Unix targets)
    /// let the caller fall back to reading + copying.
    pub(crate) fn map_file(path: &std::path::Path) -> Result<std::sync::Arc<Self>> {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let file = std::fs::File::open(path)
                .map_err(|e| Error::Io(format!("mmap {}: {e}", path.display())))?;
            let len = file
                .metadata()
                .map_err(|e| Error::Io(format!("mmap {}: {e}", path.display())))?
                .len() as usize;
            if len == 0 {
                return Err(Error::Io(format!("mmap {}: empty file", path.display())));
            }
            // SAFETY: fd is valid for the call; the mapping keeps
            // the file alive after `file` is dropped. PROT_READ=1,
            // MAP_PRIVATE=2 on Linux and macOS.
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    1,
                    2,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr.is_null() || ptr as isize == -1 {
                return Err(Error::Io(format!(
                    "mmap {}: {}",
                    path.display(),
                    std::io::Error::last_os_error()
                )));
            }
            Ok(std::sync::Arc::new(Mmap {
                ptr: ptr as *mut u8,
                len,
            }))
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            Err(Error::Io("mmap not supported on this platform".into()))
        }
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr/len describe the live mapping; see Send/Sync.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: ptr/len are exactly what mmap returned.
        unsafe {
            munmap(self.ptr as *mut std::ffi::c_void, self.len);
        }
    }
}

#[cfg(unix)]
extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
}

/// Weight storage: owned buffer, or a slice of a memory-mapped
/// model file (zero-copy load). The `Mapped` variant's offset,
/// length and alignment are validated at construction; the
/// `Arc<Mmap>` keeps the mapping alive as long as any tensor
/// points into it.
#[derive(Clone)]
pub(crate) enum Storage<T> {
    Owned(Vec<T>),
    Mapped {
        map: std::sync::Arc<Mmap>,
        offset: usize,
        len: usize,
    },
}

impl<T> Storage<T> {
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Storage::Owned(v) => v,
            Storage::Mapped { map, offset, len } => {
                // SAFETY: construction validated offset+len*T
                // inside the mapping and offset alignment for T;
                // the Arc keeps the mapping alive.
                unsafe {
                    std::slice::from_raw_parts(
                        map.ptr.add(*offset) as *const T,
                        *len,
                    )
                }
            }
        }
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Storage::Owned(v) => v.len(),
            Storage::Mapped { len, .. } => *len,
        }
    }

    #[cfg(test)]
    pub(crate) fn is_mapped(&self) -> bool {
        matches!(self, Storage::Mapped { .. })
    }

    /// Build mapped storage after validating bounds + alignment.
    pub(crate) fn mapped(
        map: std::sync::Arc<Mmap>,
        offset: usize,
        len: usize,
    ) -> Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| Error::InvalidArgument("mapped storage size overflow".into()))?;
        if offset % std::mem::align_of::<T>() != 0
            || offset.checked_add(bytes).map_or(true, |end| end > map.len())
        {
            return Err(Error::InvalidArgument(format!(
                "mapped storage offset {offset} len {len} outside file of {} bytes or misaligned",
                map.len()
            )));
        }
        Ok(Storage::Mapped { map, offset, len })
    }
}

impl<T> std::fmt::Debug for Storage<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Storage::Owned(v) => write!(f, "Owned(len={})", v.len()),
            Storage::Mapped { offset, len, .. } => {
                write!(f, "Mapped(offset={offset}, len={len})")
            }
        }
    }
}

/// A group-wise symmetrically quantized weight matrix; see the
/// module docs for layout and semantics.
#[derive(Clone, Debug)]
pub struct QuantizedMatrix {
    rows: usize,
    cols: usize,
    kind: QuantKind,
    group_size: usize,
    /// Packed values, row-major, `rows * kind.row_bytes(cols)` bytes.
    data: Storage<u8>,
    /// Per-group scales, `[rows, cols / group_size]` row-major.
    scales: Storage<f32>,
}

/// Validate dimensions shared by both constructors; returns the
/// number of groups per row.
fn validate_dims(rows: usize, cols: usize, group_size: usize) -> Result<usize> {
    if rows == 0 {
        return Err(Error::EmptyDimension { name: "rows" });
    }
    if cols == 0 {
        return Err(Error::EmptyDimension { name: "cols" });
    }
    if group_size == 0 {
        return Err(Error::EmptyDimension { name: "group_size" });
    }
    if cols % group_size != 0 {
        return Err(Error::InvalidArgument(format!(
            "group_size {group_size} must divide cols {cols} (no tail groups)"
        )));
    }
    Ok(cols / group_size)
}

fn checked_len(a: usize, b: usize, what: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::InvalidArgument(format!("{what} size overflow")))
}

impl QuantizedMatrix {
    /// Quantize a dense `[rows, cols]` row-major f32 matrix.
    ///
    /// `group_size` must divide `cols`. Inputs are assumed finite;
    /// NaN/inf weights produce unspecified (but memory-safe) values.
    pub fn quantize(
        data: &[f32],
        rows: usize,
        cols: usize,
        kind: QuantKind,
        group_size: usize,
    ) -> Result<Self> {
        let groups = validate_dims(rows, cols, group_size)?;
        let expected = checked_len(rows, cols, "dense matrix")?;
        if data.len() != expected {
            return Err(Error::ShapeMismatch {
                expected,
                got: data.len(),
            });
        }
        let row_bytes = kind.row_bytes(cols);
        let mut packed = vec![0u8; checked_len(rows, row_bytes, "packed matrix")?];
        let mut scales = vec![0.0f32; checked_len(rows, groups, "scales")?];
        let qmax = kind.qmax();
        for row in 0..rows {
            for g in 0..groups {
                let base = row * cols + g * group_size;
                let group = &data[base..base + group_size];
                let max_abs = group.iter().fold(0.0f32, |m, w| m.max(w.abs()));
                let scale = max_abs / qmax as f32;
                scales[row * groups + g] = scale;
                if max_abs == 0.0 {
                    continue; // packed bytes already zero, scale 0
                }
                for (i, &w) in group.iter().enumerate() {
                    let col = g * group_size + i;
                    if kind == QuantKind::Fp8 {
                        packed[row * row_bytes + col] = f32_to_e4m3(w / scale);
                        continue;
                    }
                    let q = (w / scale).round().clamp(-(qmax as f32), qmax as f32) as i32;
                    match kind {
                        QuantKind::Int8 => {
                            packed[row * row_bytes + col] = q as i8 as u8;
                        }
                        QuantKind::Fp8 => unreachable!("handled above"),
                        QuantKind::Int4 => {
                            let byte = &mut packed[row * row_bytes + col / 2];
                            if col % 2 == 0 {
                                *byte |= (q as u8) & 0x0F;
                            } else {
                                *byte |= ((q as u8) & 0x0F) << 4;
                            }
                        }
                    }
                }
            }
        }
        Ok(QuantizedMatrix {
            rows,
            cols,
            kind,
            group_size,
            data: Storage::Owned(packed),
            scales: Storage::Owned(scales),
        })
    }

    /// Rebuild a matrix from packed bytes and scales previously
    /// obtained from [`data`](Self::data) / [`scales`](Self::scales)
    /// (or produced by an external quantizer following the module
    /// layout). Lengths are validated exactly.
    pub fn from_packed(
        rows: usize,
        cols: usize,
        kind: QuantKind,
        group_size: usize,
        data: Vec<u8>,
        scales: Vec<f32>,
    ) -> Result<Self> {
        let groups = validate_dims(rows, cols, group_size)?;
        let expected_data = checked_len(rows, kind.row_bytes(cols), "packed matrix")?;
        if data.len() != expected_data {
            return Err(Error::ShapeMismatch {
                expected: expected_data,
                got: data.len(),
            });
        }
        let expected_scales = checked_len(rows, groups, "scales")?;
        if scales.len() != expected_scales {
            return Err(Error::ShapeMismatch {
                expected: expected_scales,
                got: scales.len(),
            });
        }
        Ok(QuantizedMatrix {
            rows,
            cols,
            kind,
            group_size,
            data: Storage::Owned(data),
            scales: Storage::Owned(scales),
        })
    }

    /// Build from slices of a memory-mapped MFQI v2 file without
    /// copying: `data_offset`/`scales_offset` are byte offsets
    /// into `map`. Lengths and alignment are validated exactly
    /// as in [`from_packed`](Self::from_packed).
    pub(crate) fn from_mapped(
        rows: usize,
        cols: usize,
        kind: QuantKind,
        group_size: usize,
        map: std::sync::Arc<Mmap>,
        data_offset: usize,
        data_len: usize,
        scales_offset: usize,
        scales_len: usize,
    ) -> Result<Self> {
        let groups = validate_dims(rows, cols, group_size)?;
        let expected_data = checked_len(rows, kind.row_bytes(cols), "packed matrix")?;
        if data_len != expected_data {
            return Err(Error::ShapeMismatch {
                expected: expected_data,
                got: data_len,
            });
        }
        let expected_scales = checked_len(rows, groups, "scales")?;
        if scales_len != expected_scales {
            return Err(Error::ShapeMismatch {
                expected: expected_scales,
                got: scales_len,
            });
        }
        Ok(QuantizedMatrix {
            rows,
            cols,
            kind,
            group_size,
            data: Storage::mapped(map.clone(), data_offset, data_len)?,
            scales: Storage::mapped(map, scales_offset, scales_len)?,
        })
    }

    /// Whether the weights point into a memory mapping (vs owned).
    #[cfg(test)]
    pub(crate) fn is_mapped(&self) -> bool {
        self.data.is_mapped()
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn kind(&self) -> QuantKind {
        self.kind
    }

    pub fn group_size(&self) -> usize {
        self.group_size
    }

    /// Packed weight bytes (layout in the module docs).
    pub fn data(&self) -> &[u8] {
        self.data.as_slice()
    }

    /// Per-group scales, `[rows, cols / group_size]` row-major.
    pub fn scales(&self) -> &[f32] {
        self.scales.as_slice()
    }

    /// Total stored size: packed bytes plus f32 scales.
    pub fn byte_len(&self) -> usize {
        self.data.len() + self.scales.len() * std::mem::size_of::<f32>()
    }

    pub(crate) fn groups(&self) -> usize {
        self.cols / self.group_size
    }

    pub(crate) fn row_bytes(&self) -> usize {
        self.kind.row_bytes(self.cols)
    }

    fn row_data(&self, row: usize) -> &[u8] {
        let rb = self.kind.row_bytes(self.cols);
        &self.data.as_slice()[row * rb..(row + 1) * rb]
    }

    fn row_scales(&self, row: usize) -> &[f32] {
        let groups = self.groups();
        &self.scales.as_slice()[row * groups..(row + 1) * groups]
    }

    /// Dequantize the whole matrix to dense `[rows, cols]` f32.
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for row in 0..self.rows {
            let (head, _) = out.split_at_mut((row + 1) * self.cols);
            self.dequantize_row(row, &mut head[row * self.cols..]);
        }
        out
    }

    /// Dequantize one row into `out` (length must be `cols`).
    ///
    /// Panics if `row >= rows` or `out.len() != cols`.
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        assert!(row < self.rows, "row {row} out of range {}", self.rows);
        assert_eq!(out.len(), self.cols, "dequantize_row out length");
        let row_data = self.row_data(row);
        let scales = self.row_scales(row);
        for (col, slot) in out.iter_mut().enumerate() {
            *slot = w_at(row_data, col, self.kind) * scales[col / self.group_size];
        }
    }

    /// `out = W · x` for a single activation vector (decode GEMV).
    /// `x.len()` must be `cols`, `out.len()` must be `rows`.
    ///
    /// On AVX512-VNNI machines the int8 path quantizes activations
    /// per group; see the module numeric note.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        self.matvec_scratch(x, out, None, &mut ActScratch::new());
    }

    /// [`matvec`](Self::matvec) / [`matvec_parallel`](Self::matvec_parallel)
    /// with caller-owned activation scratch (no per-call allocation
    /// on the VNNI path). `pool: None` or a small matrix runs on
    /// the calling thread.
    pub(crate) fn matvec_scratch(
        &self,
        x: &[f32],
        out: &mut [f32],
        pool: Option<&ThreadPool>,
        scratch: &mut ActScratch,
    ) {
        assert_eq!(x.len(), self.cols, "matvec x length");
        assert_eq!(out.len(), self.rows, "matvec out length");
        let kernel = kernel_for(self.kind, self.group_size, true);
        let act = scratch.prepare(kernel, x, self.group_size, self.groups());
        // Executor count by matrix size: waking the whole pool
        // for a small GEMV costs more than the parallelism saves
        // (measured on the shared VM: 512x512 int4 is slower on
        // 4 threads than on 1; ~1M+ weights benefit from all).
        let work = self.rows * self.cols;
        let max_parts = if work < 1 << 17 {
            1
        } else if work < 1 << 20 {
            2
        } else {
            usize::MAX
        };
        match pool {
            Some(pool) if pool.threads() > 1 && max_parts > 1 => {
                let out_ptr = OutPtr(out.as_mut_ptr());
                pool.run_ranges_limited(self.rows, max_parts, &|range| {
                    for row in range {
                        self.prefetch_row(row + PREFETCH_ROWS);
                        let value = self.dot_row(row, x, kernel, act.as_ref());
                        // SAFETY: run_ranges partitions [0, rows)
                        // into disjoint ranges, so each out[row]
                        // is written by exactly one executor;
                        // run_ranges blocks until all ranges
                        // finish, so `out` outlives every write; no
                        // executor reads `out`. Hence no data race.
                        unsafe { out_ptr.write(row, value) };
                    }
                });
            }
            _ => {
                for (row, slot) in out.iter_mut().enumerate() {
                    self.prefetch_row(row + PREFETCH_ROWS);
                    *slot = self.dot_row(row, x, kernel, act.as_ref());
                }
            }
        }
    }

    /// Prefetch a future row's packed data + scales into L1/L2.
    /// Decode GEMV streams weights with almost no reuse, so the
    /// hardware prefetcher alone often lags the unpack pipeline;
    /// issuing the loads a few rows early hides DRAM latency.
    /// No-op off x86_64 or past the last row.
    #[inline]
    fn prefetch_row(&self, row: usize) {
        #[cfg(target_arch = "x86_64")]
        {
            if row < self.rows {
                let rb = self.row_bytes();
                // SAFETY: prefetching a valid in-bounds address;
                // _mm_prefetch never faults even if it were not.
                unsafe {
                    let data_ptr = self.data.as_slice().as_ptr().add(row * rb);
                    _mm_prefetch::<_MM_HINT_T0>(data_ptr as *const i8);
                    if rb > 64 {
                        _mm_prefetch::<_MM_HINT_T0>(data_ptr.add(64) as *const i8);
                    }
                    if rb > 128 {
                        _mm_prefetch::<_MM_HINT_T0>(data_ptr.add(128) as *const i8);
                    }
                    if rb > 192 {
                        _mm_prefetch::<_MM_HINT_T0>(data_ptr.add(192) as *const i8);
                    }
                    let scales_ptr =
                        self.scales.as_slice().as_ptr().add(row * self.groups()) as *const i8;
                    _mm_prefetch::<_MM_HINT_T0>(scales_ptr);
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = row;
        }
    }

    /// [`matvec`](Self::matvec) with output rows split across
    /// `pool`. Bitwise identical to the single-threaded version.
    /// Small matrices (under 64K multiply-adds) run on the caller
    /// instead of paying pool wakeup.
    pub fn matvec_parallel(&self, x: &[f32], out: &mut [f32], pool: &ThreadPool) {
        self.matvec_scratch(x, out, Some(pool), &mut ActScratch::new());
    }

    /// Fused multi-matrix GEMV: `out` is the concatenation of
    /// `parts[i] · x` for same-`cols` matrices (q/k/v, gate/up),
    /// computed with ONE pool dispatch over the total row count
    /// and one activation quantization, instead of one dispatch
    /// per part. Parts must share `kind` and `group_size` (the
    /// caller checks; debug-asserted here). Per-row math is
    /// identical to separate matvecs, so results are bitwise
    /// equal. Weights stay in their original storage — fused
    /// dispatch does not require concatenating (copying) them,
    /// which is what keeps mmap zero-copy load intact.
    pub(crate) fn matvec_multi(
        parts: &[&QuantizedMatrix],
        x: &[f32],
        out: &mut [f32],
        pool: &ThreadPool,
        scratch: &mut ActScratch,
    ) {
        debug_assert!(!parts.is_empty());
        let cols = parts[0].cols;
        let total_rows: usize = parts.iter().map(|p| p.rows).sum();
        debug_assert_eq!(x.len(), cols, "matvec_multi x length");
        debug_assert_eq!(out.len(), total_rows, "matvec_multi out length");
        debug_assert!(parts
            .iter()
            .all(|p| p.cols == cols && p.kind == parts[0].kind && p.group_size == parts[0].group_size));
        let kernel = kernel_for(parts[0].kind, parts[0].group_size, true);
        let act = scratch.prepare(kernel, x, parts[0].group_size, parts[0].groups());
        // Cumulative row offsets for global-row -> (part, row).
        let mut offsets = [0usize; 8];
        debug_assert!(parts.len() <= offsets.len());
        let mut acc = 0usize;
        for (i, part) in parts.iter().enumerate() {
            offsets[i] = acc;
            acc += part.rows;
        }
        let work = total_rows * cols;
        let max_parts = if work < 1 << 17 {
            1
        } else if work < 1 << 20 {
            2
        } else {
            usize::MAX
        };
        let compute = |range: std::ops::Range<usize>, out_ptr: &OutPtr| {
            for row in range {
                // Find the part containing this global row
                // (<= 3 parts in practice; linear scan).
                let mut pi = 0usize;
                while pi + 1 < parts.len() && row >= offsets[pi + 1] {
                    pi += 1;
                }
                let part = parts[pi];
                let local = row - offsets[pi];
                part.prefetch_row(local + PREFETCH_ROWS);
                let value = part.dot_row(local, x, kernel, act.as_ref());
                // SAFETY: ranges partition [0, total_rows)
                // disjointly; see matvec_scratch.
                unsafe { out_ptr.write(row, value) };
            }
        };
        if pool.threads() > 1 && max_parts > 1 {
            let out_ptr = OutPtr(out.as_mut_ptr());
            let out_ptr = &out_ptr;
            pool.run_ranges_limited(total_rows, max_parts, &|range| {
                compute(range, out_ptr)
            });
        } else {
            let out_ptr = OutPtr(out.as_mut_ptr());
            compute(0..total_rows, &out_ptr);
        }
    }

    /// [`matmul`](Self::matmul) writing into a wider output:
    /// token `b`'s row goes to `out[b * stride + offset ..
    /// b * stride + offset + rows]`. Lets fused projections
    /// (qkv, gate_up) write their slice of an interleaved
    /// `[batch, total_rows]` buffer directly.
    pub(crate) fn matmul_strided(
        &self,
        x: &[f32],
        batch: usize,
        out: &mut [f32],
        stride: usize,
        offset: usize,
        pool: &ThreadPool,
    ) {
        assert_eq!(x.len(), batch * self.cols, "matmul_strided x length");
        assert!(offset + self.rows <= stride, "matmul_strided offset+rows > stride");
        assert_eq!(out.len(), batch * stride, "matmul_strided out length");
        let kernel = kernel_for(self.kind, self.group_size, false);
        if pool.threads() > 1 && batch * self.rows * self.cols >= 1 << 16 {
            let out_ptr = OutPtr(out.as_mut_ptr());
            let out_ptr = &out_ptr;
            pool.run_ranges(self.rows, &|range| {
                // SAFETY: ranges partition rows disjointly, so
                // the (b, offset+row) slots touched are
                // exclusively owned; see matmul_parallel.
                let out_slice =
                    unsafe { std::slice::from_raw_parts_mut(out_ptr.0, batch * stride) };
                for row in range {
                    self.prefetch_row(row + PREFETCH_ROWS);
                    self.matmul_row_strided(row, x, batch, out_slice, stride, offset, kernel);
                }
            });
        } else {
            for row in 0..self.rows {
                self.prefetch_row(row + PREFETCH_ROWS);
                self.matmul_row_strided(row, x, batch, out, stride, offset, kernel);
            }
        }
    }

    /// `out = X · Wᵀ` for `x` of shape `[batch, cols]`, producing
    /// `out` of shape `[batch, rows]` (prefill-shaped GEMM).
    pub fn matmul(&self, x: &[f32], batch: usize, out: &mut [f32]) {
        assert_eq!(x.len(), batch * self.cols, "matmul x length");
        assert_eq!(out.len(), batch * self.rows, "matmul out length");
        let kernel = kernel_for(self.kind, self.group_size, false);
        for row in 0..self.rows {
            self.prefetch_row(row + PREFETCH_ROWS);
            self.matmul_row(row, x, batch, out, kernel);
        }
    }

    /// One weight row against every batch row. On AVX512 the batch
    /// is processed in blocks of 4 sharing each unpacked weight
    /// vector across 4 activation vectors (prefill GEMM tiling:
    /// unpack cost is paid once per 4 tokens instead of per
    /// token); other kernels fall back to per-token dots.
    fn matmul_row(&self, row: usize, x: &[f32], batch: usize, out: &mut [f32], kernel: Kernel) {
        self.matmul_row_strided(row, x, batch, out, self.rows, 0, kernel);
    }

    fn matmul_row_strided(
        &self,
        row: usize,
        x: &[f32],
        batch: usize,
        out: &mut [f32],
        stride: usize,
        offset: usize,
        kernel: Kernel,
    ) {
        let cols = self.cols;
        let rows = stride;
        let mut b = 0usize;
        #[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
        {
            if kernel == Kernel::Avx512 {
                while b + 4 <= batch {
                    // SAFETY: kernel_for selected Avx512 only after
                    // runtime detection of avx512f (+avx2/fma).
                    let vals = unsafe {
                        self.dot_row_block4_avx512(
                            row,
                            [
                                &x[b * cols..(b + 1) * cols],
                                &x[(b + 1) * cols..(b + 2) * cols],
                                &x[(b + 2) * cols..(b + 3) * cols],
                                &x[(b + 3) * cols..(b + 4) * cols],
                            ],
                        )
                    };
                    for (i, v) in vals.into_iter().enumerate() {
                        out[(b + i) * rows + offset + row] = v;
                    }
                    b += 4;
                }
            }
        }
        while b < batch {
            out[b * rows + offset + row] =
                self.dot_row(row, &x[b * cols..(b + 1) * cols], kernel, None);
            b += 1;
        }
    }

    /// [`matmul`](Self::matmul) with output rows split across
    /// `pool`. Bitwise identical to the single-threaded version.
    pub fn matmul_parallel(&self, x: &[f32], batch: usize, out: &mut [f32], pool: &ThreadPool) {
        assert_eq!(x.len(), batch * self.cols, "matmul_parallel x length");
        assert_eq!(out.len(), batch * self.rows, "matmul_parallel out length");
        if batch * self.rows * self.cols < 1 << 16 {
            self.matmul(x, batch, out);
            return;
        }
        let kernel = kernel_for(self.kind, self.group_size, false);
        let out_ptr = OutPtr(out.as_mut_ptr());
        let out_ptr = &out_ptr;
        let rows = self.rows;
        pool.run_ranges(rows, &|range| {
            // Each executor writes only its own rows across all
            // batch slots; a raw-pointer view of `out` is needed
            // because matmul_row takes &mut [f32].
            // SAFETY: ranges partition [0, rows) disjointly, so
            // the (b, row) slots touched here are exclusively
            // owned by this executor; run_ranges blocks until
            // completion, so `out` outlives every write; nothing
            // reads `out` meanwhile. The slice is reconstructed
            // with the original length and only this executor's
            // slots are written through it.
            let out_slice =
                unsafe { std::slice::from_raw_parts_mut(out_ptr.0, batch * rows) };
            for row in range {
                self.prefetch_row(row + PREFETCH_ROWS);
                self.matmul_row(row, x, batch, out_slice, kernel);
            }
        });
    }

    /// Dot product of one packed row with activation vector `x`.
    fn dot_row(
        &self,
        row: usize,
        x: &[f32],
        kernel: Kernel,
        act: Option<&QuantizedActivations>,
    ) -> f32 {
        match kernel {
            #[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
            Kernel::Vnni => {
                let act = act.expect("VNNI kernel requires quantized activations");
                // SAFETY: kernel_for only selects Vnni after runtime
                // detection of avx512f+bw+vnni.
                unsafe { self.dot_row_vnni(row, act) }
            }
            #[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
            Kernel::Avx512 => {
                // SAFETY: kernel_for only selects Avx512 after
                // runtime detection of avx512f (+avx2/fma).
                unsafe { self.dot_row_avx512(row, x) }
            }
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => {
                // SAFETY: kernel_for only selects Avx2 after runtime
                // detection of avx2+fma.
                unsafe { self.dot_row_avx2(row, x) }
            }
            _ => self.dot_row_scalar(row, x),
        }
    }

    fn dot_row_scalar(&self, row: usize, x: &[f32]) -> f32 {
        let row_data = self.row_data(row);
        let scales = self.row_scales(row);
        let mut total = 0.0f32;
        for (g, &scale) in scales.iter().enumerate() {
            let base = g * self.group_size;
            let mut partial = 0.0f32;
            for i in 0..self.group_size {
                let col = base + i;
                partial += w_at(row_data, col, self.kind) * x[col];
            }
            total += partial * scale;
        }
        total
    }
}

/// Raw output pointer shared across pool executors. See the SAFETY
/// notes at the write sites: disjoint ranges + blocking completion.
#[derive(Clone, Copy)]
struct OutPtr(*mut f32);

// SAFETY: OutPtr is only dereferenced at indices owned by the
// executing range (disjoint partition of the output), and
// run_ranges' blocking semantics keep the underlying slice alive
// until every write has completed.
unsafe impl Sync for OutPtr {}

impl OutPtr {
    /// Write `value` at `index`. Going through a method keeps
    /// closures capturing `&OutPtr` (Sync) rather than the raw
    /// `*mut f32` field (edition-2021 disjoint captures).
    ///
    /// # Safety
    /// `index` must be in bounds, exclusively owned by the calling
    /// executor, and the underlying slice must outlive the write —
    /// all guaranteed by the run_ranges partition + blocking
    /// protocol at the call sites.
    unsafe fn write(&self, index: usize, value: f32) {
        *self.0.add(index) = value;
    }
}

/// Extract the signed quantized value at `col` from a packed row.
/// Integer kinds only; fp8 values are floats (see [`w_at`]).
#[inline]
fn q_at(row_data: &[u8], col: usize, kind: QuantKind) -> i32 {
    match kind {
        QuantKind::Int8 => row_data[col] as i8 as i32,
        QuantKind::Int4 => {
            let byte = row_data[col / 2];
            let nibble = if col % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            // Sign-extend 4-bit two's complement.
            ((nibble << 4) as i8 as i32) >> 4
        }
        QuantKind::Fp8 => unreachable!("fp8 values are floats, use w_at"),
    }
}

/// Unscaled dequantized value at `col`: the integer `q` as f32
/// for int8/int4, `e4m3_decode(byte)` for fp8.
#[inline]
fn w_at(row_data: &[u8], col: usize, kind: QuantKind) -> f32 {
    match kind {
        QuantKind::Fp8 => e4m3_to_f32(row_data[col]),
        _ => q_at(row_data, col, kind) as f32,
    }
}

/// Decode one e4m3 byte to f32. `0x7F`/`0xFF` decode to NaN
/// (never produced by [`f32_to_e4m3`]).
#[inline]
pub(crate) fn e4m3_to_f32(byte: u8) -> f32 {
    E4M3_TABLE[byte as usize]
}

const E4M3_TABLE: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let sign = if i & 0x80 != 0 { -1.0 } else { 1.0 };
        let exp = (i >> 3) & 0xF;
        let mant = (i & 0x7) as f32;
        table[i] = if exp == 0 {
            // Subnormal: mant/8 * 2^-6 = mant * 2^-9.
            sign * mant * (1.0 / 512.0)
        } else if exp == 15 && mant == 7.0 {
            f32::NAN
        } else {
            // (1 + mant/8) * 2^(exp-7), built by repeated scaling
            // so the const eval needs no powf.
            let mut v = 1.0 + mant / 8.0;
            let mut e = exp as i32 - 7;
            while e > 0 {
                v *= 2.0;
                e -= 1;
            }
            while e < 0 {
                v /= 2.0;
                e += 1;
            }
            sign * v
        };
        i += 1;
    }
    table
};

/// Encode an f32 as e4m3, round-to-nearest-even, saturating to
/// ±448 (the NaN codes are never produced). NaN input encodes
/// as 0; inputs are assumed finite in practice (weights).
pub(crate) fn f32_to_e4m3(v: f32) -> u8 {
    if v.is_nan() {
        return 0;
    }
    if v == 0.0 {
        return if v.is_sign_negative() { 0x80 } else { 0 };
    }
    let sign = if v < 0.0 { 0x80u8 } else { 0 };
    let av = v.abs().min(448.0);
    let bits = av.to_bits();
    let exp_f = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant_f = bits & 0x7F_FFFF;
    let biased = exp_f + 7;
    if biased <= 0 {
        // Subnormal (or zero): value = m * 2^-9, m in 0..=8.
        // av < 2^-6 here, so av * 512 < 8; round half to even.
        let scaled = av * 512.0;
        let floor = scaled.floor();
        let frac = scaled - floor;
        let mut m = floor as u32;
        if frac > 0.5 || (frac == 0.5 && m % 2 == 1) {
            m += 1;
        }
        if m >= 8 {
            // Rounded up to the smallest normal, 2^-6.
            return sign | 0x08;
        }
        return sign | m as u8;
    }
    // Normal: keep the top 3 mantissa bits, round half to even
    // on the dropped 20 bits; carry may bump the exponent.
    let mut mant = mant_f >> 20;
    let dropped = mant_f & 0xF_FFFF;
    if dropped > 0x8_0000 || (dropped == 0x8_0000 && mant % 2 == 1) {
        mant += 1;
    }
    let mut biased = biased as u32;
    if mant == 8 {
        mant = 0;
        biased += 1;
    }
    if biased >= 15 && mant >= 7 {
        // Would round to the NaN code; saturate to 448.
        return sign | 0x7E;
    }
    sign | ((biased as u8) << 3) | mant as u8
}

/// Which dot-product kernel to run. Variants above the build's
/// capabilities are simply never selected (see `kernel_for`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
enum Kernel {
    Scalar,
    Avx2,
    Avx512,
    Vnni,
}

#[cfg(target_arch = "x86_64")]
fn has_avx2_fma() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
fn has_avx512f() -> bool {
    std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
}

#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
fn has_vnni() -> bool {
    has_avx512f()
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vnni")
}

#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
fn has_vbmi() -> bool {
    std::is_x86_feature_detected!("avx512vbmi")
}

/// Pick the best kernel for this build/machine/matrix. `allow_vnni`
/// is set only for single-vector matvec (see module docs).
fn kernel_for(kind: QuantKind, group_size: usize, allow_vnni: bool) -> Kernel {
    // int4 SIMD unpacking assumes groups start on a nibble boundary.
    if kind == QuantKind::Int4 && group_size % 2 == 1 {
        return Kernel::Scalar;
    }
    #[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
    {
        if allow_vnni
            && has_vnni()
            && (kind == QuantKind::Int8 || (kind == QuantKind::Int4 && has_vbmi()))
        {
            return Kernel::Vnni;
        }
        if has_avx512f() {
            return Kernel::Avx512;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return Kernel::Avx2;
        }
    }
    let _ = (kind, allow_vnni);
    Kernel::Scalar
}

/// Per-group dynamically quantized activations for the VNNI path,
/// borrowed from an [`ActScratch`].
struct QuantizedActivations<'a> {
    /// Signed values clamped to `[-63, 63]` (see module numeric note).
    values: &'a [i8],
    /// `max_abs / 63` per group (0 for an all-zero group).
    scales: &'a [f32],
    /// Sum of quantized values per group, for the bias correction.
    sums: &'a [i32],
}

/// Reusable buffers for VNNI activation quantization, so decode
/// does not allocate three vectors per GEMV. Sized to the largest
/// `cols`/`groups` seen; owned by the caller (the engine session).
#[derive(Default)]
pub(crate) struct ActScratch {
    values: Vec<i8>,
    scales: Vec<f32>,
    sums: Vec<i32>,
}

impl ActScratch {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn prepare(
        &mut self,
        kernel: Kernel,
        x: &[f32],
        group_size: usize,
        groups: usize,
    ) -> Option<QuantizedActivations<'_>> {
        if kernel != Kernel::Vnni {
            return None;
        }
        self.values.resize(x.len(), 0);
        self.scales.resize(groups, 0.0);
        self.sums.resize(groups, 0);
        for g in 0..groups {
            let base = g * group_size;
            let group = &x[base..base + group_size];
            let max_abs = group.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            if max_abs == 0.0 {
                self.scales[g] = 0.0;
                self.sums[g] = 0;
                self.values[base..base + group_size].fill(0);
                continue;
            }
            let scale = max_abs / 63.0;
            self.scales[g] = scale;
            let mut sum = 0i32;
            for (i, &v) in group.iter().enumerate() {
                let q = (v / scale).round().clamp(-63.0, 63.0) as i32;
                self.values[base + i] = q as i8;
                sum += q;
            }
            self.sums[g] = sum;
        }
        Some(QuantizedActivations {
            values: &self.values[..x.len()],
            scales: &self.scales[..groups],
            sums: &self.sums[..groups],
        })
    }
}

// ---------------------------------------------------------------------------
// x86_64 SIMD kernels. All loads are unaligned (loadu); tails within a
// group fall back to scalar element loops, so any group_size works
// (int4 additionally needs an even group_size, enforced in kernel_for).
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
    _mm_cvtss_f32(s)
}

/// Sign-extend the low 8 bytes of `v` to 8 f32 lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn cvt8_ps(v: __m128i) -> __m256 {
    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v))
}

/// Expand 16 signed bytes in `v` to two f32 vectors (cols 0..8, 8..16).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn cvt16_ps(v: __m128i) -> (__m256, __m256) {
    (cvt8_ps(v), cvt8_ps(_mm_srli_si128::<8>(v)))
}

/// Decode 8 e4m3 bytes (low 64 bits of `v`) to 8 f32 lanes.
/// Bit trick: normal values map to f32 by rebiasing the exponent
/// (e4m3 bias 7 -> f32 bias 127, i.e. +120) and shifting the
/// 3-bit mantissa to the top of the f32 mantissa field;
/// subnormals (exp 0) are `mant * 2^-9` exactly. The NaN codes
/// (exp 15, mant 7) decode to a finite 480 here — they are never
/// produced by the encoder, so this is unreachable in practice.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fp8x8_ps(v: __m128i) -> __m256 {
    let b = _mm256_cvtepu8_epi32(v);
    let sign = _mm256_slli_epi32::<24>(_mm256_and_si256(b, _mm256_set1_epi32(0x80)));
    let exp = _mm256_and_si256(_mm256_srli_epi32::<3>(b), _mm256_set1_epi32(0xF));
    let mant = _mm256_and_si256(b, _mm256_set1_epi32(0x7));
    let normal = _mm256_or_si256(
        sign,
        _mm256_or_si256(
            _mm256_slli_epi32::<23>(_mm256_add_epi32(exp, _mm256_set1_epi32(120))),
            _mm256_slli_epi32::<20>(mant),
        ),
    );
    let sub = _mm256_xor_si256(
        sign,
        _mm256_castps_si256(_mm256_mul_ps(
            _mm256_cvtepi32_ps(mant),
            _mm256_set1_ps(1.0 / 512.0),
        )),
    );
    let is_sub = _mm256_cmpeq_epi32(exp, _mm256_setzero_si256());
    _mm256_blendv_ps(
        _mm256_castsi256_ps(normal),
        _mm256_castsi256_ps(sub),
        _mm256_castsi256_ps(is_sub),
    )
}

/// Decode 16 e4m3 bytes to two f32 vectors (cols 0..8, 8..16).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fp8x16_ps(v: __m128i) -> (__m256, __m256) {
    (fp8x8_ps(v), fp8x8_ps(_mm_srli_si128::<8>(v)))
}

/// Unpack 16 packed int4 bytes (32 columns) into two vectors of 16
/// signed bytes in column order: cols 0..16 and cols 16..32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn unpack_int4_32(v: __m128i) -> (__m128i, __m128i) {
    let mask = _mm_set1_epi8(0x0F);
    let lo = _mm_and_si128(v, mask);
    // srli_epi16 shifts within 16-bit lanes; masking to 0x0F after
    // keeps exactly each byte's high nibble in the right byte.
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), mask);
    (
        sign_extend4(_mm_unpacklo_epi8(lo, hi)),
        sign_extend4(_mm_unpackhi_epi8(lo, hi)),
    )
}

/// Unpack 8 packed int4 bytes (low 64 bits of `v`, 16 columns) into
/// 16 signed bytes in column order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn unpack_int4_16(v: __m128i) -> __m128i {
    let mask = _mm_set1_epi8(0x0F);
    let lo = _mm_and_si128(v, mask);
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), mask);
    // lo/hi hold 8 meaningful bytes each; unpacklo interleaves the
    // low 8 bytes of both, yielding cols 0..16 in order.
    sign_extend4(_mm_unpacklo_epi8(lo, hi))
}

/// Sign-extend 4-bit two's-complement values held in bytes
/// (0..=15) to signed bytes: subtract 16 where bit 3 is set.
/// `slli_epi16` is safe here because the masked input has only
/// bit 3 possibly set, so shifting left by 1 cannot carry into the
/// neighbouring byte.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn sign_extend4(v: __m128i) -> __m128i {
    let sign = _mm_slli_epi16::<1>(_mm_and_si128(v, _mm_set1_epi8(0x08)));
    _mm_sub_epi8(v, sign)
}

#[cfg(target_arch = "x86_64")]
impl QuantizedMatrix {
    /// AVX2+FMA dequantize-dot. Caller must have detected avx2+fma.
    ///
    /// Group partials accumulate as vectors and are folded into
    /// the total with one broadcast-scale FMA per group, with a
    /// single horizontal sum at the end of the row. (The previous
    /// form did a horizontal sum per group — at group 64 that was
    /// one hsum per two 32-column iterations, a large fraction of
    /// the kernel's instruction count.) Lane assignment is by
    /// position within the group, so any group size works; the
    /// reassociation vs the scalar order is fp-rounding only.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_row_avx2(&self, row: usize, x: &[f32]) -> f32 {
        let row_data = self.row_data(row);
        let scales = self.row_scales(row);
        let gs = self.group_size;
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut tail = 0.0f32;
        for (g, &scale) in scales.iter().enumerate() {
            let base = g * gs;
            let mut p0 = _mm256_setzero_ps();
            let mut p1 = _mm256_setzero_ps();
            let mut i = 0usize;
            match self.kind {
                QuantKind::Int8 => {
                    while i + 32 <= gs {
                        let v = _mm256_loadu_si256(
                            row_data.as_ptr().add(base + i) as *const __m256i
                        );
                        let (w0, w1) = cvt16_ps(_mm256_castsi256_si128(v));
                        let (w2, w3) = cvt16_ps(_mm256_extracti128_si256::<1>(v));
                        let xp = x.as_ptr().add(base + i);
                        p0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), p0);
                        p1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(8)), p1);
                        p0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp.add(16)), p0);
                        p1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp.add(24)), p1);
                        i += 32;
                    }
                    while i + 16 <= gs {
                        let v = _mm_loadu_si128(
                            row_data.as_ptr().add(base + i) as *const __m128i
                        );
                        let (w0, w1) = cvt16_ps(v);
                        let xp = x.as_ptr().add(base + i);
                        p0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), p0);
                        p1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(8)), p1);
                        i += 16;
                    }
                    while i + 8 <= gs {
                        let v = _mm_loadl_epi64(
                            row_data.as_ptr().add(base + i) as *const __m128i
                        );
                        p0 = _mm256_fmadd_ps(
                            cvt8_ps(v),
                            _mm256_loadu_ps(x.as_ptr().add(base + i)),
                            p0,
                        );
                        i += 8;
                    }
                }
                QuantKind::Int4 => {
                    // group_size is even (kernel_for), so base + i is
                    // even and (base + i) / 2 is the packed offset.
                    while i + 32 <= gs {
                        let v = _mm_loadu_si128(
                            row_data.as_ptr().add((base + i) / 2) as *const __m128i
                        );
                        let (bytes0, bytes1) = unpack_int4_32(v);
                        let (w0, w1) = cvt16_ps(bytes0);
                        let (w2, w3) = cvt16_ps(bytes1);
                        let xp = x.as_ptr().add(base + i);
                        p0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), p0);
                        p1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(8)), p1);
                        p0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp.add(16)), p0);
                        p1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp.add(24)), p1);
                        i += 32;
                    }
                    while i + 16 <= gs {
                        let v = _mm_loadl_epi64(
                            row_data.as_ptr().add((base + i) / 2) as *const __m128i
                        );
                        let (w0, w1) = cvt16_ps(unpack_int4_16(v));
                        let xp = x.as_ptr().add(base + i);
                        p0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), p0);
                        p1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(8)), p1);
                        i += 16;
                    }
                }
                QuantKind::Fp8 => {
                    while i + 32 <= gs {
                        let v = _mm256_loadu_si256(
                            row_data.as_ptr().add(base + i) as *const __m256i
                        );
                        let (w0, w1) = fp8x16_ps(_mm256_castsi256_si128(v));
                        let (w2, w3) = fp8x16_ps(_mm256_extracti128_si256::<1>(v));
                        let xp = x.as_ptr().add(base + i);
                        p0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), p0);
                        p1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(8)), p1);
                        p0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp.add(16)), p0);
                        p1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp.add(24)), p1);
                        i += 32;
                    }
                    while i + 16 <= gs {
                        let v = _mm_loadu_si128(
                            row_data.as_ptr().add(base + i) as *const __m128i
                        );
                        let (w0, w1) = fp8x16_ps(v);
                        let xp = x.as_ptr().add(base + i);
                        p0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), p0);
                        p1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(8)), p1);
                        i += 16;
                    }
                    while i + 8 <= gs {
                        let v = _mm_loadl_epi64(
                            row_data.as_ptr().add(base + i) as *const __m128i
                        );
                        p0 = _mm256_fmadd_ps(
                            fp8x8_ps(v),
                            _mm256_loadu_ps(x.as_ptr().add(base + i)),
                            p0,
                        );
                        i += 8;
                    }
                }
            }
            let sv = _mm256_set1_ps(scale);
            acc0 = _mm256_fmadd_ps(p0, sv, acc0);
            acc1 = _mm256_fmadd_ps(p1, sv, acc1);
            while i < gs {
                let col = base + i;
                tail += w_at(row_data, col, self.kind) * x[col] * scale;
                i += 1;
            }
        }
        hsum256(_mm256_add_ps(acc0, acc1)) + tail
    }
}

#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn hsum512_ps(v: __m512) -> f32 {
    let s = _mm256_add_ps(
        _mm512_castps512_ps256(v),
        _mm512_extractf32x8_ps::<1>(v),
    );
    hsum256(s)
}

/// Expand 16 signed bytes to 16 f32 lanes.
#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn cvt16_ps512(v: __m128i) -> __m512 {
    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v))
}

/// Decode 16 e4m3 bytes to 16 f32 lanes; same bit trick as
/// `fp8x8_ps`.
#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn fp8x16_ps512(v: __m128i) -> __m512 {
    let b = _mm512_cvtepu8_epi32(v);
    let sign = _mm512_slli_epi32::<24>(_mm512_and_si512(b, _mm512_set1_epi32(0x80)));
    let exp = _mm512_and_si512(_mm512_srli_epi32::<3>(b), _mm512_set1_epi32(0xF));
    let mant = _mm512_and_si512(b, _mm512_set1_epi32(0x7));
    let normal = _mm512_or_si512(
        sign,
        _mm512_or_si512(
            _mm512_slli_epi32::<23>(_mm512_add_epi32(exp, _mm512_set1_epi32(120))),
            _mm512_slli_epi32::<20>(mant),
        ),
    );
    let sub = _mm512_xor_si512(
        sign,
        _mm512_castps_si512(_mm512_mul_ps(
            _mm512_cvtepi32_ps(mant),
            _mm512_set1_ps(1.0 / 512.0),
        )),
    );
    let is_sub = _mm512_cmpeq_epi32_mask(exp, _mm512_setzero_si512());
    _mm512_mask_blend_ps(
        is_sub,
        _mm512_castsi512_ps(normal),
        _mm512_castsi512_ps(sub),
    )
}

#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
impl QuantizedMatrix {
    /// AVX512F dequantize-dot. Caller must have detected avx512f
    /// (+avx2/fma for the shared unpack helpers). Group partials
    /// fold into the total as scaled vectors with one horizontal
    /// sum per row (see `dot_row_avx2`).
    #[target_feature(enable = "avx512f,avx2,fma")]
    unsafe fn dot_row_avx512(&self, row: usize, x: &[f32]) -> f32 {
        let row_data = self.row_data(row);
        let scales = self.row_scales(row);
        let gs = self.group_size;
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut tail = 0.0f32;
        for (g, &scale) in scales.iter().enumerate() {
            let base = g * gs;
            let mut p0 = _mm512_setzero_ps();
            let mut p1 = _mm512_setzero_ps();
            let mut i = 0usize;
            match self.kind {
                QuantKind::Int8 => {
                    while i + 32 <= gs {
                        let v0 = _mm_loadu_si128(
                            row_data.as_ptr().add(base + i) as *const __m128i
                        );
                        let v1 = _mm_loadu_si128(
                            row_data.as_ptr().add(base + i + 16) as *const __m128i
                        );
                        let xp = x.as_ptr().add(base + i);
                        p0 = _mm512_fmadd_ps(cvt16_ps512(v0), _mm512_loadu_ps(xp), p0);
                        p1 = _mm512_fmadd_ps(
                            cvt16_ps512(v1),
                            _mm512_loadu_ps(xp.add(16)),
                            p1,
                        );
                        i += 32;
                    }
                    while i + 16 <= gs {
                        let v = _mm_loadu_si128(
                            row_data.as_ptr().add(base + i) as *const __m128i
                        );
                        p0 = _mm512_fmadd_ps(
                            cvt16_ps512(v),
                            _mm512_loadu_ps(x.as_ptr().add(base + i)),
                            p0,
                        );
                        i += 16;
                    }
                }
                QuantKind::Int4 => {
                    while i + 32 <= gs {
                        let v = _mm_loadu_si128(
                            row_data.as_ptr().add((base + i) / 2) as *const __m128i
                        );
                        let (bytes0, bytes1) = unpack_int4_32(v);
                        let xp = x.as_ptr().add(base + i);
                        p0 = _mm512_fmadd_ps(
                            cvt16_ps512(bytes0),
                            _mm512_loadu_ps(xp),
                            p0,
                        );
                        p1 = _mm512_fmadd_ps(
                            cvt16_ps512(bytes1),
                            _mm512_loadu_ps(xp.add(16)),
                            p1,
                        );
                        i += 32;
                    }
                    while i + 16 <= gs {
                        let v = _mm_loadl_epi64(
                            row_data.as_ptr().add((base + i) / 2) as *const __m128i
                        );
                        p0 = _mm512_fmadd_ps(
                            cvt16_ps512(unpack_int4_16(v)),
                            _mm512_loadu_ps(x.as_ptr().add(base + i)),
                            p0,
                        );
                        i += 16;
                    }
                }
                QuantKind::Fp8 => {
                    while i + 32 <= gs {
                        let v0 = _mm_loadu_si128(
                            row_data.as_ptr().add(base + i) as *const __m128i
                        );
                        let v1 = _mm_loadu_si128(
                            row_data.as_ptr().add(base + i + 16) as *const __m128i
                        );
                        let xp = x.as_ptr().add(base + i);
                        p0 = _mm512_fmadd_ps(fp8x16_ps512(v0), _mm512_loadu_ps(xp), p0);
                        p1 = _mm512_fmadd_ps(
                            fp8x16_ps512(v1),
                            _mm512_loadu_ps(xp.add(16)),
                            p1,
                        );
                        i += 32;
                    }
                    while i + 16 <= gs {
                        let v = _mm_loadu_si128(
                            row_data.as_ptr().add(base + i) as *const __m128i
                        );
                        p0 = _mm512_fmadd_ps(
                            fp8x16_ps512(v),
                            _mm512_loadu_ps(x.as_ptr().add(base + i)),
                            p0,
                        );
                        i += 16;
                    }
                }
            }
            let sv = _mm512_set1_ps(scale);
            acc0 = _mm512_fmadd_ps(p0, sv, acc0);
            acc1 = _mm512_fmadd_ps(p1, sv, acc1);
            while i < gs {
                let col = base + i;
                tail += w_at(row_data, col, self.kind) * x[col] * scale;
                i += 1;
            }
        }
        hsum512_ps(_mm512_add_ps(acc0, acc1)) + tail
    }

    /// AVX512 dequantize-dot of one weight row against 4
    /// activation vectors (prefill GEMM block): each unpacked
    /// weight vector feeds 4 FMAs, so unpack/convert cost is
    /// amortized over 4 tokens. Caller must have detected
    /// avx512f (+avx2/fma). Results match `dot_row_avx512` per
    /// token up to fp reassociation (identical accumulation
    /// structure, in fact: same lane assignment and group fold).
    #[target_feature(enable = "avx512f,avx2,fma")]
    unsafe fn dot_row_block4_avx512(&self, row: usize, xs: [&[f32]; 4]) -> [f32; 4] {
        let row_data = self.row_data(row);
        let scales = self.row_scales(row);
        let gs = self.group_size;
        let mut acc = [[_mm512_setzero_ps(); 2]; 4];
        let mut tail = [0.0f32; 4];
        for (g, &scale) in scales.iter().enumerate() {
            let base = g * gs;
            let mut p = [[_mm512_setzero_ps(); 2]; 4];
            let mut i = 0usize;
            // One 32-column step: unpack w0/w1 once, FMA into all
            // 4 token accumulators. Written as a macro because the
            // int8/int4 unpack differs but the FMA fan-out is the
            // same.
            macro_rules! step32 {
                ($w0:expr, $w1:expr) => {{
                    let w0 = $w0;
                    let w1 = $w1;
                    for t in 0..4 {
                        let xp = xs[t].as_ptr().add(base + i);
                        p[t][0] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp), p[t][0]);
                        p[t][1] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp.add(16)), p[t][1]);
                    }
                    i += 32;
                }};
            }
            macro_rules! step16 {
                ($w0:expr) => {{
                    let w0 = $w0;
                    for t in 0..4 {
                        let xp = xs[t].as_ptr().add(base + i);
                        p[t][0] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp), p[t][0]);
                    }
                    i += 16;
                }};
            }
            match self.kind {
                QuantKind::Int8 => {
                    while i + 32 <= gs {
                        let v0 = _mm_loadu_si128(
                            row_data.as_ptr().add(base + i) as *const __m128i
                        );
                        let v1 = _mm_loadu_si128(
                            row_data.as_ptr().add(base + i + 16) as *const __m128i
                        );
                        step32!(cvt16_ps512(v0), cvt16_ps512(v1));
                    }
                    while i + 16 <= gs {
                        let v = _mm_loadu_si128(
                            row_data.as_ptr().add(base + i) as *const __m128i
                        );
                        step16!(cvt16_ps512(v));
                    }
                }
                QuantKind::Int4 => {
                    while i + 32 <= gs {
                        let v = _mm_loadu_si128(
                            row_data.as_ptr().add((base + i) / 2) as *const __m128i
                        );
                        let (bytes0, bytes1) = unpack_int4_32(v);
                        step32!(cvt16_ps512(bytes0), cvt16_ps512(bytes1));
                    }
                    while i + 16 <= gs {
                        let v = _mm_loadl_epi64(
                            row_data.as_ptr().add((base + i) / 2) as *const __m128i
                        );
                        step16!(cvt16_ps512(unpack_int4_16(v)));
                    }
                }
                QuantKind::Fp8 => {
                    while i + 32 <= gs {
                        let v0 = _mm_loadu_si128(
                            row_data.as_ptr().add(base + i) as *const __m128i
                        );
                        let v1 = _mm_loadu_si128(
                            row_data.as_ptr().add(base + i + 16) as *const __m128i
                        );
                        step32!(fp8x16_ps512(v0), fp8x16_ps512(v1));
                    }
                    while i + 16 <= gs {
                        let v = _mm_loadu_si128(
                            row_data.as_ptr().add(base + i) as *const __m128i
                        );
                        step16!(fp8x16_ps512(v));
                    }
                }
            }
            let sv = _mm512_set1_ps(scale);
            for t in 0..4 {
                acc[t][0] = _mm512_fmadd_ps(p[t][0], sv, acc[t][0]);
                acc[t][1] = _mm512_fmadd_ps(p[t][1], sv, acc[t][1]);
                let mut j = i;
                while j < gs {
                    let col = base + j;
                    tail[t] += w_at(row_data, col, self.kind) * xs[t][col] * scale;
                    j += 1;
                }
            }
        }
        let mut out = [0.0f32; 4];
        for t in 0..4 {
            out[t] = hsum512_ps(_mm512_add_ps(acc[t][0], acc[t][1])) + tail[t];
        }
        out
    }

    /// AVX512-VNNI integer dot against dynamically quantized
    /// activations. Caller must have detected avx512f+bw+vnni
    /// (plus avx512vbmi for int4). See the module numeric note
    /// for the ±63 activation clamp and the bias correction.
    ///
    /// Per-group integer accumulators fold into an f32 vector
    /// accumulator scaled by `weight_scale * act_scale`, with
    /// the `-128 * sum(x_q)` bias correction accumulated
    /// scalarly, so there is one horizontal sum per row instead
    /// of one per group.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma")]
    unsafe fn dot_row_vnni(&self, row: usize, act: &QuantizedActivations) -> f32 {
        if self.kind == QuantKind::Int4 {
            // SAFETY: kernel_for selected Vnni for int4 only
            // after detecting avx512vbmi.
            return unsafe { self.dot_row_vnni_int4(row, act) };
        }
        self.dot_row_vnni_impl(row, act)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx512vbmi,avx2,fma")]
    unsafe fn dot_row_vnni_int4(&self, row: usize, act: &QuantizedActivations) -> f32 {
        self.dot_row_vnni_impl(row, act)
    }

    /// Shared body; `#[inline(always)]` so each wrapper's
    /// target_feature set governs codegen (the int4 branch's
    /// VBMI instructions must never be emitted into the int8
    /// wrapper, which may run without VBMI).
    #[inline(always)]
    unsafe fn dot_row_vnni_impl(&self, row: usize, act: &QuantizedActivations) -> f32 {
        let row_data = self.row_data(row);
        let scales = self.row_scales(row);
        let gs = self.group_size;
        let bias = _mm512_set1_epi8(-128); // xor 0x80: q -> q + 128 (unsigned)
        let mut acc_ps = _mm512_setzero_ps();
        let mut correction = 0.0f32;
        for (g, &scale) in scales.iter().enumerate() {
            let base = g * gs;
            let mut acc = _mm512_setzero_si512();
            let mut i = 0usize;
            match self.kind {
                QuantKind::Int8 => {
                    while i + 64 <= gs {
                        let w = _mm512_xor_si512(
                            _mm512_loadu_si512(row_data.as_ptr().add(base + i) as *const __m512i),
                            bias,
                        );
                        let a = _mm512_loadu_si512(
                            act.values.as_ptr().add(base + i) as *const __m512i
                        );
                        acc = _mm512_dpbusd_epi32(acc, w, a);
                        i += 64;
                    }
                    if i < gs {
                        // Masked tail: zeroed activation lanes
                        // contribute 0 regardless of weight lanes.
                        let rem = gs - i; // 1..64
                        let mask = ((1u64 << rem) - 1) as __mmask64;
                        let w = _mm512_xor_si512(
                            _mm512_maskz_loadu_epi8(
                                mask,
                                row_data.as_ptr().add(base + i) as *const i8,
                            ),
                            bias,
                        );
                        let a = _mm512_maskz_loadu_epi8(
                            mask,
                            act.values.as_ptr().add(base + i) as *const i8,
                        );
                        acc = _mm512_dpbusd_epi32(acc, w, a);
                    }
                }
                QuantKind::Int4 => {
                    // Unpack 64 nibbles (32 packed bytes) to 64
                    // signed bytes: duplicate each packed qword
                    // (columns 16q..16q+15 live in packed qword q
                    // but output bytes 8q..8q+15 span qwords q and
                    // q+1 of the result), then multishift extracts
                    // nibble (i % 16) of each qword into byte i.
                    // group_size is even (kernel_for), so base + i
                    // is even and (base + i) / 2 is the packed
                    // offset.
                    let dup_idx = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
                    let shift_idx = _mm512_loadu_si512(
                        NIBBLE_SHIFT_IDX.as_ptr() as *const __m512i
                    );
                    let mask0f = _mm512_set1_epi8(0x0F);
                    let mask08 = _mm512_set1_epi8(0x08);
                    let unpack = |packed: __m512i| -> __m512i {
                        let dup = _mm512_permutexvar_epi64(dup_idx, packed);
                        let nib = _mm512_and_si512(
                            _mm512_multishift_epi64_epi8(shift_idx, dup),
                            mask0f,
                        );
                        // Sign-extend 4-bit values (subtract 16
                        // where bit 3 is set), then bias to
                        // unsigned for vpdpbusd.
                        let sign = _mm512_slli_epi16::<1>(_mm512_and_si512(nib, mask08));
                        _mm512_xor_si512(_mm512_sub_epi8(nib, sign), bias)
                    };
                    while i + 64 <= gs {
                        let packed = _mm512_castsi256_si512(_mm256_loadu_si256(
                            row_data.as_ptr().add((base + i) / 2) as *const __m256i,
                        ));
                        let a = _mm512_loadu_si512(
                            act.values.as_ptr().add(base + i) as *const __m512i
                        );
                        acc = _mm512_dpbusd_epi32(acc, unpack(packed), a);
                        i += 64;
                    }
                    if i < gs {
                        let rem = gs - i; // even, 2..64
                        let packed_mask = ((1u64 << (rem / 2)) - 1) as __mmask64;
                        let packed = _mm512_maskz_loadu_epi8(
                            packed_mask,
                            row_data.as_ptr().add((base + i) / 2) as *const i8,
                        );
                        let act_mask = ((1u64 << rem) - 1) as __mmask64;
                        let a = _mm512_maskz_loadu_epi8(
                            act_mask,
                            act.values.as_ptr().add(base + i) as *const i8,
                        );
                        acc = _mm512_dpbusd_epi32(acc, unpack(packed), a);
                    }
                }
                QuantKind::Fp8 => unreachable!("kernel_for never selects Vnni for fp8"),
            }
            let group_scale = scale * act.scales[g];
            acc_ps = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(acc),
                _mm512_set1_ps(group_scale),
                acc_ps,
            );
            correction += 128.0 * act.sums[g] as f32 * group_scale;
        }
        hsum512_ps(acc_ps) - correction
    }
}

/// Multishift control bytes for int4 unpacking: output byte `i`
/// takes bits `[4*(i%16), 4*(i%16)+8)` of its (duplicated)
/// packed qword, i.e. nibble `i % 16` in the low half.
#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
static NIBBLE_SHIFT_IDX: [u8; 64] = {
    let mut idx = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        idx[i] = (4 * (i % 16)) as u8;
        i += 1;
    }
    idx
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift PRNG, values in [-1, 1).
    struct Rng(u64);
    impl Rng {
        fn next_f32(&mut self) -> f32 {
            let mut s = self.0;
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            self.0 = s;
            ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        }
        fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.next_f32()).collect()
        }
    }

    /// Rigorous error bound for matvec vs the dequantized-weight f32
    /// reference, covering both the FMA paths (fp reassociation) and
    /// the VNNI path (per-group activation quantization step
    /// max_abs_x/63, half-step error per element).
    fn matvec_error_bound(m: &QuantizedMatrix, row: usize, x: &[f32]) -> f32 {
        let deq = m.dequantize();
        let row_data = m.row_data(row);
        let scales = m.row_scales(row);
        let mut bound = 0.0f32;
        let mut l1 = 0.0f32;
        for (g, &w_scale) in scales.iter().enumerate() {
            let base = g * m.group_size;
            let max_abs_x = x[base..base + m.group_size]
                .iter()
                .fold(0.0f32, |a, v| a.max(v.abs()));
            let x_half_step = max_abs_x / 63.0 / 2.0;
            let _ = row_data;
            let sum_abs_w: f32 = (0..m.group_size)
                .map(|i| deq[row * m.cols + base + i].abs())
                .sum();
            let _ = w_scale;
            bound += x_half_step * sum_abs_w;
        }
        for col in 0..m.cols {
            l1 += (deq[row * m.cols + col] * x[col]).abs();
        }
        bound + 1e-3 * l1 + 1e-6
    }

    fn reference_matvec(m: &QuantizedMatrix, x: &[f32]) -> Vec<f32> {
        let deq = m.dequantize();
        (0..m.rows)
            .map(|r| {
                (0..m.cols)
                    .map(|c| deq[r * m.cols + c] * x[c])
                    .sum::<f32>()
            })
            .collect()
    }

    #[test]
    fn bits_and_accessors() {
        assert_eq!(QuantKind::Int8.bits(), 8);
        assert_eq!(QuantKind::Int4.bits(), 4);
        assert_eq!(QuantKind::Fp8.bits(), 8);
        let m = QuantizedMatrix::quantize(&[0.5, -0.25, 1.0, 0.0], 1, 4, QuantKind::Int4, 4)
            .unwrap();
        assert_eq!(m.rows(), 1);
        assert_eq!(m.cols(), 4);
        assert_eq!(m.kind(), QuantKind::Int4);
        assert_eq!(m.group_size(), 4);
        assert_eq!(m.data().len(), 2);
        assert_eq!(m.scales().len(), 1);
        assert_eq!(m.byte_len(), 2 + 4);
    }

    #[test]
    fn round_trip_error_within_half_scale() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for kind in [QuantKind::Int8, QuantKind::Int4, QuantKind::Fp8] {
            for (rows, cols, group) in [(4, 64, 16), (3, 96, 32), (2, 130, 65), (1, 7, 7)] {
                let w = rng.vec(rows * cols);
                let m = QuantizedMatrix::quantize(&w, rows, cols, kind, group).unwrap();
                let deq = m.dequantize();
                for r in 0..rows {
                    // dequantize_row agrees with dequantize.
                    let mut row_out = vec![0.0; cols];
                    m.dequantize_row(r, &mut row_out);
                    assert_eq!(row_out, deq[r * cols..(r + 1) * cols]);
                    for c in 0..cols {
                        let scale = m.scales()[r * (cols / group) + c / group];
                        let err = (deq[r * cols + c] - w[r * cols + c]).abs();
                        // Integer kinds: half a step. Fp8: half an
                        // e4m3 ulp, worst at the group max (binade
                        // [256,448] has ulp 32 in scaled units).
                        let bound = if kind == QuantKind::Fp8 {
                            scale * 16.0
                        } else {
                            scale / 2.0
                        };
                        assert!(
                            err <= bound + 1e-6,
                            "{kind:?} {rows}x{cols} g{group} err {err} scale {scale}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn zero_matrix_is_exact() {
        for kind in [QuantKind::Int8, QuantKind::Int4, QuantKind::Fp8] {
            let m = QuantizedMatrix::quantize(&vec![0.0; 8 * 64], 8, 64, kind, 32).unwrap();
            assert!(m.scales().iter().all(|&s| s == 0.0));
            assert!(m.dequantize().iter().all(|&v| v == 0.0));
            let mut out = vec![1.0; 8];
            m.matvec(&vec![0.5; 64], &mut out);
            assert!(out.iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn matvec_matches_dequantized_reference() {
        let mut rng = Rng(0xdead_beef_cafe_f00d);
        for kind in [QuantKind::Int8, QuantKind::Int4, QuantKind::Fp8] {
            for (rows, cols, group) in [
                (1, 1, 1),
                (3, 16, 16),
                (17, 64, 32),
                (64, 128, 64),
                (33, 96, 32),
                (8, 130, 65), // odd group: int4 scalar path
                (16, 256, 128),
                (5, 7, 7), // odd cols: int4 tail nibble
                (9, 48, 16),
            ] {
                let w = rng.vec(rows * cols);
                let x = rng.vec(cols);
                let m = QuantizedMatrix::quantize(&w, rows, cols, kind, group).unwrap();
                let mut out = vec![0.0; rows];
                m.matvec(&x, &mut out);
                let reference = reference_matvec(&m, &x);
                for r in 0..rows {
                    let bound = matvec_error_bound(&m, r, &x);
                    assert!(
                        (out[r] - reference[r]).abs() <= bound,
                        "{kind:?} {rows}x{cols} g{group} row {r}: {} vs {} (bound {bound})",
                        out[r],
                        reference[r]
                    );
                    // Scalar kernel must agree with the reference to
                    // fp-reassociation tolerance regardless of dispatch.
                    let scalar = m.dot_row_scalar(r, &x);
                    assert!((scalar - reference[r]).abs() <= bound);
                }
            }
        }
    }

    #[test]
    fn matmul_matches_reference_and_matvec_rows() {
        let mut rng = Rng(0x0bad_5eed_0bad_5eed);
        for kind in [QuantKind::Int8, QuantKind::Int4, QuantKind::Fp8] {
            let (rows, cols, group, batch) = (24, 128, 64, 5);
            let w = rng.vec(rows * cols);
            let x = rng.vec(batch * cols);
            let m = QuantizedMatrix::quantize(&w, rows, cols, kind, group).unwrap();
            let mut out = vec![0.0; batch * rows];
            m.matmul(&x, batch, &mut out);
            for b in 0..batch {
                let reference = reference_matvec(&m, &x[b * cols..(b + 1) * cols]);
                for r in 0..rows {
                    // matmul never uses VNNI: only fp reassociation.
                    let bound = matvec_error_bound(&m, r, &x[b * cols..(b + 1) * cols]);
                    assert!((out[b * rows + r] - reference[r]).abs() <= bound);
                }
            }
        }
    }

    #[test]
    fn parallel_is_bitwise_identical() {
        let mut rng = Rng(0xfeed_face_1234_5678);
        let pool = ThreadPool::new(4);
        for kind in [QuantKind::Int8, QuantKind::Int4, QuantKind::Fp8] {
            // Large enough to exceed the single-thread threshold.
            let (rows, cols, group, batch) = (256, 256, 64, 4);
            let w = rng.vec(rows * cols);
            let x = rng.vec(cols);
            let xb = rng.vec(batch * cols);
            let m = QuantizedMatrix::quantize(&w, rows, cols, kind, group).unwrap();

            let mut single = vec![0.0; rows];
            let mut parallel = vec![0.0; rows];
            m.matvec(&x, &mut single);
            m.matvec_parallel(&x, &mut parallel, &pool);
            assert_eq!(single, parallel, "{kind:?} matvec");

            let mut single = vec![0.0; batch * rows];
            let mut parallel = vec![0.0; batch * rows];
            m.matmul(&xb, batch, &mut single);
            m.matmul_parallel(&xb, batch, &mut parallel, &pool);
            assert_eq!(single, parallel, "{kind:?} matmul");
        }
    }

    #[test]
    fn from_packed_round_trip_and_validation() {
        let mut rng = Rng(0x1357_9bdf_2468_ace0);
        for kind in [QuantKind::Int8, QuantKind::Int4, QuantKind::Fp8] {
            let (rows, cols, group) = (6, 96, 32);
            let w = rng.vec(rows * cols);
            let m = QuantizedMatrix::quantize(&w, rows, cols, kind, group).unwrap();
            let rebuilt = QuantizedMatrix::from_packed(
                rows,
                cols,
                kind,
                group,
                m.data().to_vec(),
                m.scales().to_vec(),
            )
            .unwrap();
            assert_eq!(rebuilt.dequantize(), m.dequantize());
            assert_eq!(rebuilt.byte_len(), m.byte_len());

            // Corrupted lengths are rejected.
            let mut bad_data = m.data().to_vec();
            bad_data.pop();
            assert!(QuantizedMatrix::from_packed(
                rows,
                cols,
                kind,
                group,
                bad_data,
                m.scales().to_vec()
            )
            .is_err());
            let mut bad_scales = m.scales().to_vec();
            bad_scales.push(1.0);
            assert!(QuantizedMatrix::from_packed(
                rows,
                cols,
                kind,
                group,
                m.data().to_vec(),
                bad_scales
            )
            .is_err());
        }
    }

    #[test]
    fn invalid_dimensions_are_rejected() {
        // group_size must divide cols (no tail groups).
        assert!(QuantizedMatrix::quantize(&vec![0.0; 100], 1, 100, QuantKind::Int8, 64).is_err());
        assert!(QuantizedMatrix::from_packed(
            1,
            100,
            QuantKind::Int8,
            64,
            vec![0; 100],
            vec![1.0; 2]
        )
        .is_err());
        // Zero dimensions.
        assert!(QuantizedMatrix::quantize(&[], 0, 64, QuantKind::Int8, 64).is_err());
        assert!(QuantizedMatrix::quantize(&[], 1, 0, QuantKind::Int8, 64).is_err());
        assert!(QuantizedMatrix::quantize(&vec![0.0; 64], 1, 64, QuantKind::Int8, 0).is_err());
        // Dense length mismatch.
        assert!(QuantizedMatrix::quantize(&vec![0.0; 63], 1, 64, QuantKind::Int8, 64).is_err());
    }

    #[test]
    fn e4m3_codec_known_values() {
        // Known encodings (sign/exp-bias7/mantissa).
        assert_eq!(f32_to_e4m3(0.0), 0x00);
        assert_eq!(f32_to_e4m3(1.0), 0x38);
        assert_eq!(f32_to_e4m3(-1.0), 0xB8);
        assert_eq!(f32_to_e4m3(0.5), 0x30);
        assert_eq!(f32_to_e4m3(448.0), 0x7E);
        assert_eq!(f32_to_e4m3(1000.0), 0x7E); // saturates, never NaN code
        assert_eq!(f32_to_e4m3(-1000.0), 0xFE);
        assert_eq!(f32_to_e4m3(1.0 / 512.0), 0x01); // smallest subnormal
        assert_eq!(f32_to_e4m3(7.0 / 512.0), 0x07); // largest subnormal
        assert_eq!(f32_to_e4m3(1.0 / 64.0), 0x08); // smallest normal
        // Round-half-to-even on mantissa ties.
        assert_eq!(f32_to_e4m3(1.0625), 0x38); // tie 1.0/1.125 -> 1.0
        assert_eq!(f32_to_e4m3(1.1875), 0x3A); // tie 1.125/1.25 -> 1.25
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(e4m3_to_f32(0x7E), 448.0);
        assert_eq!(e4m3_to_f32(0x01), 1.0 / 512.0);
        assert!(e4m3_to_f32(0x7F).is_nan());
        // Every finite code round-trips exactly.
        for byte in 0u8..=0x7E {
            assert_eq!(f32_to_e4m3(e4m3_to_f32(byte)), byte, "byte {byte:#x}");
            assert_eq!(f32_to_e4m3(e4m3_to_f32(byte | 0x80)), byte | 0x80);
        }
        // Quantize/dequantize relative error stays within half an
        // e4m3 ulp (up to ~6.25% at binade bottoms).
        let m = QuantizedMatrix::quantize(
            &[448.0, 100.0, -33.3, 0.9],
            1,
            4,
            QuantKind::Fp8,
            4,
        )
        .unwrap();
        let deq = m.dequantize();
        assert_eq!(deq[0], 448.0);
        for (orig, got) in [100.0f32, -33.3, 0.9].iter().zip(&deq[1..]) {
            assert!((got / orig - 1.0).abs() < 0.065, "{orig} -> {got}");
        }
    }

    #[test]
    #[should_panic]
    fn matvec_shape_mismatch_panics() {
        let m = QuantizedMatrix::quantize(&vec![0.0; 64], 1, 64, QuantKind::Int8, 64).unwrap();
        let mut out = vec![0.0; 1];
        m.matvec(&vec![0.0; 32], &mut out);
    }
}
