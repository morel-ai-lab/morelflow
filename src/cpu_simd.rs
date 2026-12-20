//! CPU performance core: packed cache-blocked GEMM, AVX2+FMA microkernel
//! (runtime-detected, scalar fallback), fast exp approximation, and
//! std::thread parallelism. Used by `cpu.rs` / `bf16.rs`; the public
//! signatures there are unchanged.
//!
//! Thread count: `available_parallelism`, overridden by the
//! `MOREL_FLOW_THREADS` environment variable (read once). Small inputs
//! stay single-threaded (thresholds below, chosen so spawn overhead
//! ~tens of microseconds is well under the work saved).
//!
//! Numerics: GEMM/reductions reassociate f32 sums (blocked k, partial
//! accumulators), so results differ from the naive reference by
//! rounding-level amounts (~1e-6 relative for the shapes here), never
//! by algorithm. `exp_approx` is a degree-6 polynomial after ln2 range
//! reduction, ~1e-7 relative error on the clamped range.

use std::sync::OnceLock;

use crate::bf16::Bf16;

/// Elementwise/row ops parallelize at or above this many elements.
pub(crate) const PAR_MIN_ELEMS: usize = 1 << 17;
/// GEMM parallelizes at or above this many multiply-accumulates.
pub(crate) const PAR_MIN_MACS: usize = 4_000_000;

pub(crate) fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        if let Ok(v) = std::env::var("MOREL_FLOW_THREADS") {
            if let Ok(n) = v.trim().parse::<usize>() {
                if n >= 1 {
                    return n.min(256);
                }
            }
        }
        std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
    })
}

/// Per-thread chunk length for splitting `len` elements, rounded up to
/// `align`; returns `len` (i.e. run serially) when parallelizing is not
/// worthwhile.
pub(crate) fn chunk_len(len: usize, align: usize, min_elems: usize) -> usize {
    let t = threads();
    if t <= 1 || len < min_elems {
        return len.max(1);
    }
    let per = len.div_ceil(t);
    per.div_ceil(align) * align
}

/// Run `f(chunk, start_index)` over `out` split into per-thread chunks.
/// Disjoint `chunks_mut` slices: no unsafe, no data race by construction.
pub(crate) fn par_chunks_mut<T: Send, F: Fn(&mut [T], usize) + Sync>(
    out: &mut [T],
    align: usize,
    min_elems: usize,
    f: F,
) {
    let chunk = chunk_len(out.len(), align, min_elems);
    if chunk >= out.len() {
        f(out, 0);
        return;
    }
    std::thread::scope(|scope| {
        for (i, part) in out.chunks_mut(chunk).enumerate() {
            let f = &f;
            scope.spawn(move || f(part, i * chunk));
        }
    });
}

/// Row-parallel helper: `out` is `rows * cols`, `f(row_block, first_row)`.
pub(crate) fn par_rows<F: Fn(&mut [f32], usize) + Sync>(
    out: &mut [f32],
    rows: usize,
    cols: usize,
    f: F,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    let chunk_rows = chunk_len(rows * cols, cols, PAR_MIN_ELEMS) / cols;
    if chunk_rows >= rows {
        f(out, 0);
        return;
    }
    std::thread::scope(|scope| {
        for (i, part) in out.chunks_mut(chunk_rows * cols).enumerate() {
            let f = &f;
            scope.spawn(move || f(part, i * chunk_rows));
        }
    });
}

// ---------------------------------------------------------------------------
// Fast exp / sigmoid / tanh (polynomial, auto-vectorizes; on x86_64 the
// callers dispatch to an AVX2+FMA target_feature wrapper, on aarch64 NEON
// FMA is baseline, elsewhere this is still correct scalar code).
// ---------------------------------------------------------------------------

#[inline(always)]
pub(crate) fn exp_approx(x: f32) -> f32 {
    // Clamp so 2^k stays a normal f32; exp(87) ~ 6e37 < f32::MAX,
    // exp(-87) ~ 1.6e-38. Callers (silu/sigmoid/softmax) saturate
    // correctly at the clamp. NaN propagates through clamp/poly.
    let x = x.clamp(-87.0, 87.0);
    let k = (x * std::f32::consts::LOG2_E).round();
    // r = x - k*ln2, ln2 split hi/lo for accuracy.
    let r = (-k).mul_add(0.693_145_75, x);
    let r = (-k).mul_add(1.428_606_8e-6, r);
    // exp(r), |r| <= ln2/2, degree-6 Horner (1/720 .. 1).
    let mut p: f32 = 1.0 / 720.0;
    p = p.mul_add(r, 1.0 / 120.0);
    p = p.mul_add(r, 1.0 / 24.0);
    p = p.mul_add(r, 1.0 / 6.0);
    p = p.mul_add(r, 0.5);
    p = p.mul_add(r, 1.0);
    p = p.mul_add(r, 1.0);
    // 2^k via exponent bits; k in [-126, 126] after the clamp.
    let scale = f32::from_bits(((k as i32 + 127) << 23) as u32);
    p * scale
}

#[inline(always)]
pub(crate) fn sigmoid_approx(x: f32) -> f32 {
    1.0 / (1.0 + exp_approx(-x))
}

#[inline(always)]
pub(crate) fn tanh_approx(x: f32) -> f32 {
    // tanh(x) = 1 - 2/(exp(2x)+1); use |x| so exp argument <= 0.
    let e = exp_approx(-2.0 * x.abs());
    let t = 1.0 - 2.0 * e / (1.0 + e);
    if x < 0.0 {
        -t
    } else {
        t
    }
}

/// Sum of squares with 8 partial accumulators (reassociated; the
/// compiler vectorizes the fixed-size chunk loop under AVX2/NEON).
#[inline(always)]
pub(crate) fn sum_sq(row: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let mut chunks = row.chunks_exact(8);
    for c in &mut chunks {
        for i in 0..8 {
            acc[i] = c[i].mul_add(c[i], acc[i]);
        }
    }
    let mut s = ((acc[0] + acc[1]) + (acc[2] + acc[3]))
        + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for &v in chunks.remainder() {
        s = v.mul_add(v, s);
    }
    s
}

#[inline(always)]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (x, y) in (&mut ca).zip(&mut cb) {
        for i in 0..8 {
            acc[i] = x[i].mul_add(y[i], acc[i]);
        }
    }
    let mut s = ((acc[0] + acc[1]) + (acc[2] + acc[3]))
        + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (&x, &y) in ca.remainder().iter().zip(cb.remainder()) {
        s = x.mul_add(y, s);
    }
    s
}

#[inline(always)]
pub(crate) fn row_max(row: &[f32]) -> f32 {
    let mut acc = [f32::NEG_INFINITY; 8];
    let mut chunks = row.chunks_exact(8);
    for c in &mut chunks {
        for i in 0..8 {
            acc[i] = acc[i].max(c[i]);
        }
    }
    let mut m = acc[0];
    for &v in &acc[1..] {
        m = m.max(v);
    }
    for &v in chunks.remainder() {
        m = m.max(v);
    }
    m
}

#[inline(always)]
pub(crate) fn row_sum(row: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let mut chunks = row.chunks_exact(8);
    for c in &mut chunks {
        for i in 0..8 {
            acc[i] += c[i];
        }
    }
    let mut s = ((acc[0] + acc[1]) + (acc[2] + acc[3]))
        + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for &v in chunks.remainder() {
        s += v;
    }
    s
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx2_fma() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}
#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn has_avx2_fma() -> bool {
    false
}

// AVX512 kernels require #[target_feature(enable = "avx512...")],
// stable only since Rust 1.89. build.rs emits
// cfg(morel_flow_avx512_stable) on rustc >= 1.89; on older toolchains
// (e.g. 1.75 on the W7900D machine) detection reports false and every
// dispatch below takes the AVX2 path. The detection macro names are
// gated too, since old std may not know "avx512bf16".
#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
pub(crate) fn has_avx512f() -> bool {
    std::is_x86_feature_detected!("avx512f")
}
#[cfg(not(all(target_arch = "x86_64", morel_flow_avx512_stable)))]
pub(crate) fn has_avx512f() -> bool {
    false
}

#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
pub(crate) fn has_avx512_bf16() -> bool {
    std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bf16")
}
#[cfg(not(all(target_arch = "x86_64", morel_flow_avx512_stable)))]
#[allow(dead_code)] // only caller is the cfg'd-out AVX512-BF16 dispatch
pub(crate) fn has_avx512_bf16() -> bool {
    false
}

// ---------------------------------------------------------------------------
// GEMM.
//
// Two microkernels, both MR=4 rows:
// * non-trans_b: rank-1 update tile 4xNR. B is packed into NR-wide
//   column panels ([block][kk][NR], zero-padded; packing is a
//   contiguous copy). A is read directly: broadcast a[i*k+kk] per row.
// * trans_b (Linear layout, B is [n,k]): dot-product tile 4x2 over kk,
//   no packing at all; A rows and B rows are both contiguous in kk.
// trans_a materializes a transposed copy of A once (O(m*k)) and then
// uses the paths above. Blocking NC x KC / MC x KC keeps panels in
// L2. Parallelism splits output rows (or columns when m is tiny);
// each thread packs its own B panels.
// ---------------------------------------------------------------------------

const MR: usize = 4;
const NR: usize = 16;
const MC: usize = 128;
const NC: usize = 256;
const KC: usize = 256;

pub(crate) trait GemmSrc: Sync {
    fn get(&self, idx: usize) -> f32;
    fn as_f32_slice(&self) -> Option<&[f32]> {
        None
    }
    fn as_bf16_slice(&self) -> Option<&[Bf16]> {
        None
    }
}
impl GemmSrc for [f32] {
    #[inline(always)]
    fn get(&self, idx: usize) -> f32 {
        self[idx]
    }
    fn as_f32_slice(&self) -> Option<&[f32]> {
        Some(self)
    }
}
impl GemmSrc for [Bf16] {
    #[inline(always)]
    fn get(&self, idx: usize) -> f32 {
        self[idx].to_f32()
    }
    fn as_bf16_slice(&self) -> Option<&[Bf16]> {
        Some(self)
    }
}

/// Uninitialized f32 buffer. Safety: f32 has no drop glue and every bit
/// pattern is a valid f32; callers (the pack routines) write every
/// element, including zero padding, before anything reads the buffer.
fn uninit_vec(n: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(n);
    // SAFETY: see above; length set before any read, pack fills all.
    unsafe { v.set_len(n) };
    v
}

/// Pack B `[k, n]` columns `[jc, jc+nc)`, rows `[kc0, kc0+kc)` into
/// NR-wide panels.
#[allow(clippy::too_many_arguments)]
fn pack_b<B: GemmSrc + ?Sized>(
    b: &B,
    n: usize,
    jc: usize,
    nc: usize,
    kc0: usize,
    kc: usize,
    panel: &mut [f32],
) {
    let blocks = nc.div_ceil(NR);
    for block in 0..blocks {
        let j0 = jc + block * NR;
        let cols = NR.min(nc - block * NR);
        let dst = &mut panel[block * kc * NR..(block + 1) * kc * NR];
        for kk in 0..kc {
            let src = (kc0 + kk) * n + j0;
            let row = &mut dst[kk * NR..(kk + 1) * NR];
            for j in 0..cols {
                row[j] = b.get(src + j);
            }
            for j in cols..NR {
                row[j] = 0.0;
            }
        }
    }
}

/// Generic rank-1 tile (edge tiles / scalar fallback). `a` points at
/// row 0's kk=0 element; A rows are `a_stride` apart. `out` starts at
/// the tile origin; rows are `stride` apart.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn tile_generic(
    a: &[f32],
    a_stride: usize,
    bpack: &[f32],
    out: &mut [f32],
    stride: usize,
    rows: usize,
    cols: usize,
    kc: usize,
    init_zero: bool,
) {
    for i in 0..rows {
        let orow = &mut out[i * stride..i * stride + cols];
        if init_zero {
            orow.fill(0.0);
        }
        for kk in 0..kc {
            let av = a[i * a_stride + kk];
            let brow = &bpack[kk * NR..kk * NR + cols];
            for j in 0..cols {
                orow[j] += av * brow[j];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn tile_avx2(
    a: &[f32],
    a_stride: usize,
    bpack: &[f32],
    out: &mut [f32],
    stride: usize,
    rows: usize,
    cols: usize,
    kc: usize,
    init_zero: bool,
) {
    use std::arch::x86_64::*;
    if cols == NR {
        // SAFETY: caller guarantees a holds rows*a_stride elements
        // (kk < kc <= a_stride), bpack holds kc*NR, out rows hold NR
        // elements at `stride` spacing; all accesses stay in bounds.
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); 2]; MR];
            if !init_zero {
                for (i, acc_i) in acc.iter_mut().enumerate().take(rows) {
                    let p = out.as_ptr().add(i * stride);
                    acc_i[0] = _mm256_loadu_ps(p);
                    acc_i[1] = _mm256_loadu_ps(p.add(8));
                }
            }
            for kk in 0..kc {
                let bp = bpack.as_ptr().add(kk * NR);
                let b0 = _mm256_loadu_ps(bp);
                let b1 = _mm256_loadu_ps(bp.add(8));
                for (i, acc_i) in acc.iter_mut().enumerate().take(rows) {
                    let av = _mm256_set1_ps(*a.get_unchecked(i * a_stride + kk));
                    acc_i[0] = _mm256_fmadd_ps(av, b0, acc_i[0]);
                    acc_i[1] = _mm256_fmadd_ps(av, b1, acc_i[1]);
                }
            }
            for (i, acc_i) in acc.iter().enumerate().take(rows) {
                let p = out.as_mut_ptr().add(i * stride);
                _mm256_storeu_ps(p, acc_i[0]);
                _mm256_storeu_ps(p.add(8), acc_i[1]);
            }
        }
    } else {
        tile_generic(a, a_stride, bpack, out, stride, rows, cols, kc, init_zero);
    }
}

/// Dot-product tile for trans_b: rows x cols (cols <= 2 fast path,
/// generic otherwise). `a` row i starts at `a[i*a_stride..]`, B row
/// (column j of the output) at `b[j*b_stride..]`, both length >= kc.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn tile_dot_generic(
    a: &[f32],
    a_stride: usize,
    b: &[f32],
    b_stride: usize,
    out: &mut [f32],
    stride: usize,
    rows: usize,
    cols: usize,
    kc: usize,
    init_zero: bool,
) {
    for i in 0..rows {
        for j in 0..cols {
            let d = dot(
                &a[i * a_stride..i * a_stride + kc],
                &b[j * b_stride..j * b_stride + kc],
            );
            if init_zero {
                out[i * stride + j] = d;
            } else {
                out[i * stride + j] += d;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn tile_dot_avx2(
    a: &[f32],
    a_stride: usize,
    b: &[f32],
    b_stride: usize,
    out: &mut [f32],
    stride: usize,
    rows: usize,
    cols: usize,
    kc: usize,
    init_zero: bool,
) {
    use std::arch::x86_64::*;
    if rows == MR && cols == 2 {
        // SAFETY: a/b rows hold at least kc elements; the kk loop
        // steps by 8 while kk+8 <= kc, tail handled scalarly.
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); 2]; MR];
            let mut kk = 0;
            while kk + 8 <= kc {
                let b0 = _mm256_loadu_ps(b.as_ptr().add(kk));
                let b1 = _mm256_loadu_ps(b.as_ptr().add(b_stride + kk));
                for (i, acc_i) in acc.iter_mut().enumerate() {
                    let av = _mm256_loadu_ps(a.as_ptr().add(i * a_stride + kk));
                    acc_i[0] = _mm256_fmadd_ps(av, b0, acc_i[0]);
                    acc_i[1] = _mm256_fmadd_ps(av, b1, acc_i[1]);
                }
                kk += 8;
            }
            #[inline(always)]
            unsafe fn hsum(v: std::arch::x86_64::__m256) -> f32 {
                use std::arch::x86_64::*;
                // SAFETY: pure register ops.
                unsafe {
                    let hi = _mm256_extractf128_ps(v, 1);
                    let lo = _mm256_castps256_ps128(v);
                    let s = _mm_add_ps(lo, hi);
                    let s = _mm_hadd_ps(s, s);
                    let s = _mm_hadd_ps(s, s);
                    _mm_cvtss_f32(s)
                }
            }
            for i in 0..MR {
                for j in 0..2 {
                    let mut d = hsum(acc[i][j]);
                    for t in kk..kc {
                        d += a[i * a_stride + t] * b[j * b_stride + t];
                    }
                    if init_zero {
                        out[i * stride + j] = d;
                    } else {
                        out[i * stride + j] += d;
                    }
                }
            }
        }
    } else {
        tile_dot_generic(a, a_stride, b, b_stride, out, stride, rows, cols, kc, init_zero);
    }
}


/// AVX512 rank-1 tile 4x32: consumes two NR=16 B panels.
#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn tile_avx512(
    a: &[f32],
    a_stride: usize,
    bpack0: &[f32],
    bpack1: &[f32],
    out: &mut [f32],
    stride: usize,
    rows: usize,
    kc: usize,
    init_zero: bool,
) {
    use std::arch::x86_64::*;
    // SAFETY: panels hold kc*NR each, a rows hold kc, out rows hold 32.
    unsafe {
        let mut acc = [[_mm512_setzero_ps(); 2]; MR];
        if !init_zero {
            for (i, acc_i) in acc.iter_mut().enumerate().take(rows) {
                let p = out.as_ptr().add(i * stride);
                acc_i[0] = _mm512_loadu_ps(p);
                acc_i[1] = _mm512_loadu_ps(p.add(16));
            }
        }
        for kk in 0..kc {
            let b0 = _mm512_loadu_ps(bpack0.as_ptr().add(kk * NR));
            let b1 = _mm512_loadu_ps(bpack1.as_ptr().add(kk * NR));
            for (i, acc_i) in acc.iter_mut().enumerate().take(rows) {
                let av = _mm512_set1_ps(*a.get_unchecked(i * a_stride + kk));
                acc_i[0] = _mm512_fmadd_ps(av, b0, acc_i[0]);
                acc_i[1] = _mm512_fmadd_ps(av, b1, acc_i[1]);
            }
        }
        for (i, acc_i) in acc.iter().enumerate().take(rows) {
            let p = out.as_mut_ptr().add(i * stride);
            _mm512_storeu_ps(p, acc_i[0]);
            _mm512_storeu_ps(p.add(16), acc_i[1]);
        }
    }
}

/// AVX512 dot tile 4x2 (trans_b), kk step 16.
#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn tile_dot_avx512(
    a: &[f32],
    a_stride: usize,
    b: &[f32],
    b_stride: usize,
    out: &mut [f32],
    stride: usize,
    rows: usize,
    cols: usize,
    kc: usize,
    init_zero: bool,
) {
    use std::arch::x86_64::*;
    if rows == MR && cols == 2 {
        // SAFETY: a/b rows hold >= kc; step 16 while kk+16 <= kc.
        unsafe {
            let mut acc = [[_mm512_setzero_ps(); 2]; MR];
            let mut kk = 0;
            while kk + 16 <= kc {
                let b0 = _mm512_loadu_ps(b.as_ptr().add(kk));
                let b1 = _mm512_loadu_ps(b.as_ptr().add(b_stride + kk));
                for (i, acc_i) in acc.iter_mut().enumerate() {
                    let av = _mm512_loadu_ps(a.as_ptr().add(i * a_stride + kk));
                    acc_i[0] = _mm512_fmadd_ps(av, b0, acc_i[0]);
                    acc_i[1] = _mm512_fmadd_ps(av, b1, acc_i[1]);
                }
                kk += 16;
            }
            for i in 0..MR {
                for j in 0..2 {
                    let mut d = _mm512_reduce_add_ps(acc[i][j]);
                    for t in kk..kc {
                        d += a[i * a_stride + t] * b[j * b_stride + t];
                    }
                    if init_zero {
                        out[i * stride + j] = d;
                    } else {
                        out[i * stride + j] += d;
                    }
                }
            }
        }
    } else {
        tile_dot_generic(a, a_stride, b, b_stride, out, stride, rows, cols, kc, init_zero);
    }
}

/// AVX512-BF16 dot tile 4x2: dpbf16ps over kk in steps of 32 bf16.
/// A rows / B rows are bf16, contiguous in kk (trans_b layout).
#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
#[target_feature(enable = "avx512f,avx512bf16")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn tile_dot_bf16_avx512(
    a: &[Bf16],
    a_stride: usize,
    b: &[Bf16],
    b_stride: usize,
    out: &mut [f32],
    stride: usize,
    rows: usize,
    cols: usize,
    kc: usize,
    init_zero: bool,
) {
    use std::arch::x86_64::*;
    // SAFETY: a/b rows hold >= kc bf16; step 32 while kk+32 <= kc,
    // tail scalar. dpbf16ps lane i accumulates a[2i]b[2i]+a[2i+1]b[2i+1]
    // over each 32-wide kk chunk; horizontal sum at the end gives the
    // full dot product (reassociated, f32 accumulation throughout).
    unsafe {
        let mut acc = [[_mm512_setzero_ps(); 2]; MR];
        let mut kk = 0;
        while kk + 32 <= kc {
            let b0: __m512bh = std::mem::transmute(_mm512_loadu_si512(b.as_ptr().add(kk) as *const _));
            let b1: __m512bh = std::mem::transmute(_mm512_loadu_si512(b.as_ptr().add(b_stride + kk) as *const _));
            for (i, acc_i) in acc.iter_mut().enumerate().take(rows) {
                let av: __m512bh = std::mem::transmute(_mm512_loadu_si512(a.as_ptr().add(i * a_stride + kk) as *const _));
                acc_i[0] = _mm512_dpbf16_ps(acc_i[0], av, b0);
                if cols == 2 {
                    acc_i[1] = _mm512_dpbf16_ps(acc_i[1], av, b1);
                }
            }
            kk += 32;
        }
        for i in 0..rows {
            for j in 0..cols {
                let mut d = _mm512_reduce_add_ps(acc[i][j]);
                for t in kk..kc {
                    d += a[i * a_stride + t].to_f32() * b[j * b_stride + t].to_f32();
                }
                if init_zero {
                    out[i * stride + j] = d;
                } else {
                    out[i * stride + j] += d;
                }
            }
        }
    }
}

/// bf16 trans_b GEMM block (AVX512-BF16 dot kernel, no conversion).
#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
#[allow(clippy::too_many_arguments)]
fn gemm_block_bf16_dot(
    a: &[Bf16],
    b: &[Bf16],
    out: &mut [f32],
    out_stride: usize,
    row0: usize,
    rows: usize,
    n: usize,
    k: usize,
    jc0: usize,
    jc1: usize,
) {
    const NC_T: usize = 64;
    const KC_T: usize = 1024;
    const MC_T: usize = 32;
    let mut jc = jc0;
    while jc < jc1 {
        let nc = NC_T.min(jc1 - jc);
        let mut kc0 = 0;
        while kc0 < k {
            let kc = KC_T.min(k - kc0);
            let mut ic = 0;
            while ic < rows {
                let mc = MC_T.min(rows - ic);
                for ib in 0..mc.div_ceil(MR) {
                    let trows = MR.min(mc - ib * MR);
                    let a_off = (row0 + ic + ib * MR) * k + kc0;
                    let mut jb = 0;
                    while jb < nc {
                        let tcols = 2.min(nc - jb);
                        let o_off = (ic + ib * MR) * out_stride + (jc - jc0) + jb;
                        // SAFETY: caller checked avx512bf16 detection.
                        unsafe {
                            tile_dot_bf16_avx512(
                                &a[a_off..],
                                k,
                                &b[(jc + jb) * k + kc0..],
                                k,
                                &mut out[o_off..],
                                out_stride,
                                trows,
                                tcols,
                                kc,
                                kc0 == 0,
                            )
                        };
                        jb += tcols;
                    }
                }
                ic += mc;
            }
            kc0 += kc;
        }
        jc += nc;
    }
    let _ = n;
}

/// Compute rows `[row0, row0+rows)` x columns `[jc0, jc1)` into `out`
/// (row stride `out_stride`, column `jc0` at offset 0). A is `[m,k]`
/// f32 (trans_a already materialized by the caller), B is `[k,n]`
/// (or `[n,k]` if trans_b) in source type `B`.
#[allow(clippy::too_many_arguments)]
fn gemm_block<B: GemmSrc + ?Sized>(
    a: &[f32],
    b: &B,
    out: &mut [f32],
    out_stride: usize,
    row0: usize,
    rows: usize,
    n: usize,
    k: usize,
    trans_b: bool,
    jc0: usize,
    jc1: usize,
    avx2: bool,
    avx512: bool,
) {
    if trans_b {
        // B must be f32 for the dot kernel; bf16 trans_b is converted
        // to f32 by the caller before reaching here.
        let bf = b.as_f32_slice().expect("trans_b dot kernel needs f32 B");
        // Larger KC than the rank-1 path: the dot tile pays 8
        // horizontal reductions per KC block, so amortize them.
        const NC_T: usize = 64;
        const KC_T: usize = 1024;
        const MC_T: usize = 32;
        let mut jc = jc0;
        while jc < jc1 {
            let nc = NC_T.min(jc1 - jc);
            let mut kc0 = 0;
            while kc0 < k {
                let kc = KC_T.min(k - kc0);
                let mut ic = 0;
                while ic < rows {
                    let mc = MC_T.min(rows - ic);
                    for ib in 0..mc.div_ceil(MR) {
                        let trows = MR.min(mc - ib * MR);
                        let a_off = (row0 + ic + ib * MR) * k + kc0;
                        let mut jb = 0;
                        while jb < nc {
                            let tcols = 2.min(nc - jb);
                            let o_off = (ic + ib * MR) * out_stride + (jc - jc0) + jb;
                            let b_off = (jc + jb) * k + kc0;
                            #[cfg(all(
                                target_arch = "x86_64",
                                morel_flow_avx512_stable
                            ))]
                            if avx512 {
                                // SAFETY: avx512f runtime-detected.
                                unsafe {
                                    tile_dot_avx512(
                                        &a[a_off..],
                                        k,
                                        &bf[b_off..],
                                        k,
                                        &mut out[o_off..],
                                        out_stride,
                                        trows,
                                        tcols,
                                        kc,
                                        kc0 == 0,
                                    )
                                };
                                jb += tcols;
                                continue;
                            }
                            let _ = avx512;
                            #[cfg(target_arch = "x86_64")]
                            if avx2 {
                                // SAFETY: avx2+fma runtime-detected.
                                unsafe {
                                    tile_dot_avx2(
                                        &a[a_off..],
                                        k,
                                        &bf[b_off..],
                                        k,
                                        &mut out[o_off..],
                                        out_stride,
                                        trows,
                                        tcols,
                                        kc,
                                        kc0 == 0,
                                    )
                                };
                                jb += tcols;
                                continue;
                            }
                            let _ = avx2;
                            tile_dot_generic(
                                &a[a_off..],
                                k,
                                &bf[b_off..],
                                k,
                                &mut out[o_off..],
                                out_stride,
                                trows,
                                tcols,
                                kc,
                                kc0 == 0,
                            );
                            jb += tcols;
                        }
                    }
                    ic += mc;
                }
                kc0 += kc;
            }
            jc += nc;
        }
        return;
    }
    let mut bpanel = uninit_vec(NC.div_ceil(NR) * KC * NR);
    let mut jc = jc0;
    while jc < jc1 {
        let nc = NC.min(jc1 - jc);
        let mut kc0 = 0;
        while kc0 < k {
            let kc = KC.min(k - kc0);
            pack_b(b, n, jc, nc, kc0, kc, &mut bpanel);
            let mut ic = 0;
            while ic < rows {
                let mc = MC.min(rows - ic);
                for ib in 0..mc.div_ceil(MR) {
                    let trows = MR.min(mc - ib * MR);
                    let a_off = (row0 + ic + ib * MR) * k + kc0;
                    let mut jb = 0;
                    while jb < nc.div_ceil(NR) {
                        let tcols = NR.min(nc - jb * NR);
                        let o_off = (ic + ib * MR) * out_stride + (jc - jc0) + jb * NR;
                        #[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
                        if avx512 && tcols == NR && jb + 1 < nc.div_ceil(NR)
                            && NR.min(nc - (jb + 1) * NR) == NR
                        {
                            // SAFETY: avx512f runtime-detected; two
                            // full NR panels available.
                            unsafe {
                                tile_avx512(
                                    &a[a_off..],
                                    k,
                                    &bpanel[jb * kc * NR..(jb + 1) * kc * NR],
                                    &bpanel[(jb + 1) * kc * NR..(jb + 2) * kc * NR],
                                    &mut out[o_off..],
                                    out_stride,
                                    trows,
                                    kc,
                                    kc0 == 0,
                                )
                            };
                            jb += 2;
                            continue;
                        }
                        let _ = avx512;
                        #[cfg(target_arch = "x86_64")]
                        if avx2 {
                            // SAFETY: avx2+fma runtime-detected.
                            unsafe {
                                tile_avx2(
                                    &a[a_off..],
                                    k,
                                    &bpanel[jb * kc * NR..(jb + 1) * kc * NR],
                                    &mut out[o_off..],
                                    out_stride,
                                    trows,
                                    tcols,
                                    kc,
                                    kc0 == 0,
                                )
                            };
                            jb += 1;
                            continue;
                        }
                        let _ = avx2;
                        tile_generic(
                            &a[a_off..],
                            k,
                            &bpanel[jb * kc * NR..(jb + 1) * kc * NR],
                            &mut out[o_off..],
                            out_stride,
                            trows,
                            tcols,
                            kc,
                            kc0 == 0,
                        );
                        jb += 1;
                    }
                }
                ic += mc;
            }
            kc0 += kc;
        }
        jc += nc;
    }
}

/// Direct small-GEMM path (no packing/allocation).
#[allow(clippy::too_many_arguments)]
fn gemm_small<A: GemmSrc + ?Sized, B: GemmSrc + ?Sized>(
    a: &A,
    b: &B,
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    trans_a: bool,
    trans_b: bool,
) {
    if !trans_a && !trans_b {
        out.fill(0.0);
        for i in 0..m {
            for kk in 0..k {
                let av = a.get(i * k + kk);
                let orow = &mut out[i * n..(i + 1) * n];
                for j in 0..n {
                    orow[j] += av * b.get(kk * n + j);
                }
            }
        }
    } else {
        for i in 0..m {
            for j in 0..n {
                let mut acc = [0.0f32; 4];
                for kk in 0..k {
                    let av = if trans_a {
                        a.get(kk * m + i)
                    } else {
                        a.get(i * k + kk)
                    };
                    let bv = if trans_b {
                        b.get(j * k + kk)
                    } else {
                        b.get(kk * n + j)
                    };
                    acc[kk % 4] += av * bv;
                }
                out[i * n + j] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            }
        }
    }
}

/// Convert a source operand to an owned f32 buffer (parallel).
fn to_f32_owned<S: GemmSrc + ?Sized>(s: &S, len: usize) -> Vec<f32> {
    let mut v = uninit_vec(len);
    par_chunks_mut(&mut v, 8, PAR_MIN_ELEMS, |chunk, start| {
        for (i, slot) in chunk.iter_mut().enumerate() {
            *slot = s.get(start + i);
        }
    });
    v
}

/// Transpose A `[k, m]` -> `[m, k]` (blocked, parallel over row blocks).
fn transpose_a<A: GemmSrc + ?Sized>(a: &A, m: usize, k: usize) -> Vec<f32> {
    let mut out = uninit_vec(m * k);
    par_rows(&mut out, m, k, |block, first_row| {
        let rows = block.len() / k;
        // 32x32 tiles keep both sides cache-resident.
        let mut i0 = 0;
        while i0 < rows {
            let imax = (i0 + 32).min(rows);
            let mut kk0 = 0;
            while kk0 < k {
                let kmax = (kk0 + 32).min(k);
                for i in i0..imax {
                    for kk in kk0..kmax {
                        block[i * k + kk] = a.get(kk * m + first_row + i);
                    }
                }
                kk0 = kmax;
            }
            i0 = imax;
        }
    });
    out
}

/// Full GEMM: `out[m,n] = A @ B` with optional transposes. `a` is
/// `[m,k]` (or `[k,m]` if trans_a), `b` is `[k,n]` (or `[n,k]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm<A: GemmSrc + ?Sized, B: GemmSrc + ?Sized>(
    a: &A,
    b: &B,
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    trans_a: bool,
    trans_b: bool,
) {
    gemm_t(a, b, out, m, n, k, trans_a, trans_b, threads())
}

/// GEMM with an explicit thread budget (1 = never spawn; used when an
/// outer loop already parallelizes, e.g. batched GEMM over batches).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_t<A: GemmSrc + ?Sized, B: GemmSrc + ?Sized>(
    a: &A,
    b: &B,
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    trans_a: bool,
    trans_b: bool,
    t: usize,
) {
    debug_assert_eq!(out.len(), m * n);
    let macs = m.saturating_mul(n).saturating_mul(k);
    if macs <= 1 << 17 {
        gemm_small(a, b, out, m, n, k, trans_a, trans_b);
        return;
    }
    // Materialize A as f32 [m,k] when needed (trans_a, or non-f32 A).
    let a_owned: Vec<f32>;
    let a_f32: &[f32] = if trans_a {
        a_owned = transpose_a(a, m, k);
        &a_owned
    } else if let Some(s) = a.as_f32_slice() {
        s
    } else {
        a_owned = to_f32_owned(a, m * k);
        &a_owned
    };
    // trans_b dot kernel needs f32 B; convert bf16 B once.
    let b_owned: Vec<f32>;
    let (b_f32, b_src): (Option<&[f32]>, &B) = if trans_b && b.as_f32_slice().is_none() {
        b_owned = to_f32_owned(b, n * k);
        (Some(&b_owned), b)
    } else {
        (b.as_f32_slice(), b)
    };
    let avx2 = has_avx2_fma();
    let avx512 = has_avx512f();
    // bf16 x bf16 trans_b with AVX512-BF16: dot kernel on the raw
    // bf16 operands, no f32 conversion of either side.
    #[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
    if trans_b && !trans_a && has_avx512_bf16() {
        if let (Some(ab), Some(bb)) = (a.as_bf16_slice(), b.as_bf16_slice()) {
            if t > 1 && macs >= PAR_MIN_MACS && m >= 32 {
                let rows_per = m.div_ceil(t).div_ceil(MR) * MR;
                std::thread::scope(|scope| {
                    for (idx, part) in out.chunks_mut(rows_per * n).enumerate() {
                        let row0 = idx * rows_per;
                        let rows = part.len() / n;
                        scope.spawn(move || {
                            gemm_block_bf16_dot(ab, bb, part, n, row0, rows, n, k, 0, n);
                        });
                    }
                });
            } else {
                gemm_block_bf16_dot(ab, bb, out, n, 0, m, n, k, 0, n);
            }
            return;
        }
    }
    // Dispatch helper: run gemm_block with either B source. The
    // closure is generic over the B type via two concrete call sites.
    macro_rules! run {
        ($b:expr) => {{
            let b = $b;
            if t > 1 && macs >= PAR_MIN_MACS && m >= 32 {
                let rows_per = m.div_ceil(t).div_ceil(MR) * MR;
                std::thread::scope(|scope| {
                    for (idx, part) in out.chunks_mut(rows_per * n).enumerate() {
                        let row0 = idx * rows_per;
                        let rows = part.len() / n;
                        scope.spawn(move || {
                            gemm_block(
                                a_f32, b, part, n, row0, rows, n, k, trans_b, 0, n, avx2, avx512,
                            );
                        });
                    }
                });
            } else if t > 1 && macs >= PAR_MIN_MACS && n >= 256 {
                // Column-parallel for tiny m: per-thread slabs, then copy.
                let cols_per = n.div_ceil(t).div_ceil(NR) * NR;
                let slabs: Vec<(usize, Vec<f32>)> = std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    let mut jc = 0;
                    while jc < n {
                        let jc1 = (jc + cols_per).min(n);
                        handles.push(scope.spawn(move || {
                            let mut slab = vec![0.0f32; m * (jc1 - jc)];
                            gemm_block(
                                a_f32,
                                b,
                                &mut slab,
                                jc1 - jc,
                                0,
                                m,
                                n,
                                k,
                                trans_b,
                                jc,
                                jc1,
                                avx2,
                                avx512,
                            );
                            (jc, slab)
                        }));
                        jc = jc1;
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                for (jc, slab) in slabs {
                    let width = slab.len() / m;
                    for i in 0..m {
                        out[i * n + jc..i * n + jc + width]
                            .copy_from_slice(&slab[i * width..(i + 1) * width]);
                    }
                }
            } else {
                gemm_block(a_f32, b, out, n, 0, m, n, k, trans_b, 0, n, avx2, avx512);
            }
        }};
    }
    if let Some(bf) = b_f32 {
        run!(bf);
    } else {
        run!(b_src);
    }
}
