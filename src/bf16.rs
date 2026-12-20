//! bfloat16 scalar type and CPU reference operators.
//!
//! `Bf16` is stored as the raw `u16` bit pattern (1 sign / 8 exponent /
//! 7 mantissa bits, i.e. the top half of an f32). Conversion f32 -> bf16
//! uses round-to-nearest-even, matching `__float2bfloat16` on ROCm and
//! PyTorch's default bf16 cast, so CPU reference results and GPU results
//! agree bit-for-bit on the rounding step.
//!
//! Wiring note: `src/lib.rs` is owned by the coordinator. Until it declares
//! `pub mod bf16;`, this file is mounted from `src/cpu.rs` via
//! `#[path = "bf16.rs"] pub mod bf16;` so the tests below run in the
//! default build. After lib.rs declares the module, cpu.rs should replace
//! the path attribute with `pub use crate::bf16;` (same type identity).

use std::fmt;

use crate::cpu_simd::{chunk_len, sigmoid_approx, PAR_MIN_ELEMS};
use crate::error::{check_eps, check_len, Error, Result};

/// A bfloat16 value, stored as its raw bits.
///
/// Equality is bitwise (so `Bf16::NAN == Bf16::NAN` is true and
/// `+0.0 != -0.0`); use [`Bf16::to_f32`] for numeric comparison.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Bf16(u16);

impl Bf16 {
    pub const ZERO: Bf16 = Bf16(0x0000);
    pub const NEG_ZERO: Bf16 = Bf16(0x8000);
    pub const ONE: Bf16 = Bf16(0x3f80);
    pub const INFINITY: Bf16 = Bf16(0x7f80);
    pub const NEG_INFINITY: Bf16 = Bf16(0xff80);
    /// Canonical quiet NaN.
    pub const NAN: Bf16 = Bf16(0x7fc0);
    /// Largest finite value: (2 - 2^-7) * 2^127 ~= 3.3895e38.
    pub const MAX: Bf16 = Bf16(0x7f7f);
    /// Smallest positive normal: 2^-126.
    pub const MIN_POSITIVE: Bf16 = Bf16(0x0080);

    pub const fn from_bits(bits: u16) -> Self {
        Bf16(bits)
    }

    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Exact widening: bf16 is the top 16 bits of f32.
    pub fn to_f32(self) -> f32 {
        f32::from_bits((self.0 as u32) << 16)
    }

    /// Round-to-nearest-even narrowing. NaN inputs become quiet NaNs
    /// (sign preserved); values past [`Bf16::MAX`] round to infinity,
    /// exactly like the hardware conversion.
    pub fn from_f32(v: f32) -> Self {
        let bits = v.to_bits();
        if v.is_nan() {
            // Keep sign + exponent, force the quiet bit; never produce inf.
            return Bf16(((bits >> 16) as u16) | 0x0040);
        }
        // RNE: add 0x7fff plus the current LSB of the kept half, then
        // truncate. A tie (low half == 0x8000) carries only when the kept
        // LSB is 1, i.e. rounds to even.
        let rounding_bias = ((bits >> 16) & 1) + 0x7fff;
        Bf16(((bits.wrapping_add(rounding_bias)) >> 16) as u16)
    }

    pub fn is_nan(self) -> bool {
        (self.0 & 0x7fff) > 0x7f80
    }

    pub fn is_infinite(self) -> bool {
        (self.0 & 0x7fff) == 0x7f80
    }

    pub fn is_finite(self) -> bool {
        (self.0 & 0x7fff) < 0x7f80
    }
}

impl From<f32> for Bf16 {
    fn from(v: f32) -> Self {
        Bf16::from_f32(v)
    }
}

impl From<Bf16> for f32 {
    fn from(v: Bf16) -> Self {
        v.to_f32()
    }
}

impl fmt::Debug for Bf16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Bf16({} / {:#06x})", self.to_f32(), self.0)
    }
}

impl fmt::Display for Bf16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_f32())
    }
}


/// Vectorized f32 -> bf16-bits conversion. `QUIET_NAN` selects the
/// NaN semantics: `Bf16::from_f32` forces the quiet bit, while
/// `tensor::f32_to_bf16_bits` preserves the top 16 bits as-is.
pub(crate) fn convert_f32_to_bf16_bits<const QUIET_NAN: bool>(src: &[f32], out: &mut [u16]) {
    debug_assert_eq!(src.len(), out.len());
    let chunk = chunk_len(src.len(), 16, PAR_MIN_ELEMS);
    let run = |src: &[f32], out: &mut [u16]| {
        #[cfg(target_arch = "x86_64")]
        {
            // AVX512 path only where target_feature is stable
            // (rustc >= 1.89, see build.rs); AVX2 otherwise.
            #[cfg(morel_flow_avx512_stable)]
            if std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512f")
            {
                // SAFETY: features runtime-detected.
                unsafe { convert_f32_bf16_avx512::<QUIET_NAN>(src, out) };
                return;
            }
            if crate::cpu_simd::has_avx2_fma() {
                // SAFETY: avx2 runtime-detected.
                unsafe { convert_f32_bf16_avx2::<QUIET_NAN>(src, out) };
                return;
            }
        }
        for (o, &v) in out.iter_mut().zip(src) {
            *o = if QUIET_NAN {
                Bf16::from_f32(v).to_bits()
            } else {
                crate::tensor::f32_to_bf16_bits(v)
            };
        }
    };
    if chunk >= src.len() {
        run(src, out);
    } else {
        std::thread::scope(|scope| {
            for (sc, oc) in src.chunks(chunk).zip(out.chunks_mut(chunk)) {
                let run = &run;
                scope.spawn(move || run(sc, oc));
            }
        });
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn convert_f32_bf16_avx2<const QUIET_NAN: bool>(src: &[f32], out: &mut [u16]) {
    use std::arch::x86_64::*;
    // SAFETY: loads/stores bounded by the 8-wide loop guard; tail scalar.
    unsafe {
        let shuffle = _mm_setr_epi8(
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
        );
        let mut i = 0;
        while i + 8 <= src.len() {
            let bits = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            let bias = _mm256_add_epi32(
                _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1)),
                _mm256_set1_epi32(0x7fff),
            );
            let rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
            // NaN lanes: exponent all-ones and mantissa nonzero.
            let abs = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fff_ffff));
            let nan_mask = _mm256_cmpgt_epi32(abs, _mm256_set1_epi32(0x7f80_0000));
            let mut nan_val = _mm256_srli_epi32(bits, 16);
            if QUIET_NAN {
                nan_val = _mm256_or_si256(nan_val, _mm256_set1_epi32(0x40));
            }
            let result = _mm256_blendv_epi8(rounded, nan_val, nan_mask);
            let lo = _mm_shuffle_epi8(_mm256_castsi256_si128(result), shuffle);
            let hi = _mm_shuffle_epi8(_mm256_extracti128_si256(result, 1), shuffle);
            let packed = _mm_unpacklo_epi64(lo, hi);
            _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, packed);
            i += 8;
        }
        for j in i..src.len() {
            out[j] = if QUIET_NAN {
                Bf16::from_f32(src[j]).to_bits()
            } else {
                crate::tensor::f32_to_bf16_bits(src[j])
            };
        }
    }
}

#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn convert_f32_bf16_avx512<const QUIET_NAN: bool>(src: &[f32], out: &mut [u16]) {
    use std::arch::x86_64::*;
    // SAFETY: loads/stores bounded by the 16-wide loop guard; tail scalar.
    unsafe {
        let mut i = 0;
        while i + 16 <= src.len() {
            let bits = _mm512_loadu_si512(src.as_ptr().add(i) as *const _);
            let bias = _mm512_add_epi32(
                _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1)),
                _mm512_set1_epi32(0x7fff),
            );
            let rounded = _mm512_srli_epi32(_mm512_add_epi32(bits, bias), 16);
            let abs = _mm512_and_si512(bits, _mm512_set1_epi32(0x7fff_ffff));
            let nan_mask =
                _mm512_cmpgt_epi32_mask(abs, _mm512_set1_epi32(0x7f80_0000));
            let mut nan_val = _mm512_srli_epi32(bits, 16);
            if QUIET_NAN {
                nan_val = _mm512_or_si512(nan_val, _mm512_set1_epi32(0x40));
            }
            let result = _mm512_mask_blend_epi32(nan_mask, rounded, nan_val);
            // Pack low 16 bits of each lane via byte shuffles.
            let shuffle = _mm_setr_epi8(
                0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
            );
            for half in 0..2 {
                let v = if half == 0 {
                    _mm512_castsi512_si256(result)
                } else {
                    _mm256_castpd_si256(_mm512_extractf64x4_pd(
                        _mm512_castsi512_pd(result),
                        1,
                    ))
                };
                let lo = _mm_shuffle_epi8(_mm256_castsi256_si128(v), shuffle);
                let hi = _mm_shuffle_epi8(_mm256_extracti128_si256(v, 1), shuffle);
                let packed = _mm_unpacklo_epi64(lo, hi);
                _mm_storeu_si128(
                    out.as_mut_ptr().add(i + half * 8) as *mut __m128i,
                    packed,
                );
            }
            i += 16;
        }
        for j in i..src.len() {
            out[j] = if QUIET_NAN {
                Bf16::from_f32(src[j]).to_bits()
            } else {
                crate::tensor::f32_to_bf16_bits(src[j])
            };
        }
    }
}

/// Vectorized bf16-bits -> f32 conversion (exact widening).
pub(crate) fn convert_bf16_bits_to_f32(src: &[u16], out: &mut [f32]) {
    debug_assert_eq!(src.len(), out.len());
    let chunk = chunk_len(src.len(), 16, PAR_MIN_ELEMS);
    let run = |src: &[u16], out: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        {
            // AVX512 path only where target_feature is stable
            // (rustc >= 1.89, see build.rs); AVX2 otherwise.
            #[cfg(morel_flow_avx512_stable)]
            if std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512f")
            {
                // SAFETY: features runtime-detected.
                unsafe { convert_bf16_f32_avx512(src, out) };
                return;
            }
            if crate::cpu_simd::has_avx2_fma() {
                // SAFETY: avx2 runtime-detected.
                unsafe { convert_bf16_f32_avx2(src, out) };
                return;
            }
        }
        for (o, &v) in out.iter_mut().zip(src) {
            *o = f32::from_bits((v as u32) << 16);
        }
    };
    if chunk >= src.len() {
        run(src, out);
    } else {
        std::thread::scope(|scope| {
            for (sc, oc) in src.chunks(chunk).zip(out.chunks_mut(chunk)) {
                let run = &run;
                scope.spawn(move || run(sc, oc));
            }
        });
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn convert_bf16_f32_avx2(src: &[u16], out: &mut [f32]) {
    use std::arch::x86_64::*;
    // SAFETY: bounded by the 8-wide loop guard; tail scalar.
    unsafe {
        let mut i = 0;
        while i + 8 <= src.len() {
            let v = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
            let wide = _mm256_cvtepu16_epi32(v);
            let bits = _mm256_slli_epi32(wide, 16);
            _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_castsi256_ps(bits));
            i += 8;
        }
        for j in i..src.len() {
            out[j] = f32::from_bits((src[j] as u32) << 16);
        }
    }
}

#[cfg(all(target_arch = "x86_64", morel_flow_avx512_stable))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn convert_bf16_f32_avx512(src: &[u16], out: &mut [f32]) {
    use std::arch::x86_64::*;
    // SAFETY: bounded by the 16-wide loop guard; tail scalar.
    unsafe {
        let mut i = 0;
        while i + 16 <= src.len() {
            let v = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            let wide = _mm512_cvtepu16_epi32(v);
            let bits = _mm512_slli_epi32(wide, 16);
            _mm512_storeu_ps(out.as_mut_ptr().add(i), _mm512_castsi512_ps(bits));
            i += 16;
        }
        for j in i..src.len() {
            out[j] = f32::from_bits((src[j] as u32) << 16);
        }
    }
}

/// Convert a slice of f32 to bf16 (host-side helper for bench/tests).


pub fn from_f32_slice(src: &[f32]) -> Vec<Bf16> {
    let mut out = vec![Bf16::ZERO; src.len()];
    // SAFETY: Bf16 is #[repr(transparent)] over u16.
    let bits: &mut [u16] =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u16, out.len()) };
    convert_f32_to_bf16_bits::<true>(src, bits);
    out
}

/// Convert a slice of bf16 to f32 (host-side helper for bench/tests).


pub fn to_f32_slice(src: &[Bf16]) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    // SAFETY: Bf16 is #[repr(transparent)] over u16.
    let bits: &[u16] =
        unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u16, src.len()) };
    convert_bf16_bits_to_f32(bits, &mut out);
    out
}

fn check_rows(rows: usize, cols: usize) -> Result<usize> {
    if rows == 0 {
        return Err(Error::EmptyDimension { name: "rows" });
    }
    if cols == 0 {
        return Err(Error::EmptyDimension { name: "cols" });
    }
    Ok(rows * cols)
}

/// bf16 row-wise RMSNorm, f32 accumulation, bf16 output:
/// `out[i] = bf16( f32(x[i]) / sqrt(mean(f32(x_row)^2) + eps) * f32(w[i]) )`.
/// Mirrors `morel_flow_rms_norm_bf16` in kernels/hip.

pub fn rms_norm_bf16(
    x: &[Bf16],
    weight: &[Bf16],
    out: &mut [Bf16],
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let n = check_rows(rows, cols)?;
    check_len(n, x.len())?;
    check_len(n, out.len())?;
    check_len(cols, weight.len())?;
    check_eps(eps)?;
    let xf = to_f32_slice(x);
    let wf = to_f32_slice(weight);
    let mut outf = vec![0.0f32; n];
    crate::cpu::rms_norm(&xf, &wf, &mut outf, rows, cols, eps)?;
    let chunk = chunk_len(n, cols, PAR_MIN_ELEMS);
    if chunk >= n {
        for (o, &v) in out.iter_mut().zip(&outf) {
            *o = Bf16::from_f32(v);
        }
    } else {
        std::thread::scope(|scope| {
            for (oc, sc) in out.chunks_mut(chunk).zip(outf.chunks(chunk)) {
                scope.spawn(move || {
                    for (o, &v) in oc.iter_mut().zip(sc) {
                        *o = Bf16::from_f32(v);
                    }
                });
            }
        });
    }
    Ok(())
}

/// bf16 fused residual-add + RMSNorm. Semantics (matched by the HIP
/// kernel exactly): `s = f32(x[i]) + f32(residual[i])` in f32,
/// `residual[i] = bf16(s)` (rounded on store), the mean-square accumulates
/// the *pre-rounding* f32 `s`, and the normalize pass re-reads the rounded
/// bf16 residual.

pub fn fused_add_rms_norm_bf16(
    x: &[Bf16],
    residual: &mut [Bf16],
    weight: &[Bf16],
    out: &mut [Bf16],
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let n = check_rows(rows, cols)?;
    check_len(n, x.len())?;
    check_len(n, residual.len())?;
    check_len(n, out.len())?;
    check_len(cols, weight.len())?;
    check_eps(eps)?;
    let wf = to_f32_slice(weight);
    // Split residual/out by row blocks (disjoint chunks, no unsafe).
    let chunk_rows = chunk_len(n, cols, PAR_MIN_ELEMS) / cols;
    let run = |x: &[Bf16], residual: &mut [Bf16], out: &mut [Bf16]| {
        for ((xrow, rrow), orow) in x
            .chunks(cols)
            .zip(residual.chunks_mut(cols))
            .zip(out.chunks_mut(cols))
        {
            let mut acc = [0.0f32; 8];
            let mut i = 0;
            while i + 8 <= cols {
                for j in 0..8 {
                    let s = xrow[i + j].to_f32() + rrow[i + j].to_f32();
                    rrow[i + j] = Bf16::from_f32(s);
                    acc[j] = s.mul_add(s, acc[j]);
                }
                i += 8;
            }
            let mut sum_sq = ((acc[0] + acc[1]) + (acc[2] + acc[3]))
                + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
            while i < cols {
                let s = xrow[i].to_f32() + rrow[i].to_f32();
                rrow[i] = Bf16::from_f32(s);
                sum_sq = s.mul_add(s, sum_sq);
                i += 1;
            }
            let inv_rms = 1.0 / (sum_sq / cols as f32 + eps).sqrt();
            for j in 0..cols {
                orow[j] = Bf16::from_f32(rrow[j].to_f32() * inv_rms * wf[j]);
            }
        }
    };
    if chunk_rows >= rows {
        run(x, residual, out);
    } else {
        std::thread::scope(|scope| {
            for ((xc, rc), oc) in x
                .chunks(chunk_rows * cols)
                .zip(residual.chunks_mut(chunk_rows * cols))
                .zip(out.chunks_mut(chunk_rows * cols))
            {
                let run = &run;
                scope.spawn(move || run(xc, rc, oc));
            }
        });
    }
    Ok(())
}

/// bf16 SwiGLU: `out[i] = bf16( silu(f32(gate[i])) * f32(up[i]) )`.

pub fn silu_mul_bf16(gate: &[Bf16], up: &[Bf16], out: &mut [Bf16]) -> Result<()> {
    check_len(gate.len(), up.len())?;
    check_len(gate.len(), out.len())?;
    // Chunked: convert to f32, fast silu, convert back. Avoids
    // materializing full f32 copies of both operands.
    let chunk = chunk_len(out.len(), 8, PAR_MIN_ELEMS);
    let run = |gate: &[Bf16], up: &[Bf16], out: &mut [Bf16]| {
        let mut gf = vec![0.0f32; gate.len()];
        let mut uf = vec![0.0f32; up.len()];
        for (o, v) in gf.iter_mut().zip(gate) {
            *o = v.to_f32();
        }
        for (o, v) in uf.iter_mut().zip(up) {
            *o = v.to_f32();
        }
        let mut of = vec![0.0f32; out.len()];
        // silu via the same fast-exp path as cpu::silu_mul, but on
        // this thread's chunk only (no nested parallelism).
        for i in 0..gf.len() {
            of[i] = gf[i] * sigmoid_approx(gf[i]) * uf[i];
        }
        for (o, &v) in out.iter_mut().zip(&of) {
            *o = Bf16::from_f32(v);
        }
    };
    if chunk >= out.len() {
        run(gate, up, out);
    } else {
        std::thread::scope(|scope| {
            for ((gc, uc), oc) in gate
                .chunks(chunk)
                .zip(up.chunks(chunk))
                .zip(out.chunks_mut(chunk))
            {
                let run = &run;
                scope.spawn(move || run(gc, uc, oc));
            }
        });
    }
    Ok(())
}

/// bf16 GEMM with f32 accumulation and f32 output:
/// `out[m,n] = sum_k f32(a[m,k]) * f32(b[k,n])`, or with `trans_b`,
/// `b` is `[n,k]` (Linear weight layout) and `out = a @ b^T`.
/// `a` is `[m,k]`; `out` is `[m,n]`.

pub fn gemm_bf16(
    a: &[Bf16],
    b: &[Bf16],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    trans_b: bool,
) -> Result<()> {
    if m == 0 {
        return Err(Error::EmptyDimension { name: "m" });
    }
    if n == 0 {
        return Err(Error::EmptyDimension { name: "n" });
    }
    if k == 0 {
        return Err(Error::EmptyDimension { name: "k" });
    }
    check_len(m * k, a.len())?;
    check_len(k * n, b.len())?;
    check_len(m * n, out.len())?;
    // Packed SIMD GEMM with f32 accumulation. trans_b with
    // AVX512-BF16 uses dpbf16ps on the raw bf16 operands; otherwise
    // operands are converted to f32 once (A) / during B packing.
    crate::cpu_simd::gemm(a, b, out, m, n, k, false, trans_b);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_exact_for_representable() {
        for v in [0.0f32, 1.0, -1.0, 2.0, 0.5, -3.25, 256.0, 1e-30, 3.0e38] {
            let b = Bf16::from_f32(v);
            // These are all exactly representable in bf16 except 1e-30/3e38
            // mantissas; check the exactly-representable ones round-trip.
            if v == 1e-30 || v == 3.0e38 {
                continue;
            }
            assert_eq!(b.to_f32(), v, "v={v}");
            assert_eq!(Bf16::from_f32(b.to_f32()), b);
        }
        assert_eq!(Bf16::ONE.to_bits(), 0x3f80);
        assert_eq!(Bf16::from_f32(-0.0), Bf16::NEG_ZERO);
        assert_eq!(Bf16::from_f32(f32::INFINITY), Bf16::INFINITY);
        assert_eq!(Bf16::from_f32(f32::NEG_INFINITY), Bf16::NEG_INFINITY);
        assert!(Bf16::from_f32(f32::NAN).is_nan());
        assert!(Bf16::NAN.is_nan() && !Bf16::INFINITY.is_nan());
        assert!(Bf16::MAX.is_finite() && Bf16::INFINITY.is_infinite());
    }

    #[test]
    fn round_to_nearest_even() {
        // bf16 ulp at 1.0 is 2^-7 = 0.0078125; halfway points are at
        // 1 + 2^-8 and 1 + 3*2^-8.
        // Tie between 1.0 (even mantissa) and 1.0078125 (odd) -> 1.0.
        assert_eq!(Bf16::from_f32(1.00390625).to_f32(), 1.0);
        // Tie between 1.0078125 (odd) and 1.015625 (even) -> 1.015625.
        assert_eq!(Bf16::from_f32(1.01171875).to_f32(), 1.015625);
        // Just above the first tie -> rounds up.
        assert_eq!(Bf16::from_f32(1.0039064).to_f32(), 1.0078125);
        // Just below -> rounds down.
        assert_eq!(Bf16::from_f32(1.0039061).to_f32(), 1.0);
        // Overflow past MAX rounds to infinity (RNE), not saturate.
        assert_eq!(Bf16::from_f32(3.4e38), Bf16::INFINITY);
        // Tiny values flush toward zero (bf16 subnormals exist but f32
        // values below half the smallest bf16 subnormal round to 0).
        assert_eq!(Bf16::from_f32(1e-45), Bf16::ZERO);
    }

    #[test]
    fn rms_norm_bf16_known_values() {
        // Same numbers as the f32 test: row [3,4], w [1,2], eps 0 ->
        // [0.84853, 2.26274] before bf16 rounding of the output.
        let x = from_f32_slice(&[3.0, 4.0]);
        let w = from_f32_slice(&[1.0, 2.0]);
        let mut out = [Bf16::ZERO; 2];
        rms_norm_bf16(&x, &w, &mut out, 1, 2, 0.0).unwrap();
        let got = to_f32_slice(&out);
        assert!((got[0] - 0.84853).abs() < 0.01, "{got:?}");
        assert!((got[1] - 2.26274).abs() < 0.02, "{got:?}");
        assert!(rms_norm_bf16(&x, &w, &mut out, 0, 2, 0.0).is_err());
    }

    #[test]
    fn fused_add_rms_norm_bf16_updates_residual() {
        let x = from_f32_slice(&[1.0, 1.0]);
        let mut residual = from_f32_slice(&[2.0, 3.0]);
        let w = from_f32_slice(&[1.0, 1.0]);
        let mut out = [Bf16::ZERO; 2];
        fused_add_rms_norm_bf16(&x, &mut residual, &w, &mut out, 1, 2, 0.0).unwrap();
        assert_eq!(to_f32_slice(&residual), vec![3.0, 4.0]);
        let got = to_f32_slice(&out);
        assert!((got[0] - 0.84853).abs() < 0.01, "{got:?}");
        assert!((got[1] - 1.13137).abs() < 0.01, "{got:?}");
    }

    #[test]
    fn silu_mul_bf16_known_values() {
        let gate = from_f32_slice(&[0.0, 1.0]);
        let up = from_f32_slice(&[5.0, 2.0]);
        let mut out = [Bf16::ZERO; 2];
        silu_mul_bf16(&gate, &up, &mut out).unwrap();
        let got = to_f32_slice(&out);
        assert_eq!(got[0], 0.0);
        assert!((got[1] - 1.46212).abs() < 0.01, "{got:?}");
    }

    #[test]
    fn gemm_bf16_known_values() {
        // a [2,3] = [[1,2,3],[4,5,6]], b [3,2] = [[7,8],[9,10],[11,12]]
        // out = [[58,64],[139,154]]
        let a = from_f32_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = from_f32_slice(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        let mut out = [0.0f32; 4];
        gemm_bf16(&a, &b, &mut out, 2, 2, 3, false).unwrap();
        assert_eq!(out, [58.0, 64.0, 139.0, 154.0]);
        // trans_b: b stored [2,3] = [[7,9,11],[8,10,12]] gives same out.
        let bt = from_f32_slice(&[7.0, 9.0, 11.0, 8.0, 10.0, 12.0]);
        gemm_bf16(&a, &bt, &mut out, 2, 2, 3, true).unwrap();
        assert_eq!(out, [58.0, 64.0, 139.0, 154.0]);
    }
    #[test]
    fn conversion_and_gemm_odd_shapes() {
        // Vectorized conversion must match scalar Bf16::from_f32 on
        // random bit patterns, NaN/inf/ties included.
        let mut vals: Vec<f32> = vec![
            f32::NAN,
            f32::from_bits(0x7f80_0001), // signaling NaN
            f32::from_bits(0xffc0_0000), // negative quiet NaN
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.00390625,
            -0.0,
            3.4e38,
            1e-45,
        ];
        let mut state = 0x1234_5678u32;
        for _ in 0..100_003 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            vals.push(f32::from_bits(state));
        }
        let got = from_f32_slice(&vals);
        for (i, (&v, g)) in vals.iter().zip(&got).enumerate() {
            assert_eq!(*g, Bf16::from_f32(v), "idx {i} v={v:?}");
        }
        let back = to_f32_slice(&got);
        for (g, b) in got.iter().zip(&back) {
            assert_eq!(b.to_bits(), g.to_f32().to_bits());
        }
        // Odd-shape bf16 GEMM (both layouts) vs f32 reference.
        let (m, n, k) = (37, 53, 41);
        let af: Vec<f32> = (0..m * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0).collect();
        let bf: Vec<f32> = (0..k * n).map(|i| ((i * 53 % 103) as f32 - 51.0) / 64.0).collect();
        let a = from_f32_slice(&af);
        let b = from_f32_slice(&bf);
        for trans_b in [false, true] {
            let mut out = vec![0.0f32; m * n];
            gemm_bf16(&a, &b, &mut out, m, n, k, trans_b).unwrap();
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        let bv = if trans_b {
                            b[j * k + kk]
                        } else {
                            b[kk * n + j]
                        };
                        acc += a[i * k + kk].to_f32() as f64 * bv.to_f32() as f64;
                    }
                    assert!(
                        (out[i * n + j] as f64 - acc).abs() <= 1e-3 + 1e-4 * acc.abs(),
                        "trans_b={trans_b} {i},{j}: {} vs {acc}",
                        out[i * n + j]
                    );
                }
            }
        }
    }
}

