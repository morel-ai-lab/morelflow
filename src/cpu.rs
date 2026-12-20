//! CPU implementations: correctness oracle for the GPU kernels *and*
//! the optimized local path (packed SIMD GEMM, fast-exp elementwise,
//! std::thread parallelism via `crate::cpu_simd`).
//!
//! Every GPU kernel in `kernels/hip/` must match the function here on
//! the same inputs within the tolerance in `docs/BENCHMARK.md`.
//! Optimization reassociates f32 sums (blocked/partial accumulation)
//! and uses a polynomial exp (~1e-7 rel. error), so results differ
//! from a naive scalar evaluation by rounding-level amounts only.
//! Thread count: `MOREL_FLOW_THREADS` env override, else
//! `available_parallelism`; small inputs stay single-threaded.

use crate::cpu_simd::{
    chunk_len, dot, exp_approx, has_avx2_fma, par_chunks_mut, par_rows, row_max, row_sum,
    sigmoid_approx, sum_sq, tanh_approx, threads, PAR_MIN_ELEMS,
};
use crate::error::{check_eps, check_len, Error, Result};

/// Parallel zip over two inputs and one output (disjoint chunks).
fn par3<F: Fn(&[f32], &[f32], &mut [f32]) + Sync>(a: &[f32], b: &[f32], out: &mut [f32], f: F) {
    let chunk = chunk_len(out.len(), 8, PAR_MIN_ELEMS);
    if chunk >= out.len() {
        f(a, b, out);
        return;
    }
    std::thread::scope(|scope| {
        for ((ac, bc), oc) in a
            .chunks(chunk)
            .zip(b.chunks(chunk))
            .zip(out.chunks_mut(chunk))
        {
            let f = &f;
            scope.spawn(move || f(ac, bc, oc));
        }
    });
}

/// Parallel zip over one input and one output.
fn par2<F: Fn(&[f32], &mut [f32]) + Sync>(a: &[f32], out: &mut [f32], f: F) {
    let chunk = chunk_len(out.len(), 8, PAR_MIN_ELEMS);
    if chunk >= out.len() {
        f(a, out);
        return;
    }
    std::thread::scope(|scope| {
        for (ac, oc) in a.chunks(chunk).zip(out.chunks_mut(chunk)) {
            let f = &f;
            scope.spawn(move || f(ac, oc));
        }
    });
}

// bf16 type + bf16 CPU reference ops live in src/bf16.rs; re-exported here
// so `cpu::bf16::Bf16` and `crate::bf16::Bf16` are the same type.
pub use crate::bf16;

pub use bf16::{
    fused_add_rms_norm_bf16, gemm_bf16, rms_norm_bf16, silu_mul_bf16, Bf16,
};

fn check_rows(rows: usize, cols: usize) -> Result<usize> {
    if rows == 0 {
        return Err(Error::EmptyDimension { name: "rows" });
    }
    if cols == 0 {
        return Err(Error::EmptyDimension { name: "cols" });
    }
    Ok(rows * cols)
}

/// Row-wise RMSNorm: `out[i] = x[i] / sqrt(mean(x_row^2) + eps) * weight[i]`.
///
/// `x` and `out` are `rows * cols` row-major; `weight` is `cols`.
/// Accumulation is f32, matching the HIP kernel.

#[inline(always)]
fn rms_norm_row(x: &[f32], weight: &[f32], out: &mut [f32], eps: f32) {
    let inv_rms = 1.0 / (sum_sq(x) / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm_row_avx2(x: &[f32], weight: &[f32], out: &mut [f32], eps: f32) {
    rms_norm_row(x, weight, out, eps)
}

pub fn rms_norm(
    x: &[f32],
    weight: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let n = check_rows(rows, cols)?;
    check_len(n, x.len())?;
    check_len(n, out.len())?;
    check_len(cols, weight.len())?;
    check_eps(eps)?;
    let avx2 = has_avx2_fma();
    par_rows(out, rows, cols, |block, first_row| {
        for (r, orow) in block.chunks_mut(cols).enumerate() {
            let row = &x[(first_row + r) * cols..(first_row + r + 1) * cols];
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: avx2+fma runtime-detected above.
                unsafe { rms_norm_row_avx2(row, weight, orow, eps) };
                continue;
            }
            let _ = avx2;
            rms_norm_row(row, weight, orow, eps);
        }
    });
    Ok(())
}

/// Fused residual-add + RMSNorm, the transformer block boundary:
/// `residual[i] += x[i]`, then `out = rms_norm(residual) * weight`.
///
/// This is one kernel on GPU (one pass over memory instead of two), which is
/// exactly where hand-written fusion beats a framework's op-by-op dispatch.

pub fn fused_add_rms_norm(
    x: &[f32],
    residual: &mut [f32],
    weight: &[f32],
    out: &mut [f32],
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

    // One pass per row: residual += x while accumulating sum of
    // squares, then scale. Parallel over row blocks; residual and out
    // are split with the same chunking (disjoint, no unsafe).
    let chunk_rows = chunk_len(n, cols, PAR_MIN_ELEMS) / cols;
    let avx2 = has_avx2_fma();
    let run = |x: &[f32], residual: &mut [f32], out: &mut [f32]| {
        for ((xrow, rrow), orow) in x
            .chunks(cols)
            .zip(residual.chunks_mut(cols))
            .zip(out.chunks_mut(cols))
        {
            #[inline(always)]
            fn row(xrow: &[f32], rrow: &mut [f32], orow: &mut [f32], weight: &[f32], eps: f32) {
                let mut acc = [0.0f32; 8];
                let mut i = 0;
                while i + 8 <= xrow.len() {
                    for j in 0..8 {
                        let s = rrow[i + j] + xrow[i + j];
                        rrow[i + j] = s;
                        acc[j] = s.mul_add(s, acc[j]);
                    }
                    i += 8;
                }
                let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3]))
                    + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
                while i < xrow.len() {
                    let s = rrow[i] + xrow[i];
                    rrow[i] = s;
                    sum = s.mul_add(s, sum);
                    i += 1;
                }
                let inv_rms = 1.0 / (sum / xrow.len() as f32 + eps).sqrt();
                for j in 0..xrow.len() {
                    orow[j] = rrow[j] * inv_rms * weight[j];
                }
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2,fma")]
            unsafe fn row_avx2(
                xrow: &[f32],
                rrow: &mut [f32],
                orow: &mut [f32],
                weight: &[f32],
                eps: f32,
            ) {
                row(xrow, rrow, orow, weight, eps)
            }
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: avx2+fma runtime-detected above.
                unsafe { row_avx2(xrow, rrow, orow, weight, eps) };
                continue;
            }
            let _ = avx2;
            row(xrow, rrow, orow, weight, eps);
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

/// SwiGLU activation: `out[i] = silu(gate[i]) * up[i]`, where
/// `silu(v) = v / (1 + exp(-v))`. Elementwise over `n` elements.

#[inline(always)]
fn silu_mul_slice(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for i in 0..gate.len() {
        let g = gate[i];
        out[i] = g * sigmoid_approx(g) * up[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_slice_avx2(gate: &[f32], up: &[f32], out: &mut [f32]) {
    silu_mul_slice(gate, up, out)
}

pub fn silu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<()> {
    check_len(gate.len(), up.len())?;
    check_len(gate.len(), out.len())?;
    let avx2 = has_avx2_fma();
    par3(gate, up, out, |g, u, o| {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: avx2+fma runtime-detected above.
            unsafe { silu_mul_slice_avx2(g, u, o) };
            return;
        }
        let _ = avx2;
        #[cfg(not(target_arch = "x86_64"))]
        silu_mul_slice(g, u, o);
        #[cfg(target_arch = "x86_64")]
        for i in 0..g.len() {
            // Scalar fallback: libm exp (exact-ish, no FMA needed).
            let v = g[i];
            o[i] = v / (1.0 + (-v).exp()) * u[i];
        }
    });
    Ok(())
}

/// Row-wise softmax with max subtraction. `x`/`out` are `rows * cols`.

#[inline(always)]
fn softmax_row(x: &[f32], out: &mut [f32]) {
    let max = row_max(x);
    for i in 0..x.len() {
        out[i] = exp_approx(x[i] - max);
    }
    let inv = 1.0 / row_sum(out);
    for v in out.iter_mut() {
        *v *= inv;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_row_avx2(x: &[f32], out: &mut [f32]) {
    softmax_row(x, out)
}

pub fn softmax_rows(
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    let n = check_rows(rows, cols)?;
    check_len(n, x.len())?;
    check_len(n, out.len())?;
    let avx2 = has_avx2_fma();
    par_rows(out, rows, cols, |block, first_row| {
        for (r, orow) in block.chunks_mut(cols).enumerate() {
            let row = &x[(first_row + r) * cols..(first_row + r + 1) * cols];
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: avx2+fma runtime-detected above.
                unsafe { softmax_row_avx2(row, orow) };
                continue;
            }
            let _ = avx2;
            #[cfg(not(target_arch = "x86_64"))]
            softmax_row(row, orow);
            #[cfg(target_arch = "x86_64")]
            {
                let max = row_max(row);
                let mut sum = 0.0f32;
                for i in 0..cols {
                    let e = (row[i] - max).exp();
                    orow[i] = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                for v in orow.iter_mut() {
                    *v *= inv;
                }
            }
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tol, "{x} vs {y}");
        }
    }

    #[test]
    fn rms_norm_known_values() {
        // Row [3, 4]: mean_sq = 12.5, inv_rms = 1/sqrt(12.5) ~= 0.28284
        let x = [3.0, 4.0];
        let w = [1.0, 2.0];
        let mut out = [0.0; 2];
        rms_norm(&x, &w, &mut out, 1, 2, 0.0).unwrap();
        approx(&out, &[0.84853, 2.26274], 1e-4);
    }

    #[test]
    fn rms_norm_rejects_bad_shape() {
        let x = [1.0, 2.0, 3.0];
        let w = [1.0, 1.0];
        let mut out = [0.0; 3];
        assert!(rms_norm(&x, &w, &mut out, 1, 2, 1e-6).is_err());
        assert!(rms_norm(&x, &w, &mut out, 0, 2, 1e-6).is_err());
        assert!(rms_norm(&x, &w, &mut out, 1, 2, -1.0).is_err());
    }

    #[test]
    fn fused_add_rms_norm_updates_residual() {
        let x = [1.0, 1.0];
        let mut residual = [2.0, 3.0];
        let w = [1.0, 1.0];
        let mut out = [0.0; 2];
        fused_add_rms_norm(&x, &mut residual, &w, &mut out, 1, 2, 0.0).unwrap();
        assert_eq!(residual, [3.0, 4.0]);
        approx(&out, &[0.84853, 1.13137], 1e-4);
    }

    #[test]
    fn silu_mul_known_values() {
        // silu(0) = 0; silu(1) ~= 0.73106
        let gate = [0.0, 1.0];
        let up = [5.0, 2.0];
        let mut out = [0.0; 2];
        silu_mul(&gate, &up, &mut out).unwrap();
        approx(&out, &[0.0, 1.46212], 1e-4);
    }

    #[test]
    fn softmax_rows_sums_to_one() {
        let x = [1.0, 2.0, 3.0, 1000.0, 1001.0, 1002.0];
        let mut out = [0.0; 6];
        softmax_rows(&x, &mut out, 2, 3).unwrap();
        for r in 0..2 {
            let s: f32 = out[r * 3..(r + 1) * 3].iter().sum();
            assert!((s - 1.0).abs() < 1e-6, "row {r} sum {s}");
        }
        // Shift-invariance: both rows identical despite the +999 offset.
        approx(&out[0..3], &out[3..6], 1e-6);
    }
}

// ---------------------------------------------------------------------------
// Operators added for the ROCm kernel set (GEMM / embedding / RoPE /
// elementwise / permute / causal attention / delta-rule recurrence).
// Each mirrors the HIP kernel of the same name in kernels/hip/.
// ---------------------------------------------------------------------------

fn check_dim(name: &'static str, v: usize) -> Result<()> {
    if v == 0 {
        Err(Error::EmptyDimension { name })
    } else {
        Ok(())
    }
}

/// Dense GEMM, f32 accumulation: `out[m,n] = sum_k a[m,k] * b[k,n]`, or
/// with `trans_b` the `b` operand is `[n,k]` (Linear weight layout,
/// `out = a @ b^T`). `a` is `[m,k]`, `out` is `[m,n]`, all row-major.
/// `trans_a` is intentionally not offered yet (no caller needs it).

pub fn gemm(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    trans_b: bool,
) -> Result<()> {
    check_dim("m", m)?;
    check_dim("n", n)?;
    check_dim("k", k)?;
    check_len(m * k, a.len())?;
    check_len(k * n, b.len())?;
    check_len(m * n, out.len())?;
    crate::cpu_simd::gemm(a, b, out, m, n, k, false, trans_b);
    Ok(())
}

/// Embedding lookup: `out[r,:] = table[ids[r],:]`.
/// `table` is `[vocab, dim]`, `ids` has `rows` entries, `out` is
/// `[rows, dim]`. An out-of-range id is an error here (the HIP kernel
/// assumes valid ids, like a raw gather; validate on host if unsure).

pub fn embedding(
    table: &[f32],
    ids: &[u32],
    out: &mut [f32],
    vocab: usize,
    dim: usize,
) -> Result<()> {
    check_dim("vocab", vocab)?;
    check_dim("dim", dim)?;
    check_len(vocab * dim, table.len())?;
    check_len(ids.len() * dim, out.len())?;
    for &id in ids {
        if id as usize >= vocab {
            return Err(Error::ShapeMismatch {
                expected: vocab,
                got: id as usize,
            });
        }
    }
    par_rows(out, ids.len(), dim, |block, first_row| {
        for (r, orow) in block.chunks_mut(dim).enumerate() {
            let id = ids[first_row + r] as usize;
            orow.copy_from_slice(&table[id * dim..(id + 1) * dim]);
        }
    });
    Ok(())
}

/// Rotary position embedding, in place, even/odd pairing — identical to
/// `TransformerBlock` in morel-bakeoff/model.py:
/// `freq_i = 10000^(-2i/head_dim)`, `ang = pos * freq_i`, and the pair
/// `(x[2i], x[2i+1])` rotates by `ang`:
/// `out[2i] = x[2i]*cos - x[2i+1]*sin`,
/// `out[2i+1] = x[2i]*sin + x[2i+1]*cos`.
///
/// Layout: `x` is `[rows, head_dim]` where rows flatten `[B, T, H]` in
/// that order (`row = ((b * seq_len) + t) * heads + h`), so the position
/// of a row is `pos_offset + (row / heads) % seq_len`. `pos_offset`
/// supports KV-cache decoding (rows = heads, seq_len = 1). `head_dim`
/// must be even. `rows` must be a multiple of `heads * seq_len` unless
/// `seq_len == 1` (decode step: every row is at `pos_offset`).

pub fn rope(
    x: &mut [f32],
    rows: usize,
    heads: usize,
    seq_len: usize,
    head_dim: usize,
    pos_offset: usize,
) -> Result<()> {
    check_dim("rows", rows)?;
    check_dim("heads", heads)?;
    check_dim("seq_len", seq_len)?;
    check_dim("head_dim", head_dim)?;
    if head_dim % 2 != 0 {
        return Err(Error::ShapeMismatch {
            expected: head_dim + 1,
            got: head_dim,
        });
    }
    if seq_len > 1 && rows % (heads * seq_len) != 0 {
        return Err(Error::ShapeMismatch {
            expected: heads * seq_len,
            got: rows,
        });
    }
    check_len(rows * head_dim, x.len())?;
    // Precompute cos/sin once per (position, pair) instead of
    // powf+sin_cos per row.
    let positions = if seq_len == 1 { 1 } else { seq_len };
    let pairs = head_dim / 2;
    let mut table = vec![0.0f32; positions * pairs * 2];
    for p in 0..positions {
        let pos = (pos_offset + p) as f32;
        for i in 0..pairs {
            let freq = 10000f32.powf(-((2 * i) as f32) / head_dim as f32);
            let (sin, cos) = (pos * freq).sin_cos();
            table[(p * pairs + i) * 2] = cos;
            table[(p * pairs + i) * 2 + 1] = sin;
        }
    }
    par_rows(x, rows, head_dim, |block, first_row| {
        for (r, row) in block.chunks_mut(head_dim).enumerate() {
            let p = if seq_len == 1 {
                0
            } else {
                ((first_row + r) / heads) % seq_len
            };
            let t = &table[p * pairs * 2..(p + 1) * pairs * 2];
            for i in 0..pairs {
                let (cos, sin) = (t[i * 2], t[i * 2 + 1]);
                let (x0, x1) = (row[2 * i], row[2 * i + 1]);
                row[2 * i] = x0 * cos - x1 * sin;
                row[2 * i + 1] = x0 * sin + x1 * cos;
            }
        }
    });
    Ok(())
}

/// Elementwise `out[i] = a[i] + b[i]`.

pub fn add(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
    check_len(a.len(), b.len())?;
    check_len(a.len(), out.len())?;
    par3(a, b, out, |a, b, o| {
        for i in 0..o.len() {
            o[i] = a[i] + b[i];
        }
    });
    Ok(())
}

/// Elementwise `out[i] = a[i] * b[i]`.

pub fn mul(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
    check_len(a.len(), b.len())?;
    check_len(a.len(), out.len())?;
    par3(a, b, out, |a, b, o| {
        for i in 0..o.len() {
            o[i] = a[i] * b[i];
        }
    });
    Ok(())
}

/// Elementwise `out[i] = tanh(x[i])`.

#[inline(always)]
fn tanh_slice(x: &[f32], out: &mut [f32]) {
    for i in 0..x.len() {
        out[i] = tanh_approx(x[i]);
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_slice_avx2(x: &[f32], out: &mut [f32]) {
    tanh_slice(x, out)
}
pub fn tanh(x: &[f32], out: &mut [f32]) -> Result<()> {
    check_len(x.len(), out.len())?;
    let avx2 = has_avx2_fma();
    par2(x, out, |x, o| {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: avx2+fma runtime-detected.
            unsafe { tanh_slice_avx2(x, o) };
            return;
        }
        let _ = avx2;
        #[cfg(not(target_arch = "x86_64"))]
        tanh_slice(x, o);
        #[cfg(target_arch = "x86_64")]
        for i in 0..x.len() {
            o[i] = x[i].tanh();
        }
    });
    Ok(())
}

/// Elementwise `out[i] = 1 / (1 + exp(-x[i]))`.

#[inline(always)]
fn sigmoid_slice(x: &[f32], out: &mut [f32]) {
    for i in 0..x.len() {
        out[i] = sigmoid_approx(x[i]);
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sigmoid_slice_avx2(x: &[f32], out: &mut [f32]) {
    sigmoid_slice(x, out)
}
pub fn sigmoid(x: &[f32], out: &mut [f32]) -> Result<()> {
    check_len(x.len(), out.len())?;
    let avx2 = has_avx2_fma();
    par2(x, out, |x, o| {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: avx2+fma runtime-detected.
            unsafe { sigmoid_slice_avx2(x, o) };
            return;
        }
        let _ = avx2;
        #[cfg(not(target_arch = "x86_64"))]
        sigmoid_slice(x, o);
        #[cfg(target_arch = "x86_64")]
        for i in 0..x.len() {
            o[i] = 1.0 / (1.0 + (-x[i]).exp());
        }
    });
    Ok(())
}

/// Generic strided copy / permute for ndim <= 4: `out` is contiguous
/// row-major with the given `shape`; element `(i0, i1, ...)` is read from
/// `x[i0*strides[0] + i1*strides[1] + ...]` (strides in elements).
/// Covers transpose/permute materialization, e.g. `[B,T,H,dh] ->
/// [B,H,T,dh]` with shape `[B,H,T,dh]` and strides
/// `[T*H*dh, dh, H*dh, 1]`.

pub fn permute_copy(
    x: &[f32],
    out: &mut [f32],
    shape: &[usize],
    strides: &[usize],
) -> Result<()> {
    if shape.is_empty() || shape.len() > 4 || shape.len() != strides.len() {
        return Err(Error::ShapeMismatch {
            expected: shape.len(),
            got: strides.len(),
        });
    }
    let total: usize = shape.iter().product();
    check_len(total, out.len())?;
    let max_off: usize = shape
        .iter()
        .zip(strides)
        .map(|(&s, &st)| if s == 0 { 0 } else { (s - 1) * st })
        .sum();
    if total > 0 && max_off >= x.len() {
        return Err(Error::ShapeMismatch {
            expected: x.len(),
            got: max_off + 1,
        });
    }
    if total == 0 {
        return Ok(());
    }
    // Odometer iteration (no div/mod per element), parallel over
    // flat chunks; each chunk unravels its start index once.
    let shape_v = shape.to_vec();
    let strides_v = strides.to_vec();
    par_chunks_mut(out, 1, PAR_MIN_ELEMS, |chunk, start| {
        let mut idx = vec![0usize; shape_v.len()];
        let mut rem = start;
        for d in (0..shape_v.len()).rev() {
            idx[d] = rem % shape_v[d];
            rem /= shape_v[d];
        }
        let mut src: usize = idx.iter().zip(&strides_v).map(|(i, s)| i * s).sum();
        for slot in chunk.iter_mut() {
            *slot = x[src];
            for d in (0..shape_v.len()).rev() {
                idx[d] += 1;
                src += strides_v[d];
                if idx[d] < shape_v[d] {
                    break;
                }
                idx[d] = 0;
                src -= shape_v[d] * strides_v[d];
            }
        }
    });
    Ok(())
}

/// Causal scaled-dot-product attention, naive two-pass softmax.
/// `q`, `k`, `v`, `out` are `[b, h, t, dh]` row-major; query position
/// `i` attends to keys `0..=i`; scores are multiplied by `scale`
/// (pass `1/sqrt(dh)` for the usual convention, or 1.0 to match the
/// delta-rule read). Mirrors the HIP kernel's math (which uses online
/// softmax; results agree to f32 rounding).
#[allow(clippy::too_many_arguments)]

#[allow(clippy::too_many_arguments)]
pub fn attention_causal(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    b: usize,
    h: usize,
    t: usize,
    dh: usize,
    scale: f32,
) -> Result<()> {
    check_dim("b", b)?;
    check_dim("h", h)?;
    check_dim("t", t)?;
    check_dim("dh", dh)?;
    let total = b * h * t * dh;
    check_len(total, q.len())?;
    check_len(total, k.len())?;
    check_len(total, v.len())?;
    check_len(total, out.len())?;

    #[inline(always)]
    fn bh_block(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &mut [f32],
        t: usize,
        dh: usize,
        scale: f32,
    ) {
        let mut scores = vec![0.0f32; t];
        for i in 0..t {
            let qrow = &q[i * dh..(i + 1) * dh];
            let mut row_max = f32::NEG_INFINITY;
            for j in 0..=i {
                let s = dot(qrow, &k[j * dh..(j + 1) * dh]) * scale;
                scores[j] = s;
                row_max = row_max.max(s);
            }
            let mut denom = 0.0f32;
            for s in scores[..=i].iter_mut() {
                *s = exp_approx(*s - row_max);
                denom += *s;
            }
            let inv = 1.0 / denom;
            let orow = &mut out[i * dh..(i + 1) * dh];
            orow.fill(0.0);
            for j in 0..=i {
                let w = scores[j] * inv;
                let vrow = &v[j * dh..(j + 1) * dh];
                for d in 0..dh {
                    orow[d] += w * vrow[d];
                }
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn bh_block_avx2(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &mut [f32],
        t: usize,
        dh: usize,
        scale: f32,
    ) {
        bh_block(q, k, v, out, t, dh, scale)
    }
    let avx2 = has_avx2_fma();
    par_rows(out, b * h, t * dh, |block, first_bh| {
        for (r, oblock) in block.chunks_mut(t * dh).enumerate() {
            let base = (first_bh + r) * t * dh;
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: avx2+fma runtime-detected.
                unsafe {
                    bh_block_avx2(
                        &q[base..base + t * dh],
                        &k[base..base + t * dh],
                        &v[base..base + t * dh],
                        oblock,
                        t,
                        dh,
                        scale,
                    )
                };
                continue;
            }
            let _ = avx2;
            bh_block(
                &q[base..base + t * dh],
                &k[base..base + t * dh],
                &v[base..base + t * dh],
                oblock,
                t,
                dh,
                scale,
            );
        }
    });
    Ok(())
}

/// One delta-rule (gated) state update for a single head, read-after-write.
/// This is the per-step recurrence that `_gdn_memory` in
/// morel-bakeoff/model.py evaluates chunkwise:
///
/// ```text
/// u = k / max(||k||, 1e-12)          (F.normalize semantics)
/// e = v - alpha * (S^T u)            (prediction error vs decayed state)
/// S = alpha * S + beta * u e^T       (decay + rank-1 delta write)
/// o = S^T q                          (read AFTER the write, qscale = 1)
/// ```
///
/// `state` is `[dh, dh]` row-major with `state[i*dh + j]`, `i` = key dim,
/// `j` = value dim (so `S^T u` has components `sum_i u[i] * S[i][j]`,
/// matching model.py's `ui @ S` / `qi @ S` row-vector form).
/// `q`/`k`/`v`/`out` are `[dh]`.
///
/// Equivalence to the chunkwise form: the chunkwise triangular solve
/// computes exactly this recurrence in exact arithmetic, except model.py
/// puts a `1.0001` fudge on the triangular diagonal (1.01 for `decayj`
/// archs), which shrinks each `e` by ~1e-4 relative, and clamps `alpha`
/// at `1e-6` inside its log. This recurrent form uses the raw `alpha`
/// and no fudge, so expect ~1e-4-relative differences vs chunkwise
/// outputs, growing mildly with sequence length.

pub fn delta_step(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: f32,
    beta: f32,
    out: &mut [f32],
    dh: usize,
) -> Result<()> {
    check_dim("dh", dh)?;
    check_len(dh * dh, state.len())?;
    check_len(dh, q.len())?;
    check_len(dh, k.len())?;
    check_len(dh, v.len())?;
    check_len(dh, out.len())?;
    let mut u = vec![0.0f32; dh];
    let mut e = vec![0.0f32; dh];
    delta_step_inner(state, q, k, v, alpha, beta, out, dh, &mut u, &mut e);
    Ok(())
}

/// Shared step math with caller-provided scratch (no allocation).
#[allow(clippy::too_many_arguments)]
fn delta_step_inner(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: f32,
    beta: f32,
    out: &mut [f32],
    dh: usize,
    u: &mut [f32],
    e: &mut [f32],
) {
    let denom = sum_sq(k).sqrt().max(1e-12);
    let inv = 1.0 / denom;
    for i in 0..dh {
        u[i] = k[i] * inv;
    }
    // e = v - alpha * (u @ S), ikj form (contiguous inner loop).
    e[..dh].copy_from_slice(&v[..dh]);
    for i in 0..dh {
        let coef = alpha * u[i];
        let srow = &state[i * dh..(i + 1) * dh];
        for j in 0..dh {
            e[j] -= coef * srow[j];
        }
    }
    // S = alpha * S + beta * u e^T
    for i in 0..dh {
        let coef = beta * u[i];
        let srow = &mut state[i * dh..(i + 1) * dh];
        for j in 0..dh {
            srow[j] = alpha * srow[j] + coef * e[j];
        }
    }
    // o = q @ S (read-after-write)
    out[..dh].fill(0.0);
    for i in 0..dh {
        let coef = q[i];
        let srow = &state[i * dh..(i + 1) * dh];
        for j in 0..dh {
            out[j] += coef * srow[j];
        }
    }
}

/// Whole-sequence delta-rule recurrence (see [`delta_step`] for the math).
///
/// `q`/`k`/`v`/`out` are `[b, h, t, dh]`; `alpha`/`beta` are `[b, h, t]`
/// (per head — model.py shares beta across heads, so expand it first).
/// `state` is `[b, h, dh, dh]`, read as the initial state and overwritten
/// with the final state, so chunked continuation is just passing the same
/// buffer again. Pass zeros for a fresh sequence. `dh <= 64` is the HIP
/// kernel's limit; the CPU reference accepts any dh.
#[allow(clippy::too_many_arguments)]

#[allow(clippy::too_many_arguments)]
pub fn delta_recurrent(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: &[f32],
    beta: &[f32],
    out: &mut [f32],
    state: &mut [f32],
    b: usize,
    h: usize,
    t: usize,
    dh: usize,
) -> Result<()> {
    check_dim("b", b)?;
    check_dim("h", h)?;
    check_dim("t", t)?;
    check_dim("dh", dh)?;
    let total = b * h * t * dh;
    check_len(total, q.len())?;
    check_len(total, k.len())?;
    check_len(total, v.len())?;
    check_len(total, out.len())?;
    check_len(b * h * t, alpha.len())?;
    check_len(b * h * t, beta.len())?;
    check_len(b * h * dh * dh, state.len())?;

    // Parallel over (b,h): state/out split into disjoint per-head
    // chunks. The t recurrence itself is sequential per head.
    let bh_total = b * h;
    let chunk_bh = chunk_len(total, t * dh, PAR_MIN_ELEMS) / (t * dh);
    let run = |out: &mut [f32], state: &mut [f32], first_bh: usize| {
        let mut u = vec![0.0f32; dh];
        let mut e = vec![0.0f32; dh];
        for (r, (oblock, sblock)) in out
            .chunks_mut(t * dh)
            .zip(state.chunks_mut(dh * dh))
            .enumerate()
        {
            let bh = first_bh + r;
            for step in 0..t {
                let vec_off = (bh * t + step) * dh;
                delta_step_inner(
                    sblock,
                    &q[vec_off..vec_off + dh],
                    &k[vec_off..vec_off + dh],
                    &v[vec_off..vec_off + dh],
                    alpha[bh * t + step],
                    beta[bh * t + step],
                    &mut oblock[step * dh..(step + 1) * dh],
                    dh,
                    &mut u,
                    &mut e,
                );
            }
        }
    };
    if chunk_bh >= bh_total {
        run(out, state, 0);
    } else {
        std::thread::scope(|scope| {
            for (idx, (oc, sc)) in out
                .chunks_mut(chunk_bh * t * dh)
                .zip(state.chunks_mut(chunk_bh * dh * dh))
                .enumerate()
            {
                let run = &run;
                scope.spawn(move || run(oc, sc, idx * chunk_bh));
            }
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests_ext {
    use super::*;

    fn approx(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tol, "{x} vs {y}");
        }
    }

    #[test]
    fn gemm_known_values_and_trans_b() {
        // a [2,3] [[1,2,3],[4,5,6]] @ b [3,2] [[7,8],[9,10],[11,12]]
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut out = [0.0; 4];
        gemm(&a, &b, &mut out, 2, 2, 3, false).unwrap();
        assert_eq!(out, [58.0, 64.0, 139.0, 154.0]);
        let bt = [7.0, 9.0, 11.0, 8.0, 10.0, 12.0]; // b^T as [2,3]
        gemm(&a, &bt, &mut out, 2, 2, 3, true).unwrap();
        assert_eq!(out, [58.0, 64.0, 139.0, 154.0]);
        assert!(gemm(&a, &b, &mut out, 2, 2, 0, false).is_err());
        assert!(gemm(&a, &b, &mut out, 3, 2, 3, false).is_err());
    }

    #[test]
    fn embedding_known_values() {
        let table = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // vocab 3, dim 2
        let ids = [2u32, 0, 2];
        let mut out = [0.0; 6];
        embedding(&table, &ids, &mut out, 3, 2).unwrap();
        assert_eq!(out, [5.0, 6.0, 1.0, 2.0, 5.0, 6.0]);
        assert!(embedding(&table, &[3u32], &mut [0.0; 2], 3, 2).is_err());
    }

    #[test]
    fn rope_known_values() {
        // pos 0 is identity.
        let mut x = [1.0, 2.0, 3.0, 4.0];
        rope(&mut x, 1, 1, 1, 4, 0).unwrap();
        assert_eq!(x, [1.0, 2.0, 3.0, 4.0]);
        // dh=2, pos=1: freq = 10000^0 = 1, angle = 1 rad.
        // [1,0] -> [cos1, sin1].
        let mut x = [1.0, 0.0];
        rope(&mut x, 1, 1, 1, 2, 1).unwrap();
        approx(&x, &[1.0f32.cos(), 1.0f32.sin()], 1e-6);
        // dh=4, pos=1: pair0 angle 1, pair1 freq 10000^-0.5 = 0.01.
        let mut x = [1.0, 0.0, 1.0, 0.0];
        rope(&mut x, 1, 1, 1, 4, 1).unwrap();
        approx(
            &x,
            &[
                1.0f32.cos(),
                1.0f32.sin(),
                0.01f32.cos(),
                0.01f32.sin(),
            ],
            1e-6,
        );
        // Sequence layout [T=2,H=1,dh=2]: row0 pos0 identity, row1 pos1.
        let mut x = [1.0, 0.0, 1.0, 0.0];
        rope(&mut x, 2, 1, 2, 2, 0).unwrap();
        approx(&x, &[1.0, 0.0, 1.0f32.cos(), 1.0f32.sin()], 1e-6);
        // Rotation preserves norm; odd dh rejected.
        let mut x = [3.0, 4.0];
        rope(&mut x, 1, 1, 1, 2, 7).unwrap();
        assert!((x[0] * x[0] + x[1] * x[1] - 25.0).abs() < 1e-5);
        assert!(rope(&mut [1.0, 2.0, 3.0], 1, 1, 1, 3, 0).is_err());
    }

    #[test]
    fn elementwise_known_values() {
        let a = [1.0, -2.0];
        let b = [3.0, 4.0];
        let mut out = [0.0; 2];
        add(&a, &b, &mut out).unwrap();
        assert_eq!(out, [4.0, 2.0]);
        mul(&a, &b, &mut out).unwrap();
        assert_eq!(out, [3.0, -8.0]);
        tanh(&[0.0, 20.0], &mut out).unwrap();
        approx(&out, &[0.0, 1.0], 1e-6);
        sigmoid(&[0.0, 20.0], &mut out).unwrap();
        approx(&out, &[0.5, 1.0], 1e-6);
        assert!(add(&a, &b, &mut [0.0; 1]).is_err());
    }

    #[test]
    fn permute_copy_transpose_and_4d() {
        // x [2,3] [[1,2,3],[4,5,6]] -> transpose [3,2]
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut out = [0.0; 6];
        permute_copy(&x, &mut out, &[3, 2], &[1, 3]).unwrap();
        assert_eq!(out, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        // [B=1,T=2,H=2,dh=1] -> [B,H,T,dh]: shape [1,2,2,1],
        // strides [4, 1, 2, 1]; x = [t0h0, t0h1, t1h0, t1h1] = [1,2,3,4]
        // out = [h0t0, h0t1, h1t0, h1t1] = [1,3,2,4]
        let x = [1.0, 2.0, 3.0, 4.0];
        let mut out = [0.0; 4];
        permute_copy(&x, &mut out, &[1, 2, 2, 1], &[4, 1, 2, 1]).unwrap();
        assert_eq!(out, [1.0, 3.0, 2.0, 4.0]);
        assert!(permute_copy(&x, &mut out, &[5], &[1]).is_err());
        assert!(permute_copy(&x, &mut out, &[1, 1, 1, 1, 1], &[1, 1, 1, 1, 1]).is_err());
    }

    #[test]
    fn attention_causal_known_values() {
        // t=1: output is v regardless of q/k/scale.
        let q = [5.0, -1.0];
        let k = [2.0, 3.0];
        let v = [7.0, 8.0];
        let mut out = [0.0; 2];
        attention_causal(&q, &k, &v, &mut out, 1, 1, 1, 2, 0.5).unwrap();
        approx(&out, &[7.0, 8.0], 1e-6);
        // q=k=0 => uniform over causal prefix: out0=v0, out1=(v0+v1)/2.
        let q = [0.0; 4];
        let k = [0.0; 4];
        let v = [1.0, 3.0, 5.0, 7.0]; // t=2, dh=2
        let mut out = [0.0; 4];
        attention_causal(&q, &k, &v, &mut out, 1, 1, 2, 2, 1.0).unwrap();
        approx(&out, &[1.0, 3.0, 3.0, 5.0], 1e-6);
        // Causality: changing v[1] must not change out[0].
        let v2 = [1.0, 3.0, 100.0, 100.0];
        let mut out2 = [0.0; 4];
        attention_causal(&q, &k, &v2, &mut out2, 1, 1, 2, 2, 1.0).unwrap();
        approx(&out2[0..2], &[1.0, 3.0], 1e-6);
    }

    #[test]
    fn delta_step_known_values() {
        // dh=2, S=0, k=[3,4] -> u=[0.6,0.8], v=[1,2], alpha=0.5, beta=1
        // e = v, S = u e^T = [[0.6,1.2],[0.8,1.6]], q=[1,0] -> o = row0.
        let mut state = [0.0; 4];
        let mut out = [0.0; 2];
        delta_step(
            &mut state,
            &[1.0, 0.0],
            &[3.0, 4.0],
            &[1.0, 2.0],
            0.5,
            1.0,
            &mut out,
            2,
        )
        .unwrap();
        approx(&state, &[0.6, 1.2, 0.8, 1.6], 1e-6);
        approx(&out, &[0.6, 1.2], 1e-6);
        // Step 2: alpha=1, beta=1, k=[1,0] -> u=[1,0], v=[0,0].
        // S^T u = row0 = [0.6,1.2], e = [-0.6,-1.2], row0 erased to 0.
        // q=[0,1] -> o = row1 = [0.8,1.6].
        delta_step(
            &mut state,
            &[0.0, 1.0],
            &[1.0, 0.0],
            &[0.0, 0.0],
            1.0,
            1.0,
            &mut out,
            2,
        )
        .unwrap();
        approx(&state, &[0.0, 0.0, 0.8, 1.6], 1e-6);
        approx(&out, &[0.8, 1.6], 1e-6);
        // alpha=0 wipes history: S = beta * u e^T with e = v.
        delta_step(
            &mut state,
            &[1.0, 0.0],
            &[0.0, 2.0],
            &[4.0, 6.0],
            0.0,
            0.5,
            &mut out,
            2,
        )
        .unwrap();
        // u=[0,1], S = 0.5 * [[0,0],[4,6]] = [[0,0],[2,3]], o = row0 = 0.
        approx(&state, &[0.0, 0.0, 2.0, 3.0], 1e-6);
        approx(&out, &[0.0, 0.0], 1e-6);
        // k=0 -> u=0, no write, o = alpha * S^T q.
        delta_step(
            &mut state,
            &[0.0, 1.0],
            &[0.0, 0.0],
            &[9.0, 9.0],
            0.5,
            1.0,
            &mut out,
            2,
        )
        .unwrap();
        approx(&state, &[0.0, 0.0, 1.0, 1.5], 1e-6);
        approx(&out, &[1.0, 1.5], 1e-6);
    }

    #[test]
    fn delta_recurrent_matches_steps_and_state_continuation() {
        // b=1,h=1,t=3,dh=2 random-ish fixed inputs; recurrent == manual
        // steps, and splitting t=3 into 2+1 via state gives same output.
        let q = [0.3, -0.7, 1.1, 0.2, -0.4, 0.9];
        let k = [1.0, 0.5, -0.2, 1.3, 0.8, -0.6];
        let v = [0.1, 2.0, -1.0, 0.4, 0.7, -0.3];
        let alpha = [0.9, 0.5, 0.99];
        let beta = [0.8, 1.0, 0.3];
        let mut out = [0.0; 6];
        let mut state = [0.0; 4];
        delta_recurrent(&q, &k, &v, &alpha, &beta, &mut out, &mut state, 1, 1, 3, 2)
            .unwrap();

        let mut state2 = [0.0; 4];
        let mut out2 = [0.0; 6];
        for step in 0..3 {
            let mut o = [0.0; 2];
            delta_step(
                &mut state2,
                &q[step * 2..step * 2 + 2],
                &k[step * 2..step * 2 + 2],
                &v[step * 2..step * 2 + 2],
                alpha[step],
                beta[step],
                &mut o,
                2,
            )
            .unwrap();
            out2[step * 2..step * 2 + 2].copy_from_slice(&o);
        }
        approx(&out, &out2, 1e-6);
        approx(&state, &state2, 1e-6);

        // Continuation: first 2 steps, then last step with carried state.
        let mut out3 = [0.0; 6];
        let mut state3 = [0.0; 4];
        delta_recurrent(
            &q[..4],
            &k[..4],
            &v[..4],
            &alpha[..2],
            &beta[..2],
            &mut out3[..4],
            &mut state3,
            1,
            1,
            2,
            2,
        )
        .unwrap();
        delta_recurrent(
            &q[4..],
            &k[4..],
            &v[4..],
            &alpha[2..],
            &beta[2..],
            &mut out3[4..],
            &mut state3,
            1,
            1,
            1,
            2,
        )
        .unwrap();
        approx(&out3, &out, 1e-6);
        approx(&state3, &state, 1e-6);
    }
}

// ---------------------------------------------------------------------------
// Framework-op + backward references (persistent device buffer round).
// Each function mirrors the HIP kernel of the same name in
// kernels/hip/morel_flow_kernels.hip and is its correctness oracle.
// Op codes match the MOREL_BIN_*/MOREL_UN_* defines in the kernel
// header exactly (asserted in tests below).
// ---------------------------------------------------------------------------

pub const BIN_ADD: u32 = 0;
pub const BIN_SUB: u32 = 1;
pub const BIN_MUL: u32 = 2;
pub const BIN_DIV: u32 = 3;

pub const UN_ADD_SCALAR: u32 = 0;
pub const UN_SUB_SCALAR: u32 = 1;
pub const UN_MUL_SCALAR: u32 = 2;
pub const UN_DIV_SCALAR: u32 = 3;
pub const UN_POW_SCALAR: u32 = 4;
pub const UN_NEG: u32 = 5;
pub const UN_ABS: u32 = 6;
pub const UN_TANH: u32 = 7;
pub const UN_SIGMOID: u32 = 8;
pub const UN_SILU: u32 = 9;
pub const UN_RELU: u32 = 10;
pub const UN_GELU: u32 = 11;
pub const UN_EXP: u32 = 12;
pub const UN_LOG: u32 = 13;
pub const UN_SQRT: u32 = 14;
pub const UN_RSQRT: u32 = 15;
pub const UN_CLAMP: u32 = 16;
pub const UN_BF16_ROUND: u32 = 17;
/// y = param3 + param2 * sigmoid(x + param) (fused gate transform).
pub const UN_SIGMOID_AFFINE: u32 = 18;


fn unravel(mut flat: usize, shape: &[usize]) -> Vec<usize> {
    let mut idx = vec![0usize; shape.len()];
    for i in (0..shape.len()).rev() {
        idx[i] = flat % shape[i];
        flat /= shape[i];
    }
    idx
}

/// Broadcast binary op: `out_shape` is the broadcast result shape,
/// `a_strides`/`b_strides` are aligned to it (0 = broadcast dim).
/// Mirrors `morel_flow_broadcast_binary_f32`.

/// How an operand maps onto the broadcast output (fast-path kinds).
#[derive(Clone, Copy, PartialEq)]
enum Bcast {
    Contig,
    /// Same last-dim row repeated: strides [0,...,0,1].
    RowBcast,
    Scalar,
    Generic,
}

fn bcast_kind(strides: &[usize], out_shape: &[usize]) -> Bcast {
    let nd = out_shape.len();
    let mut contig = true;
    let mut expect = 1usize;
    for d in (0..nd).rev() {
        if out_shape[d] > 1 && strides[d] != expect {
            contig = false;
        }
        expect *= out_shape[d];
    }
    if contig {
        return Bcast::Contig;
    }
    if strides.iter().all(|&s| s == 0) {
        return Bcast::Scalar;
    }
    if nd >= 1
        && strides[nd - 1] == 1
        && strides[..nd - 1].iter().all(|&s| s == 0)
    {
        return Bcast::RowBcast;
    }
    Bcast::Generic
}

pub fn broadcast_binary(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    out_shape: &[usize],
    a_strides: &[usize],
    b_strides: &[usize],
    op: u32,
) -> Result<()> {
    let total: usize = out_shape.iter().product();
    check_len(total, out.len())?;
    assert_eq!(a_strides.len(), out_shape.len());
    assert_eq!(b_strides.len(), out_shape.len());
    if total == 0 {
        return Ok(());
    }
    let cols = *out_shape.last().unwrap_or(&1);
    let ka = bcast_kind(a_strides, out_shape);
    let kb = bcast_kind(b_strides, out_shape);
    // Value of an operand at flat output index (fast kinds only).
    #[inline(always)]
    fn val(kind: Bcast, data: &[f32], flat: usize, cols: usize) -> f32 {
        match kind {
            Bcast::Contig => data[flat],
            Bcast::RowBcast => data[flat % cols],
            Bcast::Scalar => data[0],
            Bcast::Generic => unreachable!(),
        }
    }
    let run = |out: &mut [f32], f: &(dyn Fn(f32, f32) -> f32 + Sync)| {
        if ka != Bcast::Generic && kb != Bcast::Generic {
            par_chunks_mut(out, 1, PAR_MIN_ELEMS, |chunk, start| {
                for (i, slot) in chunk.iter_mut().enumerate() {
                    let flat = start + i;
                    *slot = f(val(ka, a, flat, cols), val(kb, b, flat, cols));
                }
            });
        } else {
            // Generic odometer over both operands, parallel chunks.
            let shape_v = out_shape.to_vec();
            let (as_v, bs_v) = (a_strides.to_vec(), b_strides.to_vec());
            par_chunks_mut(out, 1, PAR_MIN_ELEMS, |chunk, start| {
                let mut idx = vec![0usize; shape_v.len()];
                let mut rem = start;
                for d in (0..shape_v.len()).rev() {
                    idx[d] = rem % shape_v[d];
                    rem /= shape_v[d];
                }
                let mut ao: usize = idx.iter().zip(&as_v).map(|(i, s)| i * s).sum();
                let mut bo: usize = idx.iter().zip(&bs_v).map(|(i, s)| i * s).sum();
                for slot in chunk.iter_mut() {
                    *slot = f(a[ao], b[bo]);
                    for d in (0..shape_v.len()).rev() {
                        idx[d] += 1;
                        ao += as_v[d];
                        bo += bs_v[d];
                        if idx[d] < shape_v[d] {
                            break;
                        }
                        idx[d] = 0;
                        ao -= shape_v[d] * as_v[d];
                        bo -= shape_v[d] * bs_v[d];
                    }
                }
            });
        }
    };
    match op {
        BIN_ADD => run(out, &|x, y| x + y),
        BIN_SUB => run(out, &|x, y| x - y),
        BIN_MUL => run(out, &|x, y| x * y),
        BIN_DIV => run(out, &|x, y| x / y),
        _ => panic!("cpu::broadcast_binary: unknown op code {op}"),
    }
    Ok(())
}


/// Expand `data` of `shape` to `out_shape` by broadcasting into `out`
/// (aligned strides: 0 on broadcast/missing dims). Fast paths for
/// row-repeat and scalar; generic odometer otherwise.
pub fn broadcast_to(data: &[f32], shape: &[usize], out_shape: &[usize], out: &mut [f32]) {
    let total: usize = out_shape.iter().product();
    debug_assert_eq!(total, out.len());
    if shape == out_shape {
        out.copy_from_slice(data);
        return;
    }
    if data.len() == 1 {
        out.fill(data[0]);
        return;
    }
    let offset = out_shape.len() - shape.len();
    let mut strides = vec![0usize; out_shape.len()];
    let mut expect = 1usize;
    for d in (0..shape.len()).rev() {
        if shape[d] > 1 {
            strides[offset + d] = expect;
        }
        expect *= shape[d];
    }
    let kind = bcast_kind(&strides, out_shape);
    if kind == Bcast::RowBcast {
        let cols = *out_shape.last().unwrap();
        par_rows(out, total / cols, cols, |block, _| {
            for orow in block.chunks_mut(cols) {
                orow.copy_from_slice(&data[..cols]);
            }
        });
        return;
    }
    if kind == Bcast::Contig {
        out.copy_from_slice(&data[..total]);
        return;
    }
    let shape_v = out_shape.to_vec();
    par_chunks_mut(out, 1, PAR_MIN_ELEMS, |chunk, start| {
        let mut idx = vec![0usize; shape_v.len()];
        let mut rem = start;
        for d in (0..shape_v.len()).rev() {
            idx[d] = rem % shape_v[d];
            rem /= shape_v[d];
        }
        let mut src: usize = idx.iter().zip(&strides).map(|(i, s)| i * s).sum();
        for slot in chunk.iter_mut() {
            *slot = data[src];
            for d in (0..shape_v.len()).rev() {
                idx[d] += 1;
                src += strides[d];
                if idx[d] < shape_v[d] {
                    break;
                }
                idx[d] = 0;
                src -= shape_v[d] * strides[d];
            }
        }
    });
}

/// In-place scalar multiply (parallel for large slices).
pub fn mul_scalar_inplace(x: &mut [f32], s: f32) {
    par_chunks_mut(x, 8, PAR_MIN_ELEMS, |chunk, _| {
        for v in chunk.iter_mut() {
            *v *= s;
        }
    });
}

/// Backward of [`broadcast_binary`] at the broadcast shape.
/// Mirrors `morel_flow_broadcast_binary_backward_f32`.
#[allow(clippy::too_many_arguments)]

#[allow(clippy::too_many_arguments)]
pub fn broadcast_binary_backward(
    a: &[f32],
    b: &[f32],
    grad_out: &[f32],
    da_full: Option<&mut [f32]>,
    db_full: Option<&mut [f32]>,
    out_shape: &[usize],
    a_strides: &[usize],
    b_strides: &[usize],
    op: u32,
) -> Result<()> {
    let total: usize = out_shape.iter().product();
    check_len(total, grad_out.len())?;
    if total == 0 || (da_full.is_none() && db_full.is_none()) {
        return Ok(());
    }
    let cols = *out_shape.last().unwrap_or(&1);
    let ka = bcast_kind(a_strides, out_shape);
    let kb = bcast_kind(b_strides, out_shape);
    #[inline(always)]
    fn val(kind: Bcast, data: &[f32], flat: usize, cols: usize) -> f32 {
        match kind {
            Bcast::Contig => data[flat],
            Bcast::RowBcast => data[flat % cols],
            Bcast::Scalar => data[0],
            Bcast::Generic => unreachable!(),
        }
    }
    // Chunk runner: writes whichever of da/db is present.
    let mut da_full = da_full;
    let mut db_full = db_full;
    let chunk = chunk_len(total, 1, PAR_MIN_ELEMS);
    let deriv = |av: f32, bv: f32, g: f32| -> (f32, f32) {
        match op {
            BIN_ADD => (g, g),
            BIN_SUB => (g, -g),
            BIN_MUL => (g * bv, g * av),
            BIN_DIV => (g / bv, -g * av / (bv * bv)),
            _ => panic!("cpu::broadcast_binary_backward: unknown op code {op}"),
        }
    };
    let run_chunk = |da: Option<&mut [f32]>, db: Option<&mut [f32]>, start: usize| {
        let len = da.as_ref().map(|d| d.len()).or_else(|| db.as_ref().map(|d| d.len())).unwrap_or(0);
        let mut da = da;
        let mut db = db;
        if ka != Bcast::Generic && kb != Bcast::Generic {
            for i in 0..len {
                let flat = start + i;
                let (d1, d2) = deriv(
                    val(ka, a, flat, cols),
                    val(kb, b, flat, cols),
                    grad_out[flat],
                );
                if let Some(d) = da.as_deref_mut() {
                    d[i] = d1;
                }
                if let Some(d) = db.as_deref_mut() {
                    d[i] = d2;
                }
            }
        } else {
            let mut idx = vec![0usize; out_shape.len()];
            let mut rem = start;
            for d in (0..out_shape.len()).rev() {
                idx[d] = rem % out_shape[d];
                rem /= out_shape[d];
            }
            let mut ao: usize = idx.iter().zip(a_strides).map(|(i, s)| i * s).sum();
            let mut bo: usize = idx.iter().zip(b_strides).map(|(i, s)| i * s).sum();
            for i in 0..len {
                let (d1, d2) = deriv(a[ao], b[bo], grad_out[start + i]);
                if let Some(d) = da.as_deref_mut() {
                    d[i] = d1;
                }
                if let Some(d) = db.as_deref_mut() {
                    d[i] = d2;
                }
                for d in (0..out_shape.len()).rev() {
                    idx[d] += 1;
                    ao += a_strides[d];
                    bo += b_strides[d];
                    if idx[d] < out_shape[d] {
                        break;
                    }
                    idx[d] = 0;
                    ao -= out_shape[d] * a_strides[d];
                    bo -= out_shape[d] * b_strides[d];
                }
            }
        }
    };
    match (da_full.as_deref_mut(), db_full.as_deref_mut()) {
        (Some(da), Some(db)) => {
            if chunk >= total {
                run_chunk(Some(da), Some(db), 0);
            } else {
                std::thread::scope(|scope| {
                    for (idx, (dac, dbc)) in da
                        .chunks_mut(chunk)
                        .zip(db.chunks_mut(chunk))
                        .enumerate()
                    {
                        let run_chunk = &run_chunk;
                        scope.spawn(move || run_chunk(Some(dac), Some(dbc), idx * chunk));
                    }
                });
            }
        }
        (Some(da), None) => {
            if chunk >= total {
                run_chunk(Some(da), None, 0);
            } else {
                std::thread::scope(|scope| {
                    for (idx, dac) in da.chunks_mut(chunk).enumerate() {
                        let run_chunk = &run_chunk;
                        scope.spawn(move || run_chunk(Some(dac), None, idx * chunk));
                    }
                });
            }
        }
        (None, Some(db)) => {
            if chunk >= total {
                run_chunk(None, Some(db), 0);
            } else {
                std::thread::scope(|scope| {
                    for (idx, dbc) in db.chunks_mut(chunk).enumerate() {
                        let run_chunk = &run_chunk;
                        scope.spawn(move || run_chunk(None, Some(dbc), idx * chunk));
                    }
                });
            }
        }
        (None, None) => unreachable!(),
    }
    Ok(())
}

fn sigmoid_ref(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}


/// Elementwise unary op by code. Mirrors `morel_flow_unary_f32`.

#[inline(always)]
fn unary_slice<const FAST: bool>(
    x: &[f32],
    out: &mut [f32],
    op: u32,
    param: f32,
    param2: f32,
    param3: f32,
) {
    // Op matched once per slice, not per element.
    macro_rules! map {
        ($v:ident, $body:expr) => {
            for i in 0..x.len() {
                let $v = x[i];
                let _ = $v;
                out[i] = $body;
            }
        };
    }
    let sigmoid = |v: f32| {
        if FAST {
            sigmoid_approx(v)
        } else {
            sigmoid_ref(v)
        }
    };
    match op {
        UN_ADD_SCALAR => map!(v, v + param),
        UN_SUB_SCALAR => map!(v, v - param),
        UN_MUL_SCALAR => map!(v, v * param),
        UN_DIV_SCALAR => map!(v, v / param),
        UN_POW_SCALAR => map!(v, v.powf(param)),
        UN_NEG => map!(v, -v),
        UN_ABS => map!(v, v.abs()),
        UN_TANH => {
            if FAST {
                map!(v, tanh_approx(v))
            } else {
                map!(v, v.tanh())
            }
        }
        UN_SIGMOID => map!(v, sigmoid(v)),
        UN_SILU => map!(v, v * sigmoid(v)),
        UN_RELU => map!(v, v.max(0.0)),
        UN_GELU => map!(v, {
            0.5 * v * (1.0 + erf_ref_fast::<FAST>(v / std::f32::consts::SQRT_2))
        }),
        UN_EXP => map!(v, v.exp()),
        UN_LOG => map!(v, v.ln()),
        UN_SQRT => map!(v, v.sqrt()),
        UN_RSQRT => map!(v, 1.0 / v.sqrt()),
        UN_CLAMP => map!(v, v.clamp(param, param2)),
        UN_BF16_ROUND => map!(v, crate::tensor::f32_to_bf16_rounded(v)),
        UN_SIGMOID_AFFINE => map!(v, param3 + param2 * sigmoid(v + param)),
        _ => panic!("cpu::unary: unknown op code {op}"),
    }
}

#[inline(always)]
fn erf_ref_fast<const FAST: bool>(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let e = if FAST { exp_approx(-x * x) } else { (-x * x).exp() };
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * e;
    sign * y
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn unary_slice_avx2(
    x: &[f32],
    out: &mut [f32],
    op: u32,
    param: f32,
    param2: f32,
    param3: f32,
) {
    unary_slice::<true>(x, out, op, param, param2, param3)
}

pub fn unary(x: &[f32], out: &mut [f32], op: u32, param: f32, param2: f32, param3: f32) -> Result<()> {
    check_len(x.len(), out.len())?;
    let avx2 = has_avx2_fma();
    par2(x, out, |x, o| {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: avx2+fma runtime-detected.
            unsafe { unary_slice_avx2(x, o, op, param, param2, param3) };
            return;
        }
        let _ = avx2;
        #[cfg(not(target_arch = "x86_64"))]
        unary_slice::<true>(x, o, op, param, param2, param3);
        #[cfg(target_arch = "x86_64")]
        unary_slice::<false>(x, o, op, param, param2, param3);
    });
    Ok(())
}

/// `dx = grad_out * dy/dx` by op code.
/// Mirrors `morel_flow_unary_backward_f32`.

#[inline(always)]
fn unary_backward_slice<const FAST: bool>(
    x: &[f32],
    y: &[f32],
    grad_out: &[f32],
    dx: &mut [f32],
    op: u32,
    param: f32,
    param2: f32,
) {
    macro_rules! map {
        ($v:ident, $yv:ident, $body:expr) => {
            for i in 0..x.len() {
                let ($v, $yv) = (x[i], y[i]);
                let _ = ($v, $yv);
                dx[i] = grad_out[i] * $body;
            }
        };
    }
    let sigmoid = |v: f32| {
        if FAST {
            sigmoid_approx(v)
        } else {
            sigmoid_ref(v)
        }
    };
    match op {
        UN_ADD_SCALAR | UN_SUB_SCALAR => map!(v, yv, 1.0),
        UN_MUL_SCALAR => map!(v, yv, param),
        UN_DIV_SCALAR => map!(v, yv, 1.0 / param),
        UN_POW_SCALAR => map!(v, yv, param * v.powf(param - 1.0)),
        UN_NEG => map!(v, yv, -1.0),
        UN_ABS => map!(v, yv, v.signum()),
        UN_TANH => map!(v, yv, 1.0 - yv * yv),
        UN_SIGMOID => map!(v, yv, yv * (1.0 - yv)),
        UN_SILU => map!(v, yv, {
            let s = sigmoid(v);
            s + v * s * (1.0 - s)
        }),
        UN_RELU => map!(v, yv, if v > 0.0 { 1.0 } else { 0.0 }),
        UN_GELU => map!(v, yv, {
            let cdf = 0.5 * (1.0 + erf_ref_fast::<FAST>(v / std::f32::consts::SQRT_2));
            let e = if FAST {
                exp_approx(-0.5 * v * v)
            } else {
                (-0.5 * v * v).exp()
            };
            let pdf = e / (2.0 * std::f32::consts::PI).sqrt();
            cdf + v * pdf
        }),
        UN_EXP => map!(v, yv, yv),
        UN_LOG => map!(v, yv, 1.0 / v),
        UN_SQRT => map!(v, yv, 0.5 / yv),
        UN_RSQRT => map!(v, yv, -0.5 * yv * yv * yv),
        UN_CLAMP => map!(v, yv, if v >= param && v <= param2 { 1.0 } else { 0.0 }),
        UN_BF16_ROUND => map!(v, yv, 1.0),
        UN_SIGMOID_AFFINE => map!(v, yv, {
            let s = sigmoid(v + param);
            param2 * s * (1.0 - s)
        }),
        _ => panic!("cpu::unary_backward: unknown op code {op}"),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn unary_backward_slice_avx2(
    x: &[f32],
    y: &[f32],
    grad_out: &[f32],
    dx: &mut [f32],
    op: u32,
    param: f32,
    param2: f32,
) {
    unary_backward_slice::<true>(x, y, grad_out, dx, op, param, param2)
}

#[allow(clippy::too_many_arguments)]
pub fn unary_backward(
    x: &[f32],
    y: &[f32],
    grad_out: &[f32],
    dx: &mut [f32],
    op: u32,
    param: f32,
    param2: f32,
    param3: f32,
) -> Result<()> {
    let _ = param3;
    check_len(x.len(), dx.len())?;
    check_len(x.len(), y.len())?;
    check_len(x.len(), grad_out.len())?;
    let avx2 = has_avx2_fma();
    let chunk = chunk_len(dx.len(), 8, PAR_MIN_ELEMS);
    let run = |x: &[f32], y: &[f32], g: &[f32], dx: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: avx2+fma runtime-detected.
            unsafe { unary_backward_slice_avx2(x, y, g, dx, op, param, param2) };
            return;
        }
        let _ = avx2;
        #[cfg(not(target_arch = "x86_64"))]
        unary_backward_slice::<true>(x, y, g, dx, op, param, param2);
        #[cfg(target_arch = "x86_64")]
        unary_backward_slice::<false>(x, y, g, dx, op, param, param2);
    };
    if chunk >= dx.len() {
        run(x, y, grad_out, dx);
    } else {
        std::thread::scope(|scope| {
            for (((xc, yc), gc), dc) in x
                .chunks(chunk)
                .zip(y.chunks(chunk))
                .zip(grad_out.chunks(chunk))
                .zip(dx.chunks_mut(chunk))
            {
                let run = &run;
                scope.spawn(move || run(xc, yc, gc, dc));
            }
        });
    }
    Ok(())
}

/// Generic strided copy. Mirrors `morel_flow_strided_copy_f32`.
#[allow(clippy::too_many_arguments)]

#[allow(clippy::too_many_arguments)]
pub fn strided_copy(
    src: &[f32],
    dst: &mut [f32],
    shape: &[usize],
    src_strides: &[usize],
    dst_strides: &[usize],
    src_offset: usize,
    dst_offset: usize,
    scale: f32,
) -> Result<()> {
    let total: usize = shape.iter().product();
    assert_eq!(src_strides.len(), shape.len());
    assert_eq!(dst_strides.len(), shape.len());
    if total == 0 {
        return Ok(());
    }
    let contig = |strides: &[usize]| {
        let mut expect = 1usize;
        for d in (0..shape.len()).rev() {
            if shape[d] > 1 && strides[d] != expect {
                return false;
            }
            expect *= shape[d];
        }
        true
    };
    if contig(src_strides) && contig(dst_strides) {
        let s = &src[src_offset..src_offset + total];
        let d = &mut dst[dst_offset..dst_offset + total];
        if scale == 1.0 {
            let chunk = chunk_len(total, 8, PAR_MIN_ELEMS);
            if chunk >= total {
                d.copy_from_slice(s);
            } else {
                std::thread::scope(|scope| {
                    for (dc, sc) in d.chunks_mut(chunk).zip(s.chunks(chunk)) {
                        scope.spawn(move || dc.copy_from_slice(sc));
                    }
                });
            }
        } else {
            par2(s, d, |s, d| {
                for i in 0..d.len() {
                    d[i] = scale * s[i];
                }
            });
        }
        return Ok(());
    }
    // Generic odometer (sequential: dst offsets are arbitrary).
    let mut idx = vec![0usize; shape.len()];
    let (mut so, mut do_) = (src_offset, dst_offset);
    for _ in 0..total {
        dst[do_] = scale * src[so];
        for d in (0..shape.len()).rev() {
            idx[d] += 1;
            so += src_strides[d];
            do_ += dst_strides[d];
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
            so -= shape[d] * src_strides[d];
            do_ -= shape[d] * dst_strides[d];
        }
    }
    Ok(())
}

/// Sum `grad` (shape `grad_shape`) down to `target_shape`, undoing
/// broadcasting. Mirrors `morel_flow_reduce_to_shape_f32`.

pub fn reduce_to_shape(
    grad: &[f32],
    grad_shape: &[usize],
    out: &mut [f32],
    target_shape: &[usize],
) -> Result<()> {
    let total: usize = grad_shape.iter().product();
    check_len(total, grad.len())?;
    let target_numel: usize = target_shape.iter().product();
    check_len(target_numel, out.len())?;
    if grad_shape == target_shape {
        out.copy_from_slice(grad);
        return Ok(());
    }
    // Aligned target strides (0 where broadcast or missing).
    let offset = grad_shape.len() - target_shape.len();
    let mut t_strides = vec![1usize; target_shape.len()];
    for i in (0..target_shape.len().saturating_sub(1)).rev() {
        t_strides[i] = t_strides[i + 1] * target_shape[i + 1];
    }
    let aligned: Vec<usize> = (0..grad_shape.len())
        .map(|i| {
            if i < offset || target_shape[i - offset] == 1 {
                0
            } else {
                t_strides[i - offset]
            }
        })
        .collect();
    // Fast path: reduction over leading dims only (aligned strides are
    // 0 for a prefix, then contiguous). Sum row blocks into `out`,
    // parallel over output chunks (each sums all rows for its range).
    let mut prefix = 0;
    while prefix < aligned.len() && aligned[prefix] == 0 {
        prefix += 1;
    }
    let suffix_contig = {
        let mut expect = 1usize;
        let mut ok = true;
        for d in (prefix..grad_shape.len()).rev() {
            if grad_shape[d] > 1 && aligned[d] != expect {
                ok = false;
            }
            expect *= grad_shape[d];
        }
        ok && expect == target_numel
    };
    if suffix_contig && target_numel > 0 {
        let rows = total / target_numel;
        par_chunks_mut(out, 1, PAR_MIN_ELEMS, |chunk, start| {
            chunk.fill(0.0);
            for r in 0..rows {
                let grow = &grad[r * target_numel + start..r * target_numel + start + chunk.len()];
                for j in 0..chunk.len() {
                    chunk[j] += grow[j];
                }
            }
        });
        return Ok(());
    }
    out.fill(0.0);
    let mut idx = vec![0usize; grad_shape.len()];
    let mut pos = 0usize;
    for &g in grad.iter() {
        out[pos] += g;
        for d in (0..grad_shape.len()).rev() {
            idx[d] += 1;
            pos += aligned[d];
            if idx[d] < grad_shape[d] {
                break;
            }
            idx[d] = 0;
            pos -= grad_shape[d] * aligned[d];
        }
    }
    Ok(())
}

/// Sum/mean over the middle dim of `[outer, n, inner]`.
/// Mirrors `morel_flow_reduce_dim_f32`.

pub fn reduce_dim(
    x: &[f32],
    out: &mut [f32],
    outer: usize,
    n: usize,
    inner: usize,
    mean: bool,
) -> Result<()> {
    check_len(outer * n * inner, x.len())?;
    check_len(outer * inner, out.len())?;
    let scale = if mean { 1.0 / n as f32 } else { 1.0 };
    par_rows(out, outer, inner, |block, first_o| {
        for (r, orow) in block.chunks_mut(inner).enumerate() {
            let o = first_o + r;
            if inner == 1 {
                orow[0] = row_sum(&x[o * n..(o + 1) * n]) * scale;
            } else {
                orow.fill(0.0);
                for k in 0..n {
                    let xrow = &x[o * n * inner + k * inner..o * n * inner + (k + 1) * inner];
                    for j in 0..inner {
                        orow[j] += xrow[j];
                    }
                }
                if mean {
                    for v in orow.iter_mut() {
                        *v *= scale;
                    }
                }
            }
        }
    });
    Ok(())
}

/// Sum of all elements (parallel partial sums, reassociated).
pub fn sum_all(x: &[f32]) -> f32 {
    let chunk = chunk_len(x.len(), 8, PAR_MIN_ELEMS);
    if chunk >= x.len() {
        return row_sum(x);
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = x
            .chunks(chunk)
            .map(|c| scope.spawn(move || row_sum(c)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    })
}

/// Cumulative sum over the middle dim of `[outer, n, inner]`
/// (`reverse` = the backward). Mirrors `morel_flow_cumsum_f32`.

pub fn cumsum(
    x: &[f32],
    out: &mut [f32],
    outer: usize,
    n: usize,
    inner: usize,
    reverse: bool,
) -> Result<()> {
    check_len(outer * n * inner, x.len())?;
    check_len(x.len(), out.len())?;
    par_rows(out, outer, n * inner, |block, first_o| {
        let mut acc = vec![0.0f32; inner];
        for (r, oblock) in block.chunks_mut(n * inner).enumerate() {
            let o = first_o + r;
            acc.fill(0.0);
            if !reverse {
                for k in 0..n {
                    let xrow = &x[o * n * inner + k * inner..o * n * inner + (k + 1) * inner];
                    let orow = &mut oblock[k * inner..(k + 1) * inner];
                    for j in 0..inner {
                        acc[j] += xrow[j];
                        orow[j] = acc[j];
                    }
                }
            } else {
                for k in (0..n).rev() {
                    let xrow = &x[o * n * inner + k * inner..o * n * inner + (k + 1) * inner];
                    let orow = &mut oblock[k * inner..(k + 1) * inner];
                    for j in 0..inner {
                        acc[j] += xrow[j];
                        orow[j] = acc[j];
                    }
                }
            }
        }
    });
    Ok(())
}

/// Triangular mask over `[batch, rows, cols]`; `mode` 0 = fill masked
/// with `value` (forward), 1 = zero masked (backward).
/// Mirrors `morel_flow_tril_mask_f32`.
#[allow(clippy::too_many_arguments)]

#[allow(clippy::too_many_arguments)]
pub fn tril_mask(
    x: &[f32],
    out: &mut [f32],
    batch: usize,
    rows: usize,
    cols: usize,
    diagonal: i32,
    value: f32,
    mode: u32,
) -> Result<()> {
    check_len(batch * rows * cols, x.len())?;
    check_len(x.len(), out.len())?;
    let fill = if mode == 0 { value } else { 0.0 };
    par_rows(out, batch * rows, cols, |block, first_row| {
        for (r, orow) in block.chunks_mut(cols).enumerate() {
            let i = (first_row + r) % rows;
            let keep = ((i as i32 + diagonal + 1).clamp(0, cols as i32)) as usize;
            let xrow = &x[(first_row + r) * cols..(first_row + r + 1) * cols];
            orow[..keep].copy_from_slice(&xrow[..keep]);
            orow[keep..].fill(fill);
        }
    });
    Ok(())
}

/// Batched triangular solve. Mirrors `morel_flow_triangular_solve_f32`.
#[allow(clippy::too_many_arguments)]

#[allow(clippy::too_many_arguments)]
pub fn triangular_solve(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    batch: usize,
    c: usize,
    d: usize,
    lower: bool,
    trans_a: bool,
) -> Result<()> {
    check_len(batch * c * c, a.len())?;
    check_len(batch * c * d, b.len())?;
    check_len(b.len(), out.len())?;
    par_rows(out, batch, c * d, |block, first_bi| {
        for (r, oblock) in block.chunks_mut(c * d).enumerate() {
            let bi = first_bi + r;
            let a_at = |i: usize, j: usize| -> f32 {
                if trans_a {
                    a[bi * c * c + j * c + i]
                } else {
                    a[bi * c * c + i * c + j]
                }
            };
            oblock.copy_from_slice(&b[bi * c * d..(bi + 1) * c * d]);
            if lower {
                for i in 0..c {
                    for k in 0..i {
                        let coef = a_at(i, k);
                        if coef != 0.0 {
                            for j in 0..d {
                                oblock[i * d + j] -= coef * oblock[k * d + j];
                            }
                        }
                    }
                    let diag = a_at(i, i);
                    for j in 0..d {
                        oblock[i * d + j] /= diag;
                    }
                }
            } else {
                for i in (0..c).rev() {
                    for k in (i + 1)..c {
                        let coef = a_at(i, k);
                        if coef != 0.0 {
                            for j in 0..d {
                                oblock[i * d + j] -= coef * oblock[k * d + j];
                            }
                        }
                    }
                    let diag = a_at(i, i);
                    for j in 0..d {
                        oblock[i * d + j] /= diag;
                    }
                }
            }
        }
    });
    Ok(())
}

/// GEMM with trans_a/trans_b and broadcast batch dims.
/// Mirrors `morel_flow_gemm_f32_ex`. `batch_shape` may be empty (2D);
/// `a_batch_strides`/`b_batch_strides` are in elements, aligned to
/// `batch_shape`, 0 for a broadcast batch dim.
#[allow(clippy::too_many_arguments)]

#[allow(clippy::too_many_arguments)]
pub fn gemm_ex(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    trans_a: bool,
    trans_b: bool,
    batch_shape: &[usize],
    a_batch_strides: &[usize],
    b_batch_strides: &[usize],
) -> Result<()> {
    check_dim("m", m)?;
    check_dim("n", n)?;
    check_dim("k", k)?;
    let batch_numel: usize = batch_shape.iter().product();
    check_len(batch_numel * m * n, out.len())?;
    let offsets: Vec<(usize, usize)> = (0..batch_numel)
        .map(|bi| {
            let idx = unravel(bi, batch_shape);
            (
                idx.iter().zip(a_batch_strides).map(|(i, s)| i * s).sum(),
                idx.iter().zip(b_batch_strides).map(|(i, s)| i * s).sum(),
            )
        })
        .collect();
    let macs = batch_numel * m * n * k;
    // Many batches: parallel over batches (each GEMM single-threaded
    // internally via its small size). Few batches: sequential batches,
    // each GEMM parallelizes over rows itself.
    if batch_numel >= threads() && macs >= crate::cpu_simd::PAR_MIN_MACS {
        let chunk_bi = batch_numel.div_ceil(threads());
        std::thread::scope(|scope| {
            for (idx, part) in out.chunks_mut(chunk_bi * m * n).enumerate() {
                let offsets = &offsets;
                scope.spawn(move || {
                    for (r, oblock) in part.chunks_mut(m * n).enumerate() {
                        let (ao, bo) = offsets[idx * chunk_bi + r];
                        crate::cpu_simd::gemm_t(
                            &a[ao..ao + m * k],
                            &b[bo..bo + k * n],
                            oblock,
                            m,
                            n,
                            k,
                            trans_a,
                            trans_b,
                            1,
                        );
                    }
                });
            }
        });
    } else {
        for (bi, &(ao, bo)) in offsets.iter().enumerate() {
            crate::cpu_simd::gemm(
                &a[ao..ao + m * k],
                &b[bo..bo + k * n],
                &mut out[bi * m * n..(bi + 1) * m * n],
                m,
                n,
                k,
                trans_a,
                trans_b,
            );
        }
    }
    Ok(())
}

/// RMSNorm backward. Mirrors `morel_flow_rms_norm_backward_f32`.
#[allow(clippy::too_many_arguments)]

#[allow(clippy::too_many_arguments)]
pub fn rms_norm_backward(
    x: &[f32],
    weight: &[f32],
    grad_out: &[f32],
    dx: Option<&mut [f32]>,
    dweight: Option<&mut [f32]>,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let n = check_rows(rows, cols)?;
    check_len(n, x.len())?;
    check_len(n, grad_out.len())?;
    check_len(cols, weight.len())?;
    check_eps(eps)?;
    // Per row-block: dx rows written directly; dweight accumulated in
    // a per-thread partial, summed at the end (no atomics/races).
    let chunk_rows = chunk_len(n, cols, PAR_MIN_ELEMS) / cols;
    let run = |dx: Option<&mut [f32]>, first_row: usize, nrows: usize| -> Option<Vec<f32>> {
        let mut dw = vec![0.0f32; cols];
        let mut dx = dx;
        for r in 0..nrows {
            let row = &x[(first_row + r) * cols..(first_row + r + 1) * cols];
            let grow = &grad_out[(first_row + r) * cols..(first_row + r + 1) * cols];
            let inv = 1.0 / (sum_sq(row) / cols as f32 + eps).sqrt();
            let mut acc = [0.0f32; 8];
            let mut i = 0;
            while i + 8 <= cols {
                for j in 0..8 {
                    acc[j] = (grow[i + j] * weight[i + j]).mul_add(row[i + j], acc[j]);
                    dw[i + j] += grow[i + j] * row[i + j] * inv;
                }
                i += 8;
            }
            let mut sum_hx = ((acc[0] + acc[1]) + (acc[2] + acc[3]))
                + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
            while i < cols {
                sum_hx += grow[i] * weight[i] * row[i];
                dw[i] += grow[i] * row[i] * inv;
                i += 1;
            }
            if let Some(dx) = dx.as_deref_mut() {
                let coef = inv * inv * inv / cols as f32 * sum_hx;
                let drow = &mut dx[r * cols..(r + 1) * cols];
                for j in 0..cols {
                    drow[j] = inv * grow[j] * weight[j] - row[j] * coef;
                }
            }
        }
        Some(dw)
    };
    let partials: Vec<Vec<f32>> = match dx {
        Some(dx) => {
            if chunk_rows >= rows {
                vec![run(Some(dx), 0, rows).unwrap()]
            } else {
                std::thread::scope(|scope| {
                    let handles: Vec<_> = dx
                        .chunks_mut(chunk_rows * cols)
                        .enumerate()
                        .map(|(idx, part)| {
                            let run = &run;
                            let nrows = part.len() / cols;
                            scope.spawn(move || run(Some(part), idx * chunk_rows, nrows).unwrap())
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                })
            }
        }
        None => {
            if chunk_rows >= rows {
                vec![run(None, 0, rows).unwrap()]
            } else {
                std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..rows)
                        .step_by(chunk_rows)
                        .map(|first| {
                            let run = &run;
                            let nrows = chunk_rows.min(rows - first);
                            scope.spawn(move || run(None, first, nrows).unwrap())
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                })
            }
        }
    };
    if let Some(dw) = dweight {
        dw.fill(0.0);
        for p in &partials {
            for j in 0..cols {
                dw[j] += p[j];
            }
        }
    }
    Ok(())
}

/// Fused-add-RMSNorm backward: `summed` is the post-add residual.
/// `dx == dresidual == ds`. Mirrors
/// `morel_flow_fused_add_rms_norm_backward_f32`.
#[allow(clippy::too_many_arguments)]

#[allow(clippy::too_many_arguments)]
pub fn fused_add_rms_norm_backward(
    summed: &[f32],
    weight: &[f32],
    grad_out: &[f32],
    dx: Option<&mut [f32]>,
    dresidual: Option<&mut [f32]>,
    dweight: Option<&mut [f32]>,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    // dx == dresidual == ds: compute into whichever is present, copy
    // to the other; only allocate when neither is requested.
    match (dx, dresidual) {
        (Some(dx), Some(dr)) => {
            rms_norm_backward(summed, weight, grad_out, Some(dx), dweight, rows, cols, eps)?;
            dr.copy_from_slice(dx);
        }
        (Some(dx), None) => {
            rms_norm_backward(summed, weight, grad_out, Some(dx), dweight, rows, cols, eps)?;
        }
        (None, Some(dr)) => {
            rms_norm_backward(summed, weight, grad_out, Some(dr), dweight, rows, cols, eps)?;
        }
        (None, None) => {
            rms_norm_backward(summed, weight, grad_out, None, dweight, rows, cols, eps)?;
        }
    }
    Ok(())
}

/// silu_mul backward. Mirrors `morel_flow_silu_mul_backward_f32`.

pub fn silu_mul_backward(
    gate: &[f32],
    up: &[f32],
    grad_out: &[f32],
    dgate: Option<&mut [f32]>,
    dup: Option<&mut [f32]>,
) -> Result<()> {
    check_len(gate.len(), up.len())?;
    check_len(gate.len(), grad_out.len())?;
    #[inline(always)]
    fn slice(
        gate: &[f32],
        up: &[f32],
        grad_out: &[f32],
        dgate: Option<&mut [f32]>,
        dup: Option<&mut [f32]>,
    ) {
        let mut dgate = dgate;
        let mut dup = dup;
        for i in 0..gate.len() {
            let s = sigmoid_approx(gate[i]);
            if let Some(d) = dgate.as_deref_mut() {
                d[i] = grad_out[i] * up[i] * (s + gate[i] * s * (1.0 - s));
            }
            if let Some(d) = dup.as_deref_mut() {
                d[i] = grad_out[i] * gate[i] * s;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn slice_avx2(
        gate: &[f32],
        up: &[f32],
        grad_out: &[f32],
        dgate: Option<&mut [f32]>,
        dup: Option<&mut [f32]>,
    ) {
        slice(gate, up, grad_out, dgate, dup)
    }
    let avx2 = has_avx2_fma();
    let run = |g: &[f32], u: &[f32], go: &[f32], dg: Option<&mut [f32]>, du: Option<&mut [f32]>| {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: avx2+fma runtime-detected.
            unsafe { slice_avx2(g, u, go, dg, du) };
            return;
        }
        let _ = avx2;
        slice(g, u, go, dg, du);
    };
    let total = gate.len();
    let chunk = chunk_len(total, 8, PAR_MIN_ELEMS);
    match (dgate, dup) {
        (Some(dg), Some(du)) => {
            if chunk >= total {
                run(gate, up, grad_out, Some(dg), Some(du));
            } else {
                std::thread::scope(|scope| {
                    for ((((gc, uc), goc), dgc), duc) in gate
                        .chunks(chunk)
                        .zip(up.chunks(chunk))
                        .zip(grad_out.chunks(chunk))
                        .zip(dg.chunks_mut(chunk))
                        .zip(du.chunks_mut(chunk))
                    {
                        let run = &run;
                        scope.spawn(move || run(gc, uc, goc, Some(dgc), Some(duc)));
                    }
                });
            }
        }
        (Some(dg), None) => {
            if chunk >= total {
                run(gate, up, grad_out, Some(dg), None);
            } else {
                std::thread::scope(|scope| {
                    for (((gc, uc), goc), dgc) in gate
                        .chunks(chunk)
                        .zip(up.chunks(chunk))
                        .zip(grad_out.chunks(chunk))
                        .zip(dg.chunks_mut(chunk))
                    {
                        let run = &run;
                        scope.spawn(move || run(gc, uc, goc, Some(dgc), None));
                    }
                });
            }
        }
        (None, Some(du)) => {
            if chunk >= total {
                run(gate, up, grad_out, None, Some(du));
            } else {
                std::thread::scope(|scope| {
                    for (((gc, uc), goc), duc) in gate
                        .chunks(chunk)
                        .zip(up.chunks(chunk))
                        .zip(grad_out.chunks(chunk))
                        .zip(du.chunks_mut(chunk))
                    {
                        let run = &run;
                        scope.spawn(move || run(gc, uc, goc, None, Some(duc)));
                    }
                });
            }
        }
        (None, None) => {}
    }
    Ok(())
}

/// Softmax backward given forward output `y`.
/// Mirrors `morel_flow_softmax_backward_f32`.

pub fn softmax_backward(
    y: &[f32],
    grad_out: &[f32],
    dx: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    let n = check_rows(rows, cols)?;
    check_len(n, y.len())?;
    check_len(n, grad_out.len())?;
    check_len(n, dx.len())?;
    par_rows(dx, rows, cols, |block, first_row| {
        for (r, drow) in block.chunks_mut(cols).enumerate() {
            let yrow = &y[(first_row + r) * cols..(first_row + r + 1) * cols];
            let grow = &grad_out[(first_row + r) * cols..(first_row + r + 1) * cols];
            let d = dot(grow, yrow);
            for i in 0..cols {
                drow[i] = yrow[i] * (grow[i] - d);
            }
        }
    });
    Ok(())
}

/// Log-softmax rows. Mirrors `morel_flow_log_softmax_rows_f32`.

pub fn log_softmax_rows(x: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<()> {
    let n = check_rows(rows, cols)?;
    check_len(n, x.len())?;
    check_len(n, out.len())?;
    #[inline(always)]
    fn row(x: &[f32], out: &mut [f32]) {
        let max = row_max(x);
        let mut acc = [0.0f32; 8];
        let mut i = 0;
        while i + 8 <= x.len() {
            for j in 0..8 {
                acc[j] += exp_approx(x[i + j] - max);
            }
            i += 8;
        }
        let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3]))
            + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        while i < x.len() {
            sum += exp_approx(x[i] - max);
            i += 1;
        }
        let lse = max + sum.ln();
        for j in 0..x.len() {
            out[j] = x[j] - lse;
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn row_avx2(x: &[f32], out: &mut [f32]) {
        row(x, out)
    }
    let avx2 = has_avx2_fma();
    par_rows(out, rows, cols, |block, first_row| {
        for (r, orow) in block.chunks_mut(cols).enumerate() {
            let xrow = &x[(first_row + r) * cols..(first_row + r + 1) * cols];
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: avx2+fma runtime-detected.
                unsafe { row_avx2(xrow, orow) };
                continue;
            }
            let _ = avx2;
            row(xrow, orow);
        }
    });
    Ok(())
}

/// Log-softmax backward given `y = log_softmax(x)`.
/// Mirrors `morel_flow_log_softmax_backward_f32`.

pub fn log_softmax_backward(
    y: &[f32],
    grad_out: &[f32],
    dx: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    let n = check_rows(rows, cols)?;
    check_len(n, y.len())?;
    check_len(n, grad_out.len())?;
    check_len(n, dx.len())?;
    #[inline(always)]
    fn row(y: &[f32], g: &[f32], dx: &mut [f32]) {
        let sum_g = row_sum(g);
        for i in 0..y.len() {
            dx[i] = g[i] - exp_approx(y[i]) * sum_g;
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn row_avx2(y: &[f32], g: &[f32], dx: &mut [f32]) {
        row(y, g, dx)
    }
    let avx2 = has_avx2_fma();
    par_rows(dx, rows, cols, |block, first_row| {
        for (r, drow) in block.chunks_mut(cols).enumerate() {
            let yrow = &y[(first_row + r) * cols..(first_row + r + 1) * cols];
            let grow = &grad_out[(first_row + r) * cols..(first_row + r + 1) * cols];
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: avx2+fma runtime-detected.
                unsafe { row_avx2(yrow, grow, drow) };
                continue;
            }
            let _ = avx2;
            row(yrow, grow, drow);
        }
    });
    Ok(())
}

/// L2-normalize rows: `y = x / max(||x||, 1e-12)`.
/// Mirrors `morel_flow_l2_normalize_rows_f32`.

pub fn l2_normalize_rows(x: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<()> {
    let n = check_rows(rows, cols)?;
    check_len(n, x.len())?;
    check_len(n, out.len())?;
    par_rows(out, rows, cols, |block, first_row| {
        for (r, orow) in block.chunks_mut(cols).enumerate() {
            let row = &x[(first_row + r) * cols..(first_row + r + 1) * cols];
            let inv = 1.0 / sum_sq(row).sqrt().max(1e-12);
            for i in 0..cols {
                orow[i] = row[i] * inv;
            }
        }
    });
    Ok(())
}

/// L2-normalize backward. Mirrors `morel_flow_l2_normalize_backward_f32`.

pub fn l2_normalize_backward(
    x: &[f32],
    y: &[f32],
    grad_out: &[f32],
    dx: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    let n = check_rows(rows, cols)?;
    check_len(n, x.len())?;
    check_len(n, y.len())?;
    check_len(n, grad_out.len())?;
    check_len(n, dx.len())?;
    par_rows(dx, rows, cols, |block, first_row| {
        for (r, drow) in block.chunks_mut(cols).enumerate() {
            let base = (first_row + r) * cols;
            let norm = sum_sq(&x[base..base + cols]).sqrt().max(1e-12);
            let inv = 1.0 / norm;
            let d = dot(&grad_out[base..base + cols], &y[base..base + cols]);
            for i in 0..cols {
                drow[i] = (grad_out[base + i] - y[base + i] * d) * inv;
            }
        }
    });
    Ok(())
}

/// Embedding backward scatter-add (row order, deterministic here; the
/// HIP kernel uses atomicAdd and is not bitwise deterministic).
/// `dweight` is accumulated into; zero it first for a fresh gradient.
/// Mirrors `morel_flow_embedding_backward_f32`.

pub fn embedding_backward(
    grad_out: &[f32],
    ids: &[u32],
    dweight: &mut [f32],
    dim: usize,
) -> Result<()> {
    check_dim("dim", dim)?;
    check_len(ids.len() * dim, grad_out.len())?;
    let vocab = dweight.len() / dim;
    // Scatter-add is sequential (repeated ids would race); the inner
    // loop is a contiguous vector add.
    for (r, &id) in ids.iter().enumerate() {
        let id = id as usize;
        if id >= vocab {
            return Err(Error::ShapeMismatch {
                expected: vocab,
                got: id,
            });
        }
        let grow = &grad_out[r * dim..(r + 1) * dim];
        let drow = &mut dweight[id * dim..(id + 1) * dim];
        for j in 0..dim {
            drow[j] += grow[j];
        }
    }
    Ok(())
}

/// Cross-entropy forward: `probs = softmax(logits)`,
/// `row_loss[r] = logsumexp(logits[r]) - logits[r, target]`.
/// Mirrors `morel_flow_cross_entropy_f32`.

pub fn cross_entropy(
    logits: &[f32],
    targets: &[u32],
    probs: &mut [f32],
    row_loss: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    let n = check_rows(rows, cols)?;
    check_len(n, logits.len())?;
    check_len(n, probs.len())?;
    check_len(rows, targets.len())?;
    check_len(rows, row_loss.len())?;
    // Single pass per row (max, exp+sum, scale) instead of softmax
    // plus a second max/sum pass. Parallel over row blocks; probs and
    // row_loss split with the same chunking.
    let chunk_rows = chunk_len(n, cols, PAR_MIN_ELEMS) / cols;
    let avx2 = has_avx2_fma();
    let run = |logits: &[f32], probs: &mut [f32], row_loss: &mut [f32], first_row: usize| {
        #[inline(always)]
        fn row(logits: &[f32], probs: &mut [f32]) -> f32 {
            let max = row_max(logits);
            for i in 0..logits.len() {
                probs[i] = exp_approx(logits[i] - max);
            }
            let sum = row_sum(probs);
            let inv = 1.0 / sum;
            for v in probs.iter_mut() {
                *v *= inv;
            }
            max + sum.ln()
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn row_avx2(logits: &[f32], probs: &mut [f32]) -> f32 {
            row(logits, probs)
        }
        for (r, prow) in probs.chunks_mut(cols).enumerate() {
            let lrow = &logits[r * cols..(r + 1) * cols];
            #[cfg(target_arch = "x86_64")]
            let lse = if avx2 {
                // SAFETY: avx2+fma runtime-detected.
                unsafe { row_avx2(lrow, prow) }
            } else {
                row(lrow, prow)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let lse = row(lrow, prow);
            let _ = avx2;
            row_loss[r] = lse - lrow[targets[first_row + r] as usize];
        }
    };
    if chunk_rows >= rows {
        run(logits, probs, row_loss, 0);
    } else {
        std::thread::scope(|scope| {
            for (idx, ((lc, pc), rc)) in logits
                .chunks(chunk_rows * cols)
                .zip(probs.chunks_mut(chunk_rows * cols))
                .zip(row_loss.chunks_mut(chunk_rows))
                .enumerate()
            {
                let run = &run;
                scope.spawn(move || run(lc, pc, rc, idx * chunk_rows));
            }
        });
    }
    Ok(())
}

/// Cross-entropy backward: `(probs - one_hot) * grad_scalar / rows`.
/// Mirrors `morel_flow_cross_entropy_backward_f32`.

pub fn cross_entropy_backward(
    probs: &[f32],
    targets: &[u32],
    grad_scalar: f32,
    dlogits: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    let n = check_rows(rows, cols)?;
    check_len(n, probs.len())?;
    check_len(n, dlogits.len())?;
    check_len(rows, targets.len())?;
    let scale = grad_scalar / rows as f32;
    par_rows(dlogits, rows, cols, |block, first_row| {
        for (r, drow) in block.chunks_mut(cols).enumerate() {
            let prow = &probs[(first_row + r) * cols..(first_row + r + 1) * cols];
            for j in 0..cols {
                drow[j] = prow[j] * scale;
            }
            drow[targets[first_row + r] as usize] -= scale;
        }
    });
    Ok(())
}

/// RoPE with a sign, out of place: `sign = 1` forward rotation,
/// `sign = -1` inverse rotation (the backward). Layout rules match
/// [`rope`]. Mirrors `morel_flow_rope_f32_ex`.
#[allow(clippy::too_many_arguments)]

pub fn rope_signed(
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    heads: usize,
    seq_len: usize,
    head_dim: usize,
    pos_offset: usize,
    sign: i32,
) -> Result<()> {
    check_len(x.len(), out.len())?;
    check_dim("rows", rows)?;
    check_dim("heads", heads)?;
    check_dim("seq_len", seq_len)?;
    check_dim("head_dim", head_dim)?;
    if head_dim % 2 != 0 {
        return Err(Error::ShapeMismatch {
            expected: head_dim + 1,
            got: head_dim,
        });
    }
    if seq_len > 1 && rows % (heads * seq_len) != 0 {
        return Err(Error::ShapeMismatch {
            expected: heads * seq_len,
            got: rows,
        });
    }
    check_len(rows * head_dim, x.len())?;
    let positions = if seq_len == 1 { 1 } else { seq_len };
    let pairs = head_dim / 2;
    let mut table = vec![0.0f32; positions * pairs * 2];
    for p in 0..positions {
        let pos = (pos_offset + p) as f32 * sign as f32;
        for i in 0..pairs {
            let freq = 10000f32.powf(-((2 * i) as f32) / head_dim as f32);
            let (sin, cos) = (pos * freq).sin_cos();
            table[(p * pairs + i) * 2] = cos;
            table[(p * pairs + i) * 2 + 1] = sin;
        }
    }
    par_rows(out, rows, head_dim, |block, first_row| {
        for (r, orow) in block.chunks_mut(head_dim).enumerate() {
            let xrow = &x[(first_row + r) * head_dim..(first_row + r + 1) * head_dim];
            let p = if seq_len == 1 {
                0
            } else {
                ((first_row + r) / heads) % seq_len
            };
            let t = &table[p * pairs * 2..(p + 1) * pairs * 2];
            for i in 0..pairs {
                let (cos, sin) = (t[i * 2], t[i * 2 + 1]);
                let (x0, x1) = (xrow[2 * i], xrow[2 * i + 1]);
                orow[2 * i] = x0 * cos - x1 * sin;
                orow[2 * i + 1] = x0 * sin + x1 * cos;
            }
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests_framework {
    use super::*;

    fn approx(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tol, "{x} vs {y}");
        }
    }

    #[test]
    fn op_codes_match_kernel_header() {
        // MOREL_BIN_*/MOREL_UN_* in kernels/hip/morel_flow_kernels.h.
        assert_eq!((BIN_ADD, BIN_SUB, BIN_MUL, BIN_DIV), (0, 1, 2, 3));
        assert_eq!(
            [
                UN_ADD_SCALAR,
                UN_SUB_SCALAR,
                UN_MUL_SCALAR,
                UN_DIV_SCALAR,
                UN_POW_SCALAR,
                UN_NEG,
                UN_ABS,
                UN_TANH,
                UN_SIGMOID,
                UN_SILU,
                UN_RELU,
                UN_GELU,
                UN_EXP,
                UN_LOG,
                UN_SQRT,
                UN_RSQRT,
                UN_CLAMP,
                UN_BF16_ROUND
            ],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
        );
    }

    #[test]
    fn broadcast_binary_and_backward_known_values() {
        // a [2,1] [[1],[2]], b [3] [10,20,30] -> out [2,3]
        let a = [1.0, 2.0];
        let b = [10.0, 20.0, 30.0];
        let mut out = [0.0; 6];
        broadcast_binary(&a, &b, &mut out, &[2, 3], &[1, 0], &[0, 1], BIN_MUL).unwrap();
        approx(&out, &[10.0, 20.0, 30.0, 20.0, 40.0, 60.0], 1e-6);
        let g = [1.0; 6];
        let mut da = [0.0; 6];
        let mut db = [0.0; 6];
        broadcast_binary_backward(
            &a,
            &b,
            &g,
            Some(&mut da),
            Some(&mut db),
            &[2, 3],
            &[1, 0],
            &[0, 1],
            BIN_MUL,
        )
        .unwrap();
        approx(&da, &[10.0, 20.0, 30.0, 10.0, 20.0, 30.0], 1e-6);
        approx(&db, &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0], 1e-6);
        // Reduce da/db to operand shapes: da->[2,1] row sums, db->[3] col sums.
        let mut da_r = [0.0; 2];
        reduce_to_shape(&da, &[2, 3], &mut da_r, &[2, 1]).unwrap();
        approx(&da_r, &[60.0, 60.0], 1e-6);
        let mut db_r = [0.0; 3];
        reduce_to_shape(&db, &[2, 3], &mut db_r, &[3]).unwrap();
        approx(&db_r, &[3.0, 3.0, 3.0], 1e-6);
    }

    #[test]
    fn unary_and_backward_known_values() {
        let x = [0.0, 1.0, -1.0];
        let mut y = [0.0; 3];
        unary(&x, &mut y, UN_SILU, 0.0, 0.0, 0.0).unwrap();
        approx(&y, &[0.0, 0.73106, -0.26894], 1e-5);
        let mut dx = [0.0; 3];
        unary_backward(&x, &y, &[1.0; 3], &mut dx, UN_SILU, 0.0, 0.0, 0.0).unwrap();
        // silu'(0)=0.5; silu'(1)=s+1*s*(1-s), s=0.73106 -> 0.92767
        approx(&dx[..2], &[0.5, 0.92767], 1e-5);
        let mut y2 = [0.0; 3];
        unary(&x, &mut y2, UN_CLAMP, -0.5, 0.5, 0.0).unwrap();
        approx(&y2, &[0.0, 0.5, -0.5], 1e-6);
    }

    #[test]
    fn strided_copy_reduce_cumsum_tril_known_values() {
        // Narrow-like: src [3,4], take rows 1..3 cols 1..3 -> [2,2]
        let src: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let mut dst = [0.0; 4];
        strided_copy(&src, &mut dst, &[2, 2], &[4, 1], &[2, 1], 5, 0, 1.0).unwrap();
        approx(&dst, &[5.0, 6.0, 9.0, 10.0], 1e-6);

        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // [2,3,1]
        let mut out = [0.0; 2];
        reduce_dim(&x, &mut out, 2, 3, 1, true).unwrap();
        approx(&out, &[2.0, 5.0], 1e-6);

        let mut cs = [0.0; 6];
        cumsum(&x, &mut cs, 2, 3, 1, false).unwrap();
        approx(&cs, &[1.0, 3.0, 6.0, 4.0, 9.0, 15.0], 1e-6);
        let mut rcs = [0.0; 6];
        cumsum(&x, &mut rcs, 2, 3, 1, true).unwrap();
        approx(&rcs, &[6.0, 5.0, 3.0, 15.0, 11.0, 6.0], 1e-6);

        let mut masked = [0.0; 9];
        tril_mask(&[1.0; 9], &mut masked, 1, 3, 3, 0, -9.0, 0).unwrap();
        approx(
            &masked,
            &[1.0, -9.0, -9.0, 1.0, 1.0, -9.0, 1.0, 1.0, 1.0],
            1e-6,
        );
        let mut grad_masked = [0.0; 9];
        tril_mask(&[1.0; 9], &mut grad_masked, 1, 3, 3, 0, -9.0, 1).unwrap();
        approx(
            &grad_masked,
            &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
            1e-6,
        );
    }

    #[test]
    fn triangular_solve_and_gemm_ex_known_values() {
        // A [[2,0],[1,3]], B [[4],[11]] -> X [[2],[3]]
        let a = [2.0, 0.0, 1.0, 3.0];
        let b = [4.0, 11.0];
        let mut x = [0.0; 2];
        triangular_solve(&a, &b, &mut x, 1, 2, 1, true, false).unwrap();
        approx(&x, &[2.0, 3.0], 1e-6);
        // Upper with trans_a: A^T is upper [[2,1],[0,3]]; solve A^T X = B
        // -> x1 = 11/3, x0 = (4 - 11/3)/2 = 1/6.
        let mut x2 = [0.0; 2];
        triangular_solve(&a, &b, &mut x2, 1, 2, 1, false, true).unwrap();
        approx(&x2, &[1.0 / 6.0, 11.0 / 3.0], 1e-6);

        // trans_a: a stored [k,m]=[3,2], a^T [2,3] @ b [3,2]
        // a^T = [[1,2,3],[4,5,6]] (a = [[1,4],[2,5],[3,6]])
        let a_t = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
        let b2 = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut out = [0.0; 4];
        gemm_ex(&a_t, &b2, &mut out, 2, 2, 3, true, false, &[], &[], &[]).unwrap();
        approx(&out, &[58.0, 64.0, 139.0, 154.0], 1e-6);
        // Broadcast batch: a [1,2,2] identity-ish, b [2,2,2]
        let a3 = [1.0, 0.0, 0.0, 2.0];
        let b3 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut out3 = [0.0; 8];
        gemm_ex(&a3, &b3, &mut out3, 2, 2, 2, false, false, &[2], &[0], &[4]).unwrap();
        approx(&out3, &[1.0, 2.0, 6.0, 8.0, 5.0, 6.0, 14.0, 16.0], 1e-6);
    }

    #[test]
    fn backward_references_finite_difference() {
        // rms_norm backward vs finite differences of rms_norm.
        let x = [0.5, -1.0, 2.0, 0.25, 1.5, -0.75]; // [2,3]
        let w = [1.0, 0.5, -0.5];
        let g = [0.3, -0.2, 0.7, 1.0, -0.4, 0.9];
        let mut dx = [0.0; 6];
        let mut dw = [0.0; 3];
        rms_norm_backward(&x, &w, &g, Some(&mut dx), Some(&mut dw), 2, 3, 1e-6).unwrap();
        let loss = |x: &[f32], w: &[f32]| -> f32 {
            let mut out = [0.0; 6];
            rms_norm(x, w, &mut out, 2, 3, 1e-6).unwrap();
            out.iter().zip(&g).map(|(o, gi)| o * gi).sum()
        };
        let eps = 1e-3;
        for i in 0..6 {
            let mut xp = x;
            xp[i] += eps;
            let mut xm = x;
            xm[i] -= eps;
            let numeric = (loss(&xp, &w) - loss(&xm, &w)) / (2.0 * eps);
            assert!((dx[i] - numeric).abs() < 2e-3, "dx[{i}] {} vs {numeric}", dx[i]);
        }
        for i in 0..3 {
            let mut wp = w;
            wp[i] += eps;
            let mut wm = w;
            wm[i] -= eps;
            let numeric = (loss(&x, &wp) - loss(&x, &wm)) / (2.0 * eps);
            assert!((dw[i] - numeric).abs() < 2e-3, "dw[{i}] {} vs {numeric}", dw[i]);
        }

        // fused backward: dx == dresidual.
        let mut fdx = [0.0; 6];
        let mut fdr = [0.0; 6];
        fused_add_rms_norm_backward(
            &x,
            &w,
            &g,
            Some(&mut fdx),
            Some(&mut fdr),
            None,
            2,
            3,
            1e-6,
        )
        .unwrap();
        approx(&fdx, &dx, 1e-6);
        approx(&fdr, &dx, 1e-6);

        // softmax / log_softmax / l2 backward spot checks via FD.
        let x2 = [0.2, -0.5, 1.0, 0.7];
        let g2 = [1.0, -0.3, 0.5, 0.2];
        let mut y = [0.0; 4];
        softmax_rows(&x2, &mut y, 1, 4).unwrap();
        let mut sdx = [0.0; 4];
        softmax_backward(&y, &g2, &mut sdx, 1, 4).unwrap();
        let mut ly = [0.0; 4];
        log_softmax_rows(&x2, &mut ly, 1, 4).unwrap();
        approx(&ly, &y.iter().map(|v| v.ln()).collect::<Vec<_>>(), 1e-6);
        let mut ldx = [0.0; 4];
        log_softmax_backward(&ly, &g2, &mut ldx, 1, 4).unwrap();
        let mut ny = [0.0; 4];
        l2_normalize_rows(&x2, &mut ny, 1, 4).unwrap();
        let norm = ny.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
        let mut ndx = [0.0; 4];
        l2_normalize_backward(&x2, &ny, &g2, &mut ndx, 1, 4).unwrap();
        for i in 0..4 {
            let mut xp = x2;
            xp[i] += eps;
            let mut xm = x2;
            xm[i] -= eps;
            let f = |xx: &[f32], kind: u32| -> f32 {
                let mut out = [0.0; 4];
                match kind {
                    0 => softmax_rows(xx, &mut out, 1, 4).unwrap(),
                    1 => log_softmax_rows(xx, &mut out, 1, 4).unwrap(),
                    _ => l2_normalize_rows(xx, &mut out, 1, 4).unwrap(),
                }
                out.iter().zip(&g2).map(|(o, gi)| o * gi).sum()
            };
            for (kind, analytic) in [(0, sdx[i]), (1, ldx[i]), (2, ndx[i])] {
                let numeric = (f(&xp, kind) - f(&xm, kind)) / (2.0 * eps);
                assert!(
                    (analytic - numeric).abs() < 2e-3,
                    "kind {kind} elem {i}: {analytic} vs {numeric}"
                );
            }
        }
    }

    #[test]
    fn embedding_and_cross_entropy_references() {
        let g = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 3 rows dim 2
        let mut dw = [0.0; 6]; // vocab 3
        embedding_backward(&g, &[2, 0, 2], &mut dw, 2).unwrap();
        approx(&dw, &[3.0, 4.0, 0.0, 0.0, 6.0, 8.0], 1e-6);

        let logits = [1.0, 2.0, 3.0, 0.0, 0.0, 0.0];
        let mut probs = [0.0; 6];
        let mut row_loss = [0.0; 2];
        cross_entropy(&logits, &[2, 1], &mut probs, &mut row_loss, 2, 3).unwrap();
        // Row 2 uniform: loss log 3.
        assert!((row_loss[1] - 3.0f32.ln()).abs() < 1e-6);
        let mut dl = [0.0; 6];
        cross_entropy_backward(&probs, &[2, 1], 1.0, &mut dl, 2, 3).unwrap();
        // Row sums of dlogits are 0 (probs sum 1, one-hot sum 1).
        assert!(dl[..3].iter().sum::<f32>().abs() < 1e-6);
        assert!(dl[3..].iter().sum::<f32>().abs() < 1e-6);
        approx(&dl[3..], &[1.0 / 6.0, -1.0 / 3.0, 1.0 / 6.0], 1e-6);

        // RoPE inverse undoes forward.
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut y = [0.0; 8];
        rope_signed(&x, &mut y, 2, 1, 2, 4, 0, 1).unwrap();
        let mut back = [0.0; 8];
        rope_signed(&y, &mut back, 2, 1, 2, 4, 0, -1).unwrap();
        approx(&back, &x, 1e-6);
    }
}

// ---------------------------------------------------------------------------
// bf16 cast references (autocast conversion points).
// ---------------------------------------------------------------------------

/// f32 -> bf16 bits (round-to-nearest-even).
/// Mirrors `morel_flow_cast_f32_to_bf16`.


pub fn cast_f32_to_bf16(x: &[f32], out: &mut [u16]) -> Result<()> {
    check_len(x.len(), out.len())?;
    crate::bf16::convert_f32_to_bf16_bits::<false>(x, out);
    Ok(())
}

/// bf16 bits -> f32 (exact widening).
/// Mirrors `morel_flow_cast_bf16_to_f32`.


pub fn cast_bf16_to_f32(x: &[u16], out: &mut [f32]) -> Result<()> {
    check_len(x.len(), out.len())?;
    crate::bf16::convert_bf16_bits_to_f32(x, out);
    Ok(())
}

// ---------------------------------------------------------------------------
// Fused elementwise-chain references.
// ---------------------------------------------------------------------------

/// Mirrors `morel_flow_qkv_tanh_split_heads_f32`.
#[allow(clippy::too_many_arguments)]

#[allow(clippy::too_many_arguments)]
pub fn qkv_tanh_split_heads(
    x: &[f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    batch: usize,
    seq: usize,
    heads: usize,
    dh: usize,
) -> Result<()> {
    let d = heads * dh;
    check_len(batch * seq * 3 * d, x.len())?;
    check_len(batch * heads * seq * dh, q.len())?;
    check_len(q.len(), k.len())?;
    check_len(q.len(), v.len())?;
    // Parallel over batch blocks (dst layout [b,h,t,dh] splits by b).
    let chunk_b = chunk_len(batch * heads * seq * dh, heads * seq * dh, PAR_MIN_ELEMS)
        / (heads * seq * dh);
    let avx2 = has_avx2_fma();
    let run = |x: &[f32], q: &mut [f32], k: &mut [f32], v: &mut [f32], nb: usize| {
        for b in 0..nb {
            for h in 0..heads {
                for t in 0..seq {
                    let src = ((b * seq + t) * 3 * d) + h * dh;
                    let dst = ((b * heads + h) * seq + t) * dh;
                    #[cfg(target_arch = "x86_64")]
                    if avx2 {
                        // SAFETY: avx2+fma runtime-detected.
                        unsafe {
                            tanh_slice_avx2(&x[src..src + dh], &mut q[dst..dst + dh]);
                            tanh_slice_avx2(&x[src + d..src + d + dh], &mut k[dst..dst + dh]);
                        }
                    } else {
                        tanh_slice(&x[src..src + dh], &mut q[dst..dst + dh]);
                        tanh_slice(&x[src + d..src + d + dh], &mut k[dst..dst + dh]);
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        tanh_slice(&x[src..src + dh], &mut q[dst..dst + dh]);
                        tanh_slice(&x[src + d..src + d + dh], &mut k[dst..dst + dh]);
                    }
                    v[dst..dst + dh].copy_from_slice(&x[src + 2 * d..src + 2 * d + dh]);
                }
            }
        }
    };
    if chunk_b >= batch {
        run(x, q, k, v, batch);
    } else {
        std::thread::scope(|scope| {
            for (((xc, qc), kc), vc) in x
                .chunks(chunk_b * seq * 3 * d)
                .zip(q.chunks_mut(chunk_b * heads * seq * dh))
                .zip(k.chunks_mut(chunk_b * heads * seq * dh))
                .zip(v.chunks_mut(chunk_b * heads * seq * dh))
            {
                let run = &run;
                let nb = qc.len() / (heads * seq * dh);
                scope.spawn(move || run(xc, qc, kc, vc, nb));
            }
        });
    }
    Ok(())
}

/// Mirrors `morel_flow_qkv_tanh_split_heads_backward_f32`.
#[allow(clippy::too_many_arguments)]

#[allow(clippy::too_many_arguments)]
pub fn qkv_tanh_split_heads_backward(
    dq: &[f32],
    dk: &[f32],
    dv: &[f32],
    q: &[f32],
    k: &[f32],
    dx: &mut [f32],
    batch: usize,
    seq: usize,
    heads: usize,
    dh: usize,
) -> Result<()> {
    let d = heads * dh;
    check_len(batch * seq * 3 * d, dx.len())?;
    check_len(batch * heads * seq * dh, dq.len())?;
    let chunk_b = chunk_len(batch * seq * 3 * d, seq * 3 * d, PAR_MIN_ELEMS) / (seq * 3 * d);
    let run = |dq: &[f32], dk: &[f32], dv: &[f32], q: &[f32], k: &[f32], dx: &mut [f32], nb: usize| {
        for b in 0..nb {
            for h in 0..heads {
                for t in 0..seq {
                    let dst = ((b * seq + t) * 3 * d) + h * dh;
                    let src = ((b * heads + h) * seq + t) * dh;
                    for i in 0..dh {
                        dx[dst + i] = dq[src + i] * (1.0 - q[src + i] * q[src + i]);
                        dx[dst + d + i] = dk[src + i] * (1.0 - k[src + i] * k[src + i]);
                        dx[dst + 2 * d + i] = dv[src + i];
                    }
                }
            }
        }
    };
    if chunk_b >= batch {
        run(dq, dk, dv, q, k, dx, batch);
    } else {
        std::thread::scope(|scope| {
            for (((((dqc, dkc), dvc), qc), kc), dxc) in dq
                .chunks(chunk_b * heads * seq * dh)
                .zip(dk.chunks(chunk_b * heads * seq * dh))
                .zip(dv.chunks(chunk_b * heads * seq * dh))
                .zip(q.chunks(chunk_b * heads * seq * dh))
                .zip(k.chunks(chunk_b * heads * seq * dh))
                .zip(dx.chunks_mut(chunk_b * seq * 3 * d))
            {
                let run = &run;
                let nb = dxc.len() / (seq * 3 * d);
                scope.spawn(move || run(dqc, dkc, dvc, qc, kc, dxc, nb));
            }
        });
    }
    Ok(())
}

/// Mirrors `morel_flow_split_silu_mul_f32`.

pub fn split_silu_mul(
    gu: &[f32],
    out: &mut [f32],
    rows: usize,
    hidden: usize,
) -> Result<()> {
    check_len(rows * 2 * hidden, gu.len())?;
    check_len(rows * hidden, out.len())?;
    let avx2 = has_avx2_fma();
    par_rows(out, rows, hidden, |block, first_row| {
        for (r, orow) in block.chunks_mut(hidden).enumerate() {
            let grow = &gu[(first_row + r) * 2 * hidden..(first_row + r) * 2 * hidden + hidden];
            let urow = &gu[(first_row + r) * 2 * hidden + hidden..(first_row + r + 1) * 2 * hidden];
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: avx2+fma runtime-detected.
                unsafe { silu_mul_slice_avx2(grow, urow, orow) };
                continue;
            }
            let _ = avx2;
            silu_mul_slice(grow, urow, orow);
        }
    });
    Ok(())
}

/// Mirrors `morel_flow_split_silu_mul_backward_f32`.

pub fn split_silu_mul_backward(
    gu: &[f32],
    grad_out: &[f32],
    dgu: &mut [f32],
    rows: usize,
    hidden: usize,
) -> Result<()> {
    check_len(rows * 2 * hidden, gu.len())?;
    check_len(rows * hidden, grad_out.len())?;
    check_len(gu.len(), dgu.len())?;
    #[inline(always)]
    fn row(gu: &[f32], g: &[f32], dgu: &mut [f32], hidden: usize) {
        for i in 0..hidden {
            let gate = gu[i];
            let s = sigmoid_approx(gate);
            dgu[i] = g[i] * gu[hidden + i] * (s + gate * s * (1.0 - s));
            dgu[hidden + i] = g[i] * gate * s;
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn row_avx2(gu: &[f32], g: &[f32], dgu: &mut [f32], hidden: usize) {
        row(gu, g, dgu, hidden)
    }
    let avx2 = has_avx2_fma();
    par_rows(dgu, rows, 2 * hidden, |block, first_row| {
        for (r, drow) in block.chunks_mut(2 * hidden).enumerate() {
            let gurow = &gu[(first_row + r) * 2 * hidden..(first_row + r + 1) * 2 * hidden];
            let grow = &grad_out[(first_row + r) * hidden..(first_row + r + 1) * hidden];
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: avx2+fma runtime-detected.
                unsafe { row_avx2(gurow, grow, drow, hidden) };
                continue;
            }
            let _ = avx2;
            row(gurow, grow, drow, hidden);
        }
    });
    Ok(())
}

/// Mirrors `morel_flow_tap_conv_f32`.

pub fn tap_conv(
    v: &[f32],
    taps: &[f32],
    out: &mut [f32],
    batch: usize,
    seq: usize,
    dim: usize,
) -> Result<()> {
    check_len(batch * seq * dim, v.len())?;
    check_len(3 * dim, taps.len())?;
    check_len(v.len(), out.len())?;
    par_rows(out, batch, seq * dim, |block, first_b| {
        for (r, oblock) in block.chunks_mut(seq * dim).enumerate() {
            let b = first_b + r;
            for t in 0..seq {
                let idx = (b * seq + t) * dim;
                let orow = &mut oblock[t * dim..(t + 1) * dim];
                for i in 0..dim {
                    let mut acc = taps[i] * v[idx + i];
                    if t >= 1 {
                        acc += taps[dim + i] * v[idx - dim + i];
                    }
                    if t >= 2 {
                        acc += taps[2 * dim + i] * v[idx - 2 * dim + i];
                    }
                    orow[i] = acc;
                }
            }
        }
    });
    Ok(())
}

/// Mirrors `morel_flow_tap_conv_backward_f32`.
#[allow(clippy::too_many_arguments)]

#[allow(clippy::too_many_arguments)]
pub fn tap_conv_backward(
    v: &[f32],
    taps: &[f32],
    grad_out: &[f32],
    dv: Option<&mut [f32]>,
    dtaps: Option<&mut [f32]>,
    batch: usize,
    seq: usize,
    dim: usize,
) -> Result<()> {
    check_len(batch * seq * dim, v.len())?;
    check_len(3 * dim, taps.len())?;
    check_len(v.len(), grad_out.len())?;
    if let Some(dv) = dv {
        check_len(v.len(), dv.len())?;
        par_rows(dv, batch, seq * dim, |block, first_b| {
            for (r, dblock) in block.chunks_mut(seq * dim).enumerate() {
                let b = first_b + r;
                for t in 0..seq {
                    let idx = (b * seq + t) * dim;
                    let drow = &mut dblock[t * dim..(t + 1) * dim];
                    for i in 0..dim {
                        let mut acc = taps[i] * grad_out[idx + i];
                        if t + 1 < seq {
                            acc += taps[dim + i] * grad_out[idx + dim + i];
                        }
                        if t + 2 < seq {
                            acc += taps[2 * dim + i] * grad_out[idx + 2 * dim + i];
                        }
                        drow[i] = acc;
                    }
                }
            }
        });
    }
    if let Some(dtaps) = dtaps {
        check_len(3 * dim, dtaps.len())?;
        for tap in 0..3 {
            let seg = &mut dtaps[tap * dim..(tap + 1) * dim];
            par_chunks_mut(seg, 1, PAR_MIN_ELEMS, |chunk, start| {
                chunk.fill(0.0);
                for b in 0..batch {
                    for t in tap..seq {
                        let g = &grad_out[(b * seq + t) * dim + start
                            ..(b * seq + t) * dim + start + chunk.len()];
                        let vv = &v[(b * seq + (t - tap)) * dim + start
                            ..(b * seq + (t - tap)) * dim + start + chunk.len()];
                        for j in 0..chunk.len() {
                            chunk[j] += g[j] * vv[j];
                        }
                    }
                }
            });
        }
    }
    Ok(())
}

/// Mirrors `morel_flow_rope_bhtd_f32` (sign -1 = inverse rotation).
#[allow(clippy::too_many_arguments)]

#[allow(clippy::too_many_arguments)]
pub fn rope_bhtd_signed(
    x: &[f32],
    out: &mut [f32],
    batch: usize,
    heads: usize,
    seq: usize,
    dh: usize,
    pos_offset: usize,
    sign: i32,
) -> Result<()> {
    check_len(batch * heads * seq * dh, x.len())?;
    check_len(x.len(), out.len())?;
    let pairs = dh / 2;
    let mut table = vec![0.0f32; seq * pairs * 2];
    for t in 0..seq {
        for pair in 0..pairs {
            let freq = 10000f32.powf(-2.0 * pair as f32 / dh as f32);
            let angle = (pos_offset + t) as f32 * freq;
            table[(t * pairs + pair) * 2] = angle.cos();
            table[(t * pairs + pair) * 2 + 1] = sign as f32 * angle.sin();
        }
    }
    par_rows(out, batch * heads * seq, dh, |block, first_row| {
        for (r, orow) in block.chunks_mut(dh).enumerate() {
            let t = (first_row + r) % seq;
            let xrow = &x[(first_row + r) * dh..(first_row + r + 1) * dh];
            let tab = &table[t * pairs * 2..(t + 1) * pairs * 2];
            for pair in 0..pairs {
                let (c, s) = (tab[pair * 2], tab[pair * 2 + 1]);
                let (x0, x1) = (xrow[2 * pair], xrow[2 * pair + 1]);
                orow[2 * pair] = x0 * c - x1 * s;
                orow[2 * pair + 1] = x0 * s + x1 * c;
            }
        }
    });
    Ok(())
}

/// Mirrors `morel_flow_delta_chunk_prepare_f32`.
#[allow(clippy::too_many_arguments)]

#[allow(clippy::too_many_arguments)]
pub fn delta_chunk_prepare(
    logd: &[f32],
    gram: &[f32],
    beta: &[f32],
    l_out: &mut [f32],
    ratio_out: &mut [f32],
    batch: usize,
    heads: usize,
    chunk: usize,
) -> Result<()> {
    check_len(batch * heads * chunk, logd.len())?;
    check_len(batch * heads * chunk * chunk, gram.len())?;
    check_len(batch * chunk, beta.len())?;
    check_len(gram.len(), l_out.len())?;
    check_len(gram.len(), ratio_out.len())?;
    #[inline(always)]
    fn bh_block(
        logd: &[f32],
        gram: &[f32],
        beta: &[f32],
        l_out: &mut [f32],
        ratio_out: &mut [f32],
        chunk: usize,
    ) {
        for i in 0..chunk {
            for j in 0..chunk {
                let idx = i * chunk + j;
                let diff = logd[i] - logd[j];
                let ratio_strict = if i > j { exp_approx(diff) } else { 0.0 };
                l_out[idx] = gram[idx] * ratio_strict * beta[j]
                    + if i == j { 1.0001 } else { 0.0 };
                ratio_out[idx] = if i >= j { exp_approx(diff) } else { 0.0 };
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn bh_block_avx2(
        logd: &[f32],
        gram: &[f32],
        beta: &[f32],
        l_out: &mut [f32],
        ratio_out: &mut [f32],
        chunk: usize,
    ) {
        bh_block(logd, gram, beta, l_out, ratio_out, chunk)
    }
    let avx2 = has_avx2_fma();
    let bh_total = batch * heads;
    let chunk_bh = chunk_len(bh_total * chunk * chunk, chunk * chunk, PAR_MIN_ELEMS)
        / (chunk * chunk);
    let run = |l_out: &mut [f32], ratio_out: &mut [f32], first_bh: usize| {
        for (r, (lblock, rblock)) in l_out
            .chunks_mut(chunk * chunk)
            .zip(ratio_out.chunks_mut(chunk * chunk))
            .enumerate()
        {
            let bh = first_bh + r;
            let b = bh / heads;
            let args = (
                &logd[bh * chunk..(bh + 1) * chunk],
                &gram[bh * chunk * chunk..(bh + 1) * chunk * chunk],
                &beta[b * chunk..(b + 1) * chunk],
            );
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: avx2+fma runtime-detected.
                unsafe { bh_block_avx2(args.0, args.1, args.2, lblock, rblock, chunk) };
                continue;
            }
            let _ = avx2;
            bh_block(args.0, args.1, args.2, lblock, rblock, chunk);
        }
    };
    if chunk_bh >= bh_total {
        run(l_out, ratio_out, 0);
    } else {
        std::thread::scope(|scope| {
            for (idx, (lc, rc)) in l_out
                .chunks_mut(chunk_bh * chunk * chunk)
                .zip(ratio_out.chunks_mut(chunk_bh * chunk * chunk))
                .enumerate()
            {
                let run = &run;
                scope.spawn(move || run(lc, rc, idx * chunk_bh));
            }
        });
    }
    Ok(())
}

/// Mirrors `morel_flow_delta_chunk_prepare_backward_f32`.
#[allow(clippy::too_many_arguments)]

#[allow(clippy::too_many_arguments)]
pub fn delta_chunk_prepare_backward(
    logd: &[f32],
    gram: &[f32],
    beta: &[f32],
    dl: &[f32],
    dratio: &[f32],
    dgram: Option<&mut [f32]>,
    dlogd: Option<&mut [f32]>,
    dbeta: Option<&mut [f32]>,
    batch: usize,
    heads: usize,
    chunk: usize,
) -> Result<()> {
    check_len(batch * heads * chunk, logd.len())?;
    check_len(batch * heads * chunk * chunk, gram.len())?;
    check_len(batch * chunk, beta.len())?;
    check_len(gram.len(), dl.len())?;
    check_len(gram.len(), dratio.len())?;
    if let Some(dgram) = dgram {
        check_len(gram.len(), dgram.len())?;
        par_rows(dgram, batch * heads, chunk * chunk, |block, first_bh| {
            for (r, dblock) in block.chunks_mut(chunk * chunk).enumerate() {
                let bh = first_bh + r;
                let b = bh / heads;
                for i in 0..chunk {
                    for j in 0..chunk {
                        let idx = i * chunk + j;
                        dblock[idx] = if i > j {
                            dl[bh * chunk * chunk + idx]
                                * exp_approx(logd[bh * chunk + i] - logd[bh * chunk + j])
                                * beta[b * chunk + j]
                        } else {
                            0.0
                        };
                    }
                }
            }
        });
    }
    if let Some(dlogd) = dlogd {
        check_len(logd.len(), dlogd.len())?;
        par_rows(dlogd, batch * heads, chunk, |block, first_bh| {
            for (r, drow) in block.chunks_mut(chunk).enumerate() {
                let bh = first_bh + r;
                let b = bh / heads;
                for i in 0..chunk {
                    let li = logd[bh * chunk + i];
                    let mut acc = 0.0f32;
                    for j in 0..chunk {
                        let lj = logd[bh * chunk + j];
                        let ij = bh * chunk * chunk + i * chunk + j;
                        let ji = bh * chunk * chunk + j * chunk + i;
                        if i > j {
                            acc += dl[ij] * gram[ij] * beta[b * chunk + j]
                                * exp_approx(li - lj);
                        }
                        if i >= j {
                            acc += dratio[ij] * exp_approx(li - lj);
                        }
                        if j > i {
                            acc -= dl[ji] * gram[ji] * beta[b * chunk + i]
                                * exp_approx(lj - li);
                        }
                        if j >= i {
                            acc -= dratio[ji] * exp_approx(lj - li);
                        }
                    }
                    drow[i] = acc;
                }
            }
        });
    }
    if let Some(dbeta) = dbeta {
        check_len(beta.len(), dbeta.len())?;
        par_rows(dbeta, batch, chunk, |block, first_b| {
            for (r, drow) in block.chunks_mut(chunk).enumerate() {
                let b = first_b + r;
                for j in 0..chunk {
                    let mut acc = 0.0f32;
                    for h in 0..heads {
                        let bh = b * heads + h;
                        for i in (j + 1)..chunk {
                            let ij = bh * chunk * chunk + i * chunk + j;
                            acc += dl[ij]
                                * gram[ij]
                                * exp_approx(logd[bh * chunk + i] - logd[bh * chunk + j]);
                        }
                    }
                    drow[j] = acc;
                }
            }
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Delta-rule chunkwise reference (the fused-kernel target).
//
// This is the exact math of models::MoreLBlock::gdn_memory, flattened
// to [B*H, T, dh] with beta shared over heads ([B, T]) and alpha per
// head ([B*H, T]). It is the correctness target for a future fused
// chunkwise HIP kernel (one workgroup per (b,h), state in registers/
// LDS, chunk loop inside the kernel) and for the composed Tensor
// path. The composed path today launches, per chunk per layer,
// roughly: log+cumsum+exp (3), ratio/L construction (now 1 fused
// prepare kernel + gram GEMM), rhs (GEMM+mul+sub), triangular solve,
// be mul, readout (2 GEMM + mul + mul + add), state update (div +
// reshape mul + mul + GEMM + add) — about 15 launches and several
// [B,H,C,C]/[B,H,C,dh] HBM round-trips per chunk. A fused kernel
// would keep gram/L/e/be in LDS (C=128, dh=64: L is 128x128 f32 =
// 64 KiB, at the LDS limit; bf16 L halves that) and leave only the
// GEMMs (gram, u@S, q@S, q@u^T, u^T@be) as separate WMMA launches,
// or fold those in too. That kernel is NOT implemented yet; this
// reference + delta_chunk_prepare are the landed steps.
// ---------------------------------------------------------------------------

/// Chunkwise gated delta rule reference. `q`/`k`/`v`: [B*H, T, dh]
/// (k is L2-normalized inside, q is not scaled — decayaf qscale=1);
/// `beta`: [B, T]; `alpha`: [B*H, T]; `state`: [B*H, dh, dh]
/// in/out; `out`: [B*H, T, dh].
#[allow(clippy::too_many_arguments)]

#[allow(clippy::too_many_arguments)]
pub fn delta_chunkwise(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    alpha: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    batch: usize,
    heads: usize,
    seq: usize,
    dh: usize,
    chunk: usize,
) -> Result<()> {
    let bh_total = batch * heads;
    check_len(bh_total * seq * dh, q.len())?;
    check_len(q.len(), k.len())?;
    check_len(q.len(), v.len())?;
    check_len(batch * seq, beta.len())?;
    check_len(bh_total * seq, alpha.len())?;
    check_len(bh_total * dh * dh, state.len())?;
    check_len(q.len(), out.len())?;
    assert!(chunk > 0, "delta_chunkwise: chunk must be > 0");

    // u = l2_normalize(k) per (bh, t), parallel over rows.
    let mut u = vec![0.0f32; k.len()];
    l2_normalize_rows(k, &mut u, bh_total * seq, dh)?;

    // Parallel over (b,h); each head walks its chunks sequentially,
    // using the packed GEMM (single-threaded) for gram/readout/state.
    let chunk_bh = chunk_len(bh_total * seq * dh, seq * dh, PAR_MIN_ELEMS) / (seq * dh);
    let run = |out: &mut [f32], state: &mut [f32], first_bh: usize| {
        let max_len = chunk.min(seq);
        let mut logd = vec![0.0f32; max_len];
        let mut d = vec![0.0f32; max_len];
        let mut gram = vec![0.0f32; max_len * max_len];
        let mut l_mat = vec![0.0f32; max_len * max_len];
        let mut ratio = vec![0.0f32; max_len * max_len];
        let mut e = vec![0.0f32; max_len * dh];
        let mut be = vec![0.0f32; max_len * dh];
        let mut tmp = vec![0.0f32; max_len * dh];
        let mut att = vec![0.0f32; max_len * max_len];
        let mut upd = vec![0.0f32; dh * dh];
        for (r, (oblock, sblock)) in out
            .chunks_mut(seq * dh)
            .zip(state.chunks_mut(dh * dh))
            .enumerate()
        {
            let bh = first_bh + r;
            let b = bh / heads;
            let mut start = 0;
            while start < seq {
                let len = chunk.min(seq - start);
                let base = (bh * seq + start) * dh;
                let u_c = &u[base..base + len * dh];
                let q_c = &q[base..base + len * dh];
                let v_c = &v[base..base + len * dh];
                let mut acc = 0.0f32;
                for t in 0..len {
                    acc += alpha[bh * seq + start + t].ln();
                    logd[t] = acc;
                    d[t] = acc.exp();
                }
                // gram = u @ u^T
                crate::cpu_simd::gemm_t(
                    u_c,
                    u_c,
                    &mut gram[..len * len],
                    len,
                    len,
                    dh,
                    false,
                    true,
                    1,
                );
                let beta_chunk = &beta[b * seq + start..b * seq + start + len];
                delta_chunk_prepare(
                    &logd[..len],
                    &gram[..len * len],
                    beta_chunk,
                    &mut l_mat[..len * len],
                    &mut ratio[..len * len],
                    1,
                    1,
                    len,
                )
                .unwrap();
                // rhs = v - d * (u @ S); e = L^{-1} rhs.
                crate::cpu_simd::gemm_t(
                    u_c,
                    sblock,
                    &mut e[..len * dh],
                    len,
                    dh,
                    dh,
                    false,
                    false,
                    1,
                );
                for i in 0..len {
                    for x in 0..dh {
                        e[i * dh + x] = v_c[i * dh + x] - d[i] * e[i * dh + x];
                    }
                }
                for i in 0..len {
                    for j in 0..i {
                        let lij = l_mat[i * len + j];
                        if lij != 0.0 {
                            for x in 0..dh {
                                e[i * dh + x] -= lij * e[j * dh + x];
                            }
                        }
                    }
                    let inv_diag = 1.0 / l_mat[i * len + i];
                    for x in 0..dh {
                        e[i * dh + x] *= inv_diag;
                    }
                }
                for i in 0..len {
                    for x in 0..dh {
                        be[i * dh + x] = beta_chunk[i] * e[i * dh + x];
                    }
                }
                // o = d*(q@S) + ((q u^T)*ratio) @ be
                crate::cpu_simd::gemm_t(
                    q_c,
                    sblock,
                    &mut tmp[..len * dh],
                    len,
                    dh,
                    dh,
                    false,
                    false,
                    1,
                );
                crate::cpu_simd::gemm_t(
                    q_c,
                    u_c,
                    &mut att[..len * len],
                    len,
                    len,
                    dh,
                    false,
                    true,
                    1,
                );
                for i in 0..len * len {
                    att[i] *= ratio[i];
                }
                crate::cpu_simd::gemm_t(
                    &att[..len * len],
                    &be[..len * dh],
                    &mut oblock[start * dh..(start + len) * dh],
                    len,
                    dh,
                    len,
                    false,
                    false,
                    1,
                );
                for i in 0..len {
                    for x in 0..dh {
                        oblock[(start + i) * dh + x] += d[i] * tmp[i * dh + x];
                    }
                }
                // S <- d_last * S + u^T @ (be * (d_last / d))
                let d_last = d[len - 1];
                for i in 0..len {
                    let scale = d_last / d[i];
                    for x in 0..dh {
                        be[i * dh + x] *= scale;
                    }
                }
                crate::cpu_simd::gemm_t(
                    u_c,
                    &be[..len * dh],
                    &mut upd,
                    dh,
                    dh,
                    len,
                    true,
                    false,
                    1,
                );
                for i in 0..dh * dh {
                    sblock[i] = d_last * sblock[i] + upd[i];
                }
                start += len;
            }
        }
    };
    if chunk_bh >= bh_total {
        run(out, state, 0);
    } else {
        std::thread::scope(|scope| {
            for (idx, (oc, sc)) in out
                .chunks_mut(chunk_bh * seq * dh)
                .zip(state.chunks_mut(chunk_bh * dh * dh))
                .enumerate()
            {
                let run = &run;
                scope.spawn(move || run(oc, sc, idx * chunk_bh));
            }
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests_fused {
    use super::*;

    fn pseudo(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
            })
            .collect()
    }

    #[test]
    fn fused_chain_references_and_backward_finite_diff() {
        // delta_chunk_prepare backward vs finite differences.
        let (batch, heads, chunk) = (1usize, 2usize, 3usize);
        let logd = vec![-0.1, -0.4, -0.9, -0.2, -0.5, -1.1];
        let gram = pseudo(batch * heads * chunk * chunk, 7);
        let beta = vec![0.3, 0.6, 0.2];
        let dl = pseudo(gram.len(), 8);
        let dratio = pseudo(gram.len(), 9);
        let loss = |logd: &[f32], gram: &[f32], beta: &[f32]| -> f32 {
            let mut l = vec![0.0; gram.len()];
            let mut r = vec![0.0; gram.len()];
            delta_chunk_prepare(logd, gram, beta, &mut l, &mut r, batch, heads, chunk)
                .unwrap();
            l.iter().zip(&dl).map(|(a, b)| a * b).sum::<f32>()
                + r.iter().zip(&dratio).map(|(a, b)| a * b).sum::<f32>()
        };
        let mut dgram = vec![0.0; gram.len()];
        let mut dlogd = vec![0.0; logd.len()];
        let mut dbeta = vec![0.0; beta.len()];
        delta_chunk_prepare_backward(
            &logd,
            &gram,
            &beta,
            &dl,
            &dratio,
            Some(&mut dgram),
            Some(&mut dlogd),
            Some(&mut dbeta),
            batch,
            heads,
            chunk,
        )
        .unwrap();
        let eps = 1e-3f32;
        let check = |name: &str, analytic: &[f32], numeric: Vec<f32>| {
            for (i, (a, n)) in analytic.iter().zip(&numeric).enumerate() {
                assert!(
                    (a - n).abs() <= 2e-3 + 2e-2 * n.abs(),
                    "{name}[{i}]: analytic {a} vs numeric {n}"
                );
            }
        };
        let numeric: Vec<f32> = (0..logd.len())
            .map(|i| {
                let mut p = logd.clone();
                p[i] += eps;
                let mut m = logd.clone();
                m[i] -= eps;
                (loss(&p, &gram, &beta) - loss(&m, &gram, &beta)) / (2.0 * eps)
            })
            .collect();
        check("dlogd", &dlogd, numeric);
        let numeric: Vec<f32> = (0..beta.len())
            .map(|i| {
                let mut p = beta.clone();
                p[i] += eps;
                let mut m = beta.clone();
                m[i] -= eps;
                (loss(&logd, &gram, &p) - loss(&logd, &gram, &m)) / (2.0 * eps)
            })
            .collect();
        check("dbeta", &dbeta, numeric);
        let numeric: Vec<f32> = (0..gram.len())
            .map(|i| {
                let mut p = gram.clone();
                p[i] += eps;
                let mut m = gram.clone();
                m[i] -= eps;
                (loss(&logd, &p, &beta) - loss(&logd, &m, &beta)) / (2.0 * eps)
            })
            .collect();
        check("dgram", &dgram, numeric);

        // tap_conv / split_silu_mul / qkv backward spot values via
        // the same finite-diff trick on a scalar loss.
        let v = pseudo(2 * 4 * 3, 11);
        let taps = pseudo(9, 12);
        let g = pseudo(v.len(), 13);
        let tap_loss = |v: &[f32], taps: &[f32]| -> f32 {
            let mut out = vec![0.0; v.len()];
            tap_conv(v, taps, &mut out, 2, 4, 3).unwrap();
            out.iter().zip(&g).map(|(a, b)| a * b).sum()
        };
        let mut dv = vec![0.0; v.len()];
        let mut dtaps = vec![0.0; taps.len()];
        tap_conv_backward(
            &v,
            &taps,
            &g,
            Some(&mut dv),
            Some(&mut dtaps),
            2,
            4,
            3,
        )
        .unwrap();
        let numeric: Vec<f32> = (0..taps.len())
            .map(|i| {
                let mut p = taps.clone();
                p[i] += eps;
                let mut m = taps.clone();
                m[i] -= eps;
                (tap_loss(&v, &p) - tap_loss(&v, &m)) / (2.0 * eps)
            })
            .collect();
        check("dtaps", &dtaps, numeric);
        let numeric: Vec<f32> = (0..v.len())
            .map(|i| {
                let mut p = v.clone();
                p[i] += eps;
                let mut m = v.clone();
                m[i] -= eps;
                (tap_loss(&p, &taps) - tap_loss(&m, &taps)) / (2.0 * eps)
            })
            .collect();
        check("dv", &dv, numeric);
    }

    #[test]
    fn delta_chunkwise_chunk_matches_stepwise() {
        // Chunked (C=4) vs stepwise (C=1) chunkwise math must agree
        // up to the 1.0001 diagonal regularization.
        let (batch, heads, seq, dh) = (1usize, 2usize, 8usize, 4usize);
        let bh = batch * heads;
        let q = pseudo(bh * seq * dh, 21);
        let k = pseudo(bh * seq * dh, 22);
        let v = pseudo(bh * seq * dh, 23);
        let beta: Vec<f32> = pseudo(batch * seq, 24)
            .iter()
            .map(|x| 0.5 + 0.3 * x)
            .collect();
        let alpha: Vec<f32> = pseudo(bh * seq, 25)
            .iter()
            .map(|x| 0.95 + 0.04 * x)
            .collect();
        let run = |chunk: usize| {
            let mut state = vec![0.0f32; bh * dh * dh];
            let mut out = vec![0.0f32; bh * seq * dh];
            delta_chunkwise(
                &q,
                &k,
                &v,
                &beta,
                &alpha,
                &mut state,
                &mut out,
                batch,
                heads,
                seq,
                dh,
                chunk,
            )
            .unwrap();
            (out, state)
        };
        let (out4, state4) = run(4);
        let (out1, state1) = run(1);
        for (i, (a, b)) in out4.iter().zip(&out1).enumerate() {
            assert!(
                (a - b).abs() <= 2e-3 + 2e-3 * b.abs(),
                "out[{i}]: chunk4 {a} vs chunk1 {b}"
            );
        }
        for (i, (a, b)) in state4.iter().zip(&state1).enumerate() {
            assert!(
                (a - b).abs() <= 2e-3 + 2e-3 * b.abs(),
                "state[{i}]: chunk4 {a} vs chunk1 {b}"
            );
        }
    }

    #[test]
    fn bf16_cast_roundtrip() {
        let x = vec![1.0f32, 1.1, -2.5, 0.333, 100.0];
        let mut bits = vec![0u16; x.len()];
        cast_f32_to_bf16(&x, &mut bits).unwrap();
        let mut back = vec![0.0f32; x.len()];
        cast_bf16_to_f32(&bits, &mut back).unwrap();
        for (a, b) in x.iter().zip(&back) {
            assert_eq!(*b, crate::tensor::f32_to_bf16_rounded(*a));
        }
    }
}

#[cfg(test)]
mod tests_simd_parallel {
    use super::*;

    fn pseudo(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    fn gemm_ref(a: &[f32], b: &[f32], m: usize, n: usize, k: usize, ta: bool, tb: bool) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    let av = if ta { a[kk * m + i] } else { a[i * k + kk] } as f64;
                    let bv = if tb { b[j * k + kk] } else { b[kk * n + j] } as f64;
                    acc += av * bv;
                }
                out[i * n + j] = acc as f32;
            }
        }
        out
    }

    #[test]
    fn gemm_matches_reference_odd_shapes_and_transposes() {
        for &(m, n, k) in &[(1, 1, 1), (3, 5, 7), (17, 33, 65), (64, 48, 80), (129, 65, 33)] {
            let a = pseudo(m * k, 100 + m as u64);
            let b = pseudo(k * n, 200 + n as u64);
            for ta in [false, true] {
                for tb in [false, true] {
                    let mut out = vec![0.0f32; m * n];
                    gemm_ex(&a, &b, &mut out, m, n, k, ta, tb, &[], &[], &[]).unwrap();
                    let want = gemm_ref(&a, &b, m, n, k, ta, tb);
                    for (i, (g, w)) in out.iter().zip(&want).enumerate() {
                        assert!(
                            (g - w).abs() <= 1e-4 + 1e-4 * w.abs(),
                            "m{m} n{n} k{k} ta{ta} tb{tb} idx{i}: {g} vs {w}"
                        );
                    }
                }
            }
        }
        // Large enough to take the parallel packed path.
        let (m, n, k) = (256, 320, 192);
        let a = pseudo(m * k, 7);
        let b = pseudo(k * n, 8);
        for tb in [false, true] {
            let mut out = vec![0.0f32; m * n];
            gemm(&a, &b, &mut out, m, n, k, tb).unwrap();
            let want = gemm_ref(&a, &b, m, n, k, false, tb);
            for (g, w) in out.iter().zip(&want) {
                assert!((g - w).abs() <= 1e-3 + 1e-4 * w.abs(), "{g} vs {w}");
            }
        }
        // Batched with broadcast batch dim.
        let (m, n, k) = (16, 24, 8);
        let a = pseudo(m * k, 9);
        let b = pseudo(3 * k * n, 10);
        let mut out = vec![0.0f32; 3 * m * n];
        gemm_ex(&a, &b, &mut out, m, n, k, false, false, &[3], &[0], &[k * n]).unwrap();
        for bi in 0..3 {
            let want = gemm_ref(&a, &b[bi * k * n..(bi + 1) * k * n], m, n, k, false, false);
            for (g, w) in out[bi * m * n..(bi + 1) * m * n].iter().zip(&want) {
                assert!((g - w).abs() <= 1e-4 + 1e-4 * w.abs(), "{g} vs {w}");
            }
        }
    }

    #[test]
    fn exp_approx_accuracy() {
        let mut x = -80.0f32;
        while x < 80.0 {
            let got = crate::cpu_simd::exp_approx(x);
            let want = x.exp();
            assert!(
                (got - want).abs() <= 1e-5 * want.abs() + 1e-30,
                "exp({x}): {got} vs {want}"
            );
            x += 0.137;
        }
        assert!(crate::cpu_simd::exp_approx(f32::NAN).is_nan());
    }

    #[test]
    fn elementwise_parallel_matches_scalar() {
        // > PAR_MIN_ELEMS so the parallel chunking engages (when the
        // machine has >1 thread; either way results must match).
        let n = 300_001; // odd length: chunk tails exercised
        let gate = pseudo(n, 21);
        let up = pseudo(n, 22);
        let mut out = vec![0.0f32; n];
        silu_mul(&gate, &up, &mut out).unwrap();
        for i in 0..n {
            let g = gate[i];
            let want = g / (1.0 + (-g).exp()) * up[i];
            assert!((out[i] - want).abs() <= 1e-5, "silu {i}: {} vs {want}", out[i]);
        }
        let (rows, cols) = (513, 1023);
        let x = pseudo(rows * cols, 23);
        let w = pseudo(cols, 24);
        let mut normed = vec![0.0f32; rows * cols];
        rms_norm(&x, &w, &mut normed, rows, cols, 1e-5).unwrap();
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let mean_sq = row.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>()
                / cols as f64;
            let inv = 1.0 / (mean_sq + 1e-5).sqrt();
            for i in 0..cols {
                let want = (row[i] as f64 * inv * w[i] as f64) as f32;
                let got = normed[r * cols + i];
                assert!((got - want).abs() <= 1e-5, "rms {r},{i}: {got} vs {want}");
            }
        }
        let mut probs = vec![0.0f32; rows * cols];
        softmax_rows(&x, &mut probs, rows, cols).unwrap();
        for r in 0..rows {
            let s: f32 = probs[r * cols..(r + 1) * cols].iter().sum();
            assert!((s - 1.0).abs() < 1e-5, "softmax row {r} sum {s}");
        }
    }

    #[test]
    fn broadcast_binary_patterns_match_naive() {
        // Row-broadcast bias add.
        let (rows, cols) = (257, 131);
        let a = pseudo(rows * cols, 31);
        let bias = pseudo(cols, 32);
        let mut out = vec![0.0f32; rows * cols];
        broadcast_binary(&a, &bias, &mut out, &[rows, cols], &[cols, 1], &[0, 1], BIN_ADD)
            .unwrap();
        for i in 0..rows * cols {
            assert_eq!(out[i], a[i] + bias[i % cols]);
        }
        // Scalar broadcast mul.
        let mut out2 = vec![0.0f32; rows * cols];
        broadcast_binary(&a, &[3.0], &mut out2, &[rows, cols], &[cols, 1], &[0, 0], BIN_MUL)
            .unwrap();
        for i in 0..rows * cols {
            assert_eq!(out2[i], a[i] * 3.0);
        }
        // Generic: a [rows,1] * b [cols].
        let col = pseudo(rows, 33);
        let mut out3 = vec![0.0f32; rows * cols];
        broadcast_binary(&col, &bias, &mut out3, &[rows, cols], &[1, 0], &[0, 1], BIN_MUL)
            .unwrap();
        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(out3[r * cols + c], col[r] * bias[c]);
            }
        }
    }
}
