//! `torch.nn.functional`-style free functions over [`Tensor`].
//!
//! CPU paths are fully differentiable; ROCm paths dispatch to the
//! hand-written HIP kernels (forward and backward) on persistent
//! device buffers, or differentiate through a composed form where
//! that is the honest implementation (SDPA under grad). Anything
//! without a kernel panics `NotImplemented` — never silent CPU
//! fallback.

use crate::tensor::{
    grad_enabled, numel_of, rocm_dispatch, softmax_data, Device, PreuploadedIds, Tensor,
};

/// Cached read-only zero tensor per shape (ROCm backward chains
/// that pass zeros for the outputs not being differentiated:
/// qkv split / delta chunk prepare). The buffer is only ever read
/// by backward kernels, never written, so one allocation per shape
/// replaces a hipMemset launch per layer/chunk per micro-batch
/// (60 + 320 launches/mb at decayaf scale in the composed path).
/// Address-stable, hence graph-capture friendly.
pub(crate) fn zeros_cached(shape: &[usize], device: Device) -> Tensor {
    thread_local! {
        static ZERO_CACHE: std::cell::RefCell<
            std::collections::HashMap<(Vec<usize>, Device), Tensor>,
        > = std::cell::RefCell::new(std::collections::HashMap::new());
    }
    ZERO_CACHE.with(|c| {
        c.borrow_mut()
            .entry((shape.to_vec(), device))
            .or_insert_with(|| Tensor::zeros_on(shape, device))
            .clone()
    })
}

/// `y = x @ weight^T + bias`, `x` `[..., in]`, `weight` `[out, in]`,
/// `bias` `[out]` broadcast over leading dims. On ROCm the GEMM
/// trans_b path reads the weight in place (no transpose copy): the
/// `[out, in]` row-major weight is already the layout a trans_b GEMM
/// wants (each output row is a contiguous dot-product row), so no
/// weight repacking is needed for the f32 tiled GEMM or the bf16
/// WMMA path (gfx1100 default; MFMA is the gfx942 variant).
pub fn linear(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Tensor {
    assert_eq!(weight.ndim(), 2, "linear: weight must be 2D [out, in]");
    let y = x.matmul_trans_b(weight);
    match bias {
        Some(b) => y.add(b),
        None => y,
    }
}

/// bf16-autocast [`linear`]: f32 master weight/activations, bf16 GEMM
/// operands (WMMA gfx1100 / MFMA gfx942 / tiled fallback on ROCm, f32
/// accumulation and output), bias added in f32. Backward composes
/// bf16 GEMMs (dA from bf16 grad, dW accumulated in f32); see
/// `Tensor::matmul_trans_b_bf16` for the exact semantics and the
/// stated gaps (grad transpose for dW, per-forward casts). CPU runs
/// the same math on bf16-rounded operands (oracle).
pub fn linear_bf16(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Tensor {
    assert_eq!(
        weight.ndim(),
        2,
        "linear_bf16: weight must be 2D [out, in]"
    );
    let y = x.matmul_trans_b_bf16(weight);
    match bias {
        Some(b) => y.add(b),
        None => y,
    }
}

/// Whether the GEMM epilogue path is enabled by environment
/// (`MOREL_FLOW_GEMM_EPILOGUE=1|0`, A/B switch for on-card
/// validation). `None` = env unset, caller config decides;
/// unparseable values panic rather than guessing.
pub fn gemm_epilogue_env() -> Option<bool> {
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| match std::env::var("MOREL_FLOW_GEMM_EPILOGUE") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "yes" => Some(true),
            "0" | "false" | "off" | "no" => Some(false),
            other => panic!(
                "MOREL_FLOW_GEMM_EPILOGUE={other:?} is not on/off \
                 (1|true|on|yes|0|false|off|no)"
            ),
        },
        Err(_) => None,
    })
}

/// bf16-autocast [`linear`] with fused epilogue:
/// `y = x @ weight^T (+ residual) (+ bias)` in one GEMM store on
/// ROCm (matrix path), saving the separate residual/bias add pass
/// over the `[rows, out]` stream. `residual` must match the output
/// shape. CPU composes the same math (oracle). Backward is
/// composed (bf16 GEMMs + identity/row-sum), no extra kernel.
pub fn linear_bf16_epilogue(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    residual: Option<&Tensor>,
) -> Tensor {
    assert_eq!(weight.ndim(), 2, "linear_bf16_epilogue: weight [out, in]");
    x.matmul_trans_b_bf16_epilogue(weight, residual, bias, false)
}

/// [`linear_bf16_epilogue`] with bf16 output storage: halves the
/// epilogue write traffic; the consumer must accept bf16 storage
/// (e.g. a following bf16 GEMM cast point or fused CE). CPU
/// returns bf16-tagged rounded values.
pub fn linear_bf16_epilogue_bf16_out(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    residual: Option<&Tensor>,
) -> Tensor {
    assert_eq!(
        weight.ndim(),
        2,
        "linear_bf16_epilogue_bf16_out: weight [out, in]"
    );
    x.matmul_trans_b_bf16_epilogue(weight, residual, bias, true)
}

/// RMSNorm over the last dim (see [`Tensor::rms_norm`]).
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> Tensor {
    x.rms_norm(weight, eps)
}

/// Fused residual-add + RMSNorm: returns `(residual + x,
/// rms_norm(residual + x) * weight)`, both differentiable (gradients
/// through either output accumulate correctly into `x`/`residual`).
/// ROCm: one fused HIP kernel forward, fused backward kernel; CPU:
/// composed from add + rms_norm. The input `residual` tensor is not
/// mutated (the summed output is a fresh tensor).
pub fn fused_add_rms_norm(
    x: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> (Tensor, Tensor) {
    assert_eq!(
        x.shape(),
        residual.shape(),
        "fused_add_rms_norm: x shape {:?} != residual shape {:?}",
        x.shape(),
        residual.shape()
    );
    assert!(x.ndim() >= 1, "fused_add_rms_norm: need at least 1 dim");
    let cols = *x.shape().last().unwrap();
    assert_eq!(
        weight.shape(),
        [cols],
        "fused_add_rms_norm: weight shape {:?} != [{cols}]",
        weight.shape()
    );
    assert!(eps.is_finite() && eps >= 0.0, "fused_add_rms_norm: invalid eps {eps}");
    if x.device() == Device::Rocm
        && (x.is_bf16_storage() || residual.is_bf16_storage() || weight.is_bf16_storage())
    {
        assert!(
            x.is_bf16_storage() && residual.is_bf16_storage() && weight.is_bf16_storage(),
            "fused_add_rms_norm: mixed f32/bf16 storage; cast all operands"
        );
        let rows = x.numel() / cols;
        let (summed_storage, out_storage) =
            rocm_dispatch::fused_add_rms_norm_bf16(x, residual, weight, rows, cols, eps);
        let summed_out = Tensor::custom_op_storage(
            vec![x.clone(), residual.clone()],
            x.shape().to_vec(),
            summed_storage,
            Box::new(|g| vec![Some(g.clone()), Some(g.clone())]),
        );
        let normed = Tensor::custom_op_storage(
            vec![x.clone(), residual.clone(), weight.clone()],
            x.shape().to_vec(),
            out_storage,
            Box::new(|_g| {
                panic!(
                    "NotImplemented: ROCm bf16 fused_add_rms_norm backward \
                     (forward only today)"
                )
            }),
        );
        return (summed_out, normed);
    }
    if x.device() == Device::Rocm {
        let rows = x.numel() / cols;
        let (summed_storage, out_storage) =
            rocm_dispatch::fused_add_rms_norm(x, residual, weight, rows, cols, eps);
        let summed = Tensor::leaf_storage(x.shape().to_vec(), summed_storage);
        // Summed output: identity backward into x and residual.
        let summed_out = Tensor::custom_op_storage(
            vec![x.clone(), residual.clone()],
            x.shape().to_vec(),
            summed.storage_clone(),
            Box::new(|g| vec![Some(g.clone()), Some(g.clone())]),
        );
        let (need_x, need_res, need_w) =
            (x.needs_grad(), residual.needs_grad(), weight.needs_grad());
        let w = weight.clone();
        let shape = x.shape().to_vec();
        let normed = Tensor::custom_op_storage(
            vec![x.clone(), residual.clone(), weight.clone()],
            x.shape().to_vec(),
            out_storage,
            Box::new(move |g| {
                let (dx, dres, dw) = rocm_dispatch::fused_add_rms_norm_backward(
                    &summed, &w, g, rows, cols, eps, need_x, need_res, need_w,
                );
                vec![
                    dx.map(|s| Tensor::leaf_storage(shape.clone(), s)),
                    dres.map(|s| Tensor::leaf_storage(shape.clone(), s)),
                    dw.map(|s| Tensor::leaf_storage(vec![cols], s)),
                ]
            }),
        );
        return (summed_out, normed);
    }
    let summed = x.add(residual);
    let normed = summed.rms_norm(weight, eps);
    (summed, normed)
}

/// SiLU activation.
pub fn silu(x: &Tensor) -> Tensor {
    x.silu()
}

/// ReLU activation.
pub fn relu(x: &Tensor) -> Tensor {
    x.relu()
}

/// GELU (exact erf form).
pub fn gelu(x: &Tensor) -> Tensor {
    x.gelu()
}

/// Softmax over `dim`.
pub fn softmax(x: &Tensor, dim: i32) -> Tensor {
    x.softmax(dim)
}

/// Log-softmax over `dim`.
pub fn log_softmax(x: &Tensor, dim: i32) -> Tensor {
    x.log_softmax(dim)
}

/// L2-normalize over `dim` (PyTorch `F.normalize` with p=2).
pub fn normalize(x: &Tensor, dim: i32) -> Tensor {
    x.l2_normalize(dim)
}

/// Rotary position embedding, even/odd pairing (model.py style):
/// `x` is `[..., head_dim]` with rows flattening `[B, T, H]`, so the
/// position of a row is `pos_offset + (row / heads) % seq_len`
/// (`seq_len == 1` = every row at `pos_offset`, KV-cache decode).
/// Backward is the inverse rotation. ROCm: HIP RoPE kernel forward
/// and backward (sign flip).
pub fn rope(x: &Tensor, heads: usize, seq_len: usize, pos_offset: usize) -> Tensor {
    x.ensure_f32_storage("rope");
    assert!(x.ndim() >= 1, "rope: need at least 1 dim");
    let head_dim = *x.shape().last().unwrap();
    assert!(head_dim % 2 == 0, "rope: head_dim {head_dim} must be even");
    let rows = x.numel() / head_dim;
    if x.device() == Device::Rocm {
        let storage = rocm_dispatch::rope(x, rows, heads, seq_len, head_dim, pos_offset, 1);
        let shape = x.shape().to_vec();
        return Tensor::custom_op_storage(
            vec![x.clone()],
            shape.clone(),
            storage,
            Box::new(move |g| {
                vec![Some(Tensor::leaf_storage(
                    shape.clone(),
                    rocm_dispatch::rope(g, rows, heads, seq_len, head_dim, pos_offset, -1),
                ))]
            }),
        );
    }
    let mut out = vec![0.0f32; x.numel()];
    crate::cpu::rope_signed(
        &x.data(),
        &mut out,
        rows,
        heads,
        seq_len,
        head_dim,
        pos_offset,
        1,
    )
    .unwrap_or_else(|e| panic!("rope: {e}"));
    let shape = x.shape().to_vec();
    Tensor::custom_op(x, shape, out, move |g| {
        let mut dx = vec![0.0f32; g.len()];
        crate::cpu::rope_signed(g, &mut dx, rows, heads, seq_len, head_dim, pos_offset, -1)
            .unwrap_or_else(|e| panic!("rope backward: {e}"));
        dx
    })
}

/// Embedding lookup: `weight` `[vocab, dim]`, `ids` any list of token ids;
/// returns `[ids.len(), dim]` (caller reshapes to the id shape + `[dim]`).
/// Backward scatter-adds grad rows into `dweight` (repeated ids
/// accumulate; on ROCm via atomicAdd, so last-bit rounding is
/// nondeterministic — documented tradeoff).
pub fn embedding(weight: &Tensor, ids: &[usize]) -> Tensor {
    weight.ensure_f32_storage("embedding");
    assert_eq!(weight.ndim(), 2, "embedding: weight must be 2D [vocab, dim]");
    let (vocab, dim) = (weight.shape()[0], weight.shape()[1]);
    for &id in ids {
        assert!(id < vocab, "embedding: id {id} out of range for vocab {vocab}");
    }
    if weight.device() == Device::Rocm {
        let storage = rocm_dispatch::embedding(weight, ids, vocab, dim);
        let ids_owned = ids.to_vec();
        return Tensor::custom_op_storage(
            vec![weight.clone()],
            vec![ids.len(), dim],
            storage,
            Box::new(move |g| {
                vec![Some(Tensor::leaf_storage(
                    vec![vocab, dim],
                    rocm_dispatch::embedding_backward(g, &ids_owned, vocab, dim),
                ))]
            }),
        );
    }
    let w = weight.data();
    let mut out = vec![0.0f32; ids.len() * dim];
    for (row, &id) in ids.iter().enumerate() {
        out[row * dim..(row + 1) * dim].copy_from_slice(&w[id * dim..(id + 1) * dim]);
    }
    let ids_owned = ids.to_vec();
    Tensor::custom_op(weight, vec![ids.len(), dim], out, move |g| {
        let mut dw = vec![0.0f32; vocab * dim];
        for (row, &id) in ids_owned.iter().enumerate() {
            for j in 0..dim {
                dw[id * dim + j] += g[row * dim + j];
            }
        }
        dw
    })
}

/// Embedding lookup with pre-uploaded ids: no H2D upload in
/// forward or backward (graph-capture legal; see
/// [`crate::tensor::PreuploadedIds`]). CPU uses the host mirror.
pub fn embedding_preuploaded(weight: &Tensor, ids: &PreuploadedIds) -> Tensor {
    weight.ensure_f32_storage("embedding_preuploaded");
    assert_eq!(weight.ndim(), 2, "embedding: weight must be 2D [vocab, dim]");
    let (vocab, dim) = (weight.shape()[0], weight.shape()[1]);
    assert_eq!(
        ids.device(),
        weight.device(),
        "embedding_preuploaded: ids on {:?}, weight on {:?}",
        ids.device(),
        weight.device()
    );
    for &id in ids.host_ids() {
        assert!(id < vocab, "embedding: id {id} out of range for vocab {vocab}");
    }
    if weight.device() == Device::Rocm {
        let storage = rocm_dispatch::embedding_preuploaded(weight, ids, vocab, dim);
        let ids_owned = ids.clone();
        return Tensor::custom_op_storage(
            vec![weight.clone()],
            vec![ids.len(), dim],
            storage,
            Box::new(move |g| {
                vec![Some(Tensor::leaf_storage(
                    vec![vocab, dim],
                    rocm_dispatch::embedding_backward_preuploaded(
                        g,
                        &ids_owned,
                        vocab,
                        dim,
                    ),
                ))]
            }),
        );
    }
    embedding(weight, ids.host_ids())
}

/// Cross-entropy with pre-uploaded targets: no H2D upload in
/// forward or backward. Same math as [`cross_entropy`].
pub fn cross_entropy_preuploaded(logits: &Tensor, targets: &PreuploadedIds) -> Tensor {
    logits.ensure_f32_storage("cross_entropy_preuploaded");
    assert_eq!(logits.ndim(), 2, "cross_entropy: logits must be [N, V]");
    let (n, v) = (logits.shape()[0], logits.shape()[1]);
    assert_eq!(targets.len(), n, "cross_entropy: targets length");
    assert_eq!(
        targets.device(),
        logits.device(),
        "cross_entropy_preuploaded: targets/logits device mismatch"
    );
    for &t in targets.host_ids() {
        assert!(t < v, "cross_entropy: target {t} out of range for vocab {v}");
    }
    if logits.device() == Device::Rocm {
        let (probs_storage, row_loss_storage) =
            rocm_dispatch::cross_entropy_preuploaded(logits, targets, n, v);
        let probs = Tensor::leaf_storage(vec![n, v], probs_storage);
        let row_loss = Tensor::leaf_storage(vec![n], row_loss_storage);
        let loss_storage = rocm_dispatch::reduce_dim(&row_loss, 1, n, 1, true);
        let targets_owned = targets.clone();
        return Tensor::custom_op_storage(
            vec![logits.clone()],
            vec![],
            loss_storage,
            Box::new(move |g| {
                vec![Some(Tensor::leaf_storage(
                    vec![n, v],
                    rocm_dispatch::cross_entropy_backward_preuploaded(
                        &probs,
                        &targets_owned,
                        g,
                        n,
                        v,
                    ),
                ))]
            }),
        );
    }
    cross_entropy(logits, targets.host_ids())
}

/// Cross-entropy loss: `logits` `[N, V]`, `targets` `N` class ids.
/// Returns the scalar mean loss. Numerically stable (log-sum-exp).
/// Backward: `(softmax(logits) - one_hot(targets)) / N`.
/// ROCm: HIP kernel forward (probs saved on device) + backward; the
/// scalar loss stays on device until `.item()` syncs it.
pub fn cross_entropy(logits: &Tensor, targets: &[usize]) -> Tensor {
    logits.ensure_f32_storage("cross_entropy");
    assert_eq!(logits.ndim(), 2, "cross_entropy: logits must be [N, V]");
    let (n, v) = (logits.shape()[0], logits.shape()[1]);
    assert_eq!(
        targets.len(),
        n,
        "cross_entropy: {} targets for {n} rows",
        targets.len()
    );
    for &t in targets {
        assert!(t < v, "cross_entropy: target {t} out of range for vocab {v}");
    }
    assert!(
        n > 0 && v > 0,
        "cross_entropy: mean over {n} rows / vocab {v} is undefined (empty input)"
    );
    if logits.device() == Device::Rocm {
        let (probs_storage, row_loss_storage) =
            rocm_dispatch::cross_entropy(logits, targets, n, v);
        let probs = Tensor::leaf_storage(vec![n, v], probs_storage);
        let row_loss = Tensor::leaf_storage(vec![n], row_loss_storage);
        // Scalar mean loss, reduced on device.
        let loss_storage = rocm_dispatch::reduce_dim(&row_loss, 1, n, 1, true);
        let targets_owned = targets.to_vec();
        return Tensor::custom_op_storage(
            vec![logits.clone()],
            vec![],
            loss_storage,
            Box::new(move |g| {
                vec![Some(Tensor::leaf_storage(
                    vec![n, v],
                    rocm_dispatch::cross_entropy_backward(&probs, &targets_owned, g, n, v),
                ))]
            }),
        );
    }
    let x = logits.data();
    let probs = softmax_data(&x, logits.shape(), 1);
    let mut loss = 0.0f32;
    for i in 0..n {
        let row = &x[i * v..(i + 1) * v];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = max + row.iter().map(|z| (z - max).exp()).sum::<f32>().ln();
        loss += lse - row[targets[i]];
    }
    loss /= n as f32;
    let targets_owned = targets.to_vec();
    Tensor::custom_op(logits, vec![], vec![loss], move |g| {
        let mut dx = probs.clone();
        for i in 0..n {
            dx[i * v + targets_owned[i]] -= 1.0;
        }
        let scale = g[0] / n as f32;
        dx.iter().map(|z| z * scale).collect()
    })
}

/// Mean-squared-error loss over all elements. Backward: `2*(pred-target)/numel * g`.
pub fn mse_loss(pred: &Tensor, target: &Tensor) -> Tensor {
    let diff = pred.sub(target);
    diff.mul(&diff).mean_all()
}

/// Scaled dot-product attention: `q` `[..., Lq, D]`, `k` `[..., Lk, D]`,
/// `v` `[..., Lk, Dv]` -> `[..., Lq, Dv]`, scale `1/sqrt(D)`.
/// `causal=true` masks `j > i` (assumes Lq == Lk alignment from position 0).
///
/// ROCm dispatch policy (explicit, not silent): when gradients are
/// being tracked, SDPA differentiates through the composed
/// matmul/mask/softmax form on device (the fused causal-attention
/// kernel has no backward yet, and using it would silently drop
/// gradients). Under `no_grad` with the fused kernel's shape
/// contract (`[B,H,T,dh]`, causal, `dh <= 256`) the fused HIP kernel
/// runs instead. Either way the math is the same.
pub fn scaled_dot_product_attention(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Tensor {
    assert!(q.ndim() >= 2 && k.ndim() >= 2 && v.ndim() >= 2, "sdpa: need >= 2 dims");
    let d = *q.shape().last().unwrap();
    assert_eq!(*k.shape().last().unwrap(), d, "sdpa: q/k head dims differ");
    let tracking = grad_enabled() && (q.requires_grad() || k.requires_grad() || v.requires_grad());
    if q.device() == Device::Rocm
        && causal
        && !tracking
        && q.ndim() == 4
        && q.shape() == k.shape()
        && q.shape() == v.shape()
        && d <= 256
    {
        let (b, h, t, dh) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
        let scale = 1.0 / (d as f32).sqrt();
        let storage = rocm_dispatch::attention_causal(q, k, v, b, h, t, dh, scale);
        return Tensor::custom_op_storage(
            vec![q.clone(), k.clone(), v.clone()],
            q.shape().to_vec(),
            storage,
            Box::new(|_| {
                panic!(
                    "NotImplemented: ROCm fused attention backward (the fused kernel is \
                     forward-only; run SDPA with grad enabled to differentiate the \
                     composed form)"
                )
            }),
        );
    }
    let scores = q
        .matmul(&k.transpose_last2())
        .mul_scalar(1.0 / (d as f32).sqrt());
    let scores = if causal {
        scores.tril_masked_fill(0, f32::NEG_INFINITY)
    } else {
        scores
    };
    scores.softmax(-1).matmul(v)
}

/// Dropout with inverted scaling. In eval mode (`training=false`) or
/// `p=0` it is the identity. `seed` makes the mask reproducible per call;
/// callers that want fresh masks pass a fresh seed (the `nn::Dropout`
/// module does this internally). The mask is generated on host and
/// uploaded for ROCm inputs (documented; no device RNG yet).
pub fn dropout(x: &Tensor, p: f32, training: bool, seed: u64) -> Tensor {
    assert!((0.0..1.0).contains(&p), "dropout: p must be in [0, 1), got {p}");
    if !training || p == 0.0 {
        return x.clone();
    }
    let mask = Tensor::rand(x.shape(), seed);
    let keep = mask
        .data()
        .iter()
        .map(|u| if *u >= p { 1.0 / (1.0 - p) } else { 0.0 })
        .collect::<Vec<f32>>();
    let mask_t = Tensor::from_slice(&keep, x.shape()).to(x.device());
    debug_assert_eq!(mask_t.numel(), numel_of(x.shape()));
    x.mul(&mask_t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf(shape: &[usize], seed: u64) -> Tensor {
        Tensor::randn(shape, seed)
            .mul_scalar(0.7)
            .detach()
            .requires_grad_(true)
    }

    fn gradcheck(name: &str, leaves: &[Tensor], f: impl Fn(&[Tensor]) -> Tensor) {
        for leaf in leaves {
            leaf.zero_grad();
        }
        f(leaves).backward();
        let analytic: Vec<Vec<f32>> = leaves
            .iter()
            .map(|l| l.grad().expect("grad missing").data())
            .collect();
        let eps = 2e-3f32;
        for (li, leaf) in leaves.iter().enumerate() {
            for i in 0..leaf.numel() {
                let orig = leaf.data()[i];
                leaf.with_data_mut(|d| d[i] = orig + eps);
                let plus = f(leaves).item();
                leaf.with_data_mut(|d| d[i] = orig - eps);
                let minus = f(leaves).item();
                leaf.with_data_mut(|d| d[i] = orig);
                let numeric = (plus - minus) / (2.0 * eps);
                let a = analytic[li][i];
                assert!(
                    (a - numeric).abs() <= 3e-3 + 2e-2 * numeric.abs(),
                    "{name}: leaf {li} elem {i}: analytic {a} vs numeric {numeric}"
                );
            }
        }
    }

    #[test]
    fn gradcheck_cross_entropy() {
        let logits = leaf(&[4, 6], 70);
        gradcheck("cross_entropy", &[logits], |l| {
            cross_entropy(&l[0], &[0, 3, 5, 2])
        });
        // Uniform logits -> loss = log(V).
        let uniform = Tensor::zeros(&[2, 8]);
        let loss = cross_entropy(&uniform, &[1, 7]).item();
        assert!((loss - 8.0f32.ln()).abs() < 1e-6, "loss {loss}");
    }

    #[test]
    fn gradcheck_embedding_with_repeated_ids() {
        let weight = leaf(&[7, 4], 71);
        gradcheck("embedding", &[weight], |l| {
            let out = embedding(&l[0], &[1, 3, 3, 0, 3]);
            assert_eq!(out.shape(), [5, 4]);
            let coeff = Tensor::randn(&[5, 4], 72).mul_scalar(0.5);
            out.mul(&coeff).sum_all()
        });
    }

    #[test]
    fn gradcheck_linear_and_normalize() {
        let x = leaf(&[3, 5], 73);
        let w = leaf(&[4, 5], 74);
        let b = leaf(&[4], 75);
        gradcheck("linear", &[x, w, b], |l| {
            let y = linear(&l[0], &l[1], Some(&l[2]));
            let coeff = Tensor::randn(y.shape(), 76).mul_scalar(0.5);
            y.mul(&coeff).sum_all()
        });
        let x = leaf(&[3, 5], 77);
        gradcheck("normalize", &[x], |l| {
            let y = normalize(&l[0], -1);
            let coeff = Tensor::randn(y.shape(), 78).mul_scalar(0.5);
            y.mul(&coeff).sum_all()
        });
    }

    #[test]
    fn sdpa_shape_and_causality() {
        let q = Tensor::randn(&[2, 4, 5, 8], 80);
        let k = Tensor::randn(&[2, 4, 5, 8], 81);
        let v = Tensor::randn(&[2, 4, 5, 6], 82);
        let out = scaled_dot_product_attention(&q, &k, &v, true);
        assert_eq!(out.shape(), [2, 4, 5, 6]);
        // Causality: changing the last position's v must not change
        // earlier outputs.
        let mut v2_data = v.data();
        for val in v2_data.iter_mut().skip(2 * 4 * 5 * 6 - 6) {
            *val += 10.0;
        }
        let v2 = Tensor::from_slice(&v2_data, v.shape());
        let out2 = scaled_dot_product_attention(&q, &k, &v2, true);
        let (a, b) = (out.data(), out2.data());
        // First query position of the first head: only attends to v[0].
        for j in 0..6 {
            assert!((a[j] - b[j]).abs() < 1e-6, "causal leak at {j}");
        }
    }

    #[test]
    fn gradcheck_rope_and_fused_add_rms_norm() {
        // RoPE: rows flatten [B=1, T=3, H=2], dh=4.
        let x = leaf(&[6, 4], 90);
        gradcheck("rope", &[x], |l| {
            let y = rope(&l[0], 2, 3, 0);
            let coeff = Tensor::randn(y.shape(), 91).mul_scalar(0.5);
            y.mul(&coeff).sum_all()
        });
        // Decode form: seq_len=1, pos_offset=5.
        let x = leaf(&[2, 4], 92);
        gradcheck("rope_decode", &[x], |l| {
            let y = rope(&l[0], 2, 1, 5);
            let coeff = Tensor::randn(y.shape(), 93).mul_scalar(0.5);
            y.mul(&coeff).sum_all()
        });

        // Fused add + RMSNorm, loss through BOTH outputs (summed and
        // normed) so the identity + fused backward paths both count.
        let x = leaf(&[3, 5], 94);
        let residual = leaf(&[3, 5], 95);
        let w = leaf(&[5], 96);
        gradcheck("fused_add_rms_norm", &[x, residual, w], |l| {
            let (summed, normed) = fused_add_rms_norm(&l[0], &l[1], &l[2], 1e-6);
            let c1 = Tensor::randn(summed.shape(), 97).mul_scalar(0.3);
            let c2 = Tensor::randn(normed.shape(), 98).mul_scalar(0.5);
            summed
                .mul(&c1)
                .sum_all()
                .add(&normed.mul(&c2).sum_all())
        });
    }

    #[test]
    fn gradcheck_sdpa_causal() {
        let q = leaf(&[1, 2, 3, 4], 100);
        let k = leaf(&[1, 2, 3, 4], 101);
        let v = leaf(&[1, 2, 3, 4], 102);
        gradcheck("sdpa_causal", &[q, k, v], |l| {
            let out = scaled_dot_product_attention(&l[0], &l[1], &l[2], true);
            let coeff = Tensor::randn(out.shape(), 103).mul_scalar(0.5);
            out.mul(&coeff).sum_all()
        });
    }

    #[test]
    fn gradcheck_fused_chains() {
        // sigmoid_affine (beta/alpha gate transform).
        let x = leaf(&[3, 5], 110);
        gradcheck("sigmoid_affine", &[x], |l| {
            sigmoid_affine(&l[0], 5.0, 0.1, 0.9).sum_all()
        });
        // qkv tanh split heads, loss through all three outputs.
        let x = leaf(&[2, 3, 24], 111);
        gradcheck("qkv_tanh_split_heads", &[x], |l| {
            let (q, k, v) = qkv_tanh_split_heads(&l[0], 2);
            q.mul_scalar(0.3)
                .add(&k.mul_scalar(-0.2))
                .add(&v.mul_scalar(0.5))
                .sum_all()
        });
        // split silu mul.
        let gu = leaf(&[4, 10], 112);
        gradcheck("split_silu_mul", &[gu], |l| {
            split_silu_mul(&l[0]).sum_all()
        });
        // tap conv.
        let v = leaf(&[2, 4, 3], 113);
        let taps = leaf(&[3, 3], 114);
        gradcheck("tap_conv", &[v, taps], |l| {
            tap_conv(&l[0], &l[1]).sum_all()
        });
        // rope_bhtd.
        let x = leaf(&[1, 2, 3, 4], 115);
        gradcheck("rope_bhtd", &[x], |l| {
            let out = rope_bhtd(&l[0], 2);
            let coeff = Tensor::randn(out.shape(), 116).mul_scalar(0.5);
            out.mul(&coeff).sum_all()
        });
        // delta chunk prepare, loss through both outputs. logd is
        // a decreasing cumsum of log alpha, like the real path.
        let logd = Tensor::from_slice(
            &[-0.1, -0.3, -0.6, -1.0, -0.2, -0.5, -0.9, -1.4],
            &[1, 2, 4],
        )
        .requires_grad_(true);
        let gram = leaf(&[1, 2, 4, 4], 117);
        let beta = Tensor::from_slice(&[0.2, 0.5, 0.3, 0.4], &[1, 4])
            .requires_grad_(true);
        gradcheck("delta_chunk_prepare", &[logd, gram, beta], |l| {
            let (l_mat, ratio) = delta_chunk_prepare(&l[0], &l[1], &l[2]);
            l_mat
                .mul_scalar(0.4)
                .add(&ratio.mul_scalar(-0.3))
                .sum_all()
        });
    }

    #[test]
    fn bf16_cast_cpu_semantics() {
        let x = Tensor::from_slice(&[1.0, 1.1, -2.5, 0.333], &[4])
            .requires_grad_(true);
        let y = x.to_bf16();
        assert_eq!(y.dtype(), crate::tensor::DType::Bf16);
        assert!(!y.is_bf16_storage(), "CPU bf16 keeps rounded f32 storage");
        let z = y.to_f32();
        assert_eq!(z.dtype(), crate::tensor::DType::F32);
        z.sum_all().backward();
        // Straight-through: grad passes unchanged.
        assert_eq!(x.grad().unwrap().data(), vec![1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn preuploaded_embedding_and_ce_match_host_slice() {
        let weight = leaf(&[7, 4], 301);
        let ids = PreuploadedIds::new(&[1, 3, 3, 0], Device::Cpu);
        let out = embedding_preuploaded(&weight, &ids);
        out.sum_all().backward();
        let g1 = weight.grad().unwrap().data();
        let weight2 = leaf(&[7, 4], 301);
        embedding(&weight2, &[1, 3, 3, 0]).sum_all().backward();
        assert_eq!(g1, weight2.grad().unwrap().data());

        let logits = leaf(&[4, 6], 302);
        let targets = PreuploadedIds::new(&[0, 3, 5, 2], Device::Cpu);
        let loss = cross_entropy_preuploaded(&logits, &targets);
        loss.backward();
        let logits2 = leaf(&[4, 6], 302);
        let loss2 = cross_entropy(&logits2, &[0, 3, 5, 2]);
        loss2.backward();
        assert!((loss.item() - loss2.item()).abs() < 1e-7);
        assert_eq!(
            logits.grad().unwrap().data(),
            logits2.grad().unwrap().data()
        );
        // update() rewrites in place, same length enforced.
        let mut ids2 = PreuploadedIds::new(&[0, 0], Device::Cpu);
        ids2.update(&[2, 4]);
        assert_eq!(ids2.host_ids(), [2, 4]);
    }

    #[test]
    fn zeros_cached_reuses_storage() {
        let a = zeros_cached(&[3, 5], Device::Cpu);
        let b = zeros_cached(&[3, 5], Device::Cpu);
        assert_eq!(a.storage_identity(), b.storage_identity());
        assert!(a.data().iter().all(|v| *v == 0.0));
    }

        #[test]
    fn linear_bf16_epilogue_cpu_matches_composed() {
        // fwd + grads vs composed linear_bf16 + residual + bias.
        let mk = |seed: u64| {
            (
                leaf(&[3, 8], seed),
                leaf(&[5, 8], seed + 1),
                leaf(&[5], seed + 2),
                leaf(&[3, 5], seed + 3),
            )
        };
        let (x, w, b, r) = mk(400);
        let y = linear_bf16_epilogue(&x, &w, Some(&b), Some(&r));
        y.sum_all().backward();
        let (x2, w2, b2, r2) = mk(400);
        let y2 = linear_bf16(&x2, &w2, Some(&b2)).add(&r2);
        y2.sum_all().backward();
        for (a, c) in y.data().iter().zip(y2.data()) {
            assert!((a - c).abs() < 1e-6, "epilogue fwd {a} vs {c}");
        }
        for (g1, g2) in [
            (x.grad().unwrap(), x2.grad().unwrap()),
            (w.grad().unwrap(), w2.grad().unwrap()),
            (b.grad().unwrap(), b2.grad().unwrap()),
            (r.grad().unwrap(), r2.grad().unwrap()),
        ] {
            for (a, c) in g1.data().iter().zip(g2.data()) {
                assert!((a - c).abs() < 1e-5, "epilogue grad {a} vs {c}");
            }
        }
        // bf16-out: values are bf16-rounded epilogue output.
        let (x3, w3, b3, r3) = mk(400);
        let y3 = linear_bf16_epilogue_bf16_out(&x3, &w3, Some(&b3), Some(&r3));
        for (a, c) in y3.data().iter().zip(y.data()) {
            assert!(
                (a - crate::tensor::f32_to_bf16_rounded(c)).abs() < 1e-7,
                "bf16-out {a} vs rounded {c}"
            );
        }
    }

    #[test]
    fn linear_bf16_cpu_matches_rounded_reference() {
        // CPU oracle semantics: operands rounded to bf16, f32 math.
        // Compare against an explicit rounded-operand f32 linear for
        // forward and both grads (3D input exercises the flattening
        // the ROCm path does).
        let x = leaf(&[2, 3, 5], 201);
        let w = leaf(&[4, 5], 202);
        let b = leaf(&[4], 203);
        let coeff = Tensor::randn(&[2, 3, 4], 204).mul_scalar(0.5);
        let y = linear_bf16(&x, &w, Some(&b));
        assert_eq!(y.shape(), [2, 3, 4]);
        y.mul(&coeff).sum_all().backward();
        let gx = x.grad().unwrap().data();
        let gw = w.grad().unwrap().data();
        let gb = b.grad().unwrap().data();

        let x2 = leaf(&[2, 3, 5], 201);
        let w2 = leaf(&[4, 5], 202);
        let b2 = leaf(&[4], 203);
        let y2 = linear(&x2.to_bf16(), &w2.to_bf16(), Some(&b2));
        let max_fwd = y
            .data()
            .iter()
            .zip(y2.data())
            .map(|(a, c)| (a - c).abs())
            .fold(0.0f32, f32::max);
        assert!(max_fwd < 1e-6, "linear_bf16 fwd differs by {max_fwd}");
        y2.mul(&coeff).sum_all().backward();
        for (name, got, want) in [
            ("dx", gx, x2.grad().unwrap().data()),
            ("dw", gw, w2.grad().unwrap().data()),
            ("db", gb, b2.grad().unwrap().data()),
        ] {
            let max_err = got
                .iter()
                .zip(&want)
                .map(|(a, c)| (a - c).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-6, "linear_bf16 {name} differs by {max_err}");
        }
        // And it really is bf16-rounded, not silently f32: with
        // non-bf16-representable values the output differs from the
        // plain f32 linear.
        let y_f32 = linear(&x.detach(), &w.detach(), Some(&b.detach()));
        let diff = y
            .data()
            .iter()
            .zip(y_f32.data())
            .map(|(a, c)| (a - c).abs())
            .fold(0.0f32, f32::max);
        assert!(diff > 1e-4, "linear_bf16 looks like f32 (diff {diff})");
    }
}

// --- fused elementwise chains (30k tok/s path) -------------------------------
//
// Each of these replaces a chain of generic ops in the MoreLFlash
// training step with one HIP kernel forward + one backward, removing
// launches and intermediate HBM round-trips. CPU paths compose the
// generic ops (same math, gradchecked); ROCm paths dispatch the
// fused kernels. models.rs (MoreLFlash forward) is wired to these.

/// Fused gate transform `offset + scale * sigmoid(x + add)`.
/// beta chain: `sigmoid_affine(x, 2.0, scale, 0.0)`; alpha chain:
/// `sigmoid_affine(x, 5.0, coeff, floor)`. Replaces
/// add_scalar -> sigmoid -> mul_scalar (-> add_scalar).
pub fn sigmoid_affine(x: &Tensor, add: f32, scale: f32, offset: f32) -> Tensor {
    x.sigmoid_affine(add, scale, offset)
}

/// `x` [B,T,3*heads*dh] -> `(q, k, v)` each [B,H,T,dh], q/k through
/// tanh, head-major layout ready for the delta/attention kernels.
/// Replaces 3 narrow copies + 2 tanh + 3 permute copies (8 launches
/// and 3 full [B,T,D] intermediates) with 1 kernel. Layout note:
/// head-major [B,H,T,dh] is what the batched GEMMs and triangular
/// solve want (batch = B*H contiguous), so producing it directly
/// from the [B,T,3D] GEMM output avoids the permute copies entirely.
pub fn qkv_tanh_split_heads(
    x: &Tensor,
    heads: usize,
) -> (Tensor, Tensor, Tensor) {
    x.ensure_f32_storage("qkv_tanh_split_heads");
    assert_eq!(x.ndim(), 3, "qkv_tanh_split_heads: x must be [B,T,3D]");
    let (batch, seq, three_d) = (x.shape()[0], x.shape()[1], x.shape()[2]);
    assert!(
        three_d % 3 == 0 && (three_d / 3) % heads == 0,
        "qkv_tanh_split_heads: last dim {three_d} not divisible by 3*heads {heads}"
    );
    let d = three_d / 3;
    let dh = d / heads;
    if x.device() == Device::Rocm {
        let (qs, ks, vs) =
            rocm_dispatch::qkv_tanh_split_heads(x, batch, seq, heads, dh);
        let shape = vec![batch, heads, seq, dh];
        let q_saved = Tensor::leaf_storage(shape.clone(), qs.clone());
        let k_saved = Tensor::leaf_storage(shape.clone(), ks.clone());
        let x_shape = x.shape().to_vec();
        // Each output's backward contributes its slice of dx with
        // the other grads zeroed; contributions accumulate in x.
        let make = |storage, which: usize| {
            let (q_saved, k_saved) = (q_saved.clone(), k_saved.clone());
            let (shape, x_shape) = (shape.clone(), x_shape.clone());
            Tensor::custom_op_storage(
                vec![x.clone()],
                shape.clone(),
                storage,
                Box::new(move |g| {
                    let zeros = zeros_cached(&shape, Device::Rocm);
                    let (dq, dk, dv) = match which {
                        0 => (g, &zeros, &zeros),
                        1 => (&zeros, g, &zeros),
                        _ => (&zeros, &zeros, g),
                    };
                    vec![Some(Tensor::leaf_storage(
                        x_shape.clone(),
                        rocm_dispatch::qkv_tanh_split_heads_backward(
                            dq, dk, dv, &q_saved, &k_saved, batch, seq, heads,
                            dh,
                        ),
                    ))]
                }),
            )
        };
        return (make(qs, 0), make(ks, 1), make(vs, 2));
    }
    let split = |start: usize, tanh: bool| {
        let part = x.narrow(2, start, d);
        let part = if tanh { part.tanh() } else { part };
        part.reshape(&[batch, seq, heads, dh])
            .permute(&[0, 2, 1, 3])
    };
    (split(0, true), split(d, true), split(2 * d, false))
}

/// `gu` [..., 2*hidden] -> `silu(gate) * up` [..., hidden].
/// Replaces 2 narrow copies + silu + mul with 1 kernel.
pub fn split_silu_mul(gu: &Tensor) -> Tensor {
    // bf16-storage input (bf16-out GEMM epilogue chain) stays bf16
    // on ROCm; CPU bf16 is rounded f32 and composes below.
    if gu.device() == Device::Rocm && gu.is_bf16_storage() {
        assert!(gu.ndim() >= 1, "split_silu_mul: need at least 1 dim");
        let two_hidden = *gu.shape().last().unwrap();
        assert!(two_hidden % 2 == 0, "split_silu_mul: last dim even");
        let hidden = two_hidden / 2;
        let rows = gu.numel() / two_hidden;
        let mut out_shape = gu.shape().to_vec();
        *out_shape.last_mut().unwrap() = hidden;
        let storage = rocm_dispatch::split_silu_mul_bf16(gu, rows, hidden);
        let gu_saved = gu.clone();
        let gu_shape = gu.shape().to_vec();
        return Tensor::custom_op_storage(
            vec![gu.clone()],
            out_shape,
            storage,
            Box::new(move |g| {
                let g_f32 = if g.is_bf16_storage() {
                    Tensor::leaf_storage(
                        g.shape().to_vec(),
                        rocm_dispatch::cast_to_f32(g),
                    )
                } else {
                    g.clone()
                };
                vec![Some(Tensor::leaf_storage(
                    gu_shape.clone(),
                    rocm_dispatch::split_silu_mul_bf16_backward(
                        &gu_saved, &g_f32, rows, hidden,
                    ),
                ))]
            }),
        );
    }
    gu.ensure_f32_storage("split_silu_mul");
    assert!(gu.ndim() >= 1, "split_silu_mul: need at least 1 dim");
    let two_hidden = *gu.shape().last().unwrap();
    assert!(
        two_hidden % 2 == 0,
        "split_silu_mul: last dim {two_hidden} must be even"
    );
    let hidden = two_hidden / 2;
    let rows = gu.numel() / two_hidden;
    let mut out_shape = gu.shape().to_vec();
    *out_shape.last_mut().unwrap() = hidden;
    if gu.device() == Device::Rocm {
        let storage = rocm_dispatch::split_silu_mul(gu, rows, hidden);
        let gu_saved = gu.clone();
        let gu_shape = gu.shape().to_vec();
        return Tensor::custom_op_storage(
            vec![gu.clone()],
            out_shape,
            storage,
            Box::new(move |g| {
                vec![Some(Tensor::leaf_storage(
                    gu_shape.clone(),
                    rocm_dispatch::split_silu_mul_backward(
                        &gu_saved, g, rows, hidden,
                    ),
                ))]
            }),
        );
    }
    let last = (gu.ndim() - 1) as i32;
    let gate = gu.narrow(last, 0, hidden);
    let up = gu.narrow(last, hidden, hidden);
    gate.silu_mul(&up)
}

/// Tap local conv: `out[b,t,i] = taps[0,i]*v[b,t,i] +
/// taps[1,i]*v[b,t-1,i] + taps[2,i]*v[b,t-2,i]` (zero pad),
/// `v` [B,T,D], `taps` [3,D]. Replaces 2 shift copies + 3 broadcast
/// muls + 2 adds with 1 kernel.
pub fn tap_conv(v: &Tensor, taps: &Tensor) -> Tensor {
    v.ensure_f32_storage("tap_conv");
    taps.ensure_f32_storage("tap_conv");
    assert_eq!(v.ndim(), 3, "tap_conv: v must be [B,T,D]");
    let (batch, seq, dim) = (v.shape()[0], v.shape()[1], v.shape()[2]);
    assert_eq!(
        taps.shape(),
        [3, dim],
        "tap_conv: taps shape {:?} != [3, {dim}]",
        taps.shape()
    );
    if v.device() == Device::Rocm {
        let storage = rocm_dispatch::tap_conv(v, taps, batch, seq, dim);
        let (v_saved, taps_saved) = (v.clone(), taps.clone());
        let (need_dv, need_dtaps) = (v.needs_grad(), taps.needs_grad());
        let v_shape = v.shape().to_vec();
        return Tensor::custom_op_storage(
            vec![v.clone(), taps.clone()],
            v_shape.clone(),
            storage,
            Box::new(move |g| {
                let (dv, dtaps) = rocm_dispatch::tap_conv_backward(
                    &v_saved,
                    &taps_saved,
                    g,
                    batch,
                    seq,
                    dim,
                    need_dv,
                    need_dtaps,
                );
                vec![
                    dv.map(|s| Tensor::leaf_storage(v_shape.clone(), s)),
                    dtaps.map(|s| Tensor::leaf_storage(vec![3, dim], s)),
                ]
            }),
        );
    }
    let tap = |i: usize| taps.narrow(0, i, 1).reshape(&[dim]);
    v.mul(&tap(0))
        .add(&v.shift_lag(1, 1).mul(&tap(1)))
        .add(&v.shift_lag(1, 2).mul(&tap(2)))
}

/// RoPE on head-major `x` [B,H,T,dh] (even/odd pairs, freq
/// `10000^(-2i/dh)`). Replaces the composed cos/sin const uploads +
/// swap matmul + mul/add chain (~10 launches) with 1 kernel, and
/// reads the [B,H,T,dh] layout the attention GEMMs produce.
pub fn rope_bhtd(x: &Tensor, pos_offset: usize) -> Tensor {
    x.ensure_f32_storage("rope_bhtd");
    assert_eq!(x.ndim(), 4, "rope_bhtd: x must be [B,H,T,dh]");
    let (batch, heads, seq, dh) =
        (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    assert!(dh % 2 == 0, "rope_bhtd: dh {dh} must be even");
    if x.device() == Device::Rocm {
        let storage =
            rocm_dispatch::rope_bhtd(x, batch, heads, seq, dh, pos_offset, 1);
        let shape = x.shape().to_vec();
        return Tensor::custom_op_storage(
            vec![x.clone()],
            shape.clone(),
            storage,
            Box::new(move |g| {
                vec![Some(Tensor::leaf_storage(
                    shape.clone(),
                    rocm_dispatch::rope_bhtd(
                        g, batch, heads, seq, dh, pos_offset, -1,
                    ),
                ))]
            }),
        );
    }
    let mut out = vec![0.0f32; x.numel()];
    crate::cpu::rope_bhtd_signed(
        &x.data(),
        &mut out,
        batch,
        heads,
        seq,
        dh,
        pos_offset,
        1,
    )
    .unwrap_or_else(|e| panic!("rope_bhtd: {e}"));
    let shape = x.shape().to_vec();
    Tensor::custom_op(x, shape, out, move |g| {
        let mut dx = vec![0.0f32; g.len()];
        crate::cpu::rope_bhtd_signed(
            g,
            &mut dx,
            batch,
            heads,
            seq,
            dh,
            pos_offset,
            -1,
        )
        .unwrap_or_else(|e| panic!("rope_bhtd backward: {e}"));
        dx
    })
}

/// Delta-rule chunk preparation: `logd` [B,H,C], `gram` [B,H,C,C],
/// `beta` [B,C] -> `(l_mat, ratio_incl)` [B,H,C,C] with
/// `l_mat[i,j] = (i>j ? gram*exp(logd_i-logd_j)*beta_j : 0) +
/// (i==j ? 1.0001 : 0)` and `ratio_incl[i,j] = i>=j ?
/// exp(logd_i-logd_j) : 0`. One kernel replaces the diff/mask/exp/
/// mul/eye chain (~11 launches + const-mask uploads per chunk).
///
/// This is the landed step toward a fused chunkwise delta kernel;
/// the remaining per-chunk launches are the GEMMs (gram, u@S, q@S,
/// q@u^T, u^T@be), the triangular solve, and the rhs/be/state
/// elementwise chains. See `cpu::delta_chunkwise` for the full
/// reference math and the fused-kernel design notes.
pub fn delta_chunk_prepare(
    logd: &Tensor,
    gram: &Tensor,
    beta: &Tensor,
) -> (Tensor, Tensor) {
    logd.ensure_f32_storage("delta_chunk_prepare");
    gram.ensure_f32_storage("delta_chunk_prepare");
    beta.ensure_f32_storage("delta_chunk_prepare");
    assert_eq!(logd.ndim(), 3, "delta_chunk_prepare: logd must be [B,H,C]");
    let (batch, heads, chunk) =
        (logd.shape()[0], logd.shape()[1], logd.shape()[2]);
    assert_eq!(
        gram.shape(),
        [batch, heads, chunk, chunk],
        "delta_chunk_prepare: gram shape {:?}",
        gram.shape()
    );
    assert_eq!(
        beta.shape(),
        [batch, chunk],
        "delta_chunk_prepare: beta shape {:?}",
        beta.shape()
    );
    if logd.device() == Device::Rocm {
        let (ls, rs) =
            rocm_dispatch::delta_chunk_prepare(logd, gram, beta, batch, heads, chunk);
        let shape = vec![batch, heads, chunk, chunk];
        let (need_dgram, need_dlogd, need_dbeta) = (
            gram.needs_grad(),
            logd.needs_grad(),
            beta.needs_grad(),
        );
        let make = |storage, is_l: bool| {
            let (logd_s, gram_s, beta_s) =
                (logd.clone(), gram.clone(), beta.clone());
            let shape = shape.clone();
            Tensor::custom_op_storage(
                vec![logd.clone(), gram.clone(), beta.clone()],
                shape.clone(),
                storage,
                Box::new(move |g| {
                    let zeros = zeros_cached(&shape, Device::Rocm);
                    let (dl, dratio) =
                        if is_l { (g, &zeros) } else { (&zeros, g) };
                    let (dgram, dlogd, dbeta) =
                        rocm_dispatch::delta_chunk_prepare_backward(
                            &logd_s,
                            &gram_s,
                            &beta_s,
                            dl,
                            dratio,
                            batch,
                            heads,
                            chunk,
                            need_dgram,
                            need_dlogd,
                            need_dbeta,
                        );
                    vec![
                        dlogd.map(|s| {
                            Tensor::leaf_storage(vec![batch, heads, chunk], s)
                        }),
                        dgram.map(|s| Tensor::leaf_storage(shape.clone(), s)),
                        dbeta
                            .map(|s| Tensor::leaf_storage(vec![batch, chunk], s)),
                    ]
                }),
            )
        };
        return (make(ls, true), make(rs, false));
    }
    // CPU composition mirroring models::gdn_memory exactly.
    let diff = logd
        .reshape(&[batch, heads, chunk, 1])
        .sub(&logd.reshape(&[batch, heads, 1, chunk]));
    let mut strict_log_mask = vec![0.0f32; chunk * chunk];
    let mut incl_log_mask = vec![0.0f32; chunk * chunk];
    let mut strict_mask = vec![0.0f32; chunk * chunk];
    let mut incl_mask = vec![0.0f32; chunk * chunk];
    let mut eye = vec![0.0f32; chunk * chunk];
    for i in 0..chunk {
        for j in 0..chunk {
            if i > j {
                strict_mask[i * chunk + j] = 1.0;
            } else {
                strict_log_mask[i * chunk + j] = -1.0e4;
            }
            if i >= j {
                incl_mask[i * chunk + j] = 1.0;
            } else {
                incl_log_mask[i * chunk + j] = -1.0e4;
            }
            if i == j {
                eye[i * chunk + j] = 1.0001;
            }
        }
    }
    let const_t = |data: Vec<f32>| {
        Tensor::from_slice(&data, &[chunk, chunk])
    };
    let ratio_strict = diff
        .add(&const_t(strict_log_mask))
        .exp()
        .mul(&const_t(strict_mask));
    let ratio_incl = diff
        .add(&const_t(incl_log_mask))
        .exp()
        .mul(&const_t(incl_mask));
    let l_mat = gram
        .mul(&ratio_strict)
        .mul(&beta.reshape(&[batch, 1, 1, chunk]))
        .add(&const_t(eye));
    (l_mat, ratio_incl)
}
