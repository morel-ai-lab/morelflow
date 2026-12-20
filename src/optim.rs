//! Optimizers with PyTorch semantics: [`AdamW`] (decoupled weight decay),
//! [`Muon`] / [`MuonAdamW`] (Newton-Schulz orthogonalized updates for
//! matrix parameters, AdamW for the rest -- the bakeoff `--muon`
//! recipe), and a simple [`SGD`] (optional momentum).
//!
//! Parameters are held as [`Parameter`] clones sharing storage with the
//! model, so `step()` updates the model in place. Parameters with no grad
//! are skipped entirely (including weight decay), matching PyTorch's
//! default behavior for grad-less params.
//!
//! ROCm note: [`AdamW`] moments are tensors on the parameter's
//! device; when parameter, grad and both moments are all
//! device-resident, `step()` launches the fused hand-written HIP
//! AdamW kernel (`kernels/hip/morel_flow_adamw.hip`) per parameter —
//! no host sync, no download. Otherwise (CPU parameters, or a grad
//! that landed on another device) it runs the host reference math
//! (`adamw_ref`), which for ROCm parameters is the explicit priced
//! path: synchronize/download, update, re-upload. [`SGD`] is still
//! host math (velocity is a host vector) on every device.
//! [`clip_grad_norm_`] mirrors PyTorch: device grads are normed and
//! scaled by hand-written HIP kernels (no host sync for the clip
//! itself; returning the norm value reads one float back, priced),
//! CPU grads by host math. Every optimizer step bumps the parameter
//! version, invalidating the bf16 weight cache.
//!
//! Muon is host math on every device (like [`SGD`]): there is no HIP
//! Newton-Schulz kernel yet, so stepping ROCm parameters downloads
//! grads/weights, orthogonalizes on CPU and re-uploads -- correct,
//! but a synchronization per matrix per step. It is a CPU-verified
//! correctness path, **not** a GPU performance path and not yet
//! validated on a card; a fused device kernel is future work in
//! `kernels/hip/` (see docs/TRAINING.md).

use crate::adamw_ref::{adamw_step_ref, bias_corrections};
use crate::nn::Parameter;
use crate::tensor::{rocm_dispatch, Device, Tensor};

/// Which AdamW implementation a step takes for one parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AdamwPath {
    /// Fused HIP kernel; everything device-resident.
    Device,
    /// Host reference math (`adamw_ref::adamw_step_ref`).
    Host,
}

/// Pure dispatch selection (unit-tested on CPU): the fused device
/// kernel runs iff the build has the `rocm` feature and parameter,
/// grad and both moments are all on ROCm. Anything else is the host
/// path — for CPU parameters that is the normal path, not a fallback.
pub(crate) fn adamw_path(
    param: Device,
    grad: Device,
    exp_avg: Device,
    exp_avg_sq: Device,
    rocm_built: bool,
) -> AdamwPath {
    if rocm_built
        && param == Device::Rocm
        && grad == Device::Rocm
        && exp_avg == Device::Rocm
        && exp_avg_sq == Device::Rocm
    {
        AdamwPath::Device
    } else {
        AdamwPath::Host
    }
}

/// AdamW: Adam with decoupled weight decay (`p -= lr * wd * p` before the
/// moment update), bias-corrected moments, eps outside the square root —
/// exactly PyTorch `torch.optim.AdamW` defaults.
pub struct AdamW {
    params: Vec<Parameter>,
    pub lr: f32,
    pub betas: (f32, f32),
    pub eps: f32,
    pub weight_decay: f32,
    /// Per-parameter weight decay (packed-kernel descriptor field).
    /// `new` fills it uniformly; `new_with_weight_decays` allows
    /// the decay/no-decay grouping in ONE optimizer instance, so a
    /// step is one packed launch total instead of one per group.
    weight_decays: Vec<f32>,
    /// Moments as tensors on each parameter's device (device-resident
    /// for ROCm parameters, so the fused kernel updates them in
    /// place). Created at construction: move the model to its device
    /// before creating the optimizer, as in PyTorch.
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    step_count: usize,
}

impl AdamW {
    pub fn new(
        params: Vec<Parameter>,
        lr: f32,
        betas: (f32, f32),
        eps: f32,
        weight_decay: f32,
    ) -> AdamW {
        assert!(lr >= 0.0, "AdamW: lr must be >= 0, got {lr}");
        assert!(
            (0.0..1.0).contains(&betas.0) && (0.0..1.0).contains(&betas.1),
            "AdamW: betas must be in [0, 1), got {betas:?}"
        );
        assert!(eps >= 0.0, "AdamW: eps must be >= 0, got {eps}");
        assert!(weight_decay >= 0.0, "AdamW: weight_decay must be >= 0");
        let m = params
            .iter()
            .map(|p| Tensor::zeros_on(p.tensor().shape(), p.tensor().device()))
            .collect();
        let v = params
            .iter()
            .map(|p| Tensor::zeros_on(p.tensor().shape(), p.tensor().device()))
            .collect();
        let weight_decays = vec![weight_decay; params.len()];
        AdamW {
            params,
            lr,
            betas,
            eps,
            weight_decay,
            weight_decays,
            m,
            v,
            step_count: 0,
        }
    }

    /// AdamW with per-parameter weight decay (e.g. ndim>=2 decay
    /// 0.1, else 0, mirroring the PyTorch baseline grouping) in a
    /// single instance: one packed device launch per step.
    pub fn new_with_weight_decays(
        params: Vec<Parameter>,
        lr: f32,
        betas: (f32, f32),
        eps: f32,
        weight_decays: Vec<f32>,
    ) -> AdamW {
        assert_eq!(
            params.len(),
            weight_decays.len(),
            "AdamW::new_with_weight_decays: {} params, {} decays",
            params.len(),
            weight_decays.len()
        );
        assert!(
            weight_decays.iter().all(|wd| *wd >= 0.0),
            "AdamW: weight decays must be >= 0"
        );
        let mut opt = AdamW::new(params, lr, betas, eps, 0.0);
        opt.weight_decay = weight_decays.first().copied().unwrap_or(0.0);
        opt.weight_decays = weight_decays;
        opt
    }

    /// Per-parameter weight decays in construction order.
    pub fn weight_decays(&self) -> &[f32] {
        &self.weight_decays
    }

    pub fn set_lr(&mut self, lr: f32) {
        assert!(lr >= 0.0, "AdamW: lr must be >= 0, got {lr}");
        self.lr = lr;
    }

    pub fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }

    /// Number of `step()` calls so far (drives bias correction).
    /// Checkpointing (`train::Trainer`) reads/restores this so a
    /// resumed run bias-corrects exactly like an uninterrupted one.
    pub fn step_count(&self) -> usize {
        self.step_count
    }

    /// The parameters this optimizer owns, in construction order.
    pub fn params(&self) -> &[Parameter] {
        &self.params
    }

    /// Export `(exp_avg, exp_avg_sq)` host copies, one pair per
    /// parameter in construction order — the optimizer half of a
    /// training checkpoint. For ROCm moments this is the priced
    /// download path (sync + copy), same as `Tensor::data`.
    pub fn moments(&self) -> Vec<(Vec<f32>, Vec<f32>)> {
        self.m
            .iter()
            .zip(&self.v)
            .map(|(m, v)| (m.data(), v.data()))
            .collect()
    }

    /// Restore moments + step count exported by [`AdamW::moments`]
    /// / [`AdamW::step_count`]. Validates count and per-parameter
    /// lengths before mutating anything; on `Err` the optimizer is
    /// untouched. Writing ROCm moments uploads through the host
    /// path (`set_data_host`), once per resume — not a hot path.
    pub fn load_moments(
        &mut self,
        moments: &[(Vec<f32>, Vec<f32>)],
        step_count: usize,
    ) -> crate::error::Result<()> {
        use crate::error::Error;
        if moments.len() != self.params.len() {
            return Err(Error::InvalidArgument(format!(
                "AdamW::load_moments: {} moment pairs for {} parameters",
                moments.len(),
                self.params.len()
            )));
        }
        for (i, ((m, v), p)) in moments.iter().zip(&self.params).enumerate() {
            let numel = p.tensor().numel();
            if m.len() != numel || v.len() != numel {
                return Err(Error::InvalidArgument(format!(
                    "AdamW::load_moments: parameter {i} has {numel} elements, \
                     moments have m={} v={}",
                    m.len(),
                    v.len()
                )));
            }
        }
        for (i, (m, v)) in moments.iter().enumerate() {
            self.m[i].set_data_host(m);
            self.v[i].set_data_host(v);
        }
        self.step_count = step_count;
        Ok(())
    }

    /// Restore one parameter's moments by construction index
    /// (streaming checkpoint import: one tensor at a time instead of
    /// materializing every moment pair). Validates lengths before
    /// writing. Pair with `set_step_count`.
    pub(crate) fn load_moment(
        &mut self,
        index: usize,
        m: &[f32],
        v: &[f32],
    ) -> crate::error::Result<()> {
        use crate::error::Error;
        let numel = self.params[index].tensor().numel();
        if m.len() != numel || v.len() != numel {
            return Err(Error::InvalidArgument(format!(
                "AdamW::load_moment: parameter {index} has {numel}                  elements, moments have m={} v={}",
                m.len(),
                v.len()
            )));
        }
        self.m[index].set_data_host(m);
        self.v[index].set_data_host(v);
        Ok(())
    }

    /// Set the step count (bias-correction horizon) directly;
    /// streaming-import counterpart of `load_moments`.
    pub(crate) fn set_step_count(&mut self, step_count: usize) {
        self.step_count = step_count;
    }

    pub fn step(&mut self) {
        self.step_count += 1;
        let (b1, b2) = self.betas;
        let (bias_correction1, bias_correction2) =
            bias_corrections(b1, b2, self.step_count as u32);
        let (lr, eps) = (self.lr, self.eps);
        // Device-resident parameters go through ONE packed launch
        // for the whole optimizer (was one launch per parameter:
        // 201 at decayaf scale). Grad-less params are skipped
        // entirely (decay included), PyTorch semantics.
        let mut packed: Vec<(Tensor, Tensor, Tensor, Tensor, f32)> = Vec::new();
        let mut packed_params: Vec<Tensor> = Vec::new();
        for (i, param) in self.params.iter().enumerate() {
            let Some(grad) = param.tensor().grad() else {
                continue;
            };
            let (m, v) = (&self.m[i], &self.v[i]);
            let wd = self.weight_decays[i];
            match adamw_path(
                param.tensor().device(),
                grad.device(),
                m.device(),
                v.device(),
                cfg!(feature = "rocm"),
            ) {
                AdamwPath::Device => {
                    packed.push((
                        param.tensor().clone(),
                        grad,
                        m.clone(),
                        v.clone(),
                        wd,
                    ));
                    packed_params.push(param.tensor().clone());
                }
                AdamwPath::Host => {
                    let grad_data = grad.data();
                    param.tensor().with_data_mut(|p| {
                        m.with_data_mut(|m| {
                            v.with_data_mut(|v| {
                                adamw_step_ref(
                                    p,
                                    &grad_data,
                                    m,
                                    v,
                                    lr,
                                    b1,
                                    b2,
                                    eps,
                                    wd,
                                    self.step_count as u32,
                                );
                            });
                        });
                    });
                }
            }
        }
        if !packed.is_empty() {
            rocm_dispatch::adamw_packed(
                &packed,
                lr,
                b1,
                b2,
                eps,
                bias_correction1,
                bias_correction2,
            );
            // In-place device writes: invalidate bf16 weight caches.
            for param in &packed_params {
                param.bump_version();
            }
        }
    }

}

/// SGD with optional (heavy-ball) momentum and L2 weight decay folded into
/// the gradient, matching PyTorch `torch.optim.SGD` (dampening=0,
/// nesterov=false).
pub struct SGD {
    params: Vec<Parameter>,
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    velocity: Vec<Vec<f32>>,
}

impl SGD {
    pub fn new(params: Vec<Parameter>, lr: f32, momentum: f32, weight_decay: f32) -> SGD {
        assert!(lr >= 0.0, "SGD: lr must be >= 0, got {lr}");
        assert!(momentum >= 0.0, "SGD: momentum must be >= 0");
        let velocity = params
            .iter()
            .map(|p| vec![0.0; p.tensor().numel()])
            .collect();
        SGD {
            params,
            lr,
            momentum,
            weight_decay,
            velocity,
        }
    }

    pub fn set_lr(&mut self, lr: f32) {
        assert!(lr >= 0.0, "SGD: lr must be >= 0, got {lr}");
        self.lr = lr;
    }

    pub fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }

    pub fn step(&mut self) {
        for (i, param) in self.params.iter().enumerate() {
            let Some(grad) = param.tensor().grad_data() else {
                continue;
            };
            let velocity = &mut self.velocity[i];
            let (lr, momentum, wd) = (self.lr, self.momentum, self.weight_decay);
            param.tensor().with_data_mut(|p| {
                for j in 0..p.len() {
                    let g = grad[j] + wd * p[j];
                    if momentum != 0.0 {
                        velocity[j] = momentum * velocity[j] + g;
                        p[j] -= lr * velocity[j];
                    } else {
                        p[j] -= lr * g;
                    }
                }
            });
        }
    }
}


// ---------------------------------------------------------------------
// Muon (+ AdamW hybrid)
// ---------------------------------------------------------------------

/// Keller Jordan's quintic Newton-Schulz coefficients, as used by
/// the bakeoff trainer (`morel-bakeoff/train.py`, `MuonAdamW.step`).
pub const MUON_NS_COEFFS: (f32, f32, f32) = (3.4445, -4.7750, 2.0315);
/// Bakeoff Muon momentum (heavy-ball buffer coefficient).
pub const MUON_MOMENTUM: f32 = 0.95;
/// Bakeoff Muon/AdamW lr ratio: the Muon group's lr is
/// `MUON_LR_RATIO * base_lr`, the AdamW group runs at `base_lr`.
/// (Muon updates are orthogonalized, so their RMS is ~1/sqrt(cols)
/// before the aspect scale; the 33x puts the effective per-element
/// step in the same range AdamW's normalized update produces at
/// `base_lr` for decayaf shapes. It is a recipe constant, not a
/// derived quantity -- changing model width may want re-tuning.)
pub const MUON_LR_RATIO: f32 = 33.0;

/// Orthogonalize a `rows x cols` matrix (row-major) with `steps`
/// quintic Newton-Schulz iterations: returns an approximation of
/// the orthogonal polar factor `U V^T` of the input. This is
/// bakeoff's iteration verbatim. Note the coefficients are tuned
/// for exactly 5 steps: singular values land roughly in
/// [0.5, 1.5] rather than at 1, and iterating further oscillates
/// instead of converging -- 5 is the recipe, not a tolerance.
///
/// ```text
/// X = G / max(||G||_F, 1e-7);  transpose if rows > cols
/// repeat: A = X X^T; B = b A + c A A; X = a X + B X
/// transpose back
/// ```
///
/// Differences from the reference Muon implementation, stated
/// plainly: bakeoff runs this in f32 (`p.grad.float()`) and so do
/// we; Keller's reference casts to bf16 inside the iteration for
/// speed. f32 is the more accurate variant and is what the CPU
/// tests pin. A zero (or near-zero) input returns zeros -- the norm
/// clamp keeps it finite instead of NaN, matching bakeoff.
///
/// Cost is host matmuls: `steps` iterations of `[r,c]x[c,r]` etc.
/// No HIP kernel exists yet (see module docs).
pub fn newton_schulz5(g: &[f32], rows: usize, cols: usize, steps: usize) -> Vec<f32> {
    assert_eq!(g.len(), rows * cols, "newton_schulz5: shape mismatch");
    assert!(rows > 0 && cols > 0, "newton_schulz5: empty matrix");
    let (a, b, c) = MUON_NS_COEFFS;
    let norm = g.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt() as f32;
    let denom = norm.max(1e-7);
    // Work on the wide orientation (rows <= cols) like bakeoff, so
    // the Gram matrix A = X X^T is the smaller one.
    let transposed = rows > cols;
    let (r, cc) = if transposed { (cols, rows) } else { (rows, cols) };
    let mut x = vec![0.0f32; r * cc];
    for i in 0..rows {
        for j in 0..cols {
            let v = g[i * cols + j] / denom;
            if transposed {
                x[j * cc + i] = v;
            } else {
                x[i * cc + j] = v;
            }
        }
    }
    // Host matmul helpers (row-major). Sizes here are weight-matrix
    // sized; clarity over tiling -- this is the correctness path.
    fn matmul(a: &[f32], ar: usize, ac: usize, b: &[f32], bc: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; ar * bc];
        for i in 0..ar {
            for k in 0..ac {
                let aik = a[i * ac + k];
                if aik == 0.0 {
                    continue;
                }
                let brow = &b[k * bc..(k + 1) * bc];
                let orow = &mut out[i * bc..(i + 1) * bc];
                for j in 0..bc {
                    orow[j] += aik * brow[j];
                }
            }
        }
        out
    }
    fn transpose(a: &[f32], ar: usize, ac: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; ar * ac];
        for i in 0..ar {
            for j in 0..ac {
                out[j * ar + i] = a[i * ac + j];
            }
        }
        out
    }
    for _ in 0..steps {
        let xt = transpose(&x, r, cc);
        let gram = matmul(&x, r, cc, &xt, r); // A = X X^T  [r, r]
        let gram2 = matmul(&gram, r, r, &gram, r); // A A
        // B = b*A + c*A*A
        let mut bmat = vec![0.0f32; r * r];
        for i in 0..r * r {
            bmat[i] = b * gram[i] + c * gram2[i];
        }
        let bx = matmul(&bmat, r, r, &x, cc); // B X  [r, cc]
        for i in 0..r * cc {
            x[i] = a * x[i] + bx[i];
        }
    }
    if transposed {
        transpose(&x, r, cc)
    } else {
        x
    }
}

/// Whether a named parameter belongs in the Muon group under the
/// standard recipe: 2-D matrix weights, excluding embeddings and
/// the LM head (those stay on AdamW).
///
/// Bakeoff audit note: bakeoff's literal filter is
/// `p.ndim >= 2 and "embed" not in n and "head" not in n`, but the
/// model's tied embedding is named `emb.weight` -- which contains
/// neither substring, so bakeoff `--muon` actually orthogonalizes
/// the embedding/head too. That contradicts the recipe's intent
/// (and every published Muon setup). This predicate excludes
/// `emb.weight` explicitly; the divergence from bakeoff's literal
/// code is deliberate and documented in docs/TRAINING.md.
pub fn is_muon_param(name: &str, ndim: usize) -> bool {
    ndim == 2
        && name != "emb.weight"
        && !name.contains("embed")
        && !name.contains("head")
        && !name.starts_with("emb.")
}

/// Split named parameters into (Muon group, AdamW group) by
/// [`is_muon_param`], preserving construction order within each
/// group (checkpoint state is positional, so order is contract).
pub fn split_muon_adam(
    named: &[(String, Parameter)],
) -> (Vec<Parameter>, Vec<Parameter>) {
    let (mut muon, mut adam) = (Vec::new(), Vec::new());
    for (name, p) in named {
        if is_muon_param(name, p.shape().len()) {
            muon.push(p.clone());
        } else {
            adam.push(p.clone());
        }
    }
    (muon, adam)
}

/// Muon optimizer for 2-D matrix parameters: Nesterov momentum,
/// Newton-Schulz orthogonalization, aspect-ratio update scale and
/// decoupled weight decay, exactly bakeoff's update:
///
/// ```text
/// buf = mu*buf + g
/// u   = g + mu*buf            (Nesterov; or u = buf if disabled)
/// X   = newton_schulz5(u)
/// p   = p * (1 - lr*wd) - lr * sqrt(max(1, rows/cols)) * X
/// ```
///
/// `lr`/`weight_decay` here are the *Muon group's own* values. In
/// the hybrid recipe ([`MuonAdamW`]) the group lr is
/// `33 * base_lr` and the group wd is `base_wd / 33`, so the decay
/// factor per step is `1 - base_lr*base_wd` (bakeoff writes this
/// as `p.mul_(1 - lr_muon*wd/33)`) while the orthogonalized update
/// is scaled by `33 * base_lr`. Used standalone, pass the values
/// you mean directly.
///
/// Parameters must be exactly 2-D (asserted at construction;
/// flattening conv kernels the way some Muon ports do is not
/// implemented -- this model has no conv weights). Grad-less
/// parameters are skipped entirely, decay included (PyTorch /
/// bakeoff semantics). Host math on every device; see module docs
/// for the ROCm synchronization cost. Momentum buffers are host
/// vectors and are checkpointable via [`Muon::buffers`] /
/// [`Muon::load_buffers`] -- unlike bakeoff, whose
/// `MuonAdamW.state_dict()` returns `{}` and silently drops the
/// buffers on resume.
pub struct Muon {
    params: Vec<Parameter>,
    pub lr: f32,
    pub momentum: f32,
    pub nesterov: bool,
    pub weight_decay: f32,
    pub ns_steps: usize,
    buffers: Vec<Vec<f32>>,
    step_count: usize,
}

impl Muon {
    pub fn new(params: Vec<Parameter>, lr: f32, weight_decay: f32) -> Muon {
        Muon::with_options(params, lr, MUON_MOMENTUM, true, weight_decay, 5)
    }

    pub fn with_options(
        params: Vec<Parameter>,
        lr: f32,
        momentum: f32,
        nesterov: bool,
        weight_decay: f32,
        ns_steps: usize,
    ) -> Muon {
        assert!(lr >= 0.0 && lr.is_finite(), "Muon: lr must be >= 0 finite, got {lr}");
        assert!(
            (0.0..1.0).contains(&momentum),
            "Muon: momentum must be in [0, 1), got {momentum}"
        );
        assert!(
            weight_decay >= 0.0 && weight_decay.is_finite(),
            "Muon: weight_decay must be >= 0 finite"
        );
        assert!(ns_steps >= 1, "Muon: ns_steps must be >= 1");
        for (i, p) in params.iter().enumerate() {
            assert_eq!(
                p.shape().len(),
                2,
                "Muon: parameter {i} has shape {:?}; Muon is for 2-D matrix \
                 weights only (route the rest to AdamW, see split_muon_adam)",
                p.shape()
            );
        }
        let buffers = params
            .iter()
            .map(|p| vec![0.0; p.tensor().numel()])
            .collect();
        Muon {
            params,
            lr,
            momentum,
            nesterov,
            weight_decay,
            ns_steps,
            buffers,
            step_count: 0,
        }
    }

    pub fn set_lr(&mut self, lr: f32) {
        assert!(lr >= 0.0 && lr.is_finite(), "Muon: lr must be >= 0 finite, got {lr}");
        self.lr = lr;
    }

    pub fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }

    pub fn params(&self) -> &[Parameter] {
        &self.params
    }

    pub fn step_count(&self) -> usize {
        self.step_count
    }

    /// Momentum buffers, one per parameter in construction order
    /// (the Muon half of a training checkpoint).
    pub fn buffers(&self) -> Vec<Vec<f32>> {
        self.buffers.clone()
    }

    /// Restore buffers + step count from [`Muon::buffers`] /
    /// [`Muon::step_count`]. Validates before mutating; on `Err`
    /// the optimizer is untouched.
    pub fn load_buffers(
        &mut self,
        buffers: &[Vec<f32>],
        step_count: usize,
    ) -> crate::error::Result<()> {
        use crate::error::Error;
        if buffers.len() != self.params.len() {
            return Err(Error::InvalidArgument(format!(
                "Muon::load_buffers: {} buffers for {} parameters",
                buffers.len(),
                self.params.len()
            )));
        }
        for (i, (buf, p)) in buffers.iter().zip(&self.params).enumerate() {
            if buf.len() != p.tensor().numel() {
                return Err(Error::InvalidArgument(format!(
                    "Muon::load_buffers: parameter {i} has {} elements, \
                     buffer has {}",
                    p.tensor().numel(),
                    buf.len()
                )));
            }
        }
        self.buffers = buffers.to_vec();
        self.step_count = step_count;
        Ok(())
    }

    pub fn step(&mut self) {
        self.step_count += 1;
        let (lr, mu, wd) = (self.lr, self.momentum, self.weight_decay);
        for (i, param) in self.params.iter().enumerate() {
            let Some(grad) = param.tensor().grad_data() else {
                continue;
            };
            let (rows, cols) = (param.shape()[0], param.shape()[1]);
            let buf = &mut self.buffers[i];
            let mut u = vec![0.0f32; grad.len()];
            for j in 0..grad.len() {
                buf[j] = mu * buf[j] + grad[j];
                u[j] = if self.nesterov {
                    grad[j] + mu * buf[j]
                } else {
                    buf[j]
                };
            }
            let ortho = newton_schulz5(&u, rows, cols, self.ns_steps);
            let scale = (rows as f32 / cols as f32).max(1.0).sqrt();
            let decay = 1.0 - lr * wd;
            let step = lr * scale;
            param.tensor().with_data_mut(|p| {
                for j in 0..p.len() {
                    p[j] = p[j] * decay - step * ortho[j];
                }
            });
        }
    }
}

/// The hybrid recipe: matrix parameters on [`Muon`], everything
/// else (embeddings, head, norms, biases, scalars) on [`AdamW`]
/// with weight decay 0 -- bakeoff's `--muon` grouping, with the
/// `emb.weight` exclusion fixed (see [`is_muon_param`]).
///
/// LR semantics: one `base_lr` drives both groups; Muon runs at
/// `MUON_LR_RATIO * base_lr` with wd `base_wd / MUON_LR_RATIO`
/// (per-step decay factor `1 - base_lr*base_wd`, bakeoff's
/// `1 - lr_muon*wd/33`), AdamW at `base_lr`, wd 0, betas/eps as
/// given (bakeoff: (0.9, 0.95), 1e-8). [`MuonAdamW::set_lr`] takes
/// the base lr, so an LR scheduler written for AdamW drives the
/// hybrid unchanged.
pub struct MuonAdamW {
    muon: Muon,
    adam: AdamW,
    base_lr: f32,
}

impl MuonAdamW {
    pub fn new(
        muon_params: Vec<Parameter>,
        adam_params: Vec<Parameter>,
        base_lr: f32,
        betas: (f32, f32),
        eps: f32,
        weight_decay: f32,
    ) -> MuonAdamW {
        assert!(
            base_lr >= 0.0 && base_lr.is_finite(),
            "MuonAdamW: base_lr must be >= 0 finite, got {base_lr}"
        );
        let muon = Muon::new(
            muon_params,
            base_lr * MUON_LR_RATIO,
            weight_decay / MUON_LR_RATIO,
        );
        let adam = AdamW::new(adam_params, base_lr, betas, eps, 0.0);
        MuonAdamW { muon, adam, base_lr }
    }

    /// Set the base lr (Muon group follows at 33x).
    pub fn set_lr(&mut self, base_lr: f32) {
        assert!(
            base_lr >= 0.0 && base_lr.is_finite(),
            "MuonAdamW: base_lr must be >= 0 finite, got {base_lr}"
        );
        self.base_lr = base_lr;
        self.muon.set_lr(base_lr * MUON_LR_RATIO);
        self.adam.set_lr(base_lr);
    }

    pub fn base_lr(&self) -> f32 {
        self.base_lr
    }

    pub fn zero_grad(&self) {
        self.muon.zero_grad();
        self.adam.zero_grad();
    }

    pub fn step(&mut self) {
        self.muon.step();
        self.adam.step();
    }

    pub fn muon(&self) -> &Muon {
        &self.muon
    }

    pub fn adam(&self) -> &AdamW {
        &self.adam
    }

    pub fn muon_mut(&mut self) -> &mut Muon {
        &mut self.muon
    }

    pub fn adam_mut(&mut self) -> &mut AdamW {
        &mut self.adam
    }
}


/// PyTorch clip coefficient: `max_norm / (total_norm + 1e-6)`,
/// applied only when below 1. Pure logic, unit-tested.
pub(crate) fn clip_coef(total_norm: f32, max_norm: f32) -> f32 {
    let coef = max_norm / (total_norm + 1e-6);
    if coef < 1.0 {
        coef
    } else {
        1.0
    }
}

/// Global-norm grad clipping, PyTorch `clip_grad_norm_` semantics:
/// computes the L2 norm over all parameter grads present (grad-less
/// params skipped), scales every grad in place by
/// `min(1, max_norm / (norm + 1e-6))` when that coefficient is below
/// 1, and returns the pre-clip total norm.
///
/// Device path (all grads on ROCm): squared-norm partials + reduce +
/// scale are HIP kernel launches on the current stream — the clip
/// itself never synchronizes and is HIP-Graph-capture legal; only
/// reading the returned norm back (one float) syncs, which is the
/// priced part (PyTorch pays the same for its return value; under
/// graph capture, capture the clip and read the norm outside).
/// CPU path is host math. Mixed-device grads panic (explicit, no
/// silent partial clip).
pub fn clip_grad_norm_(params: &[Parameter], max_norm: f32) -> f32 {
    assert!(
        max_norm > 0.0 && max_norm.is_finite(),
        "clip_grad_norm_ max_norm {max_norm} must be positive finite"
    );
    let grads: Vec<Tensor> = params
        .iter()
        .filter_map(|p| p.tensor().grad())
        .collect();
    if grads.is_empty() {
        return 0.0;
    }
    let device = grads[0].device();
    assert!(
        grads.iter().all(|g| g.device() == device),
        "clip_grad_norm_: grads span multiple devices"
    );
    match device {
        Device::Rocm => {
            let total_sq = rocm_dispatch::grad_clip_packed(&grads, max_norm);
            // Priced readback of the single norm float (sync).
            Tensor::leaf_storage(vec![1], total_sq).item().sqrt()
        }
        Device::Cpu => {
            let mut total_sq = 0.0f64;
            for g in &grads {
                for &x in &g.data() {
                    total_sq += (x as f64) * (x as f64);
                }
            }
            let total_norm = total_sq.sqrt() as f32;
            let coef = clip_coef(total_norm, max_norm);
            if coef < 1.0 {
                for g in &grads {
                    g.with_data_mut(|data| {
                        for x in data.iter_mut() {
                            *x *= coef;
                        }
                    });
                }
            }
            total_norm
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Tensor;

    fn param_with_grad(value: f32, grad: f32) -> Parameter {
        let p = Parameter::new(Tensor::from_slice(&[value], &[1]));
        // loss = value * grad  =>  d loss / d value = grad
        p.tensor().mul_scalar(grad).sum_all().backward();
        p
    }


    #[test]
    fn clip_coef_matches_pytorch() {
        // Below max: no scaling. Above: max/(norm+1e-6).
        assert_eq!(clip_coef(0.5, 1.0), 1.0);
        assert!((clip_coef(2.0, 1.0) - 1.0 / 2.000001).abs() < 1e-7);
        assert!((clip_coef(10.0, 1.0) - 0.1).abs() < 1e-6);
    }

    #[test]
    fn clip_grad_norm_cpu_scales_and_reports() {
        // grads 3 and 4 -> norm 5; clip to 1.0 scales by ~0.2.
        let p1 = param_with_grad(1.0, 3.0);
        let p2 = param_with_grad(1.0, 4.0);
        let norm = clip_grad_norm_(&[p1.clone(), p2.clone()], 1.0);
        assert!((norm - 5.0).abs() < 1e-6, "norm {norm}");
        let g1 = p1.tensor().grad().unwrap().data()[0];
        let g2 = p2.tensor().grad().unwrap().data()[0];
        assert!((g1 - 0.6).abs() < 1e-5, "g1 {g1}");
        assert!((g2 - 0.8).abs() < 1e-5, "g2 {g2}");
        // Second clip with generous max_norm: no change, norm ~1.
        let norm2 = clip_grad_norm_(&[p1.clone(), p2.clone()], 10.0);
        assert!((norm2 - 1.0).abs() < 1e-5, "norm2 {norm2}");
        // No grads at all -> 0.
        let p3 = Parameter::new(Tensor::from_slice(&[1.0], &[1]));
        assert_eq!(clip_grad_norm_(&[p3], 1.0), 0.0);
    }

    #[test]
    fn adamw_one_step_known_value() {
        // p=1, g=0.5, lr=0.1: m_hat=0.5, v_hat=0.25, update=0.1*0.5/0.5=0.1
        let p = param_with_grad(1.0, 0.5);
        let mut opt = AdamW::new(vec![p.clone()], 0.1, (0.9, 0.999), 1e-8, 0.0);
        opt.step();
        assert!((p.tensor().data()[0] - 0.9).abs() < 1e-6);
        // zero_grad clears through the optimizer handle.
        opt.zero_grad();
        assert!(p.grad().is_none());
        // Step with no grad is a no-op (incl. weight decay).
        let p2 = Parameter::new(Tensor::from_slice(&[1.0], &[1]));
        let mut opt2 = AdamW::new(vec![p2.clone()], 0.1, (0.9, 0.999), 1e-8, 0.5);
        opt2.step();
        assert_eq!(p2.tensor().data()[0], 1.0);
    }

    #[test]
    fn adamw_decoupled_weight_decay() {
        // wd=0.1, lr=0.1: decay removes lr*wd*p = 0.01 before the Adam
        // update of 0.1 -> 0.89.
        let p = param_with_grad(1.0, 0.5);
        let mut opt = AdamW::new(vec![p.clone()], 0.1, (0.9, 0.999), 1e-8, 0.1);
        opt.step();
        assert!((p.tensor().data()[0] - 0.89).abs() < 1e-6);
    }

    #[test]
    fn adamw_reduces_quadratic_loss() {
        let p = Parameter::new(Tensor::from_slice(&[3.0, -2.0], &[2]));
        let mut opt = AdamW::new(vec![p.clone()], 0.05, (0.9, 0.999), 1e-8, 0.0);
        for _ in 0..100 {
            opt.zero_grad();
            let t = p.tensor();
            t.mul(t).sum_all().backward();
            opt.step();
        }
        let data = p.tensor().data();
        assert!(data[0].abs() < 0.5 && data[1].abs() < 0.5, "data {data:?}");
    }

    #[test]
    fn sgd_momentum_and_plain() {
        // Plain: p -= lr*g = 1 - 0.1*0.5 = 0.95
        let p = param_with_grad(1.0, 0.5);
        let mut opt = SGD::new(vec![p.clone()], 0.1, 0.0, 0.0);
        opt.step();
        assert!((p.tensor().data()[0] - 0.95).abs() < 1e-6);

        // Momentum 0.9, constant grad 0.5 each step:
        // v1=0.5 -> p=0.95; v2=0.9*0.5+0.5=0.95 -> p=0.95-0.095=0.855
        let p = Parameter::new(Tensor::from_slice(&[1.0], &[1]));
        let mut opt = SGD::new(vec![p.clone()], 0.1, 0.9, 0.0);
        for _ in 0..2 {
            opt.zero_grad();
            p.tensor().mul_scalar(0.5).sum_all().backward();
            opt.step();
        }
        assert!((p.tensor().data()[0] - 0.855).abs() < 1e-6);
    }

    #[test]
    fn adamw_dispatch_selection() {
        use Device::{Cpu, Rocm};
        // All device-resident + rocm build: fused kernel.
        assert_eq!(adamw_path(Rocm, Rocm, Rocm, Rocm, true), AdamwPath::Device);
        // No rocm feature: never the device kernel.
        assert_eq!(adamw_path(Rocm, Rocm, Rocm, Rocm, false), AdamwPath::Host);
        // Any one tensor off-device: host path.
        assert_eq!(adamw_path(Cpu, Rocm, Rocm, Rocm, true), AdamwPath::Host);
        assert_eq!(adamw_path(Rocm, Cpu, Rocm, Rocm, true), AdamwPath::Host);
        assert_eq!(adamw_path(Rocm, Rocm, Cpu, Rocm, true), AdamwPath::Host);
        assert_eq!(adamw_path(Rocm, Rocm, Rocm, Cpu, true), AdamwPath::Host);
        // Plain CPU training: host path (the normal CPU path).
        assert_eq!(adamw_path(Cpu, Cpu, Cpu, Cpu, true), AdamwPath::Host);
    }

    #[test]
    fn adamw_per_param_weight_decay_matches_two_instances() {
        // One packed instance with per-param wd == decay + nodecay
        // instances stepped together (CPU reference for the packed
        // device kernel's per-descriptor wd).
        let make = || {
            (
                param_with_grad(1.0, 0.5),
                param_with_grad(2.0, -0.25),
                param_with_grad(0.5, 0.1),
            )
        };
        let (a1, a2, a3) = make();
        let mut packed = AdamW::new_with_weight_decays(
            vec![a1.clone(), a2.clone(), a3.clone()],
            0.1,
            (0.9, 0.95),
            1e-8,
            vec![0.1, 0.0, 0.05],
        );
        packed.step();
        packed.step();
        let (b1, b2, b3) = make();
        let mut decay = AdamW::new(vec![b1.clone(), b3.clone()], 0.1, (0.9, 0.95), 1e-8, 0.0);
        // b3 needs wd 0.05, b1 0.1: use per-param on the split too
        // for exactness of the comparison target.
        decay.weight_decays = vec![0.1, 0.05];
        let mut nodecay = AdamW::new(vec![b2.clone()], 0.1, (0.9, 0.95), 1e-8, 0.0);
        decay.step();
        nodecay.step();
        decay.step();
        nodecay.step();
        for (a, b) in [(a1, b1), (a2, b2), (a3, b3)] {
            assert!(
                (a.tensor().data()[0] - b.tensor().data()[0]).abs() < 1e-7,
                "packed {} vs split {}",
                a.tensor().data()[0],
                b.tensor().data()[0]
            );
        }
        assert_eq!(packed.weight_decays(), [0.1, 0.0, 0.05]);
    }

    #[test]
    fn adamw_bias_corrections_match_ref() {
        // The optimizer and the device kernel share adamw_ref's
        // coefficients; pin the values the step passes down.
        let (bc1, bc2) = bias_corrections(0.9, 0.95, 1);
        assert!((bc1 - 0.1).abs() < 1e-7 && (bc2 - 0.05).abs() < 1e-7);
        let (bc1, bc2) = bias_corrections(0.9, 0.95, 10);
        assert!((bc1 - (1.0 - 0.9f32.powi(10))).abs() < 1e-7);
        assert!((bc2 - (1.0 - 0.95f32.powi(10))).abs() < 1e-7);
    }
    // ---- Muon ----

    fn gram_deviation_from_identity(x: &[f32], rows: usize, cols: usize) -> f32 {
        // For rows<=cols check X X^T ~= I_rows; else X^T X ~= I_cols.
        let (n, wide) = if rows <= cols { (rows, true) } else { (cols, false) };
        let mut worst = 0.0f32;
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0f32;
                if wide {
                    for k in 0..cols {
                        s += x[i * cols + k] * x[j * cols + k];
                    }
                } else {
                    for k in 0..rows {
                        s += x[k * cols + i] * x[k * cols + j];
                    }
                }
                let want = if i == j { 1.0 } else { 0.0 };
                worst = worst.max((s - want).abs());
            }
        }
        worst
    }

    #[test]
    fn newton_schulz_orthogonalizes_wide_tall_square() {
        // Deterministic pseudo-random matrices, varied aspect/scale.
        for (rows, cols, seed) in [(8usize, 16usize, 1u64), (16, 8, 2), (12, 12, 3), (4, 64, 4), (64, 4, 5)] {
            let g = Tensor::randn(&[rows, cols], seed).data();
            for scale in [1.0f32, 100.0, 0.001] {
                let gs: Vec<f32> = g.iter().map(|v| v * scale).collect();
                let x = newton_schulz5(&gs, rows, cols, 5);
                let dev = gram_deviation_from_identity(&x, rows, cols);
                // 5 quintic steps are an *approximate* orthogonalizer
                // (that is the Muon design point): singular values
                // are pushed toward 1 but the smallest lag, so the
                // Gram deviation is bounded, not ~0. More steps
                // converge to the true polar factor.
                assert!(
                    dev < 0.65,
                    "{rows}x{cols} scale {scale}: gram deviation {dev}"
                );
                // Frobenius norm: singular values in ~[0.5, 1.5]
                // => ||X||_F within [0.5, 1.5] * sqrt(min(rows, cols)).
                let fro: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
                let n = rows.min(cols) as f32;
                assert!(
                    fro > 0.45 * n.sqrt() && fro < 1.55 * n.sqrt(),
                    "{rows}x{cols}: fro {fro}, sqrt(min) {}",
                    n.sqrt()
                );
                // Scale invariance: NS(G) == NS(cG) for c > 0.
                let x1 = newton_schulz5(&g, rows, cols, 5);
                let diff = x.iter().zip(&x1).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                assert!(diff < 1e-4, "scale invariance diff {diff}");
            }
        }
        // Zero matrix -> zeros, finite (norm clamp, bakeoff semantics).
        let z = newton_schulz5(&vec![0.0; 24], 4, 6, 5);
        assert!(z.iter().all(|v| *v == 0.0));
        // Rank-1 input: polar factor is rank-1 semi-orthogonal,
        // Frobenius norm 1.
        let g: Vec<f32> = (0..6).flat_map(|i| (0..4).map(move |j| (i + 1) as f32 * (j + 2) as f32)).collect();
        let x = newton_schulz5(&g, 6, 4, 5);
        let fro: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((0.5..=1.5).contains(&fro), "rank-1 fro {fro}");
    }

    #[test]
    fn newton_schulz_matches_reference_formula() {
        // Independent re-implementation of the quintic iteration in
        // f64 (no transpose trick: always iterate on G directly via
        // the symmetric form X <- aX + b X(X^T X) + c X(X^T X)^2,
        // which is algebraically the same iteration). Agreement
        // pins coefficients, normalization and orientation handling.
        let (rows, cols) = (10usize, 6usize);
        let g = Tensor::randn(&[rows, cols], 7).data();
        let (a, b, c) = (3.4445f64, -4.7750f64, 2.0315f64);
        let norm = g.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
        let mut x: Vec<f64> = g.iter().map(|v| *v as f64 / norm.max(1e-7)).collect();
        let mm = |a_: &[f64], ar: usize, ac: usize, b_: &[f64], bc: usize| -> Vec<f64> {
            let mut out = vec![0.0; ar * bc];
            for i in 0..ar {
                for k in 0..ac {
                    for j in 0..bc {
                        out[i * bc + j] += a_[i * ac + k] * b_[k * bc + j];
                    }
                }
            }
            out
        };
        for _ in 0..5 {
            // XtX [cols, cols]
            let mut xt = vec![0.0f64; rows * cols];
            for i in 0..rows { for j in 0..cols { xt[j * rows + i] = x[i * cols + j]; } }
            let xtx = mm(&xt, cols, rows, &x, cols);
            let xtx2 = mm(&xtx, cols, cols, &xtx, cols);
            let x1 = mm(&x, rows, cols, &xtx, cols);
            let x2 = mm(&x, rows, cols, &xtx2, cols);
            for i in 0..rows * cols {
                x[i] = a * x[i] + b * x1[i] + c * x2[i];
            }
        }
        let got = newton_schulz5(&g, rows, cols, 5);
        let diff = got.iter().zip(&x).map(|(u, v)| (*u as f64 - v).abs()).fold(0.0, f64::max);
        assert!(diff < 1e-4, "NS vs f64 reference diff {diff}");
    }

    #[test]
    fn muon_grouping_excludes_embedding_and_non_matrix() {
        assert!(is_muon_param("blocks.0.wqkv.weight", 2));
        assert!(is_muon_param("blocks.1.ffn_down.weight", 2));
        assert!(!is_muon_param("emb.weight", 2), "tied embedding/head stays AdamW");
        assert!(!is_muon_param("last.w", 1));
        assert!(!is_muon_param("blocks.0.norm.w", 1));
        assert!(!is_muon_param("blocks.0.wg.weight", 1));
        let named = vec![
            ("emb.weight".to_string(), Parameter::new(Tensor::zeros(&[10, 4]))),
            ("blocks.0.wo.weight".to_string(), Parameter::new(Tensor::zeros(&[4, 4]))),
            ("last.w".to_string(), Parameter::new(Tensor::zeros(&[4]))),
        ];
        let (muon, adam) = split_muon_adam(&named);
        assert_eq!(muon.len(), 1);
        assert_eq!(adam.len(), 2);
    }

    #[test]
    fn muon_one_step_matches_bakeoff_formula() {
        // p [4,2] (tall: aspect scale sqrt(2)), constant grad g.
        // buf = g, u = g + 0.95g = 1.95g; NS(u) = NS(g).
        // p' = p*(1-lr*wd) - lr*sqrt(2)*NS(g).
        let p0: Vec<f32> = (0..8).map(|i| 0.1 * i as f32 - 0.3).collect();
        let g: Vec<f32> = vec![0.5, -0.25, 1.0, 0.75, -0.5, 0.125, 0.3, -0.9];
        let p = Parameter::new(Tensor::from_slice(&p0, &[4, 2]));
        // loss = sum(p * g) => grad = g
        let gt = Tensor::from_slice(&g, &[4, 2]);
        p.tensor().mul(&gt).sum_all().backward();
        let (lr, wd) = (0.02f32, 0.1f32);
        let mut opt = Muon::new(vec![p.clone()], lr, wd);
        opt.step();
        let ortho = newton_schulz5(&g, 4, 2, 5);
        let scale = 2.0f32.sqrt();
        for j in 0..8 {
            let want = p0[j] * (1.0 - lr * wd) - lr * scale * ortho[j];
            assert!(
                (p.tensor().data()[j] - want).abs() < 1e-6,
                "j={j} got {} want {want}",
                p.tensor().data()[j]
            );
        }
        assert_eq!(opt.step_count(), 1);
        // Grad-less step: no decay, no change (but step count moves,
        // same as AdamW here).
        opt.zero_grad();
        let before = p.tensor().data();
        opt.step();
        assert_eq!(p.tensor().data(), before);
    }

    #[test]
    fn muon_adamw_hybrid_lr_and_wd_semantics() {
        let m = Parameter::new(Tensor::zeros(&[4, 4]));
        let a = Parameter::new(Tensor::zeros(&[4]));
        let mut opt = MuonAdamW::new(vec![m], vec![a], 6e-4, (0.9, 0.95), 1e-8, 0.1);
        assert!((opt.muon().lr - 33.0 * 6e-4).abs() < 1e-9);
        assert!((opt.muon().weight_decay - 0.1 / 33.0).abs() < 1e-9);
        // Per-step decay factor is 1 - base_lr*base_wd (bakeoff).
        let decay = 1.0 - opt.muon().lr * opt.muon().weight_decay;
        assert!((decay - (1.0 - 6e-4 * 0.1)).abs() < 1e-9);
        assert_eq!(opt.adam().weight_decay, 0.0);
        opt.set_lr(3e-4);
        assert!((opt.muon().lr - 33.0 * 3e-4).abs() < 1e-9);
        assert_eq!(opt.adam().lr, 3e-4);
        assert_eq!(opt.base_lr(), 3e-4);
    }

    #[test]
    fn muon_tiny_training_loss_decreases_and_state_roundtrips() {
        // Learn W [8,8] mapping fixed X -> Y = X @ W* (linear model,
        // MSE). Muon on W; loss must drop substantially.
        let x = Tensor::randn(&[16, 8], 11);
        let w_star = Tensor::randn(&[8, 8], 12).mul_scalar(0.5);
        let y = crate::no_grad(|| x.matmul(&w_star));
        let run = |steps: usize, resume: Option<(Vec<Vec<f32>>, usize, Vec<f32>)>| {
            let w = Parameter::new(Tensor::randn(&[8, 8], 13).mul_scalar(0.1));
            if let Some((_, _, wdata)) = &resume {
                w.tensor().set_data_host(wdata);
            }
            let mut opt = Muon::new(vec![w.clone()], 0.02, 0.0);
            if let Some((bufs, sc, _)) = &resume {
                opt.load_buffers(bufs, *sc).unwrap();
            }
            let mut losses = Vec::new();
            for _ in 0..steps {
                opt.zero_grad();
                let pred = x.matmul(w.tensor());
                let diff = pred.sub(&y);
                let loss = diff.mul(&diff).sum_all().div_scalar(16.0 * 8.0);
                losses.push(loss.item());
                loss.backward();
                opt.step();
            }
            (losses, opt.buffers(), opt.step_count(), w.tensor().data())
        };
        let (losses, _, _, _) = run(60, None);
        assert!(
            losses[59] < losses[0] * 0.2,
            "muon loss {} -> {}",
            losses[0],
            losses[59]
        );
        // Resume exactness: 30 + (save/load) + 30 == 60 uninterrupted,
        // bitwise on CPU (buffers carry the momentum state bakeoff drops).
        let (_, bufs, sc, wdata) = run(30, None);
        let (losses_resumed, _, sc2, wdata2) = run(30, Some((bufs, sc, wdata)));
        assert_eq!(sc2, 60);
        assert!((losses_resumed[29] - losses[59]).abs() < 1e-7);
        let (_, _, _, wdata_full) = run(60, None);
        assert_eq!(wdata2, wdata_full);
        // load_buffers validation leaves state untouched on Err.
        let w = Parameter::new(Tensor::zeros(&[4, 4]));
        let mut opt = Muon::new(vec![w], 0.01, 0.0);
        assert!(opt.load_buffers(&[vec![0.0; 3]], 0).is_err());
        assert!(opt.load_buffers(&[], 0).is_err());
        assert_eq!(opt.step_count(), 0);
    }

}
