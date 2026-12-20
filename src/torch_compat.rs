//! PyTorch-style compatibility API on top of the existing framework layer
//! ([`crate::tensor`] / [`crate::nn`] / [`crate::functional`] /
//! [`crate::optim`]).
//!
//! Layout mirrors PyTorch: [`torch`] (factories + free tensor ops),
//! [`nn`] (modules + `nn::init`), [`F`] (`torch.nn.functional`), and
//! [`optim`] (optimizers with torch-style parameter groups). Tensor
//! methods that PyTorch has but [`Tensor`] does not are provided by the
//! [`TorchCompatExt`] extension trait (import it to use them).
//!
//! # Audit summary (what already existed vs. what this module adds)
//!
//! Already in the framework, reused here by delegation (autograd and ROCm
//! kernels included): `Tensor::{zeros,ones,full,zeros_on,from_slice,randn,
//! rand}` (CPU, seed-explicit), broadcasting `add/sub/mul/div`, scalar ops,
//! `neg/abs/tanh/sigmoid/silu/relu/gelu(exact)/exp/log/sqrt/rsqrt/clamp`,
//! `sum/mean(dim,keepdim)`, `sum_all/mean_all`, `softmax/log_softmax`,
//! `rms_norm`, `l2_normalize`, `reshape/reshape_signed(-1)/view/permute
//! (usize dims)/transpose/narrow/select/chunk/split(sizes)/cat/unsqueeze/
//! squeeze(dim, must be size 1)/cumsum/tril_masked_fill/broadcast_to/
//! matmul`, `nn::{Linear,Embedding,RMSNorm,LayerNorm,Dropout,Sequential,
//! ModuleList}` with torch parameter names (`weight`/`bias`, indexed
//! `"0.weight"`), `functional::{linear,rms_norm,silu,relu,gelu,softmax,
//! log_softmax,normalize,embedding,cross_entropy(mean,[N,V]),mse_loss,
//! scaled_dot_product_attention(causal bool),dropout(p,training,seed)}`,
//! `optim::{AdamW,SGD,clip_grad_norm_}`, `no_grad`, and a strict-ish
//! `Module::load_state_dict` (all-or-nothing, single-key error messages).
//!
//! Added here: factory options (`device`/`dtype`/`requires_grad`/`seed`),
//! `empty/arange/linspace/eye/randint/randperm/*_like`, `manual_seed`,
//! dtype names with explicit errors for unsupported dtypes, device-string
//! parsing, `stack`, `gather/scatter/scatter_add/index_select/masked_fill`,
//! `max/min/argmax/argmin/topk`, `clamp_min/clamp_max`, tensor `pow`,
//! `where/maximum/minimum`, comparisons, `var/std/prod`, multi-dim
//! `sum/mean`, `flatten/expand(-1)/repeat/tril/triu`, signed-dim
//! `permute/view`, `squeeze()` (all dims), F `gelu(approximate='tanh')`,
//! cross-entropy `reduction/ignore_index/label_smoothing`, SDPA
//! `attn_mask/dropout_p/scale`, `layer_norm/group_norm/one_hot/pad/
//! embedding(padding_idx)`, nn constructors with torch defaults,
//! activation modules, `ModuleDict`/named `Sequential`, general
//! `LayerNorm`/`RMSNorm` over `normalized_shape`, `nn::init::*`,
//! optimizer parameter groups, and torch-style `load_state_dict`
//! strict/non-strict reporting ([`LoadReport`]).
//!
//! # Semantics and deliberate deviations
//!
//! - **Dtypes.** Storage is f32 (bf16 = rounded-f32 tag on CPU, true bf16
//!   storage on ROCm). Only `float32` and `bfloat16` exist; requesting
//!   `float64`/`int64`/`bool`/etc. is an explicit `Err(NotImplemented)` /
//!   panic, never a silent downgrade to f32. Index/mask tensors are
//!   therefore f32 tensors holding integral / 0-1 values (exact for
//!   indices < 2^24); `argmax`/`topk` indices come back as f32, not int64.
//! - **Dtype promotion.** PyTorch: bf16+bf16 -> bf16, bf16+f32 -> f32,
//!   scalar operands do not promote. The raw framework ops always tag
//!   outputs f32 (CPU bf16-tagged inputs compute in f32), so raw
//!   `a.add(&b)` on two CPU bf16 tensors yields an f32-tagged result —
//!   a divergence from torch. The compat binary/unary wrappers
//!   ([`torch::add`] etc., [`F`] activations) re-cast a bf16-promoted
//!   result back to bf16 (differentiable straight-through cast) to match
//!   torch. On ROCm, bf16-storage operands to generic ops panic
//!   `NotImplemented` in the framework (no bf16 kernel yet) — explicit,
//!   never a silent widening or CPU fallback.
//! - **Broadcasting.** Right-aligned, size-1 dims expand, 0-dim tensors
//!   broadcast — same as torch, and the framework's binary ops already
//!   implement it (backward sums over broadcast dims). One framework
//!   edge diverges: its broadcast-shape helper maps `[0]` with `[1]` to
//!   `[1]`, where torch gives `[0]`. Compat binary ops pre-check with
//!   torch rules and handle the empty-result case explicitly.
//! - **Devices.** `Device::Rocm` is the GPU. [`torch::parse_device`]
//!   accepts `"cpu"`, `"rocm"`, `"rocm:0"` and also `"cuda"`/`"cuda:0"`
//!   (PyTorch-on-ROCm reports device type `cuda`); any other index is an
//!   explicit error (single-GPU framework). Ops composed from existing
//!   differentiable ops run on ROCm through those kernels; ops with no
//!   ROCm kernel and no exact composition (`argmax/topk/max/min` values,
//!   tensor `pow`, `prod`, comparisons, `sign/floor/...`) panic
//!   `NotImplemented` on ROCm instead of silently downloading to CPU.
//!   `gather/scatter/index_select` read the *index* tensor on host
//!   (documented sync, same precedent as `nn::Embedding::forward`) and
//!   compute on-device via mask compositions — correct but
//!   O(dim-size)/O(index-numel) mask materializations, not a fused kernel.
//! - **Autograd.** Composed ops differentiate through the composition;
//!   CPU-only custom ops register a real backward via the crate-internal
//!   custom-op hook. Comparison/`isnan`/`isinf` outputs are detached
//!   (torch bool tensors carry no grad). `Tensor: Clone` in this
//!   framework is a shared handle, *not* torch's copying `clone()`;
//!   [`TorchCompatExt::clone_copy`] is the differentiable copy.
//! - **RNG.** `manual_seed` + a counter feed the framework's splitmix64
//!   generators. Streams are reproducible for a given seed but are *not*
//!   bit-compatible with PyTorch's RNG. `randn`/`rand` on ROCm generate
//!   on host and upload (no device RNG yet; same as the dropout mask).
//! - **`empty`** returns zeros. Torch leaves contents uninitialized, so
//!   zeros conforms to the contract and is safer.
//! - **Errors panic** for shape/dim/device misuse (framework convention,
//!   the Rust analogue of torch raising); recoverable paths
//!   (`load_state_dict`, dtype/device parsing) return [`Result`].

use crate::error::{Error, Result};
use crate::nn::{Module, Parameter};
use crate::tensor::{broadcast_to_data, grad_enabled, reduce_grad_to, DType, Device, Storage, Tensor};

// ---------------------------------------------------------------------------
// Small shared helpers
// ---------------------------------------------------------------------------

pub(crate) fn numel_of(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Normalize a possibly-negative dim; panics torch-style when out of range.
pub(crate) fn norm_dim(dim: i32, ndim: usize, op: &str) -> usize {
    let d = if dim < 0 { dim + ndim as i32 } else { dim };
    assert!(
        d >= 0 && (d as usize) < ndim,
        "{op}: dimension {dim} out of range for tensor with {ndim} dims"
    );
    d as usize
}

pub(crate) fn strides_of(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

pub(crate) fn unravel(mut flat: usize, shape: &[usize]) -> Vec<usize> {
    let mut idx = vec![0usize; shape.len()];
    for i in (0..shape.len()).rev() {
        idx[i] = flat % shape[i];
        flat /= shape[i];
    }
    idx
}

/// Torch broadcast shape, including the 0-size rule (`[0]` with `[1]`
/// broadcasts to `[0]`, `[0]` with `[3]` is an error).
pub(crate) fn broadcast_shape_torch(a: &[usize], b: &[usize], op: &str) -> Vec<usize> {
    let ndim = a.len().max(b.len());
    let mut out = vec![1usize; ndim];
    for i in 0..ndim {
        let da = if i + a.len() >= ndim { a[i + a.len() - ndim] } else { 1 };
        let db = if i + b.len() >= ndim { b[i + b.len() - ndim] } else { 1 };
        out[i] = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            panic!("{op}: shapes {a:?} and {b:?} are not broadcast-compatible")
        };
    }
    out
}

pub(crate) fn not_implemented(what: String) -> ! {
    panic!("NotImplemented: {what}")
}

/// Panic explicitly when an op has no ROCm kernel and no exact on-device
/// composition. Never silently download/compute on CPU.
pub(crate) fn ensure_cpu(op: &str, tensors: &[&Tensor]) {
    for t in tensors {
        if t.device() == Device::Rocm {
            not_implemented(format!(
                "ROCm {op}: no HIP kernel and no exact composed form yet; \
                 refusing silent CPU fallback (move the tensor to CPU explicitly if that is intended)"
            ));
        }
    }
}

/// CPU custom op with a slice-level backward, registered through the
/// crate-internal autograd hook (`Tensor::custom_op_storage`, the same
/// hook `functional` uses for embedding/cross-entropy). `backward` maps
/// grad-output data to per-parent grad data (`None` = no grad).
pub(crate) fn cpu_custom_op(
    op: &str,
    parents: Vec<Tensor>,
    shape: Vec<usize>,
    data: Vec<f32>,
    backward: impl Fn(&[f32]) -> Vec<Option<Vec<f32>>> + 'static,
) -> Tensor {
    ensure_cpu(op, &parents.iter().collect::<Vec<_>>());
    assert_eq!(
        data.len(),
        numel_of(&shape),
        "{op}: internal data/shape mismatch"
    );
    let parent_shapes: Vec<Vec<usize>> = parents.iter().map(|p| p.shape().to_vec()).collect();
    Tensor::custom_op_storage(
        parents,
        shape,
        Storage::host(data),
        Box::new(move |g: &Tensor| {
            let g_data = g.data();
            backward(&g_data)
                .into_iter()
                .zip(parent_shapes.iter())
                .map(|(grad, shape)| grad.map(|d| Tensor::from_slice(&d, shape)))
                .collect()
        }),
    )
}

/// Empty (0-numel) differentiable output on `device`, for broadcast /
/// indexing cases whose result has a 0-size dim. Backward returns zeros
/// of each parent's shape.
pub(crate) fn empty_output(parents: Vec<Tensor>, shape: Vec<usize>, device: Device) -> Tensor {
    assert_eq!(numel_of(&shape), 0, "empty_output: shape {shape:?} is not empty");
    let storage = Tensor::zeros_on(&shape, device).storage_clone();
    let parent_shapes: Vec<(Vec<usize>, Device)> =
        parents.iter().map(|p| (p.shape().to_vec(), p.device())).collect();
    Tensor::custom_op_storage(
        parents,
        shape,
        storage,
        Box::new(move |_g: &Tensor| {
            parent_shapes
                .iter()
                .map(|(shape, device)| Some(Tensor::zeros_on(shape, *device)))
                .collect()
        }),
    )
}

/// Re-tag a CPU result as bf16 when torch promotion says bf16 but the
/// framework op tagged it f32. Differentiable (straight-through cast).
/// ROCm bf16 storage never reaches here: framework ops panic first.
pub(crate) fn preserve_bf16(input_dtype: DType, out: Tensor) -> Tensor {
    if input_dtype == DType::Bf16 && out.dtype() == DType::F32 && out.device() == Device::Cpu {
        out.to_bf16()
    } else {
        out
    }
}

/// Validate that index-tensor values are integral and in `[0, size)`,
/// returning them as `usize`. Reads the tensor on host (explicit sync
/// for ROCm tensors, documented at call sites).
pub(crate) fn read_indices(index: &Tensor, size: usize, op: &str) -> Vec<usize> {
    index
        .data()
        .iter()
        .map(|&v| {
            assert!(
                v >= 0.0 && v.fract() == 0.0 && (v as usize) < size,
                "{op}: index value {v} out of range for dim of size {size}"
            );
            v as usize
        })
        .collect()
}

// ---------------------------------------------------------------------------
// state_dict loading with torch-style strict reporting
// ---------------------------------------------------------------------------

/// In-memory state dict: ordered `(name, tensor)` pairs (the framework's
/// existing representation; torch's `OrderedDict` analogue).
pub type StateDict = Vec<(String, Tensor)>;

/// Result of a non-strict [`load_state_dict`]: keys the module expected
/// but the state did not provide, and keys the state provided that the
/// module does not have. Mirrors torch's `_IncompatibleKeys`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadReport {
    pub missing_keys: Vec<String>,
    pub unexpected_keys: Vec<String>,
}

impl LoadReport {
    pub fn is_ok(&self) -> bool {
        self.missing_keys.is_empty() && self.unexpected_keys.is_empty()
    }

    /// Torch-style report text, e.g.
    /// `Missing key(s) in state_dict: "0.weight". Unexpected key(s) ...`.
    pub fn describe(&self) -> String {
        fn quoted(keys: &[String]) -> String {
            keys.iter()
                .map(|k| format!("\"{k}\""))
                .collect::<Vec<_>>()
                .join(", ")
        }
        let mut parts = Vec::new();
        if !self.missing_keys.is_empty() {
            parts.push(format!(
                "Missing key(s) in state_dict: {}",
                quoted(&self.missing_keys)
            ));
        }
        if !self.unexpected_keys.is_empty() {
            parts.push(format!(
                "Unexpected key(s) in state_dict: {}",
                quoted(&self.unexpected_keys)
            ));
        }
        parts.join(". ")
    }
}

impl std::fmt::Display for LoadReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.describe())
    }
}

/// `module.state_dict()` (parameter tensors, detached copies).
pub fn state_dict(module: &dyn Module) -> StateDict {
    module.state_dict()
}

/// Torch `load_state_dict(state, strict=...)`.
///
/// - `strict=true`: any missing or unexpected key is an `Err` whose
///   message lists *all* of them in torch's format, and nothing is
///   mutated.
/// - `strict=false`: matching keys are loaded; missing/unexpected keys
///   are returned in the [`LoadReport`].
/// - Shape mismatches on matching keys are an `Err` in both modes
///   (torch raises on size mismatch regardless of `strict`), listing
///   every mismatch; nothing is mutated.
/// - Duplicate keys in `state` are an `Err` (a torch dict cannot hold
///   duplicates; silently taking the first would hide a bug).
///
/// Values are written through the host path (download source if needed,
/// upload into the parameter), casting to f32 master storage; a bf16
/// source tensor contributes its widened values, as torch casts on load.
pub fn load_state_dict(
    module: &mut dyn Module,
    state: &[(String, Tensor)],
    strict: bool,
) -> Result<LoadReport> {
    load_state_dict_named(module, "Module", state, strict)
}

/// [`load_state_dict`] with the module class name used in error text
/// (torch prints e.g. `Error(s) in loading state_dict for Sequential:`).
pub fn load_state_dict_named(
    module: &mut dyn Module,
    module_name: &str,
    state: &[(String, Tensor)],
    strict: bool,
) -> Result<LoadReport> {
    let params = module.named_parameters();

    let mut seen: Vec<&str> = Vec::new();
    let mut duplicates: Vec<String> = Vec::new();
    for (name, _) in state {
        if seen.contains(&name.as_str()) && !duplicates.contains(name) {
            duplicates.push(name.clone());
        }
        seen.push(name.as_str());
    }
    if !duplicates.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "load_state_dict: duplicate key(s) in state_dict: {}",
            duplicates
                .iter()
                .map(|k| format!("\"{k}\""))
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }

    let report = LoadReport {
        missing_keys: params
            .iter()
            .filter(|(name, _)| !state.iter().any(|(n, _)| n == name))
            .map(|(name, _)| name.clone())
            .collect(),
        unexpected_keys: state
            .iter()
            .filter(|(name, _)| !params.iter().any(|(n, _)| n == name))
            .map(|(name, _)| name.clone())
            .collect(),
    };

    // Shape mismatches are errors in both modes; collect all of them.
    let mut mismatches: Vec<String> = Vec::new();
    for (name, param) in &params {
        if let Some((_, tensor)) = state.iter().find(|(n, _)| n == name) {
            if tensor.shape() != param.shape() {
                mismatches.push(format!(
                    "size mismatch for {name}: copying a param with shape {:?} \
                     from checkpoint, the shape in current model is {:?}",
                    tensor.shape(),
                    param.shape()
                ));
            }
        }
    }
    if !mismatches.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "Error(s) in loading state_dict for {module_name}:\n\t{}",
            mismatches.join("\n\t")
        )));
    }

    if strict && !report.is_ok() {
        return Err(Error::InvalidArgument(format!(
            "Error(s) in loading state_dict for {module_name}:\n\t{}",
            report.describe()
        )));
    }

    for (name, param) in &params {
        if let Some((_, tensor)) = state.iter().find(|(n, _)| n == name) {
            param.tensor().set_data_host(&tensor.data());
        }
    }
    Ok(report)
}

// ---------------------------------------------------------------------------
// Tensor method extensions
// ---------------------------------------------------------------------------

/// PyTorch `Tensor` methods the framework [`Tensor`] does not have yet.
/// Methods that already exist inherently (`view/reshape/transpose/
/// permute(usize)/cat/split/chunk/mean(dim)/sum(dim)/exp/log/sqrt/clamp/
/// softmax/...`) are *not* duplicated here; this trait adds the missing
/// set plus signed-dim variants. Import the trait to call them.
pub trait TorchCompatExt {
    /// `tensor.dim()` — number of dimensions (inherent: `ndim()`).
    fn dim(&self) -> usize;
    /// `tensor.size(dim)` (negative dims allowed).
    fn size(&self, dim: i32) -> usize;
    /// Torch-on-ROCm reports `is_cuda() == true` for GPU tensors.
    fn is_cuda(&self) -> bool;
    /// Differentiable copy (torch `clone()`). Framework `Clone` is a
    /// shared handle; this materializes fresh storage, grad flows back
    /// unchanged. ROCm bf16 storage: explicit `NotImplemented`.
    fn clone_copy(&self) -> Tensor;
    /// Cast to f32 (torch `.float()`), differentiable.
    fn float(&self) -> Tensor;
    /// Cast to bf16 (torch `.bfloat16()`), differentiable.
    fn bfloat16(&self) -> Tensor;
    /// Cast by torch dtype; unsupported dtypes are an explicit `Err`.
    fn to_dtype_named(&self, dtype: torch::TorchDType) -> Result<Tensor>;
    /// Move to CPU (torch `.cpu()`); leaf, keeps `requires_grad` flag.
    fn cpu(&self) -> Tensor;
    /// Move to ROCm GPU. Panics `NotImplemented` without the `rocm`
    /// feature — never silently stays on CPU.
    fn rocm(&self) -> Tensor;
    /// Alias for [`TorchCompatExt::rocm`] (PyTorch-ROCm device type).
    fn cuda(&self) -> Tensor;

    /// `view` with signed dims (one `-1` inferred, 0-size dims allowed).
    fn view_signed(&self, shape: &[i64]) -> Tensor;
    /// `permute` with signed dims.
    fn permute_signed(&self, dims: &[i64]) -> Tensor;
    /// `squeeze()` — remove *all* size-1 dims.
    fn squeeze_all(&self) -> Tensor;
    /// `squeeze(dim)` torch semantics: no-op (shared handle) when the
    /// dim is not size 1. (Inherent `squeeze(dim)` asserts size 1.)
    fn squeeze_dim(&self, dim: i32) -> Tensor;
    /// `flatten(start_dim, end_dim)` inclusive, signed dims.
    fn flatten(&self, start_dim: i32, end_dim: i32) -> Tensor;
    /// `expand(sizes)` with `-1` = keep existing dim; may add leading
    /// dims. Materializes a copy (framework tensors are always
    /// contiguous), differentiable.
    fn expand_signed(&self, sizes: &[i64]) -> Tensor;
    /// `repeat(repeats)` — tile along each dim, differentiable.
    fn repeat(&self, repeats: &[usize]) -> Tensor;
    /// Lower-triangular part of the last two dims (batch dims kept),
    /// `diagonal` offset as in torch. Differentiable.
    fn tril(&self, diagonal: i32) -> Tensor;
    /// Upper-triangular part; see [`TorchCompatExt::tril`].
    fn triu(&self, diagonal: i32) -> Tensor;

    /// Sum over several dims (torch `sum(dim=(...))`).
    fn sum_dims(&self, dims: &[i32], keepdim: bool) -> Tensor;
    /// Mean over several dims.
    fn mean_dims(&self, dims: &[i32], keepdim: bool) -> Tensor;
    /// Variance over `dim`; `correction=1` is torch's default unbiased
    /// estimator, `correction=0` is population variance.
    fn var_dim(&self, dim: i32, correction: f32, keepdim: bool) -> Tensor;
    /// Standard deviation over `dim`; see [`TorchCompatExt::var_dim`].
    fn std_dim(&self, dim: i32, correction: f32, keepdim: bool) -> Tensor;
    /// Variance of all elements.
    fn var_all(&self, correction: f32) -> Tensor;
    /// Standard deviation of all elements.
    fn std_all(&self, correction: f32) -> Tensor;
    /// Product over `dim`. CPU only (no ROCm kernel; explicit panic).
    fn prod_dim(&self, dim: i32, keepdim: bool) -> Tensor;
    /// `(values, indices)` max over `dim`; indices are f32 (no int64
    /// dtype), first occurrence wins ties. Values are differentiable
    /// (subgradient routes to the argmax). CPU only.
    fn max_dim(&self, dim: i32, keepdim: bool) -> (Tensor, Tensor);
    /// `(values, indices)` min over `dim`; see `max_dim`. CPU only.
    fn min_dim(&self, dim: i32, keepdim: bool) -> (Tensor, Tensor);
    /// Max of all elements (scalar). CPU only.
    fn max_all(&self) -> Tensor;
    /// Min of all elements (scalar). CPU only.
    fn min_all(&self) -> Tensor;
    /// Indices (f32) of max over `dim`. CPU only.
    fn argmax_dim(&self, dim: i32, keepdim: bool) -> Tensor;
    /// Indices (f32) of min over `dim`. CPU only.
    fn argmin_dim(&self, dim: i32, keepdim: bool) -> Tensor;
    /// Flat index (f32 scalar) of the maximum element. CPU only.
    fn argmax_all(&self) -> Tensor;
    /// Flat index (f32 scalar) of the minimum element. CPU only.
    fn argmin_all(&self) -> Tensor;
    /// `(values, indices)` top-k over `dim`. Values differentiable,
    /// indices f32 detached, ties broken by lower index first.
    /// `sorted=false` still returns sorted order (torch leaves the
    /// order unspecified then). CPU only.
    fn topk(&self, k: usize, dim: i32, largest: bool, sorted: bool) -> (Tensor, Tensor);

    /// `clamp(min=...)` only.
    fn clamp_min(&self, min: f32) -> Tensor;
    /// `clamp(max=...)` only.
    fn clamp_max(&self, max: f32) -> Tensor;
    /// Elementwise `self ** exponent` (tensor exponent, broadcasting).
    /// CPU only: ROCm has no pow-binary kernel and the composed
    /// `exp(y*log(x))` form would silently change the domain
    /// (negative bases), so ROCm panics `NotImplemented`.
    fn pow_tensor(&self, exponent: &Tensor) -> Tensor;
    /// `masked_fill(mask, value)`: mask broadcasts to `self`'s shape,
    /// nonzero = fill. CPU exact (including inf/nan in `self` at filled
    /// positions, grad zeroed there). ROCm: composed form, mask must
    /// hold 0/1 values and inf/nan at filled positions propagates
    /// (`0 * inf`) — documented divergence, no silent CPU compute.
    fn masked_fill(&self, mask: &Tensor, value: f32) -> Tensor;
    /// `index_select(dim, index)`. Differentiable; ROCm via narrow+cat
    /// kernels.
    fn index_select(&self, dim: i32, index: &[usize]) -> Tensor;
    /// `index_select` with an f32 index tensor (host-read; explicit
    /// sync for ROCm index tensors).
    fn index_select_tensor(&self, dim: i32, index: &Tensor) -> Tensor;
    /// `gather(dim, index)`: `index` same ndim as `self`, other dims
    /// `<= self`'s. Differentiable w.r.t. `self`. Index is host-read
    /// (explicit sync on ROCm); compute is an on-device one-hot mask
    /// composition, O(size(dim)) terms.
    fn gather(&self, dim: i32, index: &Tensor) -> Tensor;
    /// `scatter(dim, index, src)`: differentiable w.r.t. both `self`
    /// and `src`. Duplicate indices: last write wins (torch leaves
    /// this nondeterministic). Index host-read; mask composition,
    /// O(index.numel * self.numel) work — correctness path, not a
    /// fused kernel.
    fn scatter(&self, dim: i32, index: &Tensor, src: &Tensor) -> Tensor;
    /// `scatter_add(dim, index, src)`; see `scatter`.
    fn scatter_add(&self, dim: i32, index: &Tensor, src: &Tensor) -> Tensor;
    /// `scatter_fill(dim, index, value)`; see `scatter`.
    fn scatter_fill(&self, dim: i32, index: &Tensor, value: f32) -> Tensor;

    /// `torch.where(cond, self, other)` as a method on the true-branch.
    /// Broadcasting. CPU exact; ROCm composed form requires `cond`
    /// values in {0, 1} and inf/nan in the unselected branch propagates.
    fn where_(&self, cond: &Tensor, other: &Tensor) -> Tensor;
    /// Elementwise maximum (broadcasting). CPU exact (nan propagates);
    /// ROCm composed `b + relu(a-b)` (nan caveat), grad to the larger
    /// operand, to `other` on ties.
    fn maximum(&self, other: &Tensor) -> Tensor;
    /// Elementwise minimum (broadcasting); see `maximum`.
    fn minimum(&self, other: &Tensor) -> Tensor;

    /// Comparisons returning an f32 0/1 mask (no bool dtype), detached
    /// like torch bool tensors. Broadcasting. CPU only.
    fn eq(&self, other: &Tensor) -> Tensor;
    fn ne(&self, other: &Tensor) -> Tensor;
    fn gt(&self, other: &Tensor) -> Tensor;
    fn ge(&self, other: &Tensor) -> Tensor;
    fn lt(&self, other: &Tensor) -> Tensor;
    fn le(&self, other: &Tensor) -> Tensor;
    /// `sign` (0 at 0), zero grad. CPU only.
    fn sign(&self) -> Tensor;
    /// `floor`, zero grad. CPU only.
    fn floor(&self) -> Tensor;
    /// `ceil`, zero grad. CPU only.
    fn ceil(&self) -> Tensor;
    /// `round` (half to even, as torch), zero grad. CPU only.
    fn round(&self) -> Tensor;
    /// `log2`, differentiable. CPU only.
    fn log2(&self) -> Tensor;
    /// `log10`, differentiable. CPU only.
    fn log10(&self) -> Tensor;
    /// f32 0/1 mask, detached. CPU only.
    fn isnan(&self) -> Tensor;
    /// f32 0/1 mask, detached. CPU only.
    fn isinf(&self) -> Tensor;
}

/// Extreme-value reduction shared by max/min/argmax/argmin/topk.
/// Returns (values, indices, flat positions of chosen elements in `x`
/// in output order, output shape).
fn extreme_dim(
    x: &Tensor,
    dim: i32,
    keepdim: bool,
    largest: bool,
    op: &str,
) -> (Vec<f32>, Vec<f32>, Vec<usize>, Vec<usize>) {
    ensure_cpu(op, &[x]);
    let d = norm_dim(dim, x.ndim(), op);
    let shape = x.shape().to_vec();
    assert!(shape[d] > 0, "{op}: cannot reduce over empty dim {dim}");
    let data = x.data();
    let strides = strides_of(&shape);
    let mut out_shape = shape.clone();
    out_shape.remove(d);
    let outer: usize = shape[..d].iter().product();
    let inner: usize = shape[d + 1..].iter().product();
    let n = shape[d];
    let mut values = Vec::with_capacity(outer * inner);
    let mut indices = Vec::with_capacity(outer * inner);
    let mut positions = Vec::with_capacity(outer * inner);
    for o in 0..outer {
        for i in 0..inner {
            let base = o * n * inner + i;
            let mut best_k = 0usize;
            let mut best_v = data[base];
            for k in 1..n {
                let v = data[base + k * inner];
                // Strict comparison: first occurrence wins ties. NaN
                // comparisons are false, so a leading NaN stays chosen
                // (torch propagates NaN in max reductions).
                if (largest && v > best_v) || (!largest && v < best_v) {
                    best_v = v;
                    best_k = k;
                }
            }
            values.push(best_v);
            indices.push(best_k as f32);
            positions.push(base + best_k * inner);
            let _ = strides;
        }
    }
    let final_shape = if keepdim {
        let mut s = shape.clone();
        s[d] = 1;
        s
    } else {
        out_shape
    };
    (values, indices, positions, final_shape)
}

impl TorchCompatExt for Tensor {
    fn dim(&self) -> usize {
        self.ndim()
    }

    fn size(&self, dim: i32) -> usize {
        self.shape()[norm_dim(dim, self.ndim(), "size")]
    }

    fn is_cuda(&self) -> bool {
        self.device() == Device::Rocm
    }

    fn clone_copy(&self) -> Tensor {
        let shape = self.shape().to_vec();
        preserve_bf16(self.dtype(), self.broadcast_to(&shape))
    }

    fn float(&self) -> Tensor {
        self.to_f32()
    }

    fn bfloat16(&self) -> Tensor {
        self.to_bf16()
    }

    fn to_dtype_named(&self, dtype: torch::TorchDType) -> Result<Tensor> {
        Ok(self.to_dtype(dtype.to_dtype()?))
    }

    fn cpu(&self) -> Tensor {
        self.to(Device::Cpu)
    }

    fn rocm(&self) -> Tensor {
        self.to(Device::Rocm)
    }

    fn cuda(&self) -> Tensor {
        self.to(Device::Rocm)
    }

    fn view_signed(&self, shape: &[i64]) -> Tensor {
        let mut known = 1usize;
        let mut infer_at: Option<usize> = None;
        for (i, &d) in shape.iter().enumerate() {
            if d == -1 {
                assert!(infer_at.is_none(), "view: at most one -1 dim in {shape:?}");
                infer_at = Some(i);
            } else {
                assert!(d >= 0, "view: invalid dim {d} in {shape:?}");
                known *= d as usize;
            }
        }
        let mut out: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        if let Some(i) = infer_at {
            if known == 0 {
                assert_eq!(
                    self.numel(),
                    0,
                    "view: cannot infer -1 for shape {shape:?} with {} elements",
                    self.numel()
                );
                out[i] = 0;
            } else {
                assert!(
                    self.numel() % known == 0,
                    "view: shape {shape:?} is invalid for {} elements",
                    self.numel()
                );
                out[i] = self.numel() / known;
            }
        }
        self.reshape(&out)
    }

    fn permute_signed(&self, dims: &[i64]) -> Tensor {
        let dims: Vec<usize> = dims
            .iter()
            .map(|&d| {
                assert!(
                    d >= -(self.ndim() as i64) && d < self.ndim() as i64,
                    "permute: dim {d} out of range for {}-dim tensor",
                    self.ndim()
                );
                if d < 0 {
                    (d + self.ndim() as i64) as usize
                } else {
                    d as usize
                }
            })
            .collect();
        self.permute(&dims)
    }

    fn squeeze_all(&self) -> Tensor {
        let shape: Vec<usize> = self.shape().iter().copied().filter(|&d| d != 1).collect();
        self.reshape(&shape)
    }

    fn squeeze_dim(&self, dim: i32) -> Tensor {
        let d = norm_dim(dim, self.ndim(), "squeeze");
        if self.shape()[d] == 1 {
            let mut shape = self.shape().to_vec();
            shape.remove(d);
            self.reshape(&shape)
        } else {
            self.clone()
        }
    }

    fn flatten(&self, start_dim: i32, end_dim: i32) -> Tensor {
        if self.ndim() == 0 {
            return self.reshape(&[1]);
        }
        let start = norm_dim(start_dim, self.ndim(), "flatten");
        let end = norm_dim(end_dim, self.ndim(), "flatten");
        assert!(
            start <= end,
            "flatten: start_dim {start_dim} must be <= end_dim {end_dim}"
        );
        let mut shape: Vec<usize> = self.shape()[..start].to_vec();
        shape.push(self.shape()[start..=end].iter().product());
        shape.extend_from_slice(&self.shape()[end + 1..]);
        self.reshape(&shape)
    }

    fn expand_signed(&self, sizes: &[i64]) -> Tensor {
        assert!(
            sizes.len() >= self.ndim(),
            "expand: {} sizes for {}-dim tensor",
            sizes.len(),
            self.ndim()
        );
        let offset = sizes.len() - self.ndim();
        let mut target = Vec::with_capacity(sizes.len());
        for (i, &s) in sizes.iter().enumerate() {
            if s == -1 {
                assert!(
                    i >= offset,
                    "expand: -1 is not allowed for new leading dims in {sizes:?}"
                );
                target.push(self.shape()[i - offset]);
            } else {
                assert!(s >= 0, "expand: invalid size {s} in {sizes:?}");
                let s = s as usize;
                if i >= offset {
                    let existing = self.shape()[i - offset];
                    assert!(
                        existing == s || existing == 1,
                        "expand: cannot expand dim {} of size {existing} to {s}",
                        i - offset
                    );
                }
                target.push(s);
            }
        }
        preserve_bf16(self.dtype(), self.broadcast_to(&target))
    }

    fn repeat(&self, repeats: &[usize]) -> Tensor {
        assert!(!repeats.is_empty(), "repeat: no repeats given");
        let ndim = repeats.len().max(self.ndim());
        let mut reps = vec![1usize; ndim - repeats.len()];
        reps.extend_from_slice(repeats);
        let mut shape = vec![1usize; ndim - self.ndim()];
        shape.extend_from_slice(self.shape());
        if reps.iter().any(|&r| r == 0) {
            let out_shape: Vec<usize> =
                shape.iter().zip(&reps).map(|(s, r)| s * r).collect();
            return empty_output(vec![self.clone()], out_shape, self.device());
        }
        let mut out = self.reshape(&shape);
        for (d, &r) in reps.iter().enumerate() {
            if r > 1 {
                let pieces: Vec<Tensor> = (0..r).map(|_| out.clone()).collect();
                out = Tensor::cat(&pieces, d as i32);
            }
        }
        preserve_bf16(self.dtype(), out)
    }

    fn tril(&self, diagonal: i32) -> Tensor {
        self.triangular(diagonal, true)
    }

    fn triu(&self, diagonal: i32) -> Tensor {
        self.triangular(diagonal, false)
    }

    fn sum_dims(&self, dims: &[i32], keepdim: bool) -> Tensor {
        if dims.is_empty() {
            return self.clone_copy();
        }
        let mut ds: Vec<usize> = dims.iter().map(|&d| norm_dim(d, self.ndim(), "sum")).collect();
        ds.sort_unstable();
        ds.dedup();
        assert_eq!(ds.len(), dims.len(), "sum: duplicate dims in {dims:?}");
        let mut out = self.clone();
        for &d in &ds {
            out = out.sum(d as i32, true);
        }
        if keepdim {
            out
        } else {
            for &d in ds.iter().rev() {
                out = out.squeeze(d as i32);
            }
            out
        }
    }

    fn mean_dims(&self, dims: &[i32], keepdim: bool) -> Tensor {
        if dims.is_empty() {
            return self.clone_copy();
        }
        let count: usize = dims
            .iter()
            .map(|&d| self.shape()[norm_dim(d, self.ndim(), "mean")])
            .product();
        self.sum_dims(dims, keepdim).mul_scalar(1.0 / count as f32)
    }

    fn var_dim(&self, dim: i32, correction: f32, keepdim: bool) -> Tensor {
        let d = norm_dim(dim, self.ndim(), "var");
        let n = self.shape()[d] as f32;
        let mean = self.mean(dim, true);
        let centered = self.sub(&mean);
        let biased = centered.mul(&centered).mean(dim, true);
        let out = biased.mul_scalar(n / (n - correction));
        if keepdim {
            out
        } else {
            out.squeeze(d as i32)
        }
    }

    fn std_dim(&self, dim: i32, correction: f32, keepdim: bool) -> Tensor {
        self.var_dim(dim, correction, keepdim).sqrt()
    }

    fn var_all(&self, correction: f32) -> Tensor {
        let n = self.numel() as f32;
        let mean = self.mean_all();
        let centered = self.sub(&mean);
        centered
            .mul(&centered)
            .mean_all()
            .mul_scalar(n / (n - correction))
    }

    fn std_all(&self, correction: f32) -> Tensor {
        self.var_all(correction).sqrt()
    }

    fn prod_dim(&self, dim: i32, keepdim: bool) -> Tensor {
        ensure_cpu("prod", &[self]);
        let d = norm_dim(dim, self.ndim(), "prod");
        let shape = self.shape().to_vec();
        let data = self.data();
        let outer: usize = shape[..d].iter().product();
        let inner: usize = shape[d + 1..].iter().product();
        let n = shape[d];
        let mut out = vec![0.0f32; outer * inner];
        for o in 0..outer {
            for i in 0..inner {
                let mut p = 1.0f32;
                for k in 0..n {
                    p *= data[o * n * inner + k * inner + i];
                }
                out[o * inner + i] = p;
            }
        }
        let final_shape = if keepdim {
            let mut s = shape.clone();
            s[d] = 1;
            s
        } else {
            let mut s = shape.clone();
            s.remove(d);
            s
        };
        let out_for_bwd = out.clone();
        preserve_bf16(
            self.dtype(),
            cpu_custom_op(
                "prod",
                vec![self.clone()],
                final_shape,
                out,
                move |g| {
                    let mut dx = vec![0.0f32; data.len()];
                    for o in 0..outer {
                        for i in 0..inner {
                            let base = o * n * inner + i;
                            let zeros = (0..n).filter(|&k| data[base + k * inner] == 0.0).count();
                            for k in 0..n {
                                let pos = base + k * inner;
                                dx[pos] = if zeros == 0 {
                                    g[o * inner + i] * out_for_bwd[o * inner + i] / data[pos]
                                } else if zeros == 1 && data[pos] == 0.0 {
                                    let p: f32 = (0..n)
                                        .filter(|&j| j != k)
                                        .map(|j| data[base + j * inner])
                                        .product();
                                    g[o * inner + i] * p
                                } else {
                                    0.0
                                };
                            }
                        }
                    }
                    vec![Some(dx)]
                },
            ),
        )
    }

    fn max_dim(&self, dim: i32, keepdim: bool) -> (Tensor, Tensor) {
        let (values, indices, positions, shape) = extreme_dim(self, dim, keepdim, true, "max");
        let numel = self.numel();
        let values_t = preserve_bf16(
            self.dtype(),
            cpu_custom_op(
                "max",
                vec![self.clone()],
                shape.clone(),
                values,
                move |g| {
                    let mut dx = vec![0.0f32; numel];
                    for (pos, &gv) in positions.iter().zip(g.iter()) {
                        dx[*pos] += gv;
                    }
                    vec![Some(dx)]
                },
            ),
        );
        (values_t, Tensor::from_slice(&indices, &shape))
    }

    fn min_dim(&self, dim: i32, keepdim: bool) -> (Tensor, Tensor) {
        let (values, indices, positions, shape) = extreme_dim(self, dim, keepdim, false, "min");
        let numel = self.numel();
        let values_t = preserve_bf16(
            self.dtype(),
            cpu_custom_op(
                "min",
                vec![self.clone()],
                shape.clone(),
                values,
                move |g| {
                    let mut dx = vec![0.0f32; numel];
                    for (pos, &gv) in positions.iter().zip(g.iter()) {
                        dx[*pos] += gv;
                    }
                    vec![Some(dx)]
                },
            ),
        );
        (values_t, Tensor::from_slice(&indices, &shape))
    }

    fn max_all(&self) -> Tensor {
        self.reshape(&[self.numel()]).max_dim(0, false).0
    }

    fn min_all(&self) -> Tensor {
        self.reshape(&[self.numel()]).min_dim(0, false).0
    }

    fn argmax_dim(&self, dim: i32, keepdim: bool) -> Tensor {
        let (_, indices, _, shape) = extreme_dim(self, dim, keepdim, true, "argmax");
        Tensor::from_slice(&indices, &shape)
    }

    fn argmin_dim(&self, dim: i32, keepdim: bool) -> Tensor {
        let (_, indices, _, shape) = extreme_dim(self, dim, keepdim, false, "argmin");
        Tensor::from_slice(&indices, &shape)
    }

    fn argmax_all(&self) -> Tensor {
        self.reshape(&[self.numel()]).argmax_dim(0, false)
    }

    fn argmin_all(&self) -> Tensor {
        self.reshape(&[self.numel()]).argmin_dim(0, false)
    }

    fn topk(&self, k: usize, dim: i32, largest: bool, _sorted: bool) -> (Tensor, Tensor) {
        ensure_cpu("topk", &[self]);
        let d = norm_dim(dim, self.ndim(), "topk");
        let shape = self.shape().to_vec();
        assert!(
            k <= shape[d],
            "topk: k={k} out of range for dim {dim} of size {}",
            shape[d]
        );
        let data = self.data();
        let outer: usize = shape[..d].iter().product();
        let inner: usize = shape[d + 1..].iter().product();
        let n = shape[d];
        let mut out_shape = shape.clone();
        out_shape[d] = k;
        let mut values = vec![0.0f32; numel_of(&out_shape)];
        let mut indices = vec![0.0f32; numel_of(&out_shape)];
        // (output flat position, input flat position) for grad routing.
        let mut routing: Vec<(usize, usize)> = Vec::new();
        for o in 0..outer {
            for i in 0..inner {
                let base = o * n * inner + i;
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| {
                    let (va, vb) = (data[base + a * inner], data[base + b * inner]);
                    let ord = if largest {
                        vb.partial_cmp(&va)
                    } else {
                        va.partial_cmp(&vb)
                    };
                    ord.unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b))
                });
                for (rank, &chosen) in order.iter().take(k).enumerate() {
                    let out_pos = o * k * inner + rank * inner + i;
                    values[out_pos] = data[base + chosen * inner];
                    indices[out_pos] = chosen as f32;
                    routing.push((out_pos, base + chosen * inner));
                }
            }
        }
        let numel = self.numel();
        let values_t = preserve_bf16(
            self.dtype(),
            cpu_custom_op(
                "topk",
                vec![self.clone()],
                out_shape.clone(),
                values,
                move |g| {
                    let mut dx = vec![0.0f32; numel];
                    for &(out_pos, in_pos) in &routing {
                        dx[in_pos] += g[out_pos];
                    }
                    vec![Some(dx)]
                },
            ),
        );
        (values_t, Tensor::from_slice(&indices, &out_shape))
    }

    fn clamp_min(&self, min: f32) -> Tensor {
        preserve_bf16(self.dtype(), self.clamp(min, f32::INFINITY))
    }

    fn clamp_max(&self, max: f32) -> Tensor {
        preserve_bf16(self.dtype(), self.clamp(f32::NEG_INFINITY, max))
    }

    fn pow_tensor(&self, exponent: &Tensor) -> Tensor {
        ensure_cpu("pow (tensor exponent)", &[self, exponent]);
        assert_eq!(
            self.device(),
            exponent.device(),
            "pow: device mismatch ({:?} vs {:?})",
            self.device(),
            exponent.device()
        );
        let out_shape = broadcast_shape_torch(self.shape(), exponent.shape(), "pow");
        if numel_of(&out_shape) == 0 {
            return empty_output(
                vec![self.clone(), exponent.clone()],
                out_shape,
                self.device(),
            );
        }
        let a = broadcast_to_data(&self.data(), self.shape(), &out_shape);
        let b = broadcast_to_data(&exponent.data(), exponent.shape(), &out_shape);
        let out: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x.powf(*y)).collect();
        let (a_shape, b_shape) = (self.shape().to_vec(), exponent.shape().to_vec());
        let os = out_shape.clone();
        let promoted = torch::promote_types(self.dtype(), exponent.dtype());
        preserve_bf16(
            promoted,
            cpu_custom_op(
                "pow",
                vec![self.clone(), exponent.clone()],
                out_shape,
                out.clone(),
                move |g| {
                    let da: Vec<f32> = (0..g.len())
                        .map(|i| g[i] * b[i] * a[i].powf(b[i] - 1.0))
                        .collect();
                    let db: Vec<f32> = (0..g.len()).map(|i| g[i] * out[i] * a[i].ln()).collect();
                    vec![
                        Some(reduce_grad_to(&da, &os, &a_shape)),
                        Some(reduce_grad_to(&db, &os, &b_shape)),
                    ]
                },
            ),
        )
    }

    fn masked_fill(&self, mask: &Tensor, value: f32) -> Tensor {
        assert_eq!(
            self.device(),
            mask.device(),
            "masked_fill: device mismatch ({:?} vs {:?})",
            self.device(),
            mask.device()
        );
        let merged = broadcast_shape_torch(mask.shape(), self.shape(), "masked_fill");
        assert_eq!(
            merged,
            self.shape(),
            "masked_fill: mask shape {:?} does not broadcast to {:?}",
            mask.shape(),
            self.shape()
        );
        if self.device() == Device::Rocm {
            // Composed form; mask must hold 0/1 (see trait docs).
            let m = mask.broadcast_to(self.shape());
            let inv = m.mul_scalar(-1.0).add_scalar(1.0);
            return self.mul(&inv).add(&m.mul_scalar(value));
        }
        let mask_data = broadcast_to_data(&mask.data(), mask.shape(), self.shape());
        let x = self.data();
        let out: Vec<f32> = x
            .iter()
            .zip(&mask_data)
            .map(|(v, m)| if *m != 0.0 { value } else { *v })
            .collect();
        preserve_bf16(
            self.dtype(),
            cpu_custom_op(
                "masked_fill",
                vec![self.clone()],
                self.shape().to_vec(),
                out,
                move |g| {
                    vec![Some(
                        g.iter()
                            .zip(&mask_data)
                            .map(|(gv, m)| if *m != 0.0 { 0.0 } else { *gv })
                            .collect(),
                    )]
                },
            ),
        )
    }

    fn index_select(&self, dim: i32, index: &[usize]) -> Tensor {
        let d = norm_dim(dim, self.ndim(), "index_select");
        for &i in index {
            assert!(
                i < self.shape()[d],
                "index_select: index {i} out of range for dim {dim} of size {}",
                self.shape()[d]
            );
        }
        if index.is_empty() {
            let mut shape = self.shape().to_vec();
            shape[d] = 0;
            return empty_output(vec![self.clone()], shape, self.device());
        }
        let pieces: Vec<Tensor> = index.iter().map(|&i| self.narrow(dim, i, 1)).collect();
        preserve_bf16(self.dtype(), Tensor::cat(&pieces, dim))
    }

    fn index_select_tensor(&self, dim: i32, index: &Tensor) -> Tensor {
        let d = norm_dim(dim, self.ndim(), "index_select");
        let ids = read_indices(index, self.shape()[d], "index_select");
        self.index_select(dim, &ids)
    }

    fn gather(&self, dim: i32, index: &Tensor) -> Tensor {
        assert!(self.ndim() >= 1, "gather: need at least 1 dim");
        assert_eq!(
            index.ndim(),
            self.ndim(),
            "gather: index ndim {} != input ndim {}",
            index.ndim(),
            self.ndim()
        );
        let d = norm_dim(dim, self.ndim(), "gather");
        for i in 0..self.ndim() {
            if i != d {
                assert!(
                    index.shape()[i] <= self.shape()[i],
                    "gather: index shape {:?} exceeds input shape {:?} at dim {i}",
                    index.shape(),
                    self.shape()
                );
            }
        }
        // Host-read of the index (explicit sync on ROCm).
        let ids = read_indices(index, self.shape()[d], "gather");
        if index.numel() == 0 {
            return empty_output(vec![self.clone()], index.shape().to_vec(), self.device());
        }
        // Truncate non-gather dims to the index shape so mask products
        // broadcast to exactly the output shape.
        let mut truncated = self.clone();
        for i in 0..self.ndim() {
            if i != d && truncated.shape()[i] != index.shape()[i] {
                truncated = truncated.narrow(i as i32, 0, index.shape()[i]);
            }
        }
        let mut out = Tensor::zeros_on(index.shape(), self.device());
        for k in 0..self.shape()[d] {
            let mask_data: Vec<f32> =
                ids.iter().map(|&id| if id == k { 1.0 } else { 0.0 }).collect();
            if mask_data.iter().all(|v| *v == 0.0) {
                continue;
            }
            let mask = Tensor::from_slice(&mask_data, index.shape()).to(self.device());
            let slice = truncated.narrow(dim, k, 1);
            out = out.add(&slice.mul(&mask));
        }
        preserve_bf16(self.dtype(), out)
    }

    fn scatter(&self, dim: i32, index: &Tensor, src: &Tensor) -> Tensor {
        self.scatter_impl(dim, index, Some(src), 0.0, false)
    }

    fn scatter_add(&self, dim: i32, index: &Tensor, src: &Tensor) -> Tensor {
        self.scatter_impl(dim, index, Some(src), 0.0, true)
    }

    fn scatter_fill(&self, dim: i32, index: &Tensor, value: f32) -> Tensor {
        self.scatter_impl(dim, index, None, value, false)
    }

    fn where_(&self, cond: &Tensor, other: &Tensor) -> Tensor {
        assert_eq!(self.device(), cond.device(), "where: cond device mismatch");
        assert_eq!(self.device(), other.device(), "where: other device mismatch");
        let out_shape = broadcast_shape_torch(
            &broadcast_shape_torch(cond.shape(), self.shape(), "where"),
            other.shape(),
            "where",
        );
        if numel_of(&out_shape) == 0 {
            return empty_output(
                vec![self.clone(), other.clone()],
                out_shape,
                self.device(),
            );
        }
        if self.device() == Device::Rocm {
            // Composed form; cond must hold 0/1 (see trait docs).
            let m = cond.broadcast_to(&out_shape);
            let inv = m.mul_scalar(-1.0).add_scalar(1.0);
            let a = self.broadcast_to(&out_shape);
            let b = other.broadcast_to(&out_shape);
            return a.mul(&m).add(&b.mul(&inv));
        }
        let c = broadcast_to_data(&cond.data(), cond.shape(), &out_shape);
        let a = broadcast_to_data(&self.data(), self.shape(), &out_shape);
        let b = broadcast_to_data(&other.data(), other.shape(), &out_shape);
        let out: Vec<f32> = (0..c.len())
            .map(|i| if c[i] != 0.0 { a[i] } else { b[i] })
            .collect();
        let (a_shape, b_shape) = (self.shape().to_vec(), other.shape().to_vec());
        let os = out_shape.clone();
        let promoted = torch::promote_types(self.dtype(), other.dtype());
        preserve_bf16(
            promoted,
            cpu_custom_op(
                "where",
                vec![self.clone(), other.clone()],
                out_shape,
                out,
                move |g| {
                    let da: Vec<f32> = (0..g.len())
                        .map(|i| if c[i] != 0.0 { g[i] } else { 0.0 })
                        .collect();
                    let db: Vec<f32> = (0..g.len())
                        .map(|i| if c[i] != 0.0 { 0.0 } else { g[i] })
                        .collect();
                    vec![
                        Some(reduce_grad_to(&da, &os, &a_shape)),
                        Some(reduce_grad_to(&db, &os, &b_shape)),
                    ]
                },
            ),
        )
    }

    fn maximum(&self, other: &Tensor) -> Tensor {
        self.extreme_binary(other, true, "maximum")
    }

    fn minimum(&self, other: &Tensor) -> Tensor {
        self.extreme_binary(other, false, "minimum")
    }

    fn eq(&self, other: &Tensor) -> Tensor {
        self.compare(other, "eq", |a, b| a == b)
    }
    fn ne(&self, other: &Tensor) -> Tensor {
        self.compare(other, "ne", |a, b| a != b)
    }
    fn gt(&self, other: &Tensor) -> Tensor {
        self.compare(other, "gt", |a, b| a > b)
    }
    fn ge(&self, other: &Tensor) -> Tensor {
        self.compare(other, "ge", |a, b| a >= b)
    }
    fn lt(&self, other: &Tensor) -> Tensor {
        self.compare(other, "lt", |a, b| a < b)
    }
    fn le(&self, other: &Tensor) -> Tensor {
        self.compare(other, "le", |a, b| a <= b)
    }

    fn sign(&self) -> Tensor {
        self.unary_cpu("sign", |x| {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }, |_, _| 0.0)
    }
    fn floor(&self) -> Tensor {
        self.unary_cpu("floor", |x| x.floor(), |_, _| 0.0)
    }
    fn ceil(&self) -> Tensor {
        self.unary_cpu("ceil", |x| x.ceil(), |_, _| 0.0)
    }
    fn round(&self) -> Tensor {
        // f32::round is half-away-from-zero; torch rounds half to even.
        self.unary_cpu(
            "round",
            |x| {
                let r = x.round();
                if (x - x.floor() - 0.5).abs() < f32::EPSILON && (r % 2.0).abs() > 0.5 {
                    r - x.signum()
                } else {
                    r
                }
            },
            |_, _| 0.0,
        )
    }
    fn log2(&self) -> Tensor {
        self.unary_cpu("log2", |x| x.log2(), |x, _| 1.0 / (x * std::f32::consts::LN_2))
    }
    fn log10(&self) -> Tensor {
        self.unary_cpu("log10", |x| x.log10(), |x, _| 1.0 / (x * std::f32::consts::LN_10))
    }
    fn isnan(&self) -> Tensor {
        ensure_cpu("isnan", &[self]);
        let data: Vec<f32> = self
            .data()
            .iter()
            .map(|v| if v.is_nan() { 1.0 } else { 0.0 })
            .collect();
        Tensor::from_slice(&data, self.shape())
    }
    fn isinf(&self) -> Tensor {
        ensure_cpu("isinf", &[self]);
        let data: Vec<f32> = self
            .data()
            .iter()
            .map(|v| if v.is_infinite() { 1.0 } else { 0.0 })
            .collect();
        Tensor::from_slice(&data, self.shape())
    }
}

/// Private helpers for the extension trait (not part of the public API).
trait TorchCompatPrivate {
    fn triangular(&self, diagonal: i32, lower: bool) -> Tensor;
    fn scatter_impl(
        &self,
        dim: i32,
        index: &Tensor,
        src: Option<&Tensor>,
        fill_value: f32,
        add: bool,
    ) -> Tensor;
    fn extreme_binary(&self, other: &Tensor, largest: bool, op: &str) -> Tensor;
    fn compare(&self, other: &Tensor, op: &str, f: impl Fn(f32, f32) -> bool) -> Tensor;
    fn unary_cpu(
        &self,
        op: &str,
        fwd: impl Fn(f32) -> f32,
        deriv: impl Fn(f32, f32) -> f32 + 'static,
    ) -> Tensor;
}

impl TorchCompatPrivate for Tensor {
    fn triangular(&self, diagonal: i32, lower: bool) -> Tensor {
        assert!(self.ndim() >= 2, "tril/triu: need at least 2 dims");
        let (rows, cols) = (self.shape()[self.ndim() - 2], self.shape()[self.ndim() - 1]);
        let mut mask = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                let keep = if lower {
                    (j as i32) <= (i as i32) + diagonal
                } else {
                    (j as i32) >= (i as i32) + diagonal
                };
                if keep {
                    mask[i * cols + j] = 1.0;
                }
            }
        }
        let mask_t = Tensor::from_slice(&mask, &[rows, cols]).to(self.device());
        preserve_bf16(self.dtype(), self.mul(&mask_t))
    }

    fn scatter_impl(
        &self,
        dim: i32,
        index: &Tensor,
        src: Option<&Tensor>,
        fill_value: f32,
        add: bool,
    ) -> Tensor {
        let op = if add { "scatter_add" } else { "scatter" };
        assert!(self.ndim() >= 1, "{op}: need at least 1 dim");
        assert_eq!(
            index.ndim(),
            self.ndim(),
            "{op}: index ndim {} != input ndim {}",
            index.ndim(),
            self.ndim()
        );
        let d = norm_dim(dim, self.ndim(), op);
        for i in 0..self.ndim() {
            if i != d {
                assert!(
                    index.shape()[i] <= self.shape()[i],
                    "{op}: index shape {:?} exceeds input shape {:?} at dim {i}",
                    index.shape(),
                    self.shape()
                );
            }
        }
        if let Some(src) = src {
            assert_eq!(
                src.shape(),
                index.shape(),
                "{op}: src shape {:?} != index shape {:?}",
                src.shape(),
                index.shape()
            );
            assert_eq!(src.device(), self.device(), "{op}: src device mismatch");
        }
        // Host-read of the index (explicit sync on ROCm).
        let ids = read_indices(index, self.shape()[d], op);
        if index.numel() == 0 {
            return self.clone_copy();
        }
        let strides = strides_of(self.shape());
        let src_flat = src.map(|s| s.reshape(&[s.numel()]));
        let mut out = self.clone();
        for (pos, &id) in ids.iter().enumerate() {
            let mut coords = unravel(pos, index.shape());
            coords[d] = id;
            let flat: usize = coords.iter().zip(&strides).map(|(c, s)| c * s).sum();
            let mut mask_data = vec![0.0f32; self.numel()];
            mask_data[flat] = 1.0;
            let mask = Tensor::from_slice(&mask_data, self.shape()).to(self.device());
            let term = match &src_flat {
                Some(src_flat) => {
                    let elem = src_flat
                        .narrow(0, pos, 1)
                        .reshape(&vec![1usize; self.ndim()]);
                    mask.mul(&elem)
                }
                None => mask.mul_scalar(fill_value),
            };
            out = if add {
                out.add(&term)
            } else {
                let inv = mask.mul_scalar(-1.0).add_scalar(1.0);
                out.mul(&inv).add(&term)
            };
        }
        preserve_bf16(self.dtype(), out)
    }

    fn extreme_binary(&self, other: &Tensor, largest: bool, op: &str) -> Tensor {
        assert_eq!(self.device(), other.device(), "{op}: device mismatch");
        let out_shape = broadcast_shape_torch(self.shape(), other.shape(), op);
        if numel_of(&out_shape) == 0 {
            return empty_output(
                vec![self.clone(), other.clone()],
                out_shape,
                self.device(),
            );
        }
        if self.device() == Device::Rocm {
            // Composed form (nan caveat documented on the trait).
            let a = self.broadcast_to(&out_shape);
            let b = other.broadcast_to(&out_shape);
            return if largest {
                b.add(&a.sub(&b).relu())
            } else {
                b.sub(&b.sub(&a).relu())
            };
        }
        let a = broadcast_to_data(&self.data(), self.shape(), &out_shape);
        let b = broadcast_to_data(&other.data(), other.shape(), &out_shape);
        let pick_a: Vec<bool> = (0..a.len())
            .map(|i| if largest { a[i] > b[i] } else { a[i] < b[i] })
            .collect();
        let out: Vec<f32> = (0..a.len())
            .map(|i| {
                if a[i].is_nan() || b[i].is_nan() {
                    f32::NAN
                } else if pick_a[i] {
                    a[i]
                } else {
                    b[i]
                }
            })
            .collect();
        let (a_shape, b_shape) = (self.shape().to_vec(), other.shape().to_vec());
        let os = out_shape.clone();
        let promoted = torch::promote_types(self.dtype(), other.dtype());
        preserve_bf16(
            promoted,
            cpu_custom_op(
                op,
                vec![self.clone(), other.clone()],
                out_shape,
                out,
                move |g| {
                    let da: Vec<f32> = (0..g.len())
                        .map(|i| if pick_a[i] { g[i] } else { 0.0 })
                        .collect();
                    let db: Vec<f32> = (0..g.len())
                        .map(|i| if pick_a[i] { 0.0 } else { g[i] })
                        .collect();
                    vec![
                        Some(reduce_grad_to(&da, &os, &a_shape)),
                        Some(reduce_grad_to(&db, &os, &b_shape)),
                    ]
                },
            ),
        )
    }

    fn compare(&self, other: &Tensor, op: &str, f: impl Fn(f32, f32) -> bool) -> Tensor {
        ensure_cpu(op, &[self, other]);
        assert_eq!(self.device(), other.device(), "{op}: device mismatch");
        let out_shape = broadcast_shape_torch(self.shape(), other.shape(), op);
        let a = broadcast_to_data(&self.data(), self.shape(), &out_shape);
        let b = broadcast_to_data(&other.data(), other.shape(), &out_shape);
        let data: Vec<f32> = a
            .iter()
            .zip(&b)
            .map(|(x, y)| if f(*x, *y) { 1.0 } else { 0.0 })
            .collect();
        Tensor::from_slice(&data, &out_shape)
    }

    fn unary_cpu(
        &self,
        op: &str,
        fwd: impl Fn(f32) -> f32,
        deriv: impl Fn(f32, f32) -> f32 + 'static,
    ) -> Tensor {
        ensure_cpu(op, &[self]);
        let x = self.data();
        let out: Vec<f32> = x.iter().map(|v| fwd(*v)).collect();
        let out_clone = out.clone();
        preserve_bf16(
            self.dtype(),
            cpu_custom_op(
                op,
                vec![self.clone()],
                self.shape().to_vec(),
                out,
                move |g| {
                    vec![Some(
                        g.iter()
                            .enumerate()
                            .map(|(i, gv)| gv * deriv(x[i], out_clone[i]))
                            .collect(),
                    )]
                },
            ),
        )
    }
}

// ---------------------------------------------------------------------------
// torch.* — factories, dtype/device handling, free tensor ops
// ---------------------------------------------------------------------------

pub mod torch {
    use super::*;
    use std::cell::Cell;

    pub use crate::nn::{Module, Parameter};
    pub use crate::tensor::{DType, Device, Tensor};

    /// Torch dtype names. Only `Float32`/`BFloat16` have storage in this
    /// framework; converting any other variant via
    /// [`TorchDType::to_dtype`] is an explicit `Err(NotImplemented)` —
    /// never a silent downgrade to f32.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum TorchDType {
        Float32,
        BFloat16,
        Float64,
        Float16,
        Int64,
        Int32,
        Int16,
        Int8,
        UInt8,
        Bool,
    }

    impl TorchDType {
        pub fn name(&self) -> &'static str {
            match self {
                TorchDType::Float32 => "float32",
                TorchDType::BFloat16 => "bfloat16",
                TorchDType::Float64 => "float64",
                TorchDType::Float16 => "float16",
                TorchDType::Int64 => "int64",
                TorchDType::Int32 => "int32",
                TorchDType::Int16 => "int16",
                TorchDType::Int8 => "int8",
                TorchDType::UInt8 => "uint8",
                TorchDType::Bool => "bool",
            }
        }

        /// Parse a torch dtype name (`"float32"`, `"bf16"`, `"long"`, …).
        pub fn parse(name: &str) -> Result<TorchDType> {
            Ok(match name {
                "float32" | "float" => TorchDType::Float32,
                "bfloat16" | "bf16" => TorchDType::BFloat16,
                "float64" | "double" => TorchDType::Float64,
                "float16" | "half" => TorchDType::Float16,
                "int64" | "long" => TorchDType::Int64,
                "int32" | "int" => TorchDType::Int32,
                "int16" | "short" => TorchDType::Int16,
                "int8" | "char" => TorchDType::Int8,
                "uint8" | "byte" => TorchDType::UInt8,
                "bool" => TorchDType::Bool,
                other => {
                    return Err(Error::InvalidArgument(format!(
                        "unknown dtype name '{other}'"
                    )))
                }
            })
        }

        /// The framework dtype, or an explicit error for dtypes with no
        /// storage here.
        pub fn to_dtype(&self) -> Result<DType> {
            match self {
                TorchDType::Float32 => Ok(DType::F32),
                TorchDType::BFloat16 => Ok(DType::Bf16),
                other => Err(Error::NotImplemented(format!(
                    "dtype {} has no storage in MoreLFlow (only float32/bfloat16); \
                     refusing silent downgrade to float32",
                    other.name()
                ))),
            }
        }

        pub fn from_dtype(dtype: DType) -> TorchDType {
            match dtype {
                DType::F32 => TorchDType::Float32,
                DType::Bf16 => TorchDType::BFloat16,
            }
        }

        pub fn is_floating_point(&self) -> bool {
            matches!(
                self,
                TorchDType::Float32
                    | TorchDType::BFloat16
                    | TorchDType::Float64
                    | TorchDType::Float16
            )
        }
    }

    impl std::fmt::Display for TorchDType {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "torch.{}", self.name())
        }
    }

    // Torch-style dtype constants. `float32`/`bfloat16` are usable
    // framework dtypes; the rest are `TorchDType` values whose use in a
    // factory is an explicit error (see `TorchDType::to_dtype`).
    #[allow(non_upper_case_globals)]
    pub const float32: DType = DType::F32;
    #[allow(non_upper_case_globals)]
    pub const bfloat16: DType = DType::Bf16;
    #[allow(non_upper_case_globals)]
    pub const float64: TorchDType = TorchDType::Float64;
    #[allow(non_upper_case_globals)]
    pub const float16: TorchDType = TorchDType::Float16;
    #[allow(non_upper_case_globals)]
    pub const int64: TorchDType = TorchDType::Int64;
    #[allow(non_upper_case_globals)]
    pub const int32: TorchDType = TorchDType::Int32;
    /// `torch.bool` (`bool` is a Rust keyword).
    #[allow(non_upper_case_globals)]
    pub const bool_: TorchDType = TorchDType::Bool;

    /// Torch type promotion for the two storage dtypes: bf16 with f32
    /// promotes to f32; bf16 with bf16 stays bf16. (Scalar operands do
    /// not promote in torch, and do not here.)
    pub fn promote_types(a: DType, b: DType) -> DType {
        if a == DType::Bf16 && b == DType::Bf16 {
            DType::Bf16
        } else {
            DType::F32
        }
    }

    /// Parse a torch device string: `"cpu"`, `"rocm"`, `"rocm:0"`, and
    /// `"cuda"`/`"cuda:0"` (PyTorch-on-ROCm's device type). Non-zero
    /// GPU indices are an explicit error (single-GPU framework).
    pub fn parse_device(name: &str) -> Result<Device> {
        let (kind, index) = match name.split_once(':') {
            Some((kind, idx)) => (kind, Some(idx)),
            None => (name, None),
        };
        match kind {
            "cpu" => {
                if index.is_some() {
                    Err(Error::InvalidArgument(format!(
                        "device '{name}': cpu takes no index"
                    )))
                } else {
                    Ok(Device::Cpu)
                }
            }
            "rocm" | "cuda" | "hip" => match index {
                None | Some("0") => Ok(Device::Rocm),
                Some(other) => Err(Error::NotImplemented(format!(
                    "device '{name}': only GPU index 0 exists in this framework, got {other}"
                ))),
            },
            other => Err(Error::InvalidArgument(format!(
                "unknown device type '{other}' (expected cpu/rocm/cuda)"
            ))),
        }
    }

    pub fn device_name(device: Device) -> &'static str {
        match device {
            Device::Cpu => "cpu",
            Device::Rocm => "rocm",
        }
    }

    thread_local! {
        static DEFAULT_DTYPE: Cell<DType> = const { Cell::new(DType::F32) };
        static SEED: Cell<u64> = const { Cell::new(0x853c_49e6_748f_ea9b) };
        static SEED_COUNTER: Cell<u64> = const { Cell::new(0) };
    }

    /// `torch.set_default_dtype` (float32/bfloat16 only; others error).
    pub fn set_default_dtype(dtype: TorchDType) -> Result<()> {
        let dtype = dtype.to_dtype()?;
        DEFAULT_DTYPE.with(|d| d.set(dtype));
        Ok(())
    }

    pub fn get_default_dtype() -> DType {
        DEFAULT_DTYPE.with(|d| d.get())
    }

    /// `torch.manual_seed`: reseeds the compat RNG stream. Subsequent
    /// factory/dropout draws without an explicit seed are reproducible
    /// from this seed (not bit-compatible with PyTorch's stream).
    pub fn manual_seed(seed: u64) {
        SEED.with(|s| s.set(seed));
        SEED_COUNTER.with(|c| c.set(0));
    }

    pub fn initial_seed() -> u64 {
        SEED.with(|s| s.get())
    }

    /// Next seed from the manual-seed stream (also used by `nn`/`F`
    /// constructors that draw randomness without an explicit seed).
    pub(crate) fn next_seed() -> u64 {
        let seed = SEED.with(|s| s.get());
        let counter = SEED_COUNTER.with(|c| {
            let v = c.get();
            c.set(v.wrapping_add(1));
            v
        });
        seed.wrapping_add(counter.wrapping_mul(0x9e37_79b9_7f4a_7c15))
    }

    /// Factory options: torch's `device=`/`dtype=`/`requires_grad=`
    /// keyword arguments, plus an explicit `seed` (torch uses a
    /// `Generator`; here a seed value, defaulting to the
    /// [`manual_seed`] stream).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct FactoryOptions {
        pub device: Device,
        /// `None` = current default dtype ([`get_default_dtype`]).
        pub dtype: Option<DType>,
        pub requires_grad: bool,
        pub seed: Option<u64>,
    }

    impl Default for FactoryOptions {
        fn default() -> Self {
            FactoryOptions {
                device: Device::Cpu,
                dtype: None,
                requires_grad: false,
                seed: None,
            }
        }
    }

    impl FactoryOptions {
        pub fn new() -> FactoryOptions {
            FactoryOptions::default()
        }
        pub fn device(mut self, device: Device) -> FactoryOptions {
            self.device = device;
            self
        }
        pub fn device_named(mut self, name: &str) -> Result<FactoryOptions> {
            self.device = parse_device(name)?;
            Ok(self)
        }
        pub fn dtype(mut self, dtype: DType) -> FactoryOptions {
            self.dtype = Some(dtype);
            self
        }
        /// Set dtype by torch name/enum; unsupported dtypes error here,
        /// at option-construction time, not silently later.
        pub fn dtype_named(mut self, dtype: TorchDType) -> Result<FactoryOptions> {
            self.dtype = Some(dtype.to_dtype()?);
            Ok(self)
        }
        pub fn requires_grad(mut self, value: bool) -> FactoryOptions {
            self.requires_grad = value;
            self
        }
        pub fn seed(mut self, seed: u64) -> FactoryOptions {
            self.seed = Some(seed);
            self
        }
        fn resolved_dtype(&self) -> DType {
            self.dtype.unwrap_or_else(get_default_dtype)
        }
        fn resolved_seed(&self) -> u64 {
            self.seed.unwrap_or_else(next_seed)
        }
        /// Move/cast/flag a freshly constructed CPU f32 tensor.
        /// ROCm without the `rocm` feature panics in `.to()` —
        /// explicit, never a silent CPU stay.
        fn apply(&self, tensor: Tensor) -> Tensor {
            let tensor = tensor.to(self.device);
            let tensor = tensor.to_dtype(self.resolved_dtype());
            if self.requires_grad {
                tensor.requires_grad_(true)
            } else {
                tensor
            }
        }
    }

    // ---- factories ----------------------------------------------------

    /// `torch.tensor(data, shape=...)`: row-major data + explicit shape
    /// (Rust has no nested-list literal inference; see `tensor_1d` /
    /// `tensor_2d` for shape-inferred forms).
    pub fn tensor_with_options(data: &[f32], shape: &[usize], options: FactoryOptions) -> Tensor {
        assert_eq!(
            data.len(),
            numel_of(shape),
            "tensor: {} elements do not fill shape {shape:?}",
            data.len()
        );
        options.apply(Tensor::from_slice(data, shape))
    }

    pub fn tensor_slice(data: &[f32], shape: &[usize], options: FactoryOptions) -> Tensor {
        options.apply(Tensor::from_slice(data, shape))
    }

    /// `torch.tensor([1., 2., 3.])` — 1-D, shape inferred.
    pub fn tensor_1d_with_options(data: &[f32], options: FactoryOptions) -> Tensor {
        options.apply(Tensor::from_slice(data, &[data.len()]))
    }

    /// `torch.tensor([[1., 2.], [3., 4.]])` — 2-D, shape inferred,
    /// rows must be rectangular.
    pub fn tensor_2d_with_options(rows: &[&[f32]], options: FactoryOptions) -> Tensor {
        let cols = rows.first().map(|r| r.len()).unwrap_or(0);
        for row in rows {
            assert_eq!(row.len(), cols, "tensor_2d: ragged rows");
        }
        let data: Vec<f32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
        options.apply(Tensor::from_slice(&data, &[rows.len(), cols]))
    }

    /// 0-dim scalar tensor.
    pub fn scalar_with_options(value: f32, options: FactoryOptions) -> Tensor {
        options.apply(Tensor::scalar(value))
    }

    pub fn zeros_with_options(shape: &[usize], options: FactoryOptions) -> Tensor {
        if options.device == Device::Rocm && options.resolved_dtype() == DType::F32 {
            // Device allocation + memset, no host buffer upload.
            let t = Tensor::zeros_on(shape, Device::Rocm);
            return if options.requires_grad {
                t.requires_grad_(true)
            } else {
                t
            };
        }
        options.apply(Tensor::zeros(shape))
    }

    pub fn ones_with_options(shape: &[usize], options: FactoryOptions) -> Tensor {
        options.apply(Tensor::ones(shape))
    }

    pub fn full_with_options(shape: &[usize], value: f32, options: FactoryOptions) -> Tensor {
        options.apply(Tensor::full(shape, value))
    }

    /// `torch.empty`: contents unspecified in torch; returns zeros
    /// (conforming and safer than uninitialized memory).
    pub fn empty_with_options(shape: &[usize], options: FactoryOptions) -> Tensor {
        zeros_with_options(shape, options)
    }

    /// Standard-normal samples. ROCm: generated on host and uploaded
    /// (no device RNG yet).
    pub fn randn_with_options(shape: &[usize], options: FactoryOptions) -> Tensor {
        options.apply(Tensor::randn(shape, options.resolved_seed()))
    }

    /// Uniform samples in `[0, 1)`. ROCm: host-generated + uploaded.
    pub fn rand_with_options(shape: &[usize], options: FactoryOptions) -> Tensor {
        options.apply(Tensor::rand(shape, options.resolved_seed()))
    }

    /// Uniform integers in `[low, high)`, stored as f32 integral values
    /// (torch defaults to int64, which has no storage here).
    pub fn randint_with_options(low: i64, high: i64, shape: &[usize], options: FactoryOptions) -> Tensor {
        assert!(high > low, "randint: high {high} must be > low {low}");
        let span = (high - low) as f32;
        let data: Vec<f32> = Tensor::rand(shape, options.resolved_seed())
            .data()
            .iter()
            .map(|u| low as f32 + (u * span).floor().min(span - 1.0))
            .collect();
        options.apply(Tensor::from_slice(&data, shape))
    }

    /// Random permutation of `0..n` as f32 integral values.
    pub fn randperm_with_options(n: usize, options: FactoryOptions) -> Tensor {
        let mut perm: Vec<f32> = (0..n).map(|i| i as f32).collect();
        // Fisher-Yates with a local splitmix64 stream from the seed.
        let mut state = options.resolved_seed().wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut next_u64 = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        for i in (1..n).rev() {
            let j = (next_u64() % (i as u64 + 1)) as usize;
            perm.swap(i, j);
        }
        options.apply(Tensor::from_slice(&perm, &[n]))
    }

    /// `torch.arange(start, end, step)` in f32 (torch's default dtype
    /// for float arguments). Length is `ceil((end-start)/step)` when
    /// the step direction reaches `end`, else 0.
    pub fn arange_range_with_options(start: f32, end: f32, step: f32, options: FactoryOptions) -> Tensor {
        assert!(step != 0.0 && step.is_finite(), "arange: invalid step {step}");
        let count = ((end - start) / step).ceil();
        let count = if count > 0.0 { count as usize } else { 0 };
        let data: Vec<f32> = (0..count).map(|i| start + i as f32 * step).collect();
        options.apply(Tensor::from_slice(&data, &[count]))
    }


    /// `torch.linspace(start, end, steps)`; last element is exactly
    /// `end` (for steps >= 2), steps=1 gives `[start]`, steps=0 empty.
    pub fn linspace_with_options(start: f32, end: f32, steps: usize, options: FactoryOptions) -> Tensor {
        let data: Vec<f32> = match steps {
            0 => Vec::new(),
            1 => vec![start],
            _ => (0..steps)
                .map(|i| {
                    if i == steps - 1 {
                        end
                    } else {
                        start + (end - start) * (i as f32) / ((steps - 1) as f32)
                    }
                })
                .collect(),
        };
        options.apply(Tensor::from_slice(&data, &[steps]))
    }

    /// `torch.eye(n, m)`; `m=None` gives the square identity.
    pub fn eye_with_options(n: usize, m: Option<usize>, options: FactoryOptions) -> Tensor {
        let m = m.unwrap_or(n);
        let mut data = vec![0.0f32; n * m];
        for i in 0..n.min(m) {
            data[i * m + i] = 1.0;
        }
        options.apply(Tensor::from_slice(&data, &[n, m]))
    }

    fn like_options(input: &Tensor) -> FactoryOptions {
        FactoryOptions {
            device: input.device(),
            dtype: Some(input.dtype()),
            requires_grad: false,
            seed: None,
        }
    }

    pub fn zeros_like_with_options(input: &Tensor, options: FactoryOptions) -> Tensor {
        zeros_with_options(input.shape(), options)
    }
    pub fn ones_like_with_options(input: &Tensor, options: FactoryOptions) -> Tensor {
        ones_with_options(input.shape(), options)
    }
    pub fn full_like_with_options(input: &Tensor, value: f32, options: FactoryOptions) -> Tensor {
        full_with_options(input.shape(), value, options)
    }
    pub fn empty_like_with_options(input: &Tensor, options: FactoryOptions) -> Tensor {
        empty_with_options(input.shape(), options)
    }
    pub fn randn_like_with_options(input: &Tensor, options: FactoryOptions) -> Tensor {
        randn_with_options(input.shape(), options)
    }
    pub fn rand_like_with_options(input: &Tensor, options: FactoryOptions) -> Tensor {
        rand_with_options(input.shape(), options)
    }

    // Plain factory forms (torch defaults: CPU, default dtype, seed from
    // the `manual_seed` stream). The `*_with_options` forms above take
    // explicit device/dtype/requires_grad/seed.

    /// `torch.tensor(data, shape)` row-major.
    pub fn tensor(data: &[f32], shape: &[usize]) -> Tensor {
        tensor_with_options(data, shape, FactoryOptions::default())
    }
    pub fn tensor_1d(data: &[f32]) -> Tensor {
        tensor_1d_with_options(data, FactoryOptions::default())
    }
    pub fn tensor_2d(rows: &[&[f32]]) -> Tensor {
        tensor_2d_with_options(rows, FactoryOptions::default())
    }
    pub fn scalar(value: f32) -> Tensor {
        scalar_with_options(value, FactoryOptions::default())
    }
    pub fn zeros(shape: &[usize]) -> Tensor {
        zeros_with_options(shape, FactoryOptions::default())
    }
    pub fn ones(shape: &[usize]) -> Tensor {
        ones_with_options(shape, FactoryOptions::default())
    }
    pub fn full(shape: &[usize], value: f32) -> Tensor {
        full_with_options(shape, value, FactoryOptions::default())
    }
    pub fn empty(shape: &[usize]) -> Tensor {
        empty_with_options(shape, FactoryOptions::default())
    }
    pub fn randn(shape: &[usize]) -> Tensor {
        randn_with_options(shape, FactoryOptions::default())
    }
    pub fn rand(shape: &[usize]) -> Tensor {
        rand_with_options(shape, FactoryOptions::default())
    }
    pub fn randint(low: i64, high: i64, shape: &[usize]) -> Tensor {
        randint_with_options(low, high, shape, FactoryOptions::default())
    }
    pub fn randperm(n: usize) -> Tensor {
        randperm_with_options(n, FactoryOptions::default())
    }
    /// `torch.arange(end)` for integer `end`: `[0, 1, ..., end-1]` f32.
    pub fn arange(end: usize) -> Tensor {
        arange_with_options(end, FactoryOptions::default())
    }
    pub fn arange_with_options(end: usize, options: FactoryOptions) -> Tensor {
        arange_range_with_options(0.0, end as f32, 1.0, options)
    }
    /// `torch.arange(start, end, step)` with float bounds.
    pub fn arange_range(start: f32, end: f32, step: f32) -> Tensor {
        arange_range_with_options(start, end, step, FactoryOptions::default())
    }
    pub fn linspace(start: f32, end: f32, steps: usize) -> Tensor {
        linspace_with_options(start, end, steps, FactoryOptions::default())
    }
    /// `torch.eye(n)` square identity.
    pub fn eye(n: usize) -> Tensor {
        eye_with_options(n, None, FactoryOptions::default())
    }
    pub fn zeros_like(input: &Tensor) -> Tensor {
        zeros_like_with_options(input, like_options(input))
    }
    pub fn ones_like(input: &Tensor) -> Tensor {
        ones_like_with_options(input, like_options(input))
    }
    pub fn full_like(input: &Tensor, value: f32) -> Tensor {
        full_like_with_options(input, value, like_options(input))
    }
    pub fn empty_like(input: &Tensor) -> Tensor {
        empty_like_with_options(input, like_options(input))
    }
    pub fn randn_like(input: &Tensor) -> Tensor {
        randn_like_with_options(input, like_options(input))
    }
    pub fn rand_like(input: &Tensor) -> Tensor {
        rand_like_with_options(input, like_options(input))
    }

    // ---- autograd mode --------------------------------------------------

    /// `torch.no_grad()` — alias of the framework's `no_grad`.
    pub fn no_grad<T>(f: impl FnOnce() -> T) -> T {
        crate::tensor::no_grad(f)
    }

    /// `torch.inference_mode()`: here identical to `no_grad` (the
    /// framework has no inference-tensor/version-counter restrictions
    /// to relax further).
    pub fn inference_mode<T>(f: impl FnOnce() -> T) -> T {
        crate::tensor::no_grad(f)
    }

    pub fn is_grad_enabled() -> bool {
        grad_enabled()
    }

    // ---- free tensor ops ------------------------------------------------

    fn binary_promoted(
        a: &Tensor,
        b: &Tensor,
        op: &str,
        f: impl Fn(&Tensor, &Tensor) -> Tensor,
    ) -> Tensor {
        assert_eq!(
            a.device(),
            b.device(),
            "{op}: device mismatch ({:?} vs {:?}); move tensors with .to(device) first",
            a.device(),
            b.device()
        );
        let out_shape = broadcast_shape_torch(a.shape(), b.shape(), op);
        if numel_of(&out_shape) == 0 {
            // Torch 0-size broadcast rule; framework helper diverges.
            return empty_output(vec![a.clone(), b.clone()], out_shape, a.device());
        }
        preserve_bf16(promote_types(a.dtype(), b.dtype()), f(a, b))
    }

    /// `torch.add` with torch dtype promotion (see module docs).
    pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
        binary_promoted(a, b, "add", |a, b| a.add(b))
    }
    pub fn sub(a: &Tensor, b: &Tensor) -> Tensor {
        binary_promoted(a, b, "sub", |a, b| a.sub(b))
    }
    pub fn mul(a: &Tensor, b: &Tensor) -> Tensor {
        binary_promoted(a, b, "mul", |a, b| a.mul(b))
    }
    pub fn div(a: &Tensor, b: &Tensor) -> Tensor {
        binary_promoted(a, b, "div", |a, b| a.div(b))
    }

    /// `torch.matmul` with dtype promotion.
    pub fn matmul(a: &Tensor, b: &Tensor) -> Tensor {
        preserve_bf16(promote_types(a.dtype(), b.dtype()), a.matmul(b))
    }
    /// `torch.mm` (2-D matmul).
    pub fn mm(a: &Tensor, b: &Tensor) -> Tensor {
        assert_eq!(a.ndim(), 2, "mm: first argument must be 2D");
        assert_eq!(b.ndim(), 2, "mm: second argument must be 2D");
        matmul(a, b)
    }
    /// `torch.mv` (matrix-vector).
    pub fn mv(a: &Tensor, b: &Tensor) -> Tensor {
        assert_eq!(a.ndim(), 2, "mv: matrix must be 2D");
        assert_eq!(b.ndim(), 1, "mv: vector must be 1D");
        matmul(a, b)
    }
    /// `torch.dot` (1-D dot product).
    pub fn dot(a: &Tensor, b: &Tensor) -> Tensor {
        assert_eq!(a.ndim(), 1, "dot: first argument must be 1D");
        assert_eq!(b.ndim(), 1, "dot: second argument must be 1D");
        matmul(a, b)
    }

    /// `torch.cat(tensors, dim)` with dtype promotion across inputs.
    pub fn cat(tensors: &[Tensor], dim: i32) -> Tensor {
        assert!(!tensors.is_empty(), "cat: no tensors given");
        let promoted = tensors
            .iter()
            .fold(DType::Bf16, |acc, t| promote_types(acc, t.dtype()));
        // fold seed: promote(bf16, x) = x for x in {bf16, f32}; but a
        // single f32 input must stay f32 and all-bf16 stays bf16. The
        // fold above gives exactly that.
        preserve_bf16(promoted, Tensor::cat(tensors, dim))
    }

    /// `torch.stack(tensors, dim)`: new dim inserted at `dim`
    /// (range `-(ndim+1)..=ndim`), all shapes must match.
    pub fn stack(tensors: &[Tensor], dim: i32) -> Tensor {
        assert!(!tensors.is_empty(), "stack: no tensors given");
        let first = &tensors[0];
        for t in tensors {
            assert_eq!(
                t.shape(),
                first.shape(),
                "stack: shape mismatch {:?} vs {:?}",
                t.shape(),
                first.shape()
            );
            assert_eq!(t.device(), first.device(), "stack: device mismatch");
        }
        let ndim = first.ndim() as i32;
        let d = if dim < 0 { dim + ndim + 1 } else { dim };
        assert!(
            (0..=ndim).contains(&d),
            "stack: dim {dim} out of range for {}-dim tensors",
            first.ndim()
        );
        let pieces: Vec<Tensor> = tensors.iter().map(|t| t.unsqueeze(d)).collect();
        cat(&pieces, d)
    }

    /// `torch.split(tensor, [sizes], dim)`.
    pub fn split_sizes(tensor: &Tensor, sizes: &[usize], dim: i32) -> Vec<Tensor> {
        tensor.split(sizes, dim)
    }

    /// `torch.split(tensor, split_size, dim)`: chunks of `split_size`,
    /// last chunk may be smaller.
    pub fn split_size(tensor: &Tensor, split_size: usize, dim: i32) -> Vec<Tensor> {
        assert!(split_size >= 1, "split: split_size must be >= 1");
        let d = norm_dim(dim, tensor.ndim(), "split");
        let size = tensor.shape()[d];
        let mut sizes = Vec::new();
        let mut remaining = size;
        while remaining > 0 {
            let take = split_size.min(remaining);
            sizes.push(take);
            remaining -= take;
        }
        if sizes.is_empty() {
            sizes.push(0);
        }
        tensor.split(&sizes, dim)
    }

    /// `torch.chunk(tensor, chunks, dim)`.
    pub fn chunk(tensor: &Tensor, chunks: usize, dim: i32) -> Vec<Tensor> {
        tensor.chunk(chunks, dim)
    }

    /// `torch.where(cond, x, y)`; see [`TorchCompatExt::where_`].
    pub fn where_(cond: &Tensor, x: &Tensor, y: &Tensor) -> Tensor {
        x.where_(cond, y)
    }

    pub fn maximum(a: &Tensor, b: &Tensor) -> Tensor {
        a.maximum(b)
    }
    pub fn minimum(a: &Tensor, b: &Tensor) -> Tensor {
        a.minimum(b)
    }
    pub fn clamp(x: &Tensor, min: Option<f32>, max: Option<f32>) -> Tensor {
        if let (Some(lo), Some(hi)) = (min, max) {
            assert!(lo <= hi, "clamp: min {lo} > max {hi}");
        }
        preserve_bf16(
            x.dtype(),
            x.clamp(min.unwrap_or(f32::NEG_INFINITY), max.unwrap_or(f32::INFINITY)),
        )
    }
    pub fn pow(base: &Tensor, exponent: &Tensor) -> Tensor {
        base.pow_tensor(exponent)
    }
    pub fn exp(x: &Tensor) -> Tensor {
        preserve_bf16(x.dtype(), x.exp())
    }
    pub fn log(x: &Tensor) -> Tensor {
        preserve_bf16(x.dtype(), x.log())
    }
    pub fn sqrt(x: &Tensor) -> Tensor {
        preserve_bf16(x.dtype(), x.sqrt())
    }
    pub fn abs(x: &Tensor) -> Tensor {
        preserve_bf16(x.dtype(), x.abs())
    }
    pub fn tanh(x: &Tensor) -> Tensor {
        preserve_bf16(x.dtype(), x.tanh())
    }
    pub fn sigmoid(x: &Tensor) -> Tensor {
        preserve_bf16(x.dtype(), x.sigmoid())
    }
    pub fn relu(x: &Tensor) -> Tensor {
        preserve_bf16(x.dtype(), x.relu())
    }
    pub fn softmax(x: &Tensor, dim: i32) -> Tensor {
        preserve_bf16(x.dtype(), x.softmax(dim))
    }
    pub fn sum(x: &Tensor, dim: i32, keepdim: bool) -> Tensor {
        preserve_bf16(x.dtype(), x.sum(dim, keepdim))
    }
    pub fn mean(x: &Tensor, dim: i32, keepdim: bool) -> Tensor {
        preserve_bf16(x.dtype(), x.mean(dim, keepdim))
    }
    pub fn argmax(x: &Tensor, dim: Option<i32>, keepdim: bool) -> Tensor {
        match dim {
            Some(d) => x.argmax_dim(d, keepdim),
            None => x.argmax_all(),
        }
    }
    pub fn argmin(x: &Tensor, dim: Option<i32>, keepdim: bool) -> Tensor {
        match dim {
            Some(d) => x.argmin_dim(d, keepdim),
            None => x.argmin_all(),
        }
    }
    pub fn topk(
        x: &Tensor,
        k: usize,
        dim: i32,
        largest: bool,
        sorted: bool,
    ) -> (Tensor, Tensor) {
        x.topk(k, dim, largest, sorted)
    }
    pub fn tril(x: &Tensor, diagonal: i32) -> Tensor {
        x.tril(diagonal)
    }
    pub fn triu(x: &Tensor, diagonal: i32) -> Tensor {
        x.triu(diagonal)
    }

    /// `torch.load_state_dict` reporting; see [`super::load_state_dict`].
    pub use super::{load_state_dict, load_state_dict_named, state_dict, LoadReport, StateDict};
}

// ---------------------------------------------------------------------------
// torch.nn.functional
// ---------------------------------------------------------------------------

/// `torch.nn.functional` analogue. (Uppercase module name mirrors
/// `import torch.nn.functional as F`.)
#[allow(non_snake_case)]
pub mod F {
    use super::*;

    /// Framework fused/specialized functions with no torch counterpart
    /// (or identical signatures), re-exported so `F::` is the single
    /// entry point as in torch.
    pub use crate::functional::{
        cross_entropy_preuploaded, delta_chunk_prepare, embedding_preuploaded,
        fused_add_rms_norm, linear_bf16, qkv_tanh_split_heads, rope, rope_bhtd,
        sigmoid_affine, split_silu_mul, tap_conv,
    };

    /// `F.gelu(x)` exact erf form; see [`gelu_approximate`] for tanh.
    pub fn gelu(x: &Tensor) -> Tensor {
        gelu_approximate(x, GeluApproximate::None)
    }

    /// `F.cross_entropy(logits, targets)` plain mean form
    /// (`targets: &[usize]`); see [`cross_entropy_with_options`] for
    /// reduction/ignore_index/label_smoothing.
    pub fn cross_entropy(logits: &Tensor, targets: &[usize]) -> Tensor {
        crate::functional::cross_entropy(logits, targets)
    }

    /// `F.mse_loss(pred, target)` mean form.
    pub fn mse_loss(pred: &Tensor, target: &Tensor) -> Tensor {
        mse_loss_with_reduction(pred, target, Reduction::Mean)
    }

    /// `F.scaled_dot_product_attention(q, k, v, is_causal)` plain form;
    /// see [`scaled_dot_product_attention_with_options`] for
    /// attn_mask/dropout_p/scale.
    pub fn scaled_dot_product_attention(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        is_causal: bool,
    ) -> Tensor {
        crate::functional::scaled_dot_product_attention(q, k, v, is_causal)
    }

    /// `F.rms_norm(x, weight, eps)` last-dim form; see
    /// [`rms_norm_normalized`] for general `normalized_shape`.
    pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> Tensor {
        preserve_bf16(x.dtype(), crate::functional::rms_norm(x, weight, eps))
    }

    /// `F.normalize(x, dim)` L2 form (eps=1e-12); see
    /// [`normalize_with_options`] for p/eps.
    pub fn normalize(x: &Tensor, dim: i32) -> Tensor {
        normalize_with_options(x, 2.0, dim, 1e-12)
    }

    /// `F.embedding(weight, ids)` slice form (framework argument
    /// order); see [`embedding_with_padding`] for tensor ids /
    /// padding_idx.
    pub fn embedding(weight: &Tensor, ids: &[usize]) -> Tensor {
        preserve_bf16(weight.dtype(), crate::functional::embedding(weight, ids))
    }

    /// Loss reduction, torch `reduction=` argument.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Reduction {
        Mean,
        Sum,
        None,
    }

    impl Reduction {
        pub fn parse(name: &str) -> Result<Reduction> {
            match name {
                "mean" => Ok(Reduction::Mean),
                "sum" => Ok(Reduction::Sum),
                "none" => Ok(Reduction::None),
                other => Err(Error::InvalidArgument(format!(
                    "unknown reduction '{other}' (expected mean/sum/none)"
                ))),
            }
        }
    }

    fn reduce_loss(per_row: &Tensor, valid: &[bool], reduction: Reduction) -> Tensor {
        match reduction {
            Reduction::None => per_row.clone(),
            Reduction::Sum => per_row.sum_all(),
            Reduction::Mean => {
                let count = valid.iter().filter(|v| **v).count();
                assert!(
                    count > 0,
                    "cross_entropy: mean reduction with every target ignored is undefined"
                );
                per_row.sum_all().mul_scalar(1.0 / count as f32)
            }
        }
    }

    /// `F.linear(x, weight, bias)`.
    pub fn linear(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Tensor {
        let mut promoted = torch::promote_types(x.dtype(), weight.dtype());
        if let Some(b) = bias {
            promoted = torch::promote_types(promoted, b.dtype());
        }
        preserve_bf16(promoted, crate::functional::linear(x, weight, bias))
    }

    pub fn relu(x: &Tensor) -> Tensor {
        preserve_bf16(x.dtype(), crate::functional::relu(x))
    }

    pub fn silu(x: &Tensor) -> Tensor {
        preserve_bf16(x.dtype(), crate::functional::silu(x))
    }

    pub fn sigmoid(x: &Tensor) -> Tensor {
        preserve_bf16(x.dtype(), x.sigmoid())
    }

    pub fn tanh(x: &Tensor) -> Tensor {
        preserve_bf16(x.dtype(), x.tanh())
    }

    /// GELU approximation mode, torch `approximate=` argument.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum GeluApproximate {
        /// Exact erf form (torch default).
        None,
        /// tanh approximation.
        Tanh,
    }

    impl GeluApproximate {
        pub fn parse(name: &str) -> Result<GeluApproximate> {
            match name {
                "none" => Ok(GeluApproximate::None),
                "tanh" => Ok(GeluApproximate::Tanh),
                other => Err(Error::InvalidArgument(format!(
                    "unknown gelu approximate '{other}' (expected none/tanh)"
                ))),
            }
        }
    }

    /// `F.gelu(x, approximate=...)`. The tanh form is composed from
    /// differentiable ops (`0.5x(1+tanh(sqrt(2/pi)(x+0.044715x^3)))`),
    /// so it runs and differentiates on ROCm too.
    pub fn gelu_approximate(x: &Tensor, approximate: GeluApproximate) -> Tensor {
        let out = match approximate {
            GeluApproximate::None => crate::functional::gelu(x),
            GeluApproximate::Tanh => {
                let inner = x
                    .add(&x.mul(x).mul(x).mul_scalar(0.044715))
                    .mul_scalar((2.0 / std::f32::consts::PI).sqrt());
                x.mul_scalar(0.5).mul(&inner.tanh().add_scalar(1.0))
            }
        };
        preserve_bf16(x.dtype(), out)
    }

    pub fn softmax(x: &Tensor, dim: i32) -> Tensor {
        preserve_bf16(x.dtype(), crate::functional::softmax(x, dim))
    }

    pub fn log_softmax(x: &Tensor, dim: i32) -> Tensor {
        preserve_bf16(x.dtype(), crate::functional::log_softmax(x, dim))
    }

    /// `F.dropout(x, p, training)`: inverted scaling, identity in eval
    /// or at `p=0`. Seed defaults to the `manual_seed` stream; pass an
    /// explicit seed for a reproducible mask. ROCm: mask generated on
    /// host and uploaded (framework behavior, documented there).
    pub fn dropout(x: &Tensor, p: f32, training: bool, seed: u64) -> Tensor {
        preserve_bf16(x.dtype(), crate::functional::dropout(x, p, training, seed))
    }

    /// [`dropout`] with the mask seed drawn from the `manual_seed`
    /// stream (torch's global-RNG behavior).
    pub fn dropout_auto(x: &Tensor, p: f32, training: bool) -> Tensor {
        dropout(x, p, training, torch::next_seed())
    }

    /// Options for [`cross_entropy`], torch keyword arguments.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct CrossEntropyOptions {
        pub reduction: Reduction,
        /// Target value to ignore (torch default `-100`).
        pub ignore_index: i64,
        pub label_smoothing: f32,
    }

    impl Default for CrossEntropyOptions {
        fn default() -> Self {
            CrossEntropyOptions {
                reduction: Reduction::Mean,
                ignore_index: -100,
                label_smoothing: 0.0,
            }
        }
    }

    /// Flatten logits `[N, C, ...]` + targets `[N, ...]` to rows
    /// `[N*..., C]` and a flat target list, torch CE layout rules.
    fn flatten_class_rows(
        logits: &Tensor,
        targets: &[i64],
        op: &str,
    ) -> (Tensor, Vec<i64>, Vec<usize>) {
        assert!(logits.ndim() >= 2, "{op}: logits must be [N, C, ...]");
        let (n, c) = (logits.shape()[0], logits.shape()[1]);
        let rest: usize = logits.shape()[2..].iter().product();
        assert_eq!(
            targets.len(),
            n * rest,
            "{op}: {} targets for logits shape {:?}",
            targets.len(),
            logits.shape()
        );
        let rows = if logits.ndim() == 2 {
            logits.clone()
        } else {
            // [N, C, ...] -> [N, ..., C] -> [N*rest, C]. Targets are
            // given in [N, ...] row-major order, matching the reshape.
            let mut dims: Vec<usize> = vec![0];
            dims.extend(2..logits.ndim());
            dims.push(1);
            logits.permute(&dims).reshape(&[n * rest, c])
        };
        (rows, targets.to_vec(), vec![n, rest])
    }

    /// Per-row NLL from log-probs `[rows, C]`, with ignored rows zeroed.
    /// Returns (per-row loss `[rows]`, valid mask).
    fn nll_rows(
        log_probs: &Tensor,
        targets: &[i64],
        ignore_index: i64,
        op: &str,
    ) -> (Tensor, Vec<bool>) {
        let (rows, classes) = (log_probs.shape()[0], log_probs.shape()[1]);
        let mut one_hot = vec![0.0f32; rows * classes];
        let mut valid = vec![true; rows];
        for (i, &t) in targets.iter().enumerate() {
            if t == ignore_index {
                valid[i] = false;
            } else {
                assert!(
                    t >= 0 && (t as usize) < classes,
                    "{op}: target {t} out of range for {classes} classes"
                );
                one_hot[i * classes + t as usize] = 1.0;
            }
        }
        let one_hot_t =
            Tensor::from_slice(&one_hot, &[rows, classes]).to(log_probs.device());
        let per_row = log_probs.mul(&one_hot_t).sum(1, false).neg();
        (per_row, valid)
    }

    /// `F.cross_entropy(logits, targets, reduction, ignore_index,
    /// label_smoothing)`. Logits `[N, C]` or `[N, C, ...]`, targets
    /// `[N]` / `[N, ...]` as `i64` (so `ignore_index=-100` works).
    ///
    /// The plain default case (`[N, C]`, mean, no ignored targets, no
    /// smoothing) delegates to the framework's fused cross-entropy
    /// (ROCm kernel). Other cases compose `log_softmax` + one-hot
    /// gather, differentiable on both devices; the one-hot matrix is
    /// host-built and uploaded for ROCm logits.
    ///
    /// Label smoothing follows torch: `(1-eps)*nll + eps*(-mean_c
    /// log p_c)`, averaged over non-ignored rows for mean reduction.
    /// Ignored rows contribute 0 under `reduction='none'`.
    pub fn cross_entropy_with_options(
        logits: &Tensor,
        targets: &[i64],
        options: CrossEntropyOptions,
    ) -> Tensor {
        assert!(
            (0.0..=1.0).contains(&options.label_smoothing),
            "cross_entropy: label_smoothing {} must be in [0, 1]",
            options.label_smoothing
        );
        let any_ignored = targets.iter().any(|&t| t == options.ignore_index);
        if logits.ndim() == 2
            && options.reduction == Reduction::Mean
            && options.label_smoothing == 0.0
            && !any_ignored
        {
            let targets_usize: Vec<usize> = targets
                .iter()
                .map(|&t| {
                    assert!(t >= 0, "cross_entropy: negative target {t}");
                    t as usize
                })
                .collect();
            return crate::functional::cross_entropy(logits, &targets_usize);
        }
        let (rows_logits, targets, _) = flatten_class_rows(logits, targets, "cross_entropy");
        let log_probs = rows_logits.log_softmax(1);
        let (nll, valid) = nll_rows(&log_probs, &targets, options.ignore_index, "cross_entropy");
        let per_row = if options.label_smoothing > 0.0 {
            let smooth = log_probs.mean(1, false).neg();
            // Zero the smoothing term on ignored rows too.
            let valid_mask: Vec<f32> =
                valid.iter().map(|v| if *v { 1.0 } else { 0.0 }).collect();
            let valid_t =
                Tensor::from_slice(&valid_mask, &[valid.len()]).to(logits.device());
            let eps = options.label_smoothing;
            nll.mul_scalar(1.0 - eps)
                .add(&smooth.mul(&valid_t).mul_scalar(eps))
        } else {
            nll
        };
        let reduced = reduce_loss(&per_row, &valid, options.reduction);
        if options.reduction == Reduction::None && logits.ndim() > 2 {
            let mut shape = vec![logits.shape()[0]];
            shape.extend_from_slice(&logits.shape()[2..]);
            reduced.reshape(&shape)
        } else {
            reduced
        }
    }

    /// `F.nll_loss(log_probs, targets, reduction, ignore_index)`.
    pub fn nll_loss(
        log_probs: &Tensor,
        targets: &[i64],
        reduction: Reduction,
        ignore_index: i64,
    ) -> Tensor {
        let (rows, targets, _) = flatten_class_rows(log_probs, targets, "nll_loss");
        let (per_row, valid) = nll_rows(&rows, &targets, ignore_index, "nll_loss");
        let reduced = reduce_loss(&per_row, &valid, reduction);
        if reduction == Reduction::None && log_probs.ndim() > 2 {
            let mut shape = vec![log_probs.shape()[0]];
            shape.extend_from_slice(&log_probs.shape()[2..]);
            reduced.reshape(&shape)
        } else {
            reduced
        }
    }

    /// `F.mse_loss(pred, target, reduction)` (broadcasting as torch).
    pub fn mse_loss_with_reduction(pred: &Tensor, target: &Tensor, reduction: Reduction) -> Tensor {
        let diff = torch::sub(pred, target);
        let sq = diff.mul(&diff);
        match reduction {
            Reduction::None => sq,
            Reduction::Sum => sq.sum_all(),
            Reduction::Mean => sq.mean_all(),
        }
    }

    /// `F.binary_cross_entropy_with_logits(x, target, reduction)`,
    /// numerically stable form `max(x,0) - x*z + log(1 + exp(-|x|))`,
    /// exact grad `sigmoid(x) - z`. CPU registers the exact backward
    /// (the composed form's subgradient at `x = 0` is wrong under
    /// relu/abs kink conventions); ROCm composes the same formula
    /// from kernels — values exact everywhere, grad exact for
    /// `x != 0`, at `x = 0` it gives `-z` instead of `0.5 - z`
    /// (documented kink deviation, no silent CPU compute).
    pub fn binary_cross_entropy_with_logits(
        x: &Tensor,
        target: &Tensor,
        reduction: Reduction,
    ) -> Tensor {
        assert_eq!(x.device(), target.device(), "binary_cross_entropy_with_logits: device mismatch");
        let out_shape = broadcast_shape_torch(x.shape(), target.shape(), "binary_cross_entropy_with_logits");
        let per_elem = if x.device() == Device::Rocm {
            let abs_x = x.relu().add(&x.neg().relu());
            x.relu()
                .sub(&x.mul(target))
                .add(&abs_x.neg().exp().add_scalar(1.0).log())
        } else if numel_of(&out_shape) == 0 {
            empty_output(vec![x.clone(), target.clone()], out_shape.clone(), x.device())
        } else {
            let xs = broadcast_to_data(&x.data(), x.shape(), &out_shape);
            let zs = broadcast_to_data(&target.data(), target.shape(), &out_shape);
            let out: Vec<f32> = xs
                .iter()
                .zip(&zs)
                .map(|(v, z)| v.max(0.0) - v * z + (1.0 + (-v.abs()).exp()).ln())
                .collect();
            let (x_shape, z_shape) = (x.shape().to_vec(), target.shape().to_vec());
            let os = out_shape.clone();
            cpu_custom_op(
                "binary_cross_entropy_with_logits",
                vec![x.clone(), target.clone()],
                out_shape,
                out,
                move |g| {
                    let dx: Vec<f32> = (0..g.len())
                        .map(|i| {
                            let sig = if xs[i] >= 0.0 {
                                1.0 / (1.0 + (-xs[i]).exp())
                            } else {
                                let e = xs[i].exp();
                                e / (1.0 + e)
                            };
                            g[i] * (sig - zs[i])
                        })
                        .collect();
                    let dz: Vec<f32> = (0..g.len()).map(|i| -g[i] * xs[i]).collect();
                    vec![
                        Some(reduce_grad_to(&dx, &os, &x_shape)),
                        Some(reduce_grad_to(&dz, &os, &z_shape)),
                    ]
                },
            )
        };
        match reduction {
            Reduction::None => per_elem,
            Reduction::Sum => per_elem.sum_all(),
            Reduction::Mean => per_elem.mean_all(),
        }
    }

    /// Options for [`scaled_dot_product_attention`], torch keyword
    /// arguments.
    #[derive(Clone)]
    pub struct SdpaOptions {
        /// Additive float mask broadcastable to `[..., Lq, Lk]`, or a
        /// 0/1 mask when `attn_mask_is_bool` is set (1 = attend,
        /// 0 = masked out, torch bool-mask semantics).
        pub attn_mask: Option<Tensor>,
        pub attn_mask_is_bool: bool,
        pub dropout_p: f32,
        pub is_causal: bool,
        /// Default `1/sqrt(head_dim)`.
        pub scale: Option<f32>,
        pub seed: Option<u64>,
    }

    impl Default for SdpaOptions {
        fn default() -> Self {
            SdpaOptions {
                attn_mask: None,
                attn_mask_is_bool: false,
                dropout_p: 0.0,
                is_causal: false,
                scale: None,
                seed: None,
            }
        }
    }

    /// `F.scaled_dot_product_attention(q, k, v, attn_mask, dropout_p,
    /// is_causal, scale)`. `q [..., Lq, D]`, `k [..., Lk, D]`,
    /// `v [..., Lk, Dv]` with broadcast batch dims.
    ///
    /// The plain causal/no-mask/default-scale case delegates to the
    /// framework SDPA (which uses the fused ROCm kernel under
    /// `no_grad` and the composed form under grad). Mask/scale/dropout
    /// cases compose matmul + mask-add + softmax + matmul, differentiable
    /// on both devices. Causal masking aligns query position `i` with
    /// key positions `j <= i` (top-left alignment, matching the
    /// framework's existing causal form). `dropout_p > 0` applies
    /// dropout to attention weights whenever called (torch's module
    /// wrapper gates this on training mode; the functional form does
    /// not).
    pub fn scaled_dot_product_attention_with_options(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        options: SdpaOptions,
    ) -> Tensor {
        assert!(
            !(options.is_causal && options.attn_mask.is_some()),
            "scaled_dot_product_attention: is_causal and attn_mask are mutually exclusive"
        );
        assert!(
            (0.0..1.0).contains(&options.dropout_p),
            "scaled_dot_product_attention: dropout_p {} must be in [0, 1)",
            options.dropout_p
        );
        assert!(q.ndim() >= 2 && k.ndim() >= 2 && v.ndim() >= 2, "sdpa: need >= 2 dims");
        let d = *q.shape().last().unwrap();
        assert_eq!(*k.shape().last().unwrap(), d, "sdpa: q/k head dims differ");
        assert_eq!(
            k.shape()[k.ndim() - 2],
            v.shape()[v.ndim() - 2],
            "sdpa: k/v sequence lengths differ"
        );
        if options.attn_mask.is_none() && options.dropout_p == 0.0 && options.scale.is_none() {
            return crate::functional::scaled_dot_product_attention(
                q,
                k,
                v,
                options.is_causal,
            );
        }
        let scale = options.scale.unwrap_or(1.0 / (d as f32).sqrt());
        let mut scores = q.matmul(&k.transpose_last2()).mul_scalar(scale);
        if options.is_causal {
            let (lq, lk) = (q.shape()[q.ndim() - 2], k.shape()[k.ndim() - 2]);
            let mut mask = vec![0.0f32; lq * lk];
            for i in 0..lq {
                for j in 0..lk {
                    if j > i {
                        mask[i * lk + j] = f32::NEG_INFINITY;
                    }
                }
            }
            let mask_t = Tensor::from_slice(&mask, &[lq, lk]).to(q.device());
            scores = scores.add(&mask_t);
        }
        if let Some(mask) = &options.attn_mask {
            assert_eq!(
                mask.device(),
                q.device(),
                "scaled_dot_product_attention: attn_mask device mismatch"
            );
            let additive = if options.attn_mask_is_bool {
                // Host-read to convert bool mask to additive form
                // (explicit sync for ROCm masks).
                let data: Vec<f32> = mask
                    .data()
                    .iter()
                    .map(|v| if *v != 0.0 { 0.0 } else { f32::NEG_INFINITY })
                    .collect();
                Tensor::from_slice(&data, mask.shape()).to(q.device())
            } else {
                mask.clone()
            };
            scores = scores.add(&additive);
        }
        let mut weights = scores.softmax(-1);
        if options.dropout_p > 0.0 {
            weights = dropout(&weights, options.dropout_p, true, options.seed.unwrap_or_else(torch::next_seed));
        }
        weights.matmul(v)
    }

    /// `F.layer_norm(x, normalized_shape, weight, bias, eps)`: normalize
    /// over the trailing `normalized_shape` dims (biased variance, as
    /// torch), optional affine. Composed from differentiable ops.
    pub fn layer_norm(
        x: &Tensor,
        normalized_shape: &[usize],
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        eps: f32,
    ) -> Tensor {
        assert!(eps.is_finite() && eps >= 0.0, "layer_norm: invalid eps {eps}");
        assert!(
            normalized_shape.len() <= x.ndim()
                && x.shape()[x.ndim() - normalized_shape.len()..] == *normalized_shape,
            "layer_norm: normalized_shape {normalized_shape:?} does not match trailing dims of {:?}",
            x.shape()
        );
        let rows = x.numel() / numel_of(normalized_shape);
        let flat = x.reshape(&[rows, numel_of(normalized_shape)]);
        let mean = flat.mean(1, true);
        let centered = flat.sub(&mean);
        let var = centered.mul(&centered).mean(1, true);
        let mut normed = centered.mul(&var.add_scalar(eps).rsqrt());
        if let Some(w) = weight {
            assert_eq!(
                w.shape(),
                normalized_shape,
                "layer_norm: weight shape {:?} != normalized_shape {normalized_shape:?}",
                w.shape()
            );
            normed = normed.mul(&w.reshape(&[numel_of(normalized_shape)]));
        }
        if let Some(b) = bias {
            assert_eq!(
                b.shape(),
                normalized_shape,
                "layer_norm: bias shape {:?} != normalized_shape {normalized_shape:?}",
                b.shape()
            );
            normed = normed.add(&b.reshape(&[numel_of(normalized_shape)]));
        }
        preserve_bf16(x.dtype(), normed.reshape(x.shape()))
    }

    /// `F.rms_norm(x, normalized_shape, weight, eps)`. Single trailing
    /// dim with weight delegates to the framework kernel; general
    /// shapes / no weight compose from differentiable ops.
    pub fn rms_norm_normalized(
        x: &Tensor,
        normalized_shape: &[usize],
        weight: Option<&Tensor>,
        eps: f32,
    ) -> Tensor {
        assert!(eps.is_finite() && eps >= 0.0, "rms_norm: invalid eps {eps}");
        assert!(
            normalized_shape.len() <= x.ndim()
                && x.shape()[x.ndim() - normalized_shape.len()..] == *normalized_shape,
            "rms_norm: normalized_shape {normalized_shape:?} does not match trailing dims of {:?}",
            x.shape()
        );
        if normalized_shape.len() == 1 {
            if let Some(w) = weight {
                return preserve_bf16(x.dtype(), crate::functional::rms_norm(x, w, eps));
            }
        }
        let rows = x.numel() / numel_of(normalized_shape);
        let flat = x.reshape(&[rows, numel_of(normalized_shape)]);
        let ms = flat.mul(&flat).mean(1, true);
        let mut normed = flat.mul(&ms.add_scalar(eps).rsqrt());
        if let Some(w) = weight {
            assert_eq!(
                w.shape(),
                normalized_shape,
                "rms_norm: weight shape {:?} != normalized_shape {normalized_shape:?}",
                w.shape()
            );
            normed = normed.mul(&w.reshape(&[numel_of(normalized_shape)]));
        }
        preserve_bf16(x.dtype(), normed.reshape(x.shape()))
    }

    /// `F.group_norm(x, num_groups, weight, bias, eps)`: `x [N, C, ...]`,
    /// normalize each group of channels over all remaining dims.
    pub fn group_norm(
        x: &Tensor,
        num_groups: usize,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        eps: f32,
    ) -> Tensor {
        assert!(x.ndim() >= 2, "group_norm: need at least [N, C] dims");
        assert!(eps.is_finite() && eps >= 0.0, "group_norm: invalid eps {eps}");
        let (n, c) = (x.shape()[0], x.shape()[1]);
        assert!(
            num_groups >= 1 && c % num_groups == 0,
            "group_norm: channels {c} not divisible by groups {num_groups}"
        );
        let per_group = x.numel() / (n * num_groups);
        let grouped = x.reshape(&[n * num_groups, per_group]);
        let mean = grouped.mean(1, true);
        let centered = grouped.sub(&mean);
        let var = centered.mul(&centered).mean(1, true);
        let mut normed = centered
            .mul(&var.add_scalar(eps).rsqrt())
            .reshape(x.shape());
        if let Some(w) = weight {
            assert_eq!(w.shape(), [c], "group_norm: weight shape {:?} != [{c}]", w.shape());
            let mut shape = vec![1usize, c];
            shape.extend(std::iter::repeat(1).take(x.ndim() - 2));
            normed = normed.mul(&w.reshape(&shape));
        }
        if let Some(b) = bias {
            assert_eq!(b.shape(), [c], "group_norm: bias shape {:?} != [{c}]", b.shape());
            let mut shape = vec![1usize, c];
            shape.extend(std::iter::repeat(1).take(x.ndim() - 2));
            normed = normed.add(&b.reshape(&shape));
        }
        preserve_bf16(x.dtype(), normed)
    }

    /// `F.normalize(x, p, dim, eps)`: L1/L2 normalization. `p=2` with
    /// the framework's default eps delegates to the fused kernel.
    pub fn normalize_with_options(x: &Tensor, p: f32, dim: i32, eps: f32) -> Tensor {
        assert!(eps > 0.0, "normalize: eps must be > 0");
        if p == 2.0 && eps == 1e-12 {
            return preserve_bf16(x.dtype(), crate::functional::normalize(x, dim));
        }
        let norm = if p == 2.0 {
            x.mul(x).sum(dim, true).sqrt()
        } else if p == 1.0 {
            x.abs().sum(dim, true)
        } else {
            not_implemented(format!(
                "F.normalize with p={p}: only p=1 and p=2 are implemented"
            ));
        };
        preserve_bf16(x.dtype(), x.div(&norm.clamp_min(eps)))
    }

    /// `F.embedding(ids, weight, padding_idx)`: `ids` any shape of
    /// integral f32 values, returns `ids.shape + [dim]`. With
    /// `padding_idx`, that weight row is masked to zero in forward and
    /// receives no gradient (torch zeroes its gradient; forward zeroing
    /// additionally assumes the row was zero-initialized, as torch's
    /// `nn.Embedding` does). Ids are host-read (explicit sync on ROCm).
    pub fn embedding_with_padding(ids: &Tensor, weight: &Tensor, padding_idx: Option<usize>) -> Tensor {
        assert_eq!(weight.ndim(), 2, "embedding: weight must be 2D [vocab, dim]");
        let (vocab, dim) = (weight.shape()[0], weight.shape()[1]);
        let id_list = read_indices(ids, vocab, "embedding");
        let effective_weight;
        let weight_ref = match padding_idx {
            Some(pad) => {
                assert!(pad < vocab, "embedding: padding_idx {pad} out of range");
                let mut mask = vec![1.0f32; vocab];
                mask[pad] = 0.0;
                let mask_t =
                    Tensor::from_slice(&mask, &[vocab, 1]).to(weight.device());
                effective_weight = weight.mul(&mask_t);
                &effective_weight
            }
            None => weight,
        };
        let out = crate::functional::embedding(weight_ref, &id_list);
        let mut shape = ids.shape().to_vec();
        shape.push(dim);
        preserve_bf16(weight.dtype(), out.reshape(&shape))
    }

    /// `F.one_hot(ids, num_classes)`: f32 one-hot rows (torch returns
    /// int64). `ids` any shape; result `ids.shape + [num_classes]`.
    pub fn one_hot(
        ids: &Tensor,
        num_classes: usize,
        options: torch::FactoryOptions,
    ) -> Tensor {
        assert!(num_classes >= 1, "one_hot: num_classes must be >= 1");
        let id_list = read_indices(ids, num_classes, "one_hot");
        let mut data = vec![0.0f32; id_list.len() * num_classes];
        for (row, &id) in id_list.iter().enumerate() {
            data[row * num_classes + id] = 1.0;
        }
        let mut shape = ids.shape().to_vec();
        shape.push(num_classes);
        torch::tensor_with_options(&data, &shape, options)
    }

    /// `F.pad(x, pad, value)` constant padding. `pad` holds
    /// `(left, right)` pairs starting from the *last* dim, as torch.
    /// Differentiable (cat of constant blocks); negative pads (crop)
    /// are an explicit `NotImplemented`.
    pub fn pad(x: &Tensor, pad: &[i64], value: f32) -> Tensor {
        assert!(pad.len() % 2 == 0, "pad: pad length must be even, got {}", pad.len());
        assert!(
            pad.len() / 2 <= x.ndim(),
            "pad: {} dim pairs for {}-dim tensor",
            pad.len() / 2,
            x.ndim()
        );
        let mut out = x.clone();
        for (pair, chunk) in pad.chunks(2).enumerate() {
            let (left, right) = (chunk[0], chunk[1]);
            assert!(
                left >= 0 && right >= 0,
                "pad: negative padding (crop) is NotImplemented, got ({left}, {right})"
            );
            let dim = (x.ndim() - 1 - pair) as i32;
            if left > 0 {
                let mut shape = out.shape().to_vec();
                shape[dim as usize] = left as usize;
                let block = Tensor::full(&shape, value).to(x.device());
                out = Tensor::cat(&[block, out], dim);
            }
            if right > 0 {
                let mut shape = out.shape().to_vec();
                shape[dim as usize] = right as usize;
                let block = Tensor::full(&shape, value).to(x.device());
                out = Tensor::cat(&[out, block], dim);
            }
        }
        preserve_bf16(x.dtype(), out)
    }
}

// ---------------------------------------------------------------------------
// torch.nn — module aliases, torch-default constructors, extra modules, init
// ---------------------------------------------------------------------------

pub mod nn {
    use super::*;

    pub use crate::nn::{
        Dropout, Embedding, LayerNorm, Linear, Module, ModuleList, Parameter, RMSNorm, Sequential,
    };
    pub use super::F as functional;
    pub use super::{load_state_dict, load_state_dict_named, state_dict, LoadReport, StateDict};

    /// Shared constructor options for `nn` layers (torch `device=` /
    /// `dtype=` kwargs plus an explicit init `seed`; default seed comes
    /// from the `manual_seed` stream).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct LayerOptions {
        pub device: Device,
        pub dtype: Option<DType>,
        pub seed: Option<u64>,
    }

    impl Default for LayerOptions {
        fn default() -> Self {
            LayerOptions {
                device: Device::Cpu,
                dtype: None,
                seed: None,
            }
        }
    }

    impl LayerOptions {
        pub fn new() -> LayerOptions {
            LayerOptions::default()
        }
        pub fn device(mut self, device: Device) -> LayerOptions {
            self.device = device;
            self
        }
        pub fn dtype(mut self, dtype: DType) -> LayerOptions {
            self.dtype = Some(dtype);
            self
        }
        pub fn dtype_named(mut self, dtype: torch::TorchDType) -> Result<LayerOptions> {
            self.dtype = Some(dtype.to_dtype()?);
            Ok(self)
        }
        pub fn seed(mut self, seed: u64) -> LayerOptions {
            self.seed = Some(seed);
            self
        }
        fn resolved_seed(&self) -> u64 {
            self.seed.unwrap_or_else(torch::next_seed)
        }
    }

    /// `nn.Linear(in_features, out_features, bias=True, device, dtype)`.
    /// Init matches the framework layer (`randn * 0.02`, bias zero),
    /// *not* torch's kaiming-uniform default — documented deviation;
    /// use [`init`] to re-initialize torch-style.
    pub fn linear(in_features: usize, out_features: usize, bias: bool, options: LayerOptions) -> Linear {
        let mut layer = Linear::new(in_features, out_features, bias, options.resolved_seed());
        if let Some(dtype) = options.dtype {
            layer.weight = Parameter::new(layer.weight.tensor().to_dtype(dtype));
            if let Some(b) = &layer.bias {
                layer.bias = Some(Parameter::new(b.tensor().to_dtype(dtype)));
            }
        }
        if options.device != Device::Cpu {
            layer.to(options.device);
        }
        layer
    }

    /// `nn.Embedding(num_embeddings, embedding_dim, padding_idx=None,
    /// ...)`. With `padding_idx`, use [`padded_embedding`] instead —
    /// this constructor errors explicitly rather than silently ignoring
    /// the padding semantics. Init `randn * 0.02` (framework), not
    /// torch's `N(0, 1)` default.
    pub fn embedding(
        num_embeddings: usize,
        embedding_dim: usize,
        padding_idx: Option<usize>,
        options: LayerOptions,
    ) -> Embedding {
        assert!(
            padding_idx.is_none(),
            "nn::embedding: padding_idx requires nn::padded_embedding \
             (gradient masking); refusing to silently ignore it"
        );
        let mut layer = Embedding::new(num_embeddings, embedding_dim, options.resolved_seed());
        if let Some(dtype) = options.dtype {
            layer.weight = Parameter::new(layer.weight.tensor().to_dtype(dtype));
        }
        if options.device != Device::Cpu {
            layer.to(options.device);
        }
        layer
    }

    /// `nn.Embedding(..., padding_idx=Some(p))`: forward zeroes the
    /// padding row and its gradient (see [`super::F::embedding`]).
    /// State-dict name is `"weight"`, as torch.
    pub struct PaddedEmbedding {
        pub weight: Parameter,
        pub num_embeddings: usize,
        pub embedding_dim: usize,
        pub padding_idx: usize,
    }

    pub fn padded_embedding(
        num_embeddings: usize,
        embedding_dim: usize,
        padding_idx: usize,
        options: LayerOptions,
    ) -> PaddedEmbedding {
        assert!(
            padding_idx < num_embeddings,
            "padded_embedding: padding_idx {padding_idx} out of range for {num_embeddings} embeddings"
        );
        let inner = embedding(num_embeddings, embedding_dim, None, options);
        // Zero the padding row at init, as torch does.
        inner.weight.tensor().with_data_mut(|data| {
            for v in &mut data[padding_idx * embedding_dim..(padding_idx + 1) * embedding_dim] {
                *v = 0.0;
            }
        });
        PaddedEmbedding {
            weight: inner.weight,
            num_embeddings,
            embedding_dim,
            padding_idx,
        }
    }

    impl PaddedEmbedding {
        pub fn forward_ids(&self, ids: &[usize]) -> Tensor {
            let id_tensor = Tensor::from_slice(
                &ids.iter().map(|&i| i as f32).collect::<Vec<_>>(),
                &[ids.len()],
            );
            super::F::embedding_with_padding(&id_tensor, self.weight.tensor(), Some(self.padding_idx))
        }
    }

    impl Module for PaddedEmbedding {
        fn forward(&self, x: &Tensor) -> Tensor {
            super::F::embedding_with_padding(x, self.weight.tensor(), Some(self.padding_idx))
        }
        fn named_parameters(&self) -> Vec<(String, Parameter)> {
            vec![("weight".to_string(), self.weight.clone())]
        }
    }

    /// General `nn.LayerNorm(normalized_shape, eps=1e-5,
    /// elementwise_affine=True)`. The framework [`LayerNorm`] alias
    /// covers the single-dim affine case; this struct covers general
    /// `normalized_shape` and `elementwise_affine=false`.
    pub struct LayerNormNd {
        pub normalized_shape: Vec<usize>,
        pub eps: f32,
        pub weight: Option<Parameter>,
        pub bias: Option<Parameter>,
    }

    pub fn layer_norm(
        normalized_shape: Vec<usize>,
        eps: f32,
        elementwise_affine: bool,
        options: LayerOptions,
    ) -> LayerNormNd {
        let (weight, bias) = if elementwise_affine {
            (
                Some(Parameter::new(Tensor::ones(&normalized_shape))),
                Some(Parameter::new(Tensor::zeros(&normalized_shape))),
            )
        } else {
            (None, None)
        };
        let mut layer = LayerNormNd {
            normalized_shape,
            eps,
            weight,
            bias,
        };
        if let Some(dtype) = options.dtype {
            if let Some(w) = &layer.weight {
                layer.weight = Some(Parameter::new(w.tensor().to_dtype(dtype)));
            }
            if let Some(b) = &layer.bias {
                layer.bias = Some(Parameter::new(b.tensor().to_dtype(dtype)));
            }
        }
        if options.device != Device::Cpu {
            layer.to(options.device);
        }
        layer
    }

    impl Module for LayerNormNd {
        fn forward(&self, x: &Tensor) -> Tensor {
            super::F::layer_norm(
                x,
                &self.normalized_shape,
                self.weight.as_ref().map(|w| w.tensor()),
                self.bias.as_ref().map(|b| b.tensor()),
                self.eps,
            )
        }
        fn named_parameters(&self) -> Vec<(String, Parameter)> {
            let mut out = Vec::new();
            if let Some(w) = &self.weight {
                out.push(("weight".to_string(), w.clone()));
            }
            if let Some(b) = &self.bias {
                out.push(("bias".to_string(), b.clone()));
            }
            out
        }
    }

    /// General `nn.RMSNorm(normalized_shape, eps=None,
    /// elementwise_affine=True)`. `eps=None` uses f32 machine epsilon
    /// (torch uses `finfo(dtype).eps`).
    pub struct RMSNormNd {
        pub normalized_shape: Vec<usize>,
        pub eps: f32,
        pub weight: Option<Parameter>,
    }

    pub fn rms_norm(
        normalized_shape: Vec<usize>,
        eps: Option<f32>,
        elementwise_affine: bool,
        options: LayerOptions,
    ) -> RMSNormNd {
        let weight = if elementwise_affine {
            Some(Parameter::new(Tensor::ones(&normalized_shape)))
        } else {
            None
        };
        let mut layer = RMSNormNd {
            normalized_shape,
            eps: eps.unwrap_or(f32::EPSILON),
            weight,
        };
        if let Some(dtype) = options.dtype {
            if let Some(w) = &layer.weight {
                layer.weight = Some(Parameter::new(w.tensor().to_dtype(dtype)));
            }
        }
        if options.device != Device::Cpu {
            layer.to(options.device);
        }
        layer
    }

    impl Module for RMSNormNd {
        fn forward(&self, x: &Tensor) -> Tensor {
            super::F::rms_norm_normalized(
                x,
                &self.normalized_shape,
                self.weight.as_ref().map(|w| w.tensor()),
                self.eps,
            )
        }
        fn named_parameters(&self) -> Vec<(String, Parameter)> {
            match &self.weight {
                Some(w) => vec![("weight".to_string(), w.clone())],
                None => Vec::new(),
            }
        }
    }

    /// `nn.GroupNorm(num_groups, num_channels, eps=1e-5, affine=True)`.
    pub struct GroupNorm {
        pub num_groups: usize,
        pub num_channels: usize,
        pub eps: f32,
        pub weight: Option<Parameter>,
        pub bias: Option<Parameter>,
    }

    pub fn group_norm(
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        affine: bool,
        options: LayerOptions,
    ) -> GroupNorm {
        assert!(
            num_groups >= 1 && num_channels % num_groups == 0,
            "group_norm: channels {num_channels} not divisible by groups {num_groups}"
        );
        let (weight, bias) = if affine {
            (
                Some(Parameter::new(Tensor::ones(&[num_channels]))),
                Some(Parameter::new(Tensor::zeros(&[num_channels]))),
            )
        } else {
            (None, None)
        };
        let mut layer = GroupNorm {
            num_groups,
            num_channels,
            eps,
            weight,
            bias,
        };
        if options.device != Device::Cpu {
            layer.to(options.device);
        }
        layer
    }

    impl Module for GroupNorm {
        fn forward(&self, x: &Tensor) -> Tensor {
            super::F::group_norm(
                x,
                self.num_groups,
                self.weight.as_ref().map(|w| w.tensor()),
                self.bias.as_ref().map(|b| b.tensor()),
                self.eps,
            )
        }
        fn named_parameters(&self) -> Vec<(String, Parameter)> {
            let mut out = Vec::new();
            if let Some(w) = &self.weight {
                out.push(("weight".to_string(), w.clone()));
            }
            if let Some(b) = &self.bias {
                out.push(("bias".to_string(), b.clone()));
            }
            out
        }
    }

    /// `nn.Dropout(p=0.5)`: identity in eval, inverted-scaling mask in
    /// train (framework module; seed from the `manual_seed` stream
    /// unless given).
    pub fn dropout(p: f32, seed: Option<u64>) -> Dropout {
        Dropout::new(p, seed.unwrap_or_else(torch::next_seed))
    }

    /// `nn.Sequential(*modules)`; parameter names indexed `"0.weight"`.
    pub fn sequential(modules: Vec<Box<dyn Module>>) -> Sequential {
        Sequential::new(modules)
    }

    /// `nn.ModuleList(modules)`; parameter names indexed `"0.weight"`.
    /// (Framework `ModuleList::forward` applies modules sequentially as
    /// a convenience; torch's raises — iterate with `get`/`iter` for
    /// exact torch semantics.)
    pub fn module_list(modules: Vec<Box<dyn Module>>) -> ModuleList {
        ModuleList::new(modules)
    }

    /// `nn.Sequential(OrderedDict([...]))`: named submodules, parameter
    /// names use the given names (`"fc1.weight"`), as torch.
    pub struct NamedSequential {
        modules: Vec<(String, Box<dyn Module>)>,
    }

    pub fn named_sequential(modules: Vec<(String, Box<dyn Module>)>) -> NamedSequential {
        NamedSequential { modules }
    }

    impl NamedSequential {
        pub fn len(&self) -> usize {
            self.modules.len()
        }
        pub fn is_empty(&self) -> bool {
            self.modules.is_empty()
        }
        pub fn names(&self) -> Vec<&str> {
            self.modules.iter().map(|(n, _)| n.as_str()).collect()
        }
    }

    impl Module for NamedSequential {
        fn forward(&self, x: &Tensor) -> Tensor {
            let mut out = x.clone();
            for (_, module) in &self.modules {
                out = module.forward(&out);
            }
            out
        }
        fn named_parameters(&self) -> Vec<(String, Parameter)> {
            let mut out = Vec::new();
            for (name, module) in &self.modules {
                out.extend(module.named_parameters_prefixed(name));
            }
            out
        }
        fn children(&self) -> Vec<&dyn Module> {
            self.modules.iter().map(|(_, m)| m.as_ref()).collect()
        }
        fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
            self.modules
                .iter_mut()
                .map(|(_, m)| m.as_mut() as &mut (dyn Module + '_))
                .collect()
        }
    }

    /// `nn.ModuleDict({...})`: named submodules, no implied forward
    /// (`forward` panics `NotImplemented`, as torch's raises).
    pub struct ModuleDict {
        modules: Vec<(String, Box<dyn Module>)>,
    }

    pub fn module_dict(modules: Vec<(String, Box<dyn Module>)>) -> ModuleDict {
        ModuleDict { modules }
    }

    impl ModuleDict {
        pub fn get(&self, name: &str) -> Option<&dyn Module> {
            self.modules
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, m)| m.as_ref())
        }
        pub fn keys(&self) -> Vec<&str> {
            self.modules.iter().map(|(n, _)| n.as_str()).collect()
        }
        pub fn len(&self) -> usize {
            self.modules.len()
        }
        pub fn is_empty(&self) -> bool {
            self.modules.is_empty()
        }
    }

    impl Module for ModuleDict {
        fn forward(&self, _x: &Tensor) -> Tensor {
            not_implemented(
                "nn.ModuleDict has no forward (torch raises); fetch modules with get() and apply them explicitly"
                    .to_string(),
            )
        }
        fn named_parameters(&self) -> Vec<(String, Parameter)> {
            let mut out = Vec::new();
            for (name, module) in &self.modules {
                out.extend(module.named_parameters_prefixed(name));
            }
            out
        }
        fn children(&self) -> Vec<&dyn Module> {
            self.modules.iter().map(|(_, m)| m.as_ref()).collect()
        }
        fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
            self.modules
                .iter_mut()
                .map(|(_, m)| m.as_mut() as &mut (dyn Module + '_))
                .collect()
        }
    }

    // ---- parameterless activation / utility modules ---------------------

    macro_rules! activation_module {
        ($name:ident, $doc:expr, $fwd:expr) => {
            #[doc = $doc]
            pub struct $name;
            impl Module for $name {
                fn forward(&self, x: &Tensor) -> Tensor {
                    let f: fn(&Tensor) -> Tensor = $fwd;
                    f(x)
                }
                fn named_parameters(&self) -> Vec<(String, Parameter)> {
                    Vec::new()
                }
            }
        };
    }

    activation_module!(ReLU, "`nn.ReLU()` (inplace=False).", |x| super::F::relu(x));
    activation_module!(SiLU, "`nn.SiLU()`.", |x| super::F::silu(x));
    activation_module!(Sigmoid, "`nn.Sigmoid()`.", |x| super::F::sigmoid(x));
    activation_module!(Tanh, "`nn.Tanh()`.", |x| super::F::tanh(x));
    activation_module!(Identity, "`nn.Identity()`.", |x| x.clone());

    /// `nn.GELU(approximate='none'|'tanh')`.
    pub struct GELU {
        pub approximate: super::F::GeluApproximate,
    }
    impl GELU {
        pub fn new(approximate: super::F::GeluApproximate) -> GELU {
            GELU { approximate }
        }
    }
    impl Module for GELU {
        fn forward(&self, x: &Tensor) -> Tensor {
            super::F::gelu_approximate(x, self.approximate)
        }
        fn named_parameters(&self) -> Vec<(String, Parameter)> {
            Vec::new()
        }
    }

    /// `nn.Softmax(dim)`.
    pub struct Softmax {
        pub dim: i32,
    }
    impl Module for Softmax {
        fn forward(&self, x: &Tensor) -> Tensor {
            super::F::softmax(x, self.dim)
        }
        fn named_parameters(&self) -> Vec<(String, Parameter)> {
            Vec::new()
        }
    }

    /// `nn.LogSoftmax(dim)`.
    pub struct LogSoftmax {
        pub dim: i32,
    }
    impl Module for LogSoftmax {
        fn forward(&self, x: &Tensor) -> Tensor {
            super::F::log_softmax(x, self.dim)
        }
        fn named_parameters(&self) -> Vec<(String, Parameter)> {
            Vec::new()
        }
    }

    /// `nn.Flatten(start_dim=1, end_dim=-1)`.
    pub struct Flatten {
        pub start_dim: i32,
        pub end_dim: i32,
    }
    impl Default for Flatten {
        fn default() -> Self {
            Flatten {
                start_dim: 1,
                end_dim: -1,
            }
        }
    }
    impl Module for Flatten {
        fn forward(&self, x: &Tensor) -> Tensor {
            x.flatten(self.start_dim, self.end_dim)
        }
        fn named_parameters(&self) -> Vec<(String, Parameter)> {
            Vec::new()
        }
    }

    /// `torch.nn.init` analogue: in-place parameter initialization.
    /// Writes go through the host path (for ROCm tensors: explicit
    /// download/edit/re-upload, the framework's priced mutation path).
    pub mod init {
        use super::*;

        fn fill(tensor: &Tensor, data: Vec<f32>) {
            assert_eq!(data.len(), tensor.numel(), "init: internal size mismatch");
            tensor.with_data_mut(|dst| dst.copy_from_slice(&data));
        }

        /// `init.zeros_(tensor)`.
        pub fn zeros_(tensor: &Tensor) {
            fill(tensor, vec![0.0; tensor.numel()]);
        }

        /// `init.ones_(tensor)`.
        pub fn ones_(tensor: &Tensor) {
            fill(tensor, vec![1.0; tensor.numel()]);
        }

        /// `init.constant_(tensor, val)`.
        pub fn constant_(tensor: &Tensor, val: f32) {
            fill(tensor, vec![val; tensor.numel()]);
        }

        /// `init.uniform_(tensor, a=0, b=1)`.
        pub fn uniform_(tensor: &Tensor, a: f32, b: f32, seed: Option<u64>) {
            assert!(a <= b, "uniform_: a {a} > b {b}");
            let data: Vec<f32> = Tensor::rand(tensor.shape(), seed.unwrap_or_else(torch::next_seed))
                .data()
                .iter()
                .map(|u| a + u * (b - a))
                .collect();
            fill(tensor, data);
        }

        /// `init.normal_(tensor, mean=0, std=1)`.
        pub fn normal_(tensor: &Tensor, mean: f32, std: f32, seed: Option<u64>) {
            assert!(std >= 0.0, "normal_: std {std} must be >= 0");
            let data: Vec<f32> =
                Tensor::randn(tensor.shape(), seed.unwrap_or_else(torch::next_seed))
                    .data()
                    .iter()
                    .map(|z| mean + z * std)
                    .collect();
            fill(tensor, data);
        }

        /// `init.eye_(tensor)` for 2-D tensors.
        pub fn eye_(tensor: &Tensor) {
            assert_eq!(tensor.ndim(), 2, "eye_: tensor must be 2D");
            let (rows, cols) = (tensor.shape()[0], tensor.shape()[1]);
            let mut data = vec![0.0f32; rows * cols];
            for i in 0..rows.min(cols) {
                data[i * cols + i] = 1.0;
            }
            fill(tensor, data);
        }

        /// `(fan_in, fan_out)` as torch computes for weight tensors
        /// (receptive-field size folded in for >2-D).
        pub fn fan_in_out(tensor: &Tensor) -> (usize, usize) {
            assert!(tensor.ndim() >= 2, "fan_in_out: need at least 2 dims");
            let receptive: usize = tensor.shape()[2..].iter().product();
            (
                tensor.shape()[1] * receptive,
                tensor.shape()[0] * receptive,
            )
        }

        /// `init.xavier_uniform_(tensor, gain=1)`: uniform in
        /// `[-bound, bound]`, `bound = gain * sqrt(6/(fan_in+fan_out))`.
        pub fn xavier_uniform_(tensor: &Tensor, gain: f32, seed: Option<u64>) {
            let (fan_in, fan_out) = fan_in_out(tensor);
            let bound = gain * (6.0 / (fan_in + fan_out) as f32).sqrt();
            uniform_(tensor, -bound, bound, seed);
        }

        /// `init.xavier_normal_(tensor, gain=1)`:
        /// `std = gain * sqrt(2/(fan_in+fan_out))`.
        pub fn xavier_normal_(tensor: &Tensor, gain: f32, seed: Option<u64>) {
            let (fan_in, fan_out) = fan_in_out(tensor);
            let std = gain * (2.0 / (fan_in + fan_out) as f32).sqrt();
            normal_(tensor, 0.0, std, seed);
        }

        /// Fan mode for kaiming init.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum FanMode {
            FanIn,
            FanOut,
        }

        /// `init.kaiming_uniform_(tensor, a, mode, nonlinearity)` for
        /// `leaky_relu`/`relu`: `bound = gain * sqrt(3/fan)` with
        /// `gain = sqrt(2/(1+a^2))` (a=0 for relu).
        pub fn kaiming_uniform_(
            tensor: &Tensor,
            a: f32,
            mode: FanMode,
            seed: Option<u64>,
        ) {
            let (fan_in, fan_out) = fan_in_out(tensor);
            let fan = match mode {
                FanMode::FanIn => fan_in,
                FanMode::FanOut => fan_out,
            } as f32;
            let gain = (2.0 / (1.0 + a * a)).sqrt();
            let bound = gain * (3.0 / fan).sqrt();
            uniform_(tensor, -bound, bound, seed);
        }

        /// `init.kaiming_normal_(tensor, a, mode)`:
        /// `std = gain / sqrt(fan)`, `gain = sqrt(2/(1+a^2))`.
        pub fn kaiming_normal_(tensor: &Tensor, a: f32, mode: FanMode, seed: Option<u64>) {
            let (fan_in, fan_out) = fan_in_out(tensor);
            let fan = match mode {
                FanMode::FanIn => fan_in,
                FanMode::FanOut => fan_out,
            } as f32;
            let gain = (2.0 / (1.0 + a * a)).sqrt();
            normal_(tensor, 0.0, gain / fan.sqrt(), seed);
        }
    }
}

// ---------------------------------------------------------------------------
// torch.optim — parameter groups over the framework optimizers
// ---------------------------------------------------------------------------

pub mod optim {
    use super::*;

    pub use crate::optim::{clip_grad_norm_, AdamW, SGD};

    /// `torch.optim.AdamW` hyperparameters with torch defaults
    /// (`lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2`).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct AdamWOptions {
        pub lr: f32,
        pub betas: (f32, f32),
        pub eps: f32,
        pub weight_decay: f32,
    }

    impl Default for AdamWOptions {
        fn default() -> Self {
            AdamWOptions {
                lr: 1e-3,
                betas: (0.9, 0.999),
                eps: 1e-8,
                weight_decay: 1e-2,
            }
        }
    }

    /// Per-group overrides for AdamW (torch param-group dict keys);
    /// `None` inherits the optimizer defaults.
    #[derive(Debug, Clone, Copy, Default, PartialEq)]
    pub struct AdamWGroupOptions {
        pub lr: Option<f32>,
        pub betas: Option<(f32, f32)>,
        pub eps: Option<f32>,
        pub weight_decay: Option<f32>,
    }

    impl AdamWGroupOptions {
        fn resolve(&self, defaults: &AdamWOptions) -> AdamWOptions {
            AdamWOptions {
                lr: self.lr.unwrap_or(defaults.lr),
                betas: self.betas.unwrap_or(defaults.betas),
                eps: self.eps.unwrap_or(defaults.eps),
                weight_decay: self.weight_decay.unwrap_or(defaults.weight_decay),
            }
        }
    }

    /// One torch-style parameter group: parameters + hyperparameter
    /// overrides.
    pub struct ParamGroup<O> {
        pub params: Vec<Parameter>,
        pub options: O,
    }

    impl<O> ParamGroup<O> {
        pub fn new(params: Vec<Parameter>, options: O) -> ParamGroup<O> {
            assert!(
                !params.is_empty(),
                "optimizer got an empty parameter list (torch raises for empty param groups)"
            );
            ParamGroup { params, options }
        }
    }

    pub type AdamWParamGroup = ParamGroup<AdamWGroupOptions>;
    pub type SGDParamGroup = ParamGroup<SGDGroupOptions>;

    /// Single-group `AdamW(params, **options)`.
    pub fn adamw(params: Vec<Parameter>, options: AdamWOptions) -> AdamW {
        assert!(!params.is_empty(), "optimizer got an empty parameter list");
        AdamW::new(params, options.lr, options.betas, options.eps, options.weight_decay)
    }

    /// AdamW with torch-style parameter groups, e.g. decay / no-decay
    /// groups at different learning rates:
    /// `AdamW([{'params': decay, 'weight_decay': 0.1},
    ///         {'params': no_decay, 'weight_decay': 0.0}], lr=...)`.
    ///
    /// The framework [`AdamW`] holds one lr/betas/eps per instance
    /// (per-parameter weight decay only), so each group wraps its own
    /// instance and `step()` steps them in order. On ROCm that is one
    /// packed launch per group instead of one total — the price of
    /// per-group lr; when only weight decay differs, prefer a single
    /// framework `AdamW::new_with_weight_decays`.
    pub struct GroupedAdamW {
        optimizers: Vec<AdamW>,
        group_options: Vec<AdamWOptions>,
    }

    pub fn adamw_param_groups(
        groups: Vec<AdamWParamGroup>,
        defaults: AdamWOptions,
    ) -> GroupedAdamW {
        assert!(!groups.is_empty(), "optimizer got an empty parameter list");
        let mut optimizers = Vec::new();
        let mut group_options = Vec::new();
        for group in groups {
            let resolved = group.options.resolve(&defaults);
            optimizers.push(AdamW::new(
                group.params,
                resolved.lr,
                resolved.betas,
                resolved.eps,
                resolved.weight_decay,
            ));
            group_options.push(resolved);
        }
        GroupedAdamW {
            optimizers,
            group_options,
        }
    }

    impl GroupedAdamW {
        pub fn step(&mut self) {
            for opt in &mut self.optimizers {
                opt.step();
            }
        }
        pub fn zero_grad(&self) {
            for opt in &self.optimizers {
                opt.zero_grad();
            }
        }
        /// Resolved per-group hyperparameters (torch `param_groups`
        /// dicts, minus the params themselves).
        pub fn param_groups(&self) -> &[AdamWOptions] {
            &self.group_options
        }
        pub fn group_params(&self, group: usize) -> &[Parameter] {
            self.optimizers[group].params()
        }
        pub fn num_groups(&self) -> usize {
            self.optimizers.len()
        }
        /// Set one group's learning rate (LR-scheduler hook).
        pub fn set_lr(&mut self, group: usize, lr: f32) {
            self.optimizers[group].set_lr(lr);
            self.group_options[group].lr = lr;
        }
        pub fn lrs(&self) -> Vec<f32> {
            self.group_options.iter().map(|o| o.lr).collect()
        }
    }

    /// `torch.optim.SGD` hyperparameters. Torch requires `lr`
    /// explicitly; `dampening`/`nesterov` are carried so unsupported
    /// values error explicitly instead of being silently ignored
    /// (framework SGD is heavy-ball, dampening=0, nesterov=false).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct SGDOptions {
        pub lr: f32,
        pub momentum: f32,
        pub weight_decay: f32,
        pub dampening: f32,
        pub nesterov: bool,
    }

    impl SGDOptions {
        pub fn new(lr: f32) -> SGDOptions {
            SGDOptions {
                lr,
                momentum: 0.0,
                weight_decay: 0.0,
                dampening: 0.0,
                nesterov: false,
            }
        }
        fn validate(&self) {
            assert!(
                self.dampening == 0.0 && !self.nesterov,
                "SGD dampening={} nesterov={}: NotImplemented in MoreLFlow SGD \
                 (heavy-ball only); refusing to silently ignore them",
                self.dampening,
                self.nesterov
            );
        }
    }

    /// Per-group overrides for SGD; `None` inherits the defaults.
    #[derive(Debug, Clone, Copy, Default, PartialEq)]
    pub struct SGDGroupOptions {
        pub lr: Option<f32>,
        pub momentum: Option<f32>,
        pub weight_decay: Option<f32>,
    }

    impl SGDGroupOptions {
        fn resolve(&self, defaults: &SGDOptions) -> SGDOptions {
            SGDOptions {
                lr: self.lr.unwrap_or(defaults.lr),
                momentum: self.momentum.unwrap_or(defaults.momentum),
                weight_decay: self.weight_decay.unwrap_or(defaults.weight_decay),
                dampening: defaults.dampening,
                nesterov: defaults.nesterov,
            }
        }
    }

    /// Single-group `SGD(params, **options)`.
    pub fn sgd(params: Vec<Parameter>, options: SGDOptions) -> SGD {
        assert!(!params.is_empty(), "optimizer got an empty parameter list");
        options.validate();
        SGD::new(params, options.lr, options.momentum, options.weight_decay)
    }

    /// SGD with torch-style parameter groups (one framework [`SGD`]
    /// per group; see [`GroupedAdamW`] for the rationale).
    pub struct GroupedSGD {
        optimizers: Vec<SGD>,
        group_options: Vec<SGDOptions>,
        group_params: Vec<Vec<Parameter>>,
    }

    pub fn sgd_param_groups(groups: Vec<SGDParamGroup>, defaults: SGDOptions) -> GroupedSGD {
        assert!(!groups.is_empty(), "optimizer got an empty parameter list");
        defaults.validate();
        let mut optimizers = Vec::new();
        let mut group_options = Vec::new();
        let mut group_params = Vec::new();
        for group in groups {
            let resolved = group.options.resolve(&defaults);
            group_params.push(group.params.clone());
            optimizers.push(SGD::new(
                group.params,
                resolved.lr,
                resolved.momentum,
                resolved.weight_decay,
            ));
            group_options.push(resolved);
        }
        GroupedSGD {
            optimizers,
            group_options,
            group_params,
        }
    }

    impl GroupedSGD {
        pub fn step(&mut self) {
            for opt in &mut self.optimizers {
                opt.step();
            }
        }
        pub fn zero_grad(&self) {
            for opt in &self.optimizers {
                opt.zero_grad();
            }
        }
        pub fn param_groups(&self) -> &[SGDOptions] {
            &self.group_options
        }
        pub fn group_params(&self, group: usize) -> &[Parameter] {
            &self.group_params[group]
        }
        pub fn num_groups(&self) -> usize {
            self.optimizers.len()
        }
        pub fn set_lr(&mut self, group: usize, lr: f32) {
            self.optimizers[group].set_lr(lr);
            self.group_options[group].lr = lr;
        }
        pub fn lrs(&self) -> Vec<f32> {
            self.group_options.iter().map(|o| o.lr).collect()
        }
    }

    /// `torch.nn.utils.clip_grad_value_(params, clip_value)`: clamp
    /// every grad element to `[-clip_value, clip_value]` in place.
    /// Host-path grad edit (explicit sync for ROCm grads).
    pub fn clip_grad_value_(params: &[Parameter], clip_value: f32) {
        assert!(
            clip_value > 0.0 && clip_value.is_finite(),
            "clip_grad_value_ clip_value {clip_value} must be positive finite"
        );
        for param in params {
            if let Some(grad) = param.tensor().grad() {
                grad.with_data_mut(|data| {
                    for v in data.iter_mut() {
                        *v = v.clamp(-clip_value, clip_value);
                    }
                });
            }
        }
    }

    /// Cosine-annealing LR at `epoch` (torch `CosineAnnealingLR`
    /// formula): `eta_min + 0.5*(base-eta_min)*(1+cos(pi*epoch/T_max))`.
    pub fn cosine_lr(base_lr: f32, epoch: usize, t_max: usize, eta_min: f32) -> f32 {
        assert!(t_max >= 1, "cosine_lr: t_max must be >= 1");
        eta_min
            + 0.5
                * (base_lr - eta_min)
                * (1.0 + (std::f32::consts::PI * epoch as f32 / t_max as f32).cos())
    }

    /// Step-decay LR at `epoch` (torch `StepLR`):
    /// `base * gamma^(epoch/step_size)`.
    pub fn step_lr(base_lr: f32, epoch: usize, step_size: usize, gamma: f32) -> f32 {
        assert!(step_size >= 1, "step_lr: step_size must be >= 1");
        base_lr * gamma.powi((epoch / step_size) as i32)
    }
}

// ---------------------------------------------------------------------------
// Tests (hand-computed expectations)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::torch::{FactoryOptions, TorchDType};
    use super::*;

    fn approx(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len(), "len {actual:?} vs {expected:?}");
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() <= 1e-5 + 1e-5 * e.abs(), "{a} != {e} in {actual:?}");
        }
    }

    fn leaf(data: &[f32], shape: &[usize]) -> Tensor {
        Tensor::from_slice(data, shape).requires_grad_(true)
    }

    #[test]
    fn factories_values_shapes_and_options() {
        let o = FactoryOptions::default();
        approx(&torch::arange_range(0.0, 1.0, 0.3).data(), &[0.0, 0.3, 0.6, 0.9]);
        approx(&torch::arange_range(5.0, 0.0, -2.0).data(), &[5.0, 3.0, 1.0]);
        approx(&torch::arange(4).data(), &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(torch::arange_range(0.0, 0.0, 1.0).shape(), [0]);
        approx(
            &torch::linspace(0.0, 1.0, 5).data(),
            &[0.0, 0.25, 0.5, 0.75, 1.0],
        );
        approx(&torch::linspace(2.0, 9.0, 1).data(), &[2.0]);
        assert_eq!(torch::linspace(0.0, 1.0, 0).shape(), [0]);
        approx(
            &torch::eye_with_options(2, Some(3), o).data(),
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        );
        approx(&torch::eye(2).data(), &[1.0, 0.0, 0.0, 1.0]);
        approx(&torch::full(&[2, 2], 3.5).data(), &[3.5; 4]);
        approx(&torch::empty(&[3]).data(), &[0.0; 3]); // documented zeros
        approx(&torch::tensor_1d(&[1.0, 2.0]).data(), &[1.0, 2.0]);
        let t2 = torch::tensor_2d(&[&[1.0, 2.0], &[3.0, 4.0]]);
        assert_eq!(t2.shape(), [2, 2]);
        approx(&t2.data(), &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(torch::scalar(7.0).shape(), [] as [usize; 0]);
        assert_eq!(torch::scalar(7.0).item(), 7.0);

        // dtype / requires_grad options.
        let bf = torch::zeros_with_options(&[2], o.dtype(DType::Bf16).requires_grad(true));
        assert_eq!(bf.dtype(), DType::Bf16);
        assert!(bf.requires_grad());
        let like = torch::ones_like(&bf);
        assert_eq!(like.dtype(), DType::Bf16);
        approx(&like.data(), &[1.0, 1.0]);

        // randint / randperm.
        let ints = torch::randint_with_options(3, 7, &[200], o.seed(5)).data();
        assert!(ints.iter().all(|v| *v >= 3.0 && *v < 7.0 && v.fract() == 0.0));
        let mut perm = torch::randperm_with_options(10, o.seed(5)).data();
        perm.sort_by(|a, b| a.partial_cmp(b).unwrap());
        approx(&perm, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    }

    #[test]
    fn manual_seed_reproducibility_and_dtype_device_errors() {
        let o = FactoryOptions::default();
        torch::manual_seed(42);
        let a = torch::randn(&[4]).data();
        torch::manual_seed(42);
        let b = torch::randn(&[4]).data();
        assert_eq!(a, b);
        torch::manual_seed(43);
        assert_ne!(a, torch::randn(&[4]).data());

        // Unsupported dtypes error explicitly, never downgrade.
        assert!(TorchDType::Float64.to_dtype().is_err());
        assert!(TorchDType::parse("int64").unwrap().to_dtype().is_err());
        assert!(o.dtype_named(TorchDType::Float64).is_err());
        assert_eq!(TorchDType::parse("bf16").unwrap(), TorchDType::BFloat16);
        assert!(TorchDType::parse("float128").is_err());

        assert_eq!(torch::parse_device("cpu").unwrap(), Device::Cpu);
        assert_eq!(torch::parse_device("rocm").unwrap(), Device::Rocm);
        assert_eq!(torch::parse_device("cuda:0").unwrap(), Device::Rocm);
        assert!(torch::parse_device("cuda:1").is_err());
        assert!(torch::parse_device("tpu").is_err());

        // Default dtype round-trip (restore after).
        torch::set_default_dtype(TorchDType::BFloat16).unwrap();
        assert_eq!(torch::zeros(&[1]).dtype(), DType::Bf16);
        torch::set_default_dtype(TorchDType::Float32).unwrap();
        assert!(torch::set_default_dtype(TorchDType::Float64).is_err());
    }

    #[cfg(not(feature = "rocm"))]
    #[test]
    #[should_panic(expected = "NotImplemented")]
    fn rocm_factory_without_feature_panics_not_silent_cpu() {
        let _ = torch::zeros_with_options(&[2], FactoryOptions::default().device(Device::Rocm));
    }

    #[test]
    fn dtype_promotion_and_broadcast_rules() {
        let o = FactoryOptions::default();
        let a = torch::tensor_1d_with_options(&[1.5], o.dtype(DType::Bf16));
        let b = torch::tensor_1d_with_options(&[2.25], o.dtype(DType::Bf16));
        let sum = torch::add(&a, &b);
        assert_eq!(sum.dtype(), DType::Bf16); // bf16+bf16 -> bf16 (torch)
        approx(&sum.data(), &[3.75]);
        let mixed = torch::add(&a, &torch::tensor_1d(&[1.0]));
        assert_eq!(mixed.dtype(), DType::F32); // bf16+f32 -> f32
        assert_eq!(torch::promote_types(DType::Bf16, DType::Bf16), DType::Bf16);
        assert_eq!(torch::promote_types(DType::Bf16, DType::F32), DType::F32);

        // Broadcasting: [2,1] + [3] -> [2,3], grad sums over broadcast.
        let x = leaf(&[1.0, 2.0], &[2, 1]);
        let y = leaf(&[10.0, 20.0, 30.0], &[3]);
        let out = torch::add(&x, &y);
        assert_eq!(out.shape(), [2, 3]);
        approx(&out.data(), &[11.0, 21.0, 31.0, 12.0, 22.0, 32.0]);
        out.sum_all().backward();
        approx(&x.grad().unwrap().data(), &[3.0, 3.0]);
        approx(&y.grad().unwrap().data(), &[2.0, 2.0, 2.0]);

        // 0-size broadcast rule: [0] + [1] -> [0] (torch), not [1].
        let empty = torch::add(&torch::zeros(&[0]), &torch::ones(&[1]));
        assert_eq!(empty.shape(), [0]);
    }

    #[test]
    #[should_panic(expected = "not broadcast-compatible")]
    fn broadcast_mismatch_panics() {
        let _ = torch::add(
            &Tensor::zeros(&[2]),
            &Tensor::zeros(&[3]),
        );
    }

    #[test]
    fn shape_ops_signed_dims_and_tiles() {
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        assert_eq!(x.view_signed(&[3, -1]).shape(), [3, 2]);
        assert_eq!(x.view_signed(&[-1]).shape(), [6]);
        assert_eq!(Tensor::zeros(&[0]).view_signed(&[0, 3]).shape(), [0, 3]);
        let p = x.permute_signed(&[-1, 0]);
        assert_eq!(p.shape(), [3, 2]);
        approx(&p.data(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_eq!(x.dim(), 2);
        assert_eq!(x.size(-1), 3);
        assert!(!x.is_cuda());

        let s = Tensor::from_slice(&[1.0, 2.0], &[1, 2, 1]);
        assert_eq!(s.squeeze_all().shape(), [2]);
        assert_eq!(s.squeeze_dim(1).shape(), [1, 2, 1]); // no-op, torch
        assert_eq!(s.squeeze_dim(0).shape(), [2, 1]);

        let f = Tensor::zeros(&[2, 3, 4]).flatten(1, -1);
        assert_eq!(f.shape(), [2, 12]);
        assert_eq!(Tensor::scalar(1.0).flatten(0, -1).shape(), [1]);

        let e = Tensor::from_slice(&[1.0, 2.0, 3.0], &[1, 3]).expand_signed(&[2, -1]);
        approx(&e.data(), &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
        let e2 = Tensor::from_slice(&[5.0], &[1]).expand_signed(&[2, 3]);
        approx(&e2.data(), &[5.0; 6]);

        let r = Tensor::from_slice(&[1.0, 2.0], &[2]).repeat(&[3]);
        approx(&r.data(), &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
        let r2 = Tensor::from_slice(&[1.0, 2.0], &[1, 2]).repeat(&[2, 1]);
        approx(&r2.data(), &[1.0, 2.0, 1.0, 2.0]);
        assert_eq!(Tensor::ones(&[3]).repeat(&[0]).shape(), [0]);

        let m = Tensor::ones(&[3, 3]);
        approx(
            &m.tril(0).data(),
            &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
        );
        approx(
            &m.triu(1).data(),
            &[0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn stack_cat_split_chunk() {
        let a = Tensor::from_slice(&[1.0, 2.0], &[2]);
        let b = Tensor::from_slice(&[3.0, 4.0], &[2]);
        let s0 = torch::stack(&[a.clone(), b.clone()], 0);
        assert_eq!(s0.shape(), [2, 2]);
        approx(&s0.data(), &[1.0, 2.0, 3.0, 4.0]);
        let s1 = torch::stack(&[a, b], 1);
        approx(&s1.data(), &[1.0, 3.0, 2.0, 4.0]);
        let s_neg = torch::stack(&[Tensor::ones(&[2]), Tensor::zeros(&[2])], -1);
        assert_eq!(s_neg.shape(), [2, 2]);

        let x = Tensor::from_slice(&[0.0, 1.0, 2.0, 3.0, 4.0], &[5]);
        let parts = torch::split_size(&x, 2, 0);
        assert_eq!(parts.len(), 3);
        approx(&parts[2].data(), &[4.0]);
        let parts = torch::split_sizes(&x, &[1, 4], 0);
        approx(&parts[1].data(), &[1.0, 2.0, 3.0, 4.0]);
        let chunks = torch::chunk(&x, 2, 0);
        assert_eq!(chunks[0].shape(), [3]);
        assert_eq!(chunks[1].shape(), [2]);
    }

    #[test]
    fn reductions_var_std_prod_extremes_topk() {
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[4]);
        approx(&[x.var_all(1.0).item()], &[1.6666667]);
        approx(&[x.var_all(0.0).item()], &[1.25]);
        approx(&[x.std_all(1.0).item()], &[1.2909944]);
        let m = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        approx(&m.sum_dims(&[0, 1], false).data(), &[21.0]);
        approx(&m.mean_dims(&[0, 1], false).data(), &[3.5]);
        assert_eq!(m.sum_dims(&[1], true).shape(), [2, 1]);
        approx(&m.var_dim(1, 0.0, false).data(), &[0.6666667, 0.6666667]);

        let p = leaf(&[2.0, 3.0, 4.0], &[3]);
        let prod = p.prod_dim(0, false);
        approx(&prod.data(), &[24.0]);
        prod.backward();
        approx(&p.grad().unwrap().data(), &[12.0, 8.0, 6.0]);

        let g = leaf(&[1.0, 5.0, 2.0, 4.0, 3.0, 6.0], &[2, 3]);
        let (values, indices) = g.max_dim(1, false);
        approx(&values.data(), &[5.0, 6.0]);
        approx(&indices.data(), &[1.0, 2.0]);
        values.sum_all().backward();
        approx(&g.grad().unwrap().data(), &[0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let (min_v, min_i) = g.min_dim(0, true);
        assert_eq!(min_v.shape(), [1, 3]);
        approx(&min_v.data(), &[1.0, 3.0, 2.0]);
        approx(&min_i.data(), &[0.0, 1.0, 0.0]);
        approx(&[g.max_all().item()], &[6.0]);
        approx(&[g.argmin_all().item()], &[0.0]);
        approx(&g.argmax_dim(-1, false).data(), &[1.0, 2.0]);

        let t = leaf(&[3.0, 1.0, 4.0, 1.0, 5.0], &[5]);
        let (values, indices) = t.topk(2, 0, true, true);
        approx(&values.data(), &[5.0, 4.0]);
        approx(&indices.data(), &[4.0, 2.0]);
        values.sum_all().backward();
        approx(&t.grad().unwrap().data(), &[0.0, 0.0, 1.0, 0.0, 1.0]);
        let (small, small_i) = t.topk(2, 0, false, true);
        approx(&small.data(), &[1.0, 1.0]);
        approx(&small_i.data(), &[1.0, 3.0]); // tie: lower index first
    }

    #[test]
    fn gather_scatter_index_select_masked_fill() {
        let x = leaf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let index = Tensor::from_slice(&[0.0, 2.0, 1.0, 0.0], &[2, 2]);
        let gathered = x.gather(1, &index);
        approx(&gathered.data(), &[1.0, 3.0, 5.0, 4.0]);
        gathered.sum_all().backward();
        approx(&x.grad().unwrap().data(), &[1.0, 0.0, 1.0, 1.0, 1.0, 0.0]);

        let base = leaf(&[0.0, 0.0, 0.0], &[1, 3]);
        let src = leaf(&[10.0, 30.0], &[1, 2]);
        let idx = Tensor::from_slice(&[0.0, 2.0], &[1, 2]);
        let scattered = base.scatter(1, &idx, &src);
        approx(&scattered.data(), &[10.0, 0.0, 30.0]);
        scattered.sum_all().backward();
        approx(&base.grad().unwrap().data(), &[0.0, 1.0, 0.0]);
        approx(&src.grad().unwrap().data(), &[1.0, 1.0]);

        let zeros = Tensor::zeros(&[3]);
        let dup_idx = Tensor::from_slice(&[1.0, 1.0], &[2]);
        let dup_src = Tensor::from_slice(&[2.0, 3.0], &[2]);
        approx(
            &zeros.scatter_add(0, &dup_idx, &dup_src).data(),
            &[0.0, 5.0, 0.0],
        );
        // Duplicate scatter: last write wins (documented).
        approx(&zeros.scatter(0, &dup_idx, &dup_src).data(), &[0.0, 3.0, 0.0]);
        approx(
            &zeros.scatter_fill(0, &Tensor::from_slice(&[2.0], &[1]), 9.0).data(),
            &[0.0, 0.0, 9.0],
        );

        let rows = leaf(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let selected = rows.index_select(0, &[1, 1, 0]);
        approx(&selected.data(), &[3.0, 4.0, 3.0, 4.0, 1.0, 2.0]);
        selected.sum_all().backward();
        approx(&rows.grad().unwrap().data(), &[1.0, 1.0, 2.0, 2.0]);
        assert_eq!(rows.index_select(1, &[]).shape(), [2, 0]);

        let y = leaf(&[1.0, f32::INFINITY, 3.0], &[3]);
        let mask = Tensor::from_slice(&[0.0, 1.0, 0.0], &[3]);
        let filled = y.masked_fill(&mask, -1.0);
        approx(&filled.data(), &[1.0, -1.0, 3.0]); // inf replaced, not nan
        filled.sum_all().backward();
        approx(&y.grad().unwrap().data(), &[1.0, 0.0, 1.0]);
    }

    #[test]
    fn elementwise_extras_and_comparisons() {
        let x = leaf(&[-2.0, 0.5, 3.0], &[3]);
        approx(&x.clamp_min(0.0).data(), &[0.0, 0.5, 3.0]);
        approx(&x.clamp_max(1.0).data(), &[-2.0, 0.5, 1.0]);
        approx(&torch::clamp(&x, Some(0.0), None).data(), &[0.0, 0.5, 3.0]);

        let base = leaf(&[2.0, 3.0], &[2]);
        let expo = leaf(&[3.0, 2.0], &[2]);
        let pow = base.pow_tensor(&expo);
        approx(&pow.data(), &[8.0, 9.0]);
        pow.sum_all().backward();
        approx(&base.grad().unwrap().data(), &[12.0, 6.0]);
        approx(
            &expo.grad().unwrap().data(),
            &[8.0 * 2.0f32.ln(), 9.0 * 3.0f32.ln()],
        );

        let cond = Tensor::from_slice(&[1.0, 0.0, 1.0], &[3]);
        let a = leaf(&[1.0, 2.0, 3.0], &[3]);
        let b = leaf(&[10.0, 20.0, 30.0], &[3]);
        let w = torch::where_(&cond, &a, &b);
        approx(&w.data(), &[1.0, 20.0, 3.0]);
        w.sum_all().backward();
        approx(&a.grad().unwrap().data(), &[1.0, 0.0, 1.0]);
        approx(&b.grad().unwrap().data(), &[0.0, 1.0, 0.0]);

        approx(&a.maximum(&b).data(), &[10.0, 20.0, 30.0]);
        approx(&a.minimum(&b).data(), &[1.0, 2.0, 3.0]);

        let c = Tensor::from_slice(&[1.0, 2.0, 3.0], &[3]);
        approx(&c.gt(&Tensor::scalar(1.5)).data(), &[0.0, 1.0, 1.0]);
        approx(&c.eq(&c).data(), &[1.0, 1.0, 1.0]);
        approx(&c.le(&Tensor::from_slice(&[1.0, 1.0, 9.0], &[3])).data(), &[1.0, 0.0, 1.0]);
        assert!(!c.gt(&c).requires_grad());

        approx(
            &Tensor::from_slice(&[-2.0, 0.0, 3.0], &[3]).sign().data(),
            &[-1.0, 0.0, 1.0],
        );
        approx(
            &Tensor::from_slice(&[0.5, 1.5, 2.5, 3.5, -2.5], &[5]).round().data(),
            &[0.0, 2.0, 2.0, 4.0, -2.0], // half to even
        );
        approx(&Tensor::from_slice(&[1.9, -1.1], &[2]).floor().data(), &[1.0, -2.0]);
        approx(&Tensor::from_slice(&[1.1, -1.9], &[2]).ceil().data(), &[2.0, -1.0]);
        approx(&Tensor::from_slice(&[8.0], &[1]).log2().data(), &[3.0]);
        approx(&Tensor::from_slice(&[100.0], &[1]).log10().data(), &[2.0]);
        approx(
            &Tensor::from_slice(&[f32::NAN, 1.0], &[2]).isnan().data(),
            &[1.0, 0.0],
        );
        approx(
            &Tensor::from_slice(&[f32::INFINITY, 1.0], &[2]).isinf().data(),
            &[1.0, 0.0],
        );
    }

    #[test]
    fn clone_copy_and_no_grad() {
        let x = leaf(&[1.0, 2.0], &[2]);
        let copy = x.clone_copy();
        nn::init::zeros_(&x);
        approx(&copy.data(), &[1.0, 2.0]); // independent storage
        copy.sum_all().backward();
        approx(&x.grad().unwrap().data(), &[1.0, 1.0]); // grad still flows

        let y = torch::no_grad(|| x.mul_scalar(2.0));
        assert!(!y.requires_grad());
        let z = torch::inference_mode(|| x.mul_scalar(2.0));
        assert!(!z.requires_grad());
        assert!(torch::is_grad_enabled());
    }

    #[test]
    fn functional_activations_and_losses() {
        let one = Tensor::from_slice(&[1.0], &[1]);
        approx(&F::gelu(&one).data(), &[0.8413447]);
        approx(&F::gelu_approximate(&one, F::GeluApproximate::Tanh).data(), &[0.8411920]);
        approx(
            &F::softmax(&Tensor::from_slice(&[1.0, 2.0, 3.0], &[3]), 0).data(),
            &[0.0900306, 0.2447285, 0.6652410],
        );

        // Cross-entropy: mean / sum / none / ignore / smoothing / 3-D.
        let logits = Tensor::from_slice(&[2.0, 0.0, 0.0, 2.0], &[2, 2]);
        let d = F::CrossEntropyOptions::default();
        approx(&[F::cross_entropy(&logits, &[0, 1]).item()], &[0.1269280]);
        approx(
            &[F::cross_entropy_with_options(
                &logits,
                &[0, 1],
                F::CrossEntropyOptions {
                    reduction: F::Reduction::Sum,
                    ..d
                },
            )
            .item()],
            &[0.2538560],
        );
        approx(
            &F::cross_entropy_with_options(
                &logits,
                &[0, -100],
                F::CrossEntropyOptions {
                    reduction: F::Reduction::None,
                    ..d
                },
            )
            .data(),
            &[0.1269280, 0.0],
        );
        approx(
            &[F::cross_entropy_with_options(&logits, &[0, -100], d).item()],
            &[0.1269280],
        );
        approx(
            &[F::cross_entropy_with_options(
                &logits,
                &[0, 1],
                F::CrossEntropyOptions {
                    label_smoothing: 0.1,
                    ..d
                },
            )
            .item()],
            &[0.2269280],
        );
        let logits3 = Tensor::from_slice(&[2.0, 0.0, 0.0, 2.0], &[1, 2, 2]);
        approx(&[F::cross_entropy_with_options(&logits3, &[0, 1], d).item()], &[0.1269280]);

        // CE gradient: softmax - one_hot, over N.
        let lg = leaf(&[2.0, 0.0], &[1, 2]);
        F::cross_entropy(&lg, &[0]).backward();
        let p0 = 2.0f32.exp() / (2.0f32.exp() + 1.0);
        approx(&lg.grad().unwrap().data(), &[p0 - 1.0, 1.0 - p0]);

        approx(
            &[F::mse_loss(
                &Tensor::from_slice(&[1.0, 3.0], &[2]),
                &Tensor::from_slice(&[1.0, 1.0], &[2]),
            )
            .item()],
            &[2.0],
        );
        let bce_x = leaf(&[0.0], &[1]);
        let bce = F::binary_cross_entropy_with_logits(
            &bce_x,
            &Tensor::from_slice(&[1.0], &[1]),
            F::Reduction::Mean,
        );
        approx(&[bce.item()], &[std::f32::consts::LN_2]);
        bce.backward();
        approx(&bce_x.grad().unwrap().data(), &[-0.5]);
    }

    #[test]
    fn functional_sdpa_variants() {
        let q = Tensor::from_slice(&[1.0, 0.0], &[1, 2]);
        let k = Tensor::from_slice(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let v = Tensor::from_slice(&[10.0, 0.0, 0.0, 20.0], &[2, 2]);
        // Default scale 1/sqrt(2): scores [0.7071, 0].
        let out = F::scaled_dot_product_attention(&q, &k, &v, false);
        let e = (1.0f32 / 2.0f32.sqrt()).exp();
        approx(&out.data(), &[10.0 * e / (e + 1.0), 20.0 / (e + 1.0)]);
        // Explicit scale=1: scores [1, 0] -> softmax [0.7311, 0.2689].
        let out = F::scaled_dot_product_attention_with_options(
            &q,
            &k,
            &v,
            F::SdpaOptions {
                scale: Some(1.0),
                ..Default::default()
            },
        );
        approx(&out.data(), &[7.3105858, 5.3788284]);
        // Bool mask blocks second key entirely.
        let out = F::scaled_dot_product_attention_with_options(
            &q,
            &k,
            &v,
            F::SdpaOptions {
                attn_mask: Some(Tensor::from_slice(&[1.0, 0.0], &[1, 2])),
                attn_mask_is_bool: true,
                ..Default::default()
            },
        );
        approx(&out.data(), &[10.0, 0.0]);
        // Causal, scale=1, q=k=I: row0 attends only key0.
        let ident = torch::eye(2);
        let out = F::scaled_dot_product_attention_with_options(
            &ident,
            &ident,
            &v,
            F::SdpaOptions {
                is_causal: true,
                scale: Some(1.0),
                ..Default::default()
            },
        );
        approx(&out.data(), &[10.0, 0.0, 2.6894142, 14.6211716]);
        // Grad flows to q in composed path.
        let qg = leaf(&[1.0, 0.0], &[1, 2]);
        F::scaled_dot_product_attention_with_options(
            &qg,
            &k,
            &v,
            F::SdpaOptions {
                scale: Some(1.0),
                ..Default::default()
            },
        )
        .sum_all()
        .backward();
        assert!(qg.grad().is_some());
    }

    #[test]
    fn functional_norms_embedding_pad_one_hot() {
        let x = Tensor::from_slice(&[1.0, 3.0], &[2]);
        approx(&F::layer_norm(&x, &[2], None, None, 0.0).data(), &[-1.0, 1.0]);
        let w = Tensor::from_slice(&[2.0, 2.0], &[2]);
        let b = Tensor::from_slice(&[1.0, -1.0], &[2]);
        approx(
            &F::layer_norm(&x, &[2], Some(&w), Some(&b), 0.0).data(),
            &[-1.0, 1.0],
        );
        let x2 = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        approx(
            &F::layer_norm(&x2, &[2, 2], None, None, 0.0).data(),
            &[-1.3416408, -0.4472136, 0.4472136, 1.3416408],
        );
        approx(
            &F::rms_norm_normalized(&Tensor::from_slice(&[3.0, 4.0], &[2]), &[2], None, 0.0).data(),
            &[0.8485281, 1.1313708],
        );
        let g = Tensor::from_slice(&[1.0, 3.0, 10.0, 20.0], &[1, 4]);
        approx(
            &F::group_norm(&g, 2, None, None, 0.0).data(),
            &[-1.0, 1.0, -1.0, 1.0],
        );
        approx(
            &F::normalize_with_options(&Tensor::from_slice(&[3.0, -1.0], &[2]), 1.0, 0, 1e-12).data(),
            &[0.75, -0.25],
        );

        // Embedding with padding_idx: row zeroed, no grad to that row.
        let weight = leaf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
        let ids = Tensor::from_slice(&[0.0, 2.0], &[2]);
        let out = F::embedding_with_padding(&ids, &weight, Some(0));
        approx(&out.data(), &[0.0, 0.0, 5.0, 6.0]);
        out.sum_all().backward();
        approx(&weight.grad().unwrap().data(), &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0]);

        let oh = F::one_hot(
            &Tensor::from_slice(&[0.0, 2.0], &[2]),
            3,
            FactoryOptions::default(),
        );
        approx(&oh.data(), &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);

        let padded = F::pad(&Tensor::from_slice(&[1.0, 2.0], &[2]), &[1, 2], 9.0);
        approx(&padded.data(), &[9.0, 1.0, 2.0, 9.0, 9.0]);
        let padded2 = F::pad(
            &Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]),
            &[0, 1, 1, 0],
            0.0,
        );
        assert_eq!(padded2.shape(), [3, 3]);
        approx(
            &padded2.data(),
            &[0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 3.0, 4.0, 0.0],
        );

        // Dropout: eval identity; train inverted scaling values.
        let ones = Tensor::ones(&[100]);
        approx(&F::dropout(&ones, 0.5, false, 1).data(), &ones.data());
        let dropped = F::dropout(&ones, 0.5, true, 1).data();
        assert!(dropped.iter().all(|v| *v == 0.0 || *v == 2.0));
        assert!(dropped.iter().any(|v| *v == 0.0));
    }

    #[test]
    fn nn_constructors_modules_and_names() {
        let o = nn::LayerOptions::default().seed(7);
        let lin = nn::linear(4, 3, true, o);
        assert_eq!(lin.weight.shape(), [3, 4]);
        let names: Vec<String> = lin.named_parameters().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, vec!["weight", "bias"]);
        let no_bias = nn::linear(4, 3, false, o);
        assert_eq!(no_bias.named_parameters().len(), 1);
        assert_eq!(lin.forward(&Tensor::ones(&[2, 4])).shape(), [2, 3]);

        let mut seq = nn::sequential(vec![
            Box::new(nn::linear(4, 4, true, o)),
            Box::new(nn::ReLU),
            Box::new(nn::linear(4, 2, false, o)),
        ]);
        let names: Vec<String> = seq.named_parameters().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, vec!["0.weight", "0.bias", "2.weight"]);
        seq.eval();
        seq.train();
        assert_eq!(seq.forward(&Tensor::ones(&[1, 4])).shape(), [1, 2]);

        let named = nn::named_sequential(vec![
            ("fc1".to_string(), Box::new(nn::linear(4, 4, true, o)) as Box<dyn Module>),
            ("act".to_string(), Box::new(nn::SiLU) as Box<dyn Module>),
        ]);
        let names: Vec<String> = named.named_parameters().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, vec!["fc1.weight", "fc1.bias"]);
        assert_eq!(named.names(), vec!["fc1", "act"]);

        let dict = nn::module_dict(vec![(
            "head".to_string(),
            Box::new(nn::linear(4, 2, true, o)) as Box<dyn Module>,
        )]);
        assert_eq!(dict.keys(), vec!["head"]);
        assert!(dict.get("head").is_some());
        let names: Vec<String> = dict.named_parameters().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, vec!["head.weight", "head.bias"]);

        // General norms.
        let ln = nn::layer_norm(vec![2], 0.0, true, o);
        approx(
            &ln.forward(&Tensor::from_slice(&[1.0, 3.0], &[2])).data(),
            &[-1.0, 1.0],
        );
        let ln_no_affine = nn::layer_norm(vec![2], 0.0, false, o);
        assert!(ln_no_affine.named_parameters().is_empty());
        let rn = nn::rms_norm(vec![2], Some(0.0), true, o);
        approx(
            &rn.forward(&Tensor::from_slice(&[3.0, 4.0], &[2])).data(),
            &[0.8485281, 1.1313708],
        );
        let gn = nn::group_norm(2, 4, 0.0, true, o);
        approx(
            &gn.forward(&Tensor::from_slice(&[1.0, 3.0, 10.0, 20.0], &[1, 4])).data(),
            &[-1.0, 1.0, -1.0, 1.0],
        );

        // Padded embedding module.
        let emb = nn::padded_embedding(3, 2, 0, o);
        approx(&emb.forward_ids(&[0]).data(), &[0.0, 0.0]);
        assert_eq!(emb.named_parameters()[0].0, "weight");

        // Dropout module train/eval.
        let mut drop = nn::dropout(0.5, Some(3));
        let ones = Tensor::ones(&[50]);
        drop.eval();
        approx(&drop.forward(&ones).data(), &ones.data());
        drop.train();
        let y = drop.forward(&ones).data();
        assert!(y.iter().all(|v| *v == 0.0 || *v == 2.0));

        // Flatten / Softmax modules.
        assert_eq!(
            nn::Flatten::default()
                .forward(&Tensor::zeros(&[2, 3, 4]))
                .shape(),
            [2, 12]
        );
        let sm = nn::Softmax { dim: -1 }.forward(&Tensor::zeros(&[2, 4]));
        approx(&sm.data(), &[0.25; 8]);
    }

    #[test]
    fn nn_init_bounds_and_values() {
        let t = Tensor::zeros(&[2, 4]);
        nn::init::constant_(&t, 3.0);
        approx(&t.data(), &[3.0; 8]);
        nn::init::ones_(&t);
        approx(&t.data(), &[1.0; 8]);
        nn::init::zeros_(&t);
        approx(&t.data(), &[0.0; 8]);
        nn::init::eye_(&t);
        approx(&t.data(), &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(nn::init::fan_in_out(&t), (4, 2));

        let big = Tensor::zeros(&[64, 64]);
        nn::init::xavier_uniform_(&big, 1.0, Some(1));
        let bound = (6.0f32 / 128.0).sqrt();
        assert!(big.data().iter().all(|v| v.abs() <= bound));
        nn::init::kaiming_uniform_(&big, 0.0, nn::init::FanMode::FanIn, Some(1));
        let bound = 2.0f32.sqrt() * (3.0f32 / 64.0).sqrt();
        assert!(big.data().iter().all(|v| v.abs() <= bound));
        nn::init::uniform_(&big, -1.0, 2.0, Some(1));
        assert!(big.data().iter().all(|v| *v >= -1.0 && *v <= 2.0));
        nn::init::normal_(&big, 5.0, 0.0, Some(1));
        approx(&big.data()[..4], &[5.0; 4]);
    }

    fn param_with_grad(value: f32, grad: f32) -> Parameter {
        let p = Parameter::new(Tensor::from_slice(&[value], &[1]));
        p.tensor().mul_scalar(grad).sum_all().backward();
        p
    }

    #[test]
    fn optim_param_groups() {
        // SGD groups with different lr overrides.
        let p1 = param_with_grad(1.0, 0.5);
        let p2 = param_with_grad(1.0, 0.5);
        let mut opt = optim::sgd_param_groups(
            vec![
                optim::ParamGroup::new(vec![p1.clone()], optim::SGDGroupOptions::default()),
                optim::ParamGroup::new(
                    vec![p2.clone()],
                    optim::SGDGroupOptions {
                        lr: Some(0.01),
                        ..Default::default()
                    },
                ),
            ],
            optim::SGDOptions::new(0.1),
        );
        assert_eq!(opt.lrs(), vec![0.1, 0.01]);
        opt.step();
        approx(&p1.tensor().data(), &[0.95]);
        approx(&p2.tensor().data(), &[0.995]);
        opt.set_lr(1, 0.02);
        assert_eq!(opt.lrs(), vec![0.1, 0.02]);
        assert_eq!(opt.num_groups(), 2);
        assert_eq!(opt.group_params(0).len(), 1);

        // AdamW groups: weight-decay vs no-decay at same lr.
        let p1 = param_with_grad(1.0, 0.5);
        let p2 = param_with_grad(1.0, 0.5);
        let mut opt = optim::adamw_param_groups(
            vec![
                optim::ParamGroup::new(
                    vec![p1.clone()],
                    optim::AdamWGroupOptions {
                        weight_decay: Some(0.0),
                        ..Default::default()
                    },
                ),
                optim::ParamGroup::new(
                    vec![p2.clone()],
                    optim::AdamWGroupOptions {
                        weight_decay: Some(0.1),
                        ..Default::default()
                    },
                ),
            ],
            optim::AdamWOptions {
                lr: 0.1,
                ..Default::default()
            },
        );
        opt.step();
        approx(&p1.tensor().data(), &[0.9]);
        approx(&p2.tensor().data(), &[0.89]);
        assert_eq!(opt.param_groups()[1].weight_decay, 0.1);
        opt.zero_grad();
        assert!(p1.grad().is_none());

        // Torch defaults.
        let d = optim::AdamWOptions::default();
        assert_eq!((d.lr, d.betas, d.eps, d.weight_decay), (1e-3, (0.9, 0.999), 1e-8, 1e-2));

        // clip_grad_value_ + LR schedule formulas.
        let p = param_with_grad(1.0, 5.0);
        optim::clip_grad_value_(&[p.clone()], 1.0);
        approx(&p.grad().unwrap().data(), &[1.0]);
        approx(&[optim::cosine_lr(0.1, 0, 10, 0.0)], &[0.1]);
        approx(&[optim::cosine_lr(0.1, 10, 10, 0.0)], &[0.0]);
        approx(&[optim::step_lr(0.1, 25, 10, 0.1)], &[0.001]);
    }

    #[test]
    #[should_panic(expected = "empty parameter list")]
    fn optim_empty_group_panics() {
        let _ = optim::ParamGroup::new(
            Vec::<Parameter>::new(),
            optim::SGDGroupOptions::default(),
        );
    }

    #[test]
    fn state_dict_strict_reporting() {
        let o = nn::LayerOptions::default().seed(11);
        let mut model = nn::sequential(vec![
            Box::new(nn::linear(4, 4, true, o)),
            Box::new(nn::RMSNorm::new(4, 1e-6)),
        ]);
        let state = state_dict(&model);
        let names: Vec<&str> = state.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, vec!["0.weight", "0.bias", "1.weight"]);

        // Strict round-trip.
        let mut other = nn::sequential(vec![
            Box::new(nn::linear(4, 4, true, nn::LayerOptions::default().seed(99))),
            Box::new(nn::RMSNorm::new(4, 1e-6)),
        ]);
        let report = load_state_dict(&mut other, &state, true).unwrap();
        assert!(report.is_ok());
        let x = Tensor::ones(&[1, 4]);
        approx(&model.forward(&x).data(), &other.forward(&x).data());

        // Missing + unexpected: strict error lists both, torch format.
        let mut partial = state[..2].to_vec();
        partial.push(("bogus".to_string(), Tensor::zeros(&[1])));
        let err = load_state_dict_named(&mut other, "Sequential", &partial, true).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("Error(s) in loading state_dict for Sequential"), "{msg}");
        assert!(msg.contains("Missing key(s) in state_dict: \"1.weight\""), "{msg}");
        assert!(msg.contains("Unexpected key(s) in state_dict: \"bogus\""), "{msg}");

        // Non-strict loads the subset and reports the rest.
        let report = load_state_dict(&mut other, &partial, false).unwrap();
        assert_eq!(report.missing_keys, vec!["1.weight"]);
        assert_eq!(report.unexpected_keys, vec!["bogus"]);

        // Shape mismatch errors even when non-strict, no mutation.
        let mut wrong = state.clone();
        wrong[0].1 = Tensor::zeros(&[3, 3]);
        let before = state_dict(&other)[0].1.data();
        assert!(load_state_dict(&mut other, &wrong, false).is_err());
        approx(&state_dict(&other)[0].1.data(), &before);

        // Duplicate keys error.
        let mut dup = state.clone();
        dup.push(state[0].clone());
        assert!(load_state_dict(&mut other, &dup, false).is_err());
        let _ = &mut model;
    }
}
