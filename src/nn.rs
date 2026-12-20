//! `torch.nn`-style modules: [`Parameter`], the [`Module`] trait, and the
//! built-in layers a transformer needs.
//!
//! Conventions:
//! - `named_parameters()` returns dotted names relative to the module
//!   (`"blocks.0.attn.weight"`); built-ins name their own params `"weight"` /
//!   `"bias"`, and composition prefixes via `named_parameters_prefixed`.
//! - [`Module::to`] moves every parameter to a device in place: the
//!   storage really migrates (host<->device `hipMemcpy`, accumulated
//!   grad included), and shared handles (optimizer-held clones) see
//!   the move. Moving to ROCm without the `rocm` feature panics
//!   `NotImplemented` — never a silent CPU stay; with the feature but
//!   no GPU it panics with the hipError_t code.
//! - `state_dict` / `load_state_dict` are the in-memory, parameter-only
//!   versions (no buffers in v1), with shape validation. A simple binary
//!   file format is provided by [`save_state_dict`] / [`load_state_dict_file`].
//! - `train()` / `eval()` recurse through [`Module::children`]; custom
//!   modules that hold submodules should override `children()` (and
//!   `set_training()` / `training()` if they have train/eval behavior).

use std::cell::Cell;

use crate::error::{Error, Result};
use crate::functional;
use crate::tensor::{Device, Tensor};

/// A trainable parameter: a [`Tensor`] with `requires_grad=true` by default.
/// Cloning shares storage.
#[derive(Clone, Debug)]
pub struct Parameter {
    tensor: Tensor,
}

impl Parameter {
    /// Wrap a tensor as a parameter, forcing `requires_grad=true`.
    pub fn new(tensor: Tensor) -> Parameter {
        tensor.set_requires_grad(true);
        Parameter { tensor }
    }

    /// Wrap without touching the `requires_grad` flag.
    pub fn from_tensor(tensor: Tensor) -> Parameter {
        Parameter { tensor }
    }

    pub fn tensor(&self) -> &Tensor {
        &self.tensor
    }

    pub fn shape(&self) -> &[usize] {
        self.tensor.shape()
    }

    pub fn device(&self) -> Device {
        self.tensor.device()
    }

    pub fn grad(&self) -> Option<Tensor> {
        self.tensor.grad()
    }

    pub fn zero_grad(&self) {
        self.tensor.zero_grad();
    }

    /// Move to `device` in place: storage (and accumulated grad)
    /// really migrates; all clones share the result.
    pub fn to(&self, device: Device) {
        self.tensor.set_device_inplace(device);
    }
}

fn join_name(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

/// A neural-network module. Implementors must provide `forward` and
/// `named_parameters`; everything else has a default.
///
/// Signature note: `named_parameters` takes no prefix (implementors return
/// names relative to themselves and prefix manually when composing, as the
/// built-in model code does); [`Module::named_parameters_prefixed`] adds a
/// prefix on top. `train`/`eval`/`to`/`load_state_dict` take `&mut self`.
pub trait Module {
    fn forward(&self, x: &Tensor) -> Tensor;

    /// All parameters with dotted names relative to this module.
    fn named_parameters(&self) -> Vec<(String, Parameter)>;

    /// `named_parameters` with every name prefixed by `prefix.`
    fn named_parameters_prefixed(&self, prefix: &str) -> Vec<(String, Parameter)> {
        self.named_parameters()
            .into_iter()
            .map(|(name, p)| (join_name(prefix, &name), p))
            .collect()
    }

    /// Direct child modules (shared), for inspection.
    fn children(&self) -> Vec<&dyn Module> {
        Vec::new()
    }

    /// Direct child modules (mutable), for `train()`/`eval()` recursion.
    /// Override when holding submodules.
    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        Vec::new()
    }

    /// Whether this module is in training mode (default: always true for
    /// modules with no train/eval distinction).
    fn training(&self) -> bool {
        true
    }

    /// Hook for modules with train/eval behavior (e.g. Dropout).
    fn set_training(&mut self, _training: bool) {}

    fn train(&mut self) {
        self.set_training(true);
        for child in self.children_mut() {
            child.train();
        }
    }

    fn eval(&mut self) {
        self.set_training(false);
        for child in self.children_mut() {
            child.eval();
        }
    }

    /// Parameters without names.
    fn parameters(&self) -> Vec<Parameter> {
        self.named_parameters()
            .into_iter()
            .map(|(_, p)| p)
            .collect()
    }

    /// Move all parameters to `device` in place (real storage
    /// migration per parameter). Panics `NotImplemented` for ROCm in
    /// a build without the `rocm` feature. Move before creating the
    /// optimizer / building a graph, as in PyTorch.
    fn to(&mut self, device: Device) {
        for (_, p) in self.named_parameters() {
            p.to(device);
        }
    }

    /// In-memory state dict: parameter name -> detached tensor copy
    /// (device-to-device copy for ROCm parameters; the copies stay on
    /// the parameter's device until `.to(Cpu)`/`.data()` downloads).
    fn state_dict(&self) -> Vec<(String, Tensor)> {
        self.named_parameters()
            .into_iter()
            .map(|(name, p)| (name, p.tensor().detach()))
            .collect()
    }

    /// Load parameters by name with shape validation. Every parameter must
    /// be present in `state`, and `state` must not contain unknown names;
    /// violations are `Err`, and nothing is mutated unless all checks pass.
    /// Values are written through the host path: for ROCm parameters
    /// each tensor is downloaded from the source if needed and
    /// uploaded into the parameter's device buffer.
    fn load_state_dict(&mut self, state: &[(String, Tensor)]) -> Result<()> {
        let params = self.named_parameters();
        // Validate everything before mutating anything.
        for (name, param) in &params {
            let Some((_, tensor)) = state.iter().find(|(n, _)| n == name) else {
                return Err(Error::InvalidArgument(format!(
                    "load_state_dict: missing parameter '{name}'"
                )));
            };
            if tensor.shape() != param.shape() {
                return Err(Error::InvalidArgument(format!(
                    "load_state_dict: '{name}' shape {:?} != parameter shape {:?}",
                    tensor.shape(),
                    param.shape()
                )));
            }
        }
        for (name, _) in state {
            if !params.iter().any(|(n, _)| n == name) {
                return Err(Error::InvalidArgument(format!(
                    "load_state_dict: unknown parameter '{name}'"
                )));
            }
        }
        for (name, param) in &params {
            let (_, tensor) = state.iter().find(|(n, _)| n == name).unwrap();
            let data = tensor.data();
            param.tensor().set_data_host(&data);
        }
        Ok(())
    }
}

/// `y = x @ W^T + b`. Weight init `randn * 0.02`, bias zero — matching the
/// MoreL PyTorch reference implementation.
pub struct Linear {
    pub weight: Parameter,
    pub bias: Option<Parameter>,
    pub in_features: usize,
    pub out_features: usize,
}

impl Linear {
    pub fn new(in_features: usize, out_features: usize, bias: bool, seed: u64) -> Linear {
        let weight = Tensor::randn(&[out_features, in_features], seed).mul_scalar(0.02);
        // mul_scalar records no history (input doesn't require grad) but
        // detach anyway so the parameter is a clean leaf.
        let weight = Parameter::new(weight.detach());
        let bias = if bias {
            Some(Parameter::new(Tensor::zeros(&[out_features])))
        } else {
            None
        };
        Linear {
            weight,
            bias,
            in_features,
            out_features,
        }
    }
}

impl Linear {
    /// bf16-autocast forward (f32 master weight, bf16 GEMM); see
    /// `functional::linear_bf16`.
    pub fn forward_bf16(&self, x: &Tensor) -> Tensor {
        functional::linear_bf16(
            x,
            self.weight.tensor(),
            self.bias.as_ref().map(|b| b.tensor()),
        )
    }
}

impl Linear {
    /// bf16-autocast forward with fused epilogue:
    /// `x @ W^T (+ residual) (+ bias)`; see
    /// `functional::linear_bf16_epilogue`.
    pub fn forward_bf16_epilogue(&self, x: &Tensor, residual: Option<&Tensor>) -> Tensor {
        functional::linear_bf16_epilogue(
            x,
            self.weight.tensor(),
            self.bias.as_ref().map(|b| b.tensor()),
            residual,
        )
    }
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> Tensor {
        functional::linear(x, self.weight.tensor(), self.bias.as_ref().map(|b| b.tensor()))
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = vec![("weight".to_string(), self.weight.clone())];
        if let Some(bias) = &self.bias {
            out.push(("bias".to_string(), bias.clone()));
        }
        out
    }
}

/// Token embedding table. `forward` takes a tensor whose *values* are token
/// ids (any shape) and returns `id_shape + [dim]`; [`Embedding::forward_ids`]
/// is the direct slice form returning `[ids.len(), dim]`.
/// Init `randn * 0.02`, matching the MoreL PyTorch reference.
pub struct Embedding {
    pub weight: Parameter,
    pub num_embeddings: usize,
    pub embedding_dim: usize,
}

impl Embedding {
    pub fn new(num_embeddings: usize, embedding_dim: usize, seed: u64) -> Embedding {
        let weight = Tensor::randn(&[num_embeddings, embedding_dim], seed).mul_scalar(0.02);
        Embedding {
            weight: Parameter::new(weight.detach()),
            num_embeddings,
            embedding_dim,
        }
    }

    pub fn forward_ids(&self, ids: &[usize]) -> Tensor {
        functional::embedding(self.weight.tensor(), ids)
    }
}

impl Module for Embedding {
    fn forward(&self, x: &Tensor) -> Tensor {
        // NOTE: ids are read on host; for a ROCm id tensor this
        // synchronizes and downloads it. Prefer forward_ids.
        let ids: Vec<usize> = x
            .data()
            .iter()
            .map(|v| {
                assert!(
                    *v >= 0.0 && v.fract() == 0.0,
                    "Embedding::forward: id value {v} is not a non-negative integer"
                );
                *v as usize
            })
            .collect();
        let mut shape = x.shape().to_vec();
        shape.push(self.embedding_dim);
        self.forward_ids(&ids).reshape(&shape)
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        vec![("weight".to_string(), self.weight.clone())]
    }
}

/// RMSNorm with learnable weight (init ones), over the last dim.
pub struct RMSNorm {
    pub weight: Parameter,
    pub dim: usize,
    pub eps: f32,
}

impl RMSNorm {
    pub fn new(dim: usize, eps: f32) -> RMSNorm {
        RMSNorm {
            weight: Parameter::new(Tensor::ones(&[dim])),
            dim,
            eps,
        }
    }
}

impl Module for RMSNorm {
    fn forward(&self, x: &Tensor) -> Tensor {
        functional::rms_norm(x, self.weight.tensor(), self.eps)
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        vec![("weight".to_string(), self.weight.clone())]
    }
}

/// LayerNorm over the last dim with learnable weight (ones) and bias
/// (zeros), composed from differentiable ops (runs on ROCm through
/// the composed reductions/elementwise kernels, backward included).
pub struct LayerNorm {
    pub weight: Parameter,
    pub bias: Parameter,
    pub dim: usize,
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(dim: usize, eps: f32) -> LayerNorm {
        LayerNorm {
            weight: Parameter::new(Tensor::ones(&[dim])),
            bias: Parameter::new(Tensor::zeros(&[dim])),
            dim,
            eps,
        }
    }
}

impl Module for LayerNorm {
    fn forward(&self, x: &Tensor) -> Tensor {
        let mean = x.mean(-1, true);
        let centered = x.sub(&mean);
        let var = centered.mul(&centered).mean(-1, true);
        let normed = centered.mul(&var.add_scalar(self.eps).rsqrt());
        normed.mul(self.weight.tensor()).add(self.bias.tensor())
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        vec![
            ("weight".to_string(), self.weight.clone()),
            ("bias".to_string(), self.bias.clone()),
        ]
    }
}

/// Dropout module: identity in eval mode, inverted-scaling mask in train
/// mode. Each train forward draws a fresh mask from an internal counter.
pub struct Dropout {
    pub p: f32,
    training: Cell<bool>,
    counter: Cell<u64>,
    seed: u64,
}

impl Dropout {
    pub fn new(p: f32, seed: u64) -> Dropout {
        assert!((0.0..1.0).contains(&p), "Dropout: p must be in [0, 1), got {p}");
        Dropout {
            p,
            training: Cell::new(true),
            counter: Cell::new(0),
            seed,
        }
    }
}

impl Module for Dropout {
    fn forward(&self, x: &Tensor) -> Tensor {
        let n = self.counter.get();
        self.counter.set(n + 1);
        functional::dropout(
            x,
            self.p,
            self.training.get(),
            self.seed.wrapping_add(n.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
        )
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        Vec::new()
    }

    fn training(&self) -> bool {
        self.training.get()
    }

    fn set_training(&mut self, training: bool) {
        self.training.set(training);
    }
}

/// A sequence of modules applied in order. Parameter names are indexed:
/// `"0.weight"`, `"1.bias"`, ...
pub struct Sequential {
    modules: Vec<Box<dyn Module>>,
}

impl Sequential {
    pub fn new(modules: Vec<Box<dyn Module>>) -> Sequential {
        Sequential { modules }
    }

    pub fn push(&mut self, module: Box<dyn Module>) {
        self.modules.push(module);
    }

    pub fn len(&self) -> usize {
        self.modules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }
}

impl Module for Sequential {
    fn forward(&self, x: &Tensor) -> Tensor {
        let mut out = x.clone();
        for module in &self.modules {
            out = module.forward(&out);
        }
        out
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = Vec::new();
        for (i, module) in self.modules.iter().enumerate() {
            out.extend(module.named_parameters_prefixed(&i.to_string()));
        }
        out
    }

    fn children(&self) -> Vec<&dyn Module> {
        self.modules.iter().map(|m| m.as_ref()).collect()
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        let mut out: Vec<&mut (dyn Module + '_)> = Vec::new();
        for m in self.modules.iter_mut() {
            out.push(m.as_mut());
        }
        out
    }
}

/// An ordered list of modules (PyTorch `ModuleList`): parameter collection
/// and indexing, no implied forward order. `forward` applies them
/// sequentially as a convenience — callers wanting PyTorch's exact
/// semantics should iterate and apply modules themselves.
pub struct ModuleList {
    modules: Vec<Box<dyn Module>>,
}

impl ModuleList {
    pub fn new(modules: Vec<Box<dyn Module>>) -> ModuleList {
        ModuleList { modules }
    }

    pub fn push(&mut self, module: Box<dyn Module>) {
        self.modules.push(module);
    }

    pub fn len(&self) -> usize {
        self.modules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    pub fn get(&self, index: usize) -> &dyn Module {
        self.modules[index].as_ref()
    }

    pub fn iter(&self) -> impl Iterator<Item = &dyn Module> {
        self.modules.iter().map(|m| m.as_ref())
    }
}

impl Module for ModuleList {
    fn forward(&self, x: &Tensor) -> Tensor {
        let mut out = x.clone();
        for module in &self.modules {
            out = module.forward(&out);
        }
        out
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = Vec::new();
        for (i, module) in self.modules.iter().enumerate() {
            out.extend(module.named_parameters_prefixed(&i.to_string()));
        }
        out
    }

    fn children(&self) -> Vec<&dyn Module> {
        self.modules.iter().map(|m| m.as_ref()).collect()
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        let mut out: Vec<&mut (dyn Module + '_)> = Vec::new();
        for m in self.modules.iter_mut() {
            out.push(m.as_mut());
        }
        out
    }
}

// ---- state-dict file serialization -----------------------------------------
//
// Simple self-describing binary format, little-endian:
//   magic "MFSD" + version u32 (=1)
//   count u32
//   per entry: name_len u32, name bytes, ndim u32, dims ndim*u64,
//              numel f32 values
// f32 storage only (the framework's storage dtype); dtype/device tags are
// not persisted — loaded tensors are CPU f32, `load_state_dict` copies the
// values into parameters wherever they live.

const STATE_MAGIC: &[u8; 4] = b"MFSD";
const STATE_VERSION: u32 = 1;

pub fn save_state_dict(path: &std::path::Path, state: &[(String, Tensor)]) -> Result<()> {
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(STATE_MAGIC);
    buf.extend_from_slice(&STATE_VERSION.to_le_bytes());
    buf.extend_from_slice(&(state.len() as u32).to_le_bytes());
    for (name, tensor) in state {
        buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&(tensor.ndim() as u32).to_le_bytes());
        for &d in tensor.shape() {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        for v in tensor.data() {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, buf)
        .map_err(|e| Error::Io(format!("save_state_dict {}: {e}", path.display())))
}

pub fn load_state_dict_file(path: &std::path::Path) -> Result<Vec<(String, Tensor)>> {
    let buf = std::fs::read(path)
        .map_err(|e| Error::Io(format!("load_state_dict_file {}: {e}", path.display())))?;
    let mut pos = 0usize;
    fn take<'a>(buf: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8]> {
        if *pos + n > buf.len() {
            return Err(Error::InvalidArgument(
                "load_state_dict_file: truncated file".into(),
            ));
        }
        let slice = &buf[*pos..*pos + n];
        *pos += n;
        Ok(slice)
    }
    if take(&buf, &mut pos, 4)? != STATE_MAGIC {
        return Err(Error::InvalidArgument(
            "load_state_dict_file: bad magic (not an MFSD file)".into(),
        ));
    }
    let version = u32::from_le_bytes(take(&buf, &mut pos, 4)?.try_into().unwrap());
    if version != STATE_VERSION {
        return Err(Error::InvalidArgument(format!(
            "load_state_dict_file: unsupported version {version}"
        )));
    }
    let count = u32::from_le_bytes(take(&buf, &mut pos, 4)?.try_into().unwrap()) as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let name_len = u32::from_le_bytes(take(&buf, &mut pos, 4)?.try_into().unwrap()) as usize;
        let name = String::from_utf8(take(&buf, &mut pos, name_len)?.to_vec()).map_err(|_| {
            Error::InvalidArgument("load_state_dict_file: name is not valid UTF-8".into())
        })?;
        let ndim = u32::from_le_bytes(take(&buf, &mut pos, 4)?.try_into().unwrap()) as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(u64::from_le_bytes(take(&buf, &mut pos, 8)?.try_into().unwrap()) as usize);
        }
        let numel: usize = shape.iter().product();
        let raw = take(&buf, &mut pos, numel * 4)?;
        let data: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        out.push((name, Tensor::from_slice(&data, &shape)));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameter_naming_and_collection() {
        let mut seq = Sequential::new(vec![
            Box::new(Linear::new(8, 16, true, 1)),
            Box::new(RMSNorm::new(16, 1e-6)),
            Box::new(Linear::new(16, 4, false, 2)),
        ]);
        let names: Vec<String> = seq
            .named_parameters()
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        assert_eq!(names, vec!["0.weight", "0.bias", "1.weight", "2.weight"]);
        assert_eq!(seq.parameters().len(), 4);
        let prefixed: Vec<String> = seq
            .named_parameters_prefixed("blocks.0")
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        assert_eq!(prefixed[0], "blocks.0.0.weight");
        // Forward through the sequence.
        let x = Tensor::randn(&[2, 8], 3);
        assert_eq!(seq.forward(&x).shape(), [2, 4]);
        // train/eval recurse without panicking; to(Cpu) is a no-op move.
        seq.eval();
        seq.train();
        seq.to(Device::Cpu);
    }

    #[test]
    fn linear_and_embedding_init() {
        let lin = Linear::new(64, 32, true, 7);
        assert_eq!(lin.weight.shape(), [32, 64]);
        assert!(lin.weight.tensor().requires_grad());
        // randn * 0.02: std near 0.02, certainly < 0.05.
        let data = lin.weight.tensor().data();
        let mean = data.iter().sum::<f32>() / data.len() as f32;
        let var = data.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / data.len() as f32;
        assert!(var.sqrt() > 0.01 && var.sqrt() < 0.03, "std {}", var.sqrt());
        assert!(lin.bias.as_ref().unwrap().tensor().data().iter().all(|v| *v == 0.0));
        // Same seed -> same init.
        let lin2 = Linear::new(64, 32, true, 7);
        assert_eq!(data, lin2.weight.tensor().data());

        let emb = Embedding::new(100, 16, 9);
        let out = emb.forward_ids(&[1, 2, 2]);
        assert_eq!(out.shape(), [3, 16]);
        let ids = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        assert_eq!(emb.forward(&ids).shape(), [2, 2, 16]);
    }

    #[test]
    fn state_dict_roundtrip_and_validation() {
        let mut a = Sequential::new(vec![
            Box::new(Linear::new(8, 8, true, 11)),
            Box::new(RMSNorm::new(8, 1e-6)),
        ]);
        let state = a.state_dict();
        let mut b = Sequential::new(vec![
            Box::new(Linear::new(8, 8, true, 99)),
            Box::new(RMSNorm::new(8, 1e-6)),
        ]);
        b.load_state_dict(&state).unwrap();
        let x = Tensor::randn(&[3, 8], 5);
        assert_eq!(a.forward(&x).data(), b.forward(&x).data());

        // Missing / unknown / wrong-shape are errors, no partial mutation.
        assert!(b.load_state_dict(&state[..1]).is_err());
        let mut extra = state.clone();
        extra.push(("nope".to_string(), Tensor::zeros(&[1])));
        assert!(b.load_state_dict(&extra).is_err());
        let mut wrong = state.clone();
        wrong[0].1 = Tensor::zeros(&[3, 3]);
        let before = b.state_dict()[0].1.data();
        assert!(b.load_state_dict(&wrong).is_err());
        assert_eq!(b.state_dict()[0].1.data(), before);
        let _ = &mut a;
    }

    #[test]
    fn state_dict_file_roundtrip() {
        let seq = Sequential::new(vec![Box::new(Linear::new(4, 4, true, 13))]);
        let state = seq.state_dict();
        let path = std::env::temp_dir().join("morel_flow_state_dict_test.mfsd");
        save_state_dict(&path, &state).unwrap();
        let loaded = load_state_dict_file(&path).unwrap();
        assert_eq!(loaded.len(), state.len());
        for ((n1, t1), (n2, t2)) in state.iter().zip(loaded.iter()) {
            assert_eq!(n1, n2);
            assert_eq!(t1.shape(), t2.shape());
            assert_eq!(t1.data(), t2.data());
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn dropout_train_eval() {
        let mut drop = Dropout::new(0.5, 17);
        let x = Tensor::ones(&[100]);
        drop.eval();
        assert!(!drop.training());
        assert_eq!(drop.forward(&x).data(), x.data());
        drop.train();
        assert!(drop.training());
        let y = drop.forward(&x).data();
        // Inverted scaling: kept entries are 2.0, dropped are 0.0.
        assert!(y.iter().all(|v| *v == 0.0 || *v == 2.0));
        assert!(y.iter().any(|v| *v == 0.0) && y.iter().any(|v| *v == 2.0));
    }

    #[test]
    fn module_list_indexing() {
        let list = ModuleList::new(vec![
            Box::new(Linear::new(4, 4, false, 19)),
            Box::new(Linear::new(4, 2, true, 20)),
        ]);
        assert_eq!(list.len(), 2);
        let names: Vec<String> = list
            .named_parameters()
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        assert_eq!(names, vec!["0.weight", "1.weight", "1.bias"]);
        assert_eq!(list.get(0).parameters().len(), 1);
    }
}
