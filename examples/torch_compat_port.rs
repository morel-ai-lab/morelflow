//! Porting a small PyTorch model to MoreLFlow through the
//! PyTorch-shaped compatibility layer (`docs/TORCH_COMPAT.md`).
//!
//! Run: `cargo run --release --example torch_compat_port`
//!
//! Two models are built and trained on a toy next-token pattern:
//!
//! 1. a small Transformer written the way the PyTorch original
//!    would be written (embedding + causal attention + SwiGLU MLP),
//!    using `torch_compat::{torch, nn, F, optim}`;
//! 2. a MoreL variant: the built-in `MoreLFlash` with the layer mix
//!    and decay gates changed through its config extension points
//!    (1-in-4 attention layers, `alpha_floor = 0.95`,
//!    `beta_scale = 0.90`).
//!
//! The Transformer weights are then round-tripped through
//! safetensors and loaded into a fresh model with strict
//! `load_state_dict` checking (a tampered state dict is shown to
//! be rejected without mutating the model, and a non-strict load
//! is shown reporting its missing key).
//!
//! CPU here is the local correctness stand-in; ROCm is the compute
//! platform. The same models move to the GPU PyTorch-style
//! (`model.to(Device::Rocm)` before creating the optimizer); that
//! move is shown as a `cfg(feature = "rocm")` helper so it
//! type-checks in a ROCm build, but it is not executed by this CPU
//! example and ROCm execution is verified on GPU separately.
//!
//! Comments marked `torch:` show the PyTorch line each block
//! corresponds to. The systematic differences (explicit seeds, ids
//! as slices, no integer dtype, strict-only loading, ...) are
//! listed in `docs/TORCH_COMPAT.md`; this example only uses the
//! agreed compatibility API plus existing public API.

use std::path::PathBuf;

// torch: import torch
// torch: import torch.nn as nn
// torch: import torch.nn.functional as F
// torch: import torch.optim as optim
use morel_flow::models::{MoreLFlash, MoreLFlashConfig};
use morel_flow::safetensors;
use morel_flow::torch_compat::{nn, optim, torch, F};

// Re-exported through the compatibility layer; these are the same
// types as `morel_flow::{tensor::Tensor, nn::Module, ...}`.
use nn::{Dropout, Embedding, Linear, Module, ModuleList, Parameter, RMSNorm};
use torch::Tensor;

const VOCAB: usize = 32;
const D: usize = 32;
const HEADS: usize = 4;
const LAYERS: usize = 2;
const FFN: usize = 64;
const MAX_LEN: usize = 16;

// ---------------------------------------------------------------------
// One Transformer block (pre-norm, causal attention, SwiGLU MLP).
//
// torch:
//   class Block(nn.Module):
//       def __init__(self, d, heads, ffn):
//           super().__init__()
//           self.attn_norm = nn.RMSNorm(d)
//           self.q_proj = nn.Linear(d, d, bias=False)
//           self.k_proj = nn.Linear(d, d, bias=False)
//           self.v_proj = nn.Linear(d, d, bias=False)
//           self.o_proj = nn.Linear(d, d, bias=False)
//           self.mlp_norm = nn.RMSNorm(d)
//           self.gate_proj = nn.Linear(d, ffn, bias=False)
//           self.up_proj = nn.Linear(d, ffn, bias=False)
//           self.down_proj = nn.Linear(ffn, d, bias=False)
//           self.drop = nn.Dropout(0.1)
// ---------------------------------------------------------------------

struct Block {
    attn_norm: RMSNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    mlp_norm: RMSNorm,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    drop: Dropout,
}

impl Block {
    fn new(seed: u64) -> Self {
        // Difference vs PyTorch: constructors take an explicit seed
        // (there is no global RNG to `torch.manual_seed`), and
        // Linear/Embedding init is `randn * 0.02`, not PyTorch's
        // kaiming-uniform. See docs/TORCH_COMPAT.md.
        Block {
            attn_norm: RMSNorm::new(D, 1e-5),
            q_proj: Linear::new(D, D, false, seed),
            k_proj: Linear::new(D, D, false, seed + 1),
            v_proj: Linear::new(D, D, false, seed + 2),
            o_proj: Linear::new(D, D, false, seed + 3),
            mlp_norm: RMSNorm::new(D, 1e-5),
            gate_proj: Linear::new(D, FFN, false, seed + 4),
            up_proj: Linear::new(D, FFN, false, seed + 5),
            down_proj: Linear::new(FFN, D, false, seed + 6),
            drop: Dropout::new(0.1, seed + 7),
        }
    }
}

impl Module for Block {
    // torch: def forward(self, x):            # x: [B, T, D]
    fn forward(&self, x: &Tensor) -> Tensor {
        let (batch, seq) = (x.shape()[0], x.shape()[1]);
        let dh = D / HEADS;

        // torch: h = self.attn_norm(x)
        let h = self.attn_norm.forward(x);
        // torch: q = self.q_proj(h).view(B, T, H, dh).transpose(1, 2)
        // (permute materializes a copy here; PyTorch returns a view)
        let split_heads = |t: Tensor| {
            t.reshape(&[batch, seq, HEADS, dh]).permute(&[0, 2, 1, 3])
        };
        let q = split_heads(self.q_proj.forward(&h));
        let k = split_heads(self.k_proj.forward(&h));
        let v = split_heads(self.v_proj.forward(&h));
        // torch: attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        let attn = F::scaled_dot_product_attention(&q, &k, &v, true);
        // torch: attn = attn.transpose(1, 2).reshape(B, T, D)
        let attn = attn
            .permute(&[0, 2, 1, 3])
            .reshape(&[batch, seq, D]);
        // torch: x = x + self.drop(self.o_proj(attn))
        let x = x.add(&self.drop.forward(&self.o_proj.forward(&attn)));

        // torch: h = self.mlp_norm(x)
        // torch: x = x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        let h = self.mlp_norm.forward(&x);
        let hidden = self
            .gate_proj
            .forward(&h)
            .silu_mul(&self.up_proj.forward(&h));
        x.add(&self.down_proj.forward(&hidden))
    }

    // PyTorch collects parameters automatically from attribute
    // assignment; in Rust the module lists them explicitly, and the
    // names chosen here are the state_dict / safetensors keys.
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = self.attn_norm.named_parameters_prefixed("attn_norm");
        out.extend(self.q_proj.named_parameters_prefixed("q_proj"));
        out.extend(self.k_proj.named_parameters_prefixed("k_proj"));
        out.extend(self.v_proj.named_parameters_prefixed("v_proj"));
        out.extend(self.o_proj.named_parameters_prefixed("o_proj"));
        out.extend(self.mlp_norm.named_parameters_prefixed("mlp_norm"));
        out.extend(self.gate_proj.named_parameters_prefixed("gate_proj"));
        out.extend(self.up_proj.named_parameters_prefixed("up_proj"));
        out.extend(self.down_proj.named_parameters_prefixed("down_proj"));
        out
    }

    fn children(&self) -> Vec<&dyn Module> {
        vec![
            &self.attn_norm as &dyn Module,
            &self.q_proj as &dyn Module,
            &self.k_proj as &dyn Module,
            &self.v_proj as &dyn Module,
            &self.o_proj as &dyn Module,
            &self.mlp_norm as &dyn Module,
            &self.gate_proj as &dyn Module,
            &self.up_proj as &dyn Module,
            &self.down_proj as &dyn Module,
            &self.drop as &dyn Module,
        ]
    }

    // children_mut is what makes model.train() / model.eval()
    // recurse into Dropout, as in PyTorch.
    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        vec![
            &mut self.attn_norm as &mut dyn Module,
            &mut self.q_proj as &mut dyn Module,
            &mut self.k_proj as &mut dyn Module,
            &mut self.v_proj as &mut dyn Module,
            &mut self.o_proj as &mut dyn Module,
            &mut self.mlp_norm as &mut dyn Module,
            &mut self.gate_proj as &mut dyn Module,
            &mut self.up_proj as &mut dyn Module,
            &mut self.down_proj as &mut dyn Module,
            &mut self.drop as &mut dyn Module,
        ]
    }
}

// ---------------------------------------------------------------------
// The tiny Transformer LM.
//
// torch:
//   class TinyTransformer(nn.Module):
//       def __init__(self):
//           super().__init__()
//           self.tok_emb = nn.Embedding(VOCAB, D)
//           self.pos_emb = nn.Embedding(MAX_LEN, D)
//           self.blocks = nn.ModuleList(Block(...) for _ in range(LAYERS))
//           self.final_norm = nn.RMSNorm(D)
//           self.lm_head = nn.Linear(D, VOCAB, bias=False)
// ---------------------------------------------------------------------

struct TinyTransformer {
    tok_emb: Embedding,
    pos_emb: Embedding,
    blocks: ModuleList,
    final_norm: RMSNorm,
    lm_head: Linear,
}

impl TinyTransformer {
    fn new(seed: u64) -> Self {
        TinyTransformer {
            tok_emb: Embedding::new(VOCAB, D, seed),
            pos_emb: Embedding::new(MAX_LEN, D, seed + 1),
            blocks: ModuleList::new(
                (0..LAYERS)
                    .map(|i| {
                        Box::new(Block::new(seed + 10 + (i as u64) * 10))
                            as Box<dyn Module>
                    })
                    .collect(),
            ),
            final_norm: RMSNorm::new(D, 1e-5),
            lm_head: Linear::new(D, VOCAB, false, seed + 100),
        }
    }

    // torch: logits = model(ids)              # ids: [B, T] long tensor
    // Difference: there is no integer dtype, so ids travel as an
    // f32 tensor whose values are token ids (Embedding::forward
    // reads them on host), or as a &[usize] slice via forward_ids.
    fn forward_ids(&self, ids: &[usize], batch: usize, seq: usize) -> Tensor {
        assert_eq!(ids.len(), batch * seq);
        assert!(seq <= MAX_LEN, "seq {seq} exceeds MAX_LEN {MAX_LEN}");
        // torch: x = self.tok_emb(ids) + self.pos_emb(torch.arange(T))
        let positions: Vec<usize> = (0..seq).collect();
        let tok = self.tok_emb.forward_ids(ids).reshape(&[batch, seq, D]);
        let pos = self.pos_emb.forward_ids(&positions); // [T, D], broadcasts
        let mut x = tok.add(&pos);
        // torch: for block in self.blocks: x = block(x)
        for block in self.blocks.iter() {
            x = block.forward(&x);
        }
        // torch: return self.lm_head(self.final_norm(x))
        self.lm_head.forward(&self.final_norm.forward(&x))
    }

    fn forward_with_loss(
        &self,
        ids: &[usize],
        targets: &[usize],
        batch: usize,
        seq: usize,
    ) -> (Tensor, Tensor) {
        let logits = self.forward_ids(ids, batch, seq);
        // torch: loss = F.cross_entropy(logits.view(-1, VOCAB), targets.view(-1))
        // Difference: targets are a &[usize] slice, not a tensor,
        // and the reduction is always the mean over rows.
        let loss = F::cross_entropy(&logits.reshape(&[batch * seq, VOCAB]), targets);
        (logits, loss)
    }
}

impl Module for TinyTransformer {
    /// Token ids `[B, T]` (values in an f32 tensor) -> logits
    /// `[B, T, VOCAB]`. Prefer `forward_ids` with a slice; this
    /// form exists so the model composes as a `Module`.
    fn forward(&self, x: &Tensor) -> Tensor {
        let (batch, seq) = (x.shape()[0], x.shape()[1]);
        let ids: Vec<usize> = x.data().iter().map(|v| *v as usize).collect();
        self.forward_ids(&ids, batch, seq)
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = self.tok_emb.named_parameters_prefixed("tok_emb");
        out.extend(self.pos_emb.named_parameters_prefixed("pos_emb"));
        out.extend(self.blocks.named_parameters_prefixed("blocks"));
        out.extend(self.final_norm.named_parameters_prefixed("final_norm"));
        out.extend(self.lm_head.named_parameters_prefixed("lm_head"));
        out
    }

    fn children(&self) -> Vec<&dyn Module> {
        vec![
            &self.tok_emb as &dyn Module,
            &self.pos_emb as &dyn Module,
            &self.blocks as &dyn Module,
            &self.final_norm as &dyn Module,
            &self.lm_head as &dyn Module,
        ]
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        vec![
            &mut self.tok_emb as &mut dyn Module,
            &mut self.pos_emb as &mut dyn Module,
            &mut self.blocks as &mut dyn Module,
            &mut self.final_norm as &mut dyn Module,
            &mut self.lm_head as &mut dyn Module,
        ]
    }
}

/// ROCm move, type-checked only in a `--features rocm` build; not
/// run by this CPU example (GPU verification happens separately).
/// torch: model.to("cuda")   # PyTorch-ROCm spells the device "cuda"
#[cfg(feature = "rocm")]
#[allow(dead_code)]
fn move_to_rocm(model: &mut TinyTransformer) {
    model.to(torch::Device::Rocm);
}

/// Train for `steps` optimizer steps; each step is exactly the
/// PyTorch loop body:
///
/// torch:
///   opt.zero_grad()
///   loss = model(ids, targets)
///   loss.backward()
///   torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
///   opt.step()
fn train_steps<LossFn: FnMut() -> Tensor>(
    label: &str,
    params: Vec<Parameter>,
    mut loss_fn: LossFn,
    steps: usize,
) {
    // torch: opt = optim.AdamW(model.parameters(), lr=0.01,
    //                          betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    // Difference: every hyperparameter is positional and explicit;
    // there are no param groups (per-parameter weight decay exists
    // as AdamW::new_with_weight_decays).
    let mut opt = optim::AdamW::new(params, 0.01, (0.9, 0.999), 1e-8, 0.0);
    for step in 0..steps {
        opt.zero_grad();
        let loss = loss_fn();
        let value = loss.item();
        loss.backward();
        let grad_norm = optim::clip_grad_norm_(opt.params(), 1.0);
        opt.step();
        if step % 10 == 0 || step + 1 == steps {
            println!("{label} step {step:3}  loss {value:.4}  grad_norm {grad_norm:.4}");
        }
    }
}

fn main() {
    // torch: device = torch.device("cpu")
    let device = torch::parse_device("cpu").expect("cpu device");
    // torch: torch.manual_seed(42); x = torch.zeros(2, 3); y = torch.randn(2, 3)
    // Difference: the seed stream is reproducible but not
    // bit-compatible with PyTorch's RNG.
    torch::manual_seed(42);
    let zeros = torch::zeros(&[2, 3]);
    let noise = torch::randn(&[2, 3]);
    assert_eq!(zeros.shape(), [2, 3]);
    assert_eq!(noise.shape(), [2, 3]);

    // Toy data: a repeating 8-token pattern, rows phase-shifted;
    // targets are the next token in the pattern.
    let pattern = [3usize, 5, 7, 11, 13, 17, 19, 23];
    let (batch, seq) = (4usize, 8usize);
    let mut ids = Vec::new();
    let mut targets = Vec::new();
    for row in 0..batch {
        for t in 0..seq {
            ids.push(pattern[(row + t) % pattern.len()]);
            targets.push(pattern[(row + t + 1) % pattern.len()]);
        }
    }

    // -----------------------------------------------------------------
    // 1) The ported Transformer.
    // -----------------------------------------------------------------
    let mut model = TinyTransformer::new(42);
    // torch: model.to(device); model.train()
    // Move before creating the optimizer, as in PyTorch.
    model.to(device);
    model.train();
    let n_params: usize = model
        .named_parameters()
        .iter()
        .map(|(_, p)| p.tensor().numel())
        .sum();
    println!("TinyTransformer: {n_params} parameters, training on CPU (local test)");

    // torch: model.eval()
    // torch: with torch.no_grad(): loss_before = model(ids, targets).item()
    model.eval();
    let loss_before = torch::no_grad(|| {
        model.forward_with_loss(&ids, &targets, batch, seq).1.item()
    });
    model.train();
    train_steps(
        "transformer",
        model.parameters(),
        || model.forward_with_loss(&ids, &targets, batch, seq).1,
        60,
    );
    model.eval();
    let loss_after = torch::no_grad(|| {
        model.forward_with_loss(&ids, &targets, batch, seq).1.item()
    });
    println!("transformer eval loss {loss_before:.4} -> {loss_after:.4}");
    assert!(
        loss_after < loss_before,
        "expected loss to decrease on the toy pattern"
    );

    // -----------------------------------------------------------------
    // 2) safetensors round-trip with strict load_state_dict.
    //
    // torch:
    //   from safetensors.torch import save_file, load_file
    //   save_file(model.state_dict(), "model.safetensors")
    //   fresh.load_state_dict(load_file("model.safetensors"))  # strict=True
    // -----------------------------------------------------------------
    let path: PathBuf =
        std::env::temp_dir().join("morel_flow_torch_compat_port.safetensors");
    // (Rust names are save_safetensors/load_safetensors; the
    // metadata argument is the __metadata__ string map, empty here.)
    safetensors::save_safetensors(&path, &model.state_dict(), &[])
        .expect("save safetensors");
    let loaded = safetensors::load_safetensors(&path).expect("load safetensors");
    println!(
        "safetensors: saved {} tensors to {}",
        loaded.len(),
        path.display()
    );

    // A fresh model with different init must reproduce the trained
    // model's logits exactly after the strict load.
    let mut fresh = TinyTransformer::new(999);
    fresh.eval();
    // torch: fresh.load_state_dict(state, strict=True)
    // The compat loader reports *all* missing/unexpected keys at
    // once (torch-style) and rejects duplicate keys; the native
    // Module::load_state_dict is strict-only, first-error.
    morel_flow::torch_compat::load_state_dict(&mut fresh, &loaded, true)
        .expect("strict load of a matching state dict");
    let logits_trained = torch::no_grad(|| model.forward_ids(&ids, batch, seq));
    let logits_fresh = torch::no_grad(|| fresh.forward_ids(&ids, batch, seq));
    assert_eq!(logits_trained.data(), logits_fresh.data());
    println!("safetensors strict load: fresh model logits match the trained model");

    // Strict means strict: an unknown key is an error, a missing
    // key is an error, and neither failure mutates the model
    // (validation happens before any write). There is no
    // strict=False; see docs/TORCH_COMPAT.md.
    let mut tampered = loaded.clone();
    tampered.push(("bogus.weight".to_string(), torch::zeros(&[1])));
    match morel_flow::torch_compat::load_state_dict(&mut fresh, &tampered, true) {
        Ok(_) => panic!("strict load accepted an unknown parameter"),
        Err(e) => println!("strict load rejected unknown key: {e}"),
    }
    match morel_flow::torch_compat::load_state_dict(
        &mut fresh,
        &loaded[..loaded.len() - 1],
        true,
    ) {
        Ok(_) => panic!("strict load accepted a missing parameter"),
        Err(e) => println!("strict load rejected missing key: {e}"),
    }
    // strict=False loads what matches and reports the rest
    // (torch's _IncompatibleKeys), instead of erroring.
    let report = morel_flow::torch_compat::load_state_dict(
        &mut fresh,
        &loaded[..loaded.len() - 1],
        false,
    )
    .expect("non-strict load");
    println!("non-strict load report: {report}");
    let logits_after_rejects =
        torch::no_grad(|| fresh.forward_ids(&ids, batch, seq));
    assert_eq!(logits_trained.data(), logits_after_rejects.data());
    println!("rejected loads left the model unchanged");
    std::fs::remove_file(&path).ok();

    // -----------------------------------------------------------------
    // 3) A MoreL variant: built-in MoreLFlash, config-changed.
    //    Baseline decayaf is hybrid2 (every 2nd layer attention),
    //    alpha_floor 0.9, beta_scale 0.95; this variant hypothesis
    //    is 1-in-4 attention, slower decay, gentler writes. Toy
    //    task only -- whichever way the loss lands is the result.
    // -----------------------------------------------------------------
    let variant_config = MoreLFlashConfig {
        layers: 4,
        transformer_every: 4,
        alpha_floor: 0.95,
        beta_scale: 0.90,
        ..MoreLFlashConfig::tiny()
    };
    let mut variant = MoreLFlash::new(variant_config);
    variant.train();
    println!(
        "MoreL variant (1-in-4 attention, alpha_floor 0.95, beta_scale 0.90): \
         {} parameters",
        variant.num_params()
    );
    // tiny() has vocab 64; seq 8 is divisible by chunk 4.
    let (vbatch, vseq) = (2usize, 8usize);
    let vpattern = [3usize, 11, 7, 29, 13, 41, 19, 53];
    let mut vids = Vec::new();
    let mut vtargets = Vec::new();
    for row in 0..vbatch {
        for t in 0..vseq {
            vids.push(vpattern[(row * 3 + t) % vpattern.len()]);
            vtargets.push(vpattern[(row * 3 + t + 1) % vpattern.len()]);
        }
    }
    variant.eval();
    let v_before = torch::no_grad(|| {
        variant.forward_with_loss(&vids, &vtargets, vbatch, vseq).1.item()
    });
    variant.train();
    train_steps(
        "morel-variant",
        variant.parameters(),
        || variant.forward_with_loss(&vids, &vtargets, vbatch, vseq).1,
        40,
    );
    variant.eval();
    let v_after = torch::no_grad(|| {
        variant.forward_with_loss(&vids, &vtargets, vbatch, vseq).1.item()
    });
    println!("morel-variant eval loss {v_before:.4} -> {v_after:.4}");
    assert!(
        v_after < v_before,
        "expected MoreL variant loss to decrease on the toy pattern"
    );
    println!("(toy-task losses only; scale/seed/data decide the real answer)");
}
