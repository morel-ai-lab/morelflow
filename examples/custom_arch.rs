//! Custom architecture from scratch: your own Block + Module
//! composition, trained a few steps on CPU.
//!
//! Run: `cargo run --example custom_arch`
//!
//! This is the "write your own model" path: define a block out of
//! `nn` pieces, implement `Module` (forward + named_parameters; the
//! rest delegates), stack blocks behind an embedding and a head,
//! and train with AdamW. Nothing here is MoreL-specific.
//!
//! ROCm is the compute platform; CPU here is only the local test
//! stand-in. The same model moves to the GPU PyTorch-style:
//!
//! ```ignore
//! model.to(Device::Rocm);
//! let (logits, loss) = model.forward_with_loss(&ids, &targets, batch, seq);
//! ```
//!
//! That move is shown as a `cfg(feature = "rocm")` helper below so
//! it type-checks in a ROCm build; it is not executed by this CPU
//! example, and ROCm execution is verified on GPU separately
//! (ops without a hand-written HIP kernel yet panic
//! `NotImplemented` rather than silently falling back to CPU).

use morel_flow::functional;
use morel_flow::nn::{Embedding, Linear, Module, Parameter, RMSNorm};
use morel_flow::optim::AdamW;
use morel_flow::tensor::{Device, Tensor};

// ---------------------------------------------------------------------
// A custom block: pre-norm gated MLP residual.
//   h = RMSNorm(x);  y = x + sigmoid(Wg h) * Wdown(silu(Wup h))
// ---------------------------------------------------------------------

struct GatedMlpBlock {
    norm: RMSNorm,
    up: Linear,
    down: Linear,
    gate: Linear,
}

impl GatedMlpBlock {
    fn new(d: usize, hidden: usize, seed: u64) -> Self {
        GatedMlpBlock {
            norm: RMSNorm::new(d, 1e-5),
            up: Linear::new(d, hidden, false, seed),
            down: Linear::new(hidden, d, false, seed + 1),
            gate: Linear::new(d, 1, false, seed + 2),
        }
    }
}

impl Module for GatedMlpBlock {
    fn forward(&self, x: &Tensor) -> Tensor {
        let h = self.norm.forward(x);
        let hidden = self.up.forward(&h).silu();
        let gate = self.gate.forward(&h).sigmoid(); // [B,T,1]
        x.add(&gate.mul(&self.down.forward(&hidden)))
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = self.norm.named_parameters_prefixed("norm");
        out.extend(self.up.named_parameters_prefixed("up"));
        out.extend(self.down.named_parameters_prefixed("down"));
        out.extend(self.gate.named_parameters_prefixed("gate"));
        out
    }

    fn children(&self) -> Vec<&dyn Module> {
        vec![
            &self.norm as &dyn Module,
            &self.up as &dyn Module,
            &self.down as &dyn Module,
            &self.gate as &dyn Module,
        ]
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        vec![
            &mut self.norm as &mut dyn Module,
            &mut self.up as &mut dyn Module,
            &mut self.down as &mut dyn Module,
            &mut self.gate as &mut dyn Module,
        ]
    }
}

// ---------------------------------------------------------------------
// A tiny LM composed from the custom block.
// ---------------------------------------------------------------------

struct TinyLm {
    vocab: usize,
    d: usize,
    emb: Embedding,
    blocks: Vec<GatedMlpBlock>,
    norm: RMSNorm,
    head: Linear,
}

impl TinyLm {
    fn new(vocab: usize, d: usize, hidden: usize, layers: usize, seed: u64) -> Self {
        TinyLm {
            vocab,
            d,
            emb: Embedding::new(vocab, d, seed),
            blocks: (0..layers)
                .map(|i| GatedMlpBlock::new(d, hidden, seed + 10 + (i as u64) * 10))
                .collect(),
            norm: RMSNorm::new(d, 1e-5),
            head: Linear::new(d, vocab, false, seed + 100),
        }
    }

    fn forward_ids(&self, ids: &[usize], batch: usize, seq: usize) -> Tensor {
        assert_eq!(ids.len(), batch * seq);
        let mut x = self.emb.forward_ids(ids).reshape(&[batch, seq, self.d]);
        for b in &self.blocks {
            x = b.forward(&x);
        }
        self.head.forward(&self.norm.forward(&x))
    }

    fn forward_with_loss(
        &self,
        ids: &[usize],
        targets: &[usize],
        batch: usize,
        seq: usize,
    ) -> (Tensor, Tensor) {
        let logits = self.forward_ids(ids, batch, seq);
        let loss = functional::cross_entropy(&logits.reshape(&[batch * seq, self.vocab]), targets);
        (logits, loss)
    }
}

impl Module for TinyLm {
    /// Embeddings `[B,T,D]` -> logits `[B,T,vocab]`.
    fn forward(&self, x: &Tensor) -> Tensor {
        let mut h = x.clone();
        for b in &self.blocks {
            h = b.forward(&h);
        }
        self.head.forward(&self.norm.forward(&h))
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = self.emb.named_parameters_prefixed("emb");
        for (i, b) in self.blocks.iter().enumerate() {
            out.extend(b.named_parameters_prefixed(&format!("blocks.{i}")));
        }
        out.extend(self.norm.named_parameters_prefixed("norm"));
        out.extend(self.head.named_parameters_prefixed("head"));
        out
    }

    fn children(&self) -> Vec<&dyn Module> {
        let mut out: Vec<&dyn Module> = vec![&self.emb as &dyn Module];
        out.extend(self.blocks.iter().map(|b| b as &dyn Module));
        out.push(&self.norm as &dyn Module);
        out.push(&self.head as &dyn Module);
        out
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        let mut out: Vec<&mut (dyn Module + '_)> = vec![&mut self.emb as &mut dyn Module];
        out.extend(self.blocks.iter_mut().map(|b| b as &mut dyn Module));
        out.push(&mut self.norm as &mut dyn Module);
        out.push(&mut self.head as &mut dyn Module);
        out
    }
}

/// ROCm move, type-checked only in a `--features rocm` build; not
/// run by this CPU example (GPU verification happens separately).
#[cfg(feature = "rocm")]
#[allow(dead_code)]
fn move_to_rocm(model: &mut TinyLm) {
    model.to(Device::Rocm);
}

fn main() {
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

    let mut model = TinyLm::new(32, 32, 64, 2, 42);
    model.train();
    let n_params: usize = model
        .named_parameters()
        .iter()
        .map(|(_, p)| p.tensor().numel())
        .sum();
    println!("custom TinyLm: {n_params} parameters, training on CPU (local test)");

    let mut opt = AdamW::new(model.parameters(), 0.01, (0.9, 0.999), 1e-8, 0.0);
    let steps = 80;
    let mut first_loss = f32::NAN;
    let mut last_loss = f32::NAN;
    for step in 0..=steps {
        opt.zero_grad();
        let (_, loss) = model.forward_with_loss(&ids, &targets, batch, seq);
        let value = loss.item();
        if step == 0 {
            first_loss = value;
        }
        last_loss = value;
        if step % 10 == 0 || step == steps {
            println!("step {step:3}  loss {value:.4}");
        }
        if step < steps {
            loss.backward();
            opt.step();
        }
    }
    println!("loss {first_loss:.4} -> {last_loss:.4}");
    assert!(
        last_loss < first_loss,
        "expected loss to decrease on the toy pattern"
    );

    // Same model, GPU move (not executed here; see module docs):
    //   model.to(Device::Rocm);
    let _ = Device::Cpu;
}
