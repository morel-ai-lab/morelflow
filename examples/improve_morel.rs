//! Improving on the built-in MoreL Flash model: change the layer
//! mix and the decay gates through config extension points, wrap
//! the model in your own Module, and compare against the baseline
//! on a toy task.
//!
//! Run: `cargo run --example improve_morel`
//!
//! Baseline (decayaf, shrunk for CPU): hybrid2 — every second
//! layer is a TransformerBlock (`transformer_every = 2`),
//! `alpha_floor = 0.9`, `beta_scale = 0.95`.
//!
//! Variant ("improved" hypothesis, to be tested — not a claimed
//! result): 1-in-4 attention layers (`transformer_every = 4`, so
//! more of the stack is the linear-time MoreL recurrence), a
//! higher alpha floor (`0.95`, slower memory decay), and a gentler
//! write gate (`beta_scale = 0.90`). Both models share seed, size
//! and data; the printed losses are the experiment, whichever way
//! they land on this toy task.
//!
//! ROCm is the compute platform; CPU here is only the local test
//! stand-in. The same models move to the GPU PyTorch-style:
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

use morel_flow::models::{MoreLFlash, MoreLFlashConfig};
use morel_flow::nn::{Module, Parameter};
use morel_flow::optim::AdamW;
use morel_flow::tensor::{Device, Tensor};

/// Wrapper Module around the built-in model: the place to add your
/// own heads/gates/logging while reusing MoreLFlash as-is. Here it
/// just delegates, and the improvement lives in the config used to
/// build `inner`.
struct ImprovedMoreL {
    inner: MoreLFlash,
}

impl ImprovedMoreL {
    fn new(config: MoreLFlashConfig) -> Self {
        ImprovedMoreL {
            inner: MoreLFlash::new(config),
        }
    }

    fn forward_with_loss(
        &self,
        ids: &[usize],
        targets: &[usize],
        batch: usize,
        seq: usize,
    ) -> (Tensor, Tensor) {
        self.inner.forward_with_loss(ids, targets, batch, seq)
    }

    fn num_params(&self) -> usize {
        self.inner.num_params()
    }
}

impl Module for ImprovedMoreL {
    /// Embeddings `[B,T,D]` -> logits `[B,T,vocab]` (delegated).
    fn forward(&self, x: &Tensor) -> Tensor {
        self.inner.forward(x)
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        self.inner.named_parameters_prefixed("inner")
    }

    fn children(&self) -> Vec<&dyn Module> {
        vec![&self.inner as &dyn Module]
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        vec![&mut self.inner as &mut dyn Module]
    }
}

/// ROCm move, type-checked only in a `--features rocm` build; not
/// run by this CPU example (GPU verification happens separately).
#[cfg(feature = "rocm")]
#[allow(dead_code)]
fn move_to_rocm(model: &mut ImprovedMoreL) {
    model.to(Device::Rocm);
}

/// Train for `steps` on one fixed batch; returns (first, last) loss.
fn train<F: FnMut() -> (Tensor, Tensor)>(
    label: &str,
    params: Vec<Parameter>,
    mut forward: F,
    steps: usize,
) -> (f32, f32) {
    let mut opt = AdamW::new(params, 0.01, (0.9, 0.999), 1e-8, 0.0);
    let mut first = f32::NAN;
    let mut last = f32::NAN;
    for step in 0..=steps {
        opt.zero_grad();
        let (_, loss) = forward();
        let value = loss.item();
        if step == 0 {
            first = value;
        }
        last = value;
        if step % 10 == 0 || step == steps {
            println!("{label} step {step:3}  loss {value:.4}");
        }
        if step < steps {
            loss.backward();
            opt.step();
        }
    }
    (first, last)
}

fn main() {
    // Toy data: repeating pattern over vocab 64, next-token targets.
    let pattern = [3usize, 11, 7, 29, 13, 41, 19, 53];
    let (batch, seq) = (2usize, 8usize); // seq divisible by chunk 4
    let mut ids = Vec::new();
    let mut targets = Vec::new();
    for row in 0..batch {
        for t in 0..seq {
            ids.push(pattern[(row * 3 + t) % pattern.len()]);
            targets.push(pattern[(row * 3 + t + 1) % pattern.len()]);
        }
    }

    // Shrunk decayaf baseline: 4 layers = 2 MoreL + 2 Transformer.
    let baseline_config = MoreLFlashConfig {
        layers: 4,
        ..MoreLFlashConfig::tiny()
    };
    // Variant: 3 MoreL + 1 Transformer, slower decay, gentler writes.
    let improved_config = MoreLFlashConfig {
        layers: 4,
        transformer_every: 4,
        alpha_floor: 0.95,
        beta_scale: 0.90,
        ..MoreLFlashConfig::tiny()
    };

    let mut baseline = MoreLFlash::new(baseline_config);
    baseline.train();
    println!(
        "baseline decayaf (hybrid2): {} parameters, CPU local test",
        baseline.num_params()
    );
    let (b_first, b_last) = train(
        "baseline",
        baseline.parameters(),
        || baseline.forward_with_loss(&ids, &targets, batch, seq),
        40,
    );

    let mut improved = ImprovedMoreL::new(improved_config);
    improved.train();
    println!(
        "variant (1-in-4 attention, alpha_floor 0.95, beta_scale 0.90): {} parameters",
        improved.num_params()
    );
    let (i_first, i_last) = train(
        "variant ",
        improved.parameters(),
        || improved.forward_with_loss(&ids, &targets, batch, seq),
        40,
    );

    println!("baseline loss {b_first:.4} -> {b_last:.4}");
    println!("variant  loss {i_first:.4} -> {i_last:.4}");
    println!("(toy-task comparison only; scale/seed/data decide the real answer)");
    assert!(b_last < b_first, "baseline loss should decrease");
    assert!(i_last < i_first, "variant loss should decrease");

    // Same models, GPU move (not executed here; see module docs):
    //   baseline.to(Device::Rocm);
    //   improved.to(Device::Rocm);
    let _ = Device::Cpu;
}
