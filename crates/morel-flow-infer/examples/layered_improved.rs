//! Layered API, part 2: build an *improved* MoreL variant by mixing
//! the low and middle layers, instead of only configuring the
//! built-in model.
//!
//! Run: `cargo run --release -p morel-flow-infer --example layered_improved`
//!
//! The variant (a hypothesis to test, not a claimed result):
//! - **per-head write gate**: the built-in decayaf block has one
//!   shared `beta` per token (`ww: d -> 1`); here `beta` is per
//!   head (`ww: d -> heads`), so each memory head decides how hard
//!   to write;
//! - **higher alpha floor**: `alpha_floor = 0.95` instead of the
//!   decayaf default `0.9` (slower memory decay; the floor itself
//!   is the long-budget NaN fix and is never removed);
//! - everything else mirrors decayaf: q/k tanh, L2-normalized keys,
//!   3-tap local conv on v, post-norm, zero-init `wg`-gated SwiGLU.
//!
//! The recurrence is written token-by-token with plain `Tensor`
//! ops so every step is visible. That is the readable reference
//! form; a production version would move the same math into the
//! chunkwise form (or a fused kernel) — see `docs/LAYERS.md`,
//! "extension points".
//!
//! Layer tags used below: `[L0]` low-level kernels / `Tensor` ops,
//! `[L1]` middle layer (`nn` modules + `functional`), `[L2]`
//! high-level built-ins (`models` / `train` / `inference` /
//! the `morel_flow_infer` engine). This example lives in L0+L1 and
//! only touches L2 for the same-input comparison at the end.
//!
//! Weights are randomly initialized (seeded): the printed loss
//! drop and output differences demonstrate the machinery, not
//! model quality.

use std::error::Error;

use morel_flow::functional;
use morel_flow::models::{MoreLFlash, MoreLFlashConfig};
use morel_flow::nn::{Embedding, Linear, Module, Parameter, RMSNorm};
use morel_flow::optim::AdamW;
use morel_flow::tensor::Tensor;

// ---------------------------------------------------------------------
// [L1] A custom Module: improved delta block.
//
// Extension point: a new architecture piece is just a struct +
// `impl Module` (forward + named_parameters; train/eval/to/
// state_dict come from the trait). Inside forward you may freely
// drop to [L0] Tensor ops and [L1] functional ops.
// ---------------------------------------------------------------------

struct ImprovedDeltaBlock {
    d: usize,
    heads: usize,
    ffn: usize,
    /// [L1] decay floor for alpha (decayaf default: 0.9).
    alpha_floor: f32,
    norm: RMSNorm,       // [L1] nn module
    wqkv: Linear,        // [L1] d -> 3d
    wo: Linear,          // [L1] d -> d
    ww: Linear,          // [L1] d -> heads  (NEW: per-head beta)
    walpha: Linear,      // [L1] d -> heads  (per-head alpha, as decayaf)
    taps: Parameter,     // [L1] raw Parameter, [3, d] local conv
    post: RMSNorm,       // [L1] post-norm, as decayaf
    wg: Linear,          // [L1] d -> 1 FFN gate (zero-init)
    ffn_gate_up: Linear, // [L1] d -> 2*ffn SwiGLU
    ffn_down: Linear,    // [L1] ffn -> d
}

/// Zero a Linear's weight in place (decayaf zero-inits its gates so
/// beta/alpha/gate start at their bias-only values).
fn zero_init(linear: &mut Linear) {
    let shape = linear.weight.shape().to_vec();
    linear.weight = Parameter::new(Tensor::zeros(&shape));
}

impl ImprovedDeltaBlock {
    fn new(d: usize, heads: usize, ffn: usize, alpha_floor: f32, seed: u64) -> Self {
        assert_eq!(d % heads, 0, "d must be divisible by heads");
        assert!(
            (0.5..0.999).contains(&alpha_floor),
            "alpha_floor {alpha_floor} outside [0.5, 0.999): the floor keeps \
             log-alpha ratios bounded (decayaf uses 0.9)"
        );
        let mut ww = Linear::new(d, heads, false, seed + 3);
        let mut walpha = Linear::new(d, heads, false, seed + 4);
        let mut wg = Linear::new(d, 1, false, seed + 5);
        zero_init(&mut ww);
        zero_init(&mut walpha);
        zero_init(&mut wg);
        ImprovedDeltaBlock {
            d,
            heads,
            ffn,
            alpha_floor,
            norm: RMSNorm::new(d, 1e-5),
            wqkv: Linear::new(d, 3 * d, false, seed + 1),
            wo: Linear::new(d, d, false, seed + 2),
            ww,
            walpha,
            // taps init 1/3 each, as decayaf.
            taps: Parameter::new(Tensor::ones(&[3, d]).mul_scalar(1.0 / 3.0).detach()),
            post: RMSNorm::new(d, 1e-5),
            wg,
            ffn_gate_up: Linear::new(d, 2 * ffn, false, seed + 6),
            ffn_down: Linear::new(ffn, d, false, seed + 7),
        }
    }

    /// Gated delta recurrence, one token at a time.
    /// q/k/v: [B,H,T,dh]; beta/alpha: [B,T,H]. Returns mem [B,T,D].
    ///
    /// Per token t and head h (S is the [dh,dh] memory state):
    ///   S <- alpha * S                  (decay; alpha >= floor)
    ///   e  = v - u @ S                  (delta-rule error, u = norm(k))
    ///   S <- S + beta * u^T @ e         (write; beta now per head)
    ///   o  = q @ S                      (read, incl. current write)
    fn delta_recurrent(
        &self,
        qh: &Tensor,
        kh: &Tensor,
        vh: &Tensor,
        beta: &Tensor,
        alpha: &Tensor,
        batch: usize,
        seq: usize,
    ) -> Tensor {
        let (heads, dh) = (self.heads, self.d / self.heads);
        // [L0] Tensor op: L2-normalize keys over dh.
        let u_all = kh.l2_normalize(3); // [B,H,T,dh]
        // [L0] Device-built zero state (no host upload on ROCm).
        let mut state = Tensor::zeros_on(&[batch, heads, dh, dh], qh.device());
        let mut outs: Vec<Tensor> = Vec::with_capacity(seq);
        for t in 0..seq {
            // [L0] Slice one token: [B,H,1,dh] rows.
            let q = qh.select(2, t).unsqueeze(2);
            let u = u_all.select(2, t).unsqueeze(2);
            let v = vh.select(2, t).unsqueeze(2);
            // [L0] Per-head gates broadcast over the state matrix.
            let a = alpha.select(1, t).reshape(&[batch, heads, 1, 1]);
            let b = beta.select(1, t).reshape(&[batch, heads, 1, 1]);
            // [L0] matmul / broadcast mul / sub / add: autograd
            // records all of it, so backward just works.
            let decayed = a.mul(&state);
            let e = v.sub(&u.matmul(&decayed)); // [B,H,1,dh]
            state = decayed.add(&b.mul(&u.transpose_last2().matmul(&e)));
            outs.push(q.matmul(&state)); // [B,H,1,dh]
        }
        // [L0] Stack tokens back: [B,H,T,dh] -> [B,T,D].
        Tensor::cat(&outs, 2)
            .permute(&[0, 2, 1, 3])
            .reshape(&[batch, seq, self.d])
    }
}

impl Module for ImprovedDeltaBlock {
    /// x: [B,T,D] -> [B,T,D]
    fn forward(&self, x: &Tensor) -> Tensor {
        let shape = x.shape();
        assert_eq!(shape.len(), 3, "ImprovedDeltaBlock expects [B,T,D], got {shape:?}");
        let (batch, seq) = (shape[0], shape[1]);
        assert_eq!(shape[2], self.d, "ImprovedDeltaBlock d mismatch");
        let _ = self.ffn;

        // [L1] Pre-norm + fused qkv projection.
        let h = self.norm.forward(x);
        let qkv = self.wqkv.forward(&h); // [B,T,3D]
        // [L1] functional fused chain: q/k tanh, v raw, head-major.
        let (qh, kh, vh) = functional::qkv_tanh_split_heads(&qkv, self.heads);
        let v = vh.permute(&[0, 2, 1, 3]).reshape(&[batch, seq, self.d]);

        // [L1] Gates via functional::sigmoid_affine
        // (offset + scale * sigmoid(x + add)), as in decayaf —
        // except beta is now per head: [B,T,H] instead of [B,T,1].
        let beta = functional::sigmoid_affine(&self.ww.forward(&h), 2.0, 0.95, 0.0);
        let alpha = functional::sigmoid_affine(
            &self.walpha.forward(&h),
            5.0,
            0.999 - self.alpha_floor,
            self.alpha_floor,
        );

        // [L0+L1] The recurrence itself (Tensor ops above), plus
        // the [L1] fused 3-tap local conv on v.
        let mem = self.delta_recurrent(&qh, &kh, &vh, &beta, &alpha, batch, seq);
        let local = functional::tap_conv(&v, self.taps.tensor());

        // [L1] Residual out, post-norm, wg-gated SwiGLU.
        let r = x.add(&self.wo.forward(&local.add(&mem)));
        let u = self.post.forward(&r);
        let gate = self.wg.forward(&u).sigmoid(); // [L0] Tensor op, [B,T,1]
        let hidden = functional::split_silu_mul(&self.ffn_gate_up.forward(&u));
        r.add(&gate.mul(&self.ffn_down.forward(&hidden)))
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = self.norm.named_parameters_prefixed("norm");
        out.extend(self.wqkv.named_parameters_prefixed("wqkv"));
        out.extend(self.wo.named_parameters_prefixed("wo"));
        out.extend(self.ww.named_parameters_prefixed("ww"));
        out.extend(self.walpha.named_parameters_prefixed("walpha"));
        out.push(("taps".to_string(), self.taps.clone()));
        out.extend(self.post.named_parameters_prefixed("post"));
        out.extend(self.wg.named_parameters_prefixed("wg"));
        out.extend(self.ffn_gate_up.named_parameters_prefixed("ffn_gate_up"));
        out.extend(self.ffn_down.named_parameters_prefixed("ffn_down"));
        out
    }

    fn children(&self) -> Vec<&dyn Module> {
        vec![
            &self.norm as &dyn Module,
            &self.wqkv as &dyn Module,
            &self.wo as &dyn Module,
            &self.ww as &dyn Module,
            &self.walpha as &dyn Module,
            &self.post as &dyn Module,
            &self.wg as &dyn Module,
            &self.ffn_gate_up as &dyn Module,
            &self.ffn_down as &dyn Module,
        ]
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        vec![
            &mut self.norm as &mut dyn Module,
            &mut self.wqkv as &mut dyn Module,
            &mut self.wo as &mut dyn Module,
            &mut self.ww as &mut dyn Module,
            &mut self.walpha as &mut dyn Module,
            &mut self.post as &mut dyn Module,
            &mut self.wg as &mut dyn Module,
            &mut self.ffn_gate_up as &mut dyn Module,
            &mut self.ffn_down as &mut dyn Module,
        ]
    }
}

// ---------------------------------------------------------------------
// [L1] A tiny LM composed from the improved block. Same shape
// conventions as the built-in model (ids -> logits [B,T,vocab]),
// so the two can be compared on identical input.
// ---------------------------------------------------------------------

struct ImprovedLm {
    vocab: usize,
    d: usize,
    emb: Embedding,
    blocks: Vec<ImprovedDeltaBlock>,
    norm: RMSNorm,
    head: Linear,
}

impl ImprovedLm {
    fn new(vocab: usize, d: usize, heads: usize, ffn: usize, layers: usize, seed: u64) -> Self {
        ImprovedLm {
            vocab,
            d,
            emb: Embedding::new(vocab, d, seed),
            blocks: (0..layers)
                .map(|i| {
                    ImprovedDeltaBlock::new(d, heads, ffn, 0.95, seed + 10 + (i as u64) * 16)
                })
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
        // [L1] functional cross-entropy over flattened positions.
        let loss = functional::cross_entropy(&logits.reshape(&[batch * seq, self.vocab]), targets);
        (logits, loss)
    }

    fn num_params(&self) -> usize {
        self.named_parameters()
            .iter()
            .map(|(_, p)| p.tensor().numel())
            .sum()
    }
}

impl Module for ImprovedLm {
    /// Embeddings [B,T,D] -> logits [B,T,vocab].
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

/// [L0] Direct slice-kernel + bf16 sanity: the bottom layer is
/// callable on plain slices, no Tensor required. This is also the
/// correctness oracle every ROCm kernel is checked against.
fn low_level_check() -> Result<(), Box<dyn Error>> {
    let gate = [0.5f32, -1.0, 2.0, 0.0];
    let up = [1.0f32, 2.0, -0.5, 3.0];
    let mut out = [0.0f32; 4];
    morel_flow::cpu::silu_mul(&gate, &up, &mut out)?;
    // Same math through the Tensor op must agree.
    let via_tensor = Tensor::from_slice(&gate, &[4])
        .silu_mul(&Tensor::from_slice(&up, &[4]))
        .data();
    let max_diff = out
        .iter()
        .zip(&via_tensor)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    // [L0] bf16 scalar round-trip (round-to-nearest-even).
    let x = 1.1f32;
    let rounded = morel_flow::bf16::Bf16::from_f32(x).to_f32();
    morel_flow::log_info!(
        "layered_improved", "[L0] cpu::silu_mul vs Tensor::silu_mul; bf16 round-trip",
        max_diff = format!("{max_diff:.2e}"), bf16_in = x, bf16_out = rounded
    );
    assert!(max_diff < 1e-6, "cpu/Tensor silu_mul disagree: {max_diff}");
    Ok(())
}

fn run() -> Result<(), Box<dyn Error>> {
    // Structured logging: MOREL_LOG / MOREL_LOG_FORMAT / MOREL_LOG_FILE.
    morel_flow::log::init_from_env();
    low_level_check()?;

    // Toy data: repeating pattern over vocab 64, next-token targets
    // (same toy task as examples/improve_morel.rs).
    let pattern = [3usize, 11, 7, 29, 13, 41, 19, 53];
    let (batch, seq) = (2usize, 8usize);
    let mut ids = Vec::new();
    let mut targets = Vec::new();
    for row in 0..batch {
        for t in 0..seq {
            ids.push(pattern[(row * 3 + t) % pattern.len()]);
            targets.push(pattern[(row * 3 + t + 1) % pattern.len()]);
        }
    }

    // [L1] The improved variant: 2 improved delta blocks
    // (per-head beta, alpha_floor 0.95), tiny size for CPU seconds.
    let mut improved = ImprovedLm::new(64, 32, 4, 64, 2, 42);
    improved.eval();
    // [L2] The built-in current version at the same tiny size:
    // decayaf hybrid2 = 1 delta block (shared beta, floor 0.9)
    // + 1 Transformer block. Different weights/structure, so the
    // comparison below is about output scale/agreement on the
    // same input, not about which is "better".
    let mut builtin = MoreLFlash::new(MoreLFlashConfig::tiny());
    builtin.eval();

    // Same input, both models, no training yet.
    let logits_new = morel_flow::tensor::no_grad(|| improved.forward_ids(&ids, batch, seq));
    let logits_old = morel_flow::tensor::no_grad(|| builtin.forward_ids(&ids, batch, seq));
    assert_eq!(logits_new.shape(), logits_old.shape());
    let (a, b) = (logits_new.data(), logits_old.data());
    let mean_abs_diff =
        a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32;
    let max_abs_diff = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    // Argmax agreement per position.
    let vocab = 64usize;
    let positions = batch * seq;
    let agree = (0..positions)
        .filter(|&p| {
            let argmax = |v: &[f32]| {
                v[p * vocab..(p + 1) * vocab]
                    .iter()
                    .enumerate()
                    .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
                    .map(|(i, _)| i)
                    .unwrap()
            };
            argmax(&a) == argmax(&b)
        })
        .count();
    morel_flow::log_info!(
        "layered_improved", "[L1 vs L2] same-input comparison (random weights)",
        batch = batch, seq = seq,
        improved_params = improved.num_params(),
        builtin_params = builtin.num_params(),
        mean_abs_diff = format!("{mean_abs_diff:.4}"),
        max_abs_diff = format!("{max_abs_diff:.4}"),
        argmax_agree = format!("{agree}/{positions}")
    );

    // [L1] Train the variant a few steps: AdamW over
    // Module::parameters(), loss.backward(), opt.step() — the
    // PyTorch loop, unchanged. (For the built-in model at scale,
    // [L2] train::Trainer does this plus schedule/checkpoint/eval.)
    improved.train();
    let mut opt = AdamW::new(improved.parameters(), 0.01, (0.9, 0.999), 1e-8, 0.0);
    let steps = 40;
    let (mut first_loss, mut last_loss) = (f32::NAN, f32::NAN);
    for step in 0..=steps {
        opt.zero_grad();
        let (_, loss) = improved.forward_with_loss(&ids, &targets, batch, seq);
        let value = loss.item();
        if step == 0 {
            first_loss = value;
        }
        last_loss = value;
        if step % 10 == 0 || step == steps {
            morel_flow::log_info!(
                "layered_improved", "[L1] improved training step",
                step = step, loss = format!("{value:.4}")
            );
        }
        if step < steps {
            loss.backward();
            opt.step();
        }
    }
    morel_flow::log_info!(
        "layered_improved", "[L1] improved training done",
        first_loss = format!("{first_loss:.4}"),
        last_loss = format!("{last_loss:.4}")
    );
    assert!(
        last_loss < first_loss,
        "expected loss to decrease on the toy pattern"
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
