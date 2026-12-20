//! CPU reference for the fused HIP AdamW kernel
//! (`kernels/hip/morel_flow_adamw.hip`). `optim::AdamW` uses
//! [`bias_corrections`] for both its host and device paths, and
//! `tests/adamw_ref.rs` pins the known values.
//!
//! Semantics are exactly `src/optim.rs::AdamW::step` (PyTorch
//! `torch.optim.AdamW` defaults), per element `j`:
//!
//! ```text
//! if weight_decay != 0: p[j] -= lr * weight_decay * p[j]   // decoupled, first
//! m[j] = beta1 * m[j] + (1 - beta1) * g[j]
//! v[j] = beta2 * v[j] + (1 - beta2) * g[j] * g[j]
//! m_hat = m[j] / (1 - beta1^step)
//! v_hat = v[j] / (1 - beta2^step)
//! p[j] -= lr * m_hat / (sqrt(v_hat) + eps)                  // eps outside sqrt
//! ```
//!
//! `step` is 1-based (the first optimizer step is step 1), matching
//! `optim.rs` where `step_count` is incremented before use. The HIP kernel
//! receives the two bias corrections precomputed by the host via
//! [`bias_corrections`], so host and kernel can never disagree about the
//! step count.

/// `(bias_correction1, bias_correction2)` for 1-based `step`:
/// `(1 - beta1^step, 1 - beta2^step)`, computed in f32 exactly as
/// `optim.rs` does (`f32::powi`).
pub fn bias_corrections(beta1: f32, beta2: f32, step: u32) -> (f32, f32) {
    assert!(step >= 1, "AdamW step is 1-based, got {step}");
    (
        1.0 - beta1.powi(step as i32),
        1.0 - beta2.powi(step as i32),
    )
}

/// One fused AdamW step over flat slices, mirroring the HIP kernel's
/// element math one-to-one. All slices must have the same length.
/// Parameters with no grad are the caller's concern (skip the call),
/// exactly as `optim.rs` skips grad-less params including weight decay.
#[allow(clippy::too_many_arguments)]
pub fn adamw_step_ref(
    param: &mut [f32],
    grad: &[f32],
    exp_avg: &mut [f32],
    exp_avg_sq: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u32,
) {
    assert_eq!(param.len(), grad.len(), "adamw_ref: grad length mismatch");
    assert_eq!(
        param.len(),
        exp_avg.len(),
        "adamw_ref: exp_avg length mismatch"
    );
    assert_eq!(
        param.len(),
        exp_avg_sq.len(),
        "adamw_ref: exp_avg_sq length mismatch"
    );
    let (bias_correction1, bias_correction2) = bias_corrections(beta1, beta2, step);
    for j in 0..param.len() {
        // Decoupled weight decay first (PyTorch AdamW), conditional
        // exactly as in optim.rs.
        if weight_decay != 0.0 {
            param[j] -= lr * weight_decay * param[j];
        }
        exp_avg[j] = beta1 * exp_avg[j] + (1.0 - beta1) * grad[j];
        exp_avg_sq[j] = beta2 * exp_avg_sq[j] + (1.0 - beta2) * grad[j] * grad[j];
        let m_hat = exp_avg[j] / bias_correction1;
        let v_hat = exp_avg_sq[j] / bias_correction2;
        param[j] -= lr * m_hat / (v_hat.sqrt() + eps);
    }
}
