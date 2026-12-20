//! Known-value tests for the AdamW CPU reference (`src/adamw_ref.rs`),
//! which mirrors `src/optim.rs` and defines the fused HIP kernel's math.
//! Expected values are hand-computed from the optim.rs formula; the first
//! two cases intentionally match optim.rs's own unit tests.

use morel_flow::adamw_ref::{adamw_step_ref, bias_corrections};

const LR: f32 = 0.1;
const B1: f32 = 0.9;
const B2: f32 = 0.999;
const EPS: f32 = 1e-8;

#[test]
fn one_step_known_value() {
    // p=1, g=0.5, step 1: m=0.05, v=0.00025, m_hat=0.5, v_hat=0.25,
    // update = 0.1 * 0.5 / (0.5 + eps) ~= 0.1  ->  p = 0.9.
    let mut p = [1.0f32];
    let mut m = [0.0f32];
    let mut v = [0.0f32];
    adamw_step_ref(&mut p, &[0.5], &mut m, &mut v, LR, B1, B2, EPS, 0.0, 1);
    assert!((p[0] - 0.9).abs() < 1e-6, "p={}", p[0]);
    assert!((m[0] - 0.05).abs() < 1e-7, "m={}", m[0]);
    assert!((v[0] - 0.00025).abs() < 1e-8, "v={}", v[0]);
}

#[test]
fn decoupled_weight_decay_applies_first() {
    // wd=0.1: decay removes lr*wd*p = 0.01 before the Adam update of
    // 0.1 -> 0.89. (If wd were folded into the grad, m/v would change
    // and this value would differ.)
    let mut p = [1.0f32];
    let mut m = [0.0f32];
    let mut v = [0.0f32];
    adamw_step_ref(&mut p, &[0.5], &mut m, &mut v, LR, B1, B2, EPS, 0.1, 1);
    assert!((p[0] - 0.89).abs() < 1e-6, "p={}", p[0]);
    // Moments see the raw grad, not a decay-augmented one.
    assert!((m[0] - 0.05).abs() < 1e-7, "m={}", m[0]);
}

#[test]
fn two_steps_constant_grad_bias_correction() {
    // Constant g=0.5: bias correction makes m_hat=0.5, v_hat=0.25 at
    // every step, so each step subtracts exactly ~0.1: 1 -> 0.9 -> 0.8.
    // Step 2 raw moments: m = 0.9*0.05 + 0.1*0.5 = 0.095,
    // v = 0.999*0.00025 + 0.001*0.25 = 0.00049975.
    let mut p = [1.0f32];
    let mut m = [0.0f32];
    let mut v = [0.0f32];
    adamw_step_ref(&mut p, &[0.5], &mut m, &mut v, LR, B1, B2, EPS, 0.0, 1);
    adamw_step_ref(&mut p, &[0.5], &mut m, &mut v, LR, B1, B2, EPS, 0.0, 2);
    assert!((p[0] - 0.8).abs() < 1e-6, "p={}", p[0]);
    assert!((m[0] - 0.095).abs() < 1e-7, "m={}", m[0]);
    assert!((v[0] - 0.00049975).abs() < 1e-8, "v={}", v[0]);
}

#[test]
fn vector_mixed_signs_and_zero_grad_decay() {
    // [p=1,g=0.5] -> 0.9 as above.
    // [p=-1,g=-0.5]: m_hat=-0.5, v_hat=0.25, p -= 0.1*(-1) -> -0.9.
    // [p=2,g=0] with wd=0.1: only decay, 2 - 0.1*0.1*2 = 1.98,
    // moments stay 0, Adam term is 0/(0+eps) = 0.
    let mut p = [1.0f32, -1.0, 2.0];
    let mut m = [0.0f32; 3];
    let mut v = [0.0f32; 3];
    // wd applies to all three: first two also decay by lr*wd*p = 0.01
    // (sign of p), so expect 0.89 / -0.89 / 1.98.
    adamw_step_ref(
        &mut p,
        &[0.5, -0.5, 0.0],
        &mut m,
        &mut v,
        LR,
        B1,
        B2,
        EPS,
        0.1,
        1,
    );
    assert!((p[0] - 0.89).abs() < 1e-6, "p0={}", p[0]);
    assert!((p[1] + 0.89).abs() < 1e-6, "p1={}", p[1]);
    assert!((p[2] - 1.98).abs() < 1e-6, "p2={}", p[2]);
    assert_eq!(m[2], 0.0);
    assert_eq!(v[2], 0.0);
}

#[test]
fn eps_is_outside_the_square_root() {
    // g=1e-4, step 1: m_hat=1e-4, v_hat=1e-8, sqrt(v_hat)=1e-4.
    // eps=1e-4 outside sqrt: update = 0.1 * 1e-4 / (1e-4 + 1e-4) = 0.05
    // -> p = 0.95. (eps inside sqrt would give update ~= 0.001.)
    let mut p = [1.0f32];
    let mut m = [0.0f32];
    let mut v = [0.0f32];
    adamw_step_ref(&mut p, &[1e-4], &mut m, &mut v, LR, B1, B2, 1e-4, 0.0, 1);
    assert!((p[0] - 0.95).abs() < 1e-6, "p={}", p[0]);
}

#[test]
fn bias_corrections_values() {
    let (bc1, bc2) = bias_corrections(B1, B2, 1);
    assert!((bc1 - 0.1).abs() < 1e-7, "bc1={bc1}");
    assert!((bc2 - 0.001).abs() < 5e-8, "bc2={bc2}");
    let (bc1, bc2) = bias_corrections(B1, B2, 2);
    assert!((bc1 - 0.19).abs() < 1e-7, "bc1={bc1}");
    assert!((bc2 - 0.001999).abs() < 5e-8, "bc2={bc2}");
    // Large step: corrections approach 1.
    let (bc1, bc2) = bias_corrections(B1, B2, 10000);
    assert!((bc1 - 1.0).abs() < 1e-6 && (bc2 - 1.0).abs() < 1e-3);
}
