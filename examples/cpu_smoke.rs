//! CPU smoke test: runs every reference operator once and prints results.
//! `cargo run --example cpu_smoke`

use morel_flow::cpu;

fn main() {
    let x = [3.0f32, 4.0, 1.0, 2.0];
    let w = [1.0f32, 1.0];
    let mut out = [0.0f32; 4];
    cpu::rms_norm(&x, &w, &mut out, 2, 2, 1e-6).expect("rms_norm");
    println!("rms_norm        {out:?}");

    let mut residual = [1.0f32, 1.0, 1.0, 1.0];
    cpu::fused_add_rms_norm(&x, &mut residual, &w, &mut out, 2, 2, 1e-6)
        .expect("fused_add_rms_norm");
    println!("fused_add_rms   residual={residual:?} out={out:?}");

    let mut act = [0.0f32; 4];
    cpu::silu_mul(&x, &w.repeat(2), &mut act).expect("silu_mul");
    println!("silu_mul        {act:?}");

    cpu::softmax_rows(&x, &mut out, 2, 2).expect("softmax_rows");
    println!("softmax_rows    {out:?}");
}
