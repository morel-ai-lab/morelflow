use std::env;
use std::process::Command;

/// AVX-512 `#[target_feature]` was stabilized in Rust 1.89; on older
/// rustc (e.g. the 1.75 apt toolchain on the W7900D machine) merely
/// naming an avx512 feature is E0658. Probe the rustc version and emit
/// `cfg(morel_flow_avx512_stable)` only when it is safe, so the AVX512
/// kernels in src/quant.rs compile in on new toolchains and are cfg'd
/// out (falling back to the AVX2 paths) on old ones. Parse failure =
/// no cfg = safe. Mirrors the parent crate's build.rs probe; kept
/// local so this crate builds standalone.
fn emit_avx512_cfg() {
    println!("cargo:rerun-if-env-changed=RUSTC");
    let rustc = env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let version = Command::new(&rustc)
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| {
            // "rustc 1.75.0 (hash date)" / "rustc 1.90.0-nightly (...)"
            let v = s.split_whitespace().nth(1)?;
            let mut parts = v.split(|c: char| c == '.' || c == '-');
            let major: u32 = parts.next()?.parse().ok()?;
            let minor: u32 = parts.next()?.parse().ok()?;
            Some((major, minor))
        });
    if let Some((major, minor)) = version {
        // rustc-check-cfg itself needs cargo >= 1.80; older cargo does
        // not have the unexpected_cfgs lint, so skip it there.
        if (major, minor) >= (1, 80) {
            println!("cargo:rustc-check-cfg=cfg(morel_flow_avx512_stable)");
        }
        if (major, minor) >= (1, 89) {
            println!("cargo:rustc-cfg=morel_flow_avx512_stable");
        }
    }
}

fn main() {
    emit_avx512_cfg();
}
