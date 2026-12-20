use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Pure ROCm prefix discovery logic, shared with tests/build_rocm_path.rs
/// (#[cfg(test)] code in build.rs itself would never run under cargo test).
#[allow(dead_code)]
mod build_support {
    include!("build_support.rs");
}

use build_support::{
    choose_hipcc, collect_candidates, find_on_path, parse_hipconfig_path, rpath_link_args,
    select_rocm_prefix, RocmDiscoveryInputs, SelectedRocm,
};

/// With `--features rocm`, compile the hand-written HIP kernels with hipcc
/// and link them plus libamdhip64. Without the feature this is a no-op, so
/// the CPU reference builds anywhere.
///
/// Kernels compiled (all hand-written, no vendor libraries):
///   kernels/hip/morel_flow_kernels.hip  core ops + tiled GEMM + fused chains
///   kernels/hip/morel_flow_matrix.hip   MFMA (gfx942) / WMMA (gfx1100)
///                                       bf16 GEMM
///   kernels/hip/morel_flow_adamw.hip    fused AdamW (any arch)
///
/// Environment:
///   HIPCC             path to hipcc (default: <prefix>/bin/hipcc, else PATH)
///   ROCM_PATH         ROCm install prefix. When unset, the prefix is
///                     auto-discovered (see build_support.rs): derived
///                     from HIPCC, then `hipconfig --path`, then the
///                     hipcc on PATH with symlinks resolved — which is
///                     what makes the pip ROCm SDK layout work, where
///                     hipcc is a shim in /usr/local/bin and the real
///                     prefix is .../dist-packages/_rocm_sdk_devel —
///                     then /opt/rocm. Every candidate must actually
///                     contain lib/libamdhip64.so|.a (or lib64/); if
///                     none does, the build fails listing all locations
///                     tried. No silent CPU fallback. The selected
///                     prefix's lib dir(s) are also emitted as
///                     `-Wl,-rpath,...` so binaries start without
///                     LD_LIBRARY_PATH under a pip-SDK prefix
///                     (MOREL_FLOW_NO_RPATH=1 opts out).
///   MOREL_FLOW_ARCH   GPU arch, e.g. gfx1100 (W7900D, default) or
///                     gfx942 (MI300X). Building for the wrong arch produces
///                     kernels that fail to launch, so it is printed loudly.
///                     It also selects the matrix-core family macro passed
///                     to hipcc (MOREL_FLOW_TARGET_GFX942 for gfx940/941/942,
///                     MOREL_FLOW_TARGET_GFX1100 for gfx1100-1103 and
///                     gfx1150-1153; other arches get no macro, so the
///                     matrix GEMM entry points return
///                     MOREL_FLOW_MATRIX_ERR_UNSUPPORTED_ARCH and dispatch
///                     falls back to the tiled bf16 GEMM), and is injected
///                     into the crate as MOREL_FLOW_BUILD_ARCH so runtime
///                     GEMM selection (src/gemm_select.rs) uses the same
///                     arch the kernels were compiled for.
/// AVX-512 `#[target_feature]` was stabilized in Rust 1.89; on older
/// rustc (e.g. the 1.75 apt toolchain on the W7900D machine) merely
/// naming an avx512 feature is E0658. Probe the rustc version and emit
/// `cfg(morel_flow_avx512_stable)` only when it is safe, so the AVX512
/// CPU kernels compile in on new toolchains and are cfg'd out (falling
/// back to the AVX2 paths) on old ones. Parse failure = no cfg = safe.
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

/// Run `hipconfig --path` with the first hipconfig binary that answers.
/// Candidates, in order: sibling of an explicit HIPCC (resolved, then as
/// given), `hipconfig` on PATH, sibling of the PATH hipcc's resolved
/// location (pip SDK: hipconfig lives next to the real hipcc even when
/// only a hipcc shim is on PATH). Any failure just means "unavailable";
/// discovery falls through to the next source.
fn probe_hipconfig(inputs: &RocmDiscoveryInputs) -> Option<PathBuf> {
    fn push_sibling(binaries: &mut Vec<PathBuf>, hipcc: &Path) {
        if let Some(dir) = hipcc.parent() {
            if !dir.as_os_str().is_empty() {
                let sibling = dir.join("hipconfig");
                if !binaries.contains(&sibling) {
                    binaries.push(sibling);
                }
            }
        }
    }

    let mut binaries: Vec<PathBuf> = Vec::new();
    if let Some(resolved) = &inputs.hipcc_env_resolved {
        push_sibling(&mut binaries, resolved);
    }
    if let Some(hipcc) = inputs
        .hipcc_env
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        push_sibling(&mut binaries, Path::new(hipcc));
    }
    binaries.push(PathBuf::from("hipconfig"));
    if let Some(resolved) = &inputs.path_hipcc_resolved {
        push_sibling(&mut binaries, resolved);
    }

    for binary in binaries {
        if let Ok(output) = Command::new(&binary).arg("--path").output() {
            if output.status.success() {
                if let Some(path) =
                    parse_hipconfig_path(&String::from_utf8_lossy(&output.stdout))
                {
                    return Some(path);
                }
            }
        }
    }
    None
}

/// Gather the real environment and select the ROCm prefix, or panic with
/// the full list of locations tried. Only called with `--features rocm`.
fn discover_rocm() -> (SelectedRocm, PathBuf) {
    let exists = |p: &Path| p.exists();
    let path_var = env::var("PATH").unwrap_or_default();
    let path_hipcc = find_on_path(&path_var, "hipcc", &|p| p.is_file());
    let mut inputs = RocmDiscoveryInputs {
        rocm_path_env: env::var("ROCM_PATH").ok(),
        hipcc_env: env::var("HIPCC").ok(),
        hipcc_env_resolved: env::var("HIPCC")
            .ok()
            .and_then(|h| fs::canonicalize(h).ok()),
        hipconfig_path: None,
        path_hipcc_resolved: path_hipcc
            .as_ref()
            .and_then(|h| fs::canonicalize(h).ok()),
        path_hipcc,
    };
    inputs.hipconfig_path = probe_hipconfig(&inputs);

    let candidates = collect_candidates(&inputs);
    let selected = select_rocm_prefix(&candidates, &exists)
        .unwrap_or_else(|message| panic!("{message}"));
    let hipcc = choose_hipcc(inputs.hipcc_env.as_deref(), &selected.prefix, &exists);
    (selected, hipcc)
}

fn main() {
    emit_avx512_cfg();
    println!("cargo:rerun-if-changed=build_support.rs");
    for f in [
        "kernels/hip/morel_flow_kernels.hip",
        "kernels/hip/morel_flow_kernels.h",
        "kernels/hip/morel_flow_matrix.hip",
        "kernels/hip/morel_flow_matrix.h",
        "kernels/hip/morel_flow_adamw.hip",
        "kernels/hip/morel_flow_adamw.h",
    ] {
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-env-changed=MOREL_FLOW_ARCH");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=HIPCC");
    // PATH decides which hipcc/hipconfig discovery sees.
    println!("cargo:rerun-if-env-changed=PATH");

    let arch = env::var("MOREL_FLOW_ARCH").unwrap_or_else(|_| "gfx1100".into());
    // Always inject (even without the rocm feature) so
    // option_env!("MOREL_FLOW_BUILD_ARCH") is stable for dispatch code.
    println!("cargo:rustc-env=MOREL_FLOW_BUILD_ARCH={arch}");

    if env::var_os("CARGO_FEATURE_ROCM").is_none() {
        return;
    }

    let (rocm, hipcc) = discover_rocm();
    if env::var_os("ROCM_PATH").is_some() && rocm.source != "ROCM_PATH env" {
        println!(
            "cargo:warning=MoreLFlow: ROCM_PATH={} has no lib/libamdhip64.so|.a \
             (or lib64/ variant); using discovered prefix {} ({}) instead",
            env::var("ROCM_PATH").unwrap_or_default(),
            rocm.prefix.display(),
            rocm.source
        );
    }
    println!(
        "cargo:warning=MoreLFlow: ROCm prefix {} ({}), hipcc {}",
        rocm.prefix.display(),
        rocm.source,
        hipcc.display()
    );
    // Matrix-core family macro for morel_flow_matrix.hip's arch guard.
    let matrix_macro = match arch.as_str() {
        "gfx940" | "gfx941" | "gfx942" => Some("-DMOREL_FLOW_TARGET_GFX942=1"),
        "gfx1100" | "gfx1101" | "gfx1102" | "gfx1103" | "gfx1150" | "gfx1151" | "gfx1152"
        | "gfx1153" => Some("-DMOREL_FLOW_TARGET_GFX1100=1"),
        _ => None,
    };
    println!(
        "cargo:warning=MoreLFlow: building hand-written HIP kernels for {arch} \
         (set MOREL_FLOW_ARCH=gfx942 for MI300X; matrix-core macro: {})",
        matrix_macro.unwrap_or(
            "none — MFMA/WMMA GEMM will report unsupported arch \
             and dispatch falls back to tiled bf16 GEMM"
        )
    );

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR set by cargo"));
    let mut objects = Vec::new();
    for src in [
        "kernels/hip/morel_flow_kernels.hip",
        "kernels/hip/morel_flow_matrix.hip",
        "kernels/hip/morel_flow_adamw.hip",
    ] {
        let stem = PathBuf::from(src)
            .file_stem()
            .expect("kernel source has a stem")
            .to_string_lossy()
            .into_owned();
        let obj = out_dir.join(format!("{stem}.o"));
        let mut cmd = Command::new(&hipcc);
        cmd.args(["-O3", "-std=c++17", &format!("--offload-arch={arch}")]);
        if let Some(m) = matrix_macro {
            cmd.arg(m);
        }
        let status = cmd
            .args(["-c", src, "-o"])
            .arg(&obj)
            .status()
            .unwrap_or_else(|e| {
                panic!(
                    "MoreLFlow rocm feature needs hipcc ({}): {e}. ROCm prefix {} \
                     was selected ({}), but its hipcc could not be run. Install \
                     ROCm or set HIPCC/ROCM_PATH; there is no silent CPU fallback.",
                    hipcc.display(),
                    rocm.prefix.display(),
                    rocm.source
                )
            });
        assert!(
            status.success(),
            "hipcc failed to compile MoreLFlow kernels ({src})"
        );
        objects.push(obj);
    }

    let lib = out_dir.join("libmorel_flow_kernels.a");
    let status = Command::new("ar")
        .arg("crus")
        .arg(&lib)
        .args(&objects)
        .status()
        .expect("ar (binutils) is required to archive HIP kernels");
    assert!(status.success(), "ar failed to archive MoreLFlow kernels");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=morel_flow_kernels");
    for lib_dir in &rocm.lib_dirs {
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
    }
    // Bake the selected prefix's lib dirs into the binary as rpath:
    // link-search alone finds libamdhip64 at link time, but a pip-SDK
    // prefix is not in the loader cache, so without rpath the binary
    // dies at exec ("libamdhip64.so: cannot open shared object
    // file") unless LD_LIBRARY_PATH is set. MOREL_FLOW_NO_RPATH=1
    // opts out (e.g. distro packaging that manages the loader path
    // itself); the validation script still sets LD_LIBRARY_PATH as
    // belt-and-braces.
    println!("cargo:rerun-if-env-changed=MOREL_FLOW_NO_RPATH");
    if env::var_os("MOREL_FLOW_NO_RPATH").is_none() {
        for arg in rpath_link_args(&rocm.lib_dirs) {
            println!("cargo:rustc-link-arg={arg}");
        }
    }
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    // HIP kernel objects reference the C++ runtime.
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
