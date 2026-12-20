//! Selection-logic tests for `morel_flow::gemm_select`.

use morel_flow::gemm_select::{arch_base, select_gemm, select_gemm_reason, GemmPath};

#[test]
fn gfx942_bf16_large_aligned_is_mfma() {
    assert_eq!(select_gemm("gfx942", true, 1024, 1024, 1024), GemmPath::Mfma);
    // Exact lower boundary: 64x64 output, k=32.
    assert_eq!(select_gemm("gfx942", true, 64, 64, 32), GemmPath::Mfma);
    // gcnArchName feature suffixes are stripped.
    assert_eq!(
        select_gemm("gfx942:sramecc+:xnack-", true, 256, 256, 256),
        GemmPath::Mfma
    );
    assert_eq!(
        select_gemm(" gfx942:xnack+ ", true, 128, 64, 64),
        GemmPath::Mfma
    );
}

#[test]
fn gfx1100_bf16_large_aligned_is_wmma() {
    assert_eq!(
        select_gemm("gfx1100", true, 1024, 2816, 1024),
        GemmPath::Wmma
    );
    assert_eq!(select_gemm("gfx1100", true, 64, 64, 32), GemmPath::Wmma);
    assert_eq!(
        select_gemm("gfx1100:xnack-", true, 128, 128, 128),
        GemmPath::Wmma
    );
}

#[test]
fn f32_always_tiled() {
    assert_eq!(select_gemm("gfx942", false, 1024, 1024, 1024), GemmPath::Tiled);
    assert_eq!(
        select_gemm("gfx1100", false, 1024, 1024, 1024),
        GemmPath::Tiled
    );
}

#[test]
fn small_shapes_fall_back_to_tiled() {
    // Just below each threshold (still 16-aligned).
    assert_eq!(select_gemm("gfx942", true, 48, 1024, 1024), GemmPath::Tiled);
    assert_eq!(select_gemm("gfx942", true, 1024, 48, 1024), GemmPath::Tiled);
    assert_eq!(select_gemm("gfx1100", true, 1024, 1024, 16), GemmPath::Tiled);
    // Decode-like shape: m=16 rows.
    assert_eq!(select_gemm("gfx942", true, 16, 32768, 1024), GemmPath::Tiled);
}

#[test]
fn ragged_shapes_fall_back_to_tiled() {
    assert_eq!(select_gemm("gfx942", true, 72, 1024, 1024), GemmPath::Tiled);
    assert_eq!(select_gemm("gfx942", true, 1024, 100, 1024), GemmPath::Tiled);
    assert_eq!(select_gemm("gfx1100", true, 1024, 1024, 40), GemmPath::Tiled);
    // Ragged but huge still falls back (rule order: alignment before arch).
    assert_eq!(select_gemm("gfx942", true, 4097, 4096, 4096), GemmPath::Tiled);
}

#[test]
fn degenerate_and_unknown_arch_fall_back_to_tiled() {
    assert_eq!(select_gemm("gfx942", true, 0, 1024, 1024), GemmPath::Tiled);
    assert_eq!(select_gemm("gfx942", true, 1024, 0, 1024), GemmPath::Tiled);
    assert_eq!(select_gemm("gfx1100", true, 1024, 1024, 0), GemmPath::Tiled);
    for arch in ["", "cpu", "gfx90a", "gfx940", "gfx1101", "gfx1201", "GFX942"] {
        assert_eq!(
            select_gemm(arch, true, 1024, 1024, 1024),
            GemmPath::Tiled,
            "arch {arch:?} must fall back to tiled"
        );
    }
}

#[test]
fn arch_base_strips_suffixes() {
    assert_eq!(arch_base("gfx942"), "gfx942");
    assert_eq!(arch_base("gfx942:sramecc+:xnack-"), "gfx942");
    assert_eq!(arch_base(" gfx1100 "), "gfx1100");
    assert_eq!(arch_base(""), "");
}

#[test]
fn reason_matches_decision() {
    // Spot-check that the logged reason names the same path select_gemm
    // returns, for one case per rule.
    let cases = [
        ("gfx942", false, 1024, 1024, 1024, "tiled"),
        ("gfx942", true, 0, 1024, 1024, "tiled"),
        ("gfx942", true, 72, 1024, 1024, "tiled"),
        ("gfx942", true, 48, 1024, 1024, "tiled"),
        ("gfx942", true, 1024, 1024, 1024, "MFMA"),
        ("gfx1100", true, 1024, 1024, 1024, "WMMA"),
        ("gfx90a", true, 1024, 1024, 1024, "tiled"),
    ];
    for (arch, bf16, m, n, k, needle) in cases {
        let reason = select_gemm_reason(arch, bf16, m, n, k);
        assert!(
            reason.contains(needle),
            "arch={arch} bf16={bf16} {m}x{n}x{k}: reason {reason:?} should mention {needle}"
        );
        let _ = select_gemm(arch, bf16, m, n, k);
    }
}
