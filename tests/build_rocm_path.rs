//! Tests for the pure ROCm prefix discovery logic in `build_support.rs`
//! (the same file `build.rs` includes). The filesystem is faked with a
//! set of existing paths, so both ROCm layouts — classic `/opt/rocm`
//! and the pip SDK (`_rocm_sdk_devel`) — are exercised without a GPU,
//! hipcc, or a real ROCm install.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[allow(dead_code)]
mod build_support {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/build_support.rs"));
}

use build_support::{
    choose_hipcc, collect_candidates, find_on_path, parse_hipconfig_path,
    prefix_candidates_from_hipcc, rpath_link_args, select_rocm_prefix, RocmDiscoveryInputs,
};

/// Fake filesystem: `exists` answers from a fixed set of paths.
fn fake_fs(paths: &[&str]) -> impl Fn(&Path) -> bool {
    let set: HashSet<PathBuf> = paths.iter().map(PathBuf::from).collect();
    move |p: &Path| set.contains(p)
}

fn select(
    inputs: &RocmDiscoveryInputs,
    fs: &[&str],
) -> Result<build_support::SelectedRocm, String> {
    select_rocm_prefix(&collect_candidates(inputs), &fake_fs(fs))
}

const PIP_SDK: &str = "/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel";

#[test]
fn classic_opt_rocm_layout_via_path_hipcc() {
    let inputs = RocmDiscoveryInputs {
        path_hipcc: Some(PathBuf::from("/opt/rocm/bin/hipcc")),
        path_hipcc_resolved: Some(PathBuf::from("/opt/rocm/bin/hipcc")),
        ..Default::default()
    };
    let selected = select(&inputs, &["/opt/rocm/lib/libamdhip64.so"]).unwrap();
    assert_eq!(selected.prefix, PathBuf::from("/opt/rocm"));
    assert_eq!(selected.lib_dirs, vec![PathBuf::from("/opt/rocm/lib")]);
}

#[test]
fn classic_opt_rocm_layout_as_last_resort_default() {
    // No env, no hipconfig, no hipcc on PATH: /opt/rocm still validates.
    let inputs = RocmDiscoveryInputs::default();
    let selected = select(&inputs, &["/opt/rocm/lib/libamdhip64.so"]).unwrap();
    assert_eq!(selected.prefix, PathBuf::from("/opt/rocm"));
    assert_eq!(selected.source, "default");
}

#[test]
fn pip_sdk_layout_via_resolved_path_hipcc_shim() {
    // hipcc on PATH is a shim/symlink in /usr/local/bin; its real path
    // lives inside the pip SDK prefix, whose lib/ holds libamdhip64.
    let inputs = RocmDiscoveryInputs {
        path_hipcc: Some(PathBuf::from("/usr/local/bin/hipcc")),
        path_hipcc_resolved: Some(PathBuf::from(format!("{PIP_SDK}/bin/hipcc"))),
        ..Default::default()
    };
    let selected = select(&inputs, &[&format!("{PIP_SDK}/lib/libamdhip64.so")]).unwrap();
    assert_eq!(selected.prefix, PathBuf::from(PIP_SDK));
    assert_eq!(selected.lib_dirs, vec![PathBuf::from(format!("{PIP_SDK}/lib"))]);
    assert!(
        selected.source.contains("resolved to"),
        "source should explain the derivation: {}",
        selected.source
    );
}

#[test]
fn pip_sdk_layout_via_hipconfig_when_shim_unresolvable() {
    // Shim is a wrapper script (canonicalizes to itself), so derivation
    // from /usr/local/bin finds nothing; hipconfig --path saves us.
    let inputs = RocmDiscoveryInputs {
        hipconfig_path: Some(PathBuf::from(PIP_SDK)),
        path_hipcc: Some(PathBuf::from("/usr/local/bin/hipcc")),
        path_hipcc_resolved: Some(PathBuf::from("/usr/local/bin/hipcc")),
        ..Default::default()
    };
    let selected = select(&inputs, &[&format!("{PIP_SDK}/lib/libamdhip64.so")]).unwrap();
    assert_eq!(selected.prefix, PathBuf::from(PIP_SDK));
    assert_eq!(selected.source, "hipconfig --path");
}

#[test]
fn explicit_rocm_path_wins_over_everything() {
    let inputs = RocmDiscoveryInputs {
        rocm_path_env: Some("/custom/rocm".to_string()),
        hipcc_env: Some(format!("{PIP_SDK}/bin/hipcc")),
        hipconfig_path: Some(PathBuf::from(PIP_SDK)),
        path_hipcc: Some(PathBuf::from("/opt/rocm/bin/hipcc")),
        ..Default::default()
    };
    let selected = select(
        &inputs,
        &[
            "/custom/rocm/lib/libamdhip64.so",
            &format!("{PIP_SDK}/lib/libamdhip64.so"),
            "/opt/rocm/lib/libamdhip64.so",
        ],
    )
    .unwrap();
    assert_eq!(selected.prefix, PathBuf::from("/custom/rocm"));
    assert_eq!(selected.source, "ROCM_PATH env");
}

#[test]
fn invalid_explicit_rocm_path_falls_through() {
    // ROCM_PATH set but pointing at a prefix without libamdhip64 must
    // not mask a working install found later in the priority order.
    let inputs = RocmDiscoveryInputs {
        rocm_path_env: Some("/nonexistent/rocm".to_string()),
        path_hipcc: Some(PathBuf::from("/usr/local/bin/hipcc")),
        path_hipcc_resolved: Some(PathBuf::from(format!("{PIP_SDK}/bin/hipcc"))),
        ..Default::default()
    };
    let selected = select(&inputs, &[&format!("{PIP_SDK}/lib/libamdhip64.so")]).unwrap();
    assert_eq!(selected.prefix, PathBuf::from(PIP_SDK));
}

#[test]
fn explicit_hipcc_derivation_beats_hipconfig() {
    let inputs = RocmDiscoveryInputs {
        hipcc_env: Some("/usr/local/bin/hipcc".to_string()),
        hipcc_env_resolved: Some(PathBuf::from(format!("{PIP_SDK}/bin/hipcc"))),
        hipconfig_path: Some(PathBuf::from("/opt/rocm")),
        ..Default::default()
    };
    let selected = select(
        &inputs,
        &[
            &format!("{PIP_SDK}/lib/libamdhip64.so"),
            "/opt/rocm/lib/libamdhip64.so",
        ],
    )
    .unwrap();
    assert_eq!(selected.prefix, PathBuf::from(PIP_SDK));
    assert!(selected.source.contains("HIPCC="), "{}", selected.source);
}

#[test]
fn lib64_and_static_archive_layouts_validate() {
    let inputs = RocmDiscoveryInputs {
        rocm_path_env: Some("/opt/rocm".to_string()),
        ..Default::default()
    };
    // lib64-only, static archive only.
    let selected = select(&inputs, &["/opt/rocm/lib64/libamdhip64.a"]).unwrap();
    assert_eq!(selected.prefix, PathBuf::from("/opt/rocm"));
    assert_eq!(selected.lib_dirs, vec![PathBuf::from("/opt/rocm/lib64")]);

    // Both lib and lib64 present: both go on the link search path.
    let selected = select(
        &inputs,
        &["/opt/rocm/lib", "/opt/rocm/lib64", "/opt/rocm/lib/libamdhip64.so"],
    )
    .unwrap();
    assert_eq!(
        selected.lib_dirs,
        vec![
            PathBuf::from("/opt/rocm/lib"),
            PathBuf::from("/opt/rocm/lib64")
        ]
    );
}

#[test]
fn versioned_only_libamdhip64_does_not_validate() {
    // -lamdhip64 cannot resolve libamdhip64.so.6 alone; treating it as
    // valid would just move the failure to link time with a worse error.
    let inputs = RocmDiscoveryInputs::default();
    let err = select(&inputs, &["/opt/rocm/lib/libamdhip64.so.6"]).unwrap_err();
    assert!(err.contains("/opt/rocm"), "{err}");
}

#[test]
fn all_missing_error_lists_every_location_and_the_fix() {
    let inputs = RocmDiscoveryInputs {
        rocm_path_env: Some("/custom/rocm".to_string()),
        hipcc_env: Some("/tools/bin/hipcc".to_string()),
        hipconfig_path: Some(PathBuf::from(PIP_SDK)),
        path_hipcc: Some(PathBuf::from("/usr/local/bin/hipcc")),
        path_hipcc_resolved: Some(PathBuf::from("/usr/local/bin/hipcc")),
        ..Default::default()
    };
    let err = select(&inputs, &[]).unwrap_err();
    for expected in [
        "/custom/rocm",   // ROCM_PATH
        "/tools",         // derived from HIPCC
        PIP_SDK,          // hipconfig --path
        "/usr/local",     // derived from PATH hipcc
        "/opt/rocm",      // default
        "ROCM_PATH",      // the fix
        "HIPCC",          // the other fix
        "libamdhip64",
        "no silent CPU fallback",
    ] {
        assert!(err.contains(expected), "error missing {expected:?}:\n{err}");
    }
    // Priority order is preserved in the listing.
    let pos = |needle: &str| err.find(needle).unwrap();
    assert!(pos("/custom/rocm") < pos(PIP_SDK));
    assert!(pos(PIP_SDK) < pos("/opt/rocm (default)"));
}

#[test]
fn candidates_are_deduplicated_keeping_highest_priority() {
    let inputs = RocmDiscoveryInputs {
        rocm_path_env: Some("/opt/rocm".to_string()),
        path_hipcc: Some(PathBuf::from("/opt/rocm/bin/hipcc")),
        ..Default::default()
    };
    let candidates = collect_candidates(&inputs);
    let opt_rocm: Vec<_> = candidates
        .iter()
        .filter(|c| c.prefix == Path::new("/opt/rocm"))
        .collect();
    assert_eq!(opt_rocm.len(), 1);
    assert_eq!(opt_rocm[0].source, "ROCM_PATH env");
}

#[test]
fn empty_env_values_are_treated_as_unset() {
    let inputs = RocmDiscoveryInputs {
        rocm_path_env: Some("  ".to_string()),
        hipcc_env: Some(String::new()),
        ..Default::default()
    };
    let candidates = collect_candidates(&inputs);
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].prefix, PathBuf::from("/opt/rocm"));
}

#[test]
fn prefix_candidates_walk_up_from_bin() {
    assert_eq!(
        prefix_candidates_from_hipcc(Path::new("/opt/rocm/bin/hipcc")),
        vec![PathBuf::from("/opt/rocm"), PathBuf::from("/opt")]
    );
    // Relative or root-level hipcc has no derivable prefix.
    assert!(prefix_candidates_from_hipcc(Path::new("hipcc")).is_empty());
    assert!(prefix_candidates_from_hipcc(Path::new("/hipcc")).is_empty());
}

#[test]
fn choose_hipcc_priority() {
    let fs = fake_fs(&["/opt/rocm/bin/hipcc"]);
    // Explicit HIPCC always wins.
    assert_eq!(
        choose_hipcc(Some("/elsewhere/hipcc"), Path::new("/opt/rocm"), &fs),
        PathBuf::from("/elsewhere/hipcc")
    );
    // Then the selected prefix's own hipcc.
    assert_eq!(
        choose_hipcc(None, Path::new("/opt/rocm"), &fs),
        PathBuf::from("/opt/rocm/bin/hipcc")
    );
    // Then bare PATH lookup.
    assert_eq!(
        choose_hipcc(None, Path::new(PIP_SDK), &fs),
        PathBuf::from("hipcc")
    );
}

#[test]
fn find_on_path_skips_empty_entries() {
    let fs = fake_fs(&["/usr/local/bin/hipcc", "./hipcc"]);
    assert_eq!(
        find_on_path("/opt/rocm/bin:/usr/local/bin", "hipcc", &fs),
        Some(PathBuf::from("/usr/local/bin/hipcc"))
    );
    // Leading empty entry must not resolve to ./hipcc.
    assert_eq!(find_on_path(":/nowhere", "hipcc", &fs), None);
    assert_eq!(find_on_path("", "hipcc", &fs), None);
}

#[test]
fn parse_hipconfig_path_takes_first_non_empty_line() {
    assert_eq!(
        parse_hipconfig_path("/opt/rocm\n"),
        Some(PathBuf::from("/opt/rocm"))
    );
    assert_eq!(
        parse_hipconfig_path("\n  /opt/rocm  \n"),
        Some(PathBuf::from("/opt/rocm"))
    );
    assert_eq!(parse_hipconfig_path(""), None);
    assert_eq!(parse_hipconfig_path("\n\n"), None);
}

#[test]
fn rpath_args_cover_selected_lib_dirs_in_order() {
    // pip SDK: the whole point — the prefix lib dir must reach the
    // linker as rpath or the binary cannot find libamdhip64 at exec.
    let inputs = RocmDiscoveryInputs {
        path_hipcc: Some(PathBuf::from("/usr/local/bin/hipcc")),
        path_hipcc_resolved: Some(PathBuf::from(format!("{PIP_SDK}/bin/hipcc"))),
        ..Default::default()
    };
    let selected = select(&inputs, &[&format!("{PIP_SDK}/lib/libamdhip64.so")]).unwrap();
    assert_eq!(
        rpath_link_args(&selected.lib_dirs),
        vec![format!("-Wl,-rpath,{PIP_SDK}/lib")]
    );

    // lib + lib64 both present: both rpaths, lib first (same order
    // as the link-search dirs build.rs emits).
    assert_eq!(
        rpath_link_args(&[
            PathBuf::from("/opt/rocm/lib"),
            PathBuf::from("/opt/rocm/lib64"),
        ]),
        vec![
            "-Wl,-rpath,/opt/rocm/lib".to_string(),
            "-Wl,-rpath,/opt/rocm/lib64".to_string(),
        ]
    );
    assert!(rpath_link_args(&[]).is_empty());
}
