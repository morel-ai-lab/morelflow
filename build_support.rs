// Pure ROCm install-prefix discovery logic.
//
// This file is `include!`d by both `build.rs` (which supplies the real
// environment / filesystem) and `tests/build_rocm_path.rs` (which supplies
// fakes), because `#[cfg(test)]` code inside `build.rs` is never run by
// `cargo test`. Everything here is a pure function of its inputs: the
// caller passes an `exists` predicate instead of this code touching the
// filesystem, and environment probing (running `hipconfig`, canonicalizing
// symlinks, scanning `PATH`) happens in `build.rs` before calling in.
// Zero dependencies, like the rest of the crate.
//
// Why this exists: ROCm comes in (at least) two layouts.
//   * Classic: prefix `/opt/rocm`, `bin/hipcc`, `lib/libamdhip64.so`.
//   * pip ROCm SDK: `hipcc` on `PATH` is a shim/symlink in e.g.
//     `/usr/local/bin`, while the real SDK prefix is somewhere like
//     `/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel` with
//     `bin/hipcc` and `lib/libamdhip64.so` under it. Defaulting the
//     prefix to `/opt/rocm` there makes `-lamdhip64` unfindable even
//     though hipcc itself works.
//
// Discovery priority (first candidate whose prefix actually contains
// `lib/libamdhip64.so|.a` or the `lib64/` variant wins):
//   1. `ROCM_PATH` env, explicit.
//   2. Prefix derived from explicit `HIPCC` env (resolved symlink target
//      first, then the path as given), walking up from `bin/`.
//   3. Output of `hipconfig --path`, when hipconfig is available.
//   4. Prefix derived from the `hipcc` found on `PATH` (same derivation;
//      resolving the symlink is what makes the pip SDK layout work).
//   5. `/opt/rocm`.
// If nothing validates, the error lists every location tried and how to
// point the build at a real prefix. There is no silent CPU fallback.

use std::path::{Path, PathBuf};

/// One candidate ROCm prefix plus where it came from (for diagnostics).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RocmCandidate {
    pub prefix: PathBuf,
    pub source: String,
}

/// The winning candidate, with the library search dirs to hand the linker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectedRocm {
    pub prefix: PathBuf,
    pub source: String,
    /// `<prefix>/lib` and, when it exists, `<prefix>/lib64`.
    pub lib_dirs: Vec<PathBuf>,
}

/// Everything discovery needs, gathered by the caller (build.rs) from the
/// real environment. `*_resolved` is the canonicalized (symlink-free) form
/// of the corresponding hipcc path, when canonicalization succeeded.
#[derive(Debug, Default, Clone)]
pub struct RocmDiscoveryInputs {
    pub rocm_path_env: Option<String>,
    pub hipcc_env: Option<String>,
    pub hipcc_env_resolved: Option<PathBuf>,
    /// Parsed output of `hipconfig --path`, if hipconfig ran successfully.
    pub hipconfig_path: Option<PathBuf>,
    /// `hipcc` as found on `PATH` (may be a shim or symlink).
    pub path_hipcc: Option<PathBuf>,
    pub path_hipcc_resolved: Option<PathBuf>,
}

fn non_empty(value: &Option<String>) -> Option<&str> {
    value
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// Candidate prefixes for a hipcc located at `hipcc`: the grandparent
/// directory (`<prefix>` in `<prefix>/bin/hipcc`) and each ancestor above
/// it, nearest first. Walking up (instead of only taking the grandparent)
/// covers wrappers nested deeper inside a prefix; validation against
/// `lib/libamdhip64` is what picks the right level, so extra ancestors
/// are harmless. The filesystem root is excluded and the walk is capped
/// so the "tried" list in error messages stays readable.
pub fn prefix_candidates_from_hipcc(hipcc: &Path) -> Vec<PathBuf> {
    const MAX_ANCESTORS: usize = 6;
    let Some(bin_dir) = hipcc.parent() else {
        return Vec::new();
    };
    let Some(prefix) = bin_dir.parent() else {
        return Vec::new();
    };
    prefix
        .ancestors()
        .filter(|p| p.parent().is_some()) // drop "/" itself
        .take(MAX_ANCESTORS)
        .map(Path::to_path_buf)
        .collect()
}

/// Build the ordered, de-duplicated candidate list from the inputs,
/// following the priority documented at the top of this file. De-dup
/// keeps the highest-priority occurrence of each prefix.
pub fn collect_candidates(inputs: &RocmDiscoveryInputs) -> Vec<RocmCandidate> {
    let mut candidates: Vec<RocmCandidate> = Vec::new();
    let mut push = |prefix: PathBuf, source: String| {
        if !candidates.iter().any(|c| c.prefix == prefix) {
            candidates.push(RocmCandidate { prefix, source });
        }
    };

    // 1. Explicit ROCM_PATH.
    if let Some(rocm_path) = non_empty(&inputs.rocm_path_env) {
        push(PathBuf::from(rocm_path), "ROCM_PATH env".to_string());
    }

    // 2. Derived from explicit HIPCC. Resolved path first: a shim or
    //    symlink's real location is inside the actual prefix, while the
    //    shim's own directory (e.g. /usr/local) is only a guess.
    if let Some(hipcc) = non_empty(&inputs.hipcc_env) {
        if let Some(resolved) = &inputs.hipcc_env_resolved {
            for prefix in prefix_candidates_from_hipcc(resolved) {
                push(
                    prefix,
                    format!("derived from HIPCC={hipcc} (resolved to {})", resolved.display()),
                );
            }
        }
        for prefix in prefix_candidates_from_hipcc(Path::new(hipcc)) {
            push(prefix, format!("derived from HIPCC={hipcc}"));
        }
    }

    // 3. hipconfig --path.
    if let Some(path) = &inputs.hipconfig_path {
        push(path.clone(), "hipconfig --path".to_string());
    }

    // 4. Derived from hipcc on PATH, resolved first (pip SDK layout:
    //    /usr/local/bin/hipcc -> .../_rocm_sdk_devel/bin/hipcc).
    if let Some(hipcc) = &inputs.path_hipcc {
        if let Some(resolved) = &inputs.path_hipcc_resolved {
            if resolved != hipcc {
                for prefix in prefix_candidates_from_hipcc(resolved) {
                    push(
                        prefix,
                        format!(
                            "derived from hipcc on PATH ({} resolved to {})",
                            hipcc.display(),
                            resolved.display()
                        ),
                    );
                }
            }
        }
        for prefix in prefix_candidates_from_hipcc(hipcc) {
            push(
                prefix,
                format!("derived from hipcc on PATH ({})", hipcc.display()),
            );
        }
    }

    // 5. Classic default.
    push(PathBuf::from("/opt/rocm"), "default".to_string());

    candidates
}

/// Does `dir` contain a linkable libamdhip64 (`.so` or `.a`)? A bare
/// versioned `libamdhip64.so.N` does not count: `-lamdhip64` cannot
/// resolve it without the unversioned dev symlink.
fn dir_has_libamdhip64(dir: &Path, exists: &dyn Fn(&Path) -> bool) -> bool {
    exists(&dir.join("libamdhip64.so")) || exists(&dir.join("libamdhip64.a"))
}

/// Library search dirs for a prefix: `lib`, plus `lib64` when it exists.
/// A dir counts as existing if the predicate says so or if it holds
/// libamdhip64 (the latter keeps fake-filesystem tests honest without
/// having to list directories separately).
pub fn candidate_lib_dirs(prefix: &Path, exists: &dyn Fn(&Path) -> bool) -> Vec<PathBuf> {
    ["lib", "lib64"]
        .iter()
        .map(|name| prefix.join(name))
        .filter(|dir| exists(dir) || dir_has_libamdhip64(dir, exists))
        .collect()
}

/// Pick the first candidate whose prefix contains libamdhip64 under
/// `lib/` or `lib64/`. On total failure, return a message listing every
/// location tried (with its source) and how to fix it; build.rs panics
/// with this text.
pub fn select_rocm_prefix(
    candidates: &[RocmCandidate],
    exists: &dyn Fn(&Path) -> bool,
) -> Result<SelectedRocm, String> {
    for candidate in candidates {
        let lib_dirs = candidate_lib_dirs(&candidate.prefix, exists);
        if lib_dirs.iter().any(|dir| dir_has_libamdhip64(dir, exists)) {
            return Ok(SelectedRocm {
                prefix: candidate.prefix.clone(),
                source: candidate.source.clone(),
                lib_dirs,
            });
        }
    }

    let mut message = String::from(
        "MoreLFlow rocm feature: could not find a ROCm install prefix \
         containing lib/libamdhip64.so (or .a, or the lib64/ variant).\n\
         Tried, in priority order:\n",
    );
    for candidate in candidates {
        message.push_str(&format!(
            "  - {} ({})\n",
            candidate.prefix.display(),
            candidate.source
        ));
    }
    message.push_str(
        "Set ROCM_PATH to your ROCm prefix (the directory containing \
         lib/libamdhip64.so; for the pip ROCm SDK that is e.g. \
         /usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel), \
         or set HIPCC to the full path of the hipcc inside that prefix. \
         There is no silent CPU fallback.",
    );
    Err(message)
}

/// Linker rpath arguments for the selected prefix's library dirs.
///
/// Finding libamdhip64 at *link* time (via `rustc-link-search`) is
/// not enough: a pip-SDK prefix is not in the loader cache, so the
/// produced binary dies at exec with "libamdhip64.so: cannot open
/// shared object file" unless the prefix's lib dir is baked in as
/// an rpath (or the user exports LD_LIBRARY_PATH). One
/// `-Wl,-rpath,<dir>` per lib dir, in the same order as the link
/// search dirs. Pure function so the fake-SDK test can pin the
/// exact arguments without a linker.
pub fn rpath_link_args(lib_dirs: &[PathBuf]) -> Vec<String> {
    lib_dirs
        .iter()
        .map(|dir| format!("-Wl,-rpath,{}", dir.display()))
        .collect()
}

/// Which hipcc binary to compile kernels with: explicit `HIPCC` wins,
/// then `<prefix>/bin/hipcc` when it exists, else bare `hipcc` (PATH
/// lookup at spawn time; a spawn failure there is reported by build.rs).
pub fn choose_hipcc(
    hipcc_env: Option<&str>,
    prefix: &Path,
    exists: &dyn Fn(&Path) -> bool,
) -> PathBuf {
    if let Some(hipcc) = hipcc_env.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(hipcc);
    }
    let in_prefix = prefix.join("bin/hipcc");
    if exists(&in_prefix) {
        return in_prefix;
    }
    PathBuf::from("hipcc")
}

/// Find `name` in a `PATH`-style string using the `exists` predicate.
/// Empty entries (which Unix treats as the current directory) are
/// skipped on purpose: silently compiling kernels with `./hipcc` from
/// whatever directory cargo was invoked in would be a nasty surprise.
pub fn find_on_path(
    path_var: &str,
    name: &str,
    exists: &dyn Fn(&Path) -> bool,
) -> Option<PathBuf> {
    path_var
        .split(':')
        .filter(|entry| !entry.is_empty())
        .map(|entry| Path::new(entry).join(name))
        .find(|candidate| exists(candidate))
}

/// Parse `hipconfig --path` stdout: the first non-empty line, trimmed.
/// (hipconfig prints just the prefix, but be forgiving about stray
/// blank lines or trailing whitespace.)
pub fn parse_hipconfig_path(stdout: &str) -> Option<PathBuf> {
    stdout
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(PathBuf::from)
}
