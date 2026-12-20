//! GEMM path selection: pure logic, no dependency on the rest of the crate.
//!
//! Wired into `src/rocm.rs` dispatch (`gemm_bf16`): the arch string is
//! the build-time `MOREL_FLOW_ARCH` injected by build.rs
//! (`rocm::BUILD_ARCH`), so selection always matches the arch the
//! kernels were compiled for; [`select_gemm`] is called per GEMM. The three paths are
//! all hand-written HIP (never rocBLAS):
//!
//! * [`GemmPath::Tiled`] — shared-memory tiled GEMM in
//!   `kernels/hip/morel_flow_kernels.hip` (`morel_flow_gemm_f32` /
//!   `morel_flow_gemm_bf16`). Arbitrary m/n/k, f32 or bf16. This is the
//!   correctness baseline and the universal fallback.
//! * [`GemmPath::Mfma`] — CDNA3 MFMA GEMM in
//!   `kernels/hip/morel_flow_matrix.hip` (`morel_flow_gemm_mfma_bf16`),
//!   gfx942 only, bf16 in / f32 accumulate+out.
//! * [`GemmPath::Wmma`] — RDNA3 WMMA GEMM in the same file
//!   (`morel_flow_gemm_wmma_bf16`), gfx1100 only, bf16 in / f32 out.
//!
//! Selection rules (in order):
//! 1. Non-bf16 input always takes `Tiled` (MFMA/WMMA kernels here are
//!    bf16-only; an f32 MFMA variant does not exist yet).
//! 2. Degenerate shapes (any dim 0) take `Tiled`; the host wrapper decides
//!    whether that is a no-op or an error, selection does not invent one.
//! 3. Shapes not divisible by the 16x16x16 matrix-core tile take `Tiled`.
//!    The MFMA/WMMA kernels zero-fill boundaries and are *correct* for any
//!    shape, but padded fragments waste matrix-core cycles and the tiled
//!    kernel's 32x32 block handles ragged edges with less waste. Keeping
//!    ragged shapes on the baseline also limits the unverified-on-GPU code
//!    paths to the shapes they were designed for.
//! 4. Small shapes take `Tiled`: below a 64x64 output tile or k < 32 the
//!    matrix-core kernels' 64x64 block tile underfills the device and the
//!    launch/LDS overhead dominates; the 32x32 tiled kernel is the better
//!    fit. (Heuristic, not a measured threshold — no GPU numbers exist
//!    yet; revisit after BENCHMARK.md protocol runs.)
//! 5. Otherwise: gfx942 -> `Mfma`, gfx1100 -> `Wmma`, anything else
//!    (unknown arch, gfx90a, RDNA4, CPU, empty string) -> `Tiled`.
//!
//! Arch matching is exact and lowercase, as reported by
//! `gcnArchName`; feature suffixes after `:` (`:xnack-`, `:sramecc+`) are
//! stripped before comparing. Other CDNA3/RDNA3 steppings (gfx940/941,
//! gfx1101-1103, gfx1150+) deliberately fall back to `Tiled` for now: the
//! kernels' runtime arch check accepts some of them, but selection stays
//! conservative until each arch is verified on hardware.

/// Which hand-written GEMM kernel to launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmPath {
    /// Shared-memory tiled GEMM (f32 or bf16, arbitrary shape).
    Tiled,
    /// CDNA3 MFMA GEMM (gfx942, bf16 only).
    Mfma,
    /// RDNA3 WMMA GEMM (gfx1100, bf16 only).
    Wmma,
}

/// Matrix-core tile edge; m, n and k must all be multiples of this for the
/// MFMA/WMMA paths (rule 3).
pub const MATRIX_TILE: usize = 16;
/// Minimum m and n for the matrix-core paths (rule 4): one full 64x64
/// block tile of the MFMA/WMMA kernels.
pub const MIN_MATRIX_MN: usize = 64;
/// Minimum k for the matrix-core paths (rule 4): at least two 16-wide
/// K-steps so fragment/LDS setup amortizes.
pub const MIN_MATRIX_K: usize = 32;

/// Strip `gcnArchName` feature suffixes: `"gfx942:sramecc+:xnack-"` ->
/// `"gfx942"`. Also trims surrounding whitespace. No case folding: HIP
/// reports lowercase, and silently accepting `"GFX942"` would hide a
/// caller bug (it falls back to `Tiled`, which is always correct).
pub fn arch_base(arch: &str) -> &str {
    let arch = arch.trim();
    match arch.find(':') {
        Some(idx) => &arch[..idx],
        None => arch,
    }
}

/// Pick the GEMM kernel for `arch` (a `gcnArchName` string), input dtype
/// and shape `m x k @ k x n`. See the module docs for the rules.
pub fn select_gemm(arch: &str, dtype_is_bf16: bool, m: usize, n: usize, k: usize) -> GemmPath {
    if !dtype_is_bf16 {
        return GemmPath::Tiled;
    }
    if m == 0 || n == 0 || k == 0 {
        return GemmPath::Tiled;
    }
    if m % MATRIX_TILE != 0 || n % MATRIX_TILE != 0 || k % MATRIX_TILE != 0 {
        return GemmPath::Tiled;
    }
    if m < MIN_MATRIX_MN || n < MIN_MATRIX_MN || k < MIN_MATRIX_K {
        return GemmPath::Tiled;
    }
    match arch_base(arch) {
        "gfx942" => GemmPath::Mfma,
        "gfx1100" => GemmPath::Wmma,
        _ => GemmPath::Tiled,
    }
}

/// Human-readable reason for the [`select_gemm`] decision, for dispatch
/// logging. Kept in lockstep with `select_gemm` by construction: it
/// re-derives the first rule that fired.
pub fn select_gemm_reason(
    arch: &str,
    dtype_is_bf16: bool,
    m: usize,
    n: usize,
    k: usize,
) -> &'static str {
    if !dtype_is_bf16 {
        return "f32 input: MFMA/WMMA kernels are bf16-only, tiled GEMM";
    }
    if m == 0 || n == 0 || k == 0 {
        return "degenerate shape: tiled GEMM (host decides no-op vs error)";
    }
    if m % MATRIX_TILE != 0 || n % MATRIX_TILE != 0 || k % MATRIX_TILE != 0 {
        return "shape not divisible by 16: tiled GEMM handles ragged edges";
    }
    if m < MIN_MATRIX_MN || n < MIN_MATRIX_MN || k < MIN_MATRIX_K {
        return "small shape (<64x64 or k<32): tiled GEMM, matrix-core tile underfills";
    }
    match arch_base(arch) {
        "gfx942" => "gfx942 + bf16 + aligned large shape: MFMA GEMM",
        "gfx1100" => "gfx1100 + bf16 + aligned large shape: WMMA GEMM",
        _ => "unknown/unsupported arch for matrix cores: tiled GEMM",
    }
}

// ---------------------------------------------------------------------------
// Block/wave configuration tiers (30k tok/s path).
//
// The matrix kernels (kernels/hip/morel_flow_matrix.hip) are templated on
// the block tile; this table picks the instantiation by shape. It is pure
// logic so the choice is unit-tested on CPU and identical in dispatch
// (src/rocm.rs passes `config.code()` to the *_ex entry points) and in
// logs. Heuristics, NOT measured thresholds — no GPU numbers exist yet;
// retune after the BENCHMARK.md protocol runs on the W7900D.
//
// Rationale per tier (wave tile is always 32x32 = 2x2 matrix instructions
// per k-step, so each wave reuses every A/B fragment twice):
// * 128x128 (WMMA only, 512 threads): the training GEMMs. M is the token
//   count (16,384 at seq2048/mb8) and N is 1024..32768, so both dims are
//   huge; the largest tile maximizes fragment reuse per LDS byte and
//   halves panel reloads vs 64x64. MFMA wave64 would need 1024 threads
//   for 128x128, so gfx942 caps at 128x64 / 64x128 (512 threads).
// * 128x64 / 64x128: one dim large, the other moderate (e.g. dW shapes
//   M=out_features, N=in_features, K=tokens; head dA M=tokens, N=d).
// * 64x64 (128 WMMA / 256 MFMA threads): everything else that still
//   qualifies for matrix cores; also the only tier when a dim is < 128
//   (a 128 tile would waste half its lanes on boundary zero-fill).
// k does not change the tier except through select_gemm's MIN_MATRIX_K:
// panel depth is fixed at BK=32 (two 16-wide matrix k-steps) with two
// LDS stages (double buffering) in every tier.
// ---------------------------------------------------------------------------

/// Block tile configuration for the matrix-core GEMM kernels.
/// `code()` is the wire value passed to the HIP `*_ex` entry points;
/// keep it in lockstep with `morel_flow_matrix.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmConfig {
    /// 64x64 block tile.
    Tile64x64,
    /// 128 rows x 64 cols block tile.
    Tile128x64,
    /// 64 rows x 128 cols block tile.
    Tile64x128,
    /// 128x128 block tile (WMMA/gfx1100 only; MFMA falls back to
    /// 128x64 in the HIP entry point, never silently wrong).
    Tile128x128,
}

impl GemmConfig {
    /// Wire code for the HIP entry points (0..=3).
    pub fn code(self) -> i32 {
        match self {
            GemmConfig::Tile64x64 => 0,
            GemmConfig::Tile128x64 => 1,
            GemmConfig::Tile64x128 => 2,
            GemmConfig::Tile128x128 => 3,
        }
    }

    /// (block_m, block_n) output tile.
    pub fn block_tile(self) -> (usize, usize) {
        match self {
            GemmConfig::Tile64x64 => (64, 64),
            GemmConfig::Tile128x64 => (128, 64),
            GemmConfig::Tile64x128 => (64, 128),
            GemmConfig::Tile128x128 => (128, 128),
        }
    }

    /// K panel depth (two 16-wide matrix steps) and LDS stage count
    /// (double buffering) shared by every tier.
    pub fn panel_k(self) -> usize {
        32
    }
    pub fn stages(self) -> usize {
        2
    }
}

/// Pick the block tile for a matrix-core GEMM of shape `m x k @ k x n`
/// on `arch`, honouring the `MOREL_FLOW_GEMM_CFG` environment override
/// (see [`parse_gemm_cfg_env`]). Only meaningful when
/// [`select_gemm_ex`] returned `Mfma` or `Wmma`; for tiled shapes it
/// still returns a sane 64x64.
pub fn select_gemm_config(arch: &str, m: usize, n: usize, k: usize) -> GemmConfig {
    match gemm_cfg_env_override() {
        GemmCfgOverride::Tile(cfg) => cfg,
        _ => select_gemm_config_auto(arch, m, n, k),
    }
}

/// The shape-table choice with no environment override. Pure logic;
/// this is what the unit tests pin down.
pub fn select_gemm_config_auto(arch: &str, m: usize, n: usize, k: usize) -> GemmConfig {
    let _ = k; // panel depth is fixed; see module notes above.
    let big_m = m >= 128;
    let big_n = n >= 128;
    // Output elements: below ~256K the grid of 128-tiles gets too small
    // to fill 96 CUs (e.g. 128x128 output = 1 block), so stay at 64x64
    // unless the shape is clearly a training GEMM.
    let huge = m.saturating_mul(n) >= 1 << 18;
    match (big_m, big_n, huge) {
        (true, true, true) => match arch_base(arch) {
            // MFMA wave64: 128x128 would be 1024 threads/block.
            "gfx942" => {
                if m >= n {
                    GemmConfig::Tile128x64
                } else {
                    GemmConfig::Tile64x128
                }
            }
            _ => GemmConfig::Tile128x128,
        },
        (true, false, true) => GemmConfig::Tile128x64,
        (false, true, true) => GemmConfig::Tile64x128,
        _ => GemmConfig::Tile64x64,
    }
}

/// Whether the matrix kernels may take a `trans_a` / batched GEMM,
/// honouring the `MOREL_FLOW_GEMM_CFG` environment override (see
/// [`parse_gemm_cfg_env`]): `tiled` forces the baseline kernel, a
/// tile value (`64x64` etc.) forces the matrix kernel at that tile
/// whenever arch/dtype/dims allow it at all (the matrix kernels
/// zero-fill boundaries, so ragged/small shapes stay correct — that
/// is the point of the override: A/B the tile table on hardware
/// without recompiling).
pub fn select_gemm_ex(
    arch: &str,
    dtype_is_bf16: bool,
    m: usize,
    n: usize,
    k: usize,
    batch: usize,
) -> GemmPath {
    apply_gemm_cfg_override(
        gemm_cfg_env_override(),
        arch,
        dtype_is_bf16,
        m,
        n,
        k,
        batch,
    )
}

/// [`select_gemm_ex`] with no environment override. Same
/// alignment/size rules as [`select_gemm`]; trans_a and batching
/// only change panel-load addressing (batch is grid.z with element
/// strides, 0 = broadcast), never the fragment math, so they do not
/// narrow eligibility. `batch` is the flattened batch count and must
/// fit gridDim.z.
pub fn select_gemm_ex_auto(
    arch: &str,
    dtype_is_bf16: bool,
    m: usize,
    n: usize,
    k: usize,
    batch: usize,
) -> GemmPath {
    if batch == 0 || batch > 65535 {
        return GemmPath::Tiled;
    }
    select_gemm(arch, dtype_is_bf16, m, n, k)
}

// ---------------------------------------------------------------------------
// Environment override for A/B sweeps (MOREL_FLOW_GEMM_CFG).
//
// Read once per process (dispatch calls selection per GEMM; getenv per
// call would be host overhead on the launch path). Changing the
// variable therefore needs a process restart — fine for bench sweeps,
// which are one process per configuration anyway.
//
//   unset / "auto"   shape table above (default, unchanged behaviour)
//   "tiled"          force the shared-memory tiled GEMM everywhere
//   "64x64" | "128x64" | "64x128" | "128x128"
//                    force the matrix kernel at that block tile for
//                    every bf16 GEMM the arch supports, including
//                    ragged/small shapes the table routes to tiled
//                    (matrix kernels bounds-check, so this is a
//                    performance experiment, never a correctness one;
//                    on gfx942 "128x128" still maps to 128x64 inside
//                    the HIP entry point, as documented there)
// Anything else: warn once on stderr and fall back to auto — a typo in
// a sweep script must not silently benchmark the wrong thing, but it
// also must not crash a training run.
// ---------------------------------------------------------------------------

/// Parsed `MOREL_FLOW_GEMM_CFG` value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmCfgOverride {
    /// Shape table (default).
    Auto,
    /// Force the tiled baseline kernel.
    ForceTiled,
    /// Force the matrix kernel at this block tile.
    Tile(GemmConfig),
}

/// Parse a `MOREL_FLOW_GEMM_CFG` value. Pure; `Err` carries the
/// offending string for the caller's warning.
pub fn parse_gemm_cfg_env(value: &str) -> Result<GemmCfgOverride, String> {
    match value.trim() {
        "" | "auto" => Ok(GemmCfgOverride::Auto),
        "tiled" => Ok(GemmCfgOverride::ForceTiled),
        "64x64" => Ok(GemmCfgOverride::Tile(GemmConfig::Tile64x64)),
        "128x64" => Ok(GemmCfgOverride::Tile(GemmConfig::Tile128x64)),
        "64x128" => Ok(GemmCfgOverride::Tile(GemmConfig::Tile64x128)),
        "128x128" => Ok(GemmCfgOverride::Tile(GemmConfig::Tile128x128)),
        other => Err(format!(
            "unknown MOREL_FLOW_GEMM_CFG '{other}' (expected auto, tiled, \
             64x64, 128x64, 64x128 or 128x128); using auto"
        )),
    }
}

/// The process-wide override, read from the environment once.
pub fn gemm_cfg_env_override() -> GemmCfgOverride {
    static OVERRIDE: std::sync::OnceLock<GemmCfgOverride> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| match std::env::var("MOREL_FLOW_GEMM_CFG") {
        Ok(v) => match parse_gemm_cfg_env(&v) {
            Ok(o) => o,
            Err(msg) => {
                eprintln!("MoreLFlow: {msg}");
                GemmCfgOverride::Auto
            }
        },
        Err(_) => GemmCfgOverride::Auto,
    })
}

/// Apply an override to the auto choice. Pure (the env read lives in
/// [`gemm_cfg_env_override`]), so the semantics are unit-tested
/// without touching process environment.
pub fn apply_gemm_cfg_override(
    over: GemmCfgOverride,
    arch: &str,
    dtype_is_bf16: bool,
    m: usize,
    n: usize,
    k: usize,
    batch: usize,
) -> GemmPath {
    match over {
        GemmCfgOverride::Auto => select_gemm_ex_auto(arch, dtype_is_bf16, m, n, k, batch),
        GemmCfgOverride::ForceTiled => GemmPath::Tiled,
        GemmCfgOverride::Tile(_) => {
            // Forced tile: matrix kernel whenever it can run at all.
            // f32, degenerate dims, bad batch and unknown arch still
            // take tiled — the override tunes, it does not invent a
            // kernel that does not exist.
            if !dtype_is_bf16 || m == 0 || n == 0 || k == 0 || batch == 0 || batch > 65535 {
                return GemmPath::Tiled;
            }
            match arch_base(arch) {
                "gfx942" => GemmPath::Mfma,
                "gfx1100" => GemmPath::Wmma,
                _ => GemmPath::Tiled,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Occupancy arithmetic for the GEMM tiers (analysis, not measured).
//
// LDS per block = stages(2) * (BM + BN) rows * stride(BK+4=36) bf16.
// RDNA3 (gfx1100) has 64 KiB LDS per CU; CDNA3 (gfx942) 64 KiB per CU
// as well. Blocks/CU below is the LDS limit only — registers and the
// wave limit can bind first, which is exactly what the on-card sweep
// (MOREL_FLOW_GEMM_CFG=64x64/128x64/64x128/128x128/tiled) measures.
//
//   tile     threads(WMMA/MFMA)  LDS     blocks/CU(LDS)  waves/CU
//   64x64    128 / 256           18.0K   3               12 / 12
//   128x64   256 / 512           27.0K   2               16 / 16
//   64x128   256 / 512           27.0K   2               16 / 16
//   128x128  512 / (128x64)      36.0K   1               16
//
// Training shapes (seq2048/mb8, M=16384 tokens; seq4096/mb4 same M):
// every Linear fwd/dA/dW and the tied head land in 128x128 by the
// table (see tests). The open question for the sweep is whether
// 128x128's fragment reuse beats 64x128's two resident blocks on
// shapes whose grid is small in one dim (dW of wo/down: M=1024,
// N=1024/2816 -> grid 8x8 / 8x22 blocks at 128x128, far under 96
// CUs; 64x64 quadruples the grid). If dW shapes profile badly, the
// fix is a grid-size term in select_gemm_config_auto, not a new
// kernel.
// ---------------------------------------------------------------------------

/// LDS bytes per block for a config tier (both stages, padded
/// stride). Mirrors `kernels/hip/morel_flow_matrix.hip`.
pub fn gemm_lds_bytes(config: GemmConfig) -> usize {
    let (bm, bn) = config.block_tile();
    config.stages() * (bm + bn) * (config.panel_k() + 4) * 2
}

/// Threads per block for a config tier on `arch` (wave32 WMMA /
/// wave64 MFMA; unknown arch reports the WMMA count).
pub fn gemm_threads(arch: &str, config: GemmConfig) -> usize {
    let (bm, bn) = config.block_tile();
    let waves = (bm / 32) * (bn / 32);
    waves * if arch_base(arch) == "gfx942" { 64 } else { 32 }
}

/// LDS-limited resident blocks per CU (64 KiB LDS on both target
/// archs). Upper bound only; registers/waves may bind first.
pub fn gemm_blocks_per_cu_lds(config: GemmConfig) -> usize {
    (64 * 1024) / gemm_lds_bytes(config).max(1)
}

// ---------------------------------------------------------------------------
// Delta fused-kernel configuration tiers (MOREL_FLOW_DELTA_CFG).
//
// The fused delta chunkwise kernels (kernels/hip/morel_flow_kernels.hip)
// run one 256-thread block per (batch, head). LDS is allocated at the
// compile-time maxima (chunk 128, head dim 64) regardless of the
// actual chunk/dh, so occupancy does not improve for smaller shapes
// until a templated small-shape instantiation exists (future work,
// listed in the sweep notes).
//
// Forward LDS (default): state 64x65 f32 = 16.6K, e_tile 128x65 f32 =
// 33.3K, gates/rows ~3K, partials 4K  =>  ~57.1K total.
// Backward LDS (default): state + dstate 33.3K, gate/scratch arrays
// ~4K, partials 1K  =>  ~38.4K total.
// RDNA3 LDS is 64 KiB/CU, so BOTH kernels are limited to 1 resident
// block/CU by LDS. At the training shape (mb8 x heads16 = 128 blocks
// on 96 CUs) that means a second wave of 32 blocks runs after the
// first 96 finish — up to ~25% of the kernel's wall time is tail.
// seq does not change occupancy (chunks loop inside the block);
// batch*heads is the grid.
//
// Lean variants (exact same f32 values, different storage):
//   forward: e rows live in the already-saved e_saved global buffer
//     instead of LDS e_tile (reads hit L2; __syncthreads between the
//     row write and later reads already exists). LDS ~23.8K.
//   backward: state is read from the per-chunk snapshot in global
//     memory instead of an LDS copy (dstate stays in LDS). LDS ~21.8K.
// Both drop under 32 KiB, so 2 blocks/CU become LDS-legal (registers
// may still bind: backward carries 16 f32 dS registers/thread).
// Whether L2 traffic costs more than the tail saves is a measurement,
// hence the env switch; default stays the LDS-resident kernel.
//
// Not implemented, sized for the record: e_tile in bf16 would halve
// e_tile (fwd LDS ~40.4K, still 1 block/CU) at ~2^-8 relative error
// on e — worse trade than the exact lean variant, so it is not
// offered. state in bf16 is rejected outright (recurrent state,
// error compounds across chunks).
// ---------------------------------------------------------------------------

/// Fused delta kernel storage configuration. `code()` is the wire
/// value the HIP host entries derive from `MOREL_FLOW_DELTA_CFG`;
/// keep the parse table in lockstep with
/// `kernels/hip/morel_flow_kernels.hip`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeltaCfg {
    /// LDS-resident e_tile / state (default, existing behaviour).
    Default,
    /// Lean forward + lean backward.
    LeanBoth,
    /// Lean forward only (e in e_saved global).
    LeanForward,
    /// Lean backward only (state read from snapshot global).
    LeanBackward,
}

impl DeltaCfg {
    pub fn code(self) -> i32 {
        match self {
            DeltaCfg::Default => 0,
            DeltaCfg::LeanBoth => 1,
            DeltaCfg::LeanForward => 2,
            DeltaCfg::LeanBackward => 3,
        }
    }

    pub fn lean_forward(self) -> bool {
        matches!(self, DeltaCfg::LeanBoth | DeltaCfg::LeanForward)
    }

    pub fn lean_backward(self) -> bool {
        matches!(self, DeltaCfg::LeanBoth | DeltaCfg::LeanBackward)
    }
}

/// Parse a `MOREL_FLOW_DELTA_CFG` value (`0`/`default`, `1`/`lean`,
/// `2`/`lean-fwd`, `3`/`lean-bwd`). Pure; mirrors the HIP host-side
/// parse so both sides accept exactly the same strings.
pub fn parse_delta_cfg_env(value: &str) -> Result<DeltaCfg, String> {
    match value.trim() {
        "" | "0" | "default" => Ok(DeltaCfg::Default),
        "1" | "lean" => Ok(DeltaCfg::LeanBoth),
        "2" | "lean-fwd" => Ok(DeltaCfg::LeanForward),
        "3" | "lean-bwd" => Ok(DeltaCfg::LeanBackward),
        other => Err(format!(
            "unknown MOREL_FLOW_DELTA_CFG '{other}' (expected default, \
             lean, lean-fwd or lean-bwd); using default"
        )),
    }
}

/// Compile-time LDS maxima the delta kernels allocate at.
pub const DELTA_CHUNK_MAX: usize = 128;
pub const DELTA_DH_MAX: usize = 64;

/// LDS bytes of the fused delta forward (`backward=false`) or
/// backward kernel under `cfg`, at the compile-time chunk/dh maxima
/// (the allocation is static, so actual chunk/dh do not shrink it).
/// Mirrors the `__shared__` declarations in
/// `kernels/hip/morel_flow_kernels.hip`; update both together.
pub fn delta_lds_bytes(cfg: DeltaCfg, backward: bool) -> usize {
    let stride = DELTA_DH_MAX + 1;
    let state = DELTA_DH_MAX * stride * 4;
    if backward {
        // state (unless lean) + dstate + 8 gate/scratch rows of
        // chunk_max + part[4][dh_max] + dd_last scalar.
        // Lean keeps a 1-float dummy __shared__ declaration.
        let state_part = if cfg.lean_backward() { 4 } else { state };
        state_part + state + 8 * DELTA_CHUNK_MAX * 4 + 4 * DELTA_DH_MAX * 4 + 4
    } else {
        // state + e_tile (unless lean) + 6 gate/row arrays of
        // chunk_max + part[4][4][dh_max].
        let e_part = if cfg.lean_forward() {
            4 // 1-float dummy __shared__ declaration
        } else {
            DELTA_CHUNK_MAX * stride * 4
        };
        state + e_part + 6 * DELTA_CHUNK_MAX * 4 + 16 * DELTA_DH_MAX * 4
    }
}

/// LDS-limited resident blocks per CU for a delta kernel (64 KiB
/// LDS). Upper bound only.
pub fn delta_blocks_per_cu_lds(cfg: DeltaCfg, backward: bool) -> usize {
    (64 * 1024) / delta_lds_bytes(cfg, backward).max(1)
}

/// Recommended delta config for a launch shape, as a starting point
/// for the on-card sweep (the env override always wins; this table
/// is not wired into dispatch until hardware numbers exist).
///
/// - `batch*heads <= cus`: every block is resident even at
///   1 block/CU, LDS storage is free — stay `Default`.
/// - `batch*heads > cus` (training: 128 > 96): the tail wave is the
///   cost; lean storage makes 2 blocks/CU LDS-legal. Lean forward
///   additionally needs `e_saved` (training always saves e;
///   inference without it must stay default — the HIP entry falls
///   back automatically).
/// - chunk/dh below the maxima do not change the recommendation:
///   LDS allocation is static at the maxima either way.
pub fn recommend_delta_cfg(
    batch: usize,
    heads: usize,
    cus: usize,
    e_saved_available: bool,
) -> DeltaCfg {
    if batch.saturating_mul(heads) <= cus.max(1) {
        return DeltaCfg::Default;
    }
    if e_saved_available {
        DeltaCfg::LeanBoth
    } else {
        DeltaCfg::LeanBackward
    }
}

// ---------------------------------------------------------------------------
// Kernel-efficiency round (2026-12-18): split-K, wave tile, LDS stages,
// panel-assignment permutation, bank-conflict model, and pure-logic
// mirrors of the flash / CE / packed-optimizer vectorized paths.
//
// Everything here is analysis + dispatch logic, unit-tested on CPU.
// NONE of it is a GPU measurement: the HIP kernels have never run on
// hardware (docs/BENCHMARK.md, "kernel 效率轮" section). Env switches
// named below are read once per process by the HIP host entries (or by
// src/rocm.rs for split-K, which needs a workspace allocation); the
// parse functions here are the canonical spelling and the HIP/Rust
// sides must accept exactly the same strings.
// ---------------------------------------------------------------------------

/// CUs on the target card (W7900D, gfx1100). Used only by heuristics
/// that reason about grid starvation; gfx942 (MI300X, 304 CUs) would
/// want a larger value, which is why split-K `auto` is opt-in.
pub const TARGET_CUS: usize = 96;

/// Parsed `MOREL_FLOW_GEMM_SPLITK` value.
///
/// * unset / `"0"` / `"1"` / `"off"` — no split-K (default; the
///   original single-pass matrix GEMM, unchanged behaviour).
/// * `"auto"` — heuristic in [`splitk_auto`]: split only when the
///   output grid starves the device while k is long (the dW shapes).
/// * `"2"`..=`"16"` — force that split factor (still capped by
///   [`splitk_cap`] so a forced value cannot create empty k slices
///   or a workspace larger than the output it reduces).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SplitkOverride {
    Off,
    Auto,
    Force(usize),
}

pub fn parse_splitk_env(value: &str) -> Result<SplitkOverride, String> {
    match value.trim() {
        "" | "0" | "1" | "off" => Ok(SplitkOverride::Off),
        "auto" => Ok(SplitkOverride::Auto),
        other => match other.parse::<usize>() {
            Ok(n) if (2..=16).contains(&n) => Ok(SplitkOverride::Force(n)),
            _ => Err(format!(
                "unknown MOREL_FLOW_GEMM_SPLITK '{other}' (expected off, \
                 auto or 2..=16); using off"
            )),
        },
    }
}

/// Hard cap on the split factor for shape `m x n x k` (batch folded
/// into `grid_blocks` by the caller): every slice must own at least
/// 4 k-panels (128 of k) so panel/LDS setup amortizes, and the
/// partials workspace (`split * m * n` f32) must stay below the
/// k-traffic it saves — capped here at `split <= k / 128` and 16.
pub fn splitk_cap(k: usize) -> usize {
    (k / 128).clamp(1, 16)
}

/// K-slice `[start, end)` owned by split `s` of `split` over `k`.
/// Slices are panel-aligned (multiples of the 32-wide k panel)
/// except possibly the last, disjoint, and cover `[0, k)` exactly;
/// the unit tests pin that for ragged k. The HIP kernel receives
/// `k_start`/`k_end` per block (grid.z = batch * split) and the
/// reduce kernel sums partials in slice order, so the result is
/// deterministic given the split factor (unlike atomic split-K).
pub fn splitk_slice(k: usize, split: usize, s: usize) -> (usize, usize) {
    debug_assert!(split >= 1 && s < split);
    let panels = k.div_ceil(32);
    let per = panels.div_ceil(split.max(1));
    let start = (s * per * 32).min(k);
    let end = ((s + 1) * per * 32).min(k);
    (start, end.max(start))
}

/// Auto split-K heuristic. `grid_blocks` is the unsplit grid
/// (ceil(m/BM) * ceil(n/BN) * batch). Split only when all hold:
/// grid < 2 * CUs (a second resident wave cannot fill the device;
/// at 128x128 there is 1 block/CU by LDS, so grid < CUs leaves CUs
/// idle for the whole k loop), k >= 2048 (long reduction: dW has
/// k = tokens = 16384), and the split needed to reach ~2 blocks/CU
/// does not exceed the cap. Returns 1 = no split.
///
/// Training dW at 128x128 (seq2048/mb8): wo 1024x1024 grid 64 ->
/// split 3 (192 blocks); down 1024x2816 grid 176 -> 1 (already
/// > 2*96? no: 176 < 192, k long -> split 2 would give 352; the
/// heuristic below requires grid < CUs for split >= 3 and only
/// splits 2x in [CUs, 2*CUs) when k >= 8192 — down dW qualifies).
/// fwd/dA grids are >= 1024 blocks: never split.
pub fn splitk_auto(grid_blocks: usize, k: usize, cus: usize) -> usize {
    if k < 2048 || grid_blocks == 0 {
        return 1;
    }
    let cus = cus.max(1);
    let want = if grid_blocks < cus {
        (2 * cus).div_ceil(grid_blocks)
    } else if grid_blocks < 2 * cus && k >= 8192 {
        2
    } else {
        1
    };
    want.min(splitk_cap(k)).max(1)
}

/// Resolve the env override to a concrete split factor (1 = off).
pub fn resolve_splitk(over: SplitkOverride, grid_blocks: usize, k: usize) -> usize {
    match over {
        SplitkOverride::Off => 1,
        SplitkOverride::Auto => splitk_auto(grid_blocks, k, TARGET_CUS),
        SplitkOverride::Force(n) => n.min(splitk_cap(k)).max(1),
    }
}

/// Grid blocks of a matrix GEMM tier (batch included).
pub fn gemm_grid_blocks(config: GemmConfig, m: usize, n: usize, batch: usize) -> usize {
    let (bm, bn) = config.block_tile();
    m.div_ceil(bm) * n.div_ceil(bn) * batch.max(1)
}

// --- wave tile + LDS stages (MOREL_FLOW_GEMM_WAVE / _STAGES) ---------------
//
// The matrix kernels are templated on the per-wave sub-tile
// (WM x WN, default 32x32 = 2x2 matrix instructions per k-step).
// 64x32 / 32x64 double the accumulator registers per wave (WMMA:
// 8 x mf_float8 = 64 VGPRs of accumulator vs 32) and halve the
// fragment LDS traffic per output element (6 fragment loads per
// 8 WMMA vs 4 per 4), at half the waves per block. Whether that
// wins on gfx1100 (16 waves/CU at 128x128/32x32 vs 8 at 64x32,
// LDS still 1 block/CU) is an on-card A/B: default stays 32x32.

/// Parsed `MOREL_FLOW_GEMM_WAVE` value: (wave_m, wave_n).
pub fn parse_gemm_wave_env(value: &str) -> Result<(usize, usize), String> {
    match value.trim() {
        "" | "32x32" => Ok((32, 32)),
        "64x32" => Ok((64, 32)),
        "32x64" => Ok((32, 64)),
        other => Err(format!(
            "unknown MOREL_FLOW_GEMM_WAVE '{other}' (expected 32x32, \
             64x32 or 32x64); using 32x32"
        )),
    }
}

/// Whether a wave tile fits a block tile (both dims divide, at
/// least one wave per block). The HIP host entry falls back to
/// 32x32 when this is false, never to a wrong launch.
pub fn wave_tile_fits(config: GemmConfig, wave: (usize, usize)) -> bool {
    let (bm, bn) = config.block_tile();
    wave.0 >= 16 && wave.1 >= 16 && bm % wave.0 == 0 && bn % wave.1 == 0
}

/// Accumulator VGPR estimate per thread for a wave tile: WMMA
/// holds 8 f32 per 16x16 instruction, MFMA 4. Fragment registers
/// add (WM/16 + WN/16) * 8 (WMMA bf16x16) on top.
pub fn wave_acc_regs(wave: (usize, usize), mfma: bool) -> usize {
    let instr = (wave.0 / 16) * (wave.1 / 16);
    instr * if mfma { 4 } else { 8 }
}

/// Parsed `MOREL_FLOW_GEMM_STAGES` value: LDS panel stages (2 =
/// double buffering, the original; 3 = triple buffering, prefetch
/// two panels ahead). Default 2. LDS cost: see
/// [`gemm_lds_bytes_stages`]; at 128x128 stages=3 is 55.3K, still
/// 1 block/CU, so it is free there and only there — smaller tiers
/// lose resident blocks, which the A/B must weigh.
pub fn parse_gemm_stages_env(value: &str) -> Result<usize, String> {
    match value.trim() {
        "" | "2" => Ok(2),
        "3" => Ok(3),
        other => Err(format!(
            "unknown MOREL_FLOW_GEMM_STAGES '{other}' (expected 2 or 3); \
             using 2"
        )),
    }
}

pub fn gemm_lds_bytes_stages(config: GemmConfig, stages: usize) -> usize {
    let (bm, bn) = config.block_tile();
    stages * (bm + bn) * (config.panel_k() + 4) * 2
}

// --- LDS bank-conflict model (stride BK+4 = 36 bf16) -----------------------
//
// RDNA3 LDS: 32 banks x 4B. A bf16 element at index e sits in bank
// (e/2) % 32. Fragment row r starts at bank 18r % 32; r = 0..15
// gives all 16 even banks exactly once, so a uint2 (4 bf16, 2
// banks) fragment load by lanes r = 0..15 covers all 32 banks
// exactly once: conflict-free (lanes r and r+16 read the same
// address — broadcast, not a conflict). That is why the kernels
// now load fragments as explicit uint2 chunks instead of 16 scalar
// bf16 loads and hoping the compiler vectorizes.
//
// The transposed panel store was the opposite: vec assignments
// (kk = idx/(BM/8), r8 = (idx%(BM/8))*8) put warp lanes on
// r8 = 0,8,...,120 with kk in {0,1}; bank = 18*(r8+t) + kk/2
// takes only 2 values (18*8 = 144 = 16 mod 32) — a 16-way
// conflict on each of the 8 scalar scatter stores, on exactly the
// dW (trans_a) and dA (!trans_b) paths. Permuting the assignment
// index bits (kk from the low bits, r8 from the high bits; see
// [`panel_trans_permute`]) drops it to 2-way at the cost of more
// global cache lines per warp (4 -> 16 at m=1024; neighbouring
// warps cover the rest of each line, so total traffic is
// unchanged if L2 retains the panel rows). Env
// MOREL_FLOW_GEMM_PANEL_PERMUTE=0 restores the original assignment
// for A/B; default is permuted because the values written are
// identical either way (bijection, unit-tested below).

/// LDS bank of bf16 element index `e` (32 banks x 4B).
pub fn lds_bank_bf16(e: usize) -> usize {
    (e / 2) % 32
}

/// Max bank multiplicity of a set of simultaneous LDS accesses
/// (each entry is the first bank of a 2-bank uint2 access when
/// `uint2` is set, else a scalar bf16 access). 1 = conflict-free.
pub fn bank_max_multiplicity(start_banks: &[usize], uint2: bool) -> usize {
    let mut counts = [0usize; 32];
    for &b in start_banks {
        counts[b % 32] += 1;
        if uint2 {
            counts[(b + 1) % 32] += 1;
        }
    }
    counts.into_iter().max().unwrap_or(0)
}

/// Permuted trans-panel vec assignment: flat assignment index
/// `idx` in `[0, 32 * (bm/8))` -> `(kk, r8)` where kk is the
/// k-panel column and r8 the 8-row group start. Bit shuffle:
/// kk takes idx bits 0..3 and bit 5; r8/8 takes bit 4 and bits
/// 6.. . Mirrors `panel_trans_permute` in morel_flow_matrix.hip.
pub fn panel_trans_permute(idx: usize, bm: usize) -> (usize, usize) {
    debug_assert!(bm == 64 || bm == 128);
    let kk = (idx & 15) | ((idx >> 1) & 16);
    let r8idx = ((idx >> 4) & 1) | ((idx >> 5) & 0xE);
    (kk, r8idx * 8)
}

/// Original trans-panel vec assignment (for the A/B and the bank
/// model): kk = idx / (bm/8), r8 = (idx % (bm/8)) * 8.
pub fn panel_trans_original(idx: usize, bm: usize) -> (usize, usize) {
    (idx / (bm / 8), (idx % (bm / 8)) * 8)
}

// --- flash / CE / packed-optimizer pure-logic mirrors ----------------------
//
// These mirror the index math of the vectorized HIP paths so the
// mapping logic is CPU-tested even though the kernels are not
// GPU-tested. Keep them in lockstep with morel_flow_kernels.hip /
// morel_flow_adamw.hip.

/// FlashAttention register-accumulator slot mapping: the [Bq=32, dh]
/// accumulator is held as float4 slots; slot s = (qi, d4) with
/// qi = s / (dh/4), d4 = s % (dh/4). Thread tid owns slots
/// tid and tid+256 (dh=64: 512 slots, 2 per thread). Returns the
/// slots for a thread (second is None when dh < 64 leaves it
/// empty). Mirrors flash_attention_kernel<VEC=1>.
pub fn flash_acc_slots(tid: usize, dh: usize) -> (Option<(usize, usize)>, Option<(usize, usize)>) {
    let per_row = dh / 4;
    let total = 32 * per_row;
    let slot = |s: usize| {
        if s < total && per_row > 0 {
            Some((s / per_row, s % per_row))
        } else {
            None
        }
    };
    (slot(tid), slot(tid + 256))
}

/// Online-softmax chunk update used by the vectorized fused CE:
/// fold a 4-wide chunk into (run_max, run_sum) rescaling once per
/// chunk instead of per element. Mathematically identical to the
/// scalar online update; the test checks both against the exact
/// logsumexp on adversarial rows (max at the end, -inf entries are
/// excluded by the caller contract: logits are finite).
pub fn ce_online_chunk(run_max: f32, run_sum: f32, chunk: [f32; 4]) -> (f32, f32) {
    let chunk_max = chunk.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let new_max = run_max.max(chunk_max);
    let mut sum = run_sum * (run_max - new_max).exp();
    for &v in &chunk {
        sum += (v - new_max).exp();
    }
    (new_max, sum)
}

/// Packed-optimizer float4 chunk classification: a 4-element chunk
/// of the flattened parameter space starting at `pos` may take the
/// float4 path iff it lies inside one descriptor (`offset..offset+n`)
/// and is 4-aligned within it (descriptor base pointers are
/// 16B-aligned allocations; the HIP side additionally checks the
/// actual pointers and falls back per chunk). Otherwise the chunk
/// is processed scalar element-by-element. Mirrors
/// morel_flow_adamw.hip packed kernels.
pub fn packed_chunk_is_vec4(pos: usize, offset: usize, n: usize) -> bool {
    pos >= offset && pos + 4 <= offset + n && (pos - offset) % 4 == 0
}


#[cfg(test)]
mod config_tests {
    use super::*;

    #[test]
    fn training_shapes_get_largest_wmma_tile() {
        // seq2048/mb8: M = 16384 tokens. qkv/o, FFN, head, dA, dW.
        for (m, n, k) in [
            (16384, 3072, 1024),  // wqkv fwd
            (16384, 1024, 1024),  // wo fwd
            (16384, 5632, 1024),  // ffn gate_up fwd
            (16384, 1024, 2816),  // ffn down fwd
            (16384, 32768, 1024), // tied head fwd
            (3072, 1024, 16384),  // wqkv dW (trans_a)
            (16384, 1024, 3072),  // wqkv dA
        ] {
            assert_eq!(
                select_gemm_config_auto("gfx1100", m, n, k),
                GemmConfig::Tile128x128,
                "{m}x{n}x{k}"
            );
            // MFMA caps at a 512-thread tile.
            assert_ne!(
                select_gemm_config_auto("gfx942", m, n, k),
                GemmConfig::Tile128x128,
                "{m}x{n}x{k}"
            );
        }
    }

    #[test]
    fn small_or_skinny_shapes_stay_small() {
        assert_eq!(select_gemm_config_auto("gfx1100", 64, 64, 64), GemmConfig::Tile64x64);
        assert_eq!(select_gemm_config_auto("gfx1100", 128, 128, 64), GemmConfig::Tile64x64);
        assert_eq!(select_gemm_config_auto("gfx1100", 16384, 64, 1024), GemmConfig::Tile128x64);
        assert_eq!(select_gemm_config_auto("gfx1100", 64, 16384, 1024), GemmConfig::Tile64x128);
        // Unknown arch still gets a config (dispatch will use tiled).
        assert_eq!(select_gemm_config_auto("cpu", 16384, 3072, 1024), GemmConfig::Tile128x128);
    }

    #[test]
    fn config_codes_and_tiles_are_stable() {
        let all = [
            GemmConfig::Tile64x64,
            GemmConfig::Tile128x64,
            GemmConfig::Tile64x128,
            GemmConfig::Tile128x128,
        ];
        for (i, c) in all.iter().enumerate() {
            assert_eq!(c.code(), i as i32);
            assert_eq!(c.panel_k(), 32);
            assert_eq!(c.stages(), 2);
        }
        assert_eq!(GemmConfig::Tile128x64.block_tile(), (128, 64));
    }

    #[test]
    fn batched_trans_a_eligibility() {
        // Delta/attention batched shapes (batch = B*H = 128).
        assert_eq!(select_gemm_ex_auto("gfx1100", true, 128, 128, 64, 128), GemmPath::Wmma);
        assert_eq!(select_gemm_ex_auto("gfx1100", true, 128, 64, 128, 128), GemmPath::Wmma);
        // Batch overflow / degenerate -> tiled (host validates batch>0
        // separately; selection never invents a launch).
        assert_eq!(select_gemm_ex_auto("gfx1100", true, 128, 128, 64, 0), GemmPath::Tiled);
        assert_eq!(select_gemm_ex_auto("gfx1100", true, 128, 128, 64, 65536), GemmPath::Tiled);
        assert_eq!(select_gemm_ex_auto("gfx1100", false, 128, 128, 64, 128), GemmPath::Tiled);
    }

    #[test]
    fn training_linear_fwd_da_dw_all_largest_tile() {
        // Every decayaf Linear at seq2048/mb8 (M=16384 tokens; the
        // seq4096/mb4 arm has the same M): fwd x@W^T, dA G@W,
        // dW G^T@x (trans_a). (out_features, in_features) per Linear.
        let tokens = 16384;
        for (out_f, in_f) in [
            (3072, 1024),  // wqkv
            (1024, 1024),  // wo
            (5632, 1024),  // ffn gate_up
            (1024, 2816),  // ffn down
            (32768, 1024), // tied head
        ] {
            for (m, n, k, what) in [
                (tokens, out_f, in_f, "fwd"),
                (tokens, in_f, out_f, "dA"),
                (out_f, in_f, tokens, "dW"),
            ] {
                assert_eq!(
                    select_gemm_ex_auto("gfx1100", true, m, n, k, 1),
                    GemmPath::Wmma,
                    "{what} {m}x{n}x{k}"
                );
                assert_eq!(
                    select_gemm_config_auto("gfx1100", m, n, k),
                    GemmConfig::Tile128x128,
                    "{what} {m}x{n}x{k}"
                );
            }
        }
        // Batched attention/delta GEMMs (batch=128): chunk-scale
        // tiles stay on the small config.
        assert_eq!(
            select_gemm_config_auto("gfx1100", 128, 128, 64),
            GemmConfig::Tile64x64
        );
        // Decode-shaped GEMM (M=1) never takes the matrix path.
        assert_eq!(
            select_gemm_ex_auto("gfx1100", true, 1, 3072, 1024, 1),
            GemmPath::Tiled
        );
    }

    #[test]
    fn gemm_cfg_env_parse_and_apply() {
        assert_eq!(parse_gemm_cfg_env(""), Ok(GemmCfgOverride::Auto));
        assert_eq!(parse_gemm_cfg_env("auto"), Ok(GemmCfgOverride::Auto));
        assert_eq!(parse_gemm_cfg_env(" tiled "), Ok(GemmCfgOverride::ForceTiled));
        assert_eq!(
            parse_gemm_cfg_env("64x128"),
            Ok(GemmCfgOverride::Tile(GemmConfig::Tile64x128))
        );
        assert!(parse_gemm_cfg_env("256x256").is_err());
        assert!(parse_gemm_cfg_env("WMMA").is_err());

        // ForceTiled beats the table everywhere.
        assert_eq!(
            apply_gemm_cfg_override(
                GemmCfgOverride::ForceTiled,
                "gfx1100",
                true,
                16384,
                3072,
                1024,
                1
            ),
            GemmPath::Tiled
        );
        // Forced tile admits ragged/small shapes on a matrix arch...
        let tile = GemmCfgOverride::Tile(GemmConfig::Tile64x64);
        assert_eq!(
            apply_gemm_cfg_override(tile, "gfx1100", true, 72, 80, 40, 1),
            GemmPath::Wmma
        );
        assert_eq!(
            apply_gemm_cfg_override(tile, "gfx942", true, 72, 80, 40, 1),
            GemmPath::Mfma
        );
        // ...but never invents a kernel: f32, degenerate, bad batch
        // and unknown arch stay tiled.
        assert_eq!(
            apply_gemm_cfg_override(tile, "gfx1100", false, 72, 80, 40, 1),
            GemmPath::Tiled
        );
        assert_eq!(
            apply_gemm_cfg_override(tile, "gfx1100", true, 0, 80, 40, 1),
            GemmPath::Tiled
        );
        assert_eq!(
            apply_gemm_cfg_override(tile, "gfx1100", true, 72, 80, 40, 0),
            GemmPath::Tiled
        );
        assert_eq!(
            apply_gemm_cfg_override(tile, "gfx90a", true, 72, 80, 40, 1),
            GemmPath::Tiled
        );
        // Auto is exactly the table.
        assert_eq!(
            apply_gemm_cfg_override(GemmCfgOverride::Auto, "gfx1100", true, 72, 80, 40, 1),
            select_gemm_ex_auto("gfx1100", true, 72, 80, 40, 1)
        );
    }

    #[test]
    fn gemm_lds_and_occupancy_table() {
        // 2 stages * (BM+BN) * 36 * 2 bytes.
        assert_eq!(gemm_lds_bytes(GemmConfig::Tile64x64), 18_432);
        assert_eq!(gemm_lds_bytes(GemmConfig::Tile128x64), 27_648);
        assert_eq!(gemm_lds_bytes(GemmConfig::Tile64x128), 27_648);
        assert_eq!(gemm_lds_bytes(GemmConfig::Tile128x128), 36_864);
        assert_eq!(gemm_blocks_per_cu_lds(GemmConfig::Tile64x64), 3);
        assert_eq!(gemm_blocks_per_cu_lds(GemmConfig::Tile128x64), 2);
        assert_eq!(gemm_blocks_per_cu_lds(GemmConfig::Tile64x128), 2);
        assert_eq!(gemm_blocks_per_cu_lds(GemmConfig::Tile128x128), 1);
        assert_eq!(gemm_threads("gfx1100", GemmConfig::Tile128x128), 512);
        assert_eq!(gemm_threads("gfx1100", GemmConfig::Tile64x64), 128);
        assert_eq!(gemm_threads("gfx942", GemmConfig::Tile64x64), 256);
    }

    #[test]
    fn delta_cfg_parse_lds_and_recommendation() {
        assert_eq!(parse_delta_cfg_env(""), Ok(DeltaCfg::Default));
        assert_eq!(parse_delta_cfg_env("default"), Ok(DeltaCfg::Default));
        assert_eq!(parse_delta_cfg_env("lean"), Ok(DeltaCfg::LeanBoth));
        assert_eq!(parse_delta_cfg_env("2"), Ok(DeltaCfg::LeanForward));
        assert_eq!(parse_delta_cfg_env("lean-bwd"), Ok(DeltaCfg::LeanBackward));
        assert!(parse_delta_cfg_env("bf16").is_err());
        assert_eq!(DeltaCfg::LeanBoth.code(), 1);
        assert!(DeltaCfg::LeanForward.lean_forward());
        assert!(!DeltaCfg::LeanForward.lean_backward());

        // Static LDS at chunk128/dh64 maxima (see section notes):
        // default fwd ~57.1K and bwd ~38.4K are both 1 block/CU;
        // lean variants drop under 32K for 2 blocks/CU.
        assert_eq!(delta_lds_bytes(DeltaCfg::Default, false), 57_088);
        assert_eq!(delta_lds_bytes(DeltaCfg::Default, true), 38_404);
        assert_eq!(delta_lds_bytes(DeltaCfg::LeanBoth, false), 23_812);
        assert_eq!(delta_lds_bytes(DeltaCfg::LeanBoth, true), 21_768);
        assert_eq!(delta_blocks_per_cu_lds(DeltaCfg::Default, false), 1);
        assert_eq!(delta_blocks_per_cu_lds(DeltaCfg::Default, true), 1);
        assert_eq!(delta_blocks_per_cu_lds(DeltaCfg::LeanBoth, false), 2);
        assert_eq!(delta_blocks_per_cu_lds(DeltaCfg::LeanBoth, true), 3);
        // One-sided lean only shrinks its own direction.
        assert_eq!(
            delta_lds_bytes(DeltaCfg::LeanForward, true),
            delta_lds_bytes(DeltaCfg::Default, true)
        );
        assert_eq!(
            delta_lds_bytes(DeltaCfg::LeanBackward, false),
            delta_lds_bytes(DeltaCfg::Default, false)
        );

        // Training grid 8x16=128 blocks on 96 CUs -> lean; small
        // grids stay default; no e_saved -> backward-only lean.
        assert_eq!(recommend_delta_cfg(8, 16, 96, true), DeltaCfg::LeanBoth);
        assert_eq!(recommend_delta_cfg(8, 16, 96, false), DeltaCfg::LeanBackward);
        assert_eq!(recommend_delta_cfg(4, 16, 96, true), DeltaCfg::Default);
        assert_eq!(recommend_delta_cfg(1, 16, 96, true), DeltaCfg::Default);
        assert_eq!(recommend_delta_cfg(8, 16, 128, true), DeltaCfg::Default);
    }

    #[test]
    fn splitk_parse_heuristic_and_slices() {
        assert_eq!(parse_splitk_env(""), Ok(SplitkOverride::Off));
        assert_eq!(parse_splitk_env("off"), Ok(SplitkOverride::Off));
        assert_eq!(parse_splitk_env("auto"), Ok(SplitkOverride::Auto));
        assert_eq!(parse_splitk_env("4"), Ok(SplitkOverride::Force(4)));
        assert!(parse_splitk_env("17").is_err());
        assert!(parse_splitk_env("yes").is_err());

        // Training dW grids at 128x128, k = 16384 tokens.
        let wo = gemm_grid_blocks(GemmConfig::Tile128x128, 1024, 1024, 1);
        assert_eq!(wo, 64);
        assert_eq!(splitk_auto(wo, 16384, 96), 3); // 64 -> 192 blocks
        let down = gemm_grid_blocks(GemmConfig::Tile128x128, 1024, 2816, 1);
        assert_eq!(down, 176);
        assert_eq!(splitk_auto(down, 16384, 96), 2);
        // fwd/dA/head grids never split; short k never splits.
        assert_eq!(splitk_auto(1024, 1024, 96), 1);
        assert_eq!(splitk_auto(64, 1024, 96), 1);
        assert_eq!(splitk_auto(2048, 16384, 96), 1);
        // Forced values are capped by k.
        assert_eq!(resolve_splitk(SplitkOverride::Force(16), 64, 1024), 8);
        assert_eq!(resolve_splitk(SplitkOverride::Off, 64, 16384), 1);

        // Slices: disjoint, panel-aligned, cover [0,k) for ragged k.
        for (k, split) in [(16384, 3), (16384, 2), (1000, 4), (96, 3), (32, 1), (33, 2)] {
            let mut covered = vec![false; k];
            for s in 0..split {
                let (a, b) = splitk_slice(k, split, s);
                assert!(a <= b && b <= k, "k={k} split={split} s={s}");
                if s + 1 < split {
                    assert_eq!(a % 32, 0);
                }
                for i in a..b {
                    assert!(!covered[i], "overlap k={k} split={split} i={i}");
                    covered[i] = true;
                }
            }
            assert!(covered.iter().all(|&c| c), "gap k={k} split={split}");
        }
    }

    #[test]
    fn wave_stages_and_bank_model() {
        assert_eq!(parse_gemm_wave_env(""), Ok((32, 32)));
        assert_eq!(parse_gemm_wave_env("64x32"), Ok((64, 32)));
        assert!(parse_gemm_wave_env("64x64").is_err());
        assert!(wave_tile_fits(GemmConfig::Tile128x128, (64, 32)));
        assert!(wave_tile_fits(GemmConfig::Tile64x64, (64, 32)));
        assert!(!wave_tile_fits(GemmConfig::Tile64x128, (128, 32)));
        assert_eq!(wave_acc_regs((32, 32), false), 32);
        assert_eq!(wave_acc_regs((64, 32), false), 64);
        assert_eq!(wave_acc_regs((64, 32), true), 32);

        assert_eq!(parse_gemm_stages_env(""), Ok(2));
        assert_eq!(parse_gemm_stages_env("3"), Ok(3));
        assert!(parse_gemm_stages_env("4").is_err());
        assert_eq!(gemm_lds_bytes_stages(GemmConfig::Tile128x128, 3), 55_296);
        assert_eq!(
            gemm_lds_bytes_stages(GemmConfig::Tile128x128, 2),
            gemm_lds_bytes(GemmConfig::Tile128x128)
        );
        // 3 stages at 128x128 stays 1 block/CU; at 64x64 it drops 3->2.
        assert_eq!((64 * 1024) / gemm_lds_bytes_stages(GemmConfig::Tile128x128, 3), 1);
        assert_eq!((64 * 1024) / gemm_lds_bytes_stages(GemmConfig::Tile64x64, 3), 2);

        // Fragment uint2 loads (stride 36): conflict-free.
        for c in 0..4 {
            let starts: Vec<usize> = (0..16).map(|r| lds_bank_bf16(r * 36 + 4 * c)).collect();
            assert_eq!(bank_max_multiplicity(&starts, true), 1, "chunk {c}");
        }
        // Trans scatter store, original assignment: 16-way conflict.
        for t in 0..8 {
            let starts: Vec<usize> = (0..32)
                .map(|l| {
                    let (kk, r8) = panel_trans_original(l, 128);
                    lds_bank_bf16((r8 + t) * 36 + kk)
                })
                .collect();
            assert_eq!(bank_max_multiplicity(&starts, false), 16, "t={t}");
        }
        // Permuted assignment: 2-way, and a bijection for both BMs.
        for bm in [64, 128] {
            let mut seen = std::collections::HashSet::new();
            for idx in 0..32 * (bm / 8) {
                let (kk, r8) = panel_trans_permute(idx, bm);
                assert!(kk < 32 && r8 < bm && r8 % 8 == 0);
                assert!(seen.insert((kk, r8)), "dup bm={bm} idx={idx}");
            }
            assert_eq!(seen.len(), 32 * (bm / 8));
        }
        for t in 0..8 {
            let starts: Vec<usize> = (0..32)
                .map(|l| {
                    let (kk, r8) = panel_trans_permute(l, 128);
                    lds_bank_bf16((r8 + t) * 36 + kk)
                })
                .collect();
            assert_eq!(bank_max_multiplicity(&starts, false), 2, "t={t}");
        }
    }

    #[test]
    fn flash_ce_packed_mirrors() {
        // Flash acc slots cover [32, dh/4) exactly once per dh.
        for dh in [16, 32, 64] {
            let mut seen = std::collections::HashSet::new();
            for tid in 0..256 {
                let (a, b) = flash_acc_slots(tid, dh);
                for s in [a, b].into_iter().flatten() {
                    assert!(s.0 < 32 && s.1 < dh / 4);
                    assert!(seen.insert(s), "dup dh={dh} slot={s:?}");
                }
            }
            assert_eq!(seen.len(), 32 * dh / 4);
        }

        // CE chunked online softmax == exact logsumexp, incl. a
        // late max and large dynamic range.
        let rows: Vec<Vec<f32>> = vec![
            (0..64).map(|i| (i as f32) * 0.37 - 11.0).collect(),
            (0..64).map(|i| if i == 63 { 30.0 } else { -5.0 }).collect(),
            (0..64).map(|i| ((i * 7919) % 23) as f32 - 17.0).collect(),
        ];
        for row in rows {
            let exact_max = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let exact_lse =
                exact_max + row.iter().map(|v| (v - exact_max).exp()).sum::<f32>().ln();
            let (mut m, mut s) = (f32::NEG_INFINITY, 0.0f32);
            for chunk in row.chunks_exact(4) {
                let (nm, ns) = ce_online_chunk(m, s, [chunk[0], chunk[1], chunk[2], chunk[3]]);
                m = nm;
                s = ns;
            }
            let lse = m + s.ln();
            assert!((lse - exact_lse).abs() < 1e-4, "{lse} vs {exact_lse}");
        }

        // Packed chunk classification: simulate odd descriptor
        // sizes; every element is covered exactly once whether its
        // chunk takes vec4 or scalar.
        let sizes = [1usize, 3, 37, 1024, 4097, 8, 5];
        let total: usize = sizes.iter().sum();
        let mut offsets = Vec::new();
        let mut acc = 0;
        for &n in &sizes {
            offsets.push(acc);
            acc += n;
        }
        let mut covered = vec![0u32; total];
        let mut pos = 0;
        while pos < total {
            // Descriptor containing pos (binary search in HIP).
            let d = (0..sizes.len())
                .rev()
                .find(|&i| offsets[i] <= pos)
                .unwrap();
            if pos + 4 <= total && packed_chunk_is_vec4(pos, offsets[d], sizes[d]) {
                for i in pos..pos + 4 {
                    covered[i] += 1;
                }
                pos += 4;
            } else {
                covered[pos] += 1;
                pos += 1;
            }
        }
        assert!(covered.iter().all(|&c| c == 1));
        assert!(packed_chunk_is_vec4(1024, 1024, 4097));
        assert!(!packed_chunk_is_vec4(1025, 1024, 4097)); // misaligned in desc
        assert!(!packed_chunk_is_vec4(4094, 1024, 4097)); // crosses desc end
    }

}
