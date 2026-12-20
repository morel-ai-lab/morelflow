// MoreLFlow matrix-core GEMM kernels: MFMA (CDNA3, gfx942) and WMMA
// (RDNA3, gfx1100), bf16 in / f32 accumulate, hand-written.
// No rocBLAS, no MIOpen, no Triton. The shared-memory tiled GEMM in
// morel_flow_kernels.hip remains the correctness baseline and the
// fallback for f32, ragged and small shapes (see src/gemm_select.rs).
//
// Shape of both kernels (30k tok/s path; config tiers in
// src/gemm_select.rs): a block computes a BMxBN output tile
// (64x64 / 128x64 / 64x128 / 128x128 WMMA-only), stepping k in panels
// of BK=32 (two 16-wide matrix k-steps) through STAGES LDS stages
// (2 = double buffering, the default; 3 = triple buffering via
// MOREL_FLOW_GEMM_STAGES=3, only instantiated for 128x128 where the
// extra stage is occupancy-free: 55.3K LDS, still 1 block/CU; the
// next panel's global loads issue while the current panel's matrix
// instructions run, one __syncthreads per panel). Each wave owns a
// WMxWN sub-tile (default 32x32 = 2x2 matrix instructions per
// k-step, so every A/B fragment is reused twice from registers;
// MOREL_FLOW_GEMM_WAVE=64x32|32x64 doubles accumulator registers
// per wave and halves fragment LDS traffic per output element at
// half the waves/block — on-card A/B, default unchanged).
// A panel as[BM][BK] and B panel bt[BN][BK] (bt[col][k], B stored
// transposed) so both fragment loads read k-contiguous bf16 from LDS
// for every trans_a/trans_b combination.
//
// LDS BANK ANALYSIS (stride BK+4=36 bf16; RDNA3 LDS = 32 banks x 4B,
// bf16 element e in bank (e/2)%32; model + tests in
// src/gemm_select.rs::bank_max_multiplicity):
// * Fragment load: row r starts at bank 18r%32; r=0..15 hits all 16
//   even banks once, so a uint2 (4 bf16 = 2 banks) fragment load by
//   lanes r=0..15 covers all 32 banks exactly once — conflict-free
//   (WMMA lanes r and r+16 read identical addresses: broadcast).
//   Fragments are therefore loaded as explicit uint2 chunks (4 per
//   WMMA fragment, 1 per MFMA fragment), never 16 scalar bf16 loads
//   whose vectorization would be up to the compiler. LDS addresses
//   are 8B-aligned by construction (72r + 32*ks [+ 2*lane_k] bytes).
// * Vectorized panel store (!trans_a / trans_b): warp lanes
//   (r=0..7, kk-chunk 0..3) store uint2 halves with up to 4-way
//   bank multiplicity. Accepted: one store per thread per panel,
//   and permuting it to 2-way doubles global cache lines per warp.
// * Transposed panel store (trans_a / !trans_b, the dW/dA paths):
//   the original assignment (kk=idx/(BM/8), r8=(idx%(BM/8))*8) put
//   warp lanes on r8=0,8,..,120 with kk in {0,1}; bank
//   18*(r8+t)+kk/2 takes only 2 values — a 16-way conflict on each
//   of the 8 scalar scatter stores. The assignment index bits are
//   now permuted (kk from low bits, r8 from high bits;
//   panel_trans_permute, bijection unit-tested in gemm_select.rs),
//   dropping the store to 2-way at 4->16 global cache lines per
//   warp (neighbouring warps cover the rest of each line).
//   MOREL_FLOW_GEMM_PANEL_PERMUTE=0 restores the original
//   assignment for A/B. Values written are identical either way.
//
// Occupancy per tier (LDS = STAGES * (BM+BN) * 36 bf16; 64 KiB
// LDS/CU on gfx1100 and gfx942; src/gemm_select.rs carries the same
// table as tested pure logic):
//   64x64    LDS 18.0K  3 blocks/CU   WMMA 128 thr / MFMA 256 thr
//   128x64   LDS 27.0K  2 blocks/CU   WMMA 256 thr / MFMA 512 thr
//   64x128   LDS 27.0K  2 blocks/CU   WMMA 256 thr / MFMA 512 thr
//   128x128  LDS 36.0K  1 block/CU    WMMA 512 thr (MFMA maps 128x64)
//   128x128 stages=3: 55.3K, still 1 block/CU (256 thr at wave
//   64x32, 512 thr at 32x32). LDS limits only; registers/waves may
//   bind first. The tier table (select_gemm_config_auto) puts every
//   training Linear fwd/dA/dW and the tied head at 128x128;
//   MOREL_FLOW_GEMM_CFG=tiled|64x64|128x64|64x128|128x128 forces a
//   tier process-wide for on-card A/B without recompiling
//   (dispatch side, src/gemm_select.rs).
//
// SPLIT-K (*_ex2 entry points, split > 1): grid.z = batch * split;
// each block reduces a panel-aligned k slice (gemm_select::
// splitk_slice) into partials[(batch*split + s) * m*n], and
// morel_flow_gemm_splitk_reduce sums the slices in order —
// deterministic, unlike atomic split-K. This is for the dW shapes
// whose output grid starves the device (wo dW 1024x1024 at
// 128x128 = 64 blocks on 96 CUs with k=16384; split 3 -> 192).
// Dispatch (src/rocm.rs) owns the workspace and the
// MOREL_FLOW_GEMM_SPLITK env (default off; "auto" = heuristic).
// Epilogue fusion is rejected with split > 1 (the residual would
// be added once per slice).
//
// EPILOGUE (*_ex2, split == 1): out = acc + residual[m,n] +
// bias[n] (either pointer may be null), optionally written as bf16
// (out_bf16) instead of f32. Residual fusion saves a full
// read+write pass over the [tokens, d] stream per wo/down Linear;
// bf16-out halves the epilogue write traffic and removes the
// separate cast before the next GEMM. RMSNorm is deliberately NOT
// fused here: a row spans BN=128-wide block tiles across 8 blocks
// at d=1024, so the norm reduction is cross-block; it stays a
// separate kernel (see docs/BENCHMARK.md kernel-efficiency round).
//
// Global panel loads are vectorized (uint4 = 8 bf16) when the host
// proves alignment (base pointer 16B-aligned, contiguous dim and
// batch stride multiples of 8); the tail k-panel and ragged edges
// take the scalar path with zero-fill. trans_a / !trans_b panels
// vectorize along the contiguous m/n dim and scatter 8 values into
// LDS; the other two layouts vectorize along k straight into LDS.
// Boundary elements are zero-filled on load and stores are
// bounds-checked, so any m/n/k > 0 is correct; selection still
// routes ragged/small shapes to the tiled kernel.
//
// FRAGMENT LAYOUTS (the part most likely to be wrong; sources: AMD ROCm
// handbook, "CDNA dense MFMA builtins" and "RDNA3 dense WMMA builtins").
//
// MFMA __builtin_amdgcn_mfma_f32_16x16x16bf16_1k, wave64, one 16x16x16
// tile per instruction. Lane l (0..63) holds:
//   A fragment (4 bf16): row l%16,        k = 4*(l/16) .. 4*(l/16)+3
//   B fragment (4 bf16): column l%16,     k = 4*(l/16) .. 4*(l/16)+3
//   C fragment (4 f32):  column l%16,     rows 4*(l/16) .. 4*(l/16)+3
//     (element g of the C fragment is row 4*(l/16)+g, column l%16)
// The trailing builtin args (0,0,0) are cbsz/abid/blgp modifiers: plain
// dense multiply, no broadcast/negation.
//
// WMMA __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32, wave32, one 16x16x16
// tile per instruction, with RDNA3 matrix replication. Lane l (0..31):
//   A fragment (16 bf16): row l%16,       k = 0..15 (all of k)
//   B fragment (16 bf16): column l%16,    k = 0..15 (all of k)
//   Lanes 0..15 and 16..31 must hold IDENTICAL A/B fragments (only l%16
//   selects the row/column); the hardware fuses the two halves into
//   alternating output rows.
//   C fragment (8 f32): column l%16, element g is row 2*g + l/16
//     (lanes 0..15 own even rows, lanes 16..31 own odd rows)
// The f32-accumulator builtin takes no OPSEL argument (that exists only
// for packed f16/bf16 accumulators).
//
// VERIFICATION ON GPU (do this before trusting either kernel): run
// 16x16x16, 64x64x32 and a ragged shape (e.g. 72x80x40, all four
// trans_a/trans_b combinations, batched with a broadcast operand)
// against a CPU bf16->f32 reference, elementwise, at every config
// tier, wave tile, stage count, split factor and epilogue mode.
// examples/rocm_bench.rs covers the base shapes. If results are
// permuted, the suspects in order are: (1) B fragment column vs k
// grouping, (2) C fragment row grouping (MFMA contiguous 4 vs WMMA
// interleaved 2*g), (3) WMMA replication (both wave halves must
// load the same fragment). The layout is isolated in the fragment
// load/store code below so a fix stays local.
//
// Arch guard: the device bodies compile only for their arch family; the
// host entry points additionally require the MOREL_FLOW_TARGET_* build
// macro and a matching runtime gcnArchName (cached per device after
// the first call), else they return
// MOREL_FLOW_MATRIX_ERR_UNSUPPORTED_ARCH without launching. See
// morel_flow_matrix.h for the full contract.
//
// MOREL_FLOW_HOST_STUB: syntax-check mode for machines without hipcc.
// Vector types use GCC vector_size and launches become plain calls, so
// `g++ -fsyntax-only -DMOREL_FLOW_HOST_STUB` with stub HIP headers can
// type-check this file. Never define it for a real build.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "morel_flow_matrix.h"

#ifndef MOREL_FLOW_TARGET_GFX942
#define MOREL_FLOW_TARGET_GFX942 0
#endif
#ifndef MOREL_FLOW_TARGET_GFX1100
#define MOREL_FLOW_TARGET_GFX1100 0
#endif

namespace {

// Fragment vector types. ext_vector_type is the clang/HIP spelling the
// builtins expect; vector_size is the GCC-compatible stub spelling.
#ifdef MOREL_FLOW_HOST_STUB
typedef short mf_short4 __attribute__((vector_size(8)));
typedef float mf_float4 __attribute__((vector_size(16)));
typedef short mf_short16 __attribute__((vector_size(32)));
typedef float mf_float8 __attribute__((vector_size(32)));
// Builtin declarations for the stub syntax check only; real builds get
// these from the HIP/clang toolchain.
mf_float4 __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(mf_short4, mf_short4,
                                                     mf_float4, int, int,
                                                     int);
mf_float8 __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(mf_short16, mf_short16,
                                                      mf_float8);
#define MF_LAUNCH(kernel, grid, block, stream, ...) kernel(__VA_ARGS__)
#else
typedef short mf_short4 __attribute__((ext_vector_type(4)));
typedef float mf_float4 __attribute__((ext_vector_type(4)));
typedef short mf_short16 __attribute__((ext_vector_type(16)));
typedef float mf_float8 __attribute__((ext_vector_type(8)));
#define MF_LAUNCH(kernel, grid, block, stream, ...) \
    kernel<<<grid, block, 0, (hipStream_t)(stream)>>>(__VA_ARGS__)
#endif

constexpr int kBlockK = 32;              // k panel: two matrix k-steps
constexpr int kLdsStride = kBlockK + 4;  // see header bank analysis

// bf16 narrowing, round-to-nearest-even, NaN -> quiet NaN; identical
// to src/bf16.rs and morel_flow_kernels.hip::f32_to_bf16.
__device__ __forceinline__ uint16_t mf_f32_to_bf16(float v) {
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.f = v;
    const uint32_t bits = cvt.u;
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t)((bits >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = ((bits >> 16) & 1u) + 0x7fffu;
    return (uint16_t)((bits + rounding_bias) >> 16);
}

// Fragment loads as explicit uint2 chunks (conflict-free, see the
// header bank analysis). `src` is 8B-aligned by construction.
__device__ __forceinline__ mf_short4 load_frag4(const uint16_t* src) {
    const uint2 u = reinterpret_cast<const uint2*>(src)[0];
    const uint16_t* e = reinterpret_cast<const uint16_t*>(&u);
    mf_short4 f;
#pragma unroll
    for (int i = 0; i < 4; ++i) f[i] = (short)e[i];
    return f;
}

__device__ __forceinline__ mf_short16 load_frag16(const uint16_t* src) {
    mf_short16 f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint2 u = reinterpret_cast<const uint2*>(src + c * 4)[0];
        const uint16_t* e = reinterpret_cast<const uint16_t*>(&u);
#pragma unroll
        for (int i = 0; i < 4; ++i) f[c * 4 + i] = (short)e[i];
    }
    return f;
}

// Trans-panel vec assignment decode. Permuted (default): kk from
// the low index bits, r8 from the high bits — 2-way LDS store
// conflicts instead of 16-way (header analysis; bijection tested
// in src/gemm_select.rs). Original: kk-major, perfectly coalesced
// global loads, 16-way LDS store conflicts. `rows` is BM or BN.
__device__ __forceinline__ void panel_trans_decode(int idx, int rows,
                                                   int permute, int* kk,
                                                   int* r8) {
    if (permute) {
        *kk = (idx & 15) | ((idx >> 1) & 16);
        *r8 = (((idx >> 4) & 1) | ((idx >> 5) & 0xE)) * 8;
    } else {
        *kk = idx / (rows / 8);
        *r8 = (idx % (rows / 8)) * 8;
    }
}

// Load one k-panel into LDS: as[row][kk] for rows [bm, bm+BM), and
// bt[col][kk] for cols [bn, bn+BN). Zero-fills out-of-range elements.
// `vec` (host-proven alignment) enables uint4 global loads; the tail
// panel (k0+BK > k) always loads scalar so a vector load can never
// read past the operand.
template <int BM, int BN, int THREADS>
__device__ __forceinline__ void load_panels(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
    uint16_t* __restrict__ as, uint16_t* __restrict__ bt, int bm, int bn,
    int k0, int m, int n, int k, int trans_a, int trans_b, int vec,
    int permute, int tid) {
    const bool full_k = (k0 + kBlockK <= k);
    // --- A panel ---
    if (!trans_a) {
        // a is [m,k]: panel rows are k-contiguous.
        if (vec && full_k) {
            // BM*4 uint4 loads (8 bf16 along k each).
#pragma unroll
            for (int idx = tid; idx < BM * (kBlockK / 8); idx += THREADS) {
                const int r = idx >> 2;        // 0..BM-1
                const int kk = (idx & 3) * 8;  // 0,8,16,24
                const int gr = bm + r;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (gr < m) {
                    v = reinterpret_cast<const uint4*>(
                        a + (long long)gr * k + k0 + kk)[0];
                }
                // LDS stride 36 elems is 8B- but not 16B-aligned per
                // row, so store the uint4 as two uint2 halves.
                uint2* dst = reinterpret_cast<uint2*>(&as[r * kLdsStride + kk]);
                dst[0] = make_uint2(v.x, v.y);
                dst[1] = make_uint2(v.z, v.w);
            }
        } else {
#pragma unroll
            for (int idx = tid; idx < BM * kBlockK; idx += THREADS) {
                const int r = idx / kBlockK;
                const int kk = idx % kBlockK;
                const int gr = bm + r;
                const int gk = k0 + kk;
                as[r * kLdsStride + kk] =
                    (gr < m && gk < k) ? a[(long long)gr * k + gk]
                                       : (uint16_t)0;
            }
        }
    } else {
        // a is [k,m]: panel columns are m-contiguous in global memory.
        if (vec && full_k) {
            // BK*(BM/8) uint4 loads (8 bf16 along m each), scattered
            // into as[row][kk] (LDS stride kLdsStride between rows).
#pragma unroll
            for (int idx = tid; idx < kBlockK * (BM / 8); idx += THREADS) {
                int kk, r8;
                panel_trans_decode(idx, BM, permute, &kk, &r8);
                const int gr = bm + r8;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (gr + 8 <= m) {
                    v = reinterpret_cast<const uint4*>(
                        a + (long long)(k0 + kk) * m + gr)[0];
                }
                const uint16_t* elems =
                    reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    as[(r8 + t) * kLdsStride + kk] =
                        (gr + t < m) ? elems[t] : (uint16_t)0;
                }
            }
        } else {
            // Consecutive threads read consecutive m (coalesced).
#pragma unroll
            for (int idx = tid; idx < BM * kBlockK; idx += THREADS) {
                const int kk = idx / BM;
                const int r = idx % BM;
                const int gr = bm + r;
                const int gk = k0 + kk;
                as[r * kLdsStride + kk] =
                    (gr < m && gk < k) ? a[(long long)gk * m + gr]
                                       : (uint16_t)0;
            }
        }
    }
    // --- B panel (stored transposed: bt[col][kk]) ---
    if (trans_b) {
        // b is [n,k]: panel cols are k-contiguous (Linear weight).
        if (vec && full_k) {
#pragma unroll
            for (int idx = tid; idx < BN * (kBlockK / 8); idx += THREADS) {
                const int col = idx >> 2;
                const int kk = (idx & 3) * 8;
                const int gn = bn + col;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (gn < n) {
                    v = reinterpret_cast<const uint4*>(
                        b + (long long)gn * k + k0 + kk)[0];
                }
                uint2* dst =
                    reinterpret_cast<uint2*>(&bt[col * kLdsStride + kk]);
                dst[0] = make_uint2(v.x, v.y);
                dst[1] = make_uint2(v.z, v.w);
            }
        } else {
#pragma unroll
            for (int idx = tid; idx < BN * kBlockK; idx += THREADS) {
                const int col = idx / kBlockK;
                const int kk = idx % kBlockK;
                const int gn = bn + col;
                const int gk = k0 + kk;
                bt[col * kLdsStride + kk] =
                    (gn < n && gk < k) ? b[(long long)gn * k + gk]
                                       : (uint16_t)0;
            }
        }
    } else {
        // b is [k,n]: panel rows are n-contiguous in global memory.
        if (vec && full_k) {
#pragma unroll
            for (int idx = tid; idx < kBlockK * (BN / 8); idx += THREADS) {
                int kk, c8;
                panel_trans_decode(idx, BN, permute, &kk, &c8);
                const int gn = bn + c8;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (gn + 8 <= n) {
                    v = reinterpret_cast<const uint4*>(
                        b + (long long)(k0 + kk) * n + gn)[0];
                }
                const uint16_t* elems =
                    reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    bt[(c8 + t) * kLdsStride + kk] =
                        (gn + t < n) ? elems[t] : (uint16_t)0;
                }
            }
        } else {
            // Consecutive threads read consecutive n (coalesced); the
            // LDS store is transposed (stride kLdsStride), accepted:
            // global coalescing matters more than the LDS store banks.
#pragma unroll
            for (int idx = tid; idx < BN * kBlockK; idx += THREADS) {
                const int kk = idx / BN;
                const int col = idx % BN;
                const int gn = bn + col;
                const int gk = k0 + kk;
                bt[col * kLdsStride + kk] =
                    (gn < n && gk < k) ? b[(long long)gk * n + gn]
                                       : (uint16_t)0;
            }
        }
    }
}

// Split-K slice [k_begin, k_end) for split s of `split` over k:
// panel-aligned, disjoint, covering [0,k). Mirrors
// src/gemm_select.rs::splitk_slice (unit-tested there).
__device__ __forceinline__ void splitk_slice(int k, int split, int s,
                                             int* k_begin, int* k_end) {
    const int panels = (k + kBlockK - 1) / kBlockK;
    const int per = (panels + split - 1) / split;
    int begin = s * per * kBlockK;
    int end = (s + 1) * per * kBlockK;
    if (begin > k) begin = k;
    if (end > k) end = k;
    if (end < begin) end = begin;
    *k_begin = begin;
    *k_end = end;
}

// Epilogue store of one accumulator element. EPI: 0 = plain f32,
// 1 = +residual +bias f32, 2 = +residual +bias bf16 out (out is
// uint16_t storage passed as float*). residual/bias may be null
// individually in EPI 1/2. Caller bounds-checks row/col.
template <int EPI>
__device__ __forceinline__ void epi_store(float* out, const float* residual,
                                          const float* bias, long long idx,
                                          int col, float acc) {
    if (EPI == 0) {
        out[idx] = acc;
    } else {
        float v = acc;
        if (residual != nullptr) v += residual[idx];
        if (bias != nullptr) v += bias[col];
        if (EPI == 2) {
            reinterpret_cast<uint16_t*>(out)[idx] = mf_f32_to_bf16(v);
        } else {
            out[idx] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// MFMA kernel (CDNA3): waves of 64 in a (BM/WM)x(BN/WN) grid; each wave
// owns a WMxWN sub-tile. grid.z = batch * split (split-K slices write
// partials; split=1 is the plain GEMM). EPI selects the epilogue.
// ---------------------------------------------------------------------------
template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 64)
    gemm_mfma_bf16_kernel(const uint16_t* __restrict__ a,
                          const uint16_t* __restrict__ b,
                          float* __restrict__ out,
                          const float* __restrict__ residual,
                          const float* __restrict__ bias, int m, int n,
                          int k, int trans_a, int trans_b,
                          long long a_stride, long long b_stride, int split,
                          int vec, int permute) {
#if defined(__gfx942__) || defined(__gfx940__) || defined(__gfx941__) || \
    defined(MOREL_FLOW_HOST_STUB)
    constexpr int kThreads = (BM / WM) * (BN / WN) * 64;
    __shared__ uint16_t as[STAGES][BM * kLdsStride];
    __shared__ uint16_t bt[STAGES][BN * kLdsStride];

    const int batch_idx = (int)blockIdx.z / split;
    const int split_idx = (int)blockIdx.z % split;
    a += (long long)batch_idx * a_stride;
    b += (long long)batch_idx * b_stride;
    out += ((long long)batch_idx * split + split_idx) * m * n;
    if (residual != nullptr) residual += (long long)batch_idx * m * n;

    int k_begin, k_end;
    splitk_slice(k, split, split_idx, &k_begin, &k_end);
    const int npanels = (k_end - k_begin + kBlockK - 1) / kBlockK;

    const int tid = threadIdx.x;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int wave_m = wave / (BN / WN);
    const int wave_n = wave % (BN / WN);
    const int lane_rc = lane & 15;       // A row / B column / C column
    const int lane_k = (lane >> 4) * 4;  // k group base (0,4,8,12)

    mf_float4 acc[WM / 16][WN / 16] = {};

    if (npanels > 0) {
        load_panels<BM, BN, kThreads>(a, b, as[0], bt[0], bm, bn, k_begin,
                                      m, n, k, trans_a, trans_b, vec,
                                      permute, tid);
        if (STAGES == 3 && npanels > 1) {
            load_panels<BM, BN, kThreads>(a, b, as[1], bt[1], bm, bn,
                                          k_begin + kBlockK, m, n, k,
                                          trans_a, trans_b, vec, permute,
                                          tid);
        }
        __syncthreads();
    }
    for (int p = 0; p < npanels; ++p) {
        const int stage = p % STAGES;
        const int prefetch = p + STAGES - 1;
        if (prefetch < npanels) {
            // Prefetch a future panel into its LDS stage while this
            // stage's MFMA instructions run (double/triple buffering).
            load_panels<BM, BN, kThreads>(
                a, b, as[prefetch % STAGES], bt[prefetch % STAGES], bm, bn,
                k_begin + prefetch * kBlockK, m, n, k, trans_a, trans_b,
                vec, permute, tid);
        }
#pragma unroll
        for (int ks = 0; ks < kBlockK / 16; ++ks) {
            mf_short4 a_frag[WM / 16];
            mf_short4 b_frag[WN / 16];
            // Issue each MFMA as soon as its fragments are loaded so
            // LDS latency overlaps earlier matrix instructions.
#pragma unroll
            for (int tm = 0; tm < WM / 16; ++tm) {
                a_frag[tm] = load_frag4(
                    &as[stage][(wave_m * WM + tm * 16 + lane_rc) *
                                   kLdsStride +
                               ks * 16 + lane_k]);
#pragma unroll
                for (int tn = 0; tn < WN / 16; ++tn) {
                    if (tm == 0) {
                        b_frag[tn] = load_frag4(
                            &bt[stage][(wave_n * WN + tn * 16 + lane_rc) *
                                           kLdsStride +
                                       ks * 16 + lane_k]);
                    }
                    acc[tm][tn] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                        a_frag[tm], b_frag[tn], acc[tm][tn], 0, 0, 0);
                }
            }
        }
        __syncthreads();
    }

    // C fragment store: element g -> row 4*(lane/16)+g, col lane%16,
    // within each 16x16 sub-tile.
#pragma unroll
    for (int tm = 0; tm < WM / 16; ++tm) {
#pragma unroll
        for (int tn = 0; tn < WN / 16; ++tn) {
            const int col = bn + wave_n * WN + tn * 16 + lane_rc;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int row = bm + wave_m * WM + tm * 16 + lane_k + g;
                if (row < m && col < n) {
                    epi_store<EPI>(out, residual, bias,
                                   (long long)row * n + col, col,
                                   acc[tm][tn][g]);
                }
            }
        }
    }
#else
    // Wrong-arch device pass: body intentionally empty. The host entry
    // point refuses to launch in this build (build macro + runtime arch
    // check), so this can never silently produce a wrong result.
    (void)a; (void)b; (void)out; (void)residual; (void)bias; (void)m;
    (void)n; (void)k; (void)trans_a; (void)trans_b; (void)a_stride;
    (void)b_stride; (void)split; (void)vec; (void)permute;
#endif
}

// ---------------------------------------------------------------------------
// WMMA kernel (RDNA3): waves of 32 in a (BM/WM)x(BN/WN) grid; each wave
// owns a WMxWN sub-tile (default 32x32 = 2x2 WMMA instructions per
// k-step). grid.z = batch * split; EPI selects the epilogue.
// ---------------------------------------------------------------------------
template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32)
    gemm_wmma_bf16_kernel(const uint16_t* __restrict__ a,
                          const uint16_t* __restrict__ b,
                          float* __restrict__ out,
                          const float* __restrict__ residual,
                          const float* __restrict__ bias, int m, int n,
                          int k, int trans_a, int trans_b,
                          long long a_stride, long long b_stride, int split,
                          int vec, int permute) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || \
    defined(MOREL_FLOW_HOST_STUB)
    constexpr int kThreads = (BM / WM) * (BN / WN) * 32;
    __shared__ uint16_t as[STAGES][BM * kLdsStride];
    __shared__ uint16_t bt[STAGES][BN * kLdsStride];

    const int batch_idx = (int)blockIdx.z / split;
    const int split_idx = (int)blockIdx.z % split;
    a += (long long)batch_idx * a_stride;
    b += (long long)batch_idx * b_stride;
    out += ((long long)batch_idx * split + split_idx) * m * n;
    if (residual != nullptr) residual += (long long)batch_idx * m * n;

    int k_begin, k_end;
    splitk_slice(k, split, split_idx, &k_begin, &k_end);
    const int npanels = (k_end - k_begin + kBlockK - 1) / kBlockK;

    const int tid = threadIdx.x;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave / (BN / WN);
    const int wave_n = wave % (BN / WN);
    const int lane_rc = lane & 15;  // A row / B column / C column.
                                    // Replication: lanes l and l+16 load
                                    // identical fragments via lane_rc.
    const int lane_half = lane >> 4;  // 0 = even C rows, 1 = odd C rows

    mf_float8 acc[WM / 16][WN / 16] = {};

    if (npanels > 0) {
        load_panels<BM, BN, kThreads>(a, b, as[0], bt[0], bm, bn, k_begin,
                                      m, n, k, trans_a, trans_b, vec,
                                      permute, tid);
        if (STAGES == 3 && npanels > 1) {
            load_panels<BM, BN, kThreads>(a, b, as[1], bt[1], bm, bn,
                                          k_begin + kBlockK, m, n, k,
                                          trans_a, trans_b, vec, permute,
                                          tid);
        }
        __syncthreads();
    }
    for (int p = 0; p < npanels; ++p) {
        const int stage = p % STAGES;
        const int prefetch = p + STAGES - 1;
        if (prefetch < npanels) {
            load_panels<BM, BN, kThreads>(
                a, b, as[prefetch % STAGES], bt[prefetch % STAGES], bm, bn,
                k_begin + prefetch * kBlockK, m, n, k, trans_a, trans_b,
                vec, permute, tid);
        }
#pragma unroll
        for (int ks = 0; ks < kBlockK / 16; ++ks) {
            mf_short16 a_frag[WM / 16];
            mf_short16 b_frag[WN / 16];
#pragma unroll
            for (int tm = 0; tm < WM / 16; ++tm) {
                a_frag[tm] = load_frag16(
                    &as[stage][(wave_m * WM + tm * 16 + lane_rc) *
                                   kLdsStride +
                               ks * 16]);
#pragma unroll
                for (int tn = 0; tn < WN / 16; ++tn) {
                    if (tm == 0) {
                        b_frag[tn] = load_frag16(
                            &bt[stage][(wave_n * WN + tn * 16 + lane_rc) *
                                           kLdsStride +
                                       ks * 16]);
                    }
                    acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        a_frag[tm], b_frag[tn], acc[tm][tn]);
                }
            }
        }
        __syncthreads();
    }

    // C fragment store: element g -> row 2*g + lane_half, col lane_rc,
    // within each 16x16 sub-tile (RDNA3 interleaved rows).
#pragma unroll
    for (int tm = 0; tm < WM / 16; ++tm) {
#pragma unroll
        for (int tn = 0; tn < WN / 16; ++tn) {
            const int col = bn + wave_n * WN + tn * 16 + lane_rc;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int row = bm + wave_m * WM + tm * 16 + 2 * g + lane_half;
                if (row < m && col < n) {
                    epi_store<EPI>(out, residual, bias,
                                   (long long)row * n + col, col,
                                   acc[tm][tn][g]);
                }
            }
        }
    }
#else
    // Wrong-arch device pass: see the MFMA kernel note. Host refuses to
    // launch; never a silent wrong result.
    (void)a; (void)b; (void)out; (void)residual; (void)bias; (void)m;
    (void)n; (void)k; (void)trans_a; (void)trans_b; (void)a_stride;
    (void)b_stride; (void)split; (void)vec; (void)permute;
#endif
}

// Split-K reduce: out[batch][i] = sum_s partials[batch][s][i], in
// slice order (deterministic). float4 when mn % 4 == 0 and both
// bases are 16B-aligned (partials slices are mn apart, so mn%4==0
// keeps every slice aligned).
__global__ void __launch_bounds__(256)
    gemm_splitk_reduce_kernel(const float* __restrict__ partials,
                              float* __restrict__ out, long long mn,
                              int split) {
    const long long base = (long long)blockIdx.y * split * mn;
    float* dst = out + (long long)blockIdx.y * mn;
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    if ((mn & 3) == 0 && (((uintptr_t)partials | (uintptr_t)out) & 15u) == 0) {
        const long long mn4 = mn / 4;
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (long long i = tid; i < mn4; i += stride) {
            float4 acc = reinterpret_cast<const float4*>(partials + base)[i];
            for (int s = 1; s < split; ++s) {
                const float4 v = reinterpret_cast<const float4*>(
                    partials + base + (long long)s * mn)[i];
                acc.x += v.x;
                acc.y += v.y;
                acc.z += v.z;
                acc.w += v.w;
            }
            dst4[i] = acc;
        }
    } else {
        for (long long i = tid; i < mn; i += stride) {
            float acc = partials[base + i];
            for (int s = 1; s < split; ++s) {
                acc += partials[base + (long long)s * mn + i];
            }
            dst[i] = acc;
        }
    }
}

// Runtime arch check on the current device, cached per device after
// the first call. The stream is assumed to belong to the current
// device, as everywhere else in MoreLFlow (the tiled kernels launch on
// the caller's stream without switching device). Caching matters:
// hipGetDeviceProperties per launch is host overhead on every GEMM
// and is illegal inside HIP Graph capture. The benign race on first
// concurrent calls writes the same value.
bool current_device_arch_is(const char* const* prefixes, int count) {
    static signed char cache[16] = {-1, -1, -1, -1, -1, -1, -1, -1,
                                    -1, -1, -1, -1, -1, -1, -1, -1};
    // Two families share this helper; cache slots are per family via
    // the prefix pointer identity of the static tables below.
    static const char* const* cached_for[16] = {};
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return false;
    if (device >= 0 && device < 16 && cached_for[device] == prefixes &&
        cache[device] >= 0) {
        return cache[device] != 0;
    }
    hipDeviceProp_t prop;
    bool ok = false;
    if (hipGetDeviceProperties(&prop, device) == hipSuccess) {
        for (int i = 0; i < count; ++i) {
            if (strncmp(prop.gcnArchName, prefixes[i], strlen(prefixes[i])) ==
                0) {
                ok = true;
                break;
            }
        }
    }
    if (device >= 0 && device < 16) {
        cached_for[device] = prefixes;
        cache[device] = ok ? 1 : 0;
    }
    return ok;
}

int validate_gemm_args(const uint16_t* a, const uint16_t* b, const float* out,
                       int m, int n, int k, int batch, int config, int split,
                       const float* residual, const float* bias,
                       int out_bf16) {
    if (a == nullptr || b == nullptr || out == nullptr) {
        return MOREL_FLOW_MATRIX_ERR_INVALID_ARG;
    }
    if (m <= 0 || n <= 0 || k <= 0) {
        return MOREL_FLOW_MATRIX_ERR_INVALID_ARG;
    }
    if (batch <= 0 || batch > 65535) {
        return MOREL_FLOW_MATRIX_ERR_INVALID_ARG;
    }
    if (config < 0 || config > 3) {
        return MOREL_FLOW_MATRIX_ERR_INVALID_ARG;
    }
    if (split < 1 || split > 16 || batch * split > 65535) {
        return MOREL_FLOW_MATRIX_ERR_INVALID_ARG;
    }
    // Epilogue fusion with split-K would add residual/bias once per
    // slice (and bf16 partials would lose the f32 accumulation):
    // reject loudly instead of producing a wrong result.
    if (split > 1 && (residual != nullptr || bias != nullptr || out_bf16)) {
        return MOREL_FLOW_MATRIX_ERR_INVALID_ARG;
    }
    return 0;
}

// Host proof for uint4 panel loads: 16B-aligned bases, contiguous dims
// and batch strides multiples of 8 elements. (Panel-internal bounds
// and the tail k-panel are handled in the kernel.)
int vec_loads_ok(const uint16_t* a, const uint16_t* b, int m, int n, int k,
                 int trans_a, int trans_b, long long a_stride,
                 long long b_stride) {
    if (((uintptr_t)a & 15) != 0 || ((uintptr_t)b & 15) != 0) return 0;
    const int a_contig = trans_a ? m : k;
    const int b_contig = trans_b ? k : n;
    if (a_contig % 8 != 0 || b_contig % 8 != 0) return 0;
    if (a_stride % 8 != 0 || b_stride % 8 != 0) return 0;
    return 1;
}

// Shape heuristic for the legacy (config-less) entry points, mirroring
// src/gemm_select.rs::select_gemm_config. Dispatch uses *_ex with the
// Rust-side choice; this only keeps the old symbols well-tuned.
int default_config(int m, int n) {
    const long long huge = (long long)m * n >= (1 << 18);
    if (m >= 128 && n >= 128 && huge) return MOREL_FLOW_GEMM_CFG_128X128;
    if (m >= 128 && huge) return MOREL_FLOW_GEMM_CFG_128X64;
    if (n >= 128 && huge) return MOREL_FLOW_GEMM_CFG_64X128;
    return MOREL_FLOW_GEMM_CFG_64X64;
}

// --- env tuning switches (parsed once per process; spellings mirror
// src/gemm_select.rs parse_*_env — keep in lockstep) ---------------------
// MOREL_FLOW_GEMM_WAVE=32x32|64x32|32x64   (default 32x32)
// MOREL_FLOW_GEMM_STAGES=2|3               (default 2; 3 only 128x128)
// MOREL_FLOW_GEMM_PANEL_PERMUTE=0|1        (default 1; see bank analysis)
// Unknown values warn once and use the default. The benign race on
// first concurrent calls writes the same value.

int gemm_wave_env() {  // encodes WM*1000+WN
    static int wave = -1;
    if (wave >= 0) return wave;
    wave = 32 * 1000 + 32;
    const char* v = getenv("MOREL_FLOW_GEMM_WAVE");
    if (v == nullptr || v[0] == '\0' || strcmp(v, "32x32") == 0) {
        wave = 32 * 1000 + 32;
    } else if (strcmp(v, "64x32") == 0) {
        wave = 64 * 1000 + 32;
    } else if (strcmp(v, "32x64") == 0) {
        wave = 32 * 1000 + 64;
    } else {
        fprintf(stderr,
                "MoreLFlow: unknown MOREL_FLOW_GEMM_WAVE '%s' (expected "
                "32x32, 64x32 or 32x64); using 32x32\n",
                v);
    }
    return wave;
}

int gemm_stages_env() {
    static int stages = -1;
    if (stages >= 0) return stages;
    stages = 2;
    const char* v = getenv("MOREL_FLOW_GEMM_STAGES");
    if (v == nullptr || v[0] == '\0' || strcmp(v, "2") == 0) {
        stages = 2;
    } else if (strcmp(v, "3") == 0) {
        stages = 3;
    } else {
        fprintf(stderr,
                "MoreLFlow: unknown MOREL_FLOW_GEMM_STAGES '%s' "
                "(expected 2 or 3); using 2\n",
                v);
    }
    return stages;
}

int gemm_panel_permute_env() {
    static int permute = -1;
    if (permute >= 0) return permute;
    permute = 1;
    const char* v = getenv("MOREL_FLOW_GEMM_PANEL_PERMUTE");
    if (v == nullptr || v[0] == '\0' || strcmp(v, "1") == 0) {
        permute = 1;
    } else if (strcmp(v, "0") == 0) {
        permute = 0;
    } else {
        fprintf(stderr,
                "MoreLFlow: unknown MOREL_FLOW_GEMM_PANEL_PERMUTE '%s' "
                "(expected 0 or 1); using 1\n",
                v);
    }
    return permute;
}

// Launch one instantiation. ARCH: 0 = MFMA (wave64), 1 = WMMA
// (wave32). Threads follow from the wave tile.
template <int ARCH, int BM, int BN, int WM, int WN, int STAGES, int EPI>
int launch_gemm(const uint16_t* a, const uint16_t* b, float* out,
                const float* residual, const float* bias, int m, int n,
                int k, int trans_a, int trans_b, int batch,
                long long a_stride, long long b_stride, int split, int vec,
                int permute, void* stream) {
    dim3 grid((n + BN - 1) / BN, (m + BM - 1) / BM, batch * split);
    if (ARCH == 1) {
        constexpr int threads = (BM / WM) * (BN / WN) * 32;
        MF_LAUNCH((gemm_wmma_bf16_kernel<BM, BN, WM, WN, STAGES, EPI>), grid,
                  threads, stream, a, b, out, residual, bias, m, n, k,
                  trans_a, trans_b, a_stride, b_stride, split, vec, permute);
    } else {
        constexpr int threads = (BM / WM) * (BN / WN) * 64;
        MF_LAUNCH((gemm_mfma_bf16_kernel<BM, BN, WM, WN, STAGES, EPI>), grid,
                  threads, stream, a, b, out, residual, bias, m, n, k,
                  trans_a, trans_b, a_stride, b_stride, split, vec, permute);
    }
    return (int)hipGetLastError();
}

// Wave/stage dispatch for one block tile. Wave variants are only
// instantiated for tiles with a 128 edge (64x64 at wave 64x32 would
// be 2 waves/block — not a useful A/B point) and stages=3 only for
// 128x128 (occupancy-free there, costly elsewhere); other requests
// fall back to 32x32 / stages=2, same math either way.
template <int ARCH, int BM, int BN, int EPI>
int launch_tiled(const uint16_t* a, const uint16_t* b, float* out,
                 const float* residual, const float* bias, int m, int n,
                 int k, int trans_a, int trans_b, int batch,
                 long long a_stride, long long b_stride, int split, int vec,
                 int permute, void* stream) {
    const int wave = gemm_wave_env();
    const int stages = gemm_stages_env();
    if (BM == 128 && BN == 128 && stages == 3) {
        if (wave == 64 * 1000 + 32) {
            return launch_gemm<ARCH, BM, BN, 64, 32, 3, EPI>(
                a, b, out, residual, bias, m, n, k, trans_a, trans_b, batch,
                a_stride, b_stride, split, vec, permute, stream);
        }
        if (wave == 32 * 1000 + 64) {
            return launch_gemm<ARCH, BM, BN, 32, 64, 3, EPI>(
                a, b, out, residual, bias, m, n, k, trans_a, trans_b, batch,
                a_stride, b_stride, split, vec, permute, stream);
        }
        return launch_gemm<ARCH, BM, BN, 32, 32, 3, EPI>(
            a, b, out, residual, bias, m, n, k, trans_a, trans_b, batch,
            a_stride, b_stride, split, vec, permute, stream);
    }
    if ((BM == 128 || BN == 128) && wave == 64 * 1000 + 32 && BM % 64 == 0) {
        return launch_gemm<ARCH, BM, BN, 64, 32, 2, EPI>(
            a, b, out, residual, bias, m, n, k, trans_a, trans_b, batch,
            a_stride, b_stride, split, vec, permute, stream);
    }
    if ((BM == 128 || BN == 128) && wave == 32 * 1000 + 64 && BN % 64 == 0) {
        return launch_gemm<ARCH, BM, BN, 32, 64, 2, EPI>(
            a, b, out, residual, bias, m, n, k, trans_a, trans_b, batch,
            a_stride, b_stride, split, vec, permute, stream);
    }
    return launch_gemm<ARCH, BM, BN, 32, 32, 2, EPI>(
        a, b, out, residual, bias, m, n, k, trans_a, trans_b, batch,
        a_stride, b_stride, split, vec, permute, stream);
}

template <int ARCH, int EPI>
int launch_config(int config, const uint16_t* a, const uint16_t* b,
                  float* out, const float* residual, const float* bias,
                  int m, int n, int k, int trans_a, int trans_b, int batch,
                  long long a_stride, long long b_stride, int split, int vec,
                  int permute, void* stream) {
    switch (config) {
        case MOREL_FLOW_GEMM_CFG_128X128:
            // MFMA wave64: 128x128 at wave 32x32 would be 1024
            // threads; map to 128x64 (documented in the header,
            // identical results). WMMA takes the real 128x128.
            if (ARCH == 0) {
                return launch_tiled<ARCH, 128, 64, EPI>(
                    a, b, out, residual, bias, m, n, k, trans_a, trans_b,
                    batch, a_stride, b_stride, split, vec, permute, stream);
            }
            return launch_tiled<ARCH, 128, 128, EPI>(
                a, b, out, residual, bias, m, n, k, trans_a, trans_b, batch,
                a_stride, b_stride, split, vec, permute, stream);
        case MOREL_FLOW_GEMM_CFG_128X64:
            return launch_tiled<ARCH, 128, 64, EPI>(
                a, b, out, residual, bias, m, n, k, trans_a, trans_b, batch,
                a_stride, b_stride, split, vec, permute, stream);
        case MOREL_FLOW_GEMM_CFG_64X128:
            return launch_tiled<ARCH, 64, 128, EPI>(
                a, b, out, residual, bias, m, n, k, trans_a, trans_b, batch,
                a_stride, b_stride, split, vec, permute, stream);
        default:
            return launch_tiled<ARCH, 64, 64, EPI>(
                a, b, out, residual, bias, m, n, k, trans_a, trans_b, batch,
                a_stride, b_stride, split, vec, permute, stream);
    }
}

template <int ARCH>
int gemm_ex2_impl(const uint16_t* a, const uint16_t* b, float* out, int m,
                  int n, int k, int trans_a, int trans_b, int batch,
                  long long a_stride, long long b_stride, int config,
                  int split, const float* residual, const float* bias,
                  int out_bf16, void* stream) {
    const int valid = validate_gemm_args(a, b, out, m, n, k, batch, config,
                                         split, residual, bias, out_bf16);
    if (valid != 0) return valid;
    const int vec = vec_loads_ok(a, b, m, n, k, trans_a, trans_b, a_stride,
                                 b_stride);
    const int permute = gemm_panel_permute_env();
    if (out_bf16) {
        return launch_config<ARCH, 2>(config, a, b, out, residual, bias, m, n,
                                      k, trans_a, trans_b, batch, a_stride,
                                      b_stride, split, vec, permute, stream);
    }
    if (residual != nullptr || bias != nullptr) {
        return launch_config<ARCH, 1>(config, a, b, out, residual, bias, m, n,
                                      k, trans_a, trans_b, batch, a_stride,
                                      b_stride, split, vec, permute, stream);
    }
    return launch_config<ARCH, 0>(config, a, b, out, residual, bias, m, n, k,
                                  trans_a, trans_b, batch, a_stride, b_stride,
                                  split, vec, permute, stream);
}

}  // namespace

extern "C" int morel_flow_gemm_mfma_bf16_ex2(
    const uint16_t* a, const uint16_t* b, float* out, int m, int n, int k,
    int trans_a, int trans_b, int batch, long long a_stride,
    long long b_stride, int config, int split, const float* residual,
    const float* bias, int out_bf16, void* stream) {
#if MOREL_FLOW_TARGET_GFX942
    static const char* const kArches[] = {"gfx940", "gfx941", "gfx942"};
    if (!current_device_arch_is(kArches, 3)) {
        return MOREL_FLOW_MATRIX_ERR_UNSUPPORTED_ARCH;
    }
    return gemm_ex2_impl<0>(a, b, out, m, n, k, trans_a, trans_b, batch,
                            a_stride, b_stride, config, split, residual, bias,
                            out_bf16, stream);
#else
    (void)a; (void)b; (void)out; (void)m; (void)n; (void)k;
    (void)trans_a; (void)trans_b; (void)batch; (void)a_stride;
    (void)b_stride; (void)config; (void)split; (void)residual;
    (void)bias; (void)out_bf16; (void)stream;
    return MOREL_FLOW_MATRIX_ERR_UNSUPPORTED_ARCH;
#endif
}

extern "C" int morel_flow_gemm_wmma_bf16_ex2(
    const uint16_t* a, const uint16_t* b, float* out, int m, int n, int k,
    int trans_a, int trans_b, int batch, long long a_stride,
    long long b_stride, int config, int split, const float* residual,
    const float* bias, int out_bf16, void* stream) {
#if MOREL_FLOW_TARGET_GFX1100
    static const char* const kArches[] = {"gfx1100", "gfx1101", "gfx1102",
                                          "gfx1103", "gfx1150", "gfx1151",
                                          "gfx1152", "gfx1153"};
    if (!current_device_arch_is(kArches, 8)) {
        return MOREL_FLOW_MATRIX_ERR_UNSUPPORTED_ARCH;
    }
    return gemm_ex2_impl<1>(a, b, out, m, n, k, trans_a, trans_b, batch,
                            a_stride, b_stride, config, split, residual, bias,
                            out_bf16, stream);
#else
    (void)a; (void)b; (void)out; (void)m; (void)n; (void)k;
    (void)trans_a; (void)trans_b; (void)batch; (void)a_stride;
    (void)b_stride; (void)config; (void)split; (void)residual;
    (void)bias; (void)out_bf16; (void)stream;
    return MOREL_FLOW_MATRIX_ERR_UNSUPPORTED_ARCH;
#endif
}

extern "C" int morel_flow_gemm_mfma_bf16_ex(
    const uint16_t* a, const uint16_t* b, float* out, int m, int n, int k,
    int trans_a, int trans_b, int batch, long long a_stride,
    long long b_stride, int config, void* stream) {
    return morel_flow_gemm_mfma_bf16_ex2(a, b, out, m, n, k, trans_a,
                                         trans_b, batch, a_stride, b_stride,
                                         config, 1, nullptr, nullptr, 0,
                                         stream);
}

extern "C" int morel_flow_gemm_wmma_bf16_ex(
    const uint16_t* a, const uint16_t* b, float* out, int m, int n, int k,
    int trans_a, int trans_b, int batch, long long a_stride,
    long long b_stride, int config, void* stream) {
    return morel_flow_gemm_wmma_bf16_ex2(a, b, out, m, n, k, trans_a,
                                         trans_b, batch, a_stride, b_stride,
                                         config, 1, nullptr, nullptr, 0,
                                         stream);
}

extern "C" int morel_flow_gemm_mfma_bf16(const uint16_t* a, const uint16_t* b,
                                         float* out, int m, int n, int k,
                                         int trans_b, void* stream) {
    return morel_flow_gemm_mfma_bf16_ex(a, b, out, m, n, k, 0, trans_b, 1, 0,
                                        0, default_config(m, n), stream);
}

extern "C" int morel_flow_gemm_wmma_bf16(const uint16_t* a, const uint16_t* b,
                                         float* out, int m, int n, int k,
                                         int trans_b, void* stream) {
    return morel_flow_gemm_wmma_bf16_ex(a, b, out, m, n, k, 0, trans_b, 1, 0,
                                        0, default_config(m, n), stream);
}

// Arch-independent (plain f32 reduce): no arch guard, runs anywhere
// the split-K partials were produced.
extern "C" int morel_flow_gemm_splitk_reduce(const float* partials,
                                             float* out, int batch,
                                             long long mn, int split,
                                             void* stream) {
    if (partials == nullptr || out == nullptr || batch <= 0 || mn <= 0 ||
        split < 2 || split > 16) {
        return MOREL_FLOW_MATRIX_ERR_INVALID_ARG;
    }
    long long blocks = (mn / 4 + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535;
    dim3 grid((unsigned)blocks, (unsigned)batch);
    MF_LAUNCH(gemm_splitk_reduce_kernel, grid, 256, stream, partials, out, mn,
              split);
    return (int)hipGetLastError();
}
