// MoreLFlow matrix-core GEMM: MFMA (CDNA3/gfx942) and WMMA (RDNA3/gfx1100),
// hand-written HIP, bf16 inputs with f32 accumulation and f32 output.
// No rocBLAS/MIOpen/Triton, same rule as morel_flow_kernels.hip.
//
// Contract:
//   out[m,n] = sum_k a[m,k] * b[k,n]
//   trans_a != 0: a is stored [k,m] (dW shape: grad^T @ activations
//                 without materializing the transposed grad)
//   trans_b != 0: b is stored [n,k] (Linear weight layout, out = a @ b^T)
//   Batched form (*_ex): grid.z is the flattened batch; a_stride /
//   b_stride are per-batch element strides (0 = broadcast that operand
//   over the batch), out batch stride is m*n. batch must be in
//   [1, 65535] (gridDim.z limit).
//   config selects the block tile (src/gemm_select.rs::GemmConfig):
//     0 = 64x64, 1 = 128x64, 2 = 64x128, 3 = 128x128 (WMMA only;
//         MFMA maps 3 -> 128x64 because wave64 would need 1024
//         threads/block; the mapping is documented, results identical).
//   All tiers: BK=32 k-panel (two 16-wide matrix k-steps), two LDS
//   stages (double buffering), wave tile 32x32, vectorized uint4
//   global panel loads when alignment allows (host-checked), padded
//   LDS stride (BK+4) so fragment rows land in distinct LDS banks.
// All pointers are device pointers; bf16 buffers are raw uint16_t bits.
// `stream` is a hipStream_t (void*). m, n, k must all be > 0. Boundary
// elements are zero-filled on panel load and stores are bounds-checked,
// so any m/n/k > 0 is correct; dispatch still routes ragged/small
// shapes to the tiled GEMM (src/gemm_select.rs).
//
// Return value: 0 on successful launch (hipSuccess), a hipError_t from
// the launch/runtime check, or one of the MOREL_FLOW_MATRIX_ERR_* codes
// below. A nonzero return means `out` was NOT written by this call.
//
// Arch safety (no silent wrong results): each entry point only launches
// when BOTH (a) the translation unit was compiled for the matching arch
// family, signalled by the build defining MOREL_FLOW_TARGET_GFX942=1 or
// MOREL_FLOW_TARGET_GFX1100=1 alongside --offload-arch, and (b) the
// current device's gcnArchName matches that family at runtime. The
// runtime check result is cached per device after the first call (it
// used to run hipGetDeviceProperties on every launch, which also made
// HIP Graph capture of a step containing a matrix GEMM impossible).
// Otherwise it returns MOREL_FLOW_MATRIX_ERR_UNSUPPORTED_ARCH and the
// caller must fall back to the tiled GEMM (src/gemm_select.rs encodes
// that choice). The symbols exist in every build so linking never
// depends on arch.
//
// Build wiring (build.rs): morel_flow_matrix.hip is compiled next to
// morel_flow_kernels.hip, with -DMOREL_FLOW_TARGET_GFX942=1 when
// MOREL_FLOW_ARCH is gfx940/941/942 or -DMOREL_FLOW_TARGET_GFX1100=1
// when it is gfx1100-1103/gfx1150-1153 (no macro otherwise).
// Dispatch wiring: src/rocm.rs::gemm_bf16_ex selects via
// src/gemm_select.rs and falls back to the tiled bf16 GEMM on
// MOREL_FLOW_MATRIX_ERR_UNSUPPORTED_ARCH.
//
// NOTE: compiled with real hipcc (gfx1100), not yet run on a GPU.
// Fragment layouts follow AMD's
// ROCm handbook (CDNA dense MFMA / RDNA3 dense WMMA builtins) and are
// documented per-lane in morel_flow_matrix.hip; verify on hardware with
// small shapes against the CPU reference before trusting results.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Distinct from hipError_t values so dispatch can tell "wrong arch, fall
// back to tiled" apart from a real HIP failure.
#define MOREL_FLOW_MATRIX_ERR_UNSUPPORTED_ARCH 10001
#define MOREL_FLOW_MATRIX_ERR_INVALID_ARG 10002

// Block-tile config codes (src/gemm_select.rs::GemmConfig::code).
#define MOREL_FLOW_GEMM_CFG_64X64 0
#define MOREL_FLOW_GEMM_CFG_128X64 1
#define MOREL_FLOW_GEMM_CFG_64X128 2
#define MOREL_FLOW_GEMM_CFG_128X128 3

// CDNA3 MFMA GEMM (gfx942; also accepts gfx940/gfx941 devices).
int morel_flow_gemm_mfma_bf16(const uint16_t* a, const uint16_t* b,
                              float* out, int m, int n, int k, int trans_b,
                              void* stream);
int morel_flow_gemm_mfma_bf16_ex(const uint16_t* a, const uint16_t* b,
                                 float* out, int m, int n, int k,
                                 int trans_a, int trans_b, int batch,
                                 long long a_stride, long long b_stride,
                                 int config, void* stream);

// RDNA3 WMMA GEMM (gfx1100; also accepts gfx1101-1103/gfx1150-1153).
int morel_flow_gemm_wmma_bf16(const uint16_t* a, const uint16_t* b,
                              float* out, int m, int n, int k, int trans_b,
                              void* stream);
int morel_flow_gemm_wmma_bf16_ex(const uint16_t* a, const uint16_t* b,
                                 float* out, int m, int n, int k,
                                 int trans_a, int trans_b, int batch,
                                 long long a_stride, long long b_stride,
                                 int config, void* stream);

// *_ex2: split-K + epilogue fusion (2026-12-18 kernel-efficiency
// round; see morel_flow_matrix.hip header for the full analysis).
//   split in [1,16], batch*split <= 65535. split > 1: `out` is the
//   partials workspace [batch][split][m][n] f32, each block reduces
//   a panel-aligned k slice; finish with morel_flow_gemm_splitk_reduce.
//   split == 1: out = acc + residual[m,n] + bias[n] (either may be
//   NULL), written f32, or bf16 when out_bf16 != 0 (out then points
//   to uint16_t storage). Epilogue args with split > 1 are rejected
//   (MOREL_FLOW_MATRIX_ERR_INVALID_ARG), never silently misapplied.
// Env tuning (read once per process by the host entries):
//   MOREL_FLOW_GEMM_WAVE=32x32|64x32|32x64 (default 32x32)
//   MOREL_FLOW_GEMM_STAGES=2|3 (default 2; 3 only at 128x128)
//   MOREL_FLOW_GEMM_PANEL_PERMUTE=0|1 (default 1)
int morel_flow_gemm_mfma_bf16_ex2(const uint16_t* a, const uint16_t* b,
                                  float* out, int m, int n, int k,
                                  int trans_a, int trans_b, int batch,
                                  long long a_stride, long long b_stride,
                                  int config, int split,
                                  const float* residual, const float* bias,
                                  int out_bf16, void* stream);
int morel_flow_gemm_wmma_bf16_ex2(const uint16_t* a, const uint16_t* b,
                                  float* out, int m, int n, int k,
                                  int trans_a, int trans_b, int batch,
                                  long long a_stride, long long b_stride,
                                  int config, int split,
                                  const float* residual, const float* bias,
                                  int out_bf16, void* stream);

// Split-K reduce: out[batch][i] = sum_s partials[batch][s][i] in
// slice order (deterministic). split in [2,16], mn = m*n > 0.
int morel_flow_gemm_splitk_reduce(const float* partials, float* out,
                                  int batch, long long mn, int split,
                                  void* stream);

#ifdef __cplusplus
}
#endif
