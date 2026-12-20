// MoreLFlow hand-written HIP kernels.
//
// Rules of this file (the whole point of MoreLFlow):
//   * Every operator is written by hand here. No rocBLAS, no MIOpen, no
//     Triton, no ATen. If it is not in this file, MoreLFlow does not run it.
//   * Vectorized global access (float4) wherever alignment allows, wavefront
//     shuffle reductions instead of shared-memory round trips, one launch per
//     fused operator.
//   * Correctness oracle is src/cpu.rs; tolerances live in docs/BENCHMARK.md.
//
// Scope: f32 rms_norm / fused_add_rms_norm / silu_mul / softmax_rows;
// bf16 rms_norm / fused_add_rms_norm / silu_mul (f32 accumulation, packed
// uint32_t pair access); shared-memory tiled GEMM (f32, and bf16-in /
// f32-out; trans_a/trans_b, broadcast batch); embedding; RoPE;
// elementwise add/mul/tanh/sigmoid; generic <=4D permute copy; naive
// causal attention (online softmax); delta-rule recurrence (state in
// LDS). Framework section at the bottom: generic broadcast binary /
// unary / strided copy / reduce / cumsum / triangular solve plus the
// hand-written f32 backward kernels (matmul backward reuses the GEMM).
// Still roadmap, never silently delegated: MFMA GEMM (separate file),
// FlashAttention-style blocked attention + its backward, delta-rule
// recurrent backward (the framework differentiates the chunkwise form
// instead), bf16 backwards, fp16.
//
// NOTE: compiled with real hipcc (gfx1100), not yet run on a GPU.
// examples/rocm_train_step.rs --check / rocm_bench.rs check every op
// against the CPU reference first; see docs/ROCM_VALIDATION.md.

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "morel_flow_kernels.h"


namespace {

constexpr int kBlock = 256;

// Vectorized-access alignment guards. Length divisibility alone does
// not make a float4/uint32 access legal: an offset view
// (DeviceBuffer::view) can start at any element. Every vectorized
// path below checks the base addresses it dereferences and falls
// back to the scalar path when they are not aligned enough.
__device__ __forceinline__ bool aligned16(const void* p) {
    return ((uintptr_t)p & 15u) == 0;
}
__device__ __forceinline__ bool aligned4(const void* p) {
    return ((uintptr_t)p & 3u) == 0;
}

// Host-side env flag, parsed once per distinct name (small static
// table; kernel-efficiency A/B switches: MOREL_FLOW_CE_VEC,
// MOREL_FLOW_FLASH_VEC, MOREL_FLOW_DELTA_VEC — all default 1 =
// vectorized path when alignment/shape allow, 0 = original scalar
// path). Unknown values warn once and use the default.
inline int env_flag_once(const char* name, int dflt) {
    struct Entry {
        const char* name;
        int value;
    };
    static Entry entries[8] = {};
    static int count = 0;
    for (int i = 0; i < count; ++i) {
        if (strcmp(entries[i].name, name) == 0) return entries[i].value;
    }
    int value = dflt;
    const char* v = getenv(name);
    if (v != nullptr && v[0] != '\0') {
        if (strcmp(v, "0") == 0) {
            value = 0;
        } else if (strcmp(v, "1") == 0) {
            value = 1;
        } else {
            fprintf(stderr,
                    "MoreLFlow: unknown %s '%s' (expected 0 or 1); "
                    "using %d\n",
                    name, v, dflt);
        }
    }
    if (count < 8) entries[count++] = {name, value};
    return value;
}

// bf16 conversion helpers. HIP 7.16's amd_uint16_t.h exposes only
// the scalar struct uint16_t; the CUDA-style packed type and
// conversion intrinsics do not exist there (verified on gfx1100 /
// hipcc HIP 7.16: unknown type / undeclared identifier). So bf16
// storage is uint16_t bits and packed pairs are uint32_t, converted
// by hand: widening is exact (bf16 = top half of f32), narrowing is
// round-to-nearest-even with NaN -> quiet NaN, bit-identical to
// src/bf16.rs (Bf16::to_f32 / Bf16::from_f32). Same convention as
// morel_flow_matrix.hip, which already used raw uint16_t.
__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.u = (uint32_t)bits << 16;
    return cvt.f;
}

__device__ __forceinline__ uint16_t f32_to_bf16(float v) {
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.f = v;
    const uint32_t bits = cvt.u;
    // NaN (exponent all ones, mantissa nonzero): keep sign+exponent,
    // force the quiet bit, never produce inf (matches bf16.rs).
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t)((bits >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = ((bits >> 16) & 1u) + 0x7fffu;
    return (uint16_t)((bits + rounding_bias) >> 16);
}

// Packed pair: low half = first element, high half = second
// (little-endian element order, same memory layout as two uint16_t).
__device__ __forceinline__ float2 bf16x2_to_float2(uint32_t packed) {
    return make_float2(bf16_to_f32((uint16_t)(packed & 0xffffu)),
                       bf16_to_f32((uint16_t)(packed >> 16)));
}

__device__ __forceinline__ uint32_t float2_to_bf16x2(float a, float b) {
    return (uint32_t)f32_to_bf16(a) | ((uint32_t)f32_to_bf16(b) << 16);
}

// Sum reduction across the whole block. warpSize is 32 on RDNA (gfx11xx,
// e.g. W7900D) and 64 on CDNA (gfx94x, e.g. MI300X); both are handled by
// using the runtime warpSize and a shared array sized for the worst case.
__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float warp_sums[kBlock / 32];
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset);
    }
    const int lane = threadIdx.x % warpSize;
    const int warp = threadIdx.x / warpSize;
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    const int n_warps = blockDim.x / warpSize;
    if (warp == 0) {
        v = (lane < n_warps) ? warp_sums[lane] : 0.0f;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            v += __shfl_down(v, offset);
        }
        if (lane == 0) warp_sums[0] = v;
    }
    __syncthreads();
    return warp_sums[0];
}

__device__ __forceinline__ float block_reduce_max(float v) {
    __shared__ float warp_max[kBlock / 32];
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down(v, offset));
    }
    const int lane = threadIdx.x % warpSize;
    const int warp = threadIdx.x / warpSize;
    if (lane == 0) warp_max[warp] = v;
    __syncthreads();
    const int n_warps = blockDim.x / warpSize;
    if (warp == 0) {
        v = (lane < n_warps) ? warp_max[lane] : -INFINITY;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_down(v, offset));
        }
        if (lane == 0) warp_max[0] = v;
    }
    __syncthreads();
    return warp_max[0];
}

// One block per row. cols % 4 == 0 takes the float4 path (the common case:
// hidden sizes are multiples of 256); anything else falls back to scalar.
__global__ void rms_norm_f32_kernel(const float* __restrict__ x,
                                    const float* __restrict__ weight,
                                    float* __restrict__ out, int cols,
                                    float eps) {
    const float* row = x + (long long)blockIdx.x * cols;
    float* out_row = out + (long long)blockIdx.x * cols;

    const bool vec4 = (cols & 3) == 0 && aligned16(x) &&
                      aligned16(weight) && aligned16(out);
    float sum_sq = 0.0f;
    if (vec4) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const int n4 = cols / 4;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = row4[i];
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = threadIdx.x; i < cols; i += blockDim.x) {
            sum_sq += row[i] * row[i];
        }
    }
    sum_sq = block_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / (float)cols + eps);

    if (vec4) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        float4* out4 = reinterpret_cast<float4*>(out_row);
        const int n4 = cols / 4;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = row4[i];
            float4 w = w4[i];
            out4[i] = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                  v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        }
    } else {
        for (int i = threadIdx.x; i < cols; i += blockDim.x) {
            out_row[i] = row[i] * inv_rms * weight[i];
        }
    }
}

// residual += x; out = rms_norm(residual) * weight. One launch, and the
// residual row is re-read from L1/L2 for the normalize pass instead of a
// second kernel re-reading it from HBM.
__global__ void fused_add_rms_norm_f32_kernel(const float* __restrict__ x,
                                              float* __restrict__ residual,
                                              const float* __restrict__ weight,
                                              float* __restrict__ out,
                                              int cols, float eps) {
    const float* x_row = x + (long long)blockIdx.x * cols;
    float* res_row = residual + (long long)blockIdx.x * cols;
    float* out_row = out + (long long)blockIdx.x * cols;

    const bool vec4 = (cols & 3) == 0 && aligned16(x) &&
                      aligned16(residual) && aligned16(weight) &&
                      aligned16(out);
    float sum_sq = 0.0f;
    if (vec4) {
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        float4* res4 = reinterpret_cast<float4*>(res_row);
        const int n4 = cols / 4;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 a = x4[i];
            float4 b = res4[i];
            float4 s = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            res4[i] = s;
            sum_sq += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
        }
    } else {
        for (int i = threadIdx.x; i < cols; i += blockDim.x) {
            float s = x_row[i] + res_row[i];
            res_row[i] = s;
            sum_sq += s * s;
        }
    }
    sum_sq = block_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / (float)cols + eps);

    if (vec4) {
        const float4* res4 = reinterpret_cast<const float4*>(res_row);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        float4* out4 = reinterpret_cast<float4*>(out_row);
        const int n4 = cols / 4;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = res4[i];
            float4 w = w4[i];
            out4[i] = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                  v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        }
    } else {
        for (int i = threadIdx.x; i < cols; i += blockDim.x) {
            out_row[i] = res_row[i] * inv_rms * weight[i];
        }
    }
}

__device__ __forceinline__ float silu(float v) {
    return v / (1.0f + expf(-v));
}

__global__ void silu_mul_f32_kernel(const float* __restrict__ gate,
                                    const float* __restrict__ up,
                                    float* __restrict__ out, long long n) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    if ((n & 3) == 0 && aligned16(gate) && aligned16(up) &&
        aligned16(out)) {
        const float4* g4 = reinterpret_cast<const float4*>(gate);
        const float4* u4 = reinterpret_cast<const float4*>(up);
        float4* o4 = reinterpret_cast<float4*>(out);
        const long long n4 = n / 4;
        for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
             i < n4; i += stride) {
            float4 g = g4[i];
            float4 u = u4[i];
            o4[i] = make_float4(silu(g.x) * u.x, silu(g.y) * u.y,
                                silu(g.z) * u.z, silu(g.w) * u.w);
        }
    } else {
        for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
             i < n; i += stride) {
            out[i] = silu(gate[i]) * up[i];
        }
    }
}

__global__ void softmax_rows_f32_kernel(const float* __restrict__ x,
                                        float* __restrict__ out, int cols) {
    const float* row = x + (long long)blockIdx.x * cols;
    float* out_row = out + (long long)blockIdx.x * cols;

    float row_max = -INFINITY;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        row_max = fmaxf(row_max, row[i]);
    }
    row_max = block_reduce_max(row_max);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float e = expf(row[i] - row_max);
        out_row[i] = e;
        sum += e;
    }
    sum = block_reduce_sum(sum);
    const float inv_sum = 1.0f / sum;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        out_row[i] *= inv_sum;
    }
}

}  // namespace

extern "C" int morel_flow_rms_norm_f32(const float* x, const float* weight,
                                       float* out, int rows, int cols,
                                       float eps, void* stream) {
    if (rows == 0) return 0;
    rms_norm_f32_kernel<<<rows, kBlock, 0, (hipStream_t)stream>>>(
        x, weight, out, cols, eps);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_fused_add_rms_norm_f32(const float* x,
                                                 float* residual,
                                                 const float* weight,
                                                 float* out, int rows,
                                                 int cols, float eps,
                                                 void* stream) {
    if (rows == 0) return 0;
    fused_add_rms_norm_f32_kernel<<<rows, kBlock, 0, (hipStream_t)stream>>>(
        x, residual, weight, out, cols, eps);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_silu_mul_f32(const float* gate, const float* up,
                                       float* out, long long n, void* stream) {
    // Enough blocks to saturate, capped so tiny inputs don't launch a
    // mostly-empty grid.
    long long blocks = (n + kBlock * 4 - 1) / (kBlock * 4);
    if (blocks > 4096) blocks = 4096;
    if (blocks < 1) blocks = 1;
    silu_mul_f32_kernel<<<(int)blocks, kBlock, 0, (hipStream_t)stream>>>(
        gate, up, out, n);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_softmax_rows_f32(const float* x, float* out,
                                           int rows, int cols, void* stream) {
    if (rows == 0) return 0;
    softmax_rows_f32_kernel<<<rows, kBlock, 0, (hipStream_t)stream>>>(x, out,
                                                                      cols);
    return (int)hipGetLastError();
}

// ---------------------------------------------------------------------------
// bf16 operators: bf16 storage (uint16_t bits), f32 accumulation.
// Packed uint32_t pair access (one 32-bit load per pair) when cols/n
// is even; scalar fallback otherwise. Conversion via the hand-written
// bf16_to_f32 / f32_to_bf16 helpers above (round-to-nearest-even,
// matching src/bf16.rs).
// ---------------------------------------------------------------------------
namespace {

// One block per row, mirroring rms_norm_f32_kernel.
__global__ void rms_norm_bf16_kernel(const uint16_t* __restrict__ x,
                                     const uint16_t* __restrict__ weight,
                                     uint16_t* __restrict__ out,
                                     int cols, float eps) {
    const uint16_t* row = x + (long long)blockIdx.x * cols;
    uint16_t* out_row = out + (long long)blockIdx.x * cols;

    const bool vec2 = (cols & 1) == 0 && aligned4(x) &&
                      aligned4(weight) && aligned4(out);
    float sum_sq = 0.0f;
    if (vec2) {
        const uint32_t* row2 =
            reinterpret_cast<const uint32_t*>(row);
        const int n2 = cols / 2;
        for (int i = threadIdx.x; i < n2; i += blockDim.x) {
            float2 v = bf16x2_to_float2(row2[i]);
            sum_sq += v.x * v.x + v.y * v.y;
        }
    } else {
        for (int i = threadIdx.x; i < cols; i += blockDim.x) {
            float v = bf16_to_f32(row[i]);
            sum_sq += v * v;
        }
    }
    sum_sq = block_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / (float)cols + eps);

    if (vec2) {
        const uint32_t* row2 =
            reinterpret_cast<const uint32_t*>(row);
        const uint32_t* w2 =
            reinterpret_cast<const uint32_t*>(weight);
        uint32_t* out2 = reinterpret_cast<uint32_t*>(out_row);
        const int n2 = cols / 2;
        for (int i = threadIdx.x; i < n2; i += blockDim.x) {
            float2 v = bf16x2_to_float2(row2[i]);
            float2 w = bf16x2_to_float2(w2[i]);
            out2[i] = float2_to_bf16x2(v.x * inv_rms * w.x,
                                            v.y * inv_rms * w.y);
        }
    } else {
        for (int i = threadIdx.x; i < cols; i += blockDim.x) {
            out_row[i] = f32_to_bf16(bf16_to_f32(row[i]) * inv_rms *
                                          bf16_to_f32(weight[i]));
        }
    }
}

// residual += x (f32 add, bf16 rounded store); mean-square accumulates the
// pre-rounding f32 sum; normalize pass re-reads the rounded residual.
// Matches cpu::fused_add_rms_norm_bf16 exactly.
__global__ void fused_add_rms_norm_bf16_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ weight, uint16_t* __restrict__ out,
    int cols, float eps) {
    const uint16_t* x_row = x + (long long)blockIdx.x * cols;
    uint16_t* res_row = residual + (long long)blockIdx.x * cols;
    uint16_t* out_row = out + (long long)blockIdx.x * cols;

    const bool vec2 = (cols & 1) == 0 && aligned4(x) &&
                      aligned4(residual) && aligned4(weight) &&
                      aligned4(out);
    float sum_sq = 0.0f;
    if (vec2) {
        const uint32_t* x2 = reinterpret_cast<const uint32_t*>(x_row);
        uint32_t* res2 = reinterpret_cast<uint32_t*>(res_row);
        const int n2 = cols / 2;
        for (int i = threadIdx.x; i < n2; i += blockDim.x) {
            float2 a = bf16x2_to_float2(x2[i]);
            float2 b = bf16x2_to_float2(res2[i]);
            float2 s = make_float2(a.x + b.x, a.y + b.y);
            res2[i] = float2_to_bf16x2(s.x, s.y);
            sum_sq += s.x * s.x + s.y * s.y;
        }
    } else {
        for (int i = threadIdx.x; i < cols; i += blockDim.x) {
            float s = bf16_to_f32(x_row[i]) + bf16_to_f32(res_row[i]);
            res_row[i] = f32_to_bf16(s);
            sum_sq += s * s;
        }
    }
    sum_sq = block_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / (float)cols + eps);

    if (vec2) {
        const uint32_t* res2 =
            reinterpret_cast<const uint32_t*>(res_row);
        const uint32_t* w2 =
            reinterpret_cast<const uint32_t*>(weight);
        uint32_t* out2 = reinterpret_cast<uint32_t*>(out_row);
        const int n2 = cols / 2;
        for (int i = threadIdx.x; i < n2; i += blockDim.x) {
            float2 v = bf16x2_to_float2(res2[i]);
            float2 w = bf16x2_to_float2(w2[i]);
            out2[i] = float2_to_bf16x2(v.x * inv_rms * w.x,
                                            v.y * inv_rms * w.y);
        }
    } else {
        for (int i = threadIdx.x; i < cols; i += blockDim.x) {
            out_row[i] = f32_to_bf16(bf16_to_f32(res_row[i]) *
                                          inv_rms *
                                          bf16_to_f32(weight[i]));
        }
    }
}

__global__ void silu_mul_bf16_kernel(const uint16_t* __restrict__ gate,
                                     const uint16_t* __restrict__ up,
                                     uint16_t* __restrict__ out,
                                     long long n) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    if ((n & 1) == 0 && aligned4(gate) && aligned4(up) &&
        aligned4(out)) {
        const uint32_t* g2 =
            reinterpret_cast<const uint32_t*>(gate);
        const uint32_t* u2 = reinterpret_cast<const uint32_t*>(up);
        uint32_t* o2 = reinterpret_cast<uint32_t*>(out);
        const long long n2 = n / 2;
        for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
             i < n2; i += stride) {
            float2 g = bf16x2_to_float2(g2[i]);
            float2 u = bf16x2_to_float2(u2[i]);
            o2[i] = float2_to_bf16x2(silu(g.x) * u.x, silu(g.y) * u.y);
        }
    } else {
        for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
             i < n; i += stride) {
            out[i] = f32_to_bf16(silu(bf16_to_f32(gate[i])) *
                                      bf16_to_f32(up[i]));
        }
    }
}

int blocks_for(long long n, int per_thread) {
    long long blocks = (n + kBlock * per_thread - 1) / (kBlock * per_thread);
    if (blocks > 4096) blocks = 4096;
    if (blocks < 1) blocks = 1;
    return (int)blocks;
}

}  // namespace

extern "C" int morel_flow_rms_norm_bf16(const uint16_t* x,
                                        const uint16_t* weight, uint16_t* out,
                                        int rows, int cols, float eps,
                                        void* stream) {
    if (rows == 0) return 0;
    rms_norm_bf16_kernel<<<rows, kBlock, 0, (hipStream_t)stream>>>(
        reinterpret_cast<const uint16_t*>(x),
        reinterpret_cast<const uint16_t*>(weight),
        reinterpret_cast<uint16_t*>(out), cols, eps);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_fused_add_rms_norm_bf16(const uint16_t* x,
                                                  uint16_t* residual,
                                                  const uint16_t* weight,
                                                  uint16_t* out, int rows,
                                                  int cols, float eps,
                                                  void* stream) {
    if (rows == 0) return 0;
    fused_add_rms_norm_bf16_kernel<<<rows, kBlock, 0, (hipStream_t)stream>>>(
        reinterpret_cast<const uint16_t*>(x),
        reinterpret_cast<uint16_t*>(residual),
        reinterpret_cast<const uint16_t*>(weight),
        reinterpret_cast<uint16_t*>(out), cols, eps);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_silu_mul_bf16(const uint16_t* gate,
                                        const uint16_t* up, uint16_t* out,
                                        long long n, void* stream) {
    silu_mul_bf16_kernel<<<blocks_for(n, 2), kBlock, 0, (hipStream_t)stream>>>(
        reinterpret_cast<const uint16_t*>(gate),
        reinterpret_cast<const uint16_t*>(up),
        reinterpret_cast<uint16_t*>(out), n);
    return (int)hipGetLastError();
}

// ---------------------------------------------------------------------------
// GEMM: shared-memory (LDS) tiled, 64x64 output tile per block, BK=16,
// 256 threads each computing a 4x4 register micro-tile (16 accumulators,
// every LDS value reused 4x from registers), two LDS stages (double
// buffering: next panel loads issue while the current panel computes,
// one __syncthreads per panel). Arbitrary m/n/k with zero-fill boundary
// handling. trans_a reads a as [k,m], trans_b reads b as [n,k] (Linear
// weight); panel-load thread mapping is chosen per layout so global
// reads are always coalesced (the old 32x32 kernel read trans_b weights
// strided by k — one cache line per element). This is the hand-written
// fallback for f32 / ragged / small shapes and the batched f32 GEMMs
// (delta/attention); the matrix-core kernels in morel_flow_matrix.hip
// take the large aligned bf16 shapes. Never rocBLAS.
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ float gemm_to_f32(float v) { return v; }
__device__ __forceinline__ float gemm_to_f32(uint16_t v) {
    return bf16_to_f32(v);
}

constexpr int kGemmBM = 64;
constexpr int kGemmBN = 64;
constexpr int kGemmBK = 16;

template <typename T>
__device__ __forceinline__ void gemm_load_panels(
    const T* __restrict__ a, const T* __restrict__ b, float* __restrict__ as,
    float* __restrict__ bs, int block_row, int block_col, int k0, int m,
    int n, int k, int trans_a, int trans_b, int tid) {
    // A tile [64,16] at as[r*(BK+1)+c] (pad avoids LDS bank conflicts
    // on the column reads in the inner loop): 1024 elements, 4/thread.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        int r, c;
        if (trans_a) {
            c = idx / kGemmBM;  // k index; consecutive threads -> r
            r = idx % kGemmBM;  // (consecutive m in a[c*m + r], coalesced)
        } else {
            r = idx / kGemmBK;  // consecutive threads -> c (k, coalesced)
            c = idx % kGemmBK;
        }
        const int gr = block_row + r;
        const int gc = k0 + c;
        float v = 0.0f;
        if (gr < m && gc < k) {
            v = trans_a ? gemm_to_f32(a[(long long)gc * m + gr])
                        : gemm_to_f32(a[(long long)gr * k + gc]);
        }
        as[r * (kGemmBK + 1) + c] = v;
    }
    // B tile [16,64] at bs[kk*(BN+1)+col]: 1024 elements, 4/thread.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        int kk, col;
        if (trans_b) {
            col = idx / kGemmBK;  // consecutive threads -> kk
            kk = idx % kGemmBK;   // (consecutive k in b[col*k + kk])
        } else {
            kk = idx / kGemmBN;  // consecutive threads -> col
            col = idx % kGemmBN;  // (consecutive n in b[kk*n + col])
        }
        const int gk = k0 + kk;
        const int gn = block_col + col;
        float v = 0.0f;
        if (gk < k && gn < n) {
            v = trans_b ? gemm_to_f32(b[(long long)gn * k + gk])
                        : gemm_to_f32(b[(long long)gk * n + gn]);
        }
        bs[kk * (kGemmBN + 1) + col] = v;
    }
}

template <typename T>
__global__ void gemm_kernel(const T* __restrict__ a, const T* __restrict__ b,
                            float* __restrict__ out, int m, int n, int k,
                            int trans_a, int trans_b,
                            MorelGemmBatchDesc batch) {
    __shared__ float as[2][kGemmBM * (kGemmBK + 1)];
    __shared__ float bs[2][kGemmBK * (kGemmBN + 1)];

    // Batch offset (blockIdx.z is the flattened broadcast batch index;
    // a zero batch stride means that operand broadcasts over the dim).
    long long a_batch_off = 0;
    long long b_batch_off = 0;
    {
        int rem = blockIdx.z;
        for (int d = batch.batch_ndim - 1; d >= 0; --d) {
            const int coord = rem % batch.batch_shape[d];
            rem /= batch.batch_shape[d];
            a_batch_off += (long long)coord * batch.a_batch_strides[d];
            b_batch_off += (long long)coord * batch.b_batch_strides[d];
        }
    }
    a += a_batch_off;
    b += b_batch_off;
    out += (long long)blockIdx.z * m * n;

    const int block_row = blockIdx.y * kGemmBM;
    const int block_col = blockIdx.x * kGemmBN;
    const int tid = threadIdx.x;  // 0..255
    const int ty = tid / 16;      // 0..15, output rows ty*4 .. ty*4+3
    const int tx = tid % 16;      // 0..15, output cols tx*4 .. tx*4+3

    float acc[4][4] = {};

    gemm_load_panels<T>(a, b, as[0], bs[0], block_row, block_col, 0, m, n, k,
                        trans_a, trans_b, tid);
    __syncthreads();
    int stage = 0;
    for (int k0 = 0; k0 < k; k0 += kGemmBK) {
        if (k0 + kGemmBK < k) {
            gemm_load_panels<T>(a, b, as[stage ^ 1], bs[stage ^ 1], block_row,
                                block_col, k0 + kGemmBK, m, n, k, trans_a,
                                trans_b, tid);
        }
#pragma unroll
        for (int kk = 0; kk < kGemmBK; ++kk) {
            float a_frag[4];
            float b_frag[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                a_frag[t] = as[stage][(ty * 4 + t) * (kGemmBK + 1) + kk];
                b_frag[t] = bs[stage][kk * (kGemmBN + 1) + tx * 4 + t];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] += a_frag[i] * b_frag[j];
                }
            }
        }
        __syncthreads();
        stage ^= 1;
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gr = block_row + ty * 4 + i;
        if (gr >= m) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gc = block_col + tx * 4 + j;
            if (gc < n) out[(long long)gr * n + gc] = acc[i][j];
        }
    }
}

// One block per id row; float4 copy when dim % 4 == 0.
__global__ void embedding_f32_kernel(const float* __restrict__ table,
                                     const uint32_t* __restrict__ ids,
                                     float* __restrict__ out, int dim) {
    const float* src = table + (long long)ids[blockIdx.x] * dim;
    float* dst = out + (long long)blockIdx.x * dim;
    if ((dim & 3) == 0 && aligned16(table) && aligned16(out)) {
        const float4* src4 = reinterpret_cast<const float4*>(src);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        const int n4 = dim / 4;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) dst4[i] = src4[i];
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = src[i];
    }
}

// RoPE in place, even/odd pairing (model.py TransformerBlock):
// freq_i = 10000^(-2i/head_dim), pair (2i, 2i+1) rotates by pos*freq_i.
// rows flatten [B,T,H]; pos = pos_offset + (row/heads) % seq_len, with
// seq_len == 1 meaning every row sits at pos_offset (decode step).
__global__ void rope_f32_kernel(float* __restrict__ x, int rows, int heads,
                                int seq_len, int head_dim, int pos_offset) {
    const int half = head_dim / 2;
    const long long total = (long long)rows * half;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int row = (int)(idx / half);
        const int i = (int)(idx % half);
        const int pos = (seq_len == 1)
                            ? pos_offset
                            : pos_offset + (row / heads) % seq_len;
        const float freq =
            powf(10000.0f, -(float)(2 * i) / (float)head_dim);
        const float ang = (float)pos * freq;
        const float s = sinf(ang);
        const float c = cosf(ang);
        float* pair = x + (long long)row * head_dim + 2 * i;
        const float x0 = pair[0];
        const float x1 = pair[1];
        pair[0] = x0 * c - x1 * s;
        pair[1] = x0 * s + x1 * c;
    }
}

}  // namespace

extern "C" int morel_flow_gemm_f32(const float* a, const float* b, float* out,
                                   int m, int n, int k, int trans_b,
                                   void* stream) {
    MorelGemmBatchDesc batch = {};
    batch.batch_ndim = 0;
    return morel_flow_gemm_f32_ex(a, b, out, m, n, k, 0, trans_b, batch,
                                  stream);
}

extern "C" int morel_flow_gemm_f32_ex(const float* a, const float* b,
                                      float* out, int m, int n, int k,
                                      int trans_a, int trans_b,
                                      MorelGemmBatchDesc batch, void* stream) {
    long long batch_numel = 1;
    for (int d = 0; d < batch.batch_ndim; ++d) batch_numel *= batch.batch_shape[d];
    dim3 grid((n + kGemmBN - 1) / kGemmBN, (m + kGemmBM - 1) / kGemmBM,
              (unsigned int)batch_numel);
    gemm_kernel<float><<<grid, 256, 0, (hipStream_t)stream>>>(
        a, b, out, m, n, k, trans_a, trans_b, batch);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_gemm_bf16(const uint16_t* a, const uint16_t* b,
                                    float* out, int m, int n, int k,
                                    int trans_b, void* stream) {
    MorelGemmBatchDesc batch = {};
    batch.batch_ndim = 0;
    return morel_flow_gemm_bf16_ex(a, b, out, m, n, k, 0, trans_b, batch,
                                   stream);
}

// Tiled bf16 GEMM with trans_a and broadcast batch dims (same batch
// descriptor as morel_flow_gemm_f32_ex). This is the fallback for the
// matrix-core *_ex entry points and the only batched/trans_a bf16 path
// on archs without WMMA/MFMA.
extern "C" int morel_flow_gemm_bf16_ex(const uint16_t* a, const uint16_t* b,
                                       float* out, int m, int n, int k,
                                       int trans_a, int trans_b,
                                       MorelGemmBatchDesc batch,
                                       void* stream) {
    long long batch_numel = 1;
    for (int d = 0; d < batch.batch_ndim; ++d) batch_numel *= batch.batch_shape[d];
    dim3 grid((n + kGemmBN - 1) / kGemmBN, (m + kGemmBM - 1) / kGemmBM,
              (unsigned int)batch_numel);
    gemm_kernel<uint16_t><<<grid, 256, 0, (hipStream_t)stream>>>(
        reinterpret_cast<const uint16_t*>(a),
        reinterpret_cast<const uint16_t*>(b), out, m, n, k, trans_a,
        trans_b, batch);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_embedding_f32(const float* table,
                                        const uint32_t* ids, float* out,
                                        int rows, int dim, void* stream) {
    if (rows == 0) return 0;
    embedding_f32_kernel<<<rows, kBlock, 0, (hipStream_t)stream>>>(table, ids,
                                                                    out, dim);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_rope_f32(float* x, int rows, int heads,
                                   int seq_len, int head_dim, int pos_offset,
                                   void* stream) {
    const long long total = (long long)rows * (head_dim / 2);
    rope_f32_kernel<<<blocks_for(total, 1), kBlock, 0, (hipStream_t)stream>>>(
        x, rows, heads, seq_len, head_dim, pos_offset);
    return (int)hipGetLastError();
}

// ---------------------------------------------------------------------------
// Elementwise add/mul/tanh/sigmoid (float4 grid-stride) and generic
// <=4D permute/strided copy.
// ---------------------------------------------------------------------------
namespace {

enum class ElemOp { kAdd, kMul, kTanh, kSigmoid };

__device__ __forceinline__ float elem_apply(ElemOp op, float a, float b) {
    switch (op) {
        case ElemOp::kAdd: return a + b;
        case ElemOp::kMul: return a * b;
        case ElemOp::kTanh: return tanhf(a);
        case ElemOp::kSigmoid: return 1.0f / (1.0f + expf(-a));
    }
    return a;
}

// b may be nullptr for unary ops.
template <ElemOp OP>
__global__ void elementwise_f32_kernel(const float* __restrict__ a,
                                       const float* __restrict__ b,
                                       float* __restrict__ out,
                                       long long n) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    if ((n & 3) == 0 && aligned16(a) &&
        (b == nullptr || aligned16(b)) && aligned16(out)) {
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        float4* o4 = reinterpret_cast<float4*>(out);
        const long long n4 = n / 4;
        for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
             i < n4; i += stride) {
            float4 av = a4[i];
            float4 bv = (b != nullptr) ? b4[i] : make_float4(0, 0, 0, 0);
            o4[i] = make_float4(elem_apply(OP, av.x, bv.x),
                                elem_apply(OP, av.y, bv.y),
                                elem_apply(OP, av.z, bv.z),
                                elem_apply(OP, av.w, bv.w));
        }
    } else {
        for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
             i < n; i += stride) {
            out[i] = elem_apply(OP, a[i], (b != nullptr) ? b[i] : 0.0f);
        }
    }
}

// out contiguous row-major shape (s0..s3, padded with 1s); source offset
// sum(coord_d * t_d). One thread per output element, grid-stride.
__global__ void permute_copy_f32_kernel(const float* __restrict__ x,
                                        float* __restrict__ out,
                                        long long total, int s0, int s1,
                                        int s2, int s3, int t0, int t1,
                                        int t2, int t3) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        long long rem = idx;
        const int c3 = (int)(rem % s3); rem /= s3;
        const int c2 = (int)(rem % s2); rem /= s2;
        const int c1 = (int)(rem % s1); rem /= s1;
        const int c0 = (int)rem;
        (void)s0;
        const long long src = (long long)c0 * t0 + (long long)c1 * t1 +
                              (long long)c2 * t2 + (long long)c3 * t3;
        out[idx] = x[src];
    }
}

// ---------------------------------------------------------------------------
// Causal attention, naive: one block per (b,h,query), online softmax over
// keys 0..=query. q/k/v/out [b,h,t,dh], dh <= 256, block 128 threads each
// owning up to 2 output dims. Scores scaled by `scale`. This is the
// correctness baseline; FlashAttention-style K/V tiling in LDS (and
// splitting long sequences across blocks) is the planned optimization.
// Assumes finite inputs (online softmax with an all -inf row is NaN).
// ---------------------------------------------------------------------------
constexpr int kAttnBlock = 128;
constexpr int kAttnMaxDh = 256;

__global__ void attention_causal_f32_kernel(const float* __restrict__ q,
                                            const float* __restrict__ k,
                                            const float* __restrict__ v,
                                            float* __restrict__ out, int t,
                                            int dh, float scale) {
    // blockIdx.x = ((b*h) * t) + query
    const int query = blockIdx.x % t;
    const int bh = blockIdx.x / t;
    const long long base = (long long)bh * t * dh;
    const float* q_row = q + base + (long long)query * dh;

    __shared__ float q_s[kAttnMaxDh];
    for (int i = threadIdx.x; i < dh; i += blockDim.x) q_s[i] = q_row[i];
    __syncthreads();

    float acc[2] = {0.0f, 0.0f};
    float row_max = -INFINITY;
    float denom = 0.0f;

    for (int j = 0; j <= query; ++j) {
        const float* k_row = k + base + (long long)j * dh;
        float partial = 0.0f;
        for (int i = threadIdx.x; i < dh; i += blockDim.x) {
            partial += q_s[i] * k_row[i];
        }
        const float score = block_reduce_sum(partial) * scale;
        const float new_max = fmaxf(row_max, score);
        const float rescale = expf(row_max - new_max);  // 0 on first key
        const float w = expf(score - new_max);
        denom = denom * rescale + w;
        const float* v_row = v + base + (long long)j * dh;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int i = threadIdx.x + u * kAttnBlock;
            if (i < dh) acc[u] = acc[u] * rescale + w * v_row[i];
        }
        row_max = new_max;
    }

    const float inv = 1.0f / denom;
    float* out_row = out + base + (long long)query * dh;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int i = threadIdx.x + u * kAttnBlock;
        if (i < dh) out_row[i] = acc[u] * inv;
    }
}

// ---------------------------------------------------------------------------
// Delta-rule recurrence (MoreL Flash / gated delta net memory).
// One block per (b,h), 64 threads, state S[dh][dh] resident in LDS
// (dh <= 64, padded rows to avoid bank conflicts on column access).
// Thread j owns value-dim column j. Per step, exactly the recurrence
// _gdn_memory in morel-bakeoff/model.py evaluates chunkwise:
//   u = k / max(||k||, 1e-12)
//   e = v - alpha * (S^T u)
//   S = alpha * S + beta * u e^T
//   o = S^T q                       (read-after-write, qscale = 1)
// Differences vs chunkwise: no 1.0001 diagonal fudge in a triangular
// solve (that shrinks e by ~1e-4 relative) and alpha is not clamped at
// 1e-6; expect ~1e-4-relative output differences vs the chunkwise form.
// q/k/v/out [b,h,t,dh]; alpha/beta [b,h,t]; state [b,h,dh,dh] or
// nullptr (zero initial state, no writeback).
// ---------------------------------------------------------------------------
constexpr int kDeltaBlock = 64;
constexpr int kDeltaMaxDh = 64;

__global__ void delta_recurrent_f32_kernel(const float* __restrict__ q,
                                           const float* __restrict__ k,
                                           const float* __restrict__ v,
                                           const float* __restrict__ alpha,
                                           const float* __restrict__ beta,
                                           float* __restrict__ out,
                                           float* __restrict__ state, int t,
                                           int dh) {
    const int bh = blockIdx.x;
    const int tid = threadIdx.x;  // value-dim column, may be >= dh
    __shared__ float s[kDeltaMaxDh][kDeltaMaxDh + 1];
    __shared__ float u_s[kDeltaMaxDh];
    __shared__ float q_s[kDeltaMaxDh];

    // Load initial state (or zeros). Thread j loads column j.
    if (tid < dh) {
        for (int i = 0; i < dh; ++i) {
            s[i][tid] = (state != nullptr)
                            ? state[((long long)bh * dh + i) * dh + tid]
                            : 0.0f;
        }
    }
    __syncthreads();

    const long long vec_base = (long long)bh * t * dh;
    const long long gate_base = (long long)bh * t;

    for (int step = 0; step < t; ++step) {
        const long long off = vec_base + (long long)step * dh;
        const float a_gate = alpha[gate_base + step];
        const float b_gate = beta[gate_base + step];

        const float kv = (tid < dh) ? k[off + tid] : 0.0f;
        const float vv = (tid < dh) ? v[off + tid] : 0.0f;
        if (tid < dh) q_s[tid] = q[off + tid];

        const float norm = sqrtf(block_reduce_sum(kv * kv));
        const float denom = fmaxf(norm, 1e-12f);
        if (tid < dh) u_s[tid] = kv / denom;
        __syncthreads();

        if (tid < dh) {
            // e = v - alpha * sum_i u[i] * S[i][tid]
            float pred = 0.0f;
            for (int i = 0; i < dh; ++i) pred += u_s[i] * s[i][tid];
            const float e = vv - a_gate * pred;
            // S[i][tid] = alpha*S[i][tid] + beta*u[i]*e, and accumulate
            // o = sum_i q[i] * S_new[i][tid] in the same pass.
            float o = 0.0f;
            const float be = b_gate * e;
            for (int i = 0; i < dh; ++i) {
                const float nv = a_gate * s[i][tid] + u_s[i] * be;
                s[i][tid] = nv;
                o += q_s[i] * nv;
            }
            out[off + tid] = o;
        }
        __syncthreads();  // u_s/q_s overwritten next step
    }

    if (state != nullptr && tid < dh) {
        for (int i = 0; i < dh; ++i) {
            state[((long long)bh * dh + i) * dh + tid] = s[i][tid];
        }
    }
}

}  // namespace

extern "C" int morel_flow_add_f32(const float* a, const float* b, float* out,
                                  long long n, void* stream) {
    elementwise_f32_kernel<ElemOp::kAdd>
        <<<blocks_for(n, 4), kBlock, 0, (hipStream_t)stream>>>(a, b, out, n);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_mul_f32(const float* a, const float* b, float* out,
                                  long long n, void* stream) {
    elementwise_f32_kernel<ElemOp::kMul>
        <<<blocks_for(n, 4), kBlock, 0, (hipStream_t)stream>>>(a, b, out, n);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_tanh_f32(const float* x, float* out, long long n,
                                   void* stream) {
    elementwise_f32_kernel<ElemOp::kTanh>
        <<<blocks_for(n, 4), kBlock, 0, (hipStream_t)stream>>>(x, nullptr,
                                                               out, n);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_sigmoid_f32(const float* x, float* out, long long n,
                                      void* stream) {
    elementwise_f32_kernel<ElemOp::kSigmoid>
        <<<blocks_for(n, 4), kBlock, 0, (hipStream_t)stream>>>(x, nullptr,
                                                               out, n);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_permute_copy_f32(const float* x, float* out,
                                           long long total, int ndim, int s0,
                                           int s1, int s2, int s3, int t0,
                                           int t1, int t2, int t3,
                                           void* stream) {
    (void)ndim;  // shape already padded with 1s by the caller
    permute_copy_f32_kernel<<<blocks_for(total, 1), kBlock, 0,
                              (hipStream_t)stream>>>(x, out, total, s0, s1,
                                                     s2, s3, t0, t1, t2, t3);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_attention_causal_f32(const float* q, const float* k,
                                               const float* v, float* out,
                                               int b, int h, int t, int dh,
                                               float scale, void* stream) {
    attention_causal_f32_kernel<<<b * h * t, kAttnBlock, 0,
                                  (hipStream_t)stream>>>(q, k, v, out, t, dh,
                                                         scale);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_delta_recurrent_f32(const float* q, const float* k,
                                              const float* v,
                                              const float* alpha,
                                              const float* beta, float* out,
                                              float* state, int b, int h,
                                              int t, int dh, void* stream) {
    delta_recurrent_f32_kernel<<<b * h, kDeltaBlock, 0,
                                 (hipStream_t)stream>>>(q, k, v, alpha, beta,
                                                        out, state, t, dh);
    return (int)hipGetLastError();
}

// ---------------------------------------------------------------------------
// Framework ops + f32 backwards (persistent device buffers).
//
// The Tensor layer keeps tensors resident on device, so shape ops,
// broadcasting, reductions and every backward need device kernels.
// Generic descriptor-driven kernels (ndim <= 6) cover the long tail;
// the math-heavy backwards (rms_norm, softmax, ...) are dedicated.
// Correctness oracle: the matching functions in src/cpu.rs.
// ---------------------------------------------------------------------------
namespace {

// Decompose a flat output index into per-dim source offsets for two
// broadcast operands.
__device__ __forceinline__ void broadcast_offsets(long long flat,
                                                  const MorelBroadcastDesc& d,
                                                  long long* a_off,
                                                  long long* b_off) {
    long long ao = 0;
    long long bo = 0;
    long long rem = flat;
    for (int i = d.ndim - 1; i >= 0; --i) {
        const int coord = (int)(rem % d.shape[i]);
        rem /= d.shape[i];
        ao += (long long)coord * d.a_strides[i];
        bo += (long long)coord * d.b_strides[i];
    }
    *a_off = ao;
    *b_off = bo;
}

__device__ __forceinline__ float binary_apply(int op, float a, float b) {
    switch (op) {
        case MOREL_BIN_ADD: return a + b;
        case MOREL_BIN_SUB: return a - b;
        case MOREL_BIN_MUL: return a * b;
        case MOREL_BIN_DIV: return a / b;
    }
    return a;
}

__global__ void broadcast_binary_kernel(const float* __restrict__ a,
                                        const float* __restrict__ b,
                                        float* __restrict__ out,
                                        long long total, int op,
                                        MorelBroadcastDesc desc) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         i < total; i += stride) {
        long long ao, bo;
        broadcast_offsets(i, desc, &ao, &bo);
        out[i] = binary_apply(op, a[ao], b[bo]);
    }
}

__global__ void broadcast_binary_backward_kernel(
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ grad_out, float* __restrict__ da_full,
    float* __restrict__ db_full, long long total, int op,
    MorelBroadcastDesc desc) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         i < total; i += stride) {
        long long ao, bo;
        broadcast_offsets(i, desc, &ao, &bo);
        const float av = a[ao];
        const float bv = b[bo];
        const float g = grad_out[i];
        float da = 0.0f, db = 0.0f;
        switch (op) {
            case MOREL_BIN_ADD: da = g; db = g; break;
            case MOREL_BIN_SUB: da = g; db = -g; break;
            case MOREL_BIN_MUL: da = g * bv; db = g * av; break;
            case MOREL_BIN_DIV:
                da = g / bv;
                db = -g * av / (bv * bv);
                break;
        }
        if (da_full != nullptr) da_full[i] = da;
        if (db_full != nullptr) db_full[i] = db;
    }
}

__device__ __forceinline__ float sigmoid_dev(float v) {
    return 1.0f / (1.0f + expf(-v));
}

// Abramowitz-Stegun erf, same approximation as the CPU reference.
__device__ __forceinline__ float erf_dev(float x) {
    const float sign = (x < 0.0f) ? -1.0f : 1.0f;
    const float ax = fabsf(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float y =
        1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) *
                     t -
                 0.284496736f) *
                    t +
                0.254829592f) *
                   t *
                   expf(-ax * ax);
    return sign * y;
}

__device__ __forceinline__ float unary_apply(int op, float x, float p,
                                             float p2, float p3) {
    switch (op) {
        case MOREL_UN_ADD_SCALAR: return x + p;
        case MOREL_UN_SUB_SCALAR: return x - p;
        case MOREL_UN_MUL_SCALAR: return x * p;
        case MOREL_UN_DIV_SCALAR: return x / p;
        case MOREL_UN_POW_SCALAR: return powf(x, p);
        case MOREL_UN_NEG: return -x;
        case MOREL_UN_ABS: return fabsf(x);
        case MOREL_UN_TANH: return tanhf(x);
        case MOREL_UN_SIGMOID: return sigmoid_dev(x);
        case MOREL_UN_SILU: return silu(x);
        case MOREL_UN_RELU: return fmaxf(x, 0.0f);
        case MOREL_UN_GELU:
            return 0.5f * x * (1.0f + erf_dev(x * 0.7071067811865476f));
        case MOREL_UN_EXP: return expf(x);
        case MOREL_UN_LOG: return logf(x);
        case MOREL_UN_SQRT: return sqrtf(x);
        case MOREL_UN_RSQRT: return rsqrtf(x);
        case MOREL_UN_CLAMP: return fminf(fmaxf(x, p), p2);
        case MOREL_UN_BF16_ROUND: {
            // Round-to-nearest-even to bf16 precision, kept in f32
            // storage (matches tensor::f32_to_bf16_rounded).
            if (isnan(x)) return x;
            unsigned int bits = __float_as_uint(x);
            const unsigned int lsb = (bits >> 16) & 1u;
            bits = (bits + 0x7fffu + lsb) & 0xffff0000u;
            return __uint_as_float(bits);
        }
        case MOREL_UN_SIGMOID_AFFINE:
            return p3 + p2 * sigmoid_dev(x + p);
    }
    return x;
}

__device__ __forceinline__ float unary_deriv(int op, float x, float y,
                                             float p, float p2, float p3) {
    (void)p3;
    switch (op) {
        case MOREL_UN_ADD_SCALAR:
        case MOREL_UN_SUB_SCALAR: return 1.0f;
        case MOREL_UN_MUL_SCALAR: return p;
        case MOREL_UN_DIV_SCALAR: return 1.0f / p;
        case MOREL_UN_POW_SCALAR: return p * powf(x, p - 1.0f);
        case MOREL_UN_NEG: return -1.0f;
        case MOREL_UN_ABS: return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
        case MOREL_UN_TANH: return 1.0f - y * y;
        case MOREL_UN_SIGMOID: return y * (1.0f - y);
        case MOREL_UN_SILU: {
            const float s = sigmoid_dev(x);
            return s + x * s * (1.0f - s);
        }
        case MOREL_UN_RELU: return (x > 0.0f) ? 1.0f : 0.0f;
        case MOREL_UN_GELU: {
            const float cdf =
                0.5f * (1.0f + erf_dev(x * 0.7071067811865476f));
            const float pdf =
                expf(-0.5f * x * x) * 0.3989422804014327f;  // 1/sqrt(2pi)
            return cdf + x * pdf;
        }
        case MOREL_UN_EXP: return y;
        case MOREL_UN_LOG: return 1.0f / x;
        case MOREL_UN_SQRT: return 0.5f / y;
        case MOREL_UN_RSQRT: return -0.5f * y * y * y;
        case MOREL_UN_CLAMP: return (x >= p && x <= p2) ? 1.0f : 0.0f;
        case MOREL_UN_BF16_ROUND:
            // Straight-through estimator: rounding is a dtype tag
            // conversion in this framework, gradient passes unchanged
            // (same as the CPU to_dtype path, which drops history; the
            // kernel exists for value conversion).
            return 1.0f;
        case MOREL_UN_SIGMOID_AFFINE: {
            const float s = sigmoid_dev(x + p);
            return p2 * s * (1.0f - s);
        }
    }
    return 1.0f;
}

__global__ void unary_kernel(const float* __restrict__ x,
                             float* __restrict__ out, long long n, int op,
                             float p, float p2, float p3) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         i < n; i += stride) {
        out[i] = unary_apply(op, x[i], p, p2, p3);
    }
}

__global__ void unary_backward_kernel(const float* __restrict__ x,
                                      const float* __restrict__ y,
                                      const float* __restrict__ grad_out,
                                      float* __restrict__ dx, long long n,
                                      int op, float p, float p2, float p3) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         i < n; i += stride) {
        dx[i] = grad_out[i] * unary_deriv(op, x[i], y[i], p, p2, p3);
    }
}

__global__ void strided_copy_kernel(const float* __restrict__ src,
                                    float* __restrict__ dst, long long total,
                                    MorelStridedCopyDesc desc) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         i < total; i += stride) {
        long long rem = i;
        long long src_off = desc.src_offset;
        long long dst_off = desc.dst_offset;
        for (int d = desc.ndim - 1; d >= 0; --d) {
            const int coord = (int)(rem % desc.shape[d]);
            rem /= desc.shape[d];
            src_off += (long long)coord * desc.src_strides[d];
            dst_off += (long long)coord * desc.dst_strides[d];
        }
        dst[dst_off] = desc.scale * src[src_off];
    }
}

__global__ void reduce_to_shape_kernel(const float* __restrict__ grad,
                                       float* __restrict__ out,
                                       MorelReduceToDesc desc) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    // Grad strides (contiguous) and broadcast factors, computed once
    // per thread (ndim <= 6, cheap).
    long long grad_strides[MOREL_MAX_NDIM];
    {
        long long s = 1;
        for (int d = desc.ndim - 1; d >= 0; --d) {
            grad_strides[d] = s;
            s *= desc.grad_shape[d];
        }
    }
    long long broadcast_total = 1;
    for (int d = 0; d < desc.ndim; ++d) {
        broadcast_total *= desc.grad_shape[d] / desc.target_shape[d];
    }
    for (long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         t < desc.target_numel; t += stride) {
        // Fixed coordinates from the target index. target_shape has 1s
        // where the operand was broadcast/missing, and target_strides
        // is 0 there, so unraveling over the aligned shape with the
        // target's own strides recovers each dim's coordinate.
        int fixed_coord[MOREL_MAX_NDIM];
        {
            long long rem = t;
            // Unravel in aligned-shape order: dims with target_shape 1
            // contribute coord 0. We need per-dim coords, so walk from
            // the last dim using aligned shape sizes, but skip size-1
            // dims in the flat index (they do not advance it).
            for (int d = desc.ndim - 1; d >= 0; --d) {
                if (desc.target_shape[d] == 1) {
                    fixed_coord[d] = 0;
                } else {
                    fixed_coord[d] = (int)(rem % desc.target_shape[d]);
                    rem /= desc.target_shape[d];
                }
            }
        }
        float acc = 0.0f;
        for (long long c = 0; c < broadcast_total; ++c) {
            long long rem = c;
            long long off = 0;
            for (int d = desc.ndim - 1; d >= 0; --d) {
                const int factor = desc.grad_shape[d] / desc.target_shape[d];
                int coord = fixed_coord[d];
                if (factor > 1) {
                    coord += (int)(rem % factor);
                    rem /= factor;
                }
                off += (long long)coord * grad_strides[d];
            }
            acc += grad[off];
        }
        out[t] = acc;
    }
}

}  // namespace

extern "C" int morel_flow_broadcast_binary_f32(const float* a, const float* b,
                                               float* out, long long total,
                                               int op, MorelBroadcastDesc desc,
                                               void* stream) {
    broadcast_binary_kernel<<<blocks_for(total, 1), kBlock, 0,
                              (hipStream_t)stream>>>(a, b, out, total, op,
                                                     desc);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_broadcast_binary_backward_f32(
    const float* a, const float* b, const float* grad_out, float* da_full,
    float* db_full, long long total, int op, MorelBroadcastDesc desc,
    void* stream) {
    broadcast_binary_backward_kernel<<<blocks_for(total, 1), kBlock, 0,
                                       (hipStream_t)stream>>>(
        a, b, grad_out, da_full, db_full, total, op, desc);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_unary_f32(const float* x, float* out, long long n,
                                    int op, float param, float param2,
                                    float param3, void* stream) {
    unary_kernel<<<blocks_for(n, 1), kBlock, 0, (hipStream_t)stream>>>(
        x, out, n, op, param, param2, param3);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_unary_backward_f32(const float* x, const float* y,
                                             const float* grad_out, float* dx,
                                             long long n, int op, float param,
                                             float param2, float param3,
                                             void* stream) {
    unary_backward_kernel<<<blocks_for(n, 1), kBlock, 0,
                            (hipStream_t)stream>>>(x, y, grad_out, dx, n, op,
                                                   param, param2, param3);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_strided_copy_f32(const float* src, float* dst,
                                           long long total,
                                           MorelStridedCopyDesc desc,
                                           void* stream) {
    strided_copy_kernel<<<blocks_for(total, 1), kBlock, 0,
                          (hipStream_t)stream>>>(src, dst, total, desc);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_reduce_to_shape_f32(const float* grad, float* out,
                                              MorelReduceToDesc desc,
                                              void* stream) {
    reduce_to_shape_kernel<<<blocks_for(desc.target_numel, 1), kBlock, 0,
                             (hipStream_t)stream>>>(grad, out, desc);
    return (int)hipGetLastError();
}

namespace {

// One thread per output element of an [outer, n, inner] reduction.
// Deterministic serial accumulation over n (matches CPU order).
__global__ void reduce_dim_kernel(const float* __restrict__ x,
                                  float* __restrict__ out, long long outer,
                                  int n, long long inner, int mean) {
    const long long total = outer * inner;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const long long o = i / inner;
        const long long j = i % inner;
        const float* base = x + o * (long long)n * inner + j;
        float acc = 0.0f;
        for (int k = 0; k < n; ++k) acc += base[(long long)k * inner];
        out[i] = mean ? acc / (float)n : acc;
    }
}

// One thread per (outer, inner) lane; serial scan over n. For the
// MoreL chunk path (outer = B*H, n = chunk, inner = 1) this is
// latency-bound but tiny next to the GEMMs around it.
__global__ void cumsum_kernel(const float* __restrict__ x,
                              float* __restrict__ out, long long outer, int n,
                              long long inner, int reverse) {
    const long long total = outer * inner;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const long long o = i / inner;
        const long long j = i % inner;
        const float* src = x + o * (long long)n * inner + j;
        float* dst = out + o * (long long)n * inner + j;
        float acc = 0.0f;
        if (!reverse) {
            for (int k = 0; k < n; ++k) {
                acc += src[(long long)k * inner];
                dst[(long long)k * inner] = acc;
            }
        } else {
            for (int k = n - 1; k >= 0; --k) {
                acc += src[(long long)k * inner];
                dst[(long long)k * inner] = acc;
            }
        }
    }
}

__global__ void tril_mask_kernel(const float* __restrict__ x,
                                 float* __restrict__ out, long long batch,
                                 int rows, int cols, int diagonal,
                                 float value, int mode) {
    const long long total = batch * rows * cols;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const int col = (int)(i % cols);
        const int row = (int)((i / cols) % rows);
        const bool masked = col > row + diagonal;
        out[i] = masked ? (mode == 0 ? value : 0.0f) : x[i];
    }
}

// One thread per (batch, d-column); substitution is serial over c.
// A element (i,j): trans_a ? a[batch, j, i] : a[batch, i, j].
__global__ void triangular_solve_kernel(const float* __restrict__ a,
                                        const float* __restrict__ b,
                                        float* __restrict__ out, int c,
                                        int d, int lower, int trans_a) {
    const int batch = blockIdx.y;
    const long long col = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= d) return;
    const float* ab = a + (long long)batch * c * c;
    const float* bb = b + (long long)batch * c * d + col;
    float* ob = out + (long long)batch * c * d + col;
    // Local copy of the solution column (c <= chunk size in MoreL;
    // cap the register/local array and fall back to re-reading `out`
    // for very large c -- out is this thread's own column, so the
    // already-written entries are safe to read back).
    if (lower) {
        for (int i = 0; i < c; ++i) {
            float acc = bb[(long long)i * d];
            for (int k = 0; k < i; ++k) {
                const float aik =
                    trans_a ? ab[(long long)k * c + i] : ab[(long long)i * c + k];
                acc -= aik * ob[(long long)k * d];
            }
            const float aii = ab[(long long)i * c + i];
            ob[(long long)i * d] = acc / aii;
        }
    } else {
        for (int i = c - 1; i >= 0; --i) {
            float acc = bb[(long long)i * d];
            for (int k = i + 1; k < c; ++k) {
                const float aik =
                    trans_a ? ab[(long long)k * c + i] : ab[(long long)i * c + k];
                acc -= aik * ob[(long long)k * d];
            }
            const float aii = ab[(long long)i * c + i];
            ob[(long long)i * d] = acc / aii;
        }
    }
}

}  // namespace

extern "C" int morel_flow_reduce_dim_f32(const float* x, float* out,
                                         long long outer, int n,
                                         long long inner, int mean,
                                         void* stream) {
    reduce_dim_kernel<<<blocks_for(outer * inner, 1), kBlock, 0,
                        (hipStream_t)stream>>>(x, out, outer, n, inner, mean);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_cumsum_f32(const float* x, float* out,
                                     long long outer, int n, long long inner,
                                     int reverse, void* stream) {
    cumsum_kernel<<<blocks_for(outer * inner, 1), kBlock, 0,
                    (hipStream_t)stream>>>(x, out, outer, n, inner, reverse);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_tril_mask_f32(const float* x, float* out,
                                        long long batch, int rows, int cols,
                                        int diagonal, float value, int mode,
                                        void* stream) {
    tril_mask_kernel<<<blocks_for(batch * rows * cols, 1), kBlock, 0,
                       (hipStream_t)stream>>>(x, out, batch, rows, cols,
                                              diagonal, value, mode);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_triangular_solve_f32(const float* a, const float* b,
                                               float* out, int batch, int c,
                                               int d, int lower, int trans_a,
                                               void* stream) {
    dim3 grid((d + kBlock - 1) / kBlock, batch);
    triangular_solve_kernel<<<grid, kBlock, 0, (hipStream_t)stream>>>(
        a, b, out, c, d, lower, trans_a);
    return (int)hipGetLastError();
}

namespace {

// RMSNorm backward, dx part: one block per row.
//   inv = 1/sqrt(mean(x^2)+eps), h = g*weight
//   dx = inv*h - x * inv^3/cols * sum(h*x)
__global__ void rms_norm_backward_dx_kernel(const float* __restrict__ x,
                                            const float* __restrict__ weight,
                                            const float* __restrict__ grad_out,
                                            float* __restrict__ dx, int cols,
                                            float eps) {
    const float* row = x + (long long)blockIdx.x * cols;
    const float* grow = grad_out + (long long)blockIdx.x * cols;
    float* dx_row = dx + (long long)blockIdx.x * cols;

    float sum_sq = 0.0f;
    float sum_hx = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        sum_sq += row[i] * row[i];
        sum_hx += grow[i] * weight[i] * row[i];
    }
    sum_sq = block_reduce_sum(sum_sq);
    sum_hx = block_reduce_sum(sum_hx);
    const float inv = rsqrtf(sum_sq / (float)cols + eps);
    const float coef = inv * inv * inv / (float)cols * sum_hx;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        dx_row[i] = inv * grow[i] * weight[i] - row[i] * coef;
    }
}

// Per-row inv_rms for the dweight kernel (one block per row), so the
// dweight pass is rows*cols total work instead of rows*cols^2.
__global__ void rms_norm_inv_rms_kernel(const float* __restrict__ x,
                                        float* __restrict__ inv_rms, int cols,
                                        float eps) {
    const float* row = x + (long long)blockIdx.x * cols;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        sum_sq += row[i] * row[i];
    }
    sum_sq = block_reduce_sum(sum_sq);
    if (threadIdx.x == 0) {
        inv_rms[blockIdx.x] = rsqrtf(sum_sq / (float)cols + eps);
    }
}

// RMSNorm backward, dweight part: one thread per column, serial over
// rows with precomputed inv_rms. Deterministic (no atomics).
__global__ void rms_norm_backward_dw_kernel(const float* __restrict__ x,
                                            const float* __restrict__ grad_out,
                                            const float* __restrict__ inv_rms,
                                            float* __restrict__ dweight,
                                            int rows, int cols) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    float acc = 0.0f;
    for (int r = 0; r < rows; ++r) {
        acc += grad_out[(long long)r * cols + col] *
               x[(long long)r * cols + col] * inv_rms[r];
    }
    dweight[col] = acc;
}

__global__ void silu_mul_backward_kernel(const float* __restrict__ gate,
                                         const float* __restrict__ up,
                                         const float* __restrict__ grad_out,
                                         float* __restrict__ dgate,
                                         float* __restrict__ dup, long long n) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         i < n; i += stride) {
        const float g = grad_out[i];
        const float gate_v = gate[i];
        if (dgate != nullptr) {
            const float s = sigmoid_dev(gate_v);
            dgate[i] = g * up[i] * (s + gate_v * s * (1.0f - s));
        }
        if (dup != nullptr) dup[i] = g * silu(gate_v);
    }
}

// One block per row: dx = y * (g - sum(g*y)).
__global__ void softmax_backward_kernel(const float* __restrict__ y,
                                        const float* __restrict__ grad_out,
                                        float* __restrict__ dx, int cols) {
    const float* y_row = y + (long long)blockIdx.x * cols;
    const float* g_row = grad_out + (long long)blockIdx.x * cols;
    float* dx_row = dx + (long long)blockIdx.x * cols;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        dot += g_row[i] * y_row[i];
    }
    dot = block_reduce_sum(dot);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        dx_row[i] = y_row[i] * (g_row[i] - dot);
    }
}

__global__ void log_softmax_rows_kernel(const float* __restrict__ x,
                                        float* __restrict__ out, int cols) {
    const float* row = x + (long long)blockIdx.x * cols;
    float* out_row = out + (long long)blockIdx.x * cols;
    float row_max = -INFINITY;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        row_max = fmaxf(row_max, row[i]);
    }
    row_max = block_reduce_max(row_max);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        sum += expf(row[i] - row_max);
    }
    sum = block_reduce_sum(sum);
    const float lse = row_max + logf(sum);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        out_row[i] = row[i] - lse;
    }
}

// dx = g - exp(y) * sum(g), y = log_softmax(x).
__global__ void log_softmax_backward_kernel(const float* __restrict__ y,
                                            const float* __restrict__ grad_out,
                                            float* __restrict__ dx, int cols) {
    const float* y_row = y + (long long)blockIdx.x * cols;
    const float* g_row = grad_out + (long long)blockIdx.x * cols;
    float* dx_row = dx + (long long)blockIdx.x * cols;
    float sum_g = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) sum_g += g_row[i];
    sum_g = block_reduce_sum(sum_g);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        dx_row[i] = g_row[i] - expf(y_row[i]) * sum_g;
    }
}

__global__ void l2_normalize_rows_kernel(const float* __restrict__ x,
                                         float* __restrict__ out, int cols) {
    const float* row = x + (long long)blockIdx.x * cols;
    float* out_row = out + (long long)blockIdx.x * cols;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        sum_sq += row[i] * row[i];
    }
    sum_sq = block_reduce_sum(sum_sq);
    const float denom = fmaxf(sqrtf(sum_sq), 1e-12f);
    const float inv = 1.0f / denom;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        out_row[i] = row[i] * inv;
    }
}

__global__ void l2_normalize_backward_kernel(const float* __restrict__ x,
                                             const float* __restrict__ y,
                                             const float* __restrict__ grad_out,
                                             float* __restrict__ dx,
                                             int cols) {
    const float* x_row = x + (long long)blockIdx.x * cols;
    const float* y_row = y + (long long)blockIdx.x * cols;
    const float* g_row = grad_out + (long long)blockIdx.x * cols;
    float* dx_row = dx + (long long)blockIdx.x * cols;
    float sum_sq = 0.0f;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        sum_sq += x_row[i] * x_row[i];
        dot += g_row[i] * y_row[i];
    }
    sum_sq = block_reduce_sum(sum_sq);
    dot = block_reduce_sum(dot);
    const float denom = fmaxf(sqrtf(sum_sq), 1e-12f);
    const float inv = 1.0f / denom;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        dx_row[i] = (g_row[i] - y_row[i] * dot) * inv;
    }
}

}  // namespace

extern "C" int morel_flow_rms_norm_backward_f32(const float* x,
                                                const float* weight,
                                                const float* grad_out,
                                                float* dx, float* dweight,
                                                float* inv_rms_scratch,
                                                int rows, int cols, float eps,
                                                void* stream) {
    if (dx != nullptr && rows > 0) {
        rms_norm_backward_dx_kernel<<<rows, kBlock, 0,
                                      (hipStream_t)stream>>>(
            x, weight, grad_out, dx, cols, eps);
        const int err = (int)hipGetLastError();
        if (err != 0) return err;
    }
    if (dweight != nullptr) {
        if (rows > 0) {
            rms_norm_inv_rms_kernel<<<rows, kBlock, 0,
                                      (hipStream_t)stream>>>(
                x, inv_rms_scratch, cols, eps);
            const int err = (int)hipGetLastError();
            if (err != 0) return err;
        }
        rms_norm_backward_dw_kernel<<<(cols + kBlock - 1) / kBlock, kBlock, 0,
                                      (hipStream_t)stream>>>(
            x, grad_out, inv_rms_scratch, dweight, rows, cols);
    }
    return (int)hipGetLastError();
}

extern "C" int morel_flow_fused_add_rms_norm_backward_f32(
    const float* summed, const float* weight, const float* grad_out, float* dx,
    float* dresidual, float* dweight, float* inv_rms_scratch, int rows,
    int cols, float eps, void* stream) {
    // ds (the gradient wrt the summed residual) goes to whichever of
    // dx/dresidual is present; if both are, the second is a copy.
    float* ds = (dx != nullptr) ? dx : dresidual;
    if (ds != nullptr && rows > 0) {
        rms_norm_backward_dx_kernel<<<rows, kBlock, 0,
                                      (hipStream_t)stream>>>(
            summed, weight, grad_out, ds, cols, eps);
        const int err = (int)hipGetLastError();
        if (err != 0) return err;
        if (dx != nullptr && dresidual != nullptr && dx != dresidual) {
            // Device-to-device copy on the same stream.
            const int err2 = (int)hipMemcpyAsync(
                dresidual, dx, (size_t)rows * cols * sizeof(float),
                hipMemcpyDeviceToDevice, (hipStream_t)stream);
            if (err2 != 0) return err2;
        }
    }
    if (dweight != nullptr) {
        if (rows > 0) {
            rms_norm_inv_rms_kernel<<<rows, kBlock, 0,
                                      (hipStream_t)stream>>>(
                summed, inv_rms_scratch, cols, eps);
            const int err = (int)hipGetLastError();
            if (err != 0) return err;
        }
        rms_norm_backward_dw_kernel<<<(cols + kBlock - 1) / kBlock, kBlock, 0,
                                      (hipStream_t)stream>>>(
            summed, grad_out, inv_rms_scratch, dweight, rows, cols);
    }
    return (int)hipGetLastError();
}

extern "C" int morel_flow_silu_mul_backward_f32(const float* gate,
                                                const float* up,
                                                const float* grad_out,
                                                float* dgate, float* dup,
                                                long long n, void* stream) {
    silu_mul_backward_kernel<<<blocks_for(n, 1), kBlock, 0,
                               (hipStream_t)stream>>>(gate, up, grad_out,
                                                      dgate, dup, n);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_softmax_backward_f32(const float* y,
                                               const float* grad_out, float* dx,
                                               int rows, int cols,
                                               void* stream) {
    if (rows == 0) return 0;
    softmax_backward_kernel<<<rows, kBlock, 0, (hipStream_t)stream>>>(
        y, grad_out, dx, cols);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_log_softmax_rows_f32(const float* x, float* out,
                                               int rows, int cols,
                                               void* stream) {
    if (rows == 0) return 0;
    log_softmax_rows_kernel<<<rows, kBlock, 0, (hipStream_t)stream>>>(x, out,
                                                                      cols);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_log_softmax_backward_f32(const float* y,
                                                   const float* grad_out,
                                                   float* dx, int rows,
                                                   int cols, void* stream) {
    if (rows == 0) return 0;
    log_softmax_backward_kernel<<<rows, kBlock, 0, (hipStream_t)stream>>>(
        y, grad_out, dx, cols);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_l2_normalize_rows_f32(const float* x, float* out,
                                                int rows, int cols,
                                                void* stream) {
    if (rows == 0) return 0;
    l2_normalize_rows_kernel<<<rows, kBlock, 0, (hipStream_t)stream>>>(
        x, out, cols);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_l2_normalize_backward_f32(const float* x,
                                                    const float* y,
                                                    const float* grad_out,
                                                    float* dx, int rows,
                                                    int cols, void* stream) {
    if (rows == 0) return 0;
    l2_normalize_backward_kernel<<<rows, kBlock, 0, (hipStream_t)stream>>>(
        x, y, grad_out, dx, cols);
    return (int)hipGetLastError();
}

namespace {

// Scatter-add: one block per grad row, atomicAdd per element.
// Determinism note: repeated ids race on atomics, so accumulation
// order (last-bit rounding) varies run to run. Accepted tradeoff,
// documented in the header; a segmented deterministic version can
// replace this if bitwise reproducibility is ever required.
__global__ void embedding_backward_kernel(const float* __restrict__ grad_out,
                                          const uint32_t* __restrict__ ids,
                                          float* __restrict__ dweight,
                                          int dim) {
    const float* src = grad_out + (long long)blockIdx.x * dim;
    float* dst = dweight + (long long)ids[blockIdx.x] * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        atomicAdd(&dst[i], src[i]);
    }
}

// One block per row: probs = softmax(logits), row_loss = lse - target.
__global__ void cross_entropy_kernel(const float* __restrict__ logits,
                                     const uint32_t* __restrict__ targets,
                                     float* __restrict__ probs,
                                     float* __restrict__ row_loss, int cols) {
    const float* row = logits + (long long)blockIdx.x * cols;
    float* prob_row = probs + (long long)blockIdx.x * cols;
    float row_max = -INFINITY;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        row_max = fmaxf(row_max, row[i]);
    }
    row_max = block_reduce_max(row_max);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float e = expf(row[i] - row_max);
        prob_row[i] = e;
        sum += e;
    }
    sum = block_reduce_sum(sum);
    const float inv_sum = 1.0f / sum;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        prob_row[i] *= inv_sum;
    }
    if (threadIdx.x == 0) {
        const float lse = row_max + logf(sum);
        row_loss[blockIdx.x] = lse - row[targets[blockIdx.x]];
    }
}

// One block per row (cols can be the full vocab).
__global__ void cross_entropy_backward_kernel(
    const float* __restrict__ probs, const uint32_t* __restrict__ targets,
    const float* __restrict__ grad_scalar, float* __restrict__ dlogits,
    int rows, int cols) {
    const float scale = grad_scalar[0] / (float)rows;
    const float* prob_row = probs + (long long)blockIdx.x * cols;
    float* out_row = dlogits + (long long)blockIdx.x * cols;
    const int target = (int)targets[blockIdx.x];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float one_hot = (i == target) ? 1.0f : 0.0f;
        out_row[i] = (prob_row[i] - one_hot) * scale;
    }
}

// RoPE out of place; sign = -1 applies the inverse rotation (backward).
__global__ void rope_ex_kernel(const float* __restrict__ x,
                               float* __restrict__ out, int rows, int heads,
                               int seq_len, int head_dim, int pos_offset,
                               int sign) {
    const int half = head_dim / 2;
    const long long total = (long long)rows * half;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int row = (int)(idx / half);
        const int i = (int)(idx % half);
        const int pos = (seq_len == 1)
                            ? pos_offset
                            : pos_offset + (row / heads) % seq_len;
        const float freq = powf(10000.0f, -(float)(2 * i) / (float)head_dim);
        const float ang = (float)sign * (float)pos * freq;
        const float s = sinf(ang);
        const float c = cosf(ang);
        const float* pair = x + (long long)row * head_dim + 2 * i;
        float* dst = out + (long long)row * head_dim + 2 * i;
        const float x0 = pair[0];
        const float x1 = pair[1];
        dst[0] = x0 * c - x1 * s;
        dst[1] = x0 * s + x1 * c;
    }
}

}  // namespace

extern "C" int morel_flow_embedding_backward_f32(const float* grad_out,
                                                 const uint32_t* ids,
                                                 float* dweight, int rows,
                                                 int dim, void* stream) {
    if (rows == 0) return 0;
    embedding_backward_kernel<<<rows, kBlock, 0, (hipStream_t)stream>>>(
        grad_out, ids, dweight, dim);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_cross_entropy_f32(const float* logits,
                                            const uint32_t* targets,
                                            float* probs, float* row_loss,
                                            int rows, int cols, void* stream) {
    if (rows == 0) return 0;
    cross_entropy_kernel<<<rows, kBlock, 0, (hipStream_t)stream>>>(
        logits, targets, probs, row_loss, cols);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_cross_entropy_backward_f32(const float* probs,
                                                     const uint32_t* targets,
                                                     const float* grad_scalar,
                                                     float* dlogits, int rows,
                                                     int cols, void* stream) {
    if (rows == 0) return 0;
    cross_entropy_backward_kernel<<<rows, kBlock, 0,
                                    (hipStream_t)stream>>>(
        probs, targets, grad_scalar, dlogits, rows, cols);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_rope_f32_ex(const float* x, float* out, int rows,
                                      int heads, int seq_len, int head_dim,
                                      int pos_offset, int sign, void* stream) {
    const long long total = (long long)rows * (head_dim / 2);
    rope_ex_kernel<<<blocks_for(total, 1), kBlock, 0, (hipStream_t)stream>>>(
        x, out, rows, heads, seq_len, head_dim, pos_offset, sign);
    return (int)hipGetLastError();
}

// ---------------------------------------------------------------------------
// bf16 cast kernels: the autocast conversion points. f32 master
// weights/grads stay f32; compute operands convert here.
// ---------------------------------------------------------------------------
namespace {

__global__ void cast_f32_to_bf16_kernel(const float* __restrict__ x,
                                        uint16_t* __restrict__ out,
                                        long long n) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         i < n; i += stride) {
        out[i] = f32_to_bf16(x[i]);
    }
}

__global__ void cast_bf16_to_f32_kernel(const uint16_t* __restrict__ x,
                                        float* __restrict__ out, long long n) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         i < n; i += stride) {
        out[i] = bf16_to_f32(x[i]);
    }
}

}  // namespace

extern "C" int morel_flow_cast_f32_to_bf16(const float* x, uint16_t* out,
                                           long long n, void* stream) {
    if (n == 0) return 0;
    cast_f32_to_bf16_kernel<<<blocks_for(n, 1), kBlock, 0,
                              (hipStream_t)stream>>>(
        x, reinterpret_cast<uint16_t*>(out), n);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_cast_bf16_to_f32(const uint16_t* x, float* out,
                                           long long n, void* stream) {
    if (n == 0) return 0;
    cast_bf16_to_f32_kernel<<<blocks_for(n, 1), kBlock, 0,
                              (hipStream_t)stream>>>(
        reinterpret_cast<const uint16_t*>(x), out, n);
    return (int)hipGetLastError();
}

// ---------------------------------------------------------------------------
// Fused elementwise chains for the MoreLFlash training step. Each
// replaces a chain of generic ops (launches + intermediate HBM
// traffic); see the header for what each one saves.
// ---------------------------------------------------------------------------
namespace {

__global__ void qkv_tanh_split_heads_kernel(const float* __restrict__ x,
                                            float* __restrict__ q,
                                            float* __restrict__ k,
                                            float* __restrict__ v, int seq,
                                            int heads, int dh, long long total) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    const int d = heads * dh;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        // idx = ((b*heads + h)*seq + t)*dh + i
        const int i = (int)(idx % dh);
        long long rem = idx / dh;
        const int t = (int)(rem % seq);
        rem /= seq;
        const int h = (int)(rem % heads);
        const long long b = rem / heads;
        const long long src = ((b * seq + t) * 3 * d) + h * dh + i;
        q[idx] = tanhf(x[src]);
        k[idx] = tanhf(x[src + d]);
        v[idx] = x[src + 2 * d];
    }
}

__global__ void qkv_tanh_split_heads_backward_kernel(
    const float* __restrict__ dq, const float* __restrict__ dk,
    const float* __restrict__ dv, const float* __restrict__ q,
    const float* __restrict__ k, float* __restrict__ dx, int seq, int heads,
    int dh, long long total) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    const int d = heads * dh;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int i = (int)(idx % dh);
        long long rem = idx / dh;
        const int t = (int)(rem % seq);
        rem /= seq;
        const int h = (int)(rem % heads);
        const long long b = rem / heads;
        const long long dst = ((b * seq + t) * 3 * d) + h * dh + i;
        dx[dst] = dq[idx] * (1.0f - q[idx] * q[idx]);
        dx[dst + d] = dk[idx] * (1.0f - k[idx] * k[idx]);
        dx[dst + 2 * d] = dv[idx];
    }
}

__global__ void split_silu_mul_kernel(const float* __restrict__ gu,
                                      float* __restrict__ out, int hidden,
                                      long long total) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const long long row = idx / hidden;
        const int i = (int)(idx % hidden);
        const long long base = row * 2 * hidden + i;
        out[idx] = silu(gu[base]) * gu[base + hidden];
    }
}

__global__ void split_silu_mul_backward_kernel(
    const float* __restrict__ gu, const float* __restrict__ grad_out,
    float* __restrict__ dgu, int hidden, long long total) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const long long row = idx / hidden;
        const int i = (int)(idx % hidden);
        const long long base = row * 2 * hidden + i;
        const float gate = gu[base];
        const float s = sigmoid_dev(gate);
        dgu[base] = grad_out[idx] * gu[base + hidden] *
                    (s + gate * s * (1.0f - s));
        dgu[base + hidden] = grad_out[idx] * gate * s;
    }
}

__global__ void tap_conv_kernel(const float* __restrict__ v,
                                const float* __restrict__ taps,
                                float* __restrict__ out, int seq, int dim,
                                long long total) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int i = (int)(idx % dim);
        const int t = (int)((idx / dim) % seq);
        float acc = taps[i] * v[idx];
        if (t >= 1) acc += taps[dim + i] * v[idx - dim];
        if (t >= 2) acc += taps[2 * dim + i] * v[idx - 2 * dim];
        out[idx] = acc;
    }
}

__global__ void tap_conv_backward_dv_kernel(
    const float* __restrict__ taps, const float* __restrict__ grad_out,
    float* __restrict__ dv, int seq, int dim, long long total) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int i = (int)(idx % dim);
        const int t = (int)((idx / dim) % seq);
        float acc = taps[i] * grad_out[idx];
        if (t + 1 < seq) acc += taps[dim + i] * grad_out[idx + dim];
        if (t + 2 < seq) acc += taps[2 * dim + i] * grad_out[idx + 2 * dim];
        dv[idx] = acc;
    }
}

__global__ void tap_conv_backward_dtaps_kernel(
    const float* __restrict__ v, const float* __restrict__ grad_out,
    float* __restrict__ dtaps, int batch, int seq, int dim) {
    // One thread per (tap, i): deterministic reduction, no atomics.
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3 * dim) return;
    const int tap = idx / dim;
    const int i = idx % dim;
    float acc = 0.0f;
    for (int b = 0; b < batch; ++b) {
        for (int t = tap; t < seq; ++t) {
            acc += grad_out[((long long)b * seq + t) * dim + i] *
                   v[((long long)b * seq + (t - tap)) * dim + i];
        }
    }
    dtaps[idx] = acc;
}

__global__ void rope_bhtd_kernel(const float* __restrict__ x,
                                 float* __restrict__ out, int seq, int dh,
                                 int pos_offset, int sign, long long total) {
    // total = B*H*T*(dh/2) pairs.
    const long long stride = (long long)gridDim.x * blockDim.x;
    const int pairs = dh / 2;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int pair = (int)(idx % pairs);
        const int t = (int)((idx / pairs) % seq);
        const float freq =
            powf(10000.0f, -2.0f * (float)pair / (float)dh);
        const float angle = (float)(pos_offset + t) * freq;
        const float c = cosf(angle);
        const float s = (float)sign * sinf(angle);
        const long long base = (idx / pairs) * dh + 2 * pair;
        const float x0 = x[base];
        const float x1 = x[base + 1];
        out[base] = x0 * c - x1 * s;
        out[base + 1] = x0 * s + x1 * c;
    }
}

__global__ void delta_chunk_prepare_kernel(
    const float* __restrict__ logd, const float* __restrict__ gram,
    const float* __restrict__ beta, float* __restrict__ l_out,
    float* __restrict__ ratio_out, int heads, int chunk, long long total) {
    // total = B*H*C*C.
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int j = (int)(idx % chunk);
        const int i = (int)((idx / chunk) % chunk);
        const long long bh = idx / ((long long)chunk * chunk);
        const long long b = bh / heads;
        const float diff = logd[bh * chunk + i] - logd[bh * chunk + j];
        const float ratio_strict = (i > j) ? expf(diff) : 0.0f;
        l_out[idx] = gram[idx] * ratio_strict * beta[b * chunk + j] +
                     ((i == j) ? 1.0001f : 0.0f);
        ratio_out[idx] = (i >= j) ? expf(diff) : 0.0f;
    }
}

__global__ void delta_chunk_prepare_backward_dgram_kernel(
    const float* __restrict__ logd, const float* __restrict__ beta,
    const float* __restrict__ dl, float* __restrict__ dgram, int heads,
    int chunk, long long total) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int j = (int)(idx % chunk);
        const int i = (int)((idx / chunk) % chunk);
        const long long bh = idx / ((long long)chunk * chunk);
        const long long b = bh / heads;
        dgram[idx] =
            (i > j)
                ? dl[idx] * expf(logd[bh * chunk + i] - logd[bh * chunk + j]) *
                      beta[b * chunk + j]
                : 0.0f;
    }
}

__global__ void delta_chunk_prepare_backward_dlogd_kernel(
    const float* __restrict__ logd, const float* __restrict__ gram,
    const float* __restrict__ beta, const float* __restrict__ dl,
    const float* __restrict__ dratio, float* __restrict__ dlogd, int heads,
    int chunk, long long total) {
    // One thread per (bh, i); loops j. Deterministic, no atomics.
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int i = (int)(idx % chunk);
        const long long bh = idx / chunk;
        const long long b = bh / heads;
        const float li = logd[bh * chunk + i];
        float acc = 0.0f;
        for (int j = 0; j < chunk; ++j) {
            const float lj = logd[bh * chunk + j];
            const long long ij = bh * chunk * chunk + (long long)i * chunk + j;
            const long long ji = bh * chunk * chunk + (long long)j * chunk + i;
            if (i > j) {
                acc += dl[ij] * gram[ij] * beta[b * chunk + j] *
                       expf(li - lj);
            }
            if (i >= j) {
                acc += dratio[ij] * expf(li - lj);
            }
            if (j > i) {
                acc -= dl[ji] * gram[ji] * beta[b * chunk + i] *
                       expf(lj - li);
            }
            if (j >= i) {
                acc -= dratio[ji] * expf(lj - li);
            }
        }
        dlogd[idx] = acc;
    }
}

__global__ void delta_chunk_prepare_backward_dbeta_kernel(
    const float* __restrict__ logd, const float* __restrict__ gram,
    const float* __restrict__ dl, float* __restrict__ dbeta, int heads,
    int chunk, long long total) {
    // One thread per (b, j); sums over heads and i > j.
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int j = (int)(idx % chunk);
        const long long b = idx / chunk;
        float acc = 0.0f;
        for (int h = 0; h < heads; ++h) {
            const long long bh = b * heads + h;
            for (int i = j + 1; i < chunk; ++i) {
                const long long ij =
                    bh * chunk * chunk + (long long)i * chunk + j;
                acc += dl[ij] * gram[ij] *
                       expf(logd[bh * chunk + i] - logd[bh * chunk + j]);
            }
        }
        dbeta[idx] = acc;
    }
}

}  // namespace

extern "C" int morel_flow_qkv_tanh_split_heads_f32(
    const float* x, float* q, float* k, float* v, int batch, int seq,
    int heads, int dh, void* stream) {
    const long long total = (long long)batch * heads * seq * dh;
    if (total == 0) return 0;
    qkv_tanh_split_heads_kernel<<<blocks_for(total, 1), kBlock, 0,
                                  (hipStream_t)stream>>>(x, q, k, v, seq,
                                                         heads, dh, total);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_qkv_tanh_split_heads_backward_f32(
    const float* dq, const float* dk, const float* dv, const float* q,
    const float* k, float* dx, int batch, int seq, int heads, int dh,
    void* stream) {
    const long long total = (long long)batch * heads * seq * dh;
    if (total == 0) return 0;
    qkv_tanh_split_heads_backward_kernel<<<blocks_for(total, 1), kBlock, 0,
                                           (hipStream_t)stream>>>(
        dq, dk, dv, q, k, dx, seq, heads, dh, total);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_split_silu_mul_f32(const float* gu, float* out,
                                             int rows, int hidden,
                                             void* stream) {
    const long long total = (long long)rows * hidden;
    if (total == 0) return 0;
    split_silu_mul_kernel<<<blocks_for(total, 1), kBlock, 0,
                            (hipStream_t)stream>>>(gu, out, hidden, total);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_split_silu_mul_backward_f32(
    const float* gu, const float* grad_out, float* dgu, int rows, int hidden,
    void* stream) {
    const long long total = (long long)rows * hidden;
    if (total == 0) return 0;
    split_silu_mul_backward_kernel<<<blocks_for(total, 1), kBlock, 0,
                                     (hipStream_t)stream>>>(gu, grad_out, dgu,
                                                            hidden, total);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_tap_conv_f32(const float* v, const float* taps,
                                       float* out, int batch, int seq,
                                       int dim, void* stream) {
    const long long total = (long long)batch * seq * dim;
    if (total == 0) return 0;
    tap_conv_kernel<<<blocks_for(total, 1), kBlock, 0, (hipStream_t)stream>>>(
        v, taps, out, seq, dim, total);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_tap_conv_backward_f32(
    const float* v, const float* taps, const float* grad_out, float* dv,
    float* dtaps, int batch, int seq, int dim, void* stream) {
    const long long total = (long long)batch * seq * dim;
    if (dv != nullptr && total > 0) {
        tap_conv_backward_dv_kernel<<<blocks_for(total, 1), kBlock, 0,
                                      (hipStream_t)stream>>>(
            taps, grad_out, dv, seq, dim, total);
        const int err = (int)hipGetLastError();
        if (err != 0) return err;
    }
    if (dtaps != nullptr) {
        tap_conv_backward_dtaps_kernel<<<blocks_for(3LL * dim, 1), kBlock, 0,
                                         (hipStream_t)stream>>>(
            v, grad_out, dtaps, batch, seq, dim);
    }
    return (int)hipGetLastError();
}

extern "C" int morel_flow_rope_bhtd_f32(const float* x, float* out, int batch,
                                        int heads, int seq, int dh,
                                        int pos_offset, int sign,
                                        void* stream) {
    const long long total = (long long)batch * heads * seq * (dh / 2);
    if (total == 0) return 0;
    rope_bhtd_kernel<<<blocks_for(total, 1), kBlock, 0, (hipStream_t)stream>>>(
        x, out, seq, dh, pos_offset, sign, total);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_delta_chunk_prepare_f32(
    const float* logd, const float* gram, const float* beta, float* l_out,
    float* ratio_out, int batch, int heads, int chunk, void* stream) {
    const long long total = (long long)batch * heads * chunk * chunk;
    if (total == 0) return 0;
    delta_chunk_prepare_kernel<<<blocks_for(total, 1), kBlock, 0,
                                 (hipStream_t)stream>>>(
        logd, gram, beta, l_out, ratio_out, heads, chunk, total);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_delta_chunk_prepare_backward_f32(
    const float* logd, const float* gram, const float* beta, const float* dl,
    const float* dratio, float* dgram, float* dlogd, float* dbeta, int batch,
    int heads, int chunk, void* stream) {
    const long long total = (long long)batch * heads * chunk * chunk;
    if (dgram != nullptr && total > 0) {
        delta_chunk_prepare_backward_dgram_kernel<<<
            blocks_for(total, 1), kBlock, 0, (hipStream_t)stream>>>(
            logd, beta, dl, dgram, heads, chunk, total);
        const int err = (int)hipGetLastError();
        if (err != 0) return err;
    }
    if (dlogd != nullptr && total > 0) {
        const long long n = (long long)batch * heads * chunk;
        delta_chunk_prepare_backward_dlogd_kernel<<<
            blocks_for(n, 1), kBlock, 0, (hipStream_t)stream>>>(
            logd, gram, beta, dl, dratio, dlogd, heads, chunk, n);
        const int err = (int)hipGetLastError();
        if (err != 0) return err;
    }
    if (dbeta != nullptr && total > 0) {
        const long long n = (long long)batch * chunk;
        delta_chunk_prepare_backward_dbeta_kernel<<<
            blocks_for(n, 1), kBlock, 0, (hipStream_t)stream>>>(
            logd, gram, dl, dbeta, heads, chunk, n);
    }
    return (int)hipGetLastError();
}

// ---------------------------------------------------------------------------
// 30k tok/s path additions: bf16 backwards, fused cross-entropy,
// FlashAttention, fused delta chunkwise, grad clip. Hand-written,
// same rules as the rest of this file. None has run on a GPU yet;
// examples/rocm_bench.rs carries an alignment check per kernel.
// ---------------------------------------------------------------------------
namespace {

// --- bf16 backwards (bf16 in, f32 grad_out, f32 grads out) --------------
// Autocast shape: activations are bf16, master grads stay f32, so the
// backward reads bf16 operands, does f32 math, writes f32 grads. This
// unblocks training through bf16 norm/silu activations instead of
// forcing those chains back to f32 for the backward.

__global__ void rms_norm_bf16_backward_dx_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const float* __restrict__ grad_out, float* __restrict__ dx, int cols,
    float eps) {
    const uint16_t* x_row = x + (long long)blockIdx.x * cols;
    const float* g_row = grad_out + (long long)blockIdx.x * cols;
    float* dx_row = dx + (long long)blockIdx.x * cols;
    float sum_sq = 0.0f;
    float sum_hx = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float xv = bf16_to_f32(x_row[i]);
        sum_sq += xv * xv;
        sum_hx += g_row[i] * bf16_to_f32(weight[i]) * xv;
    }
    sum_sq = block_reduce_sum(sum_sq);
    sum_hx = block_reduce_sum(sum_hx);
    const float inv_rms = rsqrtf(sum_sq / (float)cols + eps);
    const float coef = inv_rms * inv_rms * inv_rms / (float)cols * sum_hx;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        dx_row[i] = inv_rms * g_row[i] * bf16_to_f32(weight[i]) -
                    bf16_to_f32(x_row[i]) * coef;
    }
}

__global__ void rms_norm_bf16_inv_rms_kernel(
    const uint16_t* __restrict__ x, float* __restrict__ inv_rms,
    int cols, float eps) {
    const uint16_t* x_row = x + (long long)blockIdx.x * cols;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float xv = bf16_to_f32(x_row[i]);
        sum_sq += xv * xv;
    }
    sum_sq = block_reduce_sum(sum_sq);
    if (threadIdx.x == 0) {
        inv_rms[blockIdx.x] = rsqrtf(sum_sq / (float)cols + eps);
    }
}

// One thread per column, deterministic loop over rows (no atomics),
// mirroring the f32 dweight kernel.
__global__ void rms_norm_bf16_backward_dw_kernel(
    const uint16_t* __restrict__ x, const float* __restrict__ grad_out,
    const float* __restrict__ inv_rms, float* __restrict__ dweight, int rows,
    int cols) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    float acc = 0.0f;
    for (int r = 0; r < rows; ++r) {
        acc += grad_out[(long long)r * cols + col] *
               bf16_to_f32(x[(long long)r * cols + col]) * inv_rms[r];
    }
    dweight[col] = acc;
}

__global__ void silu_mul_bf16_backward_kernel(
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up, const float* __restrict__ grad_out,
    float* __restrict__ dgate, float* __restrict__ dup, long long n) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         i < n; i += stride) {
        const float gate_v = bf16_to_f32(gate[i]);
        const float g = grad_out[i];
        if (dgate != nullptr) {
            const float s = sigmoid_dev(gate_v);
            dgate[i] = g * bf16_to_f32(up[i]) *
                       (s + gate_v * s * (1.0f - s));
        }
        if (dup != nullptr) dup[i] = g * silu(gate_v);
    }
}

__global__ void split_silu_mul_bf16_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ out,
    int hidden, long long total) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int row = (int)(idx / hidden);
        const int col = (int)(idx % hidden);
        const uint16_t* gu_row = gu + (long long)row * 2 * hidden;
        out[idx] = f32_to_bf16(silu(bf16_to_f32(gu_row[col])) *
                                    bf16_to_f32(gu_row[hidden + col]));
    }
}

__global__ void split_silu_mul_bf16_backward_kernel(
    const uint16_t* __restrict__ gu, const float* __restrict__ grad_out,
    float* __restrict__ dgu, int hidden, long long total) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int row = (int)(idx / hidden);
        const int col = (int)(idx % hidden);
        const uint16_t* gu_row = gu + (long long)row * 2 * hidden;
        float* dgu_row = dgu + (long long)row * 2 * hidden;
        const float gate_v = bf16_to_f32(gu_row[col]);
        const float up_v = bf16_to_f32(gu_row[hidden + col]);
        const float g = grad_out[idx];
        const float s = sigmoid_dev(gate_v);
        dgu_row[col] = g * up_v * (s + gate_v * s * (1.0f - s));
        dgu_row[hidden + col] = g * silu(gate_v);
    }
}

// --- fused cross-entropy (online logsumexp, no probs tensor) ------------
// Forward: one block per row, online logsumexp in one scalar pass
// over the row; writes only lse + row_loss. Backward: one block per
// row recomputes exp(logit - lse) scalar-wise and writes dlogits. Saves the
// probs write (forward) + probs read (backward) over the full
// [rows, vocab] tensor vs the materializing pair above; logits are
// read twice total (once fwd... two passes, once bwd) either way.

__device__ __forceinline__ float ce_to_f32(float v) { return v; }
__device__ __forceinline__ float ce_to_f32(uint16_t v) {
    return bf16_to_f32(v);
}

// Vectorized form (VEC=1, MOREL_FLOW_CE_VEC default on when
// cols/alignment allow): float4 logits loads (uint4 = 8 bf16 for
// bf16 logits) with one online-softmax rescale per chunk instead
// of per element — the scalar form's expf(run_max - v) dependency
// chain and scalar loads were the bottleneck at vocab=32768
// (rows=16384 blocks x 32768 cols; logits f32 = 2.15 GB read in
// fwd, read+written in bwd). Chunk update mirrors
// src/gemm_select.rs::ce_online_chunk (unit-tested vs exact
// logsumexp). Same math, different summation order within a chunk.
template <int VEC, typename T>
__global__ void __launch_bounds__(kBlock) cross_entropy_fused_kernel(
    const T* __restrict__ logits, const uint32_t* __restrict__ targets,
    float* __restrict__ lse, float* __restrict__ row_loss, int cols) {
    const T* row = logits + (long long)blockIdx.x * cols;
    float run_max = -INFINITY;
    float run_sum = 0.0f;
    if (VEC && sizeof(T) == 4) {
        const float4* row4 =
            reinterpret_cast<const float4*>(reinterpret_cast<const float*>(row));
        const int cols4 = cols / 4;
        for (int i = threadIdx.x; i < cols4; i += blockDim.x) {
            const float4 v = row4[i];
            const float chunk_max =
                fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            const float new_max = fmaxf(run_max, chunk_max);
            run_sum = run_sum * expf(run_max - new_max) +
                      expf(v.x - new_max) + expf(v.y - new_max) +
                      expf(v.z - new_max) + expf(v.w - new_max);
            run_max = new_max;
        }
    } else if (VEC && sizeof(T) == 2) {
        const uint4* row8 =
            reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(row));
        const int cols8 = cols / 8;
        for (int i = threadIdx.x; i < cols8; i += blockDim.x) {
            const uint4 packed = row8[i];
            const uint16_t* e = reinterpret_cast<const uint16_t*>(&packed);
            float vals[8];
            float chunk_max = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                vals[j] = bf16_to_f32(e[j]);
                chunk_max = fmaxf(chunk_max, vals[j]);
            }
            const float new_max = fmaxf(run_max, chunk_max);
            float chunk_sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) chunk_sum += expf(vals[j] - new_max);
            run_sum = run_sum * expf(run_max - new_max) + chunk_sum;
            run_max = new_max;
        }
    } else {
        // Online logsumexp in one scalar pass over strided elements.
        for (int i = threadIdx.x; i < cols; i += blockDim.x) {
            const float v = ce_to_f32(row[i]);
            if (v > run_max) {
                run_sum = run_sum * expf(run_max - v) + 1.0f;
                run_max = v;
            } else {
                run_sum += expf(v - run_max);
            }
        }
    }
    // Merge per-thread (max, sum) pairs: block max first, then each
    // thread rescales its sum to the block max and block-sums.
    const float block_max = block_reduce_max(run_max);
    run_sum *= expf(run_max - block_max);
    run_sum = block_reduce_sum(run_sum);
    if (threadIdx.x == 0) {
        const float l = block_max + logf(run_sum);
        lse[blockIdx.x] = l;
        row_loss[blockIdx.x] = l - ce_to_f32(row[targets[blockIdx.x]]);
    }
}

template <int VEC, typename T>
__global__ void __launch_bounds__(kBlock)
    cross_entropy_fused_backward_kernel(
        const T* __restrict__ logits, const float* __restrict__ lse,
        const uint32_t* __restrict__ targets,
        const float* __restrict__ grad_scalar, float* __restrict__ dlogits,
        int rows, int cols) {
    const float scale = grad_scalar[0] / (float)rows;
    const T* row = logits + (long long)blockIdx.x * cols;
    float* out_row = dlogits + (long long)blockIdx.x * cols;
    const float l = lse[blockIdx.x];
    const int target = (int)targets[blockIdx.x];
    if (VEC && sizeof(T) == 4) {
        const float4* row4 =
            reinterpret_cast<const float4*>(reinterpret_cast<const float*>(row));
        float4* out4 = reinterpret_cast<float4*>(out_row);
        const int cols4 = cols / 4;
        for (int i = threadIdx.x; i < cols4; i += blockDim.x) {
            const float4 v = row4[i];
            const int base = i * 4;
            float4 o;
            o.x = (expf(v.x - l) - (base == target ? 1.0f : 0.0f)) * scale;
            o.y = (expf(v.y - l) - (base + 1 == target ? 1.0f : 0.0f)) * scale;
            o.z = (expf(v.z - l) - (base + 2 == target ? 1.0f : 0.0f)) * scale;
            o.w = (expf(v.w - l) - (base + 3 == target ? 1.0f : 0.0f)) * scale;
            out4[i] = o;
        }
    } else if (VEC && sizeof(T) == 2) {
        const uint4* row8 =
            reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(row));
        float4* out4 = reinterpret_cast<float4*>(out_row);
        const int cols8 = cols / 8;
        for (int i = threadIdx.x; i < cols8; i += blockDim.x) {
            const uint4 packed = row8[i];
            const uint16_t* e = reinterpret_cast<const uint16_t*>(&packed);
            const int base = i * 8;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float4 o;
                float* oc = reinterpret_cast<float*>(&o);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int idx = base + half * 4 + j;
                    oc[j] = (expf(bf16_to_f32(e[half * 4 + j]) - l) -
                             (idx == target ? 1.0f : 0.0f)) *
                            scale;
                }
                out4[i * 2 + half] = o;
            }
        }
    } else {
        for (int i = threadIdx.x; i < cols; i += blockDim.x) {
            const float p = expf(ce_to_f32(row[i]) - l);
            out_row[i] = (p - ((i == target) ? 1.0f : 0.0f)) * scale;
        }
    }
}

// --- grad clip -------------------------------------------------------------
// partials: MOREL_GRAD_NORM_BLOCKS block partial sums per buffer.
// Each block grid-strides the buffer (float4 when n % 4 == 0),
// block-reduces, writes one partial. Deterministic given the launch
// config; the reduce then sums partials in a fixed order.

__global__ void grad_norm_sq_partials_kernel(const float* __restrict__ grad,
                                             float* __restrict__ partials,
                                             long long n) {
    float acc = 0.0f;
    if ((n & 3) == 0 && aligned16(grad)) {
        const float4* g4 = reinterpret_cast<const float4*>(grad);
        const long long n4 = n / 4;
        for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
             i < n4; i += (long long)gridDim.x * blockDim.x) {
            const float4 v = g4[i];
            acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
             i < n; i += (long long)gridDim.x * blockDim.x) {
            acc += grad[i] * grad[i];
        }
    }
    acc = block_reduce_sum(acc);
    if (threadIdx.x == 0) partials[blockIdx.x] = acc;
}

__global__ void grad_norm_reduce_kernel(const float* __restrict__ partials,
                                        float* __restrict__ total_sq,
                                        long long count) {
    float acc = 0.0f;
    for (long long i = threadIdx.x; i < count; i += blockDim.x) {
        acc += partials[i];
    }
    acc = block_reduce_sum(acc);
    if (threadIdx.x == 0) total_sq[0] = acc;
}

__global__ void grad_clip_scale_kernel(float* __restrict__ grad,
                                       const float* __restrict__ total_sq,
                                       float max_norm, long long n) {
    // PyTorch clip_grad_norm_: clip_coef = max_norm / (total_norm +
    // 1e-6), applied only when < 1. Computed on device from the
    // reduced total so no host sync is needed to clip.
    const float coef = max_norm / (sqrtf(total_sq[0]) + 1e-6f);
    if (coef >= 1.0f) return;
    const long long stride = (long long)gridDim.x * blockDim.x;
    if ((n & 3) == 0 && aligned16(grad)) {
        float4* g4 = reinterpret_cast<float4*>(grad);
        const long long n4 = n / 4;
        for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
             i < n4; i += stride) {
            float4 v = g4[i];
            v.x *= coef;
            v.y *= coef;
            v.z *= coef;
            v.w *= coef;
            g4[i] = v;
        }
    } else {
        for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
             i < n; i += stride) {
            grad[i] *= coef;
        }
    }
}

}  // namespace

extern "C" int morel_flow_rms_norm_bf16_backward(
    const uint16_t* x, const uint16_t* weight, const float* grad_out,
    float* dx, float* dweight, float* inv_rms_scratch, int rows, int cols,
    float eps, void* stream) {
    if (dx != nullptr && rows > 0) {
        rms_norm_bf16_backward_dx_kernel<<<rows, kBlock, 0,
                                           (hipStream_t)stream>>>(
            reinterpret_cast<const uint16_t*>(x),
            reinterpret_cast<const uint16_t*>(weight), grad_out, dx, cols,
            eps);
        const int err = (int)hipGetLastError();
        if (err != 0) return err;
    }
    if (dweight != nullptr) {
        if (rows > 0) {
            rms_norm_bf16_inv_rms_kernel<<<rows, kBlock, 0,
                                           (hipStream_t)stream>>>(
                reinterpret_cast<const uint16_t*>(x), inv_rms_scratch,
                cols, eps);
            const int err = (int)hipGetLastError();
            if (err != 0) return err;
        }
        rms_norm_bf16_backward_dw_kernel<<<(cols + kBlock - 1) / kBlock,
                                           kBlock, 0, (hipStream_t)stream>>>(
            reinterpret_cast<const uint16_t*>(x), grad_out,
            inv_rms_scratch, dweight, rows, cols);
    }
    return (int)hipGetLastError();
}

extern "C" int morel_flow_fused_add_rms_norm_bf16_backward(
    const uint16_t* summed, const uint16_t* weight, const float* grad_out,
    float* dx, float* dresidual, float* dweight, float* inv_rms_scratch,
    int rows, int cols, float eps, void* stream) {
    // Same ds-copy structure as the f32 fused backward.
    float* ds = (dx != nullptr) ? dx : dresidual;
    if (ds != nullptr && rows > 0) {
        rms_norm_bf16_backward_dx_kernel<<<rows, kBlock, 0,
                                           (hipStream_t)stream>>>(
            reinterpret_cast<const uint16_t*>(summed),
            reinterpret_cast<const uint16_t*>(weight), grad_out, ds, cols,
            eps);
        const int err = (int)hipGetLastError();
        if (err != 0) return err;
        if (dx != nullptr && dresidual != nullptr && dx != dresidual) {
            const int err2 = (int)hipMemcpyAsync(
                dresidual, dx, (size_t)rows * cols * sizeof(float),
                hipMemcpyDeviceToDevice, (hipStream_t)stream);
            if (err2 != 0) return err2;
        }
    }
    if (dweight != nullptr) {
        if (rows > 0) {
            rms_norm_bf16_inv_rms_kernel<<<rows, kBlock, 0,
                                           (hipStream_t)stream>>>(
                reinterpret_cast<const uint16_t*>(summed),
                inv_rms_scratch, cols, eps);
            const int err = (int)hipGetLastError();
            if (err != 0) return err;
        }
        rms_norm_bf16_backward_dw_kernel<<<(cols + kBlock - 1) / kBlock,
                                           kBlock, 0, (hipStream_t)stream>>>(
            reinterpret_cast<const uint16_t*>(summed), grad_out,
            inv_rms_scratch, dweight, rows, cols);
    }
    return (int)hipGetLastError();
}

extern "C" int morel_flow_silu_mul_bf16_backward(
    const uint16_t* gate, const uint16_t* up, const float* grad_out,
    float* dgate, float* dup, long long n, void* stream) {
    if (n == 0) return 0;
    silu_mul_bf16_backward_kernel<<<blocks_for(n, 1), kBlock, 0,
                                    (hipStream_t)stream>>>(
        reinterpret_cast<const uint16_t*>(gate),
        reinterpret_cast<const uint16_t*>(up), grad_out, dgate, dup, n);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_split_silu_mul_bf16(const uint16_t* gu,
                                               uint16_t* out, int rows,
                                               int hidden, void* stream) {
    const long long total = (long long)rows * hidden;
    if (total == 0) return 0;
    split_silu_mul_bf16_kernel<<<blocks_for(total, 1), kBlock, 0,
                                 (hipStream_t)stream>>>(
        reinterpret_cast<const uint16_t*>(gu),
        reinterpret_cast<uint16_t*>(out), hidden, total);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_split_silu_mul_bf16_backward(
    const uint16_t* gu, const float* grad_out, float* dgu, int rows,
    int hidden, void* stream) {
    const long long total = (long long)rows * hidden;
    if (total == 0) return 0;
    split_silu_mul_bf16_backward_kernel<<<blocks_for(total, 1), kBlock, 0,
                                          (hipStream_t)stream>>>(
        reinterpret_cast<const uint16_t*>(gu), grad_out, dgu, hidden,
        total);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_cross_entropy_fused_f32(
    const float* logits, const uint32_t* targets, float* lse, float* row_loss,
    int rows, int cols, void* stream) {
    if (rows == 0) return 0;
    const bool vec = env_flag_once("MOREL_FLOW_CE_VEC", 1) != 0 &&
                     (cols & 3) == 0 && aligned16(logits);
    if (vec) {
        cross_entropy_fused_kernel<1, float><<<rows, kBlock, 0,
                                               (hipStream_t)stream>>>(
            logits, targets, lse, row_loss, cols);
    } else {
        cross_entropy_fused_kernel<0, float><<<rows, kBlock, 0,
                                               (hipStream_t)stream>>>(
            logits, targets, lse, row_loss, cols);
    }
    return (int)hipGetLastError();
}

extern "C" int morel_flow_cross_entropy_fused_backward_f32(
    const float* logits, const float* lse, const uint32_t* targets,
    const float* grad_scalar, float* dlogits, int rows, int cols,
    void* stream) {
    if (rows == 0) return 0;
    const bool vec = env_flag_once("MOREL_FLOW_CE_VEC", 1) != 0 &&
                     (cols & 3) == 0 && aligned16(logits) &&
                     aligned16(dlogits);
    if (vec) {
        cross_entropy_fused_backward_kernel<1, float>
            <<<rows, kBlock, 0, (hipStream_t)stream>>>(
                logits, lse, targets, grad_scalar, dlogits, rows, cols);
    } else {
        cross_entropy_fused_backward_kernel<0, float>
            <<<rows, kBlock, 0, (hipStream_t)stream>>>(
                logits, lse, targets, grad_scalar, dlogits, rows, cols);
    }
    return (int)hipGetLastError();
}

extern "C" int morel_flow_cross_entropy_fused_bf16(
    const uint16_t* logits, const uint32_t* targets, float* lse,
    float* row_loss, int rows, int cols, void* stream) {
    if (rows == 0) return 0;
    const bool vec = env_flag_once("MOREL_FLOW_CE_VEC", 1) != 0 &&
                     (cols & 7) == 0 && aligned16(logits);
    if (vec) {
        cross_entropy_fused_kernel<1, uint16_t><<<rows, kBlock, 0,
                                                  (hipStream_t)stream>>>(
            reinterpret_cast<const uint16_t*>(logits), targets, lse,
            row_loss, cols);
    } else {
        cross_entropy_fused_kernel<0, uint16_t><<<rows, kBlock, 0,
                                                  (hipStream_t)stream>>>(
            reinterpret_cast<const uint16_t*>(logits), targets, lse,
            row_loss, cols);
    }
    return (int)hipGetLastError();
}

extern "C" int morel_flow_cross_entropy_fused_backward_bf16(
    const uint16_t* logits, const float* lse, const uint32_t* targets,
    const float* grad_scalar, float* dlogits, int rows, int cols,
    void* stream) {
    if (rows == 0) return 0;
    const bool vec = env_flag_once("MOREL_FLOW_CE_VEC", 1) != 0 &&
                     (cols & 7) == 0 && aligned16(logits) &&
                     aligned16(dlogits);
    if (vec) {
        cross_entropy_fused_backward_kernel<1, uint16_t>
            <<<rows, kBlock, 0, (hipStream_t)stream>>>(
                reinterpret_cast<const uint16_t*>(logits), lse, targets,
                grad_scalar, dlogits, rows, cols);
    } else {
        cross_entropy_fused_backward_kernel<0, uint16_t>
            <<<rows, kBlock, 0, (hipStream_t)stream>>>(
                reinterpret_cast<const uint16_t*>(logits), lse, targets,
                grad_scalar, dlogits, rows, cols);
    }
    return (int)hipGetLastError();
}

extern "C" int morel_flow_grad_norm_sq_partials_f32(const float* grad,
                                                    float* partials,
                                                    long long n,
                                                    void* stream) {
    grad_norm_sq_partials_kernel<<<MOREL_GRAD_NORM_BLOCKS, kBlock, 0,
                                   (hipStream_t)stream>>>(grad, partials, n);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_grad_norm_reduce_f32(const float* partials,
                                               float* total_sq,
                                               long long count, void* stream) {
    grad_norm_reduce_kernel<<<1, kBlock, 0, (hipStream_t)stream>>>(
        partials, total_sq, count);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_grad_clip_scale_f32(float* grad,
                                              const float* total_sq,
                                              float max_norm, long long n,
                                              void* stream) {
    if (n == 0) return 0;
    grad_clip_scale_kernel<<<blocks_for(n, 4), kBlock, 0,
                             (hipStream_t)stream>>>(grad, total_sq, max_norm,
                                                    n);
    return (int)hipGetLastError();
}

// --- FlashAttention-style blocked causal attention (f32) ------------------
// Forward: one block per (b*h, 32-query block); online softmax over
// 32-key blocks; scores/probs live only in LDS (32x32), the output
// accumulator in LDS (32xdh). The composed SDPA instead materializes
// [b,h,t,t] scores and probs in HBM (2.1 GB each at b=8,h=16,t=2048)
// and reads/writes them several times per layer. Backward: one block
// per (b*h, 32-key block) recomputes probs from q/k and the saved
// lse, accumulates dk/dv in LDS (deterministic), atomicAdds dq
// (caller zero-initializes dq; last-bit rounding nondeterministic).
// dh <= 64 (decayaf dh=64). Causal mask only; scale applied to scores.

namespace {

constexpr int kFlashBq = 32;
constexpr int kFlashBkv = 32;
constexpr int kFlashMaxDh = 64;

__global__ void flash_attention_scalar_kernel(const float* __restrict__ q,
                                       const float* __restrict__ k,
                                       const float* __restrict__ v,
                                       float* __restrict__ out,
                                       float* __restrict__ lse, int t, int dh,
                                       float scale) {
    const int bh = blockIdx.y;
    const int q0 = blockIdx.x * kFlashBq;
    const long long base = (long long)bh * t * dh;
    const int tid = threadIdx.x;  // 256

    __shared__ float acc[kFlashBq][kFlashMaxDh + 1];
    __shared__ float p[kFlashBq][kFlashBkv + 1];
    __shared__ float row_max[kFlashBq];
    __shared__ float row_sum[kFlashBq];
    __shared__ float row_alpha[kFlashBq];

    for (int idx = tid; idx < kFlashBq * kFlashMaxDh; idx += kBlock) {
        acc[idx / kFlashMaxDh][idx % kFlashMaxDh] = 0.0f;
    }
    if (tid < kFlashBq) {
        row_max[tid] = -INFINITY;
        row_sum[tid] = 0.0f;
    }
    __syncthreads();

    const int q_rows = (t - q0 < kFlashBq) ? (t - q0) : kFlashBq;
    const int kv_blocks = (q0 + q_rows + kFlashBkv - 1) / kFlashBkv;
    for (int kb = 0; kb < kv_blocks; ++kb) {
        const int k0 = kb * kFlashBkv;
        // Scores tile [32,32]: 4 per thread, dot over dh.
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * kBlock;
            const int qi = idx / kFlashBkv;
            const int kj = idx % kFlashBkv;
            const int qpos = q0 + qi;
            const int kpos = k0 + kj;
            float score = -INFINITY;
            if (qi < q_rows && kpos < t && kpos <= qpos) {
                const float* q_row = q + base + (long long)qpos * dh;
                const float* k_row = k + base + (long long)kpos * dh;
                float dot = 0.0f;
                for (int d = 0; d < dh; ++d) dot += q_row[d] * k_row[d];
                score = dot * scale;
            }
            p[qi][kj] = score;
        }
        __syncthreads();
        // Online softmax row update: one thread per query row.
        if (tid < kFlashBq) {
            float block_max = -INFINITY;
#pragma unroll
            for (int kj = 0; kj < kFlashBkv; ++kj) {
                block_max = fmaxf(block_max, p[tid][kj]);
            }
            const float new_max = fmaxf(row_max[tid], block_max);
            const float alpha =
                (row_max[tid] == -INFINITY)
                    ? 0.0f
                    : expf(row_max[tid] - new_max);
            float sum = row_sum[tid] * alpha;
#pragma unroll
            for (int kj = 0; kj < kFlashBkv; ++kj) {
                const float e =
                    (p[tid][kj] == -INFINITY)
                        ? 0.0f
                        : expf(p[tid][kj] - new_max);
                p[tid][kj] = e;
                sum += e;
            }
            row_alpha[tid] = alpha;
            row_max[tid] = new_max;
            row_sum[tid] = sum;
        }
        __syncthreads();
        // acc[qi][d] = alpha*acc + sum_kj p[qi][kj] * v[k0+kj][d].
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = tid + u * kBlock;
            const int qi = idx / kFlashMaxDh;
            const int d = idx % kFlashMaxDh;
            if (d >= dh || qi >= q_rows) continue;
            float a = acc[qi][d] * row_alpha[qi];
#pragma unroll
            for (int kj = 0; kj < kFlashBkv; ++kj) {
                const int kpos = k0 + kj;
                if (kpos < t) {
                    a += p[qi][kj] * v[base + (long long)kpos * dh + d];
                }
            }
            acc[qi][d] = a;
        }
        __syncthreads();
    }

    for (int u = 0; u < 8; ++u) {
        const int idx = tid + u * kBlock;
        const int qi = idx / kFlashMaxDh;
        const int d = idx % kFlashMaxDh;
        if (d < dh && qi < q_rows) {
            out[base + (long long)(q0 + qi) * dh + d] =
                acc[qi][d] / row_sum[qi];
        }
    }
    if (lse != nullptr && tid < q_rows) {
        lse[(long long)bh * t + q0 + tid] =
            row_max[tid] + logf(row_sum[tid]);
    }
}

__global__ void flash_attention_backward_scalar_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ out,
    const float* __restrict__ lse, const float* __restrict__ dout,
    float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ dv,
    int t, int dh, float scale) {
    const int bh = blockIdx.y;
    const int k0 = blockIdx.x * kFlashBkv;
    const long long base = (long long)bh * t * dh;
    const int tid = threadIdx.x;  // 256
    const int k_rows = (t - k0 < kFlashBkv) ? (t - k0) : kFlashBkv;

    __shared__ float dk_acc[kFlashBkv][kFlashMaxDh + 1];
    __shared__ float dv_acc[kFlashBkv][kFlashMaxDh + 1];
    __shared__ float p[kFlashBq][kFlashBkv + 1];
    __shared__ float ds[kFlashBq][kFlashBkv + 1];
    __shared__ float row_d[kFlashBq];

    for (int idx = tid; idx < kFlashBkv * kFlashMaxDh; idx += kBlock) {
        dk_acc[idx / kFlashMaxDh][idx % kFlashMaxDh] = 0.0f;
        dv_acc[idx / kFlashMaxDh][idx % kFlashMaxDh] = 0.0f;
    }
    __syncthreads();

    // Query blocks that can attend to this key block start at the
    // block containing k0 (causal: qpos >= kpos for some pair).
    const int q_block_start = k0 / kFlashBq;
    const int q_blocks = (t + kFlashBq - 1) / kFlashBq;
    for (int qb = q_block_start; qb < q_blocks; ++qb) {
        const int q0 = qb * kFlashBq;
        const int q_rows = (t - q0 < kFlashBq) ? (t - q0) : kFlashBq;
        // Recompute probs p[qi][kj] = exp(score - lse[qi]), masked.
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * kBlock;
            const int qi = idx / kFlashBkv;
            const int kj = idx % kFlashBkv;
            const int qpos = q0 + qi;
            const int kpos = k0 + kj;
            float prob = 0.0f;
            if (qi < q_rows && kj < k_rows && kpos <= qpos) {
                const float* q_row = q + base + (long long)qpos * dh;
                const float* k_row = k + base + (long long)kpos * dh;
                float dot = 0.0f;
                for (int d = 0; d < dh; ++d) dot += q_row[d] * k_row[d];
                prob = expf(dot * scale - lse[(long long)bh * t + qpos]);
            }
            p[qi][kj] = prob;
        }
        __syncthreads();
        // dv_acc[kj][d] += sum_qi p[qi][kj] * dout[q0+qi][d].
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = tid + u * kBlock;
            const int kj = idx / kFlashMaxDh;
            const int d = idx % kFlashMaxDh;
            if (d >= dh || kj >= k_rows) continue;
            float a = dv_acc[kj][d];
#pragma unroll
            for (int qi = 0; qi < kFlashBq; ++qi) {
                if (qi < q_rows) {
                    a += p[qi][kj] *
                         dout[base + (long long)(q0 + qi) * dh + d];
                }
            }
            dv_acc[kj][d] = a;
        }
        // D[qi] = sum_d dout[qi][d] * out[qi][d] (softmax Jacobian
        // row term), one thread per query row.
        if (tid < kFlashBq) {
            float acc_d = 0.0f;
            if (tid < q_rows) {
                const float* do_row =
                    dout + base + (long long)(q0 + tid) * dh;
                const float* o_row = out + base + (long long)(q0 + tid) * dh;
                for (int d = 0; d < dh; ++d) acc_d += do_row[d] * o_row[d];
            }
            row_d[tid] = acc_d;
        }
        __syncthreads();
        // ds[qi][kj] = p * (dp - D[qi]) * scale,
        // dp[qi][kj] = sum_d dout[qi][d] * v[k0+kj][d].
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * kBlock;
            const int qi = idx / kFlashBkv;
            const int kj = idx % kFlashBkv;
            float v_ds = 0.0f;
            if (qi < q_rows && kj < k_rows && p[qi][kj] != 0.0f) {
                const float* do_row =
                    dout + base + (long long)(q0 + qi) * dh;
                const float* v_row = v + base + (long long)(k0 + kj) * dh;
                float dp = 0.0f;
                for (int d = 0; d < dh; ++d) dp += do_row[d] * v_row[d];
                v_ds = p[qi][kj] * (dp - row_d[qi]) * scale;
            }
            ds[qi][kj] = v_ds;
        }
        __syncthreads();
        // dk_acc[kj][d] += sum_qi ds[qi][kj] * q[q0+qi][d].
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = tid + u * kBlock;
            const int kj = idx / kFlashMaxDh;
            const int d = idx % kFlashMaxDh;
            if (d >= dh || kj >= k_rows) continue;
            float a = dk_acc[kj][d];
#pragma unroll
            for (int qi = 0; qi < kFlashBq; ++qi) {
                if (qi < q_rows) {
                    a += ds[qi][kj] * q[base + (long long)(q0 + qi) * dh + d];
                }
            }
            dk_acc[kj][d] = a;
        }
        // dq[q0+qi][d] += sum_kj ds[qi][kj] * k[k0+kj][d] (atomic:
        // every key block contributes to the same query rows).
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = tid + u * kBlock;
            const int qi = idx / kFlashMaxDh;
            const int d = idx % kFlashMaxDh;
            if (d >= dh || qi >= q_rows) continue;
            float a = 0.0f;
#pragma unroll
            for (int kj = 0; kj < kFlashBkv; ++kj) {
                if (kj < k_rows) {
                    a += ds[qi][kj] * k[base + (long long)(k0 + kj) * dh + d];
                }
            }
            if (a != 0.0f) {
                atomicAdd(&dq[base + (long long)(q0 + qi) * dh + d], a);
            }
        }
        __syncthreads();
    }

    for (int u = 0; u < 8; ++u) {
        const int idx = tid + u * kBlock;
        const int kj = idx / kFlashMaxDh;
        const int d = idx % kFlashMaxDh;
        if (d < dh && kj < k_rows) {
            dk[base + (long long)(k0 + kj) * dh + d] = dk_acc[kj][d];
            dv[base + (long long)(k0 + kj) * dh + d] = dv_acc[kj][d];
        }
    }
}


// Vectorized FlashAttention (MOREL_FLOW_FLASH_VEC, default on when
// dh % 4 == 0 and q/k/v/out[/dout/dq/dk/dv] are 16B-aligned; the
// scalar kernels above remain the fallback and the A/B baseline).
// Differences, all value-preserving up to summation order:
// * accumulator in registers as float4 slots (slot mapping mirrors
//   src/gemm_select.rs::flash_acc_slots, unit-tested) instead of an
//   LDS acc[32][65] read-modify-write per kv block — LDS drops
//   from ~12.5K to ~4.2K fwd, so LDS allows 8+ blocks/CU and
//   registers/waves become the occupancy limit;
// * q.k / dout.v dots as float4 loads with 4 partial sums instead
//   of 64 scalar loads on one FMA chain;
// * acc/dv/dk updates as float4 FMA over d.
// K/V tiles are deliberately NOT staged in LDS (double-buffered or
// otherwise): staging 32x64 f32 K+V costs 16.4K LDS (32.8K double-
// buffered), pushing the kernel back to 1-2 blocks/CU to save
// reads that L2 already serves (each K/V row is re-read by 32
// query blocks of the same head; the working set per head is
// t*dh*4B = 512KB at t=2048/dh=64). Register acc + float4 is the
// better trade at this shape; revisit if rocprof shows L2 misses
// dominating (docs/BENCHMARK.md kernel-efficiency round).
__device__ __forceinline__ float flash_dot4(const float* a, const float* b,
                                            int dh) {
    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int d = 0; d < dh / 4; ++d) {
        const float4 x = a4[d];
        const float4 y = b4[d];
        s0 += x.x * y.x;
        s1 += x.y * y.y;
        s2 += x.z * y.z;
        s3 += x.w * y.w;
    }
    return (s0 + s2) + (s1 + s3);
}

__global__ void __launch_bounds__(kBlock) flash_attention_vec_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, float* __restrict__ out,
    float* __restrict__ lse, int t, int dh, float scale) {
    const int bh = blockIdx.y;
    const int q0 = blockIdx.x * kFlashBq;
    const long long base = (long long)bh * t * dh;
    const int tid = threadIdx.x;  // 256
    const int dh4 = dh / 4;

    __shared__ float p[kFlashBq][kFlashBkv + 1];
    __shared__ float row_max[kFlashBq];
    __shared__ float row_sum[kFlashBq];
    __shared__ float row_alpha[kFlashBq];

    // Register accumulator slots: slot s = tid + 256*u, (qi, d4).
    float4 acc[2] = {make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0)};
    int acc_qi[2], acc_d4[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int s = tid + u * kBlock;
        acc_qi[u] = (dh4 > 0) ? s / dh4 : 0;
        acc_d4[u] = (dh4 > 0) ? s % dh4 : 0;
    }
    if (tid < kFlashBq) {
        row_max[tid] = -INFINITY;
        row_sum[tid] = 0.0f;
    }
    __syncthreads();

    const int q_rows = (t - q0 < kFlashBq) ? (t - q0) : kFlashBq;
    const int kv_blocks = (q0 + q_rows + kFlashBkv - 1) / kFlashBkv;
    for (int kb = 0; kb < kv_blocks; ++kb) {
        const int k0 = kb * kFlashBkv;
        // Scores tile [32,32]: 4 per thread, float4 dot over dh.
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * kBlock;
            const int qi = idx / kFlashBkv;
            const int kj = idx % kFlashBkv;
            const int qpos = q0 + qi;
            const int kpos = k0 + kj;
            float score = -INFINITY;
            if (qi < q_rows && kpos < t && kpos <= qpos) {
                score = flash_dot4(q + base + (long long)qpos * dh,
                                   k + base + (long long)kpos * dh, dh) *
                        scale;
            }
            p[qi][kj] = score;
        }
        __syncthreads();
        // Online softmax row update: one thread per query row.
        if (tid < kFlashBq) {
            float block_max = -INFINITY;
#pragma unroll
            for (int kj = 0; kj < kFlashBkv; ++kj) {
                block_max = fmaxf(block_max, p[tid][kj]);
            }
            const float new_max = fmaxf(row_max[tid], block_max);
            const float alpha =
                (row_max[tid] == -INFINITY)
                    ? 0.0f
                    : expf(row_max[tid] - new_max);
            float sum = row_sum[tid] * alpha;
#pragma unroll
            for (int kj = 0; kj < kFlashBkv; ++kj) {
                const float e =
                    (p[tid][kj] == -INFINITY)
                        ? 0.0f
                        : expf(p[tid][kj] - new_max);
                p[tid][kj] = e;
                sum += e;
            }
            row_alpha[tid] = alpha;
            row_max[tid] = new_max;
            row_sum[tid] = sum;
        }
        __syncthreads();
        // acc[qi][d4] = alpha*acc + sum_kj p[qi][kj] * v[k0+kj][d4].
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int qi = acc_qi[u];
            if (qi >= q_rows) continue;
            const float alpha = row_alpha[qi];
            float4 a = make_float4(acc[u].x * alpha, acc[u].y * alpha,
                                   acc[u].z * alpha, acc[u].w * alpha);
#pragma unroll
            for (int kj = 0; kj < kFlashBkv; ++kj) {
                const int kpos = k0 + kj;
                if (kpos < t) {
                    const float pv = p[qi][kj];
                    const float4 vv = reinterpret_cast<const float4*>(
                        v + base + (long long)kpos * dh)[acc_d4[u]];
                    a.x += pv * vv.x;
                    a.y += pv * vv.y;
                    a.z += pv * vv.z;
                    a.w += pv * vv.w;
                }
            }
            acc[u] = a;
        }
        __syncthreads();
    }

#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int qi = acc_qi[u];
        if (qi < q_rows) {
            const float inv = 1.0f / row_sum[qi];
            float4 o = make_float4(acc[u].x * inv, acc[u].y * inv,
                                   acc[u].z * inv, acc[u].w * inv);
            reinterpret_cast<float4*>(out + base +
                                      (long long)(q0 + qi) * dh)[acc_d4[u]] =
                o;
        }
    }
    if (lse != nullptr && tid < q_rows) {
        lse[(long long)bh * t + q0 + tid] =
            row_max[tid] + logf(row_sum[tid]);
    }
}

__global__ void __launch_bounds__(kBlock) flash_attention_backward_vec_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ out,
    const float* __restrict__ lse, const float* __restrict__ dout,
    float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ dv,
    int t, int dh, float scale) {
    const int bh = blockIdx.y;
    const int k0 = blockIdx.x * kFlashBkv;
    const long long base = (long long)bh * t * dh;
    const int tid = threadIdx.x;  // 256
    const int dh4 = dh / 4;
    const int k_rows = (t - k0 < kFlashBkv) ? (t - k0) : kFlashBkv;

    __shared__ float p[kFlashBq][kFlashBkv + 1];
    __shared__ float ds[kFlashBq][kFlashBkv + 1];
    __shared__ float row_d[kFlashBq];

    // Register dk/dv accumulator slots (kj, d4), same mapping as fwd.
    float4 dk_acc[2] = {make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0)};
    float4 dv_acc[2] = {make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0)};
    int acc_kj[2], acc_d4[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int s = tid + u * kBlock;
        acc_kj[u] = (dh4 > 0) ? s / dh4 : 0;
        acc_d4[u] = (dh4 > 0) ? s % dh4 : 0;
    }
    __syncthreads();

    const int q_block_start = k0 / kFlashBq;
    const int q_blocks = (t + kFlashBq - 1) / kFlashBq;
    for (int qb = q_block_start; qb < q_blocks; ++qb) {
        const int q0 = qb * kFlashBq;
        const int q_rows = (t - q0 < kFlashBq) ? (t - q0) : kFlashBq;
        // Recompute probs p[qi][kj] = exp(score - lse[qi]), masked.
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * kBlock;
            const int qi = idx / kFlashBkv;
            const int kj = idx % kFlashBkv;
            const int qpos = q0 + qi;
            const int kpos = k0 + kj;
            float prob = 0.0f;
            if (qi < q_rows && kj < k_rows && kpos <= qpos) {
                prob = expf(flash_dot4(q + base + (long long)qpos * dh,
                                       k + base + (long long)kpos * dh, dh) *
                                scale -
                            lse[(long long)bh * t + qpos]);
            }
            p[qi][kj] = prob;
        }
        __syncthreads();
        // dv_acc[kj][d4] += sum_qi p[qi][kj] * dout[q0+qi][d4].
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int kj = acc_kj[u];
            if (kj >= k_rows) continue;
            float4 a = dv_acc[u];
#pragma unroll
            for (int qi = 0; qi < kFlashBq; ++qi) {
                if (qi < q_rows) {
                    const float pv = p[qi][kj];
                    const float4 dvv = reinterpret_cast<const float4*>(
                        dout + base + (long long)(q0 + qi) * dh)[acc_d4[u]];
                    a.x += pv * dvv.x;
                    a.y += pv * dvv.y;
                    a.z += pv * dvv.z;
                    a.w += pv * dvv.w;
                }
            }
            dv_acc[u] = a;
        }
        // D[qi] = sum_d dout[qi][d] * out[qi][d], one thread per row.
        if (tid < kFlashBq) {
            row_d[tid] =
                (tid < q_rows)
                    ? flash_dot4(dout + base + (long long)(q0 + tid) * dh,
                                 out + base + (long long)(q0 + tid) * dh, dh)
                    : 0.0f;
        }
        __syncthreads();
        // ds[qi][kj] = p * (dp - D[qi]) * scale,
        // dp[qi][kj] = sum_d dout[qi][d] * v[k0+kj][d].
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * kBlock;
            const int qi = idx / kFlashBkv;
            const int kj = idx % kFlashBkv;
            float v_ds = 0.0f;
            if (qi < q_rows && kj < k_rows && p[qi][kj] != 0.0f) {
                const float dp =
                    flash_dot4(dout + base + (long long)(q0 + qi) * dh,
                               v + base + (long long)(k0 + kj) * dh, dh);
                v_ds = p[qi][kj] * (dp - row_d[qi]) * scale;
            }
            ds[qi][kj] = v_ds;
        }
        __syncthreads();
        // dk_acc[kj][d4] += sum_qi ds[qi][kj] * q[q0+qi][d4].
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int kj = acc_kj[u];
            if (kj >= k_rows) continue;
            float4 a = dk_acc[u];
#pragma unroll
            for (int qi = 0; qi < kFlashBq; ++qi) {
                if (qi < q_rows) {
                    const float dsv = ds[qi][kj];
                    const float4 qv = reinterpret_cast<const float4*>(
                        q + base + (long long)(q0 + qi) * dh)[acc_d4[u]];
                    a.x += dsv * qv.x;
                    a.y += dsv * qv.y;
                    a.z += dsv * qv.z;
                    a.w += dsv * qv.w;
                }
            }
            dk_acc[u] = a;
        }
        // dq[q0+qi][d4] += sum_kj ds[qi][kj] * k[k0+kj][d4] (atomic
        // per component: every key block contributes to the same
        // query rows).
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int qi = acc_kj[u];  // slot row index = qi here
            if (qi >= q_rows) continue;
            float4 a = make_float4(0, 0, 0, 0);
#pragma unroll
            for (int kj = 0; kj < kFlashBkv; ++kj) {
                if (kj < k_rows) {
                    const float dsv = ds[qi][kj];
                    const float4 kv = reinterpret_cast<const float4*>(
                        k + base + (long long)(k0 + kj) * dh)[acc_d4[u]];
                    a.x += dsv * kv.x;
                    a.y += dsv * kv.y;
                    a.z += dsv * kv.z;
                    a.w += dsv * kv.w;
                }
            }
            float* dst = dq + base + (long long)(q0 + qi) * dh + acc_d4[u] * 4;
            if (a.x != 0.0f) atomicAdd(&dst[0], a.x);
            if (a.y != 0.0f) atomicAdd(&dst[1], a.y);
            if (a.z != 0.0f) atomicAdd(&dst[2], a.z);
            if (a.w != 0.0f) atomicAdd(&dst[3], a.w);
        }
        __syncthreads();
    }

#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int kj = acc_kj[u];
        if (kj < k_rows) {
            reinterpret_cast<float4*>(dk + base +
                                      (long long)(k0 + kj) * dh)[acc_d4[u]] =
                dk_acc[u];
            reinterpret_cast<float4*>(dv + base +
                                      (long long)(k0 + kj) * dh)[acc_d4[u]] =
                dv_acc[u];
        }
    }
}

}  // namespace

extern "C" int morel_flow_flash_attention_f32(
    const float* q, const float* k, const float* v, float* out, float* lse,
    int b, int h, int t, int dh, float scale, void* stream) {
    if (t == 0) return 0;
    dim3 grid((t + kFlashBq - 1) / kFlashBq, b * h);
    const bool vec = env_flag_once("MOREL_FLOW_FLASH_VEC", 1) != 0 &&
                     (dh & 3) == 0 && dh <= kFlashMaxDh && aligned16(q) &&
                     aligned16(k) && aligned16(v) && aligned16(out);
    if (vec) {
        flash_attention_vec_kernel<<<grid, kBlock, 0, (hipStream_t)stream>>>(
            q, k, v, out, lse, t, dh, scale);
    } else {
        flash_attention_scalar_kernel<<<grid, kBlock, 0,
                                        (hipStream_t)stream>>>(
            q, k, v, out, lse, t, dh, scale);
    }
    return (int)hipGetLastError();
}

extern "C" int morel_flow_flash_attention_backward_f32(
    const float* q, const float* k, const float* v, const float* out,
    const float* lse, const float* dout, float* dq, float* dk, float* dv,
    int b, int h, int t, int dh, float scale, void* stream) {
    if (t == 0) return 0;
    dim3 grid((t + kFlashBkv - 1) / kFlashBkv, b * h);
    const bool vec = env_flag_once("MOREL_FLOW_FLASH_VEC", 1) != 0 &&
                     (dh & 3) == 0 && dh <= kFlashMaxDh && aligned16(q) &&
                     aligned16(k) && aligned16(v) && aligned16(out) &&
                     aligned16(dout) && aligned16(dq) && aligned16(dk) &&
                     aligned16(dv);
    if (vec) {
        flash_attention_backward_vec_kernel<<<grid, kBlock, 0,
                                              (hipStream_t)stream>>>(
            q, k, v, out, lse, dout, dq, dk, dv, t, dh, scale);
    } else {
        flash_attention_backward_scalar_kernel<<<grid, kBlock, 0,
                                                 (hipStream_t)stream>>>(
            q, k, v, out, lse, dout, dq, dk, dv, t, dh, scale);
    }
    return (int)hipGetLastError();
}

// --- fused delta chunkwise (gated delta rule) ------------------------------
// One block per (b,h), 256 threads, state S[dh][dh] resident in LDS
// across chunks; per chunk the gram matrix, triangular solve, readout
// and state update are fused in-kernel (no gram/ratio/L intermediates
// in HBM, one launch per layer instead of ~15 launches per chunk).
//
// Math (identical to model.py _gdn_memory with qscale=1 and to the
// composed Rust path delta_chunk_prepare + batched GEMMs + triangular
// solve; u = normalize(k), logd = cumsum(log(max(alpha,1e-6))),
// d = exp(logd), ratio_ij = exp(clamp(logd_i-logd_j, max=0)) for
// i>=j):
//   L_ij = gram_ij * ratio_ij * beta_j (i>j), A = 1.0001*I + L
//   rhs = v - d[:,None] * (u @ S);  e = A^{-1} rhs;  be = beta[:,None]*e
//   o = d[:,None] * (q @ S) + tril0((q u^T) * ratio) @ be
//   S <- d_last * S + u^T @ (be * (d_last/d)[:,None])
// Numerics: the 1.0001 diagonal shrinks e by ~1e-4 relative (same as
// composed/model.py — kept for equivalence, not "fixed"). For decayaf
// alpha in (0.9, 0.999) logd strictly decreases, so ratio <= 1 and the
// clamp is inactive; d_last/d_i = exp(logd_last-logd_i) <= 1 likewise.
// Outside that alpha range the clamp bounds ratio at 1 exactly as
// model.py, and the backward zeroes the clamped ratio derivative.
//
// Backward (hand-derived adjoints, CPU-reference gradchecked in
// src/models.rs tests): reverse chunk loop, recomputes gram/ratio/P
// from k/alpha, reads saved e and per-chunk state snapshots, carries
// dS in registers between chunks. dbeta atomicAdds over heads
// (caller zero-initializes); dq/dk/dv/dalpha are fully written.

namespace {

constexpr int kDeltaChunkMax = 128;
constexpr int kDeltaDhMax = 64;
// LDS state stride (pad 1: column reads S[a][d] hit distinct banks).
constexpr int kDeltaSStride = kDeltaDhMax + 1;

__device__ __forceinline__ float delta_u_elem(const float* k_row, float knorm,
                                              int d) {
    return k_row[d] / fmaxf(knorm, 1e-12f);
}

// Row dot product. VEC=1 (MOREL_FLOW_DELTA_VEC, default on when
// dh % 4 == 0 and the row pointers are 16B-aligned — host-checked):
// float4 loads with 4 partial sums instead of dh scalar loads on
// one FMA chain. The gram/q.u dots are the delta kernels' inner
// loop (fwd: ~len^2/2 gram + len^2/2 q.u dots per chunk, computed
// by only i+1 of 256 threads in row i of the forward substitution;
// bwd: len^2 dots in phases 2/3/7), so load width and FMA-chain
// splitting matter more than occupancy here. Summation order
// differs from scalar; values agree to f32 rounding.
template <int VEC>
__device__ __forceinline__ float delta_dot(const float* a, const float* b,
                                           int dh) {
    if (VEC) {
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int d = 0; d < dh / 4; ++d) {
            const float4 x = a4[d];
            const float4 y = b4[d];
            s0 += x.x * y.x;
            s1 += x.y * y.y;
            s2 += x.z * y.z;
            s3 += x.w * y.w;
        }
        return (s0 + s2) + (s1 + s3);
    }
    float dot = 0.0f;
    for (int d = 0; d < dh; ++d) dot += a[d] * b[d];
    return dot;
}

// gram_ij = u_i . u_j for chunk-local rows i, j.
template <int VEC>
__device__ __forceinline__ float delta_gram(const float* k_chunk,
                                            const float* knorm, int i, int j,
                                            int dh) {
    const float dot = delta_dot<VEC>(k_chunk + (long long)i * dh,
                                     k_chunk + (long long)j * dh, dh);
    return dot / (fmaxf(knorm[i], 1e-12f) * fmaxf(knorm[j], 1e-12f));
}

// q_i . u_j for chunk-local rows.
template <int VEC>
__device__ __forceinline__ float delta_q_u(const float* q_chunk,
                                           const float* k_chunk,
                                           const float* knorm, int i, int j,
                                           int dh) {
    const float dot = delta_dot<VEC>(q_chunk + (long long)i * dh,
                                     k_chunk + (long long)j * dh, dh);
    return dot / fmaxf(knorm[j], 1e-12f);
}

__device__ __forceinline__ float delta_ratio(const float* logd, int i,
                                             int j) {
    return expf(fminf(logd[i] - logd[j], 0.0f));
}

// Per-chunk gate preparation shared by forward/backward: knorm[i] =
// ||k_i||, logd/dval from alpha, beta_c from beta[b, start..].
// Caller must __syncthreads() after.
template <int VEC>
__device__ __forceinline__ void delta_chunk_gates(
    const float* k_chunk, const float* alpha_chunk, const float* beta_row,
    float* knorm, float* logd, float* dval, float* beta_c, int len, int dh,
    int tid) {
    if (tid < len) {
        const float* k_row = k_chunk + (long long)tid * dh;
        knorm[tid] = sqrtf(delta_dot<VEC>(k_row, k_row, dh));
        beta_c[tid] = beta_row[tid];
    }
    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < len; ++i) {
            acc += logf(fmaxf(alpha_chunk[i], 1e-6f));
            logd[i] = acc;
            dval[i] = expf(acc);
        }
    }
}

// E_GLOBAL=0 (default): e rows in LDS e_tile, exactly the original
// kernel. E_GLOBAL=1 (MOREL_FLOW_DELTA_CFG lean, see host entry):
// e rows live in the e_saved global buffer (must be non-null; the
// host entry falls back to E_GLOBAL=0 otherwise), dropping ~33K of
// LDS so 2 blocks/CU become LDS-legal. Same f32 values either way;
// the __syncthreads at each row end orders the global e writes
// before later rows / the state update read them.
template <int E_GLOBAL, int VEC>
__global__ void __launch_bounds__(kBlock) delta_chunkwise_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ beta,
    const float* __restrict__ alpha, float* __restrict__ out,
    float* __restrict__ e_saved, float* __restrict__ state_snap, int heads,
    int seq, int chunk, int dh) {
    const int bh = blockIdx.x;
    const int b = bh / heads;
    const int tid = threadIdx.x;  // 256
    const long long vec_base = (long long)bh * seq * dh;
    const long long gate_base = (long long)bh * seq;

    __shared__ float state[kDeltaDhMax * kDeltaSStride];
    // 1-element dummy in the lean instantiation (see E_GLOBAL note).
    __shared__ float e_tile[E_GLOBAL ? 1 : kDeltaChunkMax * kDeltaSStride];
    __shared__ float knorm[kDeltaChunkMax];
    __shared__ float logd[kDeltaChunkMax];
    __shared__ float dval[kDeltaChunkMax];
    __shared__ float beta_c[kDeltaChunkMax];
    __shared__ float lrow[kDeltaChunkMax];
    __shared__ float prow[kDeltaChunkMax];
    // Partial sums for the row solve: [4 quantities][4 groups][dh].
    __shared__ float part[4][4][kDeltaDhMax];

    for (int idx = tid; idx < dh * dh; idx += kBlock) {
        state[(idx / dh) * kDeltaSStride + (idx % dh)] = 0.0f;
    }
    __syncthreads();

    const int nchunk = (seq + chunk - 1) / chunk;
    for (int ci = 0; ci < nchunk; ++ci) {
        const int start = ci * chunk;
        const int len = (seq - start < chunk) ? (seq - start) : chunk;
        const float* q_c = q + vec_base + (long long)start * dh;
        const float* k_c = k + vec_base + (long long)start * dh;
        const float* v_c = v + vec_base + (long long)start * dh;
        float* o_c = out + vec_base + (long long)start * dh;
        float* e_chunk = E_GLOBAL
                             ? e_saved + vec_base + (long long)start * dh
                             : e_tile;
        const int e_stride = E_GLOBAL ? dh : kDeltaSStride;

        delta_chunk_gates<VEC>(k_c, alpha + gate_base + start,
                          beta + (long long)b * seq + start, knorm, logd,
                          dval, beta_c, len, dh, tid);
        if (state_snap != nullptr) {
            float* snap = state_snap +
                          ((long long)bh * nchunk + ci) * dh * dh;
            for (int idx = tid; idx < dh * dh; idx += kBlock) {
                snap[idx] =
                    state[(idx / dh) * kDeltaSStride + (idx % dh)];
            }
        }
        __syncthreads();

        // Forward substitution fused with readout, one row at a time:
        // e_i needs e_j (j<i), o_i needs be_j (j<=i).
        for (int i = 0; i < len; ++i) {
            for (int j = tid; j <= i; j += kBlock) {
                const float ratio = delta_ratio(logd, i, j);
                prow[j] = delta_q_u<VEC>(q_c, k_c, knorm, i, j, dh) * ratio;
                lrow[j] = (j < i) ? delta_gram<VEC>(k_c, knorm, i, j, dh) *
                                        ratio * beta_c[j]
                                  : 0.0f;
            }
            __syncthreads();
            // 256 threads = 4 groups x 64 value columns; each group
            // sums a quarter of the a (state) and j (solve) ranges.
            const int group = tid / kDeltaDhMax;
            const int dcol = tid % kDeltaDhMax;
            if (dcol < dh) {
                float us = 0.0f, qs = 0.0f, le = 0.0f, pb = 0.0f;
                const int a_begin = group * dh / 4;
                const int a_end = (group + 1) * dh / 4;
                for (int a = a_begin; a < a_end; ++a) {
                    const float s = state[a * kDeltaSStride + dcol];
                    us += delta_u_elem(k_c + (long long)i * dh, knorm[i], a) *
                          s;
                    qs += q_c[(long long)i * dh + a] * s;
                }
                for (int j = group; j < i; j += 4) {
                    const float e_j = e_chunk[j * e_stride + dcol];
                    le += lrow[j] * e_j;
                    pb += prow[j] * beta_c[j] * e_j;
                }
                part[0][group][dcol] = us;
                part[1][group][dcol] = qs;
                part[2][group][dcol] = le;
                part[3][group][dcol] = pb;
            }
            __syncthreads();
            if (tid < dh) {
                const float us = part[0][0][tid] + part[0][1][tid] +
                                 part[0][2][tid] + part[0][3][tid];
                const float qs = part[1][0][tid] + part[1][1][tid] +
                                 part[1][2][tid] + part[1][3][tid];
                const float le = part[2][0][tid] + part[2][1][tid] +
                                 part[2][2][tid] + part[2][3][tid];
                const float pb = part[3][0][tid] + part[3][1][tid] +
                                 part[3][2][tid] + part[3][3][tid];
                const float rhs = v_c[(long long)i * dh + tid] - dval[i] * us;
                const float e_i = (rhs - le) / 1.0001f;
                e_chunk[i * e_stride + tid] = e_i;
                o_c[(long long)i * dh + tid] =
                    dval[i] * qs + pb + prow[i] * beta_c[i] * e_i;
                if (e_saved != nullptr) {
                    e_saved[vec_base + (long long)(start + i) * dh + tid] =
                        e_i;
                }
            }
            __syncthreads();
        }

        // S <- d_last*S + u^T @ (be * (d_last/d)[:,None]).
        const float d_last = dval[len - 1];
        for (int idx = tid; idx < dh * dh; idx += kBlock) {
            const int a = idx / dh;
            const int d = idx % dh;
            float acc = d_last * state[a * kDeltaSStride + d];
            for (int i = 0; i < len; ++i) {
                acc += delta_u_elem(k_c + (long long)i * dh, knorm[i], a) *
                       (d_last / dval[i]) * beta_c[i] *
                       e_chunk[i * e_stride + d];
            }
            state[a * kDeltaSStride + d] = acc;
        }
        __syncthreads();
    }
}

// STATE_GLOBAL=0 (default): per-chunk state snapshot copied to LDS,
// exactly the original kernel. STATE_GLOBAL=1 (lean): state reads go
// straight to the snapshot in global memory (L2-resident at these
// sizes), dropping ~16.6K of LDS; dstate stays in LDS. Same f32
// values either way.
template <int STATE_GLOBAL, int VEC>
__global__ void __launch_bounds__(kBlock) delta_chunkwise_backward_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ beta,
    const float* __restrict__ alpha, const float* __restrict__ e_saved,
    const float* __restrict__ state_snap, const float* __restrict__ dout,
    float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ dv,
    float* __restrict__ dbeta, float* __restrict__ dalpha,
    float* __restrict__ workspace, int heads, int seq, int chunk, int dh) {
    (void)v;  // dv = drhs; v itself is not needed by the adjoints.
    const int bh = blockIdx.x;
    const int b = bh / heads;
    const int tid = threadIdx.x;  // 256
    const long long vec_base = (long long)bh * seq * dh;
    const long long gate_base = (long long)bh * seq;

    // Workspace layout per (b,h), chunk capacity C (see header):
    // dbe, drhs, du [C*dh each], dptilde, dratio, mmat [C*C each].
    float* ws = workspace + (long long)bh * (3 * chunk * dh + 3 * chunk * chunk + 2 * chunk);
    float* dbe = ws;
    float* drhs = ws + chunk * dh;
    float* du = ws + 2 * chunk * dh;
    float* dptilde = ws + 3 * chunk * dh;
    float* dratio = dptilde + chunk * chunk;
    float* mmat = dratio + chunk * chunk;

    // 1-element dummy in the lean instantiation (see above).
    __shared__ float state[STATE_GLOBAL ? 1 : kDeltaDhMax * kDeltaSStride];
    __shared__ float dstate[kDeltaDhMax * kDeltaSStride];
    __shared__ float knorm[kDeltaChunkMax];
    __shared__ float logd[kDeltaChunkMax];
    __shared__ float dval[kDeltaChunkMax];
    __shared__ float beta_c[kDeltaChunkMax];
    __shared__ float dd[kDeltaChunkMax];
    __shared__ float dbeta_head[kDeltaChunkMax];
    __shared__ float dw_arr[kDeltaChunkMax];
    __shared__ float lcol[kDeltaChunkMax];
    __shared__ float part[4][kDeltaDhMax];
    __shared__ float dd_last_s;

    // dS carry in registers: thread owns state elements tid + 256*t.
    float ds_reg[16] = {};
    const int nchunk = (seq + chunk - 1) / chunk;

    for (int ci = nchunk - 1; ci >= 0; --ci) {
        const int start = ci * chunk;
        const int len = (seq - start < chunk) ? (seq - start) : chunk;
        const float* q_c = q + vec_base + (long long)start * dh;
        const float* k_c = k + vec_base + (long long)start * dh;
        const float* e_c = e_saved + vec_base + (long long)start * dh;
        const float* do_c = dout + vec_base + (long long)start * dh;
        float* dq_c = dq + vec_base + (long long)start * dh;
        float* dk_c = dk + vec_base + (long long)start * dh;
        float* dv_c = dv + vec_base + (long long)start * dh;
        const float* snap =
            state_snap + ((long long)bh * nchunk + ci) * dh * dh;
        const float* state_ptr = STATE_GLOBAL ? snap : state;
        const int state_stride = STATE_GLOBAL ? dh : kDeltaSStride;

        delta_chunk_gates<VEC>(k_c, alpha + gate_base + start,
                          beta + (long long)b * seq + start, knorm, logd,
                          dval, beta_c, len, dh, tid);
        if (!STATE_GLOBAL) {
            for (int idx = tid; idx < dh * dh; idx += kBlock) {
                state[(idx / dh) * kDeltaSStride + (idx % dh)] = snap[idx];
            }
        }
        // Register dS -> LDS for cross-thread phases.
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int idx = tid + t * kBlock;
            if (idx < dh * dh) {
                dstate[(idx / dh) * kDeltaSStride + (idx % dh)] = ds_reg[t];
            }
        }
        __syncthreads();
        const float d_last = dval[len - 1];

        // Phase 1: state-update adjoints.
        // dbe[i][d] = w_i * (u_i @ dS)[d], w_i = d_last/d_i.
        for (int idx = tid; idx < len * dh; idx += kBlock) {
            const int i = idx / dh;
            const int d = idx % dh;
            float acc = 0.0f;
            for (int a = 0; a < dh; ++a) {
                acc += delta_u_elem(k_c + (long long)i * dh, knorm[i], a) *
                       dstate[a * kDeltaSStride + d];
            }
            dbe[idx] = (d_last / dval[i]) * acc;
        }
        // du[i][a] = w_i * beta_i * (e_i @ dS^T)[a].
        for (int idx = tid; idx < len * dh; idx += kBlock) {
            const int i = idx / dh;
            const int a = idx % dh;
            float acc = 0.0f;
            for (int d = 0; d < dh; ++d) {
                acc += e_c[(long long)i * dh + d] *
                       dstate[a * kDeltaSStride + d];
            }
            du[idx] = (d_last / dval[i]) * beta_c[i] * acc;
        }
        __syncthreads();
        // dw_i = be_i . (u_i @ dS); dd[i] from w_i = d_last/d_i.
        if (tid < len) {
            // dbe = w*(u@dS) and w>0, so (u@dS) = dbe/w.
            const float acc =
                beta_c[tid] *
                delta_dot<VEC>(e_c + (long long)tid * dh, dbe + tid * dh,
                               dh) *
                dval[tid] / d_last;
            dw_arr[tid] = acc;
            dd[tid] = -acc * d_last / (dval[tid] * dval[tid]);
        }
        // dd_last = sum(S*dS) + sum_i dw_i/d_i (block reduce).
        {
            float acc = 0.0f;
            for (int idx = tid; idx < dh * dh; idx += kBlock) {
                acc += state_ptr[(idx / dh) * state_stride + (idx % dh)] *
                       dstate[(idx / dh) * kDeltaSStride + (idx % dh)];
            }
            if (tid < len) acc += dw_arr[tid] / dval[tid];
            acc = block_reduce_sum(acc);
            if (tid == 0) dd_last_s = acc;
        }
        __syncthreads();

        // Phase 2: readout adjoints. P[t][i] = (q_t.u_i)*ratio_ti
        // (t>=i) into mmat, then dbe += P^T @ dout.
        for (int idx = tid; idx < len * len; idx += kBlock) {
            const int t = idx / len;
            const int i = idx % len;
            mmat[t * chunk + i] =
                (t >= i) ? delta_q_u<VEC>(q_c, k_c, knorm, t, i, dh) *
                               delta_ratio(logd, t, i)
                         : 0.0f;
        }
        __syncthreads();
        for (int idx = tid; idx < len * dh; idx += kBlock) {
            const int i = idx / dh;
            const int d = idx % dh;
            float acc = dbe[idx];
            for (int t = i; t < len; ++t) {
                acc += mmat[t * chunk + i] * do_c[(long long)t * dh + d];
            }
            dbe[idx] = acc;
        }
        // dq[i][d] = d_i * (dout_i @ S^T)[d] (accumulated further in
        // phase 3); dd[i] += dout_i . (q_i @ S).
        for (int idx = tid; idx < len * dh; idx += kBlock) {
            const int i = idx / dh;
            const int d = idx % dh;
            float acc = 0.0f;
            for (int a = 0; a < dh; ++a) {
                acc += do_c[(long long)i * dh + a] *
                       state_ptr[d * state_stride + a];
            }
            dq_c[idx] = dval[i] * acc;
        }
        if (tid < len) {
            float acc = 0.0f;
            for (int d = 0; d < dh; ++d) {
                float qs = 0.0f;
                for (int a = 0; a < dh; ++a) {
                    qs += q_c[(long long)tid * dh + a] *
                          state_ptr[a * state_stride + d];
                }
                acc += do_c[(long long)tid * dh + d] * qs;
            }
            dd[tid] += acc;
        }
        // dS carry, readout part: d_last*dS + sum_i d_i q_i (x) dout_i.
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int idx = tid + t * kBlock;
            if (idx < dh * dh) {
                const int a = idx / dh;
                const int d = idx % dh;
                float acc = d_last * dstate[a * kDeltaSStride + d];
                for (int i = 0; i < len; ++i) {
                    acc += dval[i] * q_c[(long long)i * dh + a] *
                           do_c[(long long)i * dh + d];
                }
                ds_reg[t] = acc;
            }
        }
        __syncthreads();

        // Phase 3: P adjoints. dptilde[t][i] = (dout_t.be_i)*ratio_ti,
        // dratio[t][i] = (dout_t.be_i)*(q_t.u_i) for t>=i, else 0.
        for (int idx = tid; idx < len * len; idx += kBlock) {
            const int t = idx / len;
            const int i = idx % len;
            float dpt = 0.0f, dr = 0.0f;
            if (t >= i) {
                const float dot =
                    beta_c[i] *
                    delta_dot<VEC>(do_c + (long long)t * dh,
                                   e_c + (long long)i * dh, dh);
                dpt = dot * delta_ratio(logd, t, i);
                dr = dot * delta_q_u<VEC>(q_c, k_c, knorm, t, i, dh);
            }
            dptilde[t * chunk + i] = dpt;
            dratio[t * chunk + i] = dr;
        }
        __syncthreads();
        // dq[i] += sum_j dptilde[i][j] u_j; du[j] += sum_i
        // dptilde[i][j] q_i.
        for (int idx = tid; idx < len * dh; idx += kBlock) {
            const int i = idx / dh;
            const int d = idx % dh;
            float acc = dq_c[idx];
            for (int j = 0; j <= i; ++j) {
                acc += dptilde[i * chunk + j] *
                       delta_u_elem(k_c + (long long)j * dh, knorm[j], d);
            }
            dq_c[idx] = acc;
        }
        for (int idx = tid; idx < len * dh; idx += kBlock) {
            const int j = idx / dh;
            const int a = idx % dh;
            float acc = du[idx];
            for (int i = j; i < len; ++i) {
                acc += dptilde[i * chunk + j] * q_c[(long long)i * dh + a];
            }
            du[idx] = acc;
        }
        __syncthreads();

        // Phase 4: be = beta*e adjoints; de into drhs buffer.
        if (tid < len) {
            dbeta_head[tid] = delta_dot<VEC>(
                e_c + (long long)tid * dh, dbe + tid * dh, dh);
        }
        for (int idx = tid; idx < len * dh; idx += kBlock) {
            drhs[idx] = beta_c[idx / dh] * dbe[idx];
        }
        __syncthreads();

        // Phase 5: back substitution drhs = A^{-T} de.
        for (int i = len - 1; i >= 0; --i) {
            for (int t = tid; t < len; t += kBlock) {
                lcol[t] = (t > i) ? delta_gram<VEC>(k_c, knorm, t, i, dh) *
                                        delta_ratio(logd, t, i) * beta_c[i]
                                  : 0.0f;
            }
            __syncthreads();
            const int group = tid / kDeltaDhMax;
            const int dcol = tid % kDeltaDhMax;
            if (dcol < dh) {
                float acc = 0.0f;
                for (int t = i + 1 + group; t < len; t += 4) {
                    acc += lcol[t] * drhs[t * dh + dcol];
                }
                part[group][dcol] = acc;
            }
            __syncthreads();
            if (tid < dh) {
                const float sub =
                    part[0][tid] + part[1][tid] + part[2][tid] + part[3][tid];
                drhs[i * dh + tid] = (drhs[i * dh + tid] - sub) / 1.0001f;
            }
            __syncthreads();
        }

        // Phase 6: rhs adjoints. dv = drhs; dd/du/dS corrections.
        for (int idx = tid; idx < len * dh; idx += kBlock) {
            dv_c[idx] = drhs[idx];
        }
        if (tid < len) {
            float acc = 0.0f;
            for (int d = 0; d < dh; ++d) {
                float us = 0.0f;
                for (int a = 0; a < dh; ++a) {
                    us += delta_u_elem(k_c + (long long)tid * dh, knorm[tid],
                                       a) *
                          state_ptr[a * state_stride + d];
                }
                acc += drhs[tid * dh + d] * us;
            }
            dd[tid] -= acc;
        }
        for (int idx = tid; idx < len * dh; idx += kBlock) {
            const int i = idx / dh;
            const int a = idx % dh;
            float acc = 0.0f;
            for (int d = 0; d < dh; ++d) {
                acc += drhs[i * dh + d] * state_ptr[a * state_stride + d];
            }
            du[idx] -= dval[i] * acc;
        }
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int idx = tid + t * kBlock;
            if (idx < dh * dh) {
                const int a = idx / dh;
                const int d = idx % dh;
                float acc = ds_reg[t];
                for (int i = 0; i < len; ++i) {
                    acc -= dval[i] *
                           delta_u_elem(k_c + (long long)i * dh, knorm[i], a) *
                           drhs[i * dh + d];
                }
                ds_reg[t] = acc;
            }
        }
        __syncthreads();

        // Phase 7: L adjoints. dL_ij = -drhs_i.e_j (i>j);
        // mmat[i][j] = dL*ratio_ij*beta_j (for du), dratio +=
        // dL*gram_ij*beta_j, dptilde reused as dbeta matrix
        // dL*gram_ij*ratio_ij.
        for (int idx = tid; idx < len * len; idx += kBlock) {
            const int i = idx / len;
            const int j = idx % len;
            float mm = 0.0f, dbm = 0.0f;
            if (i > j) {
                const float dot = delta_dot<VEC>(
                    drhs + i * dh, e_c + (long long)j * dh, dh);
                const float dl = -dot;
                const float gram = delta_gram<VEC>(k_c, knorm, i, j, dh);
                const float ratio = delta_ratio(logd, i, j);
                mm = dl * ratio * beta_c[j];
                dbm = dl * gram * ratio;
                dratio[i * chunk + j] += dl * gram * beta_c[j];
            }
            mmat[i * chunk + j] = mm;
            dptilde[i * chunk + j] = dbm;
        }
        __syncthreads();
        // du[i] += sum_j mmat[i][j] u_j + sum_t mmat[t][i] u_t.
        for (int idx = tid; idx < len * dh; idx += kBlock) {
            const int i = idx / dh;
            const int a = idx % dh;
            float acc = du[idx];
            for (int j = 0; j < i; ++j) {
                acc += mmat[i * chunk + j] *
                       delta_u_elem(k_c + (long long)j * dh, knorm[j], a);
            }
            for (int t = i + 1; t < len; ++t) {
                acc += mmat[t * chunk + i] *
                       delta_u_elem(k_c + (long long)t * dh, knorm[t], a);
            }
            du[idx] = acc;
        }
        if (tid < len) {
            float acc = dbeta_head[tid];
            for (int i = tid + 1; i < len; ++i) {
                acc += dptilde[i * chunk + tid];
            }
            dbeta_head[tid] = acc;
        }
        __syncthreads();

        // Phase 8: dlogd -> dalpha. dlogd[i] = dd[i]*d_i
        //   + sum_{j<=i} dratio[i][j]*ratio_ij*clamp_mask
        //   - sum_{t>=i} dratio[t][i]*ratio_ti*clamp_mask,
        // plus dd_last on the last row (d_last = exp(logd_last)).
        // dalpha[i] = (sum_{t>=i} dlogd[t]) / alpha_i (0 under the
        // 1e-6 clamp). dlogd stored back into dd[].
        if (tid < len) {
            float acc = dd[tid] * dval[tid];
            if (tid == len - 1) acc += dd_last_s * dval[tid];
            for (int j = 0; j <= tid; ++j) {
                if (logd[tid] - logd[j] < 0.0f) {
                    acc += dratio[tid * chunk + j] *
                           delta_ratio(logd, tid, j);
                }
            }
            for (int t = tid; t < len; ++t) {
                if (logd[t] - logd[tid] < 0.0f) {
                    acc -= dratio[t * chunk + tid] *
                           delta_ratio(logd, t, tid);
                }
            }
            dd[tid] = acc;
        }
        __syncthreads();
        if (tid < len) {
            float acc = 0.0f;
            for (int t = tid; t < len; ++t) acc += dd[t];
            const float a_gate = alpha[gate_base + start + tid];
            dalpha[gate_base + start + tid] =
                (a_gate > 1e-6f) ? acc / a_gate : 0.0f;
        }

        // Phase 9: dk from du through u = k / max(||k||, 1e-12).
        if (tid < len) {
            // du . u = (du . k) / max(||k||, 1e-12).
            dw_arr[tid] =
                delta_dot<VEC>(du + tid * dh, k_c + (long long)tid * dh,
                               dh) /
                fmaxf(knorm[tid], 1e-12f);  // reuse as du.u scratch
        }
        __syncthreads();
        for (int idx = tid; idx < len * dh; idx += kBlock) {
            const int i = idx / dh;
            const int d = idx % dh;
            const float u = delta_u_elem(k_c + (long long)i * dh, knorm[i], d);
            dk_c[idx] = (du[idx] - u * dw_arr[i]) / fmaxf(knorm[i], 1e-12f);
        }
        // Phase 10: dbeta accumulates over heads.
        if (tid < len) {
            atomicAdd(&dbeta[(long long)b * seq + start + tid],
                      dbeta_head[tid]);
        }
        __syncthreads();
    }
}

}  // namespace

// MOREL_FLOW_DELTA_CFG, parsed once per process (mirrors
// src/gemm_select.rs::parse_delta_cfg_env — keep the strings in
// lockstep): unset/"0"/"default" = LDS-resident kernels (original
// behaviour), "1"/"lean" = lean fwd+bwd, "2"/"lean-fwd",
// "3"/"lean-bwd". Unknown values warn once and use default. The
// benign race on first concurrent calls writes the same value.
static int delta_cfg_env() {
    static int cfg = -1;
    if (cfg >= 0) return cfg;
    cfg = 0;
    const char* v = getenv("MOREL_FLOW_DELTA_CFG");
    if (v == nullptr || v[0] == '\0' || strcmp(v, "0") == 0 ||
        strcmp(v, "default") == 0) {
        cfg = 0;
    } else if (strcmp(v, "1") == 0 || strcmp(v, "lean") == 0) {
        cfg = 1;
    } else if (strcmp(v, "2") == 0 || strcmp(v, "lean-fwd") == 0) {
        cfg = 2;
    } else if (strcmp(v, "3") == 0 || strcmp(v, "lean-bwd") == 0) {
        cfg = 3;
    } else {
        fprintf(stderr,
                "MoreLFlow: unknown MOREL_FLOW_DELTA_CFG '%s' (expected "
                "default, lean, lean-fwd or lean-bwd); using default\n",
                v);
        cfg = 0;
    }
    return cfg;
}

extern "C" int morel_flow_delta_chunkwise_f32(
    const float* q, const float* k, const float* v, const float* beta,
    const float* alpha, float* out, float* e_saved, float* state_snap,
    int batch, int heads, int seq, int chunk, int dh, void* stream) {
    if (batch * heads == 0 || seq == 0) return 0;
    const int cfg = delta_cfg_env();
    const bool lean = (cfg == 1 || cfg == 2) && e_saved != nullptr;
    // float4 dots need dh % 4 == 0 and 16B-aligned q/k bases (rows
    // are dh-strided, so every row stays aligned).
    const bool vec = env_flag_once("MOREL_FLOW_DELTA_VEC", 1) != 0 &&
                     (dh & 3) == 0 && aligned16(q) && aligned16(k);
    if (lean && vec) {
        delta_chunkwise_kernel<1, 1><<<batch * heads, kBlock, 0,
                                       (hipStream_t)stream>>>(
            q, k, v, beta, alpha, out, e_saved, state_snap, heads, seq,
            chunk, dh);
    } else if (lean) {
        delta_chunkwise_kernel<1, 0><<<batch * heads, kBlock, 0,
                                       (hipStream_t)stream>>>(
            q, k, v, beta, alpha, out, e_saved, state_snap, heads, seq,
            chunk, dh);
    } else if (vec) {
        // Default or lean-bwd-only: LDS-resident e_tile.
        delta_chunkwise_kernel<0, 1><<<batch * heads, kBlock, 0,
                                       (hipStream_t)stream>>>(
            q, k, v, beta, alpha, out, e_saved, state_snap, heads, seq,
            chunk, dh);
    } else {
        delta_chunkwise_kernel<0, 0><<<batch * heads, kBlock, 0,
                                       (hipStream_t)stream>>>(
            q, k, v, beta, alpha, out, e_saved, state_snap, heads, seq,
            chunk, dh);
    }
    return (int)hipGetLastError();
}

extern "C" int morel_flow_delta_chunkwise_backward_f32(
    const float* q, const float* k, const float* v, const float* beta,
    const float* alpha, const float* e_saved, const float* state_snap,
    const float* dout, float* dq, float* dk, float* dv, float* dbeta,
    float* dalpha, float* workspace, int batch, int heads, int seq, int chunk,
    int dh, void* stream) {
    if (batch * heads == 0 || seq == 0) return 0;
    const int cfg = delta_cfg_env();
    const bool lean = (cfg == 1 || cfg == 3);
    // (chunk even keeps every per-(b,h) workspace slice 16B-aligned:
    // stride 3*chunk*dh + 3*chunk^2 + 2*chunk floats.)
    const bool vec = env_flag_once("MOREL_FLOW_DELTA_VEC", 1) != 0 &&
                     (dh & 3) == 0 && (chunk & 1) == 0 && aligned16(q) &&
                     aligned16(k) && aligned16(e_saved) &&
                     aligned16(dout) && aligned16(workspace);
    if (lean && vec) {
        delta_chunkwise_backward_kernel<1, 1>
            <<<batch * heads, kBlock, 0, (hipStream_t)stream>>>(
                q, k, v, beta, alpha, e_saved, state_snap, dout, dq, dk, dv,
                dbeta, dalpha, workspace, heads, seq, chunk, dh);
    } else if (lean) {
        delta_chunkwise_backward_kernel<1, 0>
            <<<batch * heads, kBlock, 0, (hipStream_t)stream>>>(
                q, k, v, beta, alpha, e_saved, state_snap, dout, dq, dk, dv,
                dbeta, dalpha, workspace, heads, seq, chunk, dh);
    } else if (vec) {
        delta_chunkwise_backward_kernel<0, 1>
            <<<batch * heads, kBlock, 0, (hipStream_t)stream>>>(
                q, k, v, beta, alpha, e_saved, state_snap, dout, dq, dk, dv,
                dbeta, dalpha, workspace, heads, seq, chunk, dh);
    } else {
        delta_chunkwise_backward_kernel<0, 0>
            <<<batch * heads, kBlock, 0, (hipStream_t)stream>>>(
                q, k, v, beta, alpha, e_saved, state_snap, dout, dq, dk, dv,
                dbeta, dalpha, workspace, heads, seq, chunk, dh);
    }
    return (int)hipGetLastError();
}
