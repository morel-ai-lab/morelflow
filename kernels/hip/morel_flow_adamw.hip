// MoreLFlow fused AdamW kernel: one launch updates param / exp_avg /
// exp_avg_sq from grad, f32, hand-written HIP. Semantics are exactly
// src/optim.rs::AdamW::step; the CPU oracle is src/adamw_ref.rs and its
// known values live in tests/adamw_ref.rs. See morel_flow_adamw.h for
// the full contract (host precomputes bias corrections from the 1-based
// step count; grad-less params must not be passed at all).
//
// Layout: grid-stride loop, float4-vectorized main body when all four
// pointers are 16-byte aligned (hipMalloc buffers always are; the check
// keeps sliced/offset buffers correct via the scalar path), scalar tail
// for n % 4. No LDS, no cross-thread communication: each element is
// independent, so the only correctness risks are formula drift from
// optim.rs (guarded by the reference tests) and tail/alignment handling.
//
// NOTE: compiled with real hipcc (gfx1100), not yet run on a GPU.
// On hardware, compare against
// adamw_ref on n = 1, 3, 4, 5, 1023, 1<<20 with a tolerance (FMA
// contraction makes bit-exact CPU equality unlikely; ~1e-6 relative is
// the expected scale for one step).
//
// MOREL_FLOW_HOST_STUB: syntax-check mode for machines without hipcc
// (launches become plain calls). Never define it for a real build.

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "morel_flow_adamw.h"

namespace {

#ifdef MOREL_FLOW_HOST_STUB
#define MF_ADAMW_LAUNCH(kernel, grid, block, stream, ...) kernel(__VA_ARGS__)
#else
#define MF_ADAMW_LAUNCH(kernel, grid, block, stream, ...) \
    kernel<<<grid, block, 0, (hipStream_t)(stream)>>>(__VA_ARGS__)
#endif

constexpr int kBlockThreads = 256;
// Grid-stride cap: enough blocks to saturate any current ROCm device
// without launching a block per 256 elements for a 290M-param model.
constexpr long long kMaxBlocks = 65535;

// One element of AdamW, formula-identical to optim.rs / adamw_ref.rs.
// m and v are read-modify-write through references.
__device__ __forceinline__ float adamw_element(float p, float g, float& m,
                                               float& v, float lr,
                                               float beta1, float beta2,
                                               float eps, float weight_decay,
                                               float bias_correction1,
                                               float bias_correction2) {
    // Decoupled weight decay first, conditional exactly as in optim.rs
    // (with wd == 0 the term is 0 anyway, but keep the branch so NaN
    // params behave identically to the CPU reference).
    if (weight_decay != 0.0f) {
        p -= lr * weight_decay * p;
    }
    m = beta1 * m + (1.0f - beta1) * g;
    v = beta2 * v + (1.0f - beta2) * g * g;
    const float m_hat = m / bias_correction1;
    const float v_hat = v / bias_correction2;
    // eps outside the square root (PyTorch AdamW).
    p -= lr * m_hat / (sqrtf(v_hat) + eps);
    return p;
}

__global__ void adamw_f32_kernel(float* __restrict__ param,
                                 const float* __restrict__ grad,
                                 float* __restrict__ exp_avg,
                                 float* __restrict__ exp_avg_sq, long long n,
                                 float lr, float beta1, float beta2, float eps,
                                 float weight_decay, float bias_correction1,
                                 float bias_correction2) {
    const long long tid =
        (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;

    const bool aligned =
        (((uintptr_t)param | (uintptr_t)grad | (uintptr_t)exp_avg |
          (uintptr_t)exp_avg_sq) &
         15u) == 0;

    if (aligned && n >= 4) {
        float4* param4 = reinterpret_cast<float4*>(param);
        const float4* grad4 = reinterpret_cast<const float4*>(grad);
        float4* avg4 = reinterpret_cast<float4*>(exp_avg);
        float4* avg_sq4 = reinterpret_cast<float4*>(exp_avg_sq);
        const long long n4 = n / 4;
        for (long long i = tid; i < n4; i += stride) {
            float4 p = param4[i];
            const float4 g = grad4[i];
            float4 m = avg4[i];
            float4 v = avg_sq4[i];
            p.x = adamw_element(p.x, g.x, m.x, v.x, lr, beta1, beta2, eps,
                                weight_decay, bias_correction1,
                                bias_correction2);
            p.y = adamw_element(p.y, g.y, m.y, v.y, lr, beta1, beta2, eps,
                                weight_decay, bias_correction1,
                                bias_correction2);
            p.z = adamw_element(p.z, g.z, m.z, v.z, lr, beta1, beta2, eps,
                                weight_decay, bias_correction1,
                                bias_correction2);
            p.w = adamw_element(p.w, g.w, m.w, v.w, lr, beta1, beta2, eps,
                                weight_decay, bias_correction1,
                                bias_correction2);
            param4[i] = p;
            avg4[i] = m;
            avg_sq4[i] = v;
        }
        // Scalar tail: elements [n4*4, n).
        const long long tail = n - n4 * 4;
        for (long long j = tid; j < tail; j += stride) {
            const long long i = n4 * 4 + j;
            param[i] = adamw_element(param[i], grad[i], exp_avg[i],
                                     exp_avg_sq[i], lr, beta1, beta2, eps,
                                     weight_decay, bias_correction1,
                                     bias_correction2);
        }
    } else {
        for (long long i = tid; i < n; i += stride) {
            param[i] = adamw_element(param[i], grad[i], exp_avg[i],
                                     exp_avg_sq[i], lr, beta1, beta2, eps,
                                     weight_decay, bias_correction1,
                                     bias_correction2);
        }
    }
}

}  // namespace

extern "C" int morel_flow_adamw_f32(float* param, const float* grad,
                                    float* exp_avg, float* exp_avg_sq,
                                    long long n, float lr, float beta1,
                                    float beta2, float eps, float weight_decay,
                                    float bias_correction1,
                                    float bias_correction2, void* stream) {
    if (n < 0) return MOREL_FLOW_ADAMW_ERR_INVALID_ARG;
    if (n == 0) return 0;
    if (param == nullptr || grad == nullptr || exp_avg == nullptr ||
        exp_avg_sq == nullptr) {
        return MOREL_FLOW_ADAMW_ERR_INVALID_ARG;
    }
    // Mirror optim.rs asserts, as loud errors instead of panics.
    if (!(lr >= 0.0f) || !(beta1 >= 0.0f && beta1 < 1.0f) ||
        !(beta2 >= 0.0f && beta2 < 1.0f) || !(eps >= 0.0f) ||
        !(weight_decay >= 0.0f) ||
        !(bias_correction1 > 0.0f && bias_correction1 <= 1.0f) ||
        !(bias_correction2 > 0.0f && bias_correction2 <= 1.0f)) {
        return MOREL_FLOW_ADAMW_ERR_INVALID_ARG;
    }

    // Blocks for the float4 body (the scalar path is grid-stride too, so
    // the same grid covers it; n >= 1 here).
    long long blocks = (n / 4 + kBlockThreads - 1) / kBlockThreads;
    if (blocks < 1) blocks = 1;
    if (blocks > kMaxBlocks) blocks = kMaxBlocks;
    MF_ADAMW_LAUNCH(adamw_f32_kernel, (int)blocks, kBlockThreads, stream,
                    param, grad, exp_avg, exp_avg_sq, n, lr, beta1, beta2,
                    eps, weight_decay, bias_correction1, bias_correction2);
    return (int)hipGetLastError();
}

// ---- packed multi-tensor optimizer kernels -------------------------------
//
// One launch over all parameters (see morel_flow_adamw.h). Threads
// grid-stride over the flattened element total in 4-element chunks
// and binary-search their descriptor by offset once per chunk
// (ndesc ~201 at decayaf scale, so ~8 comparisons against
// L2-resident descriptors per 4 elements instead of per element).
// A chunk fully inside one descriptor, 4-aligned within it, with
// 16B-aligned descriptor pointers takes the float4 body; boundary
// or misaligned chunks fall back to scalar per-element processing
// (each element re-searches its descriptor, so chunks crossing a
// tensor boundary stay correct). Chunk classification mirrors
// src/gemm_select.rs::packed_chunk_is_vec4 (unit-tested there).
// MOREL_FLOW_OPT_VEC=0 forces the original scalar loop for A/B;
// default is vectorized (identical elementwise math either way).
// NOTE: compiled with hipcc, not yet run on a GPU; verify against
// adamw_ref / CPU packed reference on hardware
// (examples/rocm_train_step.rs --check covers the optimizer step
// end to end, including odd descriptor sizes).

namespace {

// Index of the descriptor containing flattened position `pos`
// (descriptors sorted by offset, covering [0, total) contiguously;
// the Rust side builds and validates that plan).
template <typename Desc>
__device__ __forceinline__ int packed_find(const Desc* descs, int ndesc,
                                           long long pos) {
    int lo = 0, hi = ndesc - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (descs[mid].offset <= pos) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

// Whether the 4-element chunk at `pos` lies inside descriptor `d`
// and is 4-aligned within it (pointer alignment is checked by the
// caller, which knows which pointers the op touches).
template <typename Desc>
__device__ __forceinline__ bool packed_chunk_vec4(const Desc& d,
                                                  long long pos) {
    const long long i = pos - d.offset;
    return i >= 0 && i + 4 <= d.n && (i & 3) == 0;
}

__device__ __forceinline__ bool packed_aligned16(const void* p) {
    return ((uintptr_t)p & 15u) == 0;
}

__global__ void __launch_bounds__(kBlockThreads)
    packed_add_kernel(const MorelPackedAddDesc* descs, int ndesc,
                      long long total, int vec) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    if (!vec) {
        for (long long pos = tid; pos < total; pos += stride) {
            const MorelPackedAddDesc& d = descs[packed_find(descs, ndesc, pos)];
            const long long i = pos - d.offset;
            d.dst[i] += d.src[i];
        }
        return;
    }
    const long long nchunks = (total + 3) / 4;
    for (long long chunk = tid; chunk < nchunks; chunk += stride) {
        const long long pos = chunk * 4;
        const MorelPackedAddDesc& d = descs[packed_find(descs, ndesc, pos)];
        if (packed_chunk_vec4(d, pos) && packed_aligned16(d.dst) &&
            packed_aligned16(d.src)) {
            const long long i4 = (pos - d.offset) / 4;
            float4 v = reinterpret_cast<float4*>(d.dst)[i4];
            const float4 s = reinterpret_cast<const float4*>(d.src)[i4];
            v.x += s.x;
            v.y += s.y;
            v.z += s.z;
            v.w += s.w;
            reinterpret_cast<float4*>(d.dst)[i4] = v;
        } else {
            const long long end = pos + 4 < total ? pos + 4 : total;
            for (long long p = pos; p < end; ++p) {
                const MorelPackedAddDesc& dd =
                    descs[packed_find(descs, ndesc, p)];
                dd.dst[p - dd.offset] += dd.src[p - dd.offset];
            }
        }
    }
}

__global__ void __launch_bounds__(kBlockThreads)
    adamw_packed_kernel(const MorelPackedAdamwDesc* descs, int ndesc,
                        long long total, float lr, float beta1, float beta2,
                        float eps, float bias_correction1,
                        float bias_correction2, int vec) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    if (!vec) {
        for (long long pos = tid; pos < total; pos += stride) {
            const MorelPackedAdamwDesc& d =
                descs[packed_find(descs, ndesc, pos)];
            const long long i = pos - d.offset;
            d.param[i] = adamw_element(d.param[i], d.grad[i], d.exp_avg[i],
                                       d.exp_avg_sq[i], lr, beta1, beta2, eps,
                                       d.weight_decay, bias_correction1,
                                       bias_correction2);
        }
        return;
    }
    const long long nchunks = (total + 3) / 4;
    for (long long chunk = tid; chunk < nchunks; chunk += stride) {
        const long long pos = chunk * 4;
        const MorelPackedAdamwDesc& d = descs[packed_find(descs, ndesc, pos)];
        if (packed_chunk_vec4(d, pos) && packed_aligned16(d.param) &&
            packed_aligned16(d.grad) && packed_aligned16(d.exp_avg) &&
            packed_aligned16(d.exp_avg_sq)) {
            const long long i4 = (pos - d.offset) / 4;
            float4 p = reinterpret_cast<float4*>(d.param)[i4];
            const float4 g = reinterpret_cast<const float4*>(d.grad)[i4];
            float4 mm = reinterpret_cast<float4*>(d.exp_avg)[i4];
            float4 vv = reinterpret_cast<float4*>(d.exp_avg_sq)[i4];
            const float wd = d.weight_decay;
            p.x = adamw_element(p.x, g.x, mm.x, vv.x, lr, beta1, beta2, eps,
                                wd, bias_correction1, bias_correction2);
            p.y = adamw_element(p.y, g.y, mm.y, vv.y, lr, beta1, beta2, eps,
                                wd, bias_correction1, bias_correction2);
            p.z = adamw_element(p.z, g.z, mm.z, vv.z, lr, beta1, beta2, eps,
                                wd, bias_correction1, bias_correction2);
            p.w = adamw_element(p.w, g.w, mm.w, vv.w, lr, beta1, beta2, eps,
                                wd, bias_correction1, bias_correction2);
            reinterpret_cast<float4*>(d.param)[i4] = p;
            reinterpret_cast<float4*>(d.exp_avg)[i4] = mm;
            reinterpret_cast<float4*>(d.exp_avg_sq)[i4] = vv;
        } else {
            const long long end = pos + 4 < total ? pos + 4 : total;
            for (long long pp = pos; pp < end; ++pp) {
                const MorelPackedAdamwDesc& dd =
                    descs[packed_find(descs, ndesc, pp)];
                const long long i = pp - dd.offset;
                dd.param[i] = adamw_element(
                    dd.param[i], dd.grad[i], dd.exp_avg[i],
                    dd.exp_avg_sq[i], lr, beta1, beta2, eps, dd.weight_decay,
                    bias_correction1, bias_correction2);
            }
        }
    }
}

__global__ void __launch_bounds__(kBlockThreads)
    grad_norm_packed_kernel(const MorelPackedGradDesc* descs, int ndesc,
                            long long total, float* partials, int vec) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    double acc = 0.0;
    if (!vec) {
        for (long long pos = tid; pos < total; pos += stride) {
            const MorelPackedGradDesc& d =
                descs[packed_find(descs, ndesc, pos)];
            const float g = d.grad[pos - d.offset];
            acc += (double)g * (double)g;
        }
    } else {
        const long long nchunks = (total + 3) / 4;
        for (long long chunk = tid; chunk < nchunks; chunk += stride) {
            const long long pos = chunk * 4;
            const MorelPackedGradDesc& d =
                descs[packed_find(descs, ndesc, pos)];
            if (packed_chunk_vec4(d, pos) && packed_aligned16(d.grad)) {
                const float4 g = reinterpret_cast<const float4*>(d.grad)[
                    (pos - d.offset) / 4];
                acc += (double)g.x * g.x + (double)g.y * g.y +
                       (double)g.z * g.z + (double)g.w * g.w;
            } else {
                const long long end = pos + 4 < total ? pos + 4 : total;
                for (long long p = pos; p < end; ++p) {
                    const MorelPackedGradDesc& dd =
                        descs[packed_find(descs, ndesc, p)];
                    const float g = dd.grad[p - dd.offset];
                    acc += (double)g * (double)g;
                }
            }
        }
    }
    // Block reduce (shared memory tree; block size is kBlockThreads).
    __shared__ double shared[kBlockThreads];
    shared[threadIdx.x] = acc;
    __syncthreads();
    for (int s = kBlockThreads / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) shared[threadIdx.x] += shared[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) partials[blockIdx.x] = (float)shared[0];
}

__global__ void __launch_bounds__(kBlockThreads)
    grad_norm_reduce_packed_kernel(const float* partials, int n,
                                   float* total_sq) {
    __shared__ double shared[kBlockThreads];
    double acc = 0.0;
    for (int i = (int)threadIdx.x; i < n; i += kBlockThreads) {
        acc += (double)partials[i];
    }
    shared[threadIdx.x] = acc;
    __syncthreads();
    for (int s = kBlockThreads / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) shared[threadIdx.x] += shared[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) total_sq[0] = (float)shared[0];
}

__global__ void __launch_bounds__(kBlockThreads)
    grad_scale_packed_kernel(const MorelPackedGradDesc* descs, int ndesc,
                             long long total, const float* total_sq,
                             float max_norm, int vec) {
    const float norm = sqrtf(total_sq[0]);
    const float coef = max_norm / (norm + 1e-6f);
    if (coef >= 1.0f) return;
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    if (!vec) {
        for (long long pos = tid; pos < total; pos += stride) {
            const MorelPackedGradDesc& d =
                descs[packed_find(descs, ndesc, pos)];
            d.grad[pos - d.offset] *= coef;
        }
        return;
    }
    const long long nchunks = (total + 3) / 4;
    for (long long chunk = tid; chunk < nchunks; chunk += stride) {
        const long long pos = chunk * 4;
        const MorelPackedGradDesc& d = descs[packed_find(descs, ndesc, pos)];
        if (packed_chunk_vec4(d, pos) && packed_aligned16(d.grad)) {
            const long long i4 = (pos - d.offset) / 4;
            float4 v = reinterpret_cast<float4*>(d.grad)[i4];
            v.x *= coef;
            v.y *= coef;
            v.z *= coef;
            v.w *= coef;
            reinterpret_cast<float4*>(d.grad)[i4] = v;
        } else {
            const long long end = pos + 4 < total ? pos + 4 : total;
            for (long long p = pos; p < end; ++p) {
                const MorelPackedGradDesc& dd =
                    descs[packed_find(descs, ndesc, p)];
                dd.grad[p - dd.offset] *= coef;
            }
        }
    }
}

// MOREL_FLOW_OPT_VEC, parsed once per process: unset/"1" =
// float4 chunk path (default), "0" = original scalar loop.
int opt_vec_env() {
    static int vec = -1;
    if (vec >= 0) return vec;
    vec = 1;
    const char* v = getenv("MOREL_FLOW_OPT_VEC");
    if (v == nullptr || v[0] == '\0' || strcmp(v, "1") == 0) {
        vec = 1;
    } else if (strcmp(v, "0") == 0) {
        vec = 0;
    } else {
        fprintf(stderr,
                "MoreLFlow: unknown MOREL_FLOW_OPT_VEC '%s' (expected "
                "0 or 1); using 1\n",
                v);
        vec = 1;
    }
    return vec;
}

int packed_blocks(long long total) {
    long long blocks = (total + kBlockThreads - 1) / kBlockThreads;
    if (blocks < 1) blocks = 1;
    if (blocks > kMaxBlocks) blocks = kMaxBlocks;
    return (int)blocks;
}

bool packed_args_ok(const void* descs, int ndesc, long long total) {
    return descs != nullptr && ndesc > 0 && total > 0;
}

}  // namespace

extern "C" int morel_flow_packed_add_f32(const MorelPackedAddDesc* descs,
                                         int ndesc, long long total,
                                         void* stream) {
    if (!packed_args_ok(descs, ndesc, total)) {
        return MOREL_FLOW_ADAMW_ERR_INVALID_ARG;
    }
    MF_ADAMW_LAUNCH(packed_add_kernel, packed_blocks(total), kBlockThreads,
                    stream, descs, ndesc, total, opt_vec_env());
    return (int)hipGetLastError();
}

extern "C" int morel_flow_adamw_packed_f32(
    const MorelPackedAdamwDesc* descs, int ndesc, long long total, float lr,
    float beta1, float beta2, float eps, float bias_correction1,
    float bias_correction2, void* stream) {
    if (!packed_args_ok(descs, ndesc, total)) {
        return MOREL_FLOW_ADAMW_ERR_INVALID_ARG;
    }
    if (!(lr >= 0.0f) || !(beta1 >= 0.0f && beta1 < 1.0f) ||
        !(beta2 >= 0.0f && beta2 < 1.0f) || !(eps >= 0.0f) ||
        !(bias_correction1 > 0.0f && bias_correction1 <= 1.0f) ||
        !(bias_correction2 > 0.0f && bias_correction2 <= 1.0f)) {
        return MOREL_FLOW_ADAMW_ERR_INVALID_ARG;
    }
    MF_ADAMW_LAUNCH(adamw_packed_kernel, packed_blocks(total), kBlockThreads,
                    stream, descs, ndesc, total, lr, beta1, beta2, eps,
                    bias_correction1, bias_correction2, opt_vec_env());
    return (int)hipGetLastError();
}

extern "C" int morel_flow_grad_norm_packed_f32(
    const MorelPackedGradDesc* descs, int ndesc, long long total,
    float* partials, int nblocks, void* stream) {
    if (!packed_args_ok(descs, ndesc, total) || partials == nullptr ||
        nblocks <= 0) {
        return MOREL_FLOW_ADAMW_ERR_INVALID_ARG;
    }
    MF_ADAMW_LAUNCH(grad_norm_packed_kernel, nblocks, kBlockThreads, stream,
                    descs, ndesc, total, partials, opt_vec_env());
    return (int)hipGetLastError();
}

extern "C" int morel_flow_grad_norm_reduce_packed_f32(const float* partials,
                                                      int n, float* total_sq,
                                                      void* stream) {
    if (partials == nullptr || total_sq == nullptr || n <= 0) {
        return MOREL_FLOW_ADAMW_ERR_INVALID_ARG;
    }
    MF_ADAMW_LAUNCH(grad_norm_reduce_packed_kernel, 1, kBlockThreads, stream,
                    partials, n, total_sq);
    return (int)hipGetLastError();
}

extern "C" int morel_flow_grad_scale_packed_f32(
    const MorelPackedGradDesc* descs, int ndesc, long long total,
    const float* total_sq, float max_norm, void* stream) {
    if (!packed_args_ok(descs, ndesc, total) || total_sq == nullptr ||
        !(max_norm > 0.0f)) {
        return MOREL_FLOW_ADAMW_ERR_INVALID_ARG;
    }
    MF_ADAMW_LAUNCH(grad_scale_packed_kernel, packed_blocks(total),
                    kBlockThreads, stream, descs, ndesc, total, total_sq,
                    max_norm, opt_vec_env());
    return (int)hipGetLastError();
}
