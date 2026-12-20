// MoreLFlow fused AdamW: one hand-written HIP kernel updating param,
// exp_avg and exp_avg_sq in place from grad, f32 throughout.
// No vendor library, same rule as morel_flow_kernels.hip.
//
// Semantics are exactly src/optim.rs::AdamW::step (PyTorch AdamW):
//   if weight_decay != 0: p -= lr * weight_decay * p   (decoupled, first)
//   m = beta1*m + (1-beta1)*g
//   v = beta2*v + (1-beta2)*g*g
//   p -= lr * (m/bias_correction1) / (sqrt(v/bias_correction2) + eps)
// eps is outside the square root. The host precomputes
// bias_correction{1,2} = 1 - beta{1,2}^step for the 1-based step count
// (src/adamw_ref.rs::bias_corrections) and passes them in, so the kernel
// never needs the step count and host/kernel cannot disagree about it.
//
// All pointers are device pointers to flat f32 arrays of length n.
// `stream` is a hipStream_t (void*). n == 0 is a no-op success.
// Parameters with no grad must not be passed at all (optim.rs skips them
// entirely, including weight decay); this kernel always applies decay.
//
// Return value: 0 on successful launch (hipSuccess), a hipError_t from
// the launch, or MOREL_FLOW_ADAMW_ERR_INVALID_ARG for null pointers /
// out-of-range hyperparameters (mirroring optim.rs asserts: lr >= 0,
// betas in [0,1), eps >= 0, weight_decay >= 0, bias corrections in
// (0,1]). A nonzero return means nothing was launched.
//
// Build wiring (build.rs): morel_flow_adamw.hip is compiled next to
// morel_flow_kernels.hip. No arch macro needed: this kernel is plain
// HIP and runs on any ROCm arch. Dispatch wiring:
// src/optim.rs::AdamW::step calls it (via src/rocm.rs::adamw_f32)
// when param/grad/moments are all device-resident.
//
// NOTE: compiled with real hipcc (gfx1100), not yet run on a GPU.
// Verify against
// src/adamw_ref.rs known values (tests/adamw_ref.rs) on hardware first;
// expect tiny f32 differences vs CPU from FMA contraction, not exact
// bit equality.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#define MOREL_FLOW_ADAMW_ERR_INVALID_ARG 10002

int morel_flow_adamw_f32(float* param, const float* grad, float* exp_avg,
                         float* exp_avg_sq, long long n, float lr,
                         float beta1, float beta2, float eps,
                         float weight_decay, float bias_correction1,
                         float bias_correction2, void* stream);

// ---- packed multi-tensor optimizer kernels (30k launch audit) ----
//
// One launch over many tensors instead of one launch per parameter
// (201 parameters at the decayaf config). Descriptors live in a
// device buffer the Rust side caches by content: parameter/moment/
// grad-slot addresses are stable across steps (grad accumulation is
// in-place into the slot), so steady state uploads nothing. Each
// descriptor carries its element offset in the flattened total; a
// thread binary-searches its descriptor. Layouts are repr(C)-
// identical to the Rust structs in src/rocm.rs — change both or
// neither.

typedef struct {
    float* dst;
    const float* src;
    long long n;
    long long offset;
} MorelPackedAddDesc;

typedef struct {
    float* param;
    const float* grad;
    float* exp_avg;
    float* exp_avg_sq;
    long long n;
    long long offset;
    float weight_decay;
    float _pad;
} MorelPackedAdamwDesc;

typedef struct {
    float* grad;
    long long n;
    long long offset;
} MorelPackedGradDesc;

/* dst[i] += src[i] for every descriptor (grad accumulation). */
int morel_flow_packed_add_f32(const MorelPackedAddDesc* descs, int ndesc,
                              long long total, void* stream);

/* AdamW over every descriptor, per-descriptor weight decay. */
int morel_flow_adamw_packed_f32(const MorelPackedAdamwDesc* descs, int ndesc,
                                long long total, float lr, float beta1,
                                float beta2, float eps,
                                float bias_correction1,
                                float bias_correction2, void* stream);

/* Per-block squared-norm partials over every descriptor's grad. */
int morel_flow_grad_norm_packed_f32(const MorelPackedGradDesc* descs,
                                    int ndesc, long long total,
                                    float* partials, int nblocks,
                                    void* stream);

/* Sum partials into total_sq[0] (single block). */
int morel_flow_grad_norm_reduce_packed_f32(const float* partials, int n,
                                           float* total_sq, void* stream);

/* grad *= min(1, max_norm / (sqrt(total_sq[0]) + 1e-6)) in place. */
int morel_flow_grad_scale_packed_f32(const MorelPackedGradDesc* descs,
                                     int ndesc, long long total,
                                     const float* total_sq, float max_norm,
                                     void* stream);

#ifdef __cplusplus
}
#endif
