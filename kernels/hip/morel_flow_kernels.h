// MoreLFlow hand-written HIP kernels: C ABI consumed by src/rocm.rs.
// All pointers are device pointers. `stream` is a hipStream_t (void*).
// Return value is hipError_t from the launch (0 = hipSuccess).
// bf16 buffers are passed as uint16_t* (raw bits, matching Rust Bf16);
// embedding ids are uint32_t. Shape validation happens in src/rocm.rs;
// kernels assume the documented preconditions (valid ids, dh limits).
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// --- f32 core (v0.1) -------------------------------------------------------

int morel_flow_rms_norm_f32(const float* x, const float* weight, float* out,
                            int rows, int cols, float eps, void* stream);

int morel_flow_fused_add_rms_norm_f32(const float* x, float* residual,
                                      const float* weight, float* out,
                                      int rows, int cols, float eps,
                                      void* stream);

int morel_flow_silu_mul_f32(const float* gate, const float* up, float* out,
                            long long n, void* stream);

int morel_flow_softmax_rows_f32(const float* x, float* out, int rows,
                                int cols, void* stream);

// --- bf16 (f32 accumulation, bf16 storage) ---------------------------------
// bf16 forwards write bf16; bf16 backwards (below, 30k path) take an
// f32 grad_out and write f32 grads — the autocast shape: master
// weights/grads stay f32, only activations/GEMM operands are bf16.

int morel_flow_rms_norm_bf16(const uint16_t* x, const uint16_t* weight,
                             uint16_t* out, int rows, int cols, float eps,
                             void* stream);

int morel_flow_fused_add_rms_norm_bf16(const uint16_t* x, uint16_t* residual,
                                       const uint16_t* weight, uint16_t* out,
                                       int rows, int cols, float eps,
                                       void* stream);

int morel_flow_silu_mul_bf16(const uint16_t* gate, const uint16_t* up,
                             uint16_t* out, long long n, void* stream);

// --- GEMM ------------------------------------------------------------------
// out[m,n] = sum_k a[m,k] * b[k,n]; with trans_b != 0, b is [n,k]
// (Linear weight layout, out = a @ b^T). bf16 inputs accumulate in f32
// and write f32 out.

int morel_flow_gemm_f32(const float* a, const float* b, float* out, int m,
                        int n, int k, int trans_b, void* stream);

int morel_flow_gemm_bf16(const uint16_t* a, const uint16_t* b, float* out,
                         int m, int n, int k, int trans_b, void* stream);

// --- embedding / RoPE ------------------------------------------------------
// embedding: out[r,:] = table[ids[r],:], table [vocab,dim] (vocab checked
// on host), ids must be valid. rope: in-place on [rows,head_dim] rows
// flattening [B,T,H]; position = pos_offset + (row/heads) % seq_len
// (seq_len == 1 means every row is at pos_offset, for decode).

int morel_flow_embedding_f32(const float* table, const uint32_t* ids,
                             float* out, int rows, int dim, void* stream);

int morel_flow_rope_f32(float* x, int rows, int heads, int seq_len,
                        int head_dim, int pos_offset, void* stream);

// --- elementwise / permute -------------------------------------------------

int morel_flow_add_f32(const float* a, const float* b, float* out,
                       long long n, void* stream);

int morel_flow_mul_f32(const float* a, const float* b, float* out,
                       long long n, void* stream);

int morel_flow_tanh_f32(const float* x, float* out, long long n,
                        void* stream);

int morel_flow_sigmoid_f32(const float* x, float* out, long long n,
                           void* stream);

// Strided copy, ndim <= 4: out is contiguous with shape (s0..s3 padded
// with 1s), source offset = sum(coord_d * t_d), strides in elements.
int morel_flow_permute_copy_f32(const float* x, float* out, long long total,
                                int ndim, int s0, int s1, int s2, int s3,
                                int t0, int t1, int t2, int t3, void* stream);

// --- attention / delta rule ------------------------------------------------
// attention: q/k/v/out [b,h,t,dh], causal, scores * scale, dh <= 256.
// delta: q/k/v/out [b,h,t,dh], alpha/beta [b,h,t], state [b,h,dh,dh]
// (nullable: null = zero initial state, no writeback), dh <= 64.
// Recurrence per step: u=normalize(k); e=v-alpha*(S^T u);
// S=alpha*S+beta*u e^T; o=S^T q (read-after-write).

int morel_flow_attention_causal_f32(const float* q, const float* k,
                                    const float* v, float* out, int b,
                                    int h, int t, int dh, float scale,
                                    void* stream);

int morel_flow_delta_recurrent_f32(const float* q, const float* k,
                                   const float* v, const float* alpha,
                                   const float* beta, float* out,
                                   float* state, int b, int h, int t,
                                   int dh, void* stream);

// --- persistent-buffer framework ops + backwards ---------------------------
// Added for the Tensor layer: tensors now hold persistent device
// allocations, so every framework op (forward AND backward) needs a
// device kernel; nothing round-trips through host staging any more.
// Generic shape descriptors cap ndim at 6 (MoreLFlash peaks at 5:
// the RoPE pair-swap reshape). Strides are in elements; a stride of 0
// means "broadcast this dim". All descriptors are passed by value.

#define MOREL_MAX_NDIM 6

// Elementwise binary op codes (broadcast_binary / its backward).
#define MOREL_BIN_ADD 0
#define MOREL_BIN_SUB 1
#define MOREL_BIN_MUL 2
#define MOREL_BIN_DIV 3

// Unary op codes (unary / unary_backward). `param`/`param2` carry the
// scalar operand where the op needs one (add_scalar value, clamp
// min/max, pow exponent); unused otherwise.
#define MOREL_UN_ADD_SCALAR 0
#define MOREL_UN_SUB_SCALAR 1
#define MOREL_UN_MUL_SCALAR 2
#define MOREL_UN_DIV_SCALAR 3
#define MOREL_UN_POW_SCALAR 4
#define MOREL_UN_NEG 5
#define MOREL_UN_ABS 6
#define MOREL_UN_TANH 7
#define MOREL_UN_SIGMOID 8
#define MOREL_UN_SILU 9
#define MOREL_UN_RELU 10
#define MOREL_UN_GELU 11
#define MOREL_UN_EXP 12
#define MOREL_UN_LOG 13
#define MOREL_UN_SQRT 14
#define MOREL_UN_RSQRT 15
#define MOREL_UN_CLAMP 16
#define MOREL_UN_BF16_ROUND 17
// y = param3 + param2 * sigmoid(x + param): fused gate transform
// (beta = scale*sigmoid(x+2), alpha = floor + coeff*sigmoid(x+5)).
#define MOREL_UN_SIGMOID_AFFINE 18

typedef struct {
    int ndim;
    int shape[MOREL_MAX_NDIM];      // output shape
    int a_strides[MOREL_MAX_NDIM];  // aligned to output dims, 0 = broadcast
    int b_strides[MOREL_MAX_NDIM];
} MorelBroadcastDesc;

// out[i] = a[i] `op` b[i] under broadcasting; desc describes the output.
int morel_flow_broadcast_binary_f32(const float* a, const float* b,
                                    float* out, long long total, int op,
                                    MorelBroadcastDesc desc, void* stream);

// Backward of broadcast_binary at the *broadcast* shape: writes
// da_full/db_full (output-shaped); the caller reduces each to its
// operand shape with morel_flow_reduce_to_shape_f32. Either output may
// be NULL if that side needs no gradient.
int morel_flow_broadcast_binary_backward_f32(
    const float* a, const float* b, const float* grad_out, float* da_full,
    float* db_full, long long total, int op, MorelBroadcastDesc desc,
    void* stream);

int morel_flow_unary_f32(const float* x, float* out, long long n, int op,
                         float param, float param2, float param3,
                         void* stream);

// dx = grad_out * dy/dx, given the forward input x and output y.
int morel_flow_unary_backward_f32(const float* x, const float* y,
                                  const float* grad_out, float* dx,
                                  long long n, int op, float param,
                                  float param2, float param3, void* stream);

typedef struct {
    int ndim;
    int shape[MOREL_MAX_NDIM];       // iteration (output) shape
    int src_strides[MOREL_MAX_NDIM]; // 0 = broadcast read
    int dst_strides[MOREL_MAX_NDIM]; // contiguous dst strides normally
    long long src_offset;
    long long dst_offset;
    float scale;
} MorelStridedCopyDesc;

// dst[dst_offset + sum(coord*dst_strides)] =
//     scale * src[src_offset + sum(coord*src_strides)]
// Covers permute/transpose materialization, narrow, cat (one call per
// piece into a zeroed dst), shift_lag, broadcast_to, and the backward
// of reductions (src stride 0 along the reduced dim, scale = 1/n).
int morel_flow_strided_copy_f32(const float* src, float* dst, long long total,
                                MorelStridedCopyDesc desc, void* stream);

typedef struct {
    int ndim;  // grad ndim (target aligned to these dims)
    int grad_shape[MOREL_MAX_NDIM];
    int target_shape[MOREL_MAX_NDIM];   // 1 where broadcast/missing
    int target_strides[MOREL_MAX_NDIM]; // in target storage; 0 if size-1
    long long target_numel;
} MorelReduceToDesc;

// Sum grad down to the target shape, undoing broadcasting (backward of
// every broadcast op). Deterministic: one thread per target element
// loops over its broadcast preimage; no atomics.
int morel_flow_reduce_to_shape_f32(const float* grad, float* out,
                                   MorelReduceToDesc desc, void* stream);

// Sum (mean != 0: divide by n) over the middle dim of an
// [outer, n, inner] view. Backward is a strided_copy broadcast.
int morel_flow_reduce_dim_f32(const float* x, float* out, long long outer,
                              int n, long long inner, int mean,
                              void* stream);

// Cumulative sum over the middle dim of [outer, n, inner];
// reverse != 0 computes the reverse cumsum (the backward).
int morel_flow_cumsum_f32(const float* x, float* out, long long outer, int n,
                          long long inner, int reverse, void* stream);

// Last-two-dims triangular mask over [batch, rows, cols]:
// mode 0 (forward): out = (j > i + diagonal) ? value : x;
// mode 1 (backward): out = (j > i + diagonal) ? 0 : x.
int morel_flow_tril_mask_f32(const float* x, float* out, long long batch,
                             int rows, int cols, int diagonal, float value,
                             int mode, void* stream);

// Batched triangular solve: A [batch, c, c] (lower != 0: lower
// triangular, else upper; trans_a != 0 reads A transposed), B/out
// [batch, c, d]. One thread per (batch, d-column), substitution loop
// over c. Diagonal must be non-zero (host cannot check device data;
// a zero diagonal produces inf/NaN, exactly like the CPU reference's
// division).
int morel_flow_triangular_solve_f32(const float* a, const float* b, float* out,
                                    int batch, int c, int d, int lower,
                                    int trans_a, void* stream);

// GEMM with trans_a and broadcast batch dims. Batch index decomposes
// over batch_shape[batch_ndim]; a_batch_strides/b_batch_strides are in
// elements (0 for a broadcast batch dim). out batch stride is m*n.
// batch (product of batch_shape) must fit gridDim.z (<= 65535).
typedef struct {
    int batch_ndim;
    int batch_shape[4];
    int a_batch_strides[4];
    int b_batch_strides[4];
} MorelGemmBatchDesc;

int morel_flow_gemm_f32_ex(const float* a, const float* b, float* out, int m,
                           int n, int k, int trans_a, int trans_b,
                           MorelGemmBatchDesc batch, void* stream);

// Tiled bf16 GEMM with trans_a and broadcast batch dims: the fallback
// for the matrix-core *_ex entry points (morel_flow_matrix.h) and the
// batched/trans_a bf16 path on archs without WMMA/MFMA.
int morel_flow_gemm_bf16_ex(const uint16_t* a, const uint16_t* b, float* out,
                            int m, int n, int k, int trans_a, int trans_b,
                            MorelGemmBatchDesc batch, void* stream);

// --- backward kernels --------------------------------------------------------

// RMSNorm backward: dx (block per row) and dweight (thread per column,
// deterministic loop over rows; no atomics). Either may be NULL.
// inv_rms_scratch holds `rows` floats and is required (non-NULL)
// whenever dweight is requested.
int morel_flow_rms_norm_backward_f32(const float* x, const float* weight,
                                     const float* grad_out, float* dx,
                                     float* dweight, float* inv_rms_scratch,
                                     int rows, int cols, float eps,
                                     void* stream);

// Fused-add-RMSNorm backward. `summed` is the post-add residual
// (residual + x) the forward normalized. ds is the RMSNorm dx for
// `summed`; both dx and dresidual equal ds. Any output may be NULL.
int morel_flow_fused_add_rms_norm_backward_f32(
    const float* summed, const float* weight, const float* grad_out,
    float* dx, float* dresidual, float* dweight, float* inv_rms_scratch,
    int rows, int cols, float eps, void* stream);

// silu_mul backward: dgate = g*up*silu'(gate), dup = g*silu(gate).
// Either output may be NULL.
int morel_flow_silu_mul_backward_f32(const float* gate, const float* up,
                                     const float* grad_out, float* dgate,
                                     float* dup, long long n, void* stream);

// Softmax backward given forward output y: dx = y * (g - sum(g*y)).
int morel_flow_softmax_backward_f32(const float* y, const float* grad_out,
                                    float* dx, int rows, int cols,
                                    void* stream);

// Log-softmax forward (row-wise) and backward given y = log_softmax(x):
// dx = g - exp(y) * sum(g).
int morel_flow_log_softmax_rows_f32(const float* x, float* out, int rows,
                                    int cols, void* stream);
int morel_flow_log_softmax_backward_f32(const float* y, const float* grad_out,
                                        float* dx, int rows, int cols,
                                        void* stream);

// L2-normalize rows: y = x / max(||x||, 1e-12); backward
// dx = (g - y*(g.y)) / max(||x||, 1e-12) (matches the CPU formula,
// including at the clamp).
int morel_flow_l2_normalize_rows_f32(const float* x, float* out, int rows,
                                     int cols, void* stream);
int morel_flow_l2_normalize_backward_f32(const float* x, const float* y,
                                         const float* grad_out, float* dx,
                                         int rows, int cols, void* stream);

// Embedding backward: dweight[ids[r],:] += grad_out[r,:] via atomicAdd.
// dweight must be zero-initialized by the caller. NOTE on determinism:
// repeated ids accumulate through atomics, so the summation order (and
// last-bit rounding) is nondeterministic run to run. That is the
// standard scatter-add tradeoff; the CPU reference sums in row order.
int morel_flow_embedding_backward_f32(const float* grad_out,
                                      const uint32_t* ids, float* dweight,
                                      int rows, int dim, void* stream);

// Cross-entropy forward: probs = softmax(logits) row-wise (saved for
// backward), row_loss[r] = logsumexp(logits[r]) - logits[r, target].
// The scalar mean loss is a reduce_dim over row_loss by the caller.
int morel_flow_cross_entropy_f32(const float* logits, const uint32_t* targets,
                                 float* probs, float* row_loss, int rows,
                                 int cols, void* stream);

// Cross-entropy backward: dlogits = (probs - one_hot(targets)) *
// grad_scalar[0] / rows. grad_scalar is a device pointer to the
// upstream scalar gradient (so the whole backward stays on device).
int morel_flow_cross_entropy_backward_f32(const float* probs,
                                          const uint32_t* targets,
                                          const float* grad_scalar,
                                          float* dlogits, int rows, int cols,
                                          void* stream);

// RoPE out of place with a sign: sign = +1 forward rotation,
// sign = -1 the inverse rotation (the backward). Layout/position
// rules identical to morel_flow_rope_f32.
int morel_flow_rope_f32_ex(const float* x, float* out, int rows, int heads,
                           int seq_len, int head_dim, int pos_offset,
                           int sign, void* stream);

// --- bf16 cast (autocast conversion points) --------------------------------
// Master weights/grads/optimizer state stay f32; activations and
// GEMM operands convert to bf16 storage at these points. See the
// bf16 strategy notes in src/tensor.rs.

int morel_flow_cast_f32_to_bf16(const float* x, uint16_t* out, long long n,
                                void* stream);
int morel_flow_cast_bf16_to_f32(const uint16_t* x, float* out, long long n,
                                void* stream);

// --- fused elementwise chains (30k tok/s path: fewer launches, no
// intermediate HBM round-trips; see src/functional.rs) ---------------------

// x [B,T,3*heads*dh] -> q,k,v [B,H,T,dh] with q/k tanh, v copy.
// Replaces 3 narrow copies + 2 tanh + 3 permute copies.
int morel_flow_qkv_tanh_split_heads_f32(const float* x, float* q, float* k,
                                        float* v, int batch, int seq,
                                        int heads, int dh, void* stream);
int morel_flow_qkv_tanh_split_heads_backward_f32(
    const float* dq, const float* dk, const float* dv, const float* q,
    const float* k, float* dx, int batch, int seq, int heads, int dh,
    void* stream);

// gu [rows, 2*hidden] -> silu(gate) * up [rows, hidden].
// Replaces 2 narrow copies + silu + mul.
int morel_flow_split_silu_mul_f32(const float* gu, float* out, int rows,
                                  int hidden, void* stream);
int morel_flow_split_silu_mul_backward_f32(const float* gu,
                                           const float* grad_out, float* dgu,
                                           int rows, int hidden,
                                           void* stream);

// out[b,t,i] = taps[0,i]*v[b,t,i] + taps[1,i]*v[b,t-1,i]
//            + taps[2,i]*v[b,t-2,i]  (zero pad). Replaces 2 shift
// copies + 3 broadcast muls + 2 adds.
int morel_flow_tap_conv_f32(const float* v, const float* taps, float* out,
                            int batch, int seq, int dim, void* stream);
// dv and/or dtaps may be NULL.
int morel_flow_tap_conv_backward_f32(const float* v, const float* taps,
                                     const float* grad_out, float* dv,
                                     float* dtaps, int batch, int seq,
                                     int dim, void* stream);

// RoPE on [B,H,T,dh] (head-major), even/odd pairs, freq
// 10000^(-2i/dh); sign=-1 is the backward (inverse rotation).
int morel_flow_rope_bhtd_f32(const float* x, float* out, int batch,
                             int heads, int seq, int dh, int pos_offset,
                             int sign, void* stream);

// Delta-rule chunk preparation, one kernel for the whole ratio/L
// construction: logd [B*H,C], gram [B*H,C,C], beta [B,C] ->
//   l_out[bh,i,j]    = (i>j ? gram*exp(logd_i-logd_j)*beta_j : 0)
//                      + (i==j ? 1.0001 : 0)
//   ratio_out[bh,i,j]= i>=j ? exp(logd_i-logd_j) : 0
// Replaces diff sub + 2 mask adds + 2 exp + 4 muls + eye add and
// their const-mask uploads (~11 launches -> 1).
int morel_flow_delta_chunk_prepare_f32(const float* logd, const float* gram,
                                       const float* beta, float* l_out,
                                       float* ratio_out, int batch,
                                       int heads, int chunk, void* stream);
// Any of dgram/dlogd/dbeta may be NULL.
int morel_flow_delta_chunk_prepare_backward_f32(
    const float* logd, const float* gram, const float* beta,
    const float* dl, const float* dratio, float* dgram, float* dlogd,
    float* dbeta, int batch, int heads, int chunk, void* stream);


// --- 30k tok/s path: bf16 backwards, fused CE, FlashAttention, fused
// delta chunkwise, grad clip ------------------------------------------------
// All hand-written, same rules as above. None of these has run on a GPU
// yet; examples/rocm_bench.rs carries the alignment checks for each.

// bf16 RMSNorm backward: x/weight bf16, grad_out/dx/dweight f32.
// Either output may be NULL; inv_rms_scratch (rows floats) is required
// when dweight is requested (same contract as the f32 backward).
int morel_flow_rms_norm_bf16_backward(const uint16_t* x,
                                      const uint16_t* weight,
                                      const float* grad_out, float* dx,
                                      float* dweight,
                                      float* inv_rms_scratch, int rows,
                                      int cols, float eps, void* stream);
// bf16 fused-add-RMSNorm backward: `summed` is the post-add bf16
// residual the forward normalized; dx and dresidual both equal the
// RMSNorm dx for `summed` (f32 out). Any output may be NULL.
int morel_flow_fused_add_rms_norm_bf16_backward(
    const uint16_t* summed, const uint16_t* weight, const float* grad_out,
    float* dx, float* dresidual, float* dweight, float* inv_rms_scratch,
    int rows, int cols, float eps, void* stream);
// bf16 silu_mul backward: gate/up bf16, grad_out/dgate/dup f32.
// Either output may be NULL.
int morel_flow_silu_mul_bf16_backward(const uint16_t* gate,
                                      const uint16_t* up,
                                      const float* grad_out, float* dgate,
                                      float* dup, long long n, void* stream);
// bf16 split SwiGLU: gu [rows, 2*hidden] bf16 -> silu(gate)*up bf16;
// backward takes f32 grad_out and writes f32 dgu [rows, 2*hidden].
int morel_flow_split_silu_mul_bf16(const uint16_t* gu, uint16_t* out,
                                   int rows, int hidden, void* stream);
int morel_flow_split_silu_mul_bf16_backward(const uint16_t* gu,
                                            const float* grad_out,
                                            float* dgu, int rows, int hidden,
                                            void* stream);

// Fused cross-entropy, online logsumexp, NO probs materialization:
// forward writes only lse[rows] (saved for backward) and
// row_loss[rows] = lse - logits[target]; backward recomputes
// softmax(logits) in blocks from logits+lse and writes
// dlogits = (softmax - one_hot) * grad_scalar[0] / rows (f32 out for
// both logits dtypes). Replaces the probs write+read round trip over
// the [rows, vocab] tensor (GB-scale at training shapes). The old
// probs-materializing pair above stays as the reference/fallback.
int morel_flow_cross_entropy_fused_f32(const float* logits,
                                       const uint32_t* targets, float* lse,
                                       float* row_loss, int rows, int cols,
                                       void* stream);
int morel_flow_cross_entropy_fused_backward_f32(
    const float* logits, const float* lse, const uint32_t* targets,
    const float* grad_scalar, float* dlogits, int rows, int cols,
    void* stream);
int morel_flow_cross_entropy_fused_bf16(const uint16_t* logits,
                                        const uint32_t* targets, float* lse,
                                        float* row_loss, int rows, int cols,
                                        void* stream);
int morel_flow_cross_entropy_fused_backward_bf16(
    const uint16_t* logits, const float* lse, const uint32_t* targets,
    const float* grad_scalar, float* dlogits, int rows, int cols,
    void* stream);

// FlashAttention-style blocked causal attention, f32, q/k/v/out
// [b,h,t,dh], dh <= 64. Forward: 32-query blocks, online softmax over
// 32-key blocks, scores/probs never materialize in HBM; writes
// lse[b*h*t] (logsumexp of scaled scores, saved for backward; may be
// NULL for inference-only). Backward: one block per (b,h,kv-block)
// recomputes probs from q/k/lse, accumulates dk/dv in LDS, and
// atomicAdds dq contributions (nondeterministic last-bit rounding,
// documented tradeoff; dk/dv are deterministic). out/lse are the
// forward outputs. This replaces the composed SDPA's [b,h,t,t]
// scores+probs HBM traffic in training.
int morel_flow_flash_attention_f32(const float* q, const float* k,
                                   const float* v, float* out, float* lse,
                                   int b, int h, int t, int dh, float scale,
                                   void* stream);
int morel_flow_flash_attention_backward_f32(
    const float* q, const float* k, const float* v, const float* out,
    const float* lse, const float* dout, float* dq, float* dk, float* dv,
    int b, int h, int t, int dh, float scale, void* stream);

// Complete fused delta chunkwise (gated delta rule, model.py
// _gdn_memory with qscale=1), one block per (b,h), state resident in
// LDS across chunks, gram/triangular-solve/readout/state-update fused
// in-kernel. q/k/v/out [b,h,t,dh] (dh <= 64), beta [b,t] (shared over
// heads), alpha [b,h,t], chunk <= 128, tail chunk allowed.
// Forward optionally saves e_saved [b,h,t,dh] and state_snap
// [b,h,nchunk,dh,dh] (state before each chunk) for the backward;
// either may be NULL (inference). Backward recomputes gram/ratio
// from k/alpha, needs e_saved+state_snap, writes dq/dk/dv [b,h,t,dh]
// and dalpha [b,h,t] fully, and atomicAdds dbeta [b,t] over heads
// (caller zero-initializes dbeta). workspace is per-(b,h) scratch of
// 3*chunk*dh + 3*chunk*chunk + 2*chunk floats, batch*heads copies.
// Equivalence/numerics: identical math to the composed path
// (delta_chunk_prepare + batched GEMMs + triangular solve) including
// the 1.0001 solve diagonal; ratio = exp(clamp(logd_i-logd_j, max=0))
// as in model.py (the clamp is inactive for decayaf alpha in
// (0.9, 0.999), where logd strictly decreases and ratio <= 1).
// Storage config via MOREL_FLOW_DELTA_CFG (read once per process;
// src/gemm_select.rs::DeltaCfg mirrors it): default = e_tile/state
// in LDS (~57K fwd / ~38K bwd, 1 block/CU); "lean" = e in e_saved
// global + state read from snapshot global (~24K / ~22K, 2+
// blocks/CU LDS-legal), "lean-fwd"/"lean-bwd" one direction only.
// Lean is exact-same f32 values, different storage; lean-fwd falls
// back to default when e_saved is NULL. Which is faster is a
// hardware measurement, not a claim.
int morel_flow_delta_chunkwise_f32(const float* q, const float* k,
                                   const float* v, const float* beta,
                                   const float* alpha, float* out,
                                   float* e_saved, float* state_snap,
                                   int batch, int heads, int seq, int chunk,
                                   int dh, void* stream);
int morel_flow_delta_chunkwise_backward_f32(
    const float* q, const float* k, const float* v, const float* beta,
    const float* alpha, const float* e_saved, const float* state_snap,
    const float* dout, float* dq, float* dk, float* dv, float* dbeta,
    float* dalpha, float* workspace, int batch, int heads, int seq,
    int chunk, int dh, void* stream);

// Grad clip (PyTorch clip_grad_norm_): per-buffer squared-norm
// partials (MOREL_GRAD_NORM_BLOCKS floats per buffer), a reduce to
// the total, and an in-place scale by
// min(1, max_norm / (sqrt(total_sq) + 1e-6)) computed on device from
// total_sq, so clipping never syncs unless the caller reads the norm.
#define MOREL_GRAD_NORM_BLOCKS 256
int morel_flow_grad_norm_sq_partials_f32(const float* grad, float* partials,
                                         long long n, void* stream);
int morel_flow_grad_norm_reduce_f32(const float* partials, float* total_sq,
                                    long long count, void* stream);
int morel_flow_grad_clip_scale_f32(float* grad, const float* total_sq,
                                   float max_norm, long long n, void* stream);

#ifdef __cplusplus
}
#endif
