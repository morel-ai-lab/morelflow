"""PyTorch-ROCm baseline for MoreLFlow comparisons.

Two modes (protocol: docs/BENCHMARK.md):

1. Operator mode (default, unchanged shapes vs examples/rocm_bench.rs):
       python benchmarks/pytorch_rocm_baseline.py [--mode ops]
   Warmup >= 25, timed >= 100, median, end-to-end synchronized timing
   (launch overhead included). Native PyTorch spellings, no compile.

2. Training-throughput mode (the 30k tok/s target baseline):
       python benchmarks/pytorch_rocm_baseline.py --mode train
       python benchmarks/pytorch_rocm_baseline.py --mode train --compile
   decayaf MoreLFlash imported from morel-bakeoff/model.py (path via
   --model-dir or $MOREL_BAKEOFF_DIR; import failure is a hard error,
   never a fake run). Defaults align with bakeoff43/44.sh seq2048 arm:
   arch=delta2-hybrid2-decayaf heads=16 seq=2048 micro_batch=8 accum=16
   (262144 tok/step), bf16 autocast, fused AdamW, grad-clip 1.0.
   Eager by default; --compile compiles per-block exactly like
   train.py --compile (full-model compile hangs on ROCm per train.py).
   Data is synthetic tokens pre-generated on GPU and reused: this
   excludes host data loading / H2D copies that train.py pays, so it
   is an upper bound on the real pipeline, not a replacement for it.
   Steady-state timing excludes warmup (and compile) steps; the timed
   region includes forward + backward + grad-clip + optimizer step.
   Segment times (forward/backward/optimizer) come from separate
   steps with synchronization at phase boundaries -- indicative only,
   since the extra syncs perturb pipelining; tok/s comes from the
   uninterrupted timed steps.
"""

import argparse
import json
import os
import statistics
import sys
import time

torch = None  # lazy: --help / py_compile must work without torch/GPU
F = None

WARMUP = 25
ITERS = 100


def bench(fn, name):
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(ITERS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e6)
    print(f"{name:52s} median {statistics.median(samples):9.2f} us")


def ops_main():
    assert torch.cuda.is_available(), "ROCm PyTorch GPU not visible"
    print("device:", torch.cuda.get_device_name(0))
    print("torch:", torch.__version__, "hip:", torch.version.hip)

    for rows, cols in [(1, 1024), (32, 1024), (512, 1024), (512, 4096)]:
        x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        residual = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        weight = torch.randn(cols, device="cuda", dtype=torch.float32)

        def separate_add_rms_norm():
            r = residual + x
            return F.rms_norm(r, (cols,), weight, 1e-6)

        bench(separate_add_rms_norm,
              f"torch add+rms_norm f32 (2 kernels) {rows}x{cols}")

        gate = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        up = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        bench(lambda: F.silu(gate) * up,
              f"torch silu*up f32 (2 kernels) {rows}x{cols}")
        bench(lambda: F.softmax(x, dim=-1),
              f"torch softmax f32 {rows}x{cols}")

        # bf16 counterparts (MoreLFlow: fused, f32 accumulation).
        xb = x.to(torch.bfloat16)
        residualb = residual.to(torch.bfloat16)
        weightb = weight.to(torch.bfloat16)
        gateb = gate.to(torch.bfloat16)
        upb = up.to(torch.bfloat16)

        def separate_add_rms_norm_bf16():
            r = residualb + xb
            return F.rms_norm(r, (cols,), weightb, 1e-6)

        bench(separate_add_rms_norm_bf16,
              f"torch add+rms_norm bf16 (2 kernels) {rows}x{cols}")
        bench(lambda: F.silu(gateb) * upb,
              f"torch silu*up bf16 (2 kernels) {rows}x{cols}")

    # GEMM, Linear layout out = a @ W^T. Note: torch bf16 matmul writes
    # bf16 out; MoreLFlow gemm_bf16 writes f32 out (f32 accumulation),
    # so the bf16 row is not byte-identical work -- label says so.
    for m, n, k in [(32, 4096, 1024), (512, 1024, 1024)]:
        a = torch.randn(m, k, device="cuda", dtype=torch.float32)
        w = torch.randn(n, k, device="cuda", dtype=torch.float32)
        bench(lambda: F.linear(a, w),
              f"torch gemm f32 m={m} n={n} k={k} trans_b")
        ab = a.to(torch.bfloat16)
        wb = w.to(torch.bfloat16)
        bench(lambda: F.linear(ab, wb),
              f"torch gemm bf16->bf16 m={m} n={n} k={k} trans_b")

    # Embedding.
    table = torch.randn(32000, 1024, device="cuda", dtype=torch.float32)
    ids = torch.randint(0, 32000, (512,), device="cuda")
    bench(lambda: F.embedding(ids, table),
          "torch embedding vocab=32000 dim=1024 rows=512")

    # RoPE, even/odd pairing as in model.py TransformerBlock.
    # MoreLFlow applies it in place on [B*T*H, dh]; torch version builds
    # a new tensor (empty_like + strided writes), cos/sin precomputed.
    B, T, H, dh = 2, 512, 8, 64
    x = torch.randn(B, H, T, dh, device="cuda", dtype=torch.float32)
    pos = torch.arange(T, device="cuda").float()
    freqs = 1.0 / 10000 ** (torch.arange(0, dh, 2, device="cuda").float() / dh)
    ang = torch.outer(pos, freqs)
    cos, sin = ang.cos(), ang.sin()

    def rope():
        t1, t2 = x[..., 0::2], x[..., 1::2]
        out = torch.empty_like(x)
        out[..., 0::2] = t1 * cos - t2 * sin
        out[..., 1::2] = t1 * sin + t2 * cos
        return out

    bench(rope, "torch rope B=2 T=512 H=8 dh=64")

    # Elementwise + permute materialization.
    a = torch.randn(512, 4096, device="cuda", dtype=torch.float32)
    b = torch.randn(512, 4096, device="cuda", dtype=torch.float32)
    bench(lambda: a + b, "torch add n=512x4096")
    bench(lambda: torch.tanh(a), "torch tanh n=512x4096")
    bench(lambda: a.t().contiguous(),
          "torch permute_copy transpose 512x4096")

    # Causal attention via SDPA (flash/mem-efficient backend on ROCm).
    B, H, T, dh = 2, 8, 512, 64
    q = torch.randn(B, H, T, dh, device="cuda", dtype=torch.float32)
    k = torch.randn(B, H, T, dh, device="cuda", dtype=torch.float32)
    v = torch.randn(B, H, T, dh, device="cuda", dtype=torch.float32)
    bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True),
          "torch attention_causal SDPA B=2 H=8 T=512 dh=64")

    # Delta-rule recurrence: no native torch op, so the baseline is the
    # straightforward batched-over-(B,H) Python loop over T -- this is
    # what a fused kernel has to beat, launch overhead and all.
    # u=normalize(k); e=v-alpha*(S^T u); S=alpha*S+beta*u e^T; o=S^T q.
    B, H, T, dh = 2, 8, 128, 64
    q = torch.randn(B, H, T, dh, device="cuda", dtype=torch.float32)
    k = torch.randn(B, H, T, dh, device="cuda", dtype=torch.float32)
    v = torch.randn(B, H, T, dh, device="cuda", dtype=torch.float32)
    alpha = torch.rand(B, H, T, device="cuda", dtype=torch.float32) * 0.499 + 0.5
    beta = torch.rand(B, H, T, device="cuda", dtype=torch.float32)

    def delta_recurrent():
        u = F.normalize(k, dim=-1)
        s = torch.zeros(B, H, dh, dh, device="cuda", dtype=torch.float32)
        outs = []
        for step in range(T):
            a_t = alpha[:, :, step].view(B, H, 1, 1)
            b_t = beta[:, :, step].view(B, H, 1)
            u_t = u[:, :, step]                       # [B,H,dh]
            e = v[:, :, step] - a_t.squeeze(-1) * torch.einsum(
                "bhi,bhij->bhj", u_t, s)
            s = a_t * s + b_t.unsqueeze(-1) * u_t.unsqueeze(-1) * e.unsqueeze(-2)
            outs.append(torch.einsum("bhi,bhij->bhj", q[:, :, step], s))
        return torch.stack(outs, dim=2)

    bench(delta_recurrent, "torch delta_recurrent (py loop) B=2 H=8 T=128 dh=64")

    # Single delta step, bh=16 heads (decode path).
    bh, dh = 16, 64
    q1 = torch.randn(bh, dh, device="cuda", dtype=torch.float32)
    k1 = torch.randn(bh, dh, device="cuda", dtype=torch.float32)
    v1 = torch.randn(bh, dh, device="cuda", dtype=torch.float32)
    s1 = torch.randn(bh, dh, dh, device="cuda", dtype=torch.float32)

    def delta_step():
        u = F.normalize(k1, dim=-1)
        e = v1 - 0.99 * torch.einsum("bi,bij->bj", u, s1)
        s = 0.99 * s1 + 0.5 * u.unsqueeze(-1) * e.unsqueeze(-2)
        return torch.einsum("bi,bij->bj", q1, s)

    bench(delta_step, "torch delta_step bh=16 dh=64")


def _load_bakeoff_model(model_dir):
    """Import Config/LM from morel-bakeoff/model.py or fail loudly."""
    candidates = []
    if model_dir:
        candidates.append(model_dir)
    if os.environ.get("MOREL_BAKEOFF_DIR"):
        candidates.append(os.environ["MOREL_BAKEOFF_DIR"])
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.normpath(os.path.join(here, "..", "..", "morel-bakeoff")))
    candidates.append(os.path.expanduser("~/workspace/morel-bakeoff"))
    for cand in candidates:
        if os.path.isfile(os.path.join(cand, "model.py")):
            sys.path.insert(0, cand)
            try:
                from model import Config, LM
            except Exception as exc:  # import exists but is broken
                raise SystemExit(f"ERROR: found {cand}/model.py but import failed: {exc!r}")
            return Config, LM, cand
    raise SystemExit(
        "ERROR: morel-bakeoff/model.py not found (looked in: "
        + ", ".join(candidates)
        + "). Pass --model-dir <dir containing model.py> or set "
          "$MOREL_BAKEOFF_DIR. Refusing to fake a training run.")


def train_main(args):
    assert torch.cuda.is_available(), "ROCm PyTorch GPU not visible"
    Config, LM, model_dir = _load_bakeoff_model(args.model_dir)
    device = "cuda"
    torch.manual_seed(args.seed)
    cfg = Config(arch=args.arch, seq_len=args.seq, heads=args.heads,
                 chunk=args.chunk)
    model = LM(cfg).to(device)
    nparam = model.num_params()
    raw_model = model
    if args.compile:
        # Per-block compile, mirroring train.py --compile.
        for i, b in enumerate(model.blocks):
            model.blocks[i] = torch.compile(b)
    decay = [p for n, p in raw_model.named_parameters() if p.ndim >= 2]
    nodecay = [p for n, p in raw_model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": nodecay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
    tokens_per_step = args.micro_batch * args.accum * args.seq
    # Synthetic tokens resident on GPU, reused every step (see header).
    gen = torch.Generator(device=device).manual_seed(args.seed)
    batches = [(torch.randint(0, cfg.vocab, (args.micro_batch, args.seq),
                               generator=gen, device=device),
                torch.randint(0, cfg.vocab, (args.micro_batch, args.seq),
                               generator=gen, device=device))
               for _ in range(args.accum)]
    print("device:", torch.cuda.get_device_name(0))
    print("torch:", torch.__version__, "hip:", torch.version.hip)
    print(f"model_dir={model_dir} arch={args.arch} params={nparam} "
          f"heads={args.heads} seq={args.seq} micro_batch={args.micro_batch} "
          f"accum={args.accum} chunk={args.chunk} compile={args.compile} "
          f"tokens_per_step={tokens_per_step} data=synthetic-gpu-resident")

    def step(segmented=False):
        """One optimizer step; returns (fwd_s, bwd_s, opt_s) if segmented."""
        opt.zero_grad(set_to_none=True)
        if segmented:
            # Per-microbatch phase timing (sync at each boundary);
            # never retain all accum graphs at once (memory).
            fwd = bwd = 0.0
            for x, y in batches:
                torch.cuda.synchronize(); t = time.perf_counter()
                with torch.autocast(device, dtype=torch.bfloat16):
                    _, loss = model(x, y)
                torch.cuda.synchronize(); fwd += time.perf_counter() - t
                t = time.perf_counter()
                (loss / args.accum).backward()
                torch.cuda.synchronize(); bwd += time.perf_counter() - t
            t = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize()
            return (fwd, bwd, time.perf_counter() - t)
        for x, y in batches:
            with torch.autocast(device, dtype=torch.bfloat16):
                _, loss = model(x, y)
            (loss / args.accum).backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        return None

    model.train()
    for _ in range(args.warmup_steps):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.timed_steps):
        step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tok_s = tokens_per_step * args.timed_steps / dt
    segs = [step(segmented=True) for _ in range(args.segment_steps)]
    seg_med = [statistics.median(s[i] for s in segs) * 1e3 for i in range(3)]
    result = {
        "mode": "train", "arch": args.arch, "params": nparam,
        "heads": args.heads, "seq": args.seq,
        "micro_batch": args.micro_batch, "accum": args.accum,
        "chunk": args.chunk, "compile": bool(args.compile),
        "precision": "bf16-autocast(f32 params/grads/adam)",
        "data": "synthetic-gpu-resident",
        "tokens_per_step": tokens_per_step,
        "warmup_steps": args.warmup_steps, "timed_steps": args.timed_steps,
        "tok_per_s": round(tok_s),
        "ms_per_step": round(dt / args.timed_steps * 1e3, 1),
        "segment_ms_median_sync_boundaries": {
            "forward": round(seg_med[0], 1), "backward": round(seg_med[1], 1),
            "clip+optimizer": round(seg_med[2], 1)},
        "flops_per_token_6N": 6 * nparam,
        "effective_tflops_6N": round(6 * nparam * tok_s / 1e12, 1),
    }
    print(f"tok/s {tok_s:,.0f}  ms/step {result['ms_per_step']}  "
          f"fwd {seg_med[0]:.1f}ms bwd {seg_med[1]:.1f}ms "
          f"clip+opt {seg_med[2]:.1f}ms (segmented, sync boundaries)  "
          f"eff {result['effective_tflops_6N']} TFLOPS (6N)")
    print(json.dumps(result))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["ops", "train"], default="ops")
    ap.add_argument("--model-dir", default=None,
                    help="dir containing morel-bakeoff model.py")
    ap.add_argument("--arch", default="delta2-hybrid2-decayaf")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--compile", action="store_true",
                    help="train mode: per-block torch.compile (train.py style)")
    ap.add_argument("--warmup-steps", type=int, default=3,
                    help="train mode warmup optimizer steps (excluded; "
                         "use >=5 with --compile)")
    ap.add_argument("--timed-steps", type=int, default=10)
    ap.add_argument("--segment-steps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    global torch, F
    try:
        import torch as _torch
        import torch.nn.functional as _F
    except ImportError as exc:
        raise SystemExit(f"ERROR: PyTorch not importable ({exc}); "
                         "run this on the ROCm machine.")
    torch, F = _torch, _F
    if args.mode == "train":
        train_main(args)
    else:
        ops_main()


if __name__ == "__main__":
    main()
