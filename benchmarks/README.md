# benchmarks

PyTorch-ROCm 基线脚本（协议与 30k tok/s 硬目标口径见
`docs/BENCHMARK.md`；目标未达成、待实测）。

## 算子模式（默认）

```bash
python benchmarks/pytorch_rocm_baseline.py            # 等同 --mode ops
```

rms_norm / silu_mul / softmax / GEMM / embedding / RoPE /
attention / delta 等算子基线，shape 与 `examples/rocm_bench.rs`
对齐，预热 ≥25、计时 ≥100、报中位数，不开 compile。

## 训练吞吐模式（30k 目标对照）

```bash
# 主口径 eager：decayaf seq2048 micro_batch8 accum16（262,144 tok/step）
python benchmarks/pytorch_rocm_baseline.py --mode train
# compile 对照列（逐 block，与 morel-bakeoff/train.py --compile 一致）
python benchmarks/pytorch_rocm_baseline.py --mode train --compile --warmup-steps 5
# 次口径 seq4096
python benchmarks/pytorch_rocm_baseline.py --mode train --seq 4096 --micro-batch 4
```

- 模型从 morel-bakeoff 的 `model.py` 导入（decayaf 原版，
  不复刻）：路径 `--model-dir <dir>` 或 `$MOREL_BAKEOFF_DIR`，
  默认找 `../../morel-bakeoff` 与 `~/workspace/morel-bakeoff`；
  导入不到明确报错退出，绝不假跑。
- 精度与训练配置对齐 bakeoff：bf16 autocast（参数/梯度/Adam
  f32）、fused AdamW、grad-clip 1.0、heads 16、chunk 128。
- 数据为合成 token 预置 GPU 复用：不含真实管线的 memmap 采样
  与 H2D，是上界；与日志数字对比时注明。
- 稳态计时排除 warmup（compile 模式请加大 `--warmup-steps`），
  含 forward + backward + clip + optimizer；另输出分段耗时
  （分段步带同步边界，仅指示量级）与一行 JSON（tok/s、
  ms/step、6N 有效 TFLOPS 等），可直接贴进 BENCHMARK.md
  对照表。Rust 侧输出规格同见 BENCHMARK.md。
- 本地无 torch/GPU 时 `--help` 可用，真正运行会明确报错。

## MoreLFlow（Rust）侧对照

```bash
# 正确性先行：tiny 配置 ROCm vs CPU loss/grad/AdamW 步 PASS/FAIL
MOREL_FLOW_ARCH=gfx1100 cargo run --release --features rocm --example rocm_train_step -- --check
# 训练吞吐主口径（seq2048 mb8 accum16，bf16 Linear，合成 token，
# warmup 3 + timed 10 + 分段中位数，JSON 一行同 BENCHMARK.md 字段）
MOREL_FLOW_ARCH=gfx1100 cargo run --release --features rocm --example rocm_train_step -- --train
```

与 PyTorch 侧的已知口径差（JSON `notes` 里也写明）：合成 token
为 host 向量复用、ids/targets 每 micro_batch 上传（PyTorch 为
GPU 驻留）；grad clip 未实现，optimizer 段只有 AdamW（PyTorch
含 clip 1.0）。无 `rocm` feature 时 `--check` 只打印 CPU 参考
并明说 ROCm 未跑，`--train`（默认规模）直接报错退出，绝不
假跑。
