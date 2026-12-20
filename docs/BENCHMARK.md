# Benchmark Protocol

"比原生 PyTorch-ROCm 快"只在以下协议下成立，数字必须可复现。

## 硬目标（2026-12-16 Simalth Wang 定版，未达成、待实测）

> **W7900D（gfx1100）上 decayaf MoreLFlash 训练 ≥ 30,000 tok/s。**

- 对照基线：PyTorch-ROCm **~18k tok/s**，即目标约为基线的 **1.67×**。
  但 18k 的确切口径有出入，见下「基线口径查证」——在今晚同配置复测
  之前，18k 只能写作「用户口述基线 + 日志旁证」，不得写成已复测的
  eager 数字。
- **目标未达成。** HIP 内核尚未在 GPU 编译运行，MoreLFlow 侧目前
  没有任何 tok/s 数字；30k 是验收线，不是成绩。

### 验收口径（主口径，30k 按此判定）

| 项 | 定版 |
|---|---|
| 硬件 | 单卡 Radeon PRO W7900D，gfx1100，ROCm（注明版本） |
| 模型 | decayaf：arch `delta2-hybrid2-decayaf`，heads 16，d 1024，20 层（10 层全因果 Transformer + 10 层 delta，hybrid2 每 2 层一层 Transformer），ffn 2816（SwiGLU），vocab 32768，chunk 128，tied embedding/head，290,743,296 参数 |
| 序列/批 | **seq 2048，micro_batch 8，accum 16**（262,144 tok/step，与 bakeoff43/44 的 seq2048 臂一致） |
| 精度 | bf16 混合精度：PyTorch 侧为 autocast bf16（参数/梯度/Adam 状态 f32）；MoreLFlow 侧目标为 bf16 计算 + f32 累加/主权重。两边数值口径差异必须在报告里注明 |
| 计时 | 稳态：排除 warmup、编译、模型/数据加载；**包含** forward + backward + grad-clip + optimizer step（单卡无梯度同步；若将来多卡另行标注）；数据等待单独标注（合成数据 vs 真实管线不可混报） |
| 报告 | tok/s（中位数或稳态均值并注明）、ms/step、fwd/bwd/optimizer 分段、有效 TFLOPS（6N 口径）、commit、ROCm/torch 版本、时钟/功耗若可得 |

次口径（单独报告，不与主口径混）：seq 4096，micro_batch 4，accum 16
（同为 262,144 tok/step，bakeoff43 的 seq4096 臂）。该口径 attention
FLOPs 翻倍（见反推），日志基线只有 ~14.6k，30k 在此口径下明显更难；
是否也要求 30k 待 Simalth Wang 确认，默认只报数字不设验收线。

### 基线口径查证（2026-12-16 读源码+日志）

- `morel-bakeoff/train.py` 默认：seq 2048、micro_batch 32、accum 4、
  heads 8、lr 6e-4、chunk 128；autocast bf16（`torch.autocast(...,
  dtype=torch.bfloat16)`，参数本身 f32）；`--compile` 为**逐 block**
  compile（注释：全模型 compile 在 ROCm 上 hang）；优化器 fused AdamW
  （betas 0.9/0.95，wd 0.1 仅 ndim≥2），grad-clip 1.0；tok/s 为
  log_every=10 步窗口均值，含数据加载（memmap 随机采样 + H2D）、
  clip 与 optimizer。
- `bakeoff43.sh` / `bakeoff44.sh` 的 decayaf 实际配置（均带
  `--compile`、heads 16、lr 6e-4、warmup 100）：
  seq4096 臂 micro_batch 4 / accum 16；seq2048 臂（默认 seq）
  micro_batch 8 / accum 16。
- 日志 `logs-20261215/` 实测（稳态，排除 step 1）：
  decayaf seq2048 mb8×16 **--compile**：~18.0k tok/s
  （360 步臂中位 18,028；long 臂中位 18,055）；
  decayaf seq4096 mb4×16 --compile：~14.6k（中位 14,592）；
  decayafmoe seq2048：~16.4k。
- **出入**：用户口述「torch 没开编译是 18k」，但日志里 18k 是
  **开了逐 block compile** 的 seq2048 数字；train.py 注释另有更早
  配置「block compile 13k → 23.4k tok/s on W7900D」（架构/配置未
  注明，与 decayaf 日志对不上，不作基线）。eager decayaf 的确切
  数字日志里查不到。结论：**18k 按「用户口述基线，口径待今晚
  同配置复测」处理**；今晚必须用基线脚本同配置各跑一遍 eager 与
  --compile 两列，再定 1.67× 的分母。无论分母是 eager 还是
  compile，30k 验收线本身不变。

### W7900D 规格（查证 + 估算标注）

- AMD ROCm 官方 GPU 规格表：Radeon PRO W7900D = RDNA3、gfx1100、
  48 GB、96 CU（与 W7900 Dual Slot 同行参数一致）
  <https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html>。
- 第三方规格库（TechPowerUp）：Navi 31、6144 流处理器、96 CU、
  384-bit GDDR6 18 Gbps、**864 GB/s**、boost 2156 MHz、FP32
  52.99 TFLOPS、FP16 106.0 TFLOPS
  <https://www.techpowerup.com/gpu-specs/radeon-pro-w7900d.c4361>。
- 与 W7900（非 D）的区别：同为 96 CU / 48 GB / 864 GB/s，但
  W7900 官方 FP32 61.3 TFLOPS、FP16 vector 123 TFLOPS
  （<https://www.amd.com/en/products/graphics/workstations/radeon-pro/w7900.html>），
  即时钟更高；W7900D 是降时钟版本，**不能拿 W7900 的 123 TFLOPS
  当 W7900D 峰值**。
- bf16 峰值：AMD 未给 W7900D 单独的 bf16 matrix 数字。RDNA3
  WMMA bf16 与 FP16 同吞吐（512 ops/clock/CU 量级），按 boost
  2156 MHz 估算 **bf16 WMMA 峰值 ≈ 106 TFLOPS**（与上 FP16
  数字一致）；持续时钟低于 boost 时按 90–106 TFLOPS 区间理解。
  这是估算假设，今晚可用大 GEMM 实测校准。

### 反推：30k tok/s 需要什么利用率

参数 N = 290,743,296。6N ≈ 1.744 GFLOP/token（fwd 2N + bwd 4N）。

| tok/s | 有效 TFLOPS（6N） | 占 bf16 峰值 ~106 | ms/step（262,144 tok） |
|---|---|---|---|
| 18,000（基线） | 31.4 | ~30% | 14,564 |
| **30,000（目标）** | **52.3** | **~49%** | **8,738** |

6N 之外的实际 FLOPs（估算，主口径 seq2048）：

- **tied head / vocab 投影已含在 6N 内**：embedding 矩阵
  32768×1024 = 33.55M 参数，占 N 的 11.5%，其 6N 份额同为
  11.5%——但 logits 张量巨大（mb8×seq2048×32768，bf16 约
  1.07 GB，CE 若 f32 upcast 约 2.15 GB），是 HBM 流量大户，
  FLOPs 占比低估了它的时间占比。融合/分块 CE 是重点。
- **attention seq 相关项不在 6N 内**：10 层全因果注意力，
  fwd 约 2·T·d FLOPs/token/层（因果半），训练约 3×fwd：
  seq2048 约 +126 MFLOP/token（+7.2%），seq4096 约 +14.4%。
- **delta chunkwise 不在 6N 内**：10 层，每层 fwd 约
  0.66M MAC/token（gram、q·uᵀ、attn·be 各 C·d，三角求解
  ~0.5·C·d，状态读/写/rhs 各 dh·d；C=128、dh=64），训练约
  +39 MFLOP/token（+2.3%）。FLOPs 小，但 PyTorch 实现全程
  **f32**（`_gdn_memory` 里 q/k/v 先 `.float()`）且逐 chunk
  Python 循环：seq2048 每 micro_batch 前向约
  16 chunk × 10 层 × ~15 个小算子 ≈ 2,400 次 launch（反向
  更多，含 solve_triangular 的反向），是碎 kernel 典型。
- 合计实际约 1.91 GFLOP/token（seq2048），30k 时约
  **57 TFLOPS、峰值利用率 ~54%**（持续时钟打折则更高）。
  结论：30k 不是靠峰值硬堆，而是要把现在 ~30% 的利用率
  提到 ~50%——GEMM 本身形状很大（M=16,384 token），大 GEMM
  在 gfx1100 上 bf16 做到峰值 70–85% 是合理期望，差距主要
  在 GEMM 之外：f32 碎 kernel、autocast 权重 cast、逐元素/
  norm 的 HBM 往返、logits/CE 流量、launch 数。

### 瓶颈排序假设（待今晚验证，勿当结论）

1. **GEMM 效率（WMMA bf16，第一优先级，目标卡 gfx1100）**：
   主 GEMM（qkv/o、FFN gate_up/down、head）占 FLOPs ~85%+。
   PyTorch 侧 rocBLAS/hipBLASLt 大 GEMM 应不差，但 autocast
   每 micro_batch cast f32 权重、布局 transpose 拷贝会吃掉
   一截。验证：rocprof 看 GEMM kernel 时间占比与 achieved
   TFLOPS；单独跑大 GEMM 校准峰值；MoreLFlow 侧 WMMA GEMM
   同 shape 对比。
2. **delta chunkwise 碎 kernel / 三角求解（与 GEMM 同级）**：
   FLOPs 仅 ~2% 但 f32 + 数千 launch + solve_triangular。
   验证：rocprof 按 kernel 名聚合 delta 相关占比与 launch
   数；分段计时把 delta 层换恒等做消融（仅测速，不看 loss）。
3. **逐元素 / norm 的 HBM 往返与 launch 数（20 层）**：
   RMSNorm、tanh/sigmoid、taps、gate、SwiGLU、残差加、RoPE、
   permute/contiguous。验证：rocprof kernel 计数与总时长
   占比；eager vs --compile 差值即融合收益的下限参照。
4. **logits / cross-entropy 流量**：1–2 GB 级张量读写。
   验证：rocprof 看 CE/softmax/logits 相关 kernel；消融
   （截断 vocab 仅测速）。
5. **optimizer / 梯度**：fused AdamW 每 step 触碰约
   N×~28 B ≈ 8.1 GB，864 GB/s 下约 9 ms，仅占 30k 目标
   step（8,738 ms）的 ~0.1%；grad-clip 的全参数 norm 归约
   同量级。假设：不是瓶颈，但 MoreLFlow 侧 fused AdamW
   仍必做（避免逐参数 launch）。验证：基线脚本分段计时
   clip+optimizer 段。

验证工具顺序：先基线脚本分段计时（fwd/bwd/clip+opt）→
rocprof（`rocprof --stats` 或 rocprofv3）抓 kernel 占比与
launch 数 → 消融。没有 profile 数字前，上表只是假设排序。

## 训练吞吐测法

PyTorch 侧（今晚一条命令一列）：

```bash
# 主口径 eager（默认 seq2048 mb8 accum16，合成数据）
python benchmarks/pytorch_rocm_baseline.py --mode train
# 主口径 compile 对照（逐 block，与 train.py --compile 一致）
python benchmarks/pytorch_rocm_baseline.py --mode train --compile --warmup-steps 5
# 次口径 seq4096
python benchmarks/pytorch_rocm_baseline.py --mode train --seq 4096 --micro-batch 4
```

脚本从 morel-bakeoff 导入 decayaf 模型（`--model-dir` /
`$MOREL_BAKEOFF_DIR`，默认找 `../../morel-bakeoff`），导入不到
明确报错、绝不假跑。合成 token 预置 GPU 复用：**不含** train.py
的 memmap 采样与 H2D，是真实管线的上界；与日志 18k 对比时要
注明这一差。输出 tok/s、ms/step、fwd/bwd/clip+optimizer 分段
（分段步带同步边界，仅指示量级）、6N 有效 TFLOPS，并打印一行
JSON 便于贴表。

MoreLFlow（Rust）侧口径规格（本节定版；已由
`examples/rocm_train_step.rs --train` 实现，数字待 GPU 实测）：

- 同主口径配置与计时定义：warmup 步数、timed 步数、是否含
  optimizer/clip、数据来源（合成/真实）全部打印；
- 一行 JSON，字段至少：`mode=train, arch, params, heads, seq,
  micro_batch, accum, chunk, precision, data, tokens_per_step,
  warmup_steps, timed_steps, tok_per_s, ms_per_step,
  segment_ms{forward,backward,clip+optimizer},
  effective_tflops_6N, gpu, gfx_arch, commit`；
- 精度口径写明 bf16 计算 + f32 累加/主权重与否（当前实现：
  bf16 Linear autocast——主权重/梯度/Adam f32、GEMM 操作数
  bf16、f32 累加；norm/delta/attention/CE f32。`--f32` 可切
  全 f32 对照）；
- 已知口径差必须注明：grad clip 1.0 已实现（device 核，norm
  readback 每步同步一次，JSON notes 注明），合成 token 为 host
  向量复用、ids/targets 每 micro_batch 上传（PyTorch 侧 GPU
  驻留）；`--fused` 开关状态写入 JSON notes；
- 正确性先行：先跑 `rocm_train_step --check`（tiny ROCm vs CPU
  loss/grad/AdamW 步对齐），同 seed 小步数 loss 与 PyTorch 侧
  对齐（容差另定）后，tok/s 才可与 30k 验收线比较。

今晚对照表长这样（数字待填，禁止预填）：

| 实现 | 口径 | tok/s | ms/step | fwd/bwd/opt ms | 6N TFLOPS | 备注 |
|---|---|---|---|---|---|---|
| PyTorch eager | seq2048 mb8×16 | 待测 | | | | 合成数据 |
| PyTorch compile | seq2048 mb8×16 | 待测 | | | | 逐 block compile；日志旁证 ~18.0k（含真实数据） |
| MoreLFlow 组合路径 | seq2048 mb8×16 | 待测 | | | | 目标 ≥30,000 |
| MoreLFlow --fused | seq2048 mb8×16 | 待测 | | | | delta/flash/CE 融合核 |
| PyTorch compile | seq4096 mb4×16 | 待测 | | | | 日志旁证 ~14.6k |
| MoreLFlow | seq4096 mb4×16 | 待测 | | | | 次口径，只报数字 |

## 算子级公平性规则

- 同一台 GPU、同一 ROCm 版本、同一 dtype、同一 shape、同一输入分布。
- 两边都预热 ≥ 25 次，计时 ≥ 100 次，报中位数，不报最快一次。
- 计时包含 kernel 本体；是否含 launch 开销要注明。小 shape 时
  launch 开销是真实成本，默认包含（端到端同步计时），
  另可附 HIP event 的纯 kernel 时间作参考。
- PyTorch 侧用原生写法（`F.rms_norm` / 手写 silu 表达式等），
  不开 torch.compile，除非单独标注一列 compile 对比（训练模式同理）。
- MoreLFlow 侧注明 arch（gfx1100 / gfx942）与 commit。

## 正确性容差（先于性能）

- f32：与 CPU 参考 max abs error ≤ 1e-5（rms_norm / silu_mul），
  softmax 行和误差 ≤ 1e-6。
- bf16（M1 起）：与 f32 参考相对误差 ≤ 1e-2，且不得有 NaN/Inf 新增。

## 基线脚本

`benchmarks/pytorch_rocm_baseline.py`：默认算子模式测 rms_norm
（分离式 add + norm 与 F.rms_norm）、silu_mul、softmax 等基线，
shape 与 Rust bench 对齐；`--mode train` 测训练吞吐（见上）。
MoreLFlow 侧数字由 Rust bench 程序在同一机器上产出后填表，
禁止跨机器拼数字。用法汇总见 `benchmarks/README.md`。

## 算子结果表（待首测）

| 算子 | shape | dtype | GPU | PyTorch-ROCm | MoreLFlow | 倍率 |
|---|---|---|---|---|---|---|
| fused_add_rms_norm | - | f32 | W7900D | 待测 | 待测 | - |
| silu_mul | - | f32 | W7900D | 待测 | 待测 | - |
| softmax_rows | - | f32 | W7900D | 待测 | 待测 | - |


## 30k 融合路径：预期机制、风险与 GPU 验证（2026-12-16 夜落地，数字待测）

每项只写机制与验证方法，不预填收益数字。验证顺序：先
`rocm_bench`（含 30k 对齐项：GEMM trans_a/batched、bf16 反向、
融合 CE、Flash 前/反向、delta 融合前/反向 vs CPU oracle、grad
clip、allocator 复用、Graph capture/replay）全 PASS，再
`rocm_train_step --check`（含 bf16+fused 变体），最后
`--train` 与 `--train --fused` 对照填表。

| 项 | 预期机制（省什么） | 未验证风险 | GPU 验证 |
|---|---|---|---|
| GEMM 双缓冲+向量化+分档 tile | panel load 与矩阵指令重叠；uint4 读；128×128 tile 提高数据复用/occupancy | fragment 布局、LDS bank、向量化对齐证明 | rocm_bench GEMM 对齐（小/ragged/训练形状）+ 训练形状计时 |
| trans_a/batched bf16 GEMM | dW 消 grad 转置拷贝（一趟 M×N HBM）；batched 消逐 batch launch | 广播 stride 扁平化逻辑 | bench trans_a/batched 对齐项 |
| bf16 权重缓存 | 每 micro_batch 省全模型权重 cast 读+写（~1.7GB/mb 量级） | 版本失效约定（绕过 Tensor 层写须手动 bump） | train_step check 两步后 loss/grad 对齐；缓存 stats |
| delta 完整融合核 | 每层每 chunk ~15 launch→每层 1+1；gram/ratio/L 中间量不出 LDS/L2 | LDS ~50KB/block occupancy；逐行前代 sync 数；伴随推导（CPU gradcheck 已过） | bench delta 前/反向 vs oracle；训练形状计时 |
| FlashAttention 前/反向 | 消 [B,H,T,T] scores/probs 物化（mb8 每层 2×2.1GB 级） | dq atomic 非确定末位；LDS 分块边界 | bench flash 前/反向 vs 朴素参考 |
| 融合 CE | 消 probs 物化（logits f32 2.15GB 级写+读） | online logsumexp 数值；targets 上传仍在 | bench CE 前/反向；vocab 形状计时 |
| bf16 反向（norm/silu） | bf16 前向链可训练，省 f32 激活流量 | f32 梯度语义与 autocast 对齐 | bench bf16 反向对齐项 |
| caching allocator | 稳态零 hipMalloc、地址稳定（Graph 前置） | stream-ordered 复用假设；多 stream 共享须 caller 同步 | bench allocator 复用统计 |
| grad clip device 核 | norm 归约+缩放全 device，clip 本身不 sync | norm readback 同步（已注明） | bench clip 对齐；train 段计时 |
| HIP Graph 小链 | launch 开销摊销 | 整步捕获被 ids/targets 上传挡住 | bench capture/replay 对齐项 |

## Launch 审计（2026-12-16 夜，静态推导，待 GPU 计数器核对）

口径：主口径 mb8/seq2048/accum16，bf16 Linear autocast（cast+GEMM
前向、cast+2 GEMM 反向；权重 cast 缓存、每 optimizer step 重 cast
141 次），norm/delta/attention/CE f32。计数含 fwd+bwd、fan-out
梯度累加 add、memset/memcpy；类别按子系统归桶（delta/attention
内部 GEMM/逐元素计入该子系统，cast 计逐元素，permute/narrow/
cat/memset/memcpy/embedding gather 计拷贝同步）。方法可复现：
估算器 `models::launch_audit_estimate`（公式即下表，单测钉住
总数）+ 示例 `--audit` 打印 JSON；上卡后用 launch 计数器核对
（`MOREL_FLOW_PROFILE=1` 或 `--train --profile`，dispatch 层按类
原子计数，默认关、仅一次 relaxed atomic load 开销）。**下表是
静态推导估算，不是 GPU 实测**；计数器实测后以实测为准修正。

| 类别 | 组合路径 /mb | 融合开关 /mb | 融合+本阶段 /mb | 组合 /step | 融合 /step | 融合+本阶段 /step |
|---|---:|---:|---:|---:|---:|---:|
| GEMM | 423 | 423 | 423 | 6,768 | 6,768 | 6,768 |
| 融合链 | 180 | 180 | 180 | 2,880 | 2,880 | 2,880 |
| delta | 17,480 | 70 | 70 | 279,680 | 1,120 | 1,120 |
| attention | 140 | 30 | 30 | 2,240 | 480 | 480 |
| 逐元素（含 cast/累加 add） | 535 | 535 | 513 | 11,581 | 11,581 | 8,349 |
| norm | 82 | 82 | 82 | 1,312 | 1,312 | 1,312 |
| CE | 3 | 4 | 3 | 48 | 64 | 48 |
| optimizer（clip+AdamW） | 0 | 0 | 0 | 577 | 577 | 19 |
| 拷贝/同步 | 198 | 198 | 133 | 3,169 | 3,169 | 2,129 |
| **总计** | **19,041** | **1,522** | **1,434** | **308,255** | **27,951** | **23,105** |

Trainer 可达性（2026-12-18 接线后）：融合列需
`TrainConfig` 三开关全开（`train_morel --fused`），融合+
本阶段列另需双缓冲预上传（默认开，pinned staging + async
H2D）与打包 clip/AdamW/accum（Trainer 路径内含）；默认
配置（开关关、预上传开）落在组合列与融合列之间。
`Trainer::launch_audit_estimate()` 按实际组合选列。
GEMM epilogue（默认关）不在本表计数内：它省的是残差 add
的整趟流量而非 launch 数（wo 点与 fused_add_rms_norm 同
launch 数），真卡 A/B 后再决定是否入表。

读法与结论（估算）：

- 组合路径 92% 的 launch 在 delta 逐 chunk 链（每层每 chunk
  31 前向 + ~70 反向，含 narrow scatter、prepare 双输出节点、
  跨 chunk fan-out 累加）；融合 delta 核是数量级项，已落地
  （开关默认关，待 GPU 对齐后启用）。attention 融合、CE 融合
  对 launch 近中性（CE 价值在消 probs 物化流量，不在 launch）。
- 本阶段新增削减（融合路径上，/step）：打包梯度累加
  15×192=2,880 次逐参数 add → 15 次 packed-add（省 2,865）；
  打包 clip 403→3、打包 AdamW 192→1（省 576）；预上传
  ids/targets 消 4 次阻塞 H2D/mb（省 64）；accum 缩放折进
  复用 seed 消 mul_scalar 前/反向+seed 上传 3/mb（省 48）；
  qkv 反向零张量缓存消 6 memset/层/mb（省 960）；残差+
  post-norm 融合净省 1/层/mb（省 320，另省一趟 [B,T,D] 重读）；
  融合 CE mean 合并省 1/mb（省 16）。合计 27,951→23,105
  （-17%）。组合路径上零张量缓存另省 delta_prepare 反向
  memset 320/mb。
- launch 开销量级（假设 host launch 5–10 µs，待实测）：融合+
  本阶段 23,105 次/step ≈ 0.12–0.23 s，占 30k 目标 step
  （8,738 ms）的 1.3–2.6%——launch 本身不再是主瓶颈，剩余是
  kernel 本体效率与 HBM 往返；组合路径 308k 次 ≈ 1.5–3.1 s，
  本身就吃掉 18k 基线 step（14,564 ms）的 10–20%。HIP Graph
  整步捕获可把 host launch 压到 ~16 次/step（每 mb 一图）或
  1 次，收益上限即上述 1.3–2.6%，价值在消除 host 抖动与
  同步点，不在数量级。
- 仍存在的碎片（下一批候选，按估算排序）：逐元素 513/mb
  中 cast 282/mb（每 Linear 前向激活 cast + 反向 grad cast；
  bf16 全程化后可消大半）；拷贝 133/mb（permute/narrow）；
  fan-out 累加 add 约 90/mb；GEMM 423/mb 是数学必需
  （141 Linear ×3），靠 tile/occupancy 而非削 launch。

### Profiling 用法

```bash
# launch 计数 + 每类 host dispatch 时间 + HBM 流量估算 + 分段
MOREL_FLOW_ARCH=gfx1100 cargo run --release --features rocm \
    --example rocm_train_step -- --train --fused --profile
# 静态审计表（无 GPU）
cargo run --release --example rocm_train_step -- --audit
# rocprof：真实 kernel 时间占比与 launch 数（卡空后一条命令）
rocprofv3 --kernel-trace --stats -o /tmp/morel_prof -- \
    ./target/release/examples/rocm_train_step --train --fused \
    --warmup-steps 2 --timed-steps 3 --segment-steps 0
# 旧版 rocprof：
rocprof --stats -o /tmp/morel_prof.csv \
    ./target/release/examples/rocm_train_step --train --fused \
    --warmup-steps 2 --timed-steps 3 --segment-steps 0
```

`--profile` 的 `host_dispatch_ms` 是 host enqueue 时间、不是
GPU kernel 时间；`hbm_bytes_est` 是 dispatch 报告尺寸处的
读写字节估算（忽略 cache 复用，未报告处为 0，即下界）。
最热 kernel 以 rocprof 的 kernel 名聚合为准，与 launch 计数
交叉核对（计数对不上先查 dispatch 是否绕过 `run()`）。

### HIP Graph 整步捕获状态

可用路径已落地（未上 GPU 验证）：`PreuploadedBatch` 预上传
ids/targets（`forward_with_loss_preuploaded` 前/反向零上传，
`update()` 在捕获外改内容、地址不变）；`GraphCapturePlan` +
状态机在 API 层校验静态 shape/预上传/warmup/无 host 同步/
clip readback 在图外；`rocm::capture_graph` 捕获失败（计划、
region、HIP 任一）明确报错并 teardown，**不静默回退**未捕获
执行；打包描述符表与 allocator 同规则（捕获内 miss 报错，
warmup 后驻留）。验证：`--graph-check`（tiny 捕获+回放+
更新数据再回放，与未捕获梯度比对；无 rocm feature 时明确
NOT RUN）。剩余风险：autograd 图构建是 host 工作，捕获记录
的是其 launch 序列，中间 buffer 地址靠 allocator 复用稳定
（warmup 同形前提）；grad slot 地址靠原地打包累加稳定。
整步（16 mb）捕获 vs 每 mb 捕获回放 16 次待实测选型；
clip norm readback 与 loss 读数必须留在图外。

## MFU 口径（钉死，2026-12-16 夜）

- **峰值取值**：W7900D bf16 峰值按 **106 TFLOPS** 计。来源
  等级：AMD 官方未给 W7900D 单独 bf16 matrix 数字；RDNA3
  WMMA bf16 与 FP16 同吞吐，第三方规格库（TechPowerUp）给
  FP16 106.0 TFLOPS / FP32 52.99 / 864 GB/s，ROCm 官方规格表
  确认 96 CU / 48 GB / gfx1100。106 是**估算假设值**（boost
  时钟），持续时钟下按 90–106 区间理解；上卡后用大 GEMM
  实测校准并回填。不得用 W7900（非 D）的 123 TFLOPS。
- **6N 定义**：N=290,743,296，6N=1.744 GFLOP/token（fwd 2N +
  bwd 4N），含 tied head/vocab 投影（embedding 参数计入 N），
  **不含** attention 序列项（seq2048 约 +126 MFLOP/token，
  +7.2%）与 delta chunkwise（约 +39 MFLOP/token，+2.3%）。
  含额外项的实际约 1.909 GFLOP/token。报告 MFU 必须注明
  用 6N 还是实际口径；默认报 6N（与 PyTorch 侧同口径可比）。
- **18k / 30k 的 MFU（6N 口径，峰值 106）**：18k → 有效
  31.4 TFLOPS，MFU **29.6%**；30k → 52.3 TFLOPS，MFU
  **49.4%**。实际口径（含 attention+delta）：32.4% / 54.0%。
  峰值按 90 计（持续时钟）：6N 口径 34.9% / 58.1%。
- **与「MFU 约 2.4%」的差异**：2.4% 在 W7900D 任何合理峰值
  下都复现不了——18k 的 6N 有效算力 31.4 TFLOPS 除以 2.4%
  反推峰值约 1,308 TFLOPS（数据中心卡量级），或分子少算约
  12 倍。该口径偏保守到失真，**弃用**；后续一律按上表
  29.6%（18k）→ 49.4%（30k）理解差距：不是从 2.4% 提到
  4%，而是把已约三成的利用率提到约五成，靠融合削碎 kernel
  与 HBM 往返（见 launch 审计），不是靠峰值硬堆。
- **30k 未达成**：以上均为目标反推；MoreLFlow 侧尚无 GPU
  tok/s 实测，禁止声称已达成。


## CPU 实测（2026-12-16，本地优化轮）

机器：AMD EPYC 9D25，VM 内 4 vCPU（共享配额约 1.5 CPU，`available_parallelism=4`），
约 1.5 GHz，flags 含 avx2/fma/avx512f/bw/avx512_bf16。共享配额使多线程数字
波动明显（同命令多次运行可差 20–40%），下表「优化后」为
`MOREL_FLOW_THREADS=2` 一次完整运行的中位数列；auto（4 线程）与之同量级、
时好时坏，真实多核机器上应按可用核数扩展。基线为优化前同 bench 程序
（`examples/cpu_bench.rs`，自适应 reps：快项预热+多轮中位数，慢项单次）
在 dc5b31a 上的运行；GEMM 基线 reps=1（朴素 ijk，单次已达数十秒）。

实现要点：打包 cache-blocked GEMM（非 trans_b 为 rank-1 更新微内核 +
B 面板打包，trans_b 为点积微内核免打包；AVX512 4×32 / AVX2+FMA 4×16
运行时分发，标量回退）；bf16 trans_b 在 AVX512-BF16 上用 dpbf16ps
（f32 累加），其余路径转换后走 f32 GEMM；逐元素/归约用多项式
exp（约 1e-7 相对误差）+ 部分和归约 + AVX2 自动向量化包装；
`std::thread::scope` 按行/块并行，线程数 `MOREL_FLOW_THREADS` 覆盖、
默认 `available_parallelism`，逐元素 <128K 元素、GEMM <4M MAC 不并行。
浮点求和重结合带来舍入级差异（约 1e-6 相对），非算法差异。

| 项 | 基线 | 优化后（2 线程） | 倍率 |
|---|---|---|---|
| gemm 512×1024×1024 | 4246 ms（0.25 GFLOPS） | 6.6 ms（163 GFLOPS） | ~640× |
| gemm 2048×1024×2816 | 14498 ms（0.81） | 95.6 ms（124） | ~150× |
| gemm 2048×2816×1024 | 73730 ms（0.16） | 89.7 ms（132） | ~820× |
| gemm 512×1024×8192（logits 缩小版） | 37514 ms（0.23） | 81.4 ms（106） | ~460× |
| gemm trans_b 2048×1024×2816（Linear） | 6424 ms（1.84） | 167.5 ms（71） | ~38× |
| gemm trans_b 2048×2816×1024（Linear） | 6469 ms（1.83） | 171.6 ms（69） | ~38× |
| gemm trans_b 512×1024×8192（head 缩小版） | 4615 ms（1.86） | 109.5 ms（78） | ~42× |
| Tensor::matmul 512×1024×1024 | 96.0 ms（11.2） | 6.8 ms（157） | ~14× |
| gemm_bf16 trans_b 2048×1024×2816 | 11410 ms（1.04） | 72.1 ms（164） | ~160× |
| bf16 from_f32_slice 4M | 0.56 ms | 0.57 ms | ~1×（基线已自动向量化） |
| rms_norm 512×1024 / 2048×1024 | 0.66 / 2.66 ms | 0.15 / 0.52 ms | 4.4× / 5.1× |
| fused_add_rms_norm 512×1024 / 2048×1024 | 0.76 / 3.11 ms | 0.28 / 0.92 ms | 2.7× / 3.4× |
| silu_mul 2048×2816 | 20.3 ms | 6.9 ms（auto 5.6） | ~3× |
| softmax_rows 512×8192 | 19.0 ms | 5.5 ms（auto 4.9） | ~3.5× |
| cross_entropy 512×8192 | 48.2 ms | 5.3 ms（auto 4.0） | ~9–12× |
| tiny forward no_grad（d32,2层,b8×128） | 16663 tok/s | 36499 tok/s | 2.2× |
| tiny train step（fwd+bwd+AdamW） | 4064 tok/s | 9647 tok/s | 2.4× |
| medium forward no_grad（vocab8192,d256,4层,ffn704,b2×256） | 433 tok/s | 1989 tok/s | 4.6× |
| medium train step | 115 tok/s | 788 tok/s（多次运行 711–836） | ~6.9× |

单线程参考（`MOREL_FLOW_THREADS=1`）：rank-1 GEMM 约 92–97 GFLOPS
（约 AVX512 峰值，1.5 GHz），trans_b 点积约 60 GFLOPS（load 受限），
bf16 dpbf16 约 117 GFLOPS。

`RUSTFLAGS="-C target-cpu=native"` 实测：GEMM 与模型吞吐与默认构建
同量级（微内核已运行时分发；注意微内核须 `#[inline(never)]`，否则
native 构建下 rank-1 GEMM 曾慢约 3 倍），逐元素约 +15–20%
（silu_mul 842→约 1000 Melem/s）。默认不写死 target-cpu；已知机器
可自行开启。

复现：`cargo run --release --example cpu_bench`
（`MOREL_BENCH_ONLY=gemm,bf16,ops,model` 可选子集；
`MOREL_FLOW_THREADS=N` 控制线程数）。

## Kernel 效率轮（2026-12-18，全部未上卡实测）

本节所有数字都是静态推导/量级估算，**没有任何 GPU 实测**：HIP 内核
至今未在真卡运行，30k 目标未达成。本地验证只有：stub 语法检查
（三 HIP 文件 g++ -fsyntax-only + stub HIP 头 + launch 语法剥离，
gfx1100/gfx942 两宏）、纯逻辑 CPU 对照测试
（`src/gemm_select.rs`，split 切片覆盖/置换双射/bank 模型/CE
online 等价/packed chunk 覆盖/flash slot 覆盖）、
`cargo test --lib` 与 stub hipcc 下 `cargo check --features rocm`
（类型检查，非真 hipcc 编译）、Rust extern 与 HIP 定义符号
82/82 对齐。上卡后按 `docs/ROCM_VALIDATION.md` 先正确性后测速，
再用下表开关逐项 A/B（每档一进程，env 进程内只读一次）。

### 改动与开关

| 项 | 开关（默认） | 机制 | 预期量级（估算依据） | 风险 |
|---|---|---|---|---|
| GEMM fragment uint2 加载 | 无（恒开） | 16 标量 bf16 LDS load → 4 个 uint2；stride36 下 bank 分析证明无冲突（16 行覆盖 32 bank 各一次） | 若编译器原本没向量化，fragment load 指令数降 4×，GEMM 本体可能 +10–30%；若已向量化则 ~0 | LDS 8B 对齐由构造保证；fragment 布局不变 |
| trans panel 置换 | `MOREL_FLOW_GEMM_PANEL_PERMUTE=1`（默认开，0 回退） | dW/dA 的 scatter store 原为 16-way bank conflict，置换 assignment 位序后 2-way | 每 panel 每线程 8 次标量 LDS store 的串行度 16→2；dW/dA GEMM 可能 +5–15% | global cache line/warp 4→16（邻 warp 覆盖余部，L2 留存时总流量不变）；置换双射已单测 |
| GEMM wave tile | `MOREL_FLOW_GEMM_WAVE=64x32\|32x64`（默认 32x32） | 每 wave 累加寄存器 32→64 VGPR，fragment LDS 流量/输出减半，waves/block 减半 | 大 GEMM 可能 +5–20%，也可能因 occupancy 减半变慢——必须 A/B | 寄存器溢出（launch_bounds 只限线程数）；128 边 tile 才实例化 |
| GEMM 三级流水 | `MOREL_FLOW_GEMM_STAGES=3`（默认 2） | 预取提前一 panel；仅 128x128 实例化（LDS 55.3K 仍 1 block/CU，occupancy 免费） | panel load 延迟隐藏更深，0–10% | LDS 占用上升挤压其他驻留；小 tile 不实例化 |
| split-K | `MOREL_FLOW_GEMM_SPLITK=auto\|2..16`（默认 off） | k 切片多 block 并行 + 确定性 reduce（非 atomic）；workspace 走 caching allocator | wo dW grid 64→192 blocks（split 3），该 GEMM 理想 ~2–3×（尾波消除）；down dW 176→352。fwd/dA 不触发 | partials 流量 split×m×n f32 读写（wo dW split3 约 25MB，相对 k=16384 计算可忽略）；reduce 多一 launch；graph capture 需 warmup 同形分配 |
| GEMM epilogue 融合 | 新 API `rocm::gemm_bf16_epilogue[_bf16_out]`（调用方 opt-in） | out=acc+residual+bias 在 GEMM store 完成；bf16-out 减半写流量并消 cast | 每 wo/down 省一趟 [16384,1024] f32 读+写（约 134MB/mb/层量级）+1 launch；bf16-out 再省 cast 一趟 | Tensor/functional/模型层已接线（2026-12-18，`gemm_epilogue` 开关默认关、env A/B，CPU 对照一致）；回退路径为组合 add，值一致 |
| delta float4 dot | `MOREL_FLOW_DELTA_VEC=1`（默认开，0 回退） | gram/q·u/knorm 及反向行 dot：64 标量 load 单 FMA 链 → 16 float4 + 4 部分和 | delta 内层 dot 指令数约降 3–4×；delta 整体（还有串行行求解/同步）可能 +20–50% | 求和顺序变（f32 舍入级）；对齐/dh 守卫不满足自动标量 |
| Flash 寄存器 acc + float4 | `MOREL_FLOW_FLASH_VEC=1`（默认开，0 回退） | acc 从 LDS RMW 改寄存器 float4 slot；dot/acc/dv/dk float4；LDS 前向约 12.5K→4.2K | attention 前/反向可能 +30–100%（标量版每 dot 64 load 单链、acc 每 kv block LDS 读改写） | slot 映射单测覆盖；dq atomic 末位不确定性不变 |
| CE 向量化 | `MOREL_FLOW_CE_VEC=1`（默认开，0 回退） | float4/uint4(bf16×8) load，online softmax 每 chunk 一次 rescale 而非每元素 exp 依赖链 | CE 前/反向 load 指令降 4–8×；logits 2.15GB 流量不变，收益看是否带宽饱和，估 +20–60% | chunk 求和顺序；finite logits 契约不变 |
| 打包 optimizer float4 | `MOREL_FLOW_OPT_VEC=1`（默认开，0 回退） | packed add/AdamW/grad-norm/scale：描述符二分查找每元素→每 4 元素，float4 load/store，边界 chunk 标量回退 | optimizer 段（290M 元素多流）可能 +30–80%；占 step 总时小（见瓶颈排序 5） | chunk 分类单测覆盖奇尺寸；grad-norm 求和顺序变（double 累加） |

默认策略说明：值不变、仅指令形态变的向量化（fragment uint2、
panel 置换、delta/flash/CE/opt vec）默认开且留 env 回退，因为标量
路径保留、守卫齐全、映射逻辑有 CPU 对照；改变并行结构或需
workspace 的（split-K、wave、stages）默认关/原值，上卡 A/B 后再定
默认。epilogue 是新 API，调用方 opt-in。

### 分析结论（未实测，待 rocprof 证伪）

- **LDS bank**：stride 36 对 fragment uint2 加载恰好无冲突；
  原 trans scatter store 16-way 是本轮最实锤的浪费。stride 34
  可把 scatter 降到 8-way 但 fragment 变 2-way，不如置换。
  !trans vec store 4-way，置换到 2-way 要翻倍 global line，
  不做。
- **delta occupancy**：lean 前向 LDS 约 23.8K（2 blocks/CU
  LDS 合法）、反向约 21.8K（3 blocks/CU LDS 合法）；寄存器侧
  反向 ds_reg 16 个 + 地址/临时量，launch_bounds(256) 已加，
  是否真能 2 blocks/CU 待 hipcc resource 输出。真正的串行段
  是前向逐行前代（128 行 × 3 syncthreads/chunk）和反向
  tid<len 的 O(len·dh²) 单线程行（phase 2/6 的 dd），float4
  dot 不解决这两处；下一步候选是行求解的 warp 级重构，风险
  高，未在本轮做。
- **Flash K/V 双缓冲评估：不做**。K+V tile 32×64 f32 各 8.2K，
  双缓冲共 32.8K LDS，把寄存器 acc 版刚降下来的 LDS 又顶回
  1–2 blocks/CU；而每 head 的 K/V 工作集 t·dh·4B=512KB
  （t=2048），32 个 query block 重读同一 K/V，L2 本就服务。
  若 rocprof 显示 L2 miss 主导再议。
- **CE 免全 logits 物化评估**：融合 CE 已消 probs 物化；剩余
  大流量是 head GEMM 写 f32 logits 2.15GB + CE 读 + dlogits
  写 2.15GB。bf16 epilogue out（本轮已备 API）把 logits 写
  减半、CE bf16 读减半；真正的 chunked head+CE（GEMM tile
  直接喂 CE partial、logits 永不落 HBM）需要跨 kernel 的
  vocab 分块归约与反向重算，是下一轮大项，未做。
- **RMSNorm 前融合进 GEMM epilogue：不做**。d=1024 时一行跨
  8 个 BN=128 block tile，norm 归约是跨 block 的；epilogue
  只能做 residual/bias/bf16-out 这类逐元素项。

### 上卡 A/B 顺序（正确性全过后）

```bash
# 基线（本轮默认：vec 开、split/wave/stages 原值）
./target/release/examples/rocm_train_step --train --fused --profile
# 逐项（每项一进程，与基线同口径对比 tok/s + rocprof kernel 占比）
MOREL_FLOW_GEMM_SPLITK=auto   ./target/release/examples/rocm_train_step --train --fused --profile
MOREL_FLOW_GEMM_WAVE=64x32    ./target/release/examples/rocm_train_step --train --fused --profile
MOREL_FLOW_GEMM_STAGES=3      ./target/release/examples/rocm_train_step --train --fused --profile
MOREL_FLOW_GEMM_PANEL_PERMUTE=0 ./target/release/examples/rocm_train_step --train --fused --profile
MOREL_FLOW_DELTA_VEC=0        ./target/release/examples/rocm_train_step --train --fused --profile
MOREL_FLOW_FLASH_VEC=0        ./target/release/examples/rocm_train_step --train --fused --profile
MOREL_FLOW_CE_VEC=0           ./target/release/examples/rocm_train_step --train --fused --profile
MOREL_FLOW_OPT_VEC=0          ./target/release/examples/rocm_train_step --train --fused --profile
# 组合胜者再叠加；delta lean 与 split-K 组合单独验（occupancy 交互）
MOREL_FLOW_DELTA_CFG=lean MOREL_FLOW_GEMM_SPLITK=auto \
  ./target/release/examples/rocm_train_step --train --fused --profile
```

每档先跑 `--check` 对应算子用例（GEMM 档位 sweep 需扩到
wave/stages/split/epilogue 组合，见 ROCM_VALIDATION 风险 1；
delta/flash/CE/opt vec 用 =0/=1 各跑一遍 check 对照），数值过
了才看速度。任何一档变慢就保持默认关，不要为凑 30k 强开。
