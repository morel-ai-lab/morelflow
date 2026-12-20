# MoreLFlow Roadmap

平台定位：ROCm 主计算、CPU 本地测试且认真优化（见 FRAMEWORK.md）。
每项完成标准：CPU 参考对齐 + BENCHMARK.md 协议下的 PyTorch-ROCm 对比数字。

**硬目标（2026-12-16 定版，未达成、待实测）：W7900D（gfx1100）上
decayaf 训练 ≥ 30,000 tok/s**（主口径 seq2048/mb8/accum16、bf16
混合精度、稳态含 optimizer；对照 PyTorch-ROCm ~18k，约 1.67×，
18k 口径待复测）。反推：6N 有效 52.3 TFLOPS、约占 bf16 峰值
（~106 TFLOPS 估算）49%，含 attention/delta 额外 FLOPs 约 54%。
口径、瓶颈假设与测法见 BENCHMARK.md；以下优先级按此目标排。

## M0 立项骨架（2026-12-15）✅

- [x] Rust crate、CPU 参考、4 个手写 HIP 内核（f32）
- [x] hipcc 构建链（gfx1100 默认 / gfx942 可选）

## M1 框架层 + 内置 MoreL + ROCm 算子补齐（2026-12-16）

- [x] PyTorch 式框架：Tensor/autograd/nn/functional/optim/state_dict
- [x] 内置最新 MoreLFlash（decayaf，290,743,296 参数，数值对照 1.8e-7）
- [x] 自定义架构 / 改进 MoreL 两个示例，CPU 跑通
- [x] bf16 三算子、tiled GEMM、embedding、RoPE、causal attention、
      delta-rule 递推、逐元素、permute（手写 HIP + CPU 参考 + FFI）
- [x] rocm_bench 即跑套件（正确性对齐 + 计时，shape 与 Python 基线对齐）
- [ ] 今晚 GPU：hipcc 编译 → rocm_bench 对齐 → 第一组对比数字
      `MOREL_FLOW_ARCH=gfx1100 cargo run --release --features rocm --example rocm_bench`
      （MI300X 用 gfx942；再跑 `python benchmarks/pytorch_rocm_baseline.py`）

## M2 ROCm 真正跑模型（30k 目标的入场券）

- [x] 持久 device buffer（替换 host staging），stream 透传 +
      GraphExec API（代码完成，GPU 未验证）
- [x] ROCm backward（f32 全算子 device backward；bf16 Linear
      反向由 bf16 GEMM 组合；bf16 rms_norm/fused_add/silu_mul/
      split_silu 反向内核已写（f32 梯度出，autocast 形状），
      rms/silu 已接线，fused_add/split 待 functional 一线接线）
- [x] MoreLFlash 整模型 ROCm 前向+反向接线（融合链进 forward，
      CPU 数值与融合前逐位对齐），训练步 tok/s 按 BENCHMARK.md
      口径输出（`examples/rocm_train_step.rs`，JSON 一行）
- [ ] 今晚 GPU：整模型 ROCm vs CPU 对齐实测（`rocm_train_step
      --check`）+ 第一组 tok/s 数字（`--train`）
- [~] bf16 计算 + f32 累加/主权重：Linear autocast 路径已通
      （WMMA/MFMA/tiled dispatch，模型开关 `bf16_linear`）；
      batched/trans_a bf16 GEMM、bf16 权重缓存（版本失效）、
      norm/silu bf16 反向已落地；融合链 bf16 变体（qkv split/
      tap conv/RoPE）与 bf16 logits 融合 CE 接线未完
- [ ] shared-memory 缓存残差行（cols ≤ 8192）等融合优化，看 bench 数字排

## M3 冲 30k（优先级按瓶颈假设，profile 后再调整）

- [~] **WMMA bf16 GEMM 优先**（目标卡 gfx1100 是 RDNA3，矩阵
      指令是 WMMA 不是 MFMA；MFMA 是 gfx942/MI300X 的事，
      排在其后）：WMMA/MFMA 内核已升级双缓冲 LDS + 向量化
      panel load + shape 分档 tile（64/128 组合）+ trans_a/
      batched（dW 转置拷贝已消）；fragment 布局与分档表
      未上 GPU 验证，实测后调参
- [~] **delta chunkwise 融合与 GEMM 同级**：完整融合核已写
      （gram/三角求解/state LDS 驻留/readout 单核前向 + 手推
      伴随反向，CPU 参考 gradcheck 通过），模型开关
      `fused_delta` 默认关，组合路径保留对照；GPU 对齐后启用
- [~] 融合逐元素链：qkv/gate/SwiGLU/RoPE/tap conv 已融合接线；
      融合 cross-entropy 已写（online logsumexp 不物化 probs，
      开关 `fused_ce` 默认关，GPU 对齐后启用）
- [~] fused AdamW：device kernel 已接线（逐参数 launch）；
      grad clip 已落地（device norm 归约+缩放核，
      `optim::clip_grad_norm_` 对齐 PyTorch 语义）；单 kernel
      全参数 AdamW 未做
- [~] FlashAttention 式分块 attention 前向+反向已写（online
      softmax、LDS 分块、不物化 [T,T]，开关 `flash_attention`
      默认关）；长序列 split 未做（seq4096 次口径更依赖它）
- [~] HIP Graph：caching allocator 已落地（size-class 分桶
      复用、稳态零 hipMalloc、统计接口、capture 期 miss 明确
      报错）；整步捕获仍被 ids/targets 逐次 host 上传挡住
      （预上传持久 buffer 待 functional 接线），小链
      capture/replay 已进 rocm_bench 对齐项
- [ ] 内核自动调参表（arch × shape）
- [ ] 验收：主口径 ≥30,000 tok/s 且 loss 与 PyTorch 侧对齐，
      数字进 BENCHMARK.md 对照表

## M4 工程化

- [ ] CI：CPU 测试常驻；GPU 测试在有卡机器上跑
- [ ] 许可证与开源发布决定（待 Simalth Wang 定）
