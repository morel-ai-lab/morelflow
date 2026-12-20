# MoreLFlow

**纯手写算子 · ROCm 主计算 · PyTorch 式架构 · Rust 驱动。**

MoreLFlow 是 MoreL AI 的底层框架：核心算子全部在 `kernels/hip/` 里纯手写
HIP 内核（不用 Triton，不委托 rocBLAS / MIOpen，不走 ATen），上面有一层
和 PyTorch 同构的框架（Tensor / autograd / nn.Module / functional /
optim / state_dict），可以像写 PyTorch 一样写自己的架构、改进自己的
架构。内置最新版 MoreL Flash（decayaf，290,743,296 参数）。

**平台定位：ROCm 是主计算平台；CPU 本地运算测试且认真优化（SIMD/多线程，实测见 docs/BENCHMARK.md）。**
目标是在 AMD GPU 上靠手写融合（省整趟 HBM 读写和整次 launch）做到
原生 PyTorch-ROCm 之上的性能——这是目标，GPU 实测前不声称数字。

**硬目标（2026-12-16 定版，未达成、待实测）：W7900D（gfx1100）上
decayaf MoreLFlash 训练 ≥ 30,000 tok/s**，对照 PyTorch-ROCm
~18k tok/s 基线（约 1.67×；18k 口径待同配置复测，日志中 18k 为
逐 block compile 的 seq2048 数字，见 docs/BENCHMARK.md）。主口径：
seq 2048 / micro_batch 8 / accum 16、bf16 混合精度、稳态计时含
optimizer step。30k 是验收线，不是已达成成绩。

## 状态（诚实版，2026-12-18）

- 框架层 + 内置 MoreLFlash + 手写 HIP 算子已端到端接线：持久
  device buffer、f32 全算子 device backward、融合链进模型
  forward（CPU 数值与融合前逐位对齐）、bf16 真存储 + WMMA/MFMA/
  tiled GEMM dispatch + bf16 Linear autocast 路径（模型开关
  `bf16_linear`，默认关）、fused device AdamW、delta chunkwise
  融合核、FlashAttention、融合 CE、caching allocator、grad clip、
  GEMM epilogue 融合（残差/bias/bf16-out，模型层已接线，默认关
  待真卡 A/B）。主 crate `cargo test -p morel-flow` 列出 254 个
  测试（2026-12-18，含 ignored/doc），示例 CPU 跑通；推理子库
  测试数随其并行开发变动，以 `cargo test --workspace` 为准。
- **训练模块**（`src/train.rs` + `src/data.rs`，见
  docs/TRAINING.md）：Trainer（梯度累积/clip/非有限跳步/吞吐
  日志）、warmup+cosine scheduler、uint16/uint32 .bin 数据
  （mmap 零拷贝，bakeoff 口径）、decay/nodecay 双组 AdamW 与
  Muon 混合、MFCK checkpoint（权重+optimizer+RNG+step，CRC
  校验、原子写、续训一致）、PyTorch ckpt 双向转换、长稳硬化
  （磁盘预检/NaN 守卫/watchdog）、eval loss/ppl。fused 三开关
  （delta/flash/CE）+ GEMM epilogue 已暴露到 `TrainConfig` 与
  `train_morel` 入口（默认关，待真卡对齐后启用）；ids/targets
  双缓冲预上传默认开（ROCm pinned staging + async H2D，
  无 pinned 时明确标注 pageable）。tiny CPU 实跑 loss
  4.170→1.347（40 步）。
- **推理模块**（`src/inference.rs`，见 docs/INFERENCE.md）：
  generate（greedy/temperature/top-k/top-p/rep-penalty/EOS/
  流式/batch）、delta 常数状态 S 增量步进 + Transformer KV
  cache（逐步 logits vs 整段前向 max diff 1.19e-7）、
  Tokenizer trait + byte/词表文件实现（完整 SporePiece BPE
  未实现，诚实标注）。
- **HIP 三文件已在 W7900D 真 hipcc 编译通过**（gfx1100，
  2026-12-16），但尚未在 GPU 运行对齐，无任何 GPU 性能数字
  声称。GPU 空出先跑 `rocm_bench` + `rocm_train_step --check`
  对齐，再跑 `--train` 出第一组 tok/s。
- 距 30k 的主要缺口：GPU 正确性对齐与吞吐实测、bf16 融合链
  变体、HIP Graph 整步捕获（见 docs/FRAMEWORK.md 未实现清单）。
- 许可证：MIT（见 LICENSE）。

## 构建与运行

```bash
export PATH="$HOME/.cargo/bin:$PATH"   # 如 cargo 不在 PATH
cargo test -p morel-flow               # 主 crate CPU 本地测试（254 个列出）
cargo run --example custom_arch        # 从零写自己的架构并训练
cargo run --example improve_morel      # 在内置 MoreL 上做改进变体
cargo run --release --example train_morel   # 训练模块：tiny 真训+checkpoint 续训
cargo run --release --example generate      # 推理模块：cache 增量生成+流式输出

# ROCm（需要 ROCm + AMD GPU；W7900D=gfx1100 默认，MI300X=gfx942）
MOREL_FLOW_ARCH=gfx1100 cargo run --release --features rocm --example rocm_bench
# 端到端：tiny ROCm vs CPU loss/grad/AdamW 对齐（PASS/FAIL）
MOREL_FLOW_ARCH=gfx1100 cargo run --release --features rocm --example rocm_train_step -- --check
# 训练吞吐主口径 seq2048/mb8/accum16（JSON 一行，合成 token）
MOREL_FLOW_ARCH=gfx1100 cargo run --release --features rocm --example rocm_train_step -- --train
python benchmarks/pytorch_rocm_baseline.py   # 算子级 PyTorch-ROCm 基线
python benchmarks/pytorch_rocm_baseline.py --mode train            # 训练吞吐基线（eager）
python benchmarks/pytorch_rocm_baseline.py --mode train --compile  # compile 对照列
```

开启 `rocm` 但找不到 hipcc 是硬错误，绝不静默回退 CPU。

## 结构

```
src/tensor.rs      Tensor + autograd + Device dispatch（ROCm 一等公民）
src/nn.rs          Module trait / Parameter / Linear / Embedding / RMSNorm
src/functional.rs  F.* 同名概念（linear/rms_norm/cross_entropy/SDPA…）
src/optim.rs       AdamW（全 device 时融合 HIP kernel）/ SGD
src/gemm_select.rs bf16 GEMM 路径选择（WMMA/MFMA/tiled 纯逻辑）
src/adamw_ref.rs   AdamW CPU 参考 + bias correction（host/device 共用）
src/models.rs      内置最新 MoreLFlash（decayaf）+ 增量 forward_step
src/train.rs       Trainer / LR scheduler / checkpoint / eval / fused 开关 / 双缓冲预上传
src/data.rs        token 数据集（.bin mmap）+ 采样/预取/uploader
src/stability.rs   长稳：checkpoint 预检/NaN 守卫/心跳/watchdog 接口
src/torch_import.rs PyTorch ckpt <-> MFCK 双向转换（带 optimizer 状态）
src/torch_compat.rs PyTorch 兼容层（见 docs/TORCH_COMPAT.md）
src/safetensors.rs safetensors 互操作
src/log.rs         结构化日志（级别/target/JSON，MOREL_LOG 控级）
src/inference.rs   generate / 状态缓存 / 采样器 / Tokenizer
src/cpu.rs         CPU 参考 = 正确性标尺 + 本地优化实现（cpu_simd.rs 为 SIMD/并行内核）
src/rocm.rs        薄 FFI：DeviceBuffer + 手写内核启动
src/bf16.rs        Bf16 类型 + bf16 CPU 参考
kernels/hip/*.hip  纯手写 HIP 内核（float4/bf162 向量化、wavefront 归约）
crates/morel-flow-infer/ 全栈推理子库（量化/投机解码/CLI/HTTP 服务）
examples/          custom_arch / improve_morel / train_morel / generate / rocm_bench / rocm_train_step / cpu_bench / soak / import_torch_ckpt
scripts/           convert_torch_ckpt.py / rocm_validate.sh / watchdog.py
docs/FRAMEWORK.md  平台定位 + PyTorch 对照表 + 未实现清单
docs/BENCHMARK.md  公平对比协议 + launch 审计
docs/ROADMAP.md    路线图
docs/TRAINING.md   训练模块（Trainer/数据/checkpoint/接替）
docs/INFERENCE.md  推理模块 + 推理子库
docs/LAYERS.md     三层 API（底层算子/中层 nn/高层模型）
docs/STABILITY.md  长稳清单与运维手册
docs/ROCM_VALIDATION.md 真卡验证清单与判据
docs/GAPS.md       缺失审计（状态随落地更新）
```

零 Rust 依赖。热路径里没有任何东西能偷偷委托给厂商库。
