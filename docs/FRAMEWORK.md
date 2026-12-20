# MoreLFlow Framework

MoreLFlow 不只是算子库：它有一层和 PyTorch 同构的框架，用户可以像写
PyTorch 一样用它写自己的架构，也可以在内置的最新 MoreL 上改架构。
API 概念与 PyTorch 对齐，落地用 Rust 惯用法（trait、所有权、Result）。

## 平台定位（2026-12-16 定版）

- **ROCm 是主计算平台、一等公民。** 后续计算主要在 ROCm 上开展；
  dispatch、内存、stream、bf16 的设计都服务于「模型真正在 ROCm 上跑」。
- **CPU 本地也要优化**（2026-12-16 用户更新定位）：仍是正确性标尺 + 本地运算，但本地性能认真优化（SIMD/多线程/分块 GEMM，实测见 BENCHMARK.md CPU 节）；ROCm 仍是主计算平台。
- 未实现的 ROCm 算子明确报错（`NotImplemented`），绝不静默回退 CPU
  冒充 GPU 结果；`--features rocm` 缺 hipcc 硬报错。
- ROCm 存储是持久 device allocation（真 hipMalloc、RAII 释放、
  grad 同 device、backward 全 device、stream 透传 + GraphExec API）；
  host 访问是显式计价的（`.data()`/`.item()` 同步下载）。
  caching allocator 已落地（size-class 分桶复用/统计/capture
  守卫，见下「本轮新增」）。**HIP 已真 hipcc 编译通过（gfx1100）、尚未上 GPU 运行，
  GPU 实测前不声称任何性能数字**（协议见 BENCHMARK.md）。
- **硬目标（2026-12-16 定版，未达成、待实测）：W7900D 上 decayaf
  训练 ≥ 30,000 tok/s**（对照 PyTorch-ROCm ~18k，约 1.67×；主
  口径 seq2048/mb8/accum16、bf16 混合精度、稳态含 optimizer）。
  实现优先级随之定版：bf16 全程 + f32 累加/主权重、WMMA
  （gfx1100）优先于 MFMA（gfx942）、delta chunkwise 融合与
  GEMM 同级、融合逐元素链 + fused AdamW 必做、HIP Graph
  预留、布局避免 transpose 拷贝。口径与反推见 BENCHMARK.md，
  排期见 ROADMAP.md。

## PyTorch 概念 → MoreLFlow 对照

| PyTorch | MoreLFlow | 状态 |
|---|---|---|
| `torch.Tensor` | `tensor::Tensor`（共享存储 Clone） | ✅ |
| `torch.device` / `.to(device)` | `Device::{Cpu,Rocm}` / `Tensor::to`、`Module::to` | ✅ |
| `torch.dtype` | `DType::{F32,Bf16}`（ROCm 真 u16 bf16 存储；CPU 舍入 f32 标尺） | ✅ |
| autograd / `backward()` | tape 图，`backward()` / `backward_with_grad`（CPU+ROCm device backward） | ✅ |
| `torch.no_grad()` | `tensor::no_grad(\|\| ...)` | ✅ |
| `nn.Module` | `nn::Module` trait（forward/named_parameters/train/eval/to） | ✅ |
| `nn.Parameter` | `nn::Parameter` | ✅ |
| `nn.Linear/Embedding/RMSNorm` | `nn::{Linear,Embedding,RMSNorm,LayerNorm}` | ✅ |
| `nn.Sequential/ModuleList` | `nn::{Sequential,ModuleList}` | ✅ |
| `F.*` | `functional::{linear,rms_norm,silu,softmax,cross_entropy,embedding,scaled_dot_product_attention,normalize,...}` | ✅ |
| `optim.AdamW/SGD` | `optim::{AdamW,SGD}`（解耦 wd、bias correction；AdamW 全 device 时走融合 HIP kernel，SGD 仍 host math；`clip_grad_norm_` device 归约+缩放） | ✅ |
| `state_dict` | 内存版 + MFSD 二进制文件（往返测试） | ✅ |
| 广播 / matmul batched | PyTorch 广播规则，matmul 2D+batched（f32；bf16 GEMM 含 batched/trans_a） | ✅ |
| ROCm 前向 dispatch | 全部框架算子走手写 HIP（含融合链、bf16 GEMM WMMA/MFMA/tiled 选择） | ⚠️ 未上 GPU 验证 |
| Trainer（HF） | `train::{Trainer,TrainConfig,LrScheduler}` + `data::{BinTokens,BatchSampler}`，见 TRAINING.md | ✅ CPU 实跑，ROCm 待卡空验证 |
| generate（HF） | `inference::{generate,generate_batch,SamplerConfig,MoreLFlashCache}`，见 INFERENCE.md | ✅ cache 等价 1.19e-7 |
| ROCm backward | f32 全算子 device backward；bf16 Linear 反向由 bf16 GEMM 组合；bf16 norm/silu 反向内核已写（f32 梯度出） | ⚠️ 未上 GPU 验证 |

与 PyTorch 的明示偏差：中间张量保留 grad、图总是保留（二次 backward
再累积）；形状错误 panic（对齐 PyTorch 抛异常）；`named_parameters()`
无 prefix 参数，组合用 `named_parameters_prefixed`；train/eval/to/
load_state_dict 为 `&mut self`。

## 内置最新 MoreL

`models::MoreLFlash` 忠实复刻当前最新版 decayaf
（`morel-bakeoff/model.py`，arch `delta2-hybrid2-decayaf`，heads 16）：
vocab 32768、d 1024、20 层（奇数层 Transformer、偶数层 delta）、
ffn 2816、chunk 128、tied head，**总参数 290,743,296**。
alpha 下限 0.9（NaN 修复）、beta×0.95、taps 局部卷积、wg 门控 SwiGLU
均按源码移植，tiny 配置与独立 numpy 复刻数值对照 max diff 1.8e-7。
注意：model.py 滑动窗口名单不含 decayaf，Transformer 层实际是全因果
注意力（非滑动窗口），实现以代码为准。
扩展点：`MoreLFlashConfig` 的 `transformer_every`（层配比）、
`alpha_floor`、`beta_scale`，示例见 `examples/improve_morel.rs`；
从零写架构见 `examples/custom_arch.rs`。

## 手写 ROCm 算子（kernels/hip/）

rms_norm / fused_add_rms_norm / silu_mul / softmax（f32+bf16，
含 bf16 反向）、shared-memory tiled GEMM（f32/bf16，trans_a/
trans_b/batched）、WMMA（gfx1100）/ MFMA（gfx942）bf16 矩阵
GEMM（双缓冲 LDS、向量化 panel load、shape 分档 tile、trans_a/
batched；dispatch 按 arch+shape 选择，10001 不支持时回退 tiled
并 debug 记日志）、融合 delta chunkwise（单核前向+伴随反向）、
FlashAttention 分块前向+反向、融合 cross-entropy（online
logsumexp 不物化 probs）、grad clip 归约/缩放、融合链
（qkv_tanh_split_heads / split_silu_mul / tap_conv / rope_bhtd /
sigmoid_affine / delta_chunk_prepare，均含 backward 且已接进
MoreLFlash forward）、fused AdamW、embedding、RoPE、广播逐元素、
归约/形状 ops、cross_entropy、三角求解、朴素 causal attention
（online softmax）、delta-rule 递推（state 驻 LDS，dh≤64）。
纯手写，不用 Triton、不委托 rocBLAS/MIOpen/ATen。
**HIP 已真 hipcc 编译通过、尚未在 GPU 运行**（W7900D gfx1100
三文件 exit 0，2026-12-16），今晚验证顺序见 ROADMAP 与
`examples/rocm_train_step.rs` 头注释。

## 本阶段交付与未实现清单（诚实版，2026-12-16 整合定版）

已完成（代码接线完成、CPU 测试对齐；**HIP 已真编译、未上 GPU
运行，无性能数字**）：

1. 持久 device buffer + grad 同 device + f32 全算子 device
   backward（matmul/广播/unary/silu_mul/rms_norm/
   fused_add_rms_norm/softmax/CE/embedding/RoPE/形状 ops/三角
   求解；SDPA 与 delta 由组合形式微分）；stream 透传 + GraphExec
   捕获/回放 API。
2. bf16 真存储 + cast；bf16 norm/silu/fused_add_rms_norm 前向；
   bf16 GEMM dispatch（WMMA gfx1100 / MFMA gfx942 / tiled 回退，
   arch 由 build 期 MOREL_FLOW_ARCH 注入）；bf16 Linear autocast
   路径（`functional::linear_bf16`，主权重 f32→bf16 cast→GEMM→
   f32 出，dA/dW 由 bf16 GEMM 组合，dW f32 累加），模型侧
   `MoreLFlashConfig::bf16_linear` 开关（默认关）。
3. 融合链六件套（含 backward）接进 MoreLFlash forward，CPU
   数值与融合前实现逐位对齐（tiny loss/梯度范数容差 1e-6 测试
   钉住）；const 表/state 改 device 构建（zeros_on、prepare
   内核生成掩码），forward 无 const 上传。
4. fused AdamW：param/grad/moments 全 device 时走 HIP kernel
   （moments 为 device Tensor），否则 host 参考 math；bias
   correction 与 CPU 参考共用 `adamw_ref`。
5. 端到端示例 `examples/rocm_train_step.rs`：tiny ROCm vs CPU
   loss/grad/AdamW 步 PASS/FAIL + 训练吞吐 JSON（BENCHMARK.md
   口径，合成 token 注明）。

本轮新增已完成（2026-12-16 夜，代码+CPU 验证，GPU 待验）：
训练模块（Trainer/scheduler/.bin 数据/MFCK checkpoint/eval，
tiny loss 4.170→1.347）与推理模块（generate/delta 常数状态+
KV cache/采样器/tokenizer，cache 等价 max diff 1.19e-7），
详见 TRAINING.md / INFERENCE.md；以及
完整 delta chunkwise 融合核前向+反向（开关 `fused_delta`，
CPU 参考有限差分 gradcheck 通过）；GEMM 双缓冲/向量化/分档/
trans_a/batched + bf16 权重缓存（版本失效）；bf16 norm/silu/
fused_add/split_silu 反向内核；融合 CE（开关 `fused_ce`）；
FlashAttention 前向+反向（开关 `flash_attention`）；caching
allocator（分桶复用/统计/capture 守卫）；grad clip device 核
+ `optim::clip_grad_norm_`。三开关默认关，组合路径为默认/
对照，GPU 对齐（rocm_bench 新增对齐项）后启用。
2026-12-18 接线补齐：三开关 + GEMM epilogue（残差/bias/
bf16-out，wo 与 ffn_down 残差点 + bf16 split-SwiGLU 链）已
暴露到 `TrainConfig`/`train_morel`（`--fused` 等，默认关，
`MOREL_FLOW_GEMM_EPILOGUE` 可 A/B）；ids/targets 双缓冲
预上传进 Trainer 主循环（默认开，ROCm pinned staging +
async H2D，无 pinned 明确标注 pageable），launch 审计的
融合+优化列自此 Trainer 可达（开关全开时）。

未完成（距 30k 的缺口，按预期影响排序）：

1. **GPU 正确性验证 + 吞吐实测**（一切的前提）：WMMA/MFMA
   fragment 布局、融合核、backward 均未上卡对齐；卡空后先跑
   `rocm_bench` + `rocm_train_step --check`（含 fused 变体），
   再 `--train --fused` 测 tok/s。HIP 7.16 真编译已发现并修复
   bf16 类型名问题（uint16_t/uint32_t 打包位运算）。
2. **bf16 全程化剩余**：bf16 变体融合链（qkv split/tap conv/
   RoPE）、fused_add_rms_norm 与 split_silu_mul 的 bf16 反向
   接线（内核+dispatch 已备，待 functional 一线）、bf16 logits
   融合 CE 接线、attention/delta 内部 bf16 化评估。
3. **HIP Graph 整步捕获**：allocator 与 ids/CE targets
   双缓冲预上传持久 buffer 已就绪（Trainer 主循环在用）；
   仍需 Trainer 捕获路径接线、clip norm readback 移出捕获区、
   真卡 capture/replay 语义验证。小链 capture/replay 已进
   rocm_bench。
4. fused AdamW 单 kernel 全参数；FlashAttention 长序列 split；
   fp16、分布式、完整 PyTorch API 复刻（本轮明确不做）。
