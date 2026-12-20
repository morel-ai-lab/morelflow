# MoreLFlow 缺失审计（GAPS）

审计基线：HEAD `709e6d0`（2026-12-17），审计日 2026-12-18。范围：全仓
`src/`、`crates/morel-flow-infer/`、`kernels/hip/`、`examples/`、
`scripts/`、`benchmarks/`、`tests/` 与 `docs/`（ROADMAP / FRAMEWORK /
TRAINING / INFERENCE / BENCHMARK / ROCM_VALIDATION / LAYERS / STABILITY /
ARCHITECTURE）+ 根 `README.md` + 子库 README。方法：标记 grep
（TODO/FIXME/unimplemented!/todo!/未实现/未验证/not implemented/future
work/NotImplemented）逐条定位（附录 A），再把文档的已实现/未实现声称与
代码实际接线逐项核对（§3）。本文件只记录，不改代码；推理子库
（`crates/morel-flow-infer/`）与 torch_compat 区域只审计记录。
注：HEAD 上不存在 `torch_compat` 模块/目录（全仓 grep 无此标识），
与 PyTorch 的兼容面目前是 `src/torch_import.rs` +
`scripts/convert_torch_ckpt.py` + 文档对照表；并行线若正在新建
torch_compat，本审计未覆盖其未提交内容。

> 接线更新（2026-12-18，接线补齐线）：G3 已落地——fused 三开关 +
> GEMM epilogue 暴露到 `TrainConfig`/`train_morel`（默认关待真卡
> 对齐），epilogue 模型层接线（wo/ffn_down 残差、bf16-out
> gate_up/gate/up + bf16 split-SwiGLU 链，env A/B），pinned
> 双缓冲预上传进 Trainer 主循环（默认开，staging 如实标注），
> FRAMEWORK allocator 自相矛盾与 README 测试数/结构已修（D1/D10/
> D17 关闭）。剩余：全部 GPU 真卡验证、Graph 进 Trainer、bf16
> 全程化剩余、RCCL、chunked head+CE。
>
> 整合更新（2026-12-18，GPU 优化+补齐线）：本轮已落地 rpath 修复、pinned memory 接入、Muon、gradient checkpointing、DDP 基础（CPU 模拟）、eval 并行、epoch shuffle、GEMM split-K/panel 置换/epilogue API、delta/flash/CE/optimizer 向量化、allocator 策略、Graph 默认化判据、--train loss、occupancy 采集。下表「本轮在做」中对应项状态以此为准；全部 GPU 项仍待真卡验证，epilogue 模型层接线、RCCL、chunked head+CE 仍未做。

状态图例：

- **待真卡验证**：代码已写、CPU 侧已对齐，但从未在 GPU（或目标机）上
运行验证；在此之前不许声称正确性/性能。
- **本轮在做**：并行工作线正在补（GPU kernel 优化、rpath、pinned、
Muon、gradient checkpointing、DDP 基础等），本审计只标注不重复排期。
- **待做**：确认缺失、未排期或排期在真卡验证之后。
- **明确不做**：有意不做，理由写明；不是遗漏。
- **已补（文档过期）**：代码已实现，文档/注释仍写未做或旧状态，需改文档。

## 1. 摘要

- 标记 grep：`TODO|FIXME|XXX|HACK|unimplemented!|todo!` 全仓 **0 处**；
含「未实现/未验证/not implemented/not yet/placeholder/stub/WIP」的
行共 59 处（附录 A 逐条）；`future work` 8 处；`NotImplemented`
标识符 31 处（多为设计内的显式报错与形状上限，见附录 A.3）。
即：缺失没有藏在 TODO 里，而是散在文档诚实清单、代码注释与
「内核已写但未接线 / 已接线但默认关 / 默认关且 Trainer 不暴露」
这三类半成品状态里——这是本次审计的主要发现形态。
- 总表（§2）共 **46 项**：待真卡验证 9、本轮在做 8、待做 14、明确不做 7、已补（文档过期）8（按主状态计）。影响排序：真卡验证与 30k 口径
在最前，其次是「切换到 MoreLFlow 训练」路径上的接线缺口
（Trainer 不暴露 fused 开关、无 graph、无 pinned、bf16 非全程），
再其次是部署面（SporePiece BPE 缺失使 HTTP 服务只能 byte
tokenizer）与工程化（CI、许可证）。
- 文档与代码不一致共 **18 处**（§3，D1–D18），其中文档说未做但
代码已做的占多数（文档落后于 12-16 夜的 30k 路径落地），也有
文档声称已接线但实际未接/默认关的（D2、D3、D17）。
- 测试现状：`cargo test --workspace -- --list` 列出 248 个测试
（含 2 个 `#[ignore]` 的 mmap RSS 基准，`src/data.rs:2141,2255`）；
README 仍写 126 个（D10）。

## 2. 总表（按影响排序）

| # | 缺失项 | 位置 | 影响 | 状态 |
|---|---|---|---|---|
| G1 | 全部 HIP 内核从未在真卡运行：79 个 `extern "C"` 入口（Rust FFI 与 HIP 定义各 79、无单边缺失）只做过 hipcc 编译（gfx1100）与 host stub 语法/符号检查；WMMA/MFMA fragment 布局、delta lean/default、打包 optimizer、graph 语义、allocator 长跑均未对齐 | `kernels/hip/*.hip`、`src/rocm.rs`；验证套件 `scripts/rocm_validate.sh`、`examples/rocm_train_step.rs --check`（82 用例）、`examples/rocm_bench.rs` 已备 | 一切 GPU 正确性与 30k 声称的前提；切换训练前必须全过 | 待真卡验证 |
| G2 | 30,000 tok/s 硬目标未达成、无任何 GPU tok/s 实测；PyTorch 基线 18k 口径未同配置复测（日志里 18k 是逐 block compile 的 seq2048 数字，eager 数字查不到）；MFU 峰值 106 TFLOPS 是估算待大 GEMM 校准 | `docs/BENCHMARK.md` 对照表全「待测」；`benchmarks/pytorch_rocm_baseline.py` | 验收线本身；分母（eager/compile）不定则 1.67× 无意义 | 待真卡验证 |
| G3 | Trainer 不暴露 fused 开关与 graph：`TrainConfig` 无 `fused_delta/flash_attention/fused_ce` 字段，`Trainer::new` 只映射 `bf16`（`src/train.rs:82-126,440-453`），三开关默认关（`src/models.rs:184-187`）；`examples/train_morel.rs` 也无 fused/graph/prefetch 参数。fused 路径只有 `rocm_train_step --train --fused` 能测，真实训练入口跑的是组合路径（launch 审计 308k vs 23k/step） | `src/train.rs`、`examples/train_morel.rs`；对照 `docs/TRAINING.md` 未提此事 | 即使真卡验证 fused 达标，切换后的真实训练也吃不到；launch 审计的「融合+本阶段」口径与 Trainer 实际路径不一致 | 已接线（2026-12-18，默认关待真卡对齐启用） |
| G4 | bf16 非全程：模型只有 Linear 走 bf16 GEMM，norm/delta/attention/CE 与全部融合链（qkv split、tap conv、RoPE、sigmoid_affine、delta_chunk_prepare）仍 f32；bf16 变体融合链内核不存在；bf16 logits 融合 CE 内核已写（`src/rocm.rs:3973,4001`）但模型 logits 是 f32、未接线；`fused_add_rms_norm`/`split_silu_mul` 的 bf16 反向内核已写（`src/rocm.rs:3786,3890`）但 functional/tensor 未接线，前者反向仍 panic NotImplemented（`src/functional.rs:125-128`） | `src/models.rs:87-95`、`src/functional.rs:104-135`、`src/tensor.rs:84-105` | cast 流量 282 launch/mb（BENCHMARK 审计）消不掉；30k 的主要剩余缺口之一 | 本轮在做（GPU kernel 优化线） |
| G5 | 无 pinned-memory API：host 拷贝是同步 pageable `hipMemcpy`；`data::PinnedStaging` 只有 pageable 回退实现（`src/data.rs:1518-1552`，trait 注释写明等 rocm 侧 API）；Trainer 每 micro-batch 用 host ids 走 `forward_with_loss`（`src/train.rs:1006-1014`），预上传 `PreuploadedBatch` 只在 bench/graph-check 用，`RocmIdsUploader`/`DoubleBufferUploader` 无训练侧消费者 | `src/data.rs:1360-1660`、`src/train.rs:1006` | 真实数据 H2D 不能与计算重叠、可能 stall；合成短跑吞吐不含此成本，达标≠真实训练达标 | 已接线（2026-12-18 双缓冲进 Trainer；真卡 overlap 待验） |
| G6 | build.rs 不发 rpath：pip SDK 前缀不在 loader cache 时二进制启动报 `libamdhip64.so: cannot open shared object file`（本地 stub 已复现），靠 `rocm_validate.sh` 注入 `LD_LIBRARY_PATH` 兜底 | `build.rs`（只有 link-search/link-lib，无 `rustc-link-arg` rpath）；`docs/ROCM_VALIDATION.md` 风险 7 | 上卡当天第一步就可能卡在 loader；非脚本路径（手动跑 example）无兜底 | 本轮在做（rpath 线） |
| G7 | Muon 优化器未移植（Newton-Schulz + 33× lr 分组）；Trainer 只有 decay/nodecay 两组 AdamW，embedding 参与 decay 是 bakeoff 非 Muon 路径口径 | `src/train.rs:483-484`、`docs/TRAINING.md:374-375` | bakeoff `--muon` 臂无法在 MoreLFlow 复现/接替 | 本轮在做（Muon 线） |
| G8 | Gradient checkpointing 未做：autograd tape 保留全部层激活，组合 SDPA 还保留 `[B,H,T,T]` scores/probs；seq/micro 上限受显存硬约束 | `src/tensor.rs:38-49`、`docs/TRAINING.md:378-379` | 长序列（seq4096 次口径）显存峰值；与 flash_attention 默认关叠加更明显 | 本轮在做（gradient checkpointing 线） |
| G9 | 分布式/多卡未做：`Device` 只有 `Cpu/Rocm` 无设备序号（`src/tensor.rs:169-172`），无 DDP/FSDP/all-reduce，单卡单进程；checkpoint 单写者假设 | `src/tensor.rs:169`、`docs/TRAINING.md:376`、`docs/STABILITY.md` 未做清单 | 多卡扩展与大模型路线受限；当前 0.3B 单卡定位下不阻塞 | 本轮在做（DDP 基础线；FSDP 不在此列） |
| G10 | HIP Graph 整步捕获未进 Trainer：`capture_graph`/`GraphCapturePlan`/`PreuploadedBatch` 已落地且有 tiny graph-check，但 Trainer 无捕获路径；clip norm readback 与 loss 读数必须在图外；描述符表 LRU 上限 32，活 graph 引用的表被淘汰复写会污染 replay（host stub 已复现三连 miss） | `src/rocm.rs:4765`、`src/tensor.rs:961-1200`、`docs/BENCHMARK.md` Graph 节、`docs/ROCM_VALIDATION.md` 风险 4 | launch 收益上限约占 30k step 的 1.3–2.6%，价值在消除 host 抖动；风险在 replay 污染 | 待真卡验证（语义）+ 待做（Trainer 接线） |
| G11 | 完整 SporePiece 32K BPE tokenizer 未实现：只有 `ByteTokenizer`（与 32K 词表不匹配）与 `VocabFileTokenizer`（最长匹配、非 BPE、无 unk 回退）；推理子库 HTTP 服务因此只能 byte 编码文本（`crates/morel-flow-infer/src/server.rs:25-27,1358`），与真实 0.3B 权重不匹配 | `src/inference.rs:806-920`、`docs/INFERENCE.md:163-176` | 部署面最大缺口：服务/CLI 的文本进出对真实模型是错的，只能喂 token id | 待做 |
| G12 | Checkpoint 内存峰值：MFCK load 整文件读入（`src/train.rs:1765` `fs::read`，3.5GB Vec + 解析复制）；save 虽流式写，但 `state_dict()`/`moments()` 各复制一份权重/moments；MFSD load（`src/nn.rs:572`）与 MFQI load（`crates/morel-flow-infer/src/model.rs:828`）同样整文件读入 | `docs/STABILITY.md` 未做清单 | 小宿主存/读档瞬间数 GB 峰值；与 mmap 数据的 MB 级 RAM 定位不一致 | 待做（流式 load + 借用式存档接口） |
| G13 | PyTorch 接替链未闭环验证：回滚 `ckpt.pt` 未被真实 `torch.load` 验证（本地无 torch，只用自写受限解析器复验）；PyTorch vs MoreLFlow 同批次 resume loss 曲线未对照；lr 计划（峰值/warmup/horizon/min_ratio）不在 ckpt 内、须操作者外传，step3553 反推偏差 0.38% 说明候选参数非真值 | `docs/TRAINING.md` 接替节、`src/torch_import.rs`、`scripts/convert_torch_ckpt.py` | 切换与回滚两条路都差最后一步实证；超参填错会静默改变 lr 曲线（有 `--strict-lr` 守卫） | 待真卡验证（含 torch 机器验证） |
| G14 | 数据顺序不可复现 PyTorch 续训：gen_state（5056B）原样保存/回滚，但 sampler 是 splitmix64、无法消费 torch MT19937 状态，导入时用 seed 重播种；gen_state 不被 MoreLFlow 推进 | `docs/TRAINING.md` 已知差异 | 切换后窗口序列与 PyTorch 续训逐批不同（分布一致）；回滚后 PyTorch 从导入点 RNG 继续 | 明确不做（等价消费 MT19937 状态成本高于收益；差异已明示，靠同批次对照验收） |
| G15 | 每 micro-batch 同步点：`loss.item()` 同步下载（device 侧 loss 累积未做，`src/train.rs:1009-1013`）、clip 后 grad_norm readback 一次；`--train` bench 不打印 loss、短跑不能自证稳定性 | `src/train.rs:1012`、`docs/ROCM_VALIDATION.md` 缺失接口 | 同步占比待 profile 实测；bench 达标不能证明 loss 有限 | 待做（device 累积）/ 待真卡验证（占比） |
| G16 | FlashAttention 限制：长序列 split 未做（seq4096 次口径更依赖）；`dh>64` 直接 NotImplemented（`src/rocm.rs:4047,4097`）；dq 用原子、末位不确定；默认关 | `src/rocm.rs:4034-4136`、`docs/ROADMAP.md` M3 | 长序列注意力仍物化或受限；确定性弱于组合路径 | 本轮在做（GPU kernel 优化线，含 split 评估） |
| G17 | Delta 融合核限制：`dh>64` 或 `chunk>128` NotImplemented（`src/rocm.rs:4163,4229`）；LDS 按编译期最大值（chunk128/dh64）分配、小形状 occupancy 不改善（templated 小形状实例化未做，`src/gemm_select.rs:439-443`）；default LDS ~57KB 大概率 1 block/CU、lean 寄存器压力未验；dbeta 原子末位不确定 | `kernels/hip/morel_flow_kernels.hip` delta 节、`docs/ROCM_VALIDATION.md` 风险 2 | 形状泛化与 occupancy；当前 decayaf 形状（dh64/chunk128）在支持内 | 待真卡验证（占用）+ 本轮在做（kernel 优化） |
| G18 | GEMM 选择未调参：分档 tile/阈值全是启发式（`src/gemm_select.rs:36-43` 明示非实测）；无内核自动调参表（arch×shape，ROADMAP 未勾）；gfx940/941、gfx1101-1103、gfx1150+ 故意回落 tiled；f32 无矩阵核；ragged/小形状回落 tiled | `src/gemm_select.rs`、`docs/ROADMAP.md:77` | GEMM 占 FLOPs ~85%+，分档错位直接吃 30k 余量 | 待真卡验证（调参）+ 待做（自动调参表） |
| G19 | Allocator 诊断缺口：size-class 分桶、无 split/coalesce，形状 churn 滞留 cached 块抬高峰值；只有 stats 快照、无碎片/峰值随时间报告；缺各桶计数、最大 cached 块、分配失败计数、hipMemGetInfo 设备总/空闲 | `src/rocm.rs:1058-1150`、`src/stability.rs:976`、`docs/STABILITY.md` 接口缺口 | 长跑显存泄漏/碎片只能靠 live 增长粗判；与 PyTorch 并行验证时 OOM 归因难 | 待做 |
| G20 | 构建/运行时 arch 一致性：dispatch 按 build 期 `MOREL_FLOW_ARCH` 选路、无运行时设备查询；arch 编错时 matrix 回落 tiled、其他核可能 launch 失败；matrix arch 缓存非原子（并发首调理论竞态）、前缀匹配可能误配更长 arch 名 | `src/rocm.rs:92-103`、`build.rs`、`docs/ROCM_VALIDATION.md` 缺失接口 | 错卡/错 arch 时静默降速或 launch 失败；竞态在单线程 dispatch 下低风险 | 待做 |
| G21 | 数据管线形态单一：只有扁平预 tokenize.bin 随机窗口（有放回、无 epoch shuffle）；无 packing、文档边界、多文件 shard 轮换；非 Unix mmap 回退整文件读入（`IS_MMAP_BACKED=false` 明示） | `src/data.rs`、`docs/TRAINING.md:384-386` | 与 bakeoff 口径一致是设计目标；换语料形态需外部预处理 | 明确不做（当前阶段；输入契约就是扁平.bin，与 bakeoff 对齐优先） |
| G22 | LR 调度只有 warmup+cosine：无 WSD/linear/constant-with-restarts；无 horizon 时 cosine 段保持峰值（代码注释明示） | `src/train.rs:282-323`、`docs/TRAINING.md:387-389` | 实验臂受限；bakeoff 口径内够用 | 待做 |
| G23 | EMA/SWA/权重平均未做 | `docs/TRAINING.md:388` | 评估质量手段缺失，非训练正确性问题 | 待做 |
| G24 | fp16 与 loss scale 未做：`DType` 只有 F32/Bf16（`src/tensor.rs:178-181`） | `docs/FRAMEWORK.md:145` | bf16 路线下不需要；fp16-only 硬件/对照实验做不了 | 明确不做（bf16 全程路线，fp16 无增量） |
| G25 | 完整 PyTorch API 复刻未做：算子面是 MoreL 所需子集（无 conv/pooling 等通用层，functional 无 layer_norm 入口等）；autograd 明示偏差（中间张量保留 grad、图总是保留、二次 backward 再累积）；形状错误 panic 而非 Result | `src/functional.rs`、`src/nn.rs`、`docs/FRAMEWORK.md:50-53` | 外部架构移植需补算子；偏差已明示、不静默 | 明确不做（完整复刻；按需补算子，先 CPU oracle 后 HIP） |
| G26 | SGD 仍 host math（grad 下载、参数回传，`src/optim.rs:370-396`）；Dropout mask 在 host 生成上传、无 device RNG（`src/functional.rs:496-521`） | `src/optim.rs:334`、`src/functional.rs:501` | ROCm 上用 SGD/Dropout 有同步与往返；内置模型不用 dropout、Trainer 用 AdamW，不阻塞主线 | 待做 |
| G27 | Forward-only 内核三件：朴素 causal attention（SDPA 有 grad 时走组合微分、no_grad 才走融合核）、delta recurrent、delta step 均无反向；recurrent 反向明示 future work | `src/rocm.rs:2382,2441,2506`、`src/functional.rs:456-499` | 模型实际前向是 chunkwise（有反向），不阻塞训练；直接用这三个核做可微计算会 panic/绕组合 | 明确不做（recurrent 反向；chunkwise 已覆盖模型路径，step 是 decode 路径） |
| G28 | 形状上限散在代码、文档未汇总：通用核 ndim≤6（`src/rocm.rs:2541,2790`）、batched GEMM ≤4 batch dims 且 batch≤65535（`src/rocm.rs:2007,2014,2982,2989`）、triangular_solve batch≤65535、gridDim.y≤65535、flash/delta 见 G16/G17；超限报 NotImplemented（语义上是 Unsupported，错误类型借用） | `src/rocm.rs` 各 wrapper | 自定义架构撞上限时才发现；错误分类误导排查 | 待做（文档汇总 + 错误类型细分） |
| G29 | 主库推理缺口：chunkwise prefill 未实现（逐 token 步进，`src/models.rs:2082`）；KV cache 每步 `cat` 增长 O(T) 拷贝、无预分配/分页；`generate_batch` 仅等长、无 padding/mask；无 beam search、logits_processor 链、stopping criteria 对象、连续批处理 | `src/inference.rs`、`src/models.rs:2040-2100`、`docs/INFERENCE.md:209-218` | 主库 generate 是正确性/演示定位；部署走子库（已有分块 prefill/投机/量化），但子库同样无 padding/beam/连续批 | 待做（beam/padding/连续批）；chunkwise prefill 与 KV 预分配属性能项、GPU 验证后排 |
| G30 | 推理子库目标未实测：4 核 4GB 上 0.3B 量化 decode ≥100 tok/s 与超越 llama.cpp 均未在目标机测；开发 VM medium int4 隐含带宽约 2.6 GB/s、离所需 16.4 GB/s 差约 6×（共享配额争抢占大头）；量化精度（困惑度）未测、group scales 用 f32（4.5 bpw） | `crates/morel-flow-infer/README.md` 实测表与差距分析 | 部署卖点未证；单通道 DDR4 贴线无余量已算账明示 | 待真卡验证（目标机实测；此处为真机非真卡） |
| G31 | 推理子库服务限制：无认证（默认绑 localhost，非 loopback 暴露即裸奔，CLI 有警告）、无 TLS/HTTP2/keep-alive、chunked transfer 不支持（`server.rs:982`）、`n!=1` 拒绝、chat 只支持 text content parts、默认 temperature=0 与 OpenAI 默认不同、max_tokens 有 cap | `crates/morel-flow-infer/src/server.rs:13-70,1209,1344` | 本地推理定位可接受；对外服务需反代补 auth/TLS | 明确不做（TLS/auth/HTTP2，靠反代；其余限制已在模块文档明示） |
| G32 | 长稳未上卡：显存监控/回滚/关机存档在真卡行为未测；信号粒度是步边界（一步+存档分钟级、无步内中断）；watchdog 备份整文件复制、无增量/异地同步；告警默认只打 stderr（回调接口已预留、整合层未接 log/推送）；statvfs 看不见容器配额（靠 override 注入） | `src/stability.rs`、`scripts/watchdog.py`、`docs/STABILITY.md` 未做清单 | 半夜崩了的恢复路径在 CPU 故障注入全过、GPU 侧未证 | 待真卡验证 + 待做（告警接线） |
| G33 | CI 缺失：无 `.github/workflows`，CPU 测试不常驻、GPU 测试无机器跑；`cargo test --workspace -- --list` 当前 248 个测试靠手动 | 仓库根（无 CI 配置）；`docs/ROADMAP.md` M4 未勾 | 回归靠人肉；并行线合并时无自动门禁 | 待做 |
| G34 | 许可证未定：无 LICENSE 文件、Cargo.toml 无 license 字段，README 写「许可证待定，暂未开源发布」，ROADMAP M4 待定 | `README.md:49`、`Cargo.toml` | 开源发布与外部贡献阻塞；与 MoreL 其他组件的 MOL 口径待统一决策 | 待做（待 Simalth Wang 定） |
| G35 | Profiling 工具链半成品：`--profile` 的 host_dispatch 是 host enqueue 时间非 kernel 时间、HBM 字节是下界估算；rocprof 采集靠手动命令、验证脚本不采集寄存器/LDS/occupancy；launch 审计 23,105/step 是静态推导待计数器核对 | `src/tensor.rs:238-490`、`docs/BENCHMARK.md` Profiling 节、`docs/ROCM_VALIDATION.md` 缺失接口 | 瓶颈归因在真卡首测时工具不顺手 | 待真卡验证 + 待做（脚本采集） |
| G36 | shared-memory 缓存残差行（cols≤8192）等融合微优化未做；softmax 标量路径（float4 向量化未合并）；fused CE 是标量 online logsumexp、不向量化 logits load（注释已更正、收益可能低于预期） | `docs/ROADMAP.md:48`、`docs/ARCHITECTURE.md:54-55`、`docs/ROCM_VALIDATION.md` 风险 9 | bench 数字出来后再排的优化项 | 本轮在做（GPU kernel 优化线评估） |
| G37 | 文档过期群（详见 §3 D1/D4/D5/D6/D9/D10/D11/D12/D15/D16）：FRAMEWORK 同页自相矛盾（说无 caching allocator、后文说已落地）、ARCHITECTURE/BENCHMARK 头部仍写「HIP 未编译」、benchmarks/README 写 grad clip 未实现、INFERENCE 前半写投机/量化未实现而后半子库已实现、README 测试数/结构图落后 | 各文档（§3 逐条） | 读者（含未来的自己与并行线）按旧文档排期会重复造轮子或误判状态 | 已补（文档过期，待整合者改文档） |
| G38 | 代码注释过期群（§3 D7/D8/D13/D14）：rocm.rs 三处 bf16 反向「not implemented」但内核已在同文件下方；tensor.rs 头注释「No caching allocator yet / CPU plain loops」；models.rs 头注释「fused delta 不存在 / fused_add 未接线」；train.rs 头注释把 memmap 列入未实现；kernels 头注释把 FlashAttention/bf16 反向列 roadmap | `src/rocm.rs:1804,1833,1864` 等 | 同 G37，且注释是并行线最先读的「现状」 | 已补（文档过期） |
| G39 | README 结构图与入口落后：未列 `src/stability.rs`、`src/torch_import.rs`、`src/log.rs`、`src/cpu_simd.rs`、`crates/morel-flow-infer/`、`scripts/`（convert/watchdog/rocm_validate）、examples 的 cpu_bench/import_torch_ckpt/soak；docs 列表未列 LAYERS/STABILITY/ROCM_VALIDATION/ARCHITECTURE/GAPS | `README.md:74-99` | 新读者找不到长稳/接替/验证入口 | 已补（文档过期） |
| G40 | ROADMAP 勾选状态落后：M2「fused_add/split 待 functional 接线」仍未接（属实）但 M3 多项 `[~]` 已实际落地更多（打包 AdamW/clip、预上传、graph 小链）；「单 kernel 全参数 AdamW 未做」已不属实（打包后每 optimizer 组一 launch，Trainer 两组共 2 launch，launch 审计按 1 计、与 Trainer 实际差 1） | `docs/ROADMAP.md:33-84`、`src/optim.rs:254-332`、`src/models.rs:455-460` | 路线图不能当现状表用 | 已补（文档过期）+ 审计口径小差待修 |
| G41 | FRAMEWORK 未完成清单第 3 项过期：「仍需 ids/targets 预上传持久 buffer」已落地（PreuploadedBatch + forward_with_loss_preuploaded + graph-check），剩的是 Trainer 接线与真卡语义（见 G3/G10） | `docs/FRAMEWORK.md:141-143` | 同 G37 | 已补（文档过期） |
| G42 | INFERENCE 文档自相矛盾：前半「未实现：speculative decoding、量化」与后半子库节（投机/量化/KV int8 已实现）并存，未标明前者仅指主库；主库 prefill 逐 token 与子库分块 prefill 的区别靠读者拼 | `docs/INFERENCE.md:209-218` vs `237-294` | 误判部署能力 | 已补（文档过期，需加范围标注） |
| G43 | LAYERS 文档未提：Trainer fused 开关不暴露（G3）、data 的 PrefetchSampler/MmapTokens/RocmIdsUploader、stability/torch_import 在分层中的位置；L2 表格 data 只列 BinTokens/MemoryTokens/BatchSampler | `docs/LAYERS.md:19-21,102-110` | 分层图不完整 | 已补（文档过期） |
| G44 | TRAINING 文档未提：PrefetchSampler 需显式 `train_steps_prefetch`（`train()`/`train_steps()` 走同步采样，`src/train.rs:784-843`）、fused 开关不可达（G3）、ids 每 mb host 上传（G5）；「device 侧 loss 累积未做」已写但同步点全貌（clip readback）未并列 | `docs/TRAINING.md`、`src/train.rs:784` | 按文档跑真实训练的性能预期偏乐观 | 已补（文档过期） |
| G45 | 小瑕疵：`bench_infer.rs:159` unused mut warning（cargo test 构建时出现）；MFCK 带 MFEX 扩展段时旧版读取器报 trailing bytes（前向兼容靠报错、无版本协商）；`examples/rocm_bench.rs` 无 rocm feature 时是 stub（已明示、脚本不误读为 PASS） | `crates/morel-flow-infer/examples/bench_infer.rs:159`、`docs/TRAINING.md` 导入校验节 | 低 | 待做 |
| G46 | CPU 侧已知取舍：不写死 target-cpu（AVX512 路径需 rustc≥1.89、旧工具链回落 AVX2，build.rs 探测）；多线程数字在共享配额 VM 波动 20–40% | `build.rs:emit_avx512_cfg`、`docs/BENCHMARK.md` CPU 节 | 目标机若工具链旧则少一档 SIMD；已明示非隐藏 | 明确不做（写死 target-cpu；运行时分发已覆盖） |

## 3. 文档与代码不一致（逐条）

方向标注：= 代码已做、文档说没做/旧状态；
= 文档说已接线/已完成、代码实际未接或默认关；
= 同一文档前后不一。

- **D1** `docs/FRAMEWORK.md:16-20` 写「尚无 caching
allocator（每算子输出新分配）」，同页后文（:128-137）写 caching
allocator 已落地。代码：已落地（`src/rocm.rs:1058-1150` 分桶复用/
统计/capture 守卫）。前段是旧文未删。
- **D2** `docs/FRAMEWORK.md:48` 与 ROADMAP M2 写 bf16
norm/silu 反向「已写/已接线」——属实（`src/tensor.rs:2609,3352`
接线）；但 fused_add/split_silu 的 bf16 反向只有内核
（`src/rocm.rs:3786,3890`），functional 层 fused_add bf16 反向
仍 panic（`src/functional.rs:125-128`），split_silu bf16 前/反向
在 tensor 层无消费者。ROADMAP 写「待 functional 一线接线」属实，
FRAMEWORK 未完成清单第 2 项也属实；不一致在 rocm.rs 注释（D7）。
- **D3** 多处文档以「融合开关默认关、GPU 对齐后启用」
描述 fused_delta/flash/CE，但没写 Trainer 根本不暴露这三个开关
（G3）：对齐后也无处启用，除非改代码或用 with_model 预置。
`docs/TRAINING.md` 全文未提 fused 开关。
- **D4** `docs/ARCHITECTURE.md:59-60`「HIP 尚未真编译/
上 GPU」、:56-58「整步 Graph 还差 caching allocator 与 ids
预上传」、:52-53「bf16 全程化（…batched/trans_a GEMM、权重缓存）
是已知缺口」——三项均已落地（真 hipcc 编译 2026-12-16、
allocator+预上传+graph-check、batched/trans_a+权重缓存）。
ARCHITECTURE 是全仓最旧的文档（最后改动 dc5b31a）。
- **D5** `docs/BENCHMARK.md:10-12`「HIP 内核尚未在 GPU
编译运行」与 README/FRAMEWORK「已真 hipcc 编译通过、未上 GPU
运行」矛盾；前者应为「已编译、未运行」。
- **D6** `benchmarks/README.md:54`「grad clip 未实现，
optimizer 段只有 AdamW」——代码已实现 device 打包 clip
（`src/optim.rs:418-485`、`examples/rocm_train_step.rs:1547`
调用），BENCHMARK.md 正文也已按已实现写。benchmarks/README
最后改动同为 dc5b31a。
- **D7** `src/rocm.rs:1804,1833,1864` 三处
「Backward: not implemented (bf16 backward is future work)」与
`src/rocm.rs:45-48` 头注释「bf16 norm/silu kernels forward-only」
——反向内核与 wrapper 就在同文件 `3735-3920`，rms/silu 已接线
tensor 层。注释未随 30k 路径更新。
- **D8** `src/tensor.rs:47-49`「No caching
allocator yet: every op output is a fresh hipMalloc/hipFree」、
:76-78 把 caching allocator 与 graph capture 列为「path there」
未来项、:6-8「CPU kernels are plain reference loops, intentionally
not performance-tuned」——allocator/graph 已落地，CPU 已有
cpu_simd 优化与 BENCHMARK CPU 实测。同文件:100-102 又写 bf16
反向已落地，与:86-87「fused_add_rms_norm backward is explicit
NotImplemented」并存（后者对 functional 接线属实、对内核不属实，
需分清层次）。
- **D9** `src/models.rs:81-85`「a complete fused
chunkwise delta kernel does not exist yet」「fused_add_rms_norm is
not wired here」——融合 delta 核已写（开关 `fused_delta`），
fused_add 已在 `src/models.rs:711,836` 接线。
- **D10** `README.md:30,55` 测试数 126（112 lib + 14
集成）；实际 `cargo test --workspace -- --list` 为 248 个
（src 168 + 子库 49 + tests 30 + examples 3 个 `#[test]` 注解，
含 2 ignored）。README 状态节日期停在 2026-12-16，未含
mmap/验证套件/接替转换器等 12-17 落地项（TRAINING/
ROCM_VALIDATION 已更新）。
- **D11** `docs/INFERENCE.md:212-213` 未实现清单含
speculative decoding 与量化，:237 起子库节写两者已实现；
未标范围（主库 vs 子库）。同理主库 chunkwise prefill 未实现
（:43 属实）与子库分块 prefill 已实现并存未对照。
- **D12** `docs/ROADMAP.md:68-70`「单 kernel 全参数
AdamW 未做」——打包 AdamW 已落地（`src/optim.rs:254-332` 每组
一 launch）；:73-76「整步捕获仍被 ids/targets 逐次 host 上传
挡住（预上传持久 buffer 待 functional 接线）」——预上传已接线
bench/graph 路径，剩 Trainer 接线（G3/G10）。
- **D13** `src/train.rs:5-7` 头注释未实现清单含
「memmap」——MmapTokens 已落地且 TRAINING 有实测内存账；
同清单 Muon/distributed/grad checkpointing 仍属实（本轮在做）。
- **D14** `kernels/hip/morel_flow_kernels.hip:20-23`
头注释把 FlashAttention 前/反向、bf16 backwards 列为 roadmap
——均已在本文件下半部实现（:2420 起）；fp16 与 delta recurrent
backward 仍属实未做。
- **D15** `README.md:74-99` 结构图缺 stability/
torch_import/log/cpu_simd/子库/scripts 与多个 example/docs
（见 G39）；`src/lib.rs:28-39` 状态段同样未提 stability、
torch_import、log、子库。
- **D16** `docs/LAYERS.md` L2 数据行只列
BinTokens/MemoryTokens/BatchSampler，缺 MmapTokens/
PrefetchSampler/uploader；全篇未给 stability/torch_import 定位。
- **D17** `docs/BENCHMARK.md` launch 审计「融合+本阶段」
列（23,105/step）假设打包 clip/AdamW/预上传/seed 折叠全开，
但 Trainer 实际路径无预上传、无 fused 开关（G3/G5），且打包
AdamW 按 1 launch 计、Trainer 两组实际 2 launch（G40）。
审计表本身标了「静态推导」，但没标「Trainer 当前达不到此列」。
- **D18** `docs/ROCM_VALIDATION.md:54`「--check 共
82 个用例」与代码静态计数无法直接核对（用例由循环生成，
`push_case/eval_case` 调用点 75 处）；数字可能属实，但无测试
钉住，改用例时文档易漂移。建议由 `--check-self-test` 或脚本
输出总数字回填，而非手写。

另：文档声称与代码一致、审计确认属实的主要项（避免误报）：
30k 未达成且无 GPU 数字声称（全文档一致）；三 fused 开关默认关；
bf16 权重缓存版本失效约定；MFCK 精确续训与 CRC/原子写；
mmap 内存账与 `IS_MMAP_BACKED` 明示；子库 100 tok/s 为目标非成绩；
79 个 FFI 符号两侧一致；参数量 290,743,296 与 config 公式一致。

## 4. 附录 A：标记逐条定位

### A.1 零命中标记

`TODO`、`FIXME`、`XXX`、`HACK`、`unimplemented!`、`todo!`：
全仓（.rs/.md/.py/.hip/.h/.sh/.toml，排除 target/__pycache__）
**0 处**。

### A.2 「未实现/未验证/not implemented/not yet/placeholder/stub/WIP」59 处

代码（.rs/.hip/.h）：

| 位置 | 上下文 |
|---|---|
| `src/rocm.rs:15` | stub kernels 复现 capture miss 的注释（历史记录） |
| `src/rocm.rs:1804` | bf16 rms_norm 反向「not implemented」——注释过期，见 D7 |
| `src/rocm.rs:1833` | bf16 fused_add 反向同上（内核有、functional 未接） |
| `src/rocm.rs:1864` | bf16 silu_mul 反向同上（已接线） |
| `src/rocm.rs:2382` | 朴素 causal attention 前向 only（G27） |
| `src/rocm.rs:2441` | delta recurrent 反向未做（G27） |
| `src/rocm.rs:2506` | delta step 反向未做（decode 路径） |
| `src/rocm.rs:4366` | stub 复现 descriptor miss 注释 |
| `src/rocm.rs:4391` | stub 下 40 次 capture 重试全 miss 记录 |
| `src/rocm.rs:4763` | capture_graph「not yet run on GPU」待真卡验证 |
| `src/models.rs:2082` | chunkwise prefill 未实现（G29） |
| `src/tensor.rs:49` | 「no GPU performance claimed」+ allocator 旧注释（D8） |
| `src/tensor.rs:65` | 30k 目标 not yet measured |
| `src/tensor.rs:531` | 无 rocm feature 时 DeviceStorage 是 placeholder 类型（设计） |
| `src/data.rs:1256` | PrefetchSampler 状态注释（非缺失） |
| `src/train.rs:484` | Muon not implemented（G7，本轮在做） |
| `kernels/hip/morel_flow_kernels.hip:25` | 真 hipcc 编译、not yet run on GPU |
| `kernels/hip/morel_flow_matrix.h:53` | 同上 |
| `kernels/hip/morel_flow_adamw.h:32` | 同上 |
| `kernels/hip/morel_flow_matrix.hip:90` | host stub 语法检查说明 |
| `kernels/hip/morel_flow_matrix.hip:109` | stub 拼写说明 |
| `kernels/hip/morel_flow_matrix.hip:115` | stub 内置声明说明 |
| `kernels/hip/morel_flow_adamw.hip:15` | 真 hipcc 编译、not yet run on GPU |
| `kernels/hip/morel_flow_adamw.hip:173` | AdamW 核待 GPU 对 adamw_ref 验证 |
| `examples/rocm_bench.rs:24` | 无 rocm feature 时 stub 明示 |
| `examples/rocm_bench.rs:1092` | stub 不许被验证脚本读作 PASS |
| `examples/rocm_train_step.rs:1786` | stub 复现 allocator/descriptor miss 记录 |
| `examples/train_morel.rs:11` | 全尺寸 GPU 训练 not yet（待真卡） |
| `crates/morel-flow-infer/src/pool.rs:59` | 线程池状态注释（非缺失） |
| `crates/morel-flow-infer/src/lib.rs:25` | 100 tok/s not yet measured（G30） |

文档（.md）：

| 位置 | 上下文 |
|---|---|
| `README.md:42` | SporePiece BPE 未实现（G11） |
| `README.md:48` | bf16 融合链/Graph 缺口指向 FRAMEWORK 清单 |
| `README.md:92` | FRAMEWORK 含未实现清单（索引） |
| `benchmarks/README.md:54` | 「grad clip 未实现」——过期，见 D6 |
| `docs/BENCHMARK.md:242` | 融合路径未验证风险表头 |
| `docs/FRAMEWORK.md:12` | 未实现算子明确报错（设计原则） |
| `docs/FRAMEWORK.md:89` | 本阶段交付与未实现清单标题 |
| `docs/INFERENCE.md:43` | chunkwise prefill 未实现 |
| `docs/INFERENCE.md:157` | padding/mask 未实现 |
| `docs/INFERENCE.md:158` | beam search 未实现 |
| `docs/INFERENCE.md:159` | logits_processor 链未实现 |
| `docs/INFERENCE.md:174` | SporePiece BPE 未实现 |
| `docs/INFERENCE.md:195` | 已实现/未实现标题 |
| `docs/INFERENCE.md:209` | 未实现清单（主库，见 D11） |
| `docs/INFERENCE.md:292` | 子库未实现清单 |
| `docs/LAYERS.md:50` | 未实现 ROCm 算子 panic（设计原则） |
| `docs/ROADMAP.md:33` | GraphExec 代码完成、GPU 未验证 |
| `docs/ROCM_VALIDATION.md:139` | H2D 捕获与 pinned 语义未验证 |
| `docs/ROCM_VALIDATION.md:177` | stub 复现 loader 问题（G6） |
| `docs/ROCM_VALIDATION.md:290` | 寄存器占用未验证 |
| `docs/ROCM_VALIDATION.md:292` | stub 符号检查非 hipcc 编译说明 |
| `docs/ROCM_VALIDATION.md:294` | 缺失接口/未验证项标题 |
| `docs/TRAINING.md:287` | 本地已验证/未验证标题 |
| `docs/TRAINING.md:307` | 未验证清单（接替，G13） |
| `docs/TRAINING.md:350` | 已实现/未实现标题 |
| `docs/TRAINING.md:372` | 未实现清单（Muon/DDP/grad-ckpt 等） |
| `crates/morel-flow-infer/README.md:276` | 已实现/未实现标题 |
| `crates/morel-flow-infer/README.md:294` | 未实现/不声称清单 |

### A.3 `future work` 8 处与 `NotImplemented` 31 处

`future work`：`src/rocm.rs:1804,1833,1864`（bf16 反向，D7）、
`src/rocm.rs:2381`（FlashAttention tiling——已在别处实现，指朴素核
本身）、`src/rocm.rs:2443`（recurrent 反向，G27）、
`src/gemm_select.rs:442`（delta 小形状 templated 实例化，G17）、
`src/train.rs:1012`（device loss 累积，G15）、
`kernels/hip/morel_flow_kernels.hip:23`（fp16，G24）。

`NotImplemented`（31 处）构成：错误类型定义与 Display
（`src/error.rs:21,41`）；形状/上限守卫 11 处
（`src/rocm.rs:1677,2007,2014,2541,2790,2941,2982,2989,4047,4097,
4163,4229` 中 12 处，见 G28）；真未接线 panic 2 处
（`src/functional.rs:126` bf16 fused_add 反向、`:478` 融合
attention 反向）；无 feature 守卫与 dispatch 兜底
（`src/tensor.rs:958` 及各 rocm_dispatch 无 feature 分支）；
其余为文档注释与 `should_panic` 测试
（`src/tensor.rs:7595,7602`）。

## 5. 附录 B：审计未覆盖 / 需整合者确认

- 并行线未提交工作（GPU kernel 优化、rpath、pinned、Muon、
gradient checkpointing、DDP 基础、torch_compat、推理子库后续）
不在 HEAD 内，本审计按「本轮在做」标注，未核对其进度与接口；
合并后 G4–G9、G16、G36 状态需更新。
- 真卡数字、目标机数字、torch.load 实测均不在本地可验范围，
相关条目（G1/G2/G10/G13/G15/G17/G18/G30/G32/G35）以
`scripts/rocm_validate.sh` 与目标机 bench 的实际输出为准。
- 本文件未 commit，由协调者整合；建议整合时同步修 §3 的
D1/D4/D5/D6/D10/D11（纯文档）与 D7/D8/D9/D13/D14（纯注释），
这些不依赖任何并行线结果。
