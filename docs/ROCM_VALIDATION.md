# MoreLFlow ROCm 真卡验证清单

状态（2026-12-17）：**ROCm 路径从未在真卡上运行过。** HIP 三文件曾用真
hipcc（gfx1100）编译通过；launch 审计 23,105/step 是静态推导。本文档是
上卡当天的验证顺序与判据，不含任何 GPU 速度数字，也不声称已验证。

计划顺序（用户已定）：卡开好先 PyTorch resume 训练；MoreLFlow 并行
验证；短跑达标后只在 checkpoint 边界切换；切换后异常立即回滚到
PyTorch checkpoint 继续。

## 一键验证

```bash
scripts/rocm_validate.sh [--arch gfx1100] [--quick|--full]
  [--target-tok-s 30000] [--no-target] [--skip-pytorch]
  [--require-pytorch] [--with-bench-timing] [--no-clean]
  [--keep-rocm-path] [--out-dir DIR]
```

- MI300X 用 `--arch gfx942`；W7900D 用默认 `gfx1100`。
- 默认 full + 目标 30,000 tok/s。日志与 `summary.md` 落到带时间戳目录。
- 步骤：preflight（记录 hipcc/rocminfo/rocm-smi）→ 不设 `ROCM_PATH`
  构建（验证 build 自适应选前缀，含 pip SDK 布局）→ `--check-self-test`
  → `--check --require-rocm`（auto）→ GEMM 档位 sweep → delta 档位
  sweep → `rocm_bench --check-only` → `--graph-check --require-rocm`
  → 短跑吞吐（fused，full 模式另跑 composed 对照；逐步 loss/grad_norm/tok_per_s 走 log 模块打 stderr，非有限 loss 退出 1）→ occupancy 采集（rocprofv3/rocprof+rocminfo，有则采、无则记录 SKIP，不门控）→ PyTorch
  eager/compile 基线（脚本与 bakeoff model 存在时）。
- 每步 `timeout`，失败即停并写报告。退出码：0 = 正确性全过且达标
  （或 `--no-target`）；1 = 某步失败；3 = 正确性全过但吞吐未达标
  （NOT READY，不切换）；2 = 用法/preflight 错误。
- GEMM/delta 档位是进程级 env（`MOREL_FLOW_GEMM_CFG` /
  `MOREL_FLOW_DELTA_CFG`，进程内只读一次），sweep 每档一个进程。
- 注意：短跑用合成预上传 ids，**不含真实数据 H2D / pinned memory /
  数据管线成本**（见风险 8）；与 PyTorch resume 并行验证时注意显存
  余量，别把正在训练的进程挤 OOM。

手动命令：

```bash
cargo build --release --features rocm --example rocm_train_step --example rocm_bench
./target/release/examples/rocm_train_step --check --require-rocm
MOREL_FLOW_GEMM_CFG=128x128 ./target/release/examples/rocm_train_step --check --require-rocm
MOREL_FLOW_DELTA_CFG=lean  ./target/release/examples/rocm_train_step --check --require-rocm
./target/release/examples/rocm_train_step --graph-check --require-rocm
./target/release/examples/rocm_bench --check-only
./target/release/examples/rocm_train_step --train --fused --warmup-steps 3 \
  --timed-steps 10 --segment-steps 3 --profile
python3 benchmarks/pytorch_rocm_baseline.py --mode train          # eager
python3 benchmarks/pytorch_rocm_baseline.py --mode train --compile
```

## --check 覆盖与 JSON

ROCm 构建下共 85 个用例（pinned 启用时；`MOREL_FLOW_PINNED=0` 时 pinned 两例合并为 1 个 not_run）：模型级（f32 / bf16-Linear / bf16+fused
三变体 × loss、step 后 loss、最差 grad、AdamW 两步后权重；fused vs
composed 的 loss/grad）、逐算子 CPU 对照（RMSNorm f32/bf16 奇偶形状、
fused add+RMSNorm、softmax、SiLU-mul f32/bf16、add/mul/tanh/sigmoid、
permute、embedding、RoPE、GEMM f32/bf16 奇形 trans_a/trans_b、
bf16_ex 对齐形状、batched broadcast、naive causal attention、
FlashAttention fwd/bwd dq/dk/dv、delta recurrent、delta chunkwise
fwd/e_saved/state 快照/bwd 五梯度、fused CE f32/bf16 fwd/bwd、
bf16 RMSNorm/SiLU-mul backward、cast 精确性）、打包 optimizer
（packed_add 两轮累积奇尺寸、adamw_packed 混合 weight decay、
adamw_f32、grad_clip_packed 触发/不触发）、allocator 复用+统计自洽、pinned async H2D+双缓冲 ids 预上传、HIP
Graph 小图 replay + 输入原地更新后 replay + 整 tiny micro-batch
graph-check。

容差表在 `examples/rocm_train_step.rs` 用例定义处（模型 loss/grad
1e-3、AdamW 1e-5、fused vs composed 2e-3、逐元素 1e-6、norm/attention
1e-5、bf16 前向 1e-2、GEMM 奇形 1e-3/对齐 5e-3、delta fwd 1e-4/bwd
1e-3、fused CE fwd 1e-5/bwd 1e-6、packed AdamW 1e-6、clip total_sq
相对 1e-5、graph replay 每份 1e-3）。容差是上卡前定的对齐判据、非
实测；超差先查 bug，不要直接放宽容差过关。

输出：人类可读行在前，最后一行单行 JSON：

```json
{"mode":"check","rocm_feature":true,"build_arch":"gfx1100",
 "gemm_cfg_env":"auto(unset)","delta_cfg_env":"default(unset)",
 "summary":{"pass":85,"fail":0,"not_run":0,"total":85},
 "cases":[{"name":"model.f32.loss","category":"model","status":"pass",
   "tol":1.000000e-3,"max_abs_err":0.0,"detail":""}]}
```

任一 FAIL 退出 1 且 stderr 列出失败算子名；`--require-rocm` 下有
not_run 退出 2。无 ROCm feature 时只报 not_run、绝不报 PASS。
`--check-self-test` 是纯逻辑自检（用例记账/JSON 转义），不涉及 GPU。

## 风险清单（按风险排序）

每项：风险 / 验证方法 / 通过判据 / 失败处置。

### 1. WMMA GEMM 各档 fragment 布局
- 风险：WMMA fragment 复制、B fragment 分组、C 行分组任一错位都会
  给出"形状对、数值错"的结果；128x128 档在 gfx942 上映射 128x64
  （MFMA 路径）。向量化 panel load 依赖 host 侧对齐证明。
- 验证：`--check` 的 bf16_ex 对齐形状用例 + 脚本 GEMM sweep
  （tiled/64x64/128x64/64x128/128x128 各一进程）；detail 字段记录
  实际 dispatch 路径与档位。
- 判据：每档全部 GEMM 用例 pass（对齐 5e-3、奇形 1e-3），且 detail
  显示确实走了目标档位（不是静默回落 tiled）。
- 处置：某档错就用 `MOREL_FLOW_GEMM_CFG` 固定到上一档/tiled 先保
  正确性，按 matrix 头文件列的嫌疑顺序查 fragment；不要带病切换。

### 2. delta lean/default 核与 LDS 占用
- 风险：lean 前向把 e 写 global `e_saved` 再同 block 读回，正确性
  靠 block 内同步；default LDS 约 57KB（大概率 1 block/CU），lean
  约 24KB 但寄存器压力可能仍挡住 2 block/CU；dbeta 原子累加有
  末位不确定性。
- 验证：delta sweep（default/lean/lean-fwd/lean-bwd 各一进程）的
  chunkwise fwd/e_saved/state/bwd 用例；占用率看脚本 occupancy 步的
  rocprof 输出（缺 profiler 时记录 SKIP，需人工补采）。
- 判据：四档全部 delta 用例 pass（fwd 1e-4、bwd 1e-3）。
- 处置：lean 错而 default 对 → `MOREL_FLOW_DELTA_CFG=default` 先跑，
  性能问题后查；default 也错 → 不切换，查 chunkwise 数学/同步。

### 3. 打包 optimizer 核与描述符表
- 风险：packed_add/adamw_packed/grad_clip_packed 用二分查找描述符
  并按 offset 索引，假设描述符有序、连续、正长度、非空（host 侧
  已加 `packed_plan_ok` 校验）。描述符缓存 LRU 上限 32、淘汰时原地
  复写 buffer：活 graph 引用的表被淘汰复写会污染 replay。
- 验证：`--check` optimizer 用例（奇尺寸 1/3/37/1024/4097、两轮
  累积、混合 wd 0/0.1、clip 触发/不触发、total_sq 相对误差）。
- 判据：全部 optimizer 用例 pass（AdamW 1e-6、clip 1e-5）。
- 处置：数值错先关 graph、单步对照 CPU AdamW；怀疑描述符污染时
  检查 graph 存活期间 distinct 表数量是否超 32。

### 4. HIP Graph 捕获/回放
- 风险（宿主侧已复现三连）：(a) capture 区域不 zero_grad，分配
  序列与 zero_grad warmup 不同 → allocator cache miss；(b)
  grad-accumulation 描述符 src 地址随 allocator block 轮转，周期
  长于描述符缓存，warmup 多少步都不能保证 capture 时表常驻，
  重试 capture 也不重复同一张表（unwind 释放顺序扰动 bucket，
  40 次重试全 miss）；(c) reference loss 变量存活会攥住 autograd
  saved tensors 改变分配序列。已修：capture 同形 warmup 40 轮、
  描述符缓存 LRU+淘汰 buffer 复用、capture 期描述符 miss 走
  pinned staging ring（32 slot × 64KB，拷贝节点进 graph，replay
  地址不变故表仍正确）、reference 步作用域化。真卡上 hipMemcpyAsync
  H2D 捕获与 pinned 语义仍未验证；整步 graph（accum 16）需要
  16 个 pinned slot，clip/loss readback 必须在 graph 外。
- 验证：`--graph-check --require-rocm`（tiny micro-batch 捕获+
  replay+输入原地更新后 replay，梯度与未捕获对照）；`--check`
  内含同用例。
- 判据：graph-check PASS（每份梯度差 <1e-3），且无 descriptor/
  allocator miss panic。
- 处置：graph 不过不阻塞无 graph 训练切换（先关 graph 跑通短跑），
  但不要在 graph 未过时声称 launch 审计的 graph 收益。
- 整步默认化判据（`rocm::graph_decision`/`decide_graph` 可执行形式）：
  静态 shape（batch/seq/accum 固定）+ ids 预上传且图外更新 +
  capture-shaped warmup ≥40 步（描述符 LRU 32 + allocator 稳定化；
  `GraphEligibility::min_warmup_steps` 可显式调整）+ 区域内无 host
  sync/clip readback。`MOREL_FLOW_GRAPH=auto`（默认）满足才启用、
  不满足记录 blocker 后无 graph 跑；`=on` 强制且判据不满足直接报错
  列 blocker；`=off` 显式关闭。capture/replay 失败在任何模式都显式
  报错，绝不静默回落无 graph（调用方决定继续必须可见记录）。
  判据只门控"尝试"，整步 graph 仍未上卡验证。

### 5. bf16 全程路径
- 风险："bf16 全程"并非全 bf16：Linear GEMM bf16 输入/f32 累加
  输出，参数/梯度/AdamW f32，norm/delta/attention/CE 多为 f32
  （另有 bf16 norm/SiLU/CE 变体）；cast 流量与 weight cache 失效
  （optimizer 步后重 cast）未上卡 profile。
- 验证：`--check` 三变体模型用例（第二步 loss 专测重 cast）、
  bf16 backward 用例、cast 精确性；短跑 `--profile` 看 cast 类别
  占比。
- 判据：bf16 变体 loss/grad/AdamW 用例 pass（1e-3/1e-5）。
- 处置：bf16 错而 f32 对 → 先 f32 Linear 切换保正确性，bf16
  性能收益后查；注意 f32 短跑吞吐大概率不达标，只作正确性兜底。

### 6. caching allocator 长跑/碎片
- 风险：size-class bucket、无 split/coalesce（为 graph 地址确定性
  刻意保留）；形状 churn 会滞留多个 cached block 抬高峰值显存；
  稳态零 hipMalloc 只是设计目标，未经长跑验证；跨 stream 复用靠
  调用方同步契约。已加策略：有界 best-fit 复用（exact 优先、
  slack=clamp(class/4,4KiB,1MiB)，`MOREL_FLOW_ALLOC_BEST_FIT=0` 关）、
  cache 上限回收（`MOREL_FLOW_ALLOC_CACHE_LIMIT_BYTES`，默认不限——
  稳态 cached 中间量含 ~2GiB logits 不能在 micro-batch 间被逐出；
  设限后 free 时最大块优先逐出，capture 期推迟）、`trim_cache(limit)`
  阶段间回收、hipMalloc 失败时同步+drain cache 重试一次（OOM 恢复）。
- 验证：`--check` allocator 复用+统计自洽用例；`--train` 结尾 log
  打 allocator 一行（allocated/live/cached/reserved/peak_reserved/
  fragmentation/hits/malloc/oversized_reuses/evictions）；真实训练
  形状下观察 `bytes_reserved`/`fragmentation_ratio()` 随步数是否平台化。
  三个字节口径勿混：allocated=请求量、live=已借出容量、
  reserved=live+cached（显存占用）。
- 判据：复用+统计用例 pass；短跑稳态 hip_malloc 不再增长；峰值显存
  与 PyTorch 并行时不 OOM。
- 处置：碎片涨 → 阶段间 `trim_cache`/`empty_cache()`（capture 期
  禁止）；OOM 先降 micro-batch/关并行验证，不要动正在训练的 PyTorch。

### 7. build 自适应与 loader
- 风险：build.rs 自适应找 ROCm 前缀（含 pip SDK 布局）未在真机
  验证。rpath 已修：选定前缀 lib/lib64 以 `-Wl,-rpath,...` 烘进
  二进制（`MOREL_FLOW_NO_RPATH=1` 可关），本地假 SDK stub 验证
  RUNPATH 正确且无 `LD_LIBRARY_PATH` 可启动；脚本仍设
  `LD_LIBRARY_PATH` 兜底并 readelf 记录 RUNPATH。arch 编译错
  （gfx1100 vs gfx942）时 matrix 路径回落 tiled、其他核可能
  launch 失败。
- 验证：脚本 build 步（不设 `ROCM_PATH`，grep warning 选定前缀）；
  preflight 记录 hipcc/rocminfo；build 后 readelf 记录二进制 RUNPATH。
- 判据：warning 显示选定前缀且来源合理；二进制能启动；
  `--arch` 与 `rocminfo` 的 gfx 型号一致。
- 处置：选错前缀用 `ROCM_PATH` 显式指定 + `--keep-rocm-path`
  复跑并记录；启动报 libamdhip64 缺失先看脚本 build-rpath 记录。

### 8. pinned memory / 真实数据路径
- 状态：pinned API 已实现（`rocm::PinnedBufferU32` +
  `DeviceBufferU32::copy_from_pinned_async` +
  `rocm::PinnedIdsUploader` 实现 `data::IdsUploader` 双缓冲、
  `PinnedBufferU32` 实现 `data::PinnedStaging`；签名沿用 rocm.rs
  既有 FFI 的 hipHostMalloc/hipHostFree，未新猜签名）。
  `MOREL_FLOW_PINNED` 默认开，`=0` 时分配显式报错（不静默降级
  pageable）。上传走 uploader 自有 stream：同 stream 计算自动
  有序，异 stream 须 `wait()`。`--check` 有 pinned roundtrip +
  双缓冲用例。仍未上卡验证；训练主循环（train.rs/data.rs 线）
  是否已切到 pinned 上传以该线回报为准。合成短跑预上传 ids，
  吞吐不含真实 H2D，达标不等于真实训练达标。
- 验证：切换前用真实数据管线跑短段，对比合成吞吐；观察 step
  时间抖动。
- 判据：真实数据短段吞吐仍 ≥ 目标的可接受比例（切换前与用户
  确认），loss 有限。
- 处置：H2D 成瓶颈先加大预取/预上传批量；pinned 异常先
  `MOREL_FLOW_PINNED=0` 回 pageable 对照定位，不要在切换当天大改。

### 9. fused 路径 vs 组合路径
- 风险：fused delta/FlashAttention/fused CE 任一数值偏差都会在
  长训练放大；fused CE 实际是标量 online logsumexp（注释已更正），
  省 probs 物化但不向量化 logits load，性能收益可能低于预期；
  CE/softmax/attention 假设输入有限（全 -inf/NaN 行出 NaN）。
- 验证：`--check` fused vs composed 用例 + 各 fused 算子对照；
  短跑 fused vs composed 吞吐对照（full 模式）。
- 判据：fused vs composed loss/grad 差 <2e-3；fused 短跑不慢于
  composed。
- 处置：逐个关 fused 开关定位（delta/flash/CE 分开），先组合
  路径切换保正确性。

### 10. launch 审计与异步错误
- 风险：23,105 launches/step 是静态推导；`hipGetLastError` 只查
  launch 配置错误，异步 kernel fault 要靠同步/readback 暴露；
  flash dq、delta dbeta、embedding backward 用原子，末位不确定。
- 验证：短跑 `--profile` 的 launch 计数与审计对照；`--check`
  全部用例都做 readback 对照（异步 fault 会表现为数值错/同步
  错误）；有条件时 rocprof/compute-sanitizer 跑一遍 --check。
- 判据：profile launch 量级与审计一致（偏差有解释）；无异步
  错误。
- 处置：launch 远超审计先查 descriptor 上传/同步点（record_sync
  计数），不要直接归因 kernel 慢。

### 11. grad norm 精度
- 风险：非打包 grad-norm partials/reduce 用 f32 累加，大梯度下
  精度/溢出风险；打包 clip 用 double 累加。训练应走打包路径。
- 验证：`--check` clip total_sq 相对误差用例。
- 判据：相对误差 <1e-5。
- 处置：norm 异常先确认走的是打包 clip 路径。

### 12. checkpoint 导入与切换对齐（外部依赖）
- 风险：checkpoint 转换器是另一工作线；参数/optimizer 状态/
  step/lr/data cursor/RNG 任一错位都会让切换后 loss 跳变且难以
  归因。本文档不声称转换器已验证。
- 验证：转换后先在 MoreLFlow 跑与 PyTorch 相同 batch 的 loss/
  grad 对照，再短段真实训练看 loss 连续性。
- 判据：同 batch loss 差在 bf16 容差内；切换后 loss 曲线与
  PyTorch 段衔接无跳变；NaN 计数为零。
- 处置：对齐不过不切换；切换后跳变立即回滚 PyTorch checkpoint。

## 短跑达标判据与切换顺序

短跑达标（全部满足才谈切换）：

1. 脚本退出 0：`--check` 全档位 pass、bench check-only pass、
   graph-check pass（或明确决定关 graph 切换并记录）。
2. fused 短跑吞吐 ≥ 目标（默认 30,000 tok/s，seq2048 mb8
   accum16 bf16 合成口径），且与同机 PyTorch eager/compile
   基线对照有记录。
3. 真实数据短段 loss 有限、无 NaN、吞吐可接受（风险 8）。
4. checkpoint 导入对齐通过（风险 12）。

`--train` 已逐步打印 loss/grad_norm/tok_per_s（log 模块，stderr）
且非有限 loss 退出 1，短跑可自证 loss 有限；真实数据稳定性仍靠
真实数据短段补。

切换顺序（checkpoint 边界）：

1. PyTorch 训到 checkpoint 落盘并校验可 resume。
2. 用转换器导入 MoreLFlow，同 batch loss/grad 对照。
3. MoreLFlow 从该 checkpoint 短段真实训练（建议先关 graph、
   档位用已验证的保守组合），观察 loss/grad norm/吞吐/显存。
4. 达标后正式切换，PyTorch checkpoint 保留为回滚点至少一个
   完整 checkpoint 周期。
5. 回滚判据：loss 跳变/NaN、grad norm 异常、吞吐低于 PyTorch
   基线、显存持续增长、异步 HIP 错误——任一出现立即停
   MoreLFlow、PyTorch 从回滚点 resume，不要在坏状态上继续烧卡时。

失败分诊顺序：build/前缀/arch/loader → tiled GEMM + 组合路径 →
matrix 档位逐档 → delta default 先于 lean → fused 开关逐个 →
打包 optimizer → graph 最后。

## 静态审查已修（本地，未上卡）

- HIP 向量化路径对齐守卫：float4/uint32-pair 路径原先只看长度
  整除、假设基址对齐，`DeviceBuffer::view` 偏移指针会未对齐
  访问；已加 aligned16/aligned4 守卫 + 标量回落（RMSNorm、
  fused add+RMSNorm、SiLU-mul 的 f32/bf16、embedding、通用
  elementwise、grad-norm partials、grad-clip scale）。
- 多 launch 错误码掩盖：`tap_conv_backward`、
  `delta_chunk_prepare_backward` 原先只返回最后一个 launch 的
  错误；已逐 launch 查 `hipGetLastError`。
- `src/rocm.rs`：DeviceBuffer 字节数 checked 乘法、view 偏移
  checked 加法、`copy_prefix_to_host` 补 capture 守卫、GEMM/
  FlashAttention grid.y ≤65535 校验、打包描述符计划校验
  （`packed_plan_ok`）、描述符缓存 LRU+淘汰复用、capture 期
  pinned staging（见风险 4）。
- 过时注释更正：HIP 文件"未编译"→"真 hipcc 编译过、未上卡"；
  fused CE 向量化注释与标量实现对齐。
- LDS 静态量核对：delta default 前向约 57KB/lean 约 24KB、
  反向约 38KB/22KB、FlashAttention 前向约 13KB/反向约 25KB、
  tiled GEMM 约 17KB、matrix 档位 18K/27K/27K/36K，均 <64KiB；
  寄存器占用未验证。
- 符号一致性：Rust extern 与 HIP `extern "C"` 定义各 79 个，
  无单边缺失（本地 stub 语法/符号检查，非 hipcc 编译）。

## 缺失接口 / 未验证项

- pinned API 已实现未上卡（风险 8）；训练主循环切换状态以
  train/data 线为准。
- allocator 只有 stats 快照 + `--train` 结尾一行，无随时间序列
  报告；长跑碎片靠 fragmentation_ratio 趋势人工观察。
- 脚本已采集 occupancy（rocprofv3/rocprof kernel stats +
  rocminfo dump，缺失记录 SKIP、不门控）；寄存器/LDS 占用仍需
  结合 profiler 输出人工判读，profiler flag 跨 ROCm 版本差异
  未在真机验证。
- matrix arch 缓存非原子（并发首调理论竞态）、前缀匹配可能误配
  更长 arch 名；单线程 dispatch 下低风险，未修。
- 全部 kernel 数值、WMMA/MFMA、lean 占用、graph 真卡语义、
  allocator 长跑、真实数据吞吐：**均未上卡验证**，以脚本在真卡
  的退出码与 summary.md 为准。
