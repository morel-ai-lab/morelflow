# MoreLFlow 训练模块

训练线由 `src/data.rs`（数据）+ `src/train.rs`（配置/调度/Trainer/
checkpoint）组成，入口示例 `examples/train_morel.rs`。设计目标是
**与 bakeoff 的 PyTorch 训练器（`morel-bakeoff/train.py`）口径对齐**，
让同一套超参、同一份 `.bin` 数据在两个实现里跑出可比的训练；
同时 API 形状向 HF `Trainer` 靠拢，方便迁移心智模型。

状态一句话：**CPU 上已真训验证（tiny 模型 loss 下降、checkpoint
续训与不间断训练数值一致；Muon/梯度检查点/epoch 采样/DDP
all-reduce 模拟/eval 并行均有 CPU 对照测试）；ROCm 路径代码
就绪但尚未上卡验证，Muon 与 all-reduce 目前是 host 数学、
无 HIP/RCCL kernel**
（写本文时 W7900D 上有 0.3B 训练在跑，未打扰）。30k tok/s 是
验收线、不是成绩，本文不声称达成（口径见 BENCHMARK.md）。

## 快速上手

```bash
# CPU 冒烟：合成数据 + tiny 模型，几十步看 loss 降、存 checkpoint、读回续训
cargo run --release --example train_morel

# 真实语料（bakeoff 格式 .bin），仍是 tiny 模型
cargo run --release --example train_morel -- \
    --data data/train.bin --val-data data/val.bin --dtype u16 --steps 100

# 断点续训（--steps 同时是 cosine 排程 horizon，见下方说明）
cargo run --release --example train_morel -- \
    --data data/train.bin --ckpt runs/train_morel.mfck --resume --steps 1000

# ROCm 融合开关（默认关，真卡对齐后启用；--fused = delta+flash+CE）
# + GEMM epilogue + 后台预取采样；ids 双缓冲预上传默认开
# （--no-preupload 关，A/B 用），启动日志打印实际 staging
# （pinned/pageable/host，如实标注不冒充）
cargo run --release --features rocm --example train_morel -- \
    --device rocm --no-tiny --bf16 --fused --gemm-epilogue \
    --prefetch 2 --data data/train.bin --seq 2048 \
    --micro-batch 8 --accum 16 --total-tokens 4760000000
```

融合开关在库 API 侧是 `TrainConfig::{fused_delta,
flash_attention, fused_ce, gemm_epilogue}`（`Trainer::new`
应用到模型配置，`with_model` 不一致报错）；epilogue 另有
env A/B `MOREL_FLOW_GEMM_EPILOGUE=1|0` 运行时覆盖。
`Trainer::launch_audit_estimate()` 按实际开关组合返回
launch 审计列（全开+预上传 = BENCHMARK 融合+本阶段列）。

库 API：

```rust
use morel_flow::data::MmapTokens;
use morel_flow::models::MoreLFlashConfig;
use morel_flow::train::{TrainConfig, Trainer};
use morel_flow::data::TokenDtype;
use std::path::Path;

// 大语料用 memmap（零拷贝、页缓存按需）；小语料/要 &[u32] 切片用 BinTokens
let data = MmapTokens::open(Path::new("data/train.bin"), TokenDtype::U16)?;
let cfg = TrainConfig {
    lr: 6e-4, warmup_steps: 200, micro_batch: 32, accum_steps: 4,
    seq_len: 2048, total_tokens: Some(4_760_000_000), bf16: true,
    device: morel_flow::Device::Rocm,
    ..TrainConfig::default()
};
let mut trainer = Trainer::new(cfg, MoreLFlashConfig::default(), &data)?;
trainer.train(|log| println!("{}", log.to_json_line()))?;
trainer.save_checkpoint(Path::new("runs/ckpt.mfck"))?;
let val = MmapTokens::open(Path::new("data/val.bin"), TokenDtype::U16)?;
let report = trainer.eval_default(&val)?;   // seed 999, 20 batch
println!("val loss {:.4} ppl {:.2}", report.loss, report.perplexity);
```

## PyTorch / HF Trainer 对照

| 概念 | PyTorch / HF | MoreLFlow | 备注 |
|---|---|---|---|
| 数据集 | `Dataset` / `load_dataset` | `data::TokenDataset` trait | 只有扁平 token 流一种形态 |
| 内存数据 | `torch.tensor` | `MemoryTokens(Vec<u32>)` | |
| .bin 语料 | `np.memmap(..., uint16)` | `MmapTokens`（U16/U32 小端，Unix mmap）/ `BinTokens`（整文件读入） | 大语料用 `MmapTokens`，见下方内存账 |
| 合成数据 | — | `SyntheticTokens` | 确定性可学模式，仅冒烟 |
| DataLoader | `DataLoader(shuffle=True)` | `BatchSampler`（默认）/ `EpochSampler`（opt-in） | 默认随机窗口与 bakeoff 对齐；epoch shuffle 是显式开关、语义不同（见审计节） |
| 训练参数 | `TrainingArguments` | `TrainConfig` + `validate()` | 非法参数 `Err`，不 panic |
| Trainer | `Trainer.train()` | `Trainer::train()` / `train_steps(n)` | 回调 `FnMut(&TrainLog)` ≈ `TrainerCallback.on_log` |
| LR 调度 | `get_cosine_schedule_with_warmup` | `LrScheduler::lr_at(step)` 纯函数 | 公式与 bakeoff 逐项一致 |
| 优化器 | `torch.optim.AdamW(param_groups)` / bakeoff `--muon` | 两组 `optim::AdamW`（decay/nodecay），或 `OptimizerKind::Muon` 混合配方 | Muon：矩阵参数 Newton-Schulz、其余 AdamW，33× lr（见 Muon 节） |
| 梯度累积 | `gradient_accumulation_steps` | `accum_steps`，`(loss/accum).backward()` | |
| 梯度裁剪 | `clip_grad_norm_` / `max_grad_norm` | `optim::clip_grad_norm_` | 返回裁剪前范数并记录 |
| 混合精度 | `autocast(bf16)` / `bf16=True` | `TrainConfig.bf16` → `bf16_linear` | 主权重/grad/moments 恒 f32 |
| 评估 | `Trainer.evaluate()` | `Trainer::eval` / `eval_default` / `eval_parallel` | 固定 seed 999、20 batch、ppl=exp(loss)；并行版 CPU 多线程、与串行逐位一致 |
| Checkpoint | `save_pretrained` / `torch.save` | `save_checkpoint`（MFCK 格式） | 原子写 tmp+rename，带 CRC32；非默认 optimizer/sampling 写 MFTR 扩展段 |
| 梯度检查点 | `torch.utils.checkpoint` | `TrainConfig.grad_checkpoint` + `train::GradCheckpoint` | 按 block 重算，梯度与不检查点一致（CPU 对照测试） |
| 分布式 | DDP / FSDP | `train::GradAllReduce` trait + `LocalAllReduce`（CPU 模拟） | **RCCL 未绑定**，无多卡 device all-reduce（见 DDP 节） |
| Grad scaler | `GradScaler`（fp16） | 无（论证不需要） | bf16 指数范围同 f32、无 f16 路径（见 scaler 节） |
| 续训 | `resume_from_checkpoint` | `load_checkpoint` | 含 optimizer moments/RNG/step，精确续训 |
| 日志 | `logging_steps` + JSON | `log_every` + `TrainLog::to_json_line` | 字段与 bakeoff JSONL 对齐 |

## bakeoff 口径对齐表

逐项核对 `morel-bakeoff/train.py`（已读源码核实）：

| 项 | bakeoff | MoreLFlow | 一致？ |
|---|---|---|---|
| 数据格式 | `train.bin`/`val.bin` uint16 memmap | `MmapTokens` U16 小端 mmap（另支持 U32；`BinTokens` 整文件版保留） | ✅ 格式与 memmap 语义一致 |
| 取 batch | `ix~randint(len-seq-1)`，x=`[ix,ix+seq)`，y 错位一位 | 同公式同错位 | ✅（含 bakeoff 的 off-by-one：语料最后一个 token 永不作 target） |
| 采样语义 | 随机窗口、有放回、无 epoch | 默认同；`SamplingMode::EpochShuffle` 为 opt-in | ✅ 默认对齐；epoch 模式是另一套语义（见审计节） |
| Muon | `--muon`：ndim≥2 且名字不含 embed/head → Muon（33× lr），其余 AdamW wd=0；`state_dict()` 返回 `{}` | 同配方，但**排除 `emb.weight`**，且动量缓冲进 checkpoint | ⚠️ 两处故意差异，见 Muon 节审计 |
| grad-ckpt | `--grad-ckpt`：每 block `checkpoint(use_reentrant=False)` | `grad_checkpoint=true`：每 block 一段重算 | ✅ 语义对应；实现是 detached-leaf 链而非 autograd 自定义节点 |
| RNG | `torch.Generator(seed=1337)` | splitmix64，状态单个 u64 可存取 | 分布一致，**具体窗口序列不同** |
| total_steps | `total_tokens // (micro*accum*seq)`，`max_steps` 取 min | 同 | ✅ |
| LR | warmup `lr*(step+1)/warmup`；cosine 到 `min_lr_ratio*lr` | 同公式 | ✅ |
| 优化器 | AdamW betas (0.9, 0.95) eps 1e-8 | 同（默认值） | ✅ |
| decay 分组 | ndim≥2 → wd 0.1；其余 → 0 | 同 | ✅（embedding 是 2D、参与 decay，同 bakeoff 非 Muon 路径） |
| 梯度累积 | `(loss/accum).backward()` | 同 | ✅ |
| grad clip | 1.0，global norm | 同 | ✅ |
| 非有限处理 | loss/grad_norm 非有限 → 跳过更新、清 grad，step/tokens 照计 | 同，日志 `skipped: true` | ✅ |
| bf16 | GPU 上 `autocast(bf16)` | `bf16_linear`（ROCm WMMA/MFMA 路径；CPU 为 bf16 舍入操作数） | 路径不同、语义对应；CPU 是数值标尺不是加速 |
| val | seed 999、20 batch、no_grad、mean loss | 同 + ppl | ✅ |
| 日志字段 | step/loss/lr/tokens/tok_per_s/elapsed_s | 同 + grad_norm/skipped | ⚠️ bakeoff 日志的 lr 是自增后 `lr_at(step)`（下一步的 lr）；这里记录**本步实际使用的 lr**，排程相同、标签差一步 |
| checkpoint 内容 | model+opt+step+tokens+gen_state+config，tmp+replace 原子写 | model+两组 moments/step+step+tokens+RNG 状态+两份 config，tmp+rename，CRC32 | ✅ 内容对应；格式经 MFTE 中间格式互转（见「接替 PyTorch 训练」） |
| tok/s | 日志窗口内 tokens/耗时 | 同 | ✅ |

排程示例（2 epoch 口径）：语料 2.38B token × 2 = 4.76B；
micro 32 × accum 4 × seq 2048 = 262,144 token/step；
`total_steps = 4,760,000,000 / 262,144 = 18,157` 步；
warmup 200 步到峰值 lr 6e-4，之后 cosine 降到 6e-5。
注意 BENCHMARK.md 的 30k 主口径是 seq2048/mb8/accum16
（同样 262,144 token/step，步数不变，micro 形状不同）。


## 数据内存账（memmap 实测）

`MmapTokens`（Unix）：手写零依赖 `mmap`，`PROT_READ|MAP_PRIVATE`、
不用 `MAP_POPULATE`（open 不预读）、`madvise(MADV_RANDOM)` 关
readahead（随机窗口，预读只会污染页缓存），RAII `munmap`。
选 `MAP_PRIVATE` 而非 `MAP_SHARED`：只读映射无写回需求，
private 文件页是干净页、内存压力下内核可直接回收再 fault；
`MAP_SHARED` 额外保证的「看见并发写」对训练语料恰恰不想要。
代价是记账口径：fault 进来的语料页在 smaps 里算
`Private_Clean`（不是 `Shared_Clean`），看 RSS 时要分清——
**真正占 RAM 的是 `Private_Dirty`（匿名页），`Private_Clean`
是可回收页缓存**，不等于进程吃掉了那么多内存。非 Unix 回退
整文件读入原始字节（不展开 u32），`MmapTokens::IS_MMAP_BACKED`
为 `false` 明示，不静默假装 memmap。文件在映射期间不得截断/
改写（截断后访问是 `SIGBUS`，mmap 固有语义，同 `np.memmap`）；
open 时做空文件/大小整除/regular file 校验并在映射后复查
文件大小，采样窗口越界走 `try_*`/`BatchSampler` 的 `Err` 路径。

实测（2026-12-17，本机 release，合成 256M token u16 语料 =
488 MiB 文件，mb8×seq2048 采样 30,000 批，两后端各独立进程、
页缓存暖；复现命令见 `src/data.rs` 的 ignored 测试
`bench_mmap_rss`）：

| | open 后 | 1k 批 | 10k 批 | 30k 批 |
|---|---|---|---|---|
| mmap `Private_Dirty` | 1.7 MiB | 2.0 MiB | 2.0 MiB | 2.0 MiB |
| mmap `Private_Clean`（可回收） | 0 | 324.6 MiB | 487.9 MiB | 487.9 MiB |
| `BinTokens` `Private_Dirty` | 978.1 MiB | 978.4 MiB | 978.4 MiB | 978.3 MiB |

即 mmap 的匿名 RAM 与语料大小无关（open 几乎零增、3 万批后
仍 ~2 MiB，只有 batch 缓冲）；VmRSS 涨到 ~492 MiB 全是干净
文件页，无压力时内核留着当缓存、有压力时回收，不算进程
独占。整文件版 open 即吃满展开后的 u32 数组（256M×4B）。
两后端同 seed 采样校验和一致（sink 相同），且有逐批 x/y
一致性测试。外推到 2.38B token u16 语料（文件 4.76 GB）：
`BinTokens` 需 ~9.5 GB 匿名 RAM；`MmapTokens` 匿名 RAM 仍是
MB 量级，页缓存按需 fault、上限为文件大小且可回收——小宿主
也能训，代价是冷页随机读 bound 在磁盘（本机多任务抢 IO 时
冷缓存采样明显变慢，暖缓存/SSD 上每步工作集只有
micro×seq 量级的窗口页）。

## Checkpoint（MFCK）

自描述二进制：magic `MFCK` + version + step/tokens/RNG 状态 +
TrainConfig 关键字段 + 模型 config + 按名存的权重 + 两组
optimizer 的 m/v/step_count + CRC32 尾。原子写（同目录 tmp +
rename），崩溃不毁旧档。

- **模式扩展段 MFTR**：optimizer/sampling/grad_checkpoint 非默认时
  追加 MFTR 段（Muon 动量缓冲编码进 group0 的 m 槽、v 填零；
  epoch 状态 packed 进原 sampler state 字段）。续训时 optimizer/
  sampling 与档内不一致 → `Err` 指名，不静默重解释状态；
  grad_checkpoint 可不同（计算策略、梯度相同）。默认模式不写
  MFTR，旧档/新档默认模式字节兼容；旧版读取器读 MFTR 档会报
  trailing bytes（同 MFEX 契约）。
- **体积**：权重 + m + v = 3 × 参数 × 4B。默认 290.7M 参数
  ≈ **3.5 GB/档**（bakeoff 的 ckpt.pt 同量级）。磁盘预算先行，
  别每步存。
- **精确续训**：恢复后窗口序列、moments、bias correction 步数
  全部接上；tiny 配置下测试钉住「续训 vs 不间断」loss/权重
  容差 1e-6（CPU 实测逐位一致，容差给未来并行归约留余地）。
- **一致性校验**：`micro_batch`/`accum_steps`/`seq_len` 与模型
  形状字段不一致 → `Err` 并指名字段，校验不过不改任何状态；
  CRC 不符（截断/损坏）同样 `Err`。lr/horizon 等排程字段不强制
  一致——换 lr 续训是合法操作，排程按当前 config 从恢复步走。
  注意 example 里 `--steps` 同时充当 `max_steps`（cosine
  horizon）：续训时给的 `--steps` 不同，lr 曲线就不同，这是
  配置语义、不是 bug。
- 与 bakeoff `ckpt.pt` 经 MFTE 中间格式互转（带 moments/step/
  tokens/gen_state，见下节）；只搬权重可用
  `nn::save_state_dict`（MFSD）按名映射，但**只搬权重续训会
  loss 跳变，不接受作为接替方式**。

## 接替 PyTorch 训练（ckpt.pt → MoreLFlow）

把 bakeoff 正在跑的训练接替到 MoreLFlow 的完整链路。核心原则：
**带优化器状态是硬要求**——AdamW moments（exp_avg/exp_avg_sq）、
param groups（decay/nodecay、wd、betas、eps）、optimizer step、
trainer step、tokens_seen、lr schedule 位置、torch RNG 状态
（gen_state）全部携带；只搬权重会 loss 跳变（本地 tiny 对照：
moments 清零续训 20 步与全状态续训最大偏差 0.101，见下）。

### 转换命令全流程

```bash
cd ~/workspace/morel-flow

# 1) 先看清源档结构（纯 stdlib，不需要 torch，不执行 pickle 代码：
#    受限 Unpickler 白名单只有 OrderedDict / _rebuild_tensor_v2 /
#    torch *Storage 类型名，persistent_load 只记录 storage 描述）
python3 scripts/convert_torch_ckpt.py inspect ckpt-step3553.pt

# 2) ckpt.pt -> MFTE 中间格式（流式，3.3GB 档不全载内存；
#    _orig_mod. 前缀剥除，moments 按 decay-first 映射到参数名，
#    wa 无 moments 记录为 absent 不静默填零，gen_state 原样保存）
python3 scripts/convert_torch_ckpt.py export ckpt-step3553.pt ckpt.mfte
python3 scripts/convert_torch_ckpt.py inspect ckpt.mfte

# 3) MFTE -> MFCK（流式直转，不建模型）。schedule/shape 超参不在
#    ckpt.pt 里，必须显式传入并向训练会话核对（见下清单）。
#    下例形状为当前 0.3B 计划（2 epoch / 4.76B tokens、seq2048、
#    micro8、accum16）；峰值 lr 6e-4 / warmup 200 是 bakeoff 常用值
#    示例，未经训练会话确认前不要当真值。--strict-lr 时 schedule
#    与存档 lr 偏差超容差直接报错不写文件。
cargo run --release --example import_torch_ckpt -- \
    --mfte ckpt.mfte --out runs/ckpt.mfck \
    --lr 6e-4 --warmup 200 --total-tokens 4760000000 \
    --min-lr-ratio 0.1 --micro-batch 8 --accum 16 --seq-len 2048 \
    --bf16 --seed 1337 --strict-lr --lr-tolerance 0.01
```

也可以跳过 MFCK 文件、直接载入 Trainer 续训：
`Trainer::load_torch_export(path)`（严格校验版
`load_torch_export_with_options`）。内存需求：模型+moments 常驻
（默认尺寸约 3.5GB）+ 单张量瞬时（最大 embedding 128MiB）；
MFTE→MFCK 直转则全流式。

导入校验（任一不过明确报错、不改任何状态）：CRC32、参数全集
与模型 `named_parameters` 逐名逐 shape 比对（默认配置断言
202 个参数 / 290,743,296 总量）、moments 按 ndim 分组对位、
wa absent 填零并在报告中逐个点名、step/tokens/opt_step 恢复、
gen_state 原样保留（MFCK 的 MFEX 扩展段；旧版 MFCK 读取器会把
带扩展段的文件报 trailing bytes）。

### 超参核对清单（向训练会话核对，档内没有）

ckpt.pt 里只有模型 config、存档时刻 lr、step、tokens_seen、
moments 与 gen_state。以下必须由操作者按训练计划显式传入，
工具不默默用默认值冒充（CLI 缺任一项直接报错列清单）：

- [ ] 峰值 lr（`--lr`）
- [ ] warmup 步数（`--warmup`）
- [ ] 总 horizon：`--total-tokens`（或 `--max-steps`）
- [ ] `min_lr_ratio`
- [ ] `micro_batch` / `accum` / `seq_len`（决定 tokens/step；
      seq_len 档内 config 有训练值，改动会警告）
- [ ] bf16 开/关（`--bf16` / `--no-bf16`，必须二选一显式给）
- [ ] seed（sampler 重播种用，见已知差异）
- [ ] weight_decay / betas / eps / grad_clip（有 bakeoff 默认值，
      与档内 param_groups 不一致会警告）

### lr schedule 位置反推核对

存档 lr + step 可以校验一组候选 schedule 参数是否自洽：
候选参数算出的 `lr_at(step)`（或 `lr_at(step-1)`，取决于保存
时先自增还是后自增）应复现存档 lr。公式（warmup 后 cosine）：

```python
import math
def lr_at(step, peak, warmup, total_steps, min_ratio=0.1):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))
# total_steps = total_tokens // (micro * accum * seq)
```

导入工具自动做这个校验并报告偏差（报告里 `lr schedule
check` 一行，含 stored lr、lr_at(step)、lr_at(step-1)、相对
偏差、容差与 ALIGNED/MISMATCH 结论）；`--strict-lr` 时超容差
报错。实测 ckpt-step3553：存档 lr 5.527513e-4 @ step 3553；
bakeoff 常用候选（峰值 6e-4、warmup 200、4.76B tokens、
micro8×accum16×seq2048 → total 18157 步、min_ratio 0.1）给出
lr_at(3553)=5.548619e-4，相对偏差约 0.38%——1% 容差内对齐，
但不是逐位相等，说明真实计划的峰值/warmup/horizon 与这组
候选略有出入，**接替前必须向训练会话核对确切值**，不能因为
偏差小就默认这组参数是对的。

### 已知差异（诚实清单）

- **RNG / 数据顺序**：gen_state（5056B torch CPU generator
  状态）原样保存在 MFTE、MFCK MFEX 扩展段与 Trainer 中，
  回滚导出 ckpt.pt 时逐字节写回，PyTorch 侧可恢复确切 RNG
  状态。但 MoreLFlow sampler 是 splitmix64，无法等价消费
  torch MT19937 状态：导入时 sampler 用 `TrainConfig.seed`
  重新播种，**数据窗口顺序不与 PyTorch 续训逐批一致**。
  gen_state 不被 MoreLFlow 训练推进（保持导入时刻状态），
  回滚后 PyTorch 会从导入点的 RNG 状态继续采样。
- **wa moments**：decayaf 的 `wa.weight` 无梯度，PyTorch 里
  无 AdamW state（192/202 有 moments，缺的 10 个正是各 delta
  层 wa）；导入时 m/v 填零并点名。MoreLFlow 里 wa 同样无
  梯度、moments 保持零，语义等价。回滚时零 moments 的 wa
  恢复为无 state 条目，与原档一致。
- **lr 计划须外传**：见上清单与反推核对。
- **bf16 数值路径**：PyTorch 是 autocast(bf16)，MoreLFlow 是
  bf16_linear GEMM 路径；同权重同批次 loss 不会逐位相等，
  容差见下验收项。

### 本地已验证 / 未验证

本地（CPU）已验证：

- 真实 ckpt-step3553 全流式 export→MFCK，参数覆盖 202/202、
  moments 192/202（wa 10 项 absent 填零）、抽样/全量字节比对
  与 CRC（数字见转换器提交报告）。
- tiny 同构全链路：构造已知权重+moments 的 torch 格式档 →
  export → Rust 导入 → 前向 loss 有限 → 续训 → 存 MFCK 重读
  一致 → 反向导出 ckpt.pt 结构与数值抽样一致。
- **续训 loss 曲线等价性（Rust 侧）**：tiny 档直载 MFTE 续训
  20 步 vs 经 MFCK 转换续训 20 步，逐步 loss 最大偏差
  **0（逐位一致）**；权重-only 对照组（moments 清零、opt
  step 重置）首步 loss 相同（同权重），随后最大偏差
  **0.101**、第 20 步偏差 0.094——量化了带 moments 的必要性。
  （`cargo test --lib torch_import` 的
  `resume_loss_curve_equivalence_and_weights_only_jump`）
- 负例：缺参数/多参数/shape 错/损坏 CRC/截断/多余 storage/
  缺显式超参，全部明确报错。

未验证（不要声称已可上卡接替）：

- **PyTorch resume 曲线对照**：本地无 torch，无法直接对照。
  上卡后验收项：同权重同 moments 同 step，PyTorch 与
  MoreLFlow 在**同一固定批次**上各跑首步 loss + 数十步曲线；
  建议容差：首步 loss 相对偏差 <1e-3 量级（bf16 autocast 与
  bf16_linear 路径差异会贡献偏差，f32 对照应更紧）、数十步
  曲线同趋势不发散、grad_norm 量级一致。超容差先查权重/
  moments 映射与 bf16 路径，不要直接长跑。
- **GPU 正确性**：ROCm 前向/反向/AdamW 未在真卡验证（见
  「GPU 空出后的验证命令」）。
- **回滚 ckpt.pt 的 torch.load 实测**：反向链是手工写的
  torch zip（storages + data.pkl，decay-first state 重建、
  `_orig_mod.` 前缀按选项加回、wa 无 state 保持缺失、
  gen_state 原样写回），本地只能用本脚本受限解析器复验
  结构与数值；**未被真实 torch.load 验证**，真回滚前先在
  有 torch 的机器上 `torch.load` + 一步 resume 冒烟。

### 上卡后顺序（验收，不要跳步）

1. `rocm_train_step --check` 对齐（CPU vs ROCm loss/grad/AdamW
   一步）——不过不接替。
2. 短跑对照：导入真实档，固定批次首步 loss 与 PyTorch resume
   对照（容差见上），再跑数十步看 loss 曲线/grad_norm 与
   PyTorch 侧同趋势、无 skipped 连发、tok/s 量级合理。
3. 短跑 checkpoint 存/读回滚演练：MFCK→MFTE→ckpt.pt 反向链
   在有 torch 的机器上 load 冒烟。
4. 以上全过再长跑；长跑期间保留 PyTorch 原档与 MFTE 不删，
   作为回滚退路。

### 回滚退路

```bash
# MFCK -> MFTE（moments 按 ndim 分组映射回参数名，零 wa 恢复
# absent，gen_state 从 MFEX 扩展段原样带回，opt lr 按 MFCK
# schedule 重算存档时刻值）
python3 scripts/convert_torch_ckpt.py from-mfck runs/ckpt.mfck rollback.mfte
# MFTE -> ckpt.pt（decay-first state、_orig_mod. 前缀默认加回，
# --no-orig-mod 可去；storage location 默认 cpu）
python3 scripts/convert_torch_ckpt.py import rollback.mfte rollback.pt
python3 scripts/convert_torch_ckpt.py inspect rollback.pt
```

## 已实现 / 未实现（诚实清单）

已实现并有测试：

- 数据：`MemoryTokens` / `MmapTokens`（Unix 零依赖手写 mmap：
  `PROT_READ|MAP_PRIVATE`、无 `MAP_POPULATE`、`MADV_RANDOM`、
  RAII munmap；非 Unix 回退整文件读入原始字节并以
  `IS_MMAP_BACKED=false` 明示）/ `BinTokens`(U16/U32，整文件
  展开 u32，大小整除校验、max_token 校验) / `SyntheticTokens`；
  `BatchSampler` 随机窗口 + splitmix64 可复现/可恢复 RNG；
  固定 seed eval 采样器；`PrefetchSampler` 双缓冲预取（与同步
  采样逐批一致、checkpoint 状态精确）。mmap 与整文件后端同
  seed 逐批 x/y 一致有测试钉住，切换后端不改变窗口序列。
- 训练：`TrainConfig::validate`（非法参数全 `Err`）、warmup+
  cosine 调度、梯度累积、global-norm clip、非有限跳步、tok/s
  计时日志、decay/nodecay 两组 AdamW、bf16 开关映射、
  device 移动在建 optimizer 之前、eval（no_grad + 模式恢复）。
- Muon/AdamW 混合优化器（NS 正交化、33× lr、缓冲进
  checkpoint）、按 block 梯度检查点、epoch-shuffle 采样
  （含 DDP 分片）、DDP all-reduce trait + CPU 多线程模拟、
  eval 并行（CPU、与串行逐位一致）——均 CPU 对照测试，
  见上各节的诚实账。
- Checkpoint：MFCK 全状态存取、CRC32、原子写、精确续训。
- Example：手写参数解析零依赖，CPU 合成数据真训 + 存档 +
  读回续训 + eval；`--device rocm` 无 feature 时明确报错、
  不静默回退。

未实现（不要假设有）：

- **Muon 的 HIP kernel**：未做，host 数学（ROCm 上逐矩阵同步），
  未上卡验证。
- **分布式 / 多卡 device all-reduce**（RCCL/FSDP）：未做，
  只有 trait 接缝 + CPU 模拟；单卡单进程仍是真训练形态。
- **Gradient checkpointing 上卡验证**：未做（CPU 梯度对照已过）。
- **torch.compile 等价物 / HIP Graph 训练捕获**：未做（Graph
  API 在 rocm 层预留，Trainer 未接）。
- **device 侧 loss 累积**：每 micro-batch `loss.item()` 同步
  下载（bakeoff 同样付这个同步）；异步累积未做。
- **数据管线**：无 tokenizer、无 packing、无文档边界处理、
  无多文件 shard 轮换——输入就是预 tokenize 的扁平 .bin。
- **LR 调度变体**：只有 warmup+cosine；无 WSD/linear/constant
  with restarts。无 horizon（total_tokens/max_steps 都不设）时
  cosine 段保持峰值 lr，已在代码注释明示。
- **EMA / SWA / 权重平均**：未做。**loss scale（fp16）**：
  故意不做，论证见 scaler 节（无 f16 路径、bf16 范围同 f32）。
- **ROCm 上卡验证**：训练循环的 ROCm 路径（模型 to(Rocm)、
  fused AdamW、device clip、bf16 GEMM）代码就绪但**尚未在真卡
  跑过**；CPU 数字不能外推 GPU。

## Muon 优化器（`OptimizerKind::Muon`）

`optim::Muon` + `optim::MuonAdamW`，Trainer 里
`TrainConfig { optimizer: OptimizerKind::Muon, .. }` 启用。
配方与 bakeoff `--muon` 对齐：

- 分组：2D 矩阵权重 → Muon；embedding/head/范数/bias/标量 →
  AdamW（wd=0，betas/eps 同 config）。`optim::split_muon_adam`
  按名字+ndim 分组、保持构造顺序（checkpoint 状态是位置性的）。
- 更新：`buf = 0.95·buf + g`；Nesterov `u = g + 0.95·buf`；
  五次 Newton-Schulz（系数 3.4445/−4.7750/2.0315，Frobenius
  归一化、高矩阵转置、5 步）正交化；`p *= (1 − lr_base·wd)`，
  `p -= 33·lr_base·sqrt(max(1, rows/cols))·X`。即 Muon 组
  lr = 33× base、组 wd = wd/33，调度器仍按 base lr 驱动。
- NS 性质（测试钉住）：系数是为恰好 5 步调的，奇异值落在约
  [0.5, 1.5] 而非精确 1，多迭代会振荡不收敛——这是 Muon 的
  设计点（近似正交化），不是 bug。f32 迭代（bakeoff
  `p.grad.float()` 同；Keller 参考实现用 bf16，我们更准）。
- 状态：动量缓冲 + step_count 进 MFCK（MFTR 段标记），续训与
  不间断逐位一致（CPU 测试）。

**与 bakeoff 的两处故意差异（审计结论）**：

1. bakeoff 过滤条件是 `"embed" not in n and "head" not in n`，
   但模型 tied embedding 名为 `emb.weight`，两个子串都不含——
   所以 bakeoff `--muon` 实际上把 embedding/head 也 Muon 了，
   与配方意图（embedding/head 走 AdamW）不符。我们显式排除
   `emb.weight`。若要逐位复现 bakeoff 的实际行为（而非意图），
   需要改 `optim::is_muon_param` 并知悉后果。
2. bakeoff `MuonAdamW.state_dict()` 返回 `{}`，resume 时动量
   缓冲静默清零。我们存缓冲，续训精确。

**性能诚实账**：Muon 是 host 数学（同 SGD），无 HIP
Newton-Schulz kernel。ROCm 参数 step 时下载 grad/权重、CPU
正交化、再上传——每矩阵一次同步，290M 规模下这会主导步时。
它是 CPU 验证过的正确性路径，**不是 GPU 性能路径、未上卡
验证**；上卡跑 Muon 前需要 HIP NS kernel（kernels/hip 地盘）。

## Gradient checkpointing（`grad_checkpoint: true`）

按 block 分段：前向每 block 在 `no_grad` 下跑，只保留 block
输入（detached 副本）+ 输出 leaf；loss backward 后逆序重算
每 block 并把 grad-output 反传过重算图，累积参数梯度、把
输入梯度注入上一 block 的输出 leaf。Trainer 在
`micro_batch_backward` 里接线（embedding → blocks →
last RMSNorm → tied head → CE，bf16/fused-CE 开关照常），
通用件是 `train::GradCheckpoint`（任意确定性分段可用）。

- 正确性：CPU 对照测试（Linear 堆叠 + tiny MoreLFlash 整训
  4 步）梯度/loss/权重与不检查点差 <1e-5。块内无 dropout/RNG
  是前提；随机分段重算会算出与前向不同的函数（PyTorch
  checkpoint 保存 RNG 状态，我们不保存——本模型不需要）。
- 内存/计算权衡：激活从 O(layers × 每层中间量) 降到
  O(layers × 边界 [B,T,D] ×2) + 一层重算峰值；代价是每
  micro-batch 多一次 block 前向（总步时约 +33%，fwd:bwd≈1:2
  口径，未含 launch 效应）。`activation_bytes_estimate` 给
  相对量级估算（假设写在函数文档里：每层约 B·T·(8D+2FFN)
  个 f32，未计 attention scores/delta chunk state；decayaf
  形状 20 层 mb8 seq2048 估算检查点版 < 不检查点的 1/3）。
  本实现每段保留两份边界（saved input + output leaf，相邻
  边界重复），理想实现是一份——估算已按两份算。
- 未上卡验证：机制是设备无关的 tensor op，但只在 CPU 跑过。

## 分布式数据并行（接口 + CPU 模拟，RCCL 未实现）

`train::GradAllReduce` trait 是接缝：每 rank 传每参数 grad
buffer、拿回跨 rank 均值；`Trainer::set_all_reduce` 后每步
在累积后、clip 前平均梯度（clip 范数与更新都是大 batch
口径）。`DistConfig { world_size, rank }` 做身份校验。

- `LocalAllReduce::group(world)` 是 CPU 多线程模拟（barrier +
  均值，f64 累积，可多轮复用，shape 不一致全 rank `Err` 不
  死锁）。测试钉住：多轮均值正确、4 shard 梯度均值 =
  大 batch 梯度（等 micro-batch 前提，Trainer 同 config 保证）、
  `average_grads` 的存在性语义（某 rank 无 grad 的参数贡献零
  且全 rank 收到平均 grad 保持 lockstep；全 rank 都无 grad 的
  参数如 `wa` 保持无 grad，不会因零 grad 开始 decay）。
- 数据分片：随机窗口模式各 rank 用不同 seed（窗口统计独立、
  可重叠）；epoch 模式用 `EpochSampler::with_shard(rank, world)`
  得到不交 chunk 集、并集为整 epoch。权重广播不做：各 rank
  同 seed/同 checkpoint 构造、平均梯度相同即保持 lockstep。
- **未实现，明说**：RCCL/NCCL 无绑定（`src/rocm.rs` 无
  communicator API、无多设备 context 管理），device-resident
  多卡 all-reduce 不存在。当前 trait 是 host `Vec<f32>` 形状，
  `average_grads` 在 ROCm 上会逐参数下载/回写（同步）——
  正确性接缝不是性能路径。真 RCCL 后端要么经 host 中转
  （每步同步账），要么 trait 长 device-buffer 方法；等有第二
  张卡可验证时再定。FSDP/参数分片未做。

## Grad scaler：为什么不实现

结论：**不需要，也不实现**。论证：

1. 本 crate 无 f16 dtype/路径（`DType` 只有 F32/Bf16），
   scaler 存在的理由（f16 指数范围窄、max 65504、小梯度
   underflow 到零）不成立。
2. bf16 与 f32 同为 8 位指数，max finite ≈ 3.4e38 量级；
   1e-30 的梯度 bf16 仍可表示（相对舍入、无 underflow 悬崖）。
   测试 `bf16_range_needs_no_grad_scaler` 钉住这两点。
3. 主权重/grad/optimizer moments 恒 f32，bf16 只舍入 GEMM
   操作数（`bf16_linear`）；loss/grad 的动态范围问题由
   非有限跳步 + grad clip 兜底（bakeoff 同样无 scaler，
   autocast bf16）。
4. 若未来加 f16 路径，scaler 必须随之加（动态 scale +
   inf/nan 跳步联动），不能先加一个无人调用的 scaler 充数。

## 数据采样审计：随机窗口 vs epoch shuffle

对照 `morel-bakeoff/train.py` 源码逐项核实：

| 项 | bakeoff | MoreLFlow 默认 | epoch 模式（opt-in） |
|---|---|---|---|
| 取窗口 | `randint(len−seq−1)` 独立随机起点 | 同公式（splitmix64，序列不同、分布同） | 非重叠 chunk（`seq+1` 步长）每 epoch Fisher-Yates 洗牌 |
| 覆盖 | 有放回、重叠、部分 token 长期不见 | 同 | 每 chunk 每 epoch 恰一次 |
| 边界 | 起点任意；语料末 token 永不作 target（off-by-one 保留） | 同 | chunk 对齐、上下文不跨 chunk；尾部 `len%(seq+1)` token 永不用 |
| epoch 概念 | 无（total_tokens 定步数） | 无 | 有 epoch/cursor，batch 可跨 epoch 边界填充 |
| 状态 | torch Generator state | u64 splitmix 状态 | u64 packed (epoch, cursor)，置换由 (seed, epoch) 再生 |
| DDP 分片 | 无 | 不同 seed | `with_shard` 不交分片 |

结论：0.3B bakeoff 对齐路径保持随机窗口默认；epoch 模式
（`SamplingMode::EpochShuffle`）服务于要精确 epoch 语义/
无重复保证/干净分片的运行，两者状态语义不同、续训模式
不匹配 `Err`，不可中途切换。Prefetch 只实现随机窗口，
epoch 模式调用 `train_steps_prefetch` 明确 `Err`。

## Eval 并行（`eval_parallel`）

窗口先串行预采样（与 `eval` 同 seed 同序列），再分给 std
线程；每 worker 用当前权重建副本模型（`Tensor` 是 Rc、
不可跨线程共享活模型）`no_grad` 打分，按 batch 序求和——
CPU 上与串行逐位一致（测试 threads=1/3/12/64 全等）。
限 CPU：ROCm trainer 调用明确 `Err`（不静默在 CPU 评副本）；
副本要拷全权重，batch 数大时才划算，20 batch 默认 eval
串行即可。活模型的 train/eval 模式与 sampler 不受影响。


## GPU 空出后的验证命令

卡空闲后（先确认没有别人的训练在跑），按顺序：

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cd ~/workspace/morel-flow

# 1) ROCm 构建 + 既有对齐检查（CPU vs ROCm loss/grad/AdamW 一步）
cargo run --release --features rocm --example rocm_train_step -- --check

# 2) tiny 模型 ROCm 真训冒烟（合成数据，验证 Trainer 全链路在卡上）
cargo run --release --features rocm --example train_morel -- \
    --device rocm --steps 20 --log-every 1

# 3) 全尺寸 bf16 短跑（真实语料；先小步数看 loss/grad_norm 有限、tok/s 量级）
cargo run --release --features rocm --example train_morel -- \
    --device rocm --no-tiny --bf16 \
    --data data/train.bin --val-data data/val.bin \
    --seq 2048 --micro-batch 8 --accum 16 \
    --lr 6e-4 --warmup 200 --steps 50 --log-every 5 \
    --ckpt runs/ckpt.mfck

# 4) 续训验证（同命令加 --resume --steps 100，看 step 接续、loss 不跳变）
```

验收关注点：loss 与 CPU/bakeoff 同配置量级一致、grad_norm
有限、无 skipped 连发、checkpoint 能存能读（3.5GB 写盘时间
计入）、稳态 tok/s 按 BENCHMARK.md 协议测（预热、同步、
含 optimizer）再谈 30k。**在第 3 步实测之前，不声称任何
GPU tok/s。**

## 与 30k 目标的关系

训练模块本身不产生速度：它把 micro/accum/seq、bf16 开关、
clip、optimizer 步序按 bakeoff 口径固定下来，使 BENCHMARK.md
的 30k 验收（W7900D、seq2048/mb8/accum16、bf16、稳态含
optimizer）测的是算子而不是训练脚本差异。已知的每步固定
开销：每 micro-batch 一次 `loss.item()` 同步、clip 时一次
grad_norm 读回——bakeoff 同样付，量级远小于 262k token 的
计算量；若实测显示同步占比异常，再做 device 侧累积。
30k 是否达成只看上卡实测，本文不预判。
