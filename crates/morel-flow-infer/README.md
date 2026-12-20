# morel-flow-infer — MoreLFlow 推理子库

MoreL Flash 的 CPU 推理全栈：量化权重（int8/int4）、增量解码
（delta 常数状态 + attention KV）、投机解码、MFQI 量化权重格式，
以及其上的 CLI 二进制 `morel-infer` 与 OpenAI 兼容 HTTP 服务。
主库 `morel-flow` 是训练/算子层；本子库是部署层，只依赖主库，
零第三方 Rust 依赖（与主库同一约定）。

> 状态说明：本子库为本轮新建，各模块细节**以代码为准**。
> 文中的性能目标是**目标**，不是已测结果——本地 VM 实测表
> 在文末（共享配额、争抢中，量级参考）。目标机实测之前，
> 不声称已达 100 tok/s，也不声称已超越 llama.cpp。

## 目标定版

| 项 | 定版 |
|---|---|
| 目标主机 | 4 核 CPU、4 GB 内存（无 GPU） |
| 模型 | 0.3B MoreLFlash（默认配置，290,743,296 参数，见下算账） |
| 速度目标 | 量化后 decode **≥ 100 tok/s**（单序列、greedy、短至中等上下文） |
| 对照目标 | 同机、同参数规模、同量化档位、同 prompt 长度下 decode 快于 llama.cpp |
| 内存目标 | 权重 + cache + 运行时在 4 GB 内留足余量（见预算表） |

为什么这个目标在物理上成立、又在哪里会卡住，见「算账」一节：
一句话，Q4 权重每 token 约读 164 MB，100 tok/s 需要约 16.4 GB/s
的持续内存读带宽——双通道 DDR4/DDR5 主机够得着，单通道 DDR4 很勉强；
长上下文时 KV 重读会再叠加一笔，`--kv-int8` 是那时的必需项。

## 结构图（全栈层）

```text
┌──────────────────────────────────────────────────────────────┐
│ 应用层                                                        │
│   morel-infer CLI   generate / quantize / bench / serve / info │
│   HTTP 服务         OpenAI 兼容 /v1/chat/completions、        │
│                     /v1/completions（SSE 流式）、/health、    │
│                     /metrics；默认只绑 localhost              │
├──────────────────────────────────────────────────────────────┤
│ 推理子库 morel-flow-infer（本 crate）                         │
│   Engine / Session  prefill（分块）/ decode_step / generate   │
│   量化              int8/int4 分组量化 GEMV/GEMM、kv-int8    │
│   投机解码          ngram + draft 提议、整段 verify          │
│   BPE/beam/batch    SporePiece tokenizer、beam search、      │
│                     连续批处理 + chunkwise prefill 调度      │
│   MFQI 格式         量化权重落盘/直读（免 f32 中间副本）      │
├──────────────────────────────────────────────────────────────┤
│ 主库 morel-flow                                               │
│   models::MoreLFlash（decayaf delta + attention 混合）        │
│   inference::SamplerConfig（greedy/temp/top-k/top-p）         │
│   log 模块          morel_flow::log_*，MOREL_LOG 环境变量     │
│   CPU SIMD / ROCm 算子（训练与正确性 oracle）                 │
└──────────────────────────────────────────────────────────────┘
```

三层 API 的划分与各自示例见 `docs/LAYERS.md`（主库层 / 子库层 /
应用层）；主库增量解码的数学等价性与 cache 结构见
`docs/INFERENCE.md`。CLI 子命令、HTTP 端点与日志级别的细节以
各自代码与 `--help` 为准，本文不复述易漂移的细节。

## 快速开始

```rust
use morel_flow::inference::SamplerConfig;
use morel_flow::models::{MoreLFlash, MoreLFlashConfig};
use morel_flow_infer::quant::QuantKind;
use morel_flow_infer::{Engine, EngineConfig, GenerateOptions, QuantConfig};

let model = MoreLFlash::new(MoreLFlashConfig::default()); // 0.3B
let engine = Engine::from_model(&model, EngineConfig {
    threads: 4,
    quant: QuantConfig {
        kind: Some(QuantKind::Int4),
        group_size: 64,
        quantize_embedding: true, // tied embedding/head 必须量化，见算账
    },
    kv_int8: true,
})?;

let opts = GenerateOptions {
    max_new_tokens: 128,
    sampler: SamplerConfig::greedy(),
    speculative: false,
    draft_len: 4,
};
let out = engine.generate(&prompt_ids, &opts, &mut |tok| {
    print!("{tok} "); // 流式回调，返回 false 提前停
    true
})?;
println!("decode {:.1} tok/s",
    out.stats.generated_tokens as f64 / (out.stats.decode_ms / 1e3));
```

逐步控制用 `engine.session()`：`prefill(&[usize]) -> Result<Vec<f32>>`
（返回末位 logits）、`decode_step(token) -> Result<Vec<f32>>`、
`position()`、`cache_bytes()`。`engine.memory_bytes()` 报告引擎
常驻字节（权重为主），`engine.config()` 回读配置。

基准（随机权重，只测 machinery 吞吐）：

```bash
# 默认 tiny + medium 对照表
cargo run --release -p morel-flow-infer --example bench_infer
# medium + int4 + 投机 + kv-int8
cargo run --release -p morel-flow-infer --example bench_infer -- \
    --config medium --quant int4 --group 64 --threads 4 \
    --prompt-len 128 --gen-len 64 --repeat 3 --speculative --kv-int8
# 0.3B 本体（短生成；注意 f32 源模型约 1.16 GB，量化后释放）
cargo run --release -p morel-flow-infer --example bench_infer -- \
    --config default --quant int4 --threads 4
```

`bench_infer` 参数：`--config tiny|medium|default`（medium 为
bench 自定 d=512/layers=8/heads=8/ffn=1408/vocab=8192，约 29.9M
参数，非发布规格）、`--threads N`（默认 4，模拟目标机）、
`--quant none|int8|int4`、`--group N`（默认 64）、
`--prompt-len`、`--gen-len`、`--repeat`、`--speculative`、
`--draft-len N`、`--kv-int8`、`--no-quantize-embedding`。
输出 prefill tok/s、decode tok/s、首 token 延迟（prefill 耗时）、
引擎内存字节、投机接受率；先 warmup 一轮（生成截断至 16 token），
汇总取 `--repeat` 的中位数。随机权重下输出 token 无意义，
只有形状与吞吐可读。

## 算账：0.3B 在 4 核 4 GB 上为什么可能、哪里卡

### 参数与权重字节

默认配置 vocab=32768, d=1024, 20 层（10 delta + 10 attention,
`transformer_every=2`）, heads=16, ffn=2816。参数总数
**290,743,296**（`MoreLFlashConfig::num_params()` 公式值，含
tied embedding/head 33,554,432 与 decayaf 未用的 `wa`）。
其中矩阵参数 290,455,552，小参数（norm/taps/ww/walpha/wg 等）
287,744 个，量化时通常留 f32（约 1.15 MB，可忽略但计入下表）。

| 存储 | 权重数据 | scales（group=64, f32） | 小参数 f32 | 合计 |
|---|---|---|---|---|
| f32 | 1,162.97 MB | — | （已含） | **≈1.16 GB**（1109 MiB） |
| Q8 (int8) | 290.74 MB | 18.17 MB | 1.15 MB | **≈309.8 MB**（295 MiB） |
| Q4 (int4) | 145.37 MB | 18.17 MB | 1.15 MB | **≈164.5 MB**（157 MiB） |

scales 账：290,743,296 / 64 × 4 B = 18,171,456 B ≈ 18.2 MB。
即 Q4/group64/f32-scale 是 4.5 bit/参数（与 llama.cpp Q4_0 的
4 bit + f16 scale/32 同为 4.5 bpw，档位可比）；group=32 时
scales 翻倍至 36.3 MB（5.0 bpw），group=128 时减半至 9.1 MB
（4.25 bpw），精度/体积取舍以实测困惑度为准，本文不预判。

⚠️ **tied embedding/head 是最大的单项**：33.55M 参数占总量
11.5%。embedding 查表每 token 只读一行（4 KB），但 tied head
做 logits 时是整张 `[32768, 1024]` 的 GEMV——每 token 全读。
若 `quantize_embedding=false`，其余 Q4 + embedding f32 合计
约 279.9 MB，比全 Q4 多读 115 MB/token。**冲 100 tok/s 必须
量化 embedding**，bench 默认即如此（`--no-quantize-embedding`
仅作对照）。

### 带宽账：100 tok/s 需要多少 GB/s

Decode 是 GEMV 主导、权重每 token 流式读一遍（batch=1 时
权重无法在 token 间复用出 cache——164 MB 远超任何 L2/L3）。
按上表合计字节 × 100 tok/s：

| 存储 | 每 token 读权重 | 100 tok/s 需带宽 |
|---|---|---|
| Q4 group64 | ≈164.5 MB | **≈16.4 GB/s** |
| Q8 group64 | ≈309.8 MB | ≈31.0 GB/s |
| f32 | ≈1163 MB | ≈116 GB/s（桌面内存不可能，f32 只作对照） |

典型主机内存理论带宽（假设值，实际以目标机实测为准；
持续可达通常为理论值的 60–80%）：

| 内存配置（假设） | 理论带宽 | 按 65% 估持续 | 对 Q4 16.4 GB/s |
|---|---|---|---|
| DDR4-3200 单通道 | 25.6 GB/s | ≈16.6 GB/s | 勉强贴线，无余量 |
| DDR4-3200 双通道 | 51.2 GB/s | ≈33.3 GB/s | 约 2.0× 余量 |
| DDR5-4800 双通道 | 76.8 GB/s | ≈49.9 GB/s | 约 3.0× 余量 |
| DDR5-5600 双通道 | 89.6 GB/s | ≈58.2 GB/s | 约 3.6× 余量 |

结论：**双通道机器上带宽不是瓶颈**，瓶颈会落在 int4 解包/
反量化指令吞吐、线程同步与小算子（norm/delta 递推/采样）
的固定开销上；单通道 DDR4 则带宽先到顶，100 tok/s 基本无望。
计算量侧：decode 约 2×290.7M ≈ 0.58 GFLOP/token，
100 tok/s 即约 58 GFLOPS 有效算力——4 核 AVX2+FMA 的 f32
峰值（约 3 GHz、双 FMA 口径约 768 GFLOPS 理论）足够，
但 GEMV 的算术强度低，实际拼的是访存与解包流水线，
不是 FLOP 峰值。Prefill 相反，是 GEMM 计算主导，
tok/s 随 prompt 长度与线程扩展性走，单独报告、不与 decode 混算。

### Cache 账：delta 常数 + KV 线性（及长上下文的隐藏带宽）

与 `docs/INFERENCE.md` 同口径（10 delta + 10 attention 层）：

- delta state：16 heads × 64 × 64 × 4 B × 10 层 = **2.5 MiB，常数**；
  tap 历史另 80 KiB，常数。序列多长都不涨。
- KV cache：2(K,V) × 1024 × 4 B × 10 层 = **80 KiB/token（f32）**；
  int8 数据约 20 KiB/token（另加 scales，量级约 +5–10%，
  以实现为准），约 1/4。

容易漏算的是 **decode 每步要重读全部 KV** 做注意力：
上下文 T 时每生成一个 token 额外读 80 KiB×T（f32）。

| 上下文 T | KV 占用 f32 / int8 | 每 decode token 重读 KV f32 / int8 | 100 tok/s 时的 KV 带宽 f32 / int8 |
|---|---|---|---|
| 128 | 10 / 2.5 MiB | 10 / 2.5 MiB | 1.0 / 0.26 GB/s |
| 1024 | 80 / 20 MiB | 80 / 20 MiB | 8.4 / 2.1 GB/s |
| 4096 | 320 / 80 MiB | 320 / 80 MiB | 33.6 / 8.4 GB/s |

所以 100 tok/s 目标的成立域是**短至中等上下文**（T≲1024 时
Q4 权重 16.4 + KV int8 2.1 ≈ 18.5 GB/s，双通道舒适）；
T=4096 且 KV f32 时光 KV 就要 33.6 GB/s，与权重叠加后
双通道 DDR4 也吃紧——长上下文必须开 `kv_int8`，且速度目标
应按 T 分档报告，不许拿短上下文数字冒充长上下文。

### 4 GB 内存预算（Q4 group64，单序列）

| 项目 | ctx=1024 | ctx=4096 |
|---|---|---|
| Q4 权重（含 scales + 小参数 f32） | 157 MiB | 157 MiB |
| delta state + tap 历史（常数） | 2.6 MiB | 2.6 MiB |
| KV cache（int8 数据口径） | 20 MiB | 80 MiB |
| KV cache（f32 口径，对照） | 80 MiB | 320 MiB |
| 激活/logits/工作缓冲（logits 本身 128 KiB，余量估） | ≲16 MiB | ≲16 MiB |
| 二进制 + 线程栈 + 分配器余量（估） | ≲128 MiB | ≲128 MiB |
| **合计（kv-int8）** | **≈324 MiB** | **≈384 MiB** |
| 合计（KV f32） | ≈384 MiB | ≈624 MiB |

4 GB 里占不到 1/6——内存容量从来不是这个模型的约束，
**带宽才是**。真正的峰值风险在加载路径：`Engine::from_model`
需要 f32 源模型（1.16 GB）与量化副本共存，峰值约 1.33 GB，
仍在预算内但浪费；MFQI 格式直读量化权重就是为消掉这个峰值
（以实现为准）。Q8（295 MiB）同样装得下，取舍纯粹是
带宽（31 GB/s）与精度之争。

## 与 llama.cpp 的对照方法（未实测）

**尚未实测**，以下是对照协议与命令模板，有条件时照此跑，
跑完把数字填进文末实测表再下结论。禁止在实测前声称超越。

对照原则：同机（同一台 4 核 4 GB 主机、关睿频波动或注明）、
同参数规模（约 0.3B）、同量化档位（Q4 约 4.5 bpw 对 Q4_0）、
同 prompt 长度、同生成长度、greedy、同线程数（4）。
诚实边界：llama.cpp 跑不了 MoreLFlash 的 delta 混合架构，
对照物是同规模 dense Transformer 的 GGUF——比的是**同规模
模型的部署吞吐**，不是同架构、同质量；质量对照（困惑度）
另行做，不许用速度数字暗示质量等价。我们的结构性优势
（一半层常数状态、KV 斜率减半）在长上下文才显现，
对照应含 T=128 与 T=1024 两档。

llama.cpp 侧（模板，路径/模型名按实机替换）：

```bash
# 构建（CPU only）
cmake -B build -DGGML_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4 --target llama-bench llama-cli

# 基准：pp = prefill(prompt 处理), tg = decode(生成)
./build/bin/llama-bench -m ./model-0.3b-q4_0.gguf \
    -t 4 -p 128 -n 64 -r 3
./build/bin/llama-bench -m ./model-0.3b-q4_0.gguf \
    -t 4 -p 1024 -n 64 -r 3

# 端到端体感（greedy）：看 llama-cli 报告的 eval / prompt eval tok/s
./build/bin/llama-cli -m ./model-0.3b-q4_0.gguf \
    -t 4 -n 64 --temp 0 -p "<与我方等长 prompt>"
```

我方同条件：

```bash
cargo run --release -p morel-flow-infer --example bench_infer -- \
    --config default --quant int4 --group 64 --threads 4 \
    --prompt-len 128 --gen-len 64 --repeat 3 --kv-int8
# 或 CLI: morel-infer bench ...（参数以 --help 为准）
```

记录时注明：CPU 型号/核数/内存通道与频率、llama.cpp commit、
GGUF 量化类型、我方 group 大小与 kv-int8 开关、两边各自的
prefill/decode tok/s 与首 token 延迟。投机解码是独立变量：
对照基线两边都关，我方开投机的数字单列并附接受率。

## 已实现 / 未实现

已实现（本轮子库范围，细节以代码为准）：

- 量化：int8/int4 分组量化权重、量化 GEMV（decode）/GEMM
  （prefill）、tied embedding/head 可选量化；
- 增量解码：delta 常数状态 + attention KV 的 Session 步进，
  prefill 分块处理长 prompt；
- KV int8 cache（长上下文带宽/容量约 1/4）；
- 投机解码：ngram + draft 提议、整段 verify，stats 报告
  proposed/accepted/verify_steps；
- MFQI 量化权重格式：落盘与直读，避免 f32 中间副本峰值；
- SporePiece BPE tokenizer（`bpe`）：零依赖读 HF `tokenizer.json`
  （ByteLevel + GPT-2 正则等价切分；v2 的 GPT-4 Split 亦可），
  特殊 token、encode/decode 往返；CLI/HTTP 文本路径经
  `--tokenizer <tokenizer.json>` 接入，未给时回退字节 tokenizer；
- beam search（`beam`）：长度惩罚、EOS、n-best；beam=1 与 greedy
  逐 token 一致（测试钉住）。分支靠 session 回放（见下未实现）；
- 连续批处理（`batch`）：迭代级调度、多请求队列进出不阻塞、
  chunkwise prefill（长 prompt 分块喂入不挡其他序列 decode）；
  与单序列结果逐 token 一致（测试钉住）。库层 API，HTTP 服务
  尚未接入（仍串行 engine mutex）；
- 全栈层：`morel-infer` CLI（generate/quantize/bench/serve/info）、
  OpenAI 兼容 HTTP 服务（/v1/chat/completions、/v1/completions、
  SSE 流式、/health、/metrics，默认 localhost）、
  主库 `morel_flow::log_*` + `MOREL_LOG` 环境变量、
  三层 API 文档 `docs/LAYERS.md` 与分层示例。

未实现 / 不声称：

- BPE 的冷门形状：normalizer/post-processor、byte_fallback、
  非 GPT-2/GPT-4 的 Split 正则等在加载时明确报错，不近似；
  Unicode 字符类用 `is_alphabetic/is_numeric/is_whitespace`
  近似 `\p{L}/\p{N}/\s`（生僻组合记号可能有别）；
- 融合式 batched decode 内核（多序列共享一遍权重读取）：
  连续批处理目前是调度层，序列仍逐个 decode_step；
  HTTP 服务接入批处理调度亦未做；
- `Session::fork`（含 KV 拷贝的分支原语）：beam 额外子假设
  目前靠 prompt 回放，宽 beam + 长 prompt 有重复 prefill 成本；
- logits processor 链；
- GPU 推理性能数字（本子库定位 CPU 部署；ROCm 训练侧
  验证状态见主库文档）；
- 100 tok/s 与「超越 llama.cpp」——**目标，未实测**（见下表）。

拿不准的条目一律以代码为准；本清单随整合更新。

## 本地实测（2026-12-16，开发 VM，非目标机）

口径：随机权重、greedy、`bench_infer` repeat=3 中位数；
机器为共享配额 VM（nproc=4，宿主机 AMD EPYC 9D25，实测时
load≈4、另有编译任务争抢，数字波动大），内存带宽与目标机
不可比，只能证明 machinery 跑通并给出量级，**不能**外推到
4 核 4 GB 目标机结论。

| 机器 | config | quant/group | threads | prompt/gen | prefill tok/s | decode tok/s | ttft ms | 引擎 MiB | 接受率 |
|---|---|---|---|---|---|---|---|---|---|
| 开发 VM（争抢中） | tiny | int4/64 | 4 | 64/64 | 51,917 | 43,809 | 1.23 | 0.33 | n/a |
| 开发 VM（争抢中） | medium（29.9M） | int4/64 | 4 | 64/64 | 210 | 111 | 305 | 22.34 | n/a |
| 开发 VM（争抢中） | medium（29.9M） | int8/64 | 4 | 64/64 | 175 | 196 | 366 | 36.59 | n/a |
| 开发 VM（争抢中） | medium（29.9M） | none(f32) | 4 | 64/32 | 38 | 44 | 1,674 | 120.31 | n/a |
| （待测，目标机） | default(0.3B) | int4/64 | 4 | 128/64 | — | —（目标 ≥100） | — | — | — |
| （待测，目标机） | llama.cpp 0.3B Q4_0 | q4_0 | 4 | 128/64 | — | — | — | — | n/a |

差距分析（诚实版）：medium int4 的隐含流式带宽仅约
2.6 GB/s（引擎字节 × decode tok/s），离 0.3B@100 tok/s
需要的约 16.4 GB/s 还差约 6×——其中 VM 共享配额与争抢
占大头（同一 bench 数分钟后复跑曾掉到 23 tok/s），
其次是每 token 数十次小矩阵的线程池同步与 delta/注意力
标量段。目标机（独占 4 核、双通道内存）实测前，
100 tok/s 仍是目标不是结论；下一步优化顺序：独占机器
复测基线 → 减少小矩阵并行同步（融合投影/门控）→
int4 解包内核带宽复核 → 投机解码在真实权重上的接受率。

## 2026-12-18 CPU 优化轮（profile + 对照）

口径：开发 VM（4 vCPU、共享配额、争抢严重，绝对数波动极大，
同配置 decode 见过 4–311 tok/s），medium int4、4 线程、
prompt128/gen64、交错 A/B 取中位。**只证明相对收益，
不外推目标机，100 tok/s 仍未达成未声称。**

Profile 分段（decode µs/token，profiling 开）：
旧 6815 — GEMV 75.3%、head 8.3%、attention 8.3%、
small(norm/逐元素/门) 4.6%、delta 3.0%、sampling 0.4%，
44 次 GEMV 调用/token；新 3855 — GEMV 68.4%、head 10.4%、
attention 9.0%、delta 7.8%、small 3.8%、sampling 0.3%，
32 次调用/token。埋点：`Session::set_profiling/profile()`
+ `bench_infer --profile`。

优化后对照（交错 A/B 中位）：decode 155.7 → 287.3 tok/s
（约 1.85×），prefill ~212 → ~504 tok/s（约 2.4×）。
主要归因：int4 VNNI+VBMI 内核（multishift 解包 +
vpdpbusd，激活按组动态量化，无 VBMI 回退 FMA）、去
per-group 水平求和 + 行预取、q/k/v 与 gate/up 融合
dispatch（44→32 次/token）、线程池原子发布 + 按矩阵
大小选执行者数（小矩阵少开线程；spin 在本 VM 实测
有害，默认关，`MOREL_POOL_SPIN/YIELD` 可在专用机重测）、
串行段 SIMD 与向量化 exp（silu/tanh）、RoPE 表共享、
greedy 流式 argmax 免全词表物化、prefill 4-token 分块
共享解包权重。注意 VNNI 激活量化使 int4 logits 与旧
FMA 路径有量化级差异（容差内），greedy token 可能不同。

内存/冷启动：MFQI v2 payload 64B 对齐 + mmap 零拷贝
加载（v1 兼容拷贝路径）、流式保存、KV 预分配
（`Session::reserve_kv`）、decode 无每 token 分配。
实测干净进程：medium 文件 16.20MiB、load 16ms、峰值
RSS 27.6MiB（旧 load 78–82ms）；0.3B 文件 156.94MiB、
load 144ms、生成后峰值 RSS 186MiB；0.3B 在本 VM decode
36.4 tok/s（权重流 157MB/token ≈ 5.7GB/s，瓶颈在
共享宿主带宽/调度）。4GB 预算（0.3B int4、ctx4096
f32 KV）：权重 157 + delta 状态 2.6 + scratch ~10 +
KV 320 + 运行时 ~10 ≈ 500MiB，远低于 4GB。
