# MoreLFlow 推理（Inference）

MoreL Flash 的增量解码、采样、生成循环与 tokenizer 接口。实现在
`src/inference.rs`，单步步进在 `src/models.rs` 末尾
（`MoreLFlash::forward_step` / `prefill`）。CPU 是正确性 oracle；
ROCm 路径走同一套算子，**尚未在 GPU 上验证，不声称任何 GPU 数字**
（验证命令见文末，GPU 空出后跑）。

## 核心数学：单步递推与 chunkwise 精确等价

Delta 层单步（每 head，`u = normalize(k)`）：

```text
S   <- alpha * S                    # alpha: per-head 标量
e    = (v - u @ S) / 1.0001         # 1.0001 是 chunkwise 三角矩阵对角
S   <- S + beta * u^T @ e           # beta: per-token 标量
mem  = q @ S                        # read-after-write, qscale = 1
local = taps[0]*v + taps[1]*v_prev1 + taps[2]*v_prev2   # 步后移位, 初始零
```

这不是近似：把递推在一个 chunk 内展开，正好得到 chunkwise 的三角求解
`(1.0001 I + L) e = v - d*(u@S0)` 与读出
`d*(q@S0) + tril0((q u^T)*ratio) @ (beta*e)`——衰减后的状态里已经包含
本 chunk 内每个先前写入乘上其 ratio `d_t/d_m`。**漏掉 `/1.0001` 会每步
系统性偏差。** 其余与 `MoreLBlock::forward` 相同（norm / wqkv 的 tanh qk /
`beta = sigmoid(ww[..,0]+2)*beta_scale` /
`alpha = floor + (0.999-floor)*sigmoid(walpha+5)` / wo / post /
`gate = sigmoid(wg)` / SwiGLU）。

Transformer 层单步：norm / wq/wk/wv、split heads、
`rope_bhtd(pos_offset = 当前 position)`、K/V 沿 dim=2 拼进 cache、
SDPA 用 **`causal=false`**（cache 里全是过去+当前，无可 mask；
SDPA 的 causal 模式假设 Lq==Lk 从 0 对齐，单 token step 不能用）、
wo / post / SwiGLU（ffn_gate/ffn_up 分开）。

等价性由测试钉住：tiny 配置（chunk=4）seq=13 跨三个 chunk 边界、
batch=2，逐步 logits 与整段 `forward_ids` 对应位置逐一比对，
hybrid / 纯 delta（`transformer_every=0`）/ 纯 Transformer
（`transformer_every=1`）三种混合容差均 ≤ 1e-4（实测值见测试输出）。

Prefill 目前是逐 token 步进（正确性优先）：复杂度 O(seq) 步，
delta 层每步 O(1) 状态、注意力层每步对增长中的 KV 做注意力。
Chunkwise prefill（复用训练扫描）**未实现**。

## Cache 结构与内存：常数状态 vs 线性 KV

`MoreLFlashCache` 按层分两种（`LayerCache`）：

- `Delta { state [B,H,dh,dh], v_prev1/v_prev2 [B,D] }`——大小与序列长度无关；
- `Attention { k, v: Option<[B,H,T,dh]> }`——随 T 线性增长。

batch 在构造时固定。`reset()` 清零重来；`clone()` 是**深拷贝**
（经 `detach()` 真拷贝数据；`Tensor::clone`/`contiguous()` 在本框架是
共享句柄），克隆出的 cache 可独立步进（分支搜索/speculative 的基础件）。
`memory_bytes()` 是当前实际占用；`estimate_memory_bytes(config, batch, seq)`
不建模直接算精确字节数。

默认配置（vocab 32768, d 1024, 20 层 = 10 delta + 10 attention,
16 heads, dh 64），每条序列、f32 存储：

| 项目 | 每层 | 10 层合计 | 随 T |
|---|---|---|---|
| delta state `16*64*64*4 B` | 256 KiB | 2.5 MiB | **常数** |
| tap 历史 `2*1024*4 B` | 8 KiB | 80 KiB | **常数** |
| KV cache `2*1024*4 B`/token | 8 KiB/token | 80 KiB/token | 线性 |

| 序列长度 T | delta 部分（常数） | KV 部分 | 合计/序列 |
|---|---|---|---|
| 128 | 2.58 MiB | 10 MiB | ≈12.6 MiB |
| 1024 | 2.58 MiB | 80 MiB | ≈82.6 MiB |
| 8192 | 2.58 MiB | 640 MiB | ≈642.6 MiB |

这是混合架构的卖点与诚实边界：**一半层（delta）的记忆是常数大小**，
但只要还有 attention 层，总 cache 仍随 T 线性增长，只是斜率减半。
纯 delta 配置（`transformer_every=0`，20 层全 delta）则总 cache
恒为 5 MiB state + 160 KiB tap 历史，与 T 无关——百万 token 也是这个数
（质量代价是另一回事，不在此声称）。batch>1 时全部乘 batch。
bf16_linear 只影响 Linear 的 GEMM 操作数，cache/state 仍 f32。

## API 一览

```rust
use morel_flow::inference::*;
use morel_flow::models::{MoreLFlash, MoreLFlashConfig};

let model = MoreLFlash::new(MoreLFlashConfig::tiny());

// 增量步进
let mut cache = MoreLFlashCache::new(model.config(), 1, model.device());
let logits = model.prefill(&[3, 17, 42], &mut cache); // [1, vocab], 逐 token
let logits = model.forward_step(&[5], &mut cache);    // 一步一个 token/行

// 生成（只返回新 token；generate_full 返回 prompt+新, HF 形状）
let cfg = GenerateConfig {
    max_new_tokens: 32,
    sampler: SamplerConfig::sampling(0.8, 40, 0.95, 42).with_eos(Some(2)),
    use_cache: true,
    pad_token_id: None,
};
let out = generate(&model, &[3, 17, 42], &cfg, &mut |tok| {
    print!("{tok} "); // 流式回调; 返回 false 在该 token 后停止
    true
});

// 批量（等长 prompt; 已 EOS 行后续填 pad/eos）
let outs = generate_batch(&model, &[vec![3, 17], vec![1, 2]], &cfg);
```

语义约定（与 HF 的差异写清）：

- `generate` 只返回**新生成** token；`generate_full` 返回 prompt+新。
- 采到 EOS 时 EOS **计入输出**并停止，流式回调也能看到它。
- 回调返回 `false` 在当前 token 后停止，该 token 保留。
- `use_cache=false` 走整段 `forward_ids` 重算对照路径，两路径 greedy 结果一致（有测试）。
- device / bf16 由 model 决定（`model.device()` / `config.bf16_linear`），
  `GenerateConfig` 故意没有这两个字段，避免与 model 不一致。
- 生成在 `no_grad` 下运行；不翻转 model 的 training 标志（取 `&model`，
  且模型内没有 train/eval 相关算子——无 dropout——标志不影响数学）。
- `generate_batch` 要求 prompt 等长（无 padding/mask 支持）；
  第 i 行 RNG 种子为 `seed + i`（第 0 行与单条 `generate` 一致）；
  已 EOS 行后续填 `pad_token_id`（未设则填 EOS 本身），填充 token 仍会
  步进 cache 以保持行对齐，但其 logits 被丢弃。

## 采样器

纯函数：`sample(logits, history, cfg, rng) -> usize`，
分布本身可测：`sampling_distribution(logits, history, cfg) -> Vec<f32>`
（和为 1、截断外为 0）。处理顺序与 HF 一致：

1. repetition penalty（HF 语义：已出现 token 的正 logit 除以 penalty、
   负 logit 乘 penalty，每种 token 只罚一次）；
2. greedy 短路：`temperature=0` 或 `top_k=1` 直接 argmax，且**不推进 RNG**；
3. temperature 缩放；
4. top-k 截断（`0`=禁用；并列时取 id 小者，保留集恰好 k 个）；
5. softmax；
6. top-p nucleus：按概率降序累积，保留恰好跨过阈值的最小集合，重新归一。

RNG 是自写 splitmix64（`SamplerRng`），状态就是一个 `u64`，
`state()` / `from_state()` 可导出恢复、续跑同一采样流。
`SamplerConfig::default()` 是 greedy（对齐 HF `do_sample=false` 默认）；
随机采样用 `SamplerConfig::sampling(temp, top_k, top_p, seed)`。

## 与 HF `generate` 对照

| HF | MoreLFlow | 备注 |
|---|---|---|
| `model.generate(ids, max_new_tokens=...)` | `generate` / `generate_full` | 前者只返新 token，后者 HF 形状 |
| `do_sample=False` | `temperature=0`（默认） | greedy |
| `temperature / top_k / top_p` | `SamplerConfig` 同名字段 | top_k=0 禁用，同 HF |
| `repetition_penalty` | `repetition_penalty: Option<f32>` | HF 语义，顺序一致 |
| `eos_token_id` | `sampler.eos` | EOS 计入输出后停 |
| `pad_token_id` | `pad_token_id` | 仅 batch 填充 |
| `use_cache=True` | `use_cache: true` | false = 整段重算对照 |
| `past_key_values` | `MoreLFlashCache` | delta 层是常数状态，非 KV |
| `TextStreamer` | `on_token` 回调 | 返回 false 可中断 |
| `GenerationConfig` | `GenerateConfig` + `SamplerConfig` | device/dtype 不在此，由 model 定 |
| batched + padding mask | `generate_batch`（仅等长） | padding/mask 未实现 |
| `num_beams` / beam search | — | 未实现 |
| `logits_processor` 链 | — | 未实现（penalty 内置） |
| stopping criteria | 回调返回 false | 无多条件 criteria 对象 |

## Tokenizer

`Tokenizer` trait：`encode(&str) -> Result<Vec<usize>>`、
`decode(&[usize]) -> Result<String>`、`vocab_size()`。

- `ByteTokenizer`：UTF-8 字节 0–255。**与 32K SporePiece 词表不匹配**，
  仅演示/调试（配 `vocab=256` 配置）。
- `VocabFileTokenizer`：文本词表文件，一行一 token（行号=id，原文取用），
  encode 做最长匹配、无覆盖时明确报错（无 unk 回退）。这**不是 BPE**，
  没有 merge 表；只有当词表已含确切 piece 且最长匹配恰好与 BPE 一致时
  结果才相同。适合手写小词表。
- 完整 SporePiece 32K BPE（merge 表、byte fallback、special token）
  **未实现**；对接点就是 `Tokenizer` trait，届时新增
  `SporePieceTokenizer` 实现即可，生成侧不用改。

## Example 与 checkpoint

```bash
# tiny 随机权重全流程（输出是乱码 token，只演示 machinery）
cargo run --release --example generate -- --prompt-ids 3,17,42 --max-new 32
cargo run --release --example generate -- --prompt-text "MoreL" --temperature 0.8 --top-p 0.95
cargo run --release --example generate -- --prompt-ids 3,17,42 --no-cache   # 对照路径
```

`--ckpt path` 加载权重：格式是 `nn::save_state_dict` 的 MFSD state-dict
文件（参数名 → f32 tensor），经 `nn::load_state_dict_file` +
`Module::load_state_dict` 装入；架构用 `--vocab/--d/--layers/--heads/
--ffn/--chunk/--transformer-every` 与 checkpoint 对齐。
**与训练线 checkpoint 的关系**：若训练 checkpoint 包装了额外元数据
（optimizer 状态、step、config），需先把其中的 state dict 导出为 MFSD
再喂给本 example；example 不解析训练 checkpoint 的外层格式。
example 打印流式 token、总耗时与 ms/token（含 prefill）。

## 已实现 / 未实现

已实现：

- delta 常数状态 + attention KV 的混合 cache（reset / 深拷贝 clone / 内存估算）；
- 单步增量解码，与 chunkwise 整段 forward 精确等价（测试钉住）；
- 逐 token prefill；
- greedy / temperature / top-k / top-p / repetition penalty 采样，
  splitmix64 RNG 状态可导出；
- 单条生成（流式回调、EOS 停止）、等长 batch 生成（EOS 行填充）；
- `use_cache=false` 整段重算对照路径；
- ByteTokenizer、VocabFileTokenizer（最长匹配）；
- example：手写参数解析、流式打印、ms/token 计时、MFSD checkpoint 加载。

未实现（写未做，不假装）：

- chunkwise prefill（长 prompt 目前逐 token 步进）；
- speculative decoding（cache 深拷贝是其基础件，但 draft/verify 未做）；
- 量化（int8/int4 权重、KV 量化）；
- 完整 SporePiece 32K BPE tokenizer；
- 连续批处理（continuous batching）、不等长 batch 的 padding/mask；
- beam search、logits processor 链、stopping criteria 对象；
- KV cache 预分配/分页（当前每步 `cat` 增长，O(T) 拷贝/步——
  正确性优先，性能优化待 GPU 验证后做）；
- GPU 上的推理验证与任何性能数字（见下）。

## GPU 空出后的验证命令

W7900D 上有训练在跑时不要执行。GPU 空出后：

```bash
export PATH="$HOME/.cargo/bin:$PATH"
# 1) ROCm 构建下跑推理测试（测试本身用 CPU model，验证构建与 CPU 等价性）
cargo test --features rocm --lib inference::
# 2) GPU 上实际步进生成（tiny 随机权重），greedy 输出应与 CPU 一致
cargo run --release --features rocm --example generate -- \
    --device rocm --prompt-ids 3,17,42 --max-new 32
cargo run --release --example generate -- --prompt-ids 3,17,42 --max-new 32
# 3) GPU 上 cache vs 整段重算对照（两条命令 greedy ids 应一致）
cargo run --release --features rocm --example generate -- \
    --device rocm --prompt-ids 3,17,42 --max-new 32 --no-cache
```

在上述命令实跑通过之前，本文不声称 ROCm 推理已验证或任何 ms/token 数字。

## 推理子库 morel-flow-infer（全栈部署层）

上文是主库 `morel-flow` 的推理基础件（增量解码数学、cache、
采样、tokenizer 接口）。面向部署的全栈推理在子库
`crates/morel-flow-infer/`，完整文档（含算账、对照协议、
实测占位表）见
[`crates/morel-flow-infer/README.md`](../crates/morel-flow-infer/README.md)，
三层 API 划分见 `docs/LAYERS.md`。本节只摘要，不复述细节；
模块细节以代码为准。

分层（自下而上）：

- **主库层**：`models::MoreLFlash`、`inference::SamplerConfig`、
  `morel_flow::log_*` 日志（`MOREL_LOG` 环境变量控制级别）、
  CPU SIMD / ROCm 算子；
- **子库层**：`Engine` / `Session`（prefill 分块、decode 步进、
  generate 流式回调）、int8/int4 分组量化 GEMV/GEMM、
  KV int8 cache、投机解码（ngram + draft 提议、整段 verify）、
  MFQI 量化权重格式（直读，免 f32 中间副本峰值）；
- **应用层**：CLI 二进制 `morel-infer`
  （generate / quantize / bench / serve / info）与 OpenAI 兼容
  HTTP 服务（`/v1/chat/completions`、`/v1/completions`、
  SSE 流式、`/health`、`/metrics`，默认只绑 localhost）。

目标定版：4 核 4 GB 主机、0.3B MoreLFlash
（290,743,296 参数）、量化后 decode ≥ 100 tok/s、同条件
（同机/同规模/同量化档位/同 prompt）超越 llama.cpp。
**这是目标，未实测**——不声称已达 100，也不声称已超越；
对照协议与 llama-bench/llama-cli 复现命令模板在子库 README。

算账摘要（推导见 README）：Q4/group64 权重约 164.5 MB
（数据 145.4 MB + f32 scales 18.2 MB + 小参数 f32 1.2 MB），
Q8 约 309.8 MB，f32 约 1.16 GB。Decode 每 token 流式读一遍
权重，100 tok/s 需约 16.4 GB/s（Q4）——双通道 DDR4/DDR5
持续带宽够得着，单通道 DDR4 贴线无余量。tied embedding/head
占 11.5% 参数且每 token 全读，必须一并量化
（`quantize_embedding`）。Cache 沿用上文口径：delta state
2.5 MiB 常数、KV 80 KiB/token（f32，int8 约 1/4）；注意
decode 每步重读全部 KV，ctx=4096 时 f32 KV 额外约
33.6 GB/s（100 tok/s 口径），长上下文必须开 kv-int8 且
速度按上下文分档报告。4 GB 预算下 Q4 + kv-int8 单序列
合计约 324 MiB（ctx=1024）/ 384 MiB（ctx=4096），
容量宽裕，约束在带宽不在容量。

基准入口：`crates/morel-flow-infer/examples/bench_infer.rs`
（随机权重、greedy、手写参数解析零依赖；默认 tiny+medium
对照表，`--config default` 跑 0.3B 短生成；输出 prefill/
decode tok/s、首 token 延迟、引擎内存、投机接受率，
warmup 一轮后取 repeat 中位数）。本地实测数字在子库 README
的占位表中，协调者整合实测后填写；开发 VM 为共享配额，
其数字不外推目标机结论。

未实现（与上文清单一致，不重复声称）：完整 SporePiece 32K
BPE、连续批处理、不等长 batch padding/mask、beam search；
GPU 推理性能数字不在本子库范围。
