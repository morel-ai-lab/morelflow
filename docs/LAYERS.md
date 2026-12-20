# MoreLFlow 三层 API

MoreLFlow 分三层：**底层算子 → 中层框架 → 高层模型/部署**。
原则是「能用高层就别碰底层，想改架构就下沉一层，想改算子再下沉一层」——
每一层都能独立使用，下层不依赖上层。两个可运行示例把这条线走通：

- `layered_current`：只用中高层，复刻**目前版本**（构造 → state_dict
  往返 → 量化 Engine 推理生成）；
- `layered_improved`：混用底层+中层，写一个**改进版新架构变体**
  （自定义 delta 块：per-head beta 门控 + alpha 下限 0.95），与内置版
  同输入对照，并训练几步。

运行命令见文末。

## 三层划分

| 层 | 入口模块 | 典型 API | 适用场景 |
|---|---|---|---|
| **L0 底层** | `morel_flow::cpu`（切片算子）、`morel_flow::tensor::Tensor`、`morel_flow::bf16`；ROCm 侧 `kernels/hip/` 手写 HIP 内核（`--features rocm`） | `cpu::silu_mul(gate, up, out)`、`cpu::rms_norm`、`cpu::gemm`、`Tensor::{matmul, sigmoid, narrow, cat, l2_normalize, backward}`、`bf16::Bf16::from_f32` | 写新算子/融合链、查数值、做正确性对照；CPU 切片算子是每个 ROCm 内核的 oracle |
| **L1 中层** | `morel_flow::nn`、`morel_flow::functional`、`morel_flow::optim` | `nn::{Module, Parameter, Linear, Embedding, RMSNorm, LayerNorm, Dropout, Sequential, ModuleList}`、`functional::{linear, rms_norm, silu, softmax, cross_entropy, embedding, scaled_dot_product_attention, sigmoid_affine, tap_conv, split_silu_mul, qkv_tanh_split_heads, …}`、`optim::{AdamW, SGD, clip_grad_norm_}` | 像写 PyTorch 一样拼新架构：自定义 `Module`、换门控/FFN/层结构、自己写训练循环 |
| **L2 高层** | `morel_flow::models`、`morel_flow::train`、`morel_flow::inference`、`morel_flow::data`；推理子库 `morel_flow_infer` | `models::{MoreLFlash, MoreLFlashConfig}`、`train::{Trainer, TrainConfig}`、`inference::{generate, GenerateConfig, SamplerConfig}`、`morel_flow_infer::{Engine, EngineConfig, GenerateOptions, QuantConfig}`、`quant::{QuantKind, QuantizedMatrix}`、`pool::ThreadPool` | 直接跑/训/部署**当前版本**：改配置不改代码；量化、投机解码、CLI/HTTP 服务都在这一层 |

横切两层的东西：`morel_flow::log_*` 日志宏（见下）、
`morel_flow::{Error, Result}`、`tensor::{Device, DType, no_grad}`。

依赖方向只有一条：L2 → L1 → L0；推理子库 `morel-flow-infer`
只依赖主库，主库不知道子库存在。零第三方 Rust 依赖是全栈约定。

## L0 底层：算子与 Tensor

两个入口，同一套数学：

- **切片算子** `cpu::*`：纯 `&[f32]` 进、`&mut [f32]` 出，返回
  `Result<()>` 做长度/参数校验，如 `cpu::silu_mul`、`cpu::rms_norm`、
  `cpu::softmax_rows`、`cpu::gemm`、`cpu::delta_recurrent`。这是
  正确性标尺：ROCm 内核必须与它对齐，查数值问题先在这里复现。
- **`Tensor`**：共享存储的句柄（Clone 廉价），带 autograd tape、
  广播、batched matmul、`Device::{Cpu, Rocm}` 与 `DType::{F32, Bf16}`。
  逐元素/归约/形状算子都是方法（`add/mul/sigmoid/silu/tanh/clamp/
  sum/mean/softmax/rms_norm/l2_normalize/reshape/permute/narrow/
  select/cat/cumsum/matmul/solve_triangular_lower/…`），
  `backward()` 反向，`tensor::no_grad(|| …)` 关梯度。
- **`bf16`**：`Bf16` 标量类型（round-to-nearest-even，与 ROCm
  `__float2bfloat16` 一致）+ bf16 CPU 参考算子。

**扩展点（新算子）**：先在 `cpu.rs` 写切片参考实现并配测试
（有限差分 gradcheck / 与组合实现对齐），再在 `tensor.rs` 接
dispatch 与 backward，最后写 `kernels/hip/` 的 HIP 内核并在 GPU 上
对齐。顺序不能反：没有 CPU oracle 的内核不许声称正确。
未实现的 ROCm 算子明确 panic `NotImplemented`，绝不静默回退 CPU
冒充 GPU 结果；`--features rocm` 缺 hipcc 是硬构建错误。

## L1 中层：nn + functional（torch 式）

- **`nn::Module` trait**：实现 `forward(&Tensor) -> Tensor` 与
  `named_parameters()` 两件套，其余（`parameters()`、`train()/eval()`、
  `to(device)`、`state_dict()/load_state_dict()`）都有默认实现。
  持有子模块时再覆盖 `children()/children_mut()` 让 train/eval 递归；
  组合命名用 `named_parameters_prefixed("blocks.0")`。
- **内置层**：`Linear`（权重 `[out, in]`，可选 bias）、`Embedding`
  （`forward_ids(&[usize])` 直达）、`RMSNorm`、`LayerNorm`、`Dropout`、
  `Sequential`、`ModuleList`。`Parameter` 是强制 `requires_grad` 的
  Tensor 包装，Clone 共享存储（optimizer 拿到的句柄与模型里是同一份）。
- **`functional::*`**：无状态函数版，含融合链
  （`qkv_tanh_split_heads`、`sigmoid_affine`、`tap_conv`、
  `split_silu_mul`、`rope_bhtd`、`delta_chunk_prepare`）——
  CPU 上是组合等价实现，ROCm 上一链一内核，数学不变。
- **`optim`**：`AdamW` / `SGD` / `clip_grad_norm_`，用法与 torch 一致：
  `opt.zero_grad()` → `loss.backward()` → `opt.step()`。

**扩展点（新 Module / 新架构）**：结构体 + `impl Module`，forward 里
自由混用 L1 模块、functional 与 L0 Tensor 算子。`layered_improved`
就是完整例子：per-head beta（`ww: d -> heads`，内置版是共享的
`d -> 1`）+ alpha 下限 0.95，递推用 Tensor 算子逐 token 写明，
FFN/门控/局部卷积复用 functional 融合链。更小的入门例子见主库
`examples/custom_arch.rs`（从零拼一个 LM）与 `examples/improve_morel.rs`
（只改配置 + 包一层 Module）。注意两条硬约束：

- **alpha 下限不许去掉**。`alpha = floor + (0.999-floor)·sigmoid(·)`，
  floor 默认 0.9，是长预算 NaN 的修复；调高（如 0.95）可以，
  降到 0.5 以下配置校验直接拒绝。
- **state_dict 名字即契约**。内置模型参数名与 PyTorch 参考实现对齐
  （`emb.weight`、`blocks.{i}.wqkv.weight`、`last.w`，RMSNorm 是 `.w`
  不是 `.weight`）；自定义 Module 的命名决定了它自己的 checkpoint
  兼容性，改名 = 旧权重作废。`load_state_dict` 先全量校验
  （缺失/多余/形状）再写入，失败不半途污染模型。

## L2 高层：内置模型、训练、推理与部署

- **`models::MoreLFlash`**：内置的当前最新版 decayaf
  （`delta2-hybrid2-decayaf`）。`MoreLFlashConfig::default()` 是生产
  配置：vocab 32768、d 1024、20 层（奇数层 Transformer、偶数层
  delta，`transformer_every=2`）、heads 16、ffn 2816、chunk 128、
  tied embedding/head，共 **290,743,296** 参数；
  `MoreLFlashConfig::tiny()` 是秒级 CPU 演示配置。
  入口：`forward_ids(ids, batch, seq)`、`forward_with_loss(...)`、
  `num_params()`、`config()`；它本身也是 `Module`，可被包进自己的
  架构。配置即扩展点：`transformer_every`（层配比）、`alpha_floor`、
  `beta_scale`、`bf16_linear`、`fused_delta`/`flash_attention`/
  `fused_ce`（ROCm 融合开关，默认关，GPU 对齐后启用）。
- **`train::Trainer`**：`TrainConfig` + warmup/cosine 调度、
  `data::{BinTokens, MemoryTokens, BatchSampler}`、checkpoint/续训、
  eval。细节见 `docs/TRAINING.md`。
- **`inference::generate`**：主库增量生成（delta 常数状态 + KV cache、
  采样器、tokenizer trait），见 `docs/INFERENCE.md` 与
  `examples/generate.rs`。
- **推理子库 `morel_flow_infer`**（部署层，CPU 定位）：

  ```rust
  use morel_flow::inference::SamplerConfig;
  use morel_flow::models::{MoreLFlash, MoreLFlashConfig};
  use morel_flow_infer::quant::QuantKind;
  use morel_flow_infer::{Engine, EngineConfig, GenerateOptions, QuantConfig};

  let model = MoreLFlash::new(MoreLFlashConfig::default()); // 0.3B
  let engine = Engine::from_model(&model, EngineConfig {
      threads: 4,
      quant: QuantConfig {
          kind: Some(QuantKind::Int4), // None = f32; 另有 Int8
          group_size: 64,
          quantize_embedding: true,    // tied head 每 token 全读，必须量化
      },
      kv_int8: true,
  })?;
  let opts = GenerateOptions {
      max_new_tokens: 128,
      sampler: SamplerConfig::greedy(),
      speculative: false,
      draft_len: 4,
  };
  let out = engine.generate(&prompt_ids, &opts, &mut |tok| { print!("{tok} "); true })?;
  // out.stats: prompt_tokens / generated_tokens / prefill_ms / decode_ms /
  //            proposed_draft_tokens / accepted_draft_tokens / verify_steps
  ```

  `engine.memory_bytes()` 报告常驻字节；逐步控制（prefill/decode_step）
  与量化矩阵、线程池等更细的 API（`quant::QuantizedMatrix`、
  `pool::ThreadPool`、Session）以子库代码与
  `crates/morel-flow-infer/README.md` 为准。CLI（`morel-infer`）与
  OpenAI 兼容 HTTP 服务也在子库层，参数以 `--help` 为准。

**扩展点（量化 / 投机 / 服务）**：量化档位与 group 大小走
`QuantConfig`（新量化格式在子库 `quant` 模块加 `QuantKind` 变体 +
`QuantizedMatrix` 实现）；投机解码走 `GenerateOptions::{speculative,
draft_len}`，接受率在 `out.stats` 里报告，不许只报速度不报接受率；
服务层在子库 CLI/HTTP 之上加端点，不要把服务逻辑塞回主库。
新架构若想进 Engine，先在 L1 把它写成 `Module` 并验证数值，
Engine 侧的权重装载按 state_dict 名字对接（见代码）。

## log 模块

全栈统一走主库的日志宏，不要在库代码里 `println!`：

```rust
// log_<level>!("target", "message", key = value, ...)
// target 是子系统名（"train" / "rocm" / "engine" / 自己的名字），
// 字段值用 Display 渲染；要精确格式就传 format!(...)。
morel_flow::log_info!("engine", "loaded", params = model.num_params(),
                      engine_bytes = engine.memory_bytes());
morel_flow::log_debug!("train", "step", step = 10, loss = format!("{loss:.4}"));
morel_flow::log_warn!("train", "step skipped", step = 11);
morel_flow::log_error!("rocm", "kernel launch failed", code = 5);
```

- **结构化字段，不是 format 字符串**：第一个参数 target、第二个
  message、其余 `key = value`。被级别过滤掉的调用不求值任何参数
  （先查级别再格式化），热路径里可以放心放 debug。
- 无需初始化即可用：默认 `info` 级别、text 格式、输出到 **stderr**
  （stdout 留给程序输出）。程序入口调一次
  `morel_flow::log::init_from_env()` 后可用环境变量配置：
  `MOREL_LOG`（全局级别和/或按 target 过滤，如
  `MOREL_LOG=warn,train=debug`；级别 `debug|info|warn|error`，
  无 `off`，近静默用 `error`）、`MOREL_LOG_FORMAT=text|json`
  （json 为一行一对象，数字字段保持数字类型）、
  `MOREL_LOG_FILE=path`（追加写文件，与控制台双输出）。
  也可编程配置：`log::{init, set_level}`。细节见 `src/log.rs`。
- 示例与 CLI 的**面向用户的输出**（生成 token、bench 表格）仍可用
  `println!`；指标、进度、诊断走 log，这样部署时能一键调级别。

## 从 PyTorch 迁移对照

| PyTorch | MoreLFlow | 备注 |
|---|---|---|
| `torch.Tensor` | `tensor::Tensor` | Clone 共享存储；形状错误 panic（对齐 torch 抛异常） |
| `.to(device)` / `torch.device` | `Module::to(Device::{Cpu,Rocm})` / `Tensor::to` | 移动前先建好模型再建 optimizer；无 rocm feature 时移 GPU 明确报错 |
| `torch.dtype` / autocast bf16 | `DType::{F32,Bf16}`、`functional::linear_bf16`、`config.bf16_linear` | f32 主权重 + bf16 GEMM + f32 累加 |
| autograd / `loss.backward()` | tape 图 / `loss.backward()` | 中间张量保留 grad、图总是保留（二次 backward 再累积）——与 torch 的明示偏差 |
| `torch.no_grad()` | `tensor::no_grad(\|\| …)` | 闭包式 |
| `nn.Module` | `nn::Module` trait | 只需 `forward` + `named_parameters`；`train/eval/to/load_state_dict` 是 `&mut self` |
| `nn.Parameter` | `nn::Parameter` | Clone 共享同一存储 |
| `nn.Linear/Embedding/RMSNorm` | `nn::{Linear,Embedding,RMSNorm,LayerNorm,Dropout}` | 构造多一个显式 `seed`（确定性初始化，无全局 RNG） |
| `nn.Sequential/ModuleList` | `nn::{Sequential,ModuleList}` | 参数名带下标 `0.weight` |
| `F.linear/F.silu/F.cross_entropy/…` | `functional::{linear,silu,cross_entropy,…}` | 另有 torch 里没有的融合链（`tap_conv`、`sigmoid_affine` 等） |
| `optim.AdamW` / `clip_grad_norm_` | `optim::{AdamW,SGD,clip_grad_norm_}` | `AdamW::new(params, lr, betas, eps, wd)` |
| `model.state_dict()` / `load_state_dict` | 同名方法（内存版）+ `nn::{save_state_dict, load_state_dict_file}`（MFSD 文件） | 先校验后写入；名字与参考实现对齐 |
| HF `Trainer` | `train::{Trainer,TrainConfig}` | 见 `docs/TRAINING.md` |
| HF `generate` | `inference::generate`（主库）/ `morel_flow_infer::Engine::generate`（部署） | 采样配置 `SamplerConfig::{greedy,sampling}` |
| `logging` | `morel_flow::log_info!` 等 + `MOREL_LOG` | 见上节 |

## 选层速查

- 「把当前模型跑起来 / 量化部署 / 起服务」→ L2，`layered_current`。
- 「改门控、换 FFN、调层配比、试新块」→ 先 L2 配置
  （`transformer_every/alpha_floor/beta_scale`），不够再 L1 自定义
  Module，`layered_improved`。
- 「新算子 / 融合链 / 数值对不齐」→ L0，先 CPU oracle 后 HIP 内核。
- 「训练 0.3B」→ L2 `Trainer`；「玩具实验快速迭代」→ L1 手写循环。

平台定位不变：ROCm 是主计算平台，CPU 是本地测试/正确性标尺兼
认真优化的本地运算（子库 Engine 是 CPU 部署层）。GPU 性能数字
一律以实测为准，本文不声称任何未测数字。

## 示例运行命令

```bash
# 目前版本：中高层复刻（tiny，秒级）
cargo run --release -p morel-flow-infer --example layered_current

# 改进版变体：底层+中层混写，与内置版对照 + 训练几步
cargo run --release -p morel-flow-infer --example layered_improved

# 打开 debug 日志
MOREL_LOG=debug cargo run --release -p morel-flow-infer --example layered_current

# 相关主库示例
cargo run --release --example generate -- --prompt-ids 3,17,42 --max-new 32
cargo run --release --example custom_arch
cargo run --release --example improve_morel

# 子库吞吐基准（随机权重，只测 machinery）
cargo run --release -p morel-flow-infer --example bench_infer
```

两个 layered 示例都是随机种子权重：输出 id 无意义，验证的是
「拿库就能写/跑」这件事本身；换上真实 checkpoint（state_dict /
MFSD）后流程不变。
