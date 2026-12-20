# MoreLFlow PyTorch 兼容层（torch_compat）

把一个 PyTorch 写的 Transformer / MoreL 变体模型逐行搬到 MoreLFlow
的对照手册：入口命名、工厂 / `nn` / `F` / `optim` / `state_dict` /
device / dtype / `no_grad` 的逐行对照、权重互通格式、已知差异与
兼容面缺口审计。配套可运行示例：`examples/torch_compat_port.rs`
（小 Transformer + MoreL 变体 + safetensors strict 往返）。

## 覆盖范围声明（先说清，不声称完全兼容）

- 这是**子集兼容**，不是 PyTorch 的 drop-in 替代。覆盖的是
  Transformer 类语言模型的训练/推理移植面：Tensor + autograd、
  `nn` 常用层、`F` 常用函数、AdamW/SGD、state_dict 与
  safetensors 权重互通、CPU 与 ROCm 两种 device、f32 主权重 +
  bf16 计算点。
- 不覆盖（明确没有，见文末审计清单）：`torch.compile`、DDP /
  分布式、`autograd.Function` 自定义反向、DataLoader 生态、
  卷积/池化/BatchNorm/RNN 等非 Transformer 层、稀疏张量、
  量化/导出（ONNX / TorchScript）、整数/bool/f16/f64 dtype、
  通用 `torch.save` pickle 读取。
- 语义对齐以「同名 API 同数学」为目标，但有明示偏差（图保留、
  中间张量保留 grad、clone 共享存储、RNG 不逐位兼容、
  无 in-place 算子等），全部列在「已知差异清单」一节；移植时逐条核对，
  不要假设同名即同语义。
- 平台定位不变：ROCm 是主计算平台，CPU 是本地正确性标尺。
  HIP 内核的 GPU 验证状态以 `docs/FRAMEWORK.md` 为准，本文不
  声称任何未实测的 GPU 数字；未实现的 ROCm 算子明确 panic
  `NotImplemented`，绝不静默回退 CPU。

## 入口与命名

```rust
use morel_flow::torch_compat::{torch, nn, F, optim};
use morel_flow::safetensors;
```

| PyTorch | MoreLFlow 兼容层 | 说明 |
|---|---|---|
| `import torch` | `torch_compat::torch` | 工厂函数 + `Tensor`/`Device`/`DType`/`no_grad` 再导出 |
| `import torch.nn as nn` | `torch_compat::nn` | 现有 `morel_flow::nn` 整体再导出，同一批类型 |
| `import torch.nn.functional as F` | `torch_compat::F` | 现有 `morel_flow::functional` 再导出（大写模块名，`#[allow(non_snake_case)]`） |
| `import torch.optim as optim` | `torch_compat::optim` | 现有 `morel_flow::optim` 整体再导出 |
| `from safetensors.torch import save_file, load_file` | `morel_flow::safetensors::{save_safetensors, load_safetensors}` | 顶层模块，不挂在 `torch_compat` 下 |

命名冲突审计（HEAD 709e6d0）：顶层已有 `nn` / `functional` /
`optim` / `tensor` / `torch_import`，没有 `torch_compat` /
`safetensors`，新命名无冲突；`torch_compat::{nn,optim}` 是嵌套
再导出，只在 `use` 处与顶层同名模块二选一，不产生歧义。
`F` 是唯一需要 lint 豁免的名字。

兼容层以原生框架层为地基：`torch::Tensor` 就是
`morel_flow::tensor::Tensor`，autograd 与 ROCm 内核全部复用，
兼容层代码与原生 API 代码可以混写、互传对象；三层 API 的
划分见 `docs/LAYERS.md`。兼容层在原生层之上补齐 PyTorch
形状的 API 面：工厂 options 与 `manual_seed`、Tensor 扩展
方法（`torch_compat::TorchCompatExt` trait，import 后可用）、
激活模块/`ModuleDict`/`nn::init`、F 的 options 版函数、
optimizer param groups、strict/non-strict 的
`torch_compat::load_state_dict`（返回 `LoadReport`）。下文
对照表以兼容层 API 为准，原生层与兼容层语义不同处会点名。

## 逐行代码对照

### 工厂与 Tensor 构造

| PyTorch | MoreLFlow | 差异 |
|---|---|---|
| `torch.zeros(2, 3)` | `torch::zeros(&[2, 3])` | shape 是切片；恒 CPU f32，无 `device=`/`dtype=` kwargs |
| `torch.ones(2, 3)` | `torch::ones(&[2, 3])` | 同上 |
| `torch.full((2, 3), 0.5)` | `torch::full(&[2, 3], 0.5)` | 同上 |
| `torch.randn(2, 3)` | `torch::randn(&[2, 3])` | seed 来自 `manual_seed`/工厂 options；序列与 PyTorch 不逐位一致 |
| `torch.rand(2, 3)` | `torch::rand(&[2, 3])` | `[0, 1)` 均匀，同上 |
| `torch.tensor([1., 2.])` | `torch::tensor(&[1.0, 2.0], &[2])` | 数据 + shape 分开传；只有 f32 |
| `torch.tensor(0.5)` | `torch::Tensor::scalar(0.5)` | 0 维标量 |
| `torch.arange(T)` | `torch::arange(T)` | 无整数 dtype，结果是 f32 值张量 |
| `torch.eye(n)` / `torch.empty(...)` / `torch.linspace` | `torch::{eye, empty, linspace}`，另有 `randint`/`randperm`/`*_like`/`stack` | `empty` 返回零张量（PyTorch 未初始化，零符合契约且更安全） |
| `torch.cat(xs, dim)` | `torch::Tensor::cat(&xs, dim)` | 关联函数形式 |
| `torch.manual_seed(42)` | `torch::manual_seed(42)` | 兼容层全局 seed+计数器；原生层工厂/层构造仍显式传 seed |

工厂带 options（device/dtype/requires_grad/seed）；原生层
等价写法是先构造再 `.to(device)` / `.to_dtype(dtype)`，或
`Tensor::zeros_on(shape, device)` 直接在 device 上建零张量。注意 `.to()` / `.to_dtype()` 返回的是**新叶
张量**（历史与 grad 不跨越），与 PyTorch 的可微 `.to()` 不同；
可微 cast 用 `.to_bf16()` / `.to_f32()`。

### Tensor 方法

| PyTorch | MoreLFlow | 差异 |
|---|---|---|
| `x.shape` / `x.ndim` / `x.numel()` | `x.shape()` / `x.ndim()` / `x.numel()` | 方法而非属性 |
| `x.device` / `x.dtype` | `x.device()` / `x.dtype()` | `Device::{Cpu,Rocm}`，`DType::{F32,Bf16}` |
| `x + y` 等运算符 | `&x + &y`，或 `x.add(&y)` | Add/Sub/Mul/Div/Neg 有运算符重载；标量运算用 `add_scalar`/`mul_scalar` 等，无 `x * 0.5` |
| `x @ y` | `x.matmul(&y)` | Rust 无 `@`；2D + batched + 1D 语义对齐 PyTorch |
| `x.view(...)` / `x.reshape(...)` | `x.view(&[...])` / `x.reshape(&[...])` | 共享存储的 view；`-1` 推断用 `reshape_signed(&[-1, d])` |
| `x.transpose(1, 2)` / `x.permute(...)` | `x.transpose(1, 2)` / `x.permute(&[...])` | **物化拷贝**，不是 view；permute 不接受负数维 |
| `x[:, t]` / 切片 | `x.select(dim, t)` / `x.narrow(dim, start, len)` | 无索引语法；物化拷贝 |
| `x.unsqueeze(d)` / `x.squeeze(d)` / `x.squeeze()` | 同名方法，无参版在扩展 trait | 原生 `squeeze(dim)` 要求该维 size=1 |
| `x.sum(dim, keepdim=True)` | `x.sum(dim, true)` | keepdim 必传；多维 tuple 归约没有；`sum_all()`/`mean_all()` 全归约 |
| `x.softmax(dim=-1)` | `x.softmax(-1)` | dim 必传 |
| `x.clone()` | `x.clone_copy()`（`TorchCompatExt`） | Rust `x.clone()` 是共享存储的句柄拷贝（≈ PyTorch 的 `y = x`），**不是** torch clone；可微拷贝用 `clone_copy()`，断历史拷贝用 `detach()` |
| `x.detach()` | `x.detach()` | 拷贝数据，不共享存储（PyTorch 共享） |
| `x.contiguous()` | `x.contiguous()` | 恒连续，返回共享句柄 |
| `x.item()` | `x.item()` | ROCm 上同步下载（显式计价） |
| `x.cpu().numpy()` | `x.data()` → `Vec<f32>` | ROCm 上同步下载整张量 |
| `x.requires_grad_()` | `x.requires_grad_(true)` | 返回句柄可链式；对非叶张量也允许（PyTorch 报错） |
| `x.grad` | `x.grad()` → `Option<Tensor>` | 中间张量也保留 grad（见差异清单） |
| `x.backward()` | `x.backward()` | 仅标量；非标量用 `backward_with_grad_output(&seed)` |
| `x.to(device)` | `x.to(device)` | 返回新叶张量，历史/grad 不带过去 |
| `x.to(torch.bfloat16)` / `x.bfloat16()` | `x.to_bf16()`（可微）/ `x.to_dtype(DType::Bf16)`（断图） | 只有 f32/bf16 两种 dtype |
| `x.float()` | `x.to_f32()` | 可微 widening |
| `x.add_(y)` 等 in-place | **无** | 见差异清单 in-place 节 |
| `x.masked_fill(mask, v)` / `torch.where` | `TorchCompatExt` 扩展方法 / `torch::where_` 形状 | mask 是 f32 0/1 张量（无 bool dtype）；原生层只有因果掩码专用 `tril_masked_fill` |
| `x.clamp(min, max)` | `x.clamp(min, max)`，单边版 `clamp_min`/`clamp_max`（扩展 trait） | 原生层两界都必传 |
| `x.pow(2)` / `x.pow(y)` | `x.pow_scalar(2.0)` / 扩展 trait 张量指数版 | 张量指数版 ROCm 无内核时 panic `NotImplemented` |
| `x.expand(shape)` | `x.broadcast_to(&shape)` | 物化拷贝，可微 |

逐元素一元函数同名方法齐全：`sigmoid` / `silu` / `relu` /
`gelu` / `tanh` / `exp` / `log` / `sqrt` / `rsqrt` / `abs` /
`neg`。兼容层扩展 trait（`use morel_flow::torch_compat::TorchCompatExt;`）
补齐：`gather`/`scatter`/`scatter_add`/`index_select`/
`masked_fill`、`max`/`min`/`argmax`/`argmin`/`topk`、比较
运算（结果 f32 0/1 且 detached）、`var`/`std`/`prod`、多维
`sum`/`mean`、`flatten`/`expand`（含 -1）/`repeat`/`tril`/
`triu`、带符号维 `permute`/`view`、`squeeze()`、`clone_copy`。
其中无 ROCm 内核且无精确组合形式者（argmax/topk/比较/prod
等）在 ROCm 上 panic `NotImplemented`，不静默下载 CPU；
gather/scatter 类在 host 读 index 张量（显式同步）后以 mask
组合在 device 上算，正确但不是融合内核。仍缺失的见审计清单
（索引语法、`sort`、in-place 全家等）。

### nn 层

原生层构造器多一个显式 `seed`，初始化分布与 PyTorch 不同
（Linear/Embedding 是 `randn * 0.02`，对齐 MoreL 参考实现，
不是 kaiming-uniform / N(0,1)）；兼容层 `nn` 提供 torch
默认值的构造形状与 `nn::init::*`。权重形状与命名与 PyTorch
一致（Linear weight `[out, in]`、参数名 `weight`/`bias`）。

| PyTorch | MoreLFlow | 差异 |
|---|---|---|
| `nn.Module` 子类 | `struct` + `impl nn::Module` | 必须手写 `forward(&Tensor) -> Tensor` 与 `named_parameters()`；参数收集不自动，靠手写前缀拼接 |
| `nn.Parameter(t)` | `nn::Parameter::new(t)` | 包装类型不是 Tensor 子类，取张量用 `.tensor()` |
| `nn.Linear(d, f, bias=False)` | `nn::Linear::new(d, f, false, seed)` | 显式 seed；输入须 ≥2 维（1 维输入 panic，PyTorch 支持） |
| `nn.Embedding(V, d)` | `nn::Embedding::new(V, d, seed)` | 无 `padding_idx`/`sparse`；`forward_ids(&[usize])` 切片直达，`forward(&Tensor)` 把 f32 值当 ids 在 host 读（ROCm 上同步下载） |
| `nn.RMSNorm(d)` | `nn::RMSNorm::new(d, eps)`；兼容层有 normalized_shape 通用版 | 原生层只归一化最后一维，weight 名 `weight`（内置 MoreLFlash 里是 `.w`，见权重节） |
| `nn.LayerNorm(d)` | `nn::LayerNorm::new(d, eps)`；兼容层有 normalized_shape 通用版 | 原生层只最后一维、weight+bias 恒有 |
| `nn.Dropout(p)` | `nn::Dropout::new(p, seed)` | 显式 seed + 内部计数器；train/eval 语义对齐（inverted scaling） |
| `nn.Sequential(...)` | `nn::Sequential::new(vec![Box::new(...), ...])`，兼容层另有命名版 | 参数名带下标 `0.weight`（命名版用名字） |
| `nn.ModuleList([...])` | `nn::ModuleList::new(vec![...])` | 参数收集/索引对齐；**forward 偏差**：这里顺序执行，PyTorch 的 ModuleList 不定义 forward——移植代码应自己迭代 `iter()` 逐个 apply |
| `nn.GELU/SiLU/ReLU/Identity` 等激活模块 | `nn::{GELU, SiLU, ReLU, Identity, ...}` | 也可直接用 `F::gelu` 等函数 |
| `nn.MultiheadAttention` / `nn.TransformerEncoder` | 无 | 手写 q/k/v/o + `F::scaled_dot_product_attention`（示例即此写法） |
| `nn.Conv*` / `nn.BatchNorm*` / `nn.LSTM` 等 | 无 | 非 Transformer 面，不在覆盖范围 |
| `model.train()` / `model.eval()` | `model.train()` / `model.eval()` | `&mut self`，返回 `()` 不可链式；递归靠覆盖 `children_mut()`，漏写则子模块 dropout 不切换 |
| `model.to(device)` | `model.to(device)` | `&mut self`，只移 device 不移 dtype；先移再建 optimizer |
| `model.parameters()` | `model.parameters()` | `Vec<Parameter>`；共享/绑定参数会重复出现（见差异清单） |
| `model.named_parameters()` | `model.named_parameters()` | `Vec<(String, Parameter)>`，无 prefix 参数，组合用 `named_parameters_prefixed("blocks.0")` |
| `nn.ModuleDict` | `nn::ModuleDict`（兼容层） | 命名子模块容器 |
| `register_buffer` / hooks / `named_modules()` | 无 | state_dict 只含参数，没有 buffer 概念 |

### F 函数

| PyTorch | MoreLFlow | 差异 |
|---|---|---|
| `F.linear(x, w, b)` | `F::linear(&x, &w, Some(&b))` / `None` | weight 须 2D，x 须 ≥2 维 |
| `F.embedding(ids, w)` | `F::embedding(&w, &ids)` | 参数顺序反了；ids 是 `&[usize]` 切片 |
| `F.silu/gelu/relu(x)` | `F::silu(&x)` 等 | gelu 精确形式为原生层；兼容层支持 `approximate='tanh'` |
| `F.softmax(x, dim=-1)` | `F::softmax(&x, -1)` | 无 dtype 参数 |
| `F.log_softmax(x, dim=-1)` | `F::log_softmax(&x, -1)` | 同上 |
| `F.cross_entropy(logits, targets)` | `F::cross_entropy(&logits, &targets)`，兼容层 options 版支持 reduction/ignore_index/label_smoothing | 原生层 logits 须 `[N, V]`、targets `&[usize]`、只有 mean；无 class weight |
| `F.mse_loss(a, b)` | `F::mse_loss(&a, &b)` | 只有 mean 归约 |
| `F.scaled_dot_product_attention(q,k,v,is_causal=True)` | `F::scaled_dot_product_attention(&q, &k, &v, true)`，兼容层 options 版支持 attn_mask/dropout_p/scale | 无 `enable_gqa`；causal 假设 Lq=Lk 且从位置 0 对齐 |
| `F.dropout(x, p, training)` | `F::dropout(&x, p, training, seed)` | 显式 seed；mask 在 host 生成（ROCm 上上传） |
| `F.normalize(x, dim=-1)` | `F::normalize(&x, -1)` | 只有 p=2，eps 固定 1e-12 |
| `F.rms_norm(x, shape, w, eps)` | `F::rms_norm(&x, &w, eps)` | 只最后一维，无 normalized_shape |
| `F.layer_norm(...)` / `F.group_norm` / `F.one_hot` / `F.pad` | 兼容层 `F` 提供 | 原生 functional 无此四者 |
| MoreL 融合链（torch 无对应） | `F::{fused_add_rms_norm, sigmoid_affine, qkv_tanh_split_heads, split_silu_mul, tap_conv, rope_bhtd, delta_chunk_prepare, rope, linear_bf16}` | CPU 组合等价、ROCm 单内核；数学不变 |

### optim 与训练循环

| PyTorch | MoreLFlow | 差异 |
|---|---|---|
| `optim.AdamW(params, lr=, betas=, eps=, weight_decay=)` | `optim::AdamW::new(params, lr, (b1, b2), eps, wd)`；兼容层 `optim` 支持 param groups | 原生层全位置参数、逐参数 wd 用 `new_with_weight_decays`；无 amsgrad/foreach/fused 开关；解耦 wd + bias correction 语义对齐 |
| `optim.SGD(params, lr=, momentum=)` | `optim::SGD::new(params, lr, momentum, wd)` | 无 dampening/nesterov；velocity 在 host |
| `opt.zero_grad()` | `opt.zero_grad()` | 恒 `set_to_none` 语义（grad 置 None），无开关 |
| `opt.step()` | `opt.step()` | 无 grad 的参数整步跳过（含 wd），对齐 PyTorch；`&mut self` |
| `clip_grad_norm_(params, max_norm)` | `optim::clip_grad_norm_(&params, max_norm)` | 在 `optim` 下不在 `nn.utils`；只有 L2 全局范数，无 `error_if_nonfinite` |
| `lr_scheduler.*` | 无通用版 | 只有训练模块的 warmup+cosine `train::LrScheduler`（`lr_at(step)` 纯函数）+ `AdamW::set_lr` 手动设 |
| `autocast(bf16)` / `GradScaler` | 无上下文 | bf16 是显式计算点：`F::linear_bf16` / `MoreLFlashConfig::bf16_linear`；主权重/grad/moments 恒 f32，无 scaler 需求 |
| optimizer `state_dict()` | 无 | 有 `AdamW::{moments, load_moments, step_count}` 原料；完整续训状态走 MFCK（见权重节） |

训练循环逐行（示例 `train_steps` 即此形状）：

```python
# PyTorch
opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0)
for step in range(steps):
    opt.zero_grad()
    loss = model(ids, targets)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
```

```rust
// MoreLFlow
let mut opt = optim::AdamW::new(model.parameters(), 0.01, (0.9, 0.999), 1e-8, 0.0);
for step in 0..steps {
    opt.zero_grad();
    let loss = model.forward_with_loss(&ids, &targets, batch, seq).1;
    loss.backward();
    optim::clip_grad_norm_(opt.params(), 1.0);
    opt.step();
}
```

### state_dict

| PyTorch | MoreLFlow | 差异 |
|---|---|---|
| `model.state_dict()` | `model.state_dict()` → `Vec<(String, Tensor)>` | 有序键值表不是 dict；值是**脱离的拷贝**（PyTorch 与参数共享存储，改 state_dict 不影响模型，反之亦然） |
| `model.load_state_dict(sd, strict=True)` | `torch_compat::load_state_dict(&mut model, &sd, true)` → `Result<LoadReport>` | strict 时缺失/多余**全量列出**（torch 格式文案）、形状不符两模式都 `Err` 并全列、重复键 `Err`；`strict=false` 装匹配键并在 `LoadReport` 回报 missing/unexpected；先校验后写入，失败不半途污染；无 `assign`/`map_location`。原生 `Module::load_state_dict(&sd)` 是 strict-only、只报首错的简版 |
| 键名 | 手写 `named_parameters` 决定 | 内置层 `weight`/`bias`；MoreLFlash 对齐参考实现（`emb.weight`、`blocks.{i}.wqkv.weight`、RMSNorm 是 `.w` 不是 `.weight`、`last.w`），改名 = 旧权重作废 |

### device / dtype / no_grad

| PyTorch | MoreLFlow | 差异 |
|---|---|---|
| `torch.device("cpu")` | `torch::parse_device("cpu")` → `Result<Device>`，或 `torch::Device::Cpu` | 字符串解析失败是 `Err` 不是 panic |
| `torch.device("cuda")`（ROCm 构建） | `torch::parse_device("cuda")` / `"rocm"` → `Device::Rocm` | PyTorch-ROCm 把 AMD 卡叫 `cuda`，兼容层接受别名；`"cuda:0"`/`"rocm:0"` 只接受 0 号（单卡，无多卡索引语义） |
| `x.to(device)` / `model.to(device)` | 同名 | Tensor 版返回新叶张量；Module 版原地迁移存储（含已累积 grad），`&mut self` |
| `torch.float32` / `torch.bfloat16` | `torch::DType::F32` / `DType::Bf16`（兼容层 dtype 名） | 只有这两种；请求 f64/f16/int64/bool 明确 `Err`/`NotImplemented`，不静默降 f32 |
| dtype 提升（promotion） | 兼容层二元/一元包装按 torch 规则回铸 bf16；原生算子无 promotion | 见差异清单 dtype 节 |
| `with torch.no_grad():` | `torch::no_grad(\|\| { ... })` | 闭包式，线程局部，可嵌套，panic 时恢复；无 `inference_mode`/`enable_grad`/`set_grad_enabled` |
| `torch.cuda.synchronize()` | 无 | host 访问（`data()`/`item()`/Debug 预览）自带同步且计价；stream/Graph 是 ROCm 内部 API |

## 权重互通

四种格式，定位不同，不要混用：

| 格式 | 入口 | 内容 | 与 PyTorch 互通 |
|---|---|---|---|
| **safetensors** | `safetensors::{save_safetensors, load_safetensors}` | 通用权重键值表（名 → shape/dtype/数据） | ✅ 通用路径：任意同名同 shape 模型 |
| **MFSD** | `nn::{save_state_dict, load_state_dict_file}` | state_dict 的内部二进制（f32 only） | ❌ MoreLFlow 内部 |
| **MFCK** | `train::Trainer::{save_checkpoint, load_checkpoint}` | 完整续训状态：权重 + AdamW moments + step/tokens/RNG + config + CRC32，原子写 | ❌ 经 MFTE 中转 |
| **MFTE** | `scripts/convert_torch_ckpt.py` + `torch_import` | bakeoff `ckpt.pt` 的中间格式（权重+moments+step+gen_state） | ✅ 仅 MoreL 参考架构的训练接替/回滚 |

### safetensors（通用权重路径）

```rust
// 保存：state_dict 直接落盘
safetensors::save_safetensors(path, &model.state_dict(), &[])?; // &[] = 无 metadata
// 加载：先读成键值表，再 strict 装入模型（两步分开，校验在第二步）
let state = safetensors::load_safetensors(path)?;
model.load_state_dict(&state)?; // 缺失/多余/形状不符 -> Err，模型不变
```

```python
# PyTorch 侧同一文件
from safetensors.torch import save_file, load_file
save_file(model.state_dict(), "model.safetensors")
model.load_state_dict(load_file("model.safetensors"))  # strict=True 默认
```

约定与边界：

- 保存按 tag 写 F32/BF16（`SaveOptions::force_dtype` 可整文件
  强制 F32/BF16/F16）；加载把 F32/F64/BF16/F16/整数/BOOL
  widen 到 f32，其中 F64/I64/U32/U64 不可精确表示的值默认
  `Err`（`LoadOptions::allow_lossy` 才放行舍入），F8 等
  不支持 dtype 明确 `Err` 点名。键名/shape 是契约：两边架构
  的 `named_parameters` 必须逐名对齐；`_orig_mod.`/`module.`
  前缀与改名用 `safetensors::NameMapper`（load/save options
  内置），映射后重名是 `Err` 不静默覆盖。
- 只搬权重，不搬 optimizer 状态/step/RNG。只搬权重续训会 loss
  跳变；训练接替走 MFCK/MFTE 全状态链（下节）。
- 绑定权重（tied head）：state_dict 里只出现一次才合法。
  MoreLFlash 的 tied head 只存 `emb.weight`；自定义模型若把同
  一参数以两个名字列进 `named_parameters`，键重复、optimizer
  会重复步进——这是移植 bug，见差异清单。safetensors 格式本身
  也不允许同一存储以多键共享。
- metadata：`save_safetensors` 第三参即 `__metadata__`
  字符串表；`load_safetensors` 只回权重，读 metadata 用
  `SafeTensorsFile::open(..)?.metadata()` 或
  `deserialize_state_dict`。写入是原子写（tmp+fsync+rename），
  读取 mmap 零拷贝视图、转换时拷出；畸形文件一律 `Err`
  不 panic（重复键/越界 offset/重叠区间都拒）。

### MFSD（内部 state_dict 文件）

`nn::save_state_dict(path, &state)` / `nn::load_state_dict_file(path)`：
magic `MFSD` + 逐条（名、shape、f32 数据）。f32 only，不存
dtype/device/metadata，无 CRC。定位是内部快速往返与推理权重
装载（如 `examples/generate.rs --ckpt`）；对外互通一律用
safetensors，不要把 MFSD 发给 PyTorch 侧。两者互转有现成
`safetensors::{convert_mfsd_to_safetensors, convert_safetensors_to_mfsd}`
（转 MFSD 时非 f32 widen、metadata 丢弃）；MFCK 故意不提供
直转 safetensors，避免静默丢 optimizer 状态。

### MFCK / MFTE / torch ckpt（训练接替与回滚）

这条链只服务 MoreL 参考架构（bakeoff `model.py` ↔
`models::MoreLFlash`）的**带优化器状态**接替，不是通用
`torch.load`。完整流程与超参核对清单见 `docs/TRAINING.md`
「接替 PyTorch 训练」；命令形状：

```bash
cd ~/workspace/morel-flow
# 1) 看清源档（纯 stdlib，受限 Unpickler，不执行 pickle 代码，不需要 torch）
python3 scripts/convert_torch_ckpt.py inspect ckpt-step3553.pt
# 2) ckpt.pt -> MFTE（流式；_orig_mod. 前缀剥除，moments 映射到参数名，
#    wa 无 moments 记录为 absent，gen_state 原样保存）
python3 scripts/convert_torch_ckpt.py export ckpt-step3553.pt ckpt.mfte
# 3) MFTE -> MFCK（流式直转；schedule/shape 超参不在 ckpt.pt 里，
#    必须显式传入并与训练计划核对，下例数值只是形状示例）
cargo run --release --example import_torch_ckpt -- \
    --mfte ckpt.mfte --out runs/ckpt.mfck \
    --lr 6e-4 --warmup 200 --total-tokens 4760000000 \
    --min-lr-ratio 0.1 --micro-batch 8 --accum 16 --seq-len 2048 \
    --bf16 --seed 1337 --strict-lr --lr-tolerance 0.01
# 回滚：MFCK -> MFTE -> ckpt.pt
python3 scripts/convert_torch_ckpt.py from-mfck runs/ckpt.mfck rollback.mfte
python3 scripts/convert_torch_ckpt.py import rollback.mfte rollback.pt
```

也可以跳过 MFCK 文件直接 `Trainer::load_torch_export(path)`
载入续训。已知不等价点（细节见 TRAINING.md）：torch
`gen_state` 无法驱动 MoreLFlow 采样器，导入后数据窗口顺序与
PyTorch 续训不逐 batch 一致（gen_state 本身原样保留供回滚）；
`wa.weight` 无 moments 填零并在报告点名；峰值 lr/warmup/
horizon 是操作者输入，导入器用存档 lr 交叉校验。

通用 PyTorch 模型（非 MoreL 参考架构）没有 ckpt.pt 直读路径：
先在 Python 侧 `save_file(model.state_dict(), ...)` 转
safetensors，再在 Rust 侧 strict 装入同名架构。`torch.save`
的 pickle 任意对象图不在支持范围，也不要为了兼容去执行它。

## 已知差异清单

移植时最容易踩的语义差，按主题列。每条都是当前实现事实，
不是待修 bug 的承诺；修复优先级见文末审计/路线图。

### autograd 语义

- **图总是保留、中间张量保留 grad**：`backward()` 后图不释放，
  二次 `backward()` 再累积一遍（PyTorch 默认释放图、中间张量
  grad 为 None，除非 `retain_graph=True`/`retain_grad()`）。
  移植代码若靠「backward 后图失效」防重复反向，这里不会报错，
  只会梯度翻倍；每步 `zero_grad()` 的纪律要自己守。
- 无二阶导：backward 闭包在 `no_grad` 下运行，
  `create_graph=True` 没有对应物；`grad_fn`/`is_leaf` 不暴露。
- `backward()` 只接受标量；非标量用
  `backward_with_grad_output(&seed)`（≈ `backward(gradient=seed)`）。
  梯度累积缩放可用预建 seed `Tensor::seed_scalar(1.0/accum, device)`
  + `backward_with_seed`，省一次乘法。
- `requires_grad_(true)` 对非叶张量也放行（PyTorch 报错），
  且 flag 在所有共享句柄间共享；`Parameter::new` 强制置 true。
- `zero_grad()` 恒把 grad 置 None（`set_to_none=True` 语义），
  无「清零但保留 buffer」选项。已取出的 `.grad()` 句柄与累积
  buffer 共享存储，后续累积会改它看到的值。
- `no_grad` 是线程局部闭包；无 `inference_mode`（推理期仍建
  普通张量，只是不断图）、无 `enable_grad` 反开。

### 广播与形状

- 二元逐元素（add/sub/mul/div）、matmul batch 维、Linear bias、
  `broadcast_to` 遵循 PyTorch 广播规则，backward 自动 sum 回
  操作数形状；标量张量（0 维）可广播，Rust `f32` 标量不行，
  用 `*_scalar` 方法。
- **不广播的地方**：`silu_mul` 要求两操作数同 shape；
  `fused_add_rms_norm` 要求 x/residual 同 shape；RMSNorm weight
  必须恰为 `[last_dim]`；`cat` 除拼接维外逐维相等。PyTorch
  里靠广播写顺手的表达式在这里可能直接 panic。
- **空张量广播**：原生 `broadcast_shape` 把 `[0]×[1]` 算成
  `[1]`（应为 `[0]`）；兼容层二元包装按 torch 规则预检并
  显式处理空结果，但绕过兼容层直用原生算子仍中招。空维
  mean 在 CPU 给 NaN、ROCm panic `NotImplemented`；`chunk`
  对空维返回空 Vec。
- 形状限制：`F::linear`/`nn::Linear` 输入须 ≥2 维（1 维
  `[in]` 输入 panic，PyTorch 给 `[out]`）；softmax/sum/mean
  对 0 维标量取 dim panic；ROCm 通用内核 ndim ≤ 6、matmul
  batch 维 ≤ 4，超限 panic `NotImplemented`。
- `permute`/`transpose`/`narrow`/`select`/`cat` 物化拷贝，
  不是 view：改拷贝不影响原张量，内存峰值也比 PyTorch 的
  view 语义高；只有 `reshape`/`view`/`unsqueeze`/`squeeze`
  共享存储。无 strides 概念，`is_contiguous` 恒真。

### in-place 限制与别名

- **没有 in-place 算子**：`add_`/`mul_`/`copy_`/`fill_`/
  `masked_fill_`/`index_put_`/`+=` 全部缺失。原地写只有四条
  路径：optimizer `step()`、`load_state_dict` 写入、
  `zero_grad()`、`Module::to(device)` 迁移（外加
  `requires_grad_` flag）。PyTorch 代码里的 in-place 优化
  （如 `x += attn_out`）移植时改写成 `x = x.add(&attn_out)`。
- `clone()` 共享存储（句柄拷贝），`detach()` 拷贝数据——与
  PyTorch 恰好互换，是移植时最危险的一条：`let y = x.clone()`
  后 optimizer 改 x，y 跟着变；可微拷贝用扩展 trait 的
  `clone_copy()`，断历史快照用 `detach()`。
- 无 version counter 暴露、无 in-place 修改的 autograd 校验：
  optimizer 在图存活期间改参数不会报错，旧图 backward 用的是
  backward 时刻的保存张量/闭包捕获值，语义靠调用方纪律。
- `Tensor` 是 `Rc` 句柄，**不是 Send/Sync**：不能跨线程共享
  模型/张量，无 DataLoader worker、无多线程推理共享同一模型
  （推理子库用自己的线程池与权重拷贝）。

### dtype 与提升

- 只有 `F32` 与 `Bf16`。无 f64/f16/int/bool：token ids 是
  `usize` 切片或 f32 值，mask 是 f32（0/-inf），比较/逻辑
  运算缺失。
- **原生层没有 dtype promotion**（兼容层二元/一元包装按
  torch 规则把 bf16 结果回铸 bf16，原生 `a.add(&b)` 不会）。
  ROCm 真 bf16 存储参与大多数算子
  会 panic `NotImplemented`（bf16 计算面只有 cast、rms_norm、
  silu_mul、fused_add_rms_norm 前向、Linear bf16 GEMM 链）；
  CPU bf16 是「舍入过的 f32 + tag」，混算不报错、按 f32 值
  算且输出 tag 变回 F32。移植 autocast 代码时不要逐行翻
  `autocast` 块，改用显式计算点：`F::linear_bf16` 或模型
  config 的 `bf16_linear`，norm/softmax/CE 保持 f32。
- dtype tag 不可靠传播：多数算子输出 tag 恒为 F32（包括
  ROCm bf16 存储的 rms_norm/silu_mul 输出、bf16 张量的
  reshape view）。判断真 bf16 存储用 `is_bf16_storage()`，
  不要只看 `dtype()`。
- `to_dtype()` 与 `to(device)` 断图（新叶张量）；可微 cast
  只有 `to_bf16()`/`to_f32()`，且 backward 是 straight-through
  / widening 语义，与 PyTorch cast 的梯度口径一致但数值路径
  不同（CPU 上是舍入值直通）。
- 数值细节：GELU 是 erf 近似（|err| < 1.5e-7 量级）；embedding
  backward 在 ROCm 用 atomicAdd，末位舍入不确定；softmax/CE
  f32 累加。与 PyTorch 对拍时用容差，不要要求逐位相等。

### dropout / RNG / 初始化

- 兼容层有 `manual_seed` + 计数器喂 splitmix64 生成器，
  同 seed 可复现但与 PyTorch RNG **不逐位兼容**；无
  `Generator` 对象。原生层工厂、Linear、Embedding、Dropout
  显式 seed。跨框架复现靠权重文件，不靠 seed。ROCm 上
  randn/rand 在 host 生成后上传（无 device RNG）。
- Dropout mask 由模块内 seed+计数器决定：每次 forward 计数器
  +1，**eval forward 也推进计数器**（PyTorch eval 不消耗
  RNG），train/eval 交替的 mask 序列与 PyTorch 不可比；
  `p >= 1` 直接 panic。F::dropout 的 seed 由调用方逐次给。
- 初始化分布不同：Linear/Embedding `randn * 0.02`、bias 零
  （PyTorch 是 kaiming-uniform + bias uniform / N(0,1)）；
  RMSNorm/LayerNorm weight 一、bias 零与 PyTorch 一致。
  同 seed 两边权重不相等，loss 曲线起点不可直接对拍。

### Module / state_dict

- 参数收集全靠手写 `named_parameters` + 前缀拼接；漏列一个
  参数 = 它不进 optimizer、不进 state_dict，且不报错。组合
  新模块后用 `named_parameters().len()` 与参数量公式核对。
- 无 buffer：BatchNorm 式 running stats、RoPE cos/sin 缓存表
  这类东西要么现算、要么当普通字段自理，不进 state_dict，
  加载时也不会校验。
- 共享/绑定参数重复出现：同一 Parameter 以两个名字列出时
  `parameters()` 含两份，optimizer 每步步进两次，
  state_dict 出现重复键。绑定权重只列一次（如 MoreLFlash
  tied head 只列 `emb.weight`），forward 里复用句柄。
- 原生 `Module::load_state_dict` 恒 strict 且只报第一个
  错误、输入重复键取首个不报错；兼容层
  `torch_compat::load_state_dict(strict)` 全量汇总
  missing/unexpected/形状不符、重复键 `Err`、`strict=false`
  回 `LoadReport`——移植代码用兼容层版。源张量 dtype/device
  两版都忽略（host 值拷贝进参数所在 device，bf16 源贡献
  widen 后的值）。
- `train()`/`eval()`/`to()` 是 `&mut self` 且返回 `()`：
  不能链式、不能在共享引用下切换模式；递归依赖
  `children_mut()` 覆盖完整，漏写子模块则其 dropout 模式
  不跟随，且无警告。
- `ModuleList::forward` 顺序执行（PyTorch 不定义）；移植的
  ModuleList 代码若误把 list 当 Sequential 调用，这里会
  「能跑但语义不同」。Sequential/ModuleList 无命名子模块
  （OrderedDict 式名字）、无索引赋值。

### optim / 调度

- 原生 AdamW 无 param groups（decay/nodecay 用
  `new_with_weight_decays` 逐参数 wd）；兼容层 `optim`
  提供 param groups。无 amsgrad、maximize、
  foreach/fused 开关；lr/betas/eps 是 f32（PyTorch 是 f64
  超参），长训练 lr 曲线末位与 PyTorch 不逐位一致。
- SGD 恒 host math（ROCm 参数也走下载-更新-上传的计价
  路径）；AdamW 全 device 时走融合 HIP kernel。
- 无通用 lr_scheduler、无 GradScaler、无 autocast 上下文；
  warmup+cosine 在 `train::LrScheduler`，其余调度自己算 lr
  后 `set_lr`。
- optimizer 状态不进 safetensors/MFSD；`moments()`/
  `load_moments()` 是原料，完整续训用 MFCK。

### device

- 单 device 模型：`Device::{Cpu, Rocm}` 无索引、无多卡、
  无 current-device 上下文、无 stream API 暴露。字符串
  `"cuda"` 是 ROCm 别名（兼容 PyTorch-ROCm 写法），
  `"cuda:1"` 明确报错不静默落到 0 号卡。
- device 不匹配在算子入口 panic（不自动搬运）；`data()`/
  `item()`/Debug 打印在 ROCm 上同步下载，训练循环里逐 step
  读 loss 是同步点（与 PyTorch `.item()` 同理，但这里 Debug
  格式化也会触发）。
- Embedding 的 ids 恒在 host：`forward_ids(&[usize])` 切片
  形式最便宜；把 ids 做成 Tensor 再 `forward` 会同步下载。
  图捕获场景用 `PreuploadedIds`（内部 API，见 FRAMEWORK.md）。
- 无 `rocm` feature 时请求 Rocm 明确 panic，不静默留 CPU；
  有 feature 无 GPU 时 panic 带 hipError_t 码。

### 错误风格

- 形状/dim/device/dtype 类错误 **panic**（对齐 PyTorch 抛
  异常的定位），消息带算子名前缀（如
  `matmul: inner dims 3 and 4 differ`），但措辞与 PyTorch
  不同，不要按 PyTorch 错误文本写匹配逻辑。
- 可恢复的预期失败返回 `Result`：`load_state_dict`、文件
  IO、safetensors/MFSD/MFCK 解析、`torch::parse_device` 解析。
  错误类型是 `morel_flow::Error` 枚举（`InvalidArgument`/
  `Io`/`NotImplemented` 等），无异常类层级。
- 未实现 ROCm 算子 panic 消息以 `NotImplemented:` 开头并
  点名缺失件；这是「明确缺口」不是 bug 报告，移植时遇到
  先查审计清单确认覆盖面。
- 无 warnings 体系：PyTorch 里靠 warning 暴露的问题
  （如 softmax 不传 dim）在这里要么签名强制、要么静默。

## 兼容面审计：缺失清单与路线图

审计基线 HEAD 709e6d0，范围 `src/{tensor,nn,functional,optim,
models,train,torch_import,error}.rs` 全部公开面。按位置列缺口，
P0 = 会静默算错/移植陷阱，P1 = 常见移植代码会撞上，
P2 = 覆盖面扩张。

### P0：正确性陷阱（先修或先钉测试）

| # | 位置 | 缺口 | 影响 |
|---|---|---|---|
| 1 | `tensor::broadcast_shape` | 0 维广播错误：`[0]×[1] → [1]`（应为 `[0]`）；兼容层二元包装已预检绕过，原生直用仍错；空维 mean CPU NaN / ROCm panic 不一致 | 空 batch 静默算错形状 |
| 2 | `tensor::op_output_storage` | 输出 dtype tag 恒 F32：兼容层包装回铸 bf16，原生算子 CPU bf16 混算静默变 f32、ROCm bf16 存储输出 `dtype()` 报 F32、bf16 reshape view 丢 tag | dtype 判断不可靠 |
| 3 | `nn::Module::load_state_dict`（原生） | 输入重复键取首个不报错；只报第一个错误不汇总（兼容层 loader 已修）；源 dtype/device 静默忽略 | 用原生版时权重问题定位慢 |
| 4 | `nn::Module::named_parameters` 约定 | 共享/绑定参数重复列出不检测：optimizer 双步进、state_dict 重复键 | tied 权重移植经典坑，无任何警告 |
| 5 | `functional::linear` / `nn::Linear` | 1 维输入 panic（`matmul_trans_b` 要求 ≥2 维），PyTorch 支持 `[in] → [out]` | 逐 token/单样本代码撞墙 |
| 6 | `nn::ModuleList::forward` | 顺序执行，与 PyTorch「不定义 forward」语义相反 | 误用不报错、语义悄悄不同 |
| 7 | `nn::Dropout` | eval forward 也推进 mask 计数器 | train/eval 交替后 mask 序列漂移，复现性差 |
| 8 | `nn::load_state_dict_file`（MFSD） | 不校验尾部多余字节、无 CRC、重复键原样保留 | 截断/拼接文件可能静默半读 |
| 9 | `functional::fused_add_rms_norm` bf16 | 前向可跑、normed 输出 backward panic `NotImplemented` | bf16 链训练到 backward 才爆 |
| 10 | `Tensor::{to,to_dtype}` | 断图且不警告（新叶张量） | 移植 `.to()` 可微代码梯度静默断 |

### P1：常见移植面缺口

- **工厂**（`torch::*`）：兼容层已补 options/`arange`/
  `eye`/`empty`/`linspace`/`randint`/`randperm`/`*_like`/
  `stack`/`manual_seed`；仍缺 `Generator` 对象，`tensor()`
  只收 f32 切片 + shape、无嵌套列表推断，ROCm 随机数
  host 生成上传。
- **Tensor 方法**：兼容层扩展 trait 已补 gather/scatter/
  index_select/masked_fill/where/max/min/argmax/topk/比较/
  var/std/prod/flatten/expand/repeat/tril/triu/带符号维
  permute/squeeze()/clamp 单边/张量 pow/clone_copy；仍缺
  索引/切片语法、`sort`、`tile`、`T`/`mT` 属性式转置、
  in-place 全家（`add_`/`copy_`/`fill_`/`+=`）、
  `is_leaf`/`grad_fn`，`numpy()` 等价物只有 `data()`；
  gather 类 host 读 index、argmax 类 ROCm panic。
- **nn**：兼容层已补激活模块、`ModuleDict`、命名
  Sequential、normalized_shape 通用 norm、`nn::init`、
  torch 默认构造；仍缺 `MultiheadAttention`、
  `TransformerEncoder/Decoder`、`register_buffer`、
  forward/backward hooks、`named_modules`/`apply`。
- **F**：兼容层已补 `layer_norm`/`group_norm`/`one_hot`/
  `pad`、cross_entropy options、SDPA mask/dropout/scale、
  gelu tanh 近似、embedding padding_idx；仍缺
  cross_entropy class weight 与 `[B,V,T]` 形状、SDPA GQA、
  `normalize` p 参数、`interpolate` 等。
- **optim**：兼容层已补 param groups；仍缺 optimizer
  `state_dict`、通用 `lr_scheduler`、`GradScaler`、
  autocast 上下文；AdamW 缺 amsgrad/maximize，SGD 缺
  dampening/nesterov；`clip_grad_norm_` 缺
  norm_type/error_if_nonfinite。
- **state_dict**：兼容层已补 strict/non-strict + 错误
  汇总 + 重复键拒绝；仍缺 `map_location` 等价物、
  `assign=True`。
- **autograd**：缺 `inference_mode`/`enable_grad`、二阶导、
  `retain_graph` 显式控制（现状恒保留）、非叶
  `requires_grad_` 校验。
- **device/dtype**：单卡无索引、无 stream 暴露；dtype 只有
  f32/bf16，无 promotion 规则表；bf16 计算面限于
  Linear/norm/silu_mul/cast，其余算子 ROCm bf16 panic。

### P2：覆盖面扩张（明确不在当前范围）

卷积/池化/BatchNorm/RNN/Transformer 官方模块、DataLoader 与
Dataset 生态、DDP/分布式、`torch.compile`、ONNX/TorchScript
导出、量化 API、稀疏张量、整数/bool/f16/f64 dtype 全面支持、
通用 `torch.save`/`torch.load` pickle、`autograd.Function`
自定义反向、多卡与 device 索引。

### 路线图建议顺序

1. P0 逐条钉回归测试后修复（广播空维、dtype tag 传播规则、
   load 重复键/错误汇总、绑定参数重复检测、Linear 1 维、
   ModuleList forward 语义、Dropout 计数器、MFSD 尾部校验）。
   dtype 先定规则再改代码：要么真 promotion（bf16×f32 → f32
   且 tag 正确），要么混 dtype 一律 panic——不能维持 CPU
   静默、ROCm panic 的双轨。
2. P1 按移植频率补：工厂选项与 `arange`/`cat`/`stack`、
   索引三件套（index_select/gather/scatter）、`where`/
   `masked_fill`、激活模块与 `MultiheadAttention`、
   cross_entropy/SDPA 参数、param groups + optimizer
   state_dict、buffers/hooks。
3. 每补一个 API 同步补三样：CPU gradcheck 或与组合实现对齐
   测试、本页对照表一行、差异清单对应条目更新。ROCm 路径
   无内核时保持 `NotImplemented` 明示，不许 CPU 冒充。

## 移植检查清单

1. 入口换 `torch_compat::{torch, nn, F, optim}` +
   `safetensors`；其余原生模块（`models`/`train`/
   `inference`）按需直用。
2. 每个 `nn.Module` 子类改 struct + `impl Module`，手写
   `named_parameters` 并核对参数个数/总量；有 dropout 的
   模块覆盖 `children_mut` 全量。
3. `manual_seed` 序列与 PyTorch 不逐位一致；初始化分布差异接受或用权重文件
   对齐；`clone()`/`detach()` 逐处核对别名语义。
4. in-place 运算改 out-of-place；`x * scalar` 改
   `mul_scalar`；切片改 `narrow`/`select`；ids/targets 改
   `&[usize]` 切片。
5. autocast 块改显式 bf16 计算点；dtype 混算逐处显式 cast。
6. 权重走 safetensors + strict 加载对拍 logits；训练续训
   走 MFCK/MFTE 全状态链，不只搬权重。
7. 训练循环守 `zero_grad → forward → backward → clip →
   step` 纪律（图恒保留，重复 backward 不报错只翻倍梯度）；
   先 `model.to(device)` 再建 optimizer。
8. 报错先分 panic（形状/device/未实现）与 `Result`
   （加载/IO）；`NotImplemented` 查本页审计清单确认覆盖面，
   不要绕道 CPU 冒充 GPU 结果。
