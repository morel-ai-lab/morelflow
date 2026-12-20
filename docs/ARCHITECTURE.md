# MoreLFlow Architecture

## 立项决定（2026-12-15）

- 标准名 **MoreLFlow**（不是 MoreFlow / MorelFlow）。crate 名 `morel-flow`，
  目录 `workspace/morel-flow/`。
- Rust 库，纯手写底层算子，目前针对 ROCm 平台优化。
- 目标：原生 ROCm PyTorch 之上再提升一截。手段是手写融合，不是换框架。

## 分层

1. `kernels/hip/` —— 纯手写 HIP 内核，唯一的算子实现。C ABI 导出
   `morel_flow_*` 启动函数。
2. `src/rocm.rs` —— 薄 FFI：`DeviceBuffer` 所有权、形状校验、启动。
   这里不写算子逻辑。
3. `src/cpu.rs` —— CPU 参考实现，正确性标尺。每个 GPU 内核上线前
   必须和这里对齐。
4. `build.rs` —— hipcc 编译内核。架构 `MOREL_FLOW_ARCH`
   （默认 gfx1100 / W7900D，MI300X 用 gfx942）。

## 不变量

- **不委托**：核心算子不调用 rocBLAS / MIOpen / ATen / Triton。
  将来 GEMM 也是手写矩阵指令（gfx1100 用 WMMA、gfx942 用
  MFMA），而不是链接 rocBLAS 充数。
- **不静默回退**：`--features rocm` 缺 hipcc 直接构建失败；
  内核启动失败返回 `Error::Hip(code)`，不吞。
- **先对后快**：新内核先过 CPU 参考对齐（容差见 BENCHMARK.md），
  再谈性能。没有对齐测试的内核不进主线。
- **性能声称要带协议**：任何"比 PyTorch 快 X%"必须能用
  `docs/BENCHMARK.md` 的协议复现，注明 GPU、架构、dtype、shape。

## 为什么融合能赢 PyTorch-ROCm

PyTorch 逐算子派发时，`residual + x` 和 `rms_norm` 是两个 kernel：
残差写回 HBM 再读出来，外加两次 launch 开销（小 shape 时 launch
本身就是大头）。手写融合把它们并成一个 kernel、一趟内存。
SwiGLU 同理：`silu(gate) * up` 在 PyTorch 里是两个逐元素 kernel，
这里是一个。差距随 shape 变小、算子变碎而放大——这正是推理
decode 阶段和 MoreL Flash 小模型训练的常态。

## 已知取舍（v0.1）

- 硬目标（2026-12-16，未达成）：W7900D 上 decayaf 训练
  ≥ 30,000 tok/s（口径/反推/瓶颈假设见 BENCHMARK.md）。
  架构取舍为此服务：bf16 全程 + f32 累加/主权重、WMMA
  优先于 MFMA、delta chunkwise 融合与 GEMM 同级、布局
  避免 transpose 拷贝、HIP Graph 预留。
- bf16 真存储已落地（ROCm u16 存储、cast 内核、WMMA/MFMA/tiled
  GEMM dispatch、bf16 Linear autocast 路径）；归约仍用 f32 累加。
  bf16 全程化（融合链变体、norm/silu 反向、batched/trans_a
  GEMM、权重缓存）是距 30k 的已知缺口，见 FRAMEWORK.md。
- `fused_add_rms_norm` 第二遍从 L1/L2 重读残差行；cols ≤ 8192 时
  可把整行放进 shared memory 省掉重读，留作第一个优化实验。
- softmax 标量路径；float4 向量化与在线 softmax 合并留待注意力算子。
- stream 透传已接线（thread-local 当前 stream + GraphExec API）；
  整步 Graph 捕获还差 caching allocator 稳定地址与 ids/targets
  预上传。
- HIP 尚未真编译/上 GPU：以上均为代码接线 + CPU 对齐状态，
  无性能数字。
