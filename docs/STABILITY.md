# MoreLFlow 长稳（Stability）

长稳与 30k tok/s 同级验收：**跑得快但半夜崩了，等于没跑。**
本文是 `src/stability.rs` + `Trainer` 守卫接入的说明与运维手册。

事故背景（2026-12-16 夜）：0.3B 训练（decayaf，2 epoch/4.76B）
所在实例 25G `/workspace` 被写满，checkpoint 保存崩溃带崩训练，
损失约 77 步。事后口径：写 checkpoint 前必须查磁盘余量、旧档
清理与原子写必须保证旧档完好、保存失败绝不崩训练。本模块把
这条口径做进框架，而不是靠盯守脚本救火。

状态一句话：**CPU 上故障注入测试全过（磁盘满模拟、写中断、
NaN 跳步/回滚、关机存档）；ROCm 长跑未上卡验证**——显存监控
接口已接 `rocm::allocator_stats()`，但没有真卡数字，不声称
GPU 长稳已达成。

## 快速上手

默认即开启：数值守卫、资源监控（每 100 步）、checkpoint
预检/轮转/重试。心跳与信号处理需显式开启（库不擅自劫持宿主
进程信号）：

```rust
use morel_flow::stability::StabilityConfig;

let mut stab = StabilityConfig::default();
stab.heartbeat_path = Some("runs/heartbeat.json".into());
trainer.set_stability_config(stab)?;
trainer.enable_shutdown_handling();   // SIGTERM/SIGINT -> 存档后停
// 可选：告警回调（接 log 模块 / 计数 / 推送），默认打 stderr
trainer.set_alert_sink(Box::new(|alert| eprintln!("{alert}")));
trainer.train(|log| println!("{}", log.to_json_line()))?;
```

周期 checkpoint 仍由 `TrainConfig.ckpt_path/ckpt_every_steps`
控制，但保存走 guarded 路径：失败只告警、不中断训练，结果在
`trainer.last_save_outcome()`。显式 `save_checkpoint()` 保持旧
语义（跳过/失败返回 `Err`，旧档完好）。

## Checkpoint 长稳

### 磁盘预算公式

默认模型 290.7M 参数，checkpoint = 权重+m+v = 3×参数×4B
≈ **3.5 GB/档**。

- 写前预检要求**可用空间 ≥ 新档大小 + 安全边际**
  （边际默认 1 GiB，且封顶为一个 checkpoint 大小，tiny 模型
  不被全尺寸边际卡住）。已保留的旧档已经计入已用空间，不
  重复计。
- 卷总预算（checkpoint 部分）= **(keep_last + 1) × 档大小 +
  边际**：保留档数 + 正在写的 tmp。默认 keep_last=2 →
  峰值约 3×3.5+1 ≈ **11.5 GB**，外加数据/日志。25G 卷：
  数据 4.5G + checkpoint 峰值 11.5G + 边际内日志，余量健康；
  keep_last=3 则峰值约 15G，仍可但要算清数据占用。
- 可用空间查询：Linux 上手写 `statvfs` FFI（零依赖），取
  `f_bavail×f_frsize`。查不到（非 Linux/失败）时按
  `UnknownSpacePolicy` 降级：默认 `ProceedWithWarning` 照写
  并告警（原子写仍保护旧档），可配 `Skip`。容器配额
  statvfs 看不见时，用 `free_space_override` 注入真实余量
  （故障注入测试也走这个口）。

### 保存流程（guarded）

1. 建父目录、清理上次崩溃残留的 tmp（`.<name>.tmp-<pid>`）。
2. 预检：空间够 → 写；不够 → **先删最旧 backup** 腾地方
   （当前最新档在替代者落盘前永不删）；删光仍不够 →
   **跳过本次保存 + error 告警，训练继续**。
3. 流式序列化到同目录 tmp（增量 CRC，不再把 3.5GB 全塞进
   一个 `Vec<u8>`），flush + **fsync 文件**。
4. 旧最新档轮转到 `<name>.bak-<step>`（step 读 MFCK 头），
   tmp **rename** 到目标路径，**fsync 目录**。崩溃窗口只有
   两次 rename 宽，且 backup 按名可加载。
5. 按 keep_last 修剪 backup（默认保留最新+1 档 backup）。
6. IO 失败：有限重试（默认共 3 次尝试，退避 250ms×次数）后
   跳过并告警；ENOSPC 不重试（重试不会变出空间），按
   Skipped 上报。写一半中断：tmp 被清理，旧档完好。
   commit 失败且旧档已轮转走时，把旧档 rename 回原位。

### 恢复

- 最新档损坏（CRC 不符/截断）→ `load_checkpoint` 报错且不改
  任何状态；改加载最新 `.bak-<step>`。
- 残留 tmp 不影响加载；下次保存自动清理。

## 数值守卫

与 bakeoff 口径对齐：loss 或 grad_norm 非有限 → 跳过更新、
清 grad、step/tokens 照计（原有逻辑不变），守卫在此之上加：

- **连续计数**：连续非有限达到阈值（默认 5，保守）→ 回滚到
  上一 checkpoint（`rollback_ckpt_path`，缺省用周期
  `ckpt_path`），恢复权重/moments/RNG/step。回滚后计数清零。
- **回滚上限**：默认最多 3 次成功回滚；再触发则训练以
  `Err` 大声停下——确定性复发的发散需要人看，不是无限回滚
  烧卡时。`max_rollbacks=0` 为不限。
- 无可用回滚档（没配路径/文件不存在/加载失败）：error 告警，
  继续跳步，不崩。
- **梯度尖峰记录**：grad_norm 超过 EMA 基线 10 倍（样本≥20
  后武装）记一次 spike 并告警，步照常走（clip 已 bound 更新
  量）；spike 不进 EMA 基线，避免掩盖下一个。
- 注意回滚会把 RNG 也回滚到存档点：若发散由特定数据窗口
  确定性触发，回滚后可能重演——这正是回滚上限存在的理由；
  处置是换 seed/跳数据/降 lr 后手动 resume。

## 资源长跑检查

`StabilityMonitor` 周期采样（Trainer 默认每 100 步，可配/
可关），与基线（首个样本；预热后 `reset_monitor_baseline()`）
比较，超阈告警（走告警回调）：

| 指标 | 来源 | 默认告警阈值 |
|---|---|---|
| host RSS 增长 | `/proc/self/status` VmRSS | +512 MiB（附 MiB/1000步速率） |
| host RSS 绝对值 | 同上 | 不设（可配） |
| 打开 fd 数增长/绝对 | `/proc/self/fd` | +64 / 1024 |
| 显存 bytes_live 增长 | `rocm::allocator_stats()` | +256 MiB（稳态形状应恒定，增长=泄漏或形状变化） |
| 显存 cached 碎片代理 | 同上 | cached>256MiB 且 >4×live |

cached 块是可复用缓存、不是泄漏：该告警意思是「阶段切换时
考虑 `empty_cache()`」，**graph capture 期间绝不能调**。

**接口缺口（给 rocm 层 owner 的需求清单）**：现有
`AllocatorStats`（live/cached/peak/hits/misses）够做泄漏/增长
检测；真碎片诊断还缺：各 size-class 桶计数、最大 cached
块、分配失败计数、设备总/空闲显存（hipMemGetInfo）。落地后
扩展 `stability::DeviceMemorySnapshot` 即可，监控阈值逻辑
已就绪。非 ROCm 构建下 device 检查自动跳过。

## 进程级：心跳 / watchdog / 信号

- **心跳文件**：`heartbeat_path` 开启后每 N 步原子更新
  （tmp+rename）：`{"step","loss","tok_per_s","tokens",
  "unix_time","pid"}`，非有限值写 `null` 保证严格 JSON 可解析。
- **watchdog**：`scripts/watchdog.py`（零依赖）。心跳超时
  告警；`--restart-cmd` 自动拉起（重启前先备份、次数有上限、
  冷却期）；`--destroy-at` 实例销毁期限前优先备份
  checkpoint+backup+心跳到 `--backup-dir`，临近销毁不重启。
  与现有盯守口径对齐：30 分钟级检查、备份优先于重启、
  重启不许吃光剩余卡时。

  ```bash
  python3 scripts/watchdog.py \
      --heartbeat runs/heartbeat.json --timeout 900 \
      --ckpt runs/ckpt.mfck --backup-dir ~/ckpt-backups \
      --destroy-at 2026-12-17T13:18:00+08:00 \
      --backup-before-minutes 45 \
      --restart-cmd './resume_training.sh' --max-restarts 2
  # 单次检查（cron/systemd timer）：加 --once，退出码
  # 0 健康 / 2 心跳过期 / 3 心跳缺失 / 4 备份失败
  ```

- **信号**：`enable_shutdown_handling()` 后 SIGTERM/SIGINT
  只置原子标志（手写 libc `signal` FFI，零依赖；std 无信号
  API），Trainer 在步边界检查：guarded 存档到 `ckpt_path`
  后干净停下。步长约 15s（262k token/步 @18k tok/s 量级）+
  存档写数 GB，关机宽限要留分钟级。第二次信号不强杀（可能
  正落在存档中）；升级路径是 watchdog/SIGKILL，最后完成档
  与 backup 仍完好。非 Unix 平台 handler 装不上（返回
  false），标志仍可由 `request_shutdown()` 程序化置位。

## Soak 与故障注入

```bash
cargo run --release --example soak -- --steps 5000 --ckpt-every 250
```

CPU tiny 模型长跑：loss 有限性、RSS/fd 增长、checkpoint 落盘、
心跳可解析，末行输出 JSON 摘要，任一检查失败退出码非零。
这是稳定性机械的 soak，不替代上卡长跑，不声称 GPU 数字。

`cargo test` 内故障注入（秒级）：

- 磁盘满模拟（`free_space_override=0`）：保存跳过、训练继续、
  旧档逐字节不变且可加载；
- 空间差半档：删最旧 backup 后保存成功，轮转保留 keep_last；
- 写一半中断注入（`inject_checkpoint_write_failures`）：
  重试成功 / 超上限失败且旧档完好、无 tmp 残留、残留 tmp
  不影响加载；
- NaN 参数：跳步且参数逐位不变；连续 NaN 触发回滚、参数
  恢复有限、训练继续；
- 关机信号：存档后停、档可加载；
- 预检纯函数、守卫状态机、监控注入样本、心跳往返。

## 运维手册

### 开跑前清单

1. 算磁盘：数据 + (keep_last+1)×3.5G + 1G 边际 + 日志 <
   卷大小。25G 卷默认 keep_last=2 可行；数据再大就降
   keep_last=1（峰值 2×3.5+1=8G，代价是无 backup 档）。
2. `ckpt_path` 放数据卷、目录预建；`heartbeat_path` 同目录。
3. watchdog 先起（带 `--destroy-at` 与备份目录在**实例外**
   或至少不同卷——备份在同一块将销毁的盘上等于没备份）。
4. `enable_shutdown_handling()` 已调用；告警回调接好
   （默认 stderr，至少保证日志落盘）。
5. checkpoint 间隔按可承受丢失步数定：间隔 N 步 = 最坏丢
   N 步；存档本身写 3.5G 的时间也计入步时。

### 实例销毁前顺序

1. T-45min（watchdog 自动）：备份最新档+backup+心跳到实例外。
2. 确认备份文件大小与源一致、能列出（`ls -la`），心跳 step
   与预期一致。
3. 之后不再重启训练；让它跑到销毁或主动 SIGTERM 存档后停。
4. 销毁后新实例：先恢复 checkpoint 再开训，`--resume` 后
   核对 step/loss 接续无跳变。

### 崩溃恢复流程

1. 看最后告警/日志：`checkpoint_skipped`（磁盘）、
   `nonfinite_step`/`rollback`（数值）、心跳最后 step。
2. 磁盘满：清数据冗余/旧 backup（保留最新档+最近 backup），
   从最新档 resume；不要删正在用的档。
3. 最新档损坏：加载 `.bak-<step>` 最新一档。
4. 数值发散且回滚上限触发：降 lr 或换 seed，从回滚档手动
   resume；查数据窗口。
5. 进程消失无告警：查实例销毁/OOM killer（RSS 告警历史）、
   心跳时间戳定崩溃时刻。

## 已做 / 未做（诚实清单）

已做并有测试：

- checkpoint 预检/清理旧档/跳过不崩、轮转保留、原子写
  （tmp+fsync+rename+目录 fsync）、有限重试、ENOSPC 识别、
  流式序列化（增量 CRC）、残留 tmp 清理。
- 数值守卫计数/回滚/上限、梯度尖峰记录。
- RSS/fd/device 监控与阈值告警（device 接口已接，未上卡）。
- 心跳原子更新、watchdog 脚本（备份优先/重启上限）、
  SIGTERM/SIGINT 存档后停。
- soak 示例 + 故障注入测试。

未做 / 限制（不要假设有）：

- **ROCm 长跑验证**：显存监控、回滚、关机存档在真卡上的
  行为未测；CPU 数字不能外推。
- **checkpoint host 内存峰值**：流式写省掉了 3.5GB 序列化
  buffer，但 `state_dict()`/`moments()` 仍各复制一份权重/
  moments（nn/optim API），存档瞬间 host 内存仍有数 GB 级
  峰值。零拷贝存档需 nn/optim 提供借用式接口。
- **load 仍整文件读入内存**（3.5GB `Vec<u8>` + 解析复制）。
  流式 load 未做。
- **单写者假设**：同一 checkpoint 路径只许一个 Trainer 写；
  多进程同写会互相清 tmp/轮转。分布式 checkpoint 未做。
- **statvfs 看不见容器配额**：用 `free_space_override` 注入。
- **信号粒度是步边界**：一步+存档可能数分钟；无步内中断。
- **watchdog 备份是整文件复制**：3.5G×档数，备份窗口按
  实际带宽留足；增量/异地同步未做。
- **告警默认只打 stderr**：接 log 模块/推送由整合层完成
  （回调接口已预留）。
