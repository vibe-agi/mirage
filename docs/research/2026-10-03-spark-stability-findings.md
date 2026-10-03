# DGX Spark 稳定性调查记录（2026-10-03）

状态：调查中，失联根因尚未确定。本文记录观测和下一次实验需要区分的变量，不代表修复完成或长期稳定性通过。

## 现场与运行条件

- 两台主机：`spark-2a59`（Head/rank 0）与 `spark-33bb`（Worker/rank 1）；TP2 推理依赖两台同时工作。
- 用户确认 16:53 的失联没有人为操作，现场重启时机器烫手。随后说明：家庭环境，一台置于有风扇的机箱内，另一台在外面，目前摸起来温度可以。
- 尚未确认机箱内是哪台、室温及两台电源适配器情况。外壳触感和机箱有风扇不能替代进风温度、机器实际出风与持续负载遥测。
- 当前生产为旧 `int12` 后端及 W7 前端；已审查的本地 `main` 为 `937180ef08c5f6323968c890af488ca6cdfdd286`，尚未部署。客户端窗口仍为 131,072。新需求为每会话目标 1,048,576、最低 524,288，不能把现状当作新需求已完成。

## 已有故障证据

| 时间（新加坡） | 观测 | 能支持的结论 |
| --- | --- | --- |
| 09:25 附近 | Head 曾出现 SBSA watchdog panic；用户否认手动重启 | 存在主机级故障，不能只查 HTTP 服务 |
| 09:59 附近 | Worker 在 int13、speculation 关闭的约 195K 测试中失联，需现场重启 | 此次长上下文验收失败；不能据此单独认定 int13 或 1M 是根因 |
| 16:53:43 | int12 连续测试最后一个 Worker 温度样本为 88°C | 故障前处于高温；温度读数本身不是热关机证明 |
| 16:53:44 | Worker 各远程通道失联，Head 两条物理链路同时 down；约 32K 请求随后失败 | 故障也出现在 int12 和较短上下文；不是仅靠禁用 int13 或 1M 就能排除的问题 |
| 16:54:47 | Head 的 `/healthz` 最后仍返回 HTTP 200、busy | 健康检查存在约一分钟的故障可见性缺口 |
| 16:58:16 / 17:02:32 | Worker 新启动；旧 int12 服务恢复 | 从断链到服务恢复约 8 分 48 秒，包含人工重启 |

该连续测试原计划 30 分钟，实际约 1,624 秒终止：143 次请求成功，1 次失败，稳定性结论为 **FAIL**。成功率和短请求恢复检查不能替代完整持续运行验收。

Worker 在该轮负载下的 SM 频率最低 2,197 MHz、中位数 2,398 MHz；软件热限频累计约 10.26 秒、硬件热限频约 2.23 秒。这些计数可能重叠，不能相加作为总限频时间。Head 对应热限频计数为零。至少已观察到 Worker 负载下降频，不能称“重启后没有降频”。

故障前采样中两台 `MemAvailable` 未跌破 8 GiB；Head 约下降 0.54 GiB。采样没有证明 OOM，也没有排除采样间瞬态压力或泄漏。前次启动日志末尾没有保存对应 panic、Xid、OOM 或正常关机轨迹，pstore 为空；这限制了根因归因。

## 18:24 只读检查

两台 SSH 正常，Head 健康接口为 `ok`、空闲；Worker 启动 ID 与 16:58 的现场重启一致，没有发现再次重启。空闲 GPU 温度约 47°C、SM 约 2,405 MHz。此处只证明检查时的空闲状态，不是持续负载通过。

18:46:53 再次只读检查：两台均 48°C、GPU utilization 0%、SM 2,405 MHz，当前启动周期的热限频计数均为零，boot ID 均未变化。Head `/healthz` 为 200/ok、空闲，自恢复后统计仍只有一个请求。本轮没有追加模型负载，因此不能用这段空闲时间算作负载稳定性通过。快照为证据目录的 `post-design-host-check.json`。

19:29编制实施计划时再次只读核对，两台仍48°C/空闲、boot ID未变化；生产前端env中的`MIRAGE_BACKEND_STALL_S`实际为600秒（源码默认值为0，不能混为现网设置）。两个推理容器restart policy均为no、cgroup_parent为空，不能假定停止Docker启动进程即可停止容器。证据为同目录`plan-preflight-hosts.json`与`plan-current-service-settings.json`。

两台存在同一自定义开机服务 `/etc/systemd/system/mirage-gpu-clock.service`，执行：

```text
/usr/bin/nvidia-smi -lgc 2418,2418
```

因此“频率高”部分来自持久化锁频。锁频是需要控制的实验变量；没有证据证明它导致了主机失联。本轮未停用该服务、未解锁频率或改变功耗限制。

其他观测：

- ACPI 温区约 48–52°C，所暴露的 critical trip 为 104.8°C；这是 ACPI 温区阈值，不能当作 GPU 的安全温度。
- 网卡 ASIC 约 51–54°C，NVMe 约 46–47°C，采样时 NVMe 温度告警为零。
- 系统没有暴露可用的风扇转速，`nvidia-smi` 的风扇值为 N/A；不能据此断言风扇正常或异常。
- 两台 NVMe PM QoS 为 0。该运行时设置曾在重启后恢复默认值，需要在今后的版本化启动配置中明确管理。
- 两台均为 DGX OS 7.5.0、内核 `6.17.0-1029-nvidia`、驱动 `580.173.02`；DMI BIOS 字符串 `5.36_0ACUM018`，日期 `08/06/2025`。DMI 字符串与 NVIDIA 表中 UEFI 版本的编号体系不同，不能直接据日期或字符串判断需要升级。
- 最近内核日志未出现新的明确故障证据。两台都有的固件更新器 AppArmor 拒绝不能直接归因为本次失联。

## 官方资料核对

NVIDIA 给出的 DGX Spark 理想环境温度为 5–30°C，并要求使用随附的 240W 电源以获得正常性能；适配器不合适可能导致降速或异常关机。这是排查室温和电源的依据，不是对当前故障的诊断。[硬件说明](https://docs.nvidia.com/dgx/dgx-spark/hardware.html#power-and-thermal-management)、[已知问题](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html#use-the-supplied-power-adapter-for-optimal-performance)。

发布说明列出 DGX OS 7.5.0 和 6.17 内核，与当前大版本相符；说明中的版本表有机型适用范围。不能据此声称当前所有固件均为最新，也不能把升级作为已经证实的修复。[发布说明](https://docs.nvidia.com/dgx/dgx-spark/release-notes.html#current-software-versions)。

NVIDIA 有用于硬件健康检查和返修前检查的 Field Diagnostics；当前说明涉及额外安装、重启及 Secure Boot 操作。本轮仅阅读说明，没有安装、运行或更改固件设置。[官方支持与诊断](https://docs.nvidia.com/dgx/dgx-spark/support.html#field-diagnostic-software)。

## 后续实验的判别目标

1. **环境与供电**：记录室温、摆放、进出风及电源身份。若调整摆放，先作为一个独立条件记录，不能同时改频率、缓存和软件后把结果归因给其中一项。
2. **锁频影响**：在小负载、双机独立遥测和自动停止条件具备后，对相同旧版本、相同工作负载比较现有锁频与驱动自动频率。只能证明该工作负载下的差异；短测通过不等于主机问题根治。
3. **软件/硬件故障边界**：同时记录主机心跳、boot ID、网卡链路、进程退出、CUDA/NCCL 错误、内存和限频原因。进程故障、驱动故障、整机掉电/挂死分别归类；保留原始日志，不用重启成功替代诊断。

下一轮先建立真实 readiness 和有界恢复，再恢复受监护负载。不得通过关闭硬件 watchdog、温控或内存保护来让验收表面通过。新 main、512K/1M 和并发的硬件验收需要在此基础上分阶段进行。

## 原始证据位置

- 既有性能、稳定性、可用性报告：`/home/developer/.cache/mirage-ops/performance-v41-20261003/PERFORMANCE_REPORT.md`。
- 故障与遥测：同目录的 `incident-1653.json`、`telemetry-spark-*.jsonl`、`soak-reconstructed.json`、`service-after.log`。
- 本轮只读采集：`/home/developer/.cache/mirage-ops/capacity-design-20261003/spark-*-platform.json`，采集程序 `collect_platform.py`。
- 官方网页快照：同目录 `nvidia-hardware.*`、`nvidia-known-issues.*`、`nvidia-release-notes.*`、`nvidia-support.*`。浏览工具不可用，使用只读 HTTPS 获取官方页面；未向外部提交诊断数据。
