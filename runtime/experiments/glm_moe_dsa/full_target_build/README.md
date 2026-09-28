# 官方 GLM-5.3 全量离线构建入口（F1）

这是实验私有的薄协调器，不是新编译器或在线 Runtime。仅复用现有 Adapter、两个 crash-safe
Builder、Package verifier、Binding、Activation 元数据检查及原子目录发布。既有 prefix3 入口不变。

唯一 CLI Target 为 `zai-org/GLM-5.3` 官方 FP8，revision
`187fb9fff6319062325ff825627ef6db084d9bc6`，`sm_121`，一 Session / 128 positions。
完整 Plan 仍为 v1：78 层、1,150 nodes、1,507 Resident views、75 routed domains / 19,200 Experts。
不会按某个 Prompt 的已知 Top-K 裁剪 Experts。

## 使用

Main 先冻结源码、完整官方 snapshot 和已批准的 128-position RoPE。下面的绝对路径是待替换项；
`--source` 应保留实际 Hugging Face snapshot 的模型/revision 目录身份。

```sh
PYTHONDONTWRITEBYTECODE=1 python3 runtime/experiments/glm_moe_dsa/full_target_build/coordinator.py \
  --source /absolute/models--zai-org--GLM-5.3/snapshots/187fb9fff6319062325ff825627ef6db084d9bc6 \
  --graph reports/glm53-753b-fp8-native-graph.json \
  --rope /absolute/approved-rope-128 \
  --stage /absolute/experiment/full-target-glm53-stage \
  --phase preflight --watchdog-seconds 600
```

`preflight` 不编译权重，只写新 stage 的 `model/plan.json` 与最后发布的 `preflight.json`。
它核真实 config、全 inventory/Router hash、全部 Resident recipes、每个 Expert 的六个源 tensor、
RoPE、实际 FD 身份、源 header/code SHA、完整域以及物理/磁盘/FD 预算。
**静态预检不是 F4 授权，也不代表真实 Plugin validate 或 CUDA create 通过。**

Main 完成当前计划的 F4 准入后，保持同一 source/graph/rope/stage 参数，依次运行：

| 阶段 | 额外参数 | 作用 |
|---|---|---|
| `resident` | `--authorize-build --watchdog-seconds 86400` | 现有 Resident Builder，逐 recipe durable checkpoint |
| `experts` | `--authorize-build --watchdog-seconds 86400` | 现有 Expert Builder，全部域，owner 沿用 `node-a`，逐 block checkpoint |
| `publish` | `--authorize-build --publish-to /absolute/experiment/full-target-glm53-accepted --watchdog-seconds 14400` | 完整校验 child 后写 root/Binding/Activation 元数据，最后同文件系统原子发布整个目录 |

`--authorize-build` 是 Main 的显式确认，不是可伪造的自动 CUDA 验收收据。正式结果仍需 Main
关联实际后端源码/二进制/验收。每次执行都重新闭合当前输入与旧 preflight，变化必须拒绝续用。

SIGINT、SIGKILL 或 watchdog 中止后，保留失败日志与 stage，重跑同一 `resident` / `experts` 阶段。
恢复由已有 Builder 核对 durable prefix，已 durable 的 recipe/block 不重新编译。若 preflight
本身在最后 receipt 前中断，应保留该未完成 stage 作诊断，选新 stage 重跑；本入口不删除旧数据。
默认 OS watchdog 为 86,400 秒，允许 1–604,800 秒；Main 仍必须保留实际 PID/argv/退出码或信号。

## 范围、预算与限制

- 冻结 Plan SHA：`f045aa815ddbaeaec2570ae59371eb140808f9738d0107f7a6cc8d4193ffd9d7`。
  实际 operand 合计 21,909,778,432B；4096-byte 逐 view 对齐后 Resident pack 为
  **21,910,478,848B**。Expert block 由实际 FP8 spec 的最终四 operand 布局推导，官方值
  38,043,648B，19,200 块合计 **730,438,041,600B**。
- 输入 activation scale 的 **w13=192B、w2=64B** 属 Plugin workspace，不与这里的权重 scale
  混淆。协调器不改 Plan workspace、不假定 split-K=1 或 workspace=0。
- 磁盘按 `statvfs` 实测可用量计算：已存 source/旧证据/已分配 stage 数据不再重复计入新增峰值。
  两 Builder 原地 rename partial pack，不要求第二份完整 pack。另留 2GiB 给有界
  journal/index/临时/reference 工作及至少整个文件系统的 15% 空闲、300 可用 inode。
  其他机器上的 source/reference 与额外并行任务仍须 Main 单独预算，本入口不探测远端磁盘。
- 静态运行已知规划量为 22,283,237,376B，另留 8GiB 给未实测的 CUDA/OS/分配器开销。
  这**不是完整 96GiB 证明或实际 activation**。离线 transform 还有独立保守内存 allowance；
  Main 在实际 build/create 时监控 RSS/UMA 和磁盘中止条件，不能把未知项默认视为零。
- 源 shard 每次仅重新 hash safetensors header 并核实际 FD stat；既有 inspector 另核真实 Router
  hash，Builder 对实际读取并编译的 tensor 记录 source SHA。没有预先全量 hash 730GB 源 payload。
- 新增读取复用共享 `BufferedPreadReader` 的非阻塞 open + 实开 FD regular-file 检查。
  但既有 inspector/Builder/Publisher 仍有按路径重新打开的调用。因此 source 必须在 Main 控制下
  **不可变**、stage 必须**单写者**；不声称能抵抗并发恶意 rename/FIFO 替换。stage/publish 路径及
  子树静态拒绝 symlink、traversal 和非普通文件。源码 SHA 是 Main 冻结实验的 provenance，
  不是另建一个 Python authenticated module loader。
- publish 校验包括完整模型域/所有 child、来源、Binding 和 Activation **元数据**。
  `native_execution`、`numerical_oracle`、`actual_activation`、`native_plugin_validation` 均为 false。
  不自动勾选 M4/M5/M6、完整 C4 或生成验收；不启动任何服务。

## 本地测试与尚未验证项

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests:runtime/experiments/glm_moe_dsa \
  python3 -m unittest full_target_build.test_coordinator -v
```

测试使用批准的私有 `PreparedBuild/run_phase` seam：tiny fixture 仍调用两个真实 Builder，
实际子进程 SIGINT/SIGKILL 后验证 durable prefix；真实 verifier/Binding/Activation 元数据与原子发布；
缺失/篡改/source 变化/旧目标/FIFO、磁盘预算及未授权 CLI 拒绝。fixture 不得进入正式 CLI，
所有 host 测试都不是 CUDA 或官方模型数值证据。

目前没有在本入口执行完整真实 source preflight、21.9GB Resident Build、730GB Expert Build、
真实 Plugin validate/create 或模型运行。这些由 Main review 后统一调度，不在本子任务中发生。
