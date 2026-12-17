# Mirage 快速部署与运维指南（新手全流程）

本指南面向首次接触 Mirage 集群的用户，按步骤复制命令即可从零完成 1~4 台 NVIDIA DGX Spark（或同等 CUDA 服务器）的部署、接入与日常运维。

---

## 1. 准备工作（每台节点 2 分钟）

在开始前，确保每台节点满足以下基础条件：

1. **Docker + NVIDIA GPU 可用**
   ```bash
   nvidia-smi
   docker run --rm --gpus all nvidia/cuda:13.0.1-base-ubuntu24.04 nvidia-smi
   ```
2. **SSH 免密登录打通**（在你的控制机执行一次）
   ```bash
   ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519   # 如已有密钥可跳过
   for h in node-0 node-1 node-2 node-3; do
     ssh-copy-id <你的用户名>@$h
   done
   ```
3. **开启 Hub 节点的 systemd Linger**（保障无人登录/断电重启后服务自动拉起）
   ```bash
   ssh <你的用户名>@<Hub节点> 'sudo loginctl enable-linger $USER'
   ```

---

## 2. 生成本地集群配置（不入库、绝不泄露）

运行交互式向导：
```bash
./scripts/setup-cluster.sh
```
按提示输入节点名/IP、SSH 用户名与工作目录，向导会自动检测所有节点的 SSH、Docker、GPU、Linger 和磁盘余量，并生成本地私密配置文件：
`runtime/experiments/deepseek_v41/tp4/ops/cluster.local.json`

> 如需手工微调，也可复制模板：
> `cp runtime/experiments/deepseek_v41/tp4/ops/cluster.example.json runtime/experiments/deepseek_v41/tp4/ops/cluster.local.json`

### 四机直连换线

保留每台机器的逻辑 rank 和对应权重分片。按实际接线为每条 RoCE 通道分配独立的 IPv4 /24 网段，核对两端的 LLDP 邻居和指定接口的双向连通性。同步修改 `machines[].ports`、`network.relays`、`network.serve_copy` 和原生 TP4 会话的路由与启动地址。

GLM 的 RDMA 通信和新版 `dgpp-serve` 的 `ring_roce` 根据网段识别邻居。NCCL 还需单独设置物理顺序。在已支持 `NCCL_SWITCHLESS_RING_ONLY` 的 NCCL 2.30.7 上应用 [环路顺序补丁](../runtime/experiments/deepseek_v41/ring/nccl-switchless-order.patch) 并重编译。四台的 NCCL 库目录应挂载到容器内的 `/opt/tp4-nccl/lib`，其中的 `ring.order` 内容须一致。例如物理环为 0 → 3 → 1 → 2 → 0 时，按 rank 0 较小的邻居优先，文件写入 `0 2 1 3`。文件缺省时沿用 NCCL 默认顺序。

验证时检查四个 rank 各有两个直连邻居、每个邻居两条轨道，并确认 NCCL 日志中的通道使用 `NET/IB`。换环可能改变浮点归约的加法顺序，需在真实模型上复核输出。

Ergo 使用四个 NCCL 通道。两个容器创建脚本会为 Ergo 设置 `NCCL_NET_MERGE_LEVEL=LOC`、`NCCL_IB_EXTENDED_IPV4_GIDS=1` 和 `NCCL_IB_PRESERVE_PCI_DOMAIN=1`。其中 `NCCL_IB_EXTENDED_IPV4_GIDS` 与 `NCCL_IB_PRESERVE_PCI_DOMAIN` 依赖本机集群的定制双 PCI 域 NCCL 2.30.7 构建（上游标准 NCCL 会安全忽略这两项，仅退回单 PCI 域路由）。可在冷 Prefill 前后对比各接口的 `/sys/class/infiniband/*/ports/1/counters/port_rcv_data`，确认每个节点接收侧两组 PCI 域的增量接近；仅看端口上线状态无法验证分流。

升级已有 Ergo 实例时，验证深度从 `[0,4,7]` 改为 `[1,4,7]` 会改变 NVMe 缓存标识。新安装使用自动标识。旧实例可保留原深度，或在确认模型权重、量化、位置编码、TP 布局和 KV 格式完全相同时，在本地配置的 `nvme_cache.reuse_binding` 指定原标识。显式绑定会跨重启保留，缺少旧索引时启动会失败。更换权重或缓存布局前应移除该字段。

### 四机预填充与解码调优

2026-12-17 的[正确性对照与复测方法](operations/inference-correctness.md)记录了各模型的参考路径和已知差异。DeepSeek 1214 模板现用 `prefill=exact` 和独立的 `dsv41-1214-unc-exact` 缓存目录。升级时保留旧目录，移除旧的 `reuse_binding`，不能把 `bounded` 快照当作 `exact` 快照使用。首次冷读可能明显变慢。Ergo 原版 NCCL 模板已回到普通解码，Ergo 定制版保留 DSpark。

下列参数写在四份本地集群配置的 `engine` 字段中。修改配置可能改变 NVMe 缓存标识，升级前检查原有索引与 KV 格式。

| 引擎 | 可选配置 | 四机实测范围 |
|---|---|---|
| Ergo 3.08 | 保持 `ergo_activation_gather=true`，设 `mtp_schedule_base_ms=45.0`、`mtp_schedule_row_ms=8.4` | 16,296 token 冷输入从 787 到 810 tok/s。短系统提示后追加文本，复用量从 12,288 增至 14,336，首字从 6.06 降到 3.34 秒。代码解码中位数 55.3 到 56.4 tok/s。 |
| DeepSeek V4.1 Flash 1214 | 保持 `mtp_depth=5`、`lookup_draft=true`，设 `lookup_tail=2`、`mtp_schedule_options=4` | 21,994 token 随机记录检索从 2,761 到 2,951 tok/s。复制解码中位数 139.6 到 157.1 tok/s，普通代码约 112 tok/s。额外的验证图会占用内存，本次每节点最低可用内存 12.4 GiB。 |

2026-12-15 使用独立容器、同一组权重和 1M 容量对照，关闭 NVMe 会话缓存以隔离生产历史。冷输入按未命中 token 数除以首字时间计算。解码取 3 次相同贪心任务的中位数。样例代表上述负载，硬件温度、输出内容及同一前缀的重复程度都会影响结果。

Ergo 在四机连续布局下按 8 KiB 分段传输非零激活。四机共同选择发送长度，任意一台超出原包容量时保留完整传输路径。系统提示较短、缓存有空槽时可为文档保留最后一个完整分块。DeepSeek 的 Engram 只对未命中的行批量读取，Linux 原生异步 I/O 不可用时退回逐行读取。普通请求仍由 5 行 DSpark 草稿驱动，只有历史匹配才能额外提供两行候选，全部由目标模型验证。

---

### 四机多轮实测（2026-12-16 至 17 日，正确性调整前）

通过网关发起贪心流式请求，关闭思考，在合成任务清单中检索指定编号。每行记录一组首次请求、原样重放和追加追问的客户端首个非空增量耗时。首次请求可能复用少量模板前缀。输入长度和分词器不同，数值仅供同配方复测。九个配方的三次检索均答对。

| 配方 | 输入 token | 首次（秒） | 重放（秒） | 追问（秒） |
|---|---:|---:|---:|---:|
| `dsv41-1214-uncensored` | 30,841 | 9.99 | 0.25 | 0.35 |
| `ergo-exl3-308` | 11,871 | 19.93 | 0.17 | 0.34 |
| `ergo-uncensored-308` | 11,874 | 14.70 | 0.16 | 0.35 |
| `glm53-fp8` | 10,199 | 7.70 | 0.06 | 0.37 |
| `glm53-nvfp4-2x1m` | 10,199 | 8.14 | 0.07 | 0.33 |
| `kimi-k31-v2` | 8,417 | 14.58 | 0.13 | 0.64 |
| `kimi-k31-jangt-tp4` | 2,807 | 24.12 | 0.21 | 2.31 |
| `kimi-k31-jangt-tensor` | 2,807 | 21.86 | 0.47 | 2.64 |
| `kimi-k31-jangt` | 2,279 | 43.99 | 0.56 | 2.96 |

另一组 DeepSeek `/v1/messages` 请求输入 225,054 token。首次命中为零，首字 95.93 秒。原样重放命中 225,024 token，首字 0.28 秒。前、中、后三处的检索值均正确，追加问题首字 0.37 秒。这是合成检索样本。另一个 24 行逐字复制样本在关闭思考时顺序颠倒，打开思考后与原文一致。

- DeepSeek 实验集群将 `engine.prefix_cache_gib` 从 10 调到 3.25（949 个快照槽位，本轮调整前观测峰值 612），保留 1M 总 KV 池、6 个请求槽和默认的 1,000 ms 解码间隔目标。切换前检查快照占用和 NVMe 绑定。高并发或多会话场景应按实际工作集选取快照容量。
- Ergo 原版与定制版均使用 `DGPP_ERGO_LAZY_KV=1`。该选项只推迟尾部 KV 分配，长上下文用满后仍需完整内存预算。
- GLM 在 `glm_front.args` 中可选 `--prefill-duty 0.5`，使长输入分块与已有请求解码交替推进。约 9K 输入的双请求对照中，最长流式停顿从约 8 秒降到 3.8 秒，新请求首字增加 0.20–0.28 秒。默认保留 1.0。
- Kimi V2 保留最后一个完整预填充分块的备用检查点。5,394 token 样本只改末句时，命中量从 0 增至 4,096，首字从 9.46 秒降到 2.59 秒。

## 3. 一键部署控制面、多租户网关与温控

```bash
# 1) 部署 Mirage Studio (:18980) + 多租户 API 网关 (:18970) + 开机自恢复 + mirage-ctl CLI
./scripts/deploy.sh install

# 2) （推荐）在所有节点安装 GPU 温控墙，防止 1M 上下文满载过热断电
./scripts/deploy.sh governor

# 3) （推荐）开启系统级 NVMe SSD 寿命保护（停 dgx-dashboard + 日志纯内存化）
./scripts/deploy.sh ssd-protect

# 4) 验证一切正常
./scripts/verify.sh http://<Hub-IP>:18980
```

---

## 4. 部署推理模型容器（以 GLM-5.3-Flash 2×1M 为例）

如果你已经在节点上准备好 GLM-5.3-Flash 权重分片与推理镜像，可使用脱敏后的通用服务脚本创建 4 机推理容器：

```bash
cd runtime/experiments/glm53_flash/engine

# 生成后端共享内部密钥（仅存 Rank 0，权限 600）
ssh <user>@<node-0> 'mkdir -p ~/glm-native && openssl rand -hex 32 > ~/glm-native/api-key && chmod 600 ~/glm-native/api-key'

# 创建满血 FP8 2×1M 容器栈（开启 coolidle + M1 + B1）
SSH_USER=<user> HOSTS="node-0 node-1 node-2 node-3" \
  CTX=1048576 REL=/home/<user>/glm-native/release-fp8-b1 \
  IDX_EXACT_PREFILL=1 IDX_EXACT_DECODE=1 PREFILL_TAIL=last CMD_TOKENS=4096 \
  MHC_CHUNK=1 GEMM_CHUNK=1 GATHER_BULK=1 MOE_QSHARE=1 \
  IDLE_PARK=1 IDLE_NAP_US=100 IDLE_FOLLOW_WAIT=nap \
  IDX_OWNER=1 MHC_TREE=1 IDX_RING=1 \
  bash glm_service.sh create fp8

# 在 Mirage Studio 网页（模型 / 总览快速切换）或命令行一键启动：
mirage-ctl use glm53-fp8
```

---

## 5. 给团队成员发 API Key & 接入 Agent CLI

1. 打开 `http://<Hub-IP>:18980` → **`用量与密钥`** → **`API 密钥与租户`**；
2. 填入租户 ID（例如 `alice`）和显示名 → 点击 **`生成密钥`**（自动生成并复制 `sk-mirage-...`）→ 点击 **`创建租户`**；
   > 注意：服务端只存 SHA-256 哈希，不保存明文，请立即把复制的 Token 发给对应成员。
3. 成员本地配置（建议填写官方母体别名，后续在网页切换底层版本无需改客户端）：
   - **Claude Code**：
     ```bash
     export ANTHROPIC_BASE_URL="http://<Hub-IP>:18970"
     export ANTHROPIC_AUTH_TOKEN="sk-mirage-..."
     export ANTHROPIC_MODEL="glm-5.3-flash"   # 或 ergo / deepseek-v4.1-flash / kimi-k3.1-pro
     ```
   - **Codex / OpenAI SDK / Curl**：
     ```bash
     export OPENAI_BASE_URL="http://<Hub-IP>:18970/v1"
     export OPENAI_API_KEY="sk-mirage-..."
     ```
4. 打开 Web 顶部 **`用量与密钥`** 页面即可实时查看每人用量、KV 缓存命中率、Decode/Prefill 速度、TTFT（P50/P95）与 TPOT。

---

## 6. 常见问题排查（FAQ）

| 现象 | 排查与解决 |
| :--- | :--- |
| **Web 页面打不开** | 在 Hub 执行 `systemctl --user status miraged.service` 和 `journalctl --user -u miraged -n 50`。 |
| **网关返回 `HTTP 401`** | 检查客户端 Token 是否已在 **`用量与密钥`** → **`API 密钥与租户`** 注册，且状态为启用（注意是否漏掉 `sk-mirage-` 前缀）。 |
| **网关返回 `HTTP 502`** | 检查后端活跃推理服务是否在线：`mirage-ctl ps`；若处于停止状态，在总览 **`快速切换`** 或 **`模型`** 页点击 **`切换上线`**，或运行 `mirage-ctl use glm53-fp8`。 |
| **想进一步减少 SSD 写入** | 打开 Web **`运维`** → **NVMe 写入策略**，一键切换到 `极简`（`minimal`）或 `仅内存`（`ram_only`）。 |
| **断电/重启后未自动恢复** | 确认 Hub 已开 Linger (`loginctl show-user $USER -p Linger`)，并检查 `/data/mirage/miraged/autorestore/autorestore.log`。 |
