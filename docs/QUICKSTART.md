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

---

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

# 在 Mirage Studio Web 页面 (Models) 或命令行一键启动：
mirage-ctl use glm53-fp8
```

---

## 5. 给团队成员发 API Key & 接入 Agent CLI

1. 打开 `http://<Hub-IP>:18980` → **`Evolution Lab`**；
2. 填入 `Tenant ID`（例如 `alice`）和显示名 → 点击 Token 栏右侧 **`Generate`**（自动生成并复制 `sk-mirage-...`）→ 点击 **`Register Tenant`**；
   > 注意：服务端只存 SHA256 哈希，不保存明文，请立即把复制的 Token 发给对应成员。
3. 成员本地配置：
   - **Claude Code**：
     ```bash
     export ANTHROPIC_BASE_URL="http://<Hub-IP>:18970"
     export ANTHROPIC_API_KEY="sk-mirage-..."
     ```
   - **Codex / OpenAI SDK / Curl**：
     ```bash
     export OPENAI_BASE_URL="http://<Hub-IP>:18970/v1"
     export OPENAI_API_KEY="sk-mirage-..."
     ```
4. 打开 Web 顶部 **`Usage`** 页面即可实时查看每人用量、KV 缓存命中率、Decode/Prefill 速度、TTFT（P50/P95）与 TPOT。

---

## 6. 常见问题排查（FAQ）

| 现象 | 排查与解决 |
| :--- | :--- |
| **Web 页面打不开** | 在 Hub 执行 `systemctl --user status miraged.service` 和 `journalctl --user -u miraged -n 50`。 |
| **网关返回 `HTTP 401`** | 检查客户端 Token 是否已在 `Evolution Lab` 注册，且状态为 `active`（注意是否复制漏了 `sk-mirage-` 前缀）。 |
| **网关返回 `HTTP 502`** | 检查后端活跃推理服务是否在线：`mirage-ctl ps`；若处于 stopped，点 Web 页面 `Activate` 或运行 `mirage-ctl use glm53-fp8`。 |
| **想进一步减少 SSD 写入** | 打开 Web **`Cluster Ops`** → **NVMe Endurance & Disk Write Level**，一键切换到 `minimal`（~1-2 MB/天）或 `ram_only`（空闲 0 写入）。 |
| **断电/重启后未自动恢复** | 确认 Hub 已开 Linger (`loginctl show-user $USER -p Linger`)，并检查 `/data/mirage/miraged/autorestore/autorestore.log`。 |
