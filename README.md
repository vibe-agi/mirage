# Mirage

> **专为多机 NVIDIA DGX Spark（GB10 / Blackwell `sm_121`）打造的原生 MoE 推理引擎、统一控制面与多租户 API 网关。**
>
> 全内存驻留 · 1M 超长上下文 · 原生 RDMA TP4 · 零依赖 Web 控制台 · 多用户 Token 用量与测速 · NVMe 磁盘寿命保护

---

## 核心特性一览

- **原生多机 MoE 推理引擎（4× DGX Spark 512 GiB 统一内存）**
  - **GLM-5.3-Flash（FP8 满血 & NVFP4 极速）**：统一原生引擎，支持 **`2×1M` 双槽百万上下文**、原生视觉塔、投机解码（DFlash2）、`coolidle` 空闲降耗（空闲 CPU `1,100% → 0.2%`，整机功耗 `11–17W`）、`M1 IDX_RING` 内存压缩（每槽省 `5.93 GiB`）、`B1` 分片 Prefill 加速、`F2` 长会话防驱逐。
  - **DeepSeek-V4.1-Flash**：TP4 原生引擎 + NVMe Engram 按行直读 + Overlay 热挂载 + DSpark H8 投机解码。
  - **原生 EXL3 超大模型引擎（GB10 `sm_121` 已验证）**：自研 C++20/CUDA `sm_121` Hadamard-128 + 16×16 循环网格解量化 kernel（GPU↔CPU 精度误差 `1.5e-8`，12/12 全过），为 1T+ 巨型模型在 4× Spark 全内存驻留铺路。
- **Mirage Studio 统一控制面（`miraged`，`:18980`）**
  - 零外部依赖（纯 Python 标准库 + 单 SQLite WAL，常驻内存仅 **~35 MiB**）；
  - 4 机全量实时监控：GPU 温度 / 主板温度 / SM 频率 / 温控墙 / CPU 利用率与频率 / 可用内存 / NVMe 剩余空间；
  - 原子级多机模型切换 + 故障自动回滚 + **Rule-H 内存准入红线**（防止 OOM）+ 断电/重启后自动恢复上次服务。
- **多租户流式 API 网关 & 专业级用量/测速看板（`:18970`）**
  - 一套网关同时兼容 **OpenAI / Codex**（`/v1/chat/completions`、`/v1/responses`）与 **Anthropic / Claude Code**（`/v1/messages`），跨所有模型统一生效；
  - Web 页面一键生成个人 `sk-mirage-...` Bearer Token（服务端仅存 SHA256，绝不落盘明文）；
  - 精确到每个用户、每个模型的 **Prompt / Cached（KV 命中率）/ Output Tokens、Decode tok/s（Avg/P50/P95）、Prefill tok/s、TTFT（P50/P95）、TPOT（ms/tok）、错误率与实时在途请求**。
- **NVMe 磁盘寿命保护**
  - 10 秒高频实时指标纯走 **6 小时内存环形缓冲（0 写盘）**，1m/5m 历史桶增量批量落盘；
  - Web 页面支持 **4 档写盘级别**（`ram_only` / `minimal` / `low` [默认] / `standard`），实测将监控写盘从 `~48 GB/天` 压降至 **`< 10 MB/天`**（降幅 **>4,800 倍**），并配套一键系统级 SSD 保护脚本。

---

## 整体架构

```mermaid
flowchart LR
    U1["Claude Code / Codex / OpenAI SDK\n(个人 sk-mirage-... Token)"] --> GW["Mirage API Gateway (:18970)\nSHA256 鉴权 · 流式 SSE 测速 · 按人记账"]
    OP["浏览器 / mirage-ctl"] --> UI["Mirage Studio 控制面 (:18980)\nOverview · Models · Usage · Jobs · Evolution · Ops"]
    GW --> DB[("SQLite WAL + RAM Ring\nNVMe 寿命保护 (<10MB/天)")]
    UI --> DB
    GW --> FE["Rank 0 推理前端 (:18971)\nOpenAI + Anthropic 协议"]
    FE --> TP4["4× DGX Spark RDMA TP4 引擎集群\nGLM-5.3 (FP8/NVFP4 2×1M) · DeepSeek V4.1 · EXL3"]
```

---

## 5 分钟极速部署（小白也能直接跑通）

> 详细图文排障教程见 [docs/QUICKSTART.md](docs/QUICKSTART.md)。

### 前置条件
- 1 / 2 / 4 台 Linux + NVIDIA GPU 节点（推荐 DGX Spark GB10，Ubuntu 24.04 + CUDA 13.0 + Docker + NVIDIA Container Toolkit）
- Python `>= 3.10`
- 控制机能免密 SSH 登录各节点（若尚未配置，执行 `ssh-copy-id <user>@<host>`）
- Hub 节点开启用户级后台常驻（确保重启自动拉起）：
  ```bash
  sudo loginctl enable-linger "$USER"
  ```

### 第 1 步：克隆仓库 & 运行交互式配置向导
```bash
git clone <你的仓库地址> mirage
cd mirage
./scripts/setup-cluster.sh
```
向导会自动引导你填写节点列表、SSH 用户名与端口，检查每台机器的 **SSH / Docker / GPU / Linger / 磁盘余量**，并生成本地私密文件 `runtime/experiments/deepseek_v41/tp4/ops/cluster.local.json`（已被 `.gitignore` 保护，绝不会被误提交）。

### 第 2 步：一键安装控制面 + 多租户网关 + 开机自恢复
```bash
./scripts/deploy.sh install
```
安装完成后，脚本会直接打印出你的 **Web 控制台地址（`:18980`）**、**OpenAI/Anthropic 网关地址（`:18970`）** 以及复制即用的客户端配置！

可选的一键加固：
```bash
# 安装 4 机 GPU 温控保护守护（防止长时间满载过热断电）
./scripts/deploy.sh governor

# 开启系统级 NVMe SSD 寿命保护（停用高写入系统服务 + journald 纯内存化）
./scripts/deploy.sh ssd-protect

# 一键健康检查与网关鉴权冒烟验证
./scripts/verify.sh http://<你的Hub-IP>:18980
```

### 第 3 步：30 秒接入 Claude Code / Codex 并查看个人用量与速度
1. 打开浏览器访问 **`http://<Hub-IP>:18980`** → 点击 **`Evolution Lab`** → 点击 **`Generate`** 生成一个个人 `sk-mirage-...` Token，填写用户名并点击 **`Register Tenant`**。
2. 在你的开发机终端配置环境变量：
   - **Claude Code**：
     ```bash
     export ANTHROPIC_BASE_URL="http://<Hub-IP>:18970"
     export ANTHROPIC_API_KEY="sk-mirage-<你的Token>"
     claude
     ```
   - **Codex / OpenAI SDK**：
     ```bash
     export OPENAI_BASE_URL="http://<Hub-IP>:18970/v1"
     export OPENAI_API_KEY="sk-mirage-<你的Token>"
     ```
3. 切到 Web 顶部的 **`Usage`** 页签（或在 Hub 上运行 `mirage-ctl usage`），即可实时看到每个人的 **Tokens 用量、KV 缓存命中率、Decode tok/s、Prefill tok/s、TTFT（P50/P95）与 TPOT（ms/tok）**！

---

## 常用运维命令（`mirage-ctl`）

```bash
mirage-ctl ps                          # 一眼看全集群：当前模型、4机温/频/功耗/CPU/内存/磁盘
mirage-ctl ls                          # 列出已安装模型与 Rule-H 内存余量
mirage-ctl use glm53-nvfp4-2x1m        # 一键切换推理模型（原子切换 + 故障自动回滚）
mirage-ctl use glm53-fp8               # 切回满血 FP8 2×1M
mirage-ctl usage --hours 24            # 查看近 24 小时按用户拆分的用量与速度排行
mirage-ctl usage --tenant alice        # 只看指定用户的明细
mirage-ctl exl3 plan --params-b 1100 --expert-bpw 2.75   # 测算 1T+ 模型能否装进 4×Spark
```

热更新控制面（仅重启 `miraged` ~1 秒，**零中断正在跑的推理服务**）：
```bash
./scripts/deploy.sh update
```

---

## 仓库目录结构（精简生产版）

```text
mirage/
├── scripts/                                      # 小白一键向导、部署、SSD 保护与验证脚本
│   ├── setup-cluster.sh                          # 交互式集群配置与环境预检向导
│   ├── deploy.sh                                 # 一键安装 / 热更新 / 温控 / SSD 保护 / CLI
│   └── verify.sh                                 # 一键部署后健康与鉴权冒烟验证
├── runtime/
│   ├── backends/glm53_flash/                     # GLM-5.3-Flash 原生 CUDA Kernels (FP8/NVFP4/M1/B1/coolidle/Vision)
│   ├── experiments/
│   │   ├── glm53_flash/engine/                   # GLM-5.3-Flash TP4 引擎、OpenAI+Anthropic 前端与容器脚本
│   │   ├── deepseek_v41/tp4/
│   │   │   ├── miraged/                          # 统一控制面 + 多租户流式网关 + Studio SPA + NVMe 保护
│   │   │   └── ops/                              # 集群配置模板 (cluster.example.json) 与 GPU 温控守护
│   │   └── exl3/                                 # 原生 GB10 sm_121 EXL3 CUDA/C++20 Kernel 与单测
│   └── modules/                                  # 共享 C++/CUDA 运行时与 RDMA 通信环 (rdma_idle_gate)
├── src/mirage/                                   # 模型打包、Rule-H 内存准入与权重审计工具
├── docs/                                         # 精简生产文档 (QUICKSTART / EXL3 / architecture / operations)
└── tests/                                        # 自动化测试套件（含脱敏防泄露门禁 test_sanitization.py）
```

---

## 离线开发与测试

无需 GPU 即可在本地完整验证控制面、多租户流式网关、EXL3 位级一致性和仓库脱敏门禁：

```bash
python3 -m pytest -v \
  tests/test_miraged.py \
  tests/test_gateway_usage.py \
  tests/test_exl3.py \
  tests/test_sanitization.py
```

### 安全与脱敏承诺
- 仓库内所有配置、脚本与测试均已彻底脱敏（无真实主机名、内网/Tailscale IP、私密用户名或 API Key）；
- `.gitignore` 默认拦截 `*.local.json`、`*.ours.json`、`production.conf`、`*.key`、`api-key`、`.env`；
- `tests/test_sanitization.py` 提供自动化防泄露检查，防止私密信息被误提交。
