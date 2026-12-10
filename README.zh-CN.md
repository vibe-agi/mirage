# Mirage

> [English](README.md) | [简体中文](README.zh-CN.md)

**专为多机 NVIDIA DGX Spark（GB10 / Blackwell `sm_121`，512 GiB 统一内存）打造的高效私有 MoE 推理引擎、多租户 OpenAI/Anthropic 网关、零依赖统一控制面与无损自进化运行时。**

1.1T 全内存驻留 · 1M 超长上下文 · 无交换机环形 RDMA/NCCL TP4 · 原生 EXL3（`sm_121`） · 无损自进化（M1–M4 / S1–S4） · 多租户用量与省钱账本 · `< 10 MB/天` NVMe 寿命保护

---

## 三条核心工程铁律

Mirage 的每一项优化均在离线单测与 4× DGX Spark 真机上严格遵守以下三条红线：

1. **绝不降智（Zero Intelligence Degradation）**：推理与自进化全程保持目标模型主权重 **100% 冻结**；所有投机草稿 token（DSpark / DFlash2 / 后缀记忆 / M3 适配器）均由冻结目标模型严格校验。Usage-Aware 混合精度 EXL3 将高频热专家从 `3 → 4 bpw` 升精，仅对极冷长尾专家（`< 5%` 流量）降位宽压缩，**0 专家硬裁剪**。
2. **只提速不降速（`>= 1.00×`）**：任何省内存或自进化机制若导致 Decode 或 Prefill 掉速均不予上线。在 4× GB10 已可全内存驻留的场景下（Ergo 1.1T 单层 Decode 仅 `0.57–1.45 ms`），默认禁用会引起掉速的 NVMe 专家换页，优先采用常驻混合精度 EXL3 与零显存自适应投机。
3. **压降内存与保护硬件寿命**：通过 `M1 IDX_RING`、FP8 1M KV 与 S3.2 混合精度 EXL3 系统性释放内存余量；支持维护重启自动保留 NVMe KV 缓存、闭环 GPU 温控守护（主板 `<= 89°C`），以及纯内存环形监控缓冲将 SSD 日写盘从 `~48 GB/天` 压降至 **`< 10 MB/天`**。

---

## 支持模型与真机实测数据

以下所有数据均实测自 **4× NVIDIA DGX Spark（GB10，单机 128 GiB 统一内存，集群 512 GiB，200 GbE RDMA）** 或离线单测/CUDA 验证：

| 模型（客户端母体别名） | 推理引擎与量化配方 | 单卡显存占用 | 上下文与并发 | 真机实测性能与核心特性 |
| :--- | :--- | :---: | :---: | :--- |
| **Amazon Ergo 1.1T**（`ergo`） | Mirage 定制 `dgpp-serve` 0.3.4（Switchless-Ring NCCL）· EXL3 `3.08 bpw` + 39 层 6-bit 无重量化拼接（`ergo-uncensored-308`）或原版（`ergo-exl3-308`） | `102.55 GiB` 权重 · `8.6 GiB` FP8 KV · `0.54 GiB` DSpark 4-bit | **1M ctx**（`1,048,576`）· 2 并发（S3.2 混合精度可扩至 `6–8` 并发） | **39.2 s** 驻留缓存热启动 · **`44.2 tok/s`** C1 贪心解码（`4.20 tok/pass`）· **`41.9 tok/s`** C2 聚合吞吐（JSON + 中文混跑）· **S4.3-A** 零显存自适应投机（在线 Platt 校准 + 按并发分桶 `lambda` + MoE 次线性行开销）· **M3** 零显存 DSpark 适配器热切（真机 **`30.3 µs`**，100% Bit-Exact）· **M2** 跨会话后缀记忆 · **NVMe KV 持久化** · 支持 **512 个工具**（适配 Claude Code MCP）· **S3.1/S3.2** 63×256 MoE 路由遥测与 `2/3/4/5/6/8-bit` 每专家混合精度（`2.70 bpw` 单卡净省 **`11.97 GiB`**） |
| **GLM-5.3-Flash**（`glm-5.3-flash`） | Mirage 原生 TP4 CUDA 引擎（`runtime/backends/glm53_flash`）· ModelOpt **FP8**（`glm53-fp8`）与 **NVFP4**（`glm53-nvfp4-2x1m`） | `72.0 GiB`（FP8）· `44.0 GiB`（NVFP4）· `1.8 GiB` DFlash2 | **`2×1M` 双槽**（每槽 `12.57 GiB` KV） | 线上 FP8 解码 **`46.1–72.8 tok/s`**（Top-1 一致率对比 sglang：FP8 `98.9%` / NVFP4 `97.6%`）· **Grouped-MoE Prefill 加速 `3.02×`**（7K prompt `137 → 415 tok/s`，HTTP 实测 TTFT `45.10s → 19.06s`）· **M1 `IDX_RING`** 每槽每卡位级无损省 **`5.93 GiB`** · **`coolidle`** 空闲降耗（CPU `1,100% → 0.2%`，整机 `11–17 W`）· 原生视觉塔 · 温控守护稳压主板 `<= 89°C` |
| **DeepSeek-V4.1-Flash**（`deepseek-v4.1-flash`） | **原生 TP4**（`deepseek-v41-1017`，原生 MXFP4 + `197 GiB` NVMe Engram + DSpark H8 + Rust 前端）**或** **`dgpp-serve` EXL3 `3.5 bpw`**（`dsv41-exl3-35`） | `69.5 GiB`（EXL3 3.5）· `24 GiB` BF16 KV | **1M ctx** · 最高 **16 并发**（EXL3） | 原生 TP4（1/2/4/8 台 Spark `13/13` 字节级一致）：4 机中位 **`65.6 tok/s`** / 代码 **`76.2 tok/s`**（2 机 NVMe 换页 `5.6 tok/s`，1 机 `2.75 tok/s`）· EXL3 `3.5 bpw`：内置 DSpark H5 + `lookup_draft` + `/data/dgpp-nvme-cache/dsv41` + S4.3-A 调度 |
| **原生 EXL3 Kernel（`sm_121`）** | 独立 C++20 / Blackwell CUDA（`runtime/experiments/exl3`） | `1.0–8.0 bpw` | — | ExLlamaV3 `16×16` Circular Trellis + `fwht128` + `mul1`/`mcg`/`3inst` 码本 · GB10 CUDA 实测 **`12/12`** 全过（相对 CPU 最大误差 `1.49e-8 .. 1.86e-8`） |

---

## 真实生产实战数据

以下为 4× NVIDIA DGX Spark（GB10）生产集群上 `miraged` 真实记录的日常多轮 **Claude Code** 长上下文编码流量汇总（累计 **`849` 次请求**、**`201.86M` 总 Tokens**、**平均单次上下文约 `~237K` Tokens**）：

| 线上生产配方 | 真实请求 / 总 Tokens | 平均上下文 | KV 缓存命中率 | TTFT（`P50`） | Decode `tok/s`（`P50 / P95 / 均值`） | TPOT（`P50`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **全模型汇总** | `849` / **`201.86M`** | `~237K` | **`98.82%`**（命中 `198.97M`） | **`1.93 s`** | **`53.0 / 71.1 / 72.0`** | `18.85 ms` |
| **GLM-5.3-Flash FP8（`2×1M`）** | `627` / `175.27M` | `~279K` | **`99.12%`** | **`2.00 s`** | **`54.3 / 69.6 / 84.0`** | `18.42 ms` |
| **GLM-5.3-Flash NVFP4（`2×1M`）** | `61` / `10.49M` | `~172K` | **`96.15%`** | **`1.45 s`** | **`63.6 / 85.4 / 66.5`** | `15.73 ms` |
| **Ergo 1.1T EXL3 `3.08 bpw`（`1M`）** | `144` / `16.10M` | `~111K` | **`97.28%`** | **`2.16 s`** | **`16.0 / 43.6 / 21.7`** *（短 ctx C1 `44.2`，C2 聚合 `41.9`）* | `62.45 ms` |

- **KV 缓存复用与维护重启连续性**：实测 `98.82%` 缓存命中率直接免去近 `1.99 亿` Token 重复计算（仅 KV 缓存复用即省 `$37.08`；该窗口内等效 Claude Sonnet `$29.66` / Claude Opus `$59.32`）。Ergo 1.1T 维护重启借助驻留缓存仅需 **`39.2 s`**（CUDA Graph 捕获 `1.26 s`），NVMe KV 实测 **`10/10` 条（`1.77 GiB`）自动继承**。
- **零显存热切与多机位级一致**：M3 租户级 DSpark 适配器真机热切耗时 **`30.3 µs`**（Arm A/B 100% Bit-Exact）；DeepSeek-V4.1-Flash 原生 TP4 在 1/2/4/8 台 Spark 实测 **`13/13` 字节级一致**（4 机中位 `65.6 tok/s` / 代码 `76.2 tok/s`，`44/44` 组 Claude CLI 会话完全一致）。
- **极限热稳定性、低功耗与 SSD 寿命**：连续 `22.6` 分钟不间断 `97K`-token 压测，闭环温控稳压主板 **`<= 89°C`** 且 **0 次过热关机**（仅 `-6%` 频率让步）；`coolidle` 将空闲 CPU 从 **`1,100%` 压至 `0.2%`**（整机 `11–17 W`）；`miraged`（`low` 写盘档）常驻约 **`38–40 MiB`**，内存缓冲 `25,480` 条 10 秒实时点（原始 `t0` 写盘 `0` 行，进程累计写入仅 `5.65 MB`，较未保护前 `~48 GB/天` 降幅超 4,800 倍）。

---

## 整体架构

```mermaid
flowchart TB
    CLI["Claude Code / Codex / OpenAI & Anthropic SDK\n(客户端固定母体别名：ergo · glm-5.3-flash · deepseek-v4.1-flash)"]
    OP["浏览器 / mirage-ctl\n(Mirage Studio Web 控制台)"]

    subgraph HUB["Hub 节点 — miraged 控制面（~35 MiB 内存，纯 Python 标准库）"]
        GW["多租户流式 API 网关 (:18970)\nSHA-256 鉴权 · OpenAI & Anthropic 透明互转\n前缀 KV 键锚定 · 计费折算与 TTFT/TPOT 测速"]
        STUDIO["Mirage Studio 控制台 (:18980)\n总览 · 模型 · 用量与密钥 · 任务 · 自进化 · 运维"]
        EVO["自进化与混合精度重打包引擎\nM1 TraceVault · KV-Safe 经验库 · 轨迹级 RSI\nM3/M4 配对回放 · S3.1 路由遥测 · S3.2 EXL3 重打包"]
        DB[("SQLite WAL + 6h 内存环\nNVMe 寿命保护 (<10 MB/天)")]
    end

    subgraph CLUSTER["4× NVIDIA DGX Spark GB10 集群（512 GiB 统一内存 · 200GbE RDMA/NCCL）"]
        R0["Rank 0 推理前端 (:18971)\nOpenAI + Anthropic + 内部自进化/遥测接口"]
        DGPP["dgpp-serve 0.3.4（Switchless-Ring NCCL）\nErgo 1.1T（3.08bpw / 混合精度）· DeepSeek-V4.1 EXL3\nS2 前缀共享与 NVMe KV · M2 后缀记忆 · M3 热切 · S4.3-A"]
        NATIVE["Mirage 原生 TP4 引擎\nGLM-5.3-Flash（FP8/NVFP4 2×1M + DFlash2 + coolidle）\nDeepSeek-V4.1-Flash（MXFP4 + Engram + Rust 前端）"]
    end

    CLI --> GW
    OP --> STUDIO
    GW --> DB
    STUDIO --> DB
    EVO --> DB
    GW --> R0
    EVO -.->|"零显存热切 / 路由遥测采集"| R0
    R0 --> DGPP
    R0 --> NATIVE
```

---

## 核心子系统

### 1. Mirage Studio 统一控制面（`:18980`）与多租户网关（`:18970`）
- **零外部依赖、极低内存**：纯 Python 标准库（`>= 3.9`）+ 单 SQLite WAL，以 `systemd --user` 托管并硬限 `MemoryMax=300M`（常驻仅约 35 MiB）。
- **母体模型别名路由**：Claude Code / Codex 等客户端只需固定填写官方基础模型名（`ergo`、`glm-5.3-flash`、`deepseek-v4.1-flash`），底层量化版本与模型切换全部在 Studio 网页完成（4 机原子切换 + 内存准入校验 + 故障自动回滚）。
- **OpenAI + Anthropic 双协议全兼容**：统一对外提供 `/v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/v1/models` 以及 Anthropic `/v1/messages`、`/v1/messages/count_tokens`，对仅支持 OpenAI 的后端自动完成流式、思考块与工具调用的透明互转（`anthropic_compat.py`）。
- **多用户用量、测速与省钱账本**：个人 `sk-mirage-...` Token 仅存 SHA-256 摘要，精准统计按用户/按模型的 Prompt / KV 缓存命中率 / Output Tokens、Decode `tok/s`（均/P50/P95）、Prefill `tok/s`、TTFT、TPOT 及按官网定价折算的等效 API 节省金额（`pricing.py`）。
- **NVMe 寿命保护与一键 KV 维护重启**：10 秒级高频监控走 6 小时内存环（0 写盘），提供 4 档写盘控制（默认 `low`，日写入 `< 10 MB/天`）；控制台一键执行“保留上下文重启”，重启后自动继承热 KV 缓存、免重算长 Prefill。

### 2. 全栈无损自进化与推理加速体系（M1–M4 + S1–S4）

| 层级 | 核心能力 | 主模型权重 | 新增显存 | 核心保障 |
| :--- | :--- | :---: | :---: | :--- |
| **M1** | 脱敏 `TraceVault` 轨迹采集 + KV 安全租户经验库（`session_playbook_pins`） | 冻结 | `0 B` | 会话首轮锁定版本，0% KV 缓存失效；租户隔离（`off`/`isolated`/`shared`） |
| **M2** | `dgpp-serve` 跨会话、按租户隔离的持久化后缀记忆（`<= 8` 租户、`<= 131K` tok/租户） | 冻结 | `0 B` | 100% 目标模型校验位级一致；TP4 日志锁步同步 |
| **M3 / M4** | 零显存租户级 DSpark 运行时适配器（`M3DA` v1、`< 0.2 ms` 热切、C++20 离线 Draft-OPD 训练器）+ 真实配对回放门禁与自动回滚 | 冻结 | `0 B` | 0 CUDA Graph 重捕获；真机实测 `30.3 µs` 热切，Arm A/B 输出完全一致 |
| **S2** | 网关自动锚定系统提示 + 工具头 `prompt_cache_key` + `dgpp-serve` 子代理冷头合并与 NVMe 恢复优先唤醒 | 冻结 | `0 B` | 不改动任何提示词 token，大幅压降并发与子代理冷启动 Prefill |
| **S3.1 / S3.2** | 零开销 63×256 MoE 路由遥测 + 收敛/漂移门禁 + `O(4 MiB)` 流式混合精度 EXL3 重打包与四元组校验（`exl3_repack.py`）+ `2/3/4/5/6/8-bit` 混合算子 | 重打包（`4/3/2 bpw`） | **净省 `11.97 GiB/卡`** | 热 Top-20% 专家升至 `4 bpw`，0 专家删除，均匀包 `resident_image_key` 字节兼容 |
| **S4.1 / S4.2** | 多轮因果轨迹复盘 `TrajectoryRSIEngine`（中英纠偏提取、极性冲突检测、Dream-RSI 留出回放门禁）+ 空闲自动 RSI 与 30 天过期规则清理 | 冻结 | `0 B` | 会话锁版本无痛上线，空库零无效轮询 |
| **S4.3-A** | 在线条件 Platt 置信度校准 + 按并发分桶 `lambda` EWMA + MoE 专家重叠次线性行开销 + 可选 DSpark `markov_select` 帧内早停 | 冻结 | `0 B` *（核心 3 项）* | TP4 确定性 IEEE-754 双精度计算，100% Bit-Exact，全部参数默认关闭按需启用 |

---

## 5 分钟极速部署

> 完整图文与排障手册见 [docs/QUICKSTART.md](docs/QUICKSTART.md)。

### 前置条件
- 1 / 2 / 4 台 Linux + NVIDIA GPU 节点（推荐 DGX Spark GB10，Ubuntu 24.04 + CUDA 13.0 + Docker + NVIDIA Container Toolkit）
- Python `>= 3.9`
- 控制机/Hub 已配置到各节点的免密 SSH（`ssh-copy-id <user>@<host>`）
- Hub 节点开启用户级常驻（确保重启后自动拉起）：
  ```bash
  sudo loginctl enable-linger "$USER"
  ```

### 第 1 步：配置集群与环境预检
```bash
git clone <你的仓库地址> mirage
cd mirage
./scripts/setup-cluster.sh
```
向导会自动检查各节点 SSH / Docker / GPU / Linger / 磁盘余量，并生成被 `.gitignore` 保护的本地文件 `runtime/experiments/deepseek_v41/tp4/ops/cluster.local.json`。

### 第 2 步：一键安装控制面、网关与加固组件
```bash
./scripts/deploy.sh install           # 安装 miraged (:18980)、多租户网关 (:18970) 与开机自恢复
./scripts/deploy.sh governor          # 可选：4 机 GPU 闭环温控守护（主板 <= 89°C）
./scripts/deploy.sh ssd-protect       # 可选：系统级 NVMe 寿命保护
./scripts/verify.sh http://<Hub-IP>:18980
```

### 第 3 步：30 秒接入 Claude Code / Codex
1. 浏览器访问 **`http://<Hub-IP>:18980`** → **`用量与密钥`** → **`API 密钥与租户`** → 生成个人 `sk-mirage-...` Token。
2. 客户端终端配置环境变量（直接填母体别名，后续在网页切底层量化版本无需改客户端）：
   - **Claude Code**：
     ```bash
     export ANTHROPIC_BASE_URL="http://<Hub-IP>:18970"
     export ANTHROPIC_AUTH_TOKEN="sk-mirage-<你的Token>"
     export ANTHROPIC_MODEL="ergo"   # 或 glm-5.3-flash / deepseek-v4.1-flash
     claude
     ```
   - **Codex / OpenAI SDK**：
     ```bash
     export OPENAI_BASE_URL="http://<Hub-IP>:18970/v1"
     export OPENAI_API_KEY="sk-mirage-<你的Token>"
     ```

### 常用运维命令（`mirage-ctl`）
```bash
mirage-ctl ps                                       # 一眼看全集群：当前模型、4 机温度/频率/内存/NVMe
mirage-ctl ls                                       # 查看已安装模型与单卡内存准入余量
mirage-ctl use ergo-uncensored-308                  # 4 机原子切换模型（含失败自动回滚）
mirage-ctl usage --hours 24                         # 查看近 24h 按用户拆分的用量、速度与省钱统计
mirage-ctl exl3 plan --params-b 1100 --expert-bpw 2.75
./scripts/deploy.sh update                          # 热更新 miraged（~2 秒，0 秒中断 GPU 推理）
```

---

## 仓库目录结构

```text
mirage/
├── scripts/                                        # 集群配置向导、一键部署、SSD 保护与冒烟验证脚本
├── runtime/
│   ├── backends/
│   │   ├── glm53_flash/                            # GLM-5.3-Flash 原生 CUDA Kernels (FP8/NVFP4/M1/B1/coolidle/Vision)
│   │   ├── deepseek_v41_ffn/                       # DeepSeek-V4.1 原生 TP4 CUDA Kernels
│   │   └── deepseek_v4_ffn/                        # 共享 CUDA 采样器与 Prefill GEMVx 基础原语
│   ├── experiments/
│   │   ├── ergo/                                   # Ergo 1.1T 拼接/拉取/验收脚本、部署模板与 dgpp-serve 补丁
│   │   ├── exl3/                                   # 原生 GB10 sm_121 EXL3 C++20/CUDA 算子与精度单测
│   │   ├── glm53_flash/engine/                     # GLM-5.3-Flash TP4 运行时与 OpenAI/Anthropic 前端
│   │   └── deepseek_v41/tp4/
│   │       ├── miraged/                            # 零依赖控制面、多租户网关、自进化引擎与 Studio SPA
│   │       └── ops/                                # 集群模板 (cluster.example.json) 与 GPU 温控守护
│   ├── services/deepseek_v41_agent/                # DeepSeek-V4.1 原生 Rust OpenAI/Anthropic 前端
│   ├── host/                                       # 主机 C++20 运行时与单元测试 (CMake)
│   └── modules/                                    # 共享 C++/CUDA 模型运行时、TP 服务与 RDMA 通信层
├── src/mirage/                                     # Exact EVM 模拟器、打包器、内存准入与模型适配器
├── docs/                                           # 架构文档、快速入门、EXL3 与运维手册
├── tests/                                          # 离线自动化测试套件（2,450+ 用例，含防泄露脱敏门禁）
├── AGENTS.md                                       # 开发者与 AI Agent 完整协作与开发规范
├── README.md                                       # English README
└── README.zh-CN.md                                 # 简体中文文档
```

---

## 离线开发、测试与安全脱敏

无需 GPU 即可在本地跑通控制面、多租户网关、自进化、EXL3、主机 C++20、Rust 前端、Studio JS 语法及仓库脱敏门禁：

```bash
# 1. 仓库脱敏门禁 + 核心控制面、网关、EXL3 与自进化测试
python3 -m pytest -v \
  tests/test_sanitization.py \
  tests/test_cluster_scripts.py \
  tests/test_exl3.py \
  tests/test_miraged.py \
  tests/test_gateway_usage.py \
  tests/test_gateway_anthropic_compat.py \
  tests/test_self_evolution_v2.py \
  tests/test_m3_m4_dspark_evolution.py \
  tests/test_s2_s3_s4_control_plane.py \
  tests/test_s32_s42_repack_and_warroom.py

# 2. 全量 Python 测试 + Ergo 脚本测试 + 温控单测 + Studio JS 语法校验
python3 -m pytest tests/ runtime/experiments/ergo/scripts/ runtime/experiments/deepseek_v41/tp4/ops/thermal/test_governor.py
node --check runtime/experiments/deepseek_v41/tp4/miraged/ui/app.js

# 3. 主机 C++20 与 Rust 前端测试
cmake -S runtime/host -B build/host -DCMAKE_BUILD_TYPE=Debug && cmake --build build/host -j && ctest --test-dir build/host --output-on-failure
cargo test --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml
```

### 安全与脱敏承诺
- 仓库内所有配置模板、脚本、补丁与测试均已彻底脱敏（仅含 `node-0..3`、`10.0.0.1..4` / `127.0.0.1` 等占位值，无真实主机名、内网/Tailscale IP、私密路径或 API Key）；
- `.gitignore` 默认拦截 `*.local.json`、`*.ours.json`、`production.conf`、`*.key`、`api-key`、`*.pem` 与 `.env*`；
- `tests/test_sanitization.py` 作为 CI 强制门禁运行；所有开发者与 AI Agent 动手前请先阅读 [AGENTS.md](AGENTS.md)。
