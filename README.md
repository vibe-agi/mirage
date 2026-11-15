# Mirage

> Exact Expert Virtual Memory for CUDA MoE inference; prediction is optional
> prefetch.

当前主线（2026-09-28）：**官方 DeepSeek-V4-Flash-0731 全常驻 TP2 对齐 vLLM**。
本轮是排除容量和 Expert I/O 干扰的同模型控制实验，不是继续优化 V4.1。
已运行完整 43 层、16-token 有界生成；WO/本地 Attention 路径的复测基线为
**17.3035 tok/s**，动态 CUDA Graph 首样为 **18.7013 tok/s**。Graph/stream
候选尚未完成交错复测和全部数值门，不能宣称追平。匹配 FP8 KV 的 vLLM
scalar 基线为 **26.2164 tok/s**（关闭 MTP）；最终目标是 decode 和真正批量
Prefill 均至少达到同口径 vLLM 的 90%。完整 greedy 数值对齐、256-token
生成和真实 batched Prefill 仍未通过，当前不是可供 Agent 日常使用的服务。
以[当前计划及交接快照](docs/plans/deepseek-v4-0731-vllm-parity.md)为准。
源码快照不包含模型、机器本地 Activation 或所有冻结 AOT/Oracle 大产物；
这些实验资产仍保留在原工作区和 DGX，不能假定仅 clone 即可重放 native 实验。

此前主线（2026-09-22）：**官方 DeepSeek-V4.1-Flash**，revision
`dba1be0a40aa45a94ad051997016db3960a90277`。真实 Package → ModelRuntime
已运行完整 40 层；双机 Expert ownership、C16 冷/暖重放和原生 Anthropic
工具回合已贯通。仍是实验服务，**尚不适合日常 Agent 使用**：当前完整模型
执行上限为 512 positions（不是 Package 分配的 4096，更不是 1M），Prefill
仍慢，长上下文与持续任务验收未完成。本轮修复 C16 开发引入的 C1/C2 Engram
归约回归，C1/C2/C16 与连续 16-token 生成的 34 项冻结产物重新逐字节一致；
见[修复与验收边界](reports/deepseek-v41-flash-admission-20260919/cross-shape-regression/README.md)。
见[当前计划与验收](docs/plans/deepseek-v41-flash-bringup.md)。
另见[清理记录](reports/target-switch-20260919/README.md)及
[DeepSeek 起步证据](reports/deepseek-v41-flash-admission-20260919/README.md)。

以下 Qwen 是历史实验范围；其中旧“当前/下一步”不再是执行指令。

当前性能对齐（2026-09-12）：用完全常驻的官方 Qwen3-30B-A3B-FP8，
在同一台 GB10 做三组交错对照，Mirage 新 GPU 路由＋CUDA Graph 路径为
**51.80 tok/s**，正常 Graph vLLM **53.35**，达到参考约 **97.1%**。
前一组三组对照为48.92→51.52（约+5.32%）；不同组的中位数不混算因果收益。
目前尚未追平，首字延迟也仍落后；完整中间数值和 UMA
账本门仍开放。Qwen 是排除容量/I/O干扰的对照模型。见[结果、验收与剩余工作](reports/qwen3-fully-resident-control/native-parity-tail.md)。

2026-09-13：按最新方向暂停追全驻留尾差，已完成**不全加载Expert**的真实Package实验。
同一按需路径三组1024输入/256生成/reset对照：全容量**42.36**、半容量**37.21**、
四分之一容量**19.08 tok/s**；半容量Arena payload上限13.62GiB，Decode命中率99.10%。
不漏Expert、不改精度，半容量完整模型memcheck为0错误/0泄漏。
这是固定Qwen Prompt的容量对照，**不能与51.80的全驻留Graph直接混算**。
见[结果、读盘量和证据边界](reports/qwen3-fully-resident-control/demand-cache.md)。

2026-09-13续测：双机同路径只换**原生RDMA通道**，三组1024输入/256输出/reset中位数：
6144总槽、reset零读盘 **TCP28.04→RDMA42.59 tok/s**；3072总槽、真实按需换入
**24.91→37.90 tok/s**。后者每轮Decode两端均读4.212GB，提升不是少读或漏Expert。
两组均保持完整生成ID/反馈与认证/资源门，旧CUDA数学与Package不变；不是整模型TP2。
见[零I/O A/B](reports/qwen3-dual-node-demand-control/native-rdma-model/README.md)
和[限缓存A/B](reports/qwen3-dual-node-demand-control/native-rdma-model/limited-3072/README.md)。

Mirage 让 routed Experts 大于物理内存的 Target MoE 模型仍然能够正确执行。
Embedding、Attention、Norm、Target Router、Shared Experts 等组成
`Resident Core`；Routed Experts 被编译成独立 `Expert Blocks`，按需进入有界的
`Expert Arena`。

Target Router 是唯一的路由权威。它选中未驻留 Expert 时产生 `Expert Fault`，
Runtime 从 `Block Store` materialize 后继续执行。预测器不是运行前提，只是可选
的 speculative prefetcher：预测再差也只会变慢，不会改变模型输出。

```text
Resident Target Core
        │
        ▼
  Target Router ───── optional Predictive Prefetcher
        │                         │
        ▼                         ▼
 Expert Page Table ◀──── speculative materialization
        │
   hit / Expert Fault
        │
        ▼
 Block Store → Expert Arena → CUDA Expert Execute
```

核心语言见 [CONTEXT.md](CONTEXT.md)，Exact-first 决策见
[ADR-0001](docs/adr/0001-exact-expert-virtual-memory-first.md)。
当前可执行的 Python 行为契约见
[docs/exact-mode-reference.md](docs/exact-mode-reference.md)。
当前直读磁盘单层里程碑、验收门和停止条件见
[direct-disk implementation plan](docs/plans/direct-disk-exact-evm.md)。
通用 C++ Runtime Activation、并发 Fault 和性能闭环见
[Package Runtime experiment](docs/experiments/package-runtime-v1.md)。
Execution Package 格式与首个 FP8 Block ABI 见
[Execution Package pilot](docs/execution-package-format.md)。
通用 Runtime 与 Kernel Plugin 的接口见
[docs/runtime-kernel-plugins.md](docs/runtime-kernel-plugins.md)。
完整图的可移植编译产物与机器本地激活分别见
[Complete Model Package v1](docs/model-package-format.md) 和
[Complete Model Runtime Activation v1](docs/model-activation-manifest.md)。

Mirage 仍处于首次发布前的开发阶段，因此当前公开格式、Runtime ABI 和报告
schema 全部统一为 **v1**。实验目录的时间戳或 A/B 后缀只标识一次构建，不会产生
新的公开版本；真正发布前的兼容性修复继续折叠进 v1。临时迭代统一使用
`exp-日期-说明`、`build-源码哈希` 或明确的 A/B 策略名，不再用 `v2/v3` 表示
尚未发布的开发轮次。外部论文、模型和依赖自己的版本号保持原名。

## 与现有工作的边界

真实 Router 触发按需 Expert 加载并不是 Mirage 独有：Swap-MoE 已验证 OS
page-fault 版本，MoE-Infinity 已实现 aligned tensor store、Host→GPU Expert
cache 和 C++/CUDA dispatcher；更新的研究也已覆盖“原生 Router 保证正确、
预测器只做预取”以及 prefill/decode 分治。

因此 Mirage 不把 Expert Virtual Memory 框图或泛称的“CUDA Build”当作创新结论。
项目聚焦尚未由这些实现共同解决的交付边界：bounded-host 的 NVMe-first
执行、DGX Spark UMA、独立机器的 Expert Ownership，以及绑定模型、owner、SM
和 kernel ABI、无需运行时重排的 Execution Package。源码核查见
[prior-art research](docs/research/prior-art-expert-virtual-memory.md)，格式决策见
[ADR-0002](docs/adr/0002-separate-source-packs-from-execution-packages.md)。

## 早期里程碑与研究工具（历史范围）

以下保留早期单层/有界 Package 的独立范围，不能把旧规模、性能或未完成描述套到当前主线。

Mirage 目前还不是完整模型 serving Runtime。单节点 Exact Mode 的真实单层闭环
已在 DGX Spark 上完成；原定 20% 相对门实测为 17.39%，经存储上限归因后由项目
所有者于 2026-09-03 明确接受，原始数据仍保留为未达到 20%：

- 审计 Target 的 Resident Core、主/辅助 Experts 和精确物理字节；
- 生成 `Expert Key → owner → shard/offset/length` 的 Physical Manifest；
- 将 72,576 个 Target Expert tensors 合并为连续 materialization ranges；
- 生成逐层、连续且按字节平衡的双机 Expert Ownership；
- 可恢复地构建 owner 专属 Source Expert pack（保留 checkpoint 布局，尚非
  CUDA-ready）；
- 验证 vLLM 路由采集和执行路径自身是否可重复；
- 将 checkpoint 编译成 owner-specific、SM/kernel-bound 的连续 Execution Blocks；
- 将通用 ModelRuntime/ModelSession 的两层 synthetic cold/warm/failure 生命周期
  接入共享 CMake，并在 GB10 上通过 Release 与 ASan/UBSan 的 8/8 根测试；
- 用内容身份与 Local Binding 分离的长期 FD 直读 package；
- 在相同 Block Store 接口下实测 buffered `pread` 和 `O_DIRECT`；
- 用固定 Arena、generation Page Table、Lease 和批量回滚保证有界状态；
- 运行自动检测的 BF16→FP32 Target Router、动态 W8A8 Top-8 与 resident shared
  Expert；
- 证明 Fault、warm 和全设备驻留路径数值一致，且 Fault 权重 H2D copy 为零；
- 通过 10,000 次无 RSS 增长压力测试和真实 SIGKILL Build 恢复；
- 从 Activation Manifest 构造模型无关的 C++ `PackageRuntime`，不再由实验代码
  手工拼 owner、文件和 offset；
- 在激活期固定注册 package files 与 201,392,128-byte CUDA-mapped Arena，使用
  `io_uring` 一次提交/一次等待并发完成真实 Top-8 Expert Fault；
- 在双方同样做 8-block 启动预热、Resident Router/shared Expert 与 CUDA context
  均就位的 120 组交替完整层 A/B 中，将真实 Top-8 p50 从 16.791 ms 降至
  13.871 ms（17.39%），绝对 `≤22 ms` 通过，但严格 `≥20%` 相对门未通过；
- 另行保留省略 Resident fixture 的 60 组 Runtime-only 诊断；该条件下提升为
  15.67%，不拿较慢基线掩盖设备接近 14.6 GB/s 后的收益上限；
- 验证 request/Fault 路径没有 `openat`、`pread64`、JSON 解析或堆分配，且
  Fault/warm/resident 输出位级一致；

Predictive Prefetcher 的研究工具也保留：

- 严格配对 Proxy / Target 的 token-layer 路由事件；
- 从校准集学习 `P(Target Expert | Proxy Expert, layer)`；
- 在完全独立的评估集上扫描显存预算和物化粒度；
- 同时报告预算内召回率和不受预算影响的候选上限；
- 将映射绑定到模型 ID / hash，阻止误用到另一组权重；
- 直接导入 vLLM 返回的 `routed_experts` 捕获结果。

Exact Mode 不再等待预测曲线通过才实现。当前里程碑接受实测 17.39% 为单 NVMe
介质边界，不把它写成达到 20%。其他 I/O/storage 路径、Resident Core、多层、
transport、Tensor Core 和 Predictor 都属于后续独立目标。

## Mode B：Predictive Prefetcher Simulator

这套工具验证 predictor 能否减少 Exact Mode 的 Expert Fault：

```text
Calibration Proxy/Target traces        Evaluation Proxy/Target traces
                 │                                  │
                 ▼                                  │
      fit conditional execution map                 │
                 │                                  │
                 └──────────────┬───────────────────┘
                                ▼
                    budgeted working-set simulation
                                │
                                ▼
               Coverage / Working-Set + GO/NO-GO evidence
```

V0 同时计算三种 scope：

- `request`：整请求 Expert union，回答完整请求能否一次性 materialize；
- `layer`：每请求、每层的 union，回答逐层物化的容量下界；
- `window:N`：每 N 个 token 的预测窗口，回答渐进物化需要多大 ahead window。

必须同时看这三种曲线。长 Prompt 的 request union 往往会饱和到几乎全部
Experts；单看它会把“需要按 deadline 流水化”误判成整个项目不可行。

## 快速运行

V4.1 NVFP4 基座与可选张量替换的配置、锁定和新服务代流程见
[model compositions](docs/operations/model-compositions.md)。

需要 Python 3.9+。从源码安装；只有 vLLM response 导入器需要可选的 NumPy：

```bash
python3 -m pip install -e .
# 需要 import-vllm-response 时：python3 -m pip install -e ".[vllm]"
```

Simulator 本身只有 Python 标准库依赖。先从校准数据拟合映射：

```bash
PYTHONPATH=src python3 -m mirage fit-map \
  --proxy examples/calibration-proxy.jsonl \
  --target examples/calibration-target.jsonl \
  --manifest examples/manifest.json \
  --min-support 1 \
  --min-probability 0.05 \
  --max-targets-per-source 16 \
  --output reports/example.map.json
```

再在另一组请求上评估；不能把拟合数据重新当测试数据：

```bash
PYTHONPATH=src python3 -m mirage simulate \
  --proxy examples/proxy.jsonl \
  --target examples/target.jsonl \
  --manifest examples/manifest.json \
  --execution-map reports/example.map.json \
  --budgets 2KiB,4KiB,8KiB \
  --windows 1,4 \
  --output reports/example.json \
  --curve-csv reports/example.csv
```

运行测试：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

真实实验建议从 `100GiB,120GiB,140GiB,160GiB,180GiB,200GiB` 开始。
同时运行一次不带 `--execution-map` 的 identity baseline，避免 learned mapping
只增加候选数量、却没有改善相同预算下的召回率。

## 数据契约

Trace 使用 JSONL；一行代表一个 request/token/layer 路由事件。Target 的
`selected_expert_ids` 是权威路径，Proxy 的 `top_expert_ids` 是候选证据。
完整字段和校验规则见 [docs/trace-schema.md](docs/trace-schema.md)。
各指标的精确定义和 GO/NO-GO 阅读顺序见
[docs/metrics.md](docs/metrics.md)。其中 `full_path_coverage` 才对应
`P(W_actual ⊆ W_selected)`；不能只看微平均 `path_recall`。

## 模型对审计

先审计本地 safetensors 模型，不加载权重到 GPU：

```bash
mirage inspect-model \
  --model /path/to/model \
  --output reports/model-inspection.json
```

Target 尚未下载时，可以对固定 Hugging Face revision 只读取 headers 和
Router byte ranges。服务器如果忽略 Range，命令会拒绝继续，避免下载整个 shard：

```bash
mirage inspect-hf-model \
  --repo <org>/<model> \
  --revision <commit> \
  --hf-endpoint https://hf-mirror.com \
  --output reports/target-inspection.json
```

`--hf-endpoint` changes only the transport origin. Portable model identity remains
the official repository plus immutable commit and never includes the mirror URL.

在下载 payload 前，可先冻结完整远端文件清单、Git/LFS 对象身份和关键元数据
内容哈希。该命令同样不会把镜像地址写入 portable receipt：

```bash
mirage freeze-hf-snapshot \
  --repo <org>/<model> \
  --revision <commit> \
  --hf-endpoint https://hf-mirror.com \
  --output reports/target-snapshot.json
```

下载完成后先验证文件集合、大小、symlink 目标和全部对象内容，再允许 Build。HF
cache 的 snapshot symlink 必须显式批准其 `blobs` 根；普通 `--local-dir` 下载可省略
该参数：

```bash
mirage verify-hf-snapshot \
  --root /path/to/hf-cache/models--<org>--<model>/snapshots/<commit> \
  --receipt reports/target-snapshot.json \
  --allow-content-root /path/to/hf-cache/models--<org>--<model>/blobs \
  --hash-mode all \
  --output /path/to/local-acquisition-verification.json
```

`metadata` 模式只用于下载过程中的快速诊断；它信任显式批准 cache root 下、以
预期 object digest 命名的 LFS blob。进入 Build 前必须运行 `all`，顺序重算全部
LFS SHA-256 和非 LFS Git blob SHA-1。

文件闭包通过后，再用同一个本地快照重跑拓扑与 Router 内容检查，并要求它与
冻结的 path-free inspection 完全一致：

```bash
mirage verify-model-inspection \
  --model /path/to/hf-cache/models--<org>--<model>/snapshots/<commit> \
  --expected reports/target-inspection.json \
  --output /path/to/local-inspection-verification.json
```

这一步会读取 Router 实际字节；模型 ID、revision、拓扑、分类字节账本、layout
hash 和 Router hash 任一漂移都会失败。

两个模型都在本地时，可以直接检查拓扑、Router 内容和 Expert 压缩比：

```bash
mirage compare-models \
  --proxy /path/to/proxy \
  --target /path/to/target \
  --output reports/model-pair.json
```

为 vLLM 启用 `--enable-return-routed-experts` 后，可以采集一组受限的
prompt-only pilot：

```bash
mirage capture-openai \
  --prompts examples/pilot-prompts.jsonl \
  --endpoint http://127.0.0.1:8888 \
  --model model-name \
  --layers 3-44 \
  --output reports/proxy.jsonl
```

受限 Pilot 与后续 1M 文件级 Trace Tap 的差异见
[docs/route-capture.md](docs/route-capture.md)。

生成逐层连续、按字节平衡的双机 Expert Ownership：

```bash
mirage plan-ownership \
  --hf-repo <org>/<model> \
  --revision <commit> \
  --owners node-a,node-b \
  --output reports/ownership.json
```

Ownership 策略见 [docs/ownership.md](docs/ownership.md)。

进一步生成 tensor → shard/offset/length → owner 的物理 Manifest：

```bash
mirage build-physical-manifest \
  --hf-repo <org>/<model> \
  --revision <commit> \
  --owners node-a,node-b \
  --output reports/physical-manifest.json
```

完整 Target 下载后，可用 `mirage pack-owner` 生成每台机器自己的连续 Expert
pack。格式、校验与当前真实数据见
[docs/physical-manifest.md](docs/physical-manifest.md)。

vLLM 已启用 `--enable-return-routed-experts` 时，可以直接导入非流式响应：

```bash
PYTHONPATH=src python3 -m mirage import-vllm-response \
  --response response.json --request-id req-001 \
  --layers 3-44 --output target.jsonl
```

## 架构方向

- Baseline A：Exact Expert Virtual Memory；
- Offline Build：Source Owner Pack → kernel-native Execution Package；
- Online Runtime：Target Route → Acquire → Expert Fault/Hit → CUDA Execute；
- Baseline B：Predictive Prefetcher，在 A 上提前 materialize；
- 双机：Expert Ownership，移动 activation/result，不移动巨型权重。

当前模块与后续演进见 [docs/architecture.md](docs/architecture.md)。
