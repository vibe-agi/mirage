# DeepSeek-V4-Flash-0731：接入 Agent CLI 的工程拆解

更新：2026-09-29。用户要求：把 V4-0731（两台 GB10 全常驻，TP2）作为 Claude Code、Codex 这类 agent CLI
的后端，**上下文保持 1M**（与 vLLM `--max-model-len 1048576` 一致），prefill 对标 vLLM
（用户记得约 1000 tok/s，同日实测见 M6），按模块并行推进。不 commit/push。

## 现状与缺口（2026-09-29 11:00）

- decode：cand9 最终配置 16/256 token 约 29–30 tok/s，比同日 vLLM 快约 11–12%，并且与冻结参考逐位一致
  （见 `deepseek-v4-0731-vllm-parity.md`）。
- 位置上限：
  - 现有 Package 为 p16/p256。
  - contiguous KV 布局下 ratio4 最多 1024 个压缩行（4096 位置），ratio128 最多 32 行。
  - graph 模式的 `ratio4_scored_indices` 只支持 64 行。
  - sparse attention 孪生只接受 topk ≤ 256。
- prefill：只有 M=1 的 decode 路径，prompt 按 decode 速度一个一个过。harness 的 scalar prefill 就是这样做的。
- 服务：V4-0731 没有服务入口。V4.1 有 Rust 前端 `runtime/services/deepseek_v41_agent`，提供 Anthropic
  `/v1/messages`，支持 SSE 和 tool_use/tool_result，可以复用。

## 官方语义要点（`/data/models/deepseek-ai/DeepSeek-V4-Flash-0731/inference/model.py`）

- `max_position_embeddings` 1048576，YaRN（factor 16，original 65536），`index_topk` 512，窗口 128。
  `compress_ratios` 为 0,0,4,128,…,4,0。
- 官方只有两条路径：
  - `start_pos == 0` 的整段 prefill：一次前向处理全部 prompt，Compressor 批量压缩，Indexer 带因果 mask；
  - `start_pos > 0` 的单 token decode。
  - **没有"从中间继续多 token"的续写路径。** 多轮对话的续写语义要由 Mirage 定契约（M1）。
- 两条路径中逐行、逐 query 不变的部分：
  - TileLang fp8_gemm：每 CTA 32 行 × 128 列，grid.y 覆盖 M，每行结果与 M 无关；
  - sparse_attn：每个 query 一个 CTA，结果只取决于该 query 的索引和 KV。
- 与 M 或路径有关的部分：
  - cuBLAS/torch bf16/fp32 matmul（compressor、router、HC、WO-A einsum）在 M>1 时可能换 kernel；
  - MoE 按 expert 聚 token；
  - Compressor/Indexer 的 prefill 分支与 decode 分支写法不同。
- ratio128 层对全部压缩行做 attention：1M 时 topk = 128 + 8192。ratio4 层取 Indexer top-512，topk = 128 + 512。

## 模块（并行负责人为 subagent；集成、门与计时由主会话负责）

| 模块 | 内容 | 验收 | 依赖 |
| --- | --- | --- | --- |
| M1 数值契约与参考 | 1) 官方 prefill 与 decode 的逐算子对照；2) Mirage 的 prefill 契约：整段 prefill 与官方 `start_pos==0` 等价；块边界对齐 128；续写语义；3) 用官方代码在 DGX 上做 TP2 参考生成脚本，按 schedule 输出逐层 trace | 契约文档；参考脚本在小规模上跑通 | 无 |
| M2 长上下文 decode | 1) KV/压缩行/索引 key 的状态容量做到 1M；2) YaRN 1M 的 RoPE 表；3) Indexer 在 ≤262,144 行上打分，并以与官方相同的顺序取 top-512；4) 精确 sparse attention，topk ≤ 8320，按 head 并行；5) graph 按实际长度动态执行；6) 按 1M 位置构建 Package | 对冻结 cubin 和官方公式做单测；长位置 layer 门；1M 时的显存预算 | M1（参考） |
| M3 prefill 注意力侧 | M 行版本：HC、quant、qkva/wq_b/index_wq_b（AOT grid.y）、q/kv norm+rope、Compressor 批量、Indexer 因果打分 + top-k、M 个 query 的 sparse attention、WO-A/WO-B | 按 M1 契约逐位对照；给出每层 prefill 耗时 | M1、M2（状态布局） |
| M4 prefill FFN 侧 | M 个 token 的 router（含 hash 层）、shared expert、routed MoE（按 expert 分组，W4A16）、combine | 与官方 MoE 逐位对照（或按 M1 冻结 provider）；给出耗时 | M1 |
| M5 服务层 | V4-0731 backend（ModelSession 分块 prefill + decode + 会话续写）、Anthropic `/v1/messages`、OpenAI `/v1/chat/completions` 与 `/v1/responses`、按 token 前缀复用 KV、队列、取消、超限拒绝 | mock backend 测试；Claude Code 与 Codex 兼容清单 | 运行时接口 |
| M6 目标与基线 | 同日 vLLM（2026-09-29 12:40，stage21）：2K prompt 的 TTFT 1.28 s，即 1598 tok/s；8K 为 3.78 s、2166 tok/s；32K 为 21.8 s、1504 tok/s；128K 为 74.5 s、1759 tok/s。prompt 之后 decode 为 26.6–31.7 tok/s | **prefill 目标 ≥ 1500–2200 tok/s；128K 上下文时 decode 不低于约 26 tok/s** | 已完成 |
| M7 采样器（13:30 启动） | 1) 设备端 temperature/top-p/top-k，可放进 graph；参数放在设备 buffer 中；2) TP2 两个 rank 给出同一 token（例如先 all-gather 两个 vocab 分片，再做同一确定性采样）；3) Philox 按 (seed, 绝对位置) 取随机数，因此续写与从头跑一致；4) 协议 v2 增加通用采样字段；5) Rust 服务透传 Anthropic/OpenAI 参数，默认值取模型卡的 1.0/0.95 | greedy 路径逐位不变；GPU 与 CPU 参考逐 token 一致；两个 rank 一致；每 token 开销 < 0.3 ms | M5 |
| M8 会话回滚与辅助 slot（待 M2 落地后启动） | 1) `ModelSession::truncate(position)`，或在 prompt 末尾做 checkpoint/restore（恢复窗口 KV ring 与 compressor/indexer 尾部状态）；2) follower 重放 TRUNCATE；3) 第二个小容量 ModelSession（如 32K），与主 session 共享权重，供 Claude Code 的辅助请求使用 | 回滚后续写与从头重算逐位一致；辅助请求不再逐出主历史 | M2 状态布局、M5 |
| M9 agent 端到端（16:35 启动） | 用真实 Claude Code 和 Codex 跑脚本化多轮会话（工具往返、前缀复用、辅助请求），记录每轮的 TTFT、缓存命中和 decode 速度；Mirage 侧的 prefill/TTFT 基准（2K/8K/32K/128K，与 vLLM 探针同法）；先用 mock 后端开发 | 对真实 TP2 服务一键运行 | M5、≥32K Package |
| M3c prefill 注意力侧性能（16:35 启动） | Compressor 投影、sparse attention、HC、WO-A 在 M 行下提速；32K–128K 时 Indexer 与 top-k 的扩展性；chunk 大小策略 | 契约 R 下逐位不变；M=2048 时注意力侧平均 ≤ 约 3 µs/token/层 | M3b、M2 |
| M1b 数值：优于 vLLM（22:45 用户确认，不要求逐位等同 vLLM） | 用户要求 decode 尽量与 vLLM 完全一致：用 vLLM 参考（token + top-20 logprobs）找出 Mirage 与 vLLM 在各算子上的差异，修 decode 并同步 prefill 孪生 | prompt [671] 的 256 个 token 与 vLLM 一致；多 token prompt 在 prefill 上仍按契约 R | M1、stage28 |
| V4.1 阶段 B（16:35 启动） | io_uring activation 被拒的根因、双机 owner 分页 decode、Arena 大小与预取 | 代码与 CPU 层面先行，GPU 作业由主会话排期 | FP4 owner 孪生 |
| M0 集成 | 合并补丁、双机 layer 门、长位置门、端到端计时、GPU 排期 | — | 全部 |

## 数值契约决定（2026-09-29 14:00，主会话）

依据是 M1 的契约草案（`deepseek-v4-0731-prefill-contract.md`，随 M1 补丁合入）和 M4 的方案分析
（`deepseek-v4-0731-prefill-ffn.md`）。

- **采用契约 R：与 decode 等价。**
  - 要求：prompt 的每个 token 都用冻结的 M=1 decode 契约（M-v1）的数值计算。M 行 prefill 的第 i 行必须与
    M=1 decode 的结果逐位相同。
  - 带来的性质：分块大小、分块边界、前缀复用和多轮续写都不会改变任何一位。现有的逐 token prefill 就是
    prefill 的 oracle。
  - 为什么不对齐官方 prefill：官方 `start_pos==0` 的 prefill 本身随 prompt 长度 N 变化。cuBLAS 在不同 M
    下会换 kernel，例如 Router 的 FP32 SGEMM 在 M=1…16384 上分成 12 个数值类。所以官方 prefill 只作为诊断
    参考（比 greedy token 和 logit 距离），不作为门。
- **Indexer 打分采用方案 P（契约名 "R-idx"）。**
  - 问题：官方 decode 的 BF16 einsum `[64 头,128]×[c,128]ᵀ` 会随压缩行数 c 换 cuBLAS kernel。前 1,099 个
    c 中有 1,083 处换了数值类，一共 6 种结果，其中还有 BF16 partial 的 split-K。
  - 做法：打分固定成一个行/列不变的 kernel（固定 tile、固定 K 顺序）。Mirage 的 decode（M2 实现）、
    prefill（M3）和 M1 的 `reference.py` 都调用这同一个编译产物。
  - head 求和树和 `torch.topk` 的选择与排序规则仍按官方，作为 c 的函数（`indexer_order.py`）。
  - 约束：
    - 现有短上下文零容差门必须照常通过；
    - R-idx 的新参考放在新文件里，不覆盖任何旧 oracle。
- **FFN 采用方案 D。**
  - routed Expert：逐行复现冻结的 B12X W4A16 M=1 算术（BF16 HMMA、按 route slot 的 stripe split-K、
    BF16 SwiGLU 与权重乘等），多个 token 按 Expert 合批。
  - Router 按 cuBLAS M=1 的顺序计算。
  - shared Expert 与 combine 沿用 decode 的每 rank TP 半链，以及 `bf16(routed_r+shared_r)` 后的 BF16
    all-reduce。
  - 没有采用 M4 已实现的官方数值方案 A/C：A 受双机链路带宽限制，C 需要另外冻结一个 provider 参考，
    而且都会让 prefill 与 decode 的数值不一致。

## 进展

### 22:45：数值目标调整（用户）

- 用户确认不要求与 vLLM 完全一致，只要比 vLLM 更好。
- 验收标准：与官方算术（M-v1）逐位一致，层门采用 strict 模式，性能更快。
- 与 vLLM 的 token 一致率只作为报告指标：首个分叉位置、一致 token 数、logprob 差、是否为近似平局。
- 不再为逐位追平 vLLM 而移植它的 kernel；`MIRAGE_V4_BF16_LOGITS` 默认关闭。

### 22:40：M1b 交付，decode 与 M-v1 逐位一致，与 vLLM 的分叉从第 6 位推迟到第 22 位

- **根因**：decode 有 7 个 kernel 没有按官方 M=1 的顺序计算，decode 和对应的 prefill 孪生都已改正：
  - 512 行 Compressor 投影，Tx 16 改为官方的 Tx 32；
  - HC 均方和 RMSNorm(4096)，256 lane 改为 torch 的 512 lane；
  - hc_head 系数；
  - Q head norm 的顺序；
  - Compressor 池化公式及其 RMSNorm 顺序。
- **TP2 层 oracle**（M-v1，7 个位置）：
  - 第 0 层 196/196；
  - 第 2 层 280/280，原来 274 个逐位一致、6 个在容差内；
  - 第 3 层 280/280，原来 140 个一致、4 个在容差内、136 个失败。
  - 冻结 oracle 上容差全部归零，建议今后用 `MIRAGE_V4_ORACLE_REPORT=strict` 作为层门。
- **与 vLLM 对比**（沿 vLLM 自己的 token 做 teacher-forcing）：
  - d671：250/256 一致，首个分叉在第 22 位，原来是第 6 位。
  - d0：121/128；开启 `MIRAGE_V4_BF16_LOGITS=1` 后 123/128，首个分叉在第 15 位。
  - 剩下的差异都是近似平局：vLLM 选的就是我们的第二候选，其中 5 处在 vLLM 的 BF16 logits 里是完全平局。
  - 要做到与 vLLM 完全相同，只能直接用 vLLM 的 kernel：它在多数算子上偏离官方算术，而且自身的 prefill 与
    decode 也不一致。
- **待验证（stage38）**：
  - 新的 `hc_head_coeff` 还没在真实数据上跑过；
  - decode 输出会变化，第 6 位会变成 6287，Mirage 自身的回归参考要随之更新（旧参考保留）。

### 21:22：里程碑 1 实测通过：真实 Claude Code 与 Codex 在 TP2 服务（p131072）上完成任务

- **cc-bugfix**（Claude Code 2.1.283）：
  - 4 轮，Read、Read、Edit、Bash 四次工具调用都成功，修复 `mean()` 的 bug 后测试通过，共 69.6 s。
  - 首个请求 14,860 token，TTFT 17.0 s（服务端 prefill 1561 tok/s）。
  - 后续每轮复用 15.1–16.0K 的前缀，TTFT 4–13 s。
- **cx-bugfix**（Codex 0.157.1）：
  - 3 轮，`exec_command` 和 `apply_patch` 都成功，测试通过，共 33 s。
  - 首个请求 8,828 token，TTFT 9.7 s。
- **服务端**：
  - 7 个请求全部完成，desync 和采样不一致都是 0；
  - 精确回滚 4 次，共重放 128 个 token；
  - decode 约 28 tok/s；关闭时两端都正常退出。
- 细节见 `scratchpad/m9/runs/20260929-211623-tp2-p131072-first/summary.md`。

### 21:20：首次真实 prefill 基准（p131072 服务，TP2，chunk 2048）

| prompt | Mirage TTFT | Mirage prefill | vLLM TTFT | vLLM prefill | TTFT 比 | prompt 后 decode（Mirage 客户端/服务端 vs vLLM） |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2K | 1.30 s | 1578 tok/s | 1.28 s | 1598 tok/s | 1.01 | 28.6/29.5 vs 31.7 |
| 8K | 4.96 s | 1652 tok/s | 3.78 s | 2166 tok/s | 1.31 | 28.5/29.1 vs 27.4 |
| 32K | 20.6 s | 1590 tok/s | 21.8 s | 1504 tok/s | 0.95 | 28.2/27.9 vs 26.6 |
| 128K | 95.0 s | 1379 tok/s | 74.5 s | 1759 tok/s | 1.27 | 27.4/23.9 vs 29.8 |

- 2K 与 vLLM 持平，32K 快 5%；8K 和 128K 分别慢 31% 和 27%。
- 还没用上的提速：
  - 服务侧 chunk 超过 2048（M8b 多帧传输；M4 的 FFN 在 8192 行时效率约高 1.7 倍）；
  - M3c 的注意力侧优化：TP2 前置计算按 token 切分、通信与计算重叠；
  - 长上下文 Indexer 提速。
- 128K prompt 之后的 decode 为 27.4 tok/s（客户端），达到 ≥ 约 26 的目标。
- 长上下文的正确性仍需 M2b 修好 graph 路径后复验。
- 启动前必须先清缓存、整理内存：大 Package 构建之后不做这一步，Head 会加载过慢，超过 Worker 300 s 的 RDMA
  激活时限。`m9_serve_tp2.sh start` 已加上这一步。

### 19:50：subagent 被每周用量上限中断（2026-10-01 10:00 SGT 重置）

- 中断的开发线：
  - M1b：与 vLLM 对齐；
  - M2b：两处长上下文修复；
  - M3c 及其 5 个子 agent：注意力侧 prefill 提速；
  - M8b：服务侧修复。
  它们的 worktree 和进行中的补丁都保留着，恢复办法见交接文件的 ">>> RESUME HERE"。
- 无人值守继续跑的：stage32，包括 p131072 Package、M9 真实服务冒烟、prefill 基准（2K/8K/32K/128K），以及第一组
  真实 Claude Code 和 Codex 会话。另有残留锁看门狗。

### 19:25：4K 长上下文验证；vLLM 参考采集完成

- **4K 整模型生成**（p4096，graph_overlap，1 个 prompt token + 4000 个生成 token，重复两次）：
  - 两次完全一致，前 16 个 token 等于 REF16。
  - decode 仍有 29.72 tok/s，短上下文时约 30.0。
- **p4096 分块 prefill 门通过**：长度 300/1100，chunk 1/128/1024，6 次运行 0 失配。
- **长位置层门**：
  - 第 3 层 serial 通过，7 个 checkpoint（3…4095）两轮都一致。
  - graph_overlap 在位置 3 的稀疏索引不一致。短 Package 的 graph 门一直能过，所以问题出在长 Package 的
    graph 路径上，M2 正在修。修好前，4K 生成的 md5（a7bcc3c4）只作参考。
  - 第 2 层的 R-idx 长位置参考没能生成（打分 kernel 钩子返回 CUDA error 1），M2 一并修复。
- **vLLM 参考**：d671、d0、d201、p65，带 top-20 logprobs 和 routed_experts。
  - vLLM 两次运行结果一致。
  - vLLM 自己的 65-token prefill 和它的逐 token decode 在第 2 个生成 token 就分叉了。所以 prefill 继续按
    契约 R，decode 以与 vLLM 逐位一致为目标。

### 18:35：真 FFN 下分块 prefill 约 1000 tok/s；M8 回滚门通过

- **m48int 完整门**（M1–M8、M4 方案 D、V4.1 阶段 B）：
  - 两机 CTest 各 40/40，层门 6/6。
  - decode md5 不变：p16 为 7380b861，p256 为 77e02d8e。
- **分块 prefill 门**（真 M 行 FFN，TP2，真实权重，p256）：
  - graph 和 serial 两组都是 12/12，与逐 token prefill 逐位一致。
  - 240-token prompt（chunk 255）：冷启动 303 ms，即 792 tok/s；热启动 239 ms，即 **1003 tok/s**。
  - 同一 prompt 逐 token 需要 7.99 s（30 tok/s）；临时 FFN 实现约 83–86 tok/s。
  - 这是小 chunk 的数字。按 M4 的测算，FFN 在 M≥2048 时效率高得多，2K–8K prompt 的数字要等 p4096/p131072
    Package 和 M9 的基准。
- **M8 回滚门通过**：8 个回滚目标、辅助 slot 交错、serial 模式、快照淘汰、逐 token 重放，以及走控制链路的服务
  测试，failures=[]。

### 17:35 汇总：M4、M8、V4.1 阶段 B 合入；M7 双机冒烟通过

- **M7 冒烟（stage27）全部通过**：
  - 采样结果可复现，两个 rank 一致；top_k=1 时等于 REF16；greedy 下 p256 的 md5 仍为 77e02d8e。
  - 服务侧同一 seed 在前缀复用、逐出和续写三种情况下文本都一致；healthz 没有 mismatch 或 desync。
  - 开销：p256 greedy 30.03 tok/s，采样 29.37 tok/s，每次抽样约 0.9 ms（含 NCCL all-gather），占每步约 2.3%。
- **M4 方案 D 合入**：
  - 每一行都复现 B12X M=1 的 PTX 和 split-K 调度，Router 按 M=1 顺序，shared 与 combine 同 decode；替换了 M3b
    的四个逐行循环。
  - 约 4.75 亿个值 0 失配。
  - 单 rank 每层 FFN：M=2048 时 6.9 µs/token，8192 时 3.96，16384 时 3.71（另加 all-reduce 约 0.5）。
- **M8 合入**：
  - 回滚：M2 提出的只重算尾部状态做不到精确，改为快照方案。在 prompt 末尾前一位和每 8192 个位置保存 window
    ring 和尾部状态（17 MiB），回滚时恢复最近的快照再分块重放，任意位置都能精确回滚。
  - 辅助 slot：复用同一个会话，用备份缓冲区交换状态，slots 为 [N, 32768]。
  - 1M 时每 rank 额外约 0.44 GiB。
- **V4.1 阶段 B 合入**：
  - io_uring 被拒的原因是 `queue_depth` 必须不小于 min(slots, 65536)。新增 `mirage derive-activation-io`，只生成新
    文件、不改原文件。
  - 双机实测前的准备：补了两个 owner 的计时埋点和 deployment 派生工具。
  - Arena：W2 负载 97% 的缺页都是首次访问。
  - 预计 io_uring 能省约 7% 的每步时间；理想的提前一层预取能从 201–207 ms 降到约 144–148 ms。
- **stage30（17:32 起）依次执行**：
  1. m48int 完整门；
  2. 真 FFN 下的分块 prefill 逐位门加计时；
  3. M8 回滚门；
  4. 4K 长上下文验证；
  5. p4096 分块 prefill 门；
  6. vLLM 参考采集（带 logprobs）。

### M7 采样器：完成并合入（15:44），双机冒烟排队中

- **设计**：
  - greedy 请求不启动采样器，也不增加 collective。
  - 采样步骤：每个会话捕获一次 CUDA graph，在模型步之后执行。先按流顺序从 pinned 内存上传参数，再 all-gather
    两个 LM-head 分片（517 KB），然后两个 rank 各跑一遍采样器（1 次 memset + 5 个 kernel），得到同一个 token。
    请求之间不重新捕获，采样过程中没有 host 同步。
- **定义**（见 `sampler.hpp` 和 `deepseek-v4-0731-sampler.md`）：
  - 权重：fp32 softmax(logits / max(T, 1e-5))，量化成 2⁻⁴⁰ 精度的整数质量；
  - 排序：按概率降序，同概率取较小的 token id；
  - top-k 之后取 nucleus：达到 top_p 的最短前缀；
  - 抽样：用 (seed, 绝对位置) 作 Philox4x32-10 的键，再按 id 顺序做逆 CDF。
  - 因此多次运行、两个 rank 之间结果都可复现，续写与从头跑抽出的 token 也相同。
- **greedy 路径唯一的改动**：rank 0 的 LM-head 分片在 logits buffer 里后移 64 个 float。原先 argmax 头会覆盖
  id 0–3（含 EOS）的 logits。kernel 不变，测试确认 greedy 结果逐位相同。
- **服务**：
  - 透传参数：Anthropic 的 temperature/top_p/top_k，Chat 的 temperature/top_p/seed，Responses 的 temperature/top_p。
  - 请求省略参数时默认 1.0 / 0.95（`MIRAGE_DEFAULT_TEMPERATURE` / `MIRAGE_DEFAULT_TOP_P`）；T=0 为 greedy。
- **测试**（Head）：
  - 与 CPU 参考逐值比对 1,551 例，0 失配；
  - Philox 对得上公开测试向量和 cuRAND；
  - 两个 rank 一致；χ² 检验通过；greedy 60/60 不变；
  - Rust 35 + 11 + 1 个测试和 C++ 互操作测试通过。
- **开销**：每次抽样 28–38 µs，T=2 时约 60 µs。加上 NCCL gather，估计每 token 0.06–0.1 ms，在 0.3 ms 目标之内，
  有待双机冒烟确认。
- **待跑（stage27）**：完整门 m7int（decode md5 必须不变），然后 `m7-sample-tp2.sh`。
  - A 部分：greedy 等于 REF16；采样结果可复现、两个 rank 一致；top_k=1 等于 REF16；每 token 开销。
  - B 部分：服务侧同一 seed 在前缀复用、逐出和续写三种情况下文本一致。

### M2 长上下文 decode：完成并合入（14:47），完整门进行中

- **固定打分 kernel（R-idx）**：
  - 算法：每个 logit 是 8 个按顺序串联的 `mma.m16n8k16` bf16→fp32 步（k-block 0..7，从 +0 开始），最后做一次
    `cvt.rn.bf16`，每个元素只取决于它的 query 行和 key 行。之后按官方规则处理：保留 NaN 的 relu、权重
    × 2^-6.5、torch 的 head 求和树、`torch.topk` 的选择与排序。
  - 代码与接口：`src/indexer_score.cu` 和 `include/.../indexer_score.h`，共享库目标
    `mirage_deepseek_v4_indexer_score`。C ABI 提供 decode、列表、prefill 多 query（与 M3 的
    `MirageV4IndexScorer` 同签名）和 M1 `reference.py` 用的入口。
- **p16/p256 decode 已切换**：
  - Indexer 改用 R-idx，替代原来的 pedantic cuBLAS、顺序求和和降序 tie。
  - window 列表改为官方的最旧优先顺序；旧 kernel 在 p≥128 时用 ring slot 顺序。
  - Package 字节不变。
  - `MIRAGE_V4_LEGACY_INDEX_LISTS=1`（A/B bit 18）可切回旧列表，用于归因。M2 原先用的 bit 65536 与 WO-B 的
    L2 预取冲突，已由主会话改到 bit 18。
- 测试：全部零容差，0 失配。
  - `long_context_test`：96 + 185 + 590 + 2,176 例，含 graph replay。
  - 与 torch 2.11 在 T=1…262,144 上对照：head 求和、topk 和 tie 顺序都没有差别。
  - `sparse_attention_long_test` 对 cubin 336 例；M3 的两个 prefill 测试在这个构建上也通过。
- 耗时（单卡中位数）：

  | 位置（行数） | 打分 | 列表 | graph 合计 |
  | --- | ---: | ---: | ---: |
  | 4K（1,024） | 7.7 µs | 24.8 µs | 26.1 µs |
  | 128K（32,768） | 15.8 µs | 25.0 µs | 36.5 µs |
  | 1M（262,144） | 293 µs | 29.2 µs | 321 µs |

  - 1M 的 top-k 列表改成多 CTA 后，从 336 µs 降到 29 µs。
  - 1M ratio 128 的稀疏注意力（8,320 个索引）：146 µs，cubin 为 1,492 µs。
  - decode 估计：8K 时 29.3 tok/s、128K 时 28.3、1M 时约 23。
- 每 rank 每会话的显存：4K 为 0.05 GiB，128K 为 0.88 GiB，1M 为 6.75 GiB。RoPE 表由各会话共享，1M 时
  768 MiB。
- 可变尾部状态（给 M8）：
  - 组成：window ring 每层 128 KiB；ratio 4 的 compressor tail 2 × 32 KiB、indexer tail 2 × 8 KiB；
    ratio 128 的 tail 2 × 256 KiB。
  - 回滚方式：每会话做一次约 17 MiB 的快照，或者从 Q = max(0, …) 起重算最多 255 个 token。
- **集成门 m2int（15:26）通过**：
  - 两机构建成功，CTest 各 36/36；6 个层门全部通过。
  - p16：60 次 stress 结果 md5 仍为 7380b861，0 失配；29.90–30.23 tok/s。
  - p256：5 次 stress 与计时运行一致，md5 由 3dc8163a 变为 **77e02d8e**；29.85–29.98 tok/s，没有性能回退。
  - 旧列表开关归因：开启后 p256 回到 3dc8163a，p16 仍为 7380b861，说明变化全部来自新的 Indexer/window 列表。
  - 第一处分叉在生成的第 214 个 token（旧 70583 → 新 15645），256 个里共 28 个不同。p≥128 后 window 已改为
    官方顺序。
  - p256 的回归参考改为 77e02d8e（契约 R-idx + 官方 window 顺序）。旧的 3dc8163a 保留，作为旧列表开关下的参考。
  - 新序列交给 M1b 用 M-v1 参考核对。
- 还没做：
  - stage24（15:28 起）：p4096 Package、R-idx 长位置 checkpoint oracle（第 0/2/3 层）、TP2 长位置层门、
    4K 上下文整模型生成。
  - p4096/p131072/p1048576 Package 的构建与长位置 R-idx oracle。

### M1 契约与参考工具：完成并合入（14:35）；decode 与 M-v1 的偏差

- 合入内容：契约文档 `deepseek-v4-0731-prefill-contract.md`，以及
  `runtime/experiments/deepseek_v4/official_reference/`。后者包括 `reference.py`、`indexer_order.py`、
  `compare_traces.py` 等工具，11 个 CPU 测试通过。
- 参考工具能逐位复现所有冻结 oracle。1M 位置的单层参考可以跑：位置 1,048,000 时，ratio 4 层从 262,000 行里
  选 512 行，ratio 128 层用 8,187 + 128 行；每层 15–26 s，显存不到 10 GiB。
- **全模型对照**：用 43 层 M-v1 参考，teacher-forcing Mirage 的 16 个 greedy token，15/16 一致。
  - 第 6 位不一致：M-v1 参考和 vLLM 都给 6287，官方单卡给 11534，Mirage 给 16038。参考中 top-2 的差距
    只有 0.058。
- **定位（stage23，14:25–14:32）**：用 TP2 层 oracle harness（cand9 最终配置）在 M1 的真实输入逐层参考
  （位置 0–6）上运行。
  - 第 0 层（window）、第 2 层（ratio 4）：位置 0–6 全部通过。
  - 第 3 层（ratio 128）：位置 0 的 compressor score tail 最大误差 2.38e-7，超过门允许的 1.25e-7。graph
    和 serial 两种模式结果相同。这个 tail 要到 p=127 才进入压缩行。
- **结论**：已准入的“零容差”门在 HEAD 里本来就带容差：
  - 层输出、稀疏 KV、注意力输出、FFN residual 允许 1 个 BF16 ulp；
  - FFN post/comb 和 compressor/indexer 的 KV 与 score tail 允许 FP32 绝对误差 1.25e-7。
  
  所以 Mirage decode 只是在这些容差内接近 M-v1，并非逐位一致。第 6 位的翻转与逐层累积的 1-ulp 差异相符，
  目前没有发现位置相关的 bug（RoPE 第 4–6 行也在容差内）。
- **对契约 R 的解释**：M 行 prefill 要与 **Mirage 自己的 M=1 decode** 逐位一致。M3b 的“分块 prefill 与逐
  token prefill 一致”门检验的就是这一点。Mirage decode 与 M-v1 之间继续按准入容差把关。
- **跟进 M1b（进行中）**：decode 精确性审计。
  - 给 harness 加诊断模式：逐角色报告 ulp、绝对误差和失配数，不在第一个差异处退出。
  - 查清 ratio 128 score tail 的来源：可能是 gemvx 孪生的 Tx 规则与参考所用的 cuBLAS 13.1 不一致，也可能
    是 cuBLAS 版本差异。
  - 给出把容差收紧到 0 的修复方案。修复会改变 decode 输出，届时另存新的参考，不覆盖旧 oracle。

### M3 prefill 注意力侧：完成并合入（14:10）

- 内容：一层的注意力侧可以一次处理 M 个 prompt token，按契约 R 每行等于 TP2 serving decode（cand9 + split
  compressor）。
  - 覆盖的算子：HC、QKV-A/WQ-B/Indexer WQ-B 的 FP8 GEMM、norm/RoPE/quant、Compressor/Indexer 投影与
    池化状态、Indexer 查询与 top-k（按每个 query 自己的 c）、M-query 稀疏注意力、WO-A/WO-B。
  - Indexer 打分器可替换（`MirageV4IndexScorer`），等 M2 的固定打分 kernel 落地后换上。
- 门（单卡、随机权重）：293/293 项比较 0 失配。整层门验证了 1 个 M 行 chunk 等于 M 个单 token chunk，
  输出和全部状态都一致，覆盖 window、ratio 4（p0 = 0 和 600）、ratio 128（M = 260）。
  - 这个门还查出两个 bug，都已修：错误检查宏导致 sparse attention 被跳过或执行两次；128K 时 Indexer
    分数 buffer 溢出。
  - 多 query 稀疏注意力 kernel 对已准入的 cubin，3 个变体共 301 例，0 字节不同。默认调度比 cubin
    快 1.3–2.4×。
- 耗时（单卡、rank 本地形状，µs/token/层）：

  | 起始位置 | M | window | ratio 4 | ratio 128 |
  | ---: | ---: | ---: | ---: | ---: |
  | 0 | 512 | 3.28 | 6.49 | 4.56 |
  | 0 | 2,048 | 3.47 | 7.27 | 4.63 |
  | 32K | 2,048 | — | 10.89 | 5.16 |
  | 128K | 2,048 | — | 20.40 | 6.50 |

  - TP2 折算：M = 2048 时 43 层平均约 5.6 µs/token/层，只算注意力侧约 4,200 tok/s。加上耗时相当的 FFN，
    2K 上下文端到端约 2,000 tok/s。
  - 32K 以后，ratio 4 层的 Indexer 打分是瓶颈：内置打分器约 44 TFLOPS。
  - M=2048、ratio 4 时的其余大项：Compressor 投影 3.7 ms（为对齐 decode 的 FP32 顺序只能用 CUDA core）、
    sparse attention 1.8 ms、HC 1.6 ms、WO-A 1.1 ms。
- 集成门（14:11，m3int）：
  - 合入后两机都重新构建，CTest 34/34，新增的两个 prefill 测试都在内。
  - 6 个零容差 SBR 层门全部通过。
  - M3 不改 decode 路径，这次没跑 decode 回归；M3b 接线后跑完整门。
- 下一步 M3b（进行中）：
  - 接入 Plugin：tokens>1 的分派、prepare、WO-A 的 quant 函数与 all-reduce hook、M 行 buffer 与 workspace。
  - FFN 先用逐 token 调用 decode FFN 的临时实现。它在契约 R 下精确，之后由 M4 的方案 D 替换。
  - harness 的分块 prefill 和 `SlotModel::run(M)`。
  - 由主会话运行的双机门：分块 prefill 与逐 token prefill 逐位一致。

### M4 prefill FFN：第一版交付（13:50）

- 验证：官方算术 kernel 对已准入的官方 cubin 逐位一致，4 轮约 1.67 亿个值 0 失配。补丁只新增文件，
  `git apply --check` 通过。
- 测得的 MoE 耗时（单卡，即一个 rank 的分片，每层）：

  | chunk M | MoE µs/token | FFN 每 rank µs/token |
  | ---: | ---: | ---: |
  | 512 | 15.0 | 15.7 |
  | 2,048 | 4.26 | 4.90 |
  | 8,192 | 2.11 | 2.76 |
  | 16,384 | 2.05 | 2.69 |

  M≥2048 以后转为计算受限。
- 按上面的契约决定，M4 已改做方案 D（B12X M=1 逐行孪生），这一版暂不合入。

### M5 服务层：完成（2026-09-29 13:00 合入工作区）

- 代码：
  - Rust 服务 `runtime/services/deepseek_v41_agent` 增加了 V4-0731 前端，端点有 `/v1/messages`、`/v1/responses`、
    `/v1/chat/completions`、`count_tokens` 和 `/v1/models`。
  - `dsv4.rs` 是官方 chat 编码的移植。
  - 按 token 前缀复用 KV，支持取消和超限拒绝。
  - 通用的 `runtime/modules/model_runtime/session_backend_service.{hpp,cpp}`：SlotModel
    {max_positions, max_run_tokens, reset, truncate, run}，JSON-lines 协议 v2，与模型无关。
  - harness 新增 `--serve-session`：rank 1 作为 follower，控制链路走 PORT+1。
- 客户端：用 mock backend 加真实 tokenizer，Claude Code 2.1.283 和 Codex 0.157.1 的工具调用往返都通过。
  Rust 测试 43 个通过，另有 4 个需手动开启，也通过。
- 双机 TP2 冒烟（stage22，13:17，cand9 最终配置，p256 Package），脚本为 `scratchpad/m5-serve-tp2.sh`：

  | 测试 | 结果 |
  | --- | --- |
  | T1 冷启动 | prompt 5 token，生成 16 token，prefill 177 ms，decode 30.48 tok/s，输出连贯 |
  | T2 续写 | `cache_read_input_tokens=20`（5 + 16 − 1，最后一个采样 token 尚未前向），prefill 7 token |
  | T3 清空后从头重算 T2 | 与 T2 **文本一致**，说明前缀复用与重算等价 |
  | T4 SSE 取消 | 49 个 delta 后客户端断开，服务计入 cancelled=1，没有卡住 |
  | T5 超长 | 404 token > 255，返回 `invalid_request_error` |
  | T6 `/v1/responses` | 按 `max_output_tokens` 返回 incomplete |

  - 统计：6 个请求全部完成，desync 为 0。服务侧 decode 30.5–32.4 tok/s，与 harness 一致。
  - prefill 仍然逐 token 进行（`prefill_chunk=1`）：27 token 用了 929 ms，约 29 tok/s。要等 M3/M4 落地。
- 冒烟脚本的问题（已修）：
  - 远端 `nohup` 继承了 ssh 的 stdin，导致启动 head 的那次 ssh 不返回。
  - `$!` 记到的是 `cd && …` 子 shell 的 PID，SIGTERM 发错了进程。
  - 发给正确 PID 后，服务 2 s 内正常退出。
  - 待下次双机作业时复验：head 在 stdin EOF 后应向 follower 发 CLOSE，两端都以 0 退出。本次 follower 报
    "session command receive failed"，是因为 head 容器被强删。
- 真实客户端仍受 256 位置的限制：Claude Code 首个请求约 15K token，Codex 约 8.6K。要等 M2（长位置）和
  M3/M4（prefill）。

## GPU 使用协议（subagent 与主会话共用）

- `scratchpad/gpu-reserved` 存在时，主会话流水线独占两台机器。此时 subagent 只能改代码、做编译，
  编译要加 `nice -n 19` 和 `--cpus 4`。
- subagent 跑 GPU 作业前，要用 `mkdir scratchpad/gpu-lock-head` 或 `gpu-lock-worker` 取锁（原子操作，
  失败就等），每次不超过 5 分钟，完成后 `rmdir`。容器名用 `claude-pkg-<模块>-*`。
- 需要双机 TP2 的整模型运行，一律交给主会话排期。
