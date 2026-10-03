# DeepSeek-V4.1-Flash：长上下文与并发总设计

日期：2026-10-03。源码基线：`937180ef08c5f6323968c890af488ca6cdfdd286`。

状态：书面设计已于2026-10-03获用户确认，尚未实施。当前实现、生产配置和客户端窗口尚未改变。本文件确定总体约束、接口方向和验收顺序；各子项目独立形成实现计划、审查、验证后合入 main。首期详细设计见 [双机稳定性与恢复](2026-10-03-spark-stability-design.md)。

## 1. 用户目标与规划假设

用户希望在现有两台 DGX Spark 上运行 DeepSeek-V4.1-Flash：越快越好、每个会话目标 **1,048,576** 总窗口、最低 **524,288**、稳定、支持并发。总窗口包括输入历史与生成空间；主对话、子代理和独立客户端一视同仁。四路合计 1M 或主对话 1M 而子代理仅 128K，均不满足需求。

本设计先按 **4 路活跃会话** 核算，这是规划假设，不是用户已经指定的路数，也不是现有硬件的性能承诺。优先交付每路 1M，再增加活跃路数；容量不足时限制准入、排队或明确拒绝。若采用 512K 档位，必须作为显式、已验收的部署配置公布，不能在请求中静默缩短已承诺的窗口。

数值正确性和主机稳定性是上线约束；速度在满足这些约束后优化。变更必须保持可回退，不因 `intN` 数字更大而晋级。所有后续源码工作从已审查的 main 新建分支，通过后本地合并并清理自己的临时分支；远端推送不在本次授权范围内。

## 2. 现状和已经证实的限制

目前生产为 int12，客户端仍按 128K 使用。已完成的 main 全库修复通过本地功能测试，但未做双机部署验收。旧版本测量得到 16K/64K 场景约 18.49/18.38 token/s；随后 int12 的约 32K 请求期间 Worker 整机失联，连续稳定性验收失败。不能将这些短上下文成绩外推到 512K/1M 或多会话。

当前 Model Plan 的 `max_sessions=1`；服务用主状态和三个备份槽交换设备内存。Rust、stdio 和 C++ 执行链也只让一个完整请求生成完再开始下一项。多开 HTTP 连接不能使两个生成请求交替前进。

若直接将备份槽扩大到 1M，切换一次会发起约 **9.41 GiB/每 rank** 的设备复制，并有两次上下文级同步。该值是代码计算出的复制量，不是耗时实测；读写总线流量还更大。将这种切换放到每个 token 的轮转中会引入显著内存流量。

简单把 `max_sessions` 改为 4 也不是完整方案：当前运行时会复制整套临时缓冲、输出和工作区；V4.1 插件还共享 Engram 缓冲、cuBLAS handle 和其他 scratch，TP2 resident 路径明确拒绝 `tokens != 1`。安全并发和批量计算需要明确的新所有权和接口。

## 3. 方案选择

| 方案 | 优点 | 代价与结论 |
| --- | --- | --- |
| 扩大现有备份槽、请求级串行 | 改动较少，可作为局部容量对照 | 切换复制大，长请求阻塞其他会话；不作为最终并发方案 |
| **各会话状态常驻，共享一条有序执行通道** | 切换只绑定状态；可逐步加入公平调度；先沿用已知数值路径 | 需要拆分内存所有权、图绑定和请求状态机；选为第一条并发实现路线 |
| 直接实现多会话批量 decode/多流并行 | 有机会提高总吞吐 | 新的逐行状态 ABI、内核与共享资源审查范围大；在前一方案稳定后独立推进 |

第一版并发是多个请求交替取得计算机会，仍由一个调度者按相同顺序驱动两个 rank。它改善等待和公平性，不预先承诺总 token/s 增长或多个 CUDA kernel 同时执行。后续批量 decode 才进一步争取吞吐收益。

## 4. 状态与执行资源的边界

**ConversationState** 拥有稳定的逻辑 ID、generation、实际容量、持久 KV/window/tail/index/Engram token 状态、检查点、已提交位置及会话历史。各会话有独立的生存期；重置或取消一项不能破坏另一项。容量、shape 和布局身份必须一致，不能把 512K 分配伪装成 1M view。

**ExecutionLane** 拥有可复用的中间激活、输出 logits、prefill/verify 工作区、流/事件、采样 scratch 和插件临时资源。首版只有一条 lane。内存和必要图资源在 readiness 前完成分配/预热，避免服务中无界增长。

`bind_state` 只能在已提交且设备工作完成的边界调用。它同时更新所有 node input/output/mutable-state 引用、prefill 缓存指针、检查点目标、Engram、容量与位置，并校验 generation。不能只替换 `mutable_state` 指针。绑定失败不得部分发布新的状态，普通切换不得复制历史。

CUDA graph 捕获了地址；换状态指针不自动更新 graph。首版可用 eager 路径做正确性基线，随后选择每状态预建 graph 或经过验证的间接寻址。eager 验证通过不等于性能验收通过；图内存必须计入预算。

prefix fork 是显式操作，只复制有效历史和所需检查点；允许之后研究共享前缀页，但首版不引入分页/COW 子系统。现有 main/side 备份截断与丢失假设不沿用到新状态银行。

## 5. 请求、协议和公平调度

HTTP 协议继续支持 Claude Code 的工具调用与 SSE；内部新增可协商的多请求能力。旧协议客户端只能走串行模式，新前后端必须一致协商，不接受一端并发、另一端仍只解析一个 request ID 的组合。

Rust 端将单一活动路由改为有界、按 request ID 隔离的路由；C++ 将“整个 generate 一次跑完”拆成可恢复的请求状态机。每个状态机保存 prompt 游标、未提交 token、输出计数、采样配置、停止条件和取消标记。一个 conversation 同时只能有一个写入者；不同 conversation 可交替执行。

由 Rust 的单一 scheduler actor 决定下一次 `advance`，C++ 保存权威 cursor 并完成明确授权的工作项；C++ 不再另起一个竞争调度顺序的 FIFO 执行器。首版最多一个 physical advance 在途。先交付 CPU 可验证的 `begin/advance/cancel` cursor 和驱动它到 terminal 的旧 `generate` 兼容 wrapper，再接入多路协议及 GPU 状态。

会话键由受控客户端 namespace、主会话 affinity 和可选的 parent-scoped agent ID 组成。当前共享 API key 不构成多租户隔离；头部中的 affinity 只是复用提示，不能当成认证凭据。缺少 affinity 时使用请求独有身份，不跨请求猜测所有权；同一会话的重叠请求有界排队。槽的独占 lease 跨 yield、背压和取消收尾持有，活跃槽不能被 LRU 淘汰。fork 源的已提交前缀需要版本/lease 保护，不能在源被改写时只凭 digest 认为安全。

四路指全部主会话与子代理合计的四个活跃 cursor。调度按主会话分组轮转，再在组内轮转子代理，避免大量子代理长期挤掉其他主会话；所有 runnable 组和组内请求都有有限 dispatch 次数的服务保证。确切时间仍取决于工作项实测耗时。

Rank 0 唯一决定顺序，命令带 deployment epoch、state ID/generation、operation sequence、起始位置及提交数量；rank 1 在进入 collective 前拒绝旧代或乱序命令。不得让各请求线程自行对两个 rank 发起 collective。

安全让出边界：

- **Decode**：一次完整 scalar forward、采样及双 rank 状态提交之后。
- **Prefill**：一个有界 token chunk 的全部层计算和检查点收尾之后。不能在仅完成一层、其他层仍处于旧位置时绑定另一会话。workspace 容量与调度 chunk 大小分开配置。
- **Speculation**：verify、采样、接受/拒绝及 rollback 完成构成一个事务。首轮并发验收关闭 speculation；以后开启必须在切换前完成事务并证明收益。
- **取消**：先停止安排后续工作，在下一安全边界收尾。运行时硬取消可能使当前状态损坏，不能当成正常时间片切换。真实 CUDA/NCCL 故障需要双 rank 退出并重建。

首版按有界轮转调度，在长 prefill 与短 decode 混合时保证每个 runnable 请求获得工作项；实际 quantum 由实测选择。token 数上限不能保证毫秒级抢占：一次 CUDA 操作或专家 I/O 仍可能阻塞。报告应公布冷缓存条件下最长让出间隔，而不是把配置值当作延迟保证。

慢 SSE 客户端不能持有 lane 等待网络。内部事件、输出字节与排队请求均有上限；超过输出上限取消相应请求，并保留其他请求的进度。客户端断开后的执行资源直到后端取消完成或整个 lane 故障处理完毕才释放。请求 deadline、排队 deadline、取消完成 deadline 与服务故障 watchdog 分开。

协议 reader 自身也要限制单帧分配和聚合排队字节；只在 `getline` 已分配整行后检查长度不构成分配上限。共享 stdout reader 不能阻塞在某个客户端的满队列，terminal/control 消息必须保留容量。HTTP 的 start/prefilled/terminal 事件各发送一次，内部 yield 不重复公开事件或计费。

当前最后一个已输出 token 可能尚未送入模型，durable history/digest 只含实际执行过的 token。cursor 必须保存 pending token 及“已输出/已送入”标志，恢复时不得再次采样、输出或喂入。restore/replay 也需要可恢复的游标；只拆 decode 循环不能解决长历史重建阻塞。

采样使用现有 `(seed, absolute position)` 的 Philox 规则；不能为了隔离而随意将槽 ID 加入随机数键。采样参数、prompt lookup、verify 待提交状态、last-token 检查及统计按请求/会话隔离；调度顺序变化不得改变同一请求的结果。

## 6. 容量预算：可计算，但尚未验证可运行

每 rank 的持久状态大小为：

```text
5,267,456 + 3,208 × capacity 字节
```

当前主状态 + 三个 128K 备份 + 128 MiB swap scratch 合计 4,780,556,288 字节。保留当前 8+4+4+4 共 20 个检查点时，检查点合计 105,349,120 字节，在下面差值中抵消。

| 新的独立常驻布局 | 每 rank 持久状态合计 | 相对当前状态和 swap 的增量 | 若完全从专家缓存释放，约合槽数 |
| --- | ---: | ---: | ---: |
| 4 × 524,288 | 6,748,733,440 B | 1.8330 GiB | 105 |
| 4 × 1,048,576 | 13,476,397,056 B | 8.0986 GiB | 463 |

前提是原主状态并入四状态银行且移除 swap scratch；不能额外保留原 live state 后再分配四份。均匀 512K 档位要有匹配的 Plan/descriptors。此前 9.10 GiB 的数字针对“扩大旧备份槽并继续交换”，不是本方案；两者不能混用。

以上尚未包含新图、调度元数据、额外检查点、批处理与插件私有分配，不能直接据此生成生产 activation。完整准入账本还须覆盖所有 lane/prefill/sampler 工作区、expert demand/stream slots、Engram cache、collective/CUDA context、启动瞬态与主机前端 RSS。

两台分别保留至少 8 GiB 系统余量，沿用并验证 main 中的双 rank 内存保护。专家缓存缩减会增加 SSD 读取，可能降低速度；必须在新容量下重新测量。优先减少活跃会话数而非侵占系统余量，或静默缩短已承诺容量。

## 7. 分项目交付与依赖

| 子项目 | 可独立审查的产物 | 进入下一阶段的条件 |
| --- | --- | --- |
| **S0 稳定性与恢复** | 双机遥测、真实 readiness、进程监督/有限重试、可重复的受监护验证 | 能区分主机与模型进度故障；故障注入通过；家庭环境下基线持续测试通过 |
| **S1 新 main 的双机验收** | 固定构建身份、三项冻结 bit-exact、prefill/verify/16K、真实客户端结果 | 新 main 不破坏原正确性和性能；在 S0 监护下通过 |
| **S2 持久状态与执行通道** | 状态银行、完整绑定、单 lane 及内存账本 | 交错状态与隔离运行等价；切换零历史复制；每路容量准确 |
| **S3 可恢复请求与公平调度** | 有界多路协议、prefill/decode 让出、取消/背压/会话亲和 | 多条 SSE 同时前进；无串槽、无饥饿；双 rank 顺序一致 |
| **S4 512K/1M 验收与性能调优** | 实际长历史、独立子代理、1/2/4 路混合负载报告 | 最低容量、质量/正确性、内存、稳定性和可用性同时通过 |
| **S5 批量 decode** | 逐行 session/position/state ABI、内核、批内采样和路由 | 冻结精确性及长状态等价通过；相同负载实测有益才晋级 |

S2 与 S3 可分别做 CPU/fake-platform 开发与审查；硬件验收依赖 S0、S1。S5 不是把现有 prefill 的多 token 行直接当作多个会话；还需独立设计版本化逐行 ABI、mask、状态寻址及 scratch 所有权。

## 8. 主要源码边界

- `runtime/modules/model_runtime/model_runtime.{hpp,cpp}`：持久状态/lane 布局、全部节点指针绑定、graph 生命周期。
- `src/mirage/adapters/deepseek_v41_plan.py` 及 Plan/activation 校验：状态数量与执行通道数量分离、shape 与完整预算。
- `runtime/experiments/deepseek_v41/serve/v41_session_state.hpp`、`prefill_bindings.*`、`prefill_driver.*`：检查点、容量、绑定、完整 chunk/verify 事务。
- `runtime/modules/model_runtime/session_backend_service.*`：可恢复 request pump；`runtime/modules/tp2_serving/session_replica.hpp`、`tp2_link.*`：有序双 rank 命令。
- `runtime/services/deepseek_v41_agent/src/{engine,session_backend,protocol,v4_service}.rs`：多请求事件路由、会话亲和、准入、SSE、取消与背压。
- `runtime/backends/deepseek_v41_ffn/src/plugin.cpp`：逻辑 state identity、lookahead 失效、共享 scratch 审查；批处理阶段再扩展 `runtime/include/mirage/kernel_plugin.hpp` 及对应内核。

不顺带重写其他模型后端或清理无关实验。通用接口扩展保留旧 Plan 和串行调用的明确兼容路径。

## 9. 验收与报告

**正确性**：保留原三项冻结参考，双机核验；再覆盖 interleave 对照隔离执行、ring/compression/checkpoint 边界、取消和 prefix fork、不同 chunk 划分、随机采样可重复性。冻结用例通过只是这些用例的精确性证据，不能替代整个 1M 路径验证。

**容量**：对 524,288 与 1,048,576 的真实历史写入和边界做验证，容量包括输出预留；不能只把位置计数跳到上限或只看 `/healthz` 的声明。主会话、子代理和独立会话都要测，超限要准确拒绝且不伤及其他历史。

**并发**：1/2/4 路，短 decode 与长 prefill 混合，主/子代理轮转、单客户端慢读/断开、同会话冲突、队列满、其中一路取消。必须观察到多个请求在任一长请求完成前持续取得进度。

**性能**：记录 aggregate useful token/s、各会话 token/s、排队时间、首 token 时间、P50/P95/P99 token 间隔、最大停顿、冷热专家缓存 I/O、额外状态切换耗时。用相同模型/精度/容量/采样/负载比较，固定输入、重复轮次并披露波动；不能用四路总吞吐冒充单路速度。

**稳定与恢复**：先短受监护测试，再 2 小时混合负载，最后 24 小时观察；任何非人为重启、主机失联、未处理模型错误、状态串扰或无法恢复均为失败。分配预热后做重复创建/释放与稳态内存检查；温度、频率、限频、两台内存和可用性一起报告。观察时间不足必须明确写“未完成”，不能预先承诺 24 小时零故障。

**可用性**：用实际请求成功/失败、故障检测延迟、进程重启到首个成功生成时间以及人工恢复时间报告。两台构成一个 TP2 实例，没有热备；整机断电/挂死无法由同一实例保证无中断服务。

每个可部署版本保存源码提交、构建/运行段身份、配置、模型/activation/deployment 摘要、测试证据及成对回退清单。回退可能丢失缓存并中断已开始的流；不得静默重放产生过输出的请求。若回退到旧 int12，必须明确恢复其较低已验证能力，不能继续宣称 512K/1M 已满足。

## 10. 证据与尚待实验的问题

原始容量与只读分析保存在 `/home/developer/.cache/mirage-ops/capacity-design-20261003/` 的 `capacity-estimate.json`、`spark-*-activation-budget.json`、`backend-state-analysis.md` 和 `frontend-concurrency-analysis.md`。完整失联证据见 [稳定性调查记录](../../research/2026-10-03-spark-stability-findings.md)。

尚待实验证实：主机失联根因、完整新布局内存高水位、专家缓存缩减影响、长上下文注意力耗时、prefill quantum 与 SSD 重读的折中、四路可达到的吞吐和响应时间、batch 内核的精确性与收益。这些未知不通过修改配置或空闲温度正常而自动消失。
