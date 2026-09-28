# GLM-5.3：N 节点契约、双节点执行与性能闭环

2026-09-13 当前主线已恢复，active Goal 为“推进多机 glm 大模型的正常工作”。
执行顺序与本轮验收见[多机正常执行计划](glm53-multinode-normal-operation.md)。
已完成fresh双机完整旧参考重验，并在修复阻碍正常生成的详细记录容量限制。
下文保留此前D0–D6的历史状态/门槛；未达成项不因主线恢复而自动通过。

状态：2026-09-11，**按用户最新明确指令暂停继续微优化**。此前结果与未完成门原样保留，不将本计划标为完成，也不再为追逐同引擎单/双机20%指标启动新小实验。

当前优先级已改为[完整常驻模型与vLLM的执行效率对照](fully-resident-engine-comparison.md)：先在相同硬件、相同完整官方模型与精度下去掉容量/权重换入变量，定位主要差距，再决定改什么。以下工程路线是历史计划，不授权自动续跑其后续NODELAY、device、E3/E4等实验。753B Package与参考仍保留为以后容量验证，不重建或删除。

本计划接续已通过的 [F1–F6](../../reports/glm53-753b-full-target-bringup/final-acceptance.md)，不重新打开其已闭合证据，也不把原 M4/M5/M6/F7 未完成项标为通过。

## 历史执行顺序（已暂停）：工程优化先于有损或预测

2026-09-11 用户明确暂不做专家跳过/替换、减少 Top-K 或再量化。真实 Router
选择的全部 Expert 必须执行；后续预测只提供预取建议，不能替代缺失需求。
保留现有 seam，优先复用已存在的实现，不新增调度框架或提前重建完整权重包。

| 顺序 | 最小改动 | 验收与停止条件 |
|---|---|---|
| E1 并行 I/O | 保持同 ELF/AOT、1848/2416 槽、retained-FD、输入与 reset；先切已有 `io-uring-direct`，fixed files 开、fixed buffers 关 | 先真实 I/O 准入与一次全捕获数值/Lease 核对，再至少三组 fresh-process 交错 A/B；报告读量、owner acquire、prefill/decode p50/p95 和资源。不可把配置 queue depth 当实际并发。失败或无收益均留档 |
| E2 消除人为串行 | E1 后按时间线选取部分就绪执行或连续 Resident 的不必要 CPU wait；一次只改一个 | 保持原 route ordinal 归约、workspace 不冲突、I/O/GPU 完成后 Lease 才退役；取消/reset/错误不交付部分输出。沿用冻结数值门 |
| E3 减少本机绕路 | Head 本地 Expert 直接消费已可用设备输入/输出；远端仍走独立 owner | 不把远端指针当本机地址；不增加第二份 Expert 权重缓存；比较同步次数、拷贝与墙钟时间 |
| E4 提升工作复用 | 有界批量 prefill；缓存策略先用真实路由回放，选有收益的最小候选 | 因果计算、数值门、每节点 96 GiB 不变；报告 bytes/token 而非只报命中率。新的 shape/kernel 必须重新数值验收 |

当前实用基线见 [retained-FD 对照](../../reports/glm53-753b-dual-node/d5-retained-fd/README.md)：
关闭全量 capture 后平均 0.889 s/token，短 Prompt/reset 条件下约 1.12 tok/s；
不是长期吞吐或硬件极限。E1 的新同日对照不与旧单轮数字直接拼成三组配对。
E1–E4 是 D5 内的执行切片，不替代 D4/D6 或自动关闭原来的等总缓存双机性能门。

E1结果（2026-09-11）：完整captured Oracle通过，三组fresh-process交错配对均更快；
同日平均decode延迟中位数0.856614→0.738968 s/token，吞吐1.167→1.353 tok/s（+15.92%），
读量/缓存/数值不变。后续可信实验选io_uring+固定文件注册+retained FD，使用记录的限定
syscall容器profile；默认profile拒绝的失败不隐藏。见[E1完整证据](../../reports/glm53-753b-dual-node/d5-engineering-io/README.md)。
尚未达完整D5门；下一项E2先量化1150次逐节点完成屏障与整批I/O等待。

E2a结果（2026-09-11）：稳定每node host参数与合并完成点通过完整数值、生命周期和
Release/san门，但三组有效配对一快两慢，当前中位吞吐1.318→1.283tok/s，无稳定收益。
因此不采用此性能候选，主线恢复E2前源码，保留完整补丁和证据。
见[E2a实验](../../reports/glm53-753b-dual-node/d5-engineering-stream/README.md)。
后续E2b优先真实Router已知需求的部分就绪执行/读取与计算重叠；不新增预测或有损支线。

E2b结果（2026-09-11）：真实Demand的hit先行/连续完成前缀执行已通过shared-entry失败门、
Release/san各14项、Main/独立完整38帧数值及实际Lease检查。三组交错配对均更快，
平均decode延迟中位数0.745870→0.695390s，吞吐1.341→1.438tok/s（+7.26%）；保持
同一6.741GB/token读量、缓存和数学。保留本轮实现作为下个实验候选，E2a仍不启用。
见[E2b证据与范围](../../reports/glm53-753b-dual-node/d5-engineering-overlap/README.md)。
后续按实测推进重复quant/本机绕路与有界批量Prefill；不把本项当D5父门或长上下文SLO完成。

2026-09-11完整门补齐：E2b真实双机SAN已在单独预留检测开销的1848/2048槽下
通过38×566与22800 Lease的Main/独立验收；原2416槽Worker的OOM137完整保留，
不改日常Release配置。[SAN范围](../../reports/glm53-753b-dual-node/d4-e2b-full-sanitized/README.md)。
当前先收敛[等总缓存单/双节点对照](../../reports/glm53-753b-dual-node/d5-equal-cache/plan.md)：
同一ClusterStore/Owner/ELF支持显式N=1，单1848与双924+924，已完成两种模式完整
数值资格和Release/san回归；三组交错已结束，中位decode0.960811→0.819765s，
延迟下降14.68%，三对均快但未达20%门。不得以缓存增容代替并行收益，
不以本项代替尚缺的device与GPU中途失败退役门。

## 不变的边界

- 官方 `zai-org/GLM-5.3` FP8，revision `187fb9fff6319062325ff825627ef6db084d9bc6`，GB10/sm_121；78 主层、19,200 routed Experts。
- Adapter → CUDA-ready Package → Generic ModelRuntime → v1 Plugin → native CUDA。模型维度/精度只在 Adapter 和 Plugin；网络不进入 Package reader。
- 在线不依赖 Python、Torch、vLLM、源 checkpoint、权重 repack 或 JIT；不增加 launch 时 CUDA 分配。Package、Plan、Resident、Plugin ABI 均为 v1。
- 每节点执行内存上限 96 GiB；每个文件系统保留至少 15% 空间。两机内存不可当作同一地址空间相加。
- 保留现有完整 Package、AOT 与数值参考。只复制已编译字节或生成新的机器本地绑定，不重建 730 GB，不改旧 receipt。
- 完整权重哈希在 Build/发布/本机 Binding 闭合；运行期间不可变 Package 的性能实验复用已验 retained FD，逐 Fault SHA 保留作诊断。I/O 长度/身份/generation/Lease 检查不取消；w13 scale footprint 为 192 B，w2 为 64 B。不得引用旧 52 B 的 w2 成功记录。
- 不 commit/push。Main 独占公共 ABI、核心头文件、共享 CMake、集成与真机调度。

## 最小执行方案

Head 执行 Resident Core、真实 Router 和最终归约。固定 owner 表把每个 `(layer, expert)` 分到一个节点；owner 使用自己的 PackageRuntime、磁盘和 Expert Arena 执行本机子集。N 用启动配置表达，首次硬件验收仅声称两个节点。

1. Head 保存真实 Router 的原始 route ordinal、Expert ID 和 FP32 weight。
2. 向每个非空 owner 发送同一 BF16 hidden 和它负责的有序子集；远端不接收本机 CUDA 地址。
3. owner 本地 acquire/校验 Block，复用原 AOT quantize → w13 → SwiGLU → w2；返回逐路**未加权**结果。
4. Head 按原 ordinal 收齐全部结果，再调用现有按顺序 FP32 FMA、最终一次 BF16 舍入的 reduction。

不做 owner 内先求和；不把远端或伪造地址塞入 `RoutedExpertBindingV1.device_block`。现有本地完整 Top-8 校验保持。新增子集入口是后端私有入口，不冒充完整 Plugin launch。本机子集先串行共用已分配 scratch；暂不改 cubin 或 CUDA 数学。

传输先用 POSIX TCP，经实际核验的节点直连网口。仅绑定明确实验地址和获准 peer；启动期校验不可变 Package/Plan/Plugin 身份与会话能力。消息是有界 native 二进制数据，不允许指定任意文件、命令或 kernel。无需集群发现、弹性伸缩或外部服务框架。

## 执行与验收矩阵

| 门 | 实施内容 | 必须保留的可复核证据 |
|---|---|---|
| D0 基线与预算 | 核两机 GPU/网络/磁盘；复用原实际 routes 分析 owner 负载与 cache；分开计 startup、prefill、decode、完整 Fault、hash 和 CUDA | 源码/Package/AOT/参考 pins；实际路由、每层 owner 分布；按最终 Block bytes 计算的逐机预算；网络路径实测。离线 replay 不是命中率或性能实测 |
| D1 契约 | 冻结内部执行 seam、固定 owner 配置和请求/结果身份；本地 reader/Plugin 生命周期不变 | 无 remote CUDA pointer；连接 incarnation、单调 request ID、session/reset 身份、position、layer、ordinal/Expert ID、长度与容量均核验。重复、遗漏、错误 owner、旧响应、超长/截断、断线/超时必须 fail closed；失败不得交付部分 tensor |
| D2 私有 CUDA 子集 | 复用原 Driver primitives，支持空集及不同 owner 分区，不提前归约 | host Release/ASan/UBSan；0/8、1/7、4/4、非连续/乱序 ordinal 及非法输入；真实 Router 输入下每路 w2 与最终 reduction bytes 均与冻结本地路径一致。旧 harness 的 cosine 状态不算新门 |
| D3 真双机单层 | 本地与远端 owner 并行执行，真实本地 Fault/Hit、完成事件和 Lease 退役；Head 收集后原序归约 | 两 GPU 实际活动、两本地 BlockStore/Cache 记录、传输 bytes、各阶段耗时；数值 bit-exact；掉线/取消/旧请求不再污染后续会话；不把远端读文件算双机计算 |
| D4 完整模型 | 接入真实 Package → ModelRuntime；先一个 token，再原固定 Prompt 的 16-token 生成、reset 和 fresh process | 78 层、全部真实路由与关键角色对同一冻结 19-position 参考；输入/greedy/EOS 不变；数值逐字节一致、无首差；各节点资源有界、实际退役。无需重新运行官方 Worker reference |
| D5 性能 | 根据实测优先扩有界 cache、并行 owner dispatch，再针对完整 Fault 的真正瓶颈；只修有收益的点 | 同源码/数学/输入下本机控制与双机候选，至少 3 组交错配对；区分等总缓存的并行收益与增加总缓存的容量收益；分别报告 cold/warm、TTFT、decode、p50/p95、启动和端到端。目标为匹配总缓存时 decode 中位耗时至少下降 20%；未达到如实保留，不改门冒称通过 |
| D6 Main 集成验收 | 完整 diff/许可证/来源 Review，受影响 host/C++ Release/san、CUDA 数值与网络故障回归，记录可重复命令 | 新源/二进制/配置/产物 pins、所有成功及失败切片；无模型逻辑泄漏、无禁用在线依赖、无分配/泄漏回归；逐机 96 GiB/磁盘门。公开文档写明实际范围与性能，不声称 N 机线性扩展 |

D5 同时报告相对旧 **8 槽**基线的实用提速，但不能用“候选缓存更大”的结果冒充等缓存的双机并行收益。旧全序列观测是 22,800 Fault、0 Hit，867,395,174,400 B 文件读取（不是 NAND 流量），有明显可测的缓存优化空间。单次约 40 分钟墙钟含 startup/校验，不直接换算稳态 tok/s。

启动前必须冻结每轮缓存配置、内存预算、输入、重复次数、计时边界与 watchdog。窗口太长时先用真实单层/单 token 测量定位，再运行完整短生成；不得为减少等待降低数值或完整性要求。

## 生命周期与失败规则

- owner 的 page index/generation 只在 owner 本地校验。网络只传逻辑身份和 tensor bytes；本地实际 Lease 必须持续到 CUDA 完成，输出 buffer 必须持续到发送结束。
- `ModelSession::reset()` 会重用 session ID 和 position，因此网络使用不回退的 request sequence 与新的会话 incarnation/epoch；不能仅按 session ID + position 接受结果。
- 请求失败或失联使当前执行失败并退役；不自动重试可能已执行的请求，不静默回退到单机或接受部分 owner 成功。
- session 启动预分配固定容量的传输/结果/workspace、流和事件。短包/未知 enum/整数溢出必须在读取 payload 或 launch 前拒绝。
- 先实现单请求、固定集群；会话并发能力以真实预算和测试为准，不先增加通用 scheduler。

## 文件所有权与协作

| 角色 | 独占修改范围 | 首个交付 |
|---|---|---|
| Main | 公共/核心头文件、Runtime 接入、共享 CMake、计划/集成报告、所有 SSH/GPU | 冻结契约；逐个完整 diff Review；独立构建/真机验收 |
| Numeric agent | 经 Main 授权的 `runtime/backends/deepgemm_aot/routed/` 子集实现和测试，不改 CMake/公共 ABI | 私有子集入口与原完整调用共用执行体，不改 cubin |
| Transport agent | Main 冻结后授权的独立 native transport 实现/测试文件 | 有界 framing、请求身份和故障回归；不改 Package reader/Runtime 核心 |
| Resource agent（按需） | 独立离线 trace/预算分析，不接触线上核心/真机 | 复用既有路由数据给出 owner/cache 候选，不生成新的 reference |

模块没有明确接口/文件所有权时只读审查，不同时编辑共享文件。Main 读完整 diff 后才集成，容器内部使用 `set -eu`，CTest 使用 `--no-tests=error`。

## 暂缓

自动集群管理、TP/跨节点 Attention、Remote CUDA pointer、RDMA/SPDK/GDS 新栈、预测器、改变数值的 grouped/fused kernel、1M 上下文、聊天/API 服务及与本主线无关的广泛基础设施。
静态 owner 不均、TCP 或现有 hash 真正成为瓶颈后，再依据本轮数据决定下一项；不先重写整个引擎。

旧正式 M4/M5/M6/F7 的未完成项继续留在 [Todos](runtime-performance-todos.md)，其全面压力/故障矩阵在本轮双机与性能后安排；本轮新引入的网络和 Lease 安全测试不能后置。
