# Runtime I/O 审查：数值、口径与条件下界复核

日期：2026-09-07。独立复核后由 Main 逐条阅读源码并收敛。没有新 GPU、NVMe、hash 吞吐或远端实验，没有修改 Runtime 或原 review。数学复算不是新的性能测量；Main 另将文末采纳决定写回执行计划。

结论：原文的历史 I/O 数字、753B 全 miss 读量、双盘 80/90/95% 情景和 97.46% 必要复用率算术正确；它们只能约束存储服务需求。最应补充的是 **完整性校验不在该 I/O timer 内，以及缓存命中并不消除 UMA 权重流量**。另需保留逐 owner/逐层关键链和每节点容量约束，不能把条件上界当成预期速度。

本次核验的 [原 review](runtime-io-optimality-review.md) SHA 为 `af399b594ac4baa9c7b61ccff49b0e59598699ac95ec0b3cdf87bcc30f580f60`；后续修改需视为新的文稿身份。

## 1. 原始收据与复算

从 [120-pair 原始报告](../../reports/package-runtime-v1-real-top8-paired.json) 的 `sync.io.samples_ms` 和 `io_uring.io.samples_ms` 重新求中位数，得到以下结果，而非只复制 Markdown 表格：

| 项目 | 原始字段/复算值 | 判断 |
|---|---:|---|
| 历史固定读量 | 201,392,128 B = 8 × 25,174,016 B | 正确；这是 Flash 旧 Block，不是 753B Block |
| sync I/O p50 | 16.790950 ms | 原文 16.7910 正确 |
| io_uring I/O p50 | 13.870650 ms | 原文 13.8707 正确 |
| 有利相邻布局 I/O p50 | 13.5509625 ms | 原文 13.5510 正确 |
| 固定字节数 / io_uring p50 | 14.51929996 GB/s | 十进制 GB；不是 GiB/s |
| 固定字节数 / 相邻布局 p50 | 14.86183199 GB/s | 正确 |
| 从实际布局到相邻布局的时间减少 | 2.3047766% | 原文约 2.30% 正确 |
| 同一变化的吞吐增加 | 2.3591498% | 不应把时间降幅与吞吐增幅写成严格相同 |

[历史契约](../../reports/package-runtime-v1-contracts.json) 给出 288 Experts、8 slots、25,174,016 B/slot；[storage-ceiling 原始报告](../../reports/package-runtime-v1-storage-ceiling.json) 给出一个物理 NVMe、两个 owner packs、实际 demand 的 owner read split 为 6:2。两个文件 owner **不是**两盘或两台机器。相邻布局诊断只有 30 轮；不能与 120-pair 实际路由结果当作同一配对统计检验。

两个 engine 均设置 `activation_prewarm_blocks=8`。另一个 [30-run 原始报告](../../reports/package-runtime-v1-real-top8.json) 的 Activation 预热 p50 为 23.07125 ms，之后 demand 仍读 8 块、warm demand 读 0 块。因此“cold Expert”不等于未经 I/O 预处理的设备；13.87 ms 不能代表启动加首请求。不同分布的中位数相加也不是已测的总时延 p50。原文关于约 7 GB catalog、控制器 cache 未声明清空、长期带宽未验证的限制应保留。

## 2. 753B 的存储式子与双盘表

[FP8 inspection](../../reports/glm53-753b-fp8-inspection.json) 给出 75 routed 层、每层 256 Experts、Top-8，共 19,200 个 Expert Key。[实际 layer3/expert0 Package Oracle](../../reports/glm53-753b-layer3-expert0-package-oracle.json) 给出最终 `stored_bytes=useful_bytes=38,043,648`，四个 operand 的 bytes 相加也是此值。由固定格式、batch-1、每输出 token 遍历 75 层且不做跨 token 权重摊销，得到：

\[
D_0=75\times8\times38{,}043{,}648=22{,}826{,}188{,}800\ \mathrm{B/token}.
\]

这里采用最终可执行 Block，而非 inspection 中每 Expert 的 source bytes 37,757,952；没有把 source 与编译后 scale 布局混用。将一个实测 Block 的字节数用于所有同格式 Experts 是结构推导，不是全部 19,200 块均已完成原生数值验收。

仅假设两块独立盘各能持续提供历史 `B=14.51929996 GB/s`、实际 miss bytes 理想分担、无额外读量 `w=0`：

| 跨需求避免新读的字节比例 h | 新读 B/token | 存储上界 token/s |
|---:|---:|---:|
| 80% | 4,565,237,760 | 6.3608078 |
| 90% | 2,282,618,880 | 12.7216156 |
| 95% | 1,141,309,440 | 25.4432312 |

\[
h_{50}\ge1-\frac{2B}{50D_0}=0.9745567688.
\]

故 97.46% 正确；等价于每输出 token 平均最多新读约 15.266 个当前 Block。它不是 50 token/s 的充分条件，80/90/95% 也不是双盘效率、预测命中或实测复用率。14.5 GB/s 是历史负载的有效 payload 带宽，不是对全量长期介质吞吐的保证。

## 3. h、就绪率、物理读量须分账

原文已正确区分“预先读好”和“避免再读”：一次预取、一次使用仍需计一次读取。此处物理读量的计量层应明确为 Runtime 提交/完成的权重读取字节，不是未观测的 SSD 内部 NAND 流量。aligned read amplification、重复读取、无用预取及重试均须进入同一账本；不能把设备内部 cache hit 当成 Expert Arena 的跨需求复用。

`q=h+(1-h)p` 在原文例子的串行、等大小 Block、无预取挤出条件下成立，但还隐含：h 对应到达前已经 Ready 的复用部分，不含尚在 Loading 的合并请求。源码 [acquire](../../runtime/src/package_runtime.cpp#L868) 区分 Ready lease 与 Loading reservation/coalesced fault：后者避免重复发读，但到达时并未就绪。未来多会话/并发回放不能把全局“少发一次读”的比例直接代作 q 的基线。应分别记 `ready-at-arrival`、在途合并、跨需求复用和预取及时率。

容量同样不能推出复用率：每层留 24 个 Expert 只规定能存多少，不能推出会话路由有 80% 重用。稳定使用固定 Top-8 与持续换新 Expert 的 trace，可以在同一容量下得到完全不同的结果。

## 4. 完整 Expert Fault 不等于 io.elapsed

Main 指出的计时遗漏经源码核实成立：[package_runtime.cpp:917–965](../../runtime/src/package_runtime.cpp#L917) 先执行 `read_batch`，将 `batch.elapsed_ns` 保存为 `context.io_elapsed_ns`，随后才检查每条 completion；启用 `fault_integrity=sha256` 时，再对每个完整 `request.bytes` 调用 `digest_matches`。发布位于这段处理之后。[sha256.cpp](../../runtime/src/sha256.cpp#L45) 实际遍历消息并执行 SHA-256 压缩，不是只检查已缓存的摘要字段。

因此在当前串行调用路径，完整 fault 还包含排队/元数据检查、校验和发布，不能把 14.519 GB/s 称为完整 ExpertFault 吞吐。CPU 完整性校验也消耗计算与内存读取资源。**本次没有真实 hash 带宽数据，不提供 hash ms、总 fault GB/s 或预计加速倍数。** 保留完整性门是约束，不建议以关闭校验换速度。

[历史单层原始样本](../../reports/package-runtime-v1-layer.json) 分别记录 `cold_read_ms_total=13.8243`、`cold_materialize_ms_total=13.8292`、`cold_exposed_ms_total=15.6228`，且 `fault_path_weight_copy_h2d_calls=0`。它们属于旧 runtime-tree 的一个样本，不能拿差值推断当前 SHA 路径耗时，也不能与 120-pair I/O p50 混为同一分布。

## 5. 应补充的 UMA 条件约束

Expert 已缓存于 UMA，只免去了 NVMe 重读，不等于免去 GPU 对矩阵权重的片外读取。实际 Block 的两个 FP8 矩阵为 25,165,824 和 12,582,912 B；只计矩阵、不含 SF、Resident Core、KV、activation、读盘写入 UMA 或 hash 读取：

\[
D_{\rm matrix}=600\times(25{,}165{,}824+12{,}582{,}912)
=22{,}649{,}241{,}600\ \mathrm{B/token}.
\]

NVIDIA 官方给出每台 273 GB/s LPDDR5x 带宽。若每个矩阵每输出 token 至少完整读取一次 UMA、没有 multi-token 摊销或足以避免这些读取的跨 token 片上缓存持留，并乐观地让两个 owner 各自用满带宽且负载平衡，则仅 routed 矩阵的条件上界为：单台 **12.0534 token/s**，双台 **24.1068 token/s**。50 token/s 对应矩阵流量约 **1.13246 TB/s**。这些都是数据量/规格复算，不是新硬件实测。[NVIDIA DGX Spark 硬件规格](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)

这使原文的 95% 复用、25.44 token/s 存储情景还需接受另一道约束；提高到 97.46% 物理复用也不会自动消除此约束。真实带宽还会与 CPU 校验、I/O 写入及其他运算争用。

**不是严格的“硬件不可能”证明。** 精确片外 bytes/输出 token、L2/其他片上 cache 的跨 token 作用均未实测；若改变批处理/验证摊销，分母也必须重建。更一般应使用实际片外矩阵字节及其他流量，而不是无条件等同 D_matrix。也不能把 21.91 GB Resident operand 总容量全部算成每 token 的必读字节——例如 embedding 只消费所需行。这里只给有明确假设的筛查约束，不预测完整模型可以达到 24.1 token/s。

## 6. 单节点容量、双节点容量与关键链

[用于本次复算的 FP8 Plan 快照](../../reports/glm53-753b-dense-workspace-model-plan-contracts.json) 给出 Resident operand 21,909,778,432 B，约 20.4051 GiB；这是结构账本，不是全模型峰值验收。[96 GiB 门](../plans/glm53-753b-native-execution-workplan.md) 是单节点 Runtime/UMA 预算，不能直接用作两台聚合缓存。

| 明确的容量情景 | 复算 |
|---|---|
| 单台 64 GiB Arena | floor(64 GiB / Block) = 1,806 块 |
| 单台 64 GiB Arena + 完整 Resident | 84.4051 GiB；96 GiB 内余 11.5949 GiB，尚需支付 KV/workspace/其他 Runtime 分配 |
| 两台合计每层 24 块，75 层 | 总计 1,800 块；均分每台 900 块，占 31.8878 GiB |
| 上一情景每台复制完整 Resident | 每台余 43.7071 GiB，仍需各自满足完整账本 |
| 两台各 64 GiB Arena | 总计 3,612 块，约每层 48.16 块；不是总计 24 块/层 |

这些容量式子没有混入官方标注的 128 GB 与 GiB，也没有将同一个 mapped Arena 重复计算。跨机复制的 Resident、远程 owner 的权重、KV/transport 工作区必须按实际放置逐台核算。聚合空闲容量不是自动统一地址空间，聚合存储带宽也不是单节点资源。

存储层至少同时满足每个 owner 的约束：`r <= min_o(B_o / D_o)`。总式 `(B1+B2)/(D1+D2)` 可以是合法但很松的上界。进一步，在没有提前读取、下一层 route 依赖前层完成时：

\[
T_{\rm token}\ge\sum_l\max_o\frac{D_{l,o}}{B_o}
\]

还未加入非重叠计算、同步和网络。例如每层 miss 全在一台盘、相邻层轮换 owner，整 token 的 owner bytes 虽相等，仍没有两盘同时为同层服务。提前预取会改变这个逐层求和条件，不能把该式无条件套用到已流水化方案。当前 [ModelRuntime](../../runtime/modules/model_runtime/model_runtime.cpp#L1219) 的 node complete、[routed acquire](../../runtime/modules/model_runtime/model_runtime.cpp#L1262)、[完成后 release](../../runtime/modules/model_runtime/model_runtime.cpp#L1369) 支持对现状保留关键链约束。

## 7. LRU 反例及读量下界

原文的 C+1 反例有效：等大小块、容量 C≥2、顺序单块访问、重复同一 C+1 周期且允许淘汰时，LRU 稳态全部 miss；固定保留 C−1 块、余下一个槽交替读两块，每周期只需 2 次读取。这只证明 LRU 并非所有序列最优，**没有证明该固定保留策略就是 OPT**；冷填充也不能省略。

实际 [Arena 淘汰](../../runtime/src/arena.cpp#L38) 只选择未 pin 的 Ready slot；Loading 不可淘汰。[acquire](../../runtime/src/package_runtime.cpp#L868) 先保留全部 Ready/Loading demand，要求完整 Demand Set 最终可容纳。[prefetch](../../runtime/src/package_runtime.cpp#L1149) 不淘汰已有 Ready 页面。因此不能把单页 C+1 的 miss 数直接宣称为 Top-8、Lease、多会话 trace 的可实现收益。回放须固定这些约束、初始状态、equal-size/byte 口径和是否允许 bypass/预读。

可补两个不依赖预测准确率的读量下界：

- 从空 cache、无未记账在途读取开始，一个窗口中所有不同 Expert Key 的完整 Block 至少各读一次；预取只移动付款时间。
- 给定窗口初始 resident 集 R0，必需读量至少为 `sum(bytes(e) for e in window_union - R0)`；只知道初始可用容量 A 时可放松为 `max(0, union_bytes - A)`。每 owner 应分别应用；有淘汰/再用及 pin 限制时真实读量还可更高。

这是指定边界和初始状态下的 compulsory-read 下界，不是“整请求 union 必须同时驻留”的要求，也不能凭 union 大就否定按层/slice 的复用。

## 8. 文稿吸收优先级

1. **P1：** 保留存储表，但紧随其后补 UMA 的有条件矩阵流量约束，并明确 97.46% 只是存储必要条件；不能只优化 NVMe/cache 就据此承诺 50 token/s。
2. **P1：** 将 io.elapsed、hash、完整 fault、暴露等待和完整 token 时间分账；补历史 8-block 预热前提，不虚构当前 hash 带宽。
3. **P2：** 将双盘表明确为独立 owner 理想情景；配合逐 owner/逐层关键链以及每节点 96 GiB 账本。初始 cache 与未记账预取必须进入 trace 边界。
4. **P2：** q 公式加上无 Loading 合并等限定；保留 LRU 反例，但不赋予它实际路由收益或 OPT 最优性的含义。
5. **P3：** 若复用布局差作为定量收益，区分 2.3048% 时间减少和 2.3591% 吞吐增加。没有证据要求推翻现有单盘实现或新增 I/O 框架。

以上是研究文稿的复核优先级。用户随后明确允许实验方向与代码调整；Main 的实际采纳范围如下。它不改变数值/完整性门，也不将性能推导当作完整模型验收。

## 9. Main 源码复核与采纳决定

原文五条实现判断成立，但保留以下准确口径：

- Arena 是逻辑访问时钟的 LRU；fault 开始、发布、acquire 和 claim 都会更新时钟，并非 GPU 最后访问时间。[arena.cpp](../../runtime/src/arena.cpp#L23)
- 串行锁限定于同一个 PackageRuntime/IoEngine，并非所有 Runtime 全局串行。`acquire` 先发布自己已验证的新页面，再等待别的调用正在加载的页面，最后返回完整 Lease Set。[自身发布与合并等待](../../runtime/src/package_runtime.cpp#L967)
- `complete` 等待的是 Session stream 的事件，不是 device-wide synchronize；但它仍阻止该 CPU 线程提前提交后续节点。[Runtime](../../runtime/modules/model_runtime/model_runtime.cpp#L287)、[事件轮询](../../runtime/modules/model_runtime/cuda/cuda_execution_platform.cpp#L225)
- `prefetch` 不只占用空 Arena slot，也占用与真实 demand 共用的有限 context 池。直接加后台线程可能让真实 `acquire` 因没有 context 而失败；需要同时约束 context、Arena、在途字节和 I/O 优先级，而非只增加队列深度。[prefetch 取 context](../../runtime/src/package_runtime.cpp#L1069)、[demand 容量拒绝](../../runtime/src/package_runtime.cpp#L771)
- 历史 14.5 GB/s 收据链没有闭合当时的 fault-integrity 设置。当前代码的 timer 不含两个 I/O 锁的取得等待，也不含读后可选 SHA、发布和 coalesced 等待；不能从该带宽反推当时未启用 hash。[外层计时](../../runtime/src/package_runtime.cpp#L917)、[engine 计时](../../runtime/src/io_uring_direct_engine.cpp#L69)
- 映射/注册主要是启动成本；Page Table 只修改相关 entry，不是每次拷贝整表。Resident-only loader 还有整 pack 与逐 view 的哈希扫描，必须与长期 decode 的 fault 成本分账。[Arena 初始化](../../runtime/src/package_runtime.cpp#L331)、[页面发布](../../runtime/src/package_runtime.cpp#L54)、[Resident loader](../../runtime/modules/model_runtime/model_package_loader.cpp#L343)

**采纳：工作集、真实读量与完整时间账的分析前移，不必等 730GB 全量 Build。** 先用已有 trace 验证工具和计量方法，再对冻结官方参考取得有时间/空间预算的完整路由样本。现有 0..6 层短 trace、旧 Flash/EXL3 数据或重复 FFN fixture 都不能外推为本 Target 的全层复用率。分析不足时标 unknown，不用假设 80%/95% 来决定实现。

保留已验证的同步 Exact Mode 作为 A/B 控制，而非不可修改的最终架构。允许在原有 seam 内替换缓存和调度实现，必要的接口修正仍并入 v1；不为已有代码量辩护，也不为追求“重写”而丢掉可用基线。

可执行优先级：

1. 先记录完整 `demand → Ready/Lease` 与 token 时间账，分离锁等待、I/O、同一完整性策略下的校验、发布、GPU 和暴露等待。若校验支配开销，再比较保持同一 SHA-256 结果与损坏拒绝行为的加速实现；不通过关闭校验制造收益。
2. 以同一 trace、真实容量、初始 cache、pin/loading 约束比较 LRU 与层/会话热度保留；再用有截止时间的回放分别评估预取及其组合。预测器必须和其调度成本一起评估，不能沿用无时间轴的 coverage 作为就绪率。
3. 代表层准确基线后，先评估纯设备节点的连续提交，再评估 shared-compute 与 I/O 重叠。当前 shared 节点还消费 `routed_output` 并执行最终加法，不能整个前移；最小方向是 Adapter/私有 Plugin 分开 shared-compute 和 late-add，保持原舍入与加法顺序。先用同一 GPU stream 研究读算重叠，不必先做 GPU 多 stream 并行。[Plan](../../src/mirage/adapters/glm_moe_dsa_plan.py#L910)、[shared 的最后加法](../../runtime/backends/glm_moe_dsa_resident/src/shared_executor.cpp#L93)
4. 稳定 demand 优先和有界生命周期后再接持续预取；部分 Expert 就绪先算比上述改动需要更多接口工作。部分结果按原 route ordinal 存放，最后按原顺序归约，不能按磁盘完成顺序累加。取消不是允许释放仍被 I/O/GPU 使用的槽位。[当前完整集 Interface](../../runtime/modules/model_runtime/runtime_ports.hpp#L104)、[归约](../../runtime/backends/deepgemm_aot/routed/cuda/routed_m1_glue.cu#L192)

SPDK/GDS 暂不作为优先重写理由：SPDK 的设备绑定/队列模型不是 ext4 读函数的无条件替换；GDS 的路径和收益需按实际内存类型验证。当前 UMA 路径已避免权重 H2D，不存在已证明可再省去的一次同类拷贝。[SPDK](https://spdk.io/doc/userspace.html)、[GDS](https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html)、[Spark UMA](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/overview.html)

本轮只采纳研究结论和推进次序，没有实现预测器、重写 I/O、训练模型或宣称任何新加速。完整 layers 0/3/6、全量构建和连续生成仍分别需要原验收。

### 关键收据身份

| 原始文件 | SHA-256 |
|---|---|
| `package-runtime-v1-real-top8-paired.json` | `c64d7cbad9d5838f518168eeffb473fb4eeffd9ad099303d8463846b475f8147` |
| `package-runtime-v1-storage-ceiling.json` | `c62451fad33db434b3220741d77b87f639bd5e73ef2d63aa3c9bf1819bedaa8e` |
| `glm53-753b-fp8-inspection.json` | `1a9bcd67e37ba8431085023d58fdab21109030e8b5d0e8ff93193cccd349a07a` |
| `glm53-753b-layer3-expert0-package-oracle.json` | `40d1d4009d18c9338b613ed10a2607fad67b0b2a28c58f580dfa50fde12f3301` |
| `glm53-753b-dense-workspace-model-plan-contracts.json` | `4e8ec2ffdbf76c72c5f4c6ce7a702fb1cd25659fbded7d16274e93a9aefd4ffa` |
