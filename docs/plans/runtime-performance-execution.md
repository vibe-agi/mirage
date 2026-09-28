# Mirage：Exact 主线与性能实验执行计划

状态：历史双轨计划；剩余正式验收与优化保留，首跑顺序已替换。更新：2026-09-08。

权威目标仍为 [GLM-5.3 Exact Mode](glm53-753b-exact-mode.md)。本计划落实
[I/O 复核](../research/runtime-io-optimality-review-verification.md)与
[预测复核](../research/dynamic-expert-prediction-algorithms-verification.md)。
逐项进度见 [todos](runtime-performance-todos.md)。写完计划不是完成执行。
当前执行顺序以[最小完整功能与整模型首跑](glm53-minimal-full-target-bringup.md)为准：
补齐功能、必要预检、全量 Build/78 层/一个 Prompt 的生成，按实际问题修复。
[layers3/6集成计划](glm53-layer36-native-integration.md)及本页保留历史证据与未完成验收；
不得把下文「立即」「当前」理解为新主线之前必须再开性能/预测或故障矩阵。

## 不变量

- 官方 GLM-5.3 FP8 `187fb9fff6319062325ff825627ef6db084d9bc6`，78 层、19,200 Experts、GB10/sm_121。
- Adapter → CUDA-ready Package → Generic ModelRuntime → v1 Plugin → native CUDA。
  可基于证据重写缓存/调度及必要 v1 接口，不另建在线 Runtime。
- 真实 Router、权重、数值参考、完整性与内存门不变。预测只建议加载/保留。
- 遵守[可选优化契约](../optional-runtime-optimizations.md)：新增优化默认可关闭，基础路径不依赖预测/训练产物；接入时提供 Off/Observe/Active 及单项对照、预算和可恢复降级。基础模型执行不等待插件能力。
- 在线禁止 Python/PyTorch/vLLM、checkpoint/config、repack、JIT、CPU fallback、launch-time cudaMalloc。
- 全量 Build 按新计划 F4 的完整性/布局/资源预检执行；≤96 GiB 门不变。
  原 P6/layers 0/3/6、N>K、完整故障矩阵与 8×16-token 仍需验收，但不全部先于整体首跑。
- 不 commit/push；不把模拟或带宽公式叫实测 token/s。

## 历史双轨工作与保留验收

| 节点 | 可执行工作 | 验收 |
|---|---|---|
| N0 | 重读并归档 Head 的 selector/head 六组结果与 root CTests | 原始哈希/最终 binary 绑定闭合；保留失败和旧证据 |
| N1 | 新 bounded Package 承载 Dense 92928、selector 4608、head 33554432 B workspace | 新 Plan/root/Binding/Activation；旧53ac不变，25 views与原生operand一致 |
| N2 | loader→既有ModelRuntime→13 native factories，只有token/position输入 | 完整layer0输出、reset/session、Release/ASan/UBSan/device门；定位首个偏差 |
| N3 | shared-indexer/真实前驱索引/非零位置/状态及layers3/6 | 原P6全部门；组件与短prefix不替代完整层 |
| N4 | 全量构建/首跑顺序已转入F1–F6 | 原M4–M7仍逐门追踪，最小成功不自动关闭8×16-token与完整资源门 |
| R0 | 冻结trace范围、资源和指标口径 | 身份、scope/phase、owner、初始cache和缺失时间字段明确 |
| R1a | 元数据级因果retention replay：先LRU，再衰减频率 | cold/warm、整Demand保护、容量、确定性、future-prefix invariance；不读取权重、不报token/s |
| R1b | 明确的事件时间/Loading/合并/deadline/有界预取回放 | Ready与少发读分账，未来特征不得改变早期决策；时延假设不冒称实测 |
| R2 | 完整fault时间账与有预算的官方trace | 锁/I/O/校验/发布/coalesced等待/GPU分开；已有短trace仅验证工具 |
| R3 | retention-only、prefetch-only、结合；最近路由/热度/先验计数对照 | 同预算，内容/会话族数据划分，先预测后评分/揭示/更新，包含无用读取与预测成本 |
| R4 | 代表层正确后，小范围native调度A/B | 保留必要完成点/元数据生命周期/demand资源/取消drain，不改变数学顺序 |
| R5 | 有依据后比较embedding/context/earlier-hidden线性或小MLP | 全层参数/特征/搬运/时间预算及lead window；有依赖证据才加入DBN/HMM |
| R6 | 集成获胜改动，资源与可靠性复测 | 同Target/profile/预算的成对分布和端到端结果；无收益候选不进入默认路径 |

旧安排允许R0/R1和N轨并行；现有结果保留，新R轨工作后置，不阻塞整体首跑。数据不足先预算采集，不用旧Flash、重复请求
或未来标签填充官方结论。native调度变化需要代表层正确对照。SPDK/GDS、多stream框架和
复杂图模型不是默认前置任务；预测准确也不保证按时或节省物理读取。

## R1a 冻结的离线 Interface

复用现有 `RouteEvent`、`ExpertKey`、`ExpertLayout`；新增一个离线模块，不是在线Runtime：

```python
replay_retention(
    events, layout, *, capacity_bytes,
    policy="lru", decay=0.99, initial_resident=(),
    reset_cache_between_requests=True, trace_scope,
) -> dict
```

- 事件按输入顺序；每请求 `(token_index,layer_id)` 严格递增，请求不交错/回返。拒绝重复、
  空Demand、非法ID/字节数/容量/策略/decay和未声明Expert，不修改输入。
- 初始resident集合仅作用于开头。请求切换reset=true时为空，不免费重复预热；false可保留
  cache但明确报告。两种情况下请求内热度都重置。
- 本次真实Demand的全部既有命中先保护；整Demand超过容量则拒绝，不为前面的miss淘汰
  后面的hit。LRU每次touch递增：本步全部已有hit按key顺序先touch，随后missing按key顺序
  装入/touch，保持native同步acquire的相对顺序，不把整Demand强行设为同龄；初态无历史
  时tie按key。R1a不声称支持Loading或异步生命周期，异尺寸byte-cache也不是原fixed-slot证明。
- 衰减频率只用该请求该层已观察的路由，当前路由在本次材料化决策后才更新；明确按层事件
  时钟和机会数分母。不使用 candidates 的人工rank或未来事件；合法未来后缀不能改变前缀报告。
- 返回JSON-compatible v1 report：`kind=mirage-causal-retention-replay`，scope/策略/容量/
  初态/重置选择，每事件demand/hit/miss/eviction/resident字节及累计计数。
  `native_execution=false`、`timing_model=null`；字节标为 modeled direct-block read。
  不输出伪造的TTFT、TPOT、及时率，不冒充预测器。

解析/转换用共享非阻塞regular-FD reader。新预测参数不伪装成旧ExecutionMap的
`coactivations/support`；方法、参数和训练身份诚实记录，保持v1。

## 当前批次 Interface 与验收补充

N2b 仅在 `experiments/glm_moe_dsa/layer0_runtime` 装饰既有四个 v1 Plugin：
initialize norm 的 input hidden、post-attention norm 的 residual、dense 输出 hidden、
Norm/RoPE 的两个完整 cache、selector 的 Top-K。固定顺序为 input_hidden/hidden/residual/
MLA cache/indexer cache/Top-K，共145920B；参考仍是52c/671的position0 layer0。
使用启动时分配的 pinned host storage，同一 stream 上异步只读复制，由现有完成事件 drain；
只允许本实验顺序执行，重复/缺失/跨session或copy失败拒绝。真实Plugin不改，通用Runtime
不新增模型专用getter，参考不进入native输入。新增观察binary与原无观察binary分开保留，
要求所有内部状态及三个原输出一致，Release/ASan/UBSan/device门全部重跑。

R1b 冻结为离线单request、LRU、单FIFO非抢占I/O lane、显式计算间隔的闭环模型：

```python
replay_timed_prefetch(
    commands, layout, *, capacity_bytes, service_ns,
    max_inflight_reads, max_prefetch_reads, max_prefetch_bytes,
    initial_resident=(), trace_scope,
) -> dict
```

- 新模块定义不可变 `Prefetch(keys)`、`Advance(ns)`、`Demand(route, deadline_after_ns=None)`、
  `Release(event_key)`；复用ExpertKey/ExpertLayout/RouteEvent。时间为整数ns，service严格正，
  Advance/deadline非负，排除bool。Demand揭示后阻塞等齐并持有唯一Lease，Release显式释放。
- Ready与Loading均占Arena；accepted queued/executing read立即占全Block空间与descriptor。
  prefetch只取空位不驱逐，超预算记录skip，无无界待办。预取预算严格小于总读取数，给demand
  留descriptor但不声称保证Arena空位。Ready重复建议不touch；Loading合并不重新读/不升优先级。
- Demand保护完整集合，先按key touch所有Ready，再合并Loading/按key提交absent；只能驱逐
  非保护Ready LRU，Loading必须先完成。同时间完成后已有FIFO队首先派发，再读下一输入命令。
- service表是排除排队的完整材料化时间**假设**，未测I/O/hash/发布分解不填实测零。
  deadline仅评分，失败仍执行准确Demand；wait推迟后续命令，Advance间隔不变。
- 所有origin提交/完成读量、Ready/Loading/absent、整Demand及时性、部分已服务时间、资源等待、
  预取未用即淘汰分账；不把逐块服务相加叫端到端节省。EOF不自动drain，未完成/未用待定保留。
- action/read-transition/Demand日志只追加，不回填，合法未来后缀不能改过去记录。不消费
  candidates，外部建议是否偷看未来由调用者另证，模型只保证执行器因果性。
- v1 report明确`native_execution=false`及假设时钟；不输出TTFT/TPOT/实测速度。
  验收覆盖cold/warm、准时边界、部分隐藏、FIFO排队、整Demand deadline、预算与重复、
  错误预取占位、Lease拒绝、同时间顺序和EOF前缀不变。

N2b 已冻结于 `reports/glm53-753b-layer0-state/`，包括原测试程序源码。
N3a 延用同一个 Package/Plan 和 Worker 数值 profile，增加实验专用连续运行 binary：
每个 session 实际递进 positions 0..64，输入 tokens 42..106；每进程两 sessions、各一次
reset 后重放，共260个完整 Plan 步。每步观察上述六 state，单次序列9484800B，
与已冻结 Worker 的390个 state 逐字节比较。expected 只在离线父进程，不作为 child 输入。
跨63→64必须保留page0并写入page1；不能将N<K下的顺序selected IDs称作排序分支验收。
要求重新执行position0回归、Release/ASan/UBSan与memcheck；此项不等于N3b/c/d通过。

新增伴随联合门已通过（receipt `a31e5b7b…`）：同一完整Plan连续执行，三种native模式的
10,150,308B输出逐字节一致，含p1/63/64定义明确的中间量；两次原生参考捕获独立一致。
Main已从原始archive/capture另行重建期望并核对三份完整raw，未调用验收脚本的比较函数。
见[证据与范围](../../reports/glm53-753b-layer0-intermediates/README.md)。随后
[producer-negative](../../reports/glm53-753b-layer0-producer-negatives/README.md)的18/18也通过，
新receipt `69534187…`绑定两套44/44 CTests及504项源码；六项memcheck零错误/泄漏。
Main独立重建原始参考并逐字节复核全部18份raw，不导入正式比较模块。
现在接通真实routed Package与shared分支；不将此门扩称P6或全量Build许可。

本轮 producer-negative 固定为独立实验 binary；每进程从空KV真实递进0..64，1 session、无reset。
control与四个合法地址故障执行65完整步；ID128只在实验wrapper实际读取设备ID并drain后拒绝，
保留64完整步、p64实际IDs和poisoned状态，**不是生产device guard验收**。五类故障固定为：
selector length64 / Sparse length64 / future ID65 / allocation外ID128 / 两个MLA物理页交换。
control和全部故障各跑Release、ASan+UBSan、Release-memcheck，共18独立进程；不择优挑样本。
实际Selector输出、consumer IDs、原始cache和提交cache均导出，交换页必须逐字节证明置换；
受影响的Sparse defined outputs必须有限且不同，所有前缀和不受影响的上游中间量仍逐字节一致。
新root绑定44项CTest/JUnit及source/binary/reference，所有18行通过后才发布最终receipt；
原42项build和三模式正例证据保留不变。

当前文件所有权：Main独占native entry、private wrapper/probe、CMake/计划/全部真机；
`producer_negative_compare`仅拥有nonzero_intermediates内negative_compare/qualify_negatives及各自测试；
`nonzero_adversarial_review`仅新增layer0_runtime/producer_negative_adversarial_test.cpp，已完成隔离交付；
`sequence_gate`完成下一阶段routed loader的只读方案核验，不先于本轮证据冻结实施。
R1a/R1b、两组参考提取和先前Plugin候选已完成隔离交付，由Main集成；不重写旧证据。

## 计量与实验纪律

分开统计需求字节、提交/完成字节、复用、Loading合并、Ready-at-arrival、whole-Top-K Ready、
按时预取、部分隐藏等待、无用预取/重试和完整request/token时间。固定fault-integrity；
如需加速SHA，保留同一摘要和损坏拒绝行为，不关校验换速度。

先固定输入/profile、scope/phase、初态/owner、容量/在途预算、计时边界、warmup、重复数和
比较规则。公开证据先用公开fixture；另获准使用的私人原文、可还原token及特征不进public Git。
候选无收益保留负面结果，不筛最好一次；未测字段标unknown。

## 所有权

- Main：计划/todos/公共契约/shared CMake、所有SSH/GPU、完整diff Review和最终验收。
- A：`src/mirage/causal_replay.py`、`tests/test_causal_replay.py`，仅离线实现/测试。
- B：已有官方trace转换方案与范围核验，先只读，Main冻结合同后再授权独立文件。
- C：新Package/已完成证据/启动条件只读审查，不改ABI/Runtime或运行GPU。

最多3个Subagent。按已同意的Offline trace→report、PackageRuntime、ModelRuntime/Plugin
seam小步red→green。断网先看确切进程/容器/结果，不把观察超时当退出，不覆盖旧证据。
