# GLM-5.3 753B 多机正常执行

2026-09-15。工作目标：**推进多机 glm 大模型的正常工作**，尚未完成；实际 Goal 状态以工具为准。
已重新确认两机、成品与ELF，完成日志/Resident启动缓存修复、双机长跑以及精确4/4
Expert均衡候选；最新R3证据见下文。不能把这些短上下文样例当作正常使用全部完成。

## 固定目标与原则

### 2026-09-18：按用户要求，先测 perfect-route 原生预取

本节优先于下方旧的“先加五个时间边界”下一步。目标不是再做离线命中估计，
而是用已有 long64 的真实有序路由，测**知道未来答案的一调用 lookahead**能带来多少
完整双机生成收益。MTP 移植仍暂停；不改通用 Runtime、模型数学或 v1 ABI。

- [x] 启动时准入每 Owner 完整路由；每次仍由真实 Router 决定，并精确检查 layer、
  ordered ordinal/Expert ID，错配立即失败，不注入答案、hidden 或输出。
- [x] 每 Owner 一个启动期线程，当前 GPU 计算时 acquire 下一组；复用现有 Arena、
  retained FD 与 integrity policy。当前/未来各持真实 Lease，不提前释放计算中的权重。
- [x] 请求边界禁止跨请求免费预热；全部未来 I/O 按消费的 Lease 入账，边界要求
  无 loading/pinned 且读取总账闭合。异常先 drain 当前 GPU，再 join 未来 I/O 并 release。
- [x] Host/Release/ASan/UBSan 与独立 Review；使用新 immutable native snapshot。
  Release 与 GCC13.4 sanitizer 各4项通过；范围是受影响的 host/Package 测试，
  不代表新增后台 acquire 的完整 CUDA fault-injection 或 device sanitizer 验收。
- [x] 同 Prompt、64 token、一次 reset、固定 modulo Owner、1848/2416 槽和每机96GiB，
  同新二进制交错 A(lookahead=0)/B(1)/A(0)。真实生成 IDs、读量、耗时、资源与退出闭合。
  reset decode实测A1=1.800578、B1=2.415388、A2=1.796620 tok/s，B1对两基线
  +34.15%/+34.44%。每个Owner调用的读量/命中数仍相同，reset decode仍5.956548GB/步。
  补B2复验=2.412408 tok/s，A/B/A/B完整读回通过；四组对照收益+33.98%～+34.44%。
  这是63次Head forward墙钟之和的带trace诊断，不是长上下文或无观测开销服务吞吐。
  [代码、原始证据与独立读回](../../reports/glm53-753b-perfect-route-20260918/README.md)

下一决策点：预取复验已通过，再测有界2/4调用提前量；同Arena/96GiB/数学与实际读账，
错路由即失败。若提前量收益趋于平台，再优先减少实际换入字节，不直接建设复杂
预测器。当前只证明一调用提前量有效，既不是全局上限，也未解决每步5.96GB读取。

该实验有未来信息，不能部署为因果预测器；即使通过，也只是有界提前量的实测速率，
不是所有理想预测/调度算法的绝对速度上限。旧 Owner 源码已按原 SHA 归档到
`reports/glm53-753b-perfect-route-20260918/baseline-owner-executor.cpp`，不改旧 receipt。

### 2026-09-18：收益先于移植，暂停组件驱动的推进顺序

用户再次要求先找大头、及时自省。总体目标与 v1 seam 保持；**本节执行顺序优先于
旧 S3“先补齐全部原生 M2，再测收益”**，不撤销已完成的正确性工作或降低数值门。
这次 `get_goal` 实际为 `blocked`，目标尚未完成；下方历史“保持 active”不代表当前
产品状态。工具没有恢复/改写未完成 Goal 的接口，不用虚假 complete 绕过。工作仍可
按用户本次指示继续，自动续跑状态由用户/产品恢复。

纠偏原因：旧 Target M2 receipt 的时间包含 capture clones/observer 和首次 JIT，
不是合格的 warm batch 成本。继续逐算子移植后才第一次判断收益，决策顺序过晚。
只否决衰减频次 `.99` 也不能得出缓存方向空间不大的结论。

| 顺序 | 决策实验 | 验收/停止条件 |
|---|---|---|
| V0 缓存空间 | 已有 long64 完整路由、相同 Owner/容量；逐调用复现 LRU，再算有限轨迹 hindsight 最少读取 | 整个 Demand 同时 pin；reset decode 从实际 LRU 边界开始；穷举/独立复核；只报告读量空间，不给未来信息在线使用，不换算吞吐 |
| V1 批量空间 | 复用 frozen prefix cache 与原 provider，先做 layer0 的干净 warm `2×M1` 对真实 `M2` | 每个 shape 先过自身 Oracle；计时不含恢复/捕获/JIT；交错样本、输出/cache复核；这是离线层成本，不是 Mirage 全模型性能 |
| V2 成本判断 | 补真实 routed 层 batch 成本/union 与 draft/cache 代价；不要把拼接 M1 状态称作真实 M2 路由 | 保留逐层 hidden/residual；layer3/4/5 共用 layer2 的同批 TopK，layer6 自产 TopK；不能只乘75外推；接受率情景与未知数显式列出 |
| V3 只实现有证据的一项 | 缓存候选或 K1/M2 中，选择有足够成本余量的一条 | 缓存先因果、独立请求回放；MTP 先完整层；通过后再移植与原生 A/B。最终要求同工作量端到端吞吐至少+10%（总时间≤基线/1.1）、每机96GiB、数值/生命周期门；不扩 K2+ 和通用框架 |

- [x] V0：20,006 Owner calls 全部复现；7,776 小序列 DP 穷举验证批量 next-use。
  整个134-forward读取892.999→574.231 GB（理想减35.70%）；相同真实 LRU
  初始状态的63-forward reset decode为375.263→223.583 GB（理想减40.42%）。
  这是固定归属、等大小块、demand-only模型的有限轨迹下界，不是可实现收益/延迟下界。
  [脚本与结果](../../reports/glm53-753b-dual-node/cache-reuse/value-gate-20260918.json)
- [x] V1：两次fresh进程的完整dense layer0收益预筛通过。每次3组×20/shape，
  M1×2→M2分别4.74982→2.45507ms、4.63637→2.39184ms，层内比值约1.935/1.938。
  每shape自己的旧Oracle、每样本hidden/residual/完整cache/末TopK校验通过；计时
  无capture/restore、保留canonical数学；12项host与独立review通过。
  不是Mirage吞吐、routed层或MTP接受率。没有改被SHA绑定的旧参考或重算prefix。
  [原始样本与范围](../../reports/glm53-753b-layer0-m2-prefix/value-gate-20260918/README.md)
- [x] V2a：实际 layer0..6 batch 成本预筛。官方 position3 KV、suffix `[358,2776]`，
  M1全部角色与原p4/p5逐字相同，M2接续自己的实际前层输出；两次fresh各180个raw
  全部一致。layer3 `sum(2×M1)/M2` 为1.449/1.461，layer6为1.461/1.471；仅离线
  层成本。真实union14/15，不能直接当I/O或每接受token收益；N<K不覆盖长prefix。
  [完整证据与限制](../../reports/glm53-753b-routed-batch-value-20260918/README.md)
- [x] V2b：只评估现有因果短记忆`.5`候选，完整134-forward从空缓存回放，全部20,006
  LRU调用精确复现；reset decode仅375.263→371.458 GB（−1.014%）。不足以支持移植，
  否决此候选、不扫参数。既有`.99`不是跨75层衰减bug，而是约69次本层访问的半衰期。
  不因两候选失败否定V0理论空间；不将未测独立请求或延迟宣称为成功。
  [回放](../../reports/glm53-753b-dual-node/cache-reuse/short-memory-gate-20260918.json)
- [x] V2c：只加载layer3的三forward定位通过：FFN input/shared output精确相同，最早
  已观测不同为Router logits（69/512，max_abs=0.00390625）；route weights跟随变化，
  route IDs仍相同；routed/combined分别744/271个值不同，最终输出/KV/TopK/routes全部
  精确复现A1。21 raw重读、7个实际FP8/MoE provider源文件pinned Git核对与29项host通过。
  三shape观测的FP8/MoE Python provider相同，不代表CUDA kernel或未覆盖的Router gate相同；
  不把正常跨shape舍入先判为bug，不强求M1/M2 bit-exact。没有更改数学/线上代码。
- [x] V2d首周期：完整 K1 收益预筛，优先于继续独立 Router gate 追踪。保留 per-M 数值契约，
  复用认证 p3 的全部78层 KV，不重算 Target prefix；重建 MTP 的短前缀（S0 最终cache
  已被扫描/benchmark覆盖，不能充当初态）。一次layer-major扫描完成真实 M2、同输入
  M1控制、tail与75层路由；首轮只作可行性筛查，有空间才继续真实反馈周期。
  后续 proposal 使用新提交的 Target post-norm hidden，不使用旧 teacher-forced history。
  接受后必须计入 MTP 中间位置 catch-up；拒绝时 Target KV 仅提交首行，失效尾部不能污染
  下一轮。78层＋tail首周期已读回通过，实际接受2776并推进2token；跨运行分段暖计算
  `2×M1=468.865ms`，`M2+首轮MTP=296.099ms`，比值1.5835。原A1尾部字段映射错误保留，
  B1仅恢复tail；1464层raw＋9tail raw完整校验。后续full1真实接续一轮78层亦通过，
  两步MTP22.941ms计入后为`458.993/311.079=1.4755`，自然接受220并推进2token。
  1485份raw完整读回；更多反馈/自然拒绝、I/O/通信和原生吞吐仍未通过，不外推稳态收益。
- [ ] V2e：将实际 M2/MTP/拒绝路由与增量内存接回既有固定Owner LRU成本账。保留拒绝
  产生的Expert缓存污染，按实际有效槽位比较；standalone峰值不是原生增量内存。
  收益分母是实际推进token，不是拟议token。上游warm层成本不与原生1.80/5.15tok/s混算；
  源加载/JIT/捕获另列，未知通信/I/O成本不按零宣称通过。乐观同口径收益不足10%即止损。
- [ ] V3：依据以上证据选择实现，再由真正 ModelRuntime / 双机端到端验收。

自省规则：每轮必须交付“瓶颈量化 / 候选被否决 / 实际收益 / 为获收益必需的完整功能”
之一，并写清下一项为什么可能影响大头。不得以组件测试数量或报告数量冒充提速。
现有1.80 tok/s长测和5.15 tok/s短零I/O属于不同条件，继续分开；不承诺20 tok/s。
不 commit/push，不重建730GB，不提前勾选完整M4/M5/M6。

本轮最小交付与验收（2026-09-18复盘后）：

- [x] K1控制测试：接受/拒绝、MTP catch-up、精确slot回滚、预算边界均fail closed；
  Main独立执行相关26项Host测试，另有独立读回器自测/负例通过。真机自然拒绝仍未验收。
- [x] 首个完整78层K1验证：真实proposal、M2全部carry/KV/greedy、M1旧Oracle、warm成本；
  仅离线预筛，不能称为ModelRuntime/双机吞吐或独立数值资格。
- [x] 一轮真实反馈周期：full1从B1实际状态接续，完整78层＋tail及两步MTP通过；
  不拼接M1，按实际推进2token计算成本；仅短轨迹，不声称稳态或自然拒绝覆盖。
- [ ] 完整收支Review后才决定native最小闭环；最终同条件双机+10%门不变。

收益对照已固定：拒绝仅推进1 token，因此只能计M1第一行；接受才计两行。分母包含
本轮实际M2与全部MTP任务，不能拿首轮单proposal代替稳态catch-up。独立读回器已加入
对应正反例。若首轮值得继续，直接从认证的完整首轮cache/tail接续，避免重复78层
扫描；MTP用冻结四步重建并匹配cache hash，再补齐新反馈raw/状态链，不建通用恢复框架。

首cycle已在Head完成，入口为`target_batch_reference/k1_value_probe.py`，
复用原profile与p3，首proposal重算符合S0。A1全部78层完成后因`logits/all_logits`
字段误用退出1；修复并加GPU前预检后，B1从固定SHA的旧层产物只补算tail，退出0。
全部1473个typed raw和提交cache hash通过；没有复跑78层、改旧失败记录或降数值门。
full1已从B1接续通过一个完整反馈周期，下一项先补实际换入/缓存/增量内存成本账，
再决定是否值得移植原生最小闭环，不能立即声称原生提速。完整证据见
[K1预筛报告](../../reports/glm53-753b-k1-value-20260918/README.md)。

#### B1 后续执行与验收（2026-09-18）

回顾结论：首周期1.5835之后，一轮真实反馈计入两步MTP仍有1.4755暖计算比值。
尚缺自然拒绝/更多反馈、缓存挤占与真实换入通信代价；现在移植全部native M2仍为时过早。
保持753B官方FP8、原数学profile、v1接口、每机96GiB和最终双机同工作量+10%门。
Main独占producer/计划/真机；独立Reviewer只改反馈读回器或只读审查，不并用GPU。

| 顺序 | 本轮可执行事项 | 通过标准 |
|---|---|---|
| F0 接续输入 | 固定B1 root SHA；读取78层已提交M2 cache与真实tail hidden；归档B1 producer以保持旧证据可复核 | 全部typed raw/hash与commit闭合；MTP p0..3重建匹配B1完整cache；不重扫旧78层 |
| F1 小门 | 从position6/pending264，执行position4/5的两步MTP，再执行layer0..6 | 保存每步真实Target input hidden/output/greedy/routes和before/after完整MTP cache；独立检查queue、未查询cache字节、各分支carry/共享TopK；partial不是完整周期 |
| F2 完整反馈 | F1通过后，fresh进程从B1启动1个新78层周期 | 完整tail/实际接受或拒绝、commit/rollback闭合；draft包含实测catch-up；拒绝只计M1首行成本；不按旧p4/p5冒充新M1 Oracle |
| F3 决策 | 整合新周期与既有固定Owner/LRU成本账，再决定是否值得原生最小移植 | 拒绝不丢弃失败成本与Expert缓存污染；未知I/O/通信/增量内存单列；乐观同口径收益不足10%即停止该候选，不扩K2+ |

- [x] F0：29项Host回归通过；Main和独立Reviewer分别认证B1全部78层cache、两行真实
  final hidden队列，重跑1473 raw旧读回并与原结果一致；B1 producer已按原SHA归档。
- [x] F1：真机7层smoke2退出0无OOM，Main独立raw读回通过；MTP两步proposal220，
  暖GPU23.3232ms。输入/输出和before/after完整cache、分支carry/共享TopK闭合。
- [x] F2：Head `mirage-k1-feedback-iZnDnC-full1` 78层＋tail退出0无OOM，1485份raw
  完整读回通过；从B1真实状态独立接续，同smoke2冻结代码、96GiB门。
  实际接受220，输出`[220,98360]`并提交2token；`2×M1=458.993ms`、
  `M2+两步MTP=311.079ms`，离线暖成本比1.4755。没有自然拒绝，不声称独立新数值Oracle。
- [ ] F3：成本账和继续/停止决定；实际未触发拒绝时明确未覆盖，不伪造自然接受率。
  - [x] 首轮固定Owner/LRU条件成本账：20,006真实call逐项复现；MTP全部常驻Head、
    假设共享/未共享矩阵分别挤出267/367槽（含已知100,864B KV），原长M1 reset decode
    的Target读量增加8.2218%/10.2595%。仅内存挤占反事实，不是长K1或native增量预算。
  - [x] 两个accepted局部分叉：保持真实prefix的LRU年龄；同容量M1 token-major / M2
    union的miss分别532/541、500/509，均M2多9块。第二轮共同历史含B1 M2提交状态，
    不冒充pure-M1长期对照。Main与独立OrderedDict复算一致；26项Host测试及自测通过。
  - [x] 决策：暂不准入完整nativeM2/MTP移植。暖计算比不等于端到端收益，union变少
    不等于读盘变少；不同provider时间不相加。也不据此否决整个MTP方向。
  - [x] 最小补证：单独load/finalize一次MTP，138秒退出0无OOM；42参数名/6 buffer名、
    39去重storage完整检查。两个矩阵确无padding；注册存储较参数多134,217,744B，
    主要为共享alias的128MiB RoPE表（仅计一次）。buffer不复用时条件预算应为271/371槽，
    原267/367仅权重口径，旧结果和producer保留；非注册tensor/workspace/native共享仍未知。
  - [x] 完整注册存储重算：Head扣271/371槽，长M1 reset decode的Target读量增加
    8.3029%/10.3406%；两个短M2分叉仍各多9次miss。不改变暂缓完整native移植决定。
  - [x] Owner时间账Review：`acquire_ns`包含ready callback提交计算，不是纯I/O；
    `compute_readback_ns`只是其后的尾段。原reset decode wall34.9962s，两端直接相加
    38.8952s（错误口径）；逐dispatch max之和27.4717s/78.5%仅是包围Owner的时间下界。
    Main与独立Reviewer复算一致，不能当精确关键路径或可节省时间。
  - [ ] 下一最小实测：仅在实验Head现有定长DispatchRecord加入同一steady_clock的
    upstream-sync完成、remote-send完成、local完成、remote-join完成和既有Runtime完成
    事件后的release边界。无新wire、跨机校时、CUDA同步、线上分配或公共ABI修改。
    Host生命周期/取消测试及Release/sanitized通过后，同缓存预算重跑原native long64/reset；
    反馈序列、资源/退出门不变，检查时间单调及范围闭合。先量出暴露远端等待与Owner外
    余量，再选择一项优化；不重跑78层离线reference，不因增加计时就声称提速。
    MTP/按需MTP的完整移植仍暂缓，新增draft换入不能省略，最终+10%仍看同native wall A/B。

失败必须保留原产物并用新目录重跑；每个容器内部`set -eu`、独立hard timeout，
磁盘至少16GiB且15%余量。未通过bounded evidence前不扩全量构建/通用恢复框架，
不commit/push。旧Goal目标仍适用，工具状态仍blocked且不能自行恢复，不能假标完成。

### 2026-09-16 整体复盘：保持架构，集中完成一条提速链

完整官方模型的双机 M1 已能执行与生成；不是“模型还完全跑不了”。但正常文本入口、
更长上下文和长期资源/故障门仍不完整；当前整模型 Plan 只覆盖 128 positions。
本轮 C2/2112 是独立的双-token 单层工作，不能混称为整模型 1M 服务。

当前可复核的长生成基线为固定归属 1.8012/1.8027 tok/s；shared-tail 候选 1.8309
仅改善约 1.6%，未达接纳门。5.154 tok/s 是短工作集、零读盘测量，不是新的长生成
速度。固定归属长 replay 仍读入 427.991 GB；完整路由回放单独分离出的 reset decode
为 375.263 GB，约 5.957 GB/forward。ordinal 均分多读 290.273 GB 的问题已确认并
退出长请求优先路线，但没有因此解决剩余 I/O。

零 I/O profile 的 kernel union 175.687 ms、未覆盖间隙20.781 ms，说明同步尾部
不是下一大头；也不等于 CUDA 带宽或所有算子已经最优。Owner `acquire` 计时包含
ready callback 启动的 Expert 计算，不能将其整体称为磁盘等待。

执行顺序继续采用下方 S1–S5，收敛为三个可验收交付：

1. **完整 layer0 C2**：补 indexer/select、sparse MLA、O/FFN/尾部，以同一参考和
   实测工作区发布新 bounded Package；必须由真实 ModelRuntime `run(2)` 完成整层。
   不用多个独立 probe 的相同结果冒充已完成集成。
2. **layer3/6 实际批量 Expert**：测 batch 时间、实际 Expert union、换入、通信
   与增量内存。立即判断两 token 是否真正摊薄成本；不先铺 M3+ 或预测框架。
3. **78 层 K1/MTP 闭环**：native draft、Target batch、接受/拒绝、KV 提交/回滚，
   与同工作量 M1 比较。总时间包含 draft/I/O/通信/回滚，计入缓存挤占，每机仍≤96GiB；
   +10% 端到端吞吐且数值/资源门通过才扩 K2+。接受率与收益当前均未得到在线证明。

若单层/批量门没有收益，下一项是量清长请求中无法隐藏的换入关键路径，再选择一个
缓存/I/O 候选；不因一个衰减频次候选失败就否决整个缓存方向。暂缓旧 grouped、
细粒度 TP、shared-tail 微调、全量重新 Build 与新增通用基础设施。
本轮 Goal 保持 active，旧 M4/M5/M6 不提前勾选，不 commit/push。

#### 本次复核增加的止损依据

旧 D0 的 75 层/19 位置 M1 路由中，1,350 对相邻窗口共享 Expert 共4,118，
平均3.0504个；若路由不变且每Expert只执行一次权重读取，逻辑 union 为12.9496/16，
约少19.06%。这是混合prefill/decode、重叠窗口的路由先验，**不是M2实际路由、
磁盘读量或吞吐收益**。layer3/6 的重合更低（1.2222/1.4444），用它们查正确性与
真实批量成本，但不能只用两层外推78层收益。数据来自既有 `d0-route-analysis/analysis.json`。

本轮任务边界：Main维护CMake、私有activation头、CUDA metadata、native harness、
Adapter/计划和GPU；Agent A只改现有indexer Plugin与host tests；Agent B只读成本复核；
Agent C只写selector的离线数值复核器。所有文件互斥，不加通用框架。
indexer C2 必须实现冻结参考的canonical token-index排序，不能用原TopK未排序输出
接MLA后放宽浮点门。完成层门后即计时，不因追求组件完备而先扩M3+。

官方zai-org/GLM-5.3 FP8 revision187fb9fff6319062325ff825627ef6db084d9bc6，
78主层、19200 routed Experts。复用完整Resident/Expert Package与冻结参考；不重Build730GB。
保持Adapter→CUDA-ready Package→Generic ModelRuntime→v1 Plugin→native CUDA。
Head执行Resident/真实Router/原序归约，各Owner在自己的GPU/磁盘/有界Arena执行实际需求。
两节点是实际硬件验收范围，N仍为配置能力，不声称其他N已测试或线性加速。
每节点96GiB执行上限、磁盘15%余量。没有源checkpoint、在线Python/Torch/vLLM、JIT/repack或漏Expert。
不commit/push，不关闭尚未完成的旧M4/M5/M6/F7或等总缓存20%性能门。

## 执行顺序与验收

| 阶段 | 具体交付 | 验收 |
|---|---|---|
| R0 恢复 | fresh机器本地配置/nonce/输出；复用已验E2b两端ELF、1848/2416槽与direct io_uring | 实际两机完整旧Prompt16/reset；既有38帧冻结数值与Owner Lease/真实退役闭合；无OOM/swap |
| R1 解除诊断限制 | 将完整审计与日常有界记录区分；正常执行不因2850/4096记录槽耗尽而中断；完整记录模式前置校验请求预算 | 既有ClusterStore/ModelSession接口RED→GREEN、完整记录不静默截断；有界模式越过记录容量持续正确执行且明确报告截断/总量；真实双机超过旧54-forward阈值 |
| R2 用户可用入口 | 启用已有native文本tokenizer/解码；启动不依赖手写token IDs或重新编译；明确输入+输出位置预算和错误 | 多个真实文本、不同输出预算、EOS/取消/reset/重启；逐步扩展到当前实际Plan范围，输出和资源可复核；给出可执行用法 |
| R3 工程性能 | 依据真实GLM耗时选最大计算/同步/读盘问题；审查Qwen经验适用范围 | 不复制Qwen专用数学；同精度/路由、适当单层及完整Oracle；实际双机对照，区分缓存增容与并行收益；不以Qwen速度/命中率外推GLM |
| R4 集成 | 当前代码可构建、可正常重复运行；Main完整diff/许可证/测试Review，记录剩余能力 | Release/san、真实CUDA、跨机失败退役；运行与安装文档闭合，不以旧短测试覆盖更大声称 |

R0–R2不是最终性能/上下文能力的替代终点。当前GLM Plan实际max_positions=128，
Indexer已验shape仅覆盖该范围。扩上下文需要实际Kernel/KV/workspace与新Plan闭合，
不能只改Activation或借用Qwen8192/1024-Prefill能力。长上下文与持续工作负载仍须后续落实，
不能将本轮短运行宣称为1M聊天服务。

## 已找到的真实问题

ClusterStore详细记录`record_limit`配置上限4096，旧部署设2850；75 routed layers下
分别仅够54/38个完整forward。used跨reset累计，耗尽在一次forward途中抛错。
这不是KV或模型限制。完整验收必须保持全部记录；日常观察应有界并显式说明不完整，
不能假装记录了未保留的全部路由/Lease。所有改动放在既有私有ClusterStore/CLI seam，
不把GLM常量或日志策略加进Generic Runtime，不新增通用观察框架。

## 文件所有权

Main独占公共ABI/头文件、ClusterStore生产实现、full_target入口、CMake、计划、SSH/GPU。
Agent A先只读入口，再独占`dual_node/cluster_store_lifecycle_test.cpp`的R1测试实现；
Main实际执行每个RED/GREEN，并独占对应生产文件。Agent B只读GLM主要计算路径及R0独立数值复核。
禁止Agent同时改Main文件。
测试seam沿用用户已批准的PackageRuntime、ModelSession、私有ClusterStore/PeerConnection和CLI。

## Todos

- [x] 当前两机存活、GPU空闲、旧Package/AOT/ELF路径存在；网络实际Worker互联地址为10.10.12.21。
- [x] 找到并确认审计容量导致正常长度生成中断的问题。
- [x] R0 fresh双机完整基线并独立比较：38×566角色/444194160B bit-exact、2850 dispatch/22800 Lease闭合；两端正常退役。见`resume-20260913/r0/main-check-reviewed.json`。
- [x] R1有界观察/完整审计预算分离与公共调用回归：两次实际行为RED→GREEN；当前native text构建14项host通过，ASan/UBSan/LSan专项7项通过。尚不替代真机长执行。
- [x] 当前源fresh native构建与真双机长于旧阈值的实际执行：两轮各64输出/总134forward，Head10050次dispatch，bounded64尾部明确截断；前16有旧参考，后续不是完整Oracle。
- [x] 当前文本版38帧数值复核成功但1848槽Head触达96GiB：保留qualified资源失败；Head1712槽的独立reserve诊断重跑完整数值/资源通过，余量约2.16GiB，未称长期稳定。
- [x] Resident启动读的文件页缓存切片通过：Linux逐已消费整页建议、完整校验/FD保留；原1848/2416容量下38帧完整Oracle及134forward均通过，Head峰值约87.12/86.63GiB。见[报告](../../reports/glm53-753b-dual-node/resident-streaming-cache/README.md)。不等于完整UMA或长期稳定门。
- [ ] R2文本入口、多Prompt/不同生成预算与用法。
- [x] R3首项：原生RC接回GLM，同数学/容量/I/O三组对照完成；reset中位数1.654→1.726tok/s（+4.35%），不继续Qwen尾差tile sweep。
- [ ] R3后续：以GLM实际整轮428GB换入、72.01%命中为依据，独立定位acquire等待/重叠和缓存复用；不把区间相加，不在同组混入多种优化。
- [ ] R4最终集成审查；显式列出还未覆盖的正常工作能力，不提前完成Goal。

## R3当前收敛：Qwen大头已定位，接回GLM

- [x] 同模型/同Owner路径零I/O的N1/N2控制，排除缓存Miss解释；不与全驻留Graph混比。
- [x] 原wire/HMAC/身份/deadline/取消的独立native RC通道，Release/ASan/UBSan双端资格通过。
- [x] Qwen6144总槽三组完整A/B+reset：N2 TCP28.04→RDMA42.59tok/s，reset两端零读盘。
- [x] Qwen3072总槽三组完整A/B+reset：24.91→37.90tok/s，Decode实际4.212GB读取完全相同。
  见[原始数据与验收](../../reports/qwen3-dual-node-demand-control/native-rdma-model/limited-3072/README.md)。
- [x] 仅接入GLM私有Owner通道：复用已验RdmaPeer，不改通用ABI或CUDA数学。
  按现有GLM FrameLimits闭合HOST注册容量与额外内存，不复制Qwen33MB/65MiB常量；
  保留原1848/2416槽与96GiB门，新执行根/nonce/端口/ELF，不重Build730GB。
- [x] 两通道各自通过旧38×566数值Oracle、22800 Lease与正常退役；真实GLM远端Top8完整98408B响应payload覆盖。
- [x] Release/san生命周期门通过；共享RdmaPeer取消/在途失败退役证据复用，源码SHA不变。
- [ ] GLM整模型注入取消/远端失败后的退役与重启仍属于R4，不以共享通道测试冒充本模型故障验收。
- [x] 同GLM数学/容量/请求的三组TCP/RDMA完整生成+reset，记录每端整轮I/O、Prefill forward时间和Decode。
  本轮不是端到端TTFT测量，正常文本入口的TTFT留在R2/R4。
  真机由Main独占调度；有收益才选择新路径，不以Qwen数值外推或放宽资源/数值门。

不在迁移前追加Qwen tile/Graph/predictor优化，也不把这项通信收益当作R2/R4已完成。

### 本轮GLM传输对照执行门

两候选从同一份已验GLM源码/构建缓存复制，不覆盖旧成品。仅传输编译开关不同；
数学、1848/2416槽、io_uring/direct、校验策略、Package/AOT/文本参考固定。
每endpoint注册197152B；Head额外8MiB预留覆盖最多15peer的buffer/page包络，
Worker与Head仍分别接受96GiB实测资源门，不把注册长度当完整物理账。

- [x] fresh TCP/RDMA构建；私有Store生命周期/计数Release与san各12/12；原RDMA失败退役门复用且源码SHA不变。
- [x] 两通道分别38×566全帧Oracle、22800 Lease闭合；完整捕获不参加测速。
- [x] 长跑保持4输入/64输出/reset1、bounded64日志；加入不受尾部丢弃影响的每Owner累计计数。
- [x] 顺序TCP1/RDMA1/RDMA2/TCP2/TCP3/RDMA3，全部完成后报告三次中位数；
  decode分母为每轮63次forward，prefill为4次forward。I/O按首轮/reset分别累计，
  不伪称已有Prefill/Decode分别读盘计数、完整64步数值Oracle或1M能力。

文件隔离：Main完成typed通道后将私有Store cpp/hpp/生命周期测试暂交Agent A仅实现累计计数；
Main继续独占native_main/CMake/构建启动及GPU；Agent B仅新增本轮离线check.py。
所有新证据位于`reports/glm53-753b-dual-node/native-rdma/`，旧receipt不修改。

本轮结果见[完整报告](../../reports/glm53-753b-dual-node/native-rdma/README.md)：
首轮中位数1.622→1.700tok/s（+4.83%），reset1.654→1.726（+4.35%），
六组全部64生成ID与各Owner整轮读/命中量一致。Release/san、两套38帧Oracle与96GiB门通过，
退出后两机无应用CM/RC连接和测试GPU任务。R2/R4、完整UMA和长期服务能力仍不勾选。

## R3零换入瓶颈诊断（2026-09-13）

用户要求先找大头：不把1.7tok/s当作零I/O成绩，不先买机器，也不先实现猜测中的优化。
复用上述已验RDMA ELF、完整Package、数学和1848/2416槽，只缩小同一请求的输出工作集。

- [x] Z0 三个独立进程运行：4输入/4输出，冷Arena首轮加3次保留Arena的reset；
  每运行28个真实完整模型forward。按完整Owner记录重算每轮I/O；只有两端reads/bytes均0
  才标zero-fault。保持全部真实Expert和生成参考，不能用跳过GEMM/固定答案模拟命中。
- [x] Z1 同ELF同请求的Nsight诊断：分析实际CUDA kernel、copy、同步/空闲区间；
  profile与未插桩速度分开。解释Owner时间的重叠，不把startup或两端累计时间相加。
- [x] Z2 Main核对热点源码与实测，区分I/O、GPU算子、内存访问、CPU调度和跨机串行化；
  写清证据与未测范围，再决定修复哪一处。本轮先诊断，不盲改生产实现。

Main独占GPU/启动脚本/计划；Agent A只读热路径，Agent B只新增本轮离线check.py。
新证据在`reports/glm53-753b-dual-node/zero-fault-diagnosis/`，原长64输出数据不替换；
短工作集结论不外推64输出、任意Prompt、1M或20tok/s承诺。Goal仍未完成。

结果见[零Fault瓶颈报告](../../reports/glm53-753b-dual-node/zero-fault-diagnosis/README.md)：
九轮warm两Owner全部0次/0B读盘，未插桩decode中位数4.0996tok/s。
同ELF的profile warm decode GPU端点跨度250.66ms：Head常驻所在流131.69ms（含约0.174ms
routed归约）、Head本地Expert78.65ms，GPU活动并集211.59ms、未覆盖间隙39.07ms。
其中O projection50.00ms，latent BMM20.82ms。CPU TMA descriptor编码约0.36ms/forward，
不是首先改的对象；这不包含GPU TMA访存。Worker kernel平均77.22ms，resident仍由Head独自执行。
独立SQL并集重算和完整分析器stdout逐字节一致。没有GPU带宽/occupancy计数或跨机时间对齐，
因此未把剩余间隙全归为网络，未把GPU busy等同硬件利用上限。

- [x] Z3 最大M=1矩阵：O projection输出行TP2的双机bounded门已通过，三次fresh
  非阻塞流测量p50为1.679--2.024x、p95为1.687--1.969x，3,000次均与冻结layer-0
  Oracle逐字节一致；见[证据](../../reports/glm53-753b-dual-node/o-projection-tp2/README.md)。
  窄Runtime集成也已通过：同一真实Package/Plan的原版与TP2均完成31次执行并逐字节
  一致；完整layer0稳态p50为10.696→10.452ms（+2.343%），p95为
  11.286→11.118ms（+1.506%）。完整78层也已接入并通过三组交错warm A/B：零读盘、
  100% routed-Expert命中时，decode均值244.562→226.708ms，吞吐
  4.089→4.411tok/s（+7.88%），p95改善；38个完整前向的二进制捕获与冻结参考逐字节
  一致。该路径保持opt-in：Head仍保留完整Resident，当前只是计算分布，不是内存缩减；
  下一步只选择一个实测最大的Resident带宽消费者做同样的bounded双机门。
- [ ] Z4 基于Z3后profile评估latent BMM与shared计算的合法重叠、resident并行；
  不是简单把更多Expert挪给Worker。不扩建观测框架，不降低Lease/数值门。同GPU的
  shared/routed辅助流候选已完成真实双机A/B并被性能门否决：完整输出bit-exact，
  但128槽稳态零读盘p50为20.552→20.743ms（慢0.93%），见
  [证据](../../reports/glm53-753b-dual-node/shared-routed-overlap/README.md)。该候选保持
  opt-in，不进入正常Runtime。Owner-local grouped候选也已完成并否决：全部中间产物与
  串行Driver逐字节一致，但双Owner常见的4 Expert CUDA p50慢0.46%，单端完整Top-8
  也仅快1.20%；见[证据](../../reports/glm53-753b-dual-node/grouped-expert/README.md)。
  不把减launch数冒充带宽收益，也不接入OwnerExecutor。完整78层O-projection TP2
  已完成；后续按真实profile选择下一个Resident矩阵，而不是继续扩建调度基础设施。
  - [x] Z4a沿同一私有Plugin seam拆分BF16 LM-head词表行。两个fresh离线rank1产物
    逐字节一致；完整模型14帧/15份归一化元数据与O-only逐字节一致。三组交错warm
    A/B为225.584→221.915ms，节省3.668ms/token，吞吐4.433→4.506tok/s
    （+1.65%），p95改善；全部reset为4200/4200命中、零读盘。Release与
    ASan/UBSan通过，保留opt-in。[证据](../../reports/glm53-753b-dual-node/lm-head-tp2/README.md)。
    Head仍持有完整LM-head，故这只是计算分布，不是Resident内存缩减。
  - [x] Z4b重新profile已接受的O+LM路径。9个warm decode中，墙钟
    225.119ms/token，GPU活动174.772ms/token，未覆盖50.346ms/token。Resident流仍是
    关键路径：O projection 21.198ms/token，latent q/value BMM合计20.479ms/token，
    q_b/indexer/shared-w2所在K2048类合19.741ms/token。独立认证RDMA小消息p50至少
    177.224us；若按每层q/value分拆，156次join的纯延迟下界已是27.65ms/token，
    还未包含远程计算和拷贝，大于当前latent BMM全部时间。因此明确否决细粒度
    latent-BMM TP2，不为已知会变慢的方案写代码。
    [证据](../../reports/glm53-753b-dual-node/o-lm-profile/README.md)。
  - [x] Z4c粗粒度候选已完成并否决：Worker在已有routed Expert RPC内用同一原生
    `DriverSharedExpertM1Bundle`计算完整shared Expert，将12,288B BF16结果附加在同一
    response；Head跳过本地shared W13/SwiGLU/W2，仅保留原`add_routed`。候选必须是
    私有opt-in，不改Generic Runtime/公共ABI，不增加远程往返；rank1零route时回退
    本地shared。75层约2.657GiB shared权重、生命周期、完整78层和14帧逐字节Oracle
    均通过；修复了借用Runtime stream的Coordinator晚于Runtime析构问题。同GPU的
    shared/routed流重叠仅将3.590提升到3.642tok/s，仍比接受的O+LM 4.508tok/s慢
    19.2%，因此两机拓扑不继续调优或加入自适应阈值。见
    [证据](../../reports/glm53-753b-dual-node/remote-shared-expert/README.md)。下一候选
    只允许分布一个实测Resident关键路径且每层最多一次join；先做bounded可行性门。
  - [x] Z4d按Top-8原始ordinal精确均衡两端Expert工作。两节点各持有完整19,200-Block
    catalog，保持全部Expert、原ordinal和原权重归约；公共ABI、Generic Runtime和wire
    未变。完整14帧/566角色、1,050 dispatch、8,400 Lease与冻结参考逐字节一致，全部
    dispatch严格4/4。三组交错warm A/B为222.516→205.310ms/token，吞吐
    4.494→4.871tok/s（+8.38%），p95改善；warm reset两端均零读盘。Expert关键路径
    约103.15→85.32ms，非Expert残余仍约120ms，故接受为下一opt-in基线并停止微调
    Expert分片。见[证据](../../reports/glm53-753b-dual-node/balanced-replicated-experts/README.md)。
    默认仍为modulo；64-token、注入失败和长期缓存门通过前不改默认。下一项只profile并
    处理约120ms的Resident/Router/同步/归约主路径，不再重复已否决的grouped实验。
  - [x] Z4e只在Head本地四路Expert完成后启动shared Expert辅助流，用它填等待Worker
    四路结果的尾部，并在原shared节点join；没有改公共ABI、Generic Runtime、wire或
    Expert数学。首轮逐层走普通Driver并缓存已验证Resident指针，后续调用才重叠。
    完整14帧/566角色、1,050 dispatch、8,400 Lease与官方冻结参考直接逐字节一致；
    Release及ASan/UBSan通过。当前时刻C/B/C门为205.602→194.027ms/token，吞吐
    4.864→5.154tok/s（+5.97%），p95改善；三次warm reset两端均零读盘，96GiB下
    无OOM且资源归零。实测节省11.575ms/token，约覆盖旧profile所示12.667ms尾部
    上限的91.4%，故接受为下一opt-in基线并停止微调该seam。见
    [证据](../../reports/glm53-753b-dual-node/shared-expert-local-owner-tail/README.md)。
    新调度Head-only Nsight也已闭合：九个warm decode的profile窗口197.580ms/token，
    GPU activity 176.800ms、未覆盖20.781ms、kernel union 175.687ms；相对旧profile
    未覆盖时间减少11.214ms，与实测收益一致。即使清零全部未覆盖时间，同kernel的
    profile-local上界也仅5.692tok/s，故shared-tail分支关闭。下一候选必须减少、粗粒度
    跨机并行或跨token摊薄计算，不再做小尾部调度。profile为seccomp unconfined且无
    96GiB cgroup的归因样本，不冒充性能/数值门。
  - [x] Z4f已收敛类map/reduce的层内分布候选。只拆q_b在最乐观通信下
    仍回退到4.975tok/s；32/32 Head链在拼回完整attention value并保留现有
    output-row O-TP时，故意连Head-only indexer也减半后仍只有5.274tok/s。唯一
    勉强越过收益门的是32/32 Head + K-shard O单响应，理想为5.467tok/s；
    但两个fresh GB10数值探针证明，最佳FP32 partial归约转BF16仍有9/6144个
    元素不一致，正反向DeepGEMM `C`累加也不能修复；完整K的FP32控制组则
    仍与冻结BF16逐字节一致。因此在数值门关闭当前精确M=1层内map/reduce
    分支，没有扩建wire、TP Plan、32-Head Plugin或公共Runtime。见
    [证据](../../reports/glm53-753b-dual-node/exact-map-reduce-feasibility/README.md)。下一高杠杆
    候选转向官方MTP，先冻结独立draft图真值，再用exact target batched verification
    验证跨token摊薄；不立即扩建portable speculative框架。
  - [x] Z4g官方layer 78 MTP S0真值门通过。两个修正p95统计后的fresh GB10进程中，
    79个中间/CUDA/cache二进制产物全部逐字节一致；K=1/K=4 warm CUDA median均值为
    11.293/44.869ms。12个teacher-forced K=4窗口的接受前缀分布为
    `0:2,1:4,2:3,3:0,4:3`，均值1.833；这只是proposer诊断，尚未执行Target批量验证、
    tentative KV提交/回滚或Mirage在线路径。见
    [证据](../../reports/glm53-753b-mtp-s0/README.md)。公共ABI、Generic Runtime与Plan
    均未改变。下一项严格限定为同一冻结profile下的真实Target M=2 reference；可信后才
    依次扩M=3..5和prefix layer 0/3/6，不把M1拼接当Oracle，不先重建全部M2..5 Plugin。
  - [x] Z4h官方layer 0真实Target M=2短边界已冻结。两次fresh GB10运行的36个二进制
    产物全部逐字节一致；真实M=2的hidden/residual/MLA cache与顺序M1一致，但
    `wk_weights_proj`有1个BF16元素差`0.001953125`，继而在indexer FP8 cache物理
    `slot=4/component=23`留下`7→6`的1-byte差异。两边再执行相同M1 continuation后，
    hidden/residual/新增cache delta仍逐字节一致，旧byte只原位保留。因此M=2必须有自己
    的官方Oracle，不能声称sequential-M1状态逐字节等价。当前长度小于`index_topk=2048`，
    TopK相同不构成排名证据；下一门先测causal length 2049，再依次冻结M=3..5。见
    [证据](../../reports/glm53-753b-target-m2/README.md)。公共ABI、Runtime、Plan和AOT未改。
  - [x] Z4i官方layer 0真实Target M=2首个TopK排名边界已冻结。原生
    `persistent_topk`通过原子收集只保证集合，fresh进程中的顺序及BF16归约不稳定，故
    原始无序输出被拒绝。固定选中集合后按token index升序规范化；M1/M2均从同一
    2048-token快照重新分配cache并reset workspace。两次fresh GB10进程各44个产物、
    17,334,144B全部逐字节一致，树SHA为`8b06e46b…`；有效logits、实际MLA query、TopK、
    完整cache及相同continuation闭合。M1/M2 suffix仍按`batch_invariant=false`分别冻结，
    不用M1冒充M2，也未放宽数值门。见
    [证据](../../reports/glm53-753b-target-m2-topk-boundary/README.md)。下一步只在同一
    规范排序语义下冻结M=3…5，并让真实Package→ModelRuntime消费对应Oracle；公共ABI、
    Generic Runtime、Plan和AOT未改，性能门未运行。
  - [x] Z4j同一runner已冻结官方layer 0真实Target M=2…5容量门。四个shape各做两次
    fresh GB10进程，每次44个模型/cache artifact；同一M的两次运行逐文件完全一致，
    TopK集合及规范顺序一致。M=3起跨shape差异只额外写入indexer K cache，并使下一
    token在这些新位置的indexer logits不同；主attention cache及下一token的
    hidden/residual/query/TopK仍逐字节一致。因此契约明确为“每个M独立exact Oracle”，
    不把多个M1冒充M>1，也不要求不同kernel shape之间byte-exact。见
    [证据](../../reports/glm53-753b-target-batch-capacity/README.md)。下一门只接通真实
    Package→Generic ModelRuntime的M=2…5 layer-0执行；不横向扩建、不先做性能优化。
  - [x] Z4k先闭合该主线的首个原生算子：QKV-A M=2。两次fresh AOT build的M2 GEMM、
    M2 quant和共享reduce cubin/receipt逐字节一致；纯Driver Plugin用两个instance交替
    运行100次，完整192-byte scale、FP8输入、41,984-byte split-K中间量、combined BF16
    和三路pitched输出均与两份官方fresh reference逐字节一致。Compute Sanitizer为
    0 error/0 leak，Release、ASan/UBSan契约和Query/RoPE回归通过。见
    [证据](../../reports/glm53-753b-qkv-a-m2-driver/README.md)。这不是完整layer或Runtime
    验收。Plan v1 的正式输出仍为 final_hidden/logits/greedy，不能通过给 QKV 输出改名来
    伪造三节点 ModelRuntime 验收。下一 Runtime 门是完整 prefix-1/layer-0 C2；按计算顺序
    先闭合其中每个真实 M=2 算子，再发布对应 bounded Package。

### Z4l：完整 layer-0 C2 的前半段（2026-09-15，进行中）

固定实际 suffix `[358,2776]`、positions `[2048,2049]`，继续使用 Z4j 中 M=2 的
独立 Oracle。C2 表示容量为两个 token；不以两次 M1 的数学结果替代真实批量结果。

- [x] Adapter 显式接受 token_capacity=1/2，默认 C1 Plan 身份保持不变；C2 QKV 使用
  已测 65,024 B workspace 和完整 192 B input-scale，KW 使用 33,555,200 B workspace。
- [x] token I/O、initial RMSNorm、KW 与 Norm/RoPE 的私有 Plugin C2 descriptor/边界
  检查；公共 ABI、Generic Runtime 不加入模型分支。Linux Release 四项 contract 通过。
- [x] 真实 Package 权重 → native embedding → initial RMSNorm → KW，两个独立进程
  输出一致；KW combined 与 Z4j 两份官方 batched-M2 reference 逐字节一致。
- [x] 独立 native QKV 消费上述 RMSNorm 输出；完整 scale、split-K/workspace、三路
  输出保护检查通过，沿用已验 M2 ELF。
- [x] 2112-position BF16 RoPE 表由同一官方配置/native reference 两次独立产生，
  270,336 B 逐字节一致；未修改旧 128-position Package。
- [x] native Norm/RoPE 消费实际 QKV/KW，恢复 Z4j 的完整 cache-before；两套完整
  cache-after 共 1,664,256 B 均与两份官方 batched-M2 reference 逐字节一致。
  Main Review 修正探针的 indexer SoA 检查：每页 K[64,128] 后跟 scale[64]，不能
  按连续 132 B token 行推断写窗。MLA 保持实际 656 B entry 检查。
- [x] embedding、RMSNorm、KW、QKV、Norm/RoPE 的 Compute Sanitizer 均为 0 error、
  0 leak；Norm/RoPE 原 M1 四模式回归逐字节通过，memcheck 同样干净。
- [x] 两个 fresh 进程从已冻结 cache-before 恢复官方 layer-0，各执行一次相同 M=2
  suffix；16 个新增 QKV/Norm/RoPE 产物逐字节一致，旧 hidden/residual/query/TopK/
  logits/完整 cache 全部保持原结果。Main 独立核对 13 个 native 中间产物/operand
  与全部 cache；`check.py` 通过。没有重算 2048-token prefix。
- [ ] 按顺序接通 q_b、latent BMM、
  query/selector、sparse MLA、O projection、dense FFN 和尾部，逐算子定位第一处差异。
- [ ] 实测全部 C2 workspace 后生成新的 bounded Package；真实 ModelRuntime `run(2)`
  完成整个 layer-0，再推进 layer 3/6、M3+、78 层与实际 speculative 验证。

本阶段独立 probe 之间由离线测试传递原始中间结果，尚不是 ModelRuntime 的完整 forward，
也不提供新的 decode tok/s 结论。原始路径、SHA 和未完成门见
[前半段证据](../../reports/glm53-753b-layer0-m2-prefix/README.md)。
完整 M4/M5/M6 和多机正常运行 Goal 仍未完成。

## 本轮复盘与提速顺序（2026-09-15）

以下顺序优先于 Z4j 中“先扩 M2…5”的旧排队，不修改历史证据或数值门。
保留既有 v1 seam；Main 独占 GPU、公共契约、集成和此计划，最多三名 Agent 分别负责
q_b/indexer 测量器、只读性能复核、只读批量 Expert 可行性。禁止并发 GPU 实验。

### 主要矛盾与不再重复的工作

- 1.726 tok/s 是旧 modulo/RDMA 的 64-output/reset；5.154 tok/s 是新路径的
  4-output/零读取短测，两者不能计算直接提速倍数。本轮已补长测，见
  [复盘](../../reports/glm53-753b-dual-node/long64-recheck/README.md)：同 ELF A/B/A
  固定归属 1.8012/1.8027，均分 1.4309 tok/s；均分每 replay 多换入 290.273 GB。
  当前 shared-tail 均分路径也仅 1.4472 tok/s，不再优先作为正常长请求基线。
- short cold 读取由 2765 块变为 3302 块，增加 537 块/20.43 GB；严格 4/4 按 ordinal
  均衡可能将同一 Expert 放到两个 Owner 的缓存中。短测收益不证明长测换入收益。
- 已接受调度的 profile 空档仅约 20.8 ms；清零且 kernel 不变的局部上界约
  5.69 tok/s。停止 shared-tail 小修、旧 grouped、remote-shared、细粒度 latent TP，
  不将这些候选被否决外推为所有 CUDA/并行算法都无空间。
- MTP 目前只有 teacher-forced proposer 诊断和逐 shape Oracle。没有在线接受率下界，
  没有真实 batch/提交/回滚总成本，也未证明不同 batch shape 的 KV 轨迹等价。

### 执行与验收矩阵

| 顺序 | 最小交付 | 验收与止损 |
|---|---|---|
| S1 当前长测 | 重用已接受 ELF/Package，4 输入、64 输出、reset；同 1848/2416 槽与每机 96 GiB，先一轮再交错对照 | 134 forward、两轮真实生成 IDs、退出/资源闭合；分别报告首轮/reset 的 63 次 decode、4 次 prefill 及每 Owner 整轮 reads/hits/bytes；不把整轮读取冒称 decode-only |
| S2 按长测选择 | 若均衡造成换入回退，先分析当前路由记录里的重复驻留/淘汰，限定一个私有 Store 缓存复用候选 | 全 Top-8/ordinal/权重/Lease 不变；同输入容量的长测吞吐至少 +5%，p95 不回退，数值/资源通过才接纳；不先写预测框架 |
| S3 单一 K1/M2 | 完成现有 q_b/indexer M2 测量 → layer0 完整 C2 → layer3/6 routed C2 | 同一 per-M 官方 Oracle；实测 workspace、完整 TMA footprint；提供实际 resident/routed 批量成本及 Expert union，不用 2×M1 冒充批量收益 |
| S4 完整 K1 循环 | 78 层 Target batch + native draft + 接受/拒绝 + tentative KV 提交/回滚 | 全接受/零接受/部分接受、跨页、reset、连续反馈与同语义参考闭合；同请求总时间计入 draft、读取、通信和回滚，在线吞吐至少 +10% 且满足 96 GiB；失败保留 M1 |
| S5 再决定扩展 | 只有 S4 有真实收益才做 K2+ 或更大 batch；随后扩 prompt/context | 冷/热、短/64-output 分开统计，报告实际 acceptance 分布，不对 1M 或 20 tok/s 作外推 |

S3 的小型测量器可与 S1 的 Main 真机工作并行开发；GPU 由 Main 顺序运行。
先不构建全部 M3…5 AOT/Package，不重建 730 GB Expert Store。现有 128-position
完整模型与 2112-position 单层 C2 是不同范围，不互相冒充长上下文能力。

### MTP 收支门（条件估算，不是性能结果）

每轮实际成本为 `D + V + C`，实际推进 `1 + A` 个 token；D 为 draft，V 为完整
Target batch，C 包含额外调度/通信/提交回滚，均不能漏计。基线暂用同零读盘条件
`T1=194.027 ms`；转到长工作量必须重测对应基线，不套用此值。

`V + C < (1 + A) × T1 / 1.10 − D` 才有至少 10% 吞吐收益。

- K1：D=11.293 ms；旧 teacher-forced 首 draft 命中代理 10/12 时门为
  312.085 ms；假设 p=0.5 的压力情景门为 253.289 ms。
- K4：D=44.869 ms；旧诊断 A=1.833 时门为 454.897 ms；假设 A=1 的压力
  情景门为 307.907 ms。压力情景不是统计保证，在线零接受也必须记录。
- 这些窗口来自同一短历史且重叠，不能承诺在线接受率。当前 MTP 峰值 14.65 GiB
  还必须与主模型、KV、Arena 一起计账，避免通过挤掉 Expert 缓存制造虚假收益。

### 本轮 Todos

- [x] 重新核对短/长性能口径、已接受优化与被否决候选，独立复算 MTP 收支。
- [x] 新路径 64-output 首轮准入及同 ELF A/B/A；已确认均分的缓存代价，S2 优先。
- [x] S2a：固定归属 + 现有 shared-tail 的 local.count 0..8 安全门；Release 与
  ASan/UBSan 通过。14 个完整 78 层/566 角色 forward 与冻结参考逐字节一致，
  1,050 dispatch/8,400 Lease 闭合。长测为 1.8309 tok/s，相比固定归属对照
  1.8012/1.8027 只快 1.56–1.65%，未达 +5% 门；保留 opt-in，不继续微调。
- [x] S2b：固定归属真实完整 10,050 dispatch/134 forward 轨迹，两端 20,006 calls
  的 LRU read/hit/bytes、阶段及累计全部精确复现；所有生成反馈与冻结参考一致。
  已有衰减频次 `.99` 首轮多读 4.78%、reset 多读 3.80%，在首个筛选门否决，
  不送入 native 或继续扫参数，不用 prefill 少读掩盖 decode 多读。
  Main 独立复算与 Agent stdout 逐字节一致；新诊断上限 16384 的 Release/san
  RED→GREEN 通过。见[证据](../../reports/glm53-753b-dual-node/cache-reuse/README.md)。
  此项完成的是候选筛选，不是缓存问题已解决；下一优先项回到 S3 实际批量执行。
- [x] q_b/indexer 现有测量器支持真实 M2、默认 M1 保持；19 项 host 回归通过，
  两套官方 C2 normalized-q 输入均准入。该项仅为测量器准入；GPU 证据见下一项。
- [x] q_b/indexer M2 GPU 测量：各两次 fresh 进程，已复制的完整输入/量化/输出
  逐字节一致，同一 frozen profile。实际均 F=1、无 GEMM scratch；完整 native
  workspace 为 4096 B FP8 + 64 B TMA scale = 4160 B，已回填 Adapter C2，
  默认 C1 仍 2112 B。原 Oracle 的逻辑 strided scale span 56 B 不作为 TMA 容量。
  fresh JIT cubin 的字符串表不一致，不称 AOT 复现通过。
- [x] q_b/indexer M2 AOT 独立构建：Release A/B 与 ASan/UBSan 构建的四个
  M1/M2 cubin 原始字节分别一致，三轮真实 host contract 测试通过。
  C2 激活预加载 M1/M2，launch 不新增 JIT/分配；这不代表设备数值或整层通过。
  证据位于 `reports/glm53-753b-layer0-m2-prefix/q-b-native-build/`。
- [x] q_b/indexer M2 纯 Driver 数值、M1 回归、memcheck：12 组
  （两 ID × M1/M2 × Release/sanitized/memcheck）全部退出 0，Main 独立读取
  完整 raw 均 bit-exact。每组 100 launches、双实例、guarded/exact-sized，
  四份 memcheck 均零错误/零泄漏；没有替代完整层、allocation trace 或吞吐门。
- [x] 真实 M2 latent/value BMM 测量：两个 fresh 原始 suffix 进程、28 项产物
  逐字节一致，全部旧输出/cache 不变。实测两次 cuBLAS 调用绑定 32 MiB
  workspace；这是配置容量而非最小 scratch。Q-noPE token stride=16384，
  原 Q 输出为 head-major；Plugin 直接写 Plan token-major，不在线 repack。
- [x] BMM C2 实现与独立数值门：真实 Package UK/UV → 原生 Plugin，M2 以及
  默认 M1 各跑 Release/sanitized/memcheck，共 48 次实际 launch，全部 raw
  bit-exact，M2 四项逐 token 比较误差为零，显存检查零错误/零泄漏。
  Release/san host contract 与 7 项 Python 回归通过；历史 reader/receipt 未改写。
  另以真实 M1 输入补 C2/T1 三种模式：活跃输出仍 bit-exact，未使用的第二行
  完整保持 a5，memcheck 干净。新的 M2 全 CUDA API trace 在 8 个 online
  范围内捕获 56 次成功调用、8 个关联 kernel，无 CUDA 分配/加载/同步，完整
  输出仍 bit-exact；UM 迁移追踪不受工具支持，不外推 UMA 或完整层。
- [x] Query/RoPE 真实 M2 Oracle：两个 fresh suffix 的 45 项 raw、每份
  537,600,059 B 全部相同，与历史 16 项 Norm、q_b/indexer 和 latent BMM
  实际输出相连；完整三个输出 155,904 B、原 whole-suffix/cache 均不变。
  cubin 仍为 `674f2237…ddb0`；实测 grid=3×2×32、32 参数、shared/global/profile
  scratch 均零。输入 index-weight token stride=160，实际输出 stride=32，不能混用。
  上游 1M RoPE 表与本次 2112 KV 容量不同；保留完整原表分块，不改共享 publisher。
- [x] Query/RoPE C2 主机实现：full C1/C2、128/2112 表，shared 仅 C1/128；
  严格 selected capacity/table 上限、完整 inactive ranges。Main 独立 Release/san
  contract 通过；修正两个 native target 并发生成同一 cubin header 的 Make 竞态。
- [x] Query/RoPE 原生数值门：C1/T1、C2/T2、C2/T1 × Release/sanitized/memcheck
  九组均退出 0、72 次真实 launch；Main 独立读取完整 stdout，所有 active 输出
  与固定官方 Oracle 一致，三个 inactive tail 完整保持 a5，三份 memcheck 零错误/
  零泄漏。C2/T1 使用历史真实 M1，不截取 M2 首行。两 stream 为交替同步，不是
  并行性能证明；旧 C1 Package 未修改，不外推 shared-indexer M2 或完整层。
- [ ] 下一段：indexer/select → sparse MLA → O projection → dense FFN/尾部的
  真实 M2；沿用同一 frozen suffix，最后统一发布 C2 bounded Package 并接 ModelRuntime。
  - [x] 确认当前 indexer/select 与 sparse MLA 都仅准入 C1/128，不能直接启动
    C2/2112。选择器的 TopK=2048 是历史 token 选择，不是 routed Expert Top-8。
  - [x] 复用同一 suffix runner 观察 indexer logits/TopK 与 sparse MLA 的真实
    M2 调用：位置 2048/2049、33 页 cache、canonical TopK、有效中间 spans、
    entry/ABI/grid/tactic 与实际 workspace；不按 M1×2 猜预算。
    - [x] 官方 A/B 均退出0，32份模型 tensor 全字节相同；旧 whole-suffix/profile
      不变，三个 Query 输出和 value BMM 输入均以实际 bytes 闭合。TopK56B
      四指针及 MLA11/7 参数、跨 launch workspace alias/offset 已独立复核。
      实测 logits stride2304/backing18432 B、TopK memset6176 B、MLA chunks6；
      仅读取原 kernel 已初始化的6个 mid_out splits，完整 mid_lse 尾部 sentinel正确。
      复核脚本 `check-attention-measurement.py --self-test` 通过；host Release/san
      trace 透传/getter门通过。不把原大 backing 或 view 跨度冒称最小 workspace。
    - [x] 补 DeepGEMM scheduler/logits raw launch/TMA/ABI：两次 fresh 原调用输出
      exact；实际7/12参数、4个完整TMA map与输入地址绑定、shared128/76804 B、
      logits stride2304/pages33。独立checker和4个损坏输入门通过，host23项Release/san
      通过。复用5项输入，不重算prefix。见同目录 `deepgemm-attention-measurement/`。
    - [x] 固定 indexer/select native workspace，完成原ELF准入与实际 Plugin 门。
      M2 logits采用冻结的原ELF；两份 fresh JIT cubin 不同，未称可复现 AOT；
      本次 MLA metadata 未保留 Python tensor 地址，不称全部 tensor 地址逐项join。
  - [ ] 实测后扩现有 Plugin 与 native probe；C2/T2 数值、C1 回归、C2/T1
    inactive rows、Release/sanitized/memcheck 闭合。统一回填 Adapter 后产生新
    bounded Package，旧 C1 Package 与 receipt 不修改。
    - [x] Sparse MLA C1/128、C2/2112 三种case×Release/sanitized/memcheck九组通过，
      1,800次实际Plugin执行，全部活跃中间值/输出exact、inactive保持a5、memcheck
      零错误/零泄漏。C2工作区4211456 B已回填Adapter，24项Plan测试通过；只读review
      及Main全文review/独立raw复核通过。初版Debug/O0测试器300秒超时保留，ASan
      改用-O1后检查不变全部通过。原M1预算与旧Package未改，无整层/吞吐新结论。
    - [x] Indexer/select C1/T1、C2/T2、C2/T1九组真实数值/内存门通过，1800次Plugin
      执行、三个memcheck零错误/零泄漏；有效logits/完整schedule/length/table/selected
      与冻结Oracle逐字节一致，inactive保持a5。补上原参考的canonical排序，CUDA glue
      两次构建一致、sm120/无PTX；M2 logits仍标原二进制导入，不冒称fresh JIT可复现。
      25344 B已回填Adapter，25项Plan tests通过；Main独立raw与source/ELF复核通过。
      见 `indexer-native-build/`。完整layer0/新的bounded Package仍未通过，不新增tok/s。
- [ ] layer0 C2 完整 Runtime；layer3/6 的实际 batch Expert 成本与 correctness。
- [ ] K1 的完整模型接受/回滚/continuation 与端到端性能门。

2026-09-16 补充：完整 long64/cgroup/退出/反馈序列检查也已通过；固定归属仍有
427.991 GB/replay 换入、72.01% 命中。S2 缓存复用候选筛选已完成并否决，
当前优先 S3 真实批量执行，不再微调同步尾部。
全部原始证据、重算脚本、RED/GREEN 日志见上方长测报告。Main 另修复了非
REMOTE_SHARED Worker 的重复执行；实测 Worker ELF 启用了该宏，此 bug 不解释
已报告的长测回退。公共 ABI、Generic Runtime、wire 和默认 modulo 行为未变。
R2/R4、M4/M5/M6 与正常使用 Goal 仍未完成；没有 commit/push。
