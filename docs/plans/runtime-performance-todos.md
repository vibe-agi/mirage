# Mirage 执行 Todos

2026-09-19 主线切换：用户终止 GLM 后续实验，授权删除 GLM 权重和生成产物。
**当前唯一执行队列：[DeepSeek-V4.1-Flash 计划与 Todos](deepseek-v41-flash-bringup.md)。**
下文保留历史范围；未完成项不因此通过，也不再自动恢复 GLM/Qwen 性能队列。

更新：2026-09-12（SG）。F1–F6 已通过，[最终验收与证据](../../reports/glm53-753b-full-target-bringup/final-acceptance.md)。当前计划：[完整常驻模型与vLLM的执行效率对照](fully-resident-engine-comparison.md)。旧[N节点优化计划](glm53-dual-node-exact-performance.md)已按用户最新指令暂停，保留未完成状态，不再自动推进其小优化。
只有证据可复核才勾选；本清单不替代原M4/M5/M6门。

## 当前主线：先定位基础执行效率的大头问题

- [x] [最新追平切片](qwen3-native-parity-tail.md)：并行但不减少校验、同运算树Norm、必要padding清零和直接GQA输出；27算子/4racecheck/66错误恢复/全图memcheck通过。最终三组51.80tok/s vs正常vLLM53.35，达到97.1%，首字0.282vs0.184s；追平仍未完成。
- [x] 四个显式GEMM tile试点均保留原数值门和完整模型对照；都未提供可保留的速度收益，默认retained不变，不继续盲扫tile。原始失败/较慢证据完整保留。
- [ ] 下一项先让双方真实decode的profile工具/预热/位置一致，再定位剩余约0.56ms/token；不由重型profiler中的CPU提交数值推断瓶颈，不降完整数值/UMA验收门。

- [x] 用户再次纠偏后，Main 已暂停新 QK/RoPE、routed 移植分支；保留现有工作，不以单算子验收数量代替完整对照进度。
- [x] Main 源码复核：当前 prefill 确为逐 token 完整前向/greedy回读；Expert逐route和逐node完成点是候选，但旧E2a不支持凭同步数量宣布根因。
- [x] 首份诊断交付：同一完整Qwen模型、全部权重常驻，Mirage/vLLM完整结果及Mirage实际GPU时间线；已定位串行Prefill为约90.5%的请求耗时差。正式配对及完整中间数值/路由验收另列，不与753B成绩混比。
- [x] 最小完整链与整体诊断试跑：QK/RoPE、routed执行、Resident recipes/Plan及入口已贯通真实48层；正式数值资格不因试跑自动关闭。
  - [x] 完整官方 source→Plan：436 nodes/436 Resident views/48 domains/6144 Experts；统一校验器与3项Compiler接口测试通过。
  - [x] Qwen Resident compiler接现有Build，Main全文Review及新旧60项Python测试通过；实际完整436 views/2,185,760,768 B构建完成。
  - [x] 统一原生入口连接真实Package loader/ModelRuntime/ExpertStore；Head Release构建、3项CTest通过，ldd无Python/Torch/vLLM。旧生成器新增单token输入/隐式Session position，host Release/SAN均通过。
  - [x] 真八Expert routed Plugin：10回放全部8 route outputs/最终BF16 bit-exact；device memcheck零错漏。QK/RoPE原正常图cubin已实际执行/同输入重复一致，device零错漏，但没有因此冒称全模型或独立QK数值Oracle通过。
  - [x] 完整6144 Expert Package、绑定/全预热Activation发布；真实固定1024输入/256输出与reset均完成，两轮生成IDs与参考一致、计时读权重/Fault0。仍需正式配对与完整数值/路由比较。
  - [x] 首份大项诊断：TTFT32.416vs0.183s，decode31.194vs53.154tok/s，约90.5%请求时间差位于串行prefill；完整decode单次Nsight也证实逐路Expert GEMM是主要GPU大项。[边界与数据](../../reports/qwen3-fully-resident-control/initial-diagnostic.md)。
- [x] 依据上述诊断实现真实C1024 Prefill：不改通用Runtime/v1 ABI，保留C1二进制和Package；QKV/O/GQA/Basic/routed的固定参考比较通过。
- [x] 新C1024 Package独立发布并验证旧Binding仍有效；完整48层1024输入/256输出及reset实跑通过。首字0.332s、整请求8.598s；两轮生成IDs相同，6144权重全常驻、计时Fault/read0，平台资源完全退役。
- [x] 新批量路径三组交错完整同模型诊断计时：中位TTFT0.332/0.186s、decode30.99/52.71tok/s，生成IDs相同；[报告](../../reports/qwen3-fully-resident-control/batch-prefill.md)。当前约96%剩余请求差在decode。
- [x] 新批量选择性device补验：QKV/O1024、routed65、QK1024/3 memcheck零错误/泄漏；完整15×65+49-token Prefill与256生成/reset输出同参考、无timed读/Fault。host Release/SAN及Qwen33/旧GLM Plan21测试已过。
- [ ] 独立完整中间activation/所有Router、完整GPU sanitizer/UMA账本对照仍开放，不由以上有限验收替代。
- [x] 下一项大头已实做：独立Expert Block的跨Expert grouped Decode，原Oracle全部8路中间量/输出bit-exact、device无错漏、完整模型/reset通过；三组同包对照31.03→37.57tok/s，吞吐+21.09%、耗时-17.41%。[报告](../../reports/qwen3-fully-resident-control/indirect-decode.md)。不冒充旧753B20%耗时门。
- [x] Host-visible分配控制实验：同binary/Package三组pinned vsregistered，decode37.489/37.471tok/s基本不变；Prefill−8.62%但整请求仅−0.387%，默认不切换，不把它当Decode大头。[报告](../../reports/qwen3-fully-resident-control/host-memory.md)。
- [x] 同流Resident完成点合并三组实测37.56→38.96tok/s（+3.72%），保留旧753B反例，不以计数代替收益。
- [x] 真LM-head相同kernel确认device权重访问更快；Resident完整拷贝三组39.02→42.28tok/s（+8.36%）。
- [x] 全常驻Expert Arena设备副本三组42.04→44.97tok/s（+6.96%）；vLLM52.71仍未追平。[报告与内存代价](../../reports/qwen3-fully-resident-control/device-residency.md)。
- [x] 新设备路径完整尾块/reset、PackageRuntime全套Release/ASan/UBSan、bounded CUDA memcheck通过；复制失败回滚与Lease跨Runtime生命周期已测。不据此关闭完整数值/UMA门。
- [x] [Expert完成点与后续Resident合并](qwen3-deferred-lease-completion.md)：新增异步Expert生命周期测试、host Release/SAN和native13CTest通过；三组44.832→45.106tok/s，仅+0.612%，非主要差距。生产候选已撤回，证据与增强生命周期测试保留。
- [x] vLLM相同编译配置下CUDA Graph default/NONE单组归因：53.362/46.782tok/s，差2.636ms/token；Inductor与Norm/Act融合保持，生成IDs相同。不是Mirage Graph收益测量。
- [x] [原生GPU-resident Decode/Graph](qwen3-native-graph-decode.md)最小实现和有界验收：真实128-Expert Window、动态高ID、全部8路中间量/输出、六负例和device memcheck通过；通用Runtime仍不识别模型。
- [x] 48层GPU路由完整1024/256/reset及尾块通过，decode CPU acquire=0、timed读/Fault=0；但独立三组44.99→44.08tok/s，单独GPU路由不作为提速默认。
- [x] 整段T1 CUDA Graph已实现，独立position、正常T>1、reset/资源依赖退役；Main Release/SAN各8项通过，SDK故障RED→GREEN。QK/GQA新cursor真机数值不变。
- [x] Global与affine Graph候选完整生成/reset试跑通过（仅token和有界算子数值，非完整中间态资格）；单次约48.6–49tok/s，尚未追平正常vLLM。
- [x] 新Graph路径三组三方交错实测：旧Mirage44.818→新48.650tok/s（+8.55%），正常Graph vLLM53.095tok/s。达到约91.6%，追平门仍开放；[报告](../../reports/qwen3-fully-resident-control/native-graph.md)。
- [x] 当前Graph新采15连续decode时间线：W13/W2与QKV仍是GPU主要工作；正常M1 TMA/launch形状已核一致，C1024多读activation假设不成立，不据旧profile推断新Graph差距。
- [x] 最终整图device检查：真实48层1024输入/16生成/reset，memcheck零错误/泄漏；13个真实CUDA小Package集成、10,000同步stress与1,000 io_uring batches通过。原测试路径错误的失败日志保留，重跑通过未冒充旧失败成功。
- [ ] 根据实际时间线继续定位剩余kernel和CPU-GPU空隙；旧E2a在753B无稳定收益的反例须保留，不凭同步次数宣布提速。仍不恢复SHA/网络/预测小优化。
- [x] 停止旧微优化队列及后续实验准备；已有native任务终态后只保留结果，不启动下一轮。
- [x] 完整 Qwen FP8 snapshot 下载及一次全量验证：17 文件、32,468,972,422 B；复用已有下载/验证模块，未引入新框架。
- [x] Main 阅读完整 family 适配缺口和数值契约；明确 GQA/softmax Router/FP8 shape 尚未实现，不修改通用 Runtime。
- [x] 参考侧完整 Qwen vLLM GPU 执行 smoke：固定1024输入/256输出实际exit0，正常图/融合不关闭；53.1544 tok/s仅为单边样本。另一次native witness/profile实测CUDA参数与48个BF16 KV声明。统一数值合同/完整96GiB物理账本仍开放。
- [x] Offline Qwen家族源契约与官方完整inventory闭合；Main完整Review并修dtype别名冲突，新测试9/9、inspection15/15、compiler10/10。12个代表性post-load权重/scale与现有离线转换逐字节一致。没有注册假Adapter，没有宣称native执行支持。
- [x] Main 独立复跑未改变实现的 Linux C++ Release 17/17；16个冻结native输入SHA一致。不是新的Qwen CUDA资格；不恢复旧性能队列。
- [ ] 按实际普通/Grouped GEMM及FA2 GQA路径冻结新的native shape、完整TMA footprint、workspace、舍入与Artifact；复用离线发布和Driver所有权机制，不复制旧GLM尺寸常量。
  - [x] QKV/O两条真实normal M1路径：新64/128-byte input scales；Main独立Linux Release/SAN各100次逐字节Driver replay，device各100次0错误/0泄漏。单个输入向量重复，不冒充整层或多输入分布。
  - [x] Qwen Expert Block compiler：新7项测试与已有generic恢复；官方L0/E0四view逐字节吻合，4,759,552 B。仅编译block，不发布全量Package。
  - [x] GQA初始真实Plugin oracle：4位置各4096 BF16 bit-exact、KV append与越界拒绝；纯native sm121/no PTX。GQA专项san/device/更多失败门仍开放。
  - [ ] Basic候选20/20独立算子case字节一致，结果已归档；不是融合整层/整模型资格。QK/RoPE、routed Expert、Resident recipes/Plan与ModelRuntime入口现已实现；剩完整模型执行与正式数值资格，不继续扩展单点矩阵。
- [ ] 同一完整官方模型的常驻对照准入：首选Qwen3-30B-A3B-FP8，锁revision、精度、完整权重/KV/workspace与96GiB预算；先单机，禁offload。
- [ ] 仅补运行完整控制模型所需的Adapter/Plugin；不在Generic Runtime加入模型分支，不提前做性能优化。
- [ ] 同token输入与固定输出长度，Mirage/vLLM完整生成与数值/路由对照；实测timed weight reads/Fault/eviction均为0。
- [ ] 分离prefill/decode、GPU kernel/CPU调度/同步/复制/页表开销；交付按耗时排序的主要差距及受证据支持的首要修复。
- [ ] 只有完成此诊断，才选择下一项优化；753B与双机容量实验后置保留。

## 已暂停的历史主线：双机工程与局部性能

2026-09-11：不做有损专家跳过，不改变权重/Top-K。先用好 UMA、双 owner 本地存储和 CUDA 异步执行，再研究预测。

- [x] E1/Main：已有 io_uring 后端的真机准入、同完整模型 captured Oracle、同日三组 fresh-process 交错性能对照；1848/2416 槽与 retained-FD 不变。
  2026-09-11：默认容器seccomp拒绝已留档；限定放行三个io_uring syscall后，38×566角色/22800 Lease核对通过。
  三组A/B平均decode延迟中位数0.856614→0.738968s、吞吐+15.92%；所有配对更快，读量相同。
  六次双机性能运行全部正常退役，无OOM/swap，最大cgroup峰值88.757GiB；Release/san各3项通过。
  只关闭E1小切片，完整D4/D5/D6及双机模型san/device仍不扩大。见[记录](../../reports/glm53-753b-dual-node/d5-engineering-io/README.md)。
- [ ] E2/Main：按实际时间线最小化整批等待或逐 Resident CPU wait；保留 Lease/workspace/取消错误与原序归约。
  2026-09-11：E2a稳定每node launch/指针数组、1150→151逻辑完成点候选已实现并验收。
  Main/独立38×566角色与22800 Lease全部bit-exact，host Release/san各10、Linux各11项通过。
  三组有效配对一快两慢，中位数1.318→1.283tok/s，无稳定增益；仅本轮四源码已安全撤回，
  补丁/快照/失败及成功证据均保留。SSH断连样本未混入统计。下一项改进真实Demand的整批I/O/计算串行化，
  不继续按静态屏障数量推测提速。[E2a结果](../../reports/glm53-753b-dual-node/d5-engineering-stream/README.md)。
- [ ] E3/Main：Head 本机 hidden/result 绕路优化，不改变远端 owner 和数值契约。
- [x] E2b/Main：PackageRuntime progressive acquire + io_uring连续前缀完成 + Owner ready子集执行；
  先验证I/O→CUDA→pin释放顺序、reservation转移和旧入口，再完整数值/同日A/B。
  仅真实Router需求，不新增预测/线程/有损；[当前切片](../../reports/glm53-753b-dual-node/d5-engineering-overlap/README.md)。
  2026-09-11：最终Release/san各14项、完整Main/独立38×566数值与22800 Lease通过。
  三组交错A/B都更快，平均decode延迟中位数0.745870→0.695390s，吞吐1.341→1.438tok/s（+7.26%）；
  读量/缓存/数学不变。最大cgroup峰值87.963GiB，无OOM/swap；保留候选源码/二进制。
  阶段计时含义变化，按完整step比较；不是完整模型san/device/UMA或原D5≥20%门通过。
- [ ] E4/Main：有界批量 prefill 与有实测收益的缓存保留，未通过新 shape 数值门前不替换基线。

- [x] D0/Main：核两台 GB10 可达、GPU 空闲、实验网口与磁盘余量；不需要恢复外部服务。完整性能基线/预算尚未通过。
- [x] D1/Main：建立执行计划、验收矩阵与隔离边界，保留 F1–F6 原始证据，明确远端不能用假 CUDA pointer、不能改变归约顺序。
- [ ] D0/Main：既有实际路由的 owner/cache 分析；最终 Block bytes 逐机预算；网络与完整 Fault/启动/prefill/decode 计时基线。
- [ ] D1/Main：内部远端执行与 native 消息契约冻结；本地验证不减弱；session/reset/断线/旧响应负例。
- [ ] D2/Numeric+Main：原 AOT 私有子集入口、完整本机路径回归、真实每路与最终 bit-exact Oracle。
  2026-09-10：原候选真实完整包 Release、原字节8块新包 san/device 各12回合通过；逐路输出与归约 bit-exact，device 0 errors/0 leaks。[证据与原完整目录 san 超时](../../reports/glm53-753b-dual-node/d2-subset/README.md)。Main 修复共享 parser 后的新完整目录 Release 已通过（12 子集回合、6.308 s），完整目录 ASan/UBSan 在 600 s watchdog 到期退出 124；不是通过，不能用旧 san 成功代替。
  后续：Main定位GCC13.3 ASan FakeStack codegen缺陷，未修改parser；GCC13.4重编译后新完整catalog SAN于09:15:52实际exit0，23.512s，12个真实CUDA用例bit-exact，旧600/1800s失败保留。[新证据](../../reports/glm53-753b-dual-node/d4-full/main-review.md#编译器缺陷定位与新实际验收)。不冒称完整模型/双机性能通过。
- [x] D3/Main：真实双机完整 prefix0..3，两个 owner 实际 Fault/Hit/CUDA 执行，Lease/传输退役及该切片失败门；不代表 D4 全模型。
  - [x] 两机 routed 子层：新 Release/san/device 三组各 cold/warm/warm；逐路输出及原序归约 bit-exact，两 GPU UUID、实际 Fault/Hit 与 authenticated close 闭合。两个 device 日志均零错漏。[限定范围与证据](../../reports/glm53-753b-dual-node/d3-routed/README.md)。不是完整层。
  - [x] 新 native 消息拒绝实际 bad MAC、wrong sequence、replay、截断 payload；失败后不交付响应，保留旧启动失败。仍不替代 ModelRuntime 新路径的取消/资源门。
  - [x] 真 Package → ModelRuntime 双机 prefix0..3 首轮 Release：4 步、2 Session/2 reset，35-role 首帧 974,920 B 与同一 qualified65 参考 bit-exact；其余三帧由 producer 全帧重复性检查。Head/Worker 分别 6/2 次冷 Fault 后全 Hit，worker 全 128 个归属 Expert 已由原字节复制并绑定，不是仅复制已知 Top-8。
  - [x] 双机 prefix0..3 的独立 35-role/32-Lease join、ASan/UBSan/LSan/device、无 peer 真实退役与跨 Session staging/cancel 回归通过；三组两进程均 exit0/非OOM，device两机零错漏。[整层切片验收](../../reports/glm53-753b-dual-node/d4-prefix3/README.md)。范围不扩大为完整UMA或78层。
  - [x] 新 ExpertStore 工厂 Release/san 各2项 native双池测试（含7个factory子例与第二Pool post-create失败）、各6项受影响 C++ 回归通过。这些真实 factory 测试不冒称覆盖所有 Cluster CUDA/网络资源。
- [x] D4/Main：真实完整 Package → ModelRuntime 双机 78 层单 token。
  - [x] 完整生成入口接入真实 ClusterStore，保留原566-role数值布局；Main完整Review、Linux Release/san各11项CTest和2项native factory测试、完整1150-node descriptor预检通过。原38帧数值比较默认结果不变；新full owner join的21项Main回归通过。[新入口与边界](../../reports/glm53-753b-dual-node/d4-full/main-review.md)。尚不是新双机执行。
  - [x] Worker全75域/9600个奇数Expert原字节包：365219020800 B源端原子发布、传输sync、目标端pack/block/view校验及本机FD binding均完成；index SHA `cd4007bf10d8e689fd1d950a19e6223ef1634e07c8ec71dc5303e8bac093e019`，binding SHA `23c5a74013ed42bb4d03c99d81471f43c3ef8bc44da638e3cef430bcbaad4948`。Main独立实际FD准入通过；保留日志膨胀恢复及首次缺依赖bind失败。不是完整模型执行通过。
  - [x] 双机完整p0于09:28:55 UTC实际结束，两端exit0/非OOM；Main独立核566角色/11,689,320 B全帧逐字节一致、75层真实Router/600 owner-local Lease与双catalog/Plan闭合，9703→565。各300 reads/0 hits；不把该含启动的316.992s当稳态tok/s，不宣称完整UMA或连续生成通过。[首跑与原始证据](../../reports/glm53-753b-dual-node/d4-full/p0-release/README.md)。
- [ ] D4/Main：固定 Prompt16、reset、fresh process，对同一冻结 19-position 参考逐字节一致；不重跑未受影响的 Worker reference。
  - [x] 原生产者完整 Prompt16/reset：38 次前向、21,508 角色和 22,800 条 Owner Lease 经 Main 与独立复跑逐字节闭合；两端实际 exit 0。保留[旧证据](../../reports/glm53-753b-dual-node/d4-full/prompt16-reset-release/README.md)，父门仍待新路径 san/device、fresh process 与资源验收。
  - [x] E2b完整SAN/Main+独立：1848/2048槽、UAR/ASan/UBSan/LSan开启，38×566角色与22800 Lease同原参考全部bit-exact；两端exit0、无OOM/swap。原1848/2416的Worker OOM137及截断JSON保留，不以新检测内存预留覆盖失败。[实际范围](../../reports/glm53-753b-dual-node/d4-e2b-full-sanitized/README.md)。device与故障中途GPU退役仍待。
- [ ] D5/Main：有界缓存/并行 dispatch 优化，至少三组配对；等总缓存与最大实用配置分别报告，目标匹配总缓存 decode 中位耗时下降至少 20%。
  - [x] 等缓存控制最小入口：ClusterStore只放开N=1配置下限，不改变执行体；先RED再GREEN，Release/san各17项、明确N=1的离线join10项通过。N=2缺Worker仍拒绝。单/双各完整38×566及22800 Lease已与原参考核对通过，总槽均1848（单1848，双924+924）。
  - [x] 等缓存三组交错测量：A1/B1/B2/A2/A3/B3全部结束，统一严格checker重验。中位decode延迟0.960811→0.819765s（-14.68%），三对均快，**未达20%门**，D5父门仍开放。[完整对照](../../reports/glm53-753b-dual-node/d5-equal-cache/README.md)。1849槽后处理漏检已修，实际缓存/数据未改；实用1848/2416结果分开。
  - [ ] D5下一小测量：复用原native PeerConnection/framing，测TCP默认Nagle/小帧拆分的真实往返影响；不先改已测生产二进制，不把通信合成测试当模型decode收益。
  - [x] SHA 瓶颈隔离与最小替换：真实 38,043,648 B Block 五次交错测试，完整 digest 不变，旧/新中位 185.224/15.110 ms。共享 OpenSSL native SHA 保持每次 Fault 完整校验、Hit 不重算，热 hash 区间零库分配；Linux Release/san 各 19 项通过。新完整双机 p0 核 566 角色/600 Lease 与同一参考逐字节一致；capture 开启的单步 7.306 s 不是配对性能结果。[新证据与后续门](../../reports/glm53-753b-dual-node/d5-candidate/README.md)。
  - [x] 新 SHA 完整生成：两端实际 exit 0，38×566 角色/22,800 Lease 对同一参考全部逐字节一致，两轮各生成 16 Token。含 startup/capture/teardown 约 325 s；每端仍八槽、实际零 Hit，未作等缓存三组配对，不关闭 D4/D5/D6。[完整新证据](../../reports/glm53-753b-dual-node/d5-candidate/prompt16-reset-release/README.md)。
- [ ] D6/Main：完整 diff/来源 Review，Release/san/必要 device 与网络负例、逐机资源与命令文档；无 commit/push。
  - [x] E2b真实late-GPU API错误窄门：原Owner/完整Package与两槽Arena，真实w13/w2入队+NOT_READY；独立线程记录pin跨真实streamSync保持，异常后才退役，并验证同地址新generation复用与回放。Release/SAN/device都exit0，device零错漏；隔离移除quiesce的RED在同场景观察到pin过早归零、exit2，未改生产。[证据与限定范围](../../reports/glm53-753b-dual-node/d6-owner-late-gpu/README.md)。不是异步device-fatal、完整模型device或网络所有负例门。

2026-09-10 自适应容量推进：按真实 Package/Plan、逐节点 MemAvailable/cgroup 和
10GiB native 安全 reserve 生成新 v1 Activation，Head1848/Worker2416 slots，
不再以各8槽作为实用容量。原并发/预热/完整性不变。Main/独立复跑38×566角色及
22800 Lease 全部bit-exact；实际两端exit0，峰值87.07/86.00GiB，无OOM/swap。
命中率0→61.84%，capture开启的decode均值7.653→2.978s（2.57×）。这是容量收益，
大缓存san/device及等总缓存三组配对仍待验收，不关闭D4/D5/D6。
见[执行与验收清单](../../reports/glm53-753b-dual-node/d5-auto-cache/README.md)。

2026-09-10 Fault校验时机：复用现有 `fault=retained-fd`，新Activation/部署pin，
不修改原Package、ABI、CUDA计算或旧SHA证据。同1848/2416槽、同Prompt/reset，
Main/独立复跑38×566角色和22800 Lease全部bit-exact；decode均值2.978→0.924s。
另一个fresh进程关闭全量capture后0.889s（约1.12tok/s），只证明生成/路由/Lease行为一致，
不继承中间Tensor数值资格。两轮都无OOM且逐机峰值<96GiB；不是三组配对，不关闭D5。
后续性能实验使用已完整绑定、运行期间不修改的Package和retained-FD候选；诊断保留SHA模式。
真实历史显示首轮15decode仅32次重载，另3011次读是新Expert；reset后2273次读全是重载。
下一小切片：保持数学/缓存/预算，验证同层Demand并行I/O实际收益，再推进读取与计算重叠；
不继续靠关闭验证追性能。详见[新测量、信任边界与剩余瓶颈](../../reports/glm53-753b-dual-node/d5-retained-fd/README.md)。

## 最小完整模型主线

执行顺序：F1/F2/F3a补齐功能 → F4必要预检/全量Build → F5整模型首跑 → F6实际修复/参考核对。
F3b原生文本并行，F6前交付，不阻挡token-ID首跑；完整activation/create在Package发布后验证。
剩余全面故障/压力矩阵后置到F7，不删除旧未完成项，也不放宽完整性、数值与96GiB门。
2026-09-10：最终19位置/38帧、四段来源与producer已闭合；下方较早的“运行中/仍待”是保留的历史记录，由对应最新验收补齐，不追改旧原始receipt。

- [x] F0/Main：源码核实完整Adapter Plan与23类Kernel实现；78层/1150 nodes/1507 views/75域/19200 Experts，24项host测试通过。仅结构证据，非GPU全图通过。
- [x] F0/Main：建立新计划、逐节点验收和隔离所有权；统一旧计划的执行顺序，旧receipt与未完成门保留。
- [x] F0/Main：2026-09-08已创建绑定新计划F1–F6的active Goal；不沿用旧C1–C6完成条件，不把规划当执行完成。
- [x] F1/A+Main：全图Plan与真实官方inventory/recipes闭合；所有实际descriptor/kernel/workspace覆盖表。Head静态预检退出0，141 shards/1096 recipes/19200 keys；不是native Plugin校验或Build授权。
- [x] F1/A+Main：复用现有builders的全量编排/dry-run/原子发布；小fixture恢复、身份不匹配、失败不发布测试。Main独立35/35 host回归；完整权重产物仍未构建。
- [x] F2/B+Main：原生全图入口注册既有factories，移除实验入口的固定60-op/四层假设，不改Generic Runtime的模型无关性。Head原生编译与6项受影响C++测试通过；不是全78层执行。
- [x] F2/Main：真实Plugin descriptor验证/二进制加载与既有bounded Package启动回归，不把静态Plan验证当CUDA执行。Head1150个descriptor全部接受、同构建51项CTest与12次bounded生成前向通过；完整Package/create仍待F4产物。
- [x] F2/Main：修复全量Expert index超过旧64 MiB reader上限的确定障碍；三个准入入口统一有界512 MiB，真实112 MiB verified fixture及超限负例、Release/san各52项与两项device memcheck通过。[重新准入](../../reports/glm53-753b-full-target-bringup/index-capacity/README.md)。未修改权重/CUDA数学，不把大索引fixture当成全量activation通过。
- [x] F2/F5 Main：移除AOT在线启动对Oracle raw的读取依赖；保留离线完整校验，原receipt字节导出精简执行树，三Driver覆盖。Main host Release/san各14项、Head各52项通过；实际精简挂载旧RED、新Release/san/device GREEN，各12步生成/reset与旧基线字节相同，device零错漏；35执行文件完整审计，新binary/SHA已绑定，解除本项HOLD。[隔离验收](../../reports/glm53-753b-full-target-bringup/aot-execution-isolation/README.md)。不改计算/重建权重，不等于完整F5。
- [x] F3a/B+Main：M=1逐token prefill与greedy回送；persistent KV、position、EOS/max_new_tokens、错误/取消退役。真实ModelSession host测试及Head已有bounded Package的生成机械闭环通过；完整模型数值/真机取消等正式门另计。
  prefill必须消费真实Prompt IDs；仅最后一个Prompt token产出首个生成token，中间greedy不回送、不计数、不触发生成EOS。
- [x] F3b/C+Main：最小原生文本encode/decode/EOS；官方tokenizer离线对照、Unicode/special tokens测试、来源与许可证；并行不阻塞F4/F5。
  Main host Release/ASan+UBSan各9/9；Head Linux库7项FFI、C++ Release/san各52/52、22 encode/44 decode对照通过。文本生成/reset三模式各12次真实bounded前向且完整JSON相同，device零错漏。[Main验收与失败记录](../../reports/glm53-753b-full-target-bringup/text-cli-native.md)。不是完整78层/16-token数值通过。
- [x] F3a/Main：token-ID小fixture与既有真实prefix验证生成接线；无固定42+position、无参考中间量输入。
  Main host Release/ASan+UBSan各8/8 CTest；Head真实4-token Prompt→3个自主token→reset复现，共12次前向，exit0且platform观察资源退役。截断Package输出不作完整模型数值参考。
- [x] F4/Main：逐机新磁盘/inode/临时空间预算与15%保留；确认完整Resident、730438041600B Experts及旧证据空间。
  Main已冻结[Build准入](../../reports/glm53-753b-full-target-bringup/build-admission.md)，每阶段重测磁盘；当前只有Head存放与执行，未将Worker内存相加。
  09-09 Main与独立reviewer回核已有准入/成品及Worker独立预算，发布后可用1378843082752B、free inode248728306，超过604780733031B保留门；原小型证据SHA不变，无需重做Build。
- [x] F4/Main：完整Plan物理footprint/workspace/完整性准入；w13=192B、w2=64B；实算有界执行内存≤96GiB，未知开销不填零。
  原1150 descriptors及后续实际Plan/Resident/workspace/Arena/11直接资源闭合；本轮96GiB执行门见下方F6已验项。保留原8GiB Driver/OS预算，不把预留当已证opaque上限，F7完整UMA账与原false标志不变。
- [x] F4/Main：冻结构建/参考/执行watchdog与中止恢复条件；相关host/Release/bounded native回归，容器set -eu与CTest --no-tests=error。
  各阶段原预算/失败切片仍保留；[final581实际回归](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/native-build/README.md)Release/san各55/55及后续完整三模式均已通过。本次只核既有文件/源码SHA，不重跑检查器或增加后置故障矩阵。
- [x] F4/Main：完整Resident与19,200 Expert Blocks发布；新root/Binding/Activation全部闭合，不覆盖旧Package。
  完整Resident已exit0且Main独立校验全部1,507 views/21,910,478,848B通过；19,200 Expert已全部转换，原单写者于2026-09-08 16:36:14 UTC完成全部数据校验并exit0/非OOM。Main核新磁盘预算与不变source/Plan/index后，于16:41:00 UTC启动原冻结coordinator发布；最终root尚未发布。[阶段与终态记录](../../reports/glm53-753b-full-target-bringup/README.md#expert-完整校验成功与发布启动)。
  更新：19:23:17 UTC原publisher实际exit0/非OOM，root `da4f6cab…`、Binding `5608e61e…`、Activation `df123dd4…`已发布；Main对外部pin、六个真实FD/metadata与预算的新检查通过，旧较弱检查保留。[发布与成品准入](../../reports/glm53-753b-full-target-bringup/published-package-control/README.md)。19:34:13 UTC已启动原生完整单步，尚未返回，不勾选实际create/F5/F6。
  更新：19:40:15 UTC完整单步已实际exit0/非OOM，详见下项；前述“尚未返回”是启动时记录。
- [x] F4/Main：成品发布后实际完整activation/create与预分配内存检查；错误时在launch前停止，不将Build前descriptor验证当成create通过。
  后续完整成品的[实际38步资源/生命周期](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/prompt16-nsys/README.md)核对成功；create/warmup、全部直接资源和2850 Lease退役闭合。Main与独立reviewer依据后续新证据关闭，原静态actual_native_activation=false不追改。
- [x] F5/Main：从空KV真实走完78层单token；全部75 Router/真实Demand/有限输出，保留首个失败节点与原始记录。
  09-09 Main及独立reviewer复核后续[p0完整观测](../../reports/glm53-753b-full-target-bringup/full-native-observation/p0/README.md)：实际1150 launches/75 routed/600消费ID、566角色与完整logits一致。早期单步缺raw的限制已被新证据补齐；只关闭F5执行项，不关闭F6完整序列。
  - [x] F5执行/Main：完整新Package实际activation/create与一次完整前向exit0，9703→565；Main重核官方p0全部BF16 logits有限且argmax=565。[原始终态与限定范围](../../reports/glm53-753b-full-target-bringup/single-token-native/README.md)。首次执行时尚无native全路由/关键数值raw，当时不勾选F5父门或完整资源验收。
- [x] F5/Main：冻结公开短Prompt、输入IDs/参数/重复次数；整体prefill与16-token自主生成，按EOS停止且不将提前停止冒称16。
  09-09 Main重新运行既有完整38帧CPU审计实际exit0，21508角色/22800真实路由、全部logits有限且greedy反馈/两轮各16tokens/19对reset闭合；独立reviewer核同一原定义与终态通过。[F5补充核验](../../reports/glm53-753b-full-target-bringup/full-native-observation/prompt16-reset/README.md#f5执行父门的后续核验2026-09-09)。完整96GiB执行门沿用下方已验F6资源项，官方19位置与producer仍单独待验；不追改旧receipt。
  - [x] F5准备/Main：单步9703与原生文本Hello, world!的请求文件、SHA、全部EOS、128位置和首次reset=0已冻结；分别1800/3600秒watchdog，完整Package发布前不运行。[具体输入与停止条件](../../reports/glm53-753b-full-target-bringup/first-full-run-plan.md)。这不是78层或16-token执行通过。
  19:42:43 UTC已启动原冻结Prompt16独立进程，运行中；不修改输入、屏蔽EOS或把中间prefill greedy当生成token。
  - [x] F5执行/Main：20:23:16 UTC原Prompt16进程实际exit0/非OOM；4次真实prefill+15次decode，共19次完整78层前向、自主生成16tokens，正常max_new_tokens停止。Main独立核对全部反馈控制流与原始终态。[完整生成证据](../../reports/glm53-753b-full-target-bringup/prompt16-native/README.md)。该早期运行尚未比较全部路由/关键数值，父门和F6当时保持未通过。
- [x] F6/Main：按首个实际故障/数值偏差修复所属Module，补针对性回归；不放宽门或替换provider。 完整性/在线依赖的实际修复已回归；最终全序列无数值首差，无须修改数学。
- [x] F6/Main：缺失全图/生成参考按原冻结profile离线补采，先预算；不重做未受影响的65-token参考。
  - [x] F6实现/A+Main：私有full_generation_reference最小协调器已实现并完整Review，Main独立10/10 host tests及旧原始BLAS配置复核通过；逐层卸载权重/保留KV/真实greedy/typed raw。未执行GPU、未实现恢复，receipt明确unqualified；不作为F5首跑前置。
  - [x] F6恢复实现/A+Main：六文件最小完整token恢复已实现并全文Review，修复实际重绑文件暴露的TopK因果准入遗漏；Main及独立reviewer最终各22项host复测通过，原始日志与六份完整源码/SHA已归档。尚无CUDA恢复结果，不等于F6完成。[实现与限制](../../reports/glm53-753b-full-target-bringup/offline-generation-resume/README.md)。前项“未实现恢复”是旧10项阶段记录，不覆盖本项进度。
  - [x] F6准备/Main：实查Worker空闲且已有完整官方source/image，630项目文件、97上游pin、全部141源header与Head一致；实际GPU/profile准入exit0，profile仍c5aac589…。[Worker预检](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/README.md)。仅环境证据，不是模型前向或新数值参考。
  - [x] F6采集/Main：按原冻结Prompt16与有限watchdog采集，三次完整token边界恢复后，最后原进程正常exit0；19位置真实raw/KV和来源已验收。[原采集计划](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/capture-plan.md)与[终态](../../reports/glm53-753b-full-target-bringup/final-acceptance.md)。
    2026-09-08 16:38:59 UTC已完成position0；Main独立CPU审计78层/75Router/99 KV owner与原始logits argmax通过。仍在Prompt prefill，generated_ids为空；未完成Mirage对照、GPU恢复或16-token验收。[首个完整位置证据与保留失败](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/first-position/README.md)。
    18:13 UTC确认position1也已完整发布；Main拷回原始历史，用同一冻结验证器对接p0并核两个位置的全logits argmax，本地exit0。[第二位置证据](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/second-position/README.md)。两步均为prefill，不勾选完整生成/数值门。
    后续完整position0–3已复制；Main全文Review并独立CPU准入2268 typed raw/4×78层/99 cache owner，全部logits有限且argmax为565/17351/0/358。[四位置准入](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/fourth-position/README.md)。prefill4/decode0/generated=[358]，尚不是16-token参考或GPU恢复通过。
    23:01:48 UTC首次8h任务按预算实际exit124、非OOM；完整位置0–4的2835 typed raw、99 KV及全logits已由Main独立CPU准入，部分position5不纳入。[终态与恢复点](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/first-watchdog/README.md)。23:21:05 UTC已在新输出和fresh缓存启动同冻结来源的首次GPU恢复，从position5、token2776继续，不重放durable前缀；[恢复计划](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-01-plan.md)。尚无恢复后完整位置结果。
    更新：09-09 00:50:13 UTC恢复后完整p5已发布，token2776→264。Main全文Review及独立CPU准入六位置3402 raw/99 KV、origins旧边界及完整logits通过；[Main复核](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-01-first-position/main-review.md)。Worker仍running，非全参考终态。
    更新：02:13:34 UTC同一Worker进程发布完整p6，token264→220；完整p0–p6快照经rsync实际exit0和两端SHA核验，Main独立七位置来源/history/KV/raw/full-logits准入通过。[p6准入与保留首稿](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-01-second-position/README.md)。03:43 UTC实查Worker已发布p7、正在p8；未准入部分不计入数值覆盖。
- [x] F6/Main：全量真实路由/greedy与官方参考对齐，冷启动/reset/独立重启复现；原生文本命令可复用。
  - [x] F6观测实现/Main+A/B/C：复用现有Plugin Binding/DeviceIo完成点，1150节点、566角色、实际75×8路由/78条Indexer边；私有全新raw/index目录与严格离线比较器。Main全文Review、host Release/san各10项、比较器13项，DGX Release/ASan+UBSan+LSan各54项均通过；两次实际Linux构建失败与修复保留。[实现和实际回归](../../reports/glm53-753b-full-target-bringup/full-native-observation/README.md)。完整p0观测已启动，尚无全模型数值通过声明。
  - [x] F6 p0数值/Main：21:34:19 UTC完整观测进程exit0/非OOM；566 roles、全部600个专家ID、完整logits/greedy对照同冻结官方p0逐字节一致，Main源/实际raw/终态独立审计及重现通过。[p0严格比较](../../reports/glm53-753b-full-target-bringup/full-native-observation/p0/README.md)。只关闭position0，不扩大到完整生成或资源门。
  - [x] F6连续位置/Main：原固定Prompt16+reset一次的38次完整前向，最终已对全部19官方位置逐字节复核；同最终Release独立重启及资源检查通过。[原冻结输入与预算](../../reports/glm53-753b-full-target-bringup/full-native-observation/prompt16-reset-plan.md)，不改变原binary/Package/捕获。
    23:10:46 UTC实际exit0/非OOM，38次完整前向、两轮各16tokens，原始38帧已复制；[终态归档](../../reports/glm53-753b-full-target-bringup/full-native-observation/prompt16-reset/README.md)。完整raw/reset/参考逐字节核对仍单独验，不以退出码关闭父门。
    Main随后全文Review并独立复跑：38×566角色、22,800实际路由、2,964条Indexer边闭合，19对reset raw逐字节一致；同冻结官方p0–p4两轮共5,660角色一致。[独立原始审计](../../reports/glm53-753b-full-target-bringup/full-native-observation/prompt16-reset/main-audit.json)。p5–p18、独立进程重启及完整资源仍未通过，父门不勾选。
    更新：新官方p5与原生frame5/24的1132角色/1200路由增量比较实际exit0且逐字节一致；[证据](../../reports/glm53-753b-full-target-bringup/full-native-observation/prompt16-reset-position5/README.md)。其后Main完整Review并独立复跑[p6比较](../../reports/glm53-753b-full-target-bringup/full-native-observation/prompt16-reset-position6/main-comparison.json)：frame6/25共1132角色/1200路由逐字节一致，264→220与完整logits first-argmax闭合。再于04:39 UTC完成[p7 Main准入与比较](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-01-third-position/README.md)：八位置4536份raw/99 KV来源历史闭合，frame7/26共1132角色/1200路由逐字节一致，220→98360。官方数值覆盖p0–p7，p8–p18仍开放；后续复用同一私有参数化入口，不按每个位置再复制新脚本，不扩大为全序列通过。
- [x] F6资源/检查器/Main：固定完整Prompt16/reset的实际96GiB执行门、I/O/Lease退役、ASan/UBSan/LSan/device与已冻结C++ Release回归通过；Main完整diff/raw独立Review，独立reviewer复跑一致。此项不包括下方仍待完成的官方19位置数值/producer来源或F7完整UMA账。
  私有资源观察器保持既有Plugin/Package seam，真实Linux O_DIRECT、两个routed节点的Fault/Hit、Host/Driver直接API、跨物理槽generation、未知typed release已按RED→GREEN复核。[逐片证据](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/README.md)。ELF wrapper不代表共享库内部/完整UMA账。
  - [x] F6资源p0/Main：final581-source原生构建，Release/san各55/55；完整p0的600实际读取/75 Lease/全部事件与11直接资源退役独立闭合。全进程Nsight的forward零分配/加载，额外9次库侧分配全在activation并退役；device独立0错误/0泄漏，566角色/600路由同官方p0逐字节一致。旧失败和范围限制保留，不能冒称完整UMA。[Main trace](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/p0-nsys/main-trace-audit.json)与[device数值](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/p0-memcheck/comparison.json)。
  - [x] F6完整资源/Main：原`d14381cc…`固定Prompt16/reset完整Nsight、raw/实际I/O/Lease/资源三审计已通过；后续完整San/device及独立重启也已分别通过。原始[冻结计划](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/prompt16-nsys/plan.md)不改，完整UMA账仍不由这些观察替代。
    更新：02:17:10 UTC原native/profile/container均实际exit0、非OOM；完整SQLite/原始帧传输及本地SHA准入完成。Main阅读全文/diff并独立复跑[三个完整审计](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/prompt16-nsys/README.md)：38帧与旧Release全部一致；2850组Lease/22800次Fault/867395174400B实际文件读取闭合；17589802条CUDA API、全部forward/reset/gap无观察到的动态分配/释放/加载，19动态分配均退役。cgroup峰值30736338944B；不等于opaque CUDA heap/完整UMA证明，父门仍待san/device与最终资源资格。
  - [x] F6完整san/Main：原`eedbc29f…`容器于08:23:33 UTC实际exit0/非OOM；native/watchdog同为0、完整错误日志为空。Main完整核92份输出SHA，正式38帧/21508角色/22800路由/19对reset及2850 Lease退役审计通过；独立reviewer实际复跑stdout逐字节相同。[正式验收](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/prompt16-sanitized/README.md)。不扩展为官方19位置、device或完整UMA账；下面早期快照保持历史范围。
    03:50 UTC只读实查原容器仍running/非OOM，native PID89有实际Package FD与139,824,548B累计rchar，stderr为空、尚无完整frame；[原始快照](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/prompt16-sanitized/snapshot-0350.txt)。不是终态、GPU前向通过或性能结论，不因此重启正在运行的实验。
    04:42 UTC原容器与native PID仍相同且live；已有frame0–4文件，stderr为空，memory.events全0。累计rchar已推进至154197796837B，说明原任务持续读取/执行；不是完整38帧san验收，也不据此修改性能参数。
    05:17:45 UTC原容器/native PID仍live、未重启/无OOM；[实际快照](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/prompt16-sanitized/snapshot-0517.txt)已有frame0–10完整文件，stderr为0B，cgroup current=24347848704B、events全0。只表示11帧已产出，未晋升为san终态或官方数值通过。
    06:07 UTC原native仍live且已写出18/38帧，stderr0B、events全0。新私有san终态入口经Main与独立reviewer全文Review；Main真实历史38帧自检及非终态/错误容器/FIFO等负例通过，实际live ELF/maps身份补证已归档。[Main记录](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/prompt16-sanitized/README.md)。`TERMINAL_PINS=None`，正式入口实际exit1；没有以检查器自检代替本次San终态。
  - [x] F6完整device/重启：原`5d34df63…`于10:32:40 UTC正常exit0/非OOM，完整memcheck报告零error/零leak。全部90文件472204851B核SHA，Main与独立reviewer正式CLI均exit0/stdout31812B逐字节相同；38帧/21508角色/22800路由/19reset、2850Lease/11直接资源/FD59全部闭合。Main另直接核前一次完整Nsight的同final581 Release原始38帧，验证独立进程重启一致。[正式验收](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/prompt16-memcheck/README.md)。不等于机器重启/cold OS cache或完整官方数值门。
  - [x] F6已完成运行的96GiB执行证据/Main：完整Nsight/San/device实际cgroup峰值分别30736338944B/24598339584B/23497990144B，events全零、正常退役；Main重新认证raw/采样与终态、独立reviewer交叉核对通过。结合Plan及直接/库侧请求和原8GiB预留支持本轮固定运行门；[边界说明](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/prompt16-nsys/README.md#本轮96gib执行门与f7完整内存账)。不把估计当opaque上限；完整UMA/所有分配账仍属F7且未关闭。
- [x] F6终态参考/Main：只读认证真实19位置root/progress、10773 typed raw/KV/origins与编译/许可证闭合；原进程正常exit0，原镜像CPU compiler复核及完整38帧官方数值均已通过。原resume标志不改，[终态证据](../../reports/glm53-753b-full-target-bringup/final-acceptance.md)。
  - [x] 终态入口实现/Review：580行新私有文件与frozen native.py root逐字段对齐；Main与独立reviewer全文Review/selfcheck通过，真实8位置792条KV metadata边及6负例闭合。Main实测FIFO/symlink拒绝，真实9位置终态CLI exit1且成功stdout为空。[Main记录](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/terminal-admission-main-review.md)。没有19位置正向通过，不将metadata/负例当producer或数值资格。
  - [x] 增量p8/Main：05:16 UTC已独立准入九位置5103份raw/99 KV与全部历史，并复用原参数化比较器核原frame7/26和8/27，共2264角色/2400实际专家ID逐字节一致。[p8证据](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-01-fourth-position/README.md)。官方覆盖p0–p8，p9–p18与终态仍待验。
  - [x] 增量p9/Main：独立准入十位置5670份raw/99 KV与全部历史；参数化比较器核p7/p8/p9原两轮共3396角色/3600实际专家ID逐字节一致，新增p9为4666→6284。[p9证据](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-01-fifth-position/README.md)。官方覆盖p0–p9，完整19位置与父门保持待验。
  - [x] 增量p10/Main：resume-02新完整位置复制前后progress不变；Main独立准入11位置6237份raw/99 KV/完整历史，并核p7–p10原两轮4528角色/4800路由逐字节一致。新增p10为6284→7770，原frame10/29不切片重编号。[p10证据](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-02-position10/README.md)。当前官方覆盖11/19位置，p11–p18与root终态仍待验。
  - [x] 增量p11/Main：Main独立准入12位置6804份raw/99 KV/完整历史，核p7–p11原两轮5660角色/6000路由逐字节一致；新增p11为7770→5458，原frame11/30完整核对。[p11证据](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-02-position11/README.md)。官方覆盖12/19位置，剩p12–p18与root/producer终态。
  - [x] 增量p12/Main：原快照13位置7371份typed raw/99 KV/source/origins经Main准入；原p7–p12两轮6792角色/7200专家ID逐字节一致，新增p12原frame12/31为5458→504。[p12证据](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-02-position12/README.md)。官方覆盖13/19位置，仍待最后6位置及终态。
  - [x] 增量p13/Main：14位置7938份typed raw/99 KV/完整历史准入；原p7–p13两轮7924角色/8400专家ID逐字节一致，新p13原frame13/32为504→279。Main与独立reviewer正式比较CLI均exit0，stdout相同。[p13证据](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-02-position13/README.md)。官方覆盖14/19位置，余5位置及终态未关闭。
  - [x] 增量p14/Main：15位置8505份typed raw/99 KV/完整历史准入；原p7–p14两轮9056角色/9600专家ID逐字节一致，新p14原frame14/33为279→2274。Main与独立reviewer正式CLI均exit0，14,346B stdout相同。[p14证据](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-02-position14/README.md)。官方覆盖15/19位置，余4位置及终态未关闭。
  - [x] 后续采集/Main：p10–p14已准入。原resume-02在15:53:56因预设watchdog实际exit124/非OOM，保留stdout/stderr/完整progress和p15部分文件；终态边界与已验收p14快照逐字节相同。Main重核630source/终态/空闲/磁盘后，16:01:47在独立目录启动[resume-03](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-03-plan.md)，从p15/输入2274续作，不重放durable prefix，不从未完成层接续；剩余4位置及最终producer仍待验。
    2026-09-10：resume-03原进程已于21:59:07 UTC正常exit0，全部19位置已准入；原文仅保留启动时状态，见[完整终态](../../reports/glm53-753b-full-target-bringup/final-acceptance.md)。
  - [x] 单库身份/Main：实际Worker PID62的Sparse MLA映射与FD身份闭合，997184B库与同固定镜像无GPU只读容器的实际读取SHA相同；[原始证据](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/sparse-mla-image-byte-check/README.md)。不是全部上游字节、从源码构建证明或GPU数值验收，原observed身份保持不变。
  - [x] resume-02六库/Main：实际当前PID62/start_ticks187523507、原容器/argv与六库42条映射→FD字节闭合，1,200,792,729B均匹配原profile/vendor/image pins；Main与独立reviewer完整命令/本地证据复核通过。[当前段补证](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/sparse-mla-image-byte-check/README.md#resume-02当前进程六个实际库的独立补证)。不回溯证明旧两段映射，不代表源码构建或最终root通过。
  - [x] resume-03六库/Main：新容器48168495…中外部观察task62/start_ticks190454088与完整argv/6ro+新work rw/96GiB预算一致；原只读reader实际读取六库1200792729B、42maps→FD身份/SHA闭合。Main与独立reviewer本地13输入/完整命令/来源pin/起末SHA检查通过。[新段范围](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/sparse-mla-image-byte-check/README.md#resume-03新进程身份与六库补证)。不计p15数值/最终producer或全运行期math flags通过。
    2026-09-10纠正：实际生成器getpid及cuBLAS Process均为61；未采集Tgid，不能把task62称为leader。root自身映射与六库SHA另行闭合，旧62记录只作文件字节交叉核对，不假定61=62。
  - [x] 历史两段编译记录/Main：fresh和resume-01原编译缓存/调用记录已分别闭合；原镜像只读verifier实际exit0，Main与独立reviewer核536文件/6997646B、34次编译/2次版本查询及三次实际容器通过。前两次权限失败保留；不回溯证明旧进程动态映射。[核验与范围](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/historical-compilers/README.md)。不重编译或恢复GPU，剩余最终producer来源由终态门继续核对。
  - [x] resume-02历史编译记录/Main：独立只读CPU容器16:07:51实际exit0；复用原verifier闭合268文件/3499607B、17次编译和1次版本查询。Main与独立reviewer实际本地FD字节/原launcher/request/result/source/cache/结束重读均通过；[原始证据与范围](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-02-compilers/README.md)。仅闭合第三个已结束参考段，不改变GPU exit124或19位置待验状态；resume-03来源仍需最终闭合。
- [x] F6/Main：仅上述交付与新计划完成条件全部成立后完成Goal；不自动勾选M4/M5/M6/M7。
- [x] F6最终闭合/Main：实际19-position准入、完整38帧/21508角色/22800专家ID比较，Main与独立复跑均通过；四段compiler/source与原producer终态闭合，最终581项Runtime源码仍匹配已测试版本。[最终验收](../../reports/glm53-753b-full-target-bringup/final-acceptance.md)。
- [ ] F7/Main：首跑后补旧C1–C6/P6/N>K、完整资源账、8×16-token、全故障/压力矩阵；再安排1M/性能/预测/多节点等。

## Layers 3/6 集成批次

历史阶段与保留验收：[真实Package到layers3/6](glm53-layer36-native-integration.md)。
下文「下一项」「随后」「本轮Goal」均对应旧C1–C6批次，不覆盖上面的新主线；
未完成的失败/压力项不是全量首跑的全部前置，仍须在后续正式验收中闭合。

- [x] C0/Main：核对N3a `69534187…`、build `30b9f966…`及独立raw审计 `c951bf3d…`，保留旧证据。
- [x] C0/Main：建立C1–C6计划、文件所有权和明确验收标准，公开seam保持v1。
- [x] C0/Main：创建聚焦真实prefix0..3/0..6的新Goal；A/B已开始两个隔离模块，Main负责原生接线，C只读审查。
- [x] C1/A+Main：4096B对齐真实routed Model Package的首个native tracer；先失败，再接通最小路径。
- [x] C1/Main：拥有index字节和实际FD的内部Catalog admission、内部Runtime工厂；无path重开/伪Binding。
- [x] C1/Main：现有Model loader闭合域/文件/pools；实现device/mapped arena、Resident、Expert及已知host资源预算下界，不宣称完整96GiB账。
- [x] C1/Main：五步cold/warm/release/reset；22项FIFO/symlink/旧Binding/重复/错误pool等负例；激活后替换path仍读取原FD，新激活拒绝旧Binding。
- [x] C1/Main：32轮真实Session开闭/reset、96次CUDA执行/32次4096B真实读取；六阶段资源快照。Release与ASan/UBSan/LSan各12/12。
  [分阶段证据与未覆盖范围](../../reports/model-package-routed-integration/README.md)。
- [x] C1/Main：新cycles/replacement的device memcheck均零错误/零泄漏；Main独立复核96/5次真实输出、32/3次读取及完整JUnit/资源轨迹。
- [x] C1/Main：同inode真实EOF两次→poison/reset→有效Expert恢复；Release/san各12/12、memcheck零错误/泄漏，独立核对所有实际read与退役。
- [x] C1/Main：两活跃Session独立reset/关闭后peer继续；三模式各9步、两次真实冷读、14次生命周期快照，Release/san各12/12；[独立证据](../../reports/model-package-routed-integration/two-live/README.md)。
- [x] C1/Main：真实两Pool admission/control与第二create失败清理，三模式六次执行；Release/san各12/12 CTests及11/11 native Python tests，FD恢复基线；[证据](../../reports/model-package-routed-integration/two-pool/README.md)。不覆盖第二Pool post-create失败或完整UMA资源账。
- [ ] C1/Main：部分pool/I/O/分配失败清理与完整资源账；C1总门仍未通过。
  - [ ] C1下一切片：第二Pool成功create后的HostRegister/GetDevicePointer/Managed分配失败；真实context、直调资源、Resident和FD退役，零launch。
    - [x] HostRegister子门：固定control/failure×Release/san/memcheck六进程；两context返回后精确失败，真实Arena/注册/Page Table/Resident与完整FD退役。14+14 CTests、device 0/0；Main审计[ec2cef1c…](../../reports/model-package-routed-integration/post-create-register/README.md)，Head结束后1232项FD身份/内容重新核验。
      旧1024-FD coordinator失败保留，未启动native子进程；新实验容器固定4096上限，不改宿主。公开v1/生产Runtime/数学路径未改，不声称完整96GiB、同进程重启或官方GLM数值通过。
    - [ ] 下一项GetDevicePointer/Managed：沿用实际双Pool fixture与冻结私有observer，逐项先RED→GREEN；新的失败需发新构建/receipt，不能扩大HostRegister证据范围。
  - [ ] C1随后切片：第二个Session slot的event创建失败；两slot/stream/workspace、ExpertStore、Resident和FD回到基线，关闭注入后同fixture可正常启动。
  - [ ] C1独立保留：io_uring required注册失败与完整96GiB账，不拿本轮direct-pread或私有workspace=0冒充覆盖。
- [x] C2/B+Main：只读认证原52c/671中p0/1/63/64的layer3历史、同token layer2输入与TopK；observer/history/probe共28项host测试，无native数值声明。
- [x] C2/B+Main：同profile实际shared Norm/Query捕获；两次独立编译与来源/许可证/端口闭合。
  [双capture证据](../../reports/glm53-753b-shared-indexer-capture/README.md)：68组raw/8组kernel产物一致；isolated replay，不是完整层。
- [x] C2/Main：shared薄Plugin消费真实端口；p0/1/63/64三模式全字节一致、旧full两算子六次回归通过；不塞dummy参数。
  [原生Plugin证据](../../reports/glm53-753b-shared-indexer-plugin/README.md)：两套14/14 CTests，六份memcheck零错误/泄漏；Main独立复核全部raw，仍不是整层执行。
- [x] C3/Main：官方inventory预检与fresh prefix0..3 Plan冻结：`256540f4…`，60 nodes、85 views、62 Resident recipes、256个layer3 Experts；5项builder测试及7项publisher/support测试通过。
- [x] C3/Main：85-view Resident、全部256个layer3 Experts已完整构建与原子发布；实际SIGKILL/SIGINT恢复、全Pack完整性审计和81个layer operand Oracle通过；4个globals重绑定既有证据。[独立证据与范围](../../reports/glm53-753b-prefix3-package/README.md)。尚非完整层执行。
- [x] C4/A+Main：原52c/671档案的expected-only prefix reader，65 positions/1755 tensors；Main完整diff、12项测试及原始档案独立复核，旧档案未改动。
- [x] C4/A+Main：同原profile补p0 MoE分支与prefix-tail参考，unhooked/hooked及两次fresh capture；新receipt `b614d6ce…`，496原始文件闭合。原65-token参考不重做；不是native p0通过。
- [x] C4/B+Main：私有prefix3 observer/入口，先固定p0；保留旧layer0目标，Main独占CMake/整合与真机。
  Main完整Review并独立host Release/ASan+UBSan各10组通过；60-op/35-role与正式Plan逐字段核对一致。
  最初原生Release与ASan/UBSan/LSan各46/46 CTests通过；首次缺少graph fixture的失败保留。下述w13修正后，正常p0已通过，两套完整CTest更新为47/47。
- [x] C4/B+Main：expected-only p0比较器全文Review及独立15组host测试通过；完整35-role/974920B、48份补充raw闭合与FD负例。不是CUDA执行证据。
- [x] C4/A+Main：补充参考fresh编译产物可复现性；旧失败保留，新两次capture全部27个binary一致。
  薄wrapper已Main全文Review、65项host联合测试通过；独立compile-only的7个NVCC源+1个CC源经16次真实独立编译，8对完整binary一致；实际模型capture再验证一次，不复用输出。
- [x] C4/Main：真实60-node prefix0..3 position0、逐层state/Router/shared+routed全部数值门。
  首轮三模式诊断输出均`f28e5fc3…`；第二轮固定审计memcheck出现reset/新Session frame不一致，
  虽设备零错误/泄漏仍拒绝通过。当前优先定位该不稳定性，保留失败，不筛选成功结果。
  32-Session诊断在lifecycle18/replay0再现，两帧完整保留；最早routed输出357个BF16变化，Router输入/IDs/weights/shared一致。下一步只在routed结束后观察已写workspace，再定位变化route的内部投影，不改数值门。
  after-routed观察在lifecycle4/replay0捕获另一故障：routed所有已写workspace及8路输出完全一致，shared最早变化701个BF16；继续观察shared单路投影边界，不将memcheck零错误当数值正确。
- [x] C4/Main：加入仅诊断目标使用的after-shared完整16640B边界，Host Release/ASan+UBSan各11组通过；trial4定位shared w13首差12个BF16（输入FP8/192B scale相同），保留全部历史失败。
- [x] C4/Main：w13单行stage-release屏障的离线A/B产物；各两次fresh编译、完整857-header/ELF/来源闭合，新child/root，不改旧w2或冻结参考。
  Main与独立Review重核全部artifact；新root control `1074f36e…`、candidate `f62eb5a6…`。这是编译/绑定证据，不是重复数值门。
- [x] C4/Main：上述两组w13单投影分别通过Release、ASan/UBSan/LSan、memcheck，6次均4096/4096 BF16 bit-exact、11个非法descriptor拒绝；两个device日志零错误/泄漏。
- [x] C4/Main：单投影Oracle后，每variant固定8个fresh进程×最多64步；候选8/8、512步一致且35角色与冻结参考完全相同；control 6/8漂移（其中一轮首帧即错误），全部保留。独立raw审计 `44233088…`，不是C4总门。
- [x] C4/Main：上述候选的正常p0三模式及47项CTest回归，去掉新增workspace诊断但保留原35-role观测；三模式各4完整步、35角色全bit-exact，真实37→49 producer/consumer闭合、reset/资源退役和device 0/0通过。[正常p0审计](../../reports/glm53-753b-prefix3-native/w13-normal-p0.json) `5cc4bc2b…`；仅解锁后续0..64，C4总门不勾选。
- [ ] C4/Main：从空KV连续0..64、两Session/reset；真实layer2→3索引生产消费证明及错误前驱负例。
  - [x] S0/Main+B+C：正常 p0 独立 raw/JUnit 审计通过；重新认证原 65×27 项，不重跑原参考；冻结 row27 的跨位置原始 residual 合同。
  - [x] S1/B+Main：新 p1..64 MoE/tail 补采及 host 测试，保留 p0 helper/receipt；新receipt `ffb41cd4…`，两个fresh worker完整27 binary一致，3520 artifact/64 source/cuBLAS同配置经独立复核。Main实际全35比对和独立raw切片一致；不是native重复性通过。
  - [x] S2/C+Main：独立序列比较器及 host 负例；65×35 项 expected-only、63369800B、完整 FD/extent/hash/位置认证。Main 21 项组合测试、独立 reviewer 12 项通过；实际新参考与 Release/ASan 全 2275 项一致。
  - [x] S3/Main：真实实验入口执行两 Session×两次重放×65 步；不改 Runtime/Plan/Plugin。Release、ASan各260完整步，真实producer37→consumer49记录闭合；不等于S4通过。
  - [x] S4/Main：三模式各260步、全原始帧/260条生产消费证据/已报告platform资源退役，Main独立复核。最终正常审计`26404c20…`；C1完整资源账与S5/C4仍未完成。
    正常memcheck在第二Session p37发生routed输出7个BF16漂移，实际exit1，保留完整失败；device0/0不算通过。先运行只读after-routed/shared的sequence trace定位，不改数值门。[当前证据](../../reports/glm53-753b-prefix3-native/sequence-65-status.md)
    - [x] S4a/Main+C：trace01实际260步/2275角色一致；trace02首轮p13 shared w2输出错误、reset重放正确，131584B workspace相同，保留exit1及全部原始帧。不把首轮当reference。
    - [x] S4b/Main：w2-only控制/屏障候选各两次fresh编译；完整64B scale、新root、固定w13；单投影三模式共6次6144/6144 bit-exact、11非法descriptor拒绝，设备0/0。
    - [x] S4c/Main：固定8组交错control/candidate全部完成，每进程260步；16份首序列均与冻结2275角色一致，全部实际ledger/device/输入身份闭合。新审计`ad58e732…`；两组都8/8，不据此宣称候选更优或根因唯一，旧失败保留。
    - [x] S4d/Main：新固定Release600/san1800/memcheck600秒计划全部通过：真实PID55/58/62，各260步、2275角色外部exact，memcheck零错漏；Main另从原始artifact独立重建期望并核三份raw。审计`26404c20…`闭合81输入/6 Binding身份；首轮san145步超600秒watchdog的失败原样保留，不改变数值门。
  - [ ] S5/Main：错误前驱/陈旧索引、Fault/Hit/Lease 与 C4 余项收口，不提前勾选 C4。
    - [x] S5准备/C+Main：文件隔离的wrong-predecessor/stale-buffer注入负例；Main全文Review及独立Release/O0/O1 ASan+UBSan各16组通过，真实越界RED保留。Head Release/san均48/48 CTests；随后九进程GPU门已通过，见下一项。新入口不改变正常binary/ABI；元数据调度器Main/C各12项host测试通过，不冒充数值门。
    - [x] S5实际前驱负例：固定control/wrong-predecessor/stale-buffer×三模式九进程全部闭合；各case全历史帧及四audit rows采用同一外部参考，实际p64错误的unsupported_plugin/poison与底层Sparse零调用同时成立。新审计`48f9f349…`，实际execution`e3288e0f…`；86输入/6 Binding、完整device 0/0，Main另从原档案直接切片核九份raw；C4仍开放。
    - [x] S5真实Fault/Hit/Lease小门：fresh p0→reset→p0三模式实际PID55/58/62，各2完整步、35角色external exact；各cold 8次/304349184B direct-pread→warm0，真实FD/index/Arena/Lease/route/generation/event/release闭合，7个直调资源项退役。Main独立审计`34f19a5c…`，见[证据](../../reports/glm53-753b-prefix3-native/p0-reset-resources.md)。50/50 Release及san CTests通过；不等于260步或完整96GiB账。
    - [x] S5验收脚本Review：真实复现`assert`被`-O`移除的缺口；保留原脚本/receipt，新增显式拒绝优化解释器的独立准入，在Head重新核1202源文件/两binary/50+50 CTests及97个实际FD身份，95项payload重新hash，两大Pack保留C3完整性范围。
    - [x] S5/260步准备：private TraceSchedule/TraceLimits先RED→GREEN，10组尺寸/零值/溢出/坐标测试；Main全文Review并独立Release/ASan+UBSan通过。记录容量取实际admitted Arena/open-file数，在Store created阶段预分配；满容量拒绝。独立p0/sequence资源目标，不改普通binary接线/公开v1 ABI。
    - [x] S5/260步native构建准入：source `396920cd…`、1372项实际源文件，Release/san各51/51 CTests，Main admission `a0e36d1e…`。首次默认seccomp使io_uring_setup返回EPERM的失败保留；恢复原实验权限重跑全套，不把无测试/未执行当通过。
    - [x] S5真实Fault/Hit/Lease连续门：固定canary→Release→san→memcheck全部exit0，三模式各260步/2275角色external exact；每mode实际1067次/40592572416B读取、1013 hit、1051淘汰，物理槽generation、event/release及七项直调资源退役闭合。[Main审计与范围](../../reports/glm53-753b-prefix3-native/sequence-resources.md) `2f2dbb67…`；100项Head FD身份再次核验，98项fresh hash，两大Pack保留C3范围。
      16槽不保证reset后65步全warm，不把p0的8→0套到全序列。64MiB只限制capture payload，不冒称整个进程无heap或96GiB全账。旧child审计嵌套bool/int错误保留，新脚本经RED→GREEN及三模式重核后准入。
    - [ ] C1/S5资源余项：覆盖PackageRuntime自身Arena注册、managed Page Table、条件workspace及真实FD成功释放；与platform统计区分，不把payload下界/0..4095 FD扫描称完整96GiB账。Main独占私有观测接线和实验target；不向公开v1 ABI加模型字段。
- [ ] C4/Main：Release/ASan+UBSan/device memcheck完整固定矩阵，新receipt和Main独立原始数据复核。
- [ ] C5/Main：C4通过后才构建prefix0..6所需全域Package，全部大小/Expert数由Adapter核定。
- [ ] C5/Main：prefix0..6 p0后0..64、Router/Fault/Hit/Lease/shared、三模式完整验收。
- [ ] C6/Main：整体diff/许可证/来源Review，旧layer0回归，source/binary/Package/reference/日志闭合。
- [ ] C6/Main：保留旧N3a审计源码身份，补严格memcheck全summary匹配及receipt读取身份固定，发新审计证据；不重跑未受影响的GPU矩阵。
- [ ] C6/Main：旧C1–C6批次只有真实通过才算完成，不作为当前F1–F6 Goal的全部前置；N3b/N3d/P6/M4/M5/M6继续独立追踪。

## 历史 N/R 批次

- [x] P0/Main：两篇review完成源码/公式复核，保留原文并形成复核记录。
- [x] P0/Main：建立双轨计划、验收矩阵与R1a Interface。
- [x] P0/Main：建立实际执行Goal，不把写计划当完成（2026-09-07当时active；非当前Goal）。
- [x] R1a/A：失败用例→LRU因果retention replay。
- [x] R1a/A：衰减频率、请求边界、整Demand保护和future-prefix invariance，17项测试通过。
- [x] R1a/Main：完整Review、独立17项测试及真实C++ ExpertArena对照702组/4996事件，零差异；不含时序/GPU。
- [x] R0/B：核现有官方trace为65个supplied tokens、4个MoE层/260事件；无deadline/decode证据。
- [x] R0/Main：冻结并独立导出first260事件，11项转换测试通过；声明单capture/supplied_tokens/四层范围。
- [x] N0/Main：重读归档六组native gate，receipt `49ffadbb…`；两套root各40/40 CTests。
  [原始结果](../../reports/glm53-753b-plan-review/layer0-components-native-review.json)
- [x] N1/C+Main：新prefix Plan `16105dc9…`仅三处workspace改变；不能复用旧恢复合同或hardlink改动旧ctime。
- [x] N1/Main：新root `7a46f36f…`/prefix Plan `16105dc9…`，25 views不变，fresh21-view Oracle `467aaa12…`通过。
- [x] N2/Main：仅token/position→真实ModelRuntime position0完整layer0 Plan，Release/ASan+UBSan/memcheck全部逐字节通过。
  每进程4步/2次reset/2 sessions；输出322056B，设备零错误/泄漏。非零位置和完整P6仍待N3。
  [新证据](../../reports/glm53-753b-plan-review/layer0-package-native-review.json)
- [x] N2b/Main：真实Plugin同stream快照六state共145920B与原Worker逐字节一致；5组native全过，
  Release/san各41/41 CTests，memcheck零错误/泄漏；新[证据](../../reports/glm53-753b-layer0-state/README.md)
  `02bb0ad2…`。仅单顺序caller/position0，不是非零、并发probe或完整P6。

R1a首个真实样本对照：固定decay=.99、空初态、8–256 slots。16槽少读约15.14%，
32–256槽多读约1.22–9.24%；只说明这个四层trace下的模拟读量，未选原生策略或证明提速。

## 保留的后续验收与优化

- [ ] R3–R6：落实[可选优化契约](../optional-runtime-optimizations.md)，验收无预测产物的基础运行、Off/Observe/Active、独立开关、有界降级与停用 drain；不作为基础模型 bring-up 的前置依赖。
- [x] R1b：闭环事件时间/Loading/合并/deadline回放，Main全读及20项独立测试通过；
  固定seed32场景/800前缀，core255项（245 pass/10 skip），全部是假设时钟、无实际提速声明。
  [证据与范围](../../reports/runtime-timed-prefetch/README.md)
- [x] R1b/固定trace敏感性：18格独立重跑摘要逐字节一致；九组成对比较均零读量/等待差异，
  预取建议全部已Ready或被满Arena拒绝。保留负面结果，不宣布R3完成或选择在线策略。
- [ ] R2：固定完整性/warmup，补锁、I/O、校验、发布等完整fault时间账。
- [ ] R2：先预算再采集官方参考路由；公开/私有、teacher-forced/decode分开。
- [ ] R3：保留-only/预取-only/结合的同预算对照，内容/会话族train/validation/test防泄漏。
- [ ] R3：最近路由/热度/先验计数，报告读量、整Top-K、及时性和浪费。
- [x] N3/设计：Main复核[非零位置/shared契约](../research/layer0-nonzero-position-contract-review.md)，
  确认selector/MLA混用length=1、两种cache packing、真实shared producer和现有参考边界。
- [x] N3a/六state连续门：N2b通过后，在既有128-capacity Package上实际递进0..64，Query位置、selector因果长度、
  Sparse有效count一起闭合；逐步比原52c/671的hidden/residual/Top-K/全cache，跨63→64和reset。

  - [x] 三组Plugin最小非零位置变更：完整diff双人Review，Main独立Release/sanitizer host测试。
  - [x] 原Worker的65位置/390-state参考提取闭合；12项测试通过，不重跑参考。
  - [x] 新native sequence入口和private observer；Main及独立Review通过，公共ABI/数学不变。
  - [x] 新build `c9bfb131…`，两套41/41 CTests；验收脚本11项独立测试与Ruff通过。
  - [x] 新候选完整position0五组回归；65位置Release/ASan+UBSan/memcheck逐字节一致，
    各260整Plan步/2 sessions/2 resets，设备零错误/泄漏；新receipt `22e01912…`。
    [候选与证据范围](../../reports/glm53-753b-layer0-sequence/README.md)

- [x] N3a/伴随算子与本组注入门：同一冻结profile、真实调用的bounded capture，补p1/63/64 normalized Q、
  完整73728B Query、index-Q/adjusted weights、有效logits与Sparse defined outputs直接对照；
  旧65位置六state参考不包含这些全部中间量，整层相等不能替代。补错误length、future/越界ID、
  实际物理页置换负例；不等于非线性page table支持，不把host guard当生产device guard，
  不改旧参考或放宽门槛。

  - [x] p1/63/64 原生调用的两次独立离线捕获；各位置 unhooked/observed 六state与原Worker逐字节一致。
    Main独立比较30份raw与source/profile/编译产物，receipt `a2c9fc83…` / `bd684626…`。
  - [x] private C++同stream观察与纯不可变比较seam的完整diff Review、独立host Release/sanitizer测试；
    不读取未定义Sparse planes，不上传参考tensor，不改通用Runtime/公开ABI。
  - [x] 新build `5504f5d7…`的Release/san各42/42 CTests；三模式原生连续输出10,150,308B逐字节一致，
    各260完整Plan步/2 sessions/2 resets，设备零错误/泄漏。Main独立从原始artifact重建期望并比较三份raw，
    新receipt `a31e5b7b…`；[伴随证据与待验收范围](../../reports/glm53-753b-layer0-intermediates/README.md)。
  - [x] producer-negative：在真实执行路径验证错误length、future/越界ID、物理页置换可被发现；
    区分Plugin host admission与设备内容契约，不故意发起越界访问、不把正例数值相等当负例通过。
    - [x] 私有故障 wrapper 的 Main/独立 Review；先复现并修复 non-owning owner、非 sticky 错误、
      stale position 与 audit alias 四个确定问题。Main 独立运行6类基本测试、24组对抗测试，
      Release/ASan+UBSan通过；含27个部分I/O失败点，仅为host契约证据。
    - [x] 独立negative binary：control及五个固定p64故障，三模式18个进程；记录实际Selector/consumer IDs、
      原始/提交cache字节及全部资源回收。Head开启LSan，原有正例receipt不覆盖。
      新receipt `69534187…`、build `30b9f966…`（两套实际44/44 CTests、504项源码SHA）；
      六项GPU memcheck均零错误/泄漏，Main从原始artifact独立复核18份完整raw、三模式定义域一致。
      [证据与保留的失败/断网记录](../../reports/glm53-753b-layer0-producer-negatives/README.md)。
      ID128仅为实验preconsumer拒绝；不证明生产OOB guard、MoE路由或非线性page table。

- [ ] N3b：单独补127及非法128门；未有真实0..126历史前，不把isolated寻址fixture叫整层连续执行。
- [ ] N3c：真实prefix0..3再0..6，shared Norm/Query真实分支及同token layer2→3索引复用；
  routed loader/Resident/Router/shared+routed闭合，不补dummy输入掩盖端口差异。

  - [x] Main/独立只读Review：现有 v1 Plan projection 与 PackageRuntimeExpertStore 可复用；
    此前识别的 routed catalogs/shared fused 分支缺口已按C1/C2推进；没有改变架构或新增在线Runtime。
  - [ ] 在现有 loader 接通 verified opened-FD 的 Expert catalogs/pools；不能生成假旧 activation/Binding 绕行。
    域/全部文件/物理布局闭合、Arena/workspace/page-table/I/O 预算与失败回收先做真实小型 Package 测试。
  - [x] 同一冻结参考下捕获 shared HAS_INDEXER=False 的 Norm/Query 实际调用和编译产物；
    按 Adapter 的真实端口接受，不给 full cubin 填 dummy/NULL indexer 输入。
    具体双capture、三模式原生和旧full回归证据见本页C2；不代表完整N3c通过。
  - [x] 重新由 prefix graph 编译当前 Plan，构建 prefix0..3 的85 views及layer3全部256 Experts；
    Expert数据约9,739,173,888B（另计对齐/预留），不是730GB全量Build，也不能只编已知Top-8。
    C3新root `a59b9e6a…`与恢复/operand Oracle证据见本页C3；不等于下一项完整执行。
  - [ ] 先p0后0..64执行完整60-node Plan；只上传token/position，逐层state、真实Router、cold/warm/reset闭合。
    N≤K时不同层Top-K数值可能相同，必须同时验证 Plan input[2]、同token layer2 producer→layer3 consumer
    的实际buffer identity/顺序/生命周期；数值相等不能证明接线正确。

- [ ] N3d：独立2047/2048/2049 selector门、失败/取消/KV reset、原P6完整门；N<=128不是N>K。
- [ ] R4：稳定launch元数据生命周期后，评估减少非必要CPU等待。
- [ ] R4：shared-compute/late-add与I/O重叠，保留原数学顺序。
- [ ] R4：预取demand context/Arena/在途保护、取消/失败drain、统计闭合。
- [ ] R5：有预算比较embedding/context/early-hidden线性或小MLP；先验证再扩大。
- [ ] R5/条件：有依赖/互补收益证据再试DBN/HMM或预测器组合。
- [ ] R6：native成对结果、尾延迟/资源/可靠性复测，保留未胜出候选证据。
- [ ] N4：P6后完整Resident/19200 Experts构建与恢复/完整性门。
- [ ] N4：78层、统一参考、8×16-token连续生成和≤96GiB资源验收。

持续约束：不以模拟coverage/公式/组件green代替native/full-model；不降低数值/完整性、
不泄漏未来标签、不回退Flash/EXL3、不筛最好一次；不commit/push，P6前不全量Build。
