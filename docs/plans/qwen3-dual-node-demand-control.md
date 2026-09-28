# Qwen 同模型、等总 Expert Arena 的单／双机对照

2026-09-13，用户批准推进。当前优先于 GLM 服务入口和零碎优化；官方 GLM-5.3
753B 仍是容量 Target，本控制实验不替代其验收。旧结果、权重、v1 契约保留，不 commit/push。

## 实验问题与固定条件

官方 Qwen/Qwen3-30B-A3B-FP8，revision d206ba732169f29bb77fbf80fc2c4b81d4d30782。
复用已编译的完整 48 层／6144 Expert Package 与冻结数值参考。所有真实 Top-8
Expert 均执行，不降精度、不预测替代、不在线 repack/JIT、不用 Python/Torch/vLLM 在线运行。

| 对照 | N=1 总槽数 | N=2 各节点槽数 | 总 Expert payload |
|---|---:|---:|---:|
| 首要容量 | 1536 | 768 + 768 | 7,310,671,872 B |
| 第二容量 | 3072 | 1536 + 1536 | 14,621,343,744 B |

限制真实 Arena，非 GPU 算力。Resident、KV、workspace、传输暂存、OS/CUDA 内存另计；
96 GiB/节点仍是硬安全上限，不冒称完整物理 UMA 记账。固定 direct I/O、retained-FD、
无预装，不能靠宿主页缓存制造“按需读盘”。双机静态 owner 分区可能改变命中率，
必须单列文件字节/token，不能把等总缓存当作等读取轨迹。

## 最小执行顺序与验收

1. 复用已有 PackageRuntime / ModelSession / authenticated PeerConnection，先补 Qwen
   Owner 子集执行。每条 route 产生未加权 BF16 行，在 Head 按原 ordinal 统一归约；
   不在两端分别求和。保持已有 grouped GEMM，不退回逐 Expert 小 kernel 冒充公平对照。
2. 一个真实 routed operation：0/8、1/7、4/4、7/1、8/0、非连续 ordinal，对冻结
   单机每路输出和最终结果；错误 owner/重复路由/stale Lease/短包/断线必须拒绝，
   CUDA drain 先于 Lease 释放。使用已有 native Plugin、Package 和传输测试接口。
3. 完整模型 N=1/N=2 首跑、相同输入与输出预算、reset；先完整正确执行，再做性能。
   两边必须用同一计算路径、Prefill 粒度、kernel、缓存/I/O策略和记录配置。
   若首个连通切片只支持 M=1，只能报告该切片，不能拿它替代已优化的批量 Prefill 对照。
4. 维持现有 Qwen 1024 输入／256 输出的批量 Prefill 与 Decode；补齐双机相同能力后，
   至少三组交错 A/B/B/A/A/B。首轮与 reset 分开，reset 不清 Expert Arena，不算 fresh 进程。
5. 记录 TTFT、Prefill tokens/s、Decode tokens/s/p50/p95、每节点文件读取/Hit/Fault、
   GPU计算/未隐藏 I/O/网络等待与实际时间重叠。不能相加重叠耗时，也不能用两机
   聚合吞吐替代单对话速度。性能没有收益也是有效结论，不筛掉慢的成功样本。

首轮成功不预设倍速门；先证明真实双 GPU 和本地 NVMe 参与、完整数学与资源闭合，
再报告有统计边界的收益或回退。51.7957 tok/s 全驻留 Graph 仅作独立上控制，
不能把不同执行路径的差全部归因于网络或缓存。

## 所有权与当前状态

Main 独占共享头、ABI、CMake、Runtime 接入、集成、SSH/GPU；辅助 Agent 起初仅只读
检查 Qwen 子集数学和已有工件/绑定复用。不得同时改同一文件。测试沿用用户先前确认的
PackageRuntime、ModelSession、Plugin、PeerConnection 接口，不新增通用集群/观测框架。

- [x] 核实单机按需路径与已有三容量结果；确认 51.8 tok/s 不是 GLM，也不是部分缓存路径。
- [x] 确认现有双机 Owner/operand codec 带 GLM 私有尺寸，Qwen 尚不能直接配置 N=2。
- [x] Qwen routed 子集 native 数值执行；Main 完整 diff Review。M1：44次子集／24次归约；
  T65、T1024：各20次子集／12次归约。冻结输入、UE8M0 scales、未加权行和原序归约
  bit-exact；CUDA memcheck 零错误／泄漏。Release5/5、Plugin ASan/UBSan3/3，
  实际ClusterStore的host生命周期／取消／deadline／错误退役ASan/UBSan通过。
- [x] 新机器本地 Activation/Binding；不改或重编译旧权重字节。Worker 的29,242,687,488B
  Expert pack 与Head SHA一致；启动无预装，Arena1536↔768+768和3072↔1536+1536。
- [x] 相同路径 N=1 / N=2 完整生成与 reset / 错误退役。
- [x] 1536 vs 768+768 三组交错测量与独立核算。
- [x] 3072 vs 1536+1536 第二容量（首组完整通过后）。
- [x] 定位主要耗时、更新 GLM 下一项工程计划；不凭 Qwen 数字外推 GLM。

完整48层65输入／16输出的旧Store、Owner N1、Owner N2 smoke均已成功、生成ID与reset一致。
N2两端认证关闭、Owner I/O累计与Worker回执逐项闭合。两档容量各自完成1024输入／256输出
三组交错测量，共12个Head进程／24次完整生成。生成ID一致不替代全部模型中间值／Router Oracle。
原始回执及离线检查在 `reports/qwen3-dual-node-demand-control/`；不关闭完整GLM里程碑。

## 当前结论与下一验收点

完整结论见 `reports/qwen3-dual-node-demand-control/README.md`。热缓存Decode中位数：
1536总槽，N1=18.10、N2=17.02tok/s（N2波动较大）；3072总槽，N1=34.75、N2=25.28tok/s。
3072组读盘几乎相同（每255步4.19GB／4.21GB）；差异主要来自Expert Store从约4.01s
增至6.74s，Store之外仍约3.33s。不能再用模型大小或总缓存不等解释这个控制组的差距。

下一项优先级调整为：在不改模型、Kernel数学、缓存预算与认证/Lease契约的前提下，拆解
同一条N2路径的请求到达、Owner排队/执行、响应与Head恢复耗时。复用现有Peer诊断及原生
profile，不另写通用网络框架。`receive_wait_ns`包括未隐藏Worker工作和传输，尚不是纯网络耗时。
只在证据指出瓶颈后优化；仍用本次3072组三对照验收改善及数值/失败退役，再迁回正式GLM。
预测、降精度、丢Expert和全量Build均不作为当前差距的解决方案。

## 本轮收敛：原生双端传输，不再做TCP小参数搜索

证据：`reports/qwen3-dual-node-demand-control/peer-profile/README.md`。

- [x] 原binary的双端Nsight、原生带HMAC通信探针，严格区分整进程/Decode及应用RTT/裸链路。
- [x] 网卡中断合并交错诊断：无收益，恢复两端原配置，不持久修改。
- [x] MSG_MORE候选的完整1024/256三组交错与reset：25.38→24.41tok/s，拒绝。
  生成ID/路由/资源均通过；新边界测试真机RED/GREEN、Release、ASan/UBSan通过仍不保留
  无性能收益的代码。补丁及原始证据归档，生产三文件已逐字节恢复；不改变v1架构。
- [x] 已安装RDMA库/硬件可用，16KiB原生HOST-buffer RTT/2三次4.61/4.50/4.57µs。
  不含应用HMAC/GPU/模型，不能外推tok/s。现成preload未通过FD准备，未放宽检查。
- [x] 最小原生RDMA通道：保留同一wire/HMAC/身份/序列/绝对deadline/取消语义，
  预注册有界HOST buffer，completion后才复用/注销。复用独立native库；Main独占共享入口。
- [x] 同一带鉴权应用RPC及错误/断线/取消/在途释放资格，优于当前TCP后接回Owner路径。
  Release/ASan/UBSan各22组双端、共88进程通过；仅HOST注册缓冲，无GPU直传。
- [x] 相同模型/内存/数学的6144总槽完整三组A/B+reset：N2 TCP28.04→RDMA42.59tok/s。
- [x] 返回3072总槽、相同binary的完整三组A/B+reset：24.91→37.90tok/s，
  每255步实际读4,212,203,520B，两种传输/各Owner/各phase逐项一致。

仍不做GPU直传、自动重连、单边写、通用集群服务或预测分支；现有完整模型架构、
Package/Plugin v1、全量GLM验收门和96GiB/节点硬安全界限不变。

## 当前执行顺序：先补零读盘控制，再决定通信改动

用户批准先将Qwen全部6144个Expert的容量纳入同一路径控制：N1=6144槽，
N2=3072+3072槽。仍使用原baseline binary与Owner/Kernel/归约、原1024输入/256输出，
不与另一条全驻留Graph路径混比。容量足够不代表实测零读盘，必须核对reset后的计数。

- [x] 新建本地Activation/Deployment与独立实验目录，不重建/复制权重，不覆盖旧证据。
- [x] 首组N1/N2完整首轮与reset：256生成ID/反馈、48层、认证终态、资源关闭全部通过。
- [x] reset整轮Prefill及Decode，两Owner实际读盘增量均为0；Head faults不增加且ready_pages稳定。
  现有回执没有独立evictions计数，不为此重编译基线或声称实测了逐节点淘汰计数。
- [x] 同容量A/B/B/A/A/B三组，Head及Worker进程组均不重叠，保留所有成功与失败样本；
  独立检查数值/计数/内存与三组中位数，既报告首次运行也报告真正零读盘reset。
- [x] 再做同鉴权原生RDMA小闭环；满足正确性/故障生命周期后接完整模型A/B。
- [x] 主要差异实测位于Owner远端路径：reset每255步Store中位5.779→2.662s，
  receive_wait3.577→0.511s；Owner计算近似不变，禁止把含重叠的区间相加。
- [x] 3072总槽限缓存A/B完成；每端1536槽，保留所有真实换入，不强称reset零I/O。
  独立核算、33项共享回归、双Python派生与读盘不等负例通过；两档各三组都完成。
- [ ] 通过后迁入正式GLM753B，以实际78层/生成/故障退役门验收；不外推Qwen tok/s。
  本地Host往返/Graph/预测等进一步优化暂缓，不把当前大头的明确收益拖进小优化支线。

实测reset中位数：N1=39.0439、N2=26.5454tok/s；TTFT=0.5001/1.4602s。
三组reset的Prefill、Decode两端读盘均为0，工作集4234 Expert，无需实际加载全部6144个。
证据：`reports/qwen3-dual-node-demand-control/zero-io/README.md`。不能用读盘解释剩余差距，
也不能将包含Worker未完成工作的receive_wait当作纯网络成本。

Main独占真机、fixtures/runner、共享头/CMake与集成；辅助Agent独占离线检查器及其测试，
另一Agent仅实现`rdma_peer.cpp`，不碰模型/CUDA，所有真机资格由Main执行。
现有Goal仍未完成；不改变其状态来替代验收。

本轮证据：`reports/qwen3-dual-node-demand-control/native-rdma-model/README.md`。
13项关键源与Head实际构建输入一致，旧/新CMake缓存仅增加RDMA库与开关；
默认OFF，公共ABI/v1、所有Kernel数学与原Package不变。主报告保留编排失败记录。
限缓存续验：`reports/qwen3-dual-node-demand-control/native-rdma-model/limited-3072/README.md`。
当前下一项仅为上述GLM接入及真实验收；两机本轮实验进程均已结束，未恢复外部服务或提交推送。
