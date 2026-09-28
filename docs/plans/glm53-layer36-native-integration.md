# GLM-5.3：真实 Package 到 layers 3/6 的集成计划

状态：保留的分阶段证据与正式验收余项；执行顺序已调整。更新：2026-09-08。
上位计划：[753B Exact Mode](glm53-753b-exact-mode.md)。
逐项进度：[本轮 Todos](runtime-performance-todos.md#layers-36-集成批次)。

当前主线改为[最小完整功能与整模型首跑](glm53-minimal-full-target-bringup.md)：
先补全量 Build/启动/生成入口，必要预检后整体执行，再修实际问题。
本页 C1–C6 未完成项仍保留；下文「下一项」「未解锁」和所有权反映转序前状态，
不再要求所有失败/重复矩阵先于首个全量 Build，也不因此宣称它们通过。

## 转序前的执行点与证据（截至 2026-09-08）

- C2 shared-indexer与C3 bounded Package已通过，不重做原65-token参考或已验收Build。
- prefix0..3正常0..64三模式S4已通过：实际PID55/58/62、各260步、2275角色全external exact，
  审计`26404c20…`；旧p0/p37/p13数值失败与600秒watchdog失败均作为历史证据保留。
- S5固定三case×三mode的真实前驱负例已通过：九进程数值/身份/实际错误拒绝完整闭合，
  新审计`48f9f349…`；三份memcheck零错误/零泄漏，不等于S5资源余项或C4总门通过。
- S5资源p0/reset小门已通过：三模式各2步、35角色external exact，真实cold 8读→warm0、
  Lease/event/release及7个直调资源项闭合；Main审计`34f19a5c…`，
  [完整证据与漏账范围](../../reports/glm53-753b-prefix3-native/p0-reset-resources.md)。
- 同一路径的既定260步已通过：容量从实际admitted Pool的Arena/open-file数推导，
  首步前预分配；三模式逐步验真实fault/hit/eviction/generation，不预设整段reset后无I/O。
  新构建已验收：1372项源码身份、Release/sanitizer各51/51实际CTest，
  admission `a0e36d1e…`。首轮容器遗漏syscall权限导致io_uring EPERM的失败保留；
  在原实验权限条件下重跑全套后才执行canary→Release→san→memcheck固定四进程，全部exit0。
  每mode实际1067次/40592572416B读取、1013 hit、1051淘汰，2275角色external exact；
  物理槽generation、真实event/release与七项已观察的直调资源退役闭合。
  Main新审计`2f2dbb67…`，见[完整结果与范围](../../reports/glm53-753b-prefix3-native/sequence-resources.md)。
  旧child审计的嵌套bool/int误接受已RED→GREEN修复；用新strict脚本重核三份结果，旧证据保留。
  当前仅S5连续资源子门通过，C1/C4/C5/C6仍开放；继续复用真实小型Package与私有观测，
  不另开基础设施路线。
  未解锁prefix0..6、730GB Build、78层或生成，不做性能支线。
- C1第二Pool post-create的HostRegister失败切片已通过：固定control/failure×三模式六进程，
  两context真实返回后精确失败，实际Arena/注册/Page Table/Resident与完整FD身份退役，零Expert读取/执行。
  Main审计`ec2cef1c…`；1211源文件、Release/san各14/14 CTests、两份device 0/0，
  Head结束后1232项实际FD身份与内容hash重新核验；[范围与保留失败](../../reports/model-package-routed-integration/post-create-register/README.md)。
  本门不是完整C1或GLM数值验收；下一项为GetDevicePointer/Managed失败，再补第二Session部分分配失败。
- 当前所有权：Main独占入口/核心/ABI/CMake/SSH/GPU/计划和发布；B只读复核资源轨迹/接线；
  C的private TraceLimits与Pool post-create observer已冻结并Review。私有hook/wrapper仅进入独立实验目标，普通构建不引用。
  下文S1/S2/C2时期分配均为历史记录。

当前验收矩阵：

| 小门 | 明确验收 | 状态 |
|---|---|---|
| p0/reset资源闭环 | 三模式数值、实际8→0读取、Lease/event/release、观察到的资源/FD退役 | 已通过`34f19a5c…` |
| 连续记录容量 | 实际Arena/open-file尺寸、乘加溢出/错误坐标拒绝、created阶段预分配 | host/Review、51+51 native CTests及三模式完整轨迹通过 |
| 连续资源门 | 每mode 2×2×65步、原2275角色、每步真实I/O/命中/槽复用/Lease释放 | 已通过`2f2dbb67…`；不是完整资源账 |
| 第二Pool post-create注册失败 | 两context真实返回、限定HostRegister错误、资源归属/FD退役、三模式control/failure | 已通过`ec2cef1c…`；不覆盖GetDevicePointer/Managed或Session失败 |
| C1完整资源与失败门 | 部分pool/I/O/分配失败清理、完整资源范围和预算证明 | 未通过 |
| C5 prefix0..6 | 仅在上述及C4余项通过后构建并测试 | 未解锁 |

## 本轮交付与非目标

从已经验收的完整 layer0 出发，接通真实 routed Expert Package 与 shared-indexer，
依次执行官方 prefix0..3、prefix0..6：先position0，再从空KV连续执行0..64，
与同一冻结参考逐层对照，并闭合Expert Fault/Hit、Lease、reset和资源回收。
这不是单个layer的人工喂activation测试，也不是完整78层或生成测试。

Target固定为`zai-org/GLM-5.3@187fb9fff6319062325ff825627ef6db084d9bc6`，官方FP8、GB10/sm_121。
完整Target仍是78层、19,200 Experts及96GiB执行门。本轮仅做有明确上限的prefix Package；
不启动730GB全量Build，不退回Flash/EXL3，不commit/push，不新增公开v2/v3。
位置127/非法128、N>K、完整P6、全模型资源/纯度账与连续生成保留为独立未通过门。
不把它们从上位计划删除，也不拿本轮通过代替它们。

## 起点与已知缺口

已复核、不得覆盖的证据：

- N3a producer-negative：`69534187aa04e99d41bad4a199d80d80b8cd2b8e3d6461a37c7a637e36308544`；
  18/18，六项GPU memcheck零错误/泄漏。
- build：`30b9f9660294606c7b1c45d0f304fcc7f78e202fa6856b118824faab1e405ca8`；
  Release/sanitizer各实际44/44 CTests、504项源码身份。
- Main独立18份raw复核：`c951bf3daec9eb1291e6c451467406b094c8954451ddc0817af4a5678304b3e7`。
- 65-token Worker、两份原生捕获、原Package/Plan和算术profile保持不变。
  新源码/Package只能发新receipt，不能修改旧artifact后引用旧SHA。

本批次开始时确认的实现缺口（保留作为起点，不再重做选型调查）：

1. `activate_model_package`只接纳Resident-only，尚未接入真实Expert catalogs/pools。
2. `PackageRuntime`已有retained-FD数据读取和Lease生命周期；缺的是内部Catalog admission接线，
   不能捏造旧式Activation/Binding绕行。
3. Norm/Query RoPE当前只接纳full-indexer；shared必须使用真实端口和实际`HAS_INDEXER=False`内核。
4. N<=K下不同层的selected IDs可能相同；必须验证实际前驱buffer及其时间/生命周期，不能只比IDs。

2026-09-07进展：第1/2项已接通真实native小型Package，22项负例、retained-FD替换及
32轮Session测试通过Release/sanitizer；部分失败/并发和完整资源门仍开放。
见[分阶段证据](../../reports/model-package-routed-integration/README.md)，不能据此宣布C1或完整层通过。

C2已完成：两次原始shared capture、两个实际薄Plugin、p0/1/63/64三模式及旧full回归通过；
Main独立核对全部raw与567项构建源码，Release/san各14/14 CTests。
见[原生Plugin证据](../../reports/glm53-753b-shared-indexer-plugin/README.md)。
当前集中推进C4真实完整prefix；C1仍有失败/分配与完整资源账待闭合，C4–C6未通过。

C3已通过bounded Build/operand门：当前Adapter导出Plan
`256540f4ca3a6285445f76d41824431927509cdfd15c381e0d2707b5fd13e810`，
62个Resident recipes、85个views；含对齐的Resident Pack为5,287,256,064B，
layer3全部256 Experts为9,739,173,888B。实际SIGKILL/SIGINT恢复、完整Pack hash、
81个layer operand Oracle及4个global旧证据重绑定已经独立复核。
见[新Package证据与准确范围](../../reports/glm53-753b-prefix3-package/README.md)。
这仍是Main单写者的离线实验目录，不宣称抵御并发恶意rename，也不代表完整层已执行。

C4早期切片（以下按发生顺序保留）：私有60-op/35-role observer及比较器完成Main全文Review和host测试；
新原生构建Release与ASan/UBSan/LSan各46/46 CTests通过。
首次CTest缺少graph fixture而失败，保留失败结果，补齐快照后才取得上述全套通过。
最初补充参考的两次fresh执行数值一致，但编译物字节差异使其被拒绝，旧失败保留。
现已通过薄wrapper修正后重新捕获，见下文；不跳过产物一致性，也不提前扩大为65步或全量Build。

重复验收中的早期阻塞：首轮p0三模式35-role输出均为`f28e5fc3…`，但随后固定审计的
memcheck进程在reset/新Session重放时报告frame不一致（设备仍零错误/泄漏）。
该失败保留，不能拿首轮成功覆盖；当前先补失败raw与首个差异诊断，再定位原因。
正式p0、C4和Goal均未通过。

32次Session生命周期的独立诊断再次捕获失败：lifecycle=18、replay=0，完整两帧
1,949,840B已保留。首帧`f28e5fc3…`，异常帧`9e654364…`；35个角色中31个一致，
最早的计算差异在routed Expert输出（357/6144 BF16），之后传播至hidden、final norm与logits。
真实Router输入、IDs、weights及shared输出未变；设备memcheck仍零错误/泄漏。
优先在routed完成后记录已写workspace，排除未定义padding，不在内部算子间插同步；
按首个变化route继续定位，不能用清零全部workspace或放宽容差掩盖问题。

参考编译可复现性已有独立compile-only进展：经Review的薄wrapper对7个DeepGEMM
源和1个pinned Triton host源各进行两次真实独立编译，8对完整binary逐字节一致，
16个实际compiler子进程及源/argv/输出闭合。共享的仅为内容寻址源路径，输出不复用。
后续两次fresh模型capture也已通过，receipt为
`b614d6ce6bfefdecd029d42181500c52391a0698b5264ebf7837eba3851f7718`：
496份raw完整重哈希、27个binary一致、15个observed与9个unhooked输出闭合；原65位置参考不重做。
最初成功的三份native p0 raw现与此参考35角色逐字节一致，但以下重复故障仍阻止正式p0通过。

after-routed观察又捕获lifecycle4/replay0失败：全部8路routed输出和114944B已写workspace一致，
这次shared pre-add输出701个BF16变化。两分支共用原w13/w2 cubin；现扩展一次after-shared
已写workspace观察，以定位首个投影差异。不能将一种失败解释成另一种已消失。
见[统一参考与仍开放的native故障](../../reports/glm53-753b-prefix3-native/README.md)。

2026-09-08，after-shared完整投影边界已定位一项真实首差：固定诊断trial4，
lifecycle9/replay0，shared输入FP8及192B scale相同，w13有12个BF16变化，
随后SwiGLU量化结果11B变化；routed全部8路及shared的64B scale不变。
trial6进一步捕获routed最后一路w13首差13个BF16（FP8输入、192/64B scale相同），
两个分支均已有w13变化证据。固定9轮诊断全部保留：7轮失败，2轮完成64步一致，
设备均零错误/泄漏。这不是GPU权重读回证明，也尚不能将所有routed失败归因于同一算子。
当前只做以下窄对照，不增加Runtime功能或性能路线：

1. 冻结原corrected w13、完整857-header inventory和原数值参考；保留原w2=64B。
2. 同工具链、源路径、seed与geometry独立编译control及单行stage-release屏障候选，
   各两次；完整cubin逐字节一致、单sm120 ELF、无PTX、唯一原entry与新root闭合。
   新编译记录不继承旧GPU通过声明；原child及root不覆盖。
3. 先单投影Oracle，再以不改输入/Package/Runtime binary的方式比较两种w13，
   同时用于shared与routed分支。每variant固定8个fresh进程、每进程最多64步，
   首次差异即非零退出并保存完整失败帧；所有进程均入账，不能只保留成功轮。
4. 候选须与冻结参考35角色一致且固定重复全过，再重跑正常prefix3的
   Release、ASan/UBSan/LSan和device memcheck；若仍失败，按首差继续诊断，
   不自动给w2也打补丁、不清零全部scratch、不放宽数值门。
5. 这些门只允许继续正式p0与0..64，不能直接勾选C4或完整层/生成通过。

同日执行结果：w13候选和control各两次fresh编译及新child/root已经闭合，
两组单投影三模式共6次均4096/4096 BF16 bit-exact。固定8×2完整Runtime实验中，
候选8/8、512步一致且全部35角色匹配原参考；control 6/8出现漂移，
其中control-04首帧即错误，未用作ground truth。16份memcheck均零错误/泄漏。
详见[完整A/B证据](../../reports/glm53-753b-prefix3-native/w13-stage-release-ab.md)。
正常p0三模式已随后通过，每种模式2次Session创建/重置、4个完整prefix步，
35角色全bit-exact，实际producer/consumer与资源退役闭合；两套CTest均47/47。
正常p0审计 `5cc4bc2b…`。现在允许推进真正空KV的0..64；C4、C5、C6仍未通过，
不把512次p0当作连续序列，不开始全量Build。

## 冻结的 Interface 与职责

### C4 当前切片：连续位置 0..64（2026-09-08）

p0 已通过 Main 和独立 raw/JUnit 复核。此切片只拓展已有实验的序列编排及
expected-only 补充参考；不改 Package、Plan、Plugin、Generic Runtime 或公开 ABI。
现有 `prefix3_probe.hpp` 的 60-op / 35-role / 974920B 单帧合同原样保留。

| 顺序 | Todo / 所有者 | 验收规格 |
|---|---|---|
| S1 | B：新增 `prefix_sequence_extra_capture.py` 及测试 | 保留旧 p0 helper/receipt；认证原 65 位置档案，只补 p1..64 的 MoE/tail；每位置 15 observed + 9 unhooked，两个 fresh worker；原五项 layer3 状态 bit-exact、同 profile、全部编译物/来源闭合 |
| S2 | C：新增 `layer0_runtime/prefix3_sequence_compare.py` 及测试 | 从原 27 项、旧 p0 / 新非零 7 项组成 65 帧；严格位置、完整 extent/hash/FD 和逐字节门；不把字节合同当作 CUDA producer 证明 |
| S3 | Main：实验入口及 CMake | 只上传 token=42+p、position=p；两 Session × 两次完整重放 × 65 = 260 个完整 Plan 步；位置间不 reset，不读参考/中间 Tensor |
| S4 | Main：三模式真机与独立审计 | Release、ASan/UBSan/LSan、memcheck；每模式 260 步、260 条真实 producer37→consumer49 证据、reset/资源退役；所有失败保留 |
| S5 | Main：C4 收口 | 补错误前驱/陈旧索引负例及 cold/warm/Lease 证据；全矩阵实际通过后才接受 C4，不自动解锁未验收的 C1/C5/C6 |

row27 在 p0 是真实 Session reset 的零值；p>0 必须对照**原档案上一位置 layer3 residual**。
它是 layer0 initialize 之前的跨位置诊断，不得用 Mirage 前一帧当 ground truth，
也不是原七层参考末尾的 layer6 residual。原档案现已再次认证 65×27=1755 项；无需重跑。
序列输出严格为 65×974920=63369800B，不是 65 次独立 p0；首序列只能用于内部重复性比较，
最终数值必须对照外部冻结参考。新补采是孤立 upstream 重放，不能声称原生连续执行。

该S1/S2阶段的文件所有权（历史）：B 只拥有 S1 两个新文件，C 只拥有 S2 两个新文件；
Main 独占入口、全部 CMake、核心头/ABI、计划、SSH/GPU、集成及证据发布。
公开 seam 和已批准的实验输入/输出 seam 不变；host 测试按一个失败用例→最小实现推进。
接收后 Main 阅读完整文件和独立运行测试，不仅依赖 agent 总结。

本切片新证据：S1 两个真实 fresh upstream worker 补采完成（新 receipt `ffb41cd4…`，
旧 p0/原 65-position 档案不变）；S2 Main 独立 21 项组合测试和另一个 reviewer 的
12 项测试通过。正常 native Release、ASan/UBSan/LSan 均完成 260 步，65×35 项
与统一参考逐字节一致，Main 另行独立切 raw 验证。两模式 CTest 各 47/47。
**S4 首轮失败（证据保留）**：memcheck 第二 Session p37 的 routed 输出 7 个 BF16 漂移；
167 条已完成记录、无 completion、actual exit1，device 0/0 不能掩盖失败。
先用独立 sequence trace 捕获现有 after-routed/shared workspace，定位后才讨论
w2 同一 stage-release overlay 的受控实验；不得直接视为已确认根因或开始 C5。
参见[新证据与完整失败边界](../../reports/glm53-753b-prefix3-native/sequence-65-status.md)。

同日sequence trace已完成首差定位：trial01实际260步及2275角色一致；trial02的
**首轮p13错误、reset重放p13正确**，不能把首轮当数值reference。两份131584B已写
workspace完全相同，包括shared w13输出、w2输入FP8/完整64B scale、8路routed输出；
最先变化的是shared w2加法前输出12个BF16。这支持w2-only对照，尚未证明硬件根因。

接下来固定窄验收（执行前冻结，不按结果筛选重试）：

1. w13保持`264a7e48…`/`80e27e25…`，只改变w2同一stage-release屏障；
   fresh control/candidate各两次独立编译，新child/root、64B scale、无PTX、来源闭合。
2. 两组w2单投影Release/ASan+UBSan/memcheck：各6144/6144 bit-exact、11个非法descriptor拒绝。
3. 不使用新增workspace observer；固定normal native65 binary `d40900fb…`、原C3 Package/Plan。
   8组control→candidate交错fresh进程；每进程最多260步，差异时非零退出保留整首序列＋失败帧。
   所有首序列必须独立比冻结2275角色；first-run repeatability绝不代替external Oracle。
   每轮绑定实际exit、PID、260/prefix ledger、device完整summaries和前后输入身份。
   数值失败保留并继续既定序列；超时/异常退出/日志合同错误则停止，剩余标为未执行。
4. 候选固定矩阵全部正确，才重跑正常Release/ASan+UBSan/memcheck各260步，再推进S5。
   不改精度/数值门/26-launch，不借此提前勾选C4或开启C5。

固定GPU矩阵期间允许并行准备**同主线的host验收代码**，不运行S5 GPU、不改变运行中的
native快照：C只拥有新`prefix3_producer_negative.hpp`及其`_test.cpp`，使用既有v1绑定/Probe；
只验证真实p64错误前驱与实际p63复制到独立buffer的陈旧索引，不声称发现同地址覆写。
B只拥有私有离线A/B审计脚本及测试，复用已审S2数值参考读取入口。
Main独占公共头/ABI/CMake、执行入口、集成、SSH/GPU和报告发布。host准备完成也不能
提前勾选S5；S4真机通过并经Main Review后才允许运行下一阶段。

固定w2矩阵已完成：16个fresh进程各260步，control/candidate均8/8；全部首序列
与冻结2275角色exact，实际260条ledger和设备0/0闭合。Main独立审计`ad58e732…`，
原失败保留。两组都通过不证明因果优势；候选随后通过下述正常三模式回归，C4仍开放。
正常回归首轮san在145步被600秒watchdog终止（实际exit=-9、timed_out=true），
不是数值通过也无OOM结论；memcheck未尝试。保留该目录并用新固定
Release600/san1800/memcheck600秒计划重跑全部三模式；源码`ab2fa74a…`经独立Review，
所有260步、统一2275-role外部参考、输入身份与资源门不变。
新三模式实际PID55/58/62各260步已通过，Main完整审计`26404c20…`及独立原始参考切片复核通过；
81输入与6 Binding身份闭合，memcheck零错漏。san实际919.141秒，旧600秒失败不晋升。
S4完成，仅解锁S5；C1完整资源账/C4/C5/C6仍未完成。
S5新独立入口与注入器已全文Review，host Release及O0/O1 ASan+UBSan各16组通过；
Head新构建Release/san各48/48 CTests通过；固定三case×三mode九进程已启动，未提前验收。
不改变正常入口/ABI。实际负例的`invalid_launch`在既有Runtime映射为`unsupported_plugin`，
必须同时满足Probe拒绝、p64 poison及底层Sparse零调用，不能把一般CUDA/I/O失败当成功。

公开seam不变：

```text
Offline Model Adapter → CUDA-ready Model/Resident/Expert Packages
    → activate_model_package(manifest, registry, platform)
    → Generic ModelRuntime / ModelSession
    → PackageRuntimeExpertStore / KernelPluginV1 / ResidentKernelPluginV1
    → native CUDA
```

- ModelRuntime不增加模型名、层号、维度、dtype计算分支或模型专用getter。
- Adapter仍按架构+序列化/量化家族识别；由config/inventory/metadata导出Plan，不逐checkpoint特判。
- 在线不读checkpoint/safetensors/config，不使用Python/PyTorch/vLLM、repack/JIT/CPU fallback，
  launch期间不分配CUDA workspace；离线reference/Build可以使用已固定的工具链。
- 内部Catalog输入是**拥有**index原始字节和已打开pack FD的值类型；不是借用可变描述符。
  Catalog再次校验index SHA、实际FD类型/大小/flags、物理范围、跨包合同和Plugin。
- Model Binding的Expert pack第一次open就使用`O_DIRECT|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC`，
  fstat针对实际FD；只允许dup同一FD，不按path或`/proc/self/fd`重开。
- 内部PackageRuntime工厂复用原构造/prewarm/析构，不暴露JSON/FD公共接口，
  不借`RuntimeTestAccess`作生产入口。公共头文件如需private friend，仅由Main修改。
- standalone host构建缺少native PackageRuntime时继续明确拒绝routed；不能静默变CPU实现。

## 执行顺序与验收矩阵

| 门 | 具体交付 | 必须通过 | 不能据此宣称 |
|---|---|---|---|
| C0 | 固定本计划、文件所有权和原receipt | 三份起点SHA正确；旧源码/证据保留 | 新层已执行 |
| C1 | 小型真实Model/Resident/Expert Package → 既有Runtime | Router→cold fault→launch→release→warm hit→reset；完整域/FD/预算/失败清理测试；Release与ASan/UBSan | 官方GLM数值通过 |
| C2 | shared Norm/Query原生capture及薄Plugin | 两次独立冻结，source/license/编译物闭合；真实端口；p0及非零位置与统一参考一致；旧full分支回归 | shared整层或MoE层通过 |
| C3 | prefix0..3新bounded Package | 从当前Adapter重编Plan；85 Resident views与全部256个layer3 Experts闭合；代表operand Oracle及原子Build恢复 | 60-node Plan已执行 |
| C4 | prefix0..3原生完整执行 | 先p0，再0..64；真实layer2→3索引复用、layer3 Router/共享与routed输出；三模式数值/内存门 | layer6、N>K或生成通过 |
| C5 | prefix0..6新Package及完整执行 | C4通过后才开始；Adapter导出全部view/domain/预算；所有域全部Experts；p0与0..64同样验收 | 78层或全量Build许可 |
| C6 | 本轮联合回归、Main Review和证据冻结 | C1–C5全部真实通过；旧layer0回归；source/binary/Package/参考/原始输出可复核；无未解释偏差 | M4/M5/M6、完整P6通过 |

### C1：真实Package与生命周期规格

测试跨已同意的PackageRuntime、ModelRuntime/Plugin seam，离线Python仅生成fixture，
实际进程使用native Runtime；不mock自己的Catalog/Store/Lease来制造成功。
先一个完整tracer失败，再实现最小路径，随后逐项补负例，不一次编写所有想象中的测试。

- 使用4096-byte对齐的真实Expert Blocks，至少两个Experts；测试模型使用与官方不同的层/维度，
  证明通用Runtime不依赖GLM常量。再增加两个pool的部分失败切片。
- manifest pools、实际catalogs、Plan domains三方完全闭合：缺块、多块、跨pool重复key、
  错误kernel/quantization、无用pool和总量不一致均拒绝。
- FIFO/目录/symlink、路径替换与旧Binding均受外层5秒超时保护；正确快速拒绝，不能靠超时杀掉才算通过。
  activation后替换pathname，后续Fault仍读原已保留FD；新activation必须拒绝旧Binding。
- 分别计算device/mapped Session arena及base-alignment slack、Resident、workspace、Expert Arena、
  Page Table和已知host Demand存储；所有乘加检查overflow，超预算在分配前拒绝。
  routed workspace只计一次，不能虚构第二个I/O staging arena或把未知开销记为0。
- 第二pool创建失败、Resident/Session分配失败、I/O注册/读取失败、错误Plugin、无victim、stale generation，
  均fail closed。预期失败后FD/Lease/stream/event/owned allocation返回基线。
- 两Session与至少32轮小型session创建/reset/销毁不得资源单调增长；不将缓存保留误认作泄漏。
  真实CUDA fixture/memcheck由Main在Head串行执行，host fixture不冒充GPU数值证明。

2026-09-08 Main/独立Review将剩余失败门收敛为以下两个切片；260步资源门已通过，
第1项中的HostRegister子门也已通过，其余仍开放；不重做已验收22负例、32轮生命周期或真实EOF恢复：

1. 复用真实双Pool fixture，在第二Pool已经成功create且第一Pool存活后，分别令
   `cudaHostRegister`、`cudaHostGetDevicePointer`、`cudaMallocManaged`返回限定错误。
   验收真实context、Arena分配/注册、已分配Page Table、Resident、retained FD全部退役，
   无launch；不能只以Platform快照代替PackageRuntime自身的直调资源账。
   HostRegister已由独立实验目标完成六进程与Main/第二reviewer复核，见`ec2cef1c…`；
   不将它算作另外两个CUDA调用的失败覆盖，也不算作清理API自身失败测试。
2. 复用真实双Session Package，让第二个预分配Session的event创建失败；此时第一slot和
   第二slot已有的device/mapped/workspace/stream必须一起清理，ExpertStore/Resident/FD也退役。
   随后关闭注入，使用同一fixture正常启动；原FakeCudaApi单测不能代替这个真机切片。

当前routed-only路径的PackageRuntime私有workspace为0，工作区由ModelRuntime Session持有；
不为“覆盖”另造legacy分配。`io_uring` required注册失败仍是独立保留门，官方direct-pread
不经过它；本轮真实pread轨迹不能勾选该门。完整96GiB资源账仍开放。

### C2–C5：官方数值与物理合同

- 延用原Worker的BF16/highest-FP32、TF32关闭、原BF16 reduction、TP1/PP1、eager与原provider配置。
  先核实原65-token archive中所需层/状态；缺少的中间量只补同profile的bounded原生捕获，
  不重做不受影响的参考，更不能拿Mirage输出反向生成expected。
- shared Norm/Query使用实际`HAS_INDEXER=False`调用/编译物；编译物保留许可证、上游revision和修改记录。
  不能向full-indexer cubin塞dummy/NULL输入冒充shared分支。旧full分支仍须通过。
- TMA input-scale完整footprint维持w13=192B、w2=64B；不退回180/52B。
  workspace由实际kernel测量决定并回填Adapter Plan；不预设split-K=1或workspace=0。
- C3只构建prefix0..3所需数据。当前冻结图预期85 views/60 nodes、layer3全部256 Experts，
  Expert数据9,739,173,888B，另计对齐/预留。由实际Plan/inventory再次闭合，不写进Generic Runtime。
  不能仅构建这65 tokens已知的Top-8，也不能越级扩成730GB。
- Build沿用v1 crash-safe builder：中断后不重复durable prefix，data先于index，root最后发布；
  新Plan、Resident、Expert、root、Binding、Activation逐层SHA闭合，保留旧Package。
- 原生child只接收新Activation及真实token/position；从空KV计算整个prefix，不恢复参考cache，
  不从文件灌入中间hidden/route/选中Experts。supplied token序列不是模型自主生成。
- 验证每层hidden/residual、cache和selected IDs；routed层真实Expert IDs顺序/集合、route weights、
  shared输出、routed输出及相加结果全部采用冻结的数值门，不放宽容差解决不一致。
- 单独证明同token的layer2 producer→layer3 consumer实际buffer identity、调用先后、代际与生命周期。
  加入合法内存范围内的错误前驱/陈旧索引负例；N<=K的相同IDs不构成正确接线证明。
- p0先跑通才跑0..64。每种正式模式两Session，各从空KV运行并reset后重放，
  每个prefix/模式260个实际完整Plan步；同时记录真实cold/warm读取和Lease状态。
- Release、ASan+UBSan（Head LSan开启）、device memcheck全部运行并保留失败。
  CPU/GPU sanitizer零错误、零泄漏；按固定重复次数跑，不挑最好的一次。
- 原始字节、source/binary/cubin/Package/参考SHA、真实CTest JUnit、调用次数和资源退役日志归档。
  Main独立从原始artifact复核，不仅信agent总结或正式比较器的passed字段。

## 文件所有权与调度

Main独占公共ABI/核心头文件、全部CMake、`package_catalog.*`、`package_runtime.cpp`、
`model_package_loader.cpp`、Adapter集成、计划及全部SSH/GPU操作。
不在旧Head证据目录同步新源码；新候选使用独立目录，容器内部`set -eu`，CTest带`--no-tests=error`。

最多3个不重叠Subagent，先冻结下面的交付合同再授权：

- A：仅`tests/test_model_package_native_routed.py`与
  `runtime/modules/model_runtime/tests/model_package_routed_harness.cu`；C1真实fixture与native tracer，
  不修改loader/公共头/CMake，不跑SSH/GPU。
- B：仅`runtime/experiments/glm_moe_dsa/shared_indexer_capture.py`与对应`test_shared_indexer_capture.py`；
  C2原始shared调用捕获与Oracle合同，不改旧捕获、Plugin、共用freezer或数学profile。
  之后经Main单独授权增加`shared_indexer_history.py`与对应测试，仅读取同一原Worker archive；
  `shared_indexer_probe.py`及真机协调仍由Main独占。
- C：只读Review Main独立audit与后续Catalog/loader完整diff，检查实际FD、closure、预算、所有权；
  不修改任何文件，不碰SSH/GPU。若需新增负例，由Main重新分配明确文件后执行。

双capture冻结并由Main复核后，当前所有权切换为：

- A：仅 Query/RoPE 的 `src/plugin.cpp`、`tests/`、`PROVENANCE.md`；原C1两文件冻结，暂不再改。
- B：仅 Norm/RoPE 的 `src/plugin.cpp`、`tests/`、`PROVENANCE.md`；原capture/history四文件冻结。
- C：只读双capture复核，随后只读完整Plugin diff。
- Main：所有公共/核心头、CMake、私有cubin绑定、Driver数值harness、Package/Adapter与真机调度。
  full/shared复用原Kernel ID和公开v1；按完整descriptor选择，每个activation在create预载所有实际变体。

Main审核完整diff并独立测试。agent不可用时Main继续，不把未执行的独立Review记录为通过，
也不为并行速度降低数值或所有权门。测试能力短缺只影响进度，不扩大已验收范围。

C2完成时的文件所有权（历史，最新分配见文首）：

- `producer_negative_compare`：已冻结`prefix_reference.py`及其测试；仅新增
  `prefix_extra_capture.py`与测试，补同profile p0上游参考，不改旧helper，不操作GPU。
- `sequence_gate`：`prefix3_probe.hpp`及host测试已冻结且Main复核通过；当前仅新增
  `layer0_runtime/prefix3_compare.py`及对应测试，做expected-only p0离线数值门，不修改公共ABI/入口/CMake。
- `nonzero_adversarial_review`：两Session与第二Pool create失败fixture/harness已冻结并经Main真机验收；当前只读审计C3元数据，不继续编辑。
- Main：`build_prefix3.py`、私有`prefix3_main.cpp`、所有CMake/公共头/loader、源码冻结、
  Head构建/中断实验、所有CUDA执行与最终数值复核。新候选始终使用独立目录，不覆盖旧证据。

## 完成与后续

旧 C1–C6 批次只有各门实际通过才算完成，写计划或组件 green 不能替代。
2026-09-08 起的新 Goal 则以[完整模型 bring-up 的 F1–F6](glm53-minimal-full-target-bringup.md#本轮-goal-完成条件)
为完成条件，不再等待本页所有余项才允许完整 Build/78 层/一个 Prompt 的 16-token 首跑。
剩余 N3b/N3d/P6、完整资源/失败矩阵与 8×16-token 进入首跑后的正式验收，旧勾选状态不变。
预测/cache/分组GEMM/融合/I/O overlap、SPDK/GDS和多节点扩展仍不作为首跑前置任务。
