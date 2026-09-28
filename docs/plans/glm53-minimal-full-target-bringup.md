# GLM-5.3：最小完整功能 → 整模型首跑 → 实际故障修复

状态：本轮 F1–F6 最小完整模型验收通过。官方完整 Package、78 层 Prompt16/reset、19 个官方参考位置的两轮 38 帧数值、独立重启、Release/san/device 与限定 96GiB/15% 磁盘门已闭合；Main 和独立 reviewer 复核通过。最终来源/进程证据已补齐，旧资格标志不追改。F7、正式 M4/M5/M6、1M 和生产可用性仍未通过。更新：2026-09-10。最终证据见 [F1–F6 验收](../../reports/glm53-753b-full-target-bringup/final-acceptance.md)。
Target 与正式验收规格：[753B Exact Mode](glm53-753b-exact-mode.md)。
实时勾选入口：[Todos](runtime-performance-todos.md#最小完整模型主线)。
当前进度与证据范围：[Full Target bring-up](../../reports/glm53-753b-full-target-bringup/README.md)。

## 决策与范围

按用户最新决定，先补齐能运行完整模型的功能，做一次整体执行，再根据真实失败逐项修复。
本计划替换旧 C1–C6、P6「全部通过后才允许全量 Build」的**执行顺序**，不改它们的正式验收定义，
不删除历史失败，不把未完成项勾选为通过。旧计划中的「下一项」「未解锁」按其历史时间理解。
全面故障注入、压力矩阵与性能优化后置；必要的完整性、物理布局、资源上限和数值检查不后置。

- 唯一首跑 Target：官方 `zai-org/GLM-5.3` FP8，revision
  `187fb9fff6319062325ff825627ef6db084d9bc6`，GB10 / `sm_121`。
- 保持 Adapter → CUDA-ready Package → Generic ModelRuntime → v1 Plugin → Native CUDA。
  复用现有 Build、loader、ModelSession 和 Kernel；不另造 Runtime，不往通用源码放模型分支。
- 首跑为单 Session、M=1、短 Prompt、greedy decode，`max_positions=128`；输入与生成位置合计不得越界。
  先用固定官方 token IDs 打通计算，再以原生文本入口完成一个公开 Prompt 的 16-token 生成。
  这不是 1M 支持：当前若干 Plugin 的物理 cache 与位置验证仅支持 128，需要后续实际开发。
- Main 统一调度 Head 真机；Worker 可用于离线 Build/reference。跨机器在线传输不是本轮前置功能。
  执行内存仍受 **96 GiB 门**约束；不把两台机器的内存简单相加成一个地址空间。
- 在线无 Python/PyTorch/Transformers/vLLM、源 checkpoint/config/safetensors 解析、权重 repack、
  JIT、CPU tensor fallback 或 launch-time cudaMalloc。离线 Build/reference 可使用已冻结上游。
- 公共 Package、Plan、Resident、Plugin ABI 保持 v1。不 commit、不 push。

## 已有能力、本轮交付与剩余缺口

2026-09-08 Main 的源码/host 复核结果如下，**不是新的 GPU receipt**。
现有 Adapter 生成并验证完整 Plan：78 层、1,150 nodes、1,507 Resident views、75 routed domains、
19,200 Experts；全部 23 个 Kernel ID 均有实现。Plan tests/prefix Resident tests 合计 24/24 通过。
`max_sessions=1/max_positions=128`、按既有 indent=2/sorted-key JSON 序列化的 Plan SHA 为
`f045aa815ddbaeaec2570ae59371eb140808f9738d0107f7a6cc8d4193ffd9d7`。
这是基于冻结 graph/contract fixture 的结构证据；F1 仍须和真实官方 inventory/recipes 闭合，
F2/F4 仍须经过实际 Plugin validate/create，不能据此宣称全图已执行。

| 复用的已有能力 | 本轮最小交付 | 当前状态 |
|---|---|---|
| Adapter 全图、Resident recipes 与 Expert builder | 全量编排、预检、恢复与发布入口 | 已实现；fixture 与实际完整 source 预检通过 |
| Generic ModelRuntime、Router Demand、Fault/Lease/KV 生命周期 | 无四层限制的 native 全图启动/注册 | 已实现；完整 Package 实际 activation/create、生成/reset 与本轮资源检查通过；F7完整UMA账另计 |
| embedding、lm_head、greedy 及全部 Kernel 家族 | 真 Prompt prefill 与实际 greedy 回送 | 已实现并通过 bounded 生成/reset；不再用 42+position 代替生成 |
| tokenizer 身份绑定与独立 native 库 | 原生文本 encode/decode/EOS/CLI | 已实现；DGX Release/san各52 tests、官方文本对照与三模式bounded生成/reset通过 |
| prefix0..3 的 65-position 数值、Fault/Hit/Lease 证据 | 完整 Resident/19,200 Expert Package 与 78 层生成 | 完整 Package 和 Prompt16/reset/独立重启已验；19 个参考位置、两轮 38 帧数值逐字节一致 |
| 既有官方单 token 全层参考、非零位置 prefix 参考 | 同冻结 profile 的完整 Prompt/greedy 生成参考 | 完整 19-position 恢复链、真实终态、四段 compiler/source 与数值闭合；未重做旧 65-token 参考 |

源码入口：[glm_moe_dsa_plan.py](../../src/mirage/adapters/glm_moe_dsa_plan.py)、
[glm_moe_dsa_resident.py](../../src/mirage/adapters/glm_moe_dsa_resident.py)、
[execution_build.py](../../src/mirage/execution_build.py)、
[model_runtime.cpp](../../runtime/modules/model_runtime/model_runtime.cpp)、
[model_package_loader.cpp](../../runtime/modules/model_runtime/model_package_loader.cpp)、
[build_prefix3.py](../../runtime/experiments/glm_moe_dsa/build_prefix3.py)、
[prefix3_main.cpp](../../runtime/experiments/glm_moe_dsa/layer0_runtime/prefix3_main.cpp)。

保留 [prefix3 Package](../../reports/glm53-753b-prefix3-package/README.md)、
[65-position 资源门](../../reports/glm53-753b-prefix3-native/sequence-resources.md)
与 [HostRegister 失败切片](../../reports/model-package-routed-integration/post-create-register/README.md)。
它们不能扩大为完整模型或完整 96 GiB 资源证明；不重跑不受新代码影响的旧参考。

## 执行与验收矩阵

| 节点 | 必须交付 | 验收与停止条件 | 依赖 |
|---|---|---|---|
| F0 规划冻结 | 缺口清单、所有权、当前顺序、Goal | 所有主计划指向本顺序；未执行项不勾选 | 已完成规划 |
| F1 全量 Build 入口 | full Plan/inventory/recipe preflight；调用既有 builders；可恢复原子发布 | 78 层/1,507 views/75 域/19,200 keys 全闭合；小 fixture 发布/恢复测试通过；不预先读入全模型 | F0 |
| F2 原生全图入口 | 按 Package 启动、注册现有 factories、遍历实际 Plan | 不含 prefix3 的 60-op/4-layer 限制；非法 descriptor 在 launch 前拒绝；现有 bounded Package 回归通过 | F0；F1 给出 Plan |
| F3a token 生成 | 持久 Session；逐 token prefill；greedy 回送；EOS/上限 | 小 fixture 验 token/position/KV/停止；既有真实 prefix 验机械闭环 | F2 |
| F3b 原生文本 | 原生 encode/decode 与官方 tokenizer assets | Unicode/special tokens/官方离线 token IDs 对齐；不阻挡 token-ID 首跑 | 可并行；F6 前完成 |
| F4 全量数据 Build | 完整 Resident、19,200 Expert Blocks、新 Model root/Binding/Activation | 下文预检通过才开工；所有 hash/物理视图/合法域闭合；数据先于 index，root 最后发布 | F1/F2/F3a 最小接线与回归 |
| F5 整体首跑 | 先完整 78 层单步，再一个固定短 Prompt 的 16-token 自主生成 | 真实全图、全部 75 Router、无注入中间量、无 NaN/Inf、内存不超门；失败定位首个节点并留 raw | F4 |
| F6 实际修复与核对 | 针对 F5 的真实失败修复，重跑相同输入；冻结参考核对、reset/重启回归 | 下文「本轮 Goal 完成」全部成立；输出看起来正常不算数值通过 | F5/F3b；有差异则迭代 F5/F6 |
| F7 正式验收与后续 | 剩余 C1–C6/P6、全内存账、8 Prompts、完整故障/压力矩阵 | 各原门按原规格独立通过；之后才有性能优化/长上下文资格 | 首跑与修复主线之后 |

### F1：复用 Build，不再造编译器

1. 从实际官方 inventory 和 Adapter 推导全图 recipes、views、Expert keys、量化布局与 workspace，
   对每种实际 descriptor 做覆盖表；不手写 78 份层配置，不仅准备已知 Prompt 命中的 Experts。
2. 编排已有 Resident/Execution builder 与 Model publisher；保留 durable-prefix 恢复与独立 root。
   用小 fixture 验编排、失败不发布、续作不重编译 durable prefix；不重写已验收 builder。
3. dry-run 给出源文件/产物/临时文件/FD/磁盘预算和预计操作，不启动 730GB Build。
   新候选目录与旧证据物理隔离。恢复只接受匹配的 source/Plan/build 身份。

### F2/F3：最小完整在线路径

- 启动入口只组合现有 loader、factories 和 ModelSession；诊断按实际 Plan 节点定位。
  模型专用端口解释留在 Adapter/Plugin 或私有实验观察器，不新增通用模型 getter/调度框架。
- sequential M=1 prefill 按顺序消费全部真实 Prompt IDs，保留 KV；prefill 的下一步仍输入下一个
  Prompt ID，不能被中间 greedy 结果替换。中间输出不计入生成长度，也不触发生成 EOS 停止。
  只有最后一个 Prompt token 的 logits 产生首个生成 token；此后进入 decode，每次 `run(1)`
  完成同步后将 greedy 输出回送为下一步输入。`run(16)` 不等于生成 16 tokens，不再喂 42+position。
  用至少两个 Prompt IDs 的 fixture 验完整前缀、首个输出、position、EOS 与 max_new_tokens 计数；
  错误/取消时 drain 后释放 Session。
- 文本层消费 Build 发布、带身份的 tokenizer assets 与 special-token/EOS metadata；
  优先链接/编译合适的独立原生库，记录许可证/revision/修改，不引入在线 Python。
  先覆盖本模型实际 tokenizer 的规范化、分词、special tokens 和可逆解码；用离线官方结果验 Unicode 等固定样例。
  首次接受 raw text completion 即可，完整聊天模板/多轮 CLI 不作为首跑前置；不能宣称已兼容 Claude 协议。
  F3b 与构建/首跑并行，不等 tokenizer 才开始 F4/F5；首个 native child 可直接消费冻结的官方 Prompt IDs。
- F2/F3 的 bounded 验证只证明新接线可用，不用截断模型的预测充当全模型参考。

### F4：允许全量 Build 的最小预检

以下检查必须做，但**不等待**剩余 GetDevicePointer/Managed/第二 Session 故障注入、
prefix6 全模式矩阵、N>K>2048 或 1,000-session 压力测试。

1. 实际完整 source/Plan/recipe/Plugin 布局匹配，包括 shape、element stride、dtype、offset、
   完整 padded footprint 与实测 workspace；w13 input-scale=192B、w2=64B，绝不用旧 180/52B。
   不预设 split-K=1/workspace=0，不用旧 receipt 证明修改后的候选。
2. Build 前对全 Plan 所用 descriptor 运行真实后端验证，核实原生二进制可加载及其来源/许可证，
   复用已有 bounded create/launch 证据并跑受影响回归。**完整 Package 发布后**再执行实际
   activation/create，核对有界预分配与运行内存；不要求在产物不存在时完成全量 activation。
   此时暴露额外约束就停在 launch 前修复，不能跳过验证或把静态准入写成 create 成功。
3. 每台实际存放源/产物的机器重新测可用磁盘/inode，计入 source、Resident、Expert、临时文件、
   reference 和旧证据并保留至少 15% 空间；确认输出不会覆盖旧 Package。
   当前 19,200 个最终 Block 合计 **730,438,041,600B**；全 Plan Resident views 合计
   **21,909,778,432B** 只是 operand 字节，不是含对齐/临时空间的成品或进程内存估算。
4. 用实际 Plan/Activation 计算 Resident、KV、activation、workspace、Expert Arena、Page Table、
   I/O/host-mapped buffers、对齐与已知 CUDA/OS 额外开销；保守预留并在真实 activation 时监控。
   未知大项不得计零；现有预算下界不是完整证明。不能确定满足 96 GiB 门就先缩小可调 Arena 等，
   不删层/降精度，仍无法满足则停在预检，不以「试跑」绕过容量检查。
5. 修改所涉及 host 测试、C++ Release 及 bounded native 回归通过；无已知完整性/越界失败。
   为 Build/reference/run 分别冻结有限 watchdog、磁盘/内存中止条件和恢复点，记录实际退出状态。
   容器内执行 `set -eu`，CTest 使用 `--no-tests=error`，不能把未构建/零测试当成功。

### F5/F6：整体试跑与修复循环

首轮的具体输入、二进制身份、发布目的地及有限 watchdog 已另行冻结于
[F5 首跑计划](../../reports/glm53-753b-full-target-bringup/first-full-run-plan.md)。
它只记录启动前约束，不是新成功证据；完整 Package 的身份必须等真实发布后填写。
首跑前已修复全量 Expert index 超过旧64 MiB reader上限的问题，三个准入路径统一使用私有512 MiB上限；
[新二进制回归](../../reports/glm53-753b-full-target-bringup/index-capacity/README.md)已通过，
其它 metadata、权重、数值门不变。完整 index 的实际 parse/内存/create仍由成品首跑验收。

进一步核调用链发现：projection/routed 的 AOT evidence reader 以及 shared 的 child 预检在
在线 activation 时仍 read/hash Oracle raw。虽然这些字节没有喂入计算，仍违反本轮“在线与参考隔离”要求。
Main 在既有 receipt seam 收紧职责：离线完整验证保持不变；执行用途入口共享全部 v1 metadata、
source pins、TMA/完整 footprint、child/recipe、workspace 和数值门验证，仅读取以下 artifact：
projection 的 kernel_source/kernel_cubin/三份许可证，routed 的 glue_source/glue_cubin/三份许可证。
Driver projection、Driver routed、shared 两项 child 预检统一使用执行入口；不新增可选绕过验证的开关。

离线导出只接收 Main 显式绑定的原始 receipt SHA，完整认证原始 artifact 和 child 闭包后，
在新目录保留原 receipt/receipt.sha256 原字节及上述执行文件；不重编译 cubin、不改 receipt 身份或 v1 schema。
原完整证据留在原目录，执行导出物只保留它们的 metadata/provenance，不携带 Oracle raw/build log。
先复现旧 binary 缺失 Oracle 文件时拒绝，再用新 binary 在最小只读挂载中跑同一 bounded 接线；
新来源/二进制/导出树身份与受影响 host/Release/san/device 结果独立绑定。只修此确定在线依赖，
不扩大为通用 artifact/编译框架；全量权重 Build 不重启，F5 首跑继续等待实际成品。

此项隔离已实际验收：Main host Release/san各14项、Head各52项；旧binary在精简挂载下RED，
新Release/san/device各12步生成/reset逐字节复现原bounded结果，device零错漏。
35个执行文件与原receipt/cubin逐项认证，新来源及二进制绑定见
[隔离证据](../../reports/glm53-753b-full-target-bringup/aot-execution-isolation/README.md)；不以此代替完整78层首跑。

1. 首个固定 token 从空 KV 走完 78 层与 head；随后同一完整 Package 做固定公开短 Prompt 的
   prefill + 16-token greedy decode。在线 child 只接收 Package/Activation、token 输入与控制参数，
   不读取源权重或参考 hidden/cache/route；所有 Expert Demand 必须来自真实 Router。
2. 固定 Prompt、输入 IDs、生成参数、初态、源码/二进制/Package/参考身份与重复次数后再启动。
   正常 EOS 必须停止；不能屏蔽 EOS 或事后挑成功样本凑满 16。若该固定样例提前 EOS，保留结果，
   另行冻结适合 16-token 覆盖的公开样例并重跑，不把提前停止标为 16-token 验收。
3. 首跑分开报告「执行完成」和「参考一致」。失败记录 layer/node/Kernel ID、位置、首个数值偏差、
   实际 FD/I/O/CUDA 错误及资源状态；只对首差增加有界观察或缩小复现，不全面扩建观测框架。
4. 错误修复进入其所属 Adapter/Plugin/Build/Runtime Module；更新必要测试，变更产物发新身份。
   不改数值门、不换 provider 掩盖偏差、不跳过失败层、不用大面积清零/CPU fallback 伪装修复。
5. 统一原冻结 reference 的 BF16/highest-FP32、TF32 关闭、原 reduction/provider 与 TP1/PP1 配置。
   复用未受影响的 65-token/reference；缺少全图/生成的期望时，按同 profile 补离线官方捕获，
   先预算时间/磁盘，保留可恢复结果。Mirage 输出不得反向成为 expected。

### F6 已确认的最小参考缺口（不加为 F5 首跑前置）

2026-09-09终态Review补充：冻结`resume_history`和`validate_boundary`有意只接受尚未完成的
恢复点；最终19位置的`resume_supported=false`不能被改写为true来凑准入。
已存在的`compare_capture._reference`可复用全typed raw/provider/层间carry/shared TopK/cache布局校验，
最终参考入口只需补齐跨token KV哈希/owner-layout稳定、完整origins闭包，并用冻结`generate`
对已认证官方greedy做CPU控制重放（不是模型计算）核对4 Prompt/16生成的终态。
最终`receipt.json`还须与原进程exit、progress/history、来源、compiler artifacts和许可证闭合。
终态准入已实现并经Main与独立reviewer全文Review，真实历史selfcheck和非终态/FD负例通过；
当时真实19位置正向实测仍待采集，不以负例代替成功，见[Main Review](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/terminal-admission-main-review.md)。
2026-09-10 已对实际终态执行正向准入、完整38帧比较和独立复跑，见[最终验收](../../reports/glm53-753b-full-target-bringup/final-acceptance.md)；旧报告原始范围不改。
后续8..18位置复用私有参数化恢复准入，不修改任何正在运行的冻结来源。

Main冻结的最小终态接口：仅新增实验私有`worker-reference-preflight/admit-terminal-reference.py`，
接受`--snapshot`、`--progress-sha256`、`--receipt-sha256`，只读且只输出诊断JSON。
复用已认证的FD reader、`compare_capture._reference`、`generate`与现有cache布局检查；
认证全部19位置、原始跨token KV链、origins、真实root终态及编译产物/许可证字节。
不能修改progress标志、调用恢复器写出新历史、引入新框架或从Mirage输出构造期望。
这份CPU数据闭合不单独证明原GPU进程exit、compiler实际调用或Mirage数值一致：Main须另以
真实容器终态/PID/command闭合进程，并在原固定镜像/只读原路径复用`verify_compiler_wrappers`
复核编译调用；最后用现有完整38帧比较器完成官方数值门。未实测项保持false，不合并成假成功。

现有 `full_model_reference.py` 能逐层加载完整图，但固定 position=0、每层新建 KV；
`sequence_reference.py` 有真实跨 token KV，却固定七层常驻和 65–128 个 supplied IDs。
不能简单将七层改成 78，更不能将 supplied IDs 宣称自主生成。

- 新的实验私有离线协调只复用 `_loaded_layer`、`_allocate_caches`、`_decode_metadata`、
  `_capture_route`、原 tail 与 `worker_reference_profile`；不重写 CUDA 数学，不改旧参考源码/receipt。
- 每层权重卸载时保留其原生 KV tensors/layouts，下一 token 重新绑定；每个 token 重置
  embedding/residual，但不清除历史 KV。共享 indexer 的 TopK 仍来自当前 token 的真实前驱。
- 生成反馈与 native 的阶段/计数一致。保存每层真实 Router IDs、输入/输出与关键状态 typed raw，
  以及完整 final logits/greedy；只有 hash 或前八个 sample 不能定位首差。
- 旧恢复点没有历史 KV，不能直接用于多 token。最小恢复点是完整 token 边界，原子保存
  全层 KV、已消费/生成 IDs、下一位置及身份；中间失败不发布成功。
- profile context 不是整图通过证明；同时闭合实际 Norm/head/cuBLAS provider、编译器、
  native library 与来源。旧 78 层单 token报告未绑定当前 profile，不晋升为本次新 Prompt 的期望。

先做 F5 实际全图执行，再依首差决定需定点补采哪些内部量；不预先扩大成所有算子的新观测框架。

### F6 离线恢复的最小实现约束（与全量 Build 并行，不阻挡 F5）

只扩展现有 `full_generation_reference` 命令及其已采用的 `generate`、typed-raw 读取和
cache 重绑定 seam，不修改 Generic Runtime、公共 ABI、旧参考 helper 或数值 profile。
Main 冻结以下 Interface 行为，Subagent 只在该实验目录修改，所有 GPU 仍由 Main 调度：

1. 恢复仅接受调用者显式给出的旧实验目录与完整 `progress.json` SHA，且必须是至少一个
   **完整 token** 已完成、生成尚未结束的边界。缺少新恢复契约的历史 progress 明确拒绝，
   不能把旧 `resume_supported=false` 的半成品追认成可恢复证据。
2. 先认证输入/Target/graph/profile/实现来源、连续位置与完整 generation history，
   再认证每个已完成位置的 receipt 和 typed raw，以及最后位置所有 78 层的完整 KV/layout。
   不只相信 latest-position 的一份可变描述符，不接受缺层、缺 raw、stale SHA、非法 dtype/stride、
   symlink/FIFO 或从途中的单层 carry 恢复。受支持的原生缓存物理布局还需实际 backend 校验。
3. 永远写新的实验目录，不修改旧证据。已验证历史以明确来源保留在新证据闭包中；
   不能留下无法解析的旧相对 raw 路径，也不静默复用未认证的编译缓存或跳过新进程 profile 准入。
4. 恢复只重建必要的原生 CUDA KV storage、填回认证字节并重绑；下一步仍调用原上游层计算。
   下一输入必须是尚未消费的真实 Prompt ID，或最后一个已生成 greedy ID；不重放 durable prefix，
   不重置 KV，不屏蔽 EOS，不改变 `P+N-1≤128`、96 GiB/15% 磁盘门与有限 watchdog。
5. 先在同一控制 seam 上做可核的 literal forward/真实文件恢复与拒绝测试，一次一条 RED→GREEN；
   Main 完整 Review 后再安排真机中断/恢复与 fresh 对照。host 测试不等于原生数值恢复通过；
   新 capture 仍保留 `diagnostic-unqualified`、数值资格和 fresh-pair false，直到实际验收。

这项补齐原计划的“可恢复离线参考”要求；不增加通用 checkpoint 框架，不改 F4/F5 的执行顺序。

2026-09-08补充调度：Main实查Worker空闲且已有完整官方source和固定image，source及实际GPU/profile
预检通过。允许它在独立NVMe/UMA/GPU上并行采同一固定Prompt的F6参考；Head不等待它，成品发布后立即F5。
采用已实现的参考入口，不扩展逐算子观测；预算、输入与独立边界见
[Worker采集计划](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/capture-plan.md)。

## 本轮 Goal 完成条件

F1–F6 全部满足后才可完成；F5 首跑失败、只写计划、只产生权重或输出可读文本都不算完成。

- 官方全量 Package 的 Resident/19,200 keys、hash/来源、Binding/Activation 与实际执行一致。
- 一个公开、事先固定的短 Prompt，从空 KV 完整 prefill，**自主生成 16 tokens**；
  78 层、所有 75 routed domains 真正执行，greedy token 与每步真实 Expert IDs 对齐同一官方参考。
  关键数值沿用既有固定门；有差异必须定位并修复，不放宽门槛。
- 有可复现的原生文本命令，tokenizer/EOS/输出计数验证通过；只有 token-ID harness 时明确未交付文本入口。
- 冷启动、同进程 reset、一次独立进程重启均复现该固定序列；冷/暖命中不预设为 100%。
  保留真实 I/O/Fault/Hit/Lease、实际内存峰值与退役结果，执行满足 96 GiB 门。
- 新改路径单测、C++ Release、受影响路径的 ASan/UBSan 和 device memcheck 通过；
  全量性能压测与全故障注入不是本 Goal 完成前置，已知正确性/资源错误则必须处理。
- Main 阅读完整 diff、独立核 raw 与冻结参考；全部新证据绑定源码/Package/二进制/输入/参考，旧失败不覆盖。

本 Goal 是最小完整模型 bring-up，不等于自动通过 M4/M5/M6/M7 或宣布生产可用。
正式清单仍逐行核实；F7 再补剩余 C1/P6、完整资源分项、8×16-token、1,000 生命周期/10,000 Fault 等原门。
1M/paged KV、并行 prefill、多 Session、跨节点在线执行、BF16、大型 HTTP/chat 前端、预测/cache 策略、
grouped GEMM/融合/I/O overlap、SPDK/GDS 均是后续功能或优化，不作为此次首跑的前置任务。

## 所有权与立即下一步

Main 独占公共 ABI/核心头、共享 CMake、CLI 集成、公共 Adapter 修改、计划/证据与所有 SSH/GPU。
先冻结沿用哪些现有 Interface 及私有文件分工，再按需要启用最多三个不重叠 Subagent：

| 负责方 | 任务 | 私有文件所有权（首版已实现，按验收逐项闭合） |
|---|---|---|
| A | F1 全量编排与小 fixture | `runtime/experiments/glm_moe_dsa/full_target_build/` 内实现/测试；既有 builder 只读，修改建议交 Main |
| B | F2 原生入口、F3a token 生成循环 | `runtime/experiments/glm_moe_dsa/full_target_runtime/` 内实现/测试；不改公共 Runtime/ABI/CMake |
| C | F3b 最小原生文本层与离线 tokenizer 对照 | `runtime/modules/text_frontend/` 内实现/测试；不接管 ModelRuntime，不改共享 CMake；库与资产合同由 Main 审核 |

以上路径是任务所有权，不是新增公共架构；已实现命令见各模块 README。Main 审核完整 diff 后统一集成；
同一文件不会同时授权两人。各 Agent 不操作 GPU，不能擅自开始全量 Build/下载或改参考。
**当前主线已完成：19 个官方参考位置、38 帧/reset、来源/producer、完整资源检查及独立重启均闭合，见[最终验收](../../reports/glm53-753b-full-target-bringup/final-acceptance.md)。结束本轮 Goal，不重建权重或重跑已通过的参考。F7 后续工作仍按独立未完成门管理；以下带时间的更新均为历史记录，不表示 Worker 仍在运行。**
16:10 UTC更新：resume-02原进程15:53:56实际exit124/非OOM；终态progress与已验收p14快照逐字节相同，未完成p15不计通过。旧输出及部分文件保留，16:01:47已按同一冻结CLI/镜像/630source/profile/96GiB预算在新目录启动[resume-03](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-03-plan.md)，从p15/输入2274续作，不重放durable prefix。
15:28 UTC更新：[p14参考与数值](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-02-position14/README.md)Main和独立reviewer正式CLI均exit0，14,346B stdout逐字节相同；官方覆盖15/19位置。F5两项执行父门亦已根据完整原始观测和独立CPU复核关闭，F6全序列与最终来源仍开放。
13:59 UTC更新：[p13参考与数值](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-02-position13/README.md)Main和独立reviewer正式CLI均exit0，stdout逐字节相同；官方覆盖14/19位置。
13:19 UTC更新：[p12参考与数值](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-02-position12/README.md)通过；
[历史两段编译记录](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/historical-compilers/README.md)原镜像CPU核验、全部536文件Main与独立review通过。
这不回溯证明旧进程动态映射，也不关闭未产出的官方终态。以下早期计数保留历史范围。
11:11 UTC更新：[device正式验收](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/prompt16-memcheck/README.md)Main和独立reviewer复跑一致；
[p11参考与数值](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-02-position11/README.md)通过。下述10:18等段保留历史范围。
10:18 UTC更新：[完整San终态与独立审计](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/prompt16-sanitized/README.md)已通过；
[device实际启动与live身份](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/prompt16-memcheck/README.md)已闭合，尚待终态；
[p10数值](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-02-position10/README.md)通过。下面旧状态按其原时间理解。
07:59 UTC更新：Main已准入十位置5670份raw/99 KV，新增p9两轮数值/路由逐字节一致；07:53实际启动新Worker参考进程，原任务失败切片保留。[p9数值与来源](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-01-fifth-position/README.md)、[新段预算与实际启动](../../reports/glm53-753b-full-target-bringup/worker-reference-preflight/resume-02-plan.md)。下述06:07等快照保留历史范围，不视为最新计数。
2026-09-09 06:07 UTC Head已写出18/38帧且原进程仍live。新San终态入口经Main/独立reviewer全文Review；Main历史38帧自检及真实非终态/错误容器/FD负例通过，仍保持`TERMINAL_PINS=None`、正式CLI拒绝未完成任务。[验收入口与live身份范围](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/prompt16-sanitized/README.md)。不因此提前启动device或勾选F6。
全部38帧证据见[Main独立审计](../../reports/glm53-753b-full-target-bringup/full-native-observation/prompt16-reset/main-audit.json)；
新增p5见[增量数值与恢复证据](../../reports/glm53-753b-full-target-bringup/full-native-observation/prompt16-reset-position5/README.md)，
不将reset自洽或前6位置一致扩展为完整官方数值通过。资源p0的Main
[逐项I/O/Lease](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/p0-nsys/main-resource-audit.json)、
[全进程CUDA trace](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/p0-nsys/main-trace-audit.json)
和[device数值](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/p0-memcheck/comparison.json)
已实际通过；仍不扩大为38步或完整96GiB验收。最新输入与有限预算见
[完整资源测试](../../reports/glm53-753b-full-target-bringup/full-native-observation/resource-tracer/prompt16-nsys/plan.md)。
[完整p0数值证据](../../reports/glm53-753b-full-target-bringup/full-native-observation/p0/README.md)只关闭该位置；
不得将一次全层成功扩大为16-token数值或完整F6通过。
实际16-token终态与范围见[完整生成记录](../../reports/glm53-753b-full-target-bringup/prompt16-native/README.md)。
完整78层单步已实际成功，证据范围见[单token记录](../../reports/glm53-753b-full-target-bringup/single-token-native/README.md)。
F1/F2/F3a/F3b 已完成最小接线与 bounded 回归，不重做已通过部分，不继续横向补故障矩阵。
