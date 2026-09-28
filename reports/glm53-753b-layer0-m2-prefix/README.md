# 官方 GLM-5.3 layer-0 M=2 原生前半段

2026-09-15。目标为官方 `zai-org/GLM-5.3` FP8，revision
`187fb9fff6319062325ff825627ef6db084d9bc6`，GB10/sm_121。
计算链为 embedding → initial RMSNorm → QKV/KW → Norm/RoPE/cache-write。
当前为独立 native Plugin 数值与内存门；**尚未完成整个 layer-0 的 ModelRuntime `run(2)`**，
没有新增 tok/s 成绩。

## 2026-09-16：Indexer/select C2 原生数值与内存门通过

Main 在 `/tmp/mirage-indexer-m2-native.2tA7If` 构建并串行执行九组测试，全部退出0、
stderr为空；本机完整证据为 `indexer-native-build/`。输入为已冻结的真实 Q、weights、
cache；没有上传预计logits或selected。M2的两行各2048个selected ID与同一参考完全一致。

| Case | 完整原始输出 | Release/sanitized/memcheck共同SHA |
|---|---:|---|
| C1/T1 position0 | 12800 B | `43f34208bf34e2bfcb6a0c726ed6b40fbe4933d50ecc9391d76e530af8240aeb` |
| C2/T2 positions2048/2049 | 41728 B | `74a0d6cfffe77a8639dfda8362c23ae1774f1bc6b30d2e50705ac1cf738b0233` |
| C2/T1 真实M1输入 | 41728 B | `c3a6efc14e7567cc500acb85cc630227723ea8a622a8230db5a277baaf51e0bd` |

每组两实例/两stream交替同步，guarded/exact各100次，共1800次Plugin调用；不称并发
性能。完整readonly输入不变、inactive行/a5/外部guards通过，三份memcheck均0error/0leak。
Main独立读取九份raw并复核source/ELF/receipt；比较包含有效因果logits、完整schedule、
length/table及selected。active TopK rowstate和非因果logits padding仅保存，不虚构Oracle。

C2 workspace **25344 B** 已经实测并回填Adapter：18432 logits + 6176 rowstate +
392 schedule + 8 lengths + 132 table + 204 tail。25项Plan测试通过，新测试先在旧预算0
上失败。C1预算保持4608，未准入的容量/页数组合仍返回0并由Plugin拒绝。

新增CUDA仅是原reference已用的canonical排序和GPU长度/页表metadata；TopK N>K时
必须排序后再进入MLA，不能改变归约顺序后放宽浮点门。metadata独立编译一致、sm120无PTX、
两个entry，cubin SHA `e6b0630a663366075a1c2d88f28fd7757fd519c792724bcb20ad05ead61c96f7`。
M2 logits仍是原测量ELF导入（`1dbd0b96…c9b`），**不称fresh JIT已可复现**；许可证、
来源和redistribution限制见Plugin的PROVENANCE。Release/sanitized ELF分别为
`eb0b197aaafa3bfc30b7f281c43c1902add3f18fec3c31626d59ac07e739888c`、
`e5de5f6bc9477072bc50748ec725676096ad84da7d8686b878b94b0b2e25569b`。

Main全文review、Linux Release/ASan+UBSan host合同、原ELF路径替换测试、独立只读review、
复核器3case/14损坏输出拒绝均通过。旧Package/receipt未改。下一段仍为O projection、
FFN/尾部及真正的完整layer0 ModelRuntime，不把组件通过当整层或吞吐通过。

```sh
python3 -B runtime/backends/glm_moe_dsa_resident/indexer_select/tools/verify_m2_probe.py \
  --reference reports/glm53-753b-layer0-m2-prefix/attention-measurement \
  --m1-reference reports/glm53-753b-layer0-m2-prefix/indexer-m1-reference --self-test
```

## 2026-09-16：Sparse MLA C2 原生数值/内存门通过

扩展现有 `ResidentKernelPluginV1` 实现，不增加公共 ABI 或 Generic Runtime 分支。
C1/128 保持原契约；C2/2112 为33页、最多两个活跃 token，workspace **4,211,456 B**。
长度 metadata 逐行 clamp2048；T1/T2 仍采用原生 chunks3/6，不在线重排 cache。
每个实例仅允许 create 时选中的 profile；所有借用范围完整检查，未活跃行不读写。

Head `/tmp/mirage-sparse-mla-m2-native.9tHxjz` 的三个 case 各跑 Release、ASan/UBSan
和 Compute Sanitizer，共九个成功进程、1,800 次 Plugin 执行。Main 独立读取全部
stdout、receipt、source/ELF 和 memcheck 日志复核，不只信任 accepted 字段。

| Case | 数值参考 | 每组完整 stdout | 三种模式共同 SHA-256 |
|---|---|---:|---|
| C1/T1 | 历史真实 M1 position0 | 139524 B | `877e4e6ce214d802864aa872b09411d3a46c78f2b9531ca302d6a28c1edfa9b2` |
| C2/T2 | 真实 M2 A/B position2048/2049 | 934408 B | `c21e785f53f4147802bee76cc7b1f4ec5fafca7a6167e3a8cc2b7178d93104f2` |
| C2/T1 | 历史真实 M1，不是 M2 首行 | 213512 B | `7ae2998c85f6801c119568fe9557b03a50d8112f1887760c641e7d74103a16e0` |

活跃 output/mid-output/mid-LSE/out-LSE/lengths 全部 bit-exact，未使用的容量行与
未定义 split 保持 a5。每组两实例/两 stream 为交替同步，guarded/exact 各100次；
不把它称为并发性能。三个 memcheck 均为0 error/0 byte leak。输入保持原始 bytes，
仅 M1 扩充未被选中的空 cache 页；预期输出不上传设备。完整证据在 `sparse-native-build/`，
所需 M1 原始小型参考副本在 `sparse-m1-reference/`。

Release/sanitized 的 attention cubin 均为
`f1b8964a79f4b28b9cb5e8a638a88caa76a90c73fb3083e44f6c10368080633e`，metadata均为
`d470bfd06ada7f585131c585a00d862ed19ad83d634363025b45251f5c18460e`；attester严格验证
新 metadata 来源与 entry，保留旧 M1 receipt。上游 attention headers 与许可证未改。
两个 ELF 分别为 `e45cedd780dbf3448b89f3cfd90c9909e027adfe169381e8bd017c9d18108d5f`、
`fb95137d6edf0b79868b8dd9bfc65321c546741fa7214c564c20fb9f92286709`。

初次测试器 Debug/O0 在 CPU 全量 guard 检查期间300秒超时，未产生通过结果；
失败目录保留在 `sparse-native-build/rejected-debug-o0/`。随后改用 ASan/UBSan 的
`-O1 -g`，检查/次数/超时/Oracle 不变，九组全部通过。另保留 Main 扩展旧构建脚本
时的 shell 语法拒绝日志；没有拿 CMake 失败后的空 CTest 冒充通过。

Main 与只读 Reviewer 的 host/self-test 通过；Adapter 回填 C2 workspace 的24项
Plan tests通过（新增测试先明确失败于旧2105856 B）。C1预算仍是2105856 B。
本轮**未发布新 C2 Package，未完成完整 layer0、online allocation trace 或性能门**。
仍需 indexer/select AOT/Plugin、O projection、FFN/尾部，再集成 ModelRuntime。

```sh
python3 -B runtime/backends/glm_moe_dsa_resident/sparse_mla/tools/verify_m2_probe.py \
  --reference reports/glm53-753b-layer0-m2-prefix/attention-measurement \
  --m1-reference reports/glm53-753b-layer0-m2-prefix/sparse-m1-reference --self-test
```

## 2026-09-16：补齐 DeepGEMM M2 实际 Driver 调用证据

`measure-deepgemm-attention.sh` 在两个 fresh 进程中只重放原 scheduler/logits 两次
调用，复用已冻结的五项输入（287,372 B），不重算 2048-token prefix，也不上传预期
输出。完整 Worker profile 不变；392 B schedule 和16,396 B 有效因果 logits 均与
旧 A/B 逐字节一致。原始 Head 根为 `/tmp/mirage-deepgemm-attention-m2.iUlrW4`，
完整本机副本在 `deepgemm-attention-measurement/`。

| 实际 Driver 调用 | scheduler | logits |
|---|---:|---:|
| grid / block | 1 / 32 | 48 / 384 |
| dynamic shared bytes | 128 | 76,804 |
| compiled ABI 参数数 | 7 | 12 |
| launch attributes | 无 | 无 |

四份 TMA 成功 encode 的完整128 B 与 logits 参数逐项匹配；Q、KV、KV scale、
weights 的地址与实际 tensor storage 绑定，其中 KV scale 起点为 cache+8192 B。
实际 logits stride2304、block-table stride33；不能按逻辑长度2112分配两行。
CUPTI callback 内不调用 CUDA；compiled ABI/attributes 在 window 结束后读取。
Main 全文 review 并独立运行23项 host Release/ASan+UBSan、原始字节复核及四类损坏
输入拒绝；两个上游进程均退出0。复跑：

```sh
python3 -B reports/glm53-753b-layer0-m2-prefix/check-deepgemm-attention.py --self-test
```

新 A/B receipt SHA：
`54c493e1339b1fa45432d3152373b38877a09ddbc9497c90d3516a0659279ea8`、
`96228dd0baa6264a16cbeb4301d946946edcb8e57db4d186bb9c79a0bb9bc3a7`。
trace DSO SHA：`9fff9579bb5a1e4dc92161ce1b95310cf406aa2b19d3eb79b1e0cd74ff7bf943`。
两份生成 source 一致，但 fresh JIT cubin 仍不相同；此项是原调用准入，**不是
可复现 AOT、native indexer/select、完整 layer0 或性能验收**。

## 2026-09-16：真实 M2 indexer / sparse MLA 已测量，尚非原生验收

两次 fresh 官方 suffix 均退出 0；沿用同一 tokens、positions、cache-before 和完整
Worker profile。各 35 raw、2,910,055 B；32 份模型 tensor（2,881,608 B）全字节一致，
生成 CUDA source 也一致。仅 TopK 地址 trace 和 fresh JIT cubin 不同；没有据此宣称
可复现 AOT。全部历史 hidden/residual/query/TopK/logits/cache 比较仍保持原结果。

- A receipt：`ac30d61f5a5bc7cf163b1d6ed6082406f240c7f547ebad3da4c5a7ac6941a515`
- B receipt：`c8c7799857b58019b2ff3845cdd730b483018eb0728cb58f60e64f5f21de45de`
- Head 原始目录：`/tmp/mirage-attention-m2-measure.1kMfbX`；完整本机副本在
  `attention-measurement/`，包括两份 raw/receipt、实际退出码、stdout/stderr、两个
  preload ELF 和构建日志。旧 Query/Norm helper 与历史证据未改。

| 实际观察 | M2 结果 | 不能作出的推论 |
|---|---|---|
| indexer logits | shape `[2,2112]`，stride `[2304,1]`，18432 B backing；只读因果 2049/2050 列 | 不能按逻辑宽度分配或读取未初始化尾部 |
| token TopK | 2048 个历史位置/row；56 B `<4Q6I>`，实际四指针绑定；grid2、block1024、shared35968 B | 不是 routed Expert Top-8 |
| TopK workspace | 原分配 1 MiB，实际 memset6176 B；chunk2304、1 CTA/group | 6176 B 还不是已验最小 Plugin workspace |
| sparse MLA | 33 页；tokens2、splits32、**chunks6**、scale0.0625、KV block stride41984 B | 不能复用旧 M1 的 chunks3 |
| MLA launch | decode `2×4×32 / 288 / shared98608`；merge `2×64×1 / 64 / shared128`，11/7 参数与返回0 | 尚无 C2 native Plugin/ModelRuntime 数值门 |
| MLA intermediate | 原共享 backing413138944 B；mid_lse offset4194304 B；两个完整 view 跨度4210688 B | view 跨度不是独立测得的最小 workspace |

按实际 chunks6，只捕获每个 token/head 的前6个 split 的 mid_out；其余26个 split
不读未初始化 mid_out，完整 mid_lse 对应位置均为原 kernel 已写的 `-1e30`。
MLA trace 确认 decode/merge 的 workspace 地址复用和偏移；本次 Python metadata
未保留 MLA tensor 地址，**不声称所有 MLA 参数都与 Python tensor 地址逐项绑定**。

Main 与独立 Reviewer 均重新读取原始字节：三个 Query 输出直接连接新 indexer/MLA
输入；MLA output131072 B 的 SHA 为
`f05a838c8fca97c43541c8672f0e1e8f2c4be0a503f64d64b49fbf419109c6bc`，
与既有 value BMM input storage 完全相同；按 head/token 转置后也与 logical input
相同。canonical token 集合满足实际 logits 排名，两套完整 cache 与冻结结果相同。

```sh
python3 -B reports/glm53-753b-layer0-m2-prefix/check-attention-measurement.py --self-test
```

复核器覆盖35项实际 raw/hash、当前源码/许可证/preload、历史 producer/consumer、
TopK56B 和 MLA11/7 的实际 ABI；五个损坏输入负例必须拒绝。观测器8项测试和只读
Reviewer 通过；Main 的 trace host Release 与 ASan/UBSan 通过，测试成功/失败时
chunks getter 生命周期和参数透传。这是 **host trace 检查，不是 GPU memcheck**。
捕获时使用离线 Python/reference，未将它们引入在线 Runtime；诊断耗时不是性能成绩。

上述测量当时尚缺 DeepGEMM scheduler/logits 的实际 raw launch/TMA/完整 ABI；
现在已由本文件顶部的新证据补齐。随后扩现有 indexer/select 与 sparse MLA C2 Plugin，做 C1/T1、C2/T2、C2/T1 的 native数值、
inactive rows 和 memcheck。再接 O/FFN/尾部并发布新的 C2 bounded Package；不改旧包。
两个 fresh cubin SHA 为 `3b2e97ad43f7eecd15036d972c71c39c9e1e30407a97c139538d5d131ff2ba1d`
和 `87ec3642eff531bcbf5c448f944e8c8b1910002e53195b4d47da65269487a9fb`，
其 AOT 可复现性尚未验收。整体 S3/完整层/端到端 MTP/性能门均仍未完成。

## 2026-09-16：真实 M2 Query/RoPE 捕获

沿用同一官方 revision、冻结 Worker profile、tokens `[358,2776]`、positions
`[2048,2049]` 与 cache-before，只观察原 `_fused_q_kernel` 和原 `torch.cat`。
两个 fresh 进程的 45 项 raw 各 537,600,059 B，全部逐字节一致；没有重算 prefix，
也没有改变旧 hidden/residual/query/TopK/cache 的冻结结果。

- A receipt：`0bda1454d58f4419664ca7432014b7a64fc81545083c7e285b24697ac072c15d`
- B receipt：`83a9e55ff6fff8f40dd3094e122323c58a4a57a74fb41501a98f21cc6f3245e9`
- 原 cubin：34,128 B，`674f22379bf1f4117331f5aa705faddcabe7f81c18db70f04d08e0f7dbc7ddb0`，
  与 M1 相同；grid `3×2×32`、block `32×1×1`、32 参数，实测 shared/global/profile scratch 均为 0。
- 原输入 index weights 为 `[2,32] / [160,1]`、640 B backing、offset=128 BF16；
  实际 adjusted output 为 `[2,32] / [32,1]`、256 B，不沿用 M1 singleton 的 stride160。
- 原 latent 为 `[2,64,512] / [512,1024,1]`；原生 BMM 已直接产生 Plan 连续输出。
  Oracle 的 logical 与 storage 不能混用，转换只在离线 fixture 准备时进行。

| 完整输出 | Bytes | SHA-256 |
|---|---:|---|
| MLA query BF16 | 147456 | `546319cc2a96807c4da99660ed63cb68417e93b88e743908a7b1725cf581d8ec` |
| index query FP8 | 8192 | `6c618758554f627e1649b253ecf5910f1b2287c1d7902cd0f1933728baa18b72` |
| adjusted weights FP32 | 256 | `02e34c350c70f83fe4954a96339dbd6c68aaac28373c0bc14854663cc67aa24f` |

首轮拒绝日志保留于 `query-measurement/rejected-rope-shape/`：观测器把 KV 的 2112
误当成原 RoPE 表长度。真实表是 `[1048576,64] BF16`、134,217,728 B；修复仅在
观测器内把完整 logical/storage 各拆为两份 64 MiB，保留实际 shape、owner、offset
与完整 SHA，不修改原表或共享 publisher 的上限。完整表 SHA 为
`9e4e93e1e43d3c8441ccb054f03b6805b9699e3078da30b14f60c42fc844e537`。
这不代表 Mirage 在线已支持 1M；本轮 Plugin 只准入 128/2112 表。

Main 完整 Review 后独立运行：

```sh
python3 -B reports/glm53-753b-layer0-m2-prefix/check-query-measurement.py --self-test
```

检查完整 A/B raw、16 项历史 Norm、q_b/indexer/latent producer 连接、32 项 PTX ABI、
六类编译/许可证 artifact 和 18 项当前来源 SHA；三个损坏输入负例通过。
该脚本不重新打开外部镜像库，依靠原冻结 receipt 绑定它们，不是原生 Plugin 或性能验收。
Head 原证据为 `/tmp/mirage-query-rope-m2-measure.vlhann`，本机完整副本在 `query-measurement/`。

原生实现保持原 cubin 和 v1 ABI；Main 补齐 full C1/C2 的完整布局、selected 容量/表
上限、两个实例/stream、guarded/exact-sized 和 inactive 输出检查。shared 仍仅 C1/128。
同时修复 Query CMake 的两个消费者并发生成同一 header 的竞态，改为一个生产 target；
失败日志保留于 `query-native-build/build-race-rejected.log`。本地与 Head 的 Release、
ASan/UBSan host contract 已通过，原生数值结果单独验收，不能据此宣称完整层通过。

### Query/RoPE 原生数值门：九组均通过

Main 在 `/tmp/mirage-query-rope-m2-native.G58NfN` 以相同固定镜像构建并串行执行，
完整结果已复制到 `query-native-build/`。三种组合各跑 Release、ASan/UBSan 和
Compute Sanitizer：共 9 个成功进程、72 次 Plugin launch，全部 native stderr 为空。

| 组合 | 实际输入参考 | 每组完整 stdout | 验收 |
|---|---|---:|---|
| C1/T1、RoPE128 | 历史真实 M1、token42、position0 | 311808 B | 四模式三输出均与原 Oracle 相同 |
| C2/T2、RoPE2112 | 新真实 M2、positions2048/2049 | 623616 B | 四模式三输出均与原 Oracle 相同 |
| C2/T1、RoPE2112 | 历史真实 M1，不是 M2 首行 | 623616 B | active 相同，每模式三个 inactive tail 共77952 B 全保持 a5 |

Release ELF SHA 为 `91c0d5d31483e4338d19afbb27ecdeb6553d63434c84a40093af486f73a667de`，
sanitized ELF 为 `d92d15d65cc875aa06f9ecc4da9f3f3dcb7b810fa168eaf92cf3fb247f9fc765`。
三个 memcheck 均启用 `--padding 128 --leak-check full`，日志 SHA 均为
`be43266a7d902f3876c503fc344bb7ca8b0dc750da7ca06ce64389b6b8a019db`（零错误、零泄漏）。
实际 sanitizer ELF SHA 为 `7a7fcdefb67042731daf021478176f4919e1843d0b10cb697af28a7d8a3d108b`。
每组 receipt、退出码、完整 stdout、原始日志及两个 ELF 均保留，旧失败证据未覆盖。

Main 完整 Review 并独立运行 18 项 observer 回归、9 项新 verifier 自检及两套
Release/ASan host contract；独立 Reviewer 也复查了源码边界。九组 raw 可离线复核：

```sh
python3 -B reports/glm53-753b-layer0-m2-prefix/check-query-measurement.py --self-test --native
```

该复核不只相信 receipt 的 PASS 字段：固定九份 receipt SHA、检查真实退出码和
status、重新读取 raw、比较官方 M1/M2 输出 hash、inactive bytes、当前源码、ELF 和
memcheck 原始日志。M1 对照依靠固定原始输出 hash；其全部原始输入在 Head 的生产
verifier 中经 FD/hash 检查。预期输出从未上传到 native probe。

两个实例/stream 为**交替且逐次同步**，用于生命周期与数值检查，不证明重叠并发。
本轮使用已验的真实 RoPE 前2112行，但没有修改旧 Package 的 C1 Plan，也未将它
宣称为新的 C2 Package。下一项仍是完整 layer0 的剩余算子；无新增端到端 tok/s 成绩。

## 实际输入与权重来源

- Token IDs `[358,2776]`，positions/slots `[2048,2049]`。
- cache-before 来自[已冻结的真实 Target M=2](../glm53-753b-target-batch-capacity/README.md)，
  两个官方进程 receipt SHA 分别为
  `f953f7c495d77ae3eec98002762b504e6c78f00337f450459c7a21f1b97371d3`、
  `8defca94733eb4da52b396328d539a4322e0b79ae3b98d27e6143c5addb028ab`。
- 现有 prefix-1 Model Package root SHA 为
  `1a28dd005b11bb32729ced6d8ecd520f3f5f9ced6a31798202fb33e44a3a3ee4`。
  Main 通过共享 `_verified_package` 入口重新验证完整包，并逐 view 核对本轮全部权重；
  reader SHA 为 `a7813b2f694539b9c32817ae3be11bef5baf90f689595aab60ec8872e60bac49`。
  使用已发布权重，不重新 finalizer/repack。该旧包的 C1 Plan 未被修改或冒充 C2 Plan。
- 2112-position RoPE 表在两个独立官方 native capture 中逐字节一致；270,336 B，SHA
  `6c4a9a8b8d6fe8674cf85ff94ee0ad94d05703b69df0de07853f939f8ef79ea2`。
  两份 receipt SHA 均为 `25b90765d5959e6b1b75ab1e56a404638b0b2306387e10cb026a6073e335b890`。

独立 probe 仅输入权重、真实上游计算结果与 cache-before。预期 output/cache-after
仅在进程完成后由 Main 比较，不传给 CUDA probe。进程间原始 bytes 传递是离线测试准备。

## 当前数值结果

| 产物 | Bytes | SHA-256 | 比较状态 |
|---|---:|---|---|
| embedding | 24576 | `435df0901ca0eb4102c0f51138f6a9d2b3dcb576b37b6fe78d71f20d3128d15c` | 与 Package 两行权重相同，两次执行一致 |
| initial RMSNorm | 24576 | `e03cbf9451f10e0e8ce8b313c4336508cb0833eb8e9826d8f72b50f97cb02fa3` | 与两份官方 attention_input 相同 |
| KW combined | 640 | `16456b3b6258d8ddd90a6db4377c6160350addb12465eb643021d0321f4228a1` | 与两份官方 batched-M2 相同 |
| QKV q_c | 8192 | `4762dbe18fe5ec94b420dda5e14f48b3dcf51cde6189c54f8ea8e04d12f5ddd1` | 与两份官方中间产物相同 |
| QKV kv_c | 2048 | `66abc0a410f3655791c571c1377222d22f6b32f290086efcad1b3e65c66a7336` | 与两份官方中间产物相同 |
| QKV k_pe | 256 | `9dedac3b5d3ece8df146b57900a6341bec282ea0d383a39b94ea82760846bfa1` | 与两份官方中间产物相同 |
| normalized_q_c | 8192 | `3a1a798aca59ffcc01b66c6b1b07fd9ea20b5083420a5b105f606395f2c5e12e` | 与两份官方中间产物相同 |
| 完整 MLA cache-after | 1385472 | `15d2a3a36f06b1b0e9391d31689b1d4ec40a1388ad7a0fdfb46223668ee7a367` | 与两份官方 batched-M2 全字节相同 |
| 完整 indexer cache-after | 278784 | `e6c1ca98ec5ca9b4233ee7082574a4f05eae87cff6090560e26640052325816f` | 与两份官方 batched-M2 全字节相同 |

QKV 沿用[已验 M2 Driver](../glm53-753b-qkv-a-m2-driver/README.md)：
65,024 B workspace、完整 192 B scale、真实 split-K 和 pitched split，100 次交替实例检查。
KW 为两个并行 stream/两个实例共 100 次执行，完整 combined→key/weight pitched split 相同。

## Main Review 与内存门

Norm/RoPE C2 探针的初版错误地将 indexer cache 视为交错的 132 B/token。
Main 根据冻结 kernel 和旧 M1 检查退回修正：每个 8448 B 页是 K `[64,128]`，后接
FP32 scale `[64]`。现在分别检查两个 token 的 K/scale 写窗，并覆盖跨页 63→64；
写窗外全部 bytes 必须不变。MLA 是实际连续的 656 B entry。

最终 probe source SHA：`3cc4bff42835d20e2958353eb6303bbca93d4d93a13d02dcdc1459ebdf5a541d`。
ELF SHA：`90e172c510bb292d4ccacd1d26988ef30656501274e559cab3c794775e052d45`。

- embedding、RMSNorm、KW、QKV、Norm/RoPE 均通过 Compute Sanitizer memcheck，
  `--padding 128 --leak-check full`，各为 0 error、0 byte leak。
- 五份 log SHA 均为 `be43266a7d902f3876c503fc344bb7ca8b0dc750da7ca06ce64389b6b8a019db`。
  sanitizer ELF SHA：`7a7fcdefb67042731daf021478176f4919e1843d0b10cb697af28a7d8a3d108b`。
- Norm/RoPE 默认 M1 四模式回归与原参考全字节相同，memcheck 干净；receipt SHA
  `73ceae4df10d860f779f34062054dc87ce84eb8f5f6b501748c54b5f083dbe60`。
- Linux Release 的四项 Plugin contract、Norm/RoPE 本地 Release/ASan/UBSan、
  5 项 verifier 测试、23 项 Adapter Plan 测试通过。

## Head 保留的原始证据

| 内容 | 目录 |
|---|---|
| native embedding/norm/KW A/B | `/tmp/mirage-prefix-chain-m2-a.94UoY7`、`/tmp/mirage-prefix-chain-m2-b.pFGB7T` |
| 三项 memcheck | `/tmp/mirage-prefix-m2-memcheck.TH8QyK` |
| QKV 原始 workspace/三路输出/memcheck | `/tmp/mirage-prefix-qkv-m2.lCWA9C` |
| Norm/RoPE 原始输出/完整 cache/memcheck | `/tmp/mirage-norm-rope-c2-chain.OnyMq3` |
| M1 回归 | `/tmp/mirage-norm-rope-m1-regression.7IkD3o/pass` |
| 两份 RoPE capture | `/tmp/mirage-rope-c2.TN9nUm/rope-a`、`/tmp/mirage-rope-c2.TN9nUm/rope-b` |
| 当前四项 native build | `/tmp/mirage-m2-prefix-root.pFmCMB/build` |
| 已验 QKV M2 build | `/tmp/mirage-qkv-m2-aot-oracle.lyLmIP/build` |
| 新增官方 suffix A/B | `/tmp/mirage-norm-rope-m2-upstream-a.G68JcD/run`、`/tmp/mirage-norm-rope-m2-upstream-b.mfnMZS/run` |

## 官方 suffix 恢复与最终比较

两个 fresh 进程各恢复同一 cache-before，只执行一次真实 M=2 suffix，不重算 2048-token
prefix。16 个新增中间产物全字节一致；hidden/residual/KW/logits/query/TopK 及完整 cache
仍与既有官方批量结果一致。Main 独立比较了 13 个 native 中间产物/operand，并逐字节
比较两套完整 cache。`check.py` 可在 Head 保留这些路径时重跑，执行环境只需 Python。

- 最终 capture source SHA：`6808e01bb4fef8f2b5dd284693c6a92e09231addb6c8cebf9484a40c59fd40e3`。
- 官方 A receipt SHA：`df47d010cb621daca4756695a34d59d8d845bd051cf962dc7e2c11b81fca4c36`。
- 官方 B receipt SHA：`854d71fbde6d029f5aedae40e072fbcf422e9b7dc138d18635a07aa6d98d736a`。
- Norm/RoPE 原生 cubin 仍为
  `c0c8b7294ca5e4c2e1028f6a054cc0c1e434a607975e4ef1d1baf54105bef48a`。
- 使用冻结 reference image ID
  `sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa`，
  单进程 reference 的 `GLOO_SOCKET_IFNAME`/`NCCL_SOCKET_IFNAME` 指向 `lo`。
  `mirage-capture-v1` 镜像的启动期 Torch 导入和 envs.py 不匹配曾被拒绝；那些尝试
  未产生通过证据，没有放宽 profile/source 检查来接受它们。
- Main 修正新 capture 的一处 metadata 比较：原生 SourceSelection.shards 是 tuple，
  JSON receipt 是 array。先按原发布编码规范转换，再要求完整 load receipt 相同。

在 Head 的 repo 已同步时可执行：

```sh
docker run --rm --entrypoint python3 \
  -v /tmp:/tmp:ro \
  -v "$PWD":/source:ro \
  mirage-build-env:20260914 \
  /source/reports/glm53-753b-layer0-m2-prefix/check.py
```

预期：`status=native-prefix-byte-exact`，16 个 fresh-reference artifact，13 项 native
中间产物比较，1,664,256 B 完整 cache，5 项 clean memcheck；
`model_runtime_execution=false`。

## q_b / indexer q_b M2 实测（2026-09-16）

Main 从已保留的 Head `/tmp/mirage-prefix-closure.1RqYrt/prefix0-build/model`
重新核对原 root `1a28…`，未以新的 Plan/Resident index 替换旧包。
使用 Head 既有 pinned `/tmp/vllm-487ecf187` 和 `/tmp/deepgemm-8b1392b97`，
无需重下载权重或重算 prefix。`measure-q-b.sh` 在四个独立进程/空 JIT cache 中
顺序执行；全部 exit 0，原始结果位于 Head
`/tmp/mirage-qb-indexer-m2-measure.ymrtVt`。

| 实测契约 | q_b | indexer q_b |
|---|---:|---:|
| API M/N/K | 2 / 16384 / 2048 | 2 / 4096 / 2048 |
| 实际 split-K / GEMM scratch | 1 / 0 B | 1 / 0 B |
| BF16 输出 | 65,536 B | 16,384 B |
| FP8 输入 / 完整 TMA scale | 4,096 / 64 B | 4,096 / 64 B |
| Plugin workspace（待 native 验收） | 4,160 B | 4,160 B |

不是预设 split-K=1：原 GEMM 调用的 allocator 观察、实际生成模板、TMA、
原始日志均闭合。原 Oracle scale allocation 的 strided span 为 56 B，native 必须
提供完整 64 B。两次输入/量化/输出均逐字节一致，同一 frozen profile
`c5aac5895b146506c72240ea8a467a283fdd7be98a062806ecd370ff5a82a9d1`。
两个操作共用生成模板 SHA
`f616c4147d8e64a58f16894379e850901758c497f108287c8bb0032517207f86`。

四份测量、日志、生成源码/cubin 和非权重 raw 文件保存于 `q-b-measurement/`。
两份权重 raw 未重复复制到本机，仍在 Head；报告保留其原 Package/finalizer hash，
不声称本机又重哈希了这些缺省文件。Main 全文 Review 并独立执行：

```sh
python3 -B reports/glm53-753b-layer0-m2-prefix/check-q-b-measurement.py --self-test
```

`q-b-measurement/recheck.json` SHA
`dafc6358a725c1d076c41de77521897b03f0189956f78e9489d143f350154003`；
三项损坏输入负例通过。每对 measured JIT cubin 有 176 B 字符串表差异，现有
local-name 规范化诊断后相同；没有改写 cubin，也不据此宣称 AOT/native 通过。
正式 AOT 继续要求独立编译原始 cubin 一致及 native 数值/内存门。

Adapter 已将两个 C2 节点回填 4160 B；默认 C1 为 2112 B，42 项 Plan/probe host
测试通过。尚未发布新的 C2 Package、完成 q_b M2 native 数值门或整层 Runtime。

下一门：按计算顺序推进真实 M=2 q_b/indexer q_b AOT 和 Plugin，随后补齐
剩余算子，实测 workspace 后发布新的 C2 bounded Package，验收完整 layer-0 ModelRuntime。
M4/M5/M6 和多机正常运行 Goal 仍未完成。

### q_b M2 AOT 构建与 host contract

Head 新目录 `/tmp/mirage-qb-m2-native.e9hPtF` 使用 `build-q-b.sh` 完成
Release A/B、ASan/UBSan 三次独立构建。四个 cubin 在三份构建中原始字节分别相同：

| Module | SHA-256 |
| --- | --- |
| M1 GEMM | `931ee04100915d7eb8a48830f6e4c07af94d0b591d5551c238c80ecb2a5a3ce3` |
| M1 quant | `386509620d0c87ccabbb8719e8fa59ca6f19a98e4ff86c481751aa802e31d775` |
| M2 GEMM | `e7e93646e9297c6f6b59357d97613d379b3604098018d8ecc8d7a40ec149be61` |
| M2 quant | `c286a3b4774b1fc3c1fe89c7f5102828fe807ef09e1ce01c3073a739fdcf9a2f` |

M2 每个 cubin 均为单个 sm_120 ELF、无 PTX、各一个预期 entry。GEMM 保留已经
准入的 stage-release header 修正。此复现限同编译器、源码及解析后源码路径，
不是原始 JIT cubin 字节一致或跨路径复现保证。

每次构建的实际 host contract CTest 均为 1/1；C2 两个实际 token、C2 上的
单 token、完整 scale 容量、越界/别名拒绝、预加载/清理与并发生命周期均有覆盖。
使用 `set -eu` 和 `ctest --no-tests=error`。初次预检查因为原镜像没有 CMake
而退出 127，原失败日志保留；随后复用已安装的离线 CMake 路径通过，没有改镜像。
日志与首份构建证明保存于 `q-b-native-build/`。

这是构建及 host contract 的通过，本身不是 M2 设备数值、Compute Sanitizer、
完整层或吞吐验收。当前 receipt 的独立数值/重复构建标志不由单次 attester
冒认；重复构建由 Main 的三份原始产物对照证明。

### q_b/indexer M2 native 数值与 M1 回归

同一新目录使用 `run-q-b-native.sh` 完成 12 组隔离 Driver Plugin 验收：
两投影 × M1/M2 × Release/ASan+UBSan/Compute Sanitizer。每组均 100 launches、
两个实例交替、guarded/exact-sized workspace 与输出、完整 readonly readback。
全部成功退出；Main 另行读取全部结果与原参考逐字节比较，结果如下：

| Shape / ID | 原始结果 B（含 FP8 + 完整 scale + BF16） | 三种模式共同 SHA-256 |
| --- | --- | --- |
| M1 q_b | 34880 | `25d94d616eb340178bf0bcfa691040e63b18179d139505101998861a9a48ec6d` |
| M1 indexer_q_b | 10304 | `1e1b2003b2e9fa3af5bf7ba93cf4759ff09d5112bed24631f7bb4de7aa6e5226` |
| M2 q_b | 69696 | `cfb9e60dba77c934d2e788fd5cc0077b76a041e7d15535c2f9ed96a858330ae8` |
| M2 indexer_q_b | 20544 | `f68dfbc339e4f964fcae22146e11971a846d7a715cfd288d2da7328fce72667f` |

M2 的 32768/8192 个 BF16 输出元素均 bit-exact，最大误差 0；M1 的完整原始
结果也与历史参考一致。新 M2 verifier 强制 bit-exact，M1 历史指标门保持原样，
Main 的本次复核额外要求 M1 原始字节相同。四组 memcheck 均报告唯一零错误与
零泄漏摘要，没有用较宽容的数值指标掩盖重复执行不一致。

Release ELF `4770a9f782548d10d3c34bf087b2daf168cd13ded9e9245f43c8b8776e61a9f4`，
sanitized ELF `c811acd52c253722f226bbfb2f5c89c08dc95a018130e6fec6a57594dfa64d0c`。
两者实际 allocated sections 均完整嵌入各一份四个已验 cubin；Debug 的 DWARF
另含常量副本，不属于运行时重复模块。结果在 `q-b-native-build/` 对应目录。

首次 memcheck 在启动 GPU 子进程前因镜像没有工具而失败，原日志
`m2-q_b-memcheck-unavailable.log` 保留；随后只读挂载主机已有 CUDA 13.0
Compute Sanitizer 2025.3.1.0，Plugin、ELF、Oracle 未变。原始 M1/M2 Package
与参考始终只读，未上传 Oracle 权重副本或预期输出；实际权重来自已验证 Package。

Main Review 另修正了 host 负例的测试遮蔽：raw/view 损坏不能先被无关的 build
SHA 错误拦截。修正后相关 Python suites 为 24 tests/54 subtests 通过。
本节仍仅限独立投影 Plugin，不是 layer0 ModelRuntime、无分配 trace、批量性能
或 MTP 接受/回滚验收。下一项是复用前缀的真实 M2 latent/value BMM 补测。

独立复核脚本由另一 Agent 编写，Main 完整 Review 后再次运行：

```sh
python3 -B reports/glm53-753b-layer0-m2-prefix/check-q-b-native.py --self-test
```

`q-b-native-build/recheck.json` SHA
`657cd192251a38abd6a5081df4b8ba7360117686f9f2bbf17f5bb85199520596`。
12 cases 与三项损坏输入自检通过；完整 receipt/source/Package/profile、原始
结果与日志均闭合。ELF/cubin 文件重新哈希，allocated-section 归属显式沿用
Main 的冻结核对文件。脚本不执行 GPU，也不冒认本机重新读取了未复制的权重。

## latent/value BMM M2 原始参考与原生验收（2026-09-16）

这次直接复用既有 cache-before，各 fresh 进程只计算两个 token suffix，不重算
2048-token prefix。`norm_rope_suffix.run` 只增加可选的有界 observer 接口；
原始 `torch.bmm`、value 的 `out=` 对象和整段数值/profile 检查不变。
`latent_bmm_suffix.py` 额外保存两次调用的输入/权重/输出逻辑值及完整物理存储。

两份新 receipt 位于 `latent-measurement/a`、`b`，SHA 分别为
`2421f0b80cb3093863b814da6b29097a254c7a2d5b3a779e98d4f321cb81d1fb`、
`ea9c0a5b2093e11952be5f89c24c666448aac383bcf214069db3def1e5f36a36`。
每份 28 项、88,927,776 B，全字节一致；旧 hidden/query/TopK/cache 等完整结果
保持不变。六个逻辑 view 均从完整 backing storage 独立重取确认。
Head 原目录为 `/tmp/mirage-latent-m2-measure.0cFijP`。

| 实测原始 cuBLAS 参数 | Q | Value |
| --- | --- | --- |
| transpose A/B | T/N | N/N |
| m/n/k | 512/2/192 | 256/2/512 |
| lda/ldb/ldc | 28672/16384/512 | 28672/32768/16384 |
| stride A/B/C | 448/256/1024 | 448/512/256 |
| 实际绑定 workspace | 33,554,432 B | 33,554,432 B |

两者都是 BF16 A/B/C、FP32 compute、batchCount=64、默认 math 与
`CUBLAS_GEMM_DEFAULT_TENSOR_OP`。32 MiB 是实际绑定容量，不能称最小 scratch。
日志中的 A/B/C 地址与实际 weight/input/output 对象逐一闭合；alpha/beta 的
地址不是它们的值。原始两个库仍是同一冻结 image 的 cuBLAS/cuBLASLt。

Main 全文 Review 后独立运行：

```sh
python3 -B reports/glm53-753b-layer0-m2-prefix/check-latent-measurement.py --self-test
```

28 raw、原调用参数/顺序/指针、完整 frozen profile 与旧结果通过，三项损坏
负例分别触达 raw hash、实际 ldc、A=weight 指针检查。旧 norm 和 M1 receipt
完整保留；新 observer 产生新 receipt，不把源码变更伪装成旧证据。

### 真正的 Package → Plugin 输出

Plugin 沿原 v1 接口支持 C1/C2，直接消费现有已发布 UK/UV 连续权重。
M2 的 Q `ldb=16384, ldc=32768`，Value `ldb=32768, ldc=16384`；直接输出
Plan 的 token-major 布局。参考 Q 的 head-major → token-major 转换只发生在
离线比较器，在线没有 repack、Python 或期望输出上传。每个 C2 activation
在发布前预热两种操作的 M1/M2 四个形状；实际 launch 没有新增分配调用。

Head `/tmp/mirage-latent-m2-native.faggze` 的 Release/sanitized 两份 native build
与 host CTest 均通过（`set -eu`、`ctest --no-tests=error`）。Release ELF SHA
`0cf981ec476c525a2fc1a92652283e74bcc1024c7c5ec411f8a182aee9e5e01f`，
sanitized ELF SHA `c94d2999952a0fc49da1d2b28cbfd098b6210bfbd42a44acf4222c764d8d03c4`。
两份 ELF 和以下结果均已复制至 `latent-native-build/`。

| 实际 Plugin case | Receipt SHA-256 |
| --- | --- |
| M1 Release | `b11e36861840b0423e57ba53386b9dfb7cc2c9240b9f0eca4fdfd7514e059238` |
| M1 ASan/UBSan | `32d2d818dce39e5a305acf4b3920cb2c9fa8eefada49073a8c488ec060c7439f` |
| M1 memcheck | `bf7c287489e0db5b6708fbf2f58c975825e43e767e7f9fb55881e7af42c30ce7` |
| M2 Release | `25c80351c21d5aa93ca47dfd4742ac5b254ef0bbc2e19ddd9c981986aa9daf30` |
| M2 ASan/UBSan | `a46e18a5ecaa3d05ed9fe1a2ab004844a6cbd1686b77c92bbd3e6c043a5a7a7d` |
| M2 memcheck | `87146af7a40ec85d04fc5a60c66e7d289fc3ce8beb4d51ce28655375b30eb34d` |

每组两个实例、两条 nonblocking stream、两轮，共 8 launches；六组 48 次。
M2 的 Q 65,536/Value 32,768 个 BF16 元素全部 bit-exact，四个逐 token 比较
也都是 cosine=1、NRMSE=0、max_abs=0。三份完整 196,608 B 原始输出 SHA 均为
`42a8b4c1808e57210f5150cb53d49be09db67b1c979065b93cff14aa3fcacfb1`。
M1 完整 98,304 B 与旧参考仍一致，SHA `493d39be61176fcaf3c187e03d1d2f33aa9898f89759c86813f6633ab5fddf1b`。
两份 memcheck 都是 0 error/0 byte leak；完整 readonly readback、输出/workspace
guards、双实例/双 stream 重复一致均通过。每个 GPU 容器有 96 GiB cgroup 上限。

Review 修正了旧 M1 验证器把“历史 producer reader SHA”和“当前执行 reader SHA”
混为一谈的问题；现分别绑定，不改旧 receipt，也不放宽当前 Package FD/hash 检查。
最初被拒绝的日志仍保存。新 M2 验证器精简为固定 receipt 认证及真实数据检查，
没有重复维护整份 metadata schema；Main 与独立 Reviewer 都运行了 7 项 host 测试。
还修正了 bytes 误用 JSON 比较、补齐六个 BLAS 环境漂移拒绝。

### 未通过的门与下一步

这不是新的 tok/s 成绩或完整 layer0 `ModelRuntime.run(2)`。新 M2 的
全 CUDA API trace 已单独完成（见后文）；没有用旧 M1 trace 替代。
旧 Package 仅提供权重，未被修改为 C2 Plan。
下一步补 Query/RoPE 的真实 M2 编译参数与 indexer FP8 query/adjusted weights
直接 Oracle，确认能否复用原 cubin，然后串通完整 C2 layer0；之后才是 layer3/6、
完整 Target batch 与 MTP 接受/回滚和端到端性能。暂不扩 shared-indexer M2 或 K2。

### C2/T1 回退边界补验

使用相同 native ELF、真实历史 M1 输入及实际 Package，仅补齐未使用的输入行，
通过现有探针 `--tokens 1 --capacity 2` 运行。Release/sanitized/memcheck 各
8 launches；活跃 Q/Value 与历史 M1 完全一致，两个未使用的输出行全部保持
`a5`，显存检查零错误/零泄漏。完整容量 196,608 B SHA 为
`2c65c83f89210b9eae5f71e61a149ef3ece1fe521daba67f3a160d4c02d47ea7`。
不是用 M2 第一行冒充 M1 参考。新三份结果在 `latent-native-build/`：

| Case | Receipt SHA-256 |
| --- | --- |
| `m1-c2-release` | `e8cc0410ed205b6b3af9cdc0bc7ac63b54f799b5912e8f23b1b4389f1a3bc4ee` |
| `m1-c2-sanitized` | `594e1d8ce5fc7fbc99ac3518b9eff51f7b8d2dc45beb85393f944417b1b50d73` |
| `m1-c2-memcheck` | `49eb4aaf216fd82134ee5964373c0fa1c9eafb531246938b8b42401d8f9998d9` |

Main 只给原 M1 verifier 增加 `--capacity 2`，原默认比较字典与旧三份证据完全
相同。新增的真实文件/外部进程 host 检查覆盖输入 wire、inactive 行及损坏拒绝；
5 项 M1 tests 和 3 项 M2 tests 通过。上述九次普通设备运行合计 72 launches。

### M2 在线分配/加载门

`trace-latent-bmm.sh` 用同一源和现有 NVTX 开关构建独立 ELF，运行全 CUDA API
追踪（`--cuda-trace-all-apis=true`、GPU memory usage 开启）。最初使用了不被
当前 Nsight 接受的参数，失败发生于启动 probe 前；原日志/build 已保留，未
覆盖旧 trace。修正后 actual C2/T2 仍与两份 frozen Oracle 全字节一致。

Main 从 SQLite 按同线程的 NVTX→CPU API containment、correlationId+globalPid
关联 GPU，而不是要求异步 kernel 落在 CPU 范围内：8 个 online 范围、56 次
成功 API、8 个 kernel，stream 15/16 均为 nonblocking。没有 online CUDA
分配/释放/加载/同步调用，首末 online 间也没有 GPU allocation event。
激活阶段依然有预分配和加载；没有把这些隐藏进 online 门。

完整证据在 `latent-native-build/m2-trace.{nsys-rep,sqlite}`、`m2-trace-result/`
及 [trace-review.json](latent-native-build/trace-review.json)。trace ELF SHA
`3b94970b5d58ecef173b1d026abae2785f049f3bfd3106803a2f1163e4c26295`。
工具的 no-CUDA/no-NVTX 警告来自不使用 GPU 的 Python 验证器父进程；native
子进程的 Unified Memory trace 不受当前驱动支持警告仍有效，因此不声称已经
测得 UM 迁移/page fault 或完整 UMA 账，也不拿插桩时间做性能成绩。
