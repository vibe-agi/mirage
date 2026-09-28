# GLM-5.3 layer 0：真实 Package → ModelRuntime 的最短接线

日期：2026-09-06。范围：现有 v1 接口与当前源码；只做源码研究和内存中的 Plan 重建，不修改实现、ABI、CMake、Package 或旧 receipt，不执行 SSH/GPU。本记录不是一次 native forward 或验收通过声明。

## 结论

**不需要再造 loader、ExecutionPlatform 或 ModelRuntime。** 已有真实 C++ `activate_model_package()` 可以验证 Resident-only Model Package/Binding/Activation、投影真实 Plan、加载真实 Resident pack，然后进入现有 `ModelRuntime::activate()`。新 prefix-1 包恰好没有 routed Experts，当前 loader 的 routed-catalog 拒绝条件不阻挡 layer 0；不应为此先扩建 layers 3/6 的 catalog 接线。[真实 loader](../../runtime/modules/model_runtime/model_package_loader.cpp#L191)、[Resident-only 边界](../../runtime/modules/model_runtime/model_package_loader.cpp#L263)、[新包事实](../../reports/glm53-753b-plan-review/prefix0-package-reader-closed.json#L106)

最短新增物是一个模型专属、实验范围内的 C++ 入口：保留当前 CUDA context → 显式注册已审阅的 Resident Plugins → 调用真实 loader → 上传 token/position 两个标量 → `session.run(1)` → 下载真正的输出。完整运行前仍须补齐 **5 个 Kernel ID**：indexer TopK、sparse MLA、attention output projection、dense SwiGLU、LM head。不能用既有逐算子 harness 或 reference tensor 代替这五个节点。[Adapter 的完整顺序](../../src/mirage/adapters/glm_moe_dsa_plan.py#L470)、[缺失实现时的 Registry admission](../../runtime/modules/model_runtime/model_runtime.cpp#L814)、[当前工作计划](../plans/glm53-753b-native-execution-workplan.md#L19)

## 1. 本次绑定的输入，不混用历史 Package

| 事实 | 当前绑定 |
|---|---|
| Model root SHA-256 | `dc82c2af0f675e64ea5f56628b16f1dee47de05ac863e93b217c0396d5c0c704` |
| Plan SHA-256 | `5c1418707d364257c51a04a0ed0e8efef24d35096ce2e40d9118ab9154374227` |
| Resident pack | 4,225,957,888 bytes；25 views；SHA `d0bfd585262cddd9ecf5e22821e4b5de17e43a013cdd5ccee5d32d91fd9239dc` |
| Plan | 18 nodes、28 buffers、0 routed domains；1 session、128 positions |
| Binding | 4 files：root index、Plan、Resident index、Resident pack |
| 已记录的本地 Activation / Binding SHA | `43ecaaced4488d0edf4d4b00d98084179a7da054f6774e87c3328567b372aa9b` / `c35c3b1f925fcdf54f9bf967eaf897be9664a76bab243a760da9f0ae55a2e80f` |

表中身份、容量与零 Expert 事实来自新包原始构建/预检 receipt；其中明确 `native_execution=false`。Binding 的 device/inode/timestamps 是机器本地事实：若迁移/复制包，需要该落地对象自己的有效 Binding，不能把上述本地 receipt 当成 portable identity。[原始 receipt](../../reports/glm53-753b-plan-review/prefix0-package-reader-closed.json#L1)、[loader 的实际 FD/Binding 比较](../../runtime/modules/model_runtime/model_package_loader.cpp#L234)

本次只在内存执行原 `derive_prefix_graph(..., layer_count=1)`，再以 receipt 的 identity、`max_sessions=1/max_positions=128` 调用现有 Adapter，按构建脚本相同的 `json.dumps(indent=2, sort_keys=True) + "\n"` 序列化；重建 Plan SHA **精确等于上述 `5c141870…`**。因此下文 18 节点、端口与 workspace 表不是手填的新 Plan，也没有写出另一个包。[原始 prefix 构建过程](../../reports/glm53-753b-plan-review/build-prefix0.py#L30)、[prefix 推导](../../runtime/experiments/glm_moe_dsa/freeze_graph.py#L419)、[Adapter 入口](../../src/mirage/adapters/glm_moe_dsa.py#L54)

## 2. 已存在的真实调用链

```text
新 Activation Manifest
  → activate_model_package(manifest, registry, cuda_platform)
    → 验证 Model Binding；保留 root-directory FD
    → open_bound/load_index：root、Plan、Resident index、Resident pack
    → project_model_plan_v1：真实 JSON → PlanSpec，offset 来自 Resident index
    → host_mapped Resident allocation；同 FD 读完整 pack、逐 view SHA、后置身份检查
    → ModelRuntime::activate(ActivatedModel, registry, platform, {})
      → validate_plan_shape → build_layout → compile_nodes → allocate_slots
      → open_session：清零 session-state；position=0
      → run(1)：按 Plan 顺序调用真实 Plugin，每节点完成后才前进
      → output(0..2)：final_hidden、diagnostic logits、greedy token
```

- `activate_model_package()` 的内部 `activate()` 实际解析 v1 Manifest/Binding，检查 target/root/child hash，并以 `openat(O_NOFOLLOW|O_NONBLOCK)` 从保留的目录 FD 打开各组件。不是先用 Python 读权重、再交裸指针冒充 Package admission。[Manifest/Binding](../../runtime/modules/model_runtime/model_package_loader.cpp#L197)、[组件打开](../../runtime/modules/model_runtime/model_package_loader.cpp#L84)、[四文件闭合](../../runtime/modules/model_runtime/model_package_loader.cpp#L290)
- `project_model_plan_v1()` 保留 JSON 数组顺序，把引用解析为 ordinal，从 Resident index 取物理 offset，检查描述符、view 闭合、producer/dependency/liveness。它不执行模型计算、不读取 checkpoint，也不是单独的完整文件验证器；文件验证属于 loader。[投影](../../runtime/modules/model_runtime/model_package_plan.cpp#L315)、[offset/node 投影](../../runtime/modules/model_runtime/model_package_plan.cpp#L403)、[图校验](../../runtime/modules/model_runtime/model_package_plan.cpp#L195)
- `ResidentOwner` 保留实际 pack/metadata FDs 与 allocation；loader 直接 `pread` 到 `platform->allocate(host_mapped, ...)` 的 host alias，再把对应 device alias 交给 Runtime。没有第二份全量 upload buffer，也没有把官方 reference W/SF 上传来替代这个 image。[Resident owner](../../runtime/modules/model_runtime/model_package_loader.cpp#L161)、[实际加载与验证](../../runtime/modules/model_runtime/model_package_loader.cpp#L343)
- `ModelRuntime::activate()` 先形成布局和真实 Plugin 实例，再一次性分配 session arenas/workspace/stream/event。`model_runtime.hpp` 中“future native activation adapter”是落后于上述 loader 实现的注释，不是再造 adapter 的理由。[实际 activation](../../runtime/modules/model_runtime/model_runtime.cpp#L934)、[旧注释](../../runtime/modules/model_runtime/model_runtime.hpp#L73)

生产 CUDA 路径也已存在：`make_cuda_runtime_api()` → `RuntimeCudaApi` → cudart；`CudaExecutionPlatform` 用它实现 device/mapped-host allocation、nonblocking stream、disable-timing event、zero/wait/quiesce。它不是 synthetic fake，也不负责模型算子或配置选择。[平台 factory](../../runtime/modules/model_runtime/cuda/cuda_runtime_api.cpp#L120)、[实际 CUDA 调用](../../runtime/modules/model_runtime/cuda/cuda_runtime_api.cpp#L29)、[平台实现](../../runtime/modules/model_runtime/cuda/cuda_execution_platform.cpp#L55)

## 3. 不同 harness 的证据不能混称

| 入口/测试 | 真正复用了什么 | 仍不证明什么 |
|---|---|---|
| `model_package_native_harness.cpp` | 调用真实 `activate_model_package`；输入由 Python 构建真实 v1 包/Binding；验证 physical offsets、state/reset、失败回收、last-Session owner | `HostPlatform` 与 `fixture.native.resident` int32 Plugin 都是 synthetic；不是官方 CUDA layer。[源码](../../runtime/modules/model_runtime/tests/model_package_native_harness.cpp#L20)、[调用点](../../runtime/modules/model_runtime/tests/model_package_native_harness.cpp#L117) |
| `model_runtime_test.cpp` / CUDA platform fake tests | 真正的通用 Runtime/lifecycle；故障与禁止在线 allocation 等边界 | `make_model()` / `synthetic_routed_model()` 手工填写 `PlanSpec`；不是从官方 Package admission 得到模型。[手填 Model](../../runtime/modules/model_runtime/tests/model_runtime_test.cpp#L797)、[fake CUDA Model](../../runtime/modules/model_runtime/cuda/tests/cuda_execution_platform_test.cpp#L489) |
| 各 operator native probe | 真正的固定 CUDA Plugin 数值/布局路径 | 例如 QKV、q_b 直接构造 `ResidentNodeDescriptorV1` 再调用 factory，不执行整份 Plan。[QKV](../../runtime/backends/glm_moe_dsa_resident/qkv_a/tools/native_probe.cpp#L63)、[q_b](../../runtime/backends/glm_moe_dsa_resident/q_b/tools/native_probe.cpp#L78) |
| `native_bridge_main.cpp` | 真 CUDA context、Registry、PackageRuntime、CudaExecutionPlatform、ModelRuntime；执行经 hash 绑定的真实四节点 FFN extraction | 手工安置六段 Resident artifact，并把冻结 `ffn_input` 当边界输入；不是完整 Resident Package loader，更不是 embedding→attention→FFN layer。[六段放置](../../runtime/experiments/glm_moe_dsa/bridge_runtime/native_bridge_main.cpp#L224)、[真实调用](../../runtime/experiments/glm_moe_dsa/bridge_runtime/native_bridge_main.cpp#L256) |

Bridge 的正式入口用 `load_bridge_plan()` 读取 extraction；不要误认为它调用了同文件族里的 `make_synthetic_layer3_bridge_model()`。两条路径都不能替换新 layer-0 包的 `activate_model_package()`。[extraction 接口](../../runtime/experiments/glm_moe_dsa/bridge_runtime/bridge_plan_loader.hpp#L16)、[synthetic builder](../../runtime/experiments/glm_moe_dsa/bridge_runtime/layer3_bridge_runtime.cpp#L131)

## 4. 真实 18 节点与 backend 注册

下表是匹配 `5c141870…` 的 Plan 顺序；ordinal 从 0 开始。Kernel ID 统一省略前缀 `glm_moe_dsa.` 与后缀 `.v1`。“已有”只表示当前有对应真实 Plugin/本任务给定的固定 operator gate，不升级为完整 layer 通过。八个现有 factory 覆盖 13 个节点。[Plan 生成源](../../src/mirage/adapters/glm_moe_dsa_plan.py#L470)、[当前 gate 的范围](../plans/glm53-753b-native-execution-workplan.md#L19)

| ordinal | Kernel ID（省略共同前后缀） | workspace bytes | 当前绑定 |
|---|---|---:|---|
| 0 | `embedding` | 0 | 已有 [`token_io_plugin()`](../../runtime/backends/glm_moe_dsa_resident/token_io/src/plugin.cpp#L11) |
| 1 | `initialize_residual_rmsnorm` | 0 | 已有 [`norm_plugin()`](../../runtime/backends/glm_moe_dsa_resident/norm/src/plugin.cpp#L14) |
| 2 | `fp8_qkv_a` | 32,768 | 已有 [`qkv_a_plugin()`](../../runtime/backends/glm_moe_dsa_resident/qkv_a/src/plugin.cpp#L17) |
| 3 | `full_indexer_kw` | 33,554,944 | 已有 [`kw_plugin()`](../../runtime/backends/glm_moe_dsa_resident/kw/src/plugin.cpp#L14) |
| 4 | `fused_norm_rope_cache` | 0 | 已有 [`norm_rope_plugin()`](../../runtime/backends/glm_moe_dsa_resident/norm_rope/src/plugin.cpp#L14) |
| 5 | `fp8_q_b` | 2,112 | 已有 [`q_b_plugin()`](../../runtime/backends/glm_moe_dsa_resident/q_b/src/plugin.cpp#L14) |
| 6 | `q_latent_bmm` | 33,554,432 | 已有 [`latent_bmm_plugin()`](../../runtime/backends/glm_moe_dsa_resident/latent_bmm/src/plugin.cpp#L13) |
| 7 | `fp8_indexer_q_b` | 2,112 | 同一 `q_b_plugin()`，不是另一份 Runtime |
| 8 | `fused_query_rope_quant` | 0 | 已有 [`query_rope_plugin()`](../../runtime/backends/glm_moe_dsa_resident/query_rope/src/plugin.cpp#L16) |
| 9 | `sparse_indexer_topk` | 0 | 缺完整真实节点绑定；须消费实际 index-query/weight/cache。[声明](../../src/mirage/adapters/glm_moe_dsa_plan.py#L705) |
| 10 | `sparse_mla_attention` | 0 | Main 正在推进的原生链；不把进行中实现算成已通过。[声明](../../src/mirage/adapters/glm_moe_dsa_plan.py#L721) |
| 11 | `value_latent_bmm` | 33,554,432 | 同一 `latent_bmm_plugin()` |
| 12 | `fp8_attention_output` | 0 | 缺真实 output projection。[声明](../../src/mirage/adapters/glm_moe_dsa_plan.py#L752) |
| 13 | `post_attention_residual_rmsnorm` | 0 | 同一 `norm_plugin()` |
| 14 | `fp8_dense_swiglu` | 0 | 缺 layer-0 dense FFN；不可拿 routed/shared math 冒充。[声明](../../src/mirage/adapters/glm_moe_dsa_plan.py#L777) |
| 15 | `final_rmsnorm` | 0 | 同一 `norm_plugin()`；输入是本次 FFN output 与本次 residual。[声明](../../src/mirage/adapters/glm_moe_dsa_plan.py#L882) |
| 16 | `lm_head_logits` | 0 | 缺真实 BF16 LM head；token_io 不实现它。[声明](../../src/mirage/adapters/glm_moe_dsa_plan.py#L893) |
| 17 | `greedy_argmax` | 0 | 同一 `token_io_plugin()` |

注册不靠模型名分派，也不靠“编进 CMake 就自动可用”。入口显式调用现有 `KernelRegistry::register_resident_plugin(plugin, shared_ptr<const void>)`；Registry 拷贝 ID/回调并保留 owner，`compile_nodes()` 按 opaque Kernel ID 查找、逐 node validate、按同一 binding 分组，每组 create 一次。于是三个 Norm 节点、两个 q_b 节点、两个 BMM 节点分别共享各自一份 activation，而不是逐节点加载相同 module。[Registry ownership](../../runtime/src/kernel_plugin.cpp#L78)、[复制与保留](../../runtime/src/kernel_plugin.cpp#L140)、[分组/创建](../../runtime/modules/model_runtime/model_runtime.cpp#L762)

八个输入类型分别是 `TokenIoActivationInput`、`NormActivationInput`、`QkvAActivationInput`、`KwActivationInput`、`NormRopeActivationInput`、`QbActivationInput`、`LatentBmmActivationInput`、`QueryRopeActivationInput`，均携带 `expected_context` 与 `context_owner`。最小注册形态如下；其余类型照其现有私有头文件显式注册，不新增公共注册接口：

```cpp
registry.register_resident_plugin(
    resident::qkv_a_plugin(),
    std::make_shared<const resident::QkvAActivationInput>(
        resident::QkvAActivationInput{context->context, context}));
```

类型定义与职责分别见 [token_io](../../runtime/backends/glm_moe_dsa_resident/token_io/include/mirage/backends/glm_moe_dsa_resident/token_io_plugin.hpp#L9)、[Norm](../../runtime/backends/glm_moe_dsa_resident/norm/include/mirage/backends/glm_moe_dsa_resident/norm_plugin.hpp#L9)、[QKV](../../runtime/backends/glm_moe_dsa_resident/qkv_a/include/mirage/backends/glm_moe_dsa_resident/qkv_a_plugin.hpp#L13)、[KW](../../runtime/backends/glm_moe_dsa_resident/kw/include/mirage/backends/glm_moe_dsa_resident/kw_plugin.hpp#L14)、[Norm/RoPE](../../runtime/backends/glm_moe_dsa_resident/norm_rope/include/mirage/backends/glm_moe_dsa_resident/norm_rope_plugin.hpp#L14)、[q_b](../../runtime/backends/glm_moe_dsa_resident/q_b/include/mirage/backends/glm_moe_dsa_resident/q_b_plugin.hpp#L14)、[BMM](../../runtime/backends/glm_moe_dsa_resident/latent_bmm/include/mirage/backends/glm_moe_dsa_resident/latent_bmm_plugin.hpp#L15)、[Query/RoPE](../../runtime/backends/glm_moe_dsa_resident/query_rope/include/mirage/backends/glm_moe_dsa_resident/query_rope_plugin.hpp#L12)。

现有 native targets 是 `mirage_glm_moe_dsa_{token_io,norm,qkv_a,kw,norm_rope,q_b,latent_bmm,query_rope}_plugin`；root 已有对应 opt-in switches。新入口只需组合这些库、补齐后审阅的缺失 backend、`mirage_cuda_runtime_api`（传递依赖 platform/ModelRuntime）和 Driver API。这里是后续 Main 的链接建议，本研究不改任何 CMake。[root 可用性开关](../../runtime/CMakeLists.txt#L120)、[平台 target 依赖](../../runtime/modules/model_runtime/cuda/CMakeLists.txt#L14)、[cudart target](../../runtime/modules/model_runtime/cuda/CMakeLists.txt#L60)

## 5. 可直接复用的生命周期与首 token 协议

1. **Context 在最外层保留。** 复用 Bridge 的 `PrimaryContext` 模式：retain/push 当前 GB10 primary context；用同一 context 初始化 CUDA platform 与所有 Plugin activation owners。保持该 context current，直到 Session、Runtime、Registry、Resident image、platform 全部退休；不要把 fake-platform 的“last Session 持有内存”测试等同于无需外层 CUDA context 生命周期。[PrimaryContext](../../runtime/experiments/glm_moe_dsa/bridge_runtime/native_bridge_main.cpp#L56)、[loader 调用者前提](../../runtime/modules/model_runtime/model_package_loader.hpp#L10)
2. **整个 pack 与执行资源仅在 activation 阶段建立。** Loader 持有 mapped-host Resident image；Runtime 给每个 session 分配各 buffer、最大 node workspace、stream/event 与预定长指针数组。这里 workspace 复用的是最大值 33,554,944，不是各节点 workspace 相加；当前布局也没有根据 liveness 回收/重叠所有 scratch buffers。[布局](../../runtime/modules/model_runtime/model_runtime.cpp#L666)、[slot allocation](../../runtime/modules/model_runtime/model_runtime.cpp#L876)
3. **`open_session()` 自动把 state 清零并从 position 0 开始。** 真实 Plan 的三个 state 分别为 residual 12,288 bytes、MLA cache `[2,64,656]` 83,968 bytes、indexer cache `[2,64,132]` 16,896 bytes。后两者保持原生 tile 的物理 envelope，不能重新解释成自行安排的缓存。无需上传任何“参考 cache”。[状态定义](../../src/mirage/adapters/glm_moe_dsa_plan.py#L470)、[cache 定义](../../src/mirage/adapters/glm_moe_dsa_plan.py#L505)、[zero/open](../../runtime/modules/model_runtime/model_runtime.cpp#L978)、[原生 cache 合同](../../runtime/backends/glm_moe_dsa_resident/norm_rope/src/plugin.cpp#L23)
4. **只上传两个 I64 `[1]`。** `input(0)` 是 `input.token_ids`，8 bytes，值 42；`input(1)` 是 `input.positions`，8 bytes，值 0。先检查 dtype/rank/shape/strides/bytes，再用 CUDA transfer 写入它们的 `device` 地址。普通输入的 `BufferView.host` 是 null，不得沿用 int32 host harness 的指针解引用。[原始端口](../../src/mirage/adapters/glm_moe_dsa_plan.py#L470)、[input ordinal 顺序](../../runtime/modules/model_runtime/model_runtime.cpp#L677)、[device/host view](../../runtime/modules/model_runtime/model_runtime.cpp#L271)
5. **上传与 nonblocking session stream 必须有完成关系。** 现有 `ModelSession` 不公开 stream，`CudaApi` 也没有 memcpy port；最小入口直接复用 Bridge 的 `cuMemcpyHtoD` 后 `cuCtxSynchronize()`，然后 `run(1)`，不为上传增加公共接口。设备 position 必须等于 `ResidentLaunchV1::position`；Runtime 自身计数不会替调用者更新 `input.positions`。当前 Query/RoPE 只批准 full-indexer M1 position 0。[已有上传边界](../../runtime/experiments/glm_moe_dsa/bridge_runtime/native_bridge_main.cpp#L130)、[Norm/RoPE 前提](../../runtime/backends/glm_moe_dsa_resident/norm_rope/include/mirage/backends/glm_moe_dsa_resident/norm_rope_plugin.hpp#L19)、[Query/RoPE 范围](../../runtime/backends/glm_moe_dsa_resident/query_rope/include/mirage/backends/glm_moe_dsa_resident/query_rope_plugin.hpp#L9)
6. **`run(1)` 运行完整 Plan。** Runtime 从真实 image base+view offset 取全部 Resident operands，使用同一 session workspace/stream，传入真实 output/state 指针；每个 Resident node 后 record/wait event，成功走完才把 position 加到 1。首步禁止上传 normalized_q_c、attention input、TopK、FFN input、logits 等参考中间量。[指针和 launch](../../runtime/modules/model_runtime/model_runtime.cpp#L1154)、[完成边界](../../runtime/modules/model_runtime/model_runtime.cpp#L287)、[position 提交](../../runtime/modules/model_runtime/model_runtime.cpp#L1374)
7. **只在完成之后下载输出。** `output(0..2)` 的固定投影顺序是 final_hidden、logits、greedy token，分别为 BF16 `[1,6144]` 12,288 bytes、BF16 `[1,154880]` 309,760 bytes、I64 `[1]` 8 bytes。用 DtoH 读取 Runtime 产生的数据；reference 文件只用于后置比对，不进入上传协议。[三个输出](../../src/mirage/adapters/glm_moe_dsa_plan.py#L882)、[native ordinal 投影](../../runtime/modules/model_runtime/model_package_plan.cpp#L470)
8. **正确退休与 reset 已有，不要复制。** Session close/reset 会先 quiesce，reset 归零 state/position。Runtime 析构会 shutdown，live Session 只保留资源，不能在 shutdown 后继续 run；最后 state 析构先 drain，再 destroy Plugin instances，再销毁 event/stream/workspace/arenas。外层 context 最后释放。设备致命错误不能假装 `reset()` 可恢复，token_io 明确要求退休 activation/context。[reset/close](../../runtime/modules/model_runtime/model_runtime.cpp#L1412)、[state 析构](../../runtime/modules/model_runtime/model_runtime.cpp#L242)、[shutdown](../../runtime/modules/model_runtime/model_runtime.cpp#L1053)、[token_io fatal 边界](../../runtime/backends/glm_moe_dsa_resident/token_io/include/mirage/backends/glm_moe_dsa_resident/token_io_plugin.hpp#L14)

## 6. 最小完整入口，以及不能隐藏的缺口

以下是**接线建议，不是已经存在的 executable**；不新增公共接口，不手工构造官方 `PlanSpec`、Resident offsets 或单算子 descriptor：

```text
接受：真实新 Activation 路径、外部确认的输入身份、fresh output 路径
保留：一个 current PrimaryContext
创建：CudaExecutionPlatform(make_cuda_runtime_api())
注册：八个现有 factory + 完成审阅的五个缺失 Kernel ID
激活：activate_model_package(actual_activation, registry, platform)
开启：runtime->open_session()；验证两个输入、三个输出的物理合同
上传：int64 token=42，int64 position=0；完成 CUDA upload
执行：session.run(1)；验证成功且 snapshot.position==1
下载：实际 final_hidden/logits/greedy；与独立、同 profile 的参考后置比较
退休：session → runtime/registry/image/platform → context；然后完成新 evidence
```

该建议比 Bridge 小：没有 `FixtureTransferPort` 新实现层、六 view placement、`load_bridge_plan`、固定 FFN fixture、Router/ExpertStore，亦无需 loader 的 routed catalog 改造。`PackageRuntimeExpertStore` 已有但只在以后 routed layers 的接线中相关，当前新包传空 store vector 是真实事实而非绕过。[loader 最终调用](../../runtime/modules/model_runtime/model_package_loader.cpp#L371)、[Bridge 对比](../../runtime/experiments/glm_moe_dsa/bridge_runtime/native_bridge_main.cpp#L256)、[ExpertStore 适配器](../../runtime/modules/model_runtime/package_runtime_adapter.cpp#L44)

必须保留的实际阻断：

- **五个缺失节点仍是 admission blocker。** 当前 Registry 无匹配或描述符不兼容就抛 `unsupported_plugin`，不会继续运行后面的节点。这个拒绝在 Plugin 分组 create 和 session allocation 之前，但真实 loader 已经分配/读验 Resident image；不能把失败预检说成完整前向。[解析/创建顺序](../../runtime/modules/model_runtime/model_runtime.cpp#L814)、[loader 加载顺序](../../runtime/modules/model_runtime/model_package_loader.cpp#L345)
- **这些节点当前全是零 workspace。** 如果最终选择的 sparse MLA、FP8 projection/dense 或 head native call 实测需要非零全局 scratch，`dc82…/5c14…` 就需要 Main 发布新的正确 Plan/Package/Binding/Activation；本次不能证明它可以直接运行。不能仅因为 session 为 KW 分了 33,554,944 bytes，就让零-workspace node 越过自己的 descriptor 使用它，或在 activation 后改 descriptor。原生 ABI 与测得预算必须回到真实包；历史身份不可重标。[节点声明](../../src/mirage/adapters/glm_moe_dsa_plan.py#L705)、[workspace 传递](../../runtime/modules/model_runtime/model_runtime.cpp#L798)、[既定预算修正规则](../plans/glm53-753b-native-execution-workplan.md#L178)
- **TopK 不能从 position-0 的结果倒推完整 logits 正确性。** 即使短上下文的原生 shortcut 选择所有有效位置，接线仍必须真实消费 query/weight/cache、执行其批准的原生策略；不得上传固定 selected_positions，也不能用首 token 声称已通过 N>2048 selection。Main 正推进的 SparseMLA 工作应对接 ordinal 9/10 的既有 ID、inputs/outputs，而不是新旁路。[TopK/attention 输入](../../src/mirage/adapters/glm_moe_dsa_plan.py#L696)、[原计划要求](../plans/glm53-753b-native-execution-workplan.md#L172)
- **完整 layer 的观察证据另需闭合，但不需要公共 buffer getter。** 当前 Session API 仅公开 input/output，三个输出也不是全部 layer-0 intermediate/state。最小完整执行入口可先用这些公开输出证明整条 Plan 确实走完；不能因此跳过最终验收要求的 layer hidden/residual/cache 与首次分歧检查。如需诊断，采用实验范围内、固定节点的只读 native capture：在真实 Plugin 产生结果之后，在其同一 stream 排入预分配 pinned destination 的 DtoH，再由 Runtime 原有 event 覆盖它；不能注入 reference、替换算子或另写调度器。Bridge 的 `observe_shared` 已证明这种只读观察形态，不是一个可直接用于全部节点的现成 hook。[Session API](../../runtime/modules/model_runtime/model_runtime.hpp#L99)、[已有只读 capture](../../runtime/experiments/glm_moe_dsa/bridge_runtime/native_bridge_main.cpp#L114)、[完整层验收](../plans/glm53-753b-native-execution-workplan.md#L598)
- **资源与放置需要真实整链证据。** 新包 receipt 的 4,260,310,104-byte minimum ledger 是既有预检，不是完整 CUDA/native-overhead 峰值证明；loader 的 mapped-host Resident image 与逐算子 harness 的单独 device allocations 也不能只凭形状相同就认定整体 TMA/内存 gate 已过。最短工作是使用现有 placement 跑真实 bounded entry，记录 actual ownership/peak/headroom，不扩建另一套资源框架。[预检 ledger](../../reports/glm53-753b-plan-review/prefix0-package-reader-closed.json#L14)、[loader 已声明的预算边界](../../runtime/modules/model_runtime/model_package_loader.cpp#L327)、[完整 budget gate](../plans/glm53-753b-native-execution-workplan.md#L263)

## 7. 下一步应当是什么

Main 的最短顺序是：关闭五个真实 native 节点及其 workspace 合同 → 必要时发布新正确包而不覆盖 `dc82…` → 组合上述单一 C++ entry → 从 token 42/position 0 执行真实整份 Plan并记录独立比较 → 再扩展 reset/restart/后续位置与 layers 3/6。不能先靠 stub/参考中间值“跑通”并把它记为完整 layer；也无需在 layer 0 之前扩建 routed catalog、公共 ABI 或另一套 runtime。[当前 scope lock](../plans/glm53-753b-native-execution-workplan.md#L12)、[native package milestone](../plans/glm53-753b-native-execution-workplan.md#L406)、[P6 次序](../plans/glm53-753b-native-execution-workplan.md#L615)

这一 prefix 的 final norm/head/greedy 是**诊断性 prefix 输出，不是 78 层官方模型 logits/生成**。首 token 0-position 通过也不覆盖 Query/RoPE 的非零位置、共享 indexer、N>K、完整 96 GiB 预算或连续生成。旧 q_b source-history 阻断与旧 failure receipts 仍按原范围保留，本研究不重标它们。[prefix authority](../../runtime/experiments/glm_moe_dsa/freeze_graph.py#L565)、[历史证据边界](../plans/glm53-753b-native-execution-workplan.md#L29)、[后续验收矩阵](../plans/glm53-753b-native-execution-workplan.md#L669)
