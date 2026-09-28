# GLM-5.3 753B：Mirage v1 合同差距审计

> 日期：2026-09-04  
> 决策：采用单一根 Model Package（架构 1）；项目尚未发布，所有公开格式与 ABI
> 继续原地完善为 v1。

## 结论

现有 `ExecutionPackageManifest`、Local Binding、Package Activation 与
`KernelPluginV1` 已经足够证明一个 routed Expert Block 的读取和执行，但不能表达或
激活完整 753B Target。它们不应被删除：Expert `PackageRuntime` 继续作为
`ModelRuntime` 内部的深模块。完整模型需要在其上增加一个根 Model Package、Resident
Package、Model Execution Plan、Model Local Binding、Model Activation 与 Resident
Plugin v1。

采用一个根索引，而不是让调用者拼接多个独立 manifest：

```text
model.index.json
  ├── model.plan.json
  ├── resident/index.json -> resident.pack
  └── experts/<opaque-owner>/index.json -> experts.pack
```

根索引只保存安全的相对路径和内容身份。绝对路径、device、inode、mtime、保留 FD
等事实只进入 machine-local Binding。在线 `ModelRuntime` 只接受一个 Model
Activation Manifest，并在激活时一次性验证整棵身份树。

## 当前差距

| 边界 | 当前证据 | 753B 所需修正 |
|---|---|---|
| Expert Package | 已有 v1 block/view/hash/Kernel 描述 | 接受 Adapter 离线生成的 DeepGEMM E8M0 最终 scale operand；根包绑定所有 19,200 blocks |
| Resident Package | 不存在 | v1 pack/index、只读 operand views、内容哈希、目标 SM 与 Plugin ABI |
| Execution Plan | 不存在 | 有序 DAG、逻辑 buffer、精确 liveness、KV/state、Router domain、Kernel ID、输出 |
| Root Model Package | 不存在 | 绑定 model/revision/graph/tokenizer/dtype、Plan、Resident 与所有 Expert 子包身份 |
| Local Binding | 只绑定单个 `experts.pack` | 绑定根索引、Plan、Resident 与全部 child index/data；本地事实不得污染 portable identity |
| Activation | 只接受 `routed-experts` role | 新 Model Activation v1 选择一个根包、Binding 和有限 session/KV/Arena/I/O 预算 |
| Plugin ABI | 只有 Router/Expert launch | 增加 Resident Kernel Plugin v1：通用 node/operand/buffer/state/workspace/stream launch record |
| Runtime seam | 只有 `PackageRuntime` | `ModelRuntime`/move-only `ModelSession` 隐藏 DAG、Resident、KV、Router、Expert Lease 与 logits |

## v1 必须拒绝的输入

- 任意层级的 missing/unknown field、布尔值冒充整数、空 ID、非法摘要或不安全相对路径；
- 重复 node/view/buffer/domain/Expert ID，依赖缺失、环、依赖指向未来节点；
- logical buffer use-before-definition、声明 liveness 与实际 producer/consumer 不一致；
- Resident view 越界/重叠、乘法或加法超过 `uint64`、pack/child/root byte 账不闭合；
- model/revision/source-layout/graph/target-SM/Kernel ABI/child hash 任一不一致；
- Binding stale、路径逃逸、内容相同但未经重新 bind 的新 inode；
- Kernel ID 找不到、描述符不兼容、workspace 超预算，或 FP8/BF16 误选同一不兼容 Plugin。

## 模型无关边界

Plan 和 Runtime 只认识 opaque operation/Kernel/buffer/view/domain ID 与数值描述符。
`glm_moe_dsa`、78、256、6,144、tensor name、Top-8 规则和 DSA/MLA 语义只允许出现在
Adapter/Plugin 与离线验收工具中。FP8 与 BF16 由 Adapter 产生不同的 Kernel ID 和
operand descriptor；Registry 按 ID/ABI/SM 验证，不在 Runtime 中按 dtype 或模型名
分支。

## M3 验收顺序

1. 实现严格 Model Plan、Resident Package 与根 Model Package v1 parser/validator；
2. 实现 Model Local Binding 与 Model Activation v1，验证完整身份树和预算；
3. 定义 `ResidentKernelPluginV1`，注册表拥有字符串/descriptor 生命周期；
4. 用 `glm_moe_dsa` Adapter fixture 和结构完全不同的 synthetic fixture 跑同一验证器；
5. 完成 unknown/missing、cycle、liveness、range/overlap、overflow、identity、SM、ABI、
   stale Binding 与 Plugin mismatch 的负例；
6. 扫描 generic Runtime，禁止接受模型家族常量。

M3 只闭合合同，不宣称 CUDA kernels 或 753B package 已构建；这些分别属于 M4/M5。
