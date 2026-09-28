# Layer-0 native indexer：真实 logits → 原 TopK 的最小接线

日期：2026-09-06。范围仅 `glm_moe_dsa.sparse_indexer_topk.v1`，不重做整体 Runtime/性能研究。本次只读缓存、日志、pinned 源码与 ELF symbol table；只新增此文档，没有 SSH/GPU 执行，也不修改实现、ABI、CMake、Plan 或旧 receipt。

## 1. 结论与证据等级

最小正确路径是 **长度/块表 metadata → 原 DeepGEMM metadata kernel → 原 DeepGEMM paged-MQA logits kernel → 原 vLLM persistent TopK 初始化及 kernel**。当前 Plan 的 Q/weights/cache 三输入正好对应此计算，不能另写一个 position-0 常量选取器。必须单独比对真实有效 logit：原 TopK 在 `seq_len=1 <= K=2048` 时不读取 logits，因此 `[0,-1,…]` 正确本身完全不能证明 logits 正确。[Plan 节点](../../src/mirage/adapters/glm_moe_dsa_plan.py#L696)、[原调用顺序](/tmp/mirage-indexer-source-review.Ptxw8N/measurement.json:391)、[原 TopK shortcut](/tmp/mirage-aot-upstream.cjUmmh/vllm/csrc/libtorch_stable/persistent_topk.cuh:909)

下文分三类，不能互相替换：

- **M：实测/原始 artifact 事实。** 原 measurement、原 compiler/launch stdout、实际缓存文件字节和本次 host ELF symbol inspection。
- **S：源码确定推导。** pinned 原声明、launcher 公式、数据布局和参数顺序；即使可算出唯一值，也不是截获原 CUDA launch 参数。
- **P：当前 Plan 的候选接线。** 尤其两页 cache、紧凑 weights stride、非默认 stream、新 workspace 的适配，必须再过 Main 的原核数值/内存门。

本次两份源码 checkout 的 `HEAD` 分别确认是 DeepGEMM `8b1392b978f5a03c828dd1711090d7fb50958b8a` 和 vLLM `487ecf187d3dfe74d2cf6119a92881dba403c219`，所读相关文件没有工作树修改。临时路径是本次阅读入口，不是新的正式 evidence archive；复现身份见下文完整 hashes。

## 2. 已取得的原始文件

根目录：`/tmp/mirage-indexer-source-review.Ptxw8N`。缓存以下简写分别指 `deepgemm-cache/cache/` 下的完整目录：

- **L**：`kernel.sm120_fp8_paged_mqa_logits.4d5cc3a8cb2a486c11258fbdc2fadefa`
- **SCHED**：`kernel.sm120_paged_mqa_logits_metadata.dcd1e7a7524085575e263523b08f28ce`

| M：文件 | bytes | SHA-256（本次直接读取重算） |
|---|---:|---|
| [measurement.json](/tmp/mirage-indexer-source-review.Ptxw8N/measurement.json) | 75,249 | `68d82b4136345397d9ddb103cfcd076d9d8f4c6932e79a951067c2fd3b7ddb8f` |
| [worker.stdout.log](/tmp/mirage-indexer-source-review.Ptxw8N/worker.stdout.log) | 56,888 | `74330cc2d29658c0535822501804b3bcbd76735a197cc35b722737af2bfe5a74` |
| [L/kernel.cu](/tmp/mirage-indexer-source-review.Ptxw8N/deepgemm-cache/cache/kernel.sm120_fp8_paged_mqa_logits.4d5cc3a8cb2a486c11258fbdc2fadefa/kernel.cu) | 334 | `8ef175a651026528a980ed1d9843aeafb27c271bbade5276ca8515a219727a70` |
| [L/kernel.cubin](/tmp/mirage-indexer-source-review.Ptxw8N/deepgemm-cache/cache/kernel.sm120_fp8_paged_mqa_logits.4d5cc3a8cb2a486c11258fbdc2fadefa/kernel.cubin) | 24,560 | `0eae50c0e7d59df82f0663141bd0e6792c1c7308dfa02a5160aea27a2a4c63a1` |
| [SCHED/kernel.cu](/tmp/mirage-indexer-source-review.Ptxw8N/deepgemm-cache/cache/kernel.sm120_paged_mqa_logits_metadata.dcd1e7a7524085575e263523b08f28ce/kernel.cu) | 301 | `e90d3225efdd779bb5bd2d2d16625207ce9966faf2b904a18175e2ee1f35b689` |
| [SCHED/kernel.cubin](/tmp/mirage-indexer-source-review.Ptxw8N/deepgemm-cache/cache/kernel.sm120_paged_mqa_logits_metadata.dcd1e7a7524085575e263523b08f28ce/kernel.cubin) | 12,664 | `2f7000390dd1eb165228c90106bb6b6fc23d17158134a29a2b964df5f3566aae` |

stdout 的大小/hash 与 measurement 的 `log_artifacts` 完全相同。`objdump --syms` 在两份实际 CUDA ELF 中找到的 kernel symbol 与该日志中的 ptxas symbol 相同；这里只做 host 文件检查，不声称已通过 CUDA loader/launch。[原 log binding](/tmp/mirage-indexer-source-review.Ptxw8N/measurement.json:341)、[metadata 编译/装载日志](/tmp/mirage-indexer-source-review.Ptxw8N/worker.stdout.log:233)、[logits 编译/装载日志](/tmp/mirage-indexer-source-review.Ptxw8N/worker.stdout.log:432)

关键源码内容身份如下。前四个主语义文件的 hash 与原 measurement `source_files` 一致；JIT launcher/scheduler 的值是本次 pinned checkout 读取所得，不升级成原运行的独立完整 include-tree attestation：

| 原文件 | SHA-256 |
|---|---|
| [DeepGEMM attention.hpp](/tmp/mirage-aot-upstream.cjUmmh/deepgemm/csrc/apis/attention.hpp) | `027744386298b0a003544f46c6c6c7313ea4b58cec3cc27d0aa937d70a49b24c` |
| [DeepGEMM logits implementation](/tmp/mirage-aot-upstream.cjUmmh/deepgemm/deep_gemm/include/deep_gemm/impls/sm120_fp8_paged_mqa_logits.cuh) | `88bd13254c34d0a29824cc9ca702274469389e5a0a5d65d5bd61a586a07b984b` |
| [vLLM topk.cu](/tmp/mirage-aot-upstream.cjUmmh/vllm/csrc/libtorch_stable/topk.cu) | `2d0288facc79a50569cbd76e4445e8ebf800ed1a495296aa5ac6dba9ad7e8f60` |
| [vLLM persistent_topk.cuh](/tmp/mirage-aot-upstream.cjUmmh/vllm/csrc/libtorch_stable/persistent_topk.cuh) | `18e03d5258fbe1fd8b29d2c62b1ec67ebbbe970d59d0f98e5db988a46b85e37e` |
| [DeepGEMM SM120 host launcher](/tmp/mirage-aot-upstream.cjUmmh/deepgemm/csrc/jit_kernels/impls/sm120_mqa_logits.hpp) | `f9e26f8889f35ec389effd36eafca45102676f0a88163a62bb8ea323b0c4fffe` |
| [DeepGEMM scheduler](/tmp/mirage-aot-upstream.cjUmmh/deepgemm/deep_gemm/include/deep_gemm/scheduler/sm120_paged_mqa_logits.cuh) | `f20bf2311af25b8d66d9c84f5ea2b5bd0af1c8d76a1ad7c63f34604472044185` |

原 `sparse_attn_indexer.py` 的 pinned/installed hash 都为 `22d1d98bd475b1dc22de85d0e414d0490860de50c8bbd26371175e5ea6411116`。原 TopK provider 记录为 `torch.ops._C.persistent_topk`，加载的 `_C_stable_libtorch.abi3.so` 是 76,336,536 bytes，hash `cd14cceedf7799afff915fcfe52afb051b5d6c7e9040bd936bc8ad23bb5d4ae0`；本次目录没有该 DSO 或其抽出的 TopK cubin。记录一个 DSO hash 还不等于捕获了其中实际使用的 CUDA entry/参数。[原 measurement](/tmp/mirage-indexer-source-review.Ptxw8N/measurement.json)、[provider 声明](/tmp/mirage-indexer-source-review.Ptxw8N/measurement.json:363)

## 3. M：原测量到底执行了什么

原测量是 layer 0、token 42、position 0、block size 64、单物理 cache page，调用顺序为 `logits → topk → mla`；`multi_kv_qualified=false`、`nonshortcut_topk_qualified=false`。`max_model_len/max_seq_len=128` 不意味着本次有 128 个有效 KV。[原 scope/观测](/tmp/mirage-indexer-source-review.Ptxw8N/measurement.json:391)、[明确未通过的项](/tmp/mirage-indexer-source-review.Ptxw8N/measurement.json:355)

| M：logits 的真实高层参数 | shape / element strides | 实际 backing bytes |
|---|---|---:|
| `index_q` FP8 E4M3 | `[1,1,32,128]` / `[4096,4096,128,1]` | 4,096 |
| `weights` FP32 | `[1,32]` / **`[160,1]`** | 128 |
| `index_cache` U8 envelope | `[1,64,1,132]` / `[8448,132,132,1]` | 8,448 |
| `lengths` I32 | `[1,1]` / `[1,1]`，值 1 | 4 |
| `block_table` I32 | `[1,1]` / `[1,1]`，值 0 | 4 |
| `schedule` I32 | `[49,2]` / `[2,1]` | 392 |
| 返回 `logits` FP32 | `[1,128]` / **`[256,1]`** | **1,024** |

这些 shape/stride/storage 是原 hook 的实际记录，不是按 Plan 补写；`q_scale=None`、varlen `indices=None`、`clean_logits=false`。只捕获并批准 row 0/column 0 的 **4-byte valid logit**，不对其余 padded logits 作数值声明。[真实 arguments/result](/tmp/mirage-indexer-source-review.Ptxw8N/measurement.json:397)、[有效域](/tmp/mirage-indexer-source-review.Ptxw8N/measurement.json:516)、[valid logit artifact](/tmp/mirage-indexer-source-review.Ptxw8N/measurement.json:1183)

原 TopK 的 `topk=2048`、`max_seq_len=128`，输入直接是这份 logits 与同一个 lengths；output view 为 I32 `[1,2048]`，实际借用 backing 为 1,048,576 bytes；另借用 U8 TopK workspace 1,048,576 bytes。output backing 容量不能当成一个 Plan 输出必须有 1 MiB，view 的实数输出仅 8,192 bytes。[原 TopK 调用](/tmp/mirage-indexer-source-review.Ptxw8N/measurement.json:721)

原数值 artifact 的关键 SHA：`index_q`=`f2ff494b0a85e300c7f83af55ee531a628d78c3777a5a920bc51f942cd4e6abc`；`weights`=`a325466075bb9d30c475686364a88ddb7d73778440291415c09ceca2a8f2f08a`；单页 `index_cache`=`907292204e3e3503de943a3fab42612dd7c5eabc90c0ef3be500aca27981f86b`；4-byte `valid_logits`=`898324cbb053f0b0ed3233d05506d5a14791d048bf837131242423d2678ee41d`；8,192-byte `topk`=`5ac016058df4d721ed2c7d636c198e66a20def64f582181c9b0ff2067c908005`。[原 captures](/tmp/mirage-indexer-source-review.Ptxw8N/measurement.json:806)

本次目录没有这些 `.bin` payload，不能报告已读到具体 FP32 logit 值或重做了 GPU 数值比较。为确认原门的覆盖范围，本次仅在内存对 `lengths=[1]`、`block_table=[0]`、scheduler 源码推导的 `48×[0,0]+[1,0]`、`topk=[0]+2047×[-1]` 做 little-endian 编码，SHA 分别与原 receipt 的 `67abdd72…`、`df3f6198…`、`a6c890e1…`、`5ac01605…` 相同。这是识别已有证据，不是建议硬填 schedule/TopK 的实现。

## 4. DeepGEMM：已测 launch 与 S 级 ABI

### metadata

M：缓存确实实例化 `sched::sm120_paged_mqa_logits_metadata<32,128,48,false>`。原日志记录 grid `{1,1}`、block 32、dynamic shared memory **128 bytes**、cluster 1、PDL 0、stream 0，ptxas 报 20 registers、无 spills。实际 cubin symbol 为：

```text
_ZN9deep_gemm5sched31sm120_paged_mqa_logits_metadataILj32ELj128ELj48ELb0EEEvjjbjPKjS3_Pj
```

[缓存源码](/tmp/mirage-indexer-source-review.Ptxw8N/deepgemm-cache/cache/kernel.sm120_paged_mqa_logits_metadata.dcd1e7a7524085575e263523b08f28ce/kernel.cu:7)、[原 launch](/tmp/mirage-indexer-source-review.Ptxw8N/worker.stdout.log:236)

S：原 device signature 与 host launcher 给出 **7 个参数**，顺序如下；不是按 mangled name 猜 ABI：

```text
uint32 batch_size=1, uint32 next_n=1, bool is_context_lens_2d=true,
uint32 num_next_n_atoms=1,
uint32* lengths, uint32* varlen_indices=nullptr, uint32* schedule
```

特别保留第三项的 **bool 类型**，不能替成 uint32；`varlen_indices` 是可选的请求映射，绝不是下游 selected positions。schedule 必须由原核生成。32 个 aligned-batch slots、128 split-KV、48 scheduler slots 得到 `[49,2]`，包括最终 sentinel；输出是分工元数据，不是 attention 索引。[原 device ABI](/tmp/mirage-aot-upstream.cjUmmh/deepgemm/deep_gemm/include/deep_gemm/scheduler/sm120_paged_mqa_logits.cuh:9)、[原 launch 参数](/tmp/mirage-aot-upstream.cjUmmh/deepgemm/csrc/jit_kernels/impls/sm120_mqa_logits.hpp:341)、[生成公式](/tmp/mirage-aot-upstream.cjUmmh/deepgemm/csrc/jit_kernels/impls/sm120_mqa_logits.hpp:349)

### logits

M：缓存实例化 `sm120_fp8_paged_mqa_logits<1,32,128,64,true,false,2,3,128,128,256,float>`。日志记录 grid `{48,1}`、block **384**、dynamic shared memory **68,612 bytes**、cluster 1、PDL 0、stream 0，ptxas 报 168 registers、无 spills。实际 symbol 为：

```text
_ZN9deep_gemm26sm120_fp8_paged_mqa_logitsILj1ELj32ELj128ELj64ELb1ELb0ELj2ELj3ELj128ELj128ELj256EfEEvjjjPKjPT10_S2_S2_S2_14CUtensorMap_stS5_S5_S5_
```

[缓存源码](/tmp/mirage-indexer-source-review.Ptxw8N/deepgemm-cache/cache/kernel.sm120_fp8_paged_mqa_logits.4d5cc3a8cb2a486c11258fbdc2fadefa/kernel.cu:7)、[原 launch](/tmp/mirage-indexer-source-review.Ptxw8N/worker.stdout.log:435)

S：原 signature/launcher 是 **12 个参数**：

```text
uint32 batch_size=1, uint32 logits_stride=256, uint32 block_table_stride=1,
uint32* lengths, float* logits, uint32* block_table,
uint32* varlen_indices=nullptr, uint32* schedule,
CUtensorMap Q, CUtensorMap KV, CUtensorMap KV_scales, CUtensorMap weights
```

最后四个 descriptor 是 **by value**，不是四个 descriptor 指针；Q/cache/weights 数据地址藏在 TMA descriptor 中，不能额外当成三个普通 kernel pointer 参数。这里的 scalar 值由真实 tensor records 和 pinned launcher 推得，原 raw CUDA parameter-buffer/offset dump 仍需补齐。[device ABI](/tmp/mirage-aot-upstream.cjUmmh/deepgemm/deep_gemm/include/deep_gemm/impls/sm120_fp8_paged_mqa_logits.cuh:25)、[host launch ABI](/tmp/mirage-aot-upstream.cjUmmh/deepgemm/csrc/jit_kernels/impls/sm120_mqa_logits.hpp:424)

四个 descriptor 的**原 geometry/debug 值**已在 stdout 414–417 行出现。下表把 helper 打印的元素 stride 按 dtype 转为真实 CUDA byte stride；这个换算来自原 `make_tma_*_desc`，不是把 debug 数字误当 bytes：

| map | dtype；global dimensions | box | 原 byte strides | swizzle |
|---|---|---|---|---|
| Q | UINT8；`[128,32]` | `[128,32]` | `[128]` | 128B |
| KV keys | UINT8；`[128,64,1]` | `[128,64,1]` | `[128,8448]` | 128B |
| KV scales | FLOAT32；`[64,1]` | `[64,1]` | `[8448]`（原打印 2112 elements） | none |
| weights | FLOAT32；`[32,1]` | `[32,1]` | **`[640]`**（原打印 160 elements） | none |

S：其余 encode 策略为 unit element strides、non-interleaved、L2 promotion 256B、float OOB fill none；源 helper 对 FP8 使用 UINT8 TMA 类型，对普通 scale/weight 使用 FLOAT32，不是 TF32 或 packed I32 scale。[实测 geometry](/tmp/mirage-indexer-source-review.Ptxw8N/worker.stdout.log:414)、[dtype/byte-stride/encode flags](/tmp/mirage-aot-upstream.cjUmmh/deepgemm/csrc/jit_kernels/impls/runtime_utils.hpp:75)

## 5. 数据布局和当前 Plan 的适配边界

S：index cache 虽然表示成 U8 `[pages,64,132]` envelope，**每页实际为 8192-byte FP8 key plane +256-byte FP32 scale plane**，不是 64 条 `128B key +4B scale` 的 AoS。原 API 从 `cache_base` 建 `[pages,64,128]` keys，stride `[8448,128,1]`；从 `cache_base+8192` 建 FLOAT32 `[pages,64]` scales，stride `[2112,1]`。必须按这个原布局做 TMA，不重新量化、restack 或 repack cache。[原 from_blob 派生](/tmp/mirage-aot-upstream.cjUmmh/deepgemm/csrc/apis/attention.hpp:317)

Q 的量化 scale 已与原 weight、softmax scale、head scale 一起折入上游输出 weights；此节点只借用现有 FP8 Q 和 FP32 adjusted weights。原 logits 实现做 FP8 MMA、weighted ReLU/head reduction、乘 KV FP32 scale；不能额外再乘 Q scale，也不能用另一个 GEMM/TopK 数学实现代替原核。[上游权重定义](/tmp/mirage-aot-upstream.cjUmmh/vllm/vllm/model_executor/layers/sparse_attn_indexer.py:203)、[FP8 路径约束](/tmp/mirage-aot-upstream.cjUmmh/vllm/vllm/model_executor/layers/sparse_attn_indexer.py:372)、[真实计算](/tmp/mirage-aot-upstream.cjUmmh/deepgemm/deep_gemm/include/deep_gemm/impls/sm120_fp8_paged_mqa_logits.cuh:282)

P：当前 Plan 输入是 Q FP8 `[1,32,128]` / strides `[4096,128,1]` /4096 bytes、weights F32 `[1,32]` / **`[32,1]`** /128 bytes、cache U8 **`[2,64,132]`** / `[8448,132,1]` /16,896 bytes；输出 I32 `[1,2048]` / `[2048,1]` /8192 bytes。最小接线不复制 Q，只在 metadata 中解释成 `batch=1,next_n=1,heads=32,dim=128`；为真实两页做 KV/scales TMA 的 page dimension=2，weights TMA byte stride=128。沿既有线性 slot policy，候选 block table 是 `[0,1]`，row stride=2，长度由 `launch.position+1` 得到；第一门限定 position 0，所以长度为 1。这些是 **新候选 geometry**，不是旧单页/stride160 测量已验证的数值事实，必须重新执行原核比对。[当前三输入](../../src/mirage/adapters/glm_moe_dsa_plan.py#L675)、[既有线性 cache slot 合同](../../runtime/backends/glm_moe_dsa_resident/norm_rope/include/mirage/backends/glm_moe_dsa_resident/norm_rope_plugin.hpp#L9)

原 TopK 产出的是请求内逻辑位置；原 reference 后面还调用 logical→physical index conversion。position 0 下 `[block 0]` 的转换恰为 identity，receipt 的 `topk` 与 `physical_indices` hashes 相同。当前线性 `[0,1]` 页映射也可作 identity 映射的源码推导，但不能把这当成任意 paged/nonidentity cache 的批准。[原转换定义](/tmp/mirage-aot-upstream.cjUmmh/vllm/vllm/v1/attention/backends/mla/sparse_utils.py:154)、[原 observation/captures](/tmp/mirage-indexer-source-review.Ptxw8N/measurement.json:806)

## 6. TopK：原策略明确，原 CUDA 细节仍待测

S：SM120 被明确排除在 `cooperative_topk` 分支外；CUDA 且 K=2048 进入 `torch.ops._C.persistent_topk`。`topk.cu` 再根据 rows、logits stride、设备 shared-memory/occupancy 选择原 kernel。不能因为名字含 persistent，就拿 `cooperative_topk` 或 generic torch TopK 替换。[Python dispatch](/tmp/mirage-aot-upstream.cjUmmh/vllm/vllm/model_executor/layers/sparse_attn_indexer.py:617)、[原 C++ dispatch](/tmp/mirage-aot-upstream.cjUmmh/vllm/csrc/libtorch_stable/topk.cu:16)

以下是本次 **S 级确定计算，不是 M 级 raw launch 记录**：对 rows=1、stride=256、K=2048、max_seq_len=128，原公式得到 `persistent_topk_kernel<2048,4>`；`kFixedSmemLarge=2080`、`kSmemMedium=35968`、`max_chunk_elements=8472`、`chunk_size=256`、`ctas_per_group=1`、`num_groups=1`，故候选 grid=1、block=1024、dynamic shared memory=35,968 bytes。原 occupancy 查询仍属于原 host policy；其实际返回值和所用 CUDA kernel 尚未在给定 artifacts 中捕获。[常数](/tmp/mirage-aot-upstream.cjUmmh/vllm/csrc/libtorch_stable/persistent_topk.cuh:23)、[原 launcher 计算](/tmp/mirage-aot-upstream.cjUmmh/vllm/csrc/libtorch_stable/topk.cu:52)

原 CUDA kernel 接受 **一个 by-value `PersistentTopKParams` struct**：依次是四个 pointers `input,output,lengths,row_states`，再六个 uint32 `num_rows,stride,top_k,chunk_size,ctas_per_group,max_seq_len`。在这里的 LP64 自然布局下源码大小推导为 56 bytes；`RadixRowState` 是 `uint32 histogram[3][256]` 加四个 32-bit scalars，推导为 3,088 bytes/group。仍需用原 compiled entry 的 parameter metadata/实际参数记录确认，不能手拼一个猜测的 mangled symbol 或假定 CUDA parameter offset 已经实测。[原 structs](/tmp/mirage-aot-upstream.cjUmmh/vllm/csrc/libtorch_stable/persistent_topk.cuh:118)、[by-value kernel](/tmp/mirage-aot-upstream.cjUmmh/vllm/csrc/libtorch_stable/persistent_topk.cuh:864)

原 launcher **每次无条件对 row-state 区域做同 stream `cudaMemsetAsync(...,0,state_bytes)`**，不能因 position 0/trivial branch 而省掉。原 Python 还要求 selected output 预置 -1，只有上游 fused Norm/RoPE 已清同一输出时才能跳过；Mirage 当前 Norm/RoPE 明确不绑定/清 TopK，因此新 selector 必须承担其 sentinel 初始化。清全 -1 是初始化，不是硬填最终 `[0,-1,…]`：有效 0 必须由实际原 TopK kernel 产生。[原 row-state 初始化](/tmp/mirage-aot-upstream.cjUmmh/vllm/csrc/libtorch_stable/topk.cu:158)、[原 sentinel 规则](/tmp/mirage-aot-upstream.cjUmmh/vllm/vllm/model_executor/layers/sparse_attn_indexer.py:426)、[当前职责](../../runtime/backends/glm_moe_dsa_resident/norm_rope/include/mirage/backends/glm_moe_dsa_resident/norm_rope_plugin.hpp#L19)

原 kernel 在 `seq_len<=2048` 时写所有 2048 个位置；2049 开始才进入会读取 logits 的 histogram path，另有 medium/radix 分支。首 token 的通过不覆盖 N=2047/2048/2049 的边界、更不覆盖 ties/order 或任意 N>K。保留原 policy/source 后，仍需独立 N>K 原核门；不能用这个 position-0 特例宣称稀疏排名通过。[原三条路径](/tmp/mirage-aot-upstream.cjUmmh/vllm/csrc/libtorch_stable/persistent_topk.cuh:909)

## 7. 临时空间：记录实际 backing，不把推导当定版预算

| 区域 | M：旧调用 | S/P：当前单行接线所需事实 |
|---|---:|---|
| lengths | 4B I32 `[1,1]` | 从真实 position 派生；不是参考 tensor |
| block table | 4B I32 `[1,1]` | 两页线性候选 `[0,1]` 为 8B；需验证新 geometry |
| schedule | 392B I32 `[49,2]` | 原 metadata kernel 完整输出，含 sentinel |
| logits | **1024B backing**，logical `[1,128]` | 必须保留 256-float stride；不能只按 4B valid sample 或512B logical row 配置 |
| TopK workspace | **1 MiB borrowed** | 原公式单 group 只对 **3088B row state** 清零；缩到最小 extent 是新 allocation gate，不是旧1MiB借用已证明 |
| selected output | 8192B view（原 backing 1MiB） | Plan 的真实8192B output；完整初始化/写入/边界验收 |
| four TMA descriptors | CUDA launch by-value | host 参数对象，不是另一个 GPU cache/repack buffer |
| TopK Params | 单 by-value struct | 56B 是源码 LP64 推导，仍需 compiled ABI 核验 |

依据分别是原 tensor storage records、DeepGEMM 1024-byte output-stride 对齐以及 TopK 的实际源码分配/初始化计算。两 kernel 的 dynamic shared memory（128/68612）与 TopK 推导的35968是 CTA shared memory，不能重复当作 Plan 全局 workspace 加总。[原调用容量](/tmp/mirage-indexer-source-review.Ptxw8N/measurement.json:397)、[logits 分配](/tmp/mirage-aot-upstream.cjUmmh/deepgemm/csrc/apis/attention.hpp:387)、[TopK state_bytes](/tmp/mirage-aot-upstream.cjUmmh/vllm/csrc/libtorch_stable/topk.cu:158)

当前 Adapter 对 `sparse_indexer_topk` 尚未填非零 `workspace_bytes`。实现所需全局区间必须由 Main 实测、对齐并纳入真正 Plan/Package/Binding；不能因为旁边 KW/MLA 已分配更大的 session workspace，就让这个零-workspace node 偷用它。本研究不指定未测的最终总 bytes/offsets，也不修改 Plan。[当前声明](../../src/mirage/adapters/glm_moe_dsa_plan.py#L705)

## 8. 最短后续工作与仍缺的原始测量

按以下顺序补证据即可，不引入新框架：

1. **取回原 raw vectors。** 至少 `index_q.bin`、`weights.bin`、`index_cache.bin`、`lengths.bin`、`block_table.bin`、`schedule.bin`、`valid_logits.bin`、`topk.bin`，按原 receipt SHA 验证。本次目录只有 hash/描述，没有 payload；不能据此声称新 logits 数值已对齐。
2. **补原 DeepGEMM CUDA 参数 ABI 记录。** 两 cache 的 template、symbol、geometry、flags 已知；仍需 compiled parameter sizes/offsets/total parameter area、metadata bool、四个 by-value TMA 的实际记录，以及真实 load/launch 成功与 guard/memcheck。NVCC 调用路径/flags已在 stdout，但本组材料只记录 Torch CUDA 13.0，没有精确 nvcc/ptxas binary hash/version，不能从它推称13.0.88的完整 toolchain admission。[原命令](/tmp/mirage-indexer-source-review.Ptxw8N/worker.stdout.log:234)
3. **补原 TopK CUDA entry，不猜 symbol。** 从原 pinned `_C_stable_libtorch.abi3.so` 路径追到实际 CUDA module/entry，记录 cubin/allocated-code identity、精确 template、原 `PersistentTopKParams` byte layout/传值方式、occupancy/property 返回值、grid/block/smem、row-state memset 范围与 stream顺序。目前只有高层 provider 和源码推导，未取得这些 raw launch 事实。若做 AOT，必须保持原 kernel/source/策略并独立绑定新的构建证据，不能拿新的自写 shortcut 替代。[旧记录仍显式 pending](/tmp/mirage-indexer-source-review.Ptxw8N/measurement.json:358)
4. **先闭合原 geometry 的 pure-Driver 链，再闭合真实 Plan geometry。** 原单页/weights stride160 的原核输入用于隔离 ABI；随后直接借用真正 Plan 的两页 cache、紧凑 weights、真实 upstream-produced Q，执行 metadata→logits→原TopK。新借用范围、nondefault stream、workspace 最小容量和 readonly/guard 都是新门；不要复制旧输出作节点输入。必须检查4B有效logit及8192B selected output，不能仅检查后者。
5. **再冻结私有 selector Node 与非零 workspace。** 长度/线性块表来自声明的 session position/cache合同，schedule 来自原 metadata kernel，selection 来自原 TopK kernel；不把 `topk=[0,-1,…]`、参考logits或schedule常量变成线上实现。保留初始化、失败停止后续提交、借用指针生命周期和原数值策略；N>K另立边界门，不升级首token证据。

这里取得的缓存/日志补上了旧 receipt 中 generated source、module identity 和部分 launch resources 的阅读依据；**没有回写或清除旧 receipt 的 pending 字段，也没有将源代码推导、默认stream旧运行或单页position-0门重标成当前Plan的完整原生selector通过。**
