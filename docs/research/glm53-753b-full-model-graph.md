# Official GLM-5.3 753B：Exact EVM 执行图谱

> Target：`zai-org/GLM-5.3`  
> 固定 revision：`187fb9fff6319062325ff825627ef6db084d9bc6`  
> 图谱收据：[glm53-753b-fp8-graph.json](../../reports/glm53-753b-fp8-graph.json)  
> 状态：静态图谱与两轮独立完整单 token 参考已闭合；load-layout 绑定进行中

## 结论

官方 753B 模型适合 Mirage 的 Exact Expert Virtual Memory 路线。主生成图中，
724,952,678,400 bytes（97.23%）属于 75 个 MoE 层的 19,200 个 routed Expert
Block；其余主模型常驻权重为 20,631,829,056 bytes（2.77%）。这让“常驻真实
backbone/Router，按真实路由触发 Expert Fault”成为容量上可行的结构，而不是用
小模型猜测 authoritative route。

这份图谱只冻结模型语义与内存公式。它不宣称 CUDA Plugin 已实现，也不把 vLLM
当作 Mirage 的在线 Runtime。Transformers 与 vLLM 的固定源码仅作为独立参考实现
和算子清单来源。

## 固定证据

| 证据 | 固定身份 | 用途 |
|---|---|---|
| 官方 FP8 checkpoint | [`187fb9ff`](https://huggingface.co/zai-org/GLM-5.3/tree/187fb9fff6319062325ff825627ef6db084d9bc6) | config、tokenizer、索引、141 个 shard 与 Target 权重 |
| 官方 BF16 checkpoint | [`304b8051`](https://huggingface.co/zai-org/GLM-5.3-BF16/tree/304b8051cfb2b260b61ce0cbe330e02a98e73639) | 后续高精度容量 Target |
| Transformers | [`5eddc12e`](https://github.com/huggingface/transformers/tree/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/glm_moe_dsa) | eager 语义参考 |
| vLLM | [`487ecf18`](https://github.com/vllm-project/vllm/tree/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32) | 当前 Spark 镜像可执行的 fused/native 实现参考 |

每个被引用的源码文件都在图谱收据中带相对路径、长度和 SHA-256。收据不包含本地
绝对路径、镜像 URL、inode 或设备号。`https://hf-mirror.com` 只可改变获取通道，
不能改变上表的 Target 身份。

实际 reference image 固定为 image ID `sha256:6d19…cbdfa`。图谱引用的 35 个
vLLM 执行源码文件都已与容器内安装结果逐文件绑定：32 个与 `487ecf…` 完全一致，
其余 3 个只在精确的 observed SHA-256 下放行。三个差异分别是与本模型无关的
`DFlash2DraftModel` registry 映射、把 sparse MLA kernel block size 限制为 64，
以及 SM120 sparse MLA 对有效 Top-K 长度、空行、RoPE padding 和 KV update 的处理。
后两个差异属于实际参考语义的一部分，不能再笼统称为“上游原样”。Torch、CUDA、
FlashInfer、GB10/SM 12.1、Driver 以及 6 个 native artifact 哈希均记录在
[reference image binding](../../reports/glm53-753b-vllm-reference-image.json)。

## 首轮完整 FP8 参考

固定 token ID 42 已从空状态逐层流过官方 FP8 主生成图的全部 78 层，并执行最终
RMSNorm、官方 `LogitsProcessor`、完整 LM head 与 greedy argmax。运行只保留一个
finalized layer，因此不是通过把 755 GB checkpoint 全量常驻内存来绕过容量问题。

- 3 个 dense 层、75 个 MoE 层、21 个 full indexer 层全部执行；
- 75 次 Router 结果均为 8 个互异且合法的 Expert ID；
- 最终归一化 hidden SHA-256 为
  `4fef48aa623577245d03d9181e71d1f91b327c7c58cd75c1c0e6296282b6b55a`；
- logits SHA-256 为
  `82659705d51a8e1162f365d72212478d10231170aa1015a4718cceb84715e3ad`；
- greedy token 为 `154820`；总执行时间约 87.3 分钟；
- 单层最大 CUDA allocated 为 11,756,011,520 bytes，逐层卸载后未观察到累积泄漏。

完整收据见 [full reference](../../reports/glm53-753b-full-reference.json)。同一 durable
state 的只读严格 finalizer 得到相同 hidden、logits 和 token，见
[finalizer equivalence](../../reports/glm53-753b-full-reference-finalizer-equivalence.json)。

另一个空 state、独立进程和不同 runner 源码哈希完成了第二轮全部 78 层。两轮的
78 个逐层语义收据、75 组 Top-8 route、cache 状态、最终 hidden、logits 和 greedy
token 全部一致；比较器排除 timing 与 allocator telemetry 后得到语义 SHA-256
`1ce938a76b7e7fcfde4a1baac4b792407b7a26df8cf1946b055a21d221d43448`。证据见
[second full reference](../../reports/glm53-753b-full-reference-repeat.json) 和
[repeatability receipt](../../reports/glm53-753b-full-reference-repeatability.json)。

## 主生成图边界

主图严格执行 `num_hidden_layers=78`：

```text
token ids
  -> token embedding
  -> decoder layer 0 ... 77
  -> final RMSNorm
  -> untied LM head
  -> greedy argmax
```

checkpoint 还含 `model.layers.78.*`，共 10,032,632,960 bytes。它是一个 MTP
辅助层，不在 base causal generation 的 78 层循环里；固定 Transformers 实现也将
该层列入 unexpected-load ignore pattern。因此首个 Exact Mode 明确排除它，但不会
静默丢弃：Package/Build 必须把它记为带原因的 excluded branch。

每个 decoder layer 的顺序是：

```text
input RMSNorm
  -> DSA/MLA attention + cache update
  -> residual add
  -> post-attention RMSNorm
  -> dense SwiGLU OR (exact Router -> routed Experts + shared Expert)
  -> residual add
```

层 0–2 是 dense MLP；层 3–77 是 MoE。每个 MoE 层有 256 个 routed Experts、
Top-8 和 1 个 shared Expert。一个 routed Expert Block 是该 `(layer, expert)` 的
完整 CUDA 执行单元，而不是单个 tensor；官方 FP8 中每块精确为 37,757,952 bytes。

## Attention 与持久会话状态

模型不是普通全量 KV attention。每层使用 MLA 压缩状态：

- hidden size：6,144；attention heads：64；
- Q LoRA rank：2,048；KV LoRA rank：512；
- Q/K no-PE：192，RoPE：64，value：256；
- RoPE 必须使用该实现定义的 interleaved 语义；
- attention softmax 使用 FP32，再转换回 query dtype。

DSA indexer 使用 32 heads × 128 维，从历史 token 中选 Top-2048。21 个 `full`
层运行 indexer；其余 57 个 `shared` 层复用前一个 full 层的 top-k 选择，不能把
`shared` 误解为没有 sparse-attention 状态。

首个 correctness 模式按 BF16 保存压缩 MLA 与 indexer key。每个 position：

```text
MLA cache       = 78 * (512 + 64) * 2 = 89,856 bytes
Indexer cache   = 21 * 128 * 2        =  5,376 bytes
Total                                    95,232 bytes
```

因此 128 positions 是 12,189,696 bytes；1,048,576 positions 是
99,857,989,632 bytes。1M 是必须可表达、可检查的模型能力，不是首个单节点验收时
立即分配的默认值。它与 Resident Core、Expert Arena 同时常驻会逼近/超过一台
128GB Spark 的安全预算，后续必须通过分布、压缩或分层会话状态解决。

## Router 是 authoritative control plane

Router 不允许被近似模型替代：

1. hidden state 与 Router weight 均转 FP32 做 linear；
2. 对 logits 做 sigmoid；
3. `noaux_tc` correction bias 只影响 Expert 选择，不改变被选 Expert 的原始 gate；
4. Top-8 gate 归一化后乘 `routed_scaling_factor=2.5`；
5. routed Expert 输出按 gate 加权，再与 shared Expert 输出相加。

FP8 与 BF16 仓库的主 Router 内容 SHA-256 都是
`7e25310a60f752585d83287f136e30eddb80a5c928a4863a69838734dfb73c27`。
这证明两者共享 Router 权重内容，不能证明不同精度 backbone 会产生相同 hidden
state、route 或 token。

## Exact EVM 切分

```text
Resident Core
  embedding + attention/indexer + norms + dense MLP
  + FP32 Router + shared Experts + final norm/head
                         |
                         v
                 exact Top-8 Expert Keys
                         |
                   Expert Page Table
                    /             \
                  HIT             MISS
                   |          Expert Fault
                   |       positional read only
                   \             /
                    Expert Arena
                         |
                 declared CUDA Plugin
```

FP8 主模型的字节账本：

| 分区 | Bytes |
|---|---:|
| Routed Experts | 724,952,678,400 |
| Shared Experts | 2,831,846,400 |
| Routers | 236,006,400 |
| 其他 Resident Main | 17,563,976,256 |
| Resident Main 合计 | 20,631,829,056 |
| 排除的 MTP | 10,032,632,960 |

离线 Compiler Adapter 可以识别 `glm_moe_dsa` tensor 语义并生成通用 v1
descriptors；在线 Runtime 只能看到 operation、view、dtype、Kernel ID、Expert Key
与生命周期。任何 `glm`、78、256、6,144 或 tensor-name 分支出现在 generic Runtime
里，都属于架构失败。

## 逐算子参考清单

[operation inventory](../../reports/glm53-753b-operation-inventory.json) 将主图拆为
22 个 operation family，并为每个 family 固定 v1 Kernel ID、逻辑节点数、单 token
调用数、operand 顺序/shape/layout、输入输出 dtype、累加策略、状态变更和 workspace
owner。所有 shape 和计数都从图谱推导，不在通用 Runtime 中硬编码 GLM 数值。

其来源不是人工猜测：

- 27 个 reference callable 已解析到 19 个容器内源码文件，并逐哈希对上 reference
  image binding；
- GB10 实测 DeepGEMM contiguous alignment 为 128×128，单 token Top-8 会形成 512
  个 padded rows，对应 12,582,912 bytes 的同时 MoE workspace 请求；
- sparse indexer 的显式 workspace 是 1,048,576 bytes；FlashInfer sparse MLA 的
  process-global buffer 是 413,138,944 bytes；
- cache record 宽度 656/132 bytes 和 64-position tile 来自完整执行收据，而不是写死
  在 inventory generator 中。

这些 Kernel ID 当前都是 `declared-not-implemented`。清单闭合的是 reference
语义边界，不等于 Mirage CUDA Plugin 已经完成。

## Source 到 CUDA operand 的边界

三类代表层已各自在两个干净容器中完成相同的加载和 finalization：layer 0
（dense + full indexer）、layer 3（MoE + shared indexer）、layer 6（MoE + full
indexer）。[load-transform inventory](../../reports/glm53-753b-load-transform-inventory.json)
逐一闭合了 source tensor、初始 parameter 与最终 CUDA parameter，覆盖：

- gate/up、Q/KA 和 256 个 routed Expert 的 axis packing；
- full indexer 的 FP8 `wk` 解量化并与 BF16 `weights_proj` 合并；
- FP32 block-scale grid 到 DeepGEMM E8M0 `int32` operand 的离线 repack；
- 从 `kv_b_proj` 派生的 BF16 `W_UK_T` 与 `W_UV` MLA operand。

官方 source 中每个 routed Expert 是 37,757,952 bytes；最终 DeepGEMM operand
是 38,043,648 bytes，多出的 285,696 bytes 来自 scale layout。19,200 个 block
对应 CUDA-ready Expert Store 730,438,041,600 bytes，比 checkpoint routed
payload 多 5,485,363,200 bytes。因此 Build 不能把 safetensors slice 当最终 block，
Expert Fault 也不得现场 stack/repack；这些变换必须离线产出并绑定 Plugin ABI。

## 尚未关闭的风险

- reference operand、accumulator 和 workspace 的描述符边界已闭合，但这仍是结构
  证据；最终 Plugin 还须以逐算子数值结果证明等价。
- 两轮 layer-streamed 官方 FP8 reference 已闭合语义可复现性；尚未覆盖多 token
  decode、公共 prompt 或最终 Mirage Plugin 的数值等价。
- FP8 source→CUDA 变换种类和尺寸已经冻结；完整 Build 尚未真正产出和逐块校验
  730,438,041,600-byte CUDA-ready Expert Store。
- BF16 必须选择自己的 dtype-compatible Plugin，并对 BF16 官方参考验收；它不要求
  与 FP8 输出逐 token 相等。

M2 的静态图、完整参考复现和 load-layout binding 已闭合。下一验收点是 M3 的 v1
合同差距审计与扩展，然后才能进入完整 753B FP8 Build。
