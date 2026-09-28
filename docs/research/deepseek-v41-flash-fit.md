# DeepSeek-V4.1-Flash：双 DGX Spark / Mirage 适配判断

后续状态：用户已选定本 Target，GLM 已退役；本笔记以下内容保留为切换前的
研究快照。如今已执行完整 header 审计与 bounded 样本获取，见
[实际证据](../../reports/deepseek-v41-flash-admission-20260919/README.md)；
当前执行以[新计划](../plans/deepseek-v41-flash-bringup.md)为准。

2026-09-19。一手公开资料研究；只新增本笔记。未执行 SSH、GPU、权重下载、
运行时改动或配置变更。外部 `main` 内容按访问日期记录，不视为永久固定版本。

## 结论

**作为下一种外存推理架构，值得优先评估；作为当前 Mirage 的即插即用替代，不能成立。**
其吸引力是更少的逐 token routed-expert 权重、可提前精确寻址的 Engram、
以及较小的全局 KV；并非“552B 比 753B 小，所以两台机器能装下”。
下面分别标注官方事实、配置推导和未验证项，不承诺能运行或速度。

## 先确认完整架构，不能只确认模型名

官方介绍的 552B 是 backbone，另有 196B Engram；HF 页面显示 763B 总参数。
模型采用 20 层 causal encoder + 20 层 decoder，声称 prefill/decode 激活量
分别为 8B/16B；还有视觉编码器和 DSpark。模型卡的 FP8 标签不是所有 tensor
都以一字节保存的保证。[官方模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

| 合同 | DeepSeek-V4.1-Flash | GLM-5.3 |
| --- | --- | --- |
| Backbone | 40 层，H=5120，I=2304 | 78 层，H=6144，I=2048；前 3 层 dense |
| Routed experts | 每层 384，Top-6；另有 1 shared | 每个 MoE 层 256，Top-8；另有 1 shared |
| 权重格式 | dense FP8；routed experts FP4 | FP8，128×128 weight blocks |
| Router | sqrt-softplus，route scale=1.5 | sigmoid，route scale=2.5 |
| Attention | CSA2：4 个 KV source、8 个 index source；128-token SWA | `glm_moe_dsa`，MLA/DSA；index top-k=2048 |
| 额外状态 | Engram、4 路 mHC residual、共享 KV/index/candidates | 不可把现有 GLM cache/残差合同当成 V4.1 合同 |

数值来自 [DeepSeek inference config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/config.json)
和 [GLM-5.3 config](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)。
最后一格是适配判断，不是对 Mirage 现有实现的全面审计。

## Engram：确实可以早于对应 layer 确定地址

**官方代码事实：** `NgramHashState.forward` 只需要 token IDs、已知历史、
token normalization、layer-specific hash 常量和 image mask，不依赖 hidden
states；一次返回全部 Engram 层的 hash IDs。图像片段会截断 n-gram 历史。
[engram.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/engram.py)

`Transformer.forward` 在层循环前计算 hashes；`ParallelEngramEmbedding`
按行读取 FP8 值和 scales。随后 Engram 的门控仍依赖 hidden stream。
相比之下，MoE `Gate.forward` 必须先接收当前 hidden `x`，再计算 Top-K。
因此 Engram 的精确 row prefetch 不等于 MoE 路由预测。
[model.py：Engram、Gate、Transformer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py)

**官方报告事实：** 作者明确采用 host-memory RDMA prefetch，第一组 Engram
与第一个 Transformer block 的计算重叠。**推断：** 适合增加独立的按行读取
路径；不能直接当大块 Expert Page 使用，也不能据此保证 SSD 延迟被隐藏。
第一组位于 layer 1，当前 token 只有约一个 block 的提前量；未来生成 token
未采样前仍未知。[报告 §2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2)

## KV 与 prefill：不要把论文效果直接记到 reference 账上

**官方报告事实：** 主 KV 用 E2M1 + 每 16 channels 一个 E4M3 scale，attention
前解量化；不是必须原生执行该 FP4 格式的矩阵乘。Indexer 使用 MXFP4。
报告给出 890 B/token 全局 KV，但这不是全部运行时内存。
[报告 §2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4)

**数值合同警告：** CED 的 near-half-prefill 优势结合了 decoder SWA bounded
replay：只重放最后 128 tokens。作者明确承认该状态不等价于完整 decoder
forward，只报告质量影响很小。因此，若 Mirage 要求相对完整 forward 的
exactness，不能把这项收益当成免费的等价优化；须先选定参考执行合同。
[报告 §3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)

**Reference 代码事实：** `Transformer.forward` 仍遍历所有层；KV buffers
使用默认浮点 dtype，量化调用传入 `inplace=True`。该路径将量化后的值解量化
写回，不能据此宣称缓存已经按 packed FP4 保存。
[model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py)，
[kernel.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/kernel.py)。
发布的生成程序设置默认 BF16。[generate.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/generate.py)

官方称其为易读 reference 而非生产引擎：生成循环是普通 autoregressive，
DSpark 只有 forward 路径；附带 self-test 检查 shape/kernel 接线，不检查数值。
[inference README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/README.md)

## GB10：Blackwell 名称不足以证明 kernel 可用

GB10 的 compute capability 是 12.1；NVIDIA 说明架构专用 `sm_100a` /
`compute_100a` 代码不具备一般前后兼容性。
[GPU 清单](https://developer.nvidia.com/cuda/gpus)，
[Blackwell compatibility guide](https://docs.nvidia.com/cuda/archive/12.9.0/blackwell-compatibility-guide/index.html)

DeepGEMM README 声明支持 SM90/SM100，并未声明 SM121。
[DeepGEMM requirements](https://github.com/deepseek-ai/DeepGEMM#requirements)
但官方最小 reference 使用 TileLang，不能把 DeepGEMM 的限制直接推成
“V4.1 在 Spark 上不可能运行”。它固定 `tilelang==0.1.8`、`torch>=2.10.0`；
FP4 expert GEMM 会先将 FP4 转为 FP8 再做 FP8 GEMM，不能宣称已享有原生
FP4 Tensor Core 吞吐。
[requirements](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/requirements.txt)，
[kernel.py：fp4_gemm_kernel](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/kernel.py)

当前 TileLang 已有 SM120 路径，但后续 release 的支持不证明上述固定版本和
全部模型 kernels 在 SM121/AArch64 正确可用。
[TileLang release notes](https://github.com/tile-ai/tilelang/releases/tag/v0.1.13)
**未验证：** 编译、数值、共享内存限制、完整 attention/mHC/FP4 kernel 覆盖、
双机通信及端到端性能。

官方 vLLM recipe 目前要求 nightly，验证矩阵列出 H100/H200/B200/GB200/
GB300/B300/MI350X，未列 Spark；SGLang 也要求 preview。故 HF 自动生成的
`pip install` 示例不是适用性证据。
[vLLM recipe](https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml)，
[SGLang cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx)

## 配置推导的逻辑字节预算，不是全量 header 审计

以下由主任务核对 config 和 reference layout 后推导；不计页面对齐、I/O
放大、cache hits、TP padding、复制、临时 buffers 或 shared/dense 权重。
GB 为十进制。基础来源同上 DeepSeek config、`Linear`、
`ParallelEngramEmbedding`；不是已测量 SSD reads。

| 项目 | 算式 | 逻辑字节 |
| --- | --- | ---: |
| 单个 routed expert | `3×5120×2304×(1/2+1/32)` | 18,800,640 B |
| Backbone routed expert 全库 | `40×384×18,800,640` | 288,777,830,400 B |
| 单 token 全 40 层 Top-6 routed 工作集 | `40×6×18,800,640` | 4,512,153,600 B |
| 两张 Engram 表，含每 32 值一个 scale | `(384006168+384016682)×(256+8)` | 202,758,032,400 B |
| 单 token 两层 Engram 逻辑 gather | `2×3×8×(256+8)` | 12,672 B |

**推断：** routed 库本身已超过双机标称 256 GB 总内存；Engram 约 202.8 GB
也不会因“CPU offload”自动消失。对统一内存机器，host placement 不等于
增加容量。真正的研究问题是分片、SSD row/expert demand paging 和缓存命中，
不能用“8B/16B activated”替代完整权重容量预算。

4.51 GB/token 说明其 routed logical working set 有吸引力，但尚不能推出
实际读盘量、首 token 延迟、tokens/s，或“两台 Spark 就够”。短上下文时，
更小 KV 也未必是主要收益。完整 header 分项审计仍未执行。

## Main 复核：容量、现有实现与下一步

访问时 HF 最新 revision 为 `dba1be0a40aa45a94ad051997016db3960a90277`，
文件树显示仓库约 **510 GB**；这是页面取整值，不是本次逐 shard 求和或
哈希验证结果。[文件树](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/dba1be0a40aa45a94ad051997016db3960a90277)，
[revision](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/commit/dba1be0a40aa45a94ad051997016db3960a90277)。

当前 GLM pinned inspection 的 indexed tensor bytes 为 **755,617,140,416 B**；
其主图有 75 个 routed 层，每层 Top-8。现有 CUDA-ready block 为
38,043,648 B，故一次完整 decode 的 routed 逻辑块量为
`75×8×38,043,648 = 22,826,188,800 B`。
[GLM 计划](../plans/glm53-753b-exact-mode.md)，
[最终物理布局](glm53-753b-full-model-graph.md)。
DeepSeek 的 4.512 GB 是 reference 压缩布局估算，GLM 的 22.826 GB 是已建
Package 块量；未来 DeepSeek native padding 尚未知。这支持约五倍 routed
工作集差异的方向判断，**不是五倍速度、五倍 SSD 流量降幅或公平实测结果**。

GLM 最近实验实际换入 **5.956548 GB/decode step**，已受 cache hits 影响；
不能将此实测 miss 流量与 DeepSeek 的全部选中权重 4.512 GB 当作同口径。
[实验报告](../../reports/glm53-753b-perfect-route-20260918/README.md)。

Main 检查 `src/mirage/adapters/`，当前为 GLM/Qwen 家族，未有 V4.1 Adapter。
GLM Plan 的 sigmoid Router、MLA/DSA、普通残差及 FP8 Expert 不能通过改模型
名称变成 V4.1 的 sqrt-softplus Router、CSA2、mHC、Engram 与 FP4 Expert。
[现有 GLM Plan](../../src/mirage/adapters/glm_moe_dsa_plan.py)。
可保持 Adapter → Package → Generic Runtime → Plugin 架构不变，但不能
假设当前全部接口与 Plugin 已覆盖这些新状态和算子。

建议仅先做 bounded 准入：SM121 上单 FP4 Expert 的 native 数值/带宽验证、
小型 Engram 精确寻址与行读取验证，再测代表性 CSA2/mHC 层；这些通过后
才决定全量下载和开发投入。尚未执行这些实验，也未更改现有 Target/Goal。
