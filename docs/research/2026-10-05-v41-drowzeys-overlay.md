# drowzeys 补丁候选核查

2026-10-05。用户指定的 [drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed](https://huggingface.co/drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed) 确实按补丁发布，固定提交 `87bb9850e6f49fd20ad9c8516b7817215cbbf5fc`，不是另一份完整检查点，也未描述为需在运行时加载的 LoRA adapter。

| 文件 | HF 固定版本 API 文件大小 | 适用基础包（作者说明） |
| --- | ---: | --- |
| `wo_b_l10_35.safetensors` | 1,091,589,280 字节，约 1.09 GB / 1.02 GiB | 官方原生 FP8/MXFP4；当前 Mirage 应评估这一份 |
| `mia_exl3_wo_b_l10_35.safetensors` | 682,275,992 字节，约 682 MB / 651 MiB | Mia EXL3 2.9bpw；不适用于当前原生包 |

[公开模型卡](https://hf-mirror.com/drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed/resolve/87bb9850e6f49fd20ad9c8516b7817215cbbf5fc/README.md)说明改动第10–35层 `attn.wo_b`，其余专家、Engram、MTP、视觉及首尾锚定层使用基础包。卡中把它称为通用消融；没有提供额外网络安全能力训练的证据，名称和标签不能代替能力评测。

本地保存的官方分片头确认，这26层对应52个权重/scale张量，FP8权重形状[5120,8192]，scale形状[160,256]；总载荷1,091,584,000字节，比发布的原生补丁文件少5280字节。这与“这些完整矩阵加safetensors文件头”的解释一致，但只是大小与架构一致性的推断，尚未读取补丁头或载荷。当前代码的打包路径按列切分 `wo_b` 和scale到两台机器（`runtime/experiments/deepseek_v41/layer0_ffn/build_package.py:260`）；底层确实使用该FP8投影。不能把下载文件直接放进现有服务目录就宣称接入完成，仍需审查安装脚本、转换/打包与模型身份校验。

作者列出的拒答32条与网络安全22条结果来自TR3-Hybrid四Spark与Mia EXL3双Spark；不是当前原生Mirage双Spark的实测，也不是代码、工具调用或1M能力保持的对照。消融后输出本来会改变：算术一致性应比对使用同一补丁权重的参考实现，再与原版做业务能力回归。

仓库为需要账号申请的 gated auto 模式。README、公开API、文件列表可读取；ABLIT_META、安装说明和两个安装脚本实际返回403。未提交任何协议/账号信息，未下载张量载荷或运行发布者脚本。补丁实际键名、dtype、SHA、修改范围及安装器仍待有权限后验证。

推荐将其列为优先评估的“小下载量补丁”路线，s-zaizen保留为已完成结构/tokenizer核查的完整检查点备选。原生补丁下载量约为s-zaizen完整分片的1/467；落地额外磁盘量取决于转换/打包方式，不能只按1.09GB计算。当前官方1M服务继续使用原权重。

回执：控制机 `/home/developer/.cache/mirage-ops/v41-business-ready-20261005/model-research/` 下 `drowzeys-api-receipt.json`、`drowzeys-metadata-receipt.json`、`drowzeys-tree-receipt.json`、`drowzeys-assessment.json`。读取了公开元数据与README，没有绕过访问门槛。
