# drowzeys 补丁候选核查

2026-10-05。用户指定的 [drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed](https://huggingface.co/drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed) 确实按补丁发布，固定提交 `87bb9850e6f49fd20ad9c8516b7817215cbbf5fc`，不是另一份完整检查点，也未描述为需在运行时加载的 LoRA adapter。

| 文件 | HF 固定版本 API 文件大小 | 适用基础包（作者说明） |
| --- | ---: | --- |
| `wo_b_l10_35.safetensors` | 1,091,589,280 字节，约 1.09 GB / 1.02 GiB | 官方原生 FP8/MXFP4；当前 Mirage 应评估这一份 |
| `mia_exl3_wo_b_l10_35.safetensors` | 682,275,992 字节，约 682 MB / 651 MiB | Mia EXL3 2.9bpw；不适用于当前原生包 |

[公开模型卡](https://hf-mirror.com/drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed/resolve/87bb9850e6f49fd20ad9c8516b7817215cbbf5fc/README.md)说明改动第10–35层 `attn.wo_b`，其余专家、Engram、MTP、视觉及首尾锚定层使用基础包。卡中把它称为通用消融；没有提供额外网络安全能力训练的证据，名称和标签不能代替能力评测。

本地保存的官方分片头确认，这26层对应52个权重/scale张量，FP8权重形状[5120,8192]，scale形状[160,256]；总载荷1,091,584,000字节，比发布的原生补丁文件少5280字节。这与“这些完整矩阵加safetensors文件头”的解释一致，最初仅为大小推断；20:01 SGT 已使用授权访问读取实际文件头，52个张量的键名、dtype、形状、连续偏移及总字节均与预期一致。尚未读取张量载荷。当前代码的打包路径按列切分 `wo_b` 和scale到两台机器（`runtime/experiments/deepseek_v41/layer0_ffn/build_package.py:260`）；底层确实使用该FP8投影。不能把下载文件直接放进现有服务目录就宣称接入完成，原生安装脚本已只读审查，后续仍需完成转换/打包与模型身份校验。

作者列出的拒答32条与网络安全22条结果来自TR3-Hybrid四Spark与Mia EXL3双Spark；不是当前原生Mirage双Spark的实测，也不是代码、工具调用或1M能力保持的对照。消融后输出本来会改变：算术一致性应比对使用同一补丁权重的参考实现，再与原版做业务能力回归。

仓库为 gated auto。用户确认已获准访问；已定位现有交互式 shell 的 HF_TOKEN，在内存中通过用户指定镜像完成授权读取，未将凭据写入回执或日志。先前403/官方域名不可达的失败记录均保留；ABLIT_META、安装说明、两个安装脚本与原生补丁文件头现已取得。未提交账号协议、未下载张量载荷、未运行发布者脚本。原生文件的HF LFS预期SHA256为 `5a777976d86d03b681fde951c08908bc49e3b243007e8cfed3c1934bcb07a2c5`，需在完整下载后本地校验；服务器Xet/ETag是另一个标识，不能误作LFS SHA256。

推荐将其列为优先评估的“小下载量补丁”路线，s-zaizen保留为已完成结构/tokenizer核查的完整检查点备选。原生补丁下载量约为s-zaizen完整分片的1/467；落地额外磁盘量取决于转换/打包方式，不能只按1.09GB计算。当前官方1M服务继续使用原权重。

回执：控制机 `/home/developer/.cache/mirage-ops/v41-business-ready-20261005/model-research/` 下 `drowzeys-api-receipt.json`、`drowzeys-metadata-receipt.json`、`drowzeys-tree-receipt.json`、`drowzeys-assessment.json`。读取了公开元数据与README，没有绕过访问门槛。

原生安装脚本审查：它新建/复用目标目录，替换52个张量，未变分片优先硬链接，改动分片则全部重写。对应官方26个原始分片合计 192,177,670,096 字节（178.98 GiB），因此照原脚本创建第二份HF布局可能新增约这个量级的存储，不能只预留1.09GB。脚本只检查一个样本权重的shape/dtype，也允许目标目录已存在；若采用，应使用全新隔离目录，并补充已完成的全部52项结构检查、完整载荷哈希与基础权重身份检查。Mirage可进一步评估只重打包对应投影的路径，但尚未实现或验证。

新增回执：`drowzeys-authenticated-mirror-metadata-receipt.json`、`drowzeys-native-header-receipt.json`。文件头实际5272字节，连同8字节长度前缀共5280字节；模型载荷仍未下载。

## 完整原生补丁下载与完整性验证

后续两个维护窗口均结束、官方1M服务恢复后，原生文件已通过用户指定镜像完整下载到Head隔离目录：`/home/null/mirage-model-candidates/drowzeys-87bb9850/wo_b_l10_35.safetensors`。下载约65.118秒，精确大小1,091,589,280字节；本地完整SHA256与HF LFS预期值一致：`5a777976d86d03b681fde951c08908bc49e3b243007e8cfed3c1934bcb07a2c5`。实际文件头SHA、52个张量名称/dtype/shape、连续偏移及载荷边界再次核对通过。

因此，前文“尚未下载”是较早的检查点；当前已取得完整、哈希匹配的原生补丁。凭据只通过受保护SSH标准输入在内存中使用，重定向到非HF/镜像域名时移除Authorization；没有执行发布者脚本或改写线上权重。只下载适用于官方原生包的文件，没有下载MiaEXL3版本或475GiB备选整包。

这证明文件完整性和存储布局；TP2转换、参考数值核对、工具调用/代码业务回归和性能检查仍未完成，尚未形成可部署的替代模型。后续优先研究只重新打包wo_b投影的隔离方案，并验证其余权重引用保持不变。

完整回执：[download-receipt.json](/home/developer/.cache/mirage-ops/v41-business-ready-20261005/model-research/download-native-overlay/download-receipt.json)。下载脚本、进度和此前状态保留于同目录，`runtime_tested=false`、`quality_tested=false`。
