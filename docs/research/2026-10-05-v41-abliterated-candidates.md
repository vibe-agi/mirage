# DeepSeek V4.1 Flash 消融候选核查

截至 2026-10-05，优先验证用户指定的 [s-zaizen/DeepSeek-V4.1-Flash-Abliterated](https://huggingface.co/s-zaizen/DeepSeek-V4.1-Flash-Abliterated)，固定提交 `23da584e06e57ec43c896d286b44b822c9bb0ad6`。这个排序依据格式匹配和发布来源；尚未用候选权重跑能力或速度评测。

| 候选 | 已核到的区别 | 选择 |
| --- | --- | --- |
| [s-zaizen/Abliterated](https://huggingface.co/s-zaizen/DeepSeek-V4.1-Flash-Abliterated) | 原生 FP8/MXFP4；模型卡说明用 Heretic 改动注意力输出投影 | 第一候选 |
| [mIn-MAXsystem-Htz/Abliterated](https://huggingface.co/mIn-MAXsystem-Htz/DeepSeek-V4.1-Flash-Abliterated) | README 相同、48 个分片大小及服务器 ETag 全部相同，并署名 s-zaizen | 很可能为转载，避免重复获取 |
| [dealignai/UNCENSORED-FP8](https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-UNCENSORED-FP8) | 另一套消融；作者报告 MMLU 从 86.96% 降至 82.74% | 保留对照，未独立复测 |
| [securepeak/Abliterated](https://huggingface.co/securepeak/DeepSeek-V4.1-Flash-Abliterated) | expert_dtype 配置从官方 fp4 改为 fp8 | 不作为现有双 Spark 引擎直接替换的首选 |

同一仓库的 48 个 safetensors 分片共同组成一份模型。s-zaizen 与 mIn 各 48 个实际分片头均已通过固定提交的 HTTP206 Range 读取检查：96,085 个张量，名称、形状、dtype、分片映射与官方一致，权重文件总计 510,296,708,312 字节（475.25 GiB）。配置和完整索引也与官方一致，没有发现裁层、少专家或额外量化的结构变化。只读了分片头，尚未读取完整张量载荷；ETag 相同不是已完成本地全文件校验。

s-zaizen 的 tokenizer.json 已完整读取（6,367,257 字节），SHA256 `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b` 与重新读取的线上 tokenizer 完全相同。tokenizer_config 的 model_max_length 是 1,048,576。固定版本最初返回403，附加 download/cache-busting 查询后成功，失败与成功回执都保留。

[s-zaizen 模型卡](https://hf-mirror.com/s-zaizen/DeepSeek-V4.1-Flash-Abliterated/resolve/23da584e06e57ec43c896d286b44b822c9bb0ad6/README.md)报告 100 条样本的拒答关键词指标从97降为24。这个结果不能证明代码、工具调用、推理或长上下文能力无损；该页未提供这些能力的对照。完整结构和 tokenizer 匹配也不能代替权重转换及实机测试。

原始回执在控制机 `/home/developer/.cache/mirage-ops/v41-business-ready-20261005/model-research/`：`s-zaizen-assessment.json`、`s-zaizen-min-headers-receipt.json`、`s-zaizen-tokenizer-verification.json`；`research-manifest.json`记录文件哈希。当前未下载候选的张量载荷，也未替换在用官方模型。后续资格判断继续分别记录业务功能、性能和用户暂缓的长时间稳定性，不能互相冒充。
