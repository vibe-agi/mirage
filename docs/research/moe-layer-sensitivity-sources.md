# MoE 层级敏感性：LExI 与 HookMoE 一手证据

核查：2026-09-19。仅核查两篇原论文；不运行模型。结论：**存在模型、任务与扰动方式相关的层级差异，但这两篇论文都没有给出 GLM-5.3 753B 的层重要性排序，更不能指定它的“最重要一层”。**

## 论文实际测了什么

- **LExI：层局部扰动代理，不是最终任务的重要性证明。** 对各层输入合成高斯随机张量，减少 top-k 后测量相对原输出的 Frobenius 范数差，再以各层差值之和搜索专家预算分配。无需真实校准集、微调或重训，但需要一次前向 profiling，不是仅看配置或权重范数即可得出排名。测试对象是 Mixtral-8x7B-Instruct、Qwen1.5-MoE-A2.7B-Chat、OLMoE-1B-7B-0924-Instruct、MiniCPM-MoE-8x2B、DeepSeek-V2-Lite-Chat、DeepSeekVL2-Tiny。[LExI §3–4、§7](https://arxiv.org/html/2509.02753v1)
- **LExI：不同模型并无统一深度规律。** Fig.3 图注称 Mixtral 前层比后层对 top-k 扰动更不敏感；正文称 Qwen1.5 早层更敏感。须注意正文同时将 Mixtral 的较低 loss 写成较高敏感性，与其指标定义和图注冲突；不能据此给出精确层排名，也不应把其他模型趋势移植给 GLM。[LExI §4、Fig.3](https://arxiv.org/html/2509.02753v1#S4)
- **HookMoE：后层可减少专家的直接深度扫描来自 Mixtral-8x7B。** §3.2 将连续层段的 top-2 改为 top-1，以最终通用任务平均分衡量影响；作者报告仅改第 16–31 层时性能下降约 1.1%。§4.3 的 TLNLE 实验也明确基于该模型。它说明这个设置下后半段较能容忍减少专家，不等于后层无用，更不是逐层因果重要性全排序。[HookMoE §3.2、§4.3](https://aclanthology.org/2025.emnlp-main.1610.pdf)
- **HookMoE：补偿结果包含额外训练。** 完整方法冻结原模型，只训练新增 Hook；使用 C4 或 MATH 的 512 条校准样本，数据域会影响收益。补偿实验覆盖 Mixtral-8x7B/8x22B、Qwen1.5-MoE-A2.7B、DeepSeek-V2-Lite；作者明确未测试超过 141B 的模型。因此不能把补偿效果称为无训练、无损或对 753B 已验证。[HookMoE §4.1–4.2、Limitations](https://aclanthology.org/2025.emnlp-main.1610.pdf)

## 可推导的边界（本次分析，非论文实测结论）

LExI 的局部随机输入扰动，与 HookMoE 的层段删减后最终任务分数，衡量的不是同一个量；即使同为 Mixtral，表面相反也不足以认定其中一个给出了通用规律。局部输出变化小，不保证后续路由、最终 token 或所有任务不变；层段实验也不能自动拆成各层独立贡献。两文均未提供跨层同编号专家的语义对应证明。[依据：LExI 算法 1–2](https://arxiv.org/html/2509.02753v1#S4)、[HookMoE §3.2](https://aclanthology.org/2025.emnlp-main.1610.pdf)

对 GLM-5.3 753B，这些工作只能提供待验证的研究方法：须先定义“重要”指何种任务、输入分布与扰动，再做目标模型测量；在此之前，“前层/中层/后层最重要”都只是猜测。减少 top-k 或加入 Hook 会改变模型函数，不能作为 exact 执行模式安全跳过某层/专家的依据。
