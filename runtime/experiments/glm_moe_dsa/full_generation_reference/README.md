# F6：完整官方模型的离线连续生成参考

仅供 Main 统一调度的离线诊断，不被 Mirage 在线 Runtime 导入。唯一 Target 是官方 `zai-org/GLM-5.3`，revision `187fb9fff6319062325ff825627ef6db084d9bc6`，完整 78 层 FP8 checkpoint。旧 `full_model_reference.py`、`sequence_reference.py`、冻结 65-token 参考及其 profile 均未修改。

## 最小入口

在已冻结的参考容器中，由 Main 设置独立进程的硬超时并提供新的、独占的输出目录：

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/source/src:/source/runtime/experiments/glm_moe_dsa \
python3 -m full_generation_reference.capture \
  --source /hf/models--zai-org--GLM-5.3/snapshots/187fb9fff6319062325ff825627ef6db084d9bc6 \
  --image-binding /image-binding.json --vllm-source /vllm-source \
  --deepgemm-source /deepgemm-source --flashinfer-source /flashinfer-source \
  --graph /input/model-graph.json --input-json /input/prompt16-request.json \
  --input-sha256 8ce8dd8e6d34831a01b4380b6be3739787200b840130e45f99accbe3d7cbd32b \
  --output /work/full-generation-fresh --watchdog-seconds 86400
```

`--watchdog-seconds` 只在操作边界检查，不能中断阻塞的 CUDA/编译/文件调用；上例 86400 是显式实验预算示例，不是完成时长承诺。外层进程 watchdog 仍必须由 Main 设置。输入只接受 `prompt_ids/eos_ids/max_new_tokens/max_positions` 四字段、真实整数 ID、无重复 EOS、`max_positions=128`，且 `P+N-1≤128`。上例实际输入由已冻结的 `reports/glm53-753b-full-target-bringup/prompt16-request.json` 提供；其最多执行 19 次完整前向。Graph、config、index、tokenizer、image binding 都有固定身份准入。

## 执行与记录范围

- `capture.generate` 控制真实 greedy 反馈。Prompt 中间位置的 greedy/EOS 不反馈、不提前终止；最终 Prompt 的 greedy 才计为生成 token，后续 EOS 保留并停止。
- `native.run` 每 token 逐层调用原 `_loaded_layer`，每层权重用完卸载；不是把全部权重常驻。Tail 权重只加载一次。原 `_allocate_caches` 分配每层原生 KV；下一 token 将同一实际 storage 重绑到新加载的上游模块，检查 layout、pointer 和历史字节。Shared indexer 消费本 token 的实际前驱 TopK buffer。
- 保存每层 PRE hidden/residual（第一层 residual 为 `None` 时显式记录）、hidden/residual、完整原生 cache、TopK、75 个 Router 的实际 IDs；保存末尾 norm/residual、全部 BF16 logits 和 I64 greedy。每份 raw 带 dtype、shape、element stride、长度及 SHA。观察只调用原上游数学，不移植或重写 CUDA 计算。
- 保持冻结 BF16/highest-FP32/TF32-off/允许 BF16 reduction/TP1/PP1/eager/PDL-off profile。BLAS 准入绑定旧 `b614…` / `ffb41…` 两对实际观察：cuBLAS 32 MiB、cuBLASLt 1 MiB、六项 override ENV 均缺省。它们不是算法 workspace 需求；这里只拒绝不同值，不修改设置。实际 head provider/调用源、映射库、公共 cuBLAS 日志和真实 compiler wrapper 调用另行记录。
- 模型源允许 HF snapshot→blob symlink：保留实际 regular FD、header/metadata SHA 与 identity，逐 token 重验映射和 FD。原生 loader 仍按路径重新打开；源必须是 Main 单写者、不可变实验目录，**不声称抵御并发恶意替换，也不声称 header SHA 等于完整 checkpoint payload 审计**。控制文件、输出与 raw reader 拒绝 symlink/traversal，继承共享 reader 的实际 FD 普通文件检查。

原实现和许可证直接复用旧 offline helpers：上游 vLLM/DeepGEMM/FlashInfer 的 pinned revision、源码/hash、许可证清单由既有 `source_files`/compiler provenance helper 核验并保存。没有在本目录复制第三方 CUDA 数学。完整 producer/source snapshot 的执行前绑定仍由 Main 负责。

## 完整 token 边界恢复

原命令可增加 `--resume-from OLD_DIRECTORY` 和 `--resume-progress-sha256 EXPLICIT_SHA256`，两项必须同时提供；`--output` 永远是新的实验目录。SHA 必须由 Main 显式核定，不能从待恢复文件自行取值后当作可信输入。只接受带本实现新 v1 恢复合同、至少完成一个 token 且尚未结束生成的 progress；旧 `resume_supported=false` 产物、单层 carry、EOS/输出数已结束或不连续的状态一律拒绝。

恢复前认证输入/Target/graph、实际 profile、当前实现 source map、每个已完成位置的 receipt 和全部 typed raw，最后取出全部 78 层完整 KV/layout。旧目录保持不变；已认证的 `positions/` 和按 SHA 命名的 `history/` 来源记录复制到新目录，连续多次恢复也保持相对路径闭合。读取针对实际 regular FD，拒绝缺失、篡改、非法 descriptor、symlink/FIFO；输出 namespace 也不允许 symlink 重定向。raw 与子目录先持久化，position receipt 随后写入，progress 最后发布；恢复过程中失败的局部副本没有可恢复 progress。

新进程重新经过实际 profile/BLAS/source 准入，使用新的编译缓存，不复用旧进程未认证的二进制缓存。第一次继续计算各层时，由原 `_allocate_caches` 创建 storage，逐项核对原生 shape/stride/dtype/footprint 与记录，再复制认证 bytes、同步并 readback SHA，最后沿用 `reattach_caches`。后续 token 不重新分配或清空历史 cache；尚未消费的 Prompt ID 或上一 greedy 是下一输入，已完成前缀不重放。仍保留 96 GiB counter/load 门，以及至少 16 GiB **且** 15% 的磁盘余量门与外层硬 watchdog 要求。

恢复文件认证只证明字节/控制历史一致，不证明历史 GPU 真正执行过；来源认证仍依赖 Main 核定的 progress SHA、不可变 snapshot 和真实进程证据。

## 明确未完成

当前仅交付实现与 host-only 测试，未执行任何新的 CUDA 参考。`receipt.json` 最后发布也只标 `diagnostic-unqualified`；数值接受、Mirage native qualification、双 fresh、完整 96 GiB 证明及 `complete_C4` 全为 false。

恢复入口及 host 文件/控制测试已实现；尚未执行真机中断/恢复、恢复与 fresh 的数值对照或双 fresh 全目标验证。失败保留原始产物及 `failure.json`，不发布成功 receipt。未来的双 fresh、完整编译 provenance/公共 BLAS 日志复核、实际 profile/内存资格与 Mirage 对比都必须由 Main 单独验收。生成结束后的 progress 不再允许恢复；它不是绕过尾部编译/来源资格检查的入口。

主机测试（真实文件/显式外部 literal forward 与 cache-spec fixture，不是 GPU 证据）：

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=runtime/experiments/glm_moe_dsa \
python3 -m unittest full_generation_reference.test_capture full_generation_reference.test_resume -v
```
