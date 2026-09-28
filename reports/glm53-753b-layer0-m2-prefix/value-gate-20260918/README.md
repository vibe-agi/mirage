# 收益预筛：完整 dense layer0 的 M1×2 与真实 M2

2026-09-18。这次先测收益，不等待 O projection/FFN 的 Mirage C2 Plugin。
复用既有官方 layer0 和两份已冻结的2048-token prefix/cache；没有重算 prefix、
没有改数值profile、Package、公共ABI或在线Runtime。

## 结果

两次独立进程各做5次/shape warmup，随后3组、每组20次/shape交错采样。
下表为每个进程三个组中位数的中位数；单位ms，每份样本都处理同样两个token。

| Fresh进程 | 两次M1 GPU span | 真实M2 GPU span | 层内处理相同token数的比值 | M1×2 wall | M2 wall |
|---|---:|---:|---:|---:|---:|
| A | 4.74982 | 2.45507 | 1.93470× | 4.76026 | 2.46585 |
| B | 4.63637 | 2.39184 | 1.93841× | 4.64624 | 2.40180 |

六组GPU比值分别1.9259、1.9289、1.9354、1.9411、1.9395、1.9370，
每组M2的p95也低于对应M1×2。两进程绝对时间有约2.5%波动，保留各自样本，
不从不同进程挑最快值拼接。完整原始samples在 [A](a/receipt.json)、[B](b/receipt.json)。

**决策：完整 dense layer0 的批量摊销有实测支持，值得进入 routed 层成本预筛；
不是整模型加速1.94倍，也不是已经实现MTP。** layer0没有routed Experts，不能
把该比值乘78、套到75个routed层，或把两个验证token都算作最终接受token。
后续必须计入实际Expert union、读取、draft、接受/拒绝、KV提交回滚与缓存挤占。

## 测量与数值边界

- 同一layer实例和权重，固定输入358/2776、positions2048/2049，2112-position KV。
- M1×2使用认证旧receipt的`sequential_m1`，M2使用`batched_target`；不是两份M1
  当作M2 Oracle，不要求跨shape逐字节相同。
- 校准时，两个shape分别验证hidden/residual/WK/logits/MQA query/两行TopK/完整
  两份cache，全部对齐旧参考。计时阶段每个样本再验证两行hidden/residual、最后
  一行TopK、完整两份cache；M1第一行TopK会被第二步覆盖，不虚构逐样本保存了它。
- 每样本在计时前原地恢复输入、prefix cache、TopK并同步；计时内直接调用layer，
  不经过旧`_execute_observed`，没有捕获hook、显式clone或恢复。计时后才做拷回校验。
- canonical TopK排序仍在计时内，它属于冻结数学。Python dispatch和provider内部
  分配可能仍在区间内；这是离线provider成本，不是纯kernel总时间或Mirage Runtime。
- fresh编译发生在校准/warmup；每组前后DeepGEMM/Triton cache的size/mtime集合
  不变。不是在线无JIT/无分配资格验收，也不是新的cubin可复现性结论。
- A/B均exit0，stderr为空；stdout包含已知sparse-MLA无dense-prefill路径warning。
  两次peak allocated为2,405,697,536 B，peak reserved为4,068,474,880 B；容器限制
  96GiB、无swap额度。这不是全模型内存账、完整UMA证明或MTP增量内存。

## 来源与复核

- Head根：`/tmp/mirage-layer0-value-gate.tM2fKs`，独立`a`、`b`输出；两次无并发GPU实验。
- 镜像：`sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa`。
- runner：`runtime/experiments/glm_moe_dsa/target_batch_reference/value_probe.py`，
  SHA `853aa1ecb72ecf9a1c87774aa4601a3fc738a6ae17571eb0c407868025893bd3`。
- test SHA `44a025a1483db1e5b77cda19012aaee0c6fdb0e51d43857ef927a7a0ccd3a0ca`。
- A receipt SHA `1bac3237ea1474719430f5c1e2ffed7b09f7d74e2cd0f152625c9e483a0eb8cd`。
- B receipt SHA `49e26216713d142e57919881a36e0ad207b668578bad8bfcdbccf0336b84432b`。
- 旧 [参考receipt只读副本](reference-a.receipt.json) SHA
  `f953f7c495d77ae3eec98002762b504e6c78f00337f450459c7a21f1b97371d3`。

Main完整读两个新增文件和实际调用链，独立运行相关12项host测试；第二Reviewer
独立查计时边界、per-M参考、恢复与scope。Main逐角色核对新calibration到旧receipt，
重算全部样本median/p95、组间比值及输出hash一致性。旧helper和receipt未改动。
每样本在producer中严格验证，但receipt只保留每组最后的输出hash与通过标志，
并未存储全部逐样本raw。Main和Reviewer另用旧attention-measurement的完整TopK
raw认证到旧receipt，再验证末8192 B的hash为`13813812…52aa1b7`，与所有组相同。

复跑使用既有reference镜像及`measure-latent-bmm.sh`同样的只读源码/模型/vLLM/
reference-a/reference-b挂载，不设置trace preload；容器内必须`set -eu`。然后执行：

```sh
python3 -B /source/runtime/experiments/glm_moe_dsa/target_batch_reference/value_probe.py \
  --source /hf-model/snapshots/187fb9fff6319062325ff825627ef6db084d9bc6 \
  --vllm-source /vllm-source \
  --image-binding /source/reports/glm53-753b-vllm-reference-image.json \
  --reference-a /reference-a --reference-b /reference-b \
  --output /out/fresh-run --warmups 5 --samples 20
```

每次必须使用新的output目录，旧证据不覆盖。当前未运行layer3/6成本、未完成
Mirage layer0 `run(2)`、未增加端到端tok/s成绩，不勾选完整M4/M5/M6。
