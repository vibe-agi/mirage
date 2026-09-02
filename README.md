# Mirage

> Predictive CUDA Materialization Runtime for MoE models larger than memory.

Mirage 研究一个明确的问题：能否用低成本 Proxy 的路由轨迹，提前预测高精度
Target MoE 模型真正需要的参数工作集，从而让模型总权重大于物理内存时仍能
正确执行。

预测永远不是正确性来源。Target Router 是 ground truth；预测遗漏只能触发
demand load，不能改变 Target 的选择或输出。

## 当前已经解决什么

Mirage 目前不是一个“能运行超内存模型”的成品 Runtime；它先把最容易让整个
方向失效的假设变成可复现、可否证的实验：

- 严格配对 Proxy / Target 的 token-layer 路由事件；
- 从校准集学习 `P(Target Expert | Proxy Expert, layer)`；
- 在完全独立的评估集上扫描显存预算和物化粒度；
- 同时报告预算内召回率和不受预算影响的候选上限；
- 将映射绑定到模型 ID / hash，阻止误用到另一组权重；
- 直接导入 vLLM 返回的 `routed_experts` 捕获结果。

这给下一阶段 C++/CUDA materializer 一个明确入口：只有离线曲线达到 GO 条件，
才值得实现真实异步 I/O 和执行器。

## 当前阶段：V0 Trace Simulator

现在先验证最危险的假设，不写完整 Runtime：

```text
Calibration Proxy/Target traces        Evaluation Proxy/Target traces
                 │                                  │
                 ▼                                  │
      fit conditional execution map                 │
                 │                                  │
                 └──────────────┬───────────────────┘
                                ▼
                    budgeted working-set simulation
                                │
                                ▼
               Coverage / Working-Set + GO/NO-GO evidence
```

V0 同时计算三种 scope：

- `request`：整请求 Expert union，回答完整请求能否一次性 materialize；
- `layer`：每请求、每层的 union，回答逐层物化的容量下界；
- `window:N`：每 N 个 token 的预测窗口，回答渐进物化需要多大 ahead window。

必须同时看这三种曲线。长 Prompt 的 request union 往往会饱和到几乎全部
Experts；单看它会把“需要按 deadline 流水化”误判成整个项目不可行。

## 快速运行

需要 Python 3.9+。从源码安装；只有 vLLM response 导入器需要可选的 NumPy：

```bash
python3 -m pip install -e .
# 需要 import-vllm-response 时：python3 -m pip install -e ".[vllm]"
```

Simulator 本身只有 Python 标准库依赖。先从校准数据拟合映射：

```bash
PYTHONPATH=src python3 -m mirage fit-map \
  --proxy examples/calibration-proxy.jsonl \
  --target examples/calibration-target.jsonl \
  --manifest examples/manifest.json \
  --min-support 1 \
  --min-probability 0.05 \
  --max-targets-per-source 16 \
  --output reports/example.map.json
```

再在另一组请求上评估；不能把拟合数据重新当测试数据：

```bash
PYTHONPATH=src python3 -m mirage simulate \
  --proxy examples/proxy.jsonl \
  --target examples/target.jsonl \
  --manifest examples/manifest.json \
  --execution-map reports/example.map.json \
  --budgets 2KiB,4KiB,8KiB \
  --windows 1,4 \
  --output reports/example.json \
  --curve-csv reports/example.csv
```

运行测试：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

真实实验建议从 `100GiB,120GiB,140GiB,160GiB,180GiB,200GiB` 开始。
同时运行一次不带 `--execution-map` 的 identity baseline，避免 learned mapping
只增加候选数量、却没有改善相同预算下的召回率。

## 数据契约

Trace 使用 JSONL；一行代表一个 request/token/layer 路由事件。Target 的
`selected_expert_ids` 是权威路径，Proxy 的 `top_expert_ids` 是候选证据。
完整字段和校验规则见 [docs/trace-schema.md](docs/trace-schema.md)。
各指标的精确定义和 GO/NO-GO 阅读顺序见
[docs/metrics.md](docs/metrics.md)。其中 `full_path_coverage` 才对应
`P(W_actual ⊆ W_selected)`；不能只看微平均 `path_recall`。

vLLM 已启用 `--enable-return-routed-experts` 时，可以直接导入非流式响应：

```bash
PYTHONPATH=src python3 -m mirage import-vllm-response \
  --response response.json --request-id req-001 \
  --layers 3-44 --output target.jsonl
```

## 架构方向

- V0：Python trace、conditional mapping、simulator，先得到生死曲线；
- V1+ Runtime：C++20 + CUDA；
- Offline Build：MoE AOT execution compiler；
- Online Runtime：Predict → Select → Materialize → Patch → Execute；
- 双机：Expert Ownership，移动 activation/result，不移动巨型权重。

当前模块与后续演进见 [docs/architecture.md](docs/architecture.md)。
