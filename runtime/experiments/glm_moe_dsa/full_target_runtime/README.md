# Native full-Plan bring-up entry（v1）

本目录是实验私有接线，复用现有 Package loader、Kernel factories 与 Generic ModelRuntime。
它按真实 Package 的 Plan 执行，没有 prefix3 的固定四层/60-op 限制；**能够装载全图不等于
完整模型已通过数值验收**。当前状态见 [Main 证据](../../../../reports/glm53-753b-full-target-bringup/README.md)。

## 最小生成用法

以下路径必须替换为已发布的实际 Model Package / AOT bundle。不要指向源 checkpoint。
运行环境需要与 Build 匹配的 CUDA native libraries；不启动 Python/vLLM 服务。

```sh
mirage_glm_moe_dsa_full_target_native \
  /path/to/published-package/activation.json \
  /path/to/routed-aot-root \
  /path/to/shared-w13-aot-child \
  /path/to/shared-w2-aot-child \
  --prompt-ids 9703,11,1879,0 \
  --eos-ids 154820,154827,154829 \
  --max-new-tokens 16 --reset-replays 1
```

这是官方 tokenizer 对 `Hello, world!` 的 raw text IDs。完整消费四个 Prompt token 后，
最后一个 Prompt 的 greedy 才是第一个生成 token；之后回送实际输出，KV 保留在同一 Session。
`--max-new-tokens` 不含 Prompt，也不表示重复喂相同/预先指定 token。
`--reset-replays 1` 从空 KV 再跑一次并核两次 IDs 一致，**不是官方数值 Oracle**。
遇到任一 EOS 正常停止，即使尚未达到长度上限。

文本版须先链接独立 native tokenizer 库，并使用其离线发布、身份固定的 Build assets：

```sh
mirage_glm_moe_dsa_full_target_native \
  /path/to/published-package/activation.json \
  /path/to/routed-aot-root \
  /path/to/shared-w13-aot-child \
  /path/to/shared-w2-aot-child \
  --prompt-text 'Hello, world!' \
  --text-assets /path/to/published-text-assets \
  --text-metadata-sha256 8c2904ee743d72d91d7fba833d18fc438e750df6e338c36f91d9299175ba3f64 \
  --max-new-tokens 16 --reset-replays 1
```

两种输入模式互斥。文本模式的 EOS 必须来自认证资产，不能另传 `--eos-ids`。
固定 SHA 对应 [官方 FP8 Target 文本资产](../../../modules/text_frontend/README.md)，
不是任意目录内容的自认证 hash。入口只读发布后的 metadata/tokenizer bytes；不读模型 config。
raw completion 使用 `add_special_tokens=false`，不是聊天模板、HTTP 或 Anthropic API。
输出 JSON 含真实 prompt/generated IDs、每步 phase/position、停止原因和完整序列解码；
不是把单个 token 的 Unicode 片段分别解码拼接。

## 有界执行与失败

- 实际位置上限取 Session 已准入容量；本轮官方 full Plan 为单 Session、128 positions。
  所需前向数为 `prompt_tokens + max_new_tokens - 1`；超过容量在生成前拒绝。
- 每次只执行一个 token。SIGINT/SIGTERM 在已完成的前向之间协作取消，drain 后释放资源；
  它不是 CUDA kernel 的即时抢占器，外部实验另有有限 watchdog。
- stdout 的成功字段仅表示此程序执行完成。当前诊断始终将 `numerical_gate_passed`、
  `complete_target_qualified`、`complete_96gib_ledger` 保持 false，正式结论由外部 Main 验收给出。
- Platform 计数不覆盖直调 PackageRuntime/Driver 全账，不能拿零计数声称完整内存证明。

## 构建与本轮回归

[build_native.sh](build_native.sh) 仅由 Main 在冻结 image/输入挂载下执行：
`release text` 或 `sanitized text`。文本库由 [build_text_linux.sh](build_text_linux.sh)
离线、locked vendored Cargo 构建；CMake 接受明确 staticlib SHA 和本次 rustc 实测的系统链接库。
库必须在配置、链接及测试期间保持只读不变，并由 Main 前后核对；配置时 hash 不等于持续身份锁。

容器必须显式覆盖镜像 ENTRYPOINT 为 `/bin/bash`，并在容器内 `set -eu`。
[run_text_acceptance.sh](run_text_acceptance.sh) 执行真实 CTest（零测试即失败）、Linux 官方
22 编码/44 解码对照，以及既有 prefix0..3 Package 的文本生成/reset；该脚本不运行完整模型。
`sanitized` 检查 C++ 的 ASan/UBSan/LSan；独立 Rust 库仍是 Release，不声称 Rust ASan。
私有资源验收目标需显式追加第三参数，例如 `release text resources`；默认不构建。
它另产出 `mirage_glm_moe_dsa_full_target_resources`（同生成 CLI）和真实 POSIX/Package
host test。Host test 仅外部 CUDA 使用独立 TU fixture，不能算 GPU 执行；
resource binary 的 ELF wrapper 也不能观察 CUDA/cuBLAS 共享库内部的全部分配，
完整结论仍需实际 trace、数值、资源上限与退役证据，不能仅凭私有 test 通过。
设备 memcheck 使用 Head 已固定的 `/usr/local/cuda/compute-sanitizer` 工具目录，须单独只读
挂载到测试容器（如 `/opt/memcheck`）并以绝对路径调用；该 image 没有默认 PATH 中的同名工具。
运行时用 `--tool memcheck --padding 128 --leak-check full --error-exitcode 99`，保留完整日志及实际退出状态。

`--descriptor-plan-stdin` 是私有 F4 全图预检入口，只接受本轮冻结 Plan SHA，执行生产
descriptor validators。它不创建完整 Package、不发 CUDA 前向，也不能替代实际 activation。
