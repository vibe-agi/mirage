# Reproducible Host Build and CI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让干净 checkout 可执行默认 Python 测试、Rust 服务测试和无 CUDA 的 C++ 测试。

**Architecture:** 提供复用已有 targets 的 host-only 入口，精确修复缺失的条件编译。
将原始冻结 metadata 连同摘要放进测试 fixture，并为三种语言分别运行 CI。

**Tech Stack:** CMake >= 3.24，C++20，OpenSSL 3.x，nlohmann/json 3.12.0，Rust，Python 3.9/3.12。

**Spec:** [H1/H2 及全局约束](../specs/2026-10-03-codebase-hardening.md)

## Global Constraints

- 保留 `-Wall -Wextra -Wpedantic -Werror`；不得全局压掉 unused-function。
- JSON 依赖复用既有 3.12.0 归档和 SHA-256：
  `42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa`。
- Rust 使用 `--locked`；本机已缓存依赖时可额外加 `--offline`。
- 不依赖本机 cache 绝对路径或 SSH 运行 CI，不下载全模型权重。
- 不将缺失 reports 的测试改成 skip，不替换现有冻结 hash。

## Review Focus

- 无 CUDA、默认警告开关：Task 1 真实 configure/build/CTest。
- host 及 integrated runtime 两种 include 模式，避免重复 target：Task 1。
- 原始 JSON 大文件压缩后字节身份、损坏或缺失文件：Task 2。
- 干净源码树没有 reports、没有 DGX 网络、没有开发机 cache：Task 2。
- lockfile 依赖、localhost 代理及真实硬件测试界限：Task 2。

---

### Task 1: Host-only 构建与正式测试入口

**Files:**
- Modify: `runtime/modules/model_runtime/model_package_loader.cpp`
- Create: `runtime/host/CMakeLists.txt`
- Create: `runtime/cmake/cpu_store.cmake`
- Modify: `runtime/CMakeLists.txt`
- Create: `runtime/host/README.md`

**Interfaces:** 新可重复入口：
`cmake -S runtime/host -B build/host -DCMAKE_BUILD_TYPE=Debug`，
`cmake --build build/host -j2`，`ctest --test-dir build/host --output-on-failure`。
`cpu_store.cmake` 定义共享 sha256/arena/expert_store targets 及其 CPU tests，
路径相对该文件，供主 runtime 和 host 入口复用；保持原有 target/test 名称。

- [ ] **重现默认构建失败。** 用 review 的临时 CPU 工程，移除其唯一
  `-Wno-error=unused-function` 覆盖后构建，保存 GCC unused-function error。
  该真实编译失败就是此简单条件编译修复的 red，不编写 grep 源文件的测试。
- [ ] **建立 host 入口。** 启用 CXX20 和测试，使用标准 package discovery 或
  既有带 hash 的 JSON FetchContent，引用共享 CPU targets，add_subdirectory：
  model_runtime、model_runtime/cuda 的 SDK 替身测试、expert_transport、tp2_serving、
  experiments/deepseek_v41/serve 的 CPU targets。
  原 runtime 的 CPU targets 抽取后复用，不把 CUDA 包 target 引入 host 路径。
- [ ] **修复条件编译。** 将 `fields()` 的 native-only 三参数重载置于与其调用方相同的
  `MIRAGE_HAS_NATIVE_PACKAGE_RUNTIME` 条件中；保留其他重载和警告选项。
- [ ] **验证通过。** 执行上述三条正式命令，确保 review 已覆盖的 17 个模块测试仍被注册，
  额外包含 arena/expert_store/io_uring recovery 的现有 CPU 测试。
  记录 Debug prefill driver 的较长运行时间，CTest timeout 必须能容纳已有约 428 秒基线；
  不用禁用 assert 的 Release 构建制造快速通过。
  主 CUDA 构建的完整验证在双机窗口执行；本机仅能验证 host 入口。
- [ ] **提交。** `fix: restore strict host-only runtime builds`。

### Task 2: 冻结 fixture 与三种语言的 CI

**Files:**
- Create: `tests/frozen_metadata.py`
- Create: `tests/fixtures/model_metadata/{manifest.json,README.md}` 及其登记的 JSON/JSON.gz
- Modify: `tests/test_glm_moe_dsa_plan.py`, `tests/test_glm_moe_dsa_fp8.py`
- Modify: `tests/test_qwen3_moe_plan.py`, `tests/test_qwen3_package_specialization.py`
- Modify: `tests/test_deepseek_v41_fp4.py`, `tests/test_deepseek_v41_rank_package.py`
- Modify: `.github/workflows/ci.yml`
- Modify: `runtime/host/README.md`

**Interfaces:** `tests/frozen_metadata.py` 提供
`read_frozen(relative_name: str) -> bytes` 和 `materialize_frozen(relative_name: str, destination: Path) -> Path`。
前者只读仓库 fixture、按 manifest 解压并验证原始 SHA-256；后者用于已有必须接受 Path 的 API。
manifest 每项记录 logical name、仓库相对文件名、原始 byte length/SHA-256、恢复来源；
不得在运行测试时按恢复来源连接 SSH。

- [ ] **重现 fixture 失败。** 无 reports 的干净源码副本运行
  `NO_PROXY=127.0.0.1,localhost,::1 PYTHONPATH=src:tests python3 -m unittest discover -s tests -v`。
  保存逐测试错误名单，与原 57 项 fixture errors 对照；其余逻辑失败另列，不能隐藏。
- [ ] **恢复及核验原始文件。** 从 spec 列出的 Head 来源只读复制 GLM 3 文件、Qwen inventory/config/8 proofs、
  V4.1 config/inspection。Qwen config 使用 spec 中已确认的原模型 revision 的 cache 文件，
  必须匹配测试已有 `d33c579e...eddae` 完整 hash；否则本任务未完成。
  用固定 gzip mtime=0 压缩较大 JSON，manifest 保存未压缩摘要。
  检查只有测试需要的 metadata，没有权重、凭据或任意开发机目录归档。
- [ ] **接入 fixture 与 CI。** 测试改用 read_frozen/materialize_frozen，保留原数值/摘要断言。
  fixture helper 对缺文件、长度/hash 不符报告具体文件；既有模型契约测试消费真实恢复字节。
  保留 Python 3.9/3.12 CI；新增 Rust `cargo test --locked` job 和 host Debug build/CTest job，
  安装所需构建依赖并使用 CPU 模块已经固定的依赖版本。
  localhost 集成测试设置 NO_PROXY；分别报告真正需要模型/GPU 的 ignored tests。
- [ ] **从干净源码验证。** 不挂 reports、开发机 cache 或 SSH，运行 Python discover、
  `cargo test --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml`、
  host configure/build/CTest，以及现有 ruff check/format-check。
  默认套件不得因缺 metadata 失败。既有无关 lint/逻辑失败须按文件报告和处理归属，
  不自动格式化整个用户工作区，不声称尚未执行的 GitHub CI 已绿。
- [ ] **提交。** `test: make frozen metadata and native CPU checks reproducible`。
