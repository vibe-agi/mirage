# Mirage 原生 EXL3 引擎与 1T+ 超大模型容量规划

## 1. 已验证的原生 GB10 (`sm_121`) EXL3 Kernel

源码位于 [runtime/experiments/exl3/](../runtime/experiments/exl3/)，控制面工具位于 [miraged/exl3.py](../runtime/experiments/deepseek_v41/tp4/miraged/exl3.py)。

- **数学与实现**：
  - 完整支持 ExLlamaV3 `16×16` 循环网格（Circular Trellis）+ `128` 点快速沃尔什-哈达玛变换（`fwht128`）+ 全部 3 种量化码本（`mul1` / `mcg` / `3inst`），支持 `1.0–8.0 bpw`（典型 `2.0 / 2.5 / 3.0 / 4.0 bpw`）；
  - C++20 参考实现与 Python 参考实现**逐 bit 一致**（见 `tests/test_exl3.py`）；
  - 已在真实 NVIDIA DGX Spark GB10（`nvcc 13.0 -O3 -std=c++20 -arch=sm_121`）编译 0 警告运行 `exl3_test_cuda`：**12/12 全通过**（GPU vs CPU `max_diff = 1.49e-08 ~ 1.86e-08`）。

### 本地编译与校验
```bash
# CPU 单元测试
g++ -O3 -std=c++20 runtime/experiments/exl3/exl3_test.cpp -o /tmp/exl3_test && /tmp/exl3_test

# GB10 / Blackwell CUDA 单元测试
nvcc -O3 -std=c++20 -arch=sm_121 runtime/experiments/exl3/exl3_test_cuda.cu -o /tmp/exl3_test_cuda && /tmp/exl3_test_cuda
```

---

## 2. Rule-H 4× Spark（512 GiB）装机容量测算

使用命令行或 Web `Models → Download & EXL3` 面板，可在下载前精确测算任意 1T+ 模型的内存余量与带宽速度上限：

```bash
# 示例：测算 1.1T / 57B active MoE（如 Ergo）在 4×128 GiB Spark 上的装机余量
mirage-ctl exl3 plan --params-b 1106 --active-b 57 --expert-bpw 2.75 --dense-bpw 4.0 --kv-gib 12
```

### 架构选型建议
- **对于已经原生 4-bit（MXFP4）且全内存装得下的模型（如 DeepSeek-V4.1-Flash）**：不建议再二次压成 EXL3（省下的字节有限，且在多 token 投机验证下容易得不偿失）。
- **对于原生 4-bit 仍超出 512 GiB 装不下的 1T+ 模型（如 626 GB 的 Ergo）**：EXL3 `2.5–3.0 bpw`（Experts）+ `4.0 bpw`（Dense/Attn）可将整模型从无法驻留（掉盘 1–3 tok/s）压缩至 **83–99 GiB/台全内存驻留**，配合投机解码（DFlash2 / EAGLE-3）可进一步突破单 token 带宽墙达到 **50+ tok/s**。
