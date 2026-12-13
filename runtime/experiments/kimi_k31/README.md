# Kimi K3.1 JANGT 单层 MoE 验证

这个程序计算一次解码中一个 token 的 `block_sparse_moe`，输入为注意力之后、进入 MoE 前的 7,168 维向量，输出为加回主干残差之前的 7,168 维向量。它是独立的实验程序。尚未接入注意力、跨层残差、分词、采样和 Mirage 服务。

使用 [DealignAI 的 Kimi K3.1 Pro JANGT 权重](https://huggingface.co/dealignai/Kimi-K3.1-Pro-CYBER-JANGT/tree/806d2d0c1b9ec5c0fb3e8001f6b20bfe09b911ac)，格式为 `jangt_l12_v2_ragged`。计算参考该版本的 [JANGT 位流和码本](https://huggingface.co/dealignai/Kimi-K3.1-Pro-CYBER-JANGT/blob/806d2d0c1b9ec5c0fb3e8001f6b20bfe09b911ac/runtime/cuda_jangt/jangt_ext.py)、[专家投影与 SiTU](https://huggingface.co/dealignai/Kimi-K3.1-Pro-CYBER-JANGT/blob/806d2d0c1b9ec5c0fb3e8001f6b20bfe09b911ac/runtime/vllm_jangt_plugin.py) 和 [SGLang Kimi K3 的潜空间归一化顺序](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/kimi_k3.py)。只读取 safetensors 数据。构建使用本仓库的 C++、CUDA 和 RDMA 源码，无需下载模型仓库的 Python 模块或预编译引擎。

## 本地复现

从本目录执行。基础测试只依赖 C++20。下载脚本使用 Python 3、支持 `%header{content-range}` 的 curl 和公网模型文件。数值对照另需 NumPy。

```bash
make test all
python3 sample.py --out /tmp/k31-weights --split
python3 verify.py /tmp/k31-weights/sample.safetensors 1
```

`sample.py` 读取第 2 个分片内的第 1 层（从 0 开始计数）。它只取固定输入会命中的 16 个专家、5 个位宽样本及相应的路由、投影和共享分支。208 个张量约 250 MiB，输出按固定 SHA-256 校验。可用 `--local /path/to/model-00002-of-00096.safetensors` 替代 HTTP，也可用 `--endpoint` 选择已有的模型镜像。权重保留原编码。

默认测试向量为 `x[i] = ((73*i+19) % 256 - 128) / 128`。在包含该层所有专家的原始分片上，可用 `verify.py SHARD LAYER --input x.f32` 检查其他输入。输入文件须含 7,168 个小端 FP32 值。紧凑样本只包含指定专家，选择未收录的专家会报错。

## 单台 GB10

```bash
make cuda
./k31_probe_cuda /tmp/k31-weights/sample.safetensors 1
```

CPU 和 CUDA 各自计算 896 路打分，校正偏置只用于排序，混合系数由原始 sigmoid 分数在选中的 16 路内归一化。程序核对专家顺序和系数后，再用选中的压缩权重进行投影。五档专家位宽为 0.75、1、1.25、1.5、2 bpw。共享分支用分组 Q6，路由分支的输入与输出映射用逐行 Q8。计算使用 FP32 激活，CPU 的点积用双精度累加。该路径用于数值检查，包含 CPU 对照和数据装载时间。

## 四机 EP4

每个逻辑 rank 负责连续的 224 个专家 ID。每台只需对应的 `rankN.safetensors`，其中含该 rank 命中的专家。rank 0 另有共享分支。以下示例要求四台已配好双轨 RoCE 直连环、CUDA 13、libibverbs 开发包和 SSH，已有同一版本仓库。请替换 SSH 目标与仓库绝对路径，选择独立的实验目录。

```bash
hosts=(node-0 node-1 node-2 node-3)
work=/tmp/k31-probe
repo=/path/to/mirage
for r in 0 1 2 3; do
    h=${hosts[$r]}
    ssh "$h" "mkdir -p $work/kimi_k31 && cd $repo/runtime/experiments/kimi_k31 && make ring && cp k31_probe_ring $work/kimi_k31/"
    scp "/tmp/k31-weights/rank$r.safetensors" "$h:$work/"
done
python3 ring.py "${hosts[@]}" --directory "$work" --out /tmp/k31-result
python3 verify.py /tmp/k31-weights/sample.safetensors 1 --ring /tmp/k31-result
```

启动器用 SSH 传递连接信息、同步队列对和取回测试结果。每个 rank 在 GPU 上形成 3,584 维部分和，由 Mirage 的 [RdmaGather](../../modules/tp2_serving/rdma_gather.hpp) 在真实环路上传输每台 14 KiB。GPU 按 rank 顺序累加，rank 0 只做一次 RMSNorm、上投影和共享分支相加。其余三台的归并向量必须逐位一致。

另可用 `./k31_probe_cuda --ep-rank N rankN.safetensors 1 rankN.f32` 单独计算各 rank 的部分和，将四个结果放入同一目录，给 `verify.py` 添加 `--partials 目录`。同时指定 `--ring` 时还会逐位比对离线相加与 RDMA 归并。

## 2026-12-13 结果

四台 GB10，单个固定输入，真实第 1 层权重。相对误差按向量差的 L2 范数除以参考向量的 L2 范数计算，验收上限为 `2e-5`。

| 对照 | 相对误差 |
|---|---:|
| C++ 单层输出与 NumPy | 8.16e-8 |
| 单卡 CUDA 与本机 C++ | 3.90e-7 |
| 四机 RDMA 归并向量与 NumPy | 3.62e-7 |
| 四机最终输出与 NumPy | 3.94e-7 |

两次独立启动得到的归并向量和最终输出逐位一致。对照基准是独立实现的同一量化格式。尚未对照 Moonshot 原始权重或完整模型的生成结果。
