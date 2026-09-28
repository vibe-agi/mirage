# Direct NVMe-to-UMA Arena and SM121 Expert kernel

Date: 2026-09-02  
Platform: NVIDIA GB10, compute capability 12.1, CUDA 13.0  
Package: GLM-5.3-Flash layer 3, `spark-a` owner partition

## What was proven

The first native Runtime probe uses this physical path:

```text
O_DIRECT fd
   ↓ pread into one preallocated 4 KiB-aligned buffer
cudaHostRegisterMapped on DGX Spark UMA
   ↓ publish address + generation + ready
device-visible Expert Page Table
   ↓
SM121 CUDA kernel reads the Expert Block in place
```

There is no weight `cudaMemcpy` call. The CPU metadata Arena preallocates its Page
Table and slots; the 10,000-cycle test forbids heap allocation after construction
and exercises more than 9,000 Faults and evictions. It also verifies:

- a live Lease prevents eviction;
- speculative placement cannot evict demand state;
- stale Fault tickets and double releases fail closed;
- slot generation advances before reuse;
- ready/loading/pin counts never exceed fixed capacity.

The code builds natively with CUDA 13 and `CMAKE_CUDA_ARCHITECTURES=121-real`.

### Bounded-state stress

A separate production-path stress run cycled one preallocated, registered slot
through 10,000 O_DIRECT reads, CUDA Page-Table checks, Fault publications, and 9,999
evictions. To limit SSD wear this invariant run used 4 KiB blocks; the 25.17 MB
real-block path is covered by the 144-block run below.

RSS was exactly 103,141,376 bytes after setup, cycle 1,000, cycle 5,000, and cycle
10,000. Runtime RSS delta and post-warmup delta were both zero. The benchmark's own
latency vectors were pre-touched before the baseline so telemetry allocation was not
misclassified as an Arena leak.

[Machine-readable stress evidence](../../reports/arena-stress-10000.json)

## Direct Arena probe

One fixed 25,174,016-byte slot was reused while cycling once through all 144 blocks
of the compiled owner partition (3.625 GB total):

| Metric | Result |
|---|---:|
| Median direct read per block | 1.997 ms |
| Minimum / maximum | 1.879 / 2.722 ms |
| Implied median useful rate | 11.74 GiB/s |
| Median GPU checksum over mapped block | 0.196 ms |
| Weight H2D copies | 0 |
| CPU/GPU checksum | identical |

This run followed earlier package verification and I/O passes, so it represents a
steady NVMe/device-cache path, not a power-on cold read. Separate first-access probes
were about 11.4–12.0 ms. `O_DIRECT` bypasses the Linux page cache, but it does not
disable caching inside the NVMe device.

## First self-written Expert kernel

The pilot kernel consumes the four fixed block views directly:

```text
w13 FP8 + inverse block scales
       ↓ gate/up projection
      SiLU × up
       ↓
w2 FP8 + inverse block scales
       ↓
4096-element FP32 output
```

For a deterministic FP32 hidden vector and real Expert 0 weights:

| Metric | Result |
|---|---:|
| Direct Block read | 11.533 ms |
| CUDA Expert median, 7 runs | 0.164 ms |
| Scalar CPU resident reference | 56.649 ms |
| Maximum absolute error | `1.78814e-7` |
| Normalized RMSE | `1.71806e-6` |
| Cosine similarity | `1.0` |
| Non-finite outputs | `0` |
| Weight H2D copies | `0` |

This closes the first package-to-kernel ABI check, but it is not yet Target-layer
parity. The kernel is a correctness-oriented W8A32 implementation using scalar FP8
conversion; the checkpoint declares dynamic FP8 activation. It does not yet execute
the real Target Router, Top-8 weighted aggregation, shared Expert, or the same W8A8
numerics as the resident vLLM path. These remain G5 requirements.

Nsight Systems observed exactly two CUDA memory copies: one 16 KiB H2D input and one
16 KiB D2H output. It recorded no 25.17 MB weight transfer. The seven measured
`gate_up_swiglu` kernels had a 104.032 µs median and the seven `down_projection`
kernels had a 52.736 µs median, matching the end-to-end kernel timing above.

Raw evidence:

- [144-block Direct Arena probe](../../reports/glm53-direct-arena-144blocks.json)
- [real FP8 Expert kernel probe](../../reports/glm53-fp8-expert-kernel-probe.json)
- [Nsight CUDA summary](../../reports/glm53-fp8-expert-kernel-nsys-stats.txt)
