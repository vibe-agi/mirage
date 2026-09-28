# GLM-5.3-Flash execution-layout I/O pilot

Date: 2026-09-02  
Platform: one DGX Spark, local NVMe/ext4, Linux 6.17  
Target: `zai-org/GLM-5.3-Flash@03eb5366286afd40d2221b1d9c63a6dd1ba4832e`

## Change under test

The Source Owner Pack stored six independently indexed tensors per Expert. The
pilot compiler changed only the physical representation:

```text
checkpoint layout:  gate/up/down weights + 3 scale tensors → 6 reads
execution layout:   [w13][w2][w13 scale][w2 scale][padding] → 1 read
```

The experiment uses the same layer 3, Expert IDs 0–15 and the same source bytes as
the earlier [direct-disk baseline](glm53-direct-disk-io.md). Each of the 16 blocks
is 25,174,016 bytes. Total stored bytes are 402,784,256, including 32,768 bytes of
alignment padding over 402,751,488 checkpoint bytes: 1.000081× transfer
amplification relative to source payloads.

The compiler and verifier checked all 16 block hashes and 96 individual source
tensor hashes. This historical pilot package declared `sm_121` and the first GLM
kernel ABI; current builds resolve a model Adapter and record its versioned kernel
ID. This experiment stops before CUDA execution.

## Results

Seven rounds read all 16 Experts after one verified activation/open:

| Reader and cache condition | Median round | Range | Median throughput | Reads per round |
|---|---:|---:|---:|---:|
| `O_DIRECT`, fadvise before each round | 212.43 ms | 195.41–255.39 ms | 1.77 GiB/s | 16 |
| Buffered `pread`, fadvise before each round | 475.17 ms | 432.98–524.74 ms | 0.79 GiB/s | 16 |
| Buffered `pread`, explicit warm-up | 21.36 ms | 21.26–21.49 ms | 17.56 GiB/s | 16 |

Compared with the six-read Source Owner Pack:

- direct-I/O median fell from 250.34 ms to 212.43 ms, a 15.14% reduction;
- read calls fell from 96 to 16;
- warm buffered median fell from 130.78 ms to 21.36 ms, an 83.67% reduction;
- the warm result improved 6.12×, largely by eliminating small Python allocations,
  copies, and six-way tensor assembly.

The fadvise-buffered timings are variable and did not improve in this run, so no
claim is made that block coalescing always accelerates that path. The controlled
result relevant to bounded cold Faults is that one-block direct I/O remained faster
and removed five of six read submissions per Expert.

## Decision

The fixed contiguous Expert Block is retained for the SM121 kernel milestone.
Direct I/O remains the cold-fault choice; an explicit Arena owns warm residency.
The next benchmark must write into a preallocated aligned Arena buffer through
io_uring instead of allocating a C buffer and Python `bytes` for every operation.

Raw evidence:

- [direct](../../reports/glm53-layer3-16experts-execution-direct.json)
- [buffered with fadvise](../../reports/glm53-layer3-16experts-execution-buffered.json)
- [buffered warm](../../reports/glm53-layer3-16experts-execution-buffered-warm.json)
- [package index](../../reports/glm53-layer3-16experts-execution-index.json)
- [verification](../../reports/glm53-layer3-16experts-execution-verification.json)
