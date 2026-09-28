# GLM-5.3-Flash direct-disk I/O baseline

Date: 2026-09-02  
Platform: one DGX Spark, local NVMe, ext4, Linux 6.17  
Target: `zai-org/GLM-5.3-Flash@03eb5366286afd40d2221b1d9c63a6dd1ba4832e`

## Question

Does a persistent `O_DIRECT` reader improve the cold Expert Fault input path over
buffered `pread`, and how much does an already-warm page cache change the result?
This experiment measures bytes arriving as Python payloads. It does not yet include
an Arena write, CUDA execution, io_uring, GDS, or overlap with model compute.

## Fixture and controls

The portable Physical Manifest built a Source Owner Pack containing layer 3,
Expert IDs 0–15 for one owner:

- 16 Experts;
- 96 tensors, or six positional reads per Expert;
- 402,751,488 useful bytes;
- 402,780,160 pack bytes after 4 KiB range alignment;
- pack SHA-256 `6a943f8a1467d322b47664692c5ff31b11e9a6aa2c9576e7e36fc946f5f87f4b`.

The Target download had completed before the final run, so it was not competing for
NVMe bandwidth. Each result contains seven rounds over the same 16 Experts. The
`fadvise-dontneed` runs issue `POSIX_FADV_DONTNEED` before every measured round;
this is a filesystem hint rather than proof of a physical-media read. The `warm`
mode performs an excluded pre-pass before measuring.

Every measured round reports zero `open()` calls: activation opened and verified
the pack once, after which the Runtime used only positional reads through the
retained descriptor.

## Results

| Reader and cache condition | Median 402.75 MB round | Range | Median useful throughput | Read amplification |
|---|---:|---:|---:|---:|
| `O_DIRECT`, fadvise before each round | 250.34 ms | 238.48–318.73 ms | 1.50 GiB/s | 1.000244× |
| Buffered `pread`, fadvise before each round | 347.55 ms | 336.85–542.51 ms | 1.08 GiB/s | 1.000000× |
| Buffered `pread`, explicit warm-up | 130.78 ms | 129.46–131.03 ms | 2.87 GiB/s | 1.000000× |

For this cold-like Source Pack workload, direct I/O reduced median time by 27.97%
and delivered 1.39× the useful throughput of buffered reads. A warm page-cache copy
was 1.91× faster than the direct path, but consumes shared UMA and is not a bounded
Expert Arena.

The direct path submitted only 98,304 extra aligned bytes over 402,751,488 useful
bytes. The small amplification occurs because each FP32 scale slice is 2 KiB while
direct I/O uses a 4 KiB envelope.

## Interpretation

This is a GO result for retaining direct I/O as the cold-fault adapter. It is not a
GO result for using raw Source Owner Packs as the final execution layout:

- 96 syscalls and aligned-buffer allocations were needed for 16 Experts;
- the synchronous Python adapter copies each read into a new `bytes` object;
- one kernel-native contiguous Block per Expert should reduce six reads to one;
- registered io_uring buffers should remove per-read allocation and allow overlap;
- the final comparison must measure NVMe-to-Arena and time-to-CUDA-executable, not
  only NVMe-to-Python.

The production policy should use explicit Arena hits for warm Experts and direct
I/O for cold Faults. It should not depend on an unbounded OS page cache to become
fast over time.

## Reproduction

```bash
mirage pack-owner-manifest \
  --manifest reports/glm53-target-physical-manifest.json \
  --source-root /path/to/pinned-target-snapshot \
  --owner spark-a --layers 3 --expert-ids 0-15 \
  --alignment 4096 --output-dir /tmp/glm53-layer3-pack

mirage bind-owner-pack \
  --pack-dir /tmp/glm53-layer3-pack --owner spark-a \
  --receipt /tmp/glm53-layer3-binding.json

mirage benchmark-pack-io \
  --pack-dir /tmp/glm53-layer3-pack --owner spark-a \
  --binding-receipt /tmp/glm53-layer3-binding.json \
  --reader direct --limit 16 --cache-control fadvise-dontneed \
  --rounds 7 --output reports/io-direct.json
```

Raw evidence:

- [direct I/O](../../reports/glm53-layer3-16experts-io-direct-clean.json)
- [buffered, fadvise](../../reports/glm53-layer3-16experts-io-buffered-clean.json)
- [buffered, warm](../../reports/glm53-layer3-16experts-io-buffered-warm-clean.json)
