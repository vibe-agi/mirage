# NVIDIA DeepSeek V4.1 NVFP4 source metadata

Source: `nvidia/DeepSeek-V4.1-Flash-NVFP4` at
`3431dde3247c13b5957f682b1e3c6fcae2566079`.

This fixture contains exact public config/quantization files, the original index
(lossless gzip), and every shard header (lossless gzip of a JSON map whose values
are the exact UTF-8 header bytes). Header values exclude the 8-byte safetensors
length prefix; whitespace padding is preserved. `receipt.json` records upstream
Git blob or LFS verification, raw fixture hashes, individual shard header hashes
and reported file extents. No tensor payloads are included or verified.

The raw index declares 510,286,023,000 bytes. Complete header/name/range/file extent
closure accounts for 527,273,322,840 bytes, a delta of 16,987,299,840. Production
admission pins the original index, config, all 48 headers, complete inventory and
source layout. The corrected index hash identifies canonical JSON with only the
metadata total changed. The source index is never overwritten.

The routed grid is 40 layers × 384 experts × three projections × four operands:
packed E2M1 `U8` weights, group16 `F8_E4M3` weight scales, and scalar `F32`
`weight_scale_2`/`input_scale`. Scalar payload finiteness requires payload reads in
subsequent tasks; this metadata audit does not establish it.

`kernel-layout.synthetic.json` is a CPU test descriptor assembled from the pinned
native ABI's admitted fields, projection extents and workspace constants. Its
normalized version-2 digest tests layout admission and memory planning. It is
not a probe result, executable attestation, payload receipt or GPU evidence.
