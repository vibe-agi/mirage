# Source and evidence boundary

The authoritative logical ports are in
[`qwen3-native-integration-contract.md`](../../../../docs/plans/qwen3-native-integration-contract.md).
All public Package/Plugin contracts remain v1. New source here is Mirage code;
the Driver wrapper follows the existing QKV/O module-ownership/launch idiom and
does not include vLLM/PyTorch online.

- Target: official `Qwen/Qwen3-30B-A3B-FP8` revision
  `d206ba732169f29bb77fbf80fc2c4b81d4d30782`.
- Reference image:
  `sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa`.
- vLLM source: `487ecf187d3dfe74d2cf6119a92881dba403c219`, Apache-2.0.
  Exact wrapper/quantizer/linear helper hashes are enforced by the measurement.
- Actual reference DeepGEMM CPython312 extension SHA:
  `0f8e9775f382275489fa4114c3ba47fef8077bff8fb97ef81cebd9173783b949`.
  Declared source revision is `8b1392b978f5a03c828dd1711090d7fb50958b8a`, MIT.
  Installed include bytes are recorded separately; a wheel/version/default
  revision is not a reconstructed original source-HEAD attestation.
- Existing associated DeepGEMM CUTLASS source lock:
  `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`, BSD-3-Clause.
  Do not substitute another CUTLASS tree without requalification.

`cuda/quant_m1.cu` is independently written, not copied vendor source. Its
semantic reference is the actual vLLM packed input quantizer in
`csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu`:
128-channel groups, FP32 absmax, scale floor `1e-10`, exponent ceil to E8M0,
E4M3 saturation/rounding and align_up(T,4)-row packed-I32 storage. The same
arithmetic is shared by retained M1 entries and the new row-grid entries;
the latter write one actual row per CTA and only zero the necessary SF padding.
The GPU oracle test
must establish actual equality; the source comment alone is not acceptance.

The measured normal GEMM source/cubin is produced by the original reference
DeepGEMM generator, not copied from an old GLM artifact or rebuilt with an
unrecorded barrier patch. Generated capture and complete header hashes, actual
compiler argv and version, cubin/symbol/TMA/launch identities are retained.
The new Driver stores no runtime heuristic or repack path. The build embeds the
already-captured cubin only after matching the Main-supplied measurement SHA.
The embed tool validates bytes/ELF/source facts; actual NVCC invocation and
pure Driver replay remain separately observed acceptance steps.

First actual measured cubins, retained without rewriting:

- QKV: 71,096 bytes, SHA
  `91449cac454763991e875ce5057702b8209b562a7407119a235c6ac7902678ff`;
- O: 59,424 bytes, SHA
  `15bfc071b0b770571c6a14bd1c32ad4c7e1cd96130628302eefaad8454df910c`.

Their new measurement hashes are in the README. Each source, input/expected
output, full scale artifact and raw compile log was locally rehashed by the
capture validator. The captured launch is F1/grid48/block384 for both; dynamic
shared memory is 98,816/95,872 bytes for QKV/O respectively. Final TMA shapes
and boxes are taken from these measurements, not from a GLM receipt.

The batched-Prefill change keeps both of those T1 cubins byte-for-byte. A new
normal-provider T1024 capture supplies each non-swap dynamic-M template, all
five TMA recipes, actual launch dimensions and complete SF storage. The same
dynamic-M artifact covers actual2<=T<=1024 using true-T TMA dimensions and
strides. Optional prefill artifact pointers are null unless both captures have
passed the offline hash/shape/source contract; no online heuristic, M1 loop,
padding of actual token count, repack or compiler is added. Existing Packages,
captures and receipts remain untouched; new capacity/workspace Packages and
integrated numerical qualification belong to Main.

The shared publication/ELF helpers are reused from `deepgemm_aot/tools`.
No `freeze_w2_m1_bundle` import or old GLM receipt is used as Qwen evidence.
The host test follows the existing **external CUDA API boundary** fixture pattern;
its local image/TMA data is explicitly synthetic and never enters a CUDA build.

Every CUDA build retains the original license texts in its `LICENSES/`:

- vLLM Apache-2.0: SHA `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`;
- DeepGEMM MIT: SHA `6c73a30c14a2938abaa6afe98ebb19e6d81dac5bd4ace0cb05c61c20afa37b85`;
- exact historical CUTLASS lock license: SHA `80a7a18b73d41f64dd9ca881af35938f8de88b18c728703251f4c94d1299884d`.

Sources/attribution remain linked from the repository's existing
[`third_party/native-kernels`](../../../../third_party/native-kernels/README.md).
No full-model numerical, source-HEAD reconstruction, paired-performance or
device-sanitizer success is claimed by this source drop.
