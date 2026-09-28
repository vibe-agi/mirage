# q_b: bounded Compute Sanitizer investigation

Investigated: 2026-09-06. Target: GB10/SM121, official GLM-5.3 FP8
`187fb9fff6319062325ff825627ef6db084d9bc6`, DeepGEMM
`8b1392b978f5a03c828dd1711090d7fb50958b8a`, NVCC `13.0.88`,
Compute Sanitizer CLI `2025.3.1.0`.

## Decision and observed boundary

No directly matching NVIDIA-documented SM12x block-scaled MMA **memcheck-induced
numerical corruption** was found in the narrowly reviewed release notes, manual,
or official issue searches. This is absence of evidence, not proof that the tool
or kernel is correct. The default-memcheck repeatability/acceptance gate remains open; zero
reported memory errors does not override different output bytes.

The following are Main's experiments, with the linked diagnostic reports now
reviewed locally. This research did not run GPU experiments or issue acceptance
receipts:

- Release and host-ASan/UBSan builds produced exact FP8, full 64-byte scale and
  BF16 Q results. Memcheck intermittently changed 26 BF16 Q elements (28 bytes)
  while reporting zero errors/leaks; FP8 and all 64 scale bytes stayed exact.
- One captured failure was guarded mode 0, iteration 17, before the exact-size
  allocation mode. Changed Q elements lay in ranges 8128–8143 and 15232–15247.
  [Rejected sample](../../reports/glm53-753b-plan-review/q-b-memcheck-repeatability-failure.json)
- Six alternating paired 100-call memcheck runs failed **2/6 controls versus
  4/6 candidates** after inserting only `__syncwarp()` before consumer-stage
  release. This did not fix the failure and is not a production change. These
  small counts do not establish a statistically different failure rate.
  [Stage-sync A/B](../../reports/glm53-753b-plan-review/q-b-stage-sync-negative-diagnostic.json)
- A subsequent six-pair experiment with the unchanged binary failed **3/6
  default-memcheck runs versus 4/6 `--check-bulk-copy no` runs**. The latter still
  had unstable Q, unchanged FP8/scales and zero memory errors. This option did
  not eliminate the symptom and is not a workaround.
  [Bulk-check A/B](../../reports/glm53-753b-plan-review/q-b-bulk-check-negative-diagnostic.json)
- The subsequent GEMM-filtered, 100-call racecheck run returned zero, reported
  zero hazards and produced all 34,880 bytes exactly. Its report explicitly
  leaves memory acceptance and root-cause establishment false.
  [Racecheck diagnostic](../../reports/glm53-753b-plan-review/q-b-racecheck-diagnostic.json)
- CPU FP64 reconstruction rounded to the baseline BF16 for all 32 values in the
  two 16-row tiles. The tested missing/doubled/half K32-contribution hypotheses
  matched at most 5/16 and 3/16 failing values, respectively: no complete fit.
  This sensitivity calculation is not a GPU numerical Oracle.
  [Partial-sum diagnostic](../../reports/glm53-753b-plan-review/q-b-partial-sum-diagnostic.json)

The two A/B reports' 13 rejected current snapshots still satisfy their recorded
finite/cosine ≥ 0.9999/NRMSE ≤ 0.01 Q thresholds. Their failure is **same-input
repeatability**, not evidence that those per-snapshot mathematical tolerances
were exceeded. Neither those tolerances nor zero tool reports qualify this
unexplained execution instability.

The control GEMM cubin is
`6af71234105ea59bc37069705d98083110e29e1ba6a8b82fc3729292e0796479`;
the unchanged numerical reference is
[q-b-measurement.json](../../reports/glm53-753b-plan-review/q-b-measurement.json),
SHA `cf93a1520c0b19402db76f8f994567135616000219279c43ea7826c69afaf01b`.
The [probe](../../runtime/backends/glm_moe_dsa_resident/q_b/tools/native_probe.cpp)
drains the caller stream before readback; its mismatch path preserves the
first/current raw pair but exits unsuccessfully. A failure pair is not a valid
34,880-byte successful result.

## What NVIDIA actually documents

- CUDA 13.0 Update 1 lists NVCC `13.0.88`; the separately listed Compute Sanitizer
  **API** version is `13.0.85`. Neither substitutes for the observed CLI version.
  [CUDA component table](https://docs.nvidia.com/cuda/archive/13.0.1/cuda-toolkit-release-notes/index.html)
- The `2025.3.1` entry only fixes a Windows racecheck exit hang. The `2025.3`
  Blackwell synchronization fixes concern racecheck/synccheck reports, not this
  memcheck numerical symptom.
  [NVIDIA release notes](https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html)
- `2025.2.1` did fix corruption/invalid results involving
  `cp.async.mbarrier.arrive`, explicitly **under racecheck**. This already-fixed,
  different-tool issue does not identify our cause.
  [NVIDIA release notes](https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html)
- `2026.2` says “Added memcheck support for TMA load operations.” Yet `2025.2`
  already added remaining `cp.async.bulk` directions. The brief entries do not
  define exact SM12x tensor-load coverage or identify a numerical-corruption fix;
  they cannot justify declaring all older TMA checking absent or broken.
  [NVIDIA release notes](https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html)
- `--check-warpgroup-mma` targets Hopper `wgmma`/SM90a; `-g-tmem-access-check`
  targets `tcgen05.*` tensor-memory guardrails.
  [NVIDIA instruction-family scope](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)
  Our pinned kernel instead uses
  `mma.sync.aligned.kind::mxf8f6f4.block_scale`, so neither is a documented
  switch for its MMA instruction.
  [Pinned SM120 FP8 MMA](https://github.com/deepseek-ai/DeepGEMM/blob/8b1392b978f5a03c828dd1711090d7fb50958b8a/deep_gemm/include/deep_gemm/mma/sm120.cuh#L38-L50)

## DeepGEMM issue #417: related identifiers, unproven applicability

The reporter describes a regression from `a6b593d` to `8b1392b` on GB10 with
DeepSeek-V4-Flash, attributes ordinary inference corruption to removed pure-FP8
kernels/FP8 being interpreted as FP4, and requests restoring the old path. The
body explicitly corrects its alias claim: `fp8_gemm_nt = fp8_fp4_gemm_nt` already
existed in the earlier revision. It does not identify a memcheck-only failure.
These are reporter claims, not a NVIDIA root-cause confirmation.
[Issue #417, including its correction](https://github.com/deepseek-ai/DeepGEMM/issues/417)

Our [frozen instantiation](../../runtime/backends/glm_moe_dsa_resident/q_b/cuda/gemm_m1.cu)
sets `kIsFP4`, `kBIsFP4`, and `kAIsFP4` false and `F=1`; those template names are
defined in the
[pinned implementation](https://github.com/deepseek-ai/DeepGEMM/blob/8b1392b978f5a03c828dd1711090d7fb50958b8a/deep_gemm/include/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh#L29-L47).
Together with normal-run byte equality, this is insufficient to apply the
reporter's FP4-misinterpretation explanation. It does not rule out another bug
in the shared kernel. Operators reusing this instantiation need the same gate.

## Bounded diagnostics, not relaxed acceptance gates

1. The completed `--check-bulk-copy no` experiment above kept the binary and
   inputs fixed. Its documented default is `yes`, described for Hopper
   `cp.async.bulk` checks; the manual does not promise which SM12x patches this
   toggles. Failure in both arms does not locate or absolve TMA instrumentation.
   [NVIDIA option definition](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#command-line-options)
2. The completed 100-call `--tool racecheck` run above sought shared-memory
   hazards across repeated stage reuse. Racecheck checks shared-memory hazards,
   not memory-access validity; its clean result remains separate.
   [NVIDIA racecheck scope](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#what-is-racecheck)
   This run selected the existing GEMM using
   `--kernel-name kns=sm120_fp8_fp4_gemm_1d1d_impl`; NVIDIA documents that only matching
   kernels are checked. Quantization still executes, but is outside this check.
   [NVIDIA kernel-filter semantics](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#specifying-filters)
3. Keep full raw comparisons, nonzero application exits, logs, module/tool
   hashes and trial order for both arms. A changed failure frequency only narrows
   sensitivity to instrumentation or timing; it does not distinguish a latent
   kernel race from a tool defect. Neither a reduced-check PASS nor the rejected
   warp-sync candidate closes the default-memory/numerical gate. Preserve the
   reproducer for an upstream report; do not change production math, toolchain,
   reference pins or acceptance thresholds on this evidence.

## Completed diagnostic: failure-only static snapshot

The **old, pre-snapshot version** of the
[native probe](../../runtime/backends/glm_moe_dsa_resident/q_b/tools/native_probe.cpp)
drained and captured workspace/Q at its then-lines 129–139, then threw on mismatch
at 141–152. That version skipped its full readonly check at 156–162 on precisely
the failing samples. Those older samples established exact post-launch FP8/scales,
but not unchanged device W/SF/input. This observation gap motivated the completed
diagnostic below; it is not a description of the current failure path. The
[Plugin](../../runtime/backends/glm_moe_dsa_resident/q_b/src/plugin.cpp), lines
169–200, still submits quantization and GEMM on the same stream.

Main added only post-failure host diagnostics, keeping the production Plugin and
both cubins frozen. The original 69,760-byte first/current pair was preserved;
there were no more launches, poisoning, uploads or frees before these checks:

| Read after the captured mismatch | Bytes | Existing 64 KiB chunk calls |
| --- | ---: | ---: |
| Normalized BF16 input | 4,096 | 1 |
| Complete FP8 W | 33,554,432 | 512 |
| Complete packed W scales | 262,144 | 4 |
| Same Q allocation again, without an intervening write | 32,768 | 1 |
| Total additional DtoH | 33,853,440 | 518 |

The diagnostic reused already allocated CPU chunk/output buffers: **zero
additional kernel launches and zero allocations**. It recorded completed ranges,
equality and differing-byte counts, without dumping unchanged readonly payloads.
All added calls occurred after the original symptom. Nonzero exit and no success
receipt remained mandatory even when every reread passed; a failed CUDA copy
would be an incomplete observation, not equality.

The [archived readback diagnostic](../../reports/glm53-753b-plan-review/q-b-failure-readback-diagnostic.json)
has SHA `46c4be1c70ed57ee43bcf3da0ce7dde999fb8c09947e4f81d2156bbd198e5db0`.
It binds probe source
`b1b5d3935a46641c1e580af4c4796ff3a81c9de36fe48933cabc998378ef5749`
and binary `48c3763de03f2334d62db2fbcc77d22aebcb4d2a9f0ff23b88ccf68fba70e9f6`.
Its fifth fresh process failed in exact-size mode 1, iteration 28:

- The second Q read was byte-identical to the captured failing Q.
- All 33,820,672 readonly bytes were rechecked with zero changes; the complete
  FP8 input and 64-byte scale still matched the reference.
- Q remained finite with cosine `0.9999999980828297`, NRMSE
  `0.00006192209411920402` and max-absolute error `0.0048828125`. The recorded
  model-mathematics thresholds passed, but same-call repeatability failed;
  memcheck's zero errors/leaks did not override exit 1 or `accepted: false`.

This observed the third branch below: it excludes only persistent readonly
operand changes as the explanation at this sampled boundary. It does not exclude
transient reads, TMA/shared-memory/register behavior, MMA/output stores or tool
effects, and establishes no root cause. No further experiment is prescribed here.

- **Q reread changes:** output/readback is unstable even without another kernel;
  do not fit the first snapshot as a trustworthy GEMM result. This alone does
  not separate device storage, transfer, host observation or instrumentation.
- **Q stays identical, any readonly bytes change:** the unchanged-operand
  hypothesis fails at the sampled readback boundary; retain the affected range.
  A host readback alone does not locate the discrepancy in physical device
  storage versus transfer/observation, or identify its writer/tool.
- **Q stays identical, all readonly bytes match:** reject the narrow hypothesis
  of persistent global operand corruption in that run. Transient execution-time
  reads, shared memory/registers, MMA, output stores and tool behavior remain
  unresolved; this is not a memory or model acceptance PASS.

This note changes no executable code, tool installation, frozen numerical
receipt, Plugin contract or runtime architecture.

## Rejected diagnostic: traditional versus extended launch API

The [six-pair launch-API diagnostic](../../reports/glm53-753b-plan-review/q-b-launch-api-negative-diagnostic.json)
changes only the GEMM submission from `cuLaunchKernel` to `cuLaunchKernelEx`
with zero attributes. Module loading, cubins, arguments, allocations, quantization
and the failure-readback harness stay fixed. **A fails 5/6; B fails 3/6.**
Main independently reread all 12 raw results and logs: all eight failures retain
exact FP8/full 64-byte scales, stable failing Q and unchanged complete readonly
operands. Each failing Q still meets the frozen mathematical tolerances, but
same-input repeatability fails. The report SHA is
`6a95ba5ee38974b716e5f99dd9c8e53fe4befaf830baedfc0f47991e028345ea`.

The traditional launch API is not necessary for the symptom. These small counts
do not establish a reliability improvement; the candidate is not adopted and
the default-memcheck gate remains open.

## Rejected diagnostic: original captured cubin versus AOT rebuild

The [next fixed six-pair experiment](../../reports/glm53-753b-plan-review/q-b-original-cubin-negative-diagnostic.json)
keeps that original Plugin, traditional launch API, quantizer and harness;
only the GEMM cubin changes. The rebuild (`6af71234…`) fails **3/6** and the
unmodified, original-reference cubin (`0f23ad47…`) fails **4/6**. Report SHA:
`660daa9579db37bbbfdf159e3e33d489bff8eb38cc0c4108f89702cd72c63fc6`.
Main independently rechecks all 12 raw outputs/logs: all seven failure snapshots
retain exact FP8/full scale, stable Q rereads and unchanged readonly operands.

The Mirage recompilation/naming difference is therefore not necessary for this
symptom in this harness. This does not prove an upstream framework invocation
fails, nor distinguish a kernel/tool/runtime cause. Neither cubin is newly
qualified; no production code or numerical gate changes follow.

## 2026-09-06 addendum: standalone tool-version A/B research

Sources checked at **2026-09-06 02:37–02:43 UTC** (10:37–10:43 Singapore).
This append-only research used the `research` skill and only NVIDIA documentation,
download metadata, developer-forum posts and NVIDIA-owned repository issues.
No GPU/SSH commands, installation, deployment changes, recompilation or numerical
reference changes were performed. Downloaded archive streams were inspected and
hashed without extracting files onto disk or running their executables.

### New local evidence changes the earlier boundary

The earlier statement that an upstream framework failure had not been established
is now superseded by a new, separately recorded observation. The original
`vllm.utils.deep_gemm.fp8_gemm_nt`, with **no Mirage Plugin loaded**, failed at
iteration 85 on a nondefault stream (`flags=1`). Actual Package W/SF and frozen
FP8/full 192-byte scale were retained. The first FP32 split changed at 15 elements,
rows 112–126; BF16 output changed at those rows; complete readonly operands stayed
exact. Thus neither Mirage loading nor the second split/final partial-M tile is
necessary for this symptom. This still does not identify a kernel, driver or tool
root cause.
[Upstream receipt](../../reports/glm53-753b-plan-review/qkv-upstream-repeat-nondefault-failed.json),
[independent raw audit](../../reports/glm53-753b-plan-review/qkv-upstream-repetition-failure-audit.json).

The audit SHA is
`4536f6921b23cbeade31b63d571c0161bd3fcdb78697db3a4b398b36035b0830`;
the upstream receipt SHA is
`27630c2df295538b85dcc876ea87e7f2641c42da3451f6881b65d009ae7f5a4a`.
This particular failed process reports **20,971,520 bytes in three shutdown
leaks**, not the 52,428,800-byte total from Main's earlier numerical-exact Python
run. Neither result is a clean memory gate. Keep shutdown-leak errors separate
from the independently observed wrong partials; do not relabel either as a PASS.

Main reports the target driver as **580.173.02**, GB10/SM121, Linux aarch64.
NVCC remains **13.0.88** and the image/runtime/operands stay frozen for the
proposed comparison.

### Available versions: distinguish GA, preview and component version

NVIDIA's archive currently labels **CUDA 13.3.1** the latest release and lists
**13.4.0 Developer Preview** separately. The following are independently
downloadable **linux-sbsa** components, the ARM64 SBSA package variant, not the
Windows ARM64 or Jetson-specific package.
[Official release index](https://developer.nvidia.com/cuda-toolkit-archive),
[Linux architecture naming](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#system-requirements).

| Channel | Verified package | CLI version string in archive executable | Published metadata |
| --- | --- | --- | --- |
| Latest GA | `cuda_sanitizer_api` **13.3.75**, 7,652,080 B | **2026.2.1.0**, build **38334959** | CUDA 13.3.1 manifest release date 2026-06-29 |
| Newest located preview | `cuda_sanitizer_api` **13.4.46**, 7,609,432 B | **2026.3.0.0**, build **38501229** | CUDA 13.4.0 manifest release date 2026-07-13; archive catalog modified 2026-07-17 |

These CLI identities were read with `tar -xO .../compute-sanitizer | strings`,
not by executing ARM64 binaries. The component/API numbers are **not** CLI
versions. The preview executable's `public-release` string does not change the
Toolkit's explicitly documented Developer Preview status.
[GA manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.3.1.json),
[preview catalog](https://packages.nvidia.com/bin-archive/linux-sbsa/preview/),
[preview status](https://docs.nvidia.com/cuda/developer-preview/13.4/cuda-toolkit-release-notes/index.html).

GA download and identity:

- [Standalone component archive](https://developer.download.nvidia.com/compute/cuda/redist/cuda_sanitizer_api/linux-sbsa/cuda_sanitizer_api-linux-sbsa-13.3.75-archive.tar.xz).
- SHA-256, independently checked against the complete downloaded stream:
  `2119f246c71e54bffb7b3dd4d379ea94b37c66e8c0128e457366fcdb5a98f4cf`.
- Executable within the archive:
  `cuda_sanitizer_api-linux-sbsa-13.3.75-archive/compute-sanitizer/compute-sanitizer`.
  Its directory also contains the injection and sanitizer shared libraries;
  retain that directory as a unit, not just the executable.
  [GA component listing](https://developer.download.nvidia.com/compute/cuda/redist/cuda_sanitizer_api/linux-sbsa/).

Preview download and identity, recorded for completeness rather than silently
substituted for GA:

- [Preview download entry](https://developer.nvidia.com/cuda-13-4-0-download-archive).
- [Release manifest index](https://packages.nvidia.com/bin-archive/release/cuda/releases.json)
  → [content-addressed 13.4.0 manifest](https://packages.nvidia.com/bin-archive/release/cuda/SHA256/43d38a6f36b78a7f9406bcd46b3c012055633137aaf8892c016a74641e73a3da-redistrib_13.4.0.json).
  Manifest SHA-256 was checked as
  `43d38a6f36b78a7f9406bcd46b3c012055633137aaf8892c016a74641e73a3da`.
- [ARM64 SBSA preview archive](https://packages.nvidia.com/bin-archive/pool/linux-sbsa/5B515474-7E78-11F1-8656-C51E4F4B317F/cuda_sanitizer_api-linux-sbsa-13.4.46-archive.tar.xz).
  Its independently checked SHA-256 is
  `880b5165f88318599c037730b62ceca7db2a0a7b24dc34ebed00acd784459209`.
- NVIDIA documents detached manifest-signature verification before trusting its
  checksums. No signing key was imported and no signature verification was
  performed in this research; HTTP retrieval and matching hashes are the checks
  actually completed. [Manual archive verification](https://packages.nvidia.com/bin-archive/).

NVIDIA documents component tarballs as redistributable payloads, **not installers**.
They permit selecting the sanitizer component without selecting a new compiler,
cudart or driver package; they do not themselves prove runtime compatibility.
[Component archive format](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#tarball-and-zip-archive-deliverables).

### Compatibility: what is supported, and what remains unknown

1. **Newer sanitizer versus older application is a supported usage pattern.**
   NVIDIA support states that the sanitizer shipped with CUDA 12.3 can check an
   application not built with CUDA 12.3, while requiring a sufficiently recent
   driver. The same thread specifies R525 for sanitizer 2023.3. That is primary
   evidence against requiring an application rebuild; it is **not** a 2026.2.1
   or 2026.3 minimum-driver statement.
   [NVIDIA support, 2024-02-06, posts 8 and 10](https://forums.developer.nvidia.com/t/is-compute-sanitizer-compatible-with-nvdec/282064/8).
2. **R580 is a general CUDA 13.x floor, not an explicit sanitizer guarantee.**
   NVIDIA's minor-compatibility table gives CUDA 13.x a minimum of R580, with
   limitations for newer driver-dependent features and PTX. CUDA 13.3.1's
   corresponding Toolkit driver is 610.43.02. These are distinct tables; neither
   establishes that every 2026.2.1 instrumentation path works on 580.173.02.
   [Compatibility rules](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html),
   [Toolkit driver table](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-driver).
3. **Specific combination remains unverified:** no reviewed primary source
   explicitly certifies sanitizer **2026.2.1.0 or 2026.3.0.0 + GB10/SM121 +
   R580.173.02 + the frozen CUDA 13.0 image**. The preview notes allow existing
   CUDA functionality on compatible existing drivers but require newer support
   for new features/platforms and say full validation is incomplete. Do not
   upgrade the driver, add a compatibility UMD, replace cudart, or change NVCC to
   make this experiment run; a compatibility failure is a separate outcome.
   [Preview compatibility and limitations](https://docs.nvidia.com/cuda/developer-preview/13.4/cuda-toolkit-release-notes/index.html#driver-compatibility).

### SM12x MMA/TMA coverage and related issues

- The GA support table covers Linux aarch64/SBSA and SM7.5+, hence SM12x at the
  architecture level. Its 2026.2 entry expands memcheck's TMA-load checking;
  2026.2.1 fixes a `cp.async.bulk`/`ignore_oob` false positive. Neither entry
  promises a fix for silent FP32/BF16 changes in block-scaled MMA. As already
  noted above, the older `cp.async.mbarrier.arrive` wrong-result fix was
  **racecheck**, not memcheck. The 2025.4.1 Python memory-leak fix also does not
  establish that Main's distinct shutdown allocations are a tool leak.
  [GA release notes](https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html).
- The **2026.3 preview** notes Blackwell device-crash fixes, an aarch64 TCMMA
  guardrail-reporting crash fix, and improved `ignore_oob` handling. It does not
  identify this silent-numerical symptom or state which Blackwell crash fixes
  apply to this instruction sequence. No such equivalence is inferred.
  [Preview sanitizer release notes](https://docs.nvidia.com/cuda/developer-preview/13.4/compute-sanitizer/ReleaseNotes/index.html#updates-in-2026-3).
- The manual's MMA-specific controls remain scoped to **SM90a `wgmma`** and
  **`tcgen05.*` tensor-memory guardrails**. No reviewed manual or release entry
  specifies a per-instruction coverage/known-defect matrix for
  `mma.sync.aligned.kind::mxf8f6f4.block_scale` on SM121. That exact coverage is
  **unknown**, not unsupported by deduction and not guaranteed by SM12x support.
  [MMA option scope](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#command-line-options),
  [tensor-memory scope](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#tensor-core-mma-guardrails).
- Closely named reports are not matching root-cause evidence. NVIDIA/CUTLASS
  issues #2905/#2906 describe reporter-attributed TMA/scale alignment crashes on
  Windows RTX5090/CUDA13.1, with explicit misalignment failures and different
  CUTLASS mainloops. They do not document memcheck-induced silent DeepGEMM
  corruption. [#2905](https://github.com/NVIDIA/cutlass/issues/2905),
  [#2906](https://github.com/NVIDIA/cutlass/issues/2906).

The bounded searches included official Compute Sanitizer forum queries for
`wrong results`, `incorrect results`, `corruption`, `block_scale`, `Blackwell`,
`SM120`, `580`, and newer-tool/older-CUDA compatibility, plus NVIDIA/CUTLASS
issue searches. No reviewed primary report identifies this exact memcheck-only
block-scaled-MMA failure. Search absence cannot establish that the tool is free
of defects; the new upstream reproducer also does not by itself establish a
tool defect.

### Minimal proposed A/B: fixed program, isolated tool directories

This is a **diagnostic recommendation, not executed here and not an adoption**.
Start with A = existing **2025.3.1.0**, B = latest GA **2026.2.1.0**. Keep preview
2026.3 as a separately labeled follow-up, not a third silently mixed arm.
After separately authorized staging of the complete component directory, expose
it read-only inside the unchanged pinned image. Invoke its absolute executable
path; do not change `PATH`, `LD_LIBRARY_PATH`, `/usr/local/cuda`, the image,
system packages, driver or deployed tool installation.

Before sampling, record both CLI `--version` outputs, executable/injection-library
hashes, the frozen application/cuBIN/input/reference hashes and actual driver.
Verify B can initialize and instrument that application on the unchanged driver.
`--version` alone is not a driver/GPU compatibility check. Driver/API/injection
failure means **unsupported or unresolved tool setup**, not a numeric PASS and
not permission to change the environment.

For the existing stdin/stdout native QKV failure-pair harness, the following
shell outline performs six fixed alternating pairs; all four paths must identify
already staged, authenticated artifacts. It does not rebuild the program.

```bash
# Run in the unchanged pinned image after artifact/driver checks.
# Supply absolute paths; this block is a proposed invocation, not a new script.
qkv_cs_a=/opt/compute-sanitizer/compute-sanitizer
qkv_cs_b=/work/cs-2026.2.1/compute-sanitizer/compute-sanitizer
qkv_probe=/ABSOLUTE/PATH/TO/FROZEN/native_probe
qkv_input=/ABSOLUTE/PATH/TO/AUTHENTICATED/input.bin
qkv_results=$(mktemp -d /work/qkv-tool-ab.XXXXXX)
"$qkv_cs_a" --version
"$qkv_cs_b" --version
qkv_run=0
for qkv_arm in A B B A A B B A A B B A; do
  qkv_run=$((qkv_run + 1))
  qkv_tool=$qkv_cs_a
  if [ "$qkv_arm" = B ]; then qkv_tool=$qkv_cs_b; fi
  if "$qkv_tool" --tool memcheck --padding 128 --leak-check full \
      --error-exitcode 99 --log-file "$qkv_results/$qkv_run-$qkv_arm.memcheck.log" \
      "$qkv_probe" < "$qkv_input" \
      > "$qkv_results/$qkv_run-$qkv_arm.raw" \
      2> "$qkv_results/$qkv_run-$qkv_arm.stderr"; then
    qkv_rc=0
  else
    qkv_rc=$?
  fi
  printf '%s\n' "$qkv_rc" > "$qkv_results/$qkv_run-$qkv_arm.exit"
done
```

Use each tool's matching injection libraries, with no pre-existing override that
points B back at A. Do not add launch serialization, kernel filters, disabled
bulk checks, suppressions or compiler instrumentation. NVIDIA documents runtime
checking without special compilation flags; `--injection-path` controls injected
libraries, and default standalone launches are nonblocking. Identical explicit
CLI flags still include version-specific default/checker changes; record them as
part of the tool-version treatment rather than claiming identical instrumentation.
[Invocation and options](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html).

Compare every success's 38,016 bytes against the frozen reference and decompose
every 76,032-byte rejected pair into FP8, full scale, gaps, both FP32 planes,
combined BF16 and split outputs. Record incomplete raw output as incomplete, not
equality. Classify application/numeric failure, access errors, shutdown leaks and
tool-initialization failures independently. Preserve all logs and exits. A
numerical-exact Python run with shutdown leaks is still not clean memcheck.
If the original upstream Python reproducer is used instead, freeze that same
script/DSO/cuBIN/stream/allocator policy in both arms and keep its existing raw
audit; do not substitute the native harness within a pair.

Any finite number of B passes is a bounded observation, not proof of a repaired
tool or a correct kernel. A/B sensitivity alone cannot distinguish a timing-sensitive
kernel defect from instrumentation behavior. The existing default-tool failure
evidence and all acceptance gates remain intact.

### Main's subsequent GA experiment (separate from the research above)

Main independently checked the GA archive checksum and staged its complete
component directory in a private temporary location on Head. The CLI reports
2026.2.1.0/build 38334959. The fixed native QKV program actually ran on
580.173.02 with the unchanged CUDA 13.0 image; its initial 100-call smoke was
byte-exact and reported zero errors/leaks. This verifies that specific invocation,
not all compatibility/features promised by a general support table.

The extended, counterbalanced twelve-pair test nevertheless failed **2/12 in
both arms**. Each failed run retains the original first/current pair, unchanged
FP8/full192-byte scales, changed FP32/BF16 values and zero tool errors/leaks.
The GA tool is therefore not adopted as a fix. No compiler, driver, runtime,
kernel or numerical reference was changed; all gates remain open.
[Measured A/B](../../reports/glm53-753b-plan-review/qkv-sanitizer-version-negative-diagnostic.json),
[tool file ledger](../../reports/glm53-753b-plan-review/compute-sanitizer-version-files.json).
