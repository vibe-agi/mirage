# w13 stage-release A/B — fixed repeat gate passed

Date: 2026-09-08. C4 remains open. This is a correctness experiment, not a
performance result. The old nine-trial failures and original bundles remain
unchanged. No full Build or 65-position execution is authorized by this report.

## Frozen intervention

The only kernel-source change is the reviewed 93-byte math-thread stage-release
barrier insertion in `deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh`.
The complete 857-file include inventory, NVCC/source/cwd/seed, launch geometry,
input artifacts, original numerical profile and reference remain fixed.
w2 retains its corrected **64-byte** input-scale artifact; w13 retains **192 bytes**.

| Identity | Control | Stage-release candidate |
|---|---|---|
| w13 child receipt | `5306105b4041e7766b9caba66a21dd9843b876582f33f6eeb418943570494e2e` | `264a7e48d096fc2dc7aaea03c47391fff32e3c745e568c2979c4832df69b4532` |
| w13 cubin | `86d63f149bde7b141fe4535587a1866cf27daf30c7bf96ee0cffc07029235e15` | `80e27e250d84e54da3abc1e629cc0f8fbee03a901a390dbdd815a77172a09527` |
| New routed root | `1074f36e0e64444465710cdcb74133d86da38c0cf96381e9654925950054b7e9` | `f62eb5a67fb7d3bbf69b09e1ec70264c0d0d5235e0a889b3fd449faacf47476e` |

Unchanged w2 child: `5a0aa41d15b13b38b6f5c16e26544457b976566e4ee3a74d7fa10506910523eb`.
Unchanged glue cubin: `a865cba4c8ece5d61bfa46940bfb85653a9f64d480b103d7c88f19f214f60030`.
Each w13 variant was compiled twice independently, with full cubin byte equality,
exactly one sm120 ELF, one original CUDA entry and no PTX. Glue was independently
compiled twice by the existing rooted freezer, retaining its three original entries.

Main rehashed every retained artifact and both recipe/child closures; independent
review also rehashed 122 compile artifacts, 32 root artifacts and all license copies.
The private offline compiler coordinator is SHA
`ed585230429b217df440575b96a871155e9db796bbfe02790298018a439c3a95`.
It executes authenticated helper bytes directly and kills/reaps an already-started
compiler when writing its start receipt fails (real-child regression: red, then green).
All four native tools are bound, including CUDA's `nvvm/bin/cicc`.
Earlier rejected compile attempts remain unpromoted: PTX-absence text was on stderr;
the actual 69,553,520-byte cicc exceeded the initial 64 MiB read bound. Only the
native-tool read bound changed to 256 MiB; metadata bounds were not relaxed.

## Single-projection numerical gate — passed

Each variant ran in Release, ASan/UBSan/LSan and device memcheck: six executions.
All have **4096/4096 BF16 elements bit-exact**, cosine=1, max_abs=0, with the
unchanged official Expert Block `641c23a5…` and original upstream expected bytes.
Output SHA: `406df09da455b91adbc2a38b955b1ec934c2229a28a2564277d7df27f5a06c9b`.

Weight and weight-scale use separate exact-size allocations (`--operand-views`);
11 invalid descriptors are rejected per run. Both device logs contain exactly
one zero-error and one zero-leak summary; all six stderr logs are empty.
Fresh standalone Driver Release and sanitizer builds each passed 2/2 actual CTests.
These results do not establish complete Expert/Runtime repeatability.

## Fixed complete-Runtime experiment — passed for the candidate

Unchanged C3 Model/Plan/Binding/Activation, all 256 layer3 Experts, and unchanged
stress binary `e24d6b38074f03685b481105debed36da9b629ed7e2266c9e8211e2461f2ed4d`.
The same variant w13 is used by both shared and routed branches; w2 stays original.
The coordinator `ec338596365069e485c093a55be0983bf81b26ce9fc05463ada6472db4353fb7`
interleaves control/candidate eight times each, 32 Sessions/reset pairs and at most
64 p0 steps per process. All run under the same memcheck `--padding 128` settings.
Every failure is retained; no retries are substituted for failed scheduled runs.
Invalid process/device evidence stops the remaining schedule, marked unattempted.

All 16 scheduled processes completed, with no timeout or invalid device evidence:

| Variant | 64-step consistent processes | Repeat differences | First frames equal to the frozen reference |
|---|---:|---:|---:|
| Control | 2/8 | 6/8 | 7/8 |
| Stage-release | 8/8 | 0/8 | 8/8 |

The candidate completed **512 p0 steps**, 256 Session lifecycles/reset pairs.
All eight retained frames match all 35 upstream roles exactly; the native binary
compares every subsequent frame and defined workspace against its first frame.
Main independently authenticated the raw logs, actual PID/argv and artifact hashes,
and all candidate producer/consumer pointers, streams, epochs and `37→49` order.
All 16 device logs contain exactly one zero-error and one zero-leak summary.

Control-04's **first frame was already wrong** (first packing difference:
layer3 hidden byte46); its second frame after reset returns to the exact reference.
Its `changed_roles=[]` describes that second frame versus the frozen reference,
not equality between its two frames. The first frame was not used as ground truth.
Its failure and all other
control failures remain in the [independent raw audit](w13-stage-release-ab.json),
SHA `44233088973b24fb020124298592861d15d6523a217bf9129f6db8e738be7213`.
Coordinator receipt: `e0e8ff52e34b83a36fff7614a9917be3c7098d3086c0be7d7c9f96805775e183`.
Independent review reran the auditor byte-for-byte and separately reclassified
all 16 original raw/log sets, including this control-04 distinction.
The first local archive read began before transfer completion and was rejected;
the partial local copy was retained, then the completed archive was re-extracted
and audited. No GPU run was retried or replaced because of that copy failure.

This supports using the stage-release w13 bundle for the next correctness gate;
it does not prove a precise hardware micro-cause or stability for untested shapes.
Within-process repeat consistency alone would not be sufficient; the independent
upstream checks above are required.

## Normal p0 regressions — passed

The normal target removes the additional workspace snapshot observer but retains
the original 35-role observer. Release, ASan/UBSan/LSan and device memcheck each
completed **four complete prefix steps across two Session lifecycles/reset pairs**.
All three 974920-byte outputs exactly match the frozen reference, SHA `f28e5fc3…`.
Actual layer2→3 producer/consumer pointer, stream, epoch, 8192-byte buffer and
`37→49` order close in all 12 observations; reported platform resources retire.
The device log has exactly one zero-error and one zero-leak summary. This is not
the complete 96 GiB resource ledger, which remains open under C1.

Fresh Release and sanitizer full builds each passed **47/47 actual CTests**.
Main retained and rehashed the 585-file source snapshot. Native/runtime/build
code matches the reviewed repository; two older offline capture Python files in
that snapshot are unused by the build and native execution. Numerical comparison
uses the authenticated current capture producer `4798b787…` and reference `b614d6ce…`.
This distinction is explicit in the [normal p0 audit](w13-normal-p0.json), SHA
`5cc4bc2bf2fe9d244c0ea3daa072eaf2887986370bee2cbafece13372c9c1d7c`.
The full retained audit (including its source-file map) is
`9f4b2e6dccbe165eb29e3fba6952c3f2ddae2a79f21511e6e266734ace5f11b0`.

**p0 is accepted; C4 is not.** Next is actual empty-KV positions 0..64 with
the same frozen arithmetic and all required branch references, then prefix0..6.
Do not call repeated p0 execution a sequence, a full 78-layer run or generation.

Artifacts: Head `/tmp/mirage-w13-stage-ab.U9hg2o`; Main copy
`/private/tmp/mirage-w13-ab-evidence.OoXSPo`; normal runs are also on Head under
`/tmp/mirage-w13-p0-regression.sGSMzB`. Old evidence is not overwritten.
The patch is an empirically tested candidate, not yet proof of a specific hardware
pipeline failure. Public ABI/package versions remain v1; no commit or push.
