# Native GLM engine (RED-SNOW 5.3 Flash on the four Sparks)

A TP4 engine for the RED-SNOW 5.3 Flash checkpoint that the sglang service runs (glm5_next: mHC, KDA + DSA attention,
288-expert MoE; ModelOpt FP8), with the native DFlash2 drafter, and an OpenAI-compatible front that stands in for the
sglang service on the same port, key and model id. Plan, measurements and history: `docs/plans/glm-red-snow-native.md`.

## Files

| File | What it does |
| --- | --- |
| `engine.cu` | The engine: per-rank shards, one CUDA graph per step (1 / 16-row prefill spans, the verify step), RDMA gather for the TP reduction, the DFlash2 drafter, batch benchmarks, `--serve-session` (cursor protocol on stdin / stdout or `--serve-socket PORT`). `--prefill-chunk N` (batch only, default off; FP8 or NVFP4 experts): the forced prefill runs N-token chunks through the grouped-GEMM MoE (`moe_gemm.cu`, NVFP4: `fp4moe.cu`'s grouped kernels) instead of N/16 execR spans — attention / mHC / the TP gather stay per 16-row sub-span, only the MoE batches, so each expert loads once per chunk. The per-position output is bitwise identical to the span path (FP8: measured, argmax 0 diffs / max \|d logprob\| 0 at 7K and 24K; NVFP4: by construction and offline checks, the GPU gate pending). Prefill-only benchmark: no drafter/decode, last < 16 prompt tokens skipped. |
| `backend/cuda/moe_gemm.cu` | Grouped-GEMM MoE for large prefill chunks: route all chunk tokens, permute by expert into padded 16-row groups, stream each expert's gate/up/down once, then a per-token combine that replays `moe_down_rows`' exact fmaf chain (ascending expert id, shared last). Gated bitwise against `moe_rows` in `fp8t_test.cu`. NVFP4 experts (roadmap 2b): `mirage_glm53_moe_gemm_prep_fp4` (the same layout, `fp4_down_rows`' coefficient `gs_down * w`) + `fp4moe.cu` `mirage_glm53_moe_gemm_fp4` (`fp4_gate_up_rows` / `fp4_down_rows` with the group's gathered tokens as rows) + the shared combine; `fp4_test.cu` gates it bitwise against `moe_rows_fp4` (GPU), `fp4_grouped_cpu_test.cpp` emulates both paths lane by lane (CPU). |
| `backend/cuda/entry_ring.cu`, `backend/include/.../entry_ring.h`, `backend/tests/entry_ring_test.cu`, `entry_ring_model.py`, `entry_ring_sass_guard.py`, `sass_identity.py`, `sass_tools_test.py`, `entry_ring_sites.py`, `glm_service_test.sh` | Memory M1 (`docs/plans/glm-memory.md` section 2; `MIRAGE_GLM53_IDX_RING=1`, default off): each slot keeps its indexer entries in a 32-row ring per DSA layer, every row tagged with its position, instead of the [T][257] table (-5.93 GB per 1M slot per rank). The kernels are step.cu's pair but for the row address and the tag check (a mismatch fails closed); snapshots and prefix copies carry the ring. Gate K-M1 (`entry_ring_test`, one GPU): the ring pair == the table pair bit for bit, and its negative controls trip with the exact record. The host model checks the ring against the table under the engine's control flow; `entry_ring_sass_guard.py` (run by `build.sh`) checks the ring kernels' FP mix; `sass_identity.py` compares two SASS listings function by function (O-SASS-1); `sass_tools_test.py` makes both fail on listings they cannot parse. `entry_ring_sites.py` (run by `build.sh`) requires every entry / pool-key pair of `engine.cu` to go through `index_entries` (a merge that calls the table pair elsewhere fails the build). `glm_service_test.sh` checks, offline with an ssh shim, that `glm_service.sh`'s `TEST_ENV` (HASH_SERVE, IDX_RING_TRIP: test stacks only) reaches every rank and is refused for the production prefixes. |
| `glm_front.py` | OpenAI API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`): the model directory's `chat_template.jinja`, `enable_thinking` on by default, sglang's `glm45` reasoning and `glm47` tool-call parsers (vendored: `glm_parsers.py`), the sampling parameters (`--sampling-defaults`). `front_sampling_test.py`: its parameter mapping and wire, on CPU with the sglang imports stubbed. |
| `glm_parsers.py` | SGLang 297e54f's glm45 reasoning parser, glm47 tool-call parser and `Tool` model as the front uses them (roadmap #6), cut verbatim from the upstream files; the deviations and the license record are in its docstring and `third_party/sglang/`. Ships next to `glm_front.py`. |
| `parser_parity.py`, `front_replay.py` + `replay_engine.py`, `env_parity.py`, `sf_requests.py` | Roadmap #6's evidence: `glm_parsers.py` against sglang itself (an AST check against the upstream files; a behaviour corpus through the front's call sequence, stream splits at every boundary, real token splits; mutants), the whole front over HTTP with scripted engine tokens (old against new), the environment's digests (tokenizer, chat template, canvases, packages; old image against new), and the GPU window's request set. |
| `Dockerfile`, `image_build.sh`, `requirements.glm.txt`, `image-inputs.tsv` | The Mirage GLM image (roadmap #6): nvidia/cuda:13.0.1-base-ubuntu24.04 (Mirage's DeepSeek base) + rdma-core 50.0-2ubuntu0.2 + CPython 3.12.16 (python-build-standalone 20261110) + the front's 40 wheels at the sglang image's versions; fetched and hash-checked on one host, built `--network none`, self-tested before it is tagged (`image_build.sh tag` = `glm_service.sh`'s `IMAGE` default). |
| `backend/cuda/sample.cu`, `backend/include/.../sample_core.h` | Sampled decoding (roadmap #2): the verify rows' M7 parameters, the full-row exchange (≤ 6-row chunks: the RDMA ring's 1 MiB slot), the assembly, the acceptance walk, the one-row tail, the lockstep digest. `sample_core.h` is host / device, shared with the CPU tests. The draws are DeepSeek's M7 sampler (`runtime/backends/deepseek_v4_ffn/src/sampler.cu`, compiled in unchanged). |
| `backend/tests/sample_host_test.cpp`, `sample_test.cu`, `m7_ref.cpp`, `m7_reference.hpp` | Sampling tests: CPU (Philox, the host M7 definition, chi-square, the core indexing and stop rule, a Theorem-2 simulation); one GB10 (device sampler vs the host definition, an emulated TP4 verify); `m7_ref` checks every draw of a dumped row and its chi-square (gates 1 / 4). |
| `serve_paths.py` | Sampling's serving contract: the same prompt and seed through the multi-token prefill and the one-token verify path, a continued session, a recompute. |
| `fake_engine.py`, `front_smoke.py` | A cursor-protocol stand-in for the engine (stdio or TCP; draws a pure function of prefix, parameters and position) and the pre-deploy smoke of the real `glm_front.py` in the service image against it, CPU only (sampling parameters, headers, echo, metrics, both `--sampling-defaults`, the kill switch). |
| `glm_service.sh` | The service as containers the monitor can start and stop: `release`, `create fp8\|nvfp4`, `start`, `stop`, `status`. |
| `glm_media.py` | Image input for the front (roadmap #4): torch-free preprocessing (Pillow + numpy; the transformers Glm5NextImageProcessor canvas, sglang's EXIF / alpha handling), the torchvision-equivalent pixel_values (the native tower's spec), message conversion, prompt expansion, media keys. Ships next to `glm_front.py`. |
| `backend/include/.../media_core.h`, `backend/tests/media_core_test.cpp`, `media_session_test.cpp` | The engine's media bookkeeping (SHA-256, identity registry, placements, staging plan, `SlotMedia`) and its CPU tests (the second drives it through the real `SessionEngine`). |
| `vision_corpus.py`, `vision_ref.py`, `vision_prompts.py`, `vision_tf.py`, `serve_media_client.py`, `quality_gate.py`, `media_preproc_test.py`, `front_media_test.py`, `vision_tools_test.py` | Phase-1 gates: the synthetic corpus and its fixed decision rule, the CPU reference tower with G0 / G0b, prompt rendering, teacher-forced analysis (`--tokens-list --media`), serving checks over the cursor protocol, the HTTP quality gate and report, and their tests. |
| `backend/include/.../slot_core.h`, `backend/tests/slot_core_test.cpp` | Multi-slot bookkeeping (roadmap #3 phase 0): which TP commands carry a slot and their validation on every rank, the snapshot pool the slots share, the per-slot device sizes. The CPU test checks the pool with one slot against the single-slot rule it replaced, isolation between slots on a simulated device, and the sizes. |
| `backend/include/.../joint_core.h`, `backend/cuda/joint.cu`, `backend/tests/joint_test.cu`, `backend/tests/joint_core_test.cpp`, `backend/tests/joint_session_test.cpp`, `joint_profile.py` | 2-way joint verify (roadmap #3 phase 1, `--joint 2`): two slots' verify blocks in one 16-row forward (op 14, four pair graphs; bank 1's per-sequence kernels on a second captured stream, `MIRAGE_GLM53_JOINT_OVERLAP`; the routed FFN as one union or per bank, `MIRAGE_GLM53_JOINT_MOE`). The plan / mask kernels on one GPU; the passenger bookkeeping on the CPU; random schedules through the real `SessionEngine` (joint == solo per slot). `joint_profile.py` attributes rank 0's nsys trace of a `--joint-test` run (components per step, joint minus solo verify). |
| `backend/include/.../idle_core.h`, `backend/tests/idle_core_test.cpp`, `backend/tests/idle_protocol_test.cpp` | Idle-aware waiting (coolidle phase A, `docs/plans/glm-coolidle.md`; `MIRAGE_GLM53_IDLE_PARK=1`, default off): the switches and their start-up refusals, rank 0's input poll timeout (the grace before the idle-entry kOpNop), a follower's action per command, the park bounds, the CPUs kept for the proxies and the `coolidle:` log lines. The gate itself is the ring module's `rdma_idle_gate.hpp`. The CPU test (U5) checks the parsing, the refusals, the poll-timeout table, every opcode's action, the bounds against `park_bound()`'s arithmetic and the lines byte for byte. The protocol model (U4, a model of the verbs code, not that code) runs four ranks over a fake clock with the real gate, park policy and canary, the relay plan and these rules, and modelled proxies, streams and waits: random schedules (collisions after a kOpNop, gaps up to an hour, a killed rank 0, ranks without the switch), the section-11 assertions and a fault self-test per assertion. |
| `serve_sessions.py`, `serve_idle.py` | Phase 0's serving gates: several sessions on their own slots (advances interleaved, or one request at a time), each compared with its solo `serve_client.py` run; sessions parked on slots across idle gaps over 300 s in socket mode. |
| `front_driver_test.py` | The front's `EngineDriver` (roadmap #3 phase 1b; `glm_front.py --max-running`, `--max-queue`, `--queue-deadline`, `--prefill-duty`): one thread multiplexes the requests' cursors over the engine connection on min(the engine's advertised slots, `--max-running` 8); 429 beyond those plus 16 queued (`--slots 2`: 18). CPU tests against `fake_engine.py` with `FAKE_SLOTS`: interleaved requests equal their solo runs, prefill priority and round-robin on the engine's command log, admission (429 / queue deadline 503), cancels, engine death, slot choice, images, the mailbox bound; with `--baseline OLD`, one slot against the front before the driver. |
| `build.sh`, `dev_build.sh` | Build in the PyTorch container on node-0 and copy the binaries to the other hosts. |
| `run_tp4.sh` | One batch run on the four hosts (`--tokens` prompt, `--new` tokens, result JSON with timings and the drafter's confidence log). |
| `serve_tp4.sh`, `serve_client.py` | Serving smoke test over stdin / stdout: four turns (fresh, extend, roll back to a snapshot, recompute); turn 3 must equal turn 4. |
| `shard.py`, `shard_draft.py` | Per-rank target and draft shards (`/home/mirage/glm-native/shards`, `draft-fp8`). |
| `accept.py` | Top-1 agreement with sglang on teacher-forced positions. |

## Decoding

Greedy by default, sampled on request (below). Each step verifies `[last token, drafts]` (`--verify 8`, the drafter's trained block size). The drafter's
probability of each draft sets how many rows are worth verifying (`--verify-tau 0.25`): rows past the cutoff skip the
MoE experts and the attention work, and acceptance stops there. The output equals plain greedy decoding (checked
bitwise against the 5-row and full-width runs). The verify step's tensor-parallel gathers move only the rows before
the cutoff, and `MIRAGE_GLM53_DRAFT_FP4=1` (the service default) runs the drafter's matrices in W4A16 (its precision
only moves the acceptance rate). `--experts nvfp4` requantizes the experts to NVFP4 at load (a
precision change: top-1 agreement with the sglang service 97.6 % vs FP8's 98.9 %); `--experts fp8` keeps the
checkpoint's FP8. Both are supported (user, 2026-11-17: NVFP4 for simpler tasks, FP8 when things get more challenging).

Sampling (roadmap #2 phase 1a, `docs/plans/glm-sampling-design.md`; in the engine builds after acb3189f): temperature /
top_p / top_k / seed with the M7 exact sampler (temperature, then top-k, then top-p on the top-k mass; integer masses;
Philox keyed by (seed, absolute position)). A draft is accepted iff it equals its row's draw, so the speculative output
is bit-identical to non-speculative sampling for the same seed, at any cutoff, verify width or drafter precision, and a
continued session draws what a fresh run of the same prompt draws. The verifying rows' FP32 logits shards are
all-gathered (variant A, `kOpVerifySF`); the first token after a sampled prompt is drawn from the prefill's last row
(`kOpPrefill c[2] = 1`). Greedy requests (temperature 0) run today's graphs and commands unchanged.
`MIRAGE_GLM53_SAMPLING=0` (glm_service.sh `SAMPLING=0`) is the kill switch: no sampled graphs, the engine advertises no
sampling and the front decodes every request greedily. `MIRAGE_GLM53_SAMPLE_CHECK=1` (`SAMPLE_CHECK=1`) adds a lockstep
digest check after each sampled decision. The engine refuses to start when the ranks' sampling, digest-check, grouped
prefill, verify, expert or cutoff settings differ. Builds before roadmap 2b also refuse `MIRAGE_GLM53_PREFILL_CHUNK=1`
with NVFP4 experts; 2b's builds run it on the grouped NVFP4 MoE (below).

Front parameters: `temperature` (absent or < 1e-5: greedy), `top_p`, `top_k` (sglang extra; -1 / 0 off), `seed` (a fresh
random 64-bit seed when absent, returned in the `x-mirage-seed` header). `--sampling-defaults greedy` (the front's own
default) keeps an omitted temperature greedy; `model` (glm_service.sh's default since roadmap #6, the live setting since
275c418f) does what the sglang service did for it (sglang v0.5.23 `--sampling-defaults model`: chat takes
`generation_config.json`'s temperature 0.7 / top_p 0.95, completions 1.0 / 1.0). `SAMPLING_DEFAULTS=` (empty) makes
glm_service.sh pass no flag, for a rollback to a front before 275c418f. Probes that compare outputs therefore send `temperature: 0`, or a fixed seed. An explicitly sampled chat request without top_p gets 0.95 (generation_config, as sglang), a
completion 1.0. `min_p` and presence / frequency / repetition penalties are ignored and counted
(`mirage:sampling_ignored_params_total`), or rejected with `--strict-sampling`. Batch gates: `--sample-runs FILE`
(every run from the same prefilled prompt), `--sample-sweep N --dump-row FILE` (for `m7_ref`), `--sample-bench N`.

## Serving

```
glm_service.sh release            # pin the current build (src/bin/glm_engine, glm_front.py) in release/ on every host
glm_service.sh create nvfp4       # containers glm4-srv-r0..3 (fp8: glm-srv-r0..3), created stopped
glm_service.sh start nvfp4        # or switch from the monitor page (backends mirage-glm-nvfp4 / mirage-glm)
glm_service.sh stop nvfp4
```

Rank 0 runs the engine (`--serve-socket 18999`, loopback) and `glm_front.py` on port 18971 with the API key at
`/home/mirage/glm-native/api-key` (a copy of the sglang service's key file, same owner and mode 600) and model id
`red-snow-5.3-flash-fp8`. Image (roadmap #6): the Mirage GLM image, no sglang (`Dockerfile`); `IMAGE=red-snow-sglang:
v0.5.23-gb10-f07b6da KEY=/home/mirage/red-snow-fp8-deploy/api-key` recreates the stacks as before (the old image runs
either front; the new image only the front with `glm_parsers.py`, which `glm_service.sh create` checks). The defaults
are today's production settings (since roadmap #6: `SAMPLING_DEFAULTS=model MEDIA=1 PREFILL_CHUNK=1 SAMPLING=1`; since
roadmap #3's serving deploy `SLOTS=2`), so a plain `create fp8|nvfp4` reproduces production. A rollback to an older
build passes that build's values explicitly: `SAMPLING_DEFAULTS=` (no flag) for a front before 275c418f, `MEDIA=0` for
an engine before vision P2 (725326e0), `PREFILL_CHUNK=0` for nvfp4 on an engine before 2b, the `IMAGE` / `KEY` above
for a front before roadmap #6, and `SLOTS=1` for an engine before roadmap #3's serving deploy. The
deployed default is FP8 experts (the checkpoint's native
precision, matching the sglang service), cutoff τ=0.35. Two requests run at once (`SLOTS=2`: `glm_engine --slots 2
--joint 2`, roadmap #3, the 2-way joint verify; the front's EngineDriver queues up to 16 more, beyond them 429 with
Retry-After 5); `SLOTS=1` runs one at a time, as before. A request keeps the longest common prefix of
the history of the slot it runs on (the idle slot sharing the longest prefix, >= 64 tokens): the engine snapshots its KDA and drafter state at each request's last prompt token and at the front's
shared-prefix boundaries (end of the system / tools block and of the first user message), so a follow-up turn only
prefills what changed. Context: 131,072 tokens (`CTX`).

The native front also serves `/v1/messages` and `/v1/messages/count_tokens`. On rank 0, the front reads
`glm_front.args` beside `glm_front.py` at startup. The file may add flags absent from the container command.
For screenshot-heavy conversations, append `--max-images 128` to the existing flags. The default is 16.
The front keeps a total budget of 128,000 image tokens. Messages keeps the newest valid images that fit,
using the same placeholders for older ones in both endpoints. Crossing either limit can still change
the historical prefix. Chat Completions rejects oversized requests.

Between long prefill chunks, the front can admit a continuation on another eligible idle slot if it
matches at least 64 tokens, reaches the last turn checkpoint, and has at most 4,096 tokens left.
It gets up to two advances before the older prefill resumes. A replay that needs more than a chunk
yields immediately and loses priority for the rest of that request. Existing slot protection,
cancellation and queue deadlines still apply.

The completion log includes the admission sequence (`seq`), the prefix accepted by the engine
(`keep`) and the shared rollback positions sent at admission (`marks`, omitted when empty).
For a completed turn, `prompt - keep` counts the new suffix and `keep - cached` counts prefix
tokens replayed by the engine. A small `cached` value alone does not establish a snapshot miss.

OpenAI usage includes `prompt_tokens_details.cached_tokens`, taken from the engine's actual reuse count.
For a text suffix of at least 1,024 tokens, the front can add one rollback point at a 16-row span or
prefill command boundary just before the last prompt token. It preserves explicit boundaries, leaves
media requests unchanged, and respects the 16-point wire limit. Appending text can retokenize the last
word of the previous request. A hit at this extra point avoids replay from the first shared role.
The gain depends on whether the modified tokens fall after the point and the snapshot is still resident.

**Tiered Snapshot Pool (`MIRAGE_GLM53_SNAP_POLICY=tiered`)**: Opt-in per-slot partitioned snapshot pool
(`2 Root + 6 Mark + 2 Tip = 10 entries/slot`, `20` entries total for `--slots 2`, `+669 MiB/rank` over
the `legacy` 8-entry default). Each slot owns an isolated slice so heavy prefills on one slot never evict
another slot's checkpoints. The earliest two shared-prefix boundaries stay pinned in Root; subsequent
shared points (such as `image_end_points`) and long-prefill chunk marks (stride `MIRAGE_GLM53_SNAP_STRIDE`,
default `32768`) live in Mark thinned by minimum neighbor span; the latest two turn ends stay in Tip with
zero-copy in-place `Tip -> Mark` promotion when an aging tip clears the stride. Leave `MIRAGE_GLM53_SNAP_POLICY`
unset or `legacy` to roll back to the original 8-entry shared pool.

Idle heartbeat (fix 2026-11-17): rank 0 issues a no-op TP command whenever the serve socket is idle (default every
`min(30 s, timeout/4)`), so idle follower ranks never sit in the next command's all-gather past the RDMA ring's
`progress_timeout` (`MIRAGE_V41_RDMA_GATHER_TIMEOUT_S`, default 300 s). Without it the followers' gather watchdog aborts
after the timeout, the collect kernel copies a stale ring slot, and `run_cmd` reads an FP32 reduction partial as an op
code — the `serving: bad command <float>` crash that took the follower ranks down minutes into idle. `MIRAGE_GLM53_SERVE_HEARTBEAT=0`
disables the heartbeat (reproduction only); `MIRAGE_GLM53_SERVE_LOG=1` logs each TP command per rank.

Grouped-MoE prefill (`MIRAGE_GLM53_PREFILL_CHUNK=1`, set identically on every container by `glm_service.sh`: on by
default for fp8 since the 2026-11-17 deploy, `PREFILL_CHUNK=0` turns it off; nvfp4 takes it only with an explicit
`PREFILL_CHUNK=1` until roadmap 2b's GPU gates and deploy validate it): the serving `kOpPrefill` routes its full 16-row
sub-spans through the grouped GEMM (`moe_gemm.cu`; NVFP4 experts: `fp4moe.cu`'s grouped kernels on `moe_gemm.cu`'s
layout; each expert's weights load once per 1024-token chunk) instead of re-streaming the per-span expert union — attention / both
mHC sublayers / the TP gather / the KDA+DSA state commit / the drafter `draft_ctx` all stay per 16-row sub-span, so the
per-position output is bitwise-identical to the span path and the TP ring stays in lockstep. The `< 16` remainder of a
prefill piece, and any prefill with KDA rows pending (`n_pend != 0`, after a mid-window truncate), fall back to the span
graph. Batch measurement (feature #1 Part A): 3.02x prefill on the 6965-token prompt (137 -> 415 tok/s), 2.66x on 24K,
bitwise-equal. Live through the OpenAI front (engine acb3189f): time to first token on a 7,096-token prompt 45.10 s ->
19.06 s (2.37x), same greedy output; held 4/4 through idle gaps of 360 / 660 / 360 s. Rollback: `PREFILL_CHUNK=0
glm_service.sh create fp8` + a monitor switch (off), or copy `release/glm_engine.pre-prefill-8a61ec4b` over
`release/glm_engine` on all four hosts first (the previous build).
NVFP4 experts (roadmap 2b, branch `glm/nvfp4-prefill`): implemented and checked offline only — the machine code of every
kernel that existed before is unchanged (SASS byte-identical), and a lane-level CPU emulation of both paths with a
modeled order-sensitive MMA gives the same bytes. The GB10 kernel gate (`fp4_test`), the batch measurement (wiring bar:
>= 1.30x prefill at chunk 1024 on the 7K and 24K prompts, argmax bitwise) and the serving gates are staged, not run.
NVFP4 serving prefills on the span path (~185 tok/s on the 7K prompt) until they pass.

Slots (roadmap #3 phase 0, `--slots N`, 1 to 8, default 1; branch `glm/concurrency`): each slot holds one sequence's
device state (KDA states and pending rows, DSA caches, the drafter's ring, the outputs, the sampling template); weights
and scratch are shared. Every per-slot TP command carries its slot in header word `c[4]` and every rank binds that
slot's buffers and graphs (one graph set per slot) before running it; the snapshot entries come from one pool every slot
shares (8 entries with one slot, else 4 per slot). Commands still run one at a time, so several requests on different
slots time-slice. With one slot the graphs, the TP command sequence and the outputs are the single-slot engine's. The
start-up log has the free memory per stage, each slot's graph capture and how many more slots would fit. Checked
offline (compile, CPU tests); the GPU gates are staged, not run.

Images (roadmap #4 phase 1, test-only until the native tower): `MIRAGE_GLM53_MEDIA_EMBED_INPUT=1` on every rank makes the
engine advertise the cursor protocol's `media` capability (format `embed_bf16`: precomputed tower rows). The front writes
a payload to `MIRAGE_GLM53_MEDIA_DIR/<sha256>` (default `/dev/shm/mirage-glm-media`; rank 0 runs with `--ipc host`) and
sends `media_put`; the engine verifies the SHA-256 key, assigns a base and acks it, and the image's `<|image|>` becomes
the identity tokens `2^31 + base + row`, so prefix reuse, digests and snapshots see image identity. Per prefill
command, rank 0 stages the referenced rows (at most 1,024) and `kOpMediaRows` (13) broadcasts them (`MIRAGE_GLM53_MEDIA_BCAST=nccl`
default, or `ring`); the embed kernel reads a token `-(1 + row)` from them on every prefill path. Without the env the
capability, the commands and every token check are as before. Batch: `--media FILE` with negative row references in
`--tokens`, and `--tokens-list FILE` (many teacher-forced sequences per process). The front: `--max-image-tokens`
(8000), `--max-images`, `--media-oracle-dir` (the rows for `embed_bf16`); data URLs only.

Not supported (vs the sglang service): min_p and the presence / frequency / repetition penalties (ignored, see above),
n > 1, logprobs, grammar-constrained tool calls, more than one request at a time.

## Unified L1/L2 Acceleration (Phases A & B, 2026-12-14)

The engine now links the shared **L1 `tp2_serving/rdma_fabric.{hpp,cu}`** (2-phase `RS(FP32)+AG(BF16)` bulk prefill, `mhc_post_rdma`, `cand_topk`/`sel_proj` overlap, built-in `coolidle`) and **L2 `cuda_core/`** primitives (`gg_gate_up_eloop<4>` / `gg_down_eloop<8>` / `fp4_*_eloop<4>` L2-resident MoE loops, `gemv_splitk_rdma_stage` & `moe_down_rows_rdma_stage` fused producer+RDMA staging, `draft_attn_part_gqa4`, zero-copy `sparse_mla_chunk` — all `0 B` local memory spill).

- **4× DGX Spark FP8 A/B (100% bit-exact vs legacy)**:
  - `16K` prefill (`--prefill-chunk 4096`): `21.022 s (778.6 tok/s) -> 18.002 s (909 tok/s)` (**`+16.8%`**, `-3.02 s`, `16,368/16,368` bit-exact, `-56 MiB/rank` transport buffer).
  - Solo DFlash2 (`PREFETCH=1`, `verify=8`, `tau=0.35`): `71.0 -> 74.0 tok/s` (**`+4.2%`**, `execV` `1460 -> 1066` graph nodes `-394`).
  - 2-way joint verify (`--joint-test`, sampled): `68.7 -> 72.2 tok/s` (**`+5.1%`**, `joint == solo`, `0` rank mismatches, `-27.2 MiB` joint graph memory).
- **Runtime rollback toggles** (all default `1`; set `0` to revert individual paths without rebuilding):
  - `MIRAGE_GLM53_RDMA_FABRIC=0` (falls back to untouched legacy `rdma_gather`)
  - `MIRAGE_GLM53_MOE_ELOOP=0` (falls back to previous grouped-MoE kernels)
  - `MIRAGE_GLM53_FUSED_STAGE=0` (separates GEMV/MoE output write from RDMA staging)
