# D1: DSpark drafter fine-tune pilot (one GPU window)

Row D1 of `2026-10-27-optimization-round.md`. Scope (user decision 2026-10-26): the target stays frozen; the
drafter may be fine-tuned and run at lower precision. The drafter only proposes and verification is exact, so
a better drafter raises acceptance and decode speed and cannot change an output bit. Background: D4 plan
`deepseek-v41-d4-drafter-numerics-and-finetune.md` §2 (objectives, trainable set, data), release report
`docs/reports/2026-10-27-tp4-release.md` "Drafter fine-tune".

## What is ready (branch `opt/d1-finetune`)

| Piece | Where | Checked offline |
| --- | --- | --- |
| Trainer (FP8 STE, frozen FP4 experts, CE + LK hybrid, confidence refit, hold-out guard) | `official_reference/dspark_train.py` (from `perf/d4-h8-on-1c3c166`: a109364, 01bf994, 4f215a1, 9cd87cd, 9f6f9e3; c2b3b39's reserve re-pin NOT taken) | tiny official drafter, CPU (`test_dspark_train.py`) |
| D1 additions to the trainer | compact traces (`Sequence.row_base`), `--max-seconds` wall budget, `--log-jsonl`, sequences drawn in proportion to their anchors, export rounded to the checkpoint's dtypes (BF16 norms ship as BF16) | same file's tests |
| Converter (WIP finished) | `official_reference/w2_convert.py` | `tests/test_deepseek_v41_d1_finetune.py` (synthetic `.bin` traces) |
| Batched hold-out evaluation + ship rule | `official_reference/dspark_holdout_eval.py` | drafts equal the reference recorder's on the tiny drafter; metrics, clustering, rule |
| Export to the packager's source format | `official_reference/dspark_ft_export.py`; `tp4/h8_bc70.sh` `FT_PATCH=` | patched source drafts == checkpoint + overrides (tiny drafter, end to end) |
| Window script | `tp4/d1_finetune.sh` | `bash -n`; never run (no GPU used offline) |

Not executed anywhere yet: any GPU step, the NGC image with these scripts, the converter on the real W2 trace.

## Data (spark-2a59 `/home/null/tp4-data/w2-20261027/`, read-only discovery 2026-10-27)

One rank-0 trace (5.6 GB, 183 K rows of 30,768 B) + tokens + top-32 sidecars, recorded sequentially in this
order: hold-out greedy (44), hold-out sampled (44; temperature omitted: T 1, top_p 0.95), train-0000..0019,
0020..0202, 0203..0209. Requests that produced no complete sequence: `btool-07` / `s-btool-07` (HTTP 400), 33
invalid training cuts (HTTP 400), and `train-0209` (no `usage`: in flight when the serve stopped; the log shows
`train-0210` refused). Complete: 43 + 43 hold-out, 176 training requests (~85 K generated positions; hold-out
14.4 K greedy + 13.7 K sampled). Every training cut is a sampled request, so nearly every training row has a
top-32 target distribution (LK loss), CE only where the sidecar lacks a row. Hold-out and training transcripts
are disjoint (31 vs 54 files, 0 shared). File sizes are whole records: (5,642,266,672 − 64) / 30,768 = 183,381
rows, 190,896,160 / 32 = 5,965,505 prompt-token records, (30,093,936 − 64) / 304 = 98,993 top-32 rows (≈ 85 K
training + 13.7 K sampled hold-out generated rows: the sidecar covers essentially every sampled row), so the
"truncated trace" checks will not fire on the partial request at the end.

`w2_convert.py` handles exactly this: error / no-usage rows are skipped and reported; `--allow-trailing 1`
admits the one partial sequence at the end (any other count mismatch fails closed; a request whose generated
rows differ from `usage.output_tokens` by more than one fails the convert). Output, under `$OUT/w2/`:

- per request a **compact** training trace (`row_base` + rows from the window start; a full `[N, 15360]`
  would be ~1.2 GB of zeros per 38 K-token prompt): tokens, main_hidden rows (main_x is recomputed each step
  because main_proj trains), the top-32 sidecar, meta (group, request id, session = transcript file when
  `requests_*.jsonl` are supplied);
- `holdout.json` (both hold-out groups), `train.txt` (training traces that pass the guard: hold-out prompt,
  transcript, or any 64-token window of a hold-out generation → dropped and listed in `guard.json`; more than
  50 % dropped fails), `summary.json`, `convert.json`, `MANIFEST.sha256` (`sha256sum -c`); the inputs are
  checked against the W2 `SHA256SUMS` before reading.

## The window (main session; spark-bc70; service down on bc70)

Why bc70: the 1017 checkpoint and its `inference/` live there; the 5.9 GB W2 directory is copied over.

```bash
# 0. on bc70: this branch's tree
git archive opt/d1-finetune | ssh null@spark-bc70 'mkdir -p /home/null/tp4-agents/d1/ft-src && tar x -C /home/null/tp4-agents/d1/ft-src'
# 1. from the operator machine (window or not: CPU/disk/network only): W2 data + request files, sha256-checked on bc70
bash runtime/experiments/deepseek_v41/tp4/d1_finetune.sh fetch
# 2. on bc70, service stopped (all GPU stages in nvcr.io/nvidia/pytorch:25.09-py3):
bash /home/null/tp4-agents/d1/ft-src/runtime/experiments/deepseek_v41/tp4/d1_finetune.sh all
# afterwards, before the service restarts: /data/mirage/dropcache.sh (big page cache made starts fail before)
```

Stages (each resumable; outputs under `/home/null/tp4-agents/d1/ft`):

| Stage | What | Expected time |
| --- | --- | --- |
| preflight | host, no rank container, image, checkpoint, `SHA256SUMS`, 40 GB free, kernel stand-in, GPU capability + BF16 matmul | 1–2 min |
| convert | `w2_convert.py plan` (stop on any pairing problem), then `convert` | 5–10 min |
| smoke | `dspark_train.py check` (trainer forward vs the reference recorder, 64 anchors → `smoke/check.json`), train 3 steps, refit 2, eval 8 anchors × both arms, compare, patch | ~15 min (5 model loads) |
| base | the production drafter (checkpoint drafter + H8 FP8 head) on every hold-out anchor | ~5 min |
| train | ≤ `EPOCHS` (2) × train anchors / 32 steps, stopped by the 90 min wall budget | 90 min |
| refit | confidence head only, 400 steps or 15 min | ~15 min |
| cand | the candidate (refit output) on every hold-out anchor | ~5 min |
| compare | `decision.json`, exit 0 = ship, 10 = do not ship | seconds |
| export | `ft-patch.safetensors` + `ft-patch.json` (checkpoint-format tensors that changed) | ~3 min |

Total ≈ 2.5 h (the train step time on GB10 is the unknown: the wall budget bounds it; `train/steps.jsonl` has
the per-step seconds). If the window is shorter: `TRAIN_SECONDS=3600 REFIT_SECONDS=600`, or run stages one by
one (`d1_finetune.sh convert`, … ; each stage skips work it already has; an interrupted convert is moved aside
to `w2.failed-*`). Knobs when convert stops: `MAX_FAILED` (requests the converter may reject, default 8) and
`MAX_DROP` (share of training traces the hold-out guard may drop, default 0.5: shared boilerplate between hold-out
generations and training prompts is the plausible cause; read `guard.json` before raising it).

### Hyperparameters and why

| Setting | Value | Why |
| --- | --- | --- |
| lr (AdamW over FP32 masters, betas 0.9/0.95, clip 0.5, no decay) | 2e-5 | fine-tune of a drafter DeepSeek trained at scale on ~85 K positions: small steps limit forgetting; FP32 masters so updates below a BF16 ulp are not lost (trainer default) |
| batch | 32 anchors of one sequence | one window-KV computation per step serves all anchors; sequences drawn in proportion to their anchors |
| epochs / budget | ≤ 2 epochs (~5.3 K steps), 90 min | the pilot data is small: past ~2 passes the risk is overfitting, not under-training; the budget keeps it one window |
| loss | CE (greedy rows) + LK hybrid λKL + (1-λ)TV, λ = exp(-3 sg[α]), row weights 0.8^i | D4 plan §2.3 (Samarin et al., η 3, γ 0.8); the target's top-32 distribution under its own T / top-p |
| self-feed | 0.25 | scheduled sampling of the Markov chain's input (its serial exposure bias) |
| refit | confidence head only, lr 1e-4, 400 × 32 anchors | the k rule reads the confidence survival product; a ~5 K-parameter head needs a larger step than the body; BCE on "row i accepted given rows < i" |
| numerics | FP8 E4M3 weights with UE8M0 blocks (STE), frozen FP4 experts, H8 FP8 head | what the serve reads; routed experts and the head are byte-identical after the fine-tune |

Not implemented (risk below): the plan's KL anchor to the original drafter on a general slice.

## Ship rule

Measured on the hold-out with the production drafting rule (greedy drafts for every request; production runs
without `MIRAGE_V41_DSPARK_COUPLED`): at each anchor, the leading drafts equal to the realized stream, capped by
the confidence rule (conf 0.1); tokens per verify = 1 + that. Base = the current H8 drafter, candidate = the
refit output, same anchors, same arithmetic.

**Ship only if** sampled hold-out tokens/verify (capped) rises by **≥ 3 %** **and** greedy hold-out tokens/verify
(capped) does **not drop**. `decision.json` also carries k = 5 numbers, first-draft hit rate, per-row conditional
acceptance and survival, and the paired change with its standard error per anchor and clustered per trace (use
the clustered one when judging noise: ~43 traces per group). A pass is a candidate, not a release: it still goes
through the native replay gate (`MIRAGE_V41_DSPARK_REPLAY`, rank identity) and the live gates below.

## Packaging (a separate window, only after a ship decision)

The fine-tune changes bytes, never names, dtypes or shapes, so the drafter ships through the unchanged H8 build
from a **patched source**:

```bash
R=/home/null/tp4-agents/d1/ft; S=/home/null/tp4-agents/d1/ft-src; REF=$S/runtime/experiments/deepseek_v41/official_reference
# 1. patched source: symlinks to every checkpoint entry, copies of the shards holding a patched tensor
#    (patched in place), DIR/shards.json = the existing receipt with those shards re-hashed. Torch-free.
python3 $REF/dspark_ft_export.py source --checkpoint /home/null/models/DeepSeek-V4.1-Flash-1017 \
  --patch $R/export/ft-patch.safetensors --receipt /home/null/tp4-pkg/shards.json --output $R/source
# 2. per rank: tp4-dspark (H8 head) from the patched source, checked against the current drafter, adopt + terms, ship tar
SRC=$S WORK=$R/pkg SOURCE=$R/source RECEIPT=$R/source/shards.json FT_PATCH=$R/export/ft-patch.json \
  OLD_PKG=/home/null/tp4-dspark-m12 bash $S/runtime/experiments/deepseek_v41/tp4/h8_bc70.sh dspark 0 1 2 3
SRC=$S WORK=$R/pkg bash $S/runtime/experiments/deepseek_v41/tp4/h8_bc70.sh src
# 3. ship + bind into a NEW tree (rollback = pointer flip back to /home/null/tp4-dspark-h8)
SHIP=$R/pkg/ship DST=/home/null/tp4-dspark-ft/ship bash runtime/experiments/deepseek_v41/tp4/h8_ship.sh   # operator machine
SHIPDIR=/home/null/tp4-dspark-ft/ship DPKG=/home/null/tp4-dspark-ft bash .../h8_host.sh RANK          # every host
# 4. tp4.conf: MIRAGE_V41_DSPARK_ACTIVATION=/home/null/tp4-dspark-ft/rank{rank}/dspark/activation.json
#    and a readonly mount of /home/null/tp4-dspark-ft (EXTRA_RANK_MOUNTS)
```

Verified offline: the patched-source drafter drafts exactly what checkpoint + overrides draft (tiny drafter,
`test_cli_d1_chain_compact_traces_eval_and_patched_source`), `check-package`, and that
`m9a_dspark_adopt_bc70.sh` compares no bytes against a reference (it compiles the Plan against `$SOURCE`, whose
config and index are the official ones, and derives the terms). Not executed: `tp4-dspark` / adopt / bind on the
patched source; the first packaging window is their first run.

What changes in the stage: only the drafter's resident pack (`model/dspark/resident/`: the views cut from a
patched tensor; `check-package` fails the build if any other view's bytes, any view's offset/length/shape or
the pack size differ) and the adopted Plan/binding that hash it. Unchanged: the Expert pack and index
(byte-identical; `h8_bc70.sh` compares them), the head views, the package identity fields (model id, revision,
layout, manifest digest: provenance of the fine-tune is in `source/ft-source.json`, `shards.json["d1_ft"]` and
the resident views' source digests), bank bytes (44,686,450), every target stage. **Reserve:** sizes equal the
H8 drafter's, so the derived drafter reserve is the H8 one; nothing to re-pin for D1. The existing H8 gap
(165,675,008 B above the TP4 profile's pinned M12 term, OPERATIONS.md "Known gaps") is unchanged and remains
c2b3b39's separate decision. Symlinks, never hard links: a hard link changes the inode ctime that the live
receipts and bindings record. Live gates after the switch: tokens/verify on the 44 replays and the harness,
plus the usual output identity.

## Risks

- **GPU path unexecuted.** NGC 25.09 torch 2.9 on GB10, the kernel stand-in on CUDA (made device-safe), memory
  (~35–45 GB model + ~10 GB optimizer + 5 GB data), the time per step: `smoke` runs the whole chain first.
- **Small data, small hold-out.** ~85 K training positions (the D4 plan's pilot assumed 0.5 M) and ~14 K anchors
  per hold-out group: a 3 % gain is ~0.1 tokens/verify; read it against the clustered SE.
- **Train/serve gap.** Training and both eval arms use the trainer's torch forward (fake-quantized FP8, the
  kernel stand-in), not the native TP4 kernels; `smoke/check.json` records the gap to the reference recorder, and
  the native replay gate is the arbiter before any release.
- **Forgetting.** No KL anchor to the original drafter; the hold-out is the same agentic-coding distribution as
  the training data, so a loss on other traffic (prose) would not show here. The greedy no-drop rule and the
  live harness are the guards.
- **Metric vs objective.** Production drafts greedily on sampled requests; the LK loss targets distribution
  match (what coupled drafting rewards). The ship rule measures the production rule; a coupled deployment
  would need its own measurement.
- **Pairing.** One sequence per request is an assumption (sequential requests, no rollback replays); the plan
  stage stops on any mismatch rather than guessing.
- **Session guard** acts only with the request files (`fetch` copies them); without them the 64-token n-gram
  guard and the disjoint transcripts remain.
- **Identity.** The FT package carries the official identity fields; keep it in its own tree
  (`/home/null/tp4-dspark-ft`) and rely on `ft-source.json` and the digests for provenance.
