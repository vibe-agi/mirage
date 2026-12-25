"""Production V2 Turbo TP4 + DCP4 pipeline for Kimi K3.1 on four DGX Sparks."""

from __future__ import annotations

import hashlib
import os
import struct
import time
from array import array
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from fetch import MANIFEST_SHA256
from pipeline import DRAFT, HIDDEN, VOCAB, Pipeline, Stage, remote_cmd
from suffix_matcher import SuffixMatcher
from worker_pipe import WorkerError, WorkerPipe
from native_serve.prefix_cache import derive_prefix_namespace, run_disk_protocol

WORLD = 4
V2_CONTEXT = 1 << 20
V2_PREFILL_CHUNK = 4096
V2_WY_CHUNK = 32
# Slots 0/1 remain the worker-local NVMe roots. 2/3 are volatile only.
TURN_SLOTS = (2, 3)
MAX_TURN_TOKENS = 131072
V2_LAYOUT = "v2-tp4-dcp4-bf16-1"
_V2_FORWARD_ENVS = (
    "MIRAGE_K31_PREFILL_W8A8",
    "MIRAGE_K31_SUFFIX_LOOKUP",
    "MIRAGE_K31_ATTNRES_SP",
    "MIRAGE_K31_GU8_SMEM",
    "MIRAGE_K31_PF_PIPE4",
    "MIRAGE_K31_PF_OVERLAP",
    "MIRAGE_K31_PF_STREAM_RES",
    "MIRAGE_K31_ATTNRES_FUSED",
    "MIRAGE_K31_KDA_WY_PREC",
    "MIRAGE_K31_BLAS_NO_REDUCED_RED",
    "MIRAGE_K31_Q8_NO_TILE",
    "MIRAGE_K31_LAYER_TAP_OUT",
    "MIRAGE_K31_LAYER_TAP_POS",
    "MIRAGE_K31_LAYER0_SUBTAP",
)

_VALID_KDA_WY_MODES = frozenset({"", "bf16", "bf16_sync", "bf16_dbuf", "bf16_pipe", "tf32", "fp32"})


def v2_precision_cache_suffix(env=None) -> str:
    """Return empty string for default serving precision, or a canonical suffix isolating non-default configs."""
    src = os.environ if env is None else env
    for name in _V2_FORWARD_ENVS:
        if any(ord(c) < 32 or ord(c) == 127 for c in src.get(name) or ""):
            raise ValueError(f"invalid control character in {name}")
    parts = []
    if (src.get("MIRAGE_K31_ATTNRES_SP") or "")[:1] == "0":
        parts.append("attnres_sp=0")
    no_red = src.get("MIRAGE_K31_BLAS_NO_REDUCED_RED") or ""
    if no_red not in ("", "0", "1"):
        raise ValueError(f"invalid MIRAGE_K31_BLAS_NO_REDUCED_RED: {no_red!r} (expected 0 or 1)")
    if no_red == "1":
        parts.append("blas_no_reduced_red=1")
    kda_wy = src.get("MIRAGE_K31_KDA_WY_PREC") or ""
    if kda_wy not in _VALID_KDA_WY_MODES:
        raise ValueError(f"unknown MIRAGE_K31_KDA_WY_PREC: {kda_wy!r}")
    if kda_wy not in ("", "bf16", "bf16_sync"):
        parts.append(f"kda_wy={kda_wy}")
    if (src.get("MIRAGE_K31_Q8_NO_TILE") or "")[:1] == "1":
        parts.append("q8_no_tile=1")
    if (src.get("MIRAGE_K31_PREFILL_W8A8") or "")[:1] == "1":
        parts.append("w8a8=1")
    return (":" + ":".join(parts)) if parts else ""


class V2Rank(Stage):
    def __init__(
        self, host, root, rank, capacity, slots, draft, container, prefix_cache
    ):
        self.first = self.end = rank
        self.rank = rank
        self.pos = 0
        self.supports_inchunk_snap = None
        self.last_meta = (0, 0, 0)
        geometry = f"{rank} {capacity} {slots} {int(draft)}"
        if container:
            args = (
                ["docker", "start", "-ai", container]
                if rank == 0
                else ["docker", "attach", container]
            )
        else:
            args = ["env", "CUDA_CACHE_DISABLE=1"]
            v2_precision_cache_suffix()
            if prefix_cache:
                args.append(f"MIRAGE_K31_PREFIX_DIR={root}/prefix-cache-v2")
            for key in _V2_FORWARD_ENVS:
                val = os.environ.get(key)
                if val is not None:
                    args.append(f"{key}={val}")
            args += [
                "./experiments/kimi_k31/k31_v2",
                f"tp4/rank{rank}",
                f"tp4_v2_col/rank{rank}",
                f"tp4_v2_exp/rank{rank}",
                *geometry.split(),
            ]
        self.pipe = WorkerPipe(
            remote_cmd(host, root, args), cwd=root if host == "-" else None
        )
        self.p = self.pipe.p
        if container:
            try:
                self.pipe.send((geometry + "\n").encode("ascii"), time.monotonic() + 25)
            except BaseException:
                self.close()
                raise

    def response(self, expect_count=0, deadline=None):
        if deadline is None:
            deadline = time.monotonic() + 300
        line = self.pipe.line(deadline)
        parts = line.split()
        if len(parts) < 3 or parts[0] != b"ok":
            raise WorkerError(f"unexpected V2 rank {self.rank} reply: {line!r}")
        self.pos = int(parts[1])
        count = int(parts[2])
        if expect_count is not None and count != expect_count:
            raise WorkerError(
                f"unexpected V2 rank {self.rank} payload count: {count} != {expect_count}"
            )
        if getattr(self, "supports_inchunk_snap", None) is None:
            self.supports_inchunk_snap = b"SNAP1" in parts[7:]
        if len(parts) >= 7:
            self.last_meta = (int(parts[4]), int(parts[5]), int(parts[6]))
        else:
            self.last_meta = (0, 0, 0)
        return self.pipe.read(count * 4, deadline) if count else b""

    def call(self, command, payload=b"", count=0, deadline=None):
        if deadline is None:
            deadline = time.monotonic() + 300
        self.pipe.send((command + "\n").encode("ascii") + payload, deadline)
        return self.response(expect_count=count, deadline=deadline)


class V2Pipeline(Pipeline):
    def __init__(
        self,
        hosts,
        root,
        capacity=V2_CONTEXT,
        snapshots=3,
        draft=True,
        containers=None,
        prefix_cache=False,
    ):
        root = Path(root)
        if len(hosts) != WORLD or not 1 <= capacity <= V2_CONTEXT or not 2 <= snapshots <= 4:
            raise ValueError(
                "expected four hosts, 1..1048576 positions and 2..4 snapshots"
            )
        self.capacity, self.slots, self.draft = capacity, snapshots, draft
        self.history = []
        self.checkpoints = {}
        self.roots = set()
        self.prefix_key = None
        self.direct = False
        self.supports_sampled_spec = os.environ.get("MIRAGE_K31_SAMPLED_SPEC", "1") != "0"
        self.suffix_lookup = os.environ.get("MIRAGE_K31_SUFFIX_LOOKUP", "1") != "0"
        self.suffix = SuffixMatcher()
        self.disk_hits = self.disk_tokens = self.disk_writes = self.disk_failures = 0
        self.turn_hits = self.turn_tokens = self.turn_writes = self.turn_misses = 0
        self.turns = {}
        self.prompt_tip = 0
        self.cache_scope = self.tip_scope = ""
        self._active_ephemeral = None
        self._saved_ephemeral = None
        if prefix_cache:
            self.prefix_key = derive_prefix_namespace(
                b"K31-V2",
                root / "experiments/kimi_k31/k31_v2",
                V2_LAYOUT + v2_precision_cache_suffix(),
                MANIFEST_SHA256,
                draft,
            )
        if containers and len(containers) != WORLD:
            raise ValueError("expected four V2 containers")
        self.workers = [ThreadPoolExecutor(max_workers=1) for _ in hosts]
        self.stages = []
        self.healthy = self.busy = False
        try:
            for i, host in enumerate(hosts):
                self.stages.append(
                    V2Rank(
                        host,
                        root,
                        i,
                        capacity,
                        snapshots,
                        draft,
                        containers[i] if containers else None,
                        prefix_cache,
                    )
                )
            self._connect_v2()
            self.healthy = True
        except BaseException:
            self.abort()
            self.close()
            raise

    def _connect_v2(self):
        deadline = time.monotonic() + 480
        # Dual V2 Turbo rings (decode_ring + bulk_ring): 2 rings x 3 rounds = 6 link exchanges.
        for _ring in range(2):
            for step in range(3):
                data = bytearray()
                for stage in self.stages:
                    header = stage.pipe.line(deadline).split()
                    if (
                        len(header) != 2
                        or header[0] != b"link"
                        or not header[1].isdigit()
                    ):
                        raise WorkerError(f"invalid V2 handshake on rank {stage.rank}")
                    size = int(header[1])
                    if size > 65536 or (size == 0) != (step == 2):
                        raise WorkerError(f"invalid V2 bootstrap size {size}")
                    data.extend(struct.pack("<I", size))
                    if size:
                        data.extend(stage.pipe.read(size, deadline))
                for stage in self.stages:
                    stage.pipe.send(data, deadline)
        for stage in self.stages:
            stage.response(expect_count=0, deadline=deadline)

    def _exec_all(self, fn):
        with self.transaction():
            futures = [
                worker.submit(fn, i, stage)
                for i, (worker, stage) in enumerate(zip(self.workers, self.stages))
            ]
            for fut in as_completed(futures):
                fut.result()
            return [fut.result() for fut in futures]

    def _disk(self, op, key):
        return run_disk_protocol(self._exec_all, op, key)

    def _run(self, ids, logits=True, images=None, verify=False, *, snap_slot=None, snap_pos=None):
        if verify:
            raise ValueError("V2Pipeline uses native U/A decode commands")
        pos = len(self.history)
        n = len(ids)
        if not 1 <= n <= V2_PREFILL_CHUNK or pos + n > self.capacity:
            raise ValueError("invalid V2 batch")
        tokens = []
        rows = bytearray()
        for t in ids:
            if isinstance(t, int):
                if not 0 <= t < VOCAB:
                    raise ValueError("invalid V2 token")
                tokens.append(t)
            else:
                if images is None:
                    raise ValueError("missing V2 image")
                row = images[t]
                if len(row) != HIDDEN * 4:
                    raise ValueError("invalid V2 visual row")
                tokens.append(-1)
                rows.extend(row)
        mode = "F" if logits else "P"
        cmd = f"{mode} {pos} {n} {V2_PREFILL_CHUNK}"
        if snap_slot is not None:
            if snap_pos is None or not (pos < snap_pos < pos + n):
                raise ValueError("invalid in-chunk snapshot position")
            cmd += f" SNAP {snap_slot} {snap_pos}"
        payload = struct.pack(f"<{n}i", *tokens)
        answers = self._exec_all(
            lambda i, stage: stage.call(
                cmd,
                payload + rows if rows and i == 0 else payload,
                count=VOCAB if logits and i == 0 else 0,
            )
        )
        if any(stage.pos != pos + n for stage in self.stages):
            raise WorkerError("V2 ranks diverged")
        return [array("f", answers[0])] if logits else [array("f")]

    def forward(self, ids, logits=True, images=None):
        eph = getattr(self, "_active_ephemeral", None)
        start = len(self.history)
        end = start + len(ids)
        snap_slot = snap_pos = None
        if eph is not None and not logits:
            if start <= eph < end:
                aligned = start + ((eph - start) // V2_WY_CHUNK) * V2_WY_CHUNK
                if start < aligned < end:
                    snap_slot = self._reserve_slot()
                    snap_pos = aligned
                elif aligned == start and start > 0:
                    # Only protect the start of the actual crossing block. Two
                    # adjacent template marks can both be within 31 rows.
                    self.save()
                    self.roots.add(start)
                    self._saved_ephemeral = start
        out = self._run(ids, logits, images, snap_slot=snap_slot, snap_pos=snap_pos)
        self.history.extend(ids)
        if snap_slot is not None:
            self.checkpoints[snap_pos] = snap_slot
            self.roots.add(snap_pos)
            self._saved_ephemeral = snap_pos
        return out[-1]

    def _stream_text(self, prompt, point, progress, finish, marks=(), keys=None):
        for target in sorted({point, *marks}):
            while len(self.history) < target:
                start = len(self.history)
                end = min(target, start + V2_PREFILL_CHUNK)
                self.forward(prompt[start:end], False)
                # A tail edit can invalidate the last few template tokens.
                # Reuse a natural chunk end only when we can also retain the
                # prompt tip and completed reply without evicting anything.
                if (finish and target == point and 0 < point - end <= V2_PREFILL_CHUNK
                        and len(self.checkpoints) + 3 <= self.slots):
                    self.save()
                if progress:
                    progress(end)
            if finish or target < point:
                self.save()
                if keys and target in keys:
                    if self._disk("W", keys[target]):
                        self.disk_writes += 1
                    else:
                        self.disk_failures += 1
        return self.forward(prompt[point : point + 1]) if finish else None

    def reset(self):
        super().reset()
        self.suffix.reset()
        self.prompt_tip = 0

    def restore(self, limit):
        pos = super().restore(limit)
        self.suffix.truncate(pos)
        return pos

    def prefill(self, prompt, marks=(), images=None, progress=None, *, ephemeral_mark=None):
        valid_eph = (
            ephemeral_mark
            if (isinstance(ephemeral_mark, int) and not isinstance(ephemeral_mark, bool) and 0 < ephemeral_mark < len(prompt) - 1)
            else None
        )
        use_inchunk = valid_eph is not None and os.environ.get("MIRAGE_K31_INCHUNK_SNAP", "1") != "0"
        if use_inchunk and not all(s.supports_inchunk_snap for s in self.stages):
            raise ValueError("in-chunk snapshots require SNAP1 support on all four V2 workers")
        self._active_ephemeral = valid_eph if use_inchunk else None
        self._saved_ephemeral = None
        try:
            result = super().prefill(
                prompt,
                marks,
                images,
                progress,
                ephemeral_mark=None if use_inchunk else ephemeral_mark,
            )
        except BaseException:
            self.prompt_tip = 0
            raise
        finally:
            self._active_ephemeral = None
        if use_inchunk and self._saved_ephemeral is None:
            near = max(
                (p for p in self.checkpoints if valid_eph - V2_WY_CHUNK < p <= valid_eph),
                default=None,
            )
            if near is not None:
                self.roots.add(near)
                self._saved_ephemeral = near
        saved_eph = self._saved_ephemeral if use_inchunk else valid_eph
        self.prompt_tip = (
            saved_eph
            if (saved_eph is not None and saved_eph in self.checkpoints)
            else len(prompt) - 1
        )
        return result

    def _drop_turn(self, slot):
        self.turns.pop(slot, None)
        answers = self._exec_all(lambda _i, stage: stage.call(f"D {slot}", count=1))
        return all(ans == struct.pack("<i", 1) for ans in answers)

    def _swap_turn(self, save_key, load_key):
        # One rank can be short of RAM while all four still hold a valid
        # incoming turn. In that case leave it intact for the import path.
        for op in ("X?", "X"):
            command = f"{op} {save_key} {load_key}"
            answers = self._exec_all(lambda _i, stage: stage.call(command, count=1))
            if not all(ans == struct.pack("<i", 1) for ans in answers):
                return False
        return True

    def _restore_prompt(self, prompt, limit):
        # Saving the outgoing turn still needs its old scope. Once selected,
        # the incoming prefix belongs to the new scope even if prefill is cancelled.
        keep = self._select_prefix(prompt, limit)
        self.tip_scope = self.cache_scope
        return keep

    def _select_prefix(self, prompt, limit):
        tip = self.prompt_tip
        if self.tip_scope != self.cache_scope:
            limit = 0
        if self.prefix_key is None or (tip and limit >= tip):
            return self.restore(limit)

        # Session IDs are routing hints only. Require the same tenant and every
        # rendered token up to the checkpoint, leaving one token for logits.
        match = None
        for slot, (ids, scope, key) in self.turns.items():
            if (scope == self.cache_scope and limit < len(ids) < len(prompt)
                    and (match is None or len(ids) > match[0]) and ids == prompt[:len(ids)]):
                match = (len(ids), slot, key)

        # Verify match presence on all ranks before saving or swapping.
        if match and not self._disk("H", match[2]):
            self._drop_turn(match[1])
            match = None
            self.turn_misses += 1

        need_save = (
            self.tip_scope is not None and tip in self.checkpoints
            and tip <= MAX_TURN_TOKENS and tip - limit >= V2_PREFILL_CHUNK
            and all(isinstance(t, int) for t in self.history[:tip])
        )

        # When both saving outgoing state and loading a verified match, perform
        # an atomic bounded-chunk swap (`X`) so physical peak stays <= budget.
        if need_save and match:
            point, match_slot, match_key = match
            slot = next(s for s in TURN_SLOTS if s != match_slot)
            self.turns.pop(slot, None)
            self.restore(tip)
            outgoing = self.history.copy()
            sha = self.prefix_key.copy()
            sha.update(array("I", outgoing))
            save_key = f"{slot} {tip} {sha.hexdigest()}"
            if self._swap_turn(save_key, match_key) and all(s.pos == point for s in self.stages):
                self.turns.pop(match_slot, None)
                self.turns[slot] = (outgoing, self.tip_scope, save_key)
                self.history = prompt[:point]
                self.checkpoints.clear()
                self.suffix.reset()
                self.save()
                self.turn_writes += 1
                self.turn_hits += 1
                self.turn_tokens += point
                return point
            # Swap rejected or failed on at least one rank: drop any partial
            # save_slot, and if match_slot is still intact fall back to loading
            # match_slot (abandoning the outgoing save); otherwise reset cleanly.
            self._drop_turn(slot)
            self.turn_misses += 1
            if not self._disk("H", match_key):
                self._drop_turn(match_slot)
                self.reset()
                self.turn_misses += 1
                return self.restore(limit)
            need_save = False

        # Save only on a substantial branch switch. Roll back speculative and
        # generated rows to the last known prompt boundary before copying KV.
        if need_save:
            slot = next((s for s in TURN_SLOTS if s not in self.turns), None)
            if slot is None:
                slot = next(s for s in self.turns if not match or s != match[1])
            other = next(s for s in TURN_SLOTS if s != slot)
            self.turns.pop(slot, None)
            self.restore(tip)
            sha = self.prefix_key.copy()
            sha.update(array("I", self.history))
            key = f"{slot} {tip} {sha.hexdigest()}"
            ok = self._disk("W", key)
            if not ok:
                # Clear any partial writes on ranks that succeeded before retrying
                # or giving up, preventing asymmetric cross-rank budget leaks.
                self._drop_turn(slot)
                if other in self.turns and (not match or match[1] != other):
                    self._drop_turn(other)
                    ok = self._disk("W", key)
                    if not ok:
                        self._drop_turn(slot)
            if ok:
                self.turns[slot] = (self.history.copy(), self.tip_scope, key)
                self.turn_writes += 1
            else:
                self.turn_misses += 1

        if match:
            point, slot, key = match
            self.turns.pop(slot, None)
            if self._disk("I", key) and all(s.pos == point for s in self.stages):
                self.history = prompt[:point]
                self.checkpoints.clear()
                self.suffix.reset()
                self.save()
                self.turn_hits += 1
                self.turn_tokens += point
                return point
            # An import can fail after some ranks have already switched or left
            # the slot resident; drop on all ranks so total bytes stay in budget.
            self._drop_turn(slot)
            self.reset()
            self.turn_misses += 1
        return self.restore(limit)

    def _resume(self, prompt, keys, keep):
        pos = super()._resume(prompt, keys, keep)
        if pos != keep:
            self.suffix.reset()
            self.suffix.extend(self.history)
        return pos

    def greedy_step(self, token):
        if not isinstance(token, int) or not 0 <= token < VOCAB:
            raise ValueError("invalid V2 token")
        if len(self.history) >= self.capacity:
            raise ValueError("V2 context limit exceeded")
        target_pos = len(self.history) + 1
        answers = self._exec_all(
            lambda _i, stage: stage.call(f"A {token} 1 -1", count=1)
        )
        if any(stage.pos != target_pos for stage in self.stages):
            raise WorkerError("V2 ranks diverged on greedy_step")
        chosen = struct.unpack("<i", answers[0])[0]
        if not 0 <= chosen < VOCAB:
            self.reset()
            raise FloatingPointError("invalid V2 target token")
        self.history.append(token)
        if self.suffix_lookup:
            self.suffix.sync(self.history)
        return chosen

    def sampled_step(self, token, sampler):
        if not sampler.temp:
            return self.greedy_step(token)
        if not isinstance(token, int) or not 0 <= token < VOCAB:
            raise ValueError("invalid V2 token")
        if len(self.history) >= self.capacity:
            raise ValueError("V2 context limit exceeded")
        target_pos = len(self.history) + 1
        seed = int(sampler.seed) & 0xFFFFFFFFFFFFFFFF
        cmd = f"AS {token} {sampler.temp:.9g} {sampler.p:.9g} {int(sampler.k)} {seed}"
        answers = self._exec_all(lambda _i, stage: stage.call(cmd, count=1))
        if any(stage.pos != target_pos for stage in self.stages):
            raise WorkerError("V2 ranks diverged on sampled_step")
        chosen = struct.unpack("<i", answers[0])[0]
        if not 0 <= chosen < VOCAB:
            self.reset()
            raise FloatingPointError("invalid V2 sampled target token")
        self.history.append(token)
        if self.suffix_lookup:
            self.suffix.sync(self.history)
        return chosen

    def _unpack_verify(self, raw0, old_pos, max_emit, label):
        count = len(raw0) // 4
        if not 1 <= count <= max_emit or len(raw0) != count * 4:
            raise WorkerError(f"invalid V2 {label} output length: {len(raw0)}")
        out = list(struct.unpack(f"<{count}i", raw0))
        if not all(0 <= t < VOCAB for t in out):
            self.reset()
            raise FloatingPointError(f"invalid V2 {label} target token")
        if any(stage.pos != old_pos + count for stage in self.stages):
            raise WorkerError(f"V2 ranks diverged on {label}")
        _rounds, proposed, accepted = self.stages[0].last_meta
        return out, accepted, proposed

    def _ext_verify(self, anchor, drafts, r_size, steps, stop_ids, sampler=None):
        stops = [int(s) for s in sorted(stop_ids)] if stop_ids else []
        s0 = stops[0] if len(stops) >= 1 else -1
        s1 = stops[1] if len(stops) >= 2 else -1
        max_emit = min(int(steps), 1 + len(drafts), r_size)
        toks = [anchor, *drafts[: r_size - 1]]
        if len(toks) < r_size:
            toks.extend([0] * (r_size - len(toks)))
        tok_str = " ".join(str(t) for t in toks)
        if sampler is not None and sampler.temp:
            seed = int(sampler.seed) & 0xFFFFFFFFFFFFFFFF
            cmd = (
                f"UXS {r_size} {max_emit} {s0} {s1} "
                f"{sampler.temp:.9g} {sampler.p:.9g} {int(sampler.k)} {seed} {tok_str}"
            )
            label = "ext verify sampled"
        else:
            cmd = f"UX {r_size} {max_emit} {s0} {s1} {tok_str}"
            label = "ext verify"
        old_pos = len(self.history)
        answers = self._exec_all(lambda _i, stage: stage.call(cmd, count=None))
        out, accepted, proposed = self._unpack_verify(
            answers[0], old_pos, max_emit, label
        )
        self.suffix.record_result(accepted)
        committed = [anchor, *out[:-1]]
        self.history.extend(committed)
        self.suffix.extend(committed)
        return out, accepted, proposed

    def verify(self, anchor, steps, stop_ids):
        if (
            not self.draft
            or steps < 2
            or len(self.history) + DRAFT + 1 > self.capacity
        ):
            return [self.greedy_step(anchor)], 0, 0
        if not isinstance(anchor, int) or not 0 <= anchor < VOCAB:
            raise ValueError("invalid V2 anchor token")
        if self.suffix_lookup:
            self.suffix.sync(self.history)
            r_size, drafts, _mlen = self.suffix.propose(
                anchor, steps, self.capacity - len(self.history), temp=0.0
            )
            if r_size:
                return self._ext_verify(
                    anchor, drafts, r_size, steps, stop_ids, sampler=None
                )
        stops = [int(s) for s in sorted(stop_ids)] if stop_ids else []
        s0 = stops[0] if len(stops) >= 1 else -1
        s1 = stops[1] if len(stops) >= 2 else -1
        max_emit = min(int(steps), DRAFT + 1)
        old_pos = len(self.history)
        answers = self._exec_all(
            lambda _i, stage: stage.call(
                f"U {anchor} {max_emit} {s0} {s1}", count=None
            )
        )
        out, accepted, proposed = self._unpack_verify(
            answers[0], old_pos, max_emit, "verify"
        )
        committed = [anchor, *out[:-1]]
        self.history.extend(committed)
        if self.suffix_lookup:
            self.suffix.extend(committed)
        return out, accepted, proposed

    def verify_sampled(self, anchor, steps, stop_ids, sampler):
        if not sampler.temp:
            return self.verify(anchor, steps, stop_ids)
        if (
            not self.draft
            or steps < 2
            or len(self.history) + DRAFT + 1 > self.capacity
        ):
            return [self.sampled_step(anchor, sampler)], 0, 0
        if not isinstance(anchor, int) or not 0 <= anchor < VOCAB:
            raise ValueError("invalid V2 anchor token")
        if self.suffix_lookup:
            self.suffix.sync(self.history)
            r_size, drafts, _mlen = self.suffix.propose(
                anchor, steps, self.capacity - len(self.history), temp=sampler.temp
            )
            if r_size:
                return self._ext_verify(
                    anchor, drafts, r_size, steps, stop_ids, sampler=sampler
                )
        stops = [int(s) for s in sorted(stop_ids)] if stop_ids else []
        s0 = stops[0] if len(stops) >= 1 else -1
        s1 = stops[1] if len(stops) >= 2 else -1
        max_emit = min(int(steps), DRAFT + 1)
        seed = int(sampler.seed) & 0xFFFFFFFFFFFFFFFF
        cmd = (
            f"US {anchor} {max_emit} {s0} {s1} "
            f"{sampler.temp:.9g} {sampler.p:.9g} {int(sampler.k)} {seed}"
        )
        old_pos = len(self.history)
        answers = self._exec_all(lambda _i, stage: stage.call(cmd, count=None))
        out, accepted, proposed = self._unpack_verify(
            answers[0], old_pos, max_emit, "verify sampled"
        )
        committed = [anchor, *out[:-1]]
        self.history.extend(committed)
        if self.suffix_lookup:
            self.suffix.extend(committed)
        return out, accepted, proposed
