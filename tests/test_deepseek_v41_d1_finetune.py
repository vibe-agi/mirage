"""D1 drafter fine-tune pilot: CPU checks of the converter, the hold-out evaluation, the ship rule
and the export (docs/plans/2026-10-27-d1-drafter-finetune.md). Tiny synthetic traces and tensors;
no official source, no GPU, no NGC image. The torch parts skip without torch:

    python3 -m pytest -q tests/test_deepseek_v41_d1_finetune.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REF = Path(__file__).resolve().parents[1] / "runtime/experiments/deepseek_v41/official_reference"
sys.path.insert(0, str(REF))

import dspark_ft_export as fx  # noqa: E402
import dspark_holdout_eval as he  # noqa: E402
import main_hidden_trace as mt  # noqa: E402
import w2_convert as wc  # noqa: E402


# ---- synthetic W2 traces -----------------------------------------------------------------------

def row(position: int, salt: int) -> bytes:
    return struct.pack("<H", (position * 7 + salt * 131) & 0xFFFF) * mt.HIDDEN


def rec(slot, position, token, produced, run_begin, kind, salt) -> bytes:
    return mt.PREFIX.pack(slot, position, token, produced, run_begin, kind, 0) + row(position, salt)


def request(prompt_tokens: list[int], generated: list[int], salt: int, slot: int = 0):
    """One request on an empty slot: a prefill run of the prompt body (its last <= 128 rows
    exported), the last prompt token's step, then one decode step per generated token after the
    first (the last step produces the final token). Returns (records, token records, the row
    record offsets of the produced rows, i.e. the positions that carry a top-k record)."""
    body = len(prompt_tokens) - 1
    out = b""
    tokens = b"".join(mt.TOKEN_RECORD.pack(slot, 0, q, t) for q, t in enumerate(prompt_tokens[:body]))
    for q in range(max(0, body - mt.WINDOW), body):
        out += rec(slot, q, prompt_tokens[q], -1, 0, mt.KIND_PREFILL_TAIL, salt)
    fed = prompt_tokens[body]
    produced_positions = []
    for i, token in enumerate(generated):
        q = body + i
        out += rec(slot, q, fed, token, q, mt.KIND_STEP, salt)
        produced_positions.append(q)
        fed = token
    return out, tokens, produced_positions


def warm_up():
    recs = mt.TOKEN_RECORD.pack(0, 0, 0, 0) + mt.TOKEN_RECORD.pack(0, 0, 1, 671)
    out = rec(0, 0, 0, -1, 0, mt.KIND_PREFILL_TAIL, 0) + rec(0, 1, 671, -1, 0, mt.KIND_PREFILL_TAIL, 0)
    out += rec(0, 2, 4787, 42, 2, mt.KIND_STEP, 0)
    return out, recs


def header() -> bytes:
    return mt.HEADER.pack(mt.MAGIC, mt.SCHEMA, mt.HEADER_BYTES, mt.HIDDEN, mt.DTYPE_BF16, mt.PREFIX_BYTES,
                          mt.RECORD_BYTES, 0, *([0] * 7))


def topk_bytes(entries: list[tuple[int, int, int]]) -> bytes:
    """(slot, position, record index) per sampled row."""
    out = mt.TOPK_HEADER.pack(mt.TOPK_MAGIC, 1, mt.TOPK, mt.TOPK_RECORD.size, 0, *([0] * 10))
    for slot, position, index in entries:
        ids = list(range(100, 100 + mt.TOPK))
        logits = [5.0 - 0.25 * j for j in range(mt.TOPK)]
        out += mt.TOPK_RECORD.pack(slot, position, index, 7.5, 1.0, 0.95, 0, 0, *ids, *logits)
    return out


def rec_line(rid: str, output_tokens: int | None, error: bool = False) -> str:
    if error:
        return json.dumps({"id": rid, "error": "HTTP 400"})
    usage = {} if output_tokens is None else {"output_tokens": output_tokens}
    return json.dumps({"id": rid, "usage": usage, "stop_reason": "tool_use" if usage else None})


def gen(base: int, n: int) -> list[int]:
    return [base + i for i in range(n)]


@pytest.fixture()
def w2(tmp_path):
    """Warm-up, 2 greedy hold-out requests, 1 sampled hold-out request, 3 training requests (the
    third repeats a hold-out generation in its prompt: a leak), a 400 in each set, a trailing
    incomplete request with a partial sequence."""
    parts, topk_rows = [warm_up()], []
    rows_so_far = 3  # warm-up records

    def add(prompt, generated, salt, sampled=False):
        nonlocal rows_so_far
        recs, tokens, produced = request(prompt, generated, salt)
        if sampled:
            first_step = rows_so_far + min(len(prompt) - 1, mt.WINDOW)
            for k, q in enumerate(produced[:-1]):  # the last row's draw has no next row in the trace
                topk_rows.append((0, q, first_step + k))
        rows_so_far += len(recs) // mt.RECORD_BYTES
        parts.append((recs, tokens))

    holdout_gen = [gen(20000, 80), gen(21000, 70)]
    add(gen(1000, 150), holdout_gen[0], 1)
    add(gen(1200, 40), holdout_gen[1], 2)
    add(gen(1000, 150), gen(22000, 75), 3, sampled=True)  # the sampled twin of the first
    add(gen(3000, 200), gen(30000, 90), 4, sampled=True)
    add(gen(3300, 60), gen(31000, 40), 5, sampled=True)
    add(gen(3500, 30) + holdout_gen[0][:70] + gen(3600, 10), gen(32000, 50), 6, sampled=True)  # leak
    add(gen(4000, 50), [], 7)  # the in-flight request: prompt rows only (prefill tail)
    path = tmp_path / "main_hidden-rank0.bin"
    path.write_bytes(header() + b"".join(p[0] for p in parts))
    (tmp_path / "main_hidden-rank0.tokens.bin").write_bytes(b"".join(p[1] for p in parts))
    (tmp_path / "main_hidden-rank0.topk.bin").write_bytes(topk_bytes(topk_rows))
    # generated rows = positions - prefill = len(generated) - 1 (the last step's token is the stop)
    (tmp_path / "rec_holdout.jsonl").write_text("\n".join([
        rec_line("h-0", 80), rec_line("h-1", 69), rec_line("h-2", None, error=True)]) + "\n")
    (tmp_path / "rec_holdout_sampled.jsonl").write_text("\n".join([
        rec_line("s-0", 75), rec_line("s-2", None, error=True)]) + "\n")
    (tmp_path / "rec_train.jsonl").write_text("\n".join([
        rec_line("t-0", 90), rec_line("t-x", None, error=True), rec_line("t-1", 40), rec_line("t-2", 50),
        rec_line("t-3", None)]) + "\n")
    names = ["main_hidden-rank0.bin", "main_hidden-rank0.tokens.bin", "main_hidden-rank0.topk.bin",
             "rec_holdout.jsonl", "rec_holdout_sampled.jsonl", "rec_train.jsonl"]
    (tmp_path / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256((tmp_path / n).read_bytes()).hexdigest()}  {n}\n" for n in names))
    (tmp_path / "requests_train.jsonl").write_text("\n".join(
        json.dumps({"id": i, "file": f"agent-{i}.jsonl", "session": f"d4-train-agent-{i}"})
        for i in ("t-0", "t-1", "t-2")) + "\n")
    (tmp_path / "requests_all.jsonl").write_text("\n".join(
        json.dumps({"id": i, "file": f"agent-h{i}.jsonl"}) for i in ("h-0", "h-1")) + "\n")
    return tmp_path


def groups(d: Path) -> list[str]:
    return [f"holdout={d}/rec_holdout.jsonl:greedy", f"holdout_sampled={d}/rec_holdout_sampled.jsonl",
            f"train={d}/rec_train.jsonl"]


# ---- requests and pairing (torch-free) ---------------------------------------------------------

def test_requests_skip_errors_and_the_incomplete_one(w2):
    requests, skipped = wc.load_requests(wc.parse_groups(groups(w2)))
    assert [r["id"] for r in requests] == ["h-0", "h-1", "s-0", "t-0", "t-1", "t-2"]
    assert {(s["id"], s["reason"].split()[0]) for s in skipped} == {
        ("h-2", "error"), ("s-2", "error"), ("t-x", "error"), ("t-3", "incomplete")}
    assert requests[0]["greedy"] and not requests[2]["greedy"]
    dup = w2 / "dup.jsonl"
    dup.write_text(rec_line("h-0", 3) + "\n")
    with pytest.raises(mt.TraceError, match="twice"):
        wc.load_requests(wc.parse_groups(groups(w2) + [f"x={dup}"]))


def test_pairing_allows_only_declared_trailing_sequences(w2):
    trace = mt.read_trace(w2 / "main_hidden-rank0.bin")
    sequences = mt.split_sequences(trace.records)
    requests, _ = wc.load_requests(wc.parse_groups(groups(w2)))
    with pytest.raises(mt.TraceError, match="allowed trailing sequences: 0"):
        wc.pair(sequences, requests)
    plan, trailing = wc.pair(sequences, requests, allow_trailing=1)
    assert [(e["id"], e["ok"], e["generated"]) for e in plan] == [
        ("h-0", True, 79), ("h-1", True, 69), ("s-0", True, 74), ("t-0", True, 89), ("t-1", True, 39),
        ("t-2", True, 49)]
    assert len(trailing) == 1 and trailing[0]["prefill"] is None
    with pytest.raises(mt.TraceError, match="complete requests"):  # a request without its sequence
        wc.pair(sequences[:-2], requests, allow_trailing=1)


def test_plan_cli_reports_and_fails_on_mismatch(w2, capsys):
    argv = ["plan", str(w2 / "main_hidden-rank0.bin"), "--allow-trailing", "1"] + \
        [x for g in groups(w2) for x in ("--group", g)]
    assert wc.main(argv) == 0
    last = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert last["paired"] == 6 and last["not_ok"] == [] and len(last["skipped"]) == 4
    bad = w2 / "rec_train.jsonl"
    bad.write_text(bad.read_text().replace('"output_tokens": 40', '"output_tokens": 45'))
    assert wc.main(argv) == 1


def test_input_sums_and_output_manifest(w2, tmp_path):
    files = [w2 / "main_hidden-rank0.bin", w2 / "rec_train.jsonl"]
    sums = wc.check_sums(w2 / "SHA256SUMS", files)
    assert set(sums) == {"main_hidden-rank0.bin", "rec_train.jsonl"}
    (w2 / "rec_train.jsonl").write_text("tampered\n")
    with pytest.raises(mt.TraceError, match="differs"):
        wc.check_sums(w2 / "SHA256SUMS", files)
    out = tmp_path / "m"
    (out / "a").mkdir(parents=True)
    (out / "a" / "x.pt").write_bytes(b"x")
    (out / "s.json").write_text("{}")
    manifest = wc.write_manifest(out)
    lines = manifest.read_text().splitlines()
    assert [ln.split("  ")[1] for ln in lines] == ["a/x.pt", "s.json"]
    assert subprocess.run(["sha256sum", "-c", "--quiet", manifest.name], cwd=out).returncode == 0


def test_sessions_key_on_the_transcript(w2):
    sessions = wc.load_sessions([w2 / "requests_train.jsonl", w2 / "requests_all.jsonl"])
    assert sessions["t-0"] == "file:agent-t-0.jsonl" and sessions["h-1"] == "file:agent-hh-1.jsonl"


# ---- convert end to end (torch) --------------------------------------------------------------------

def test_convert_writes_compact_traces_the_trainer_reads(w2, tmp_path):
    torch = pytest.importorskip("torch")
    import dspark_train as dt

    out = tmp_path / "out"
    argv = ["convert", str(w2 / "main_hidden-rank0.bin"), "--out", str(out), "--allow-trailing", "1",
            "--sums", str(w2 / "SHA256SUMS"), "--holdout-group", "holdout", "--holdout-group", "holdout_sampled",
            "--requests", str(w2 / "requests_train.jsonl"), "--requests", str(w2 / "requests_all.jsonl")] + \
        [x for g in groups(w2) for x in ("--group", g)]
    assert wc.main(argv) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["groups"]["holdout"]["requests"] == 2 and summary["groups"]["train"]["requests"] == 3
    assert summary["groups"]["train"]["topk_rows"] == 89 + 39 + 49
    assert summary["holdout"]["traces"] == 3 and summary["guard"] == {"checked": 3, "kept": 2, "dropped": 1}
    assert len(summary["inputs_sha256"]) == 6
    guard = json.loads((out / "guard.json").read_text())
    assert guard["dropped"][0]["path"].endswith("t-2.pt") and "64-token windows" in guard["dropped"][0]["reason"]
    kept = (out / "train.txt").read_text().split()
    assert [Path(p).name for p in kept] == ["t-0.pt", "t-1.pt"]
    assert subprocess.run(["sha256sum", "-c", "--quiet", "MANIFEST.sha256"], cwd=out).returncode == 0

    # Compact trace: rows from row_base only, equal to the full converter's rows.
    value = torch.load(out / "train" / "t-0.pt", weights_only=True)
    assert value["kind"] == wc.COMPACT_KIND and value["prefill"] == 200
    assert value["row_base"] == 199 - mt.WINDOW and value["main_hidden"].shape == (200 + 89 - 71, mt.HIDDEN)
    assert value["meta"]["session"] == "file:agent-t-0.jsonl" and value["meta"]["group"] == "train"
    assert value["topk"]["positions"].tolist() == list(range(199, 199 + 89))
    trace = mt.read_trace(w2 / "main_hidden-rank0.bin")
    sequences = mt.split_sequences(trace.records)
    full = tmp_path / "full.pt"
    mt.write_pt(mt.convert(trace, sequences[4], allow_sampled=True, earlier=sequences), full)
    reference = torch.load(full, weights_only=True)
    assert torch.equal(wc.expand_main_hidden(value), reference["main_hidden"])
    assert torch.equal(value["tokens"], reference["tokens"])

    sequence = dt.load_sequence(out / "train" / "t-0.pt")
    assert sequence.row_base == 71 and sequence.positions == 289
    assert sequence.anchors == list(range(199, 288))
    assert torch.equal(sequence.rows(80, 90), reference["main_hidden"][80:91])
    assert torch.equal(sequence.full_main_hidden(), reference["main_hidden"])
    with pytest.raises(ValueError, match="outside the stored"):
        sequence.rows(70, 75)
    assert len(sequence.topk) == 89 and sequence.topk[199][3] == pytest.approx(1.0)
    # The hold-out manifest has both hold-out groups and the trainer's guard refuses them as inputs.
    manifest = json.loads((out / "holdout.json").read_text())
    with pytest.raises(ValueError, match="is a hold-out trace"):
        dt.check_holdout([(Path(manifest["traces"][0]["path"]), sequence)], manifest)


def test_convert_refuses_a_nonempty_output_and_too_many_failures(w2, tmp_path):
    pytest.importorskip("torch")
    out = tmp_path / "out"
    out.mkdir()
    (out / "x").write_text("x")
    argv = ["convert", str(w2 / "main_hidden-rank0.bin"), "--out", str(out), "--allow-trailing", "1"] + \
        [x for g in groups(w2) for x in ("--group", g)]
    with pytest.raises(mt.TraceError, match="not empty"):
        wc.main(argv)


# ---- hold-out metrics and the ship rule (torch-free) ------------------------------------------

def test_accepted_counts_and_confidence_cap():
    tokens = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    # anchor P drafts positions P+2 ..: anchor 0 drafts 2,3,4,5,6
    assert he.accepted_counts([[2, 3, 9, 5, 6], [3, 4, 5, 6, 7], [9, 9, 9, 9, 9], [7, 8, 9, 9, 9]],
                              [0, 1, 2, 5], tokens) == [2, 5, 0, 2]
    sig = lambda x: 1 / (1 + math.exp(-x))  # noqa: E731
    conf = [3.0, 1.0, -1.0, -2.0, 2.0]
    survival, expected = 1.0, 0
    for c in conf:
        survival *= sig(c)
        if survival < 0.1:
            break
        expected += 1
    assert he.confidence_k(conf) == expected == 3
    assert he.confidence_k([-5.0] * 5) == 0 and he.confidence_k([10.0] * 5) == 5
    arm = {"anchors": [0, 1], "drafts": [[2, 3, 4, 5, 6], [3, 4, 5, 6, 7]], "confidence": [conf, [-5.0] * 5]}
    assert he.arm_counts(arm, tokens) == ([5, 5], [3, 0])


def test_row_acceptance_and_summary():
    rows = he.row_acceptance([0, 1, 2, 5, 5])
    assert rows["survival"] == [0.8, 0.6, 0.4, 0.4, 0.4]
    assert rows["conditional"] == [0.8, 0.75, 2 / 3, 1.0, 1.0]
    s = he.summarize([0, 1, 2, 5, 5], [0, 1, 1, 3, 5])
    assert s["tokens_per_verify_k5"] == 1 + 13 / 5 and s["tokens_per_verify_capped"] == 1 + 10 / 5
    assert s["first_draft_hit_rate"] == 0.8


def test_paired_clusters_by_trace():
    a = [1, 1, 1, 1, 0, 0]
    b = [2, 2, 2, 2, 0, 0]
    p = he.paired(a, b, [0, 0, 0, 0, 1, 1])
    assert p["mean_delta"] == pytest.approx(4 / 6) and p["differing"] == 4 and p["traces"] == 2
    # Two traces: residuals 4 - 4*(2/3) and 0 - 2*(2/3) -> se = sqrt((16/9 + 16/9) * 2) / 6
    assert p["se_trace"] == pytest.approx(math.sqrt(64 / 9) / 6)
    assert p["se_anchor"] > 0


def _arm(groups_spec, accepted_by_trace):
    """A recording whose drafts realize the given accepted counts (confidence high: no cap)."""
    traces, tokens = {}, {}
    for (name, group), accepted in zip(groups_spec, accepted_by_trace):
        n = len(accepted)
        stream = list(range(n + 8))
        drafts = [[stream[p + 2 + i] if i < a else -1 for i in range(5)] for p, a in enumerate(accepted)]
        traces[name] = {"group": group, "anchors": list(range(n)), "drafts": drafts, "confidence": [[9.0] * 5] * n}
        tokens[name] = stream
    return traces, tokens


SPEC = [("g0", "holdout"), ("g1", "holdout"), ("s0", "holdout_sampled"), ("s1", "holdout_sampled")]


def test_ship_rule_needs_sampled_gain_and_no_greedy_drop():
    base, tokens = _arm(SPEC, [[2, 2, 2, 2], [3, 3, 3, 3], [1, 1, 1, 1], [2, 2, 2, 2]])
    # Sampled: 2.5 -> 2.75 tokens/verify (+10 %); greedy unchanged: ship.
    cand, _ = _arm(SPEC, [[2, 2, 2, 2], [3, 3, 3, 3], [1, 1, 2, 2], [2, 2, 2, 2]])
    groups_ = he.compare_groups(base, cand, tokens)
    assert groups_["holdout_sampled"]["base"]["tokens_per_verify_k5"] == 2.5
    assert groups_["holdout_sampled"]["gain_capped"] == pytest.approx(0.1)
    assert set(groups_) == {"holdout", "holdout_sampled", "all"}
    decision = he.decide(groups_)
    assert decision["ship"] and decision["checks"]["greedy_no_drop"]["value"] == 0
    # Sampled +5 % (one more accepted draft over 8 anchors): passes 3 %, not a 6 % bar.
    cand, _ = _arm(SPEC, [[2, 2, 2, 2], [3, 3, 3, 3], [2, 1, 1, 1], [2, 2, 2, 2]])
    groups_ = he.compare_groups(base, cand, tokens)
    assert groups_["holdout_sampled"]["gain_capped"] == pytest.approx(0.05)
    assert he.decide(groups_)["ship"] and not he.decide(groups_, min_gain=0.06)["ship"]
    # The cap binds: a candidate whose confidence collapses gains at k = 5 but not capped.
    capped, _ = _arm(SPEC, [[2, 2, 2, 2], [3, 3, 3, 3], [1, 1, 2, 2], [2, 2, 2, 2]])
    for name in ("s0", "s1"):
        capped[name]["confidence"] = [[9.0, -9.0, -9.0, -9.0, -9.0]] * 4
    groups_ = he.compare_groups(base, capped, tokens)
    assert groups_["holdout_sampled"]["gain_k5"] > 0.03 > groups_["holdout_sampled"]["gain_capped"]
    assert not he.decide(groups_)["ship"]
    # Sampled +10 % but greedy drops by one accepted draft at one anchor: no ship.
    cand, _ = _arm(SPEC, [[2, 2, 2, 1], [3, 3, 3, 3], [1, 1, 2, 2], [2, 2, 2, 2]])
    d = he.decide(he.compare_groups(base, cand, tokens))
    assert not d["ship"] and d["checks"]["sampled_gain"]["pass"] and not d["checks"]["greedy_no_drop"]["pass"]
    with pytest.raises(ValueError, match="anchors differ"):
        cand["g0"]["anchors"] = [9, 9, 9, 9]
        he.compare_groups(base, cand, tokens)


def test_compare_cli_exit_codes(tmp_path, monkeypatch):
    base, tokens = _arm(SPEC, [[2, 2, 2, 2], [3, 3, 3, 3], [1, 1, 1, 1], [2, 2, 2, 2]])
    cand, _ = _arm(SPEC, [[2, 2, 2, 2], [3, 3, 3, 3], [2, 2, 2, 2], [2, 2, 2, 2]])
    prov = {"holdout_sha256": "x"}
    for name, traces in (("b", base), ("c", cand)):
        (tmp_path / f"{name}.json").write_text(json.dumps(
            {"kind": "mirage.d1.holdout-recording", "traces": traces, "provenance": prov}))
    monkeypatch.setattr(he, "_tokens_of", lambda recording: tokens)
    argv = ["compare", str(tmp_path / "b.json"), str(tmp_path / "c.json"), "--output", str(tmp_path / "d.json")]
    assert he.main(argv) == 0
    assert json.loads((tmp_path / "d.json").read_text())["decision"]["ship"]
    assert he.main(argv[:1] + [argv[2], argv[1]] + argv[3:]) == 10  # swapped: the candidate is worse


def test_record_trace_batches_every_anchor_in_order():
    torch = pytest.importorskip("torch")
    import dspark_train as dt

    calls = []

    class FakeTrainer:
        m = SimpleNamespace(head=SimpleNamespace(weight=torch.zeros(1)))
        args = SimpleNamespace(window_size=4)

        def window_kv(self, rows, first):
            calls.append((first, rows.shape[0], rows[0, 0].item()))
            return [rows]

        def forward(self, windows, first, anchors, inputs, markov):
            assert markov is None
            drafts = torch.stack([anchors * 10 + i for i in range(5)], dim=1)
            return None, torch.full((len(anchors), 5), 1.5), drafts

    n, base = 30, 6
    hidden = torch.arange(base, n, dtype=torch.float32)[:, None].repeat(1, 3)
    seq = dt.Sequence(list(range(n + 1)), hidden, prefill=12, meta={}, row_base=base)
    out = he.record_trace(FakeTrainer(), seq, batch=7)
    assert out["anchors"] == list(range(11, 30))
    assert [d[0] for d in out["drafts"]] == [10 * a for a in range(11, 30)]
    assert out["confidence"][0] == [1.5] * 5
    # Each chunk's window starts window_size - 1 before its first anchor, from the stored rows.
    assert calls[0] == (8, 17 - 8 + 1, 8.0) and len(calls) == 3


# ---- export (torch-free core) ----------------------------------------------------------------------

def make_checkpoint(root: Path) -> dict:
    """Two shards: shard 1 holds a drafter norm and a routed expert, shard 2 a drafter FP8 weight
    and its scale plus the target head. Returns the tensors' bytes."""
    root.mkdir()
    tensors = {
        "model-00001.safetensors": [("mtp.0.attn_norm.weight", "BF16", [4], bytes(range(8))),
                                    ("mtp.0.ffn.experts.0.w1.weight", "U8", [8], bytes(8))],
        "model-00002.safetensors": [("head.weight", "BF16", [2, 2], bytes(8)),
                                    ("mtp.0.attn.wq_a.weight", "F8_E4M3", [2, 4], bytes(range(10, 18))),
                                    ("mtp.0.attn.wq_a.scale", "F8_E8M0", [1, 1], b"\x7f")],
    }
    weight_map = {}
    for shard, items in tensors.items():
        fx.write_safetensors(root / shard, items)
        weight_map.update({name: shard for name, *_ in items})
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (root / "config.json").write_text("{}")
    (root / "inference").mkdir()
    (root / "inference" / "model.py").write_text("# official")
    return {name: data for items in tensors.values() for name, _, _, data in items}


def receipt_for(root: Path) -> dict:
    files = {}
    for shard in ("model-00001.safetensors", "model-00002.safetensors"):
        path = root / shard
        files[shard] = {"bytes": path.stat().st_size, "sha256": fx.sha256_file(path), "identity": fx.identity(path)}
    return {"schema_version": 1, "kind": fx.SHARD_RECEIPT_KIND, "files": files}


def test_safetensors_round_trip(tmp_path):
    path = tmp_path / "x.safetensors"
    fx.write_safetensors(path, [("a", "BF16", [2], b"\x01\x02\x03\x04"), ("b", "F32", [1], b"\0\0\x80\x3f")],
                         {"kind": "k"})
    header, data_offset = fx.read_header(path)
    assert data_offset % 8 == 0 and header["a"]["data_offsets"] == [0, 4]
    assert fx.read_tensor_bytes(path, "b")[1] == b"\0\0\x80\x3f"
    with pytest.raises(ValueError, match="bytes for"):
        fx.write_safetensors(path, [("a", "BF16", [3], b"\0\0")])


def test_source_patches_copies_and_links(tmp_path):
    ckpt = tmp_path / "ckpt"
    original = make_checkpoint(ckpt)
    receipt = receipt_for(ckpt)
    before = {s: fx.identity(ckpt / s) for s in receipt["files"]}
    patch = tmp_path / "ft-patch.safetensors"
    new_wq = bytes(range(50, 58))
    fx.write_safetensors(patch, [("mtp.0.attn.wq_a.weight", "F8_E4M3", [2, 4], new_wq)])
    out = tmp_path / "source"
    source = fx.build_source(ckpt, patch, receipt, out)
    assert sorted(source["shards"]) == ["model-00002.safetensors"]
    # Unpatched entries are symlinks (never hard links: the original inodes keep their ctime).
    assert (out / "model-00001.safetensors").is_symlink() and (out / "inference").is_symlink()
    assert not (out / "model-00002.safetensors").is_symlink()
    assert {s: fx.identity(ckpt / s) for s in receipt["files"]} == before
    # Patched bytes in place; every other tensor and the header unchanged.
    assert fx.read_tensor_bytes(out / "model-00002.safetensors", "mtp.0.attn.wq_a.weight")[1] == new_wq
    for name in ("head.weight", "mtp.0.attn.wq_a.scale"):
        assert fx.read_tensor_bytes(out / "model-00002.safetensors", name)[1] == original[name]
    assert fx.read_header(out / "model-00002.safetensors") == fx.read_header(ckpt / "model-00002.safetensors")
    # The new receipt: the symlinked shard keeps its entry (stat follows the link), the patched one
    # is re-hashed with its new identity.
    new = json.loads((out / "shards.json").read_text())
    assert new["files"]["model-00001.safetensors"] == receipt["files"]["model-00001.safetensors"]
    assert fx.identity(out / "model-00001.safetensors") == new["files"]["model-00001.safetensors"]["identity"]
    row = new["files"]["model-00002.safetensors"]
    assert row["sha256"] == fx.sha256_file(out / "model-00002.safetensors") != receipt["files"][
        "model-00002.safetensors"]["sha256"]
    assert row["identity"] == fx.identity(out / "model-00002.safetensors")
    with pytest.raises(ValueError, match="exists"):
        fx.build_source(ckpt, patch, receipt, out)


def test_source_refuses_frozen_tensors_and_a_stale_receipt(tmp_path):
    ckpt = tmp_path / "ckpt"
    make_checkpoint(ckpt)
    receipt = receipt_for(ckpt)
    for name, dtype in (("head.weight", "BF16"), ("mtp.0.ffn.experts.0.w1.weight", "U8")):
        patch = tmp_path / f"{dtype}.safetensors"
        size = 8
        fx.write_safetensors(patch, [(name, dtype, [size // fx.ELEMENT_BYTES[dtype]] if dtype == "U8" else [2, 2],
                                      bytes(size))])
        with pytest.raises(ValueError, match="frozen"):
            fx.build_source(ckpt, patch, receipt, tmp_path / f"out-{dtype}")
    patch = tmp_path / "ok.safetensors"
    fx.write_safetensors(patch, [("mtp.0.attn_norm.weight", "BF16", [4], bytes(8))])
    os.utime(ckpt / "model-00001.safetensors", ns=(1, 1))
    with pytest.raises(ValueError, match="changed since the receipt"):
        fx.build_source(ckpt, patch, receipt, tmp_path / "out")


def index(views):
    return {"views": views, "pack_bytes": sum(v["length"] for v in views)}


def view(view_id, name, sha, offset, length=8, dtype="bf16", source_sha="s"):
    return {"view_id": view_id, "offset": offset, "length": length, "dtype": dtype, "shape": [length],
            "sha256": sha, "sources": [{"name": name, "sha256": source_sha}]}


def test_check_package_allows_only_patched_views_to_change():
    old = index([view("resident.a", "mtp.0.a", "1", 0), view("resident.b", "mtp.0.b", "2", 8),
                 view("resident.head.weight.rank0", "head.weight", "3", 16, source_sha="H")])
    new = json.loads(json.dumps(old))
    new["views"][0]["sha256"] = "1x"
    result = fx.check_package(old, new, {"mtp.0.a", "mtp.0.b"})
    assert result["changed"] == ["resident.a"] and result["patched_but_identical"] == ["resident.b"]
    with pytest.raises(ValueError, match="not patched"):
        fx.check_package(old, new, {"mtp.0.b"})
    moved = json.loads(json.dumps(new))
    moved["views"][1]["length"] = 16
    with pytest.raises(ValueError, match="sizes differ"):
        fx.check_package(old, moved, {"mtp.0.a"})
    # Against M12 (no FP8 head views): the FT H8 index appends the two FP8 head views of the same source.
    h8 = json.loads(json.dumps(new))
    h8["views"] += [view("resident.head.fp8.rank0", "head.weight", "4", 24, 4, "fp8_e4m3", "H"),
                    view("resident.head.scale.rank0", "head.weight", "5", 28, 1, "uint8", "H")]
    h8["pack_bytes"] = 29
    assert fx.check_package(old, h8, {"mtp.0.a"})["views"] == 5
    h8["views"][-1]["sources"][0]["sha256"] = "other"
    with pytest.raises(ValueError, match="same head source"):
        fx.check_package(old, h8, {"mtp.0.a"})


def test_build_patch_keeps_changed_tensors_in_checkpoint_dtypes():
    torch = pytest.importorskip("torch")
    ck = {"mtp.0.attn_norm.weight": ("model-1", "BF16", [4], torch.ones(4, dtype=torch.bfloat16)),
          "mtp.0.attn.wq_a.weight": ("model-2", "F8_E4M3", [2, 2], torch.ones(2, 2).to(torch.float8_e4m3fn))}

    def raw(t):
        return t.contiguous().view(torch.uint8).numpy().tobytes()

    def run(overrides):
        return fx.build_patch(overrides, lambda n: raw(ck[n][3]), lambda n: ck[n][:3])

    entries, report = run({"mtp.0.attn_norm.weight": torch.full((4,), 2.0, dtype=torch.bfloat16),
                           "mtp.0.attn.wq_a.weight": ck["mtp.0.attn.wq_a.weight"][3].clone()})
    assert [e[0] for e in entries] == ["mtp.0.attn_norm.weight"] and entries[0][1] == "BF16"
    assert [r["changed"] for r in report] == [False, True]  # sorted by name: attn.wq_a, attn_norm
    with pytest.raises(ValueError, match="differs from the checkpoint"):
        run({"mtp.0.attn_norm.weight": torch.ones(4, dtype=torch.float32)})  # FP32 where BF16 ships
    with pytest.raises(ValueError, match="frozen"):
        run({"head.weight": torch.ones(4, dtype=torch.bfloat16)})


def test_identity_matches_the_shard_receipt_definition(tmp_path):
    src = Path(__file__).resolve().parents[1] / "src"
    sys.path.insert(0, str(src))
    try:
        tx = pytest.importorskip("mirage.adapters.deepseek_v41_tp4_experts")
    finally:
        sys.path.remove(str(src))
    path = tmp_path / "f"
    path.write_bytes(b"x")
    assert fx.identity(path) == tx._identity(path) and fx.SHARD_RECEIPT_KIND == tx.SHARD_RECEIPT_KIND
