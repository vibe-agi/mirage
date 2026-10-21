"""CPU checks of the DSpark drafter reference (CPU-override: no TileLang, no GPU).

The official 1017 ``model.py`` runs on CPU with test_reference's pure-Torch stand-in for
``kernel.py`` and a tiny random drafter (three DSpark stages, window 8, block 5). The
reference must equal the official ``Transformer.forward_spec`` bit for bit, and ``e``
single-row window updates must equal one ``e``-row update.

Needs the pinned 1017 source: DEEPSEEK_V41_OFFICIAL=<dir with inference/model.py> (tests skip
otherwise). Run: PYTHONPATH=src:<torch deps> python3 -m pytest -q <this file>
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
torch = pytest.importorskip("torch")

import dspark_reference as dr  # noqa: E402

MODEL_1017_SHA = "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d"

TINY = {
    "vocab_size": 512, "dim": 256, "moe_inter_dim": 128, "n_layers": 4, "n_mtp_layers": 3,
    "n_heads": 8, "n_routed_experts": 8, "n_shared_experts": 1, "n_activated_experts": 2,
    "score_func": "sqrtsoftplus", "route_scale": 1.5, "swiglu_limit": 10.0,
    "q_lora_rank": 128, "head_dim": 128, "rope_head_dim": 64, "norm_eps": 1e-20,
    "o_groups": 4, "o_lora_rank": 64, "window_size": 8, "kv_source_layers": [],
    "index_source_layers": [], "original_seq_len": 16, "rope_theta": 10000, "rope_factor": 4,
    "beta_fast": 32, "beta_slow": 1, "index_n_heads": 4, "index_head_dim": 64,
    "index_topk": 2, "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-06,
    "dtype": "fp8", "expert_dtype": "fp4", "compress_rope_theta": 160000,
    "compress_ratios": [0, 0, 0, 0, 0, 0, 0], "vision_n_layers": 0,
    "dspark_block_size": 5, "dspark_noise_token_id": 500, "dspark_target_layer_ids": [1, 2, 3],
    "dspark_markov_rank": 16, "dspark_n_routed_experts": 16, "dspark_n_activated_experts": 3,
}


def official_root() -> Path | None:
    value = os.environ.get("DEEPSEEK_V41_OFFICIAL")
    if value and (Path(value) / "inference" / "model.py").exists():
        return Path(value)
    return None


pytestmark = pytest.mark.skipif(official_root() is None, reason="DEEPSEEK_V41_OFFICIAL unset")


def full_config_overrides() -> dict:
    """The official 1017 inference/config.json (real shapes), small runtime limits."""
    config = json.loads((official_root() / "inference" / "config.json").read_text())
    return {**config, "max_batch_size": 1, "max_seq_len": 256}


def load_official_cpu(source: Path, config: dict, directory: Path | None = None):
    """The 1017 model.py with the CPU kernel stand-in (CPU-override) and ModelArgs(config)."""
    import tempfile

    from official_source import load_official, set_globals
    from test_reference import STUB_KERNEL

    model = source / "inference" / "model.py"
    assert hashlib.sha256(model.read_bytes()).hexdigest() == MODEL_1017_SHA
    directory = Path(directory or tempfile.mkdtemp(prefix="dspark-ref-"))
    root = directory / "official"
    (root / "inference").mkdir(parents=True, exist_ok=True)
    for name in ("model.py", "engram.py"):
        shutil.copy(source / "inference" / name, root / "inference" / name)
    (root / "inference" / "config.json").write_text(json.dumps(config))
    (root / "inference" / "kernel.py").write_text("raise ImportError('use the CPU override')\n")
    stub = directory / "kernel_stub.py"
    stub.write_text(STUB_KERNEL)
    # verify=False: the tiny config is not the pinned one; model.py's 1017 hash is checked above.
    official, _, _ = load_official(root, kernel_override=stub, verify=False)
    set_globals(official, torch, world=1, rank=0)
    fields = set(official.ModelArgs.__dataclass_fields__)
    return official, official.ModelArgs(**{k: v for k, v in config.items() if k in fields})


class DictSource:
    def __init__(self, tensors):
        self.tensors = tensors

    def tensor(self, name):
        return self.tensors[name]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from test_reference import checkpoint_tensor

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)  # as the official generate.py runs the model

    official, args = load_official_cpu(
        official_root(), {**TINY, "max_batch_size": 1, "max_seq_len": 64, "temperature": 0.0},
        tmp_path_factory.mktemp("dspark"))
    modules = dr.DraftModules(official, args)
    generator = torch.Generator().manual_seed(20261021)
    tensors = {}
    for name, param in modules.own_parameters():
        tensors.update(checkpoint_tensor(name, param, generator))
    for name in list(tensors):  # the two heads are BF16 in the checkpoint
        if name in ("head.weight", "mtp.2.markov_head.head.weight",
                    "mtp.2.confidence_head.proj.weight"):
            tensors[name] = (tensors[name].float() * 4).bfloat16()
    assert modules.load(DictSource(tensors)) == len(tensors)
    hidden = (torch.randn(40, 3 * TINY["dim"], generator=generator) * 2).bfloat16()
    tokens = torch.randint(0, 500, (41,), generator=generator).tolist()
    yield official, args, modules, hidden, tokens
    torch.set_default_dtype(previous)


def _official_windows(modules):
    return [block.attn.window_kv_cache[0].clone() for block in modules.mtp]


def _same_step(step, out):
    output_ids, logits, confidence = out
    assert output_ids[0, 1:].tolist() == step.tokens
    assert torch.equal(logits[0].float(), step.logits)
    assert torch.equal(confidence[0].float(), step.confidence)


@pytest.mark.parametrize("prefill", [5, 13])
def test_matches_official_forward_spec(tiny, prefill):
    _, _, modules, hidden, tokens = tiny
    for block in modules.mtp:
        block.attn.window_kv_cache.zero_()
    assert modules.official_forward_spec(torch.tensor([tokens[prefill]]),
                                         hidden[None, :prefill], 0) is None
    ref = dr.DSparkReference(modules)
    ref.append_main(hidden[:prefill], 0)
    for stage, window in enumerate(_official_windows(modules)):
        assert torch.equal(window, ref.kv[stage]), stage
    drafts = set()
    for q in range(prefill, prefill + 12):
        out = modules.official_forward_spec(torch.tensor([tokens[q + 1]]), hidden[None, q:q + 1], q)
        ref.append_main(hidden[q:q + 1], q)
        step = ref.draft(tokens[q + 1])
        _same_step(step, out)
        drafts.add(tuple(step.tokens))
        assert step.anchor == q and step.positions == list(range(q + 2, q + 7))
        for stage, window in enumerate(_official_windows(modules)):
            assert torch.equal(window, ref.kv[stage]), (q, stage)
    assert len(drafts) > 6  # the drafts depend on the stream, not a constant


def test_every_window_entry_and_stage_is_read(tiny):
    _, _, modules, hidden, tokens = tiny
    ref = dr.DSparkReference(modules)
    ref.append_main(hidden[:12], 0)
    base = ref.draft(tokens[12])
    for stage in range(3):
        for slot in (0, 3, 7):
            saved = ref.kv[stage][slot].clone()
            ref.kv[stage][slot] = saved + 1
            assert not torch.equal(ref.draft(tokens[12]).logits, base.logits), (stage, slot)
            ref.kv[stage][slot] = saved
    assert torch.equal(ref.draft(tokens[12]).logits, base.logits)


def test_draft_right_after_prefill_is_the_official_decode_at_the_last_prefill_row(tiny):
    _, _, modules, hidden, tokens = tiny
    prefill = 11
    for block in modules.mtp:
        block.attn.window_kv_cache.zero_()
    modules.official_forward_spec(torch.tensor([0]), hidden[None, :prefill], 0)
    out = modules.official_forward_spec(torch.tensor([tokens[prefill]]),
                                        hidden[None, prefill - 1:prefill], prefill - 1)
    ref = dr.DSparkReference(modules)
    ref.append_main(hidden[:prefill], 0)
    _same_step(ref.draft(tokens[prefill]), out)


@pytest.mark.parametrize("accepted", [1, 2, 3, 4, 5, 6])
def test_multi_row_update_equals_single_row_updates(tiny, accepted):
    _, _, modules, hidden, tokens = tiny
    p0 = 9  # a verify at positions p0 .. p0+5 kept rows 0 .. accepted-1
    single, multi = dr.DSparkReference(modules), dr.DSparkReference(modules)
    for ref in (single, multi):
        ref.append_main(hidden[:p0], 0)
    for row in range(accepted):
        single.append_main(hidden[p0 + row:p0 + row + 1], p0 + row)
        last = single.draft(tokens[p0 + row + 1])
    multi.append_main(hidden[p0:p0 + accepted], p0)
    step = multi.draft(tokens[p0 + accepted])
    assert step.anchor == last.anchor == p0 + accepted - 1
    assert step.tokens == last.tokens
    assert torch.equal(step.logits, last.logits) and torch.equal(step.confidence, last.confidence)
    assert single.slot_position == multi.slot_position and single.next == multi.next
    assert all(torch.equal(a, b) for a, b in zip(single.kv, multi.kv))


def test_long_append_keeps_only_the_window(tiny):
    _, _, modules, hidden, tokens = tiny
    a, b = dr.DSparkReference(modules), dr.DSparkReference(modules)
    a.append_main(hidden[:30], 0)
    b.append_main(hidden[:20], 0)
    b.append_main(hidden[20:30], 20)
    assert a.slot_position == b.slot_position == [24, 25, 26, 27, 28, 29, 22, 23]
    assert all(torch.equal(x, y) for x, y in zip(a.kv, b.kv))
    assert a.draft(tokens[30]).tokens == b.draft(tokens[30]).tokens


def test_truncate_then_replay_restores_the_state(tiny):
    _, _, modules, hidden, tokens = tiny
    ref, fresh = dr.DSparkReference(modules), dr.DSparkReference(modules)
    ref.append_main(hidden[:20], 0)
    ref.append_main(hidden[20:24], 20)  # a verify whose rows a later truncate discards
    ref.truncate(21)
    assert ref.next == 21 and max(ref.slot_position) == 20
    idx = ref.window_indices(20)[0, 0].tolist()
    # slots 0..4 hold positions 16..20; slots 5..7 held the dropped 21..23 (13..15 are gone)
    assert idx[:8] == [0, 1, 2, 3, 4, -1, -1, -1]
    ref.append_main(hidden[21:24], 21)
    fresh.append_main(hidden[:24], 0)
    assert ref.slot_position == fresh.slot_position
    assert all(torch.equal(x, y) for x, y in zip(ref.kv, fresh.kv))
    assert ref.draft(tokens[24]).tokens == fresh.draft(tokens[24]).tokens


def test_truncate_marks_lost_slots_invalid(tiny):
    _, _, modules, hidden, _ = tiny
    ref = dr.DSparkReference(modules)
    ref.append_main(hidden[:24], 0)   # slots hold positions 16 .. 23
    ref.truncate(18)                  # keep 16, 17; 18..23 dropped, 10..15 long overwritten
    row = ref.window_indices(17)[0, 0].tolist()
    valid = {s for s in row[:8] if s >= 0}
    assert valid == {16 % 8, 17 % 8} and row[8:] == [8, 9, 10, 11, 12]
    ref.append_main(hidden[18:19], 18)
    assert {ref.slot_position[s] for s in ref.window_indices(18)[0, 0].tolist()[:8] if s >= 0} \
        == {16, 17, 18}


def test_early_positions_follow_the_official_slot_list(tiny):
    _, _, modules, hidden, _ = tiny
    ref = dr.DSparkReference(modules)
    ref.append_main(hidden[:3], 0)
    assert ref.window_indices(2)[0, 0].tolist() == [0, 1, 2, 8, 9, 10, 11, 12]


def test_sampler_hook_sees_the_draft_positions(tiny):
    _, _, modules, hidden, tokens = tiny
    seen = []
    ref = dr.DSparkReference(modules, sampler=lambda row, pos: seen.append(pos) or int(row.argmax()))
    ref.append_main(hidden[:10], 0)
    greedy = dr.DSparkReference(modules)
    greedy.append_main(hidden[:10], 0)
    assert ref.draft(tokens[10]).tokens == greedy.draft(tokens[10]).tokens
    assert seen == [11, 12, 13, 14, 15]


def test_recorder_and_summary(tiny):
    _, _, modules, hidden, tokens = tiny
    ref = dr.DSparkReference(modules)
    steps = dr.record(ref, hidden[:20], tokens[:21], prefill=12)
    assert [s.anchor for s in steps] == list(range(11, 20))
    # a stream that follows the first step's drafts accepts all five of them
    stream = tokens[:13] + steps[0].tokens + [0] * 10
    assert dr.accepted_drafts(steps[0], stream) == 5
    assert dr.accepted_drafts(steps[0], tokens[:13] + [-1] * 10) == 0
    packed = dr.pack(steps, top=4)
    assert packed["drafts"].shape == (9, 5) and packed["logits_top_ids"].shape == (9, 5, 4)
    assert dr.agreement(packed["drafts"], packed["drafts"]) == 1.0
    summary = dr.summarize(steps, tokens[:21])
    assert summary["steps"] == 9 and 0 <= summary["mean_k_confidence_cap"] <= 5


def test_confidence_cap():
    logit = lambda p: float(torch.logit(torch.tensor(p, dtype=torch.float64)))  # noqa: E731
    conf = torch.tensor([logit(0.9), logit(0.5), logit(0.5), logit(0.9), logit(0.9)])
    # survival 0.9, 0.45, 0.225, 0.2025, 0.18225: all >= 0.1
    assert dr.confidence_k(conf) == 5
    conf = torch.tensor([logit(0.5), logit(0.5), logit(0.5), logit(0.5), logit(0.9)])
    assert dr.confidence_k(conf) == 3          # 0.5, 0.25, 0.125, 0.0625
    assert dr.confidence_k(torch.tensor([logit(0.05)] * 5)) == 0  # one-row decode
    assert dr.confidence_k(conf, k_max=2) == 2


def test_cli_record_and_compare_roundtrip(tiny, tmp_path):
    """The GPU command's code path on CPU (CPU-override): checkpoint -> trace -> drafts."""
    from safetensors.torch import save_file
    from test_reference import checkpoint_tensor

    official, _, modules, hidden, tokens = tiny
    root = Path(official.__file__).resolve().parents[1]
    generator = torch.Generator().manual_seed(7)
    tensors = {}
    for name, param in modules.own_parameters():
        tensors.update(checkpoint_tensor(name, param, generator))
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp_path / "m.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "m.safetensors" for k in tensors}}))
    torch.save({"tokens": torch.tensor(tokens[:31]), "main_hidden": hidden[:30], "prefill": 20},
               tmp_path / "trace.pt")
    common = ["--official", str(root), "--checkpoint", str(tmp_path), "--trace",
              str(tmp_path / "trace.pt"), "--device", "cpu",
              "--kernel-override", str(root.parent / "kernel_stub.py")]
    assert dr.main(["record", *common, "--output", str(tmp_path / "a.pt")]) == 0
    out = torch.load(tmp_path / "a.pt")  # weights_only: plain tensors and JSON values
    assert out["drafts"].shape == (11, 5) and out["anchors"].tolist() == list(range(19, 30))
    assert out["provenance"]["label"] == "CPU-override"
    assert out["provenance"]["source_verified"] is False
    assert out["provenance"]["tensors_loaded"] == len(tensors)
    assert dr.main(["compare", str(tmp_path / "a.pt"), str(tmp_path / "a.pt")]) == 0
