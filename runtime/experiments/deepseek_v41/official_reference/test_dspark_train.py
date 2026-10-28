"""CPU checks of the D4 drafter trainer (CPU-override, the tiny drafter of test_dspark_reference).

* the batched training forward equals the reference recorder's draft steps (same drafts, logits
  and confidence to BF16-GEMM rounding), with fake quantization the identity at the loaded weights;
* gradients reach exactly the trainable set (frozen: routed FP4 experts, shared embed and head;
  confidence head only in the refit phase), and a few steps lower the loss;
* the export round-trips through DraftModules.load_overrides in the checkpoint's dtypes;
* the LK hybrid and the sampled target distribution behave as defined;
* the hold-out guard refuses a hold-out trace, its prompt and any of its generated windows.

Needs DEEPSEEK_V41_OFFICIAL (the pinned 1017 source), like test_dspark_reference.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
torch = pytest.importorskip("torch")

import dspark_reference as dr  # noqa: E402
import dspark_train as dt  # noqa: E402
from test_dspark_reference import TINY, DictSource, load_official_cpu, official_root  # noqa: E402

pytestmark = pytest.mark.skipif(official_root() is None, reason="DEEPSEEK_V41_OFFICIAL unset")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    from test_reference import checkpoint_tensor

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    official, args = load_official_cpu(
        official_root(), {**TINY, "max_batch_size": 1, "max_seq_len": 64, "temperature": 0.0},
        tmp_path_factory.mktemp("dspark-train"))
    generator = torch.Generator().manual_seed(20261027)
    probe = dr.DraftModules(official, args)
    tensors = {}
    for name, param in probe.own_parameters():
        tensors.update(checkpoint_tensor(name, param, generator))
    for name in list(tensors):
        if name in ("head.weight", "mtp.2.markov_head.head.weight", "mtp.2.confidence_head.proj.weight"):
            tensors[name] = (tensors[name].float() * 4).bfloat16()
    hidden = (torch.randn(40, 3 * TINY["dim"], generator=generator) * 2).bfloat16()
    tokens = torch.randint(0, 500, (41,), generator=generator).tolist()
    yield official, args, tensors, hidden, tokens
    torch.set_default_dtype(previous)


def fresh(world):
    official, args, tensors, _, _ = world
    modules = dr.DraftModules(official, args)
    modules.load(DictSource(tensors))
    return modules


def sequence(world, prefill=13, topk=None, meta=None):
    _, _, _, hidden, tokens = world
    return dt.Sequence(list(tokens), hidden, prefill, dict(meta or {}), dict(topk or {}))


@pytest.fixture()
def trainer(world):
    t = dt.DraftTrainer(fresh(world))
    yield t
    t.release()


def test_training_forward_matches_the_reference(world):
    modules = fresh(world)
    seq = sequence(world)
    steps = dr.record(dr.DSparkReference(modules), seq.main_hidden, seq.tokens, seq.prefill)
    t = dt.DraftTrainer(modules)
    try:
        result = dt.compare_forward(t, seq, steps, batch=7)
    finally:
        t.release()
    assert result["anchors"] == len(steps) == 40 - 12
    assert result["draft_token_agreement"] == 1.0
    scale = max(float(s.logits.abs().max()) for s in steps)
    assert result["max_abs_logit_diff"] <= 2e-2 * scale, result
    assert result["max_abs_confidence_diff"] <= 2e-2 * max(1.0, max(float(s.confidence.abs().max()) for s in steps))


def test_fake_quantization_is_the_identity_at_the_loaded_weights(trainer):
    fp8 = [(n, p) for n, p in trainer.parameters_by_name().items() if getattr(p, "_d4", None) == "fp8"]
    assert fp8, "the tiny drafter has FP8 weights"
    for name, param in fp8:
        assert torch.equal(dt.fake_weight_fp8(param, trainer.block), param), name
    for block in trainer.m.mtp:
        wo_a = block.attn.wo_a.weight
        assert torch.equal(dt.fake_weight_fp8(wo_a, trainer.block), wo_a)


def test_straight_through_gradient():
    x = torch.randn(4, 64, dtype=torch.float32, requires_grad=True)
    y = dt.fake_act_quant(x, 32, "ue8m0")
    assert not torch.equal(y, x)
    y.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


def test_gradients_reach_exactly_the_trainable_set(trainer, world):
    seq = sequence(world)
    loss, stats = dt.step_loss(trainer, seq, seq.anchors[:6], 0.0, None)
    loss.backward()
    assert stats["ce"] and not stats["lk"]
    params = trainer.parameters_by_name()
    for name, param in params.items():
        frozen = name.startswith(dt.FROZEN_PREFIXES) or dt.is_routed_expert(name) or ".confidence_head." in name
        assert param.requires_grad == (not frozen and param.dtype.itemsize >= 2), name
        if frozen:
            assert param.grad is None, name
    for key in ("mtp.0.attn.wq_a.weight", "mtp.0.main_proj.weight", "mtp.1.ffn.shared_experts.w1.weight",
                "mtp.2.markov_head.head.weight", "mtp.2.attn.wo_a.weight", "mtp.0.hc_attn_fn"):
        grad = params[key].grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, key


def test_refit_trains_only_the_confidence_head(world):
    t = dt.DraftTrainer(fresh(world), train_confidence=True)
    try:
        seq = sequence(world)
        trainable = {n for n, p in t.parameters_by_name().items() if p.requires_grad}
        assert trainable and all(".confidence_head." in n for n in trainable)
        loss = dt.refit_loss(t, seq, seq.anchors[:8])
        loss.backward()
        assert all(p.grad is not None for n, p in t.parameters_by_name().items() if n in trainable)
    finally:
        t.release()


def test_a_few_steps_lower_the_loss(trainer, world):
    seq = sequence(world)
    anchors = seq.anchors[:8]
    optimizer = dt.MasterAdamW(trainer.trainable(), lr=3e-3, clip=0.0)
    losses = []
    for _ in range(6):
        optimizer.zero_grad()
        loss, _ = dt.step_loss(trainer, seq, anchors, 0.0, None)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0] * 0.95, losses


def test_export_round_trips_in_checkpoint_dtypes(world):
    t = dt.DraftTrainer(fresh(world))
    try:
        exported = t.export()
    finally:
        t.release()
    _, _, tensors, _, _ = world
    assert not any(n.startswith(("embed.", "head.")) or ".ffn.experts." in n for n in exported)
    for name, value in exported.items():
        assert value.dtype == tensors[name].dtype, name
        assert tuple(value.shape) == tuple(tensors[name].shape), name
    # Untrained export == the checkpoint (FP8 re-quantization is exact at loaded values).
    for name, value in exported.items():
        if value.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
            continue
        assert torch.equal(value.float(), tensors[name].float()), name
    base, round_trip = fresh(world), fresh(world)
    assert round_trip.load_overrides(exported) > 0
    a, b = dict(base.own_parameters()), dict(round_trip.own_parameters())

    def value(params, name):  # FP8 weights by value (the re-quantized scale may be smaller)
        if params[name].dtype == torch.float8_e4m3fn:
            return dt.fp8_dequantize(params[name], params[name.replace(".weight", ".scale")], 32)
        if params[name].dtype == torch.float4_e2m1fn_x2:
            return params[name].view(torch.uint8)
        return params[name].float()

    for name in a:
        if a[name].dtype == torch.float8_e8m0fnu:
            continue
        assert torch.equal(value(a, name), value(b, name)), name


def test_overrides_refuse_frozen_and_unknown_tensors(world):
    modules = fresh(world)
    _, _, tensors, _, _ = world
    with pytest.raises(ValueError, match="frozen"):
        modules.load_overrides({"head.weight": tensors["head.weight"]})
    expert = next(n for n in tensors if ".ffn.experts." in n)
    with pytest.raises(ValueError, match="frozen"):
        modules.load_overrides({expert: tensors[expert]})
    with pytest.raises(ValueError, match="no such"):
        modules.load_overrides({"mtp.0.attn.nope.weight": torch.zeros(1)})
    with pytest.raises(ValueError, match="shape"):
        modules.load_overrides({"mtp.0.attn_norm.weight": torch.zeros(3, dtype=torch.bfloat16)})


def test_fp8_quantize_round_trip_and_pow2_scales():
    w = torch.randn(70, 100, dtype=torch.float32, generator=torch.Generator().manual_seed(3)) * 3
    w[:32, :32] *= 224 / float(w[:32, :32].abs().max())  # a block whose max sits on a power of two
    values, scale = dt.fp8_quantize(w, 32)
    assert values.dtype == torch.float8_e4m3fn and scale.dtype == torch.float8_e8m0fnu
    assert tuple(scale.shape) == (3, 4)
    back = dt.fp8_dequantize(values, scale, 32)
    assert float(values.float().abs().max()) <= 448
    # Re-quantizing is exact in value (the scale may halve when a block's max rounded down to 224 s).
    again, scale2 = dt.fp8_quantize(back, 32)
    assert torch.equal(dt.fp8_dequantize(again, scale2, 32), back)
    rel = (back - w).abs() / w.abs().clamp(min=float(w.abs().max()) * 2 ** -6)
    assert float(rel.max()) <= 2 ** -4


def _entry(logits, temperature=1.0, top_p=1.0, top_k=0):
    values, ids = torch.tensor(logits).sort(descending=True)
    ids = ids[:32]
    return ids.long(), values[:32].float(), float(torch.logsumexp(values, 0)), temperature, top_p, top_k


def test_target_distribution_truncation():
    logits = [0.0] * 40
    logits[3], logits[7], logits[9] = 5.0, 4.0, 1.0
    ids, p, _ = dt.target_distribution(_entry(logits, top_k=2), "cpu")
    assert ids.tolist() == [3, 7] and abs(float(p.sum()) - 1) < 1e-6
    ids, p, _ = dt.target_distribution(_entry(logits, top_p=0.5), "cpu")
    assert int((p > 0).sum()) == 1 and ids[0] == 3 and abs(float(p[0]) - 1) < 1e-6
    ids, p, _ = dt.target_distribution(_entry(logits, temperature=0.5), "cpu")
    assert abs(float(p.sum()) - 1) < 1e-6 and float(p[0]) > 0.8


def test_lk_hybrid_properties():
    vocab = 64
    logits = torch.randn(vocab, dtype=torch.float32, generator=torch.Generator().manual_seed(5)) * 2
    entry = _entry(logits.tolist(), top_k=8)
    ids, p, _ = dt.target_distribution(entry, "cpu")
    row = torch.full((vocab,), -30.0, dtype=torch.float32)
    row[ids] = torch.log(p)
    loss, alpha = dt.lk_loss(row[None], [entry], "cpu")
    assert alpha > 0.999 and float(loss) < 1e-3
    q = torch.zeros(vocab, dtype=torch.float32, requires_grad=True)
    loss, alpha = dt.lk_loss(q[None], [entry], "cpu")
    assert 0 < alpha < 0.5 and float(loss) > 0.1
    loss.backward()
    with torch.no_grad():
        stepped = q - 1.0 * q.grad
    loss2, alpha2 = dt.lk_loss(stepped[None], [entry], "cpu")
    assert float(loss2) < float(loss) and alpha2 > alpha


def test_sampled_rows_take_the_lk_loss(trainer, world):
    seq = sequence(world)
    anchors = seq.anchors[:4]
    vocab = TINY["vocab_size"]
    topk = {}
    for p in anchors:
        logits = torch.randn(vocab, generator=torch.Generator().manual_seed(p)).tolist()
        topk[p + 1] = _entry(logits, temperature=0.8, top_p=0.95)
    seq.topk = topk
    loss, stats = dt.step_loss(trainer, seq, anchors, 0.5, None)
    loss.backward()
    assert stats["lk"] and stats["ce"] and all(0 <= a <= 1 for a in stats["alpha"])


def _write_trace(path: Path, tokens, prefill, hidden, meta=None):
    torch.save({"tokens": torch.tensor(tokens, dtype=torch.int64), "main_hidden": hidden, "prefill": prefill,
                "meta": meta or {}}, path)


def test_holdout_guard(tmp_path, world):
    _, _, _, hidden, _ = world
    g = torch.Generator().manual_seed(7)
    held = torch.randint(0, 500, (41,), generator=g).tolist()
    _write_trace(tmp_path / "held.pt", held, 13, hidden)
    manifest = dt.holdout_manifest([tmp_path / "held.pt"], ngram=8)
    assert manifest["traces"][0]["generated_tokens"] == 41 - 13
    (tmp_path / "holdout.json").write_text(json.dumps(manifest))
    load = dt.load_sequence

    other = torch.randint(0, 500, (41,), generator=g).tolist()
    _write_trace(tmp_path / "ok.pt", other, 13, hidden)
    assert dt.check_holdout([(tmp_path / "ok.pt", load(tmp_path / "ok.pt"))], manifest)["checked"] == 1
    with pytest.raises(ValueError, match="is a hold-out trace"):
        dt.check_holdout([(tmp_path / "held.pt", load(tmp_path / "held.pt"))], manifest)
    copy = tmp_path / "copy.pt"
    _write_trace(copy, held[:13] + other[13:], 13, hidden)
    with pytest.raises(ValueError, match="hold-out prompt"):
        dt.check_holdout([(copy, load(copy))], manifest)
    # A later turn: the held-out answer inside a new prompt.
    later = tmp_path / "later.pt"
    _write_trace(later, other[:5] + held[20:30] + other[15:], 13, hidden)
    with pytest.raises(ValueError, match="windows of the hold-out generations"):
        dt.check_holdout([(later, load(later))], manifest)
    session = tmp_path / "session.pt"
    held_session = tmp_path / "held2.pt"
    _write_trace(held_session, held, 13, hidden, {"session": "s1"})
    manifest2 = dt.holdout_manifest([held_session], ngram=8)
    _write_trace(session, other, 13, hidden, {"session": "s1"})
    with pytest.raises(ValueError, match="hold-out session"):
        dt.check_holdout([(session, load(session))], manifest2)
    with pytest.raises(ValueError, match="missing or empty"):
        dt.check_holdout([(tmp_path / "ok.pt", load(tmp_path / "ok.pt"))], {"kind": "x"})
    # Drop-and-report: leaks go, clean sequences stay, a hold-out input still raises.
    mixed = [(p, load(p)) for p in (tmp_path / "ok.pt", copy, later)]
    report = dt.check_holdout(mixed, manifest, drop=True, max_drop=0.7)
    assert [p for p, _ in report["kept"]] == [tmp_path / "ok.pt"]
    assert [d["path"] for d in report["dropped"]] == [str(copy), str(later)]
    assert "hold-out prompt" in report["dropped"][0]["reason"] and "windows" in report["dropped"][1]["reason"]
    with pytest.raises(ValueError, match="leak into the hold-out set"):
        dt.check_holdout(mixed, manifest, drop=True, max_drop=0.5)
    with pytest.raises(ValueError, match="is a hold-out trace"):
        dt.check_holdout(mixed + [(tmp_path / "held.pt", load(tmp_path / "held.pt"))], manifest, drop=True,
                         max_drop=1.0)


def test_cli_holdout_train_refit_check_record_eval(tmp_path, world):
    """The GPU commands' code paths on CPU (CPU-override): checkpoint -> train -> refit -> check
    -> record --weights -> eval, with the hold-out guard in front of training."""
    from safetensors.torch import save_file

    import dspark_eval as de

    official, _, tensors, hidden, tokens = world
    root = Path(official.__file__).resolve().parents[1]
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp_path / "m.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "m.safetensors" for k in tensors}}))
    held = tmp_path / "held.pt"
    _write_trace(held, tokens, 13, hidden)
    other = torch.randint(0, 500, (41,), generator=torch.Generator().manual_seed(11)).tolist()
    train = tmp_path / "train.pt"
    _write_trace(train, other, 9, hidden)
    model = ["--official", str(root), "--checkpoint", str(tmp_path), "--device", "cpu",
             "--kernel-override", str(root.parent / "kernel_stub.py"), "--max-seq-len", "64"]
    holdout = tmp_path / "holdout.json"
    assert dt.main(["holdout", "--traces", str(held), "--output", str(holdout), "--ngram", "16"]) == 0
    with pytest.raises(ValueError, match="hold-out trace"):
        dt.main(["train", *model, "--traces", str(train), str(held), "--holdout", str(holdout),
                 "--output", str(tmp_path / "x.pt"), "--steps", "1"])
    assert not (tmp_path / "x.pt").exists()
    leak = tmp_path / "leak.pt"  # a later turn quoting the held-out generation: dropped, reported
    _write_trace(leak, other[:20] + tokens[14:34] + other[:1], 9, hidden)
    trained = tmp_path / "trained.pt"
    assert dt.main(["train", *model, "--traces", str(train), str(leak), "--holdout", str(holdout),
                    "--output", str(trained), "--steps", "3", "--batch", "4", "--lr", "1e-3", "--log-every", "1"]) == 0
    meta = json.loads(Path(str(trained) + ".json").read_text())
    assert meta["phase"] == "train" and meta["holdout"]["holdout_traces"] == 1 and meta["traces"] == [str(train)]
    assert meta["holdout"]["dropped_count"] == 1 and meta["holdout"]["dropped"][0]["path"] == str(leak)
    refit = tmp_path / "refit.pt"
    assert dt.main(["refit", *model, "--traces", str(train), "--holdout", str(holdout), "--weights", str(trained),
                    "--output", str(refit), "--steps", "2", "--batch", "4"]) == 0
    a, b = torch.load(trained, weights_only=True), torch.load(refit, weights_only=True)

    def value(d, n):  # FP8 by value: re-quantizing may halve a block's scale (same values)
        if d[n].dtype == torch.float8_e4m3fn:
            return dt.fp8_dequantize(d[n], d[n.replace(".weight", ".scale")], 32)
        return d[n].float()

    assert set(a) == set(b)
    changed = {n for n in a if a[n].dtype != torch.float8_e8m0fnu and not torch.equal(value(a, n), value(b, n))}
    assert changed and all(".confidence_head." in n for n in changed), changed
    assert dt.main(["check", *model, "--trace", str(held), "--weights", str(refit), "--limit", "6"]) == 0
    common = [a for a in model if a not in ("--max-seq-len", "64")]
    assert dr.main(["record", *common, "--trace", str(held), "--output", str(tmp_path / "rec.pt"),
                    "--weights", str(refit), "--head-numerics", "fp8:32x32:ue8m0"]) == 0
    rec = torch.load(tmp_path / "rec.pt", weights_only=True)
    assert rec["provenance"]["weights"]["replaced"] > 0
    out = tmp_path / "eval"
    assert de.main([*common, "--holdout", str(holdout), "--weights", str(refit), "--output", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["pooled"]["anchors"] == 40 - 12 and summary["provenance"]["label"] == "CPU-override"
    cand = torch.load(out / "candidate" / "00-held.pt", weights_only=True)
    assert torch.equal(cand["drafts"], rec["drafts"])  # the eval's candidate arm == record --weights


def test_evaluation_pairs_base_and_candidate(tmp_path, world):
    import dspark_eval as de

    _, _, _, hidden, tokens = world
    t = dt.DraftTrainer(fresh(world))
    try:
        seq = sequence(world)
        optimizer = dt.MasterAdamW(t.trainable(), lr=3e-3, clip=0.0)
        for _ in range(3):
            optimizer.zero_grad()
            loss, _ = dt.step_loss(t, seq, seq.anchors[:8], 0.0, None)
            loss.backward()
            optimizer.step()
        overrides = t.export()
    finally:
        t.release()
    paths = []
    for i, prefill in enumerate((13, 30)):
        path = tmp_path / f"held{i}.pt"
        _write_trace(path, tokens, prefill, hidden)
        paths.append(path)
    results = de.evaluate(fresh(world), paths, overrides, tmp_path / "out")
    pooled = results["pooled"]
    assert pooled["anchors"] == (40 - 12) + (40 - 29)
    assert results["replaced"] == len([n for n in overrides if not n.endswith("wo_a.scale")])
    assert (tmp_path / "out" / "base" / "00-held0.pt").exists() and (tmp_path / "out" / "candidate" / "01-held1.pt").exists()
    base = torch.load(tmp_path / "out" / "base" / "00-held0.pt", weights_only=True)
    cand = torch.load(tmp_path / "out" / "candidate" / "00-held0.pt", weights_only=True)
    assert torch.equal(base["anchors"], cand["anchors"]) and not torch.equal(base["drafts"], cand["drafts"])
    assert results["00-held0"]["paired"]["tokens_per_verify_k5"][0] == results["00-held0"]["base"]["mean_tokens_per_verify_k5"]


# ---- D1: compact traces, the batched hold-out recorder, checkpoint-dtype export -------------------

WINDOW = TINY["window_size"]


def compact(seq, row_base):
    """The w2_convert form of a full sequence: rows from row_base only."""
    return dt.Sequence(list(seq.tokens), seq.main_hidden[row_base:].clone(), seq.prefill, dict(seq.meta),
                       dict(seq.topk), row_base)


def test_compact_sequences_train_like_full_ones(trainer, world):
    full = sequence(world, prefill=13)
    small = compact(full, 13 - WINDOW)
    assert small.anchors == full.anchors and small.positions == full.positions
    assert torch.equal(small.full_main_hidden()[small.row_base:], full.main_hidden[small.row_base:])
    anchors = full.anchors[:6]
    a, _ = dt.step_loss(trainer, full, anchors, 0.0, None)
    b, _ = dt.step_loss(trainer, small, anchors, 0.0, None)
    assert torch.equal(a.detach(), b.detach())
    with pytest.raises(ValueError, match="outside the stored"):
        compact(full, 13 - WINDOW + 1).rows(13 - WINDOW, 20)


def test_batched_holdout_recorder_equals_the_reference(world):
    import dspark_holdout_eval as he

    modules = fresh(world)
    full = sequence(world, prefill=13)
    steps = dr.record(dr.DSparkReference(modules), full.main_hidden, full.tokens, full.prefill)
    t = dt.DraftTrainer(modules)
    try:
        recorded = he.record_trace(t, compact(full, 13 - WINDOW), batch=5)
    finally:
        t.release()
    assert recorded["anchors"] == [s.anchor for s in steps]
    assert recorded["drafts"] == [list(s.tokens) for s in steps]
    reference = [dr.accepted_drafts(s, full.tokens) for s in steps]
    assert he.accepted_counts(recorded["drafts"], recorded["anchors"], full.tokens) == reference
    assert [he.confidence_k(c) for c in recorded["confidence"]] == [dr.confidence_k(s.confidence) for s in steps]


def test_cli_d1_chain_compact_traces_eval_and_patched_source(tmp_path, world):
    """The d1_finetune.sh chain on CPU: compact traces -> train (time budget) -> holdout eval of
    both arms -> compare -> ft patch -> patched source; the drafter loaded from the patched source
    alone drafts exactly what the checkpoint + overrides draft."""
    from safetensors.torch import save_file

    import dspark_ft_export as fx
    import dspark_holdout_eval as he

    official, _, tensors, hidden, tokens = world
    root = Path(official.__file__).resolve().parents[1]
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(ckpt / "m.safetensors"))
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "m.safetensors" for k in tensors}}))
    model = ["--official", str(root), "--checkpoint", str(ckpt), "--device", "cpu",
             "--kernel-override", str(root.parent / "kernel_stub.py"), "--max-seq-len", "64"]

    def save_compact(path, toks, prefill, group):
        base = prefill - WINDOW
        torch.save({"kind": "mirage.d1.compact-trace", "schema": 1, "tokens": torch.tensor(toks, dtype=torch.int64),
                    "main_hidden": hidden[base:].clone(), "row_base": base, "prefill": prefill,
                    "meta": {"group": group}}, path)

    g = torch.Generator().manual_seed(5)
    held = [tmp_path / "h-greedy.pt", tmp_path / "h-sampled.pt"]
    save_compact(held[0], tokens, 13, "holdout")
    save_compact(held[1], torch.randint(0, 500, (41,), generator=g).tolist(), 20, "holdout_sampled")
    train = tmp_path / "t.pt"
    save_compact(train, torch.randint(0, 500, (41,), generator=g).tolist(), 10, "train")
    holdout = tmp_path / "holdout.json"
    assert dt.main(["holdout", "--traces", *map(str, held), "--output", str(holdout), "--ngram", "16"]) == 0
    stopped = tmp_path / "stopped.pt"
    assert dt.main(["train", *model, "--traces", str(train), "--holdout", str(holdout), "--output", str(stopped),
                    "--steps", "50", "--max-seconds", "1e-9"]) == 0
    meta = json.loads(Path(str(stopped) + ".json").read_text())
    assert meta["stopped_by"] == "max_seconds" and meta["steps_done"] == 0
    trained = tmp_path / "trained.pt"
    assert dt.main(["train", *model, "--traces", str(train), "--holdout", str(holdout), "--output", str(trained),
                    "--steps", "4", "--batch", "6", "--lr", "3e-3", "--log-jsonl", str(tmp_path / "steps.jsonl")]) == 0
    assert len((tmp_path / "steps.jsonl").read_text().splitlines()) == 4
    rec = ["record", *model, "--holdout", str(holdout), "--batch", "5"]
    assert he.main([*rec, "--output", str(tmp_path / "base.json")]) == 0
    assert he.main([*rec, "--weights", str(trained), "--output", str(tmp_path / "cand.json")]) == 0
    code = he.main(["compare", str(tmp_path / "base.json"), str(tmp_path / "cand.json"),
                    "--output", str(tmp_path / "decision.json")])
    decision = json.loads((tmp_path / "decision.json").read_text())
    assert code == (0 if decision["decision"]["ship"] else 10)
    assert decision["groups"]["holdout"]["base"]["anchors"] == 40 - 12
    assert decision["groups"]["holdout_sampled"]["base"]["anchors"] == 40 - 19

    patch = tmp_path / "ft-patch.safetensors"
    assert fx.main(["patch", "--overrides", str(trained), "--checkpoint", str(ckpt), "--output", str(patch)]) == 0
    report = json.loads((tmp_path / "ft-patch.json").read_text())
    assert report["changed"] > 0 and all(r["name"].startswith("mtp.") for r in report["tensors"])
    receipt = {"kind": fx.SHARD_RECEIPT_KIND, "files": {"m.safetensors": {
        "bytes": (ckpt / "m.safetensors").stat().st_size, "sha256": fx.sha256_file(ckpt / "m.safetensors"),
        "identity": fx.identity(ckpt / "m.safetensors")}}}
    (tmp_path / "shards.json").write_text(json.dumps(receipt))
    source = tmp_path / "source"
    assert fx.main(["source", "--checkpoint", str(ckpt), "--patch", str(patch), "--receipt",
                    str(tmp_path / "shards.json"), "--output", str(source)]) == 0
    model_ft = [a if a != str(ckpt) else str(source) for a in model]
    assert he.main(["record", *model_ft, "--holdout", str(holdout), "--batch", "5",
                    "--output", str(tmp_path / "ft.json")]) == 0
    cand = json.loads((tmp_path / "cand.json").read_text())["traces"]
    ft = json.loads((tmp_path / "ft.json").read_text())["traces"]
    assert {n: v["drafts"] for n, v in ft.items()} == {n: v["drafts"] for n, v in cand.items()}
    assert {n: v["confidence"] for n, v in ft.items()} == {n: v["confidence"] for n, v in cand.items()}


def test_export_rounds_to_the_checkpoint_dtypes(world):
    t = dt.DraftTrainer(fresh(world))
    try:
        with torch.no_grad():
            norm = t.parameters_by_name()["mtp.0.attn_norm.weight"]
            norm.add_(1e-3 * torch.arange(norm.numel(), dtype=norm.dtype))  # FP32 values off the BF16 grid
        plain = t.export()
        shipped = t.export({"mtp.0.attn_norm.weight": torch.bfloat16})
    finally:
        t.release()
    assert plain["mtp.0.attn_norm.weight"].dtype == norm.dtype
    assert shipped["mtp.0.attn_norm.weight"].dtype == torch.bfloat16
    assert torch.equal(shipped["mtp.0.attn_norm.weight"], plain["mtp.0.attn_norm.weight"].bfloat16())
    modules = fresh(world)
    modules.load_overrides(shipped)  # BF16 into the FP32 parameter: widened, what the package holds
    loaded = dict(modules.own_parameters())["mtp.0.attn_norm.weight"]
    assert torch.equal(loaded, shipped["mtp.0.attn_norm.weight"].to(loaded.dtype))
