"""Offline tests for the Kimi V2 1,177-token numerical divergence diagnostic."""
from __future__ import annotations

from array import array
import hashlib
import json
import math
from pathlib import Path
import sys

import pytest

from scripts import kimi_v2_divergence_diag as diag


class FakeV2Pipeline:
    """Deterministic in-memory mock of V2Pipeline recording exact prefill/decode/snapshot sequences."""

    def __init__(self, *, vocab: int = 256, logit_perturbation_by_mode: dict[str, tuple[int, float]] | None = None):
        self.vocab = vocab
        self.history: list[int] = []
        self.checkpoints: dict[int, list[int]] = {}
        self.ops: list[tuple] = []
        self.used_snapshot_restore = False
        self.used_single_decode_during_prefix = False
        self.tail_prefill_chunk_len: int | None = None
        self.perturbation = logit_perturbation_by_mode or {}

    def reset(self):
        self.history.clear()
        self.checkpoints.clear()
        self.ops.append(("R",))
        self.used_snapshot_restore = False
        self.used_single_decode_during_prefix = False
        self.tail_prefill_chunk_len = None

    def save(self):
        pos = len(self.history)
        self.checkpoints[pos] = list(self.history)
        self.ops.append(("S", pos))

    def restore(self, target: int) -> int:
        if target not in self.checkpoints:
            raise KeyError(f"missing checkpoint at {target}")
        self.history = list(self.checkpoints[target])
        self.used_snapshot_restore = True
        self.ops.append(("L", target))
        return target

    def forward(self, ids: list[int], logits: bool = True):
        pos = len(self.history)
        n = len(ids)
        self.ops.append(("F" if logits else "P", pos, n))
        if not logits:
            self.tail_prefill_chunk_len = n
        elif pos > 0 and n == 1 and pos < 1120:
            self.used_single_decode_during_prefix = True
        self.history.extend(ids)
        if not logits:
            return array("f")

        # Build deterministic logits for next token; perturb based on exact execution path if configured.
        row = array("f", [-10.0] * self.vocab)
        step_tok = ord("7") if len(self.history) % 2 == 1 else ord("3")
        row[step_tok] = 5.0
        row[ord("a")] = 4.5

        if self.used_snapshot_restore and "forced_snapshot_restore" in self.perturbation:
            tid, delta = self.perturbation["forced_snapshot_restore"]
            row[tid] += delta
        elif self.used_single_decode_during_prefix and "resident_decode_reuse" in self.perturbation:
            tid, delta = self.perturbation["resident_decode_reuse"]
            row[tid] += delta
        elif self.tail_prefill_chunk_len == 56 and "cold_split_1120" in self.perturbation:
            tid, delta = self.perturbation["cold_split_1120"]
            row[tid] += delta
        return row


def test_reconstruct_fixture_matches_parallel_history_first_and_builds_turn2_request():
    turn1_req = diag.build_turn1_request(model="kimi-k3.1-pro")
    assert turn1_req["messages"][0]["role"] == "system"
    assert turn1_req["messages"][1]["role"] == "user"
    # Cycle 1 groups alpha + beta into a 2-call batch; cycles 2 & 3 stay serial.
    assistants = [m for m in turn1_req["messages"] if m["role"] == "assistant"]
    assert len(assistants[0]["tool_calls"]) == 2
    assert len(assistants[1]["tool_calls"]) == 1

    # Turn-2 request appends the parallel east+west assistant turn + both tool results cleanly.
    turn1_assistant = {
        "role": "assistant",
        "content": None,
        "reasoning_content": "Check east and west in parallel.",
        "tool_calls": [
            {"id": "call_e", "type": "function", "function": {"name": "inspect_job", "arguments": '{"job":"east"}'}},
            {"id": "call_w", "type": "function", "function": {"name": "inspect_job", "arguments": '{"job":"west"}'}},
        ],
    }
    turn2_req = diag.build_turn2_request(turn1_req, turn1_assistant)
    assert turn2_req["messages"][:-3] == turn1_req["messages"]
    assert turn2_req["messages"][-2] == {"role": "tool", "tool_call_id": "call_e", "content": "finished 39"}
    assert turn2_req["messages"][-1] == {"role": "tool", "tool_call_id": "call_w", "content": "finished 34"}


def test_six_controlled_arms_execute_exact_chunk_and_restore_sequences():
    # Synthetic 1,177-token prompt with Turn 1 ending at 1,033, 87 decoded tokens to 1,120,
    # template marks at 87 and 172, and 56 tail prefill tokens + 1 final logits token = 1,177.
    prompt_ids = [(i * 13 + 7) % 200 for i in range(1177)]
    pipe = FakeV2Pipeline(vocab=256)

    arms = diag.run_controlled_arms(
        pipe,
        prompt_ids=prompt_ids,
        template_marks=(87, 172),
        turn1_prompt_len=1033,
        reuse_pos=1120,
        max_decode_steps=4,
        eos_ids=frozenset(),
        vocab_size=256,
    )
    assert list(arms) == list(diag.DIAG_ARMS)

    # Verify exact prefill/decode/snapshot op sequence for every arm!
    assert arms["cold_marked"]["ops"][:5] == [("R",), ("P", 0, 87), ("P", 87, 85), ("P", 172, 1004), ("F", 1176, 1)]
    assert arms["cold_unsplit"]["ops"][:3] == [("R",), ("P", 0, 1176), ("F", 1176, 1)]
    assert arms["cold_split_1120"]["ops"][:6] == [
        ("R",), ("P", 0, 87), ("P", 87, 85), ("P", 172, 948), ("P", 1120, 56), ("F", 1176, 1),
    ]
    assert arms["cold_split_1112_n64"]["ops"][:6] == [
        ("R",), ("P", 0, 87), ("P", 87, 85), ("P", 172, 940), ("P", 1112, 64), ("F", 1176, 1),
    ]
    # Resident decode reuse: Turn-1 prefill up to 1032, then 88 single-token F steps (1032..1119 -> pos 1120),
    # then P 1120 56 + F 1176 1 with ZERO snapshot restore ("L")!
    res_ops = arms["resident_decode_reuse"]["ops"]
    assert res_ops[:4] == [("R",), ("P", 0, 87), ("P", 87, 85), ("P", 172, 860)]
    assert not any(op[0] == "L" for op in res_ops)
    assert ("P", 1120, 56) in res_ops
    assert ("F", 1176, 1) in res_ops

    # Forced snapshot restore: saves at 1120, advances with dummy tokens, restores 1120 via ("L", 1120), then P 1120 56!
    snap_ops = arms["forced_snapshot_restore"]["ops"]
    assert ("S", 1120) in snap_ops
    assert ("L", 1120) in snap_ops
    assert snap_ops.index(("S", 1120)) < snap_ops.index(("L", 1120)) < snap_ops.index(("P", 1120, 56))

    # SHA-256 of prompt IDs matches raw uint32 little-endian bytes.
    expected_sha = hashlib.sha256(array("I", prompt_ids).tobytes()).hexdigest()
    assert diag.prompt_ids_sha256(prompt_ids) == expected_sha


def test_pairwise_comparison_attributes_snapshot_vs_decode_vs_moe_n64_divergence():
    prompt_ids = [(i * 13 + 7) % 200 for i in range(1177)]

    # Case 1: Perturb ONLY forced_snapshot_restore -> must pinpoint snapshot_restore_bug!
    pipe1 = FakeV2Pipeline(vocab=256, logit_perturbation_by_mode={"forced_snapshot_restore": (ord("a"), 2.0)})
    arms1 = diag.run_controlled_arms(
        pipe1, prompt_ids=prompt_ids, template_marks=(87, 172), turn1_prompt_len=1033,
        reuse_pos=1120, max_decode_steps=3, eos_ids=frozenset(), vocab_size=256,
    )
    cmp1 = diag.compare_arm_runs(arms1)
    assert cmp1["pairs"]["forced_snapshot_restore_vs_resident_decode_reuse"]["same_greedy_sequence"] is False
    assert cmp1["pairs"]["forced_snapshot_restore_vs_resident_decode_reuse"]["first_argmax_diverge_step"] == 0
    assert "snapshot_save_restore_mismatch" in cmp1["attribution_hints"]

    # Case 2: Perturb ONLY n=56 tail prefill (cold_split_1120) -> must pinpoint moe_ep_col_rs_or_tail_chunk!
    pipe2 = FakeV2Pipeline(vocab=256, logit_perturbation_by_mode={"cold_split_1120": (ord("a"), 2.0)})
    arms2 = diag.run_controlled_arms(
        pipe2, prompt_ids=prompt_ids, template_marks=(87, 172), turn1_prompt_len=1033,
        reuse_pos=1120, max_decode_steps=3, eos_ids=frozenset(), vocab_size=256,
    )
    cmp2 = diag.compare_arm_runs(arms2)
    assert cmp2["pairs"]["cold_split_1120_vs_cold_split_1112_n64"]["same_greedy_sequence"] is False
    assert cmp2["pairs"]["cold_split_1120_vs_cold_marked"]["same_greedy_sequence"] is False
    assert "tail_chunk_n56_vs_n64_moe_or_wy_shift" in cmp2["attribution_hints"]

    # Case 3: Perturb ONLY resident_decode_reuse -> must pinpoint ar_decode_vs_prefill_on_turn1!
    pipe3 = FakeV2Pipeline(vocab=256, logit_perturbation_by_mode={"resident_decode_reuse": (ord("a"), 2.0)})
    arms3 = diag.run_controlled_arms(
        pipe3, prompt_ids=prompt_ids, template_marks=(87, 172), turn1_prompt_len=1033,
        reuse_pos=1120, max_decode_steps=3, eos_ids=frozenset(), vocab_size=256,
    )
    cmp3 = diag.compare_arm_runs(arms3)
    assert cmp3["pairs"]["resident_decode_reuse_vs_cold_split_1120"]["same_greedy_sequence"] is False
    assert "turn1_ar_decode_vs_prefill_shift" in cmp3["attribution_hints"]

    # Ensure strict JSON serialization (allow_nan=False).
    json.dumps(cmp3, ensure_ascii=False, allow_nan=False)


def test_save_arm_artifacts_and_cli_inspect_fixture(tmp_path: Path):
    prompt_ids = [(i * 7 + 3) % 200 for i in range(1177)]
    pipe = FakeV2Pipeline(vocab=256)
    arms = diag.run_controlled_arms(
        pipe, prompt_ids=prompt_ids, template_marks=(87, 172), turn1_prompt_len=1033,
        reuse_pos=1120, max_decode_steps=3, eos_ids=frozenset(), vocab_size=256,
    )
    art_dir = tmp_path / "artifacts"
    diag.save_arm_artifacts(art_dir, prompt_ids, arms)
    assert (art_dir / "prompt.ids").stat().st_size == 1177 * 4
    for name in diag.DIAG_ARMS:
        assert (art_dir / f"{name}.teacher").stat().st_size == 3 * 4
        assert (art_dir / f"{name}.scores").stat().st_size == 3 * 256 * 4

    out_json = tmp_path / "fixture.json"
    assert diag.main(["inspect-fixture", "--out", str(out_json)]) == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["expected_turn2_sha256_prefix"] == "32edbb887ab9f193"
    assert doc["audit_constants"]["kda_wy_chunk"] == 32
    assert doc["audit_constants"]["moe_ep_col_rs_min_n"] == 64


def test_forward_matches_native_pipeline_and_all_steps_are_validated():
    class Invalid(FakeV2Pipeline):
        def forward(self, ids, logits=True):
            row = super().forward(ids, logits)
            if logits and len(self.history) == 1178:
                row[0] = math.nan
            return row

    with pytest.raises(ValueError, match="non-finite"):
        diag.run_controlled_arms(Invalid(), prompt_ids=[8] * 1177, max_decode_steps=2, vocab_size=256)


def test_fixture_is_a_complete_ordered_pair_with_unique_ids():
    req = diag.build_turn1_request()
    msg = diag.build_turn2_fixture()["messages"][-3]
    assert diag.build_turn2_request(req, msg) == diag.build_turn2_fixture()
    for duplicate in ("id", "function"):
        bad = json.loads(json.dumps(msg))
        bad["tool_calls"][1][duplicate] = bad["tool_calls"][0][duplicate]
        with pytest.raises(ValueError):
            diag.build_turn2_request(req, bad)


def test_snapshot_float_difference_without_changed_winner_is_visible(tmp_path):
    pipe = FakeV2Pipeline(logit_perturbation_by_mode={"forced_snapshot_restore": (ord("a"), 0.1)})
    arms = diag.run_controlled_arms(pipe, prompt_ids=[8]*1177, max_decode_steps=2, vocab_size=256)
    report = diag.compare_arm_runs(arms)
    assert "snapshot_logits_changed" in report["attribution_hints"]
    assert arms["resident_decode_reuse"]["ops"].count(("S", 1120)) == 1
    diag.save_arm_artifacts(tmp_path, [8]*1177, arms)
    for arm in arms:
        for ext, work in [("ids", "prompt.ids"), ("teacher", "target.ids")]:
            assert (tmp_path/arm/("0."+ext)).read_bytes() == (tmp_path/arm/work).read_bytes()
        assert (tmp_path/arm/"0.scores").read_bytes() == (tmp_path/(arm+".scores")).read_bytes()


def test_compare_layer_taps_locates_first_nonzero_and_significant_layer(tmp_path: Path):
    import struct

    def f32_to_bf16_u16(vals):
        out = array("H")
        for v in vals:
            u = struct.unpack("<I", struct.pack("<f", float(v)))[0]
            out.append(u >> 16)
        return out.tobytes()

    left = tmp_path / "left.bin"
    right = tmp_path / "right.bin"
    meta_rows = [
        {"pos": 1175, "layer": -1, "stage": "embed", "kind": "embed", "l2": 2.0, "max_abs": 1.0, "fnv1a64": "aaa"},
        {"pos": 1175, "layer": 0, "stage": "post_attn", "kind": "kda", "l2": 2.0, "max_abs": 1.0, "fnv1a64": "bbb"},
        {"pos": 1175, "layer": 0, "stage": "post_mlp", "kind": "dense", "l2": 2.0, "max_abs": 1.0, "fnv1a64": "ccc"},
    ]
    Path(f"{left}.jsonl").write_text("\n".join(json.dumps(r) for r in meta_rows) + "\n", encoding="utf-8")
    Path(f"{right}.jsonl").write_text("\n".join(json.dumps(r) for r in meta_rows) + "\n", encoding="utf-8")

    base = [1.0, -1.0, 0.5, -0.5]
    shifted = [1.25, -1.0, 0.5, -0.5]
    left.write_bytes(f32_to_bf16_u16(base) + f32_to_bf16_u16(shifted) + f32_to_bf16_u16(shifted))
    right.write_bytes(f32_to_bf16_u16(base) + f32_to_bf16_u16(base) + f32_to_bf16_u16(base))

    out_json = tmp_path / "diff.json"
    assert diag.main(["compare-taps", "--left", str(left), "--right", str(right), "--hidden-size", "4", "--out", str(out_json)]) == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["rows_compared"] == 3
    assert rep["first_nonzero_diff"]["layer"] == 0
    assert rep["first_nonzero_diff"]["stage"] == "post_attn"
    assert rep["first_nonzero_diff"]["kind"] == "kda"
    assert rep["first_significant_diff"]["layer"] == 0
    assert rep["rows"][0]["bit_diffs"] == 0


def test_kda_four_mode_switch_and_layer_tap_static_contracts():
    root = Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "kimi_k31"
    prefill = (root / "v2_prefill.cuh").read_text(encoding="utf-8")
    v2 = (root / "k31_v2.cu").read_text(encoding="utf-8")

    # The test parser keeps the negative control. Serving must resolve BF16
    # to the race-free 4-barrier pipelined implementation even when explicitly configured.
    for tok in ("kBf16", "kBf16Sync", "kBf16Pipe", "kTf32", "kFp32", "MIRAGE_K31_KDA_WY_PREC", "k_prefill_kda_seq_fp32"):
        assert tok in prefill
    assert 'if (!env || !env[0] || std::strcmp(env, "bf16") == 0) return KdaWyMode::kBf16;' in prefill
    assert "return mode == KdaWyMode::kBf16 ? KdaWyMode::kBf16Pipe : mode;" in prefill
    assert "KdaWyMode mode = kda_wy_mode()" in prefill
    # Both missing s_A __syncthreads() barriers isolated behind FixSync template parameter.
    assert "if constexpr (FixSync) __syncthreads();\n    load_mat32x128_h(Q);" in prefill
    assert "if constexpr (FixSync) __syncthreads();\n    load_mat32x128_h(K);" in prefill
    # Layer tap is strictly opt-in via env vars and default OFF.
    assert "MIRAGE_K31_LAYER_TAP_OUT" in v2
    assert "MIRAGE_K31_LAYER_TAP_POS" in v2
    assert (root / "v2_kda_chunk_invariance_test.cu").is_file()


@pytest.mark.parametrize("positions", [([], []), ([1174], [1175]), ([1175, 1175], [1175, 1175])])
def test_layer_taps_reject_empty_misaligned_or_appended_samples(tmp_path, positions):
    paths = [tmp_path / name for name in ("a.bin", "b.bin")]
    for file, points in zip(paths, positions):
        file.write_bytes(bytes(2 * len(points)))
        Path(f"{file}.jsonl").write_text("".join(
            json.dumps(dict(pos=p, layer=0, stage="post_attn", kind="kda")) + "\n" for p in points))
    with pytest.raises(ValueError):
        diag.compare_layer_taps(*paths, hidden_size=1)


def test_compare_layer_taps_handles_variable_width_layer0_subtaps(tmp_path: Path):
    import struct

    def pack_bf16(vals):
        out = array("H")
        for v in vals:
            out.append(struct.unpack("<I", struct.pack("<f", float(v)))[0] >> 16)
        return out.tobytes()

    left = tmp_path / "l0_a.bin"
    right = tmp_path / "l0_b.bin"
    meta = [
        {"pos": 1175, "layer": 0, "stage": "l0_x_in", "kind": "kda_in", "elems": 6, "fnv1a64": "1"},
        {"pos": 1175, "layer": 0, "stage": "l0_raw_q", "kind": "kda_in", "elems": 4, "fnv1a64": "2"},
        {"pos": 1175, "layer": 0, "stage": "l0_b_buf", "kind": "kda_in", "elems": 2, "fnv1a64": "3"},
    ]
    Path(f"{left}.jsonl").write_text("\n".join(json.dumps(r) for r in meta) + "\n", encoding="utf-8")
    Path(f"{right}.jsonl").write_text("\n".join(json.dumps(r) for r in meta) + "\n", encoding="utf-8")

    left.write_bytes(pack_bf16([1, 2, 3, 4, 5, 6]) + pack_bf16([1.0, 2.0, 3.0, 4.0]) + pack_bf16([0.5, -0.5]))
    right.write_bytes(pack_bf16([1, 2, 3, 4, 5, 6]) + pack_bf16([1.0, 2.25, 3.0, 4.0]) + pack_bf16([0.5, -0.5]))

    rep = diag.compare_layer_taps(left, right)
    assert rep["rows_compared"] == 3
    assert [r["elems"] for r in rep["rows"]] == [6, 4, 2]
    assert rep["first_nonzero_diff"]["stage"] == "l0_raw_q"
    assert rep["rows"][0]["bit_diffs"] == 0
    assert rep["rows"][2]["bit_diffs"] == 0


def test_kda_dbuf_five_barrier_and_q8_notile_static_contracts():
    root = Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "kimi_k31"
    prefill = (root / "v2_prefill.cuh").read_text(encoding="utf-8")
    v2 = (root / "k31_v2.cu").read_text(encoding="utf-8")

    assert "MIRAGE_K31_Q8_NO_TILE" in prefill
    assert "MIRAGE_K31_LAYER0_SUBTAP" in v2
    assert 'if (std::strcmp(env, "bf16_dbuf") == 0) return KdaWyMode::kBf16Dbuf;' in prefill
    start = prefill.index("k_wy_kda_scan_v6_bf16_dbuf(")
    end = prefill.index("k_wy_kda_scan_v6_bf16_pipe(", start)
    body = prefill[start:end]
    assert "BF s_A[2][32][136];" in body
    assert "<= 49152" in body
    loop_body = body[body.index("for (int ch_id = 0;") :]
    assert loop_body.count("__syncthreads();") == 5

    # Verify 4-barrier cp.async software-pipelined bf16_pipe scan contracts.
    assert 'if (std::strcmp(env, "bf16_pipe") == 0) return KdaWyMode::kBf16Pipe;' in prefill
    p_start = prefill.index("k_wy_kda_scan_v6_bf16_pipe(")
    p_end = prefill.index("k_wy_kda_gate_out_bf16(", p_start)
    p_body = prefill[p_start:p_end]
    assert "BF s_A[2][32][136];" in p_body
    assert "<= 49152" in p_body
    assert "cp.async.cg.shared.global" in p_body
    assert "cp.async.commit_group;" in p_body
    assert p_body.count("cp.async.wait_group 0;") == 4  # prologue + Stage 1 + Stage 3 + Stage 4 (has_next)
    assert "if (num_chunks <= 0) return;" in p_body
    assert "if (has_next)" in p_body
    p_loop = p_body[p_body.index("for (int ch_id = 0;") :]
    assert p_loop.count("__syncthreads();") == 4
    # Ensure s_dec is loaded in Stage 3 (before Barrier #3) and NOT touched in Stage 4 prefetch.
    stage3_to_4 = p_loop[p_loop.index("// Stage 3:") : p_loop.index("// Stage 4:")]
    stage4 = p_loop[p_loop.index("// Stage 4:") :]
    assert "s_dec[tid] = dec_all[" in stage3_to_4
    assert "s_dec[tid] =" not in stage4
    # Ensure FP32 M -> BF16 conversion semantics are preserved.
    assert "__float2bfloat16_rn(M[idx])" in p_loop
    # Ensure serving default resolves unset/"bf16" to kBf16Pipe (never unsynced kBf16).
    assert "return mode == KdaWyMode::kBf16 ? KdaWyMode::kBf16Pipe : mode;" in prefill


def test_blas_no_reduced_red_startup_log_and_cache_isolation_contracts():
    root = Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "kimi_k31"
    prefill = (root / "v2_prefill.cuh").read_text(encoding="utf-8")
    v2 = (root / "k31_v2.cu").read_text(encoding="utf-8")
    pipe = (root / "v2_pipeline.py").read_text(encoding="utf-8")
    dep = (root / "deploy.py").read_text(encoding="utf-8")
    mk = (root / "Makefile").read_text(encoding="utf-8")

    # 1. Default OFF switch + cuBLAS flag + runtime cublasGetMathMode verification.
    assert "MIRAGE_K31_BLAS_NO_REDUCED_RED" in prefill
    assert "CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION" in prefill
    assert "cublasGetMathMode(handle, &math_mode)" in prefill
    assert "bool disallow_reduced_precision_reduction = false;" in prefill

    # 2. Worker READY stderr startup log exposes active precision config.
    assert '<< ", kda_wy=" << kda_wy_mode_name(kda_wy_mode())' in v2
    assert '<< ", blas_no_reduced_red=" << blas.disallow_reduced_precision_reduction' in v2
    assert '<< ", blas_math=0x"' in v2

    # 3. Worker-side prefix cache header + disk filename isolation (unchanged when default/bf16_pipe).
    assert "precision_cache_tag()" in v2
    assert 'if (wm != KdaWyMode::kBf16Pipe) append(std::string("kda_wy=") + kda_wy_mode_name(wm));' in v2
    assert "prefix_cache_header(" in v2
    assert "prefix_cache_file(" in v2

    # 4. Frontend & deploy env forwarding + namespace isolation (aligned with C++ kBf16Pipe default).
    for key in ("MIRAGE_K31_KDA_WY_PREC", "MIRAGE_K31_BLAS_NO_REDUCED_RED", "MIRAGE_K31_Q8_NO_TILE"):
        assert f'"{key}"' in pipe
    assert 'if kda_wy not in ("", "bf16", "bf16_pipe"):' in pipe
    assert "V2_LAYOUT + v2_precision_cache_suffix()" in pipe
    assert "_V2_FORWARD_ENVS" in dep

    # 5. Standalone single-GPU cuBLAS test and Makefile target exist.
    assert (root / "v2_blas_chunk_invariance_test.cu").is_file()
    assert "v2_blas_chunk_invariance_test:" in mk
