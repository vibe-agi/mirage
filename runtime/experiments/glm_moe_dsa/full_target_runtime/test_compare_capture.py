"""HOST-ONLY literal file captures; these fixtures are not GPU evidence."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from full_target_runtime.compare_capture import compare_capture, ComparisonMismatch
from full_target_build.coordinator import derive_full_plan
from full_generation_reference import capture as reference_files
from mirage.errors import MirageError


REPO = Path(__file__).resolve().parents[4]
ORIGINAL = REPO / "reports/glm53-753b-full-target-bringup/worker-reference-preflight/first-position"


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def sha(value):
    return hashlib.sha256(value).hexdigest()


def literal_capture(root, *, positions=1, replays=1):
    """Original metadata shapes plus explicit literal bytes, never model math."""
    root = root.resolve()
    reference, actual = root / "reference", root / "capture"
    reference.mkdir(); actual.mkdir()
    template = json.loads((ORIGINAL / "verified/positions/position-000/receipt.json").read_bytes())
    profile = json.loads((ORIGINAL / "progress.json").read_bytes())["resume_contract"]["worker_reference_profile"]
    profile_raw = json.dumps(profile, sort_keys=True, separators=(",", ":")).encode()
    graph = (REPO / "reports/glm53-753b-fp8-native-graph.json").read_bytes()
    plan = derive_full_plan(graph)
    nodes = {node["node_id"]: (index, node) for index, node in enumerate(plan["nodes"])}
    buffers = {item["buffer_id"]: item for item in plan["buffers"]}
    roles, payloads, receipts = [], [], []
    for position in range(positions):
        row = copy.deepcopy(template)
        row.update(position=position, input_token=9703 if not position else 11, greedy=7)
        base = reference / "positions" / f"position-{position:03d}"
        base.mkdir(parents=True)
        raws = {}
        for layer in row["layers"]:
            layer_id = layer["layer_id"]
            folder = base / f"layer-{layer_id:03d}"
            folder.mkdir()
            for name, item in layer["artifacts"].items():
                if name == "topk":
                    raw = struct.pack("<2048i", *range(position + 1), *([-1] * (2047-position)))
                elif name == "route_ids":
                    raw = struct.pack("<8i", 0, 1, 2, 3, 4, 5, 6, 7)
                else:
                    raw = bytes(item["bytes"])
                (folder / item["file"]).write_bytes(raw)
                item["sha256"] = sha(raw)
                raws[layer_id, name] = raw
        (base / "tail").mkdir()
        for name, item in row["tail"].items():
            raw = (struct.pack("<q", 7) if name == "greedy" else
                   bytes(14) + b"\x80\x3f" + bytes(item["bytes"]-16) if name == "all_logits" else
                   bytes(item["bytes"]))
            (base / "tail" / item["file"]).write_bytes(raw)
            item["sha256"] = sha(raw)
            raws[-1, name] = raw
        receipt = encoded(row)
        (base / "receipt.json").write_bytes(receipt)
        receipts.append(sha(receipt))
        pieces, offset = [], 0

        def append(layer, name, raw_role, buffer):
            nonlocal offset
            item = buffers[buffer]
            if not position:
                roles.append({"layer": layer, "role": name, "buffer_id": buffer, "offset": offset,
                              "bytes": item["bytes"], "dtype": {"bf16":"BF16", "uint8":"U8", "int32":"I32", "int64":"I64"}[item["dtype"]],
                              "shape": item["shape"], "element_strides": item["element_strides"]})
            pieces.append(raws[layer, raw_role]); offset += item["bytes"]

        latest = None
        for layer in row["layers"]:
            i = layer["layer_id"]; prefix = f"activation.layer.{i}"
            append(i, "input_hidden", "input_hidden", "activation.embedding" if not i else f"activation.layer.{i-1}.ffn_output")
            if i: append(i, "input_residual", "input_residual", "state.residual")
            append(i, "hidden", "hidden", prefix + ".ffn_output")
            append(i, "residual", "residual", "state.residual")
            append(i, f"model.layers.{i}.self_attn.attn", "mla_cache", f"state.layer.{i}.mla_cache")
            if "indexer_cache" in layer["artifacts"]:
                latest = i
                append(i, f"model.layers.{i}.self_attn.indexer.k_cache", "indexer_cache", f"state.layer.{i}.indexer_cache")
            append(i, "topk", "topk", f"activation.layer.{latest}.selected_positions")
            if "route_ids" in layer["artifacts"]: append(i, "route_ids", "route_ids", prefix + ".route_ids")
        append(-1, "final_norm", "final_norm", "output.final_hidden")
        append(-1, "logits", "all_logits", "output.logits")
        append(-1, "greedy", "greedy", "output.greedy_token")
        payloads.append(b"".join(pieces))
    assert len(roles) == 566 and len(payloads[0]) == 11_689_320
    layout = {"kind":"mirage-full-target-diagnostic-layout", "schema_version":1,
              "frame_bytes":11_689_320, "maximum_frames":positions*replays,
              "layout_metadata":{"plan_sha256":sha(encoded(plan)), "node_count":1150, "roles":roles,
                  "excluded_reference_roles":["tail.final_residual"],
                  "scope":"actual native ports; complete layer states, Router IDs, caches and tail; no reference inputs"},
              "diagnostic_only":True, "numerical_accepted":False}
    (actual / "layout.json").write_bytes(encoded(layout))
    for ordinal in range(positions*replays):
        position = ordinal % positions
        edges, routes, latest = [], [], None
        for layer in range(78):
            producer_id = f"layer.{layer}.indexer_topk"
            if producer_id in nodes: latest = nodes[producer_id][0]
            consumer = nodes[f"layer.{layer}.sparse_attention"][0]
            endpoint = {"pointer":0x10000000+latest*16384, "stream":0x8000, "bytes":8192,
                        "epoch":ordinal+1, "position":position, "session_id":1}
            edges.append({"producer_node":latest, "consumer_node":consumer,
                          "producer":{**endpoint,"node":latest}, "consumer":{**endpoint,"node":consumer}})
            if layer >= 3:
                for route in range(8):
                    routes.append({"node":nodes[f"layer.{layer}.routed_expert"][0], "route_index":route,
                        "layer_id":layer, "expert_id":route, "page_index":(layer-3)*256+route,
                        "generation":ordinal*75+layer, "device_block":0x100000000+route*38_043_648,
                        "block_bytes":38_043_648})
        step = {"replay":ordinal//positions, "position":position, "input_token":9703 if not position else 11,
                "phase":"prefill", "greedy":7, "epoch":ordinal+1, "session_id":1, "stream":0x8000,
                "total_launches":1150, "resident_launches":1075, "routed_launches":75, "copies":566,
                "consumed_routes":routes, "indexer_edges":edges}
        stem = f"frame-{ordinal:06d}"
        (actual / (stem+".bin")).write_bytes(payloads[position])
        (actual / (stem+".json")).write_bytes(encoded({"ordinal":ordinal, "file":stem+".bin", "bytes":11_689_320,
            "sha256":sha(payloads[position]), "actual_step_metadata":step, "diagnostic_only":True, "numerical_accepted":False}))
    return actual, reference, {"reference_receipt_sha256s":tuple(receipts), "worker_profile_json":profile_raw,
                               "expected_frames":positions*replays}


def owner_metadata(actual):
    """Only change literal dispatch metadata; keep all reference/raw bytes."""
    for path in actual.glob("frame-*.json"):
        item = json.loads(path.read_bytes())
        step = item["actual_step_metadata"]
        step.update(total_launches=1075, routed_launches=0, logical_dispatches=75,
                    logical_routes=[{k: use[k] for k in ("node", "route_index", "layer_id", "expert_id")}
                                    for use in step["consumed_routes"]])
        step["consumed_routes"] = []
        path.write_bytes(encoded(item))


class ComparisonTest(unittest.TestCase):
    def test_owner_dispatch_is_explicit_and_local_default_result_is_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            actual, reference, args = literal_capture(Path(folder), positions=2, replays=2)
            local = compare_capture(actual, reference, **args)
            self.assertEqual(encoded(local), encoded(compare_capture(
                actual, reference, **args, routed_observation="local_plugin")))
            with self.assertRaises(ValueError):
                compare_capture(actual, reference, **args, routed_observation="owner_dispatch")
            owner_metadata(actual)
            with self.assertRaisesRegex(ValueError, "step fields"):
                compare_capture(actual, reference, **args)
            result = compare_capture(actual, reference, **args, routed_observation="owner_dispatch")
            self.assertEqual(result, {**local, "routed_observation": "owner_dispatch",
                                     "owner_local_lease_ledger_checked": False,
                                     "owner_dispatch_join_required": True})
            self.assertFalse(result["complete_target_qualified"])

    def test_unknown_dispatch_mode_cannot_autoselect_a_weaker_ledger(self):
        for mode in (None, True, 0, "", "auto", "local", "OWNER_DISPATCH", [], {}):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "routed_observation"):
                compare_capture("unused", "unused", reference_receipt_sha256s=(),
                                worker_profile_json=b"", expected_frames=1, routed_observation=mode)

    def test_owner_ledger_rejects_fake_pointers_order_missing_duplicate_and_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            actual, reference, args = literal_capture(Path(folder))
            owner_metadata(actual); args["routed_observation"] = "owner_dispatch"
            self.assertTrue(compare_capture(actual, reference, **args)["byte_exact"])
            path = actual / "frame-000000.json"; original = path.read_bytes()
            mutations = [
                lambda s: s["logical_routes"].reverse(),
                lambda s: s["logical_routes"].__setitem__(1, copy.deepcopy(s["logical_routes"][0])),
                lambda s: s["logical_routes"].pop(),
                lambda s: s["logical_routes"].append(copy.deepcopy(s["logical_routes"][0])),
                lambda s: s["logical_routes"][0].update(device_block=0),
                lambda s: s["logical_routes"][0].update(page_index=0, generation=1, block_bytes=38_043_648),
                lambda s: s["logical_routes"][0].update(route_index=True),
                lambda s: s["logical_routes"][0].update(layer_id=4),
                lambda s: s["logical_routes"][0].update(expert_id=256),
                lambda s: s["logical_routes"][0].update(node=0),
                lambda s: s["consumed_routes"].append({"device_block": 0}),
                lambda s: s.update(consumed_routes=0),
                lambda s: s.pop("consumed_routes"),
                lambda s: s.pop("logical_routes"),
                lambda s: s.update(logical_routes={}),
                lambda s: s.update(logical_dispatches=74),
                lambda s: s.update(logical_dispatches=True),
                lambda s: s.update(total_launches=1150),
                lambda s: s.update(resident_launches=1074),
                lambda s: s.update(routed_launches=75),
                lambda s: s.update(copies=565),
                lambda s: s.update(routed_observation="local_plugin"),
            ]
            for case, mutate in enumerate(mutations):
                with self.subTest(case=case):
                    item = json.loads(original); mutate(item["actual_step_metadata"])
                    path.write_bytes(encoded(item))
                    with self.assertRaises(ValueError):
                        compare_capture(actual, reference, **args)
            path.write_bytes(original)

    def test_owner_mode_keeps_raw_first_difference_indexer_and_feedback_gates(self):
        with tempfile.TemporaryDirectory() as folder:
            actual, reference, args = literal_capture(Path(folder))
            owner_metadata(actual); args["routed_observation"] = "owner_dispatch"
            path = actual / "frame-000000.json"; original = path.read_bytes()
            raw_path = actual / "frame-000000.bin"; original_raw = raw_path.read_bytes()
            roles = json.loads((actual / "layout.json").read_bytes())["layout_metadata"]["roles"]
            for role in (roles[0], next(r for r in roles if r["role"] == "route_ids"), roles[-2]):
                with self.subTest(role=role["role"]):
                    changed = bytearray(original_raw); changed[role["offset"]] ^= 1
                    item = json.loads(original); item["sha256"] = sha(changed)
                    raw_path.write_bytes(changed); path.write_bytes(encoded(item))
                    with self.assertRaises(ComparisonMismatch) as failure:
                        compare_capture(actual, reference, **args)
                    self.assertEqual((failure.exception.first_divergence["layer"],
                                      failure.exception.first_divergence["role"],
                                      failure.exception.first_divergence["byte_offset"]),
                                     (role["layer"], role["role"], 0))
            raw_path.write_bytes(original_raw)
            for mutate in (lambda s: s["indexer_edges"][3]["consumer"].update(pointer=0),
                           lambda s: s["indexer_edges"].pop(),
                           lambda s: s.update(input_token=9), lambda s: s.update(greedy=9),
                           lambda s: s.update(epoch=0)):
                item = json.loads(original); mutate(item["actual_step_metadata"])
                path.write_bytes(encoded(item))
                with self.assertRaises(ValueError):
                    compare_capture(actual, reference, **args)
            path.write_bytes(original)

    def test_complete_literal_p0_uses_external_reference_and_actual_route_ledger(self):
        with tempfile.TemporaryDirectory() as folder:
            actual, reference, args = literal_capture(Path(folder))
            report = compare_capture(actual, reference, **args)
            self.assertTrue(report["byte_exact"])
            self.assertEqual((report["compared_frames"], report["roles_per_frame"], report["frame_bytes"]), (1, 566, 11_689_320))
            self.assertEqual(report["frames"][0]["greedy"], 7)
            self.assertEqual(report["frames"][0]["routes"][0], {"layer_id":3, "expert_ids":[0,1,2,3,4,5,6,7]})
            self.assertFalse(report["complete_target_qualified"])

    def test_same_numeric_topk_cannot_hide_wrong_producer(self):
        with tempfile.TemporaryDirectory() as folder:
            actual, reference, args = literal_capture(Path(folder))
            self.assertTrue(compare_capture(actual, reference, **args)["byte_exact"])
            path = actual / "frame-000000.json"
            value = json.loads(path.read_bytes())
            edge = value["actual_step_metadata"]["indexer_edges"][3]
            edge["producer_node"] = edge["producer"]["node"] = 23  # L1, not the real L2 producer37.
            path.write_bytes(encoded(value))
            with self.assertRaisesRegex(ValueError, "producer"):
                compare_capture(actual, reference, **args)

    def test_unrequested_additional_frame_is_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            actual, reference, args = literal_capture(Path(folder))
            self.assertTrue(compare_capture(actual, reference, **args)["byte_exact"])
            (actual / "frame-000001.bin").write_bytes(b"incomplete unexpected forward")
            with self.assertRaisesRegex(ValueError, "directory"):
                compare_capture(actual, reference, **args)

    def test_logical_page_is_bound_to_expert_key_not_an_arena_slot(self):
        with tempfile.TemporaryDirectory() as folder:
            actual, reference, args = literal_capture(Path(folder))
            self.assertTrue(compare_capture(actual, reference, **args)["byte_exact"])
            path = actual / "frame-000000.json"
            value = json.loads(path.read_bytes())
            value["actual_step_metadata"]["consumed_routes"][0]["page_index"] = 9
            path.write_bytes(encoded(value))
            with self.assertRaisesRegex(ValueError, "page"):
                compare_capture(actual, reference, **args)

    def test_reference_same_numeric_shared_topk_still_requires_real_source_layer(self):
        with tempfile.TemporaryDirectory() as folder:
            actual, reference, args = literal_capture(Path(folder))
            self.assertTrue(compare_capture(actual, reference, **args)["byte_exact"])
            path = reference / "positions/position-000/receipt.json"
            row = json.loads(path.read_bytes())
            row["layers"][3]["indexer_source_layer"] = 1
            raw = encoded(row); path.write_bytes(raw)
            args["reference_receipt_sha256s"] = (sha(raw),)
            with self.assertRaisesRegex(ValueError, "reference producer"):
                compare_capture(actual, reference, **args)

    def test_contiguous_positions_and_reset_keep_actual_session_stream(self):
        with tempfile.TemporaryDirectory() as folder:
            actual, reference, args = literal_capture(Path(folder), positions=2, replays=2)
            report = compare_capture(actual, reference, **args)
            self.assertEqual([row["position"] for row in report["frames"]], [0,1,0,1])
            path = actual / "frame-000001.json"
            value = json.loads(path.read_bytes())
            value["actual_step_metadata"]["session_id"] = 9
            for edge in value["actual_step_metadata"]["indexer_edges"]:
                edge["producer"]["session_id"] = edge["consumer"]["session_id"] = 9
            path.write_bytes(encoded(value))
            with self.assertRaisesRegex(ValueError, "session/stream"):
                compare_capture(actual, reference, **args)

    def test_first_difference_is_role_byte_not_only_greedy(self):
        with tempfile.TemporaryDirectory() as folder:
            actual, reference, args = literal_capture(Path(folder))
            self.assertTrue(compare_capture(actual, reference, **args)["byte_exact"])
            frame = actual / "frame-000000.bin"; index = actual / "frame-000000.json"
            original, original_index = frame.read_bytes(), index.read_bytes()
            roles = json.loads((actual / "layout.json").read_bytes())["layout_metadata"]["roles"]
            for layer, name, shift, replacement in ((0,"input_hidden",3,b"\x01"),(3,"route_ids",0,b"\x01"),(-1,"logits",1,b"\x7f")):
                with self.subTest(role=name):
                    role = next(r for r in roles if (r["layer"],r["role"]) == (layer,name))
                    changed = bytearray(original); changed[role["offset"]+shift] = replacement[0]
                    value = json.loads(original_index); value["sha256"] = sha(changed)
                    frame.write_bytes(changed); index.write_bytes(encoded(value))
                    with self.assertRaises(ComparisonMismatch) as failure:
                        compare_capture(actual, reference, **args)
                    difference = failure.exception.first_divergence
                    self.assertEqual((difference["layer"],difference["role"],difference["byte_offset"]), (layer,name,shift))
                    self.assertEqual((difference["expected"],difference["actual"]), (original[role["offset"]+shift],replacement[0]))
                    difference["role"] = "caller mutation"
                    self.assertEqual(failure.exception.first_divergence["role"], name)
                    self.assertEqual(failure.exception.actual_summary["greedy"], 7)
                    if name == "route_ids":
                        self.assertEqual(failure.exception.actual_summary["routes"][0]["expert_ids"], [1,1,2,3,4,5,6,7])
            frame.write_bytes(original); index.write_bytes(original_index)

    def test_layout_offset_shape_stride_and_unknown_roles_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            actual, reference, args = literal_capture(Path(folder))
            self.assertTrue(compare_capture(actual, reference, **args)["byte_exact"])
            path = actual / "layout.json"; original = path.read_bytes()
            for key, bad in (("offset",2),("shape",[6144,1]),("element_strides",[1,1]),("role","unrecognized"),("layer",False)):
                with self.subTest(field=key):
                    value = json.loads(original); value["layout_metadata"]["roles"][0][key] = bad
                    path.write_bytes(encoded(value))
                    with self.assertRaisesRegex(ValueError, "layout"):
                        compare_capture(actual, reference, **args)
            path.write_bytes(original)

    def test_raw_missing_bad_hash_truncated_trailing_fifo_and_symlink_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            actual, reference, args = literal_capture(Path(folder))
            self.assertTrue(compare_capture(actual, reference, **args)["byte_exact"])
            path = actual / "frame-000000.bin"; index = actual / "frame-000000.json"
            original, original_index = path.read_bytes(), index.read_bytes()
            for case in ("missing","hash","truncated","trailing","fifo","symlink"):
                with self.subTest(case=case):
                    path.unlink()
                    if case == "fifo": os.mkfifo(path)
                    elif case == "symlink": path.symlink_to(reference / "positions/position-000/tail/all_logits.bin")
                    elif case != "missing":
                        changed = original[:-1] if case == "truncated" else original+b"x" if case == "trailing" else b"x"+original[1:]
                        path.write_bytes(changed)
                        if case != "hash":
                            value = json.loads(original_index); value["sha256"] = sha(changed); index.write_bytes(encoded(value))
                    with self.assertRaises((ValueError,OSError,MirageError)):
                        compare_capture(actual, reference, **args)
                    if path.exists() or path.is_symlink(): path.unlink()
                    path.write_bytes(original); index.write_bytes(original_index)

    def test_reference_receipt_anchor_metadata_and_nonfinite_raw_are_not_self_trusted(self):
        with tempfile.TemporaryDirectory() as folder:
            actual, reference, args = literal_capture(Path(folder))
            self.assertTrue(compare_capture(actual, reference, **args)["byte_exact"])
            with self.assertRaisesRegex(ValueError, "SHA"):
                compare_capture(actual, reference, **{**args,"reference_receipt_sha256s":("0"*64,)})
            path = reference / "positions/position-000/receipt.json"; original = path.read_bytes()
            for key,bad in (("shape",[6144,1]),("element_strides",[1,1]),("dtype","F32")):
                with self.subTest(field=key):
                    value = json.loads(original); value["layers"][0]["artifacts"]["input_hidden"][key] = bad
                    raw = encoded(value); path.write_bytes(raw)
                    with self.assertRaisesRegex(ValueError,"descriptor"):
                        compare_capture(actual,reference,**{**args,"reference_receipt_sha256s":(sha(raw),)})
            value = json.loads(original)
            target = reference / "positions/position-000/layer-000/input_hidden.bin"
            bad_raw = b"\xc0\x7f" + bytes(12286)  # Explicit BF16 NaN.
            target.write_bytes(bad_raw); value["layers"][0]["artifacts"]["input_hidden"]["sha256"] = sha(bad_raw)
            raw = encoded(value); path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError,"finite"):
                compare_capture(actual,reference,**{**args,"reference_receipt_sha256s":(sha(raw),)})

    def test_route_order_position_boolean_and_stale_endpoint_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            actual, reference, args = literal_capture(Path(folder))
            self.assertTrue(compare_capture(actual,reference,**args)["byte_exact"])
            path = actual / "frame-000000.json"; original = path.read_bytes()
            for case in ("order","position","boolean","stale","pointer","generation","missing_route","missing_edge"):
                with self.subTest(case=case):
                    value=json.loads(original); step=value["actual_step_metadata"]
                    if case == "order": step["consumed_routes"][0],step["consumed_routes"][1]=step["consumed_routes"][1],step["consumed_routes"][0]
                    elif case == "position": step["position"]=1
                    elif case == "boolean": step["epoch"]=True
                    elif case == "stale": step["indexer_edges"][3]["producer"]["epoch"]=0
                    elif case == "pointer": step["indexer_edges"][3]["consumer"]["pointer"]+=8192
                    elif case == "generation": step["consumed_routes"][0]["generation"]=0
                    elif case == "missing_route": step["consumed_routes"].pop()
                    else: step["indexer_edges"].pop()
                    path.write_bytes(encoded(value))
                    with self.assertRaises(ValueError): compare_capture(actual,reference,**args)
            path.write_bytes(original)

    def test_profile_mismatch_and_incomplete_reference_sequence_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            actual, reference, args = literal_capture(Path(folder))
            for overrides in ({"worker_profile_json":b"{}"},{"reference_receipt_sha256s":()},
                              {"expected_frames":True},{"expected_frames":2}):
                with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                    compare_capture(actual,reference,**{**args,**overrides})

    def test_actual_read_seam_mutation_is_reverified_before_return(self):
        with tempfile.TemporaryDirectory() as folder:
            actual, reference, args = literal_capture(Path(folder))
            self.assertTrue(compare_capture(actual,reference,**args)["byte_exact"])
            original_read = reference_files.read_regular
            target = reference / "positions/position-000/layer-000/input_hidden.bin"
            entered = mutated = False

            def external_read(path, *limits):
                nonlocal entered,mutated
                raw = original_read(path,*limits)
                if Path(path) == actual / "frame-000000.bin" and not mutated:
                    entered=True; target.write_bytes(b"\x01"+bytes(12287)); mutated=True
                return raw

            with patch.object(reference_files,"read_regular",side_effect=external_read):
                with self.assertRaisesRegex(ValueError,"changed before return"):
                    compare_capture(actual,reference,**args)
            self.assertTrue(entered and mutated)


if __name__ == "__main__":
    unittest.main()
