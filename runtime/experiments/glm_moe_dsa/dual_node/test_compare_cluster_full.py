"""Literal CPU join regressions: no source/Package admission or GPU qualification."""

import copy
import unittest
from unittest.mock import patch

import compare_cluster_full as compare


def indexes(replicated=False):
    common = {"schema_version": 1, "package_kind": "mirage-expert-execution-package",
              "alignment": compare.BLOCK_ALIGNMENT, "arena_slot_bytes": compare.BLOCK_BYTES,
              "model_id": "zai-org/GLM-5.3", "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
              "compiler_id": "literal", "kernel_id": "literal", "kernel_plugin_abi": 1,
              "quantization_id": "literal", "quantization": {}, "target_sm": "sm_121",
              "workspace": {"input_scale_bytes": 192, "activation_scale_bytes": 64},
              "config_sha256": "a" * 64, "source_layout_sha256": "b" * 64,
              "source_manifest_sha256": "c" * 64}
    result = {}
    for rank in range(2):
        owner = f"owner-{rank}"
        full_domain = rank == 0 or replicated
        blocks = [{"layer_id": layer, "expert_id": eid, "owner": owner,
                   "stored_bytes": compare.BLOCK_BYTES, "sha256": f"{layer * 256 + eid:064x}",
                   "pack_offset": ((layer - 3) * (256 if full_domain else 128) +
                                   (eid if full_domain else eid // 2)) * compare.BLOCK_BYTES,
                   "tensors": []} for layer in range(3, 78)
                  for eid in (range(256) if full_domain else range(1, 256, 2))]
        # A page is the sorted ExpertKey ordinal, not this serialization order.
        result[rank] = {**copy.deepcopy(common), "owner": owner, "blocks": list(reversed(blocks)),
                        "pack_sha256": f"{rank + 1:064x}"}
    return result


def fixture(owner_indexes, empty=None, owner_count=2, route_policy="modulo"):
    pages = {rank: {key: page for page, key in enumerate(sorted(
        (block["layer_id"], block["expert_id"]) for block in index["blocks"]))}
        for rank, index in owner_indexes.items()}
    deployment_sha = "d" * 64  # Original input-byte hash is supplied by Main, not reconstructed.
    deployment = {"schema_version": 1, "connection": "e" * 64, "routed_receipt_sha256": "f" * 64,
                  "positions": 128, "sessions": 1, "record_limit": 4096, "timeout_ms": 1000,
                  "domains": [{"layer": layer, "node": 55 + (layer - 3) * 14} for layer in range(3, 78)],
                  "owners": [{"rank": rank, "ip": f"192.0.2.{rank + 1}", "port": 12001 if rank else 0,
                              "activation_sha256": f"{rank + 1:064x}", "gpu_uuid_hex": f"{rank + 1:032x}"}
                             for rank in range(owner_count)]}
    if route_policy != "modulo":
        deployment["route_policy"] = route_policy
    numerical = {"byte_exact": True, "first_divergence": None, "roles_per_frame": 566,
                 "frame_bytes": compare.FRAME_BYTES, "plan_sha256": compare.PLAN_SHA256,
                 "worker_profile_sha256": compare.PROFILE_SHA256, "routed_observation": "owner_dispatch",
                 "recorded_capture_ledger_consistent": True, "input_contents_reverified": True,
                 "owner_local_lease_ledger_checked": False, "owner_dispatch_join_required": True,
                 "complete_target_qualified": False, "complete_C4": False, "complete_96gib_ledger": False,
                 "producer_execution_proven": False, "frames": [], "compared_frames": 4,
                 "reference_receipt_sha256s": ["1" * 64, "2" * 64]}
    head = {"kind": "owner-dispatch-head-v1", "deployment": deployment_sha,
            "connection": deployment["connection"], "owner_count": owner_count,
            "gpu_uuid_hex": deployment["owners"][0]["gpu_uuid_hex"], "retired": True, "records": []}
    worker = {"kind": "owner-dispatch-worker-v1", "deployment": deployment_sha,
              "connection": deployment["connection"], "owner": 1,
              "gpu_uuid_hex": deployment["owners"][1]["gpu_uuid_hex"],
              "authenticated_close": True, "records": []} if owner_count == 2 else None
    native_steps, consumed = [], [0] * owner_count
    for ordinal in range(4):
        position, replay = ordinal % 2, ordinal // 2
        frame = {"ordinal": ordinal, "position": position, "replay": replay, "input_token": 100 + position,
                 "phase": "prefill", "epoch": ordinal + 1, "session_id": 1, "stream": 0x20000,
                 "greedy": 200 + position, "sha256": f"{ordinal + 1:064x}", "routes": []}
        step = {k: v for k, v in frame.items() if k not in {"ordinal", "sha256", "routes"}}
        step.update(total_launches=1075, resident_launches=1075, routed_launches=0, copies=566,
                    consumed_routes=[], indexer_edges=[], logical_dispatches=75, logical_routes=[])
        for domain_index, domain in enumerate(deployment["domains"]):
            layer, node = domain["layer"], domain["node"]
            ids = [2, 7, 0, 5, 6, 1, 4, 3]
            absent = domain_index % 3 if empty == "mixed" else empty
            if absent in (0, 1):
                ids = [eid * 2 + 1 - absent for eid in range(8)]
            frame["routes"].append({"layer_id": layer, "expert_ids": ids})
            step["logical_routes"].extend({"node": node, "route_index": i, "layer_id": layer,
                                           "expert_id": eid} for i, eid in enumerate(ids))
            dispatch = {"session": 1, "position": position, "node": node, "layer": layer,
                        "route_ids": ids.copy(), "calls": [],
                        "local": {"leases": [], "launched": False, "completed": False, "retired": False}}
            for rank in range(owner_count):
                routes = [(i, eid) for i, eid in enumerate(ids)
                          if (i if route_policy == "balanced-replicated" else eid) % owner_count == rank]
                if not routes:
                    continue
                reads = (len(routes), 0, len(routes), len(routes) // 2)[ordinal]
                call = {"sequence": consumed[rank] + 2, "session": 1, "position": position,
                        "node": node, "layer": layer, "owner": rank, "route_count": len(routes),
                        "request_payload_sha256": f"{1 + ordinal * 1000 + layer * 2 + rank:064x}",
                        "result_payload_sha256": f"{2 + ordinal * 1000 + layer * 2 + rank:064x}",
                        "filesystem_reads": reads, "filesystem_bytes": reads * compare.BLOCK_BYTES,
                        "hit_experts": len(routes) - reads, "acquire_ns": 1, "compute_readback_ns": 2}
                local = {"launched": True, "completed": True, "retired": True, "leases": [
                    {"ordinal": i, "expert_id": eid, "layer": layer,
                     "page": pages[rank][(layer, eid)],
                     "generation": replay + 1,
                     "device_block": 0x10000000 + replay * 0x100000000 + j * compare.BLOCK_BYTES,
                     "block_bytes": compare.BLOCK_BYTES} for j, (i, eid) in enumerate(routes)]}
                dispatch["calls"].append(call)
                if rank:
                    worker["records"].append({**copy.deepcopy(call), "local": local})
                else:
                    dispatch["local"] = local
                consumed[rank] += 1
            head["records"].append(dispatch)
        numerical["frames"].append(frame)
        native_steps.append(step)
    if worker:
        metrics = {name: sum(record[name] for record in worker["records"])
                   for name in ("filesystem_reads", "filesystem_bytes", "hit_experts",
                                "acquire_ns", "compute_readback_ns")}
        worker["counters"] = {"transport": "rdma-rc", "owners": [{
            "owner": 1, "calls": len(worker["records"]),
            "route_count": sum(record["route_count"] for record in worker["records"]), **metrics}]}
    return {"numerical": numerical, "head": head, "workers": {1: worker} if worker else {}, "deployment": deployment,
            "owner_indexes": owner_indexes, "deployment_sha256": deployment_sha, "native_steps": native_steps}


class FullJoinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.indexes = indexes()

    def case(self, empty=None):
        return fixture(self.indexes, empty)

    def test_single_owner_control_is_explicit_and_keeps_all_local_routes(self):
        case = fixture({0: self.indexes[0]}, owner_count=1)
        # Missing a Worker must never silently turn a two-node qualification
        # into a local-only pass. The control is selected by the caller.
        with self.assertRaisesRegex(ValueError, "exactly two owners"):
            compare.join_full_dispatches(**case)
        result = compare.join_full_dispatches(**case, expected_owner_count=1)
        self.assertEqual(result["owner_call_counts"], [300])
        self.assertEqual(result["owner_catalog_key_counts"], [19200])
        self.assertEqual(result["owner_local_leases_checked"], 2400)
        self.assertEqual(result["remote_payload_sha256_pairs_joined"], 0)
        self.assertEqual(result["owner_metrics"][0]["filesystem_reads"], 1500)
        self.assertEqual(result["owner_metrics"][0]["hit_experts"], 900)
        self.assertEqual(result["kind"], "private-full-target-one-owner-ledger-join")
        self.assertFalse(result["full_model_or_generation_qualified"])

    def test_single_owner_control_rejects_extra_peer_missing_lease_and_replay(self):
        mutations = [
            lambda c: c["workers"].update({1: {}}),
            lambda c: c["owner_indexes"].update({1: self.indexes[1]}),
            lambda c: c["head"]["records"][0]["local"]["leases"].pop(),
            lambda c: c["head"]["records"][150]["calls"][0].update(sequence=2),
            lambda c: c["head"]["records"][0]["calls"][0].update(owner=1),
        ]
        for i, mutation in enumerate(mutations):
            with self.subTest(mutation=i):
                case = fixture({0: self.indexes[0]}, owner_count=1)
                mutation(case)
                with self.assertRaises(ValueError):
                    compare.join_full_dispatches(**case, expected_owner_count=1)
        for count in (True, 0, 3):
            with self.subTest(owner_count=count):
                with self.assertRaises(ValueError):
                    compare.join_full_dispatches(**self.case(), expected_owner_count=count)

    def test_complete_layers_original_ordinals_sorted_pages_and_honest_scope(self):
        case = self.case()
        before = copy.deepcopy({k: v for k, v in case.items() if k != "owner_indexes"})
        # Imported helpers must not reopen a payload, Package or JSON-indicated path.
        with patch("builtins.open", side_effect=AssertionError("unexpected file open")), \
             patch("os.open", side_effect=AssertionError("unexpected FD open")):
            result = compare.join_full_dispatches(**case)
        self.assertEqual(result["owner_call_counts"], [300, 300])
        self.assertEqual(result["owner_route_counts"], [1200, 1200])
        self.assertEqual(result["owner_catalog_key_counts"], [19200, 9600])
        self.assertEqual(result["logical_dispatches_checked"], 300)
        self.assertEqual(result["owner_local_leases_checked"], 2400)
        self.assertEqual(result["remote_payload_sha256_pairs_joined"], 300)
        self.assertEqual([f["owner_call_counts"] for f in result["frames"]], [[75, 75]] * 4)
        for field in ("request_payload_bytes_rehashed", "result_payload_bytes_rehashed", "full_UMA_proven",
                      "full_model_or_generation_qualified", "actual_process_exit_proven_by_comparator",
                      "source_and_activation_actual_bytes_verified", "pack_file_bytes_read_by_comparator"):
            self.assertIs(result[field], False)
        self.assertEqual(before, {k: v for k, v in case.items() if k != "owner_indexes"})

    def test_balanced_replicated_catalogs_dispatch_exact_four_by_four(self):
        case = fixture(indexes(replicated=True), route_policy="balanced-replicated")
        result = compare.join_full_dispatches(**case)
        self.assertEqual(result["route_policy"], "balanced-replicated")
        self.assertEqual(result["owner_catalog_key_counts"], [19200, 19200])
        self.assertEqual(result["owner_call_counts"], [300, 300])
        for dispatch in case["head"]["records"]:
            self.assertEqual([call["route_count"] for call in dispatch["calls"]], [4, 4])

    def test_modulo_full_catalog_keeps_actual_pages_and_parity_ownership(self):
        case = fixture(indexes(replicated=True), empty="mixed")
        before = copy.deepcopy(case["owner_indexes"])
        result = compare.join_full_dispatches(**case)
        self.assertEqual(result["route_policy"], "modulo")
        self.assertEqual(result["owner_catalog_key_counts"], [19200, 19200])
        self.assertEqual(result["owner_call_counts"], [200, 200])
        self.assertEqual(case["owner_indexes"], before)
        # Full-package capability neither forces 4/4 dispatch nor renumbers
        # the Worker's pages to those of a synthetic odd-only catalog.
        first = case["workers"][1]["records"][0]["local"]["leases"]
        self.assertEqual([lease["ordinal"] for lease in first], list(range(8)))
        self.assertEqual([lease["page"] for lease in first], list(range(1, 16, 2)))
        for rank, records in ((0, case["head"]["records"]), (1, case["workers"][1]["records"])):
            self.assertTrue(all(lease["expert_id"] % 2 == rank for record in records
                                for lease in record["local"]["leases"]))

    def test_modulo_full_catalog_rejects_holes_unrouted_corruption_and_wrong_page(self):
        for kind in ("missing_even", "sha", "source", "owner", "odd_page"):
            with self.subTest(kind=kind):
                case = fixture(indexes(replicated=True))
                blocks = case["owner_indexes"][1]["blocks"]
                block = next(b for b in blocks if (b["layer_id"], b["expert_id"]) == (40, 128))
                if kind == "missing_even":
                    blocks.remove(block)
                    message = "actual owner catalog domain"
                elif kind == "odd_page":
                    lease = case["workers"][1]["records"][0]["local"]["leases"][0]
                    lease["page"] = (lease["layer"] - 3) * 128 + lease["expert_id"] // 2
                    message = "owner-local catalog page"
                else:
                    if kind == "sha": block["sha256"] = "f" * 64
                    elif kind == "source": block["tensors"] = [{"source_sha256": "f" * 64}]
                    else: block["owner"] = "other"
                    message = "Block/Package owner" if kind == "owner" else "Worker Block differs"
                with self.assertRaisesRegex(ValueError, message):
                    compare.join_full_dispatches(**case)

    def test_catalog_domain_is_not_an_arbitrary_superset_of_odd_routes(self):
        case = self.case(); case["owner_indexes"] = copy.deepcopy(self.indexes)
        extra = copy.deepcopy(case["owner_indexes"][0]["blocks"][-1])
        extra["owner"] = case["owner_indexes"][1]["owner"]
        case["owner_indexes"][1]["blocks"].append(extra)
        with self.assertRaisesRegex(ValueError, "actual owner catalog domain"):
            compare.join_full_dispatches(**case)
        case = fixture(indexes(replicated=True), route_policy="balanced-replicated")
        case["owner_indexes"][1] = self.indexes[1]
        with self.assertRaisesRegex(ValueError, "actual owner catalog domain"):
            compare.join_full_dispatches(**case)

    def test_worker_counters_must_match_complete_records(self):
        case = self.case()
        case["workers"][1]["counters"]["owners"][0]["hit_experts"] += 1
        with self.assertRaisesRegex(ValueError, "Worker counters"):
            compare.join_full_dispatches(**case)

    def test_eviction_new_generation_and_same_numeric_addresses_on_other_gpu_are_legal(self):
        case = self.case()
        first, reset = case["head"]["records"][0], case["head"]["records"][150]
        self.assertNotEqual(first["local"]["leases"][0]["generation"], reset["local"]["leases"][0]["generation"])
        self.assertNotEqual(first["local"]["leases"][0]["device_block"], reset["local"]["leases"][0]["device_block"])
        self.assertEqual(first["local"]["leases"][0]["device_block"],
                         case["workers"][1]["records"][0]["local"]["leases"][0]["device_block"])
        self.assertEqual(reset["calls"][0]["sequence"], 152)
        result = compare.join_full_dispatches(**case)
        self.assertEqual(result["owner_metrics"][0]["filesystem_reads"], 750)
        self.assertEqual(result["owner_metrics"][0]["hit_experts"], 450)

    def test_empty_owners_no_calls_or_leases_and_sequence_skips_empty_demands(self):
        for empty, expected in ((0, [0, 300]), (1, [300, 0]), ("mixed", [200, 200])):
            with self.subTest(empty=empty):
                result = compare.join_full_dispatches(**self.case(empty))
                self.assertEqual(result["owner_call_counts"], expected)
                self.assertEqual(result["owner_local_leases_checked"], 2400)
        case = self.case(0)
        case["head"]["records"][0]["local"]["launched"] = True
        with self.assertRaisesRegex(ValueError, "local launched"):
            compare.join_full_dispatches(**case)
        case = self.case(1)
        case["workers"][1]["records"].append({})
        with self.assertRaisesRegex(ValueError, "unjoined Worker"):
            compare.join_full_dispatches(**case)

    def test_numerical_mode_success_and_complete_frame_guards(self):
        for field, value in (("routed_observation", "local_plugin"), ("byte_exact", False),
                             ("byte_exact", 1), ("first_divergence", {}), ("roles_per_frame", 565),
                             ("owner_local_lease_ledger_checked", True), ("compared_frames", 3),
                             ("plan_sha256", "a" * 64), ("worker_profile_sha256", "a" * 64),
                             ("input_contents_reverified", False)):
            with self.subTest(field=field):
                case = self.case(); case["numerical"][field] = value
                with self.assertRaises(ValueError):
                    compare.join_full_dispatches(**case)
        case = self.case(); del case["numerical"]["first_divergence"]
        with self.assertRaises(ValueError):
            compare.join_full_dispatches(**case)

    def test_identity_sequence_reset_routes_and_omitted_extra_calls_fail(self):
        mutations = [
            lambda c: c["deployment"].update(sessions=2),  # Prefix3 is not the full Plan.
            lambda c: c["deployment"].update(record_limit=299),
            lambda c: c["deployment"]["domains"][1].update(node=55),
            lambda c: c["deployment"]["owners"][1].update(gpu_uuid_hex=c["deployment"]["owners"][0]["gpu_uuid_hex"]),
            lambda c: c["head"]["records"][150]["calls"][0].update(sequence=2),
            lambda c: c["head"]["records"][0]["calls"].reverse(),
            lambda c: c["head"]["records"][0]["calls"].pop(),
            lambda c: c["head"]["records"].append(copy.deepcopy(c["head"]["records"][0])),
            lambda c: c["workers"][1]["records"].pop(),
            lambda c: c["workers"][1]["records"].append(copy.deepcopy(c["workers"][1]["records"][0])),
            lambda c: c["workers"][1]["records"][0].update(sequence=3),
            lambda c: c["workers"][1].update(connection="a" * 64),
            lambda c: c["head"].update(deployment="a" * 64),
            lambda c: c["workers"][1].update(gpu_uuid_hex="a" * 32),
            lambda c: c["workers"][1].update(authenticated_close=False),
            lambda c: c["head"].update(retired=False),
            lambda c: c["head"]["records"][0].update(node=56),
            lambda c: c["head"]["records"][1].update(layer=3),
            lambda c: c["head"]["records"][0]["route_ids"].reverse(),
            lambda c: c["head"]["records"][0]["calls"][0].update(owner=True),
            lambda c: c["numerical"]["frames"][2].update(replay=0),
            lambda c: c["numerical"]["frames"][2].update(session_id=2),
            lambda c: c["native_steps"][0]["logical_routes"][0].update(node=0),
            lambda c: c["native_steps"][0]["logical_routes"][0].update(device_block=0),
            lambda c: c["native_steps"][0]["logical_routes"].reverse(),
            lambda c: c["native_steps"][0]["logical_routes"].pop(),
            lambda c: c["native_steps"][0].update(input_token=0),
            lambda c: c["native_steps"][0].update(consumed_routes=[{}]),
            lambda c: c["numerical"]["frames"][0]["routes"][0]["expert_ids"].__setitem__(0, 7),
        ]
        for i, mutation in enumerate(mutations):
            with self.subTest(mutation=i):
                case = self.case(); mutation(case)
                with self.assertRaises(ValueError):
                    compare.join_full_dispatches(**case)

    def test_owner_lease_ordinals_pages_alias_retirement_and_bounds(self):
        for field, value in (("ordinal", 0), ("expert_id", 2), ("layer", 4), ("page", 7),
                             ("generation", 0), ("generation", True), ("device_block", 0),
                             ("device_block", 4097), ("device_block", compare.U64), ("block_bytes", 52)):
            with self.subTest(field=field):
                case = self.case()
                case["workers"][1]["records"][0]["local"]["leases"][0][field] = value
                with self.assertRaises(ValueError):
                    compare.join_full_dispatches(**case)
        for flag in ("launched", "completed", "retired"):
            for rank in (0, 1):
                case = self.case()
                local = case["head"]["records"][0]["local"] if rank == 0 else case["workers"][1]["records"][0]["local"]
                local[flag] = False
                with self.assertRaises(ValueError):
                    compare.join_full_dispatches(**case)
        for change in ("overlap", "duplicate", "missing"):
            case = self.case(); leases = case["workers"][1]["records"][0]["local"]["leases"]
            if change == "overlap": leases[1]["device_block"] = leases[0]["device_block"] + 4096
            elif change == "duplicate": leases[1] = copy.deepcopy(leases[0])
            else: leases.pop()
            with self.assertRaises(ValueError):
                compare.join_full_dispatches(**case)

    def test_payload_sha_is_cross_observed_not_recomputed_and_metrics_conserve(self):
        for name, value in (("request_payload_sha256", "a" * 64), ("result_payload_sha256", "a" * 64),
                            ("filesystem_reads", 0), ("hit_experts", 1), ("filesystem_bytes", 1),
                            ("acquire_ns", True), ("compute_readback_ns", -1), ("route_count", 8)):
            with self.subTest(field=name):
                case = self.case(); case["workers"][1]["records"][0][name] = value
                with self.assertRaises(ValueError):
                    compare.join_full_dispatches(**case)
        # Agreement alone cannot admit malformed hashes or impossible metrics.
        for name, value in (("request_payload_sha256", "bad"), ("result_payload_sha256", "bad"),
                            ("filesystem_reads", 0), ("hit_experts", 1), ("filesystem_bytes", 1),
                            ("acquire_ns", True), ("compute_readback_ns", -1)):
            case = self.case()
            case["head"]["records"][0]["calls"][1][name] = value
            case["workers"][1]["records"][0][name] = value
            with self.assertRaises(ValueError):
                compare.join_full_dispatches(**case)
        case = self.case()
        for name in ("request_payload_sha256", "result_payload_sha256"):
            case["head"]["records"][0]["calls"][1][name] = "a" * 64
            case["workers"][1]["records"][0][name] = "a" * 64
        result = compare.join_full_dispatches(**case)
        self.assertFalse(result["request_payload_bytes_rehashed"])
        self.assertFalse(result["result_payload_bytes_rehashed"])

    def test_catalog_geometry_ownership_and_metadata_closure(self):
        for kind in ("missing", "duplicate", "even", "owner", "sha", "source"):
            with self.subTest(kind=kind):
                case = self.case(); case["owner_indexes"] = copy.deepcopy(self.indexes)
                index = case["owner_indexes"][1]
                if kind == "missing": index["blocks"].pop()
                elif kind == "duplicate": index["blocks"].append(copy.deepcopy(index["blocks"][0]))
                elif kind == "even": index["blocks"][0]["expert_id"] = 254
                elif kind == "owner": index["blocks"][0]["owner"] = "other"
                elif kind == "sha": index["blocks"][0]["sha256"] = "a" * 64
                else: index["source_manifest_sha256"] = "a" * 64
                with self.assertRaises(ValueError):
                    compare.join_full_dispatches(**case)
        for rank in ("1", True):
            case = self.case(); case["workers"] = {rank: case["workers"][1]}
            with self.assertRaises(ValueError):
                compare.join_full_dispatches(**case)
        case = self.case(); case["deployment"]["owners"].append(copy.deepcopy(case["deployment"]["owners"][1]))
        with self.assertRaisesRegex(ValueError, "exactly two owners"):
            compare.join_full_dispatches(**case)


if __name__ == "__main__":
    unittest.main()
