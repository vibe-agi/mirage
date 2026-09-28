"""Literal CPU evidence-join tests. No synthetic pass is a CUDA qualification."""

from __future__ import annotations

import copy
import json
import os
import signal
import struct
import tempfile
import unittest
from pathlib import Path

import compare_cluster_prefix as compare


def frame(ids):
    parts = []
    for role in compare.p0.ROLES:
        raw = bytes(role.size)
        if role.role == "topk":
            raw = struct.pack("<2048i", 0, *([-1] * 2047))
        elif role.role == "route_ids":
            raw = struct.pack("<8i", *ids)
        elif role.role == "ffn_input":
            raw = b"\x80\x3f" * 6144
        parts.append(raw)
    return b"".join(parts)


def fixture(parts, count=2):
    ids = list(struct.unpack("<8i", parts[26].raw))
    config = {"schema_version": 1, "connection": "c" * 64,
              "routed_receipt_sha256": "b" * 64,
              "owners": [{"rank": rank, "ip": f"192.0.2.{rank + 1}",
                          "port": 12000 + rank if rank else 0,
                          "activation_sha256": "a" * 64,
                          "gpu_uuid_hex": f"{rank + 1:032x}"} for rank in range(count)],
              "domains": [{"layer": 3, "node": 55}], "positions": 128,
              "sessions": 2, "record_limit": 16, "timeout_ms": 1000}
    deployment = compare.frozen._sha(compare.frozen.aot.canonical_json(config))
    execution = {"position": 0, "positions": 1, "steps": 4, "sessions": 2, "resets": 2,
                 "frame_bytes": compare.p0.FRAME_BYTES, "platform_resources_retired": True,
                 "raw_bytes": compare.p0.FRAME_BYTES, "supplied_tokens_only": True,
                 "complete_C4": False, "numerical_gate_passed": False, "observations": []}
    head = {"kind": "owner-dispatch-head-v1", "deployment": deployment,
            "connection": config["connection"], "owner_count": count,
            "gpu_uuid_hex": config["owners"][0]["gpu_uuid_hex"], "retired": True, "records": []}
    workers = {rank: {"kind": "owner-dispatch-worker-v1", "deployment": deployment,
                      "connection": config["connection"], "owner": rank,
                      "gpu_uuid_hex": config["owners"][rank]["gpu_uuid_hex"],
                      "authenticated_close": True, "records": []} for rank in range(1, count)}
    # The Head has a superset; a remote owner uses its compact, sorted catalog.
    pages = {rank: {(3, eid): page for page, eid in enumerate(
        range(256) if rank == 0 else [eid for eid in range(256) if eid % count == rank])}
             for rank in range(count)}
    for step in range(4):
        lifecycle, replay = divmod(step, 2)
        session = lifecycle + 1
        endpoint = {"pointer": 0x10000, "bytes": 8192, "stream": 0x20000,
                    "epoch": step + 1, "position": 0, "session_id": session,
                    "buffer_id": "activation.layer.2.selected_positions"}
        execution["observations"].append({"lifecycle": lifecycle, "replay": replay,
            "position": 0, "epoch": step + 1, "session_id": session, "stream": 0x20000,
            "launches": 59, "resident_launches": 59, "routed_launches": 0, "copies": 35,
            "shared_captures": 1, "logical_dispatches": 1, "route_ids": list(ids),
            "producer": {**endpoint, "order": 37}, "consumer": {**endpoint, "order": 49}})
        dispatch = {"session": session, "position": 0, "node": 55, "layer": 3,
                    "route_ids": list(ids), "calls": [],
                    "local": {"leases": [], "launched": False, "completed": False, "retired": False}}
        for rank in range(count):
            routes = [(ordinal, eid) for ordinal, eid in enumerate(ids) if eid % count == rank]
            if not routes:
                continue
            count_local = len(routes)
            reads = count_local if step == 0 else 0
            call = {"sequence": 2 + step, "session": session, "position": 0,
                    "node": 55, "layer": 3, "owner": rank, "route_count": count_local,
                    "request_payload_sha256": compare.frozen._sha(
                        b"".join(struct.pack(">II", *r) for r in routes) + parts[28].raw),
                    "result_payload_sha256": f"{rank + step + 1:064x}",
                    "filesystem_reads": reads, "filesystem_bytes": reads * compare.BLOCK_BYTES,
                    "hit_experts": count_local - reads, "acquire_ns": 0, "compute_readback_ns": 0}
            lease = {"launched": True, "completed": True, "retired": True, "leases": [
                {"ordinal": ordinal, "expert_id": eid, "layer": 3, "page": pages[rank][(3, eid)],
                 "generation": eid + 1, "device_block": 0x10000000 + i * compare.BLOCK_BYTES,
                 "block_bytes": compare.BLOCK_BYTES} for i, (ordinal, eid) in enumerate(routes)]}
            dispatch["calls"].append(call)
            if rank == 0:
                dispatch["local"] = lease
            else:
                workers[rank]["records"].append({**copy.deepcopy(call), "local": lease})
        head["records"].append(dispatch)
    return [config, deployment, execution, head, workers, pages, parts]


class JoinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with compare.Inputs() as inputs:
            receipt = compare.frozen._json(inputs.read(
                compare.ROOT / "reports/glm53-753b-prefix3-native/extra-p0-reference.json",
                1024**2, compare.PROFILE_RECEIPT_SHA))
        cls.profile = compare.frozen.aot.canonical_json(receipt["worker_reference_profile"])
        cls.raw = frame([2, 7, 0, 5, 6, 1, 4, 3])
        cls.numerical, cls.parts = compare.compare_frame(cls.raw, cls.raw, cls.profile)

    def case(self):
        return fixture(self.parts)

    def test_complete_two_owner_join_without_cross_machine_pointer_assumptions(self):
        case = self.case()
        report = compare.join_records(*case)
        self.assertEqual(report["owner_call_counts"], [4, 4])
        self.assertEqual(report["owner_local_leases_checked"], 32)
        self.assertEqual(len(report["calls"]), 8)
        self.assertFalse(report["calls"][0]["result_payload_sha256_cross_observed"])
        self.assertTrue(report["calls"][1]["result_payload_sha256_cross_observed"])
        self.assertEqual(self.numerical["reference_authentication"], "private_byte_contract_only")
        self.assertEqual(self.numerical["bytes"], 974920)
        self.assertFalse(self.numerical["producer_execution_proven_by_comparator"])
        # Same numeric addresses on distinct GPUs are intentionally valid.
        self.assertEqual(case[3]["records"][0]["local"]["leases"][0]["device_block"],
                         case[4][1]["records"][0]["local"]["leases"][0]["device_block"])

    def test_original_ordinal_not_sorted_expert_or_local_index(self):
        report = compare.join_records(*self.case())
        self.assertEqual(report["calls"][0]["routes"], [[0, 2], [2, 0], [4, 6], [6, 4]])
        self.assertEqual(report["calls"][1]["routes"], [[1, 7], [3, 5], [5, 1], [7, 3]])
        case = self.case()
        case[4][1]["records"][0]["local"]["leases"][0]["page"] = 7
        with self.assertRaisesRegex(ValueError, "owner-local catalog page"):
            compare.join_records(*case)

    def test_n_derived_join_and_empty_owner_are_literal_tests_only(self):
        for count, ids in ((3, list(range(8))), (3, [1, 4, 7, 10, 13, 16, 19, 22])):
            with self.subTest(count=count, ids=ids):
                raw = frame(ids)
                _, parts = compare.compare_frame(raw, raw, self.profile)
                report = compare.join_records(*fixture(parts, count))
                self.assertEqual(sum(report["owner_call_counts"]), 12 if ids[0] == 0 else 4)
                self.assertEqual(report["owner_local_leases_checked"], 32)

    def test_all_35_roles_remain_exact_no_tolerance_or_length_waiver(self):
        for part in self.parts:
            with self.subTest(role=part.descriptor.role, layer=part.descriptor.layer):
                raw = bytearray(self.raw)
                raw[part.wire_offset] ^= 1
                with self.assertRaises(compare.p0.ComparisonMismatch):
                    compare.compare_frame(bytes(raw), self.raw, self.profile)
        for raw in (self.raw[:-1], self.raw + b"\x00"):
            with self.assertRaises(compare.p0.ComparisonMismatch):
                compare.compare_frame(raw, self.raw, self.profile)

    def test_profile_routes_topk_finite_and_reset_original_gates_remain(self):
        for role_index, value in ((0, b"\x80\x7f"), (26, struct.pack("<i", 256)),
                                  (5, struct.pack("<i", 1)), (27, b"\x01\x00")):
            with self.subTest(role_index=role_index):
                raw = bytearray(self.raw)
                offset = self.parts[role_index].wire_offset
                raw[offset:offset + len(value)] = value
                with self.assertRaises(ValueError):
                    compare.compare_frame(bytes(raw), bytes(raw), self.profile)
        with self.assertRaises(ValueError):
            compare.compare_frame(self.raw, self.raw, b"{}")

    def test_identity_and_marker_negative_matrix(self):
        mutations = [
            lambda c: c[2]["observations"].pop(),
            lambda c: c[3]["records"].pop(),
            lambda c: c[4][1]["records"].pop(),
            lambda c: c[4][1]["records"].append(copy.deepcopy(c[4][1]["records"][0])),
            lambda c: c[2]["observations"][1].update(session_id=2),
            lambda c: c[2]["observations"][1].update(epoch=1),
            lambda c: c[2]["observations"][1].update(stream=0x21000),
            lambda c: c[2]["observations"][0].update(routed_launches=1),
            lambda c: c[2]["observations"][0].update(logical_dispatches=0),
            lambda c: c[2]["observations"][0]["route_ids"].reverse(),
            lambda c: c[2]["observations"][0]["consumer"].update(pointer=0x11000),
            lambda c: c[2]["observations"][0]["consumer"].update(order=37),
            lambda c: c[3]["records"][1].update(session=2),
            lambda c: c[3]["records"][0].update(node=56),
            lambda c: c[3]["records"][0]["route_ids"].reverse(),
            lambda c: c[3]["records"][0]["calls"].reverse(),
            lambda c: c[3]["records"][0]["calls"][0].update(owner=True),
            lambda c: c[3]["records"][2]["calls"][0].update(sequence=2),
            lambda c: c[4][1]["records"][1].update(sequence=2),
            lambda c: c[4][1].update(connection="d" * 64),
            lambda c: c[4][1].update(deployment="d" * 64),
            lambda c: c[4][1].update(gpu_uuid_hex="d" * 32),
            lambda c: c[4][1].update(authenticated_close=False),
            lambda c: c[3].update(retired=False),
            lambda c: c[2].update(platform_resources_retired=False),
            lambda c: c[2].update(numerical_gate_passed=True),
            lambda c: c[2].update(steps=True),
            lambda c: c[2].update(complete_C4=True),
        ]
        for index, mutation in enumerate(mutations):
            with self.subTest(mutation=index):
                case = self.case()
                mutation(case)
                with self.assertRaises(ValueError):
                    compare.join_records(*case)

    def test_requests_rehashed_and_results_joined_not_merely_counted(self):
        for field in ("request_payload_sha256", "result_payload_sha256", "filesystem_bytes",
                      "hit_experts", "acquire_ns", "compute_readback_ns", "route_count", "layer"):
            with self.subTest(field=field):
                case = self.case()
                record = case[4][1]["records"][0]
                record[field] = "d" * 64 if "sha256" in field else record[field] + 1
                with self.assertRaises(ValueError):
                    compare.join_records(*case)
        # Equal wrong request hashes on BOTH endpoints still fail actual hidden+ordinal hashing.
        case = self.case()
        case[3]["records"][0]["calls"][1]["request_payload_sha256"] = "d" * 64
        case[4][1]["records"][0]["request_payload_sha256"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "captured request payload"):
            compare.join_records(*case)
        # Result bytes do not exist in this evidence; equal hashes cannot prove a recomputation.
        case = self.case()
        case[3]["records"][0]["calls"][1]["result_payload_sha256"] = "d" * 64
        case[4][1]["records"][0]["result_payload_sha256"] = "d" * 64
        self.assertEqual(compare.join_records(*case)["calls"][1]["result_payload_sha256_recorded"], "d" * 64)

    def test_lease_failures_and_bad_metrics(self):
        for rank in (0, 1):
            for field, value in (("generation", 0), ("generation", True), ("device_block", 0),
                                 ("device_block", 4097), ("device_block", compare.U64),
                                 ("block_bytes", compare.BLOCK_BYTES - 1), ("page", -1),
                                 ("ordinal", 8), ("expert_id", 256), ("layer", 4)):
                with self.subTest(rank=rank, field=field):
                    case = self.case()
                    local = case[3]["records"][0]["local"] if rank == 0 else case[4][1]["records"][0]["local"]
                    local["leases"][0][field] = value
                    with self.assertRaises(ValueError):
                        compare.join_records(*case)
        for flag in ("launched", "completed", "retired"):
            case = self.case()
            case[4][1]["records"][0]["local"][flag] = False
            with self.assertRaises(ValueError):
                compare.join_records(*case)
        for change in ("overlap", "duplicate", "missing"):
            case = self.case()
            leases = case[4][1]["records"][0]["local"]["leases"]
            if change == "overlap":
                leases[1]["device_block"] = leases[0]["device_block"] + 4096
            elif change == "duplicate":
                leases[1] = copy.deepcopy(leases[0])
            else:
                leases.pop()
            with self.assertRaises(ValueError):
                compare.join_records(*case)
        for field, value in (("filesystem_reads", 5), ("hit_experts", 1),
                             ("filesystem_bytes", True), ("acquire_ns", -1),
                             ("compute_readback_ns", compare.U64 + 1)):
            case = self.case()
            case[3]["records"][0]["calls"][0][field] = value
            with self.assertRaises(ValueError):
                compare.join_records(*case)

    def test_first_cold_then_warm_and_lease_identity_are_slice_requirements(self):
        self.assertTrue(compare.join_records(*self.case())["cold_then_warm_with_stable_leases"])
        for rank in (0, 1):
            for step in range(4):
                with self.subTest(rank=rank, step=step, change="conserved_but_wrong_cache_metrics"):
                    case = self.case()
                    call = case[3]["records"][step]["calls"][rank]
                    reads = 0 if step == 0 else 1
                    values = {"filesystem_reads": reads, "filesystem_bytes": reads * compare.BLOCK_BYTES,
                              "hit_experts": call["route_count"] - reads}
                    call.update(values)
                    if rank:
                        case[4][rank]["records"][step].update(values)
                    with self.assertRaisesRegex(ValueError, "first cold / subsequent all-hit"):
                        compare.join_records(*case)
            for step in (1, 2, 3):
                for field, increment in (("generation", 1), ("device_block", 0x10000000)):
                    with self.subTest(rank=rank, step=step, change=field):
                        case = self.case()
                        local = (case[4][rank]["records"][step]["local"] if rank else
                                 case[3]["records"][step]["local"])
                        local["leases"][0][field] += increment
                        # Metrics still say all hits. New addresses remain aligned
                        # and nonoverlapping, generations remain positive.
                        with self.assertRaisesRegex(ValueError, "stable warm Lease identity"):
                            compare.join_records(*case)

    def test_markers_require_unique_complete_success_not_producer_claim(self):
        case = self.case()
        raw = ("ordinary native log\n" + "prefix3_owner_dispatch=" + json.dumps(case[3]) +
               "\nprefix3_execution=" + json.dumps(case[2]) + "\n").encode()
        self.assertEqual(compare.head_markers(raw), (case[2], case[3]))
        for suffix in (b"prefix3_failed=failed\n", b"prefix3_repeat_difference={}\n",
                       b"prefix3_unknown={}\n", b"prefix3_execution={}\n", b"\xff"):
            with self.subTest(suffix=suffix):
                with self.assertRaises((ValueError, UnicodeError)):
                    compare.head_markers(raw + suffix)
        with self.assertRaises(ValueError):
            compare.head_markers(b"prefix3_execution={}\n")
        with self.assertRaises(ValueError):
            compare.head_markers(raw.replace(b'"position": 0', b'"position": 0, "position": 0', 1))


class ReaderTests(unittest.TestCase):
    def test_size_hash_and_returned_metadata_do_not_mutate_internal_binding(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root).resolve() / "input"
            path.write_bytes(b"abc")
            with compare.Inputs() as inputs:
                self.assertEqual(inputs.read(path, 3), b"abc")
                receipt = inputs.receipt()
                receipt[0]["sha256"] = "f" * 64
                receipt[0]["bytes"] = 0
                self.assertEqual(inputs.receipt()[0]["sha256"], compare.frozen._sha(b"abc"))
            for maximum, digest in ((2, None), (3, "f" * 64)):
                with self.assertRaises(ValueError):
                    with compare.Inputs() as inputs:
                        inputs.read(path, maximum, digest)
            with self.assertRaises(Exception):
                with compare.Inputs() as inputs:
                    inputs.read(path, 3)
                    path.write_bytes(b"xyz")
            with self.assertRaises(Exception):
                with compare.Inputs() as inputs:
                    inputs.read(path, 3)
                    replacement = path.parent / "replacement"
                    replacement.write_bytes(b"xyz")
                    replacement.replace(path)

    def test_fifo_directory_symlink_and_traversal_fail_without_wait(self):
        def alarm(_signum, _frame):
            raise AssertionError("regular-FD reader blocked")
        old = signal.signal(signal.SIGALRM, alarm)
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                fifo = root / "fifo"
                os.mkfifo(fifo)
                ordinary = root / "file"
                ordinary.write_bytes(b"abc")
                link = root / "link"
                link.symlink_to(ordinary)
                for path in (fifo, root, link, root / "missing" / ".." / "file"):
                    with self.subTest(path=path):
                        signal.alarm(2)
                        with self.assertRaises(Exception) as error:
                            with compare.Inputs() as inputs:
                                inputs.read(path, 8)
                        signal.alarm(0)
                        self.assertNotIsInstance(error.exception, AssertionError)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)

    def test_actual_catalog_page_is_sorted_key_not_serialized_order(self):
        def block(eid):
            return {"layer_id": 3, "expert_id": eid, "stored_bytes": compare.BLOCK_BYTES, "sha256": "a" * 64}
        value = {"blocks": [block(7), block(1), block(3)]}
        self.assertEqual(compare.catalog_keys(value), {(3, 1): 0, (3, 3): 1, (3, 7): 2})
        value["blocks"].append(block(3))
        with self.assertRaises(ValueError):
            compare.catalog_keys(value)
        for values in (["1=one", "1=two"], ["0=zero"], ["1=one", "2=two"], ["1="], ["a=file"]):
            with self.assertRaises(ValueError):
                compare.ranked(values, [1], "Worker")


if __name__ == "__main__":
    unittest.main()
