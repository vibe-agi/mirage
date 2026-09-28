"""Private, offline D4 prefix0..3 evidence join; no model execution.

Only the first 35-role frame is independently compared. The frozen producer
compares the other three complete frames in-process; authenticating that binary,
its build/Package bindings and actual process exits remains Main's separate gate.
Result payloads are not archived: their SHA is joined, never called rehashed.
Owner CUDA addresses stay owner-local observations, not remote capabilities.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "runtime/experiments/glm_moe_dsa"))
from layer0_runtime import prefix3_compare as p0

frozen = p0.frozen
REFERENCE_SHA = "06101687cfc8acc75fd4179f158ea66b549c36cb1e36b8b2919b1033a6a21eec"
PROFILE_RECEIPT_SHA = "b614d6ce6bfefdecd029d42181500c52391a0698b5264ebf7837eba3851f7718"
ACTIVATION_SHA = (
    "6ee7c44ef9b028103048d172971f29587dc2eb84140aa66a22984dd218beccbe",
    "c1bd703cfec50e787ea221e24dd47c6c3a63b4ea72c0bfd7b7e18db1b950bd0f",
)
INDEX_SHA = (
    "e597205d6ed884bc7481490bcaaa1a019917b78de973e790265a4c768f367b3c",
    "6da016496b578ce23463813e0bb51ef63318352486c6b61a4d7c037cecb6f86a",
)
MODEL_SHA = "a59b9e6a413a0c587035602fcdb869a4f061d278093a9229a9b072d9094c7552"
BLOCK_BYTES, BLOCK_ALIGNMENT, HIDDEN_BYTES = 38_043_648, 4096, 12_288
U64 = (1 << 64) - 1
CALL_FIELDS = set("sequence session position node layer owner route_count "
                  "request_payload_sha256 result_payload_sha256 filesystem_reads "
                  "filesystem_bytes hit_experts acquire_ns compute_readback_ns".split())


def require(ok, label):
    if not ok:
        raise ValueError(label)


def same(actual, expected, label):
    # In particular, JSON true is not an integer 1.
    frozen._same(actual, expected, label)


def fields(value, names, label):
    require(type(value) is dict and set(value) == set(names), label + " fields differ")


def uint(value, label, low=0, high=U64):
    require(type(value) is int and low <= value <= high, label + " integer differs")
    return value


class Inputs:
    """Retain the existing regular-FD reader and immutable size/hash facts.

    No path from JSON is opened. All source paths are explicit CLI arguments;
    the full original bytes are reverified before a successful report escapes.
    """

    def __init__(self):
        self.stack, self.retained = ExitStack(), []

    def __enter__(self):
        return self

    def read(self, path, maximum, digest=None):
        path = frozen._path(path)
        reader = frozen.BufferedPreadReader(path)
        self.stack.callback(reader.close)
        require(0 < reader.identity.size <= maximum, "bounded input size differs: " + str(path))
        if digest is None:
            digest = frozen._sha(reader.read_exact(0, reader.identity.size, path.name))
        raw = frozen._read(reader, path, maximum, p0._digest(digest))
        self.retained.append((reader, path, maximum, digest))
        return raw

    def receipt(self):
        return [{"path": str(path), "bytes": reader.identity.size, "sha256": digest}
                for reader, path, _, digest in self.retained]

    def __exit__(self, kind, value, traceback):
        try:
            if kind is None:
                for reader, path, maximum, digest in self.retained:
                    frozen._read(reader, path, maximum, digest)
        finally:
            self.stack.close()


def compare_frame(actual, expected, profile):
    """Reuse, without relaxing, the existing exact 35-role numerical gate.

    This byte seam alone authenticates no source. The CLI first authenticates
    the entire 65-frame archive and the frozen arithmetic-profile receipt.
    """
    require(type(expected) is bytes and len(expected) == p0.FRAME_BYTES,
            "complete expected p0 frame required")
    parts, offset = [], 0
    for role in p0.ROLES:
        raw = expected[offset:offset + role.size]
        parts.append(p0.Part(role, offset, raw, frozen._sha(raw),
                             f"qualified65_wire.p0.layer.{role.layer}.{role.role}", offset))
        offset += role.size
    result = p0.compare_p0(actual, p0.Reference(tuple(parts), profile)).receipt()
    return result, tuple(parts)


def head_markers(raw):
    result = {}
    allowed = {"prefix3_execution", "prefix3_owner_dispatch"}
    for line in raw.decode("utf-8", errors="strict").splitlines():
        if line.startswith("prefix3_"):
            name, separator, body = line.partition("=")
            require(separator and name in allowed and name not in result,
                    "failed, duplicate or unknown prefix3 marker")
            result[name] = frozen._json(body)
    require(set(result) == allowed, "complete Head terminal markers required")
    return result["prefix3_execution"], result["prefix3_owner_dispatch"]


def deployment_check(config, digest):
    fields(config, "schema_version connection routed_receipt_sha256 owners domains "
           "positions sessions record_limit timeout_ms".split(), "deployment")
    same(config["schema_version"], 1, "deployment v1")
    same(config["domains"], [{"layer": 3, "node": 55}], "bounded routed domain")
    same(config["positions"], 128, "Plan position capacity")
    same(config["sessions"], 2, "Plan session capacity")
    uint(config["record_limit"], "record limit", 4, 4096)
    uint(config["timeout_ms"], "timeout", 1000, 3_600_000)
    p0._digest(digest)
    p0._digest(config["connection"])
    p0._digest(config["routed_receipt_sha256"])
    owners = config["owners"]
    require(type(owners) is list and 2 <= len(owners) <= 16, "owner count differs")
    for rank, owner in enumerate(owners):
        fields(owner, "rank ip port activation_sha256 gpu_uuid_hex".split(), "owner")
        same(owner["rank"], rank, "contiguous owner rank")
        require(type(owner["ip"]) is str and owner["ip"], "owner address differs")
        uint(owner["port"], "owner port", 1024 if rank else 0, 65535 if rank else 0)
        p0._digest(owner["activation_sha256"])
        require(type(owner["gpu_uuid_hex"]) is str and len(owner["gpu_uuid_hex"]) == 32
                and all(c in "0123456789abcdef" for c in owner["gpu_uuid_hex"]), "GPU UUID differs")
    for key in ("ip", "gpu_uuid_hex"):
        require(len({o[key] for o in owners}) == len(owners), "duplicate owner " + key)
    return owners


def catalog_keys(index):
    """Match the native PackageCatalog's sorted-key page assignment.

    Actual catalog bytes are SHA-bound by the public entry; this is not a second
    full Package loader or proof of opening the multi-GB pack on the GPU host.
    """
    require(type(index) is dict and type(index.get("blocks")) is list, "catalog blocks missing")
    require(index["blocks"], "empty catalog")
    result = {}
    for block in index["blocks"]:
        key = (uint(block["layer_id"], "catalog layer", 3, 77),
               uint(block["expert_id"], "catalog expert", 0, 255))
        require(key not in result, "duplicate catalog ExpertKey")
        same(block["stored_bytes"], BLOCK_BYTES, "catalog stored bytes")
        p0._digest(block["sha256"])
        result[key] = block
    return {key: page for page, key in enumerate(sorted(result))}


def check_lease(evidence, routes, pages):
    fields(evidence, {"leases", "launched", "completed", "retired"}, "local Lease evidence")
    for flag in ("launched", "completed", "retired"):
        same(evidence[flag], bool(routes), "local " + flag)
    leases = evidence["leases"]
    require(type(leases) is list and len(leases) == len(routes), "local Lease cardinality")
    ranges = []
    for lease, (ordinal, eid) in zip(leases, routes):
        fields(lease, "ordinal expert_id layer page generation device_block block_bytes".split(), "Lease")
        same([lease["ordinal"], lease["expert_id"], lease["layer"]], [ordinal, eid, 3], "Lease route identity")
        require((3, eid) in pages, "Lease ExpertKey missing in actual owner catalog")
        same(lease["page"], pages[(3, eid)], "owner-local catalog page")
        uint(lease["generation"], "Lease generation", 1)
        address = uint(lease["device_block"], "local CUDA address", BLOCK_ALIGNMENT, U64 - BLOCK_BYTES)
        require(address % BLOCK_ALIGNMENT == 0, "misaligned local CUDA address")
        same(lease["block_bytes"], BLOCK_BYTES, "Lease block bytes")
        require(all(address + BLOCK_BYTES <= a or b <= address for a, b in ranges),
                "overlapping simultaneously live owner-local blocks")
        ranges.append((address, address + BLOCK_BYTES))


def join_records(config, deployment_sha, execution, head, workers, pages, parts):
    """Private literal-test seam: consistency only, never producer proof."""
    owners = deployment_check(config, deployment_sha)
    count = len(owners)
    require(set(workers) == set(range(1, count)) and set(pages) == set(range(count)),
            "all and only actual owners required")
    same(len(parts), 35, "captured roles")
    ids = list(struct.unpack("<8i", parts[26].raw))
    require(len(set(ids)) == 8 and all(0 <= eid < 256 for eid in ids), "captured routes invalid")
    hidden = parts[28].raw
    require(len(hidden) == HIDDEN_BYTES, "captured hidden size differs")
    expected_execution = {"position": 0, "positions": 1, "steps": 4, "sessions": 2,
                          "resets": 2, "frame_bytes": p0.FRAME_BYTES,
                          "platform_resources_retired": True, "raw_bytes": p0.FRAME_BYTES,
                          "supplied_tokens_only": True, "complete_C4": False}
    fields(execution, {*expected_execution, "numerical_gate_passed", "observations"}, "execution")
    for key, value in expected_execution.items():
        same(execution[key], value, "execution " + key)
    # Producer flags can never grant the independent numerical gate.
    same(execution["numerical_gate_passed"], False, "producer is not numerical authority")
    observations = execution["observations"]
    require(type(observations) is list and len(observations) == 4, "four observations required")
    fields(head, "kind deployment connection owner_count gpu_uuid_hex retired records".split(), "Head")
    for key, value in {"kind": "owner-dispatch-head-v1", "deployment": deployment_sha,
                       "connection": config["connection"], "owner_count": count,
                       "gpu_uuid_hex": owners[0]["gpu_uuid_hex"], "retired": True}.items():
        same(head[key], value, "Head " + key)
    require(type(head["records"]) is list and len(head["records"]) == 4, "four dispatch records required")
    for rank, worker in workers.items():
        fields(worker, "kind deployment connection owner gpu_uuid_hex authenticated_close records".split(), "Worker")
        for key, value in {"kind": "owner-dispatch-worker-v1", "deployment": deployment_sha,
                           "connection": config["connection"], "owner": rank,
                           "gpu_uuid_hex": owners[rank]["gpu_uuid_hex"], "authenticated_close": True}.items():
            same(worker[key], value, "Worker " + key)
        require(type(worker["records"]) is list, "Worker record list required")
    consumed = [0] * count
    first_lease_identity = {}
    previous_streams, totals = {}, []
    for step, (observation, dispatch) in enumerate(zip(observations, head["records"])):
        lifecycle, replay = divmod(step, 2)
        session = lifecycle + 1
        fields(observation, "lifecycle replay position epoch session_id stream launches resident_launches "
               "routed_launches copies shared_captures producer consumer logical_dispatches route_ids".split(), "observation")
        for key, value in {"lifecycle": lifecycle, "replay": replay, "position": 0,
                           "epoch": step + 1, "session_id": session, "launches": 59,
                           "resident_launches": 59, "routed_launches": 0, "copies": 35,
                           "shared_captures": 1, "logical_dispatches": 1, "route_ids": ids}.items():
            same(observation[key], value, "observation " + key)
        stream = uint(observation["stream"], "local observation stream", 1)
        same(stream, previous_streams.setdefault(session, stream), "reset retains its session stream")
        for name, order in (("producer", 37), ("consumer", 49)):
            endpoint = observation[name]
            fields(endpoint, "pointer bytes order stream epoch position session_id buffer_id".split(), name)
            for key, value in {"bytes": 8192, "order": order, "stream": stream,
                               "epoch": step + 1, "position": 0, "session_id": session,
                               "buffer_id": "activation.layer.2.selected_positions"}.items():
                same(endpoint[key], value, name + " " + key)
            ptr = uint(endpoint["pointer"], name + " local pointer", 4, U64 - 8192)
            require(ptr % 4 == 0, "unaligned shared TopK pointer")
        same(observation["producer"]["pointer"], observation["consumer"]["pointer"], "shared TopK identity")
        fields(dispatch, "session position node layer route_ids calls local".split(), "dispatch")
        for key, value in {"session": session, "position": 0, "node": 55, "layer": 3, "route_ids": ids}.items():
            same(dispatch[key], value, "dispatch " + key)
        routes = {rank: [(ordinal, eid) for ordinal, eid in enumerate(ids) if eid % count == rank]
                  for rank in range(count)}
        calls = dispatch["calls"]
        require(type(calls) is list, "dispatch calls list required")
        same([call.get("owner") for call in calls if type(call) is dict],
             [rank for rank in range(count) if routes[rank]], "exact original owner call order")
        require(all(type(call) is dict for call in calls), "invalid call object")
        check_lease(dispatch["local"], routes[0], pages[0])
        for call in calls:
            fields(call, CALL_FIELDS, "call")
            rank = uint(call["owner"], "call owner", 0, count - 1)
            selected = routes[rank]
            for key, value in {"sequence": 2 + consumed[rank], "session": session, "position": 0,
                               "node": 55, "layer": 3, "route_count": len(selected)}.items():
                same(call[key], value, "call " + key)
            request = b"".join(struct.pack(">II", *route) for route in selected) + hidden
            same(call["request_payload_sha256"], frozen._sha(request), "actual captured request payload SHA")
            p0._digest(call["result_payload_sha256"])
            reads = uint(call["filesystem_reads"], "filesystem reads", 0, len(selected))
            hits = uint(call["hit_experts"], "cache hits", 0, len(selected))
            same(reads + hits, len(selected), "read/hit conservation")
            same(call["filesystem_bytes"], reads * BLOCK_BYTES, "filesystem byte conservation")
            # This four-step slice starts unused, without prewarm or any other
            # calls; resets preserve the pool and the exact same eight routes.
            same([reads, hits], [len(selected), 0] if consumed[rank] == 0 else [0, len(selected)],
                 "first cold / subsequent all-hit slice")
            uint(call["acquire_ns"], "acquire time")
            uint(call["compute_readback_ns"], "compute/readback time")
            if rank:
                records = workers[rank]["records"]
                require(consumed[rank] < len(records), "missing Worker request")
                actual = records[consumed[rank]]
                fields(actual, CALL_FIELDS | {"local"}, "Worker call")
                same({k: actual[k] for k in CALL_FIELDS}, call, "Head/Worker full call identity and payload SHA")
                check_lease(actual["local"], selected, pages[rank])
            local = actual["local"] if rank else dispatch["local"]
            identity = tuple((lease["expert_id"], lease["page"], lease["generation"], lease["device_block"])
                             for lease in local["leases"])
            same(identity, first_lease_identity.setdefault(rank, identity), "stable warm Lease identity")
            consumed[rank] += 1
            totals.append({"step": step, "owner": rank, "sequence": call["sequence"],
                           "session": session, "routes": [list(r) for r in selected],
                           "request_payload_sha256_recomputed": call["request_payload_sha256"],
                           "result_payload_sha256_recorded": call["result_payload_sha256"],
                           "result_payload_sha256_cross_observed": bool(rank),
                           "filesystem_reads": reads, "hit_experts": hits})
    for rank, worker in workers.items():
        same(len(worker["records"]), consumed[rank], "unjoined Worker records")
    return {"steps": 4, "sessions": 2, "resets": 2, "owner_call_counts": consumed,
            "cold_then_warm_with_stable_leases": True,
            "owner_local_leases_checked": sum(len(row["routes"]) for row in totals), "calls": totals}


def ranked(values, expected, label):
    result = {}
    for value in values:
        rank, separator, path = value.partition("=")
        require(separator and rank.isascii() and rank.isdecimal() and path, label + " requires rank=path")
        rank = int(rank)
        require(rank not in result, "duplicate " + label + " rank")
        result[rank] = path
    require(set(result) == set(expected), "incomplete " + label + " ranks")
    return result


def audit(args):
    # This CLI is deliberately bound to these two actual prefix Packages. The
    # join below derives N from deployment; changing a real Package requires
    # another reviewed binding, not silently treating synthetic N as evidence.
    activations = ranked(args.owner_activation, range(2), "activation")
    indexes = ranked(args.owner_index, range(2), "catalog")
    workers = ranked(args.worker_report, [1], "Worker report")
    with Inputs() as inputs:
        inputs.read(Path(__file__), 1024**2)
        source_pins = {**dict(p0.original._HELPERS),
                       "runtime/experiments/glm_moe_dsa/prefix_reference.py":
                       "4f259372188e58c226a96c14eadc21c448ab1c0f7792e4325a170867e49b834e",
                       "runtime/experiments/glm_moe_dsa/layer0_runtime/prefix3_compare.py":
                       "fab3d1d10c4e5af30bead06b83284dc467bd4191daa4d693243d470d7d464e37"}
        for name, digest in source_pins.items():
            inputs.read(ROOT / name, 1024**2, digest)
        config_raw = inputs.read(args.deployment, 1024**2, args.deployment_sha256)
        config = frozen._json(config_raw)
        deployment_check(config, args.deployment_sha256)
        same(len(config["owners"]), 2, "actual two-owner Package binding")
        catalogs = {}
        for rank in range(2):
            same(config["owners"][rank]["activation_sha256"], ACTIVATION_SHA[rank], "frozen activation identity")
            activation = frozen._json(inputs.read(activations[rank], 1024**2, ACTIVATION_SHA[rank]))
            index = frozen._json(inputs.read(indexes[rank], 8 * 1024**2, INDEX_SHA[rank]))
            if rank == 0:
                same(activation["model_index_sha256"], MODEL_SHA, "actual Model binding")
                model = frozen._json(inputs.read(args.head_model_root, 1024**2, MODEL_SHA))
                same([v["index_sha256"] for v in model["experts"]], [INDEX_SHA[0]], "Model Expert binding")
            else:
                same([v["package_sha256"] for v in activation["packages"]], [INDEX_SHA[rank]], "Worker Expert binding")
            catalogs[rank] = index
        pages = {rank: catalog_keys(index) for rank, index in catalogs.items()}
        same(sorted(pages[0]), [(3, eid) for eid in range(256)], "Head full layer3 domain")
        same(sorted(pages[1]), [(3, eid) for eid in range(1, 256, 2)], "Worker owner1 domain")
        canonical = {(b["layer_id"], b["expert_id"]): b for b in catalogs[0]["blocks"]}
        for block in catalogs[1]["blocks"]:
            source = canonical[(block["layer_id"], block["expert_id"])]
            same({k: v for k, v in block.items() if k not in {"owner", "pack_offset"}},
                 {k: v for k, v in source.items() if k not in {"owner", "pack_offset"}},
                 "Worker block differs from canonical Package beyond placement")
        reference = inputs.read(args.reference, 65 * p0.FRAME_BYTES, REFERENCE_SHA)
        same(len(reference), 65 * p0.FRAME_BYTES, "entire qualified65 archive size")
        receipt = frozen._json(inputs.read(ROOT / "reports/glm53-753b-prefix3-native/extra-p0-reference.json",
                                          1024**2, PROFILE_RECEIPT_SHA))
        profile = frozen.aot.canonical_json(receipt["worker_reference_profile"])
        actual = inputs.read(args.head_raw, p0.FRAME_BYTES)
        numerical, parts = compare_frame(actual, reference[:p0.FRAME_BYTES], profile)
        execution, head = head_markers(inputs.read(args.head_log, 16 * 1024**2))
        worker_reports = {rank: frozen._json(inputs.read(path, 16 * 1024**2)) for rank, path in workers.items()}
        joined = join_records(config, args.deployment_sha256, execution, head, worker_reports, pages, parts)
        result = {"schema_version": 1, "kind": "private-D4-cluster-prefix3-offline-comparison",
                  "reference_sha256": REFERENCE_SHA, "reference_positions_authenticated": 65,
                  "independently_compared_frames": 1, "independently_compared_roles": 35,
                  "producer_repeat_checked_additional_frames": 3,
                  "repeat_claim_requires_Main_binary_source_and_terminal_admission": True,
                  "result_payload_bytes_rehashed": False, "remote_addresses_used_as_Head_capabilities": False,
                  "actual_process_exit_proven_by_comparator": False,
                  "pack_file_bytes_read_by_comparator": False, "full_UMA_proven": False,
                  "full_model_or_generation_qualified": False,
                  "numerical": numerical, "dispatch_join": joined, "inputs": inputs.receipt()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("head-raw", "head-log", "deployment", "deployment-sha256", "head-model-root", "reference"):
        parser.add_argument("--" + name, required=True)
    for name in ("owner-activation", "owner-index", "worker-report"):
        parser.add_argument("--" + name, action="append", required=True, metavar="RANK=PATH")
    result = audit(parser.parse_args())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
