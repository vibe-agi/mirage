"""Private CPU join of an exact full-layer capture and owner-local ledgers.

Main authenticates this module/dependencies before import and binds the actual
input files, Plan/deployment, activations and Package provenance before calling.
No path in an input is opened. Neither request nor result payload bytes exist at
this seam: matching their recorded SHA values is not an independent rehash.
This is not producer, reference-execution, Package-byte or UMA qualification.
"""

from __future__ import annotations

from compare_cluster_prefix import (
    BLOCK_ALIGNMENT, BLOCK_BYTES, CALL_FIELDS, U64, catalog_keys,
    fields, frozen, p0, require, same, uint,
)
from full_target_runtime.compare_capture import FRAME_BYTES, PLAN_SHA256, PROFILE_SHA256


def _deployment(config, digest, dispatches, owner_count):
    names = "schema_version connection routed_receipt_sha256 owners domains positions sessions record_limit timeout_ms".split()
    if "route_policy" in config:
        names.append("route_policy")
    fields(config, names, "deployment")
    same(config["schema_version"], 1, "deployment v1")
    same([config["positions"], config["sessions"]], [128, 1], "frozen full Plan limits")
    route_policy = config.get("route_policy", "modulo")
    require(route_policy in ("modulo", "balanced-replicated"), "deployment route policy differs")
    uint(config["record_limit"], "record limit", dispatches, 4096)
    uint(config["timeout_ms"], "timeout", 1000, 3_600_000)
    for value in (digest, config["connection"], config["routed_receipt_sha256"]):
        p0._digest(value)
    owners = config["owners"]
    require(type(owners) is list and len(owners) == owner_count,
            "this full gate requires exactly two owners" if owner_count == 2 else
            "this local control requires exactly one owner")
    for rank, owner in enumerate(owners):
        fields(owner, "rank ip port activation_sha256 gpu_uuid_hex".split(), "owner")
        same(owner["rank"], rank, "contiguous owner rank")
        require(type(owner["ip"]) is str and owner["ip"], "owner IP required")
        uint(owner["port"], "owner port", 1024 if rank else 0, 65535 if rank else 0)
        p0._digest(owner["activation_sha256"])
        uuid = owner["gpu_uuid_hex"]
        require(type(uuid) is str and len(uuid) == 32 and
                all(c in "0123456789abcdef" for c in uuid), "GPU UUID differs")
    for key in ("ip", "gpu_uuid_hex"):
        require(len({o[key] for o in owners}) == owner_count, "duplicate owner " + key)
    domains = config["domains"]
    require(type(domains) is list and len(domains) == 75, "all 75 routed domains required")
    for layer, domain in enumerate(domains, 3):
        fields(domain, ("layer", "node"), "domain")
        same(domain["layer"], layer, "full routed domain order")
        uint(domain["node"], "Plan node", 0, 1149)
    require(len({d["node"] for d in domains}) == 75, "duplicate routed Plan node")
    return owners, domains, route_policy


def _catalogs(indexes, owner_count, route_policy):
    """Use actual sorted ExpertKey pages, not Arena slots or remote pointers.

    This only joins admitted metadata. Main separately validates the complete
    Package schema, tensor provenance, placement and actual pack bytes.
    """
    require(type(indexes) is dict and all(type(k) is int for k in indexes) and
            set(indexes) == set(range(owner_count)), "all and only integer owner index ranks required")
    pages = {}
    for rank, index in indexes.items():
        pages[rank] = catalog_keys(index)
        # Catalog capability can exceed modulo ownership; preserve every
        # actual page. The exact domain check still rejects partial catalogs.
        full_domain = (rank == 0 or route_policy == "balanced-replicated" or
                       (route_policy == "modulo" and len(pages[rank]) == 75 * 256))
        same(sorted(pages[rank]), [(layer, eid) for layer in range(3, 78)
             for eid in (range(256) if full_domain else range(1, 256, 2))], "actual owner catalog domain")
        same(index["schema_version"], 1, "Package v1")
        same(index["package_kind"], "mirage-expert-execution-package", "Expert Package kind")
        same([index["alignment"], index["arena_slot_bytes"]], [BLOCK_ALIGNMENT, BLOCK_BYTES], "Block geometry")
        require(type(index["owner"]) is str and index["owner"], "Package owner required")
        for name in ("config_sha256", "source_layout_sha256", "source_manifest_sha256", "pack_sha256"):
            p0._digest(index[name])
        for block in index["blocks"]:
            same(block["owner"], index["owner"], "Block/Package owner")
    canonical = {(b["layer_id"], b["expert_id"]): b for b in indexes[0]["blocks"]}
    for rank in range(1, owner_count):
        for name in ("model_id", "revision", "compiler_id", "kernel_id", "kernel_plugin_abi",
                     "quantization_id", "quantization", "target_sm", "workspace", "config_sha256",
                     "source_layout_sha256", "source_manifest_sha256"):
            same(indexes[rank][name], indexes[0][name], "owner Package common " + name)
        for block in indexes[rank]["blocks"]:
            source = canonical[(block["layer_id"], block["expert_id"])]
            same({k: v for k, v in block.items() if k not in {"owner", "pack_offset"}},
                 {k: v for k, v in source.items() if k not in {"owner", "pack_offset"}},
                 "Worker Block differs from Head beyond placement")
    return pages


def _leases(local, layer, routes, pages):
    fields(local, ("leases", "launched", "completed", "retired"), "local Lease evidence")
    for flag in ("launched", "completed", "retired"):
        same(local[flag], bool(routes), "local " + flag)
    leases = local["leases"]
    require(type(leases) is list and len(leases) == len(routes), "local Lease cardinality")
    ranges, used_pages = [], set()
    for lease, (ordinal, eid) in zip(leases, routes):
        fields(lease, "ordinal expert_id layer page generation device_block block_bytes".split(), "Lease")
        same([lease["ordinal"], lease["expert_id"], lease["layer"]], [ordinal, eid, layer], "Lease route identity")
        page = pages[(layer, eid)]
        same(lease["page"], page, "owner-local catalog page")
        require(page not in used_pages, "duplicate live owner-local page")
        used_pages.add(page)
        uint(lease["generation"], "Lease generation", 1)
        address = uint(lease["device_block"], "local CUDA address", BLOCK_ALIGNMENT, U64 - BLOCK_BYTES)
        require(address % BLOCK_ALIGNMENT == 0, "misaligned local CUDA address")
        same(lease["block_bytes"], BLOCK_BYTES, "Lease block bytes")
        require(all(address + BLOCK_BYTES <= a or b <= address for a, b in ranges),
                "overlapping simultaneously live owner-local blocks")
        ranges.append((address, address + BLOCK_BYTES))
    # Across calls the previous Lease is retired. Eviction, scratch reuse and
    # a new generation/address are valid; there is no forced all-hit sequence.


def join_full_dispatches(numerical, head, workers, deployment, owner_indexes, *,
                         deployment_sha256, native_steps, expected_owner_count=2):
    """Join caller-authenticated inputs; literal tests are not GPU evidence.

    native_steps are the same original frame actual_step_metadata dictionaries
    read by compare_capture(owner_dispatch), in ordinal order. Its raw, indexer,
    reference and first-divergence gates remain upstream, not reimplemented here.
    Main closes deployment domains against the actual admitted Plan. This gate
    defaults to modulo ownership with Head-full and Worker-odd or Worker-full
    catalogs; extra catalog capability does not change parity ownership. The
    optional balanced-replicated policy requires a full catalog on every owner and
    assigns routes by original Top-K ordinal. The single-owner
    Head-full control requires explicit caller opt-in; missing Worker evidence
    must never downgrade the two-node gate. No other placement is qualified.
    """
    require(type(expected_owner_count) is int and expected_owner_count in (1, 2),
            "only explicit one- or two-owner qualification is supported")
    required = {"byte_exact": True, "first_divergence": None, "roles_per_frame": 566,
                "frame_bytes": FRAME_BYTES, "plan_sha256": PLAN_SHA256,
                "worker_profile_sha256": PROFILE_SHA256, "routed_observation": "owner_dispatch",
                "recorded_capture_ledger_consistent": True, "input_contents_reverified": True,
                "owner_local_lease_ledger_checked": False, "owner_dispatch_join_required": True,
                "complete_target_qualified": False, "complete_C4": False,
                "complete_96gib_ledger": False, "producer_execution_proven": False}
    require(type(numerical) is dict, "numerical result required")
    require(set(required) <= set(numerical), "numerical gate fields missing")
    for name, value in required.items():
        same(numerical.get(name), value, "numerical " + name)
    frames = numerical["frames"]
    count = uint(numerical["compared_frames"], "frame count", 1, 128)
    require(type(frames) is list and len(frames) == count and
            type(native_steps) is list and len(native_steps) == count, "complete compared/native frames required")
    receipts = numerical["reference_receipt_sha256s"]
    require(type(receipts) is list and 0 < len(receipts) <= 128 and count % len(receipts) == 0,
            "complete reference positions/replays required")
    for receipt in receipts:
        p0._digest(receipt)
    owners, domains, route_policy = _deployment(
        deployment, deployment_sha256, count * 75, expected_owner_count)
    owner_count = len(owners)
    pages = _catalogs(owner_indexes, owner_count, route_policy)
    require(type(workers) is dict and all(type(k) is int for k in workers) and
            set(workers) == set(range(1, owner_count)),
            "all and only integer Worker ranks required")
    fields(head, "kind deployment connection owner_count gpu_uuid_hex retired records".split(), "Head")
    for name, value in {"kind": "owner-dispatch-head-v1", "deployment": deployment_sha256,
                        "connection": deployment["connection"], "owner_count": owner_count,
                        "gpu_uuid_hex": owners[0]["gpu_uuid_hex"], "retired": True}.items():
        same(head[name], value, "Head " + name)
    for rank, worker in workers.items():
        names = "kind deployment connection owner gpu_uuid_hex authenticated_close records".split()
        if "counters" in worker:
            names.append("counters")
        fields(worker, names, "Worker")
        for name, value in {"kind": "owner-dispatch-worker-v1", "deployment": deployment_sha256,
                            "connection": deployment["connection"], "owner": rank,
                            "gpu_uuid_hex": owners[rank]["gpu_uuid_hex"], "authenticated_close": True}.items():
            same(worker[name], value, "Worker " + name)
        require(type(worker["records"]) is list, "Worker records list required")
    require(type(head["records"]) is list and len(head["records"]) == count * 75,
            "complete Head dispatch records required")
    consumed, route_counts, summaries, identity = [0] * owner_count, [0] * owner_count, [], None
    totals = [{k: 0 for k in ("filesystem_reads", "filesystem_bytes", "hit_experts",
                              "acquire_ns", "compute_readback_ns")} for _ in owners]
    for ordinal, (frame, step) in enumerate(zip(frames, native_steps)):
        fields(frame, "ordinal position replay input_token phase epoch session_id stream greedy sha256 routes".split(), "numerical frame")
        same([frame["ordinal"], frame["position"], frame["replay"], frame["epoch"]],
             [ordinal, ordinal % len(receipts), ordinal // len(receipts), ordinal + 1], "frame sequence/reset")
        current = [uint(frame["session_id"], "session", 1), uint(frame["stream"], "stream", 1)]
        if identity is not None:
            same(current, identity, "actual session/stream across reset")
        identity = current
        p0._digest(frame["sha256"])
        fields(step, "replay position input_token phase greedy epoch session_id stream total_launches resident_launches "
               "routed_launches copies consumed_routes indexer_edges logical_dispatches logical_routes".split(), "native step")
        for name in ("replay", "position", "input_token", "phase", "greedy", "epoch", "session_id", "stream"):
            same(step[name], frame[name], "native/numerical " + name)
        for name, value in {"total_launches": 1075, "resident_launches": 1075, "routed_launches": 0,
                            "copies": 566, "consumed_routes": [], "logical_dispatches": 75}.items():
            same(step[name], value, "native " + name)
        require(type(frame["routes"]) is list and len(frame["routes"]) == 75 and
                type(step["logical_routes"]) is list and len(step["logical_routes"]) == 600,
                "complete per-frame routes required")
        before = consumed.copy()
        for domain_index, (domain, actual_routes) in enumerate(zip(domains, frame["routes"])):
            layer, node = domain["layer"], domain["node"]
            fields(actual_routes, ("layer_id", "expert_ids"), "numerical routes")
            same(actual_routes["layer_id"], layer, "numerical domain order")
            ids = actual_routes["expert_ids"]
            require(type(ids) is list and len(ids) == 8, "complete Top8 required")
            for eid in ids:
                uint(eid, "Expert ID", 0, 255)
            require(len(set(ids)) == 8, "duplicate Expert ID")
            for route_index, eid in enumerate(ids):
                same(step["logical_routes"][domain_index * 8 + route_index],
                     {"node": node, "route_index": route_index, "layer_id": layer, "expert_id": eid},
                     "native logical route/ordinal/Plan identity")
            dispatch = head["records"][ordinal * 75 + domain_index]
            fields(dispatch, "session position node layer route_ids calls local".split(), "dispatch")
            for name, value in {"session": frame["session_id"], "position": frame["position"],
                                "node": node, "layer": layer, "route_ids": ids}.items():
                same(dispatch[name], value, "dispatch " + name)
            routes = {rank: [(i, eid) for i, eid in enumerate(ids)
                             if (i if route_policy == "balanced-replicated" else eid) % owner_count == rank]
                      for rank in range(owner_count)}
            calls = dispatch["calls"]
            require(type(calls) is list and all(type(c) is dict for c in calls), "call list required")
            same([c.get("owner") for c in calls], [r for r in range(owner_count) if routes[r]], "exact original owner call order")
            _leases(dispatch["local"], layer, routes[0], pages[0])
            for call in calls:
                fields(call, CALL_FIELDS, "call")
                rank = uint(call["owner"], "call owner", 0, owner_count - 1)
                selected = routes[rank]
                for name, value in {"sequence": 2 + consumed[rank], "session": frame["session_id"],
                                    "position": frame["position"], "node": node, "layer": layer,
                                    "route_count": len(selected)}.items():
                    same(call[name], value, "call " + name)
                for name in ("request_payload_sha256", "result_payload_sha256"):
                    p0._digest(call[name])
                reads = uint(call["filesystem_reads"], "filesystem reads", 0, len(selected))
                hits = uint(call["hit_experts"], "cache hits", 0, len(selected))
                same(reads + hits, len(selected), "read/hit conservation")
                same(call["filesystem_bytes"], reads * BLOCK_BYTES, "filesystem byte conservation")
                for name in ("acquire_ns", "compute_readback_ns"):
                    uint(call[name], name)
                if rank:
                    worker = workers[rank]
                    require(consumed[rank] < len(worker["records"]), "missing Worker call")
                    remote = worker["records"][consumed[rank]]
                    fields(remote, CALL_FIELDS | {"local"}, "Worker call")
                    same({k: remote[k] for k in CALL_FIELDS}, call, "Head/Worker full call identity and payload SHA")
                    _leases(remote["local"], layer, selected, pages[rank])
                consumed[rank] += 1
                route_counts[rank] += len(selected)
                for name in totals[rank]:
                    totals[rank][name] += call[name]
        summaries.append({"ordinal": ordinal, "position": frame["position"], "replay": frame["replay"],
                          "session_id": frame["session_id"], "dispatches": 75, "routes": 600,
                          "owner_call_counts": [n - old for n, old in zip(consumed, before)],
                          "route_ids_sha256": frozen._sha(frozen.aot.canonical_json(frame["routes"]))})
    for rank, worker in workers.items():
        same(len(worker["records"]), consumed[rank], "unjoined Worker records")
        if "counters" in worker:
            counters = worker["counters"]
            fields(counters, ("transport", "owners"), "Worker counters")
            require(counters["transport"] in ("tcp", "rdma-rc"), "Worker counters transport differs")
            require(type(counters["owners"]) is list and len(counters["owners"]) == 1,
                    "Worker counters owner list differs")
            actual = counters["owners"][0]
            fields(actual, ("owner", "calls", "route_count", *totals[rank]), "Worker owner counters")
            same(actual, {"owner": rank, "calls": consumed[rank], "route_count": route_counts[rank],
                          **totals[rank]}, "Worker counters do not match complete records")
    return {"kind": "private-full-target-two-owner-ledger-join" if owner_count == 2 else
                    "private-full-target-one-owner-ledger-join", "schema_version": 1,
            "deployment_sha256": deployment_sha256, "connection": deployment["connection"],
            "route_policy": route_policy,
            "owner_activation_sha256s": [o["activation_sha256"] for o in owners],
            "owner_gpu_uuid_hex": [o["gpu_uuid_hex"] for o in owners],
            "frames": summaries, "compared_frames": count, "reference_positions": len(receipts),
            "logical_dispatches_checked": count * 75, "owner_local_leases_checked": count * 600,
            "owner_call_counts": consumed, "owner_metrics": totals,
            "owner_route_counts": route_counts,
            "owner_catalog_key_counts": [len(pages[r]) for r in range(owner_count)],
            "owner_local_lease_ledger_checked": True, "remote_payload_sha256_pairs_joined": sum(consumed[1:]),
            "request_payload_bytes_rehashed": False, "result_payload_bytes_rehashed": False,
            "remote_addresses_used_as_Head_capabilities": False,
            "actual_process_exit_proven_by_comparator": False, "pack_file_bytes_read_by_comparator": False,
            "source_and_activation_actual_bytes_verified": False, "full_UMA_proven": False,
            "full_model_or_generation_qualified": False}
