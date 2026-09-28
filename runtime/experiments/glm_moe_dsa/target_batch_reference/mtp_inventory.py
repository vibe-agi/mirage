"""OFFLINE finalized MTP parameter/storage inventory, not native incremental memory.

Loads the pinned MTP once; no Target forward, draft forward, or timing benchmark.
Unregistered tensors, provider workspace and allocator overhead are not inventoried.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from target_batch_reference import k1_value_probe as probe

s, pinned, frozen = probe.s, probe.pinned, probe.frozen
FULL1_SHA = "5dd80e3c36ada340f4e0b34bdb7bfaa371d1b6fe4dba29ef8576ff771da9bf86"
EXPERT_BYTES = 38_043_648
CANDIDATES = ("model.embed_tokens.weight", "model.layers.78.shared_head.head.weight")


def inventory(model):
    """Enumerate aliases, count parameter objects once, and storage allocations once."""
    storages, identities, parameter_bytes = {}, set(), 0
    records = {"parameters": [], "buffers": []}
    for kind, entries in (("parameters", model.named_parameters(remove_duplicate=False)),
                          ("buffers", model.named_buffers(remove_duplicate=False))):
        for name, tensor in sorted(entries):
            storage = tensor.untyped_storage()
            device, capacity = str(tensor.device), storage.nbytes()
            key = (device, storage.data_ptr())
            if key not in storages:
                storages[key] = {"id": f"storage-{len(storages):04d}", "device": device,
                                 "capacity_bytes": capacity, "members": []}
            item = storages[key]
            s._same(item["capacity_bytes"], capacity, "same allocation capacity")
            item["members"].append({"kind": kind, "name": name})
            size = tensor.numel() * tensor.element_size()
            records[kind].append({"name": name, "shape": list(tensor.shape),
                "dtype": str(tensor.dtype), "device": device, "stride": list(tensor.stride()),
                "storage_offset": tensor.storage_offset(), "numel": tensor.numel(),
                "element_bytes": tensor.element_size(), "logical_bytes": size,
                "storage_id": item["id"], "storage_capacity_bytes": capacity})
            if kind == "parameters" and id(tensor) not in identities:
                identities.add(id(tensor))
                parameter_bytes += size
    by_device = {}
    for item in storages.values():
        by_device[item["device"]] = by_device.get(item["device"], 0) + item["capacity_bytes"]
    return {**records, "storages": list(storages.values()),
            "unique_parameter_object_bytes": parameter_bytes,
            "registered_storage_bytes_by_device": by_device}


def sharing_candidates(data):
    parameters = {row["name"]: row for row in data["parameters"]}
    storages = {row["id"]: row for row in data["storages"]}
    selected = []
    for name in CANDIDATES:
        row = parameters[name]
        s._same((row["dtype"], row["shape"], row["stride"], row["storage_offset"], row["device"]),
                ("torch.bfloat16", [154880, 6144], [6144, 1], 0, "cuda:0"), "shared candidate layout")
        s._same(row["logical_bytes"], 154880 * 6144 * 2, "shared candidate byte extent")
        s._same(row["storage_capacity_bytes"], row["logical_bytes"], "un-padded shared candidate storage")
        s._same(storages[row["storage_id"]]["members"], [{"kind": "parameters", "name": name}],
                "candidate allocation is not also used by other registered tensors")
        selected.append(row)
    if selected[0]["storage_id"] == selected[1]["storage_id"]:
        raise ValueError("embedding and LM head must remain distinct weights")
    shared = sum(row["logical_bytes"] for row in selected)
    exclusive = data["unique_parameter_object_bytes"] - shared
    if exclusive < 0:
        raise ValueError("shared weights exceed the parameter inventory")
    return {"actual_target_sharing_performed": False, "parameters": selected,
            "shared_candidate_bytes": shared, "exclusive_parameter_bytes_if_reused": exclusive,
            "expert_block_bytes_for_budget_comparison_only": EXPERT_BYTES,
            "exclusive_parameter_slot_equivalents": exclusive / EXPERT_BYTES,
            "exclusive_parameter_slots_rounded_up": (exclusive + EXPERT_BYTES - 1) // EXPERT_BYTES}


def run(args):
    if "torch" in sys.modules:
        raise ValueError("run in a fresh process before importing Torch")
    files = probe.old.compare._Files()
    full = frozen.json_object(files.read(args.full_reference / "receipt.json", 32 * 1024**2, FULL1_SHA))
    mtp = frozen.json_object(files.read(args.mtp_reference / "receipt.json", digest=probe.MTP_SHA))
    expected_profile = full["implementation"]["worker_profile"]
    s._same(mtp["implementation"]["worker_reference_profile"], expected_profile, "S0/full1 profile")
    sources = dict(full["implementation"]["source_sha256"])
    for path, digest in sources.items():
        files.read(s.REPO / path, digest=digest)
    for module in (sys.modules[__name__], s.batch.full):
        path = Path(module.__file__).resolve()
        sources[str(path.relative_to(s.REPO))] = frozen.sha(files.read(path))
    source = args.source.resolve(strict=True)
    text, index, metadata = pinned._validate_target(source)
    s._same({"model_id": pinned.MODEL_ID, "revision": pinned.REVISION, "sources": metadata},
            full["target"], "full1 official source metadata")
    upstream = pinned._verify_vllm_sources(args.vllm_source.resolve(strict=True))
    s._same(upstream, full["implementation"]["upstream"], "full1 pinned upstream")
    output = pinned._safe_output_root(args.output)

    import torch
    from vllm.config import set_current_vllm_config

    torch.cuda.set_device(0)
    s._same(list(torch.cuda.get_device_capability(0)), [12, 1], "GB10")
    config = s.batch._make_config(source)
    torch.cuda.reset_peak_memory_stats()

    def memory():
        row = {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved(),
               "peak_allocated": torch.cuda.max_memory_allocated(),
               "peak_reserved": torch.cuda.max_memory_reserved(), "rss": s.load._rss_bytes()}
        if max(row.values()) > s.MEMORY_CEILING:
            raise ValueError("96 GiB execution counter gate exceeded")
        return row

    with (s.load._single_rank(config), set_current_vllm_config(config), torch.inference_mode(),
          s.reference_profile.worker_reference_profile(config, image_binding=args.image_binding,
              vllm_source=args.vllm_source.resolve(strict=True), pdl_enabled=False) as profile):
        s._same(profile.identity, expected_profile, "frozen Worker mathematical profile")
        frozen.validate_blas_configuration(probe.old.prefix_extra_capture._blas_facts(torch))
        before = memory()
        model, loaded = probe.load_mtp(source, config, text, index)
        torch.cuda.synchronize()
        after = memory()
        s._same(loaded, full["mtp_load"], "same finalized MTP loader accounting")
        data = inventory(model)
        s._same(data["unique_parameter_object_bytes"],
                loaded["retained_parameter_bytes_including_shared_embedding_head"], "parameter sum")
        if any(row["device"] != "cuda:0" for row in data["parameters"]):
            raise ValueError("MTP parameters are not entirely on CUDA device zero")
        sharing = sharing_candidates(data)
        receipt = {"schema_version": 1, "kind": "glm53-offline-mtp-finalized-storage-inventory",
            "status": "diagnostic-complete", "target": full["target"],
            "references": {"full1_receipt_sha256": FULL1_SHA, "mtp_receipt_sha256": probe.MTP_SHA},
            "implementation": {"source_sha256": sources, "upstream": upstream,
                               "worker_profile": profile.identity},
            "scope": {"offline_only": True, "Target_executed": False, "draft_executed": False,
                "benchmark_executed": False, "KV_allocated_by_this_probe": False,
                "nonregistered_tensors_inventoried": False, "workspace_inventoried": False,
                "allocator_overhead_inventoried": False, "native_incremental_memory_claimed": False,
                "storage_capacity_is_not_allocator_reserved_capacity": True},
            "mtp_load": loaded, "inventory": data, "sharing_candidates": sharing,
            "memory": {"before_load": before, "after_finalize": after,
                       "scope": "standalone process counters; not a native incremental-memory measurement"}}
    files.reverify()
    s.batch.full._atomic_json(output / "receipt.json", receipt)
    return receipt


def self_test():
    class Storage:
        def __init__(self, pointer, size): self.pointer, self.size = pointer, size
        def data_ptr(self): return self.pointer
        def nbytes(self): return self.size
    class Tensor:
        device, dtype, shape = "cuda:0", "torch.bfloat16", (2,)
        def __init__(self, storage): self.storage = storage
        def untyped_storage(self): return self.storage
        def stride(self): return (1,)
        def storage_offset(self): return 0
        def numel(self): return 2
        def element_size(self): return 2
    a = Tensor(Storage(1, 8))
    b = Tensor(a.storage)
    class Model:
        def named_parameters(self, **kwargs): return [("a", a), ("alias", a), ("view", b)]
        def named_buffers(self, **kwargs): return [("buffer", b)]
    data = inventory(Model())
    assert data["unique_parameter_object_bytes"] == 8
    assert data["registered_storage_bytes_by_device"] == {"cuda:0": 8}
    assert len(data["storages"]) == 1 and len(data["parameters"]) == 3
    try:
        sharing_candidates(data)
    except KeyError:
        pass
    else:
        raise AssertionError("missing shared candidates accepted")
    size = 154880 * 6144 * 2
    candidate = {"parameters": [], "storages": [], "unique_parameter_object_bytes": 2*size+EXPERT_BYTES}
    for i, name in enumerate(CANDIDATES):
        candidate["parameters"].append({"name": name, "dtype": "torch.bfloat16", "shape": [154880, 6144],
            "stride": [6144, 1], "storage_offset": 0, "device": "cuda:0", "storage_id": str(i),
            "logical_bytes": size, "storage_capacity_bytes": size})
        candidate["storages"].append({"id": str(i), "members": [{"kind": "parameters", "name": name}]})
    assert sharing_candidates(candidate)["exclusive_parameter_slots_rounded_up"] == 1
    candidate["parameters"][0]["stride"] = [1, 154880]
    try:
        sharing_candidates(candidate)
    except s.NormRopeSuffixError:
        pass
    else:
        raise AssertionError("wrong shared layout accepted")
    print("MTP inventory self-test passed: aliases, views, buffers, shared-budget arithmetic, rejected layouts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "vllm-source", "image-binding", "full-reference", "mtp-reference", "output"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if any(getattr(args, key.replace("-", "_")) is None for key in
           ("source", "vllm-source", "image-binding", "full-reference", "mtp-reference", "output")):
        parser.error("source, vllm-source, image-binding, full-reference, mtp-reference and output are required")
    receipt = run(args)
    print(frozen.encoded({"status": receipt["status"], "sharing_candidates": receipt["sharing_candidates"]}).decode())


if __name__ == "__main__":
    main()
