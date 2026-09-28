"""Replay only the two original DeepGEMM attention calls from frozen M2 inputs.

Offline reference diagnostic, not an online backend or performance measurement.
No layer/prefix replay and no expected output is uploaded to the GPU.
"""
import argparse
import ctypes
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "runtime/experiments/glm_moe_dsa")]
from full_generation_reference import capture
from target_batch_reference import attention_suffix as observed
from target_batch_reference import norm_rope_suffix as norm
from indexer_topk_probe import support

PINS = ("ac30d61f5a5bc7cf163b1d6ed6082406f240c7f547ebad3da4c5a7ac6941a515",
        "c8c7799857b58019b2ff3845cdd730b483018eb0728cb58f60e64f5f21de45de")
PREFIX = "query_attention_"
INPUTS = {
    "index_q": ("float8_e4m3fn", [1, 2, 32, 128]),
    "index_cache": ("uint8", [33, 64, 1, 132]),
    "index_weights": ("float32", [2, 32]),
    "context_lengths": ("int32", [1, 2]),
    "block_table": ("int32", [1, 33]),
}


def same(actual, expected, label):
    norm._same(actual, expected, label)


def references(root):
    receipts, payloads = [], []
    for tag, pin in zip("ab", PINS):
        raw = capture.read_regular(root / tag / "receipt.json")
        same(capture.sha(raw), pin, "original M2 attention receipt")
        receipt = capture.json_object(raw)
        roles = (*INPUTS, "schedule", "logits_defined")
        payloads.append({name: capture.load_raw(root / tag, receipt["artifacts"][PREFIX + name]) for name in roles})
        receipts.append(receipt)
    same(payloads[0], payloads[1], "A/B actual source inputs and expected outputs")
    same(receipts[0]["implementation"], receipts[1]["implementation"], "A/B reference implementation")
    return receipts[0], payloads[0]


def run(args):
    if "torch" in sys.modules:
        raise ValueError("fresh process required before Torch import")
    reference, raw_inputs = references(args.reference)
    output = args.output.absolute()
    if ".." in output.parts or any(p.is_symlink() for p in (output, *output.parents)):
        raise ValueError("symlink/traversal output rejected")
    output.mkdir(mode=0o700)
    cache = output / "deepgemm-cache"
    cache.mkdir(mode=0o700)
    trace_dir = output / "trace"
    trace_dir.mkdir(mode=0o700)
    os.environ["DG_JIT_CACHE_DIR"] = str(cache)
    os.environ["TRITON_CACHE_DIR"] = str(output / "triton-cache")
    source_files = [Path(__file__), HERE / "deepgemm-attention-trace.cpp", Path(observed.__file__), Path(norm.__file__)]
    source_hashes = {str(p.relative_to(REPO)): capture.sha(capture.read_regular(p)) for p in source_files}
    library_bytes = capture.read_regular(args.trace_library)
    library = ctypes.CDLL(str(args.trace_library.resolve(strict=True)), mode=ctypes.RTLD_GLOBAL)
    begin, end = library.mirage_deepgemm_attention_begin, library.mirage_deepgemm_attention_end
    begin.argtypes, begin.restype = [ctypes.c_char_p], ctypes.c_int
    end.argtypes, end.restype = [], ctypes.c_int

    import torch
    from vllm.config import set_current_vllm_config
    from vllm.utils import deep_gemm as dg

    torch.cuda.set_device(0)
    same(list(torch.cuda.get_device_capability(0)), [12, 1], "actual GPU")
    config = norm.boundary._make_config(args.source.resolve(strict=True), 2)
    with norm.load._single_rank(config), set_current_vllm_config(config), norm.reference_profile.worker_reference_profile(
        config, image_binding=args.image_binding, vllm_source=args.vllm_source, pdl_enabled=False
    ) as profile:
        same(profile.identity, reference["implementation"]["worker_reference_profile"], "full frozen Worker profile")
        # Verify exact upstream input/call source; no historical profile override.
        source_rows = reference["extra_observation"]["sources"]["files"]
        for root, scope in ((args.deepgemm_source, "deepgemm_source"), (args.vllm_source, "vllm_upstream")):
            for row in source_rows[scope]:
                source = capture.read_regular(root / row["path"])
                same((len(source), capture.sha(source)), (row["bytes"], row["sha256"]), "pinned upstream source")
        tensors = {}
        for name, (dtype, shape) in INPUTS.items():
            # CPU immutable-reference bytes -> owned input only, no Oracle outputs.
            tensor = torch.frombuffer(bytearray(raw_inputs[name]), dtype=torch.uint8)
            tensor = tensor.view(getattr(torch, dtype)).reshape(shape).to("cuda")
            actual = observed._metadata(tensor, name)
            prior = reference["extra_observation"]["calls"]["logits"]["arguments"][PREFIX + name]
            same(observed._public(actual), prior, "actual replay input view " + name)
            tensors[name] = tensor
        torch.cuda.synchronize()
        same(begin(os.fsencode(trace_dir)), 0, "begin native attention trace")
        try:
            schedule = dg.get_paged_mqa_logits_metadata(tensors["context_lengths"], 64, 48)
            logits = dg.fp8_fp4_paged_mqa_logits(
                (tensors["index_q"], None), tensors["index_cache"], tensors["index_weights"],
                tensors["context_lengths"], tensors["block_table"], schedule, 2112, False,
            )
            torch.cuda.synchronize()
        finally:
            same(end(), 0, "end native attention trace")
        actual = {
            "schedule": norm.batch._raw(schedule),
            "logits_defined": b"".join(norm.batch._raw(logits[row, :length]) for row, length in enumerate((2049, 2050))),
        }
        for name, raw in actual.items():
            same(raw, raw_inputs[name], "original M2 output " + name)
        for name, tensor in tensors.items():
            same(norm.batch._raw(tensor), raw_inputs[name], "input unchanged " + name)
        runtime_bindings = {name: observed._binding(observed._metadata(tensor, name))
                            for name, tensor in {**tensors, "schedule": schedule, "logits": logits}.items()}
        artifacts = {name: capture.save_raw(output, name, raw, "U8", [len(raw)], [1]) for name, raw in actual.items()}
        generated = {}
        for ordinal, (name, (raw, digest)) in enumerate(observed._cache_snapshot(cache).items()):
            if not name.endswith(("/kernel.cu", "/kernel.cubin")):
                continue
            artifact = capture.save_raw(output, f"generated-{ordinal}", raw, "U8", [len(raw)], [1])
            generated[name] = artifact
        same(len(generated), 4, "two original generated source/cubin pairs")
        torch.cuda.synchronize()
        memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "rss_bytes": norm.load._rss_bytes()}
        same(all(0 < size <= norm.MEMORY_CEILING for size in memory.values()), True, "reference allocation ceiling")
        identity = profile.identity
    trace = capture.read_regular(trace_dir / "trace.jsonl")
    for p in source_files:
        same(capture.sha(capture.read_regular(p)), source_hashes[str(p.relative_to(REPO))], "unchanged replay source")
    same(capture.read_regular(args.trace_library), library_bytes, "unchanged trace library")
    receipt = {
        "schema_version": 1, "kind": "original-deepgemm-attention-m2-replay", "status": "original-outputs-equal",
        "offline_only": True, "expected_outputs_uploaded": False,
        "reference_receipt_sha256": PINS, "worker_reference_profile": identity,
        "source_sha256": source_hashes, "trace_library_sha256": capture.sha(library_bytes),
        "trace": {"bytes": len(trace), "sha256": capture.sha(trace)},
        "runtime_bindings": runtime_bindings, "artifacts": artifacts, "generated_artifacts": generated,
        "reported_memory": memory,
        "limits": "Two original upstream CUDA calls, not native Plugin/full-layer/performance acceptance. Trace must be independently decoded; Torch counters are not unique UMA.",
    }
    support.write_json(output / "receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "source", "vllm_source", "deepgemm_source", "image_binding", "trace_library", "output"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args)
    except (OSError, ValueError, RuntimeError) as error:
        print("error: " + str(error), file=sys.stderr)
        raise SystemExit(1)
    print("status=" + result["status"])
