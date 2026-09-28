"""Recheck retained original M2 attention bytes/ABI. Offline; no native gate."""
import argparse
import copy
import importlib.util
import json
import re
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("query_check", HERE / "check-query-measurement.py")
query = importlib.util.module_from_spec(spec)
spec.loader.exec_module(query)
capture, same, frozen = query.capture, query.same, query.frozen
from indexer_topk_probe import support as topk

PINS = ("ac30d61f5a5bc7cf163b1d6ed6082406f240c7f547ebad3da4c5a7ac6941a515",
        "c8c7799857b58019b2ff3845cdd730b483018eb0728cb58f60e64f5f21de45de")
STDERR = ("bc23fbff422c94287832c3c53a4e840c182e64e68f2db09e043495eede85dc81",
          "716ecdaaba00f16c5463badf8a4fd63e6acbf8a6b012a2617c7ea1ce787b3aaa")
DECODE = "_ZN10flashinfer16sparse_mla_sm12031sparse_mla_decode_dsv3_2_kernelIL9ModelType2ELi64ELi2048ELi64EEEvPK13__nv_bfloat16PKhPKiPS3_PfS9_iiifm"
MERGE = "_ZN10flashinfer16sparse_mla_sm12035sparse_mla_decode_dsv4_merge_kernelILi64ELi512ELi64ELi8EEEvPK13__nv_bfloat16PKfPS2_PfS6_ii"
PREFIX = "query_attention_"


def check_topk(raw, call):
    # The old normalizer is intentionally M1-only; do not change its frozen ABI.
    rows = [topk.json_value(line) for line in raw.splitlines()]
    same(len(rows), 4, "TopK trace extent")
    begin, clear, launch, end = rows
    same(begin, {"event": "begin", "schema_version": 1}, "TopK begin")
    same(end, {"event": "end", "launches": 1, "memsets": 1, "errors": 0}, "TopK end")
    same((clear["event"], clear["api"], clear["status"], clear["value"], clear["bytes"], clear["stream"]),
         ("memset", "cudaMemsetAsync", 0, 0, 6176, "0"), "TopK clear")
    same((launch["event"], launch["api"], launch["status"], launch["stream"], launch["name"]),
         ("launch", "__cudaLaunchKernel", 0, "0",
          "_ZN4vllm10persistent22persistent_topk_kernelILi2048ELj4EEEvNS0_20PersistentTopKParamsE"), "TopK launch")
    same((launch["grid"], launch["block"], launch["shared_bytes"]), ([2, 1, 1], [1024, 1, 1], 35968), "TopK geometry")
    same(len(launch["parameters"]), 1, "TopK parameter count")
    param = launch["parameters"][0]
    same((param["index"], param["offset"], param["size"]), (0, 0, 56), "TopK compiled ABI")
    values = struct.unpack("<QQQQIIIIII", bytes.fromhex(param["hex"]))
    for value, role, extent in zip(values[:4], ("logits", "indices", "lengths", "workspace"), (18432, 17301504, 8, 1048576)):
        binding = call["runtime_bindings"][role]
        pointer = topk.pointer(binding["device_pointer"], role)
        same(value, pointer, "TopK actual pointer " + role)
        same(pointer, topk.pointer(binding["storage_pointer"], role) + binding["storage_offset"] * binding["element_bytes"], "TopK pointer offset")
        same(binding["storage_bytes"], extent, "TopK actual backing")
    same(topk.pointer(clear["destination"], "clear"), values[3], "TopK clear binding")
    same(values[4:], (2, 2304, 2048, 2304, 1, 2112), "TopK measured scalars")
    return {"grid": launch["grid"], "block": launch["block"], "shared_bytes": 35968,
            "num_rows": 2, "logits_stride": 2304, "chunk_size": 2304, "ctas_per_group": 1,
            "observed_row_state_clear_bytes": 6176}


def check_mla(raw):
    lines = raw.decode().splitlines()
    results, cursor = [], 0
    for entry, grid, block, shared, offsets, sizes in (
        (DECODE, "2,4,32", "288,1,1", 98608, [0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64], [8]*6 + [4]*4 + [8]),
        (MERGE, "2,64,1", "64,1,1", 128, [0, 8, 16, 24, 32, 40, 44], [8]*5 + [4]*2),
    ):
        same(lines[cursor], f"MIRAGE_MLA_LAUNCH name={entry} grid={grid} block={block} shared={shared} stream=(nil)", "MLA launch")
        cursor += 1
        params = []
        for index, (offset, size) in enumerate(zip(offsets, sizes)):
            match = re.fullmatch(r"MIRAGE_MLA_PARAM index=(\d+) offset=(\d+) size=(\d+) hex=([0-9a-f]+)", lines[cursor])
            same(match is not None, True, "MLA parameter record")
            same(tuple(map(int, match.groups()[:3])), (index, offset, size), "MLA compiled ABI")
            value = bytes.fromhex(match[4])
            same(len(value), size, "MLA parameter bytes")
            params.append(int.from_bytes(value, "little"))
            cursor += 1
        same(lines[cursor:cursor+2], [f"MIRAGE_MLA_ABI valid=1 parameters={len(params)}", "MIRAGE_MLA_RETURN status=0"], "MLA ABI/return")
        cursor += 2
        results.append(params)
    same(cursor, len(lines), "MLA trace complete")
    decode, merge = results
    same(decode[6:], [2, 32, 6, struct.unpack("<I", struct.pack("<f", 0.0625))[0], 41984], "MLA measured scalars")
    same(merge[4:], [0, 2, 32], "MLA merge scalars/null optional output")
    same(merge[:2], decode[3:5], "MLA decode/merge workspace alias")
    same(decode[4] - decode[3], 4194304, "MLA mid_lse offset")
    same(all(p > 0 for p in decode[:6] + merge[:4]), True, "MLA required pointers")
    return {"chunks_per_block": 6, "num_splits": 32, "kv_block_stride": 41984,
            "decode_grid": [2, 4, 32], "decode_shared_bytes": 98608,
            "merge_grid": [2, 64, 1], "merge_shared_bytes": 128,
            "mid_lse_byte_offset": 4194304}


def check(base):
    documents = [frozen(base / tag / "receipt.json", pin) for tag, pin in zip("ab", PINS)]
    payloads, traces = [], []
    exceptions = {PREFIX + "deepgemm_artifact_1", PREFIX + "topk_trace"}
    for i, (tag, document) in enumerate(zip("ab", documents)):
        same(capture.read_regular(base / (tag + ".exit-status")), b"0\n", "process exit")
        raw = {role: capture.load_raw(base / tag, row) for role, row in document["artifacts"].items()}
        same(len(raw), 35, "complete raw inventory")
        payloads.append(raw)
        prior_root = HERE / "query-measurement" / tag
        prior = frozen(prior_root / "receipt.json", query.PINS[i])
        for key in ("schema_version", "kind", "status", "scope", "target", "fixture", "load", "implementation", "whole_suffix_comparison", "memory_ceiling_bytes"):
            same(document[key], prior[key], "frozen suffix " + key)
        query.source_bindings(prior)
        obs = document["extra_observation"]
        same((obs["offline_only"], obs["original_calls_preserved"], obs["call_order"]),
             (True, True, ["logits", "topk", "selector", "sparse_mla"]), "original call order")
        sources = obs["sources"]
        local = {**sources["trace_sources"], **sources["licenses"]}
        for name in ("observer", "legacy_helper"):
            row = sources[name]
            local[name] = dict(row, path="runtime/experiments/glm_moe_dsa/" + row["path"])
        for row in local.values():
            same(capture.sha(capture.read_regular(query.REPO / row["path"])), row["sha256"], "current observation source")
        for name, row in sources["diagnostic_preloads"].items():
            lib = capture.read_regular(base / name)
            same((len(lib), capture.sha(lib)), (row["bytes"], row["sha256"]), "actual preload ELF")
        for role in raw.keys() - {k for k in raw if k.startswith(PREFIX)}:
            same(raw[role], capture.load_raw(prior_root, prior["artifacts"][role]), "historical Norm raw")
        for role, previous in (("index_q", "query_index_q_fp8_logical"), ("index_weights", "query_adjusted_weights_logical"), ("sparse_query", "query_mla_query_logical")):
            same(raw[PREFIX + role], capture.load_raw(prior_root, prior["artifacts"][previous]), "Query producer raw " + role)
        latent_root = HERE / "latent-measurement" / tag
        latent = frozen(latent_root / "receipt.json", query.LATENTS[i])
        output = raw[PREFIX + "sparse_output"]
        same(output, capture.load_raw(latent_root, latent["artifacts"]["bmm_value_input_storage"]), "value BMM physical consumer")
        same(query.project(output, latent["physical_views"]["bmm_value_input_logical"]), capture.load_raw(latent_root, latent["artifacts"]["bmm_value_input_logical"]), "value BMM head/token logical consumer")
        for role, previous in (("mla_cache", "model.layers.0.self_attn.attn"), ("index_cache", "model.layers.0.self_attn.indexer.k_cache"), ("selected_positions", "topk")):
            retained = document["whole_suffix_comparison"][previous]
            same((len(raw[PREFIX + role]), capture.sha(raw[PREFIX + role])), (retained["bytes"], retained["sha256"]), "whole-suffix cache/selection " + role)
        same(raw[PREFIX + "physical_indices"], raw[PREFIX + "selected_positions"], "contiguous-page physical indices")
        lengths = struct.unpack("<2i", raw[PREFIX + "context_lengths"])
        same(lengths, (2049, 2050), "causal lengths")
        same(struct.unpack("<33i", raw[PREFIX + "block_table"]), tuple(range(33)), "actual 33 pages")
        same(struct.unpack("<2i", raw[PREFIX + "valid_lengths"]), (2048, 2048), "selected lengths")
        selected = struct.unpack("<4096i", raw[PREFIX + "selected_positions"])
        logits = raw[PREFIX + "logits_defined"]
        same(len(logits), sum(lengths) * 4, "defined logits extent")
        causal_offset, cleaned = 0, bytearray()
        for row, length in enumerate(lengths):
            indices = selected[row*2048:(row+1)*2048]
            same(indices, tuple(sorted(set(indices))), "canonical unique selection")
            same(all(0 <= n < length for n in indices), True, "causal selection bounds")
            causal = logits[causal_offset:causal_offset + length*4]
            values = struct.unpack(f"<{length}f", causal)
            chosen = set(indices)
            same(min(values[n] for n in chosen) >= max(values[n] for n in range(length) if n not in chosen), True, "selected logits ranking")
            cleaned.extend(causal + bytes((2112-length)*4))
            causal_offset += length*4
        retained_logits = document["whole_suffix_comparison"]["indexer_logits"]
        same((len(cleaned), capture.sha(cleaned)), (retained_logits["bytes"], retained_logits["sha256"]), "whole-suffix causal logits")
        mla = obs["calls"]["sparse_mla"]
        same((mla["resolved_chunks_per_block"], mla["workspace"]["initialized_mid_out_split_ranges"], mla["workspace"]["uninitialized_workspace_read"], mla["workspace"]["actual_used_bytes"]),
             (6, [[0, 6], [0, 6]], False, None), "initialized workspace scope")
        mid_lse = list(struct.iter_unpack("<I", raw[PREFIX + "sparse_mid_lse"]))
        sentinel = struct.unpack("<I", struct.pack("<f", -1e30))[0]
        same(all(word[0] == sentinel for j, word in enumerate(mid_lse) if j % 32 >= 6), True, "inactive split LSE sentinel")
        for role, fmt, mask in (("sparse_output", "<H", 0x7f80), ("sparse_mid_out_defined", "<H", 0x7f80), ("sparse_out_lse", "<I", 0x7f800000), ("logits_defined", "<I", 0x7f800000)):
            same(all(word & mask != mask for (word,) in struct.iter_unpack(fmt, raw[PREFIX + role])), True, "finite defined values")
        stderr = capture.read_regular(base / (tag + ".stderr.log"))
        same(capture.sha(stderr), STDERR[i], "frozen actual MLA trace")
        traces.append({"topk": check_topk(raw[PREFIX + "topk_trace"], obs["calls"]["topk"]), "mla": check_mla(stderr)})
        topk.require_cuda_elf(raw[PREFIX + "deepgemm_artifact_1"])
        same(all(type(v) is int and 0 < v <= document["memory_ceiling_bytes"] for v in document["memory"].values()), True, "reported reference allocation ceiling")
    same(set(payloads[0]), set(payloads[1]), "A/B inventory")
    for role in payloads[0].keys() - exceptions:
        same(payloads[0][role], payloads[1][role], "A/B actual raw " + role)
        same(documents[0]["physical_views"][role], documents[1]["physical_views"][role], "A/B actual view " + role)
    same(traces[0], traces[1], "A/B normalized launch facts")
    return {"status": "original-attention-m2-rechecked", "receipts": PINS,
            "raw_files_per_run": 35, "raw_bytes_per_run": sum(map(len, payloads[0].values())),
            "identical_raw_files": 33, "actual_launch": traces[0],
            "fresh_cubin_sha256": [capture.sha(raw[PREFIX + "deepgemm_artifact_1"]) for raw in payloads],
            "links": ["16 Norm operands", "three Query outputs", "canonical TopK and both complete caches", "value BMM input storage and logical transpose"],
            "limits": "Offline original-call observation only. Raw DeepGEMM launch/scheduler, reproducible AOT, native memory gates, full C2 layer and performance remain pending. External libraries are receipt-bound, not reopened. Reported Torch allocations are not unique UMA."}


def self_test(base):
    def rejects(label, action):
        try:
            action()
        except (RuntimeError, ValueError) as error:
            same(label in str(error), True, "negative reached intended guard")
        else:
            raise ValueError("negative falsely accepted: " + label)
    rejects("frozen receipt SHA", lambda: frozen(base / "a/receipt.json", "0"*64))
    doc = frozen(base / "a/receipt.json", PINS[0])
    raw = capture.load_raw(base / "a", doc["artifacts"][PREFIX + "topk_trace"])
    call = doc["extra_observation"]["calls"]["topk"]
    rows = [json.loads(line) for line in raw.splitlines()]
    rows[2]["status"] = 1
    rejects("TopK launch", lambda: check_topk(b"\n".join(json.dumps(row).encode() for row in rows), call))
    wrong = copy.deepcopy(call)
    wrong["runtime_bindings"]["logits"]["device_pointer"] = "1"
    rejects("TopK actual pointer", lambda: check_topk(raw, wrong))
    mla = capture.read_regular(base / "a.stderr.log")
    rejects("MLA measured scalars", lambda: check_mla(mla.replace(b"size=4 hex=06000000", b"size=4 hex=03000000")))
    rejects("MLA ABI/return", lambda: check_mla(mla.replace(b"RETURN status=0", b"RETURN status=1")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    base = HERE / "attention-measurement"
    if args.self_test:
        self_test(base)
    print(json.dumps(check(base), indent=2, allow_nan=False))
