"""Official DeepSeek-V4.1 Engram references for the V9 Engram row service gate.

Runs the pinned official sources verbatim on real Claude Code requests:
  * inference/engram.py NgramHashState: hash IDs of every prompt position (whole-prompt
    call, plus a split prefill/decode replay that must agree);
  * inference/model.py ParallelEngramEmbedding.forward with world_size=2: each emulated
    rank owns its official row half (rows are remapped into a compact table that keeps
    every ID on the rank that owns it officially). The rank values are combined twice:
    by a real two-process torch.distributed all_reduce (gloo) and by the CUDA BF16 add
    that NCCL's sum performs; both must agree bit for bit.
Row bytes come from safetensors get_slice (independent of the service's offset math).
Also records every BF16 pattern v with v + (+0) and (+0) + v on CUDA (exhaustive).

Writes a NEW output directory (never overwrites):
  tokens_r{1..5}.i32, hashes.i64 [N,2,24] (request 5), hash_split.i64, token_map.i32,
  primes.i64, offsets.i64, multipliers.i64, ids_t{0,1}.i64 (sorted unique IDs),
  values_t{0,1}.bf16 [ids,256] (official TP2 result), rank0_t{0,1}.bf16 and
  rank1_t{0,1}.bf16 (pre-all-reduce values), synthetic_*.bin, bf16_plus_zero.u16,
  receipt.json.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors import safe_open
from transformers import AutoTokenizer

TABLES = (
    ("layers.1.engram", 384_006_168),
    ("layers.14.engram", 384_016_682),
)


def require(value: bool, reason: str) -> None:
    if not value:
        raise ValueError(reason)


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def save(root: Path, name: str, array: np.ndarray, receipt: dict) -> None:
    payload = np.ascontiguousarray(array).tobytes()
    (root / name).write_bytes(payload)
    receipt[name] = {"dtype": str(array.dtype), "shape": list(array.shape),
                     "bytes": len(payload), "sha256": digest(payload)}


def render(body: dict) -> str:
    """Plain-text rendering of an Anthropic Messages request (system, tools, messages)."""
    parts: list[str] = []
    system = body.get("system")
    if isinstance(system, str):
        parts.append(system)
    elif isinstance(system, list):
        parts += [block.get("text", "") for block in system if isinstance(block, dict)]
    for tool in body.get("tools", []):
        parts.append(json.dumps({"name": tool.get("name"), "description": tool.get("description"),
                                 "parameters": tool.get("input_schema")}, ensure_ascii=False))
    for message in body["messages"]:
        content = message["content"]
        if isinstance(content, str):
            parts.append(content)
            continue
        for block in content:
            kind = block.get("type")
            if kind == "text":
                parts.append(block["text"])
            elif kind == "thinking":
                parts.append(block.get("thinking", ""))
            elif kind == "tool_use":
                parts.append(json.dumps(block.get("input"), ensure_ascii=False))
            elif kind == "tool_result":
                result = block.get("content")
                if isinstance(result, str):
                    parts.append(result)
                elif isinstance(result, list):
                    parts += [item.get("text", "") for item in result if isinstance(item, dict)]
    return "\n\n".join(parts)


def load_official(inference: Path):
    sys.path.insert(0, str(inference))
    image_processor = types.ModuleType("image_processor")
    image_processor.IMAGE, image_processor.IMAGE_END = 0, 1
    image_processor.IMAGE_NEW_LINE, image_processor.IMAGE_START = 2, 3
    sys.modules["image_processor"] = image_processor
    vision = types.ModuleType("vision")

    class TextOnly:
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("vision is outside the Engram gate")

    vision.Aligner = vision.ViT = TextOnly
    sys.modules["vision"] = vision
    import model as official  # noqa: E402  (pinned inference/model.py)

    spec = importlib.util.spec_from_file_location("v41_pinned_engram", inference / "engram.py")
    require(spec is not None and spec.loader is not None, "cannot load pinned engram.py")
    engram = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = engram
    spec.loader.exec_module(engram)
    return official, engram


def hash_args(text_config: dict, max_seq_len: int) -> SimpleNamespace:
    return SimpleNamespace(
        engram_layer_ids=tuple(text_config["engram_layer_ids"]),
        engram_num_embeddings=tuple(text_config["engram_num_embeddings"]),
        engram_max_ngram_size=text_config["engram_max_ngram_size"],
        engram_vocab_size=text_config["engram_vocab_size"],
        engram_n_heads=text_config["engram_n_heads"],
        engram_head_dim=text_config["engram_head_dim"],
        engram_pad_id=text_config["engram_pad_token_id"],
        engram_compressed_vocab_size=text_config["engram_compressed_vocab_size"],
        max_batch_size=1,
        max_seq_len=max_seq_len,
    )


def table_rows(shard: Path, prefix: str, rows: int) -> tuple[np.memmap, np.memmap]:
    """Engram weight/scale tensors as read-only memmaps, addressed from the
    safetensors header parsed here (independent of the service's C++ path)."""
    with shard.open("rb") as stream:
        header = int.from_bytes(stream.read(8), "little")
        document = json.loads(stream.read(header))
    views = []
    for name, dtype, columns in ((prefix + ".embed.weight", "F8_E4M3", 256),
                                 (prefix + ".embed.scale", "F8_E8M0", 8)):
        entry = document[name]
        require(entry["dtype"] == dtype and entry["shape"] == [rows, columns],
                f"{name} dtype/shape differs")
        begin, end = entry["data_offsets"]
        require(end - begin == rows * columns, f"{name} extent differs")
        views.append(np.memmap(shard, dtype=np.uint8, mode="r", offset=8 + header + begin,
                               shape=(rows, columns)))
    return views[0], views[1]


def spot_check(shard: Path, prefix: str, ids: np.ndarray, weight_view, scale_view) -> int:
    """Rows via safetensors get_slice must equal the memmap rows (2,000 samples)."""
    sample = np.random.default_rng(1).choice(ids, size=min(2000, len(ids)), replace=False)
    with safe_open(shard, framework="pt", device="cpu") as source:
        weight_slice = source.get_slice(prefix + ".embed.weight")
        scale_slice = source.get_slice(prefix + ".embed.scale")
        require(weight_slice.get_dtype() == "F8_E4M3" and scale_slice.get_dtype() == "F8_E8M0",
                "Engram table dtype differs")
        for row in sample.tolist():
            require(np.array_equal(weight_slice[row:row + 1].view(torch.uint8).numpy()[0],
                                   weight_view[row]) and
                    np.array_equal(scale_slice[row:row + 1].view(torch.uint8).numpy()[0],
                                   scale_view[row]), "memmap row differs from get_slice")
    return len(sample)


def compact_tables(shard: Path, prefix: str, rows: int, ids: np.ndarray,
                   synthetic_weight: np.ndarray, synthetic_scale: np.ndarray):
    """Compact TP2 row halves that keep each ID on its official owner rank.

    Real IDs < part go to rank 0, the rest to rank 1 (official vocab_start/end). The
    synthetic rows (not real IDs) are appended to rank 0's half.
    """
    part = (rows + 1) // 2
    ids0, ids1 = ids[ids < part], ids[ids >= part]
    count0 = len(ids0) + len(synthetic_weight)
    half = max(count0, len(ids1))
    weight = np.zeros((2 * half, 256), dtype=np.uint8)
    scale = np.zeros((2 * half, 8), dtype=np.uint8)
    # Padding rows are never indexed; give them a valid scale anyway.
    scale[:] = 127
    weight_view, scale_view = table_rows(shard, prefix, rows)
    weight[:len(ids0)] = weight_view[ids0]
    scale[:len(ids0)] = scale_view[ids0]
    weight[half:half + len(ids1)] = weight_view[ids1]
    scale[half:half + len(ids1)] = scale_view[ids1]
    spot_check(shard, prefix, ids, weight_view, scale_view)
    weight[len(ids0):count0] = synthetic_weight
    scale[len(ids0):count0] = synthetic_scale
    compact = {int(row): index for index, row in enumerate(ids0.tolist())}
    compact.update({int(row): half + index for index, row in enumerate(ids1.tolist())})
    synthetic_index = np.arange(len(ids0), count0, dtype=np.int64)
    return half, weight, scale, compact, synthetic_index


def official_rank_values(official, rank: int, half: int, weight: np.ndarray,
                         scale: np.ndarray, indices: torch.Tensor, device) -> torch.Tensor:
    official.world_size, official.rank = 2, rank
    with torch.device(device):
        embedding = official.ParallelEngramEmbedding(2 * half, 256)
    require(embedding.part_num_embeddings == half and embedding.vocab_start_idx == rank * half,
            "official TP2 row split differs")
    with torch.no_grad():
        embedding.weight.copy_(torch.from_numpy(weight[rank * half:(rank + 1) * half])
                               .view(torch.float8_e4m3fn).to(device))
        embedding.scale.copy_(torch.from_numpy(scale[rank * half:(rank + 1) * half])
                              .view(torch.float8_e8m0fnu).to(device))
    captured = []
    official.dist = SimpleNamespace(all_reduce=lambda value: captured.append(value))
    values = embedding(indices.to(device))
    require(len(captured) == 1 and captured[0] is values, "official all_reduce call differs")
    return values


def gloo_worker(rank: int, port: int, inference: str, half: int, weight_path: str,
                scale_path: str, indices_path: str, output_path: str) -> None:
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2)
    official, _ = load_official(Path(inference))
    official.world_size, official.rank = dist.get_world_size(), dist.get_rank()
    device = torch.device("cuda", 0)
    weight = np.fromfile(weight_path, dtype=np.uint8).reshape(-1, 256)
    scale = np.fromfile(scale_path, dtype=np.uint8).reshape(-1, 8)
    with torch.device(device):
        embedding = official.ParallelEngramEmbedding(2 * half, 256)
    with torch.no_grad():
        embedding.weight.copy_(torch.from_numpy(weight[rank * half:(rank + 1) * half])
                               .view(torch.float8_e4m3fn).to(device))
        embedding.scale.copy_(torch.from_numpy(scale[rank * half:(rank + 1) * half])
                              .view(torch.float8_e8m0fnu).to(device))
    indices = torch.from_numpy(np.fromfile(indices_path, dtype=np.int64)).to(device)
    values = embedding(indices)  # verbatim forward: real dist.all_reduce over gloo
    torch.cuda.synchronize()
    if rank == 0:
        values.contiguous().view(torch.uint16).cpu().numpy().tofile(output_path)
    dist.barrier()
    dist.destroy_process_group()


def synthetic_rows() -> tuple[np.ndarray, np.ndarray]:
    """Rows that force every signed-zero path (not real hash IDs; reported separately)."""
    weight = np.zeros((48, 256), dtype=np.uint8)
    scale = np.full((48, 8), 127, dtype=np.uint8)  # 2^0
    patterns = np.arange(256, dtype=np.uint8)
    for row in range(48):
        weight[row] = np.roll(patterns, row * 11)
        scale[row] = [(row * 29 + k * 17) % 256 for k in range(8)]
    # -0 bytes everywhere in some rows, tiny scales that round negative subnormals to -0,
    # huge scales that overflow, and the UE8M0 NaN encoding.
    weight[0], weight[1] = 0x80, 0x81
    scale[1] = 0  # 2^-127 * 2^-9 rounds to -0 in BF16
    weight[2, ::2], weight[2, 1::2] = 0x80, 0x00
    scale[3] = 1
    scale[4] = 254
    scale[5, 0] = 255
    return weight, scale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="deepseek-v41-flash-admission-20260919")
    parser.add_argument("layer1_shard", type=Path)
    parser.add_argument("layer14_shard", type=Path)
    parser.add_argument("requests", type=Path, help="directory with request1..5.json bodies")
    parser.add_argument("output", type=Path)
    parser.add_argument("--gloo-port", type=int, default=29517)
    parser.add_argument("--cpu-only", action="store_true",
                        help="stop after hashes and row gathering (timing / statistics dry run)")
    args = parser.parse_args()
    started = time.monotonic()
    require(not args.output.exists() and not args.output.is_symlink(), "output must be new")
    reference = args.evidence / "bounded-inputs/reference"
    inference = reference / "inference"
    config = json.loads((reference / "config.json").read_bytes())
    text_config = config["text_config"]
    official, engram = load_official(inference)
    tokenizer = AutoTokenizer.from_pretrained(reference, local_files_only=True)
    device = torch.device("cuda", 0)
    args.output.mkdir(parents=True)
    receipt: dict = {"schema_version": 1, "kind": "deepseek-v41-engram-service-official-fixture",
                     "source": "hf://deepseek-ai/DeepSeek-V4.1-Flash@dba1be0a40aa45a94ad051997016db3960a90277",
                     "engram_py_sha256": digest((inference / "engram.py").read_bytes()),
                     "model_py_sha256": digest((inference / "model.py").read_bytes()),
                     "tokenizer_json_sha256": digest((reference / "tokenizer.json").read_bytes()),
                     "torch": torch.__version__, "artifacts": {}}
    artifacts = receipt["artifacts"]

    # --- prompts and official hashes ------------------------------------------------------
    prompts = []
    for index in range(1, 6):
        body = json.loads((args.requests / f"request{index}.json").read_bytes())
        ids = [0] + tokenizer.encode(render(body), add_special_tokens=False)
        prompts.append(np.asarray(ids, dtype=np.int32))
        save(args.output, f"tokens_r{index}.i32", prompts[-1], artifacts)
    tokens = prompts[-1]
    length = len(tokens)
    values = hash_args(text_config, length + 8)
    layout = engram.EngramLayout.from_args(values)
    state = engram.NgramHashState(values, layout, tokenizer)
    whole = state(torch.from_numpy(tokens.astype(np.int64))[None], 0)[0]  # [N, 2, 24]
    require(tuple(whole.shape) == (length, 2, 24), "official hash shape differs")
    # Split replay across the prefill/decode boundary: first request, then the remainder one
    # position at a time for the first 64 decode steps, then one chunk.
    split = torch.empty_like(whole)
    first = len(prompts[0])
    split[:first] = state(torch.from_numpy(tokens[:first].astype(np.int64))[None], 0)[0]
    for position in range(first, min(first + 64, length)):
        split[position:position + 1] = state(
            torch.from_numpy(tokens[position:position + 1].astype(np.int64))[None], position)[0]
    if first + 64 < length:
        split[first + 64:] = state(
            torch.from_numpy(tokens[first + 64:].astype(np.int64))[None], first + 64)[0]
    require(torch.equal(split, whole), "official split hash replay differs")
    hashes = whole.numpy().astype("<i8")
    save(args.output, "hashes.i64", hashes, artifacts)
    save(args.output, "token_map.i32", state.token_map.numpy().astype("<i4"), artifacts)
    save(args.output, "primes.i64", state.primes.numpy().astype("<i8"), artifacts)
    save(args.output, "offsets.i64", state.offsets.numpy().astype("<i8"), artifacts)
    save(args.output, "multipliers.i64", state.multipliers.numpy().astype("<i8"), artifacts)
    print(f"hashes done at {time.monotonic() - started:.1f}s", flush=True)
    receipt["contract"] = {"prompt_tokens": [int(len(p)) for p in prompts], "pad_id": int(state.pad_id),
                           "first_request_tokens": first, "hash_refs_per_table": int(length * 24)}

    # --- official TP2 ParallelEngramEmbedding values --------------------------------------
    synthetic_weight, synthetic_scale = synthetic_rows()
    save(args.output, "synthetic_weight.u8", synthetic_weight, artifacts)
    save(args.output, "synthetic_scale.u8", synthetic_scale, artifacts)
    shards = (args.layer1_shard, args.layer14_shard)
    stats = {}
    for table, (prefix, rows) in enumerate(TABLES):
        ids = np.unique(hashes[:, table, :].reshape(-1))
        require(ids.min() >= 0 and ids.max() < rows, "hash ID outside the table")
        half, weight, scale, compact, synthetic_index = compact_tables(
            shards[table], prefix, rows, ids, synthetic_weight, synthetic_scale)
        order = np.asarray([compact[int(row)] for row in ids.tolist()], dtype=np.int64)
        print(f"table {table}: {len(ids)} unique IDs of {hashes.shape[0] * 24} refs, rows gathered at "
              f"{time.monotonic() - started:.1f}s; fp8 -0 bytes {int((weight[order] == 0x80).sum())}",
              flush=True)
        if args.cpu_only:
            continue
        indices = torch.from_numpy(np.concatenate([order, synthetic_index]))
        rank0 = official_rank_values(official, 0, half, weight, scale, indices, device)
        rank1 = official_rank_values(official, 1, half, weight, scale, indices, device)
        combined = rank0 + rank1  # the BF16 sum NCCL performs for two ranks
        require(torch.equal(combined.view(torch.int16), (rank1 + rank0).view(torch.int16)),
                "BF16 two-rank sum is not commutative")
        scratch = args.output / f".gloo_t{table}"
        scratch.mkdir()
        weight.tofile(scratch / "weight.u8")
        scale.tofile(scratch / "scale.u8")
        indices.numpy().tofile(scratch / "indices.i64")
        mp.spawn(gloo_worker, nprocs=2, join=True,
                 args=(args.gloo_port + table, str(inference), half, str(scratch / "weight.u8"),
                       str(scratch / "scale.u8"), str(scratch / "indices.i64"),
                       str(scratch / "values.u16")))
        gloo = np.fromfile(scratch / "values.u16", dtype=np.uint16).reshape(-1, 256)
        for name in ("weight.u8", "scale.u8", "indices.i64", "values.u16"):
            (scratch / name).unlink()
        scratch.rmdir()
        combined_bits = combined.contiguous().view(torch.uint16).cpu().numpy()
        # NCCL sums on the GPU (canonical NaN 0x7FFF); gloo sums on the CPU, where c10
        # rounds NaN to 0x7FC0. Every non-NaN element must match bit for bit.
        nan = (combined_bits & 0x7FFF) > 0x7F80
        require(np.array_equal(nan, (gloo & 0x7FFF) > 0x7F80) and
                np.array_equal(gloo[~nan], combined_bits[~nan]),
                "gloo all_reduce differs from CUDA BF16 sum")
        real = len(ids)
        rank0_bits = rank0.contiguous().view(torch.uint16).cpu().numpy()
        rank1_bits = rank1.contiguous().view(torch.uint16).cpu().numpy()
        save(args.output, f"ids_t{table}.i64", ids.astype("<i8"), artifacts)
        save(args.output, f"values_t{table}.bf16", combined_bits[:real], artifacts)
        save(args.output, f"rank0_t{table}.bf16", rank0_bits[:real], artifacts)
        save(args.output, f"rank1_t{table}.bf16", rank1_bits[:real], artifacts)
        save(args.output, f"synthetic_values_t{table}.bf16", combined_bits[real:], artifacts)
        owner = np.where(ids < (rows + 1) // 2, 0, 1)
        local = np.where(owner[:, None] == 0, rank0_bits[:real], rank1_bits[:real])
        stats[f"table{table}"] = {
            "unique_ids": int(real), "rank0_ids": int((owner == 0).sum()),
            "rank1_ids": int((owner == 1).sum()),
            "owner_negative_zero_elements": int((local == 0x8000).sum()),
            "owner_fp8_negative_zero_bytes": int((weight[order] == 0x80).sum()),
            "owner_fp8_nan_bytes": int(((weight[order] & 0x7F) == 0x7F).sum()),
            "owner_scale_nan_bytes": int((scale[order] == 0xFF).sum()),
            "owner_nan_elements": int(((local & 0x7FFF) > 0x7F80).sum()),
            "result_negative_zero_elements": int((combined_bits[:real] == 0x8000).sum()),
            "synthetic_rank_negative_zero_elements": int(
                (rank0_bits[real:] == 0x8000).sum() + (rank1_bits[real:] == 0x8000).sum()),
            "synthetic_result_negative_zero_elements": int((combined_bits[real:] == 0x8000).sum()),
            "synthetic_nan_elements": int(nan[real:].sum()),
            "synthetic_gloo_nan_patterns": sorted({int(v) for v in gloo[real:][nan[real:]].tolist()}),
            "synthetic_cuda_nan_patterns": sorted(
                {int(v) for v in combined_bits[real:][nan[real:]].tolist()}),
        }
    if args.cpu_only:
        return
    receipt["tp2"] = stats

    # --- exhaustive BF16 v + (+0) on CUDA ------------------------------------------------
    patterns = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).to(device)
    zero = torch.zeros_like(patterns)
    table = torch.stack([(patterns + zero).view(torch.int16), (zero + patterns).view(torch.int16)])
    save(args.output, "bf16_plus_zero.u16", table.cpu().numpy().view(np.uint16), artifacts)
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"contract": receipt["contract"], "tp2": stats}, indent=2))


if __name__ == "__main__":
    main()
