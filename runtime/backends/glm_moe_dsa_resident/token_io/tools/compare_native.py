"""Offline CUDA/Torch Oracle for the isolated native token I/O subprocess.

Arguments: native probe, actual prefix Model Package, expected Model root SHA,
and optionally an accepted M=2 QKV measurement directory.
No Torch/Python is loaded in the native subprocess. Each trap has its own process.
"""

import hashlib
import inspect
import json
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

from mirage.model_package import verify_model_package


def sha(value):
    return hashlib.sha256(value).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


arguments = sys.argv[1:]
assert len(arguments) in (3, 5), (
    "usage: compare_native.py PROBE PACKAGE EXPECTED_ROOT "
    "[--m2-oracle QKV_MEASUREMENT_DIR]"
)
probe, package = map(Path, arguments[:2])
expected_root = arguments[2]
m2_oracle = None
if len(arguments) == 5:
    assert arguments[3] == "--m2-oracle"
    m2_oracle = Path(arguments[4])
assert torch.cuda.get_device_capability() == (12, 1)
assert torch.__version__ == "2.13.0+cu130"
source_path = inspect.getsourcefile(UnquantizedEmbeddingMethod)
assert (
    file_sha(source_path)
    == "b3e8a07296607153424b4b7ca5f75f00dcec1bce0f49e54b5eff6262fdf80201"
)
assert file_sha(package / "model.index.json") == expected_root
verified = verify_model_package(package)
assert verified.model_index_sha256 == expected_root
assert verified.identity.model_id == "zai-org/GLM-5.3"
assert verified.identity.revision == "187fb9fff6319062325ff825627ef6db084d9bc6"
root_bytes = (package / "model.index.json").read_bytes()
assert sha(root_bytes) == expected_root
root = json.loads(root_bytes)
resident_path = package / root["resident"]["relative_path"]
resident_bytes = resident_path.read_bytes()
assert sha(resident_bytes) == root["resident"]["index_sha256"]
resident = json.loads(resident_bytes)
# Read the actual published weight, never a freshly compiled replacement.
embedding = next(
    row for row in resident["views"] if row["view_id"] == "resident.embedding.weight"
)
assert embedding["dtype"] == "bf16" and embedding["shape"] == [154880, 6144]
assert embedding["element_strides"] == [6144, 1]
pack = resident_path.parent / resident["pack_relative_path"]
with pack.open("rb") as stream:
    stream.seek(embedding["offset"])
    embedding_bytes = stream.read(embedding["length"])
assert (
    len(embedding_bytes) == embedding["length"]
    and sha(embedding_bytes) == embedding["sha256"]
)

results = []


def run(name, operation, vocab, hidden, token, payload, expected=None, trap=False):
    token_ids = (token,) if isinstance(token, int) else tuple(token)
    assert len(token_ids) in (1, 2) and (operation == 0 or len(token_ids) == 1)
    command = [str(probe)]
    if len(token_ids) == 2:
        command += ["--tokens", "2"]
    completed = subprocess.run(
        command,
        input=(
            struct.pack("<QQQ", operation, vocab, hidden)
            + struct.pack(f"<{len(token_ids)}q", *token_ids)
            + payload
        ),
        capture_output=True,
        timeout=180,
        check=False,
    )
    stderr = completed.stderr.decode(errors="replace")
    if trap:
        assert completed.returncode != 0 and not completed.stdout, (name, stderr)
        assert any(
            code in stderr
            for code in (
                "CUDA_ERROR_ILLEGAL_INSTRUCTION",
                "CUDA_ERROR_LAUNCH_FAILED",
                "CUDA_ERROR_ASSERT",
            )
        ), (name, stderr)
    else:
        assert completed.returncode == 0, (name, stderr)
        assert completed.stdout == expected, name
    results.append(
        {
            "name": name,
            "operation": operation,
            "token_ids": list(token_ids),
            "vocab": vocab,
            "hidden": hidden,
            "input_sha256": sha(payload),
            "output_sha256": sha(completed.stdout),
            "returncode": completed.returncode,
            "context_fatal_expected": trap,
            "output_bytes": len(completed.stdout),
            "stderr": stderr,
            "byte_exact": not trap,
            "native_repeats": 0 if trap else 100,
        }
    )


def accepted_m2_embedding(directory):
    assert not directory.is_symlink() and directory.is_dir()
    acceptance_path = (
        Path(__file__).resolve().parents[5]
        / "reports/glm53-753b-qkv-a-m2/acceptance.json"
    )
    acceptance_raw = acceptance_path.read_bytes()
    assert sha(acceptance_raw) == (
        "e3ae451a1d4a8ac2283c548e4e7b194b2a9cbfad41bb6c90e97d973a71b89b86"
    )
    acceptance = json.loads(acceptance_raw)
    measurement_path = directory / "measurement.json"
    assert not measurement_path.is_symlink() and measurement_path.is_file()
    measurement_raw = measurement_path.read_bytes()
    assert sha(measurement_raw) in {
        row["measurement_sha256"] for row in acceptance["fresh_runs"]
    }
    measurement = json.loads(measurement_raw)
    assert (
        measurement["measurement_completed"] is True
        and measurement["tokens"] == 2
        and measurement["token_ids"] == [42, 43]
        and measurement["expected_model_root_sha256"] == expected_root
    )
    artifact = measurement["raw_artifacts"]["embedding"]
    accepted = acceptance["raw_artifacts"]["embedding"]
    assert (
        artifact["file"] == "embedding.bin"
        and artifact["dtype"] == "torch.bfloat16"
        and artifact["shape"] == [2, 6144]
        and artifact["element_strides"] == [6144, 1]
        and {"bytes": artifact["bytes"], "sha256": artifact["sha256"]}
        == accepted
    )
    path = directory / artifact["file"]
    assert not path.is_symlink() and path.is_file()
    raw = path.read_bytes()
    assert len(raw) == accepted["bytes"] and sha(raw) == accepted["sha256"]
    return raw, {
        "acceptance_sha256": sha(acceptance_raw),
        "measurement_sha256": sha(measurement_raw),
        "embedding_bytes": len(raw),
        "embedding_sha256": sha(raw),
    }


weight = (
    torch.frombuffer(bytearray(embedding_bytes), dtype=torch.bfloat16)
    .reshape(154880, 6144)
    .cuda()
)
method = UnquantizedEmbeddingMethod()
for token in (0, 42, 106, 154879):
    actual = method.embedding(
        SimpleNamespace(weight=weight), torch.tensor([token], device="cuda")
    )
    expected = actual.cpu().view(torch.uint8).numpy().tobytes()
    run(
        f"official_embedding_{token}", 0, 154880, 6144, token, embedding_bytes, expected
    )
m2_evidence = None
if m2_oracle is not None:
    expected, m2_evidence = accepted_m2_embedding(m2_oracle)
    actual = method.embedding(
        SimpleNamespace(weight=weight), torch.tensor([42, 43], device="cuda")
    )
    assert actual.cpu().view(torch.uint8).numpy().tobytes() == expected
    run(
        "official_embedding_42_43_m2",
        0,
        154880,
        6144,
        (42, 43),
        embedding_bytes,
        expected,
    )
del weight, actual, embedding_bytes
torch.cuda.empty_cache()

tiny_words = [0, 0x8000, 0x7FC1, 1, 0xFFFF] * 3
tiny_bytes = struct.pack("<15H", *tiny_words)
tiny_weight = (
    torch.frombuffer(bytearray(tiny_bytes), dtype=torch.bfloat16).reshape(3, 5).cuda()
)
for token in (0, 2):
    actual = method.embedding(
        SimpleNamespace(weight=tiny_weight), torch.tensor([token], device="cuda")
    )
    run(
        f"tiny_bit_copy_{token}",
        0,
        3,
        5,
        token,
        tiny_bytes,
        actual.cpu().view(torch.uint8).numpy().tobytes(),
    )

for name, words in (
    ("single", [0xBF80]),
    ("all_negative", [0xC040, 0xC000, 0xBF80, 0xC000]),
    ("signed_zero", [0x8000, 0, 0x8000]),
    ("positive_zero_first", [0, 0x8000, 0]),
    ("all_equal", [0x3F80] * 257),
    ("strided_tie", [0x4000 if i in (1, 256, 512) else 0xBF80 for i in range(513)]),
    ("first_max", [0x7F7F] + [0x3F80] * 154879),
    ("last_max", [0x8001] * 154879 + [0x0001]),
    ("mixed_finite", [0x8000, 0x0080, 0xBF80, 0x7F7F, 0xFF7F, 0x0001] * 89),
):
    payload = struct.pack(f"<{len(words)}H", *words)
    logits = torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).cuda()
    expected = struct.pack("<q", int(torch.argmax(logits).item()))
    run(name, 1, len(words), 1, 0, payload, expected)

small = struct.pack("<15H", *range(15))
run("negative_token", 0, 3, 5, -1, small, trap=True)
run("past_last_token", 0, 3, 5, 3, small, trap=True)
for name, word in (("positive_inf", 0x7F80), ("negative_inf", 0xFF80), ("nan", 0x7FC1)):
    run(name, 1, 3, 1, 0, struct.pack("<3H", 0, word, 0x3F80), trap=True)

print(
    json.dumps(
        {
            "schema_version": 1,
            "kind": "mirage-isolated-native-token-io-qualification",
            "model_index_sha256": expected_root,
            "probe_sha256": file_sha(probe),
            "script_sha256": file_sha(__file__),
            "embedding_source_sha256": file_sha(source_path),
            "torch_version": torch.__version__,
            "cuda_capability": [12, 1],
            "results": results,
            "m2_oracle": m2_evidence,
            "full_model": False,
            "complete_layer": False,
            "native_model_runtime": False,
            "launch_cuda_allocation_tracing": False,
            "device_memcheck": False,
        },
        indent=2,
        sort_keys=True,
    )
)
