"""Derive a DeepSeek V4.1 dual-node deployment for new Owner Activations.

ClusterStore pins each Owner Activation file by SHA-256: rank 0 is the Head's
Model Activation (native_main argv[1]) and rank 1 the Worker's standalone
PackageRuntime Activation. A derived Activation (io-uring-direct, a resized
Arena, a device-copy ceiling) therefore needs a new deployment file, and both
hosts must hold byte-identical copies because its SHA-256 is carried in every
frame. Everything else (endpoints, GPU UUIDs, routed domains, connection, Peer
key SHA-256) is copied from a base deployment and checked against the same
schema as cluster_store.cpp Configuration. The Peer key is never opened.

Examples:
  python3 -B derive_deployment.py BASE.json OUT.json \\
    --head-activation HEAD/activation-uring.json \\
    --worker-activation-sha256 <64 lowercase hex>
  python3 -B derive_deployment.py --check OUT.json \\
    --head-activation HEAD/activation-uring.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from pathlib import Path

KIND = "deepseek-v41-dual-node-v1"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
REVISION = "dba1be0a40aa45a94ad051997016db3960a90277"
LAYERS = 40
OWNER_EXPERTS = 192
MAXIMUM_DEPLOYMENT_BYTES = 1024 * 1024
MAXIMUM_ACTIVATION_BYTES = 4 * 1024 * 1024
FIELDS = (
    "schema_version",
    "kind",
    "model_id",
    "revision",
    "connection",
    "key_sha256",
    "owners",
    "domains",
    "positions",
    "sessions",
    "timeout_ms",
)
OWNER_FIELDS = (
    "rank",
    "ip",
    "port",
    "activation_sha256",
    "gpu_uuid_hex",
    "expert_begin",
    "expert_count",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError("DeepSeek deployment: " + message)


def _read_regular(path: Path, limit: int, label: str) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        status = os.fstat(descriptor)
        require(stat.S_ISREG(status.st_mode), f"{label} is not a regular file")
        require(0 < status.st_size <= limit, f"{label} size is outside (0, {limit}]")
        chunks, remaining = [], status.st_size
        while remaining:
            chunk = os.read(descriptor, remaining)
            require(bool(chunk), f"{label} changed while reading")
            chunks.append(chunk)
            remaining -= len(chunk)
        require(not os.read(descriptor, 1), f"{label} changed while reading")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _strict_json(payload: bytes) -> dict:
    def pairs(items: list[tuple[str, object]]) -> dict:
        result: dict = {}
        for name, value in items:
            require(name not in result, f"duplicate JSON field {name}")
            result[name] = value
        return result

    def constant(value: str) -> object:
        raise ValueError(f"DeepSeek deployment: non-finite JSON number {value}")

    value = json.loads(payload, object_pairs_hook=pairs, parse_constant=constant)
    require(isinstance(value, dict), "root must be an object")
    return value


def _digest(value: object, label: str) -> str:
    require(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
        and value != "0" * 64,
        f"{label} must be a nonzero 64-character lowercase hex digest",
    )
    return value


def _integer(value: object, low: int, high: int, label: str) -> int:
    require(
        type(value) is int and low <= value <= high,
        f"{label} must be an integer in [{low}, {high}]",
    )
    return value


def _exact(value: object, names: tuple[str, ...], label: str) -> dict:
    require(
        isinstance(value, dict)
        and set(value) == set(names)
        and len(value) == len(names),
        f"{label} fields differ",
    )
    return value


def validate(value: dict) -> dict:
    """The cluster_store.cpp Configuration rules; returns the same object."""
    _exact(value, FIELDS, "deployment")
    _integer(value["schema_version"], 1, 1, "schema_version")
    require(
        value["kind"] == KIND
        and value["model_id"] == MODEL
        and value["revision"] == REVISION,
        "model identity differs",
    )
    _digest(value["connection"], "connection")
    _digest(value["key_sha256"], "key_sha256")
    _integer(value["positions"], 1, 1_048_576, "positions")
    _integer(value["sessions"], 1, 1, "sessions")
    _integer(value["timeout_ms"], 1_000, 600_000, "timeout_ms")
    owners = value["owners"]
    require(
        isinstance(owners, list) and len(owners) == 2, "exactly two Owners are required"
    )
    for rank, owner in enumerate(owners):
        _exact(owner, OWNER_FIELDS, f"owner {rank}")
        _integer(owner["rank"], rank, rank, f"owner {rank} rank")
        if rank == 0:
            _integer(owner["port"], 0, 0, "Head port")
        else:
            _integer(owner["port"], 1024, 65535, "Worker port")
        _digest(owner["activation_sha256"], f"owner {rank} activation_sha256")
        uuid = owner["gpu_uuid_hex"]
        require(
            isinstance(uuid, str)
            and len(uuid) == 32
            and all(character in "0123456789abcdef" for character in uuid),
            f"owner {rank} GPU UUID must be 32 lowercase hex characters",
        )
        require(
            isinstance(owner["ip"], str) and owner["ip"] != "",
            f"owner {rank} ip is empty",
        )
        _integer(
            owner["expert_begin"],
            rank * OWNER_EXPERTS,
            rank * OWNER_EXPERTS,
            "expert_begin",
        )
        _integer(owner["expert_count"], OWNER_EXPERTS, OWNER_EXPERTS, "expert_count")
    require(
        owners[0]["ip"] != owners[1]["ip"]
        and owners[0]["gpu_uuid_hex"] != owners[1]["gpu_uuid_hex"],
        "Owners duplicate an endpoint or GPU",
    )
    domains = value["domains"]
    require(
        isinstance(domains, list) and len(domains) == LAYERS,
        f"{LAYERS} routed domains are required",
    )
    nodes = set()
    for index, domain in enumerate(domains):
        _exact(domain, ("layer", "node"), f"domain {index}")
        _integer(domain["layer"], index, index, f"domain {index} layer")
        node = _integer(domain["node"], 0, 2**32 - 1, f"domain {index} node")
        require(node not in nodes, "routed domain nodes must be unique")
        nodes.add(node)
    return value


def load(path: Path) -> tuple[bytes, dict]:
    payload = _read_regular(path, MAXIMUM_DEPLOYMENT_BYTES, "deployment")
    return payload, validate(_strict_json(payload))


def activation_sha256(path: Path) -> str:
    """SHA-256 of the exact Activation bytes ClusterStore admits (<= 4 MiB)."""
    return hashlib.sha256(
        _read_regular(path, MAXIMUM_ACTIVATION_BYTES, "Activation")
    ).hexdigest()


def derive(base: Path, output: Path, head_sha256: str, worker_sha256: str) -> dict:
    base_payload, value = load(base)
    previous = [owner["activation_sha256"] for owner in value["owners"]]
    value["owners"][0]["activation_sha256"] = _digest(
        head_sha256, "Head activation SHA-256"
    )
    value["owners"][1]["activation_sha256"] = _digest(
        worker_sha256, "Worker activation SHA-256"
    )
    payload = (json.dumps(validate(value), indent=2) + "\n").encode()
    require(len(payload) <= MAXIMUM_DEPLOYMENT_BYTES, "derived deployment is too large")
    descriptor = os.open(
        output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o644
    )
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            require(written > 0, f"short write: {output}")
            view = view[written:]
        os.fsync(descriptor)
    except BaseException:
        os.close(descriptor)
        os.unlink(output)
        raise
    os.close(descriptor)
    return {
        "kind": "deepseek-v41-deployment-derivation-v1",
        "base": str(base),
        "base_sha256": hashlib.sha256(base_payload).hexdigest(),
        "output": str(output),
        "deployment_sha256": hashlib.sha256(payload).hexdigest(),
        "owners": [
            {
                "rank": rank,
                "activation_sha256": owner["activation_sha256"],
                "previous": previous[rank],
            }
            for rank, owner in enumerate(value["owners"])
        ],
        "peer_key_opened": False,
        "note": "copy this exact file to both hosts; each side checks its own Activation SHA-256",
    }


def check(path: Path, activations: dict[int, Path]) -> dict:
    payload, value = load(path)
    matches = {}
    for rank, activation in activations.items():
        actual = activation_sha256(activation)
        matches[rank] = actual == value["owners"][rank]["activation_sha256"]
        require(
            matches[rank],
            f"owner {rank} Activation SHA-256 differs: {activation} is {actual}",
        )
    return {
        "deployment": str(path),
        "deployment_sha256": hashlib.sha256(payload).hexdigest(),
        "owners": [
            {"rank": rank, "activation_sha256": owner["activation_sha256"]}
            for rank, owner in enumerate(value["owners"])
        ],
        "activation_matches": {str(rank): match for rank, match in matches.items()},
        "peer_key_opened": False,
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("base", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--check", type=Path, metavar="DEPLOYMENT")
    head = parser.add_mutually_exclusive_group()
    head.add_argument("--head-activation", type=Path)
    head.add_argument("--head-activation-sha256")
    worker = parser.add_mutually_exclusive_group()
    worker.add_argument("--worker-activation", type=Path)
    worker.add_argument("--worker-activation-sha256")
    args = parser.parse_args(argv)
    if args.check is not None:
        require(
            args.base is None and args.output is None, "--check takes no BASE/OUTPUT"
        )
        require(
            args.head_activation_sha256 is None
            and args.worker_activation_sha256 is None,
            "--check compares Activation files, not digests",
        )
        activations = {}
        if args.head_activation is not None:
            activations[0] = args.head_activation
        if args.worker_activation is not None:
            activations[1] = args.worker_activation
        return check(args.check, activations)
    require(
        args.base is not None and args.output is not None,
        "BASE and OUTPUT are required",
    )
    require(
        (args.head_activation is None) != (args.head_activation_sha256 is None)
        and (args.worker_activation is None) != (args.worker_activation_sha256 is None),
        "one Head and one Worker Activation (file or SHA-256) are required",
    )
    head_sha = args.head_activation_sha256 or activation_sha256(args.head_activation)
    worker_sha = args.worker_activation_sha256 or activation_sha256(
        args.worker_activation
    )
    return derive(args.base, args.output, head_sha, worker_sha)


if __name__ == "__main__":
    try:
        print(json.dumps(main(), indent=2, sort_keys=True))
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
