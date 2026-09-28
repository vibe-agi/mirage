"""Expected-only original prefix0..3 observations, never native execution inputs.

This bounded offline reader neither runs a model nor produces a native wire.
Original token IDs describe supplied tokens, not autonomous generation.
"""

from __future__ import annotations

import struct
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from nonzero_intermediates import history
from nonzero_intermediates.history import Tensor, frozen

_HELPERS = tuple(
    sorted(
        {
            **history._HELPERS,
            "runtime/experiments/glm_moe_dsa/nonzero_intermediates/history.py": "d3b63aebd0f8fc6d506dc4bc49344f06ce419c5019f375b8e5bfd7ed40253843",
        }.items()
    )
)
_PROFILE_SHA256 = "03c6eb9fe2ff6cb508fcdc54c6f5845bc7afac3b67d14c1fadd4309a82c080cc"
_MISSING = (
    "route_weights",
    "shared_expert_output",
    "routed_expert_output",
    "model.final_norm",
    "logits",
    "greedy",
)


@dataclass(frozen=True)
class LayerExpected:
    layer_id: int
    indexer_source_layer: int
    expected_inputs: tuple[Tensor, ...]
    expected_states: tuple[Tensor, ...]

    def receipt(self):
        return {
            "layer_id": self.layer_id,
            "indexer_source_layer": self.indexer_source_layer,
            "expected_inputs": [v.receipt() for v in self.expected_inputs],
            "expected_states": [v.receipt() for v in self.expected_states],
        }


@dataclass(frozen=True)
class PositionExpected:
    position: int
    token: int
    layers: tuple[LayerExpected, ...]

    def receipt(self):
        return {
            "position": self.position,
            "supplied_token_id": self.token,
            "layers": [layer.receipt() for layer in self.layers],
        }


@dataclass(frozen=True)
class PrefixExpected:
    positions: tuple[PositionExpected, ...]
    worker_profile_json: bytes
    original_provenance_json: bytes
    source_receipt_sha256: str
    source_archive_sha256: str
    reader_sha256: str

    def receipt(self):
        """Detached metadata. Publish only after successful reader context exit."""
        return {
            "schema_version": 1,
            "kind": "offline-certified-prefix0..3-expected-observations",
            "scope": "original supplied-token positions0..64; all Tensor bytes are comparison-only",
            "expected_only": True,
            "native_input_authorized": False,
            "reference_rerun": False,
            "native_execution_performed": False,
            "complete_C4": False,
            "live_producer_lifetime_proven": False,
            "missing_scope": list(_MISSING),
            "source_receipt_sha256": self.source_receipt_sha256,
            "source_archive_sha256": self.source_archive_sha256,
            "reader_sha256": self.reader_sha256,
            "helper_source_sha256": dict(_HELPERS),
            "worker_profile_sha256": frozen._sha(self.worker_profile_json),
            "original_provenance": frozen._json(self.original_provenance_json),
            "positions": [position.receipt() for position in self.positions],
        }


@contextmanager
def prefix_reference(reference_dir):
    """Retain verified regular FDs, extract only expected data, then reverify.

    The complete original archive/profile must be admitted before selection.
    No intermediate Tensor (including input_hidden or caches) may be uploaded to
    the native prefix harness. Tokens are supplied-token metadata only. This
    function writes no artifacts and does not reinterpret Mirage outputs.
    """
    reference = frozen._path(reference_dir)
    with ExitStack() as stack:
        retained = []

        def read(path, maximum, digest=None):
            path = frozen._path(path)
            reader = frozen.BufferedPreadReader(path)
            stack.callback(reader.close)
            if digest is None:
                if not 0 < reader.identity.size <= maximum:
                    raise ValueError("bounded prefix reader source size differs")
                digest = frozen._sha(
                    reader.read_exact(0, reader.identity.size, path.name)
                )
            value = frozen._read(reader, path, maximum, digest)
            retained.append((reader, path, maximum, digest))
            return value

        for name, digest in _HELPERS:
            read(frozen._REPO / name, 1024**2, digest)
        script = read(Path(__file__), 1024**2)
        original = frozen._json(
            read(reference / "receipt.json", 8 * 1024**2, frozen.RECEIPT_SHA256)
        )
        raw = read(reference / "first.safetensors", frozen.RAW_BYTES, frozen.RAW_SHA256)
        # Reuse complete 3,185-extent admission; do not trust selected fragments.
        frozen._routes(original, raw)
        profile = frozen.aot.canonical_json(
            original["implementation"]["worker_reference_profile"]
        )
        frozen._same(frozen._sha(profile), _PROFILE_SHA256, "frozen arithmetic profile")
        positions = tuple(_select_position(original, raw, p) for p in range(65))
        provenance = {
            name: original[name]
            for name in (
                "schema_version",
                "kind",
                "status",
                "scope",
                "target",
                "implementation",
                "fixed_gate",
                "artifacts",
            )
        }
        provenance["original_prefix_cache_layouts"] = {
            name: geometry
            for name, geometry in original["fixture"]["cache_layouts"].items()
            if name.startswith(tuple(f"model.layers.{layer}." for layer in range(4)))
        }
        result = PrefixExpected(
            positions,
            profile,
            frozen.aot.canonical_json(provenance),
            frozen.RECEIPT_SHA256,
            frozen.RAW_SHA256,
            frozen._sha(script),
        )
        del raw, original, provenance
        try:
            yield result
        finally:
            for reader, path, maximum, digest in retained:
                frozen._read(reader, path, maximum, digest)


def _select_position(receipt, raw, position):
    """Private UNAUTHENTICATED pure selector; not a certified-reference reader."""
    try:
        return _selected_position(receipt, raw, position)
    except (KeyError, IndexError, TypeError, struct.error) as error:
        raise ValueError("malformed original prefix observation") from error


def _selected_position(receipt, raw, position):
    if type(receipt) is not dict or type(raw) is not bytes or len(raw) < 8:
        raise ValueError(
            "selection requires original metadata and immutable archive bytes"
        )
    if type(position) is not int or not 0 <= position < 65:
        raise ValueError("position must be an original supplied position 0..64")
    header_bytes = struct.unpack_from("<Q", raw)[0]
    base = 8 + header_bytes
    if not 0 < header_bytes <= 8 * 1024**2 or base >= len(raw):
        raise ValueError("invalid original archive header extent")
    header = frozen._json(raw[8:base])
    if type(header) is not dict:
        raise ValueError("original archive header must be an object")
    first = receipt["fixture"]["first"]
    if type(first) is not list or len(first) != 65:
        raise ValueError("original supplied sequence must contain 65 positions")
    step = first[position]
    frozen._same(
        [step["position"], step["token_id"]],
        [position, position + 42],
        "original supplied position/token",
    )
    if type(step["layers"]) is not list or len(step["layers"]) != 7:
        raise ValueError("original seven-layer prefix differs")
    layers = []
    for layer_id in range(4):
        layer = step["layers"][layer_id]
        frozen._same(
            [
                layer["layer_id"],
                layer["is_moe"],
                layer["indexer_source_layer"],
                layer["input_residual_is_none"],
            ],
            [layer_id, layer_id == 3, min(layer_id, 2), layer_id == 0],
            "original prefix layer contract",
        )
        specs = {
            role: ("BF16", (1, 6144), 12288)
            for role in ("input_hidden", "input_residual", "hidden", "residual")
        }
        specs.update(
            {
                f"model.layers.{layer_id}.self_attn.attn": ("U8", (2, 64, 656), 83968),
                f"model.layers.{layer_id}.self_attn.indexer.k_cache": (
                    "U8",
                    (2, 64, 132),
                    16896,
                ),
                "topk": ("I32", (2048,), 8192),
                "route_ids": ("I32", (1, 8), 32),
            }
        )

        def tensor(role, *, layer_id=layer_id, layer=layer, specs=specs):
            key = f"position.{position}.layer.{layer_id}.{role}"
            entry, metadata = header[key], layer["tensors"][role]
            dtype, shape, size = specs[role]
            frozen._same(
                sorted(entry), ["data_offsets", "dtype", "shape"], "tensor fields"
            )
            if type(entry["shape"]) is not list or type(metadata["shape"]) is not list:
                raise ValueError("tensor shapes must be original arrays")
            torch_dtype = {
                "BF16": "torch.bfloat16",
                "I32": "torch.int32",
                "U8": "torch.uint8",
            }[dtype]
            frozen._same(
                [
                    entry["dtype"],
                    entry["shape"],
                    metadata["dtype"],
                    metadata["shape"],
                    metadata["finite"],
                ],
                [dtype, list(shape), torch_dtype, list(shape), True],
                "tensor metadata",
            )
            offsets = entry["data_offsets"]
            if type(offsets) is not list or len(offsets) != 2:
                raise ValueError("tensor requires an original offset pair")
            start, end = (frozen._integer(v, "tensor offset") for v in offsets)
            if not 0 <= start < end <= len(raw) - base or end - start != size:
                raise ValueError("tensor extent differs: " + key)
            value = raw[base + start : base + end]
            digest = frozen._sha(value)
            frozen._same(digest, metadata["sha256"], "tensor hash " + key)
            if dtype == "BF16" and any(
                word & 0x7F80 == 0x7F80 for (word,) in struct.iter_unpack("<H", value)
            ):
                raise ValueError("nonfinite original BF16 tensor: " + key)
            if role == "topk":
                ids = struct.unpack("<2048i", value)
                if sorted(ids[: position + 1]) != list(range(position + 1)) or any(
                    expert != -1 for expert in ids[position + 1 :]
                ):
                    raise ValueError(
                        "original TopK is not a complete causal row: " + key
                    )
            if role == "route_ids":
                ids = struct.unpack("<8i", value)
                if len(set(ids)) != 8 or any(not 0 <= expert < 256 for expert in ids):
                    raise ValueError("original route IDs are invalid")
            return Tensor(role, dtype, shape, key, base + start, value, digest)

        inputs = ("input_hidden",) + (("input_residual",) if layer_id else ())
        states = ("hidden", "residual", f"model.layers.{layer_id}.self_attn.attn")
        if layer_id < 3:
            states += (f"model.layers.{layer_id}.self_attn.indexer.k_cache",)
        states += ("topk",)
        if layer_id == 3:
            states += ("route_ids",)
        frozen._same(
            sorted(layer["tensors"]),
            sorted(inputs + states),
            "exact original prefix tensor roles",
        )
        layers.append(
            LayerExpected(
                layer_id,
                layer["indexer_source_layer"],
                tuple(tensor(role) for role in inputs),
                tuple(tensor(role) for role in states),
            )
        )
        if layer_id and tuple(t.raw for t in layers[-1].expected_inputs) != tuple(
            t.raw for t in layers[-2].expected_states[:2]
        ):
            raise ValueError("original same-token hidden/residual carry differs")
        if (
            layer_id == 3
            and layers[-1].expected_states[-2].raw != layers[-2].expected_states[-1].raw
        ):
            raise ValueError("shared layer3 changed original layer2 TopK order")
    end = 0
    for tensor in sorted(
        (
            t
            for layer in layers
            for t in (*layer.expected_inputs, *layer.expected_states)
        ),
        key=lambda t: t.source_file_offset,
    ):
        if tensor.source_file_offset < end:
            raise ValueError("selected original tensor extents overlap")
        end = tensor.source_file_offset + len(tensor.raw)
    return PositionExpected(position, step["token_id"], tuple(layers))
