"""Select original layer3 inputs for isolated OFFLINE shared-indexer replay.

This is neither a Mirage ModelRuntime input path nor proof of live layer2→3
producer pointer/lifetime continuity. Current post-states are comparison-only.
The public reader admits only the unchanged original 52c/671 Worker archive;
the private selector is not an authentication or numerical qualification API.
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
_POSITIONS = (0, 1, 63, 64)
_CACHE = "model.layers.3.self_attn.attn"
_CACHE_SHAPE = (2, 64, 656)
_CACHE_BYTES = 83968
_GEOMETRY = {
    "backend": "FLASHINFER_MLA_SPARSE_SM120",
    "cache_dtype_str": "fp8_ds_mla",
    "dtype": "torch.uint8",
    "kernel_block_size": 64,
    "logical_pages": 2,
    "max_positions": 128,
    "page_size_bytes": 41984,
    "physical_blocks_per_logical_page": 1,
    "shape": list(_CACHE_SHAPE),
    "storage_block_size": 64,
}
_NORMS = [
    {
        "actual_provider": "vllm_c",
        "batch_invariant": False,
        "op": "fused_add_rms_norm",
        "pinned_implementation": True,
    }
] * 2


@dataclass(frozen=True)
class SharedCase:
    position: int
    token: int
    current_inputs: tuple[Tensor, ...]
    # Evidence of byte provenance, not a live producer buffer passed to Mirage.
    producer_carry: tuple[Tensor, ...]
    inherited_topk: Tensor
    prior_cache: Tensor | None
    expected_states: tuple[Tensor, ...]

    @property
    def history_position(self):
        return self.position - 1 if self.position else None

    @property
    def original_reset_zero(self):
        return self.position == 0

    def receipt(self):
        return {
            "position": self.position,
            "token": self.token,
            "history_position": self.history_position,
            "current_inputs": [value.receipt() for value in self.current_inputs],
            "same_token_layer2_carry": [
                value.receipt() for value in self.producer_carry
            ],
            "same_token_carry_byte_exact": True,
            "inherited_layer2_topk": self.inherited_topk.receipt(),
            "prior_cache": self.prior_cache.receipt() if self.prior_cache else None,
            "reset": {
                "kind": "original-allocation-zero",
                "dtype": "U8",
                "shape": list(_CACHE_SHAPE),
                "bytes": _CACHE_BYTES,
                "basis": "original fixture reset_count/reset_replay_bitwise_equal/cache_layouts",
            }
            if self.original_reset_zero
            else None,
            "expected_states_comparison_only": [
                value.receipt() for value in self.expected_states
            ],
        }


@dataclass(frozen=True)
class SharedHistoricalFixture:
    cases: tuple[SharedCase, ...]
    worker_profile_json: bytes
    original_provenance_json: bytes
    source_receipt_sha256: str
    source_archive_sha256: str
    reader_sha256: str

    def receipt(self):
        """Return a detached report; publishing must wait for context exit."""
        return {
            "schema_version": 1,
            "kind": "offline-certified-layer3-shared-indexer-history",
            "scope": "isolated original upstream layer replay, not Mirage online or continuous execution",
            "original_reference_rerun": False,
            "mirage_input_authorized": False,
            "live_producer_lifetime_proven": False,
            "native_cuda_parity_proven": False,
            "history_restore_offline_only": True,
            "source_receipt_sha256": self.source_receipt_sha256,
            "source_archive_sha256": self.source_archive_sha256,
            "reader_sha256": self.reader_sha256,
            "helper_source_sha256": dict(_HELPERS),
            "worker_profile_sha256": frozen._sha(self.worker_profile_json),
            "original_provenance": frozen._json(self.original_provenance_json),
            "cases": [case.receipt() for case in self.cases],
        }


@contextmanager
def shared_historical_inputs(reference_dir):
    """Admit the full frozen archive, yield immutable cases, then reverify FDs.

    Uses the existing opened-FD regular-file reader and complete 3,185-extent
    source validator. Never reads expected.bin, loads a model, or rewrites the
    original receipt. Successful context exit is required before publication.
    Original source/profile identities remain unchanged provenance. This selector
    copies no upstream implementation or license material.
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
                    raise ValueError("shared historical reader source size differs")
                digest = frozen._sha(
                    reader.read_exact(0, reader.identity.size, path.name)
                )
            raw = frozen._read(reader, path, maximum, digest)
            retained.append((reader, path, maximum, digest))
            return raw

        for name, digest in _HELPERS:
            read(frozen._REPO / name, 1024**2, digest)
        script = read(Path(__file__), 1024**2)
        original = frozen._json(
            read(reference / "receipt.json", 8 * 1024**2, frozen.RECEIPT_SHA256)
        )
        raw = read(reference / "first.safetensors", frozen.RAW_BYTES, frozen.RAW_SHA256)
        # This authenticated whole-archive admission precedes the private small
        # selector. Reuse the existing validator; do not reinterpret a derivative
        # layer0 receipt or permit partial archives with plausible selected bytes.
        frozen._routes(original, raw)
        cases = _select_shared_cases(original, raw)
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
        provenance["original_layer3_cache_geometry"] = original["fixture"][
            "cache_layouts"
        ][_CACHE]
        fixture = SharedHistoricalFixture(
            cases,
            frozen.aot.canonical_json(
                original["implementation"]["worker_reference_profile"]
            ),
            frozen.aot.canonical_json(provenance),
            frozen.RECEIPT_SHA256,
            frozen.RAW_SHA256,
            frozen._sha(script),
        )
        del original, raw, provenance
        try:
            yield fixture
        finally:
            for reader, path, maximum, digest in retained:
                frozen._read(reader, path, maximum, digest)


def _select_shared_cases(receipt, raw):
    """UNAUTHENTICATED selection seam; production must admit the archive first.

    No tensor is fabricated. In particular, p0 returns prior_cache=None and an
    explicit original-reset flag, not invented source bytes/offsets/checksums.
    This small pure seam is independently testable with literal byte fixtures.
    """
    try:
        return _selected_cases(receipt, raw)
    except (KeyError, IndexError, TypeError, struct.error) as error:
        raise ValueError("malformed shared-indexer source selection") from error


def _selected_cases(receipt, raw):
    if type(receipt) is not dict or type(raw) is not bytes or len(raw) < 8:
        raise ValueError(
            "selection requires a receipt object and immutable archive bytes"
        )
    header_bytes = struct.unpack_from("<Q", raw)[0]
    base = 8 + header_bytes
    if not 0 < header_bytes <= 8 * 1024**2 or base >= len(raw):
        raise ValueError("invalid shared-indexer source header extent")
    header = frozen._json(raw[8:base])
    if type(header) is not dict:
        raise ValueError("source header must be an object")
    fixture = receipt["fixture"]
    frozen._same(
        [
            fixture[name]
            for name in (
                "token_ids",
                "max_positions",
                "block_size",
                "reset_count",
                "reset_replay_bitwise_equal",
                "indexer_source_layers",
            )
        ],
        [list(range(42, 107)), 128, 64, 1, True, [0, 1, 2, 2, 2, 2, 6]],
        "original shared-indexer sequence/reset contract",
    )
    layouts = fixture["cache_layouts"]
    frozen._same(layouts[_CACHE], _GEOMETRY, "original layer3 physical cache geometry")
    if "model.layers.3.self_attn.indexer.k_cache" in layouts:
        raise ValueError("shared layer3 must not own an indexer cache")
    for gate in (
        "completed_cache_tiles_preserved",
        "shared_indexer_preserves_producer_order",
    ):
        frozen._same(receipt["fixed_gate"][gate], True, "original gate " + gate)
    first = fixture["first"]
    if type(first) is not list or len(first) != 65:
        raise ValueError("original first-pass position count differs")
    selected = {}

    def layer(position, layer_id):
        step = first[position]
        if type(step["layers"]) is not list:
            raise ValueError("source prefix layers must be an array")
        frozen._same(
            [step["position"], step["token_id"], len(step["layers"])],
            [position, position + 42, 7],
            "selected source position/token/prefix",
        )
        row = step["layers"][layer_id]
        frozen._same(
            [
                row[name]
                for name in (
                    "layer_id",
                    "is_moe",
                    "input_residual_is_none",
                    "indexer_source_layer",
                    "norm_dispatch",
                )
            ],
            [layer_id, layer_id == 3, False, 2, _NORMS],
            "selected source layer contract",
        )
        roles = [
            "hidden",
            "residual",
            "input_hidden",
            "input_residual",
            "topk",
            f"model.layers.{layer_id}.self_attn.attn",
        ]
        roles.append(
            "route_ids" if layer_id == 3 else "model.layers.2.self_attn.indexer.k_cache"
        )
        frozen._same(
            sorted(row["tensors"]), sorted(roles), "selected source layer roles"
        )
        return row["tensors"]

    def tensor(position, layer_id, role, dtype, shape, size):
        name = f"position.{position}.layer.{layer_id}.{role}"
        expected, entry = layer(position, layer_id)[role], header[name]
        if type(expected["shape"]) is not list or type(entry["shape"]) is not list:
            raise ValueError("selected tensor shapes must be original arrays")
        frozen._same(
            sorted(entry), ["data_offsets", "dtype", "shape"], "selected tensor fields"
        )
        torch_dtype = {
            "BF16": "torch.bfloat16",
            "I32": "torch.int32",
            "U8": "torch.uint8",
        }[dtype]
        frozen._same(
            [
                entry["dtype"],
                entry["shape"],
                expected["dtype"],
                expected["shape"],
                expected["finite"],
            ],
            [dtype, list(shape), torch_dtype, list(shape), True],
            "selected tensor metadata " + name,
        )
        offsets = entry["data_offsets"]
        if type(offsets) is not list or len(offsets) != 2:
            raise ValueError("invalid selected source offset pair")
        start, end = [
            frozen._integer(value, "selected source offset") for value in offsets
        ]
        if not 0 <= start < end <= len(raw) - base or end - start != size:
            raise ValueError("selected source extent outside archive: " + name)
        value = raw[base + start : base + end]
        digest = frozen._sha(value)
        frozen._same(digest, expected["sha256"], "selected source tensor SHA " + name)
        if dtype == "BF16" and any(
            (value[i] | value[i + 1] << 8) & 0x7F80 == 0x7F80 for i in range(0, size, 2)
        ):
            raise ValueError("nonfinite selected BF16 source: " + name)
        result = Tensor(role, dtype, tuple(shape), name, base + start, value, digest)
        selected[name] = result
        return result

    def topk(position, layer_id):
        result = tensor(position, layer_id, "topk", "I32", (2048,), 8192)
        ids = struct.unpack("<2048i", result.raw)
        if sorted(ids[: position + 1]) != list(range(position + 1)) or any(
            value != -1 for value in ids[position + 1 :]
        ):
            raise ValueError("original source TopK is not the complete causal row")
        return result

    def cache(position):
        result = tensor(position, 3, _CACHE, "U8", _CACHE_SHAPE, _CACHE_BYTES)
        if not any(result.raw) or any(result.raw[(position // 64 + 1) * 41984 :]):
            raise ValueError(
                "source cache is empty or unwritten future page is not zero"
            )
        return result

    cases = []
    for p in _POSITIONS:
        current = tuple(
            tensor(p, 3, role, "BF16", (1, 6144), 12288)
            for role in ("input_hidden", "input_residual")
        )
        carry = tuple(
            tensor(p, 2, role, "BF16", (1, 6144), 12288)
            for role in ("hidden", "residual")
        )
        if any(a.raw != b.raw for a, b in zip(current, carry)):
            raise ValueError(
                "layer3 inputs differ from same-token layer2 hidden/residual"
            )
        inherited, preserved = topk(p, 2), topk(p, 3)
        if inherited.raw != preserved.raw:
            raise ValueError(
                "shared layer3 changed the original layer2 TopK byte order"
            )
        before, after = cache(p - 1) if p else None, cache(p)
        if p == 64 and before.raw[:41984] != after.raw[:41984]:
            raise ValueError("shared layer3 rewrote a completed cache page")
        routes = tensor(p, 3, "route_ids", "I32", (1, 8), 32)
        ids = struct.unpack("<8i", routes.raw)
        if len(set(ids)) != 8 or any(not 0 <= value < 256 for value in ids):
            raise ValueError("selected Expert route IDs are invalid")
        outputs = tuple(
            tensor(p, 3, role, "BF16", (1, 6144), 12288)
            for role in ("hidden", "residual")
        ) + (after, preserved, routes)
        cases.append(SharedCase(p, p + 42, current, carry, inherited, before, outputs))
    # Repeated reads of the same original tensor (p0/p63 post-state as history)
    # are intentional; distinct tensor keys must never alias physical extents.
    previous_end = 0
    for value in sorted(selected.values(), key=lambda part: part.source_file_offset):
        if value.source_file_offset < previous_end:
            raise ValueError("selected source tensor extents overlap")
        previous_end = value.source_file_offset + len(value.raw)
    return tuple(cases)
