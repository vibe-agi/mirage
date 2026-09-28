"""Read authenticated prior states for isolated OFFLINE upstream-call fixtures.

This is not a ModelRuntime input path and does not consume expected.bin. The
only admitted source is the unchanged original 52c/671 Worker archive. Current
post-states remain comparison-only; only prior complete caches may be restored.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from layer0_sequence_reference import extract as sequence

frozen = sequence.frozen
_HELPERS = {
    **sequence._HELPERS,
    "runtime/experiments/glm_moe_dsa/layer0_sequence_reference/extract.py":
        "0de317254d0c3552270ebb6ee6560619d09ec7fc20f1de8c9ff3d9552a08f578",
}


@dataclass(frozen=True)
class Tensor:
    role: str
    dtype: str
    shape: tuple[int, ...]
    source_tensor: str
    source_file_offset: int
    raw: bytes
    sha256: str

    def receipt(self):
        return {"role": self.role, "dtype": self.dtype, "shape": list(self.shape),
                "source_tensor": self.source_tensor,
                "source_file_offset": self.source_file_offset,
                "bytes": len(self.raw), "sha256": self.sha256}


@dataclass(frozen=True)
class Case:
    position: int
    token: int
    history_position: int
    cache_inputs: tuple[Tensor, ...]
    expected_states: tuple[Tensor, ...]
    expected_frame_sha256: str


@dataclass(frozen=True)
class HistoricalFixture:
    cases: tuple[Case, ...]
    # Immutable encoded identity; a caller may decode a private comparison copy.
    worker_profile_json: bytes
    source_receipt_sha256: str
    source_archive_sha256: str
    reader_sha256: str

    def receipt(self):
        return {
            "schema_version": 1, "kind": "offline-certified-layer0-history",
            "scope": "isolated upstream layer replay, not Mirage online input or continuous execution",
            "original_reference_rerun": False, "mirage_input_authorized": False,
            "history_restore_offline_only": True,
            "source_receipt_sha256": self.source_receipt_sha256,
            "source_archive_sha256": self.source_archive_sha256,
            "reader_sha256": self.reader_sha256, "helper_source_sha256": dict(_HELPERS),
            "cases": [{"position": c.position, "token": c.token,
                       "history_position": c.history_position,
                       "cache_inputs": [v.receipt() for v in c.cache_inputs],
                       "expected_states_comparison_only": [v.receipt() for v in c.expected_states],
                       "expected_frame_sha256": c.expected_frame_sha256}
                      for c in self.cases],
        }


@contextmanager
def historical_inputs(reference_dir):
    """Yield immutable cases, then reverify/close every FD before caller publishes.

    Regular-file validation happens at the shared opened-FD reader, not just a
    path precheck. No caller-owned descriptor can alter the retained extents.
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
                    raise ValueError("bounded historical reader source size differs")
                digest = frozen._sha(reader.read_exact(0, reader.identity.size, path.name))
            value = frozen._read(reader, path, maximum, digest)
            retained.append((reader, path, maximum, digest))
            return value

        for name, digest in _HELPERS.items():
            read(frozen._REPO / name, 1024**2, digest)
        script = read(Path(__file__), 1024**2)
        original = frozen._json(read(reference / "receipt.json", 8 * 1024**2,
                                     sequence.RECEIPT_SHA256))
        raw = read(reference / "first.safetensors", sequence.RAW_BYTES, sequence.RAW_SHA256)
        # Existing frozen extractor validates the entire archive and all 65
        # frames. This does not run a model or write/relabel its expected file.
        _, frames, _ = sequence._sequence(original, raw)

        def tensor(part, source):
            start, size = part["source_file_offset"], part["bytes"]
            value = source[start:start + size]
            frozen._same([len(value), frozen._sha(value)], [size, part["sha256"]],
                         "historical source extent/hash")
            return Tensor(part["role"], part["dtype"], tuple(part["shape"]),
                          part["source_tensor"], start, value, part["sha256"])

        cases = []
        for position in (1, 63, 64):
            before, after = frames[position - 1], frames[position]
            cases.append(Case(position, position + 42, position - 1,
                              tuple(tensor(p, raw) for p in before["states"][3:5]),
                              tuple(tensor(p, raw) for p in after["states"]), after["sha256"]))
        fixture = HistoricalFixture(
            tuple(cases),
            frozen.aot.canonical_json(original["implementation"]["worker_reference_profile"]),
            sequence.RECEIPT_SHA256, sequence.RAW_SHA256, frozen._sha(script))
        del raw, original, frames
        try:
            yield fixture
        finally:
            for reader, path, maximum, digest in retained:
                frozen._read(reader, path, maximum, digest)
