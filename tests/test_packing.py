from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from test_inspection import write_model

from mirage import packing
from mirage.errors import MirageError
from mirage.inspection import inspect_model
from mirage.model import ExpertKey
from mirage.ownership import plan_expert_ownership
from mirage.packing import pack_owner
from mirage.physical import (
    MaterializationRange,
    PhysicalManifest,
    build_physical_manifest,
)


@contextmanager
def interrupt_source_read(source: Path, read_number: int):
    """Interrupt external reads while keeping the pack writer and digest real."""
    original_open = Path.open
    reads = 0

    @contextmanager
    def source_stream(stream):
        nonlocal reads
        with stream:
            reader = Mock(wraps=stream)

            def read(size):
                nonlocal reads
                reads += 1
                if reads == read_number:
                    raise OSError("injected source read interruption")
                return stream.read(size)

            reader.read.side_effect = read
            yield reader

    def open_path(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        if path == source and args == ("rb",):
            return source_stream(stream)
        return stream

    with patch.object(Path, "open", new=open_path):
        yield


class PackingTest(unittest.TestCase):
    def _split_manifest(self, model: Path) -> PhysicalManifest:
        write_model(model)
        inspection = inspect_model(model, hash_router=False)
        ownership = plan_expert_ownership(inspection, ("a",))
        manifest = build_physical_manifest(inspection, ownership)
        records = sorted(
            (tensor for expert in manifest.experts for tensor in expert.tensors),
            key=lambda item: item.offset,
        )
        return replace(
            manifest,
            ranges=tuple(
                MaterializationRange(
                    owner="a",
                    shard=item.shard,
                    offset=item.offset,
                    length=item.storage_bytes,
                    tensor_count=1,
                )
                for item in records
            ),
        )

    def _interrupt_pack(self, manifest, model, output, *, read_number=2):
        with (
            interrupt_source_read(model / manifest.ranges[0].shard, read_number),
            self.assertRaisesRegex(OSError, "injected source read"),
        ):
            pack_owner(manifest, model, "a", output, alignment=8, checkpoint_ranges=1)

    def _assert_unpublished(self, output):
        self.assertFalse((output / "index.json").exists())
        self.assertFalse((output / "experts.pack").exists())
        self.assertTrue((output / "experts.pack.partial").is_file())
        self.assertTrue((output / "receipt.json").is_file())

    def test_can_pack_a_verified_expert_subset_from_portable_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            output = root / "packed-subset"
            write_model(model)
            inspection = inspect_model(model, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a",))
            manifest = build_physical_manifest(inspection, ownership)
            result = pack_owner(
                manifest,
                model,
                "a",
                output,
                experts=(ExpertKey(3, 1),),
            )
            index = json.loads((output / "index.json").read_text())
        self.assertEqual(result.data_bytes, 2)
        self.assertEqual(len(result.tensors), 1)
        self.assertEqual(index["tensors"][0]["expert_id"], 1)

    def test_rejects_an_unavailable_expert_subset(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            write_model(model)
            inspection = inspect_model(model, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a",))
            manifest = build_physical_manifest(inspection, ownership)
            with self.assertRaisesRegex(MirageError, "unavailable"):
                pack_owner(
                    manifest,
                    model,
                    "a",
                    root / "packed-subset",
                    experts=(ExpertKey(3, 99),),
                )

    def test_writes_aligned_pack_and_relocated_tensor_index(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            output = root / "packed-a"
            write_model(model)
            inspection = inspect_model(model, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a", "b"))
            manifest = build_physical_manifest(inspection, ownership)
            result = pack_owner(manifest, model, "a", output, alignment=8)
            index = json.loads((output / "index.json").read_text())
            payload = (output / "experts.pack").read_bytes()
        self.assertEqual(result.data_bytes, 2)
        self.assertEqual(result.pack_bytes, 2)
        self.assertEqual(len(result.tensors), 1)
        self.assertEqual(payload, b"ex")
        self.assertEqual(index["pack_sha256"], result.pack_sha256)
        self.assertEqual(index["tensors"][0]["pack_offset"], 0)

    def test_refuses_to_overwrite_existing_pack(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            output = root / "packed-a"
            write_model(model)
            inspection = inspect_model(model, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a", "b"))
            manifest = build_physical_manifest(inspection, ownership)
            pack_owner(manifest, model, "a", output)
            with self.assertRaisesRegex(MirageError, "already exists"):
                pack_owner(manifest, model, "a", output)

    def test_aligns_separate_ranges_and_relocates_each_tensor(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            write_model(model)
            inspection = inspect_model(model, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a",))
            manifest = build_physical_manifest(inspection, ownership)
            records = sorted(
                (tensor for expert in manifest.experts for tensor in expert.tensors),
                key=lambda item: item.offset,
            )
            split_manifest = replace(
                manifest,
                ranges=tuple(
                    MaterializationRange(
                        owner="a",
                        shard=item.shard,
                        offset=item.offset,
                        length=item.storage_bytes,
                        tensor_count=1,
                    )
                    for item in records
                ),
            )
            result = pack_owner(
                split_manifest,
                model,
                "a",
                root / "packed",
                alignment=8,
            )
            payload = (root / "packed/experts.pack").read_bytes()
        self.assertEqual(result.data_bytes, 4)
        self.assertEqual(result.padding_bytes, 6)
        self.assertEqual(result.pack_bytes, 10)
        self.assertEqual([item.pack_offset for item in result.tensors], [0, 8])
        self.assertEqual(payload, b"ex" + bytes(6) + b"ex")

    def test_rejects_non_power_of_two_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            write_model(model)
            inspection = inspect_model(model, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a", "b"))
            manifest = build_physical_manifest(inspection, ownership)
            with self.assertRaisesRegex(MirageError, "power of two"):
                pack_owner(manifest, model, "a", root / "packed", alignment=3)

    def test_resumes_from_last_durable_range(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            output = root / "packed"
            manifest = self._split_manifest(model)
            baseline = root / "baseline"
            expected = pack_owner(manifest, model, "a", baseline, alignment=8)
            self._interrupt_pack(manifest, model, output)
            self._assert_unpublished(output)
            receipt = json.loads((output / "receipt.json").read_text())
            self.assertEqual(receipt["schema_version"], 2)
            self.assertEqual(receipt["completed_ranges"], 1)
            self.assertEqual(receipt["pack_bytes"], 2)
            self.assertEqual(
                receipt["durable_prefix_sha256"], hashlib.sha256(b"ex").hexdigest()
            )
            result = pack_owner(
                manifest, model, "a", output, alignment=8, checkpoint_ranges=1
            )
            self.assertEqual(result, expected)
            self.assertEqual(
                (output / "experts.pack").read_bytes(),
                (baseline / "experts.pack").read_bytes(),
            )
            self.assertEqual(
                (output / "index.json").read_bytes(),
                (baseline / "index.json").read_bytes(),
            )
            self.assertEqual(result.schema_version, 1)

    def test_rejects_corrupted_durable_prefix_without_changing_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            output = root / "packed"
            manifest = self._split_manifest(model)
            self._interrupt_pack(manifest, model, output)
            partial = output / "experts.pack.partial"
            payload = partial.read_bytes()
            self.assertEqual(payload[:2], b"ex")
            corrupted = b"XX" + payload[2:]
            partial.write_bytes(corrupted)
            receipt = (output / "receipt.json").read_bytes()
            with self.assertRaisesRegex(MirageError, "durable prefix"):
                pack_owner(manifest, model, "a", output, alignment=8)
            self._assert_unpublished(output)
            self.assertEqual(partial.read_bytes(), corrupted)
            self.assertEqual((output / "receipt.json").read_bytes(), receipt)

    def test_rejects_invalid_receipt_digests_without_changing_evidence(self) -> None:
        invalid_digests = (None, 123, "", "a" * 63, "g" * 64, "0" * 64)
        for invalid in invalid_digests:
            with self.subTest(digest=invalid), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                model = root / "model"
                output = root / "packed"
                manifest = self._split_manifest(model)
                self._interrupt_pack(manifest, model, output)
                receipt_path = output / "receipt.json"
                receipt = json.loads(receipt_path.read_text())
                receipt["durable_prefix_sha256"] = invalid
                receipt_path.write_text(json.dumps(receipt))
                receipt_bytes = receipt_path.read_bytes()
                partial = (output / "experts.pack.partial").read_bytes()
                with self.assertRaisesRegex(MirageError, "durable"):
                    pack_owner(manifest, model, "a", output, alignment=8)
                self._assert_unpublished(output)
                self.assertEqual(receipt_path.read_bytes(), receipt_bytes)
                self.assertEqual(
                    (output / "experts.pack.partial").read_bytes(), partial
                )

    def test_rejects_legacy_receipt_and_requires_new_output_directory(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            output = root / "packed"
            manifest = self._split_manifest(model)
            self._interrupt_pack(manifest, model, output)
            receipt_path = output / "receipt.json"
            receipt = json.loads(receipt_path.read_text())
            receipt["schema_version"] = 1
            receipt.pop("durable_prefix_sha256", None)
            receipt_path.write_text(json.dumps(receipt))
            receipt_bytes = receipt_path.read_bytes()
            partial = (output / "experts.pack.partial").read_bytes()
            with self.assertRaisesRegex(MirageError, "new output directory"):
                pack_owner(manifest, model, "a", output, alignment=8)
            self._assert_unpublished(output)
            self.assertEqual(receipt_path.read_bytes(), receipt_bytes)
            self.assertEqual((output / "experts.pack.partial").read_bytes(), partial)

    def test_resumes_verified_prefix_with_garbage_tail_without_rereading_it(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            output = root / "packed"
            manifest = self._split_manifest(model)
            self._interrupt_pack(manifest, model, output)
            with (output / "experts.pack.partial").open("ab") as stream:
                stream.write(b"uncommitted garbage")
            # Exactly one source read remains; a second would fail this resume.
            with interrupt_source_read(model / manifest.ranges[0].shard, 2):
                result = pack_owner(manifest, model, "a", output, alignment=8)
            payload = (output / "experts.pack").read_bytes()
            self.assertEqual(payload, b"ex" + bytes(6) + b"ex")
            self.assertEqual(result.pack_sha256, hashlib.sha256(payload).hexdigest())

    def test_empty_receipt_authenticates_empty_durable_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            output = root / "packed"
            manifest = self._split_manifest(model)
            self._interrupt_pack(manifest, model, output, read_number=1)
            receipt = json.loads((output / "receipt.json").read_text())
            self.assertEqual(receipt["schema_version"], 2)
            self.assertEqual(receipt["pack_bytes"], 0)
            self.assertEqual(
                receipt["durable_prefix_sha256"], hashlib.sha256(b"").hexdigest()
            )
            pack_owner(manifest, model, "a", output, alignment=8)
            self.assertEqual(
                (output / "experts.pack").read_bytes(), b"ex" + bytes(6) + b"ex"
            )

    def test_durable_digest_covers_padding(self) -> None:
        for corrupt_padding in (False, True):
            with (
                self.subTest(corrupt=corrupt_padding),
                tempfile.TemporaryDirectory() as raw,
            ):
                root = Path(raw)
                model = root / "model"
                output = root / "packed"
                manifest = self._split_manifest(model)
                original_fsync = packing.os.fsync
                calls = 0

                def fail_final_fsync(fd, fsync=original_fsync):
                    nonlocal calls
                    calls += 1
                    if calls == 7:
                        raise OSError("injected final fsync interruption")
                    return fsync(fd)

                with (
                    patch("mirage.packing.os.fsync", side_effect=fail_final_fsync),
                    self.assertRaisesRegex(OSError, "injected final fsync"),
                ):
                    pack_owner(
                        manifest, model, "a", output, alignment=8, checkpoint_ranges=1
                    )
                self._assert_unpublished(output)
                partial = output / "experts.pack.partial"
                payload = b"ex" + bytes(6) + b"ex"
                self.assertEqual(partial.read_bytes(), payload)
                receipt_bytes = (output / "receipt.json").read_bytes()
                receipt = json.loads(receipt_bytes)
                self.assertEqual(receipt["pack_bytes"], len(payload))
                self.assertEqual(
                    receipt["durable_prefix_sha256"],
                    hashlib.sha256(payload).hexdigest(),
                )
                if corrupt_padding:
                    payload = b"ex!" + bytes(5) + b"ex"
                    partial.write_bytes(payload)
                    with self.assertRaisesRegex(MirageError, "durable prefix"):
                        pack_owner(manifest, model, "a", output, alignment=8)
                    self._assert_unpublished(output)
                    self.assertEqual(partial.read_bytes(), payload)
                    self.assertEqual(
                        (output / "receipt.json").read_bytes(), receipt_bytes
                    )
                else:
                    # All ranges are committed; resume must not read sources.
                    with interrupt_source_read(model / manifest.ranges[0].shard, 1):
                        result = pack_owner(manifest, model, "a", output, alignment=8)
                    self.assertEqual(
                        result.pack_sha256, hashlib.sha256(payload).hexdigest()
                    )

    def test_failed_checkpoint_keeps_previous_receipt_across_multiple_resumes(
        self,
    ) -> None:
        for failure in ("fsync", "receipt_replace"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                model = root / "model"
                output = root / "packed"
                manifest = self._split_manifest(model)
                baseline = root / "baseline"
                pack_owner(manifest, model, "a", baseline, alignment=8)
                self._interrupt_pack(manifest, model, output)
                receipt_path = output / "receipt.json"
                previous_receipt = receipt_path.read_bytes()
                original_fsync = packing.os.fsync
                original_replace = Path.replace
                calls = 0

                def fail_checkpoint_fsync(fd, fsync=original_fsync):
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        raise OSError("injected checkpoint fsync interruption")
                    return fsync(fd)

                def fail_receipt_replace(
                    path, target, receipt=receipt_path, replace_path=original_replace
                ):
                    if target == receipt:
                        raise OSError("injected receipt replace interruption")
                    return replace_path(path, target)

                io_failure = (
                    patch("mirage.packing.os.fsync", side_effect=fail_checkpoint_fsync)
                    if failure == "fsync"
                    else patch.object(Path, "replace", new=fail_receipt_replace)
                )
                with io_failure, self.assertRaisesRegex(OSError, "injected"):
                    pack_owner(
                        manifest, model, "a", output, alignment=8, checkpoint_ranges=1
                    )
                self._assert_unpublished(output)
                self.assertEqual(receipt_path.read_bytes(), previous_receipt)
                self._interrupt_pack(manifest, model, output, read_number=1)
                self._assert_unpublished(output)
                self.assertEqual(receipt_path.read_bytes(), previous_receipt)
                pack_owner(manifest, model, "a", output, alignment=8)
                self.assertEqual(
                    (output / "experts.pack").read_bytes(),
                    (baseline / "experts.pack").read_bytes(),
                )
                self.assertEqual(
                    (output / "index.json").read_bytes(),
                    (baseline / "index.json").read_bytes(),
                )


if __name__ == "__main__":
    unittest.main()
