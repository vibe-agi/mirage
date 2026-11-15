from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from test_model_package import _plan

from mirage import resident_build
from mirage.errors import MirageError
from mirage.inspection import ModelInspection, TensorRecord
from mirage.resident_build import (
    CompiledResidentView,
    ResidentBuildContract,
    ResidentBuildRecipe,
    compile_resident_package,
    reseal_resident_package,
)


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


def _canonical_sources(sources: list[dict[str, object]]) -> None:
    sources.sort(
        key=lambda item: (
            str(item["name"]),
            str(item["shard"]),
            int(item["offset"]),
            int(item["length"]),
            str(item["sha256"]),
        )
    )


def _fixture(root: Path):
    plan = copy.deepcopy(_plan())
    plan_path = root / "plan.json"
    _write_json(plan_path, plan)
    source = root / "source"
    source.mkdir()
    payloads = (b"AAAA", b"BBBB", b"CCCC", b"DDDD")
    (source / "weights.bin").write_bytes(b"".join(payloads))
    records = tuple(
        TensorRecord(
            name=f"fixture.{index}",
            shard="weights.bin",
            offset=index * 4,
            storage_bytes=4,
            dtype="U8",
            shape=(4,),
            category="other",
            expert=None,
        )
        for index in range(4)
    )
    inspection = ModelInspection(
        schema_version=1,
        root=str(source),
        model_id=str(plan["identity"]["model_id"]),
        revision=str(plan["identity"]["revision"]),
        architectures=("FixtureForCausalLM",),
        model_type="fixture",
        quant_method="none",
        quant_scope="none",
        hidden_layers=1,
        routed_experts=2,
        experts_per_token=1,
        indexed_tensors=4,
        indexed_storage_bytes=16,
        observed_storage_bytes=16,
        layout_sha256=str(plan["identity"]["source_layout_sha256"]),
        router_content_sha256="0" * 64,
        categories=(),
        expert_resident_bytes={},
        shard_file_bytes={"weights.bin": 16},
        tensor_records=records,
        warnings=(),
    )
    views = tuple(str(item["view_id"]) for item in plan["resident_operands"])
    recipes = (
        ResidentBuildRecipe(
            "first-pair", "fixture.copy-pair.v1", views[:2], records[:2]
        ),
        ResidentBuildRecipe("third", "fixture.copy.v1", (views[2],), (records[2],)),
        ResidentBuildRecipe("fourth", "fixture.copy.v1", (views[3],), (records[3],)),
    )
    return plan_path, source, inspection, recipes, payloads


def _contract(**updates: object) -> ResidentBuildContract:
    values: dict[str, object] = {
        "compiler_id": "fixture-resident-compiler-v1",
        "config_sha256": "c" * 64,
        "transform_contract": {"layout": "fixture-row-major-v1"},
        "alignment": 8,
    }
    values.update(updates)
    return ResidentBuildContract(**values)


class _FixtureCompiler:
    def __init__(
        self,
        calls: list[str] | None = None,
        *,
        fail_on: str | None = None,
        interrupt: bool = False,
    ) -> None:
        self.calls = calls if calls is not None else []
        self.fail_on = fail_on
        self.interrupt = interrupt

    def __call__(self, recipe, sources):
        self.calls.append(recipe.recipe_id)
        if recipe.recipe_id == self.fail_on:
            if self.interrupt:
                raise KeyboardInterrupt("injected SIGINT-equivalent")
            raise OSError("injected compiler failure")
        return tuple(
            CompiledResidentView(view_id, source.payload)
            for view_id, source in zip(recipe.view_ids, sources)
        )


class ResidentBuildTest(unittest.TestCase):
    def test_resume_with_only_derived_recipes_left_preserves_durable_prefix(
        self,
    ) -> None:
        for derived_prefix in (False, True):
            with (
                self.subTest(derived_prefix=derived_prefix),
                tempfile.TemporaryDirectory() as raw,
            ):
                root = Path(raw)
                plan, source, inspection, recipes, _ = _fixture(root)
                recipes = tuple(
                    replace(recipe, sources=(), transform_id="fixture.derived.v1")
                    if derived_prefix or index > 0
                    else recipe
                    for index, recipe in enumerate(recipes)
                )
                calls = []
                state = {"interrupt": True}

                def compile_recipe(recipe, sources, *, recorded=calls, control=state):
                    recorded.append(recipe.recipe_id)
                    if control["interrupt"] and recipe.recipe_id == "third":
                        raise KeyboardInterrupt("before derived recipe")
                    if sources:
                        return _FixtureCompiler()(recipe, sources)
                    return tuple(
                        CompiledResidentView(view, b"GEN!") for view in recipe.view_ids
                    )

                arguments = (plan, inspection, source, root / "resident")
                with self.assertRaises(KeyboardInterrupt):
                    compile_resident_package(
                        *arguments,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=compile_recipe,
                        checkpoint_recipes=1,
                    )
                self.assertFalse((root / "resident/index.json").exists())
                calls.clear()
                state["interrupt"] = False
                with patch.object(
                    resident_build, "SourceTensorReader", side_effect=AssertionError
                ):
                    result = compile_resident_package(
                        *arguments,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=compile_recipe,
                        checkpoint_recipes=1,
                    )
                self.assertEqual(calls, ["third", "fourth"])
                self.assertEqual(result["data_bytes"], 16)

    def test_derived_only_views_need_no_source_reader_and_remain_contract_bound(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _ = _fixture(root)
            recipes = tuple(
                replace(recipe, sources=(), transform_id="fixture.derived.v1")
                for recipe in recipes
            )

            def generate(recipe, sources):
                self.assertEqual(sources, ())
                return tuple(
                    CompiledResidentView(view, b"GEN!") for view in recipe.view_ids
                )

            with patch.object(
                resident_build, "SourceTensorReader", side_effect=AssertionError
            ):
                result = compile_resident_package(
                    plan,
                    inspection,
                    source,
                    root / "resident",
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=generate,
                )
                repeated = compile_resident_package(
                    plan,
                    inspection,
                    source,
                    root / "resident",
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=lambda *_: self.fail("published recipe recompiled"),
                )
                with self.assertRaisesRegex(MirageError, "different contract"):
                    compile_resident_package(
                        plan,
                        inspection,
                        source,
                        root / "resident",
                        contract=_contract(config_sha256="d" * 64),
                        recipes=recipes,
                        compile_recipe=generate,
                    )
            self.assertEqual(result, repeated)
            self.assertEqual(result["data_bytes"], 16)
            for view in result["views"]:
                self.assertEqual(view["sources"], [])
                self.assertEqual(
                    view["source_set_sha256"], hashlib.sha256(b"[]").hexdigest()
                )
                self.assertEqual(view["sha256"], hashlib.sha256(b"GEN!").hexdigest())

    def test_build_is_deterministic_verified_and_idempotent_without_source(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            result = compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(),
                checkpoint_recipes=1,
            )
            index_bytes = (output / "index.json").read_bytes()
            pack_bytes = (output / "resident.pack").read_bytes()
            (source / "weights.bin").unlink()
            calls: list[str] = []
            repeated = compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(calls),
            )
            repeated_index_bytes = (output / "index.json").read_bytes()
        self.assertEqual(calls, [])
        self.assertEqual(result, repeated)
        self.assertEqual((result["data_bytes"], result["padding_bytes"]), (16, 16))
        self.assertEqual(result["pack_bytes"], 32)
        self.assertEqual([item["offset"] for item in result["views"]], [0, 8, 16, 24])
        self.assertEqual(hashlib.sha256(pack_bytes).hexdigest(), result["pack_sha256"])
        self.assertEqual(index_bytes, repeated_index_bytes)

        self.assertEqual(len(result["build_contract_sha256"]), 64)
        first_sources = result["views"][0]["sources"]
        self.assertEqual(
            first_sources,
            [
                {
                    "name": "fixture.0",
                    "shard": "weights.bin",
                    "offset": 0,
                    "length": 4,
                    "sha256": hashlib.sha256(b"AAAA").hexdigest(),
                },
                {
                    "name": "fixture.1",
                    "shard": "weights.bin",
                    "offset": 4,
                    "length": 4,
                    "sha256": hashlib.sha256(b"BBBB").hexdigest(),
                },
            ],
        )

    def test_published_package_is_bound_to_complete_build_contract(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(),
            )
            (source / "weights.bin").unlink()
            changed = _contract(
                transform_contract={"layout": "fixture-row-major-corrected-v1"}
            )
            with self.assertRaisesRegex(MirageError, "different contract"):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=changed,
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                )

    def test_published_package_binds_non_tensor_inspection_evidence(self) -> None:
        for field, value in (
            ("router_content_sha256", "1" * 64),
            ("observed_storage_bytes", 17),
            ("hidden_layers", 2),
        ):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                plan, source, inspection, recipes, _payloads = _fixture(root)
                output = root / "resident"
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                )
                (source / "weights.bin").unlink()
                calls: list[str] = []
                with self.assertRaisesRegex(MirageError, "different contract"):
                    compile_resident_package(
                        plan,
                        replace(inspection, **{field: value}),
                        source,
                        output,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=_FixtureCompiler(calls),
                    )
                self.assertEqual(calls, [])

    def test_all_persistent_writes_reject_short_write(self) -> None:
        class ShortWriter:
            def write(self, payload):
                return len(payload) - 1

        with self.assertRaisesRegex(MirageError, "short write"):
            resident_build._write_exact(ShortWriter(), b"resident", "fixture")
        with self.assertRaisesRegex(MirageError, "short write"):
            resident_build._write_zeros(ShortWriter(), hashlib.sha256(), 8)

    def test_short_write_at_each_publication_stage_recovers_safely(self) -> None:
        for target in (
            "initial-receipt",
            "payload",
            "padding",
            "journal",
            "checkpoint-receipt",
            "index",
        ):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                plan, source, inspection, recipes, _payloads = _fixture(root)
                output = root / "resident"
                original = resident_build._write_exact
                receipt_writes = 0
                first_calls: list[str] = []

                def inject_short_write(
                    stream,
                    payload,
                    label,
                    *,
                    expected_target=target,
                    write_exact=original,
                ):
                    nonlocal receipt_writes
                    trigger = False
                    if label == "Resident Build receipt.json":
                        receipt_writes += 1
                        trigger = (
                            expected_target == "initial-receipt" and receipt_writes == 1
                        ) or (
                            expected_target == "checkpoint-receipt"
                            and receipt_writes == 2
                        )
                    elif expected_target == "payload":
                        trigger = label == "Resident view payload"
                    elif expected_target == "padding":
                        trigger = label == "Resident alignment padding"
                    elif expected_target == "journal":
                        trigger = label == "Resident journal row"
                    elif expected_target == "index":
                        trigger = label == "Resident Build index.json"
                    if trigger:
                        stream.write(payload[:-1])
                        raise MirageError(
                            f"{label} short write: {len(payload) - 1} != {len(payload)}"
                        )
                    return write_exact(stream, payload, label)

                with (
                    patch.object(
                        resident_build,
                        "_write_exact",
                        side_effect=inject_short_write,
                    ),
                    self.assertRaisesRegex(MirageError, "short write"),
                ):
                    compile_resident_package(
                        plan,
                        inspection,
                        source,
                        output,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=_FixtureCompiler(first_calls),
                        checkpoint_recipes=1,
                    )
                if target == "index":
                    (source / "weights.bin").unlink()
                resumed_calls: list[str] = []
                result = compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(resumed_calls),
                    checkpoint_recipes=1,
                )
                self.assertEqual(len(result["views"]), 4)
                if target == "index":
                    self.assertEqual(resumed_calls, [])
                else:
                    self.assertEqual(resumed_calls, ["first-pair", "third", "fourth"])

    def test_sigint_resume_never_recompiles_durable_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            first_calls: list[str] = []
            with self.assertRaisesRegex(KeyboardInterrupt, "SIGINT"):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(
                        first_calls, fail_on="third", interrupt=True
                    ),
                    checkpoint_recipes=1,
                )
            receipt = json.loads((output / "receipt.json").read_text())
            self.assertEqual(receipt["completed_recipes"], 1)
            resumed_calls: list[str] = []
            compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(resumed_calls),
                checkpoint_recipes=1,
            )
        self.assertEqual(first_calls, ["first-pair", "third"])
        self.assertEqual(resumed_calls, ["third", "fourth"])

    def test_orphan_data_and_journal_tails_are_truncated(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            original = resident_build._write_json_atomic
            receipt_writes = 0

            def interrupt_receipt(path, value):
                nonlocal receipt_writes
                if path.name == "receipt.json":
                    receipt_writes += 1
                    if receipt_writes == 3:
                        raise OSError("injected SIGKILL-equivalent")
                return original(path, value)

            with (
                patch.object(
                    resident_build, "_write_json_atomic", side_effect=interrupt_receipt
                ),
                self.assertRaisesRegex(OSError, "SIGKILL"),
            ):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                    checkpoint_recipes=1,
                )
            receipt = json.loads((output / "receipt.json").read_text())
            self.assertEqual(receipt["completed_recipes"], 1)
            self.assertGreater(
                (output / "resident.pack.partial").stat().st_size,
                receipt["pack_bytes"],
            )
            self.assertGreater(
                (output / "views.jsonl.partial").stat().st_size,
                receipt["journal_bytes"],
            )
            calls: list[str] = []
            compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(calls),
                checkpoint_recipes=1,
            )
        self.assertEqual(calls, ["third", "fourth"])

    def test_crash_during_first_data_padding_restarts_nondurable_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"

            def interrupt_padding(stream, digest, length):
                del digest, length
                stream.write(b"\0")
                raise OSError("injected data interruption")

            with (
                patch.object(
                    resident_build, "_write_zeros", side_effect=interrupt_padding
                ),
                self.assertRaisesRegex(OSError, "data interruption"),
            ):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                    checkpoint_recipes=1,
                )
            receipt = json.loads((output / "receipt.json").read_text())
            self.assertEqual(receipt["completed_recipes"], 0)
            self.assertGreater((output / "resident.pack.partial").stat().st_size, 0)
            calls: list[str] = []
            compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(calls),
                checkpoint_recipes=1,
            )
        self.assertEqual(calls, ["first-pair", "third", "fourth"])

    def test_crash_before_first_journal_row_restarts_nondurable_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            original = resident_build._canonical_bytes

            def interrupt_journal(value):
                if isinstance(value, dict) and "view_id" in value:
                    raise OSError("injected journal interruption")
                return original(value)

            with (
                patch.object(
                    resident_build,
                    "_canonical_bytes",
                    side_effect=interrupt_journal,
                ),
                self.assertRaisesRegex(OSError, "journal interruption"),
            ):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                    checkpoint_recipes=1,
                )
            receipt = json.loads((output / "receipt.json").read_text())
            self.assertEqual(receipt["completed_recipes"], 0)
            self.assertEqual((output / "views.jsonl.partial").stat().st_size, 0)
            self.assertGreater((output / "resident.pack.partial").stat().st_size, 0)
            calls: list[str] = []
            compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(calls),
                checkpoint_recipes=1,
            )
        self.assertEqual(calls, ["first-pair", "third", "fourth"])

    def test_recovers_after_data_publish_before_index_without_source(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            original = resident_build._write_json_atomic

            def interrupt_index(path, value):
                if path.name == "index.json":
                    raise OSError("injected index interruption")
                return original(path, value)

            with (
                patch.object(
                    resident_build, "_write_json_atomic", side_effect=interrupt_index
                ),
                self.assertRaisesRegex(OSError, "index interruption"),
            ):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                    checkpoint_recipes=1,
                )
            self.assertTrue((output / "resident.pack").exists())
            self.assertFalse((output / "index.json").exists())
            (source / "weights.bin").unlink()
            calls: list[str] = []
            result = compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(calls),
            )
        self.assertEqual(calls, [])
        self.assertEqual(len(result["views"]), 4)

    def test_recovers_after_index_publish_before_verification(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            with (
                patch.object(
                    resident_build,
                    "verify_resident_package",
                    side_effect=OSError("injected verification interruption"),
                ),
                self.assertRaisesRegex(OSError, "verification interruption"),
            ):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                    checkpoint_recipes=1,
                )
            self.assertTrue((output / "index.json").exists())
            self.assertTrue((output / "receipt.json").exists())
            (source / "weights.bin").unlink()
            calls: list[str] = []
            compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(calls),
            )
            self.assertFalse((output / "receipt.json").exists())
            self.assertFalse((output / "views.jsonl.partial").exists())
        self.assertEqual(calls, [])

    def test_stale_contract_is_rejected_during_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            with self.assertRaisesRegex(OSError, "compiler failure"):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(fail_on="third"),
                    checkpoint_recipes=1,
                )
            with self.assertRaisesRegex(MirageError, "stale contract"):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(config_sha256="d" * 64),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                )


class ResidentBuildCorruptionTest(unittest.TestCase):
    def test_corrupt_durable_data_journal_and_receipt_fail_closed(self) -> None:
        for target in ("data", "journal", "receipt"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                plan, source, inspection, recipes, _payloads = _fixture(root)
                output = root / "resident"
                with self.assertRaisesRegex(OSError, "compiler failure"):
                    compile_resident_package(
                        plan,
                        inspection,
                        source,
                        output,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=_FixtureCompiler(fail_on="third"),
                        checkpoint_recipes=1,
                    )
                if target == "data":
                    path = output / "resident.pack.partial"
                    payload = bytearray(path.read_bytes())
                    payload[0] ^= 1
                    path.write_bytes(payload)
                    pattern = "durable prefix digest differs"
                elif target == "journal":
                    path = output / "views.jsonl.partial"
                    payload = bytearray(path.read_bytes())
                    payload[0] ^= 1
                    path.write_bytes(payload)
                    pattern = "durable prefix digest differs"
                else:
                    receipt = json.loads((output / "receipt.json").read_text())
                    receipt["unknown"] = True
                    _write_json(output / "receipt.json", receipt)
                    pattern = "receipt fields differ"
                with self.assertRaisesRegex(MirageError, pattern):
                    compile_resident_package(
                        plan,
                        inspection,
                        source,
                        output,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=_FixtureCompiler(),
                    )

    def test_plan_order_and_inventory_sources_are_strict(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            with self.assertRaisesRegex(MirageError, "Plan order exactly"):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    root / "wrong-order",
                    contract=_contract(),
                    recipes=(recipes[1], recipes[0], recipes[2]),
                    compile_recipe=_FixtureCompiler(),
                )
            unknown = replace(recipes[0].sources[0], name="fixture.not-in-inventory")
            bad_recipe = replace(recipes[0], sources=(unknown, recipes[0].sources[1]))
            with self.assertRaisesRegex(MirageError, "absent from inspection"):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    root / "bad-source",
                    contract=_contract(),
                    recipes=(bad_recipe, *recipes[1:]),
                    compile_recipe=_FixtureCompiler(),
                )
            noncanonical = replace(recipes[0].sources[0], shard="./weights.bin")
            records = (noncanonical, *inspection.tensor_records[1:])
            bad_inspection = replace(
                inspection,
                shard_file_bytes={"./weights.bin": 16},
                tensor_records=records,
            )
            bad_recipe = replace(
                recipes[0], sources=(noncanonical, recipes[0].sources[1])
            )
            with self.assertRaisesRegex(MirageError, "source shard is not canonical"):
                compile_resident_package(
                    plan,
                    bad_inspection,
                    source,
                    root / "bad-shard",
                    contract=_contract(),
                    recipes=(bad_recipe, *recipes[1:]),
                    compile_recipe=_FixtureCompiler(),
                )

    def test_durable_source_provenance_is_self_checked_and_contract_bound(
        self,
    ) -> None:
        for target in ("source-set-hash", "descriptor", "recipe-divergence"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                plan, source, inspection, recipes, _payloads = _fixture(root)
                output = root / "resident"
                with self.assertRaisesRegex(OSError, "compiler failure"):
                    compile_resident_package(
                        plan,
                        inspection,
                        source,
                        output,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=_FixtureCompiler(fail_on="third"),
                        checkpoint_recipes=1,
                    )
                journal_path = output / "views.jsonl.partial"
                rows = [
                    json.loads(line) for line in journal_path.read_bytes().splitlines()
                ]
                if target == "source-set-hash":
                    rows[0]["source_set_sha256"] = "0" * 64
                    pattern = "source_set_sha256 differs"
                elif target == "descriptor":
                    rows[0]["sources"][0]["name"] = "fixture.X"
                    _canonical_sources(rows[0]["sources"])
                    rows[0]["source_set_sha256"] = hashlib.sha256(
                        _canonical_bytes(rows[0]["sources"])
                    ).hexdigest()
                    pattern = "source descriptors differ"
                else:
                    rows[1]["sources"][0]["sha256"] = "f" * 64
                    _canonical_sources(rows[1]["sources"])
                    rows[1]["source_set_sha256"] = hashlib.sha256(
                        _canonical_bytes(rows[1]["sources"])
                    ).hexdigest()
                    pattern = "recipe provenance differs"
                journal = b"".join(_canonical_bytes(row) + b"\n" for row in rows)
                journal_path.write_bytes(journal)
                receipt_path = output / "receipt.json"
                receipt = json.loads(receipt_path.read_text())
                receipt["journal_bytes"] = len(journal)
                receipt["journal_sha256"] = hashlib.sha256(journal).hexdigest()
                _write_json(receipt_path, receipt)
                with self.assertRaisesRegex(MirageError, pattern):
                    compile_resident_package(
                        plan,
                        inspection,
                        source,
                        output,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=_FixtureCompiler(),
                    )

    def test_published_sources_must_match_build_contract_descriptors(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(),
                checkpoint_recipes=1,
            )
            index_path = output / "index.json"
            index = json.loads(index_path.read_text())
            index["views"][0]["sources"][0]["name"] = "fixture.X"
            _canonical_sources(index["views"][0]["sources"])
            index["views"][0]["source_set_sha256"] = hashlib.sha256(
                _canonical_bytes(index["views"][0]["sources"])
            ).hexdigest()
            _write_json(index_path, index)
            (source / "weights.bin").unlink()
            calls: list[str] = []
            with self.assertRaisesRegex(MirageError, "different contract"):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(calls),
                )
            self.assertEqual(calls, [])

    def test_corrupt_published_data_or_index_is_never_silently_rebuilt(self) -> None:
        for target in ("data", "index"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                plan, source, inspection, recipes, _payloads = _fixture(root)
                output = root / "resident"
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                    checkpoint_recipes=1,
                )
                if target == "data":
                    path = output / "resident.pack"
                    payload = bytearray(path.read_bytes())
                    payload[0] ^= 1
                    path.write_bytes(payload)
                    pattern = "pack SHA-256 differs"
                else:
                    path = output / "index.json"
                    value = json.loads(path.read_text())
                    value["compiler_id"] = "corrupt-compiler"
                    _write_json(path, value)
                    pattern = "different contract"
                calls: list[str] = []
                with self.assertRaisesRegex(MirageError, pattern):
                    compile_resident_package(
                        plan,
                        inspection,
                        source,
                        output,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=_FixtureCompiler(calls),
                    )
                self.assertEqual(calls, [])


class ResidentResealTest(unittest.TestCase):
    """reseal_resident_package: a Plan change without new views re-points the index."""

    def _built(self, root: Path):
        plan, source, inspection, recipes, _payloads = _fixture(root)
        output = root / "resident"
        first = compile_resident_package(
            plan, inspection, source, output, contract=_contract(), recipes=recipes,
            compile_recipe=_FixtureCompiler(),
        )
        (source / "weights.bin").unlink()  # no source reads from here on
        return plan, inspection, recipes, output, first

    @staticmethod
    def _bump_graph(plan_path: Path) -> None:
        plan = json.loads(plan_path.read_bytes())
        plan["identity"]["graph_sha256"] = "f" * 64
        _write_json(plan_path, plan)

    def test_reseal_moves_only_the_plan_pins_and_named_transform_keys(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, inspection, recipes, output, first = self._built(root)
            old_plan_sha = hashlib.sha256(plan.read_bytes()).hexdigest()
            pack_before = (output / "resident.pack").read_bytes()
            self._bump_graph(plan)
            new_plan_sha = hashlib.sha256(plan.read_bytes()).hexdigest()
            previous = _contract(transform_contract={"layout": "fixture-row-major-v1", "build": "1" * 64})
            current = _contract(transform_contract={"layout": "fixture-row-major-v1", "build": "2" * 64})
            # The recorded index was built by the old contract, not `previous`.
            with self.assertRaisesRegex(MirageError, "previous build"):
                reseal_resident_package(plan, inspection, output, contract=current, recipes=recipes,
                                        previous=previous, previous_plan_sha256=old_plan_sha,
                                        transform_keys=frozenset({"build"}))
            resealed = reseal_resident_package(
                plan, inspection, output, contract=_contract(), recipes=recipes,
                previous=_contract(), previous_plan_sha256=old_plan_sha, transform_keys=frozenset())
            self.assertEqual(resealed["plan_sha256"], new_plan_sha)
            self.assertEqual(resealed["identity"]["graph_sha256"], "f" * 64)
            self.assertNotEqual(resealed["build_contract_sha256"], first["build_contract_sha256"])
            unchanged = {k: v for k, v in resealed.items()
                         if k not in ("plan_sha256", "identity", "build_contract_sha256")}
            self.assertEqual(unchanged, {k: v for k, v in first.items()
                                         if k not in ("plan_sha256", "identity", "build_contract_sha256")})
            self.assertEqual((output / "resident.pack").read_bytes(), pack_before)
            # Idempotent, and compile_resident_package now accepts the package for the new Plan
            # without a source reader.
            again = reseal_resident_package(
                plan, inspection, output, contract=_contract(), recipes=recipes,
                previous=_contract(), previous_plan_sha256=old_plan_sha, transform_keys=frozenset())
            self.assertEqual(again, resealed)
            calls: list[str] = []
            repeated = compile_resident_package(
                plan, inspection, root / "source", output, contract=_contract(), recipes=recipes,
                compile_recipe=_FixtureCompiler(calls))
            self.assertEqual((calls, repeated), ([], resealed))

    def test_reseal_accepts_a_named_transform_key_and_refuses_the_rest(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, inspection, recipes, output, _first = self._built(root)
            old_plan_sha = hashlib.sha256(plan.read_bytes()).hexdigest()
            self._bump_graph(plan)
            corrected = _contract(transform_contract={"layout": "fixture-row-major-corrected-v1"})
            # A transform change is not a reseal: the bytes would differ.
            with self.assertRaisesRegex(MirageError, "outside the named transform keys"):
                reseal_resident_package(plan, inspection, output, contract=corrected, recipes=recipes,
                                        previous=_contract(), previous_plan_sha256=old_plan_sha,
                                        transform_keys=frozenset())
            with self.assertRaisesRegex(MirageError, "outside the named transform keys"):
                reseal_resident_package(plan, inspection, output, contract=_contract(alignment=16),
                                        recipes=recipes, previous=_contract(),
                                        previous_plan_sha256=old_plan_sha, transform_keys=frozenset({"layout"}))
            # A wrong previous Plan digest fails closed.
            with self.assertRaisesRegex(MirageError, "previous build"):
                reseal_resident_package(plan, inspection, output, contract=corrected, recipes=recipes,
                                        previous=_contract(), previous_plan_sha256="0" * 64,
                                        transform_keys=frozenset({"layout"}))
            # Naming the key admits it (TP4 names the frozen Build plan digest).
            resealed = reseal_resident_package(
                plan, inspection, output, contract=corrected, recipes=recipes, previous=_contract(),
                previous_plan_sha256=old_plan_sha, transform_keys=frozenset({"layout"}))
            self.assertEqual(resealed["plan_sha256"], hashlib.sha256(plan.read_bytes()).hexdigest())
            # A Plan whose identity moved beyond graph_sha256 fails closed.
            moved = json.loads(plan.read_bytes())
            moved["identity"]["graph_variant"] = "fixture-moe-other"
            _write_json(plan, moved)
            with self.assertRaisesRegex(MirageError, "previous build"):
                reseal_resident_package(plan, inspection, output, contract=corrected, recipes=recipes,
                                        previous=corrected,
                                        previous_plan_sha256=resealed["plan_sha256"],
                                        transform_keys=frozenset())

    def test_reseal_requires_a_complete_package(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, inspection, recipes, output, _first = self._built(root)
            old_plan_sha = hashlib.sha256(plan.read_bytes()).hexdigest()
            self._bump_graph(plan)
            (output / "receipt.json").write_bytes(b"{}")
            with self.assertRaisesRegex(MirageError, "complete build"):
                reseal_resident_package(plan, inspection, output, contract=_contract(), recipes=recipes,
                                        previous=_contract(), previous_plan_sha256=old_plan_sha,
                                        transform_keys=frozenset())
            (output / "receipt.json").unlink()
            (output / "resident.pack").unlink()
            with self.assertRaisesRegex(MirageError, "existing index and pack"):
                reseal_resident_package(plan, inspection, output, contract=_contract(), recipes=recipes,
                                        previous=_contract(), previous_plan_sha256=old_plan_sha,
                                        transform_keys=frozenset())


if __name__ == "__main__":
    unittest.main()
