"""Publish the qualified C2 package while reusing verified payload FDs."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from mirage.adapters.deepseek_v41_plan import (
    compile_deepseek_v41_text_plan,
    deepseek_v41_workspace_bytes,
)
from mirage.io_reader import LocalFileIdentity
from mirage.model_activation import (
    load_model_activation_manifest,
    validate_model_activation,
)
from mirage.model_binding import (
    ModelBindingFile,
    ModelLocalBindingReceipt,
    load_model_binding_receipt,
    validate_model_binding,
)
from mirage.model_package import describe_model_package_files
from runtime.experiments.deepseek_v41.full_target_build.build_package import (
    _definition,
)
from runtime.experiments.deepseek_v41.layer0_ffn.build_package import (
    MODEL,
    REVISION,
    digest,
    encoded,
    put,
    read,
    require,
)

COMPILER = "mirage.deepseek_v41.prefill_c2_specializer.v1"
SOURCE_ROOT_SHA = "f29651faccd8735e1b67c48ca80cf7061ca265579433b0780449df672ae88332"
SOURCE_PLAN_SHA = "226c9febcf04fece0c5182eae70911f277b24fb76a4e75faa5f79cf0cf1c84d1"
SOURCE_RESIDENT_SHA = "084ae7dee5625604989f6e21066443bc99a4ea07c22355903937bc0d8c033e1b"
SOURCE_EXPERT_SHA = {
    "head": "4e2eef6ae21cb22e973cd482818d4d7dbc3ddabcd0ed6eedd09d9cf87b94e6eb",
    "worker": "b8a78e41e04d5e59510a8f42565d3afc0d8e3a250f5ead21bf5645b618d1d946",
}
ORACLE_RECEIPT_SHA = "d878d940728757bbca01cb41bafa8ab14b2541cb18c35000318fe06c145335d0"
QUALIFIED_RECEIPT_SHA = "a86006479c0d6f1cc2be6fe6426188dcae96e2574589c4fad759f602933ceb98"
LAYOUT_ID = "deepseek-v41-full-tp2-prefill-c2-sequential-v1"
LARGE_FILE = 64 * 1024**2


def _identity(descriptor: int) -> LocalFileIdentity:
    observed = os.fstat(descriptor)
    require(stat.S_ISREG(observed.st_mode), "C2 package member is not regular")
    return LocalFileIdentity.from_stat(observed)


def _sha_fd(descriptor: int, size: int) -> str:
    result = hashlib.sha256()
    offset = 0
    while offset != size:
        payload = os.pread(descriptor, min(1024 * 1024, size - offset), offset)
        require(payload, "short C2 metadata read")
        result.update(payload)
        offset += len(payload)
    return result.hexdigest()


def _binding(package: Path, root_sha: str,
             source: ModelLocalBindingReceipt) -> ModelLocalBindingReceipt:
    old = {item.relative_path: item for item in source.files}
    files = []
    flags = (os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0) |
             getattr(os, "O_NOFOLLOW", 0))
    for contract in describe_model_package_files(package):
        path = package / contract.relative_path
        descriptor = os.open(path, flags)
        try:
            before = _identity(descriptor)
            require(before.size == contract.bytes,
                    "C2 package member extent differs: " + contract.relative_path)
            prior = old.get(contract.relative_path)
            if contract.bytes > LARGE_FILE:
                require(prior is not None and prior.content_sha256 == contract.sha256 and
                        prior.content_bytes == contract.bytes and prior.file == before,
                        "large C2 payload is not the previously verified bound inode: " +
                        contract.relative_path)
            else:
                require(_sha_fd(descriptor, before.size) == contract.sha256,
                        "C2 metadata content differs: " + contract.relative_path)
            require(_identity(descriptor) == before and
                    LocalFileIdentity.from_stat(path.stat()) == before,
                    "C2 package member changed while binding: " + contract.relative_path)
            files.append(ModelBindingFile(
                file_id=contract.file_id, role=contract.role,
                relative_path=contract.relative_path,
                content_sha256=contract.sha256, content_bytes=contract.bytes,
                file=before))
        finally:
            os.close(descriptor)
    return ModelLocalBindingReceipt(
        schema_version=1, binding_kind="mirage-model-local-binding",
        model_index_sha256=root_sha, content_verified=True,
        files=tuple(files))


def run(args: argparse.Namespace) -> dict[str, object]:
    source = args.source_stage.resolve(strict=True)
    stage = args.output.resolve(strict=True)
    require(source != stage and not stage.is_relative_to(source),
            "C2 specialization needs a separate mounted output")
    source_package = source / "model"
    package = stage / "model"
    require(package.is_dir(), "C2 output payload mount tree is missing")

    source_binding = load_model_binding_receipt(source / "binding.json")
    validate_model_binding(source_package, source_binding,
                           expected_model_index_sha256=SOURCE_ROOT_SHA)
    old_root_raw = read(source_package / "model.index.json")
    old_plan_raw = read(source_package / "plan.json")
    old_resident_raw = read(source_package / "resident/index.json")
    require(digest(old_root_raw) == SOURCE_ROOT_SHA and
            digest(old_plan_raw) == SOURCE_PLAN_SHA and
            digest(old_resident_raw) == SOURCE_RESIDENT_SHA,
            "C1 source package identity differs")
    old_root = json.loads(old_root_raw)
    old_plan = json.loads(old_plan_raw)
    resident = json.loads(old_resident_raw)
    experts = {}
    for owner, expected in SOURCE_EXPERT_SHA.items():
        payload = read(source_package / "experts" / owner / "index.json")
        require(digest(payload) == expected,
                "C1 Expert index differs: " + owner)
        experts[owner] = json.loads(payload)

    (_raw_build_plan, build_plan, _inspection, contract, compiled_c1,
     _ownership, _recipes) = _definition(
         args.evidence.resolve(), args.build_plan.resolve())
    require(compiled_c1 == old_plan and
            build_plan["target"]["token_capacity"] == 1,
            "C1 package does not reproduce from the frozen Adapter")
    shared = dict(model_id=MODEL, revision=REVISION,
                  tokenizer_sha256=old_plan["identity"]["tokenizer_sha256"],
                  max_positions=old_plan["limits"]["max_positions"],
                  max_sessions=1, target_sm="sm_121")
    plan = compile_deepseek_v41_text_plan(
        contract, **shared, workspace_bytes=deepseek_v41_workspace_bytes(2),
        token_capacity=2)
    require(plan["resident_operands"] == old_plan["resident_operands"] and
            plan["routed_domains"] == old_plan["routed_domains"],
            "C2 specialization changed weights or Expert topology")

    native_raw = read(args.native_receipt.resolve())
    native = json.loads(native_raw)
    require(native_raw == encoded(native),
            "C2 qualified receipt is not canonical JSON")
    require(digest(native_raw) == QUALIFIED_RECEIPT_SHA and
            native["kind"] == "deepseek-v41-prefill-c2-native-qualified" and
            native["model_id"] == MODEL and native["revision"] == REVISION and
            native["target_sm"] == "sm_121" and native["token_capacity"] == 2 and
            native["official_oracle_receipt_sha256"] == ORACLE_RECEIPT_SHA and
            native["complete_model_numeric_qualified"] is True,
            "C2 qualified receipt differs")
    plan_sha = digest(encoded(plan))
    specialization = {
        "schema_version": 1, "compiler_id": COMPILER,
        "source_model_index_sha256": SOURCE_ROOT_SHA,
        "source_plan_sha256": SOURCE_PLAN_SHA,
        "source_resident_index_sha256": SOURCE_RESIDENT_SHA,
        "source_expert_index_sha256": SOURCE_EXPERT_SHA,
        "new_plan_sha256": plan_sha,
        "qualified_native_receipt_sha256": digest(native_raw),
        "official_oracle_receipt_sha256": ORACLE_RECEIPT_SHA,
        "weights_repacked": False,
        "complete_model_numeric_qualified": True,
    }
    specialization_sha = digest(encoded(specialization))

    new_resident = deepcopy(resident)
    new_resident.update(compiler_id=COMPILER, identity=plan["identity"],
                        plan_sha256=plan_sha,
                        build_contract_sha256=specialization_sha)
    new_experts = {}
    workspace = {"bytes_per_token": 52_480, "max_tokens": 2,
                 "layout_id": LAYOUT_ID,
                 "native_receipt_sha256": digest(native_raw)}
    for owner, value in experts.items():
        updated = deepcopy(value)
        updated.update(compiler_id=COMPILER, workspace=workspace)
        new_experts[owner] = updated

    put(stage / "specialization.json", specialization)
    put(stage / "native-receipt.json", native)
    put(package / "plan.json", plan)
    put(package / "resident/index.json", new_resident)
    for owner, value in new_experts.items():
        put(package / "experts" / owner / "index.json", value)
    for artifact in old_root["artifacts"]:
        if artifact["role"] == "random-access-index":
            relative = artifact["relative_path"]
            put(package / relative, json.loads(read(source_package / relative)))

    root = deepcopy(old_root)
    root.update(compiler_id=COMPILER, identity=plan["identity"])
    root["plan"]["index_sha256"] = plan_sha
    root["resident"]["index_sha256"] = digest(encoded(new_resident))
    for item in root["experts"]:
        item["index_sha256"] = digest(encoded(new_experts[item["owner"]]))
    put(package / "model.index.json", root)
    root_sha = digest(encoded(root))

    binding = _binding(package, root_sha, source_binding)
    put(stage / "binding.json", binding.to_dict())
    validate_model_binding(package, binding,
                           expected_model_index_sha256=root_sha)
    validate_model_binding(source_package, source_binding,
                           expected_model_index_sha256=SOURCE_ROOT_SHA)

    activation = json.loads(read(source / "activation.json"))
    activation.update(target=plan["identity"], model_index_sha256=root_sha)
    put(stage / "activation.json", activation)
    admitted = validate_model_activation(
        load_model_activation_manifest(stage / "activation.json"))
    result = {
        "model_index_sha256": root_sha,
        "plan_sha256": plan_sha,
        "reused_verified_payload_bytes": sum(
            item.content_bytes for item in binding.files
            if item.content_bytes > LARGE_FILE),
        "activation": admitted.to_dict(),
        "complete_model_executed": False,
    }
    put(stage / "publication.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-stage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--build-plan", type=Path, required=True)
    parser.add_argument("--native-receipt", type=Path, required=True)
    print(json.dumps(run(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
