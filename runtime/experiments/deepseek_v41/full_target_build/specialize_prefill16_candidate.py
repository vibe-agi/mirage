"""Specialize a C16 candidate or qualified Package over verified C1 payloads."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from mirage.adapters.deepseek_v41_plan import (
    compile_deepseek_v41_text_plan,
    deepseek_v41_workspace_bytes,
)
from mirage.model_activation import (
    load_model_activation_manifest,
    validate_model_activation,
)
from mirage.model_binding import (
    load_model_binding_receipt,
    validate_model_binding,
)
from runtime.experiments.deepseek_v41.full_target_build.build_package import (
    _definition,
)
from runtime.experiments.deepseek_v41.full_target_build.specialize_prefill2 import (
    SOURCE_EXPERT_SHA,
    SOURCE_PLAN_SHA,
    SOURCE_RESIDENT_SHA,
    SOURCE_ROOT_SHA,
    _binding,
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

COMPILER = "mirage.deepseek_v41.prefill_c16_candidate_specializer.v1"
ORACLE_RECEIPT_SHA = "a92f89894032d4136c9ee8528bc5a71ef170c117e1846bf472bdcc40087dce8c"
GLUE_CUBIN_SHA = "273b24f82f51f4f37c587a9af2e1458b1c6810bd382bb92fedc39716b703d732"
C16_GLUE_CUBIN_SHA = "fe6674afa980226d4f96b7d2f06eeea5bce04ff9dc4ccd120322f50c298f957f"
C16_QUALIFICATION_RECEIPT_SHA = "078d3d8c7deeba6b17e3aac235935b655cc9390bbd3c4e4e77274fe3c1df860e"
LAYOUT_ID = "deepseek-v41-full-tp2-prefill-c16-serial-m1-v1"


def run(args: argparse.Namespace) -> dict[str, object]:
    source = args.source_stage.resolve(strict=True)
    stage = args.output.resolve(strict=True)
    package = stage / "model"
    source_package = source / "model"
    require(source != stage and not stage.is_relative_to(source) and package.is_dir(),
            "C16 candidate requires a separate mounted output tree")

    source_binding = load_model_binding_receipt(source / "binding.json")
    validate_model_binding(source_package, source_binding,
                           expected_model_index_sha256=SOURCE_ROOT_SHA)
    old_root_raw = read(source_package / "model.index.json")
    old_plan_raw = read(source_package / "plan.json")
    old_resident_raw = read(source_package / "resident/index.json")
    require(digest(old_root_raw) == SOURCE_ROOT_SHA and
            digest(old_plan_raw) == SOURCE_PLAN_SHA and
            digest(old_resident_raw) == SOURCE_RESIDENT_SHA,
            "C1 source Package identity differs")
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
            "C1 Package does not reproduce from the frozen Adapter")
    plan = compile_deepseek_v41_text_plan(
        contract, model_id=MODEL, revision=REVISION,
        tokenizer_sha256=old_plan["identity"]["tokenizer_sha256"],
        workspace_bytes=deepseek_v41_workspace_bytes(16),
        max_positions=old_plan["limits"]["max_positions"], max_sessions=1,
        target_sm="sm_121", token_capacity=16)
    require(plan["resident_operands"] == old_plan["resident_operands"] and
            plan["routed_domains"] == old_plan["routed_domains"],
            "C16 specialization changed weights or Expert topology")

    oracle_raw = read(args.oracle_receipt.resolve())
    oracle = json.loads(oracle_raw)
    require(digest(oracle_raw) == ORACLE_RECEIPT_SHA and
            oracle["kind"] ==
                "deepseek-v41-full-batched-prefix16-official-tp2-reference" and
            oracle["model_id"] == MODEL and oracle["revision"] == REVISION and
            oracle["world_size"] == 2 and len(oracle["token_ids"]) == 16,
            "official C16 Oracle receipt differs")
    plan_sha = digest(encoded(plan))
    candidate = {
        "schema_version": 1,
        "kind": "deepseek-v41-prefill-c16-native-candidate",
        "compiler_id": COMPILER,
        "model_id": MODEL,
        "revision": REVISION,
        "target_sm": "sm_121",
        "token_capacity": 16,
        "source_model_index_sha256": SOURCE_ROOT_SHA,
        "source_plan_sha256": SOURCE_PLAN_SHA,
        "new_plan_sha256": plan_sha,
        "official_oracle_receipt_sha256": ORACLE_RECEIPT_SHA,
        "glue_cubin_sha256": GLUE_CUBIN_SHA,
        "c16_glue_cubin_sha256": C16_GLUE_CUBIN_SHA,
        "weights_repacked": False,
        "complete_model_numeric_qualified": False,
    }
    candidate_sha = digest(encoded(candidate))

    new_resident = deepcopy(resident)
    new_resident.update(compiler_id=COMPILER, identity=plan["identity"],
                        plan_sha256=plan_sha,
                        build_contract_sha256=candidate_sha)
    candidate_experts = {}
    workspace = {"bytes_per_token": 52_480, "max_tokens": 16,
                 "layout_id": LAYOUT_ID,
                 "native_receipt_sha256": candidate_sha}
    for owner, value in experts.items():
        updated = deepcopy(value)
        updated.update(compiler_id=COMPILER, workspace=workspace)
        candidate_experts[owner] = updated

    candidate_root = deepcopy(old_root)
    candidate_root.update(compiler_id=COMPILER, identity=plan["identity"])
    candidate_root["plan"]["index_sha256"] = plan_sha
    candidate_root["resident"]["index_sha256"] = digest(encoded(new_resident))
    for item in candidate_root["experts"]:
        item["index_sha256"] = digest(encoded(candidate_experts[item["owner"]]))
    candidate_root_sha = digest(encoded(candidate_root))

    qualification = None
    qualification_sha = None
    if args.native_receipt is not None:
        qualification_raw = read(args.native_receipt.resolve())
        qualification = json.loads(qualification_raw)
        qualification_sha = digest(qualification_raw)
        require(isinstance(qualification, dict),
                "qualified native C16 receipt must be an object")
        qualified_package = qualification.get("candidate_package", {})
        require(isinstance(qualified_package, dict),
                "qualified native C16 candidate identity is invalid")
        require(
            qualification_sha == C16_QUALIFICATION_RECEIPT_SHA and
            qualification.get("kind") ==
                "deepseek-v41-prefill-c16-native-canonical-qualified" and
            qualification.get("model_id") == MODEL and
            qualification.get("revision") == REVISION and
            qualification.get("target_sm") == "sm_121" and
            qualification.get("token_capacity") == 16 and
            qualification.get("deterministic_canonical_execution_qualified") is True and
            qualification.get("complete_model_executed") is True and
            qualification.get("complete_model_numeric_qualified") is True and
            qualified_package.get("model_index", {}).get("sha256") ==
                candidate_root_sha and
            qualified_package.get("plan", {}).get("sha256") == plan_sha and
            qualified_package.get("candidate_receipt", {}).get("sha256") ==
                candidate_sha,
            "qualified native C16 receipt differs")

    new_experts = candidate_experts
    root = candidate_root
    if qualification_sha is not None:
        new_experts = {}
        for owner, value in candidate_experts.items():
            updated = deepcopy(value)
            updated["workspace"] = deepcopy(value["workspace"])
            updated["workspace"]["native_receipt_sha256"] = qualification_sha
            new_experts[owner] = updated
        root = deepcopy(candidate_root)
        for item in root["experts"]:
            item["index_sha256"] = digest(encoded(new_experts[item["owner"]]))

    put(stage / "candidate-receipt.json", candidate)
    if qualification is not None:
        put(stage / "qualification-receipt.json", qualification)
    put(package / "plan.json", plan)
    put(package / "resident/index.json", new_resident)
    for owner, value in new_experts.items():
        put(package / "experts" / owner / "index.json", value)
    for artifact in old_root["artifacts"]:
        if artifact["role"] == "random-access-index":
            relative = artifact["relative_path"]
            put(package / relative,
                json.loads(read(source_package / relative)))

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
        "candidate_receipt_sha256": candidate_sha,
        "activation": admitted.to_dict(),
        "complete_model_executed": qualification is not None,
        "complete_model_numeric_qualified": qualification is not None,
    }
    if qualification_sha is not None:
        result["qualification_receipt_sha256"] = qualification_sha
    put(stage / "publication.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-stage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--build-plan", type=Path, required=True)
    parser.add_argument("--oracle-receipt", type=Path, required=True)
    parser.add_argument("--native-receipt", type=Path)
    print(json.dumps(run(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
