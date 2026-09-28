"""Specialize only control metadata; independently copy unchanged final weights.

Single-writer offline experiment. No hardlinks (they stale old ctime Bindings),
source weight finalization, old receipt mutation, or new Runtime/schema.
"""
import argparse
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path

import build_package as control
from mirage.adapters.qwen3_moe_fp8_contract import inspect_qwen3_moe_fp8
from mirage.adapters.qwen3_moe_plan import compile_qwen3_moe_model_plan
from mirage.inspection import inspect_model
from mirage.io_reader import BufferedPreadReader
from mirage.model_activation import load_model_activation_manifest, validate_model_activation
from mirage.model_binding import bind_model_package, load_model_binding_receipt, validate_model_binding
from mirage.model_package import describe_model_package_files

SOURCE_ROOT_SHA = "20801f9e4f12f9d5524775e6ac1f6c0cac33b19ac70cd714a7358eff3d0ab6fe"
SOURCE_PLAN_SHA = "9e4d316306ad57ea00386192b92c27c365367e94777ff833276a66ed8c8a19fb"
COMPILER = "mirage.qwen3-token-capacity-specializer.v1"


def proofs(root):
    # This admits the retained bounded runs, not arbitrary self-reported
    # success or complete-model qualification. Keep receipt bytes unchanged.
    def fields(value, expected, label):
        control.require(isinstance(value, dict) and all(
            key in value and type(value[key]) is type(item) and value[key] == item
            for key, item in expected.items()), label + " proof fields differ")

    result = {}
    for name, tokens in (("routed-65.json", 65), ("routed-1024.json", 1024),
                         ("qkv.json", 1024), ("attention_output.json", 1024)):
        raw = control.read(root / name)
        value = json.loads(raw)
        expected = {"bit_exact": True, "capacity": 1024, "tokens": tokens,
                    "readonly_unchanged": True, "guards_and_exact_allocations": True}
        if name.startswith("routed-"):
            expected.update(workspace_bytes=45920256, launches=6, unique_experts=8,
                            grouped_gemms_per_forward=16, inactive_tail_unchanged=True,
                            full_model_passed=False)
        else:
            workspace, scale_bytes = (2113536, 16384) if name == "qkv.json" else (4227072, 32768)
            expected.update(projection=name.removesuffix(".json"), workspace_bytes=workspace,
                            complete_input_scale_bytes=scale_bytes, launches=8, model_numeric_gate_passed=False)
        fields(value, expected, name)
        result[name] = control.sha(raw)
    raw = control.read(root / "gqa-batch.json")
    value = json.loads(raw)
    fields(value, {"kv_and_tails_equal": True, "invalid_extents_rejected": True,
                   "complete_model_qualified": False,
                   "fa2_sha256": "ce892780f34828fb84b9f22c866566cfa09bb2825ba553bc22b984704121638d"}, "GQA")
    cases = value.get("cases")
    extents = ((0, 1024), (17, 65), (8190, 2), (8191, 1))
    control.require(isinstance(cases, list) and len(cases) == len(extents), "GQA positive case closure differs")
    for case, (position, tokens) in zip(cases, extents):
        fields(case, {"position": position, "tokens": tokens, "elements": tokens * 4096,
                      "matching_bf16": tokens * 4096, "max_abs": 0.0}, "GQA positive case")
    result["gqa-batch.json"] = control.sha(raw)
    basic_references = {
        17: "c1f54982b8e86a98b533bb4a1f4160095934c74ea9be9291037bff08b03cd569",
        1024: "fe3b92f1f8a2007a01bf977a3a54ed935517c4c25528c663c9f0dc75c151c247",
        1: "77b1e2b733da6c1f7e51a7fa8d9f247e6e0924d236a7a6cd7dc2bd5486063404",
    }
    # Actual comparison receipts encode the kernel case and C/T in `case`.
    # Full capacity output bytes include untouched tail; readouts are one row.
    basic_outputs = {
        "initialize_residual_rmsnorm-varying": {"output0.bin": 4194304, "state0.bin": 4194304},
        "input_residual_rmsnorm-varying": {"output0.bin": 4194304, "state0.bin": 4194304},
        "post_attention_residual_rmsnorm-varying": {"output0.bin": 4194304, "state0.bin": 4194304},
        "final_rmsnorm-varying": {"output0.bin": 4096},
        "top8-varying": {"output0.bin": 32768, "output1.bin": 32768},
        "embedding-0": {"output0.bin": 4194304},
        "greedy-first_tie": {"output0.bin": 8},
        "router_gate": {"output0.bin": 262144},
        "lm_head": {"output0.bin": 303872},
    }
    for tokens in (17, 1024, 1):
        name = f"basic-native-{tokens}/comparison.json"
        raw = control.read(root / name)
        value = json.loads(raw)
        fields(value, {"passed": True, "full_model": False,
                       "binary_sha256": "59a168b70f83d6444f5b7b88290bad6fd14216b6420abd076208ba3e23853f68",
                       "reference_sha256": basic_references[tokens]}, name)
        expected_cases = {f"{case}-c1024-t{tokens}": outputs for case, outputs in basic_outputs.items()}
        cases = value.get("cases")
        control.require(isinstance(cases, list) and len(cases) == len(expected_cases),
                        "Basic kernel case closure differs")
        seen_cases = set()
        for case in cases:
            fields(case, {"passed": True, "exit": 0}, "Basic case")
            case_id = case.get("case")
            control.require(isinstance(case_id, str) and case_id in expected_cases and case_id not in seen_cases,
                            "Basic kernel ID/capacity/tokens are missing, duplicated or differ")
            seen_cases.add(case_id)
            expected_outputs = expected_cases[case_id]
            checks = case.get("checks")
            control.require(isinstance(checks, list) and len(checks) == len(expected_outputs),
                            "Basic complete output file set differs")
            seen_outputs = set()
            for check in checks:
                control.require(isinstance(check, dict), "Basic output check is not an object")
                file_id = check.get("file")
                control.require(isinstance(file_id, str) and file_id in expected_outputs and file_id not in seen_outputs,
                                "Basic output file is missing, duplicated or differs")
                seen_outputs.add(file_id)
                fields(check, {"bytes": expected_outputs[file_id], "equal": True, "first_different_byte": None},
                       "Basic output")
                expected_sha = check.get("expected_sha256")
                control.require(isinstance(expected_sha, str) and len(expected_sha) == 64 and
                                all(c in "0123456789abcdef" for c in expected_sha) and
                                check.get("actual_sha256") == expected_sha, "Basic output byte hashes differ")
        result[name] = control.sha(raw)
    return result


def copy_pack(source, destination, expected_hash, expected_bytes):
    """New inode, stable opened source FD, bounded copy, verified bytes, fsync."""
    partial = destination.with_suffix(destination.suffix + ".partial")
    control.require(not destination.exists() and not destination.is_symlink(),
                    "refusing to replace an existing pack destination")
    digest = hashlib.sha256()
    with closing(BufferedPreadReader(source)) as reader:
        control.require(reader.identity.size == expected_bytes, "source pack extent changed")
        with partial.open("xb") as target:
            for offset in range(0, expected_bytes, 8 * 1024**2):
                raw = reader.read_exact(offset, min(8 * 1024**2, expected_bytes-offset), str(source))
                control.require(target.write(raw) == len(raw), "short unchanged-weight copy")
                digest.update(raw)
            reader.verify_unchanged()
            control.require(digest.hexdigest() == expected_hash, "source weight content changed")
            target.flush(); os.fsync(target.fileno())
            observed = os.fstat(target.fileno())
            original = source.stat()
            control.require((observed.st_dev, observed.st_ino) != (original.st_dev, original.st_ino),
                            "new control must not share a hardlinked inode")
    partial.rename(destination)
    directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def run(args):
    old = args.source_stage.resolve(strict=True)
    stage = args.output.absolute()
    control.require(not stage.exists() and not stage.is_relative_to(old) and
                    all(not p.is_symlink() for p in (stage, *stage.parents)) and stage.parent.is_dir(),
                    "specialization needs a fresh independent output directory")
    evidence = proofs(args.proof_root)
    source_package = old / "model"
    old_root_raw = control.read(source_package / "model.index.json")
    old_plan_raw = control.read(source_package / "plan.json")
    control.require(control.sha(old_root_raw) == SOURCE_ROOT_SHA and control.sha(old_plan_raw) == SOURCE_PLAN_SHA,
                    "original complete control identity differs")
    old_root, old_plan = json.loads(old_root_raw), json.loads(old_plan_raw)
    # Native admission uses this same portable descriptor layer. Checking the
    # original Binding ensures all old file identities remain usable as well.
    old_binding = load_model_binding_receipt(old / "binding.json")
    validate_model_binding(source_package, old_binding, expected_model_index_sha256=SOURCE_ROOT_SHA)
    describe_model_package_files(source_package)
    config_raw = control.read(args.model_source / "config.json")
    control.require(control.sha(config_raw) == control.CONFIG_SHA and
                    control.sha(control.read(args.model_source / "model.safetensors.index.json")) == control.INDEX_SHA,
                    "official source metadata changed")
    inspection = replace(inspect_model(args.model_source, hash_router=False), model_id=control.MODEL, revision=control.REVISION)
    family = inspect_qwen3_moe_fp8(json.loads(config_raw), inspection)
    shared = dict(model_id=control.MODEL, revision=control.REVISION,
                  tokenizer_sha256=old_plan["identity"]["tokenizer_sha256"])
    control.require(compile_qwen3_moe_model_plan(family, **shared, routed_workspace_bytes=2475776) == old_plan,
                    "source does not reproduce the original complete Plan")
    plan = compile_qwen3_moe_model_plan(family, **shared, routed_workspace_bytes=45920256, token_capacity=1024)
    control.require(plan["resident_operands"] == old_plan["resident_operands"] and
                    plan["routed_domains"] == old_plan["routed_domains"], "weight/Expert topology changed")
    resident_raw = control.read(source_package / "resident/index.json")
    expert_raw = control.read(source_package / "experts/index.json")
    resident, expert = json.loads(resident_raw), json.loads(expert_raw)
    workspace = {"bytes_per_token": 44844, "max_tokens": 1024, "layout_id": "qwen3-token-bucket-c1024-v1"}
    contract = {"schema_version": 1, "compiler_id": COMPILER,
        "source_model_index_sha256": SOURCE_ROOT_SHA, "source_plan_sha256": SOURCE_PLAN_SHA,
        "source_resident_index_sha256": control.sha(resident_raw), "source_expert_index_sha256": control.sha(expert_raw),
        "source_resident_build_contract_sha256": resident["build_contract_sha256"],
        "resident_pack_sha256": resident["pack_sha256"], "expert_pack_sha256": expert["pack_sha256"],
        "source_expert_workspace": expert["workspace"], "new_expert_workspace": workspace,
        "new_plan_sha256": control.sha(control.encoded(plan)), "bounded_native_proofs": evidence,
        "specializer_source_sha256": control.sha(control.read(Path(__file__).resolve())),
        "weights_repacked": False, "complete_model_numeric_qualified": False}
    contract_hash = control.sha(control.encoded(contract))
    new_resident, new_expert = deepcopy(resident), deepcopy(expert)
    new_resident.update(compiler_id=COMPILER, identity=plan["identity"], plan_sha256=contract["new_plan_sha256"],
                        build_contract_sha256=contract_hash)
    new_expert.update(compiler_id=COMPILER, workspace=workspace)
    for name, before, after, allowed in (("Resident", resident, new_resident,
            {"compiler_id", "identity", "plan_sha256", "build_contract_sha256"}),
            ("Expert", expert, new_expert, {"compiler_id", "workspace"})):
        control.require(before.keys() == after.keys() and all(before[k] == after[k] for k in before if k not in allowed),
                        name + " specialization changed immutable weight/source descriptors")
    fs = os.statvfs(stage.parent)
    needed = resident["pack_bytes"] + expert["pack_bytes"]
    control.require(fs.f_bavail * fs.f_frsize >= needed + (fs.f_blocks*fs.f_frsize*15+99)//100,
                    "independent copies exceed the disk reserve")
    package = stage / "model"
    (package / "resident").mkdir(parents=True)
    (package / "experts").mkdir()
    control.put(stage / "specialization.json", contract)
    copy_pack(source_package / "resident/resident.pack", package / "resident/resident.pack",
              resident["pack_sha256"], resident["pack_bytes"])
    copy_pack(source_package / "experts/experts.pack", package / "experts/experts.pack",
              expert["pack_sha256"], expert["pack_bytes"])
    control.put(package / "plan.json", plan)
    control.put(package / "resident/index.json", new_resident)
    control.put(package / "experts/index.json", new_expert)
    root = deepcopy(old_root)
    root.update(compiler_id=COMPILER, identity=plan["identity"])
    root["plan"]["index_sha256"] = contract["new_plan_sha256"]
    root["resident"]["index_sha256"] = control.sha(control.encoded(new_resident))
    root["experts"][0]["index_sha256"] = control.sha(control.encoded(new_expert))
    control.put(package / "model.index.json", root)
    root_hash = control.sha(control.encoded(root))
    # This performs full package-content verification before binding its actual FDs.
    bind_model_package(package, stage / "binding.json", expected_model_index_sha256=root_hash)
    activation = json.loads(control.read(old / "activation.json"))
    activation.update(target=plan["identity"], model_index_sha256=root_hash)
    control.put(stage / "activation.json", activation)
    admitted = validate_model_activation(load_model_activation_manifest(stage / "activation.json"))
    validate_model_binding(source_package, old_binding, expected_model_index_sha256=SOURCE_ROOT_SHA)
    control.require(control.sha(control.read(stage / "specialization.json")) == new_resident["build_contract_sha256"],
                    "specialization contract does not match its published digest")
    result = {"model_index_sha256": root_hash, "plan_sha256": contract["new_plan_sha256"],
              "bytes_copied_without_repack": needed, "old_binding_still_valid": True,
              "activation": admitted.to_dict(), "complete_model_executed": False}
    control.put(stage / "publication.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source-stage", "model-source", "output", "proof-root"):
        p.add_argument("--"+name, type=Path, required=True)
    print(json.dumps(run(p.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
