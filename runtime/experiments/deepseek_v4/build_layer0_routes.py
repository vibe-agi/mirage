"""Build the actual token-671 layer-0 hash routes for one static TP owner."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

from mirage.adapters.deepseek_v4_fp4 import (
    DeepseekV4Fp4ExpertBlockCompiler,
    inspect_deepseek_v4_fp4_experts,
)
from mirage.execution_build import ExecutionBuildContract, compile_execution_package
from mirage.inspection import inspect_model
from mirage.model import ExpertKey
from mirage.ownership import plan_expert_ownership
from mirage.package import verify_execution_package
from mirage.physical import build_physical_manifest
from mirage.source_reader import SourceTensorReader


def build(model: Path, output: Path, owner: str, token_id: int) -> None:
    if owner not in ("node0", "node1") or output.exists() or output.is_symlink():
        raise ValueError("owner or new output directory differs")
    config = json.loads((model / "config.json").read_bytes())
    inspection = inspect_model(model, hash_router=True)
    contract = inspect_deepseek_v4_fp4_experts(config, inspection)
    route = next(item for item in inspection.tensor_records
                 if item.name == "layers.0.ffn.gate.tid2eid")
    if (route.dtype != "I64" or
            route.shape != (config["vocab_size"], contract.top_k) or
            not 0 <= token_id < route.shape[0]):
        raise ValueError("official layer-0 hash route descriptor differs")
    with SourceTensorReader(model, inspection.shard_file_bytes, (route,)) as reader:
        payload = reader.read(route).payload
    ids = struct.unpack_from(f"<{contract.top_k}q", payload,
                             token_id * contract.top_k * 8)
    if len(set(ids)) != contract.top_k or any(not 0 <= item < contract.num_experts
                                              for item in ids):
        raise ValueError("official layer-0 route IDs differ")
    ownership = plan_expert_ownership(inspection, ("node0", "node1"))
    physical = build_physical_manifest(inspection, ownership)
    assignment = {item.expert: item.owner for item in ownership.assignments}
    keys = tuple(sorted((ExpertKey(0, int(expert)) for expert in ids
                         if assignment[ExpertKey(0, int(expert))] == owner),
                        key=lambda key: key.expert_id))
    if not keys:
        raise ValueError("selected owner has no bounded routes")
    build_contract = ExecutionBuildContract(
        compiler_id="deepseek-v4-fp4-direct-v1",
        package_kind="official-v4-layer0-owner-subset",
        scope="experts", config_sha256=contract.config_canonical_sha256,
        target_sm="sm_121", kernel_id="deepseek_v4.fp4_routed_expert.v1",
        kernel_plugin_abi=1,
        quantization_id="fp4-e2m1-ue8m0-a128-w32-v1",
        quantization={"weight": "FP4_E2M1", "scale": "F8_E8M0",
                      "activation_group": 128, "weight_group": 32},
        workspace={"bytes_per_token": 65_536, "max_tokens": 1},
    )
    package = compile_execution_package(
        physical, model, output, owner=owner, experts=keys,
        contract=build_contract,
        compile_block=DeepseekV4Fp4ExpertBlockCompiler(contract),
        checkpoint_blocks=1,
    )
    verified = verify_execution_package(output)
    print(json.dumps({"owner": owner, "token_id": token_id,
                      "route_ids": list(ids),
                      "selected_experts": [key.expert_id for key in keys],
                      "pack_sha256": package.pack_sha256,
                      "pack_bytes": package.pack_bytes,
                      "verified_views": verified.verified_tensor_views},
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--owner", choices=("node0", "node1"), required=True)
    parser.add_argument("--token-id", type=int, default=671)
    args = parser.parse_args()
    build(args.model, args.output, args.owner, args.token_id)
