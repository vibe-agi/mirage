"""Offline official shared-MLP Oracle; never imported by the native Runtime.

Loads only the six official shared-Expert source tensors, finalizes the actual
DeepseekV2MLP, proves its four final operands equal the existing Bridge fixture,
then captures actual module calls. No routed glue or handwritten SwiGLU is used.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_RUNTIME = _HERE.parents[2]
_EXPERIMENTS = _RUNTIME / "experiments" / "glm_moe_dsa"
for _entry in (
    _HERE.parents[1] / "deepgemm_aot" / "tools",
    _EXPERIMENTS,
    _EXPERIMENTS / "bridge_fixture",
):
    sys.path.insert(0, str(_entry))

from aot_freeze_support import (
    AotFreezeError,
    artifact_receipt,
    canonical_json,
    file_sha256,
    publish_staging_directory,
    require_git_revision,
    sha256,
)
from freezer import (
    CONFIG_SHA256,
    INDEX_SHA256,
    MODEL_ID,
    MODEL_REVISION,
    REFERENCE_IMAGE_ID,
    VLLM_REVISION,
    canonical_sha256,
    verify_bridge_fixture,
)

VIEW_PARAMETERS = {
    "resident.layer.3.shared.gate_up.weight": "gate_up_proj.weight",
    "resident.layer.3.shared.gate_up.inverse_scale": "gate_up_proj.weight_scale_inv",
    "resident.layer.3.shared.down.weight": "down_proj.weight",
    "resident.layer.3.shared.down.inverse_scale": "down_proj.weight_scale_inv",
}
SOURCE_HASHES = {
    "csrc/libtorch_stable/activation_kernels.cu": "4b9339f37553bc6f1f369a2c4b2a2222536f638e73b61c9d5bda87d3a4e478d7",
    "csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu": "1ad4e18b627643a32108a40219e21e7fd517aee5ff82f04f3ff7e5e282f34105",
    "vllm/model_executor/models/deepseek_v2.py": "58d8916458de7c6f73b40bfef9d2f57bdd6fa0fb79be9e269331af6e66149fe2",
    "vllm/model_executor/layers/activation.py": "157cb7610fba4237350daf7ec3b58c34c7f3fb38de8ff7b9e55584a69ca475c3",
    "vllm/model_executor/layers/quantization/input_quant_fp8.py": "b16ee19f3f75affbaad6feb2099583932f8e4d5c51616b84d8aa5316a72b6ef2",
    "vllm/model_executor/kernels/linear/scaled_mm/deep_gemm.py": "26268c14b1597a0f733a0cc408cfc39b3f0b3454fa50e30098e15e86f47955b8",
    "vllm/model_executor/kernels/linear/scaled_mm/BlockScaledMMLinearKernel.py": "26807d4a0a78dbbdcb5724c15905f3a39007924f858494cce9e88953e4cbbc76",
    "vllm/model_executor/layers/quantization/utils/fp8_utils.py": "ba29e79fa8ef4060b49111257550643223dbc8047ccde09ca66cb601d279bd90",
}
OUTPUT_BYTES = {
    "input_fp8": 6144,
    "input_scale_i32": 192,
    "gate_up_bf16": 8192,
    "activation_bf16": 4096,
    "activation_fp8": 2048,
    "activation_scale_i32": 64,
    "shared_output": 12288,
    "combined_output": 12288,
}


def require(value: bool, reason: str) -> None:
    if not value:
        raise AotFreezeError(reason)


def contiguous_bytes(value: Any) -> bytes:
    import torch

    return value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def physical_bytes(value: Any) -> bytes:
    import torch

    require(value.storage_offset() == 0, "final weight storage offset differs")
    span = 1 + sum((n - 1) * s for n, s in zip(value.shape, value.stride()))
    raw = torch.as_strided(value, (span,), (1,), storage_offset=0)
    return contiguous_bytes(raw)


def verify_sources(source_root: Path, installed_root: Path) -> None:
    require_git_revision(source_root, VLLM_REVISION, "vLLM")
    for relative, digest in SOURCE_HASHES.items():
        require(
            file_sha256(source_root / relative) == digest,
            f"pinned shared source differs: {relative}",
        )
        if relative.startswith("vllm/"):
            require(
                file_sha256(installed_root / relative) == digest,
                f"installed shared callable differs: {relative}",
            )


def source_shard(model_root: Path, name: str) -> Path:
    require(
        name not in ("", ".", "..") and "/" not in name and "\\" not in name,
        "source shard is not an indexed basename",
    )
    # HF snapshots legitimately link into ../.. /blobs. Resolve only offline;
    # the pinned index and every consumed tensor's digest remain mandatory.
    filename = (model_root / name).resolve(strict=True)
    require(filename.is_file(), "source shard is not a regular file")
    return filename


def _load_shared(mlp: Any, model_root: Path, fixture: dict[str, Any]) -> None:
    from safetensors import safe_open

    source_rows: dict[str, dict[str, Any]] = {}
    for view_id in VIEW_PARAMETERS:
        for row in fixture["resident_views"][view_id]["sources"]:
            if row["name"] in source_rows:
                require(source_rows[row["name"]] == row, "source provenance disagrees")
            source_rows[row["name"]] = row
    require(len(source_rows) == 6, "shared source set is not exactly six tensors")
    index = json.loads((model_root / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    parameters = dict(mlp.named_parameters())
    for name, row in sorted(source_rows.items()):
        prefix = "model.layers.3.mlp.shared_experts."
        require(name.startswith(prefix), "non-shared source in Oracle")
        suffix = name.removeprefix(prefix)
        shard = row["shard"]
        require(
            index[name] == shard and Path(shard).name == shard,
            "source shard is not the pinned indexed basename",
        )
        filename = source_shard(model_root, shard)
        with safe_open(filename, framework="pt", device="cpu") as reader:
            source = reader.get_tensor(name)
        payload = contiguous_bytes(source)
        require(
            len(payload) == row["length"] and sha256(payload) == row["sha256"],
            f"official source content differs: {name}",
        )
        shard_id = None
        if suffix.startswith("gate_proj."):
            suffix = suffix.replace("gate_proj.", "gate_up_proj.", 1)
            shard_id = 0
        elif suffix.startswith("up_proj."):
            suffix = suffix.replace("up_proj.", "gate_up_proj.", 1)
            shard_id = 1
        parameter = parameters[suffix]
        if shard_id is None:
            parameter.weight_loader(parameter, source)
        else:
            parameter.weight_loader(parameter, source, shard_id)


def run_once(
    model_root: Path, fixture_root: Path, fixture: dict[str, Any]
) -> dict[str, bytes]:
    import layer_load_probe as support
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP
    from vllm.utils.deep_gemm import DeepGemmQuantScaleFMT
    from vllm.utils.torch_utils import set_default_torch_dtype

    require(
        DeepGemmQuantScaleFMT.from_oracle() == DeepGemmQuantScaleFMT.UE8M0,
        "Oracle did not select native packed UE8M0",
    )
    config = support._make_vllm_config(model_root, 128)
    captured: dict[str, bytes] = {}

    def capture(role: str, value: Any) -> None:
        require(role not in captured, f"shared stage ran more than once: {role}")
        captured[role] = contiguous_bytes(value)

    def quant_hook(role: str, packs: int):
        def hook(_module: Any, _args: Any, output: Any) -> None:
            q, scales = output
            require(
                tuple(scales.shape) == (1, packs) and tuple(scales.stride()) == (1, 4),
                "native quantizer packed scale layout differs",
            )
            capture(f"{role}_fp8", q)
            # Normalize only unused TMA padding. Do not replace or modify the
            # original tensor used by the actual reference GEMM.
            storage = torch.zeros(packs * 4, dtype=torch.int32, device=scales.device)
            torch.as_strided(storage, (1, packs), (1, 4)).copy_(scales)
            capture(f"{role}_scale_i32", storage)

        return hook

    with support._single_rank(config), set_current_vllm_config(config):
        with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
            mlp = DeepseekV2MLP(
                6144,
                2048,
                "silu",
                quant_config=config.quant_config,
                reduce_results=False,
                prefix="model.layers.3.mlp.shared_experts",
            )
        _load_shared(mlp, model_root, fixture)
        process_weights_after_loading(mlp, config.model_config, torch.device("cuda"))
        parameters = dict(mlp.named_parameters())
        for view_id, parameter in VIEW_PARAMETERS.items():
            value = parameters[parameter]
            row = fixture["resident_views"][view_id]
            require(
                list(value.shape) == row["shape"]
                and list(value.stride()) == row["element_strides"],
                f"native shared final layout differs: {view_id}",
            )
            payload = physical_bytes(value)
            require(
                len(payload) == row["bytes"] and sha256(payload) == row["sha256"],
                f"native shared final bytes differ: {view_id}",
            )
        handles = []
        for projection, role, packs in (
            (mlp.gate_up_proj, "input", 12),
            (mlp.down_proj, "activation", 4),
        ):
            kernel = projection.quant_method.fp8_linear
            require(
                type(kernel).__name__ == "DeepGemmFp8BlockScaledMMKernel"
                and kernel.use_deep_gemm_e8m0,
                "shared reference selected a different FP8 linear backend",
            )
            handles.append(
                kernel.quant_fp8.register_forward_hook(quant_hook(role, packs))
            )
        handles.append(
            mlp.gate_up_proj.register_forward_hook(
                lambda _m, _a, value: capture("gate_up_bf16", value[0])
            )
        )
        handles.append(
            mlp.act_fn.register_forward_hook(
                lambda _m, _a, value: capture("activation_bf16", value)
            )
        )
        try:
            hidden = (
                torch.frombuffer(
                    bytearray(
                        (
                            fixture_root / fixture["artifacts"]["ffn_input"]["file"]
                        ).read_bytes()
                    ),
                    dtype=torch.bfloat16,
                )
                .reshape(1, 6144)
                .cuda()
            )
            routed = (
                torch.frombuffer(
                    bytearray(
                        (
                            fixture_root / fixture["artifacts"]["routed_output"]["file"]
                        ).read_bytes()
                    ),
                    dtype=torch.bfloat16,
                )
                .reshape(1, 6144)
                .cuda()
            )
            with torch.no_grad():
                shared = mlp(hidden)
                combined = shared + routed
            capture("shared_output", shared)
            capture("combined_output", combined)
            torch.cuda.synchronize()
        finally:
            for handle in handles:
                handle.remove()
        del mlp, parameters
    gc.collect()
    for role, size in OUTPUT_BYTES.items():
        require(len(captured[role]) == size, f"captured stage bytes differ: {role}")
    for role in ("shared_output", "combined_output"):
        require(
            sha256(captured[role]) == fixture["artifacts"][role]["sha256"],
            f"independent shared path differs from the official Bridge {role}",
        )
    return captured


def freeze(
    model_root: Path,
    fixture_root: Path,
    expected_fixture_sha256: str,
    vllm_source: Path,
    image_binding: Path,
    output_root: Path,
) -> dict[str, Any]:
    import torch
    import vllm
    from capture_official import verify_reference_installation

    require(
        not output_root.exists() and not output_root.is_symlink(),
        "immutable output already exists",
    )
    fixture = verify_bridge_fixture(fixture_root)
    require(
        canonical_sha256(fixture) == expected_fixture_sha256,
        "fixture receipt digest differs",
    )
    require(
        file_sha256(model_root / "config.json") == CONFIG_SHA256
        and file_sha256(model_root / "model.safetensors.index.json") == INDEX_SHA256,
        "official model config/index differs",
    )
    verify_reference_installation(image_binding)
    verify_sources(vllm_source, Path(vllm.__file__).resolve().parent.parent)
    torch.cuda.set_device(0)
    require(torch.cuda.get_device_capability() == (12, 1), "Oracle requires GB10 SM121")
    torch.cuda.reset_peak_memory_stats()
    first = run_once(model_root, fixture_root, fixture)
    second = run_once(model_root, fixture_root, fixture)
    require(first == second, "two independent shared model loads disagree")
    require(
        torch.cuda.max_memory_allocated() <= 96 * 1024**3,
        "Oracle memory ceiling exceeded",
    )
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="shared-oracle-", dir=output_root.parent
    ) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        for role, payload in first.items():
            (staging / f"{role}.raw").write_bytes(payload)
        report: dict[str, Any] = {
            "schema_version": 1,
            "kind": "mirage-glm-shared-m1-upstream-oracle",
            "status": "reference-frozen-not-native-accepted",
            "fixture_sha256": expected_fixture_sha256,
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "layer_id": 3,
            "reference_image_id": REFERENCE_IMAGE_ID,
            "vllm_revision": VLLM_REVISION,
            "source_sha256": SOURCE_HASHES,
            "oracle_script_sha256": file_sha256(Path(__file__)),
            "source_to_final_operand_equality": True,
            "independent_loads": 2,
            "bitwise_repeatable": True,
            "semantics": "actual DeepseekV2MLP.forward / SiluAndMul / native QuantFP8 / DeepGEMM",
            "scale_padding": "unused TMA rows normalized to zero, live native tensor unmodified",
            "artifacts": {
                role: artifact_receipt(role, f"{role}.raw", staging)
                for role in OUTPUT_BYTES
            },
        }
        (staging / "oracle.json").write_bytes(canonical_json(report) + b"\n")
        publish_staging_directory(staging, output_root)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--fixture-root", type=Path, required=True)
    parser.add_argument("--expected-fixture-sha256", required=True)
    parser.add_argument("--vllm-source", type=Path, required=True)
    parser.add_argument(
        "--image-binding",
        type=Path,
        default=_RUNTIME.parent / "reports/glm53-753b-vllm-reference-image.json",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        freeze(
            args.model_root,
            args.fixture_root,
            args.expected_fixture_sha256,
            args.vllm_source,
            args.image_binding,
            args.output_root,
        )
    except (AotFreezeError, OSError, ValueError) as error:
        parser.exit(1, f"shared Oracle failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
