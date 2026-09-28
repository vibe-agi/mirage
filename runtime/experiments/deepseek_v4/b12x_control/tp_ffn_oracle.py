"""Offline TP2 FFN reference: pinned B12X and official stage-1 FP8 kernels.

Executes both rank shards independently on one GPU. This is a bounded numerical
Oracle, not an online runtime or an end-to-end vLLM quality claim.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[3] /
                       "backends/deepgemm_aot/tools"))
import aot_freeze_support as aot
from owner_split_probe import make_packed_tp_rank, packed_launch
from b12x.moe.fused.w4a16.prepare import make_w4a16_packed_buffers
import b12x.moe.fused.w4a16.prepare as prepare
import b12x.moe.fused.w4a16.kernel as w4a16


OFFICIAL_KERNEL_SHA = "59b325083d7103975cba025bd0d60ea343bb82d8fff53088afb7c04bd380c0c2"
OFFICIAL_MODEL_SHA = "c0c19e6c9fa439bac7fbb1c5bc1868232dfd5aa2f439a548d0e33dcc2a9edd3f"


def raw(tensor):
    return tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def run(args):
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("Oracle output must be new")
    source = args.model / "inference/kernel.py"
    if aot.file_sha256(source) != OFFICIAL_KERNEL_SHA:
        raise ValueError("official kernel source differs")
    original = source.read_bytes()
    pattern = b"T.Pipelined(K_iters, num_stages=4)"
    if original.count(pattern) != 1:
        raise ValueError("FP8 pipeline patch site differs")
    patched = original.replace(pattern, b"T.Pipelined(K_iters, num_stages=1)")
    receipt = json.loads((args.input / "receipt.json").read_bytes())
    layer_id = receipt.get("layer_id", 0)
    if type(layer_id) is not int or not 0 <= layer_id < 43:
        raise ValueError("bounded TP2 layer ID differs")
    artifacts = {item["role"]: item for item in receipt["artifacts"]}

    def frozen(role, dtype, shape):
        payload = (args.input / f"{role}.bin").read_bytes()
        if aot.sha256(payload) != artifacts[role]["sha256"]:
            raise ValueError(f"input artifact differs: {role}")
        return torch.frombuffer(bytearray(payload), dtype=dtype).reshape(shape).cuda()

    hidden = frozen("input_bf16", torch.bfloat16, (1, 4096))
    ids = frozen("route_ids_i32", torch.int32, (1, 6))
    weights = frozen("route_weights_fp32", torch.float32, (1, 6))
    token = frozen("token_i64", torch.int64, (1,))
    values = {"input_bf16": hidden, "token_i64": token,
              "route_ids_i32": ids, "route_weights_fp32": weights}
    index = json.loads((args.model / "model.safetensors.index.json").read_bytes())["weight_map"]
    source_hashes = {}

    def weight(projection, kind):
        name = f"layers.{layer_id}.ffn.shared_experts.{projection}.{kind}"
        dtype = torch.float8_e4m3fn if kind == "weight" else torch.float8_e8m0fnu
        with safe_open(args.model / index[name], framework="pt", device="cpu") as shard:
            value = shard.get_tensor(name).view(dtype).cuda()
        source_hashes[name] = aot.sha256(raw(value))
        return value

    source_weights = {f"{p}.{k}": weight(p, k)
                      for p in ("w1", "w2", "w3") for k in ("weight", "scale")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".tp-ffn-oracle-", dir=args.output.parent))
    try:
        kernel_path = stage / "kernel_stage1.py"
        kernel_path.write_bytes(patched)
        spec = importlib.util.spec_from_file_location("v4_tp2_shared_reference", kernel_path)
        kernel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kernel)
        torch.set_default_dtype(torch.bfloat16)
        q, scale = kernel.act_quant(hidden, 128, "ue8m0", torch.float8_e8m0fnu)
        routed, shared = [], []
        for rank in (0, 1):
            prepared = make_packed_tp_rank(args.package, layer_id, ids.flatten(), rank)
            buffers = make_w4a16_packed_buffers(
                prepared, m=1, topk=6, dtype=torch.bfloat16, device=hidden.device)
            packed_launch(hidden, prepared, ids, weights, buffers)
            first = raw(buffers.output)
            packed_launch(hidden, prepared, ids, weights, buffers)
            if raw(buffers.output) != first:
                raise RuntimeError("packed routed reference is not repeatable")
            routed.append(buffers.output.clone())
            del buffers, prepared

            def project(projection, x, xscale):
                w, s = (source_weights[f"{projection}.{kind}"]
                        for kind in ("weight", "scale"))
                if projection == "w2":
                    w = w[:, rank * 1024:(rank + 1) * 1024].contiguous()
                    s = s[:, rank * 8:(rank + 1) * 8].contiguous()
                else:
                    w = w[rank * 1024:(rank + 1) * 1024].contiguous()
                    s = s[rank * 8:(rank + 1) * 8].contiguous()
                output = torch.empty((1, w.shape[0]), dtype=torch.bfloat16, device="cuda")
                launch = kernel.fp8_gemm_kernel(w.shape[0], w.shape[1], scale_dtype=kernel.FE8M0)
                for _ in range(2):
                    launch(x, w, output, xscale, s)
                first = raw(output)
                launch(x, w, output, xscale, s)
                if raw(output) != first:
                    raise RuntimeError(f"shared {projection} reference is not repeatable")
                return output

            gate, up = project("w1", q, scale), project("w3", q, scale)
            gate = gate.float().clamp(max=10)
            activation = (gate / (1 + torch.exp(-gate)) *
                          up.float().clamp(-10, 10)).bfloat16()
            aq, asc = kernel.act_quant(activation, 128, "ue8m0", torch.float8_e8m0fnu)
            shared.append(project("w2", aq, asc))
            values[f"rank{rank}_shared_bf16"] = shared[-1]
            values[f"rank{rank}_routed_bf16"] = routed[-1]
            values[f"rank{rank}_routed_fp32"] = routed[-1].float()
        values["routed_fp32"] = routed[0].float() + routed[1].float()
        values["shared_bf16"] = (shared[0].float() + shared[1].float()).bfloat16()
        values["ffn_bf16"] = (values["routed_fp32"] +
                              values["shared_bf16"].float()).bfloat16()
        local = [(r.float() + s.float()).bfloat16() for r, s in zip(routed, shared)]
        values["local_reduce_ffn_bf16"] = (local[0].float() + local[1].float()).bfloat16()
        layer_receipt_sha = None
        if args.layer_reference is not None:
            if aot.file_sha256(args.model / "inference/model.py") != OFFICIAL_MODEL_SHA:
                raise ValueError("official model source differs")
            layer_receipt = (args.layer_reference / "receipt.json").read_bytes()
            layer_receipt_sha = aot.sha256(layer_receipt)
            for item in json.loads(layer_receipt)["artifacts"]:
                role = item["role"]
                if not role or Path(role).name != role or role in {".", ".."}:
                    raise ValueError("unsafe layer artifact role")
                payload = (args.layer_reference / f"{role}.bin").read_bytes()
                if (len(payload) != item["bytes"] or
                        aot.sha256(payload) != item["sha256"]):
                    raise ValueError(f"layer artifact differs: {role}")
                if role in values:
                    if raw(values[role]) != payload:
                        raise ValueError(f"layer/FFN boundary differs: {role}")
                else:
                    dtype = getattr(torch, item["dtype"].removeprefix("torch."))
                    values[role] = torch.frombuffer(
                        bytearray(payload), dtype=dtype).reshape(item["shape"]).cuda()
            if raw(values["ffn_input_bf16"]) != raw(hidden):
                raise ValueError("layer/FFN input differs")
            # Reuse the pinned official method, not Mirage's HC implementation.
            sys.path.insert(0, str(args.model / "inference"))
            sys.modules["kernel"] = kernel
            import model as official
            for branch, output in (("ffn_bf16", "layer_output_bf16"),
                                   ("local_reduce_ffn_bf16",
                                    "local_reduce_layer_output_bf16")):
                values[output] = official.Block.hc_post(
                    None, values[branch].reshape(1, 1, 4096),
                    values["ffn_residual_bf16"], values["ffn_post_fp32"],
                    values["ffn_comb_fp32"])
        rows = []
        for role, value in values.items():
            payload = raw(value)
            (stage / f"{role}.bin").write_bytes(payload)
            rows.append({"role": role, "bytes": len(payload),
                         "shape": list(value.shape), "dtype": str(value.dtype),
                         "sha256": aot.sha256(payload)})
        result = {"schema_version": 1, "kind": "deepseek-v4-tp2-ffn-reference",
                  "scope": f"layer{layer_id}; B12X packed TP2 routed + official stage1 FP8 shared",
                  "layer_id": layer_id, "position": receipt.get("position", 0),
                  "input_receipt_sha256": aot.file_sha256(args.input / "receipt.json"),
                  "source_kernel_sha256": OFFICIAL_KERNEL_SHA,
                  "layer_reference_receipt_sha256": layer_receipt_sha,
                  "source_model_sha256": OFFICIAL_MODEL_SHA if layer_receipt_sha else None,
                  "patched_kernel_sha256": aot.sha256(patched),
                  "b12x": {"version": importlib.metadata.version("b12x"),
                            "kernel_sha256": aot.file_sha256(Path(w4a16.__file__)),
                            "prepare_sha256": aot.file_sha256(Path(prepare.__file__))},
                  "source_shared_tensors": source_hashes,
                  "source_expert_index_sha256": aot.file_sha256(args.package / "model/experts/index.json"),
                  "script_sha256": aot.file_sha256(Path(__file__)), "artifacts": rows}
        (stage / "receipt.json").write_bytes(aot.canonical_json(result) + b"\n")
        stage.chmod(0o755)
        aot.publish_staging_directory(stage, args.output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "package", "input", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer-reference", type=Path)
    run(parser.parse_args())
