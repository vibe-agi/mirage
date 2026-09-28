"""Offline original layer0 dense FFN capture; never a Mirage/native acceptance.

One authenticated BF16 input enters the unchanged DeepseekV2MLP. No layer3
fixture, random input, historical w2 freezer, or modified Oracle header is used.
Input identity is the separately audited norm->ffn receipt, not a claimed
ffn_input tensor inside the historical 65-token capture.
"""

from __future__ import annotations

import argparse
import ctypes
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

_HERE = Path(__file__).resolve().parent
_EXPERIMENTS = _HERE.parent
sys.path.insert(0, str(_EXPERIMENTS))
import attention_output_probe as projection

common, aot, qb = projection.common, projection.aot, projection.qb
_PROJECTION_HELPER_SHA256 = (
    "ffee3c2ffd514f2c351c83c12a01a494e7b2441bb837c48836aa5a3d515a7f39"
)
_MODEL_ROOT_SHA256 = "53ac677ca1087e0d546ae1a762f6f49c244e6214ef6bcccef4630012e2f9d442"
_SEQUENCE_RECEIPT_SHA256 = (
    "52c23f08dc5d8b8cd3abb5f62e305eb709a33297c6080b694ed65e4074c38b64"
)
# No CLI override can substitute invented evidence for these Main-bound pins.
_INPUT_RECEIPT_SHA256 = (
    "f787c9ecb83b51620e18f16eaac14f93f08f222d329545e36a16c4ad56cd0f1c"
)
_INPUT_SHA256 = "70a5f60c8c695b2fa775d699ea63ea45cd95a943abdc6b9ded157d29941ebc8a"
_EXPECTED_OUTPUT_SHA256 = (
    "6fd60f36bf060a29be86f8952035c9418b45e483d5650a1b86be31b0900389b1"
)
_PATH_ARGS = (
    "package",
    "model_root",
    "vllm_source",
    "deepgemm_source",
    "image_binding",
    "input_receipt",
    "input_raw",
    "output",
)
_STAGES = {"gate_up": (6144, 24576), "down": (12288, 6144)}
_WEIGHTS = (
    (
        "gate_up_weight",
        "gate_up.weight",
        "fp8_e4m3",
        1,
        [24576, 6144],
        [6144, 1],
        150994944,
        "963e9422d10edf0ff18c1cbd0d6dbfd7d96ea2a231db30e97decac3bf9540268",
    ),
    (
        "gate_up_scale",
        "gate_up.inverse_scale",
        "int32",
        4,
        [24576, 12],
        [1, 24576],
        1179648,
        "533c932f882d143405186b611343b27f3ff3260691982a72985909bc470236a6",
    ),
    (
        "down_weight",
        "down.weight",
        "fp8_e4m3",
        1,
        [6144, 12288],
        [12288, 1],
        75497472,
        "f5ff5ccc9fe570d234860774ecd982d9b53664d25a49f96bf667a6ca732e1e16",
    ),
    (
        "down_scale",
        "down.inverse_scale",
        "int32",
        4,
        [6144, 24],
        [1, 6144],
        589824,
        "f00c4eb4debefb2062d4fec6557daf70892f14c2491827cdcf48e02317b7e426",
    ),
)
_EXTRA_SOURCES = {
    "vllm/model_executor/models/deepseek_v2.py": "58d8916458de7c6f73b40bfef9d2f57bdd6fa0fb79be9e269331af6e66149fe2",
    "vllm/model_executor/layers/activation.py": "157cb7610fba4237350daf7ec3b58c34c7f3fb38de8ff7b9e55584a69ca475c3",
    "csrc/libtorch_stable/activation_kernels.cu": "4b9339f37553bc6f1f369a2c4b2a2222536f638e73b61c9d5bda87d3a4e478d7",
}
_RAW_LAYOUTS = {
    "input_bf16": ("torch.bfloat16", [1, 6144], [6144, 1], 12288),
    "expected_mlp_output": ("torch.bfloat16", [1, 6144], [6144, 1], 12288),
    "gate_up_output": ("torch.bfloat16", [1, 24576], [24576, 1], 49152),
    "activation_output": ("torch.bfloat16", [1, 12288], [12288, 1], 24576),
    "down_output": ("torch.bfloat16", [1, 6144], [6144, 1], 12288),
    "mlp_output": ("torch.bfloat16", [1, 6144], [6144, 1], 12288),
    "gate_up_input_fp8": ("torch.float8_e4m3fn", [1, 6144], [6144, 1], 6144),
    "gate_up_original_scale": ("torch.int32", [1, 12], [1, 4], 180),
    "down_input_fp8": ("torch.float8_e4m3fn", [1, 12288], [12288, 1], 12288),
    "down_original_scale": ("torch.int32", [1, 24], [1, 4], 372),
}
for _role, _suffix, _dtype, _width, _shape, _strides, _size, _digest in _WEIGHTS:
    _RAW_LAYOUTS[_role] = (
        "torch.int32" if _dtype == "int32" else "torch.float8_e4m3fn",
        _shape,
        _strides,
        _size,
    )
    _RAW_LAYOUTS[_role + "_after"] = _RAW_LAYOUTS[_role]
_RAW_LAYOUTS["input_bf16_after"] = _RAW_LAYOUTS["input_bf16"]


@contextmanager
def observe_mlp(
    mlp,
    hidden,
    quant_module,
    gemm_module,
    *,
    capture,
    synchronize,
    phase_marker,
    allocation_capture=None,
):
    """Observe only the original external module/native calls, without math."""
    original_quant = quant_module.per_token_group_quant_fp8_packed_for_deepgemm
    original_gemm = gemm_module.fp8_gemm_nt
    original_activation = mlp.act_fn.forward
    linears = {"gate_up": mlp.gate_up_proj, "down": mlp.down_proj}
    original_linears = {name: layer.forward for name, layer in linears.items()}
    observed = {"order": [], "quant": {}, "gemm": {}, "allocations": {}, "outputs": {}}
    current = None

    def quant(*values, **options):
        if current not in linears or current in observed["quant"] or len(values) != 1:
            raise common.QkvProbeError(
                "dense requires one original quant call per projection"
            )
        expected = hidden if current == "gate_up" else observed["outputs"]["activation"]
        common._same(
            values[0].data_ptr(), expected.data_ptr(), "dense original quant input"
        )
        common._same(
            options, {"group_size": 128, "use_ue8m0": True}, "dense quant options"
        )
        result = original_quant(*values, **options)
        observed["quant"][current] = result
        return result

    def gemm(*values, **options):
        if (
            current not in observed["quant"]
            or current in observed["gemm"]
            or len(values) != 3
        ):
            raise common.QkvProbeError(
                "dense requires ordered original quant-to-GEMM calls"
            )
        layer = linears[current]
        common._same(options, {"is_deep_gemm_e8m0_used": True}, "dense GEMM options")
        common._same(
            [v.data_ptr() for pair in values[:2] for v in pair],
            [
                v.data_ptr()
                for v in (
                    *observed["quant"][current],
                    layer.weight,
                    layer.weight_scale_inv,
                )
            ],
            "dense original GEMM operand pointers",
        )
        context = allocation_capture() if allocation_capture else nullcontext([])
        # This observer sits inside the opaque vLLM custom op's native delegate.
        with context as allocations:
            result = original_gemm(*values, **options)
            observed["allocations"][current] = list(allocations)
        observed["gemm"][current] = values
        return result

    def linear(stage):
        def forward(*values, **options):
            nonlocal current
            common._same(
                observed["order"],
                [] if stage == "gate_up" else ["gate_up", "activation"],
                "dense projection order",
            )
            common._same(
                [len(values), options], [1, {}], "dense original linear arguments"
            )
            expected = (
                hidden if stage == "gate_up" else observed["outputs"]["activation"]
            )
            common._same(
                values[0].data_ptr(), expected.data_ptr(), "dense linear input"
            )
            current = stage
            synchronize()
            phase_marker("MIRAGE_DENSE_" + stage.upper() + "_BEGIN")
            try:
                result = original_linears[stage](*values, **options)
                synchronize()
                phase_marker("MIRAGE_DENSE_" + stage.upper() + "_END")
                if stage not in observed["gemm"]:
                    raise common.QkvProbeError(
                        "original dense GEMM delegate was not observed"
                    )
                common._same(
                    [len(result), result[1]], [2, None], "dense linear tuple/bias"
                )
                common._same(
                    result[0].data_ptr(),
                    observed["gemm"][stage][2].data_ptr(),
                    "dense returned GEMM output",
                )
                observed["outputs"][stage] = result[0]
                capture(stage + "_output", result[0])
                observed["order"].append(stage)
                return result
            finally:
                current = None

        return forward

    def activation(*values, **options):
        common._same(observed["order"], ["gate_up"], "original activation order")
        common._same([len(values), options], [1, {}], "original activation arguments")
        common._same(
            values[0].data_ptr(),
            observed["outputs"]["gate_up"].data_ptr(),
            "original activation gate/up input",
        )
        result = original_activation(*values, **options)
        synchronize()
        observed["outputs"]["activation"] = result
        capture("activation_output", result)
        observed["order"].append("activation")
        return result

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                quant_module, "per_token_group_quant_fp8_packed_for_deepgemm", quant
            )
        )
        stack.enter_context(patch.object(gemm_module, "fp8_gemm_nt", gemm))
        for stage, layer in linears.items():
            stack.enter_context(patch.object(layer, "forward", linear(stage)))
        stack.enter_context(patch.object(mlp.act_fn, "forward", activation))
        yield observed
        common._same(
            observed["order"],
            ["gate_up", "activation", "down"],
            "one original dense MLP call",
        )


def _bound_input(receipt_path, raw_path):
    if any(
        value is None
        for value in (
            _INPUT_RECEIPT_SHA256,
            _INPUT_SHA256,
            _EXPECTED_OUTPUT_SHA256,
        )
    ):
        raise common.QkvProbeError("layer0 dense FFN input binding is not frozen")
    encoded = qb.read_regular(receipt_path, 8 * 1024**2)
    common._same(aot.sha256(encoded), _INPUT_RECEIPT_SHA256, "dense input receipt SHA")
    document = json.loads(encoded)
    for key, expected in {
        "schema_version": 1,
        "kind": "glm-moe-dsa-layer0-dense-ffn-input",
        "measurement_completed": True,
        "layer_id": 0,
        "token_id": 42,
        "position": 0,
        "model_root_sha256": _MODEL_ROOT_SHA256,
        "sequence_receipt_sha256": _SEQUENCE_RECEIPT_SHA256,
        "norm_provider": "vllm_c",
        "residual_matches_sequence": True,
    }.items():
        common._same(document.get(key), expected, "dense input lineage " + key)
    # Preserve the reviewed tool identity change without treating it as a
    # numerical/profile equivalence exemption for any other field.
    transition = document["source_provenance"]["aot_helper_transition"]
    common._same(
        transition["original_sha256"],
        "614829fda3288c179183ea997c7c3f4759716987c67681bfe72e7e233e91885b",
        "historical AOT helper",
    )
    common._same(
        transition["consumer_sha256"],
        "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380",
        "current AOT helper",
    )
    common._same(
        [
            transition["historical_profile_or_receipt_rewritten"],
            transition["numerical_policy_changed"],
        ],
        [False, False],
        "input tool transition scope",
    )
    profile = document["worker_reference_profile"]
    common._same(
        profile["sources"]["helper_source_sha256"]["reference_profile"],
        common._PROFILE_SHA256,
        "frozen input Worker helper",
    )
    common._same(
        profile["sources"]["vllm_revision"],
        "487ecf187d3dfe74d2cf6119a92881dba403c219",
        "input vLLM revision",
    )
    payloads = {}
    for role, expected_sha in (
        ("ffn_input", _INPUT_SHA256),
        ("expected_mlp_output", _EXPECTED_OUTPUT_SHA256),
    ):
        row = document["artifacts"][role]
        for key, expected in {
            "sha256": expected_sha,
            "bytes": 12288,
            "dtype": "torch.bfloat16",
            "shape": [1, 6144],
            "element_strides": [6144, 1],
            "storage_offset": 0,
            "storage_bytes": 12288,
        }.items():
            common._same(row.get(key), expected, "bound " + role + " " + key)
        name = row.get("file")
        if type(name) is not str or re.fullmatch(r"[A-Za-z0-9_.-]+\.bin", name) is None:
            raise common.QkvProbeError(
                "bound dense artifact must have a plain binary filename"
            )
        path = raw_path if role == "ffn_input" else Path(receipt_path).parent / name
        raw = qb.read_regular(path, 12288)
        common._same(
            [len(raw), aot.sha256(raw)],
            [12288, expected_sha],
            "bound dense raw " + role,
        )
        if any(
            (raw[i] | raw[i + 1] << 8) & 0x7F80 == 0x7F80 for i in range(0, 12288, 2)
        ):
            raise common.QkvProbeError("nonfinite bound BF16 " + role)
        payloads[role] = raw
    return {"receipt_sha256": _INPUT_RECEIPT_SHA256, "document": document}, payloads


def _package_inputs(package):
    common._same(
        package["verification"]["model_index_sha256"],
        _MODEL_ROOT_SHA256,
        "dense Package root",
    )
    for key, expected in {
        "model_id": "zai-org/GLM-5.3",
        "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
        "graph_variant": "base-text-greedy-no-mtp-prefix-1-v1",
        "target_sm": "sm_121",
        "kernel_plugin_abi": 1,
        "checkpoint_storage_dtype": "fp8",
        "compute_dtype": "bf16",
        "accumulation_dtype": "fp32",
        "source_layout_sha256": "395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb",
    }.items():
        common._same(
            package["plan"]["identity"].get(key), expected, "dense Package " + key
        )
    selected = {}
    for role, suffix, dtype, width, shape, strides, size, digest in _WEIGHTS:
        matches = [
            v
            for v in package["views"]
            if v["view_id"] == "resident.layer.0.dense." + suffix
        ]
        if len(matches) != 1:
            raise common.QkvProbeError("dense requires exactly one published " + role)
        for key, expected in {
            "dtype": dtype,
            "element_bytes": width,
            "shape": shape,
            "element_strides": strides,
            "bytes": size,
            "length": size,
            "sha256": digest,
        }.items():
            common._same(
                matches[0].get(key), expected, "dense physical " + role + " " + key
            )
        selected[role] = matches[0]
    nodes = [
        n for n in package["plan"]["nodes"] if n["node_id"] == "layer.0.dense_swiglu"
    ]
    if len(nodes) != 1:
        raise common.QkvProbeError("dense requires exactly one layer0 MLP node")
    for key, expected in {
        "node_kind": "resident",
        "kernel_plugin_abi": 1,
        "kernel_id": "glm_moe_dsa.fp8_dense_swiglu.v1",
        "dependencies": ["layer.0.post_attention_residual_rmsnorm"],
        "inputs": ["activation.layer.0.ffn_input"],
        "outputs": ["activation.layer.0.ffn_output"],
        "mutable_state": [],
        "resident_views": [v["view_id"] for v in selected.values()],
    }.items():
        common._same(nodes[0].get(key), expected, "dense node " + key)
    for name in ("ffn_input", "ffn_output"):
        rows = [
            b
            for b in package["plan"]["buffers"]
            if b["buffer_id"] == "activation.layer.0." + name
        ]
        if len(rows) != 1:
            raise common.QkvProbeError("dense requires one buffer " + name)
        for key, expected in {
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [1, 6144],
            "element_strides": [6144, 1],
            "bytes": 12288,
        }.items():
            common._same(rows[0].get(key), expected, "dense buffer " + key)
    return selected


def _full_scale(stage, span):
    packed_k = _STAGES[stage][0] // 512
    common._same(len(span), packed_k * 16 - 12, "original dense scale storage span")
    result = bytearray(packed_k * 16)
    for offset in range(0, len(span), 16):
        result[offset : offset + 4] = span[offset : offset + 4]
    if result[: len(span)] != span:
        raise common.QkvProbeError("original dense scale padding was not zero")
    return bytes(result)


def measurement_evidence(log, sources):
    """Interpret the external two-projection JIT protocol, not heuristics."""
    lines = log.splitlines(keepends=True)
    boundaries = []
    for stage in _STAGES:
        for edge in ("BEGIN", "END"):
            marker = "MIRAGE_DENSE_" + stage.upper() + "_" + edge
            if log.count(marker) != 1 or lines.count(marker + "\n") != 1:
                raise common.QkvProbeError(
                    "dense requires unique exact projection boundaries"
                )
            boundaries.append(lines.index(marker + "\n"))
    if boundaries != sorted(set(boundaries)):
        raise common.QkvProbeError(
            "dense projection boundaries are reversed or overlap"
        )
    a, b, c, d = boundaries
    noise = "".join(lines[b + 1 : c] + lines[d + 1 :])
    if re.search(
        r"^(GemmDesc\(|Making TMA desc:|Launch kernel with |Loading CUBIN:|Running NVCC command:)",
        noise,
        re.MULTILINE,
    ):
        raise common.QkvProbeError(
            "DeepGEMM work appeared outside the two dense projection phases"
        )
    phases, stages, available, owners = {}, {}, {}, {}
    for name, text in (
        ("preparation", "".join(lines[:a])),
        ("gate_up", "".join(lines[a + 1 : b])),
        ("down", "".join(lines[c + 1 : d])),
    ):
        loaded = re.findall(r"^Loading CUBIN: (.+)$", text, re.MULTILINE)
        commands = re.findall(r"^Running NVCC command: (.+)$", text, re.MULTILINE)
        fresh = []
        for filename in loaded:
            cubin = Path(filename)
            source = cubin.with_name("kernel.cu")
            if (
                cubin.name != "kernel.cubin"
                or source not in sources
                or source in owners
            ):
                raise common.QkvProbeError(
                    "unknown or duplicate dense loaded cache entry"
                )
            if sources[source] not in text:
                raise common.QkvProbeError(
                    "generated dense source is absent from its owning phase"
                )
            fresh.append(source)
            available[source] = sources[source]
            owners[source] = name
        common._same(len(commands), len(fresh), "dense fresh compiler/load count")
        phases[name] = {
            "log_sha256": aot.sha256(text.encode()),
            "sources": fresh,
            "loaded_cubins": loaded,
            "nvcc_commands": commands,
        }
        if name != "preparation":
            measured = _stage_recipe(name, text, available)
            if any(path not in measured["sources"] for path in fresh):
                raise common.QkvProbeError(
                    "unrelated generated kernel in dense projection phase"
                )
            measured["reused_sources"] = [
                path for path in measured["sources"] if owners[path] != name
            ]
            stages[name] = measured
    common._same(
        sorted(map(str, owners)),
        sorted(map(str, sources)),
        "dense complete fresh cache closure",
    )
    common._same(
        stages["gate_up"]["launches"][0]["stream_id"],
        stages["down"]["launches"][0]["stream_id"],
        "original dense projection stream",
    )
    return {
        "phases": phases,
        "stages": stages,
        "source_owners": owners,
        "outside_projection_log_sha256": aot.sha256(noise.encode()),
    }


def _stage_recipe(stage, log, available):
    k, output_width = _STAGES[stage]
    configs = [line for line in log.splitlines() if line.startswith("GemmDesc(")]
    if len(configs) != 1:
        raise common.QkvProbeError("dense requires one actual config per projection")
    config = configs[0]
    match = re.search(r"\bm=(\d+), n=(\d+), k=(\d+),", config)
    effective = [] if match is None else list(map(int, match.groups()))
    if effective not in ([output_width, 1, k], [1, output_width, k]):
        raise common.QkvProbeError("actual dense " + stage + " dimensions differ")
    m, n, _ = effective
    candidates = []
    for path, text in available.items():
        matches = re.findall(r"sm120_fp8_fp4_gemm_1d1d_impl<([^>]+)>", text)
        if len(matches) != 1:
            continue
        args = [value.strip() for value in matches[0].split(",")]
        if len(args) != 27 or args[:6] != ["0", str(n), str(k), "128", "128", "1"]:
            continue
        if any(re.fullmatch(r"\d+", value) is None for value in args[:16] + args[25:]):
            continue
        fields = dict(
            zip(
                (
                    "block_m",
                    "block_n",
                    "block_k",
                    "swizzle_a_mode",
                    "swizzle_b_mode",
                    "swizzle_cd_mode",
                    "num_stages",
                    "num_tma_threads",
                    "num_math_threads",
                    "num_sms",
                ),
                map(int, args[6:16]),
            )
        )
        fields.update(
            num_threads=int(args[13]) + int(args[14]), store_block_m=int(args[25])
        )
        if all(
            (values := re.findall(r"\b" + field + r"=(\d+)\b", config))
            and all(int(value) == expected for value in values)
            for field, expected in fields.items()
        ):
            candidates.append((path, args))
    if len(candidates) != 1:
        raise common.QkvProbeError(
            "dense config must resolve to one available native GEMM source"
        )
    source, args = candidates[0]
    common._same(
        args[16:25],
        [
            "GemmType::Normal",
            "false",
            "cutlass::bfloat16_t",
            "epilogue::transform::EpilogueIdentity",
            "false",
            "false",
            "false",
            "true",
            "false",
        ],
        "dense original GEMM arithmetic",
    )
    common._same(int(args[15]), 48, "dense actual SM count")
    factor, packed_k = int(args[26]), k // 512
    if factor < 1 or factor > packed_k or packed_k % factor:
        raise common.QkvProbeError(
            "dense observed split factor does not divide its SF tiles"
        )
    selected = [source]
    if factor > 1:
        reducers = []
        for path, text in available.items():
            matches = re.findall(r"sm120_split_k_reduce_impl<([^>]+)>", text)
            if len(matches) == 1 and [v.strip() for v in matches[0].split(",")] == [
                "cutlass::bfloat16_t",
                str(factor),
            ]:
                reducers.append(path)
        if len(reducers) != 1:
            raise common.QkvProbeError(
                "dense split-K requires one available original reducer"
            )
        selected += reducers
    launches = re.findall(
        r"Launch kernel with \{(\d+), (\d+)\} x (\d+), shared memory: (\d+) bytes, "
        r"cluster: (\d+), pdl: (\d+), stream: (-?\d+)",
        log,
    )
    common._same(len(launches), 1 + int(factor > 1), "actual dense launch count")
    smem = re.findall(r"\bsmem_size=(\d+)\b", config)
    if len(smem) != 1:
        raise common.QkvProbeError("dense actual shared memory is ambiguous")
    rows = []
    for index, launch in enumerate(launches):
        x, y, threads, shared, cluster, pdl, stream = map(int, launch)
        expected = (
            [48, 1, int(args[13]) + int(args[14]), int(smem[0]), 1, 0]
            if index == 0
            else [(output_width + 255) // 256, 1, 256, 0, 0, 0]
        )
        common._same(
            [x, y, threads, shared, cluster, pdl],
            expected,
            "actual dense launch geometry",
        )
        if index and stream != rows[0]["stream_id"]:
            raise common.QkvProbeError("dense reduction changed original stream")
        rows.append(
            {
                "grid": [x, y, 1],
                "block": [threads, 1, 1],
                "shared_memory_bytes": shared,
                "cluster": cluster,
                "pdl": False,
                "stream_id": stream,
            }
        )
    tma_lines = [
        line for line in log.splitlines() if line.startswith("Making TMA desc:")
    ]
    common._same(len(tma_lines), 5, "dense actual TMA count")
    bm, bn, bk, sa, sb, sc = map(int, args[6:12])
    am, an = (m + 3) // 4 * 4, (n + 3) // 4 * 4
    expected_maps = [
        [k, m, sa or bk, bm, k, sa, 0, 1],
        [k, n, sb or bk, bn, k, sb, 0, 1],
        [am, packed_k, bm, 1, am, 0, 0, 4],
        [an, packed_k, bn, 1, an, 0, 0, 4],
        [
            output_width,
            m,
            sc // 2 if sc else bn,
            int(args[25]) or bm,
            output_width,
            sc,
            0,
            2,
        ],
    ]
    maps = []
    for index, line in enumerate(tma_lines):
        match = re.fullmatch(
            r"Making TMA desc: global memory: (\d+) (\d+), shared memory: (\d+) (\d+), "
            r"outer stride: (\d+), swizzle: (\d+) \(base: (\d+)\), elem size: (\d+), pointer: (\d+)",
            line,
        )
        if match is None:
            raise common.QkvProbeError("dense TMA log protocol differs")
        values = list(map(int, match.groups()))
        common._same(
            values[:8], expected_maps[index], "actual dense TMA physical layout"
        )
        maps.append(
            {
                "global_dimensions": values[:2],
                "shared_dimensions": values[2:4],
                "outer_stride_elements": values[4],
                "swizzle_bytes": values[5],
                "swizzle_base": values[6],
                "element_bytes": values[7],
                "device_pointer": values[8],
            }
        )
    return {
        "api_shape_mnk": [1, output_width, k],
        "effective_shape_mnk": effective,
        "ab_swap": m == output_width,
        "sources": selected,
        "generated_template_arguments": args,
        "actual_config_log": config,
        "config_log_split_k_is_pre_selection": True,
        "split_k": factor,
        "split_k_workspace_bytes": factor * output_width * 4 if factor > 1 else 0,
        "launches": rows,
        "tma": maps,
        "actual_tma_log": tma_lines,
        "driver_argument_values_observed": False,
        "tma_raw_bytes_and_oob_observation": "pending: absent from native log",
        "cd_tma_extent_is_not_output_capacity": True,
    }


def _source_admission(args):
    common._same(
        aot.sha256(qb.read_regular(Path(projection.__file__), 4 * 1024**2)),
        _PROJECTION_HELPER_SHA256,
        "existing projection helper source",
    )
    sources = projection._source_admission(args)
    for name, digest in _EXTRA_SOURCES.items():
        common._same(
            aot.sha256(qb.read_regular(args.vllm_source / name, 4 * 1024**2)),
            digest,
            "dense source " + name,
        )
    return sources


def _callable(function, site):
    function = inspect.unwrap(getattr(function, "__func__", function))
    path = Path(inspect.getsourcefile(function)).resolve()
    if not path.is_relative_to(site):
        raise common.QkvProbeError("dense callable outside the original installed vLLM")
    relative = str(path.relative_to(site))
    digest = {**qb._SOURCES, **_EXTRA_SOURCES}[relative]
    common._same(aot.file_sha256(path), digest, "original dense callable source")
    return {
        "module": function.__module__,
        "qualname": function.__qualname__,
        "file": relative,
        "source_sha256": digest,
        "function_sha256": aot.sha256(inspect.getsource(function).encode()),
    }


def _evidence(staging):
    texts = {
        path: qb.read_regular(path, 65536).decode()
        for path in sorted((staging / "deepgemm-cache/cache").glob("*/kernel.cu"))
    }
    log = qb.read_regular(staging / "worker.stdout.log", 64 * 1024**2).decode()
    return texts, measurement_evidence(log, texts)


def _worker(args):
    binding, external = _bound_input(args.input_receipt, args.input_raw)
    sources = _source_admission(args)
    sys.path.insert(0, str(_EXPERIMENTS.parents[2] / "src"))
    import layer_forward_probe as forward
    import layer_load_probe as load
    import reference_profile
    import verify_resident_operand_oracle as operands

    for name, digest in (
        ("config.json", operands._CONFIG_SHA256),
        ("model.safetensors.index.json", operands._INDEX_SHA256),
    ):
        common._same(
            aot.sha256(projection.read_model_metadata(args.model_root, name)),
            digest,
            "official dense source metadata " + name,
        )
    source_profile = binding["document"]["worker_reference_profile"]
    common._same(
        aot.sha256(qb.read_regular(args.image_binding, 8 * 1024**2)),
        source_profile["sources"]["image_binding_sha256"],
        "dense image binding",
    )
    cache = args.output / "deepgemm-cache"
    common._same(
        os.environ.get("DG_JIT_CACHE_DIR"), str(cache), "fresh dense JIT cache"
    )
    if not cache.is_dir() or any(cache.iterdir()):
        raise common.QkvProbeError("dense requires a fresh empty JIT cache")
    for name, digest in common._PACKAGE_IO_SHA256.items():
        common._same(
            aot.file_sha256(_EXPERIMENTS.parents[2] / "src/mirage" / name),
            digest,
            "unchanged actual-FD Package reader " + name,
        )
    payloads, reads = {}, {}
    with operands._verified_package(args.package, _MODEL_ROOT_SHA256) as (
        package,
        read,
    ):
        selected = _package_inputs(package)
        for role, view in selected.items():
            payloads[role] = read(view["view_id"])
            reads[role] = {
                "view": view,
                "view_relative_offset": 0,
                "read_bytes": len(payloads[role]),
                "raw_sha256": aot.sha256(payloads[role]),
            }
        verification = package["verification"]
        declared_workspace = next(
            n["workspace_bytes"]
            for n in package["plan"]["nodes"]
            if n["node_id"] == "layer.0.dense_swiglu"
        )
    # Both retained-FD integrity checks finish before GPU imports/initialization.
    import torch
    import vllm
    from torch.utils.cpp_extension import CUDA_HOME
    from vllm.model_executor.kernels.linear.scaled_mm import deep_gemm as kernels
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.model_executor.layers.quantization.utils import fp8_utils
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP
    from vllm.utils import deep_gemm as dg_support

    torch.cuda.set_device(0)
    site, cuda = Path(vllm.__file__).resolve().parent.parent, Path(CUDA_HOME)
    for name, digest in {**qb._SOURCES, **_EXTRA_SOURCES}.items():
        if name.startswith("vllm/"):
            common._same(
                aot.file_sha256(site / name), digest, "installed dense source " + name
            )
    finalizer = operands._finalizer_source(
        args.vllm_source, site, process_weights_after_loading
    )
    common._same(
        aot.file_sha256(cuda / "bin/nvcc"),
        projection._NVCC_SHA256,
        "pinned dense NVCC binary",
    )
    common._same(aot.nvcc_version(cuda), "13.0.88", "pinned dense NVCC version")
    artifacts = {}

    def remember(role, tensor, layout=None):
        dtype, shape, strides, size = _RAW_LAYOUTS[role] if layout is None else layout
        metadata = qb._tensor(tensor)
        common._same(
            [
                metadata[k]
                for k in (
                    "dtype",
                    "shape",
                    "element_strides",
                    "storage_offset",
                    "storage_bytes",
                    "device",
                )
            ],
            [dtype, shape, strides, 0, size, "cuda:0"],
            "actual dense tensor " + role,
        )
        if dtype != "torch.int32" and not bool(
            torch.isfinite(tensor.float()).all().item()
        ):
            raise common.QkvProbeError("nonfinite original dense tensor " + role)
        # This is exactly the admitted storage span, never the enlarged TMA footprint.
        flat = torch.as_strided(
            tensor.detach(), (size // tensor.element_size(),), (1,), storage_offset=0
        )
        raw = flat.view(torch.uint8).cpu().numpy().tobytes()
        (args.output / (role + ".bin")).write_bytes(raw)
        artifacts[role] = {
            **aot.artifact_receipt(role, role + ".bin", args.output),
            **metadata,
            "byte_order": "physical-storage",
            "finite": None if dtype == "torch.int32" else True,
        }
        return raw

    config = forward._make_vllm_config(args.model_root, 128, 64)
    with (
        load._single_rank(config),
        reference_profile.worker_reference_profile(
            config,
            image_binding=args.image_binding,
            vllm_source=args.vllm_source,
            pdl_enabled=False,
        ) as profile,
        torch.inference_mode(),
    ):
        # Compare the complete new bound profile. The separately recorded historical
        # helper transition is NOT permission to ignore any current profile field.
        common._same(
            profile.identity, source_profile, "complete bound dense Worker profile"
        )
        include_root = (
            Path(profile.identity["sources"]["deep_gemm"]["module_file"]).parent
            / "include"
        )
        includes = projection._include_admission(include_root, sources)
        hidden = (
            torch.frombuffer(bytearray(external["ffn_input"]), dtype=torch.bfloat16)
            .to("cuda:0")
            .reshape(1, 6144)
        )
        torch.cuda.synchronize(0)
        topk = torch.empty((128, 2048), dtype=torch.int32, device="cuda:0")
        with forward._loaded_layer(args.model_root, 0, config, topk) as loaded:
            mlp = loaded.module.mlp
            if type(mlp) is not DeepseekV2MLP or type(mlp.act_fn) is not SiluAndMul:
                raise common.QkvProbeError(
                    "original layer0 dense MLP/activation type differs"
                )
            actual_activation = inspect.unwrap(
                getattr(
                    mlp.act_fn._forward_method, "__func__", mlp.act_fn._forward_method
                )
            )
            if actual_activation not in (
                SiluAndMul.forward_cuda,
                SiluAndMul.forward_native,
            ):
                raise common.QkvProbeError(
                    "unrecognized original dense activation provider"
                )
            methods = {
                "mlp": _callable(mlp.forward, site),
                "activation": _callable(mlp.act_fn.forward, site),
                "activation_dispatch": _callable(actual_activation, site),
                "packed_quant": _callable(
                    fp8_utils.per_token_group_quant_fp8_packed_for_deepgemm, site
                ),
                "gemm": _callable(kernels.fp8_gemm_nt, site),
            }
            if kernels.fp8_gemm_nt is not dg_support.fp8_gemm_nt:
                raise common.QkvProbeError(
                    "dense original DeepGEMM wrapper binding differs"
                )
            parameters, selectors = {}, {}
            for stage, layer, expected_type in (
                ("gate_up", mlp.gate_up_proj, MergedColumnParallelLinear),
                ("down", mlp.down_proj, RowParallelLinear),
            ):
                kernel = layer.quant_method.fp8_linear
                quantizer = kernel.quant_fp8
                if (
                    type(layer) is not expected_type
                    or type(layer.quant_method) is not Fp8LinearMethod
                    or type(kernel) is not kernels.DeepGemmFp8BlockScaledMMKernel
                    or type(quantizer) is not QuantFP8
                    or getattr(quantizer._forward_method, "__func__", None)
                    is not QuantFP8.forward_cuda
                ):
                    raise common.QkvProbeError(
                        "original dense FP8 provider differs: " + stage
                    )
                common._same(
                    [
                        layer.tp_size,
                        layer.bias,
                        kernel.use_deep_gemm_e8m0,
                        kernel.use_triton,
                    ],
                    [1, None, True, False],
                    "dense original projection policy",
                )
                if stage == "down":
                    common._same(
                        [layer.reduce_results, layer.input_is_parallel],
                        [False, True],
                        "original dense down policy",
                    )
                parameters[stage + "_weight"] = layer.weight
                parameters[stage + "_scale"] = layer.weight_scale_inv
                selectors[stage] = {
                    name: type(value).__module__ + "." + type(value).__qualname__
                    for name, value in (
                        ("linear", layer),
                        ("method", layer.quant_method),
                        ("kernel", kernel),
                        ("quantizer", quantizer),
                    )
                }
                methods[stage] = {
                    name: _callable(function, site)
                    for name, function in (
                        ("linear", layer.forward),
                        ("quant_method", layer.quant_method.apply),
                        ("apply_weights", kernel.apply_weights),
                        ("apply_mm", kernel.apply_block_scaled_mm),
                        ("quant_dispatch", quantizer._forward_method),
                    )
                }
            for role, value in parameters.items():
                common._same(
                    remember(role, value) == payloads[role],
                    True,
                    "Package/original dense finalizer " + role,
                )
            common._same(
                remember("input_bf16", hidden) == external["ffn_input"],
                True,
                "uploaded authenticated ffn_input",
            )
            # Expected output is retained on CPU only and never supplied to the MLP.
            (args.output / "expected_mlp_output.bin").write_bytes(
                external["expected_mlp_output"]
            )
            artifacts["expected_mlp_output"] = {
                **aot.artifact_receipt(
                    "expected_mlp_output", "expected_mlp_output.bin", args.output
                ),
                "source": "original sequence position.0.layer.0.hidden",
                "dtype": "torch.bfloat16",
                "shape": [1, 6144],
                "element_strides": [6144, 1],
                "storage_offset": 0,
                "storage_bytes": 12288,
                "uploaded_to_oracle": False,
            }
            with observe_mlp(
                mlp,
                hidden,
                fp8_utils,
                kernels,
                capture=remember,
                synchronize=lambda: torch.cuda.synchronize(0),
                phase_marker=qb._phase_marker,
                allocation_capture=projection._retained_gemm_allocations,
            ) as observed:
                output = mlp(hidden)
            torch.cuda.synchronize(0)
            common._same(
                output.data_ptr(),
                observed["outputs"]["down"].data_ptr(),
                "original MLP/down output identity",
            )
            output_raw = remember("mlp_output", output)
            for stage in _STAGES:
                q, scale = observed["quant"][stage]
                remember(stage + "_input_fp8", q)
                span = remember(stage + "_original_scale", scale)
                full = _full_scale(stage, span)
                role = stage + "_full_scale"
                (args.output / (role + ".bin")).write_bytes(full)
                artifacts[role] = {
                    **aot.artifact_receipt(role, role + ".bin", args.output),
                    "dtype": "torch.int32",
                    "shape": [1, _STAGES[stage][0] // 512],
                    "element_strides": [1, 4],
                    "prepared_not_observed": True,
                    "uploaded_to_oracle": False,
                    "all_padding_zero": True,
                }
            for role, value in {"input_bf16": hidden, **parameters}.items():
                before = artifacts[role]
                raw = remember(role + "_after", value)
                common._same(
                    aot.sha256(raw), before["sha256"], "dense readonly " + role
                )
                common._same(
                    qb._tensor(value),
                    {key: before[key] for key in qb._tensor(value)},
                    "dense readonly metadata",
                )
            texts, evidence = _evidence(args.output)
            allocations = {}
            for stage, measured in evidence["stages"].items():
                values = observed["allocations"][stage]
                allocations[stage] = [qb._tensor(value) for value in values]
                scratch = [
                    value for value in values if str(value.dtype) == "torch.float32"
                ]
                if measured["split_k"] > 1:
                    common._same(len(scratch), 1, "one original dense split allocation")
                    f = measured["split_k"]
                    m, n, _ = measured["effective_shape_mnk"]
                    remember(
                        stage + "_fp32_partials",
                        scratch[0],
                        ("torch.float32", [f, m, n], [m * n, n, 1], f * m * n * 4),
                    )
                elif scratch:
                    raise common.QkvProbeError(
                        "unexpected FP32 allocation for observed F1: " + stage
                    )
            common._same(
                output_raw == external["expected_mlp_output"],
                True,
                "original dense MLP vs independently captured sequence hidden",
            )
            driver, compiled = ctypes.CDLL("libcuda.so.1"), {}
            selected_sources = {
                path
                for stage in evidence["stages"].values()
                for path in stage["sources"]
            }
            for source in sorted(selected_sources):
                cubin = source.with_name("kernel.cubin")
                aot.inspect_single_elf_no_ptx(cuda, cubin)
                symbols = aot.kernel_entry_symbols(cuda, cubin)
                if len(symbols) != 1:
                    raise common.QkvProbeError(
                        "dense captured cubin must have one entry"
                    )
                kind = (
                    "reduce"
                    if "sm120_split_k_reduce_impl<" in texts[source]
                    else "gemm"
                )
                payload = qb.read_regular(cubin, 8 * 1024**2)
                compiled[str(source.relative_to(args.output))] = {
                    "cubin_sha256": aot.sha256(payload),
                    "entry": symbols[0],
                    **projection.query_compiled_parameters(
                        driver, payload, symbols[0], kind
                    ),
                }
            identity, load_receipt = profile.identity, loaded.load_receipt
            common._same(
                identity, source_profile, "unchanged complete dense Worker profile"
            )
            activation_info = {
                "dispatch": methods["activation_dispatch"],
                "custom_ops": list(config.compilation_config.custom_ops),
                "operator": str(mlp.act_fn.op),
                "operator_used_by_dispatch": actual_activation
                is SiluAndMul.forward_cuda,
                "native_library": identity["sources"]["native_library"],
                "bf16_rounding_points": [
                    "SiLU result before multiplication",
                    "SiLU-times-up product",
                ],
                "rounding_evidence": "pinned original source semantics, not a separately observed internal SiLU tensor",
                "sources": {
                    name: digest
                    for name, digest in _EXTRA_SOURCES.items()
                    if "activation" in name
                },
                "separate_silu_intermediate_captured": False,
                "actual_cuda_kernel_entry_and_launch": "pending: callable/library observed, not device launch tracing",
            }
            observed.clear()
            parameters.clear()
            scratch.clear()
            values.clear()
            mlp = layer = kernel = quantizer = value = q = scale = output = loaded = (
                None
            )
        hidden = topk = None
        torch.cuda.synchronize(0)
    common._same(
        projection._include_admission(include_root, sources),
        includes,
        "unchanged original dense headers",
    )
    common._json(
        args.output / "worker.json",
        {
            "schema_version": 1,
            "kind": "glm-moe-dsa-layer0-dense-ffn-measurement",
            "worker_execution_completed": True,
            "measurement_completed": False,
            "native_plugin_accepted": False,
            "full_layer_qualified": False,
            "model_runtime_qualified": False,
            "scope": "one original layer0 DeepseekV2MLP on separately bound native post-attention-norm input",
            "expected_model_root_sha256": _MODEL_ROOT_SHA256,
            "input_binding": binding,
            "package_verification": verification,
            "package_reads": reads,
            "native_finalized_operands_byte_exact": True,
            "readonly_operands_unchanged": True,
            "independent_mlp_output_byte_exact": True,
            "native_layer_load": load_receipt,
            "worker_reference_profile": identity,
            "native_finalizer_source": finalizer,
            "methods": methods,
            "selectors": selectors,
            "activation": activation_info,
            "raw_artifacts": artifacts,
            "projection_allocations": allocations,
            "allocation_scope": "aten.empty.memory_format inside original GEMM delegates only; lifetimes extended",
            "compiled_abi_queries": compiled,
            "deepgemm_source_files": sources,
            "jit_include_root": str(include_root),
            "jit_include_identity": includes,
            "vllm_source_extension": {**qb._SOURCES, **_EXTRA_SOURCES},
            "projection_helper_sha256": _PROJECTION_HELPER_SHA256,
            "cuda_home": str(cuda),
            "nvcc_version": aot.nvcc_version(cuda),
            "torch_git_version": torch.version.git_version,
            "original_mlp_calls": 1,
            "gemm_calls": 2,
            "warmup_calls": 0,
            "declared_plan_workspace_bytes": declared_workspace,
            "native_plan_workspace_finalized": False,
            "probe_source_sha256": aot.file_sha256(Path(__file__)),
            "diagnostic_perturbation": "sync/raw copies around original module calls; retained original split allocations; post-reference SASS module ABI queries; no alternate math/provider",
        },
    )


def _publish(args, staging):
    result = json.loads(qb.read_regular(staging / "worker.json", 8 * 1024**2))
    for key, expected in {
        "schema_version": 1,
        "kind": "glm-moe-dsa-layer0-dense-ffn-measurement",
        "worker_execution_completed": True,
        "measurement_completed": False,
        "native_plugin_accepted": False,
        "full_layer_qualified": False,
        "model_runtime_qualified": False,
        "native_finalized_operands_byte_exact": True,
        "readonly_operands_unchanged": True,
        "independent_mlp_output_byte_exact": True,
        "original_mlp_calls": 1,
        "gemm_calls": 2,
        "warmup_calls": 0,
        "native_plan_workspace_finalized": False,
        "expected_model_root_sha256": _MODEL_ROOT_SHA256,
        "probe_source_sha256": aot.file_sha256(Path(__file__)),
        "projection_helper_sha256": _PROJECTION_HELPER_SHA256,
    }.items():
        common._same(result.get(key), expected, "dense worker " + key)
    binding, external = _bound_input(args.input_receipt, args.input_raw)
    common._same(result["input_binding"], binding, "unchanged dense input lineage")
    common._same(
        result["worker_reference_profile"],
        binding["document"]["worker_reference_profile"],
        "complete published dense Worker profile",
    )
    texts, evidence = _evidence(staging)
    layouts = dict(_RAW_LAYOUTS)
    for stage, measured in evidence["stages"].items():
        if measured["split_k"] > 1:
            f, (m, n, _) = measured["split_k"], measured["effective_shape_mnk"]
            layouts[stage + "_fp32_partials"] = (
                "torch.float32",
                [f, m, n],
                [m * n, n, 1],
                measured["split_k_workspace_bytes"],
            )
    full_scales = {stage + "_full_scale": _STAGES[stage][0] // 32 for stage in _STAGES}
    artifacts = result["raw_artifacts"]
    common._same(
        sorted(artifacts), sorted([*layouts, *full_scales]), "dense raw role closure"
    )
    retained = {}
    for role in [*layouts, *full_scales]:
        row = artifacts[role]
        size = full_scales[role] if role in full_scales else layouts[role][3]
        common._same(
            [row["role"], row["file"], row["bytes"]],
            [role, role + ".bin", size],
            "dense raw identity",
        )
        raw = qb.read_regular(staging / row["file"], size)
        common._same(
            [len(raw), aot.sha256(raw)],
            [size, row["sha256"]],
            "dense retained raw " + role,
        )
        if role in layouts and role != "expected_mlp_output":
            dtype, shape, strides, _ = layouts[role]
            common._same(
                [
                    row.get(key)
                    for key in (
                        "dtype",
                        "shape",
                        "element_strides",
                        "storage_offset",
                        "storage_bytes",
                        "device",
                    )
                ],
                [dtype, shape, strides, 0, size, "cuda:0"],
                "dense retained physical " + role,
            )
            common._same(
                row["device_pointer"],
                row["storage_base_pointer"],
                "zero-offset dense pointer",
            )
            if type(row["device_pointer"]) is not int or row["device_pointer"] <= 0:
                raise common.QkvProbeError("invalid dense retained device pointer")
            if dtype == "torch.bfloat16" and any(
                (raw[i] | raw[i + 1] << 8) & 0x7F80 == 0x7F80 for i in range(0, size, 2)
            ):
                raise common.QkvProbeError("nonfinite retained BF16 " + role)
            if dtype == "torch.float32" and any(
                int.from_bytes(raw[i : i + 4], "little") & 0x7F800000 == 0x7F800000
                for i in range(0, size, 4)
            ):
                raise common.QkvProbeError("nonfinite retained FP32 " + role)
            if (
                dtype == "torch.float8_e4m3fn"
                and role.endswith("input_fp8")
                and any(v & 127 == 127 for v in raw)
            ):
                raise common.QkvProbeError("nonfinite retained quantized input " + role)
        if role.startswith("input_bf16"):
            common._same(
                raw == external["ffn_input"], True, "authenticated dense input " + role
            )
        elif role in ("expected_mlp_output", "down_output", "mlp_output"):
            common._same(
                raw == external["expected_mlp_output"],
                True,
                "independent dense output " + role,
            )
        elif role.removesuffix("_after") in {w[0] for w in _WEIGHTS}:
            digest = next(
                w[-1] for w in _WEIGHTS if w[0] == role.removesuffix("_after")
            )
            common._same(
                aot.sha256(raw), digest, "native/Package dense readonly " + role
            )
        if role.endswith(("original_scale", "full_scale")):
            retained[role] = raw
    common._same(
        artifacts["expected_mlp_output"].get("uploaded_to_oracle"),
        False,
        "independent expected output is never an Oracle operand",
    )
    for key in ("dtype", "shape", "element_strides", "storage_offset", "storage_bytes"):
        common._same(
            artifacts["expected_mlp_output"].get(key),
            binding["document"]["artifacts"]["expected_mlp_output"][key],
            "independent expected output metadata " + key,
        )
    for role in ["input_bf16", *(w[0] for w in _WEIGHTS)]:
        keys = (
            "dtype",
            "shape",
            "element_strides",
            "storage_offset",
            "storage_bytes",
            "device",
            "device_pointer",
            "storage_base_pointer",
            "sha256",
        )
        common._same(
            [artifacts[role + "_after"][key] for key in keys],
            [artifacts[role][key] for key in keys],
            "unchanged complete dense readonly " + role,
        )
    for stage, measured in evidence["stages"].items():
        role = stage + "_full_scale"
        common._same(
            _full_scale(stage, retained[stage + "_original_scale"]) == retained[role],
            True,
            "separate complete dense TMA scale",
        )
        for key, expected in {
            "dtype": "torch.int32",
            "shape": [1, _STAGES[stage][0] // 512],
            "element_strides": [1, 4],
            "prepared_not_observed": True,
            "uploaded_to_oracle": False,
            "all_padding_zero": True,
        }.items():
            common._same(
                artifacts[role].get(key), expected, "separate prepared scale " + key
            )
        roles = [
            stage + "_weight",
            stage + "_input_fp8",
            stage + "_scale",
            stage + "_original_scale",
            stage + "_output",
        ]
        if not measured["ab_swap"]:
            roles = [roles[1], roles[0], roles[3], roles[2], roles[4]]
        common._same(
            [row["device_pointer"] for row in measured["tma"]],
            [artifacts[role]["device_pointer"] for role in roles],
            "actual dense TMA/operand attribution",
        )
        scratch = [
            row
            for row in result["projection_allocations"][stage]
            if row["dtype"] == "torch.float32"
        ]
        common._same(
            len(scratch),
            int(measured["split_k"] > 1),
            "dense FP32 allocation attribution",
        )
        if scratch:
            partial = artifacts[stage + "_fp32_partials"]
            common._same(
                scratch[0],
                {key: partial[key] for key in scratch[0]},
                "actual original FP32 partial allocation",
            )
        measured["quant"] = {
            "original_scale_span_bytes": _RAW_LAYOUTS[stage + "_original_scale"][3],
            "separate_full_scale_bytes": full_scales[stage + "_full_scale"],
            "original_allocation_extended_or_modified": False,
            "full_scale_uploaded_to_oracle": False,
            "actual_cuda_kernel_entry_and_launch": "pending: original packed quant callable observed, not launch tracing",
            "native_source": projection._QUANT_SOURCE,
            "native_source_sha256": projection._QUANT_SHA256,
        }
    actual_sources = _source_admission(args)
    common._same(
        result["deepgemm_source_files"],
        actual_sources,
        "unchanged dense source closure",
    )
    common._same(
        result["vllm_source_extension"],
        {**qb._SOURCES, **_EXTRA_SOURCES},
        "dense source identities",
    )
    cuda = Path(result["cuda_home"])
    common._same(
        aot.file_sha256(cuda / "bin/nvcc"),
        projection._NVCC_SHA256,
        "actual dense NVCC binary",
    )
    common._same(
        [result["nvcc_version"], aot.nvcc_version(cuda)],
        ["13.0.88", "13.0.88"],
        "actual dense NVCC version",
    )
    source = min(texts)
    invocations = [
        aot.validate_deepgemm_nvcc_command(
            command,
            cuda,
            source,
            source.with_name("kernel.cubin"),
            aot.DeepGemmNvccPolicy(common._NVCC_OPTIONS),
        )
        for phase in evidence["phases"].values()
        for command in phase["nvcc_commands"]
    ]
    roots = {item.include_root for item in invocations}
    common._same(
        sorted(map(str, roots)),
        [result["jit_include_root"]],
        "actual dense compiler include root",
    )
    common._same(
        projection._include_admission(roots.pop(), actual_sources),
        result["jit_include_identity"],
        "unchanged original dense compiler include inventory",
    )
    selected_sources = {
        path for measured in evidence["stages"].values() for path in measured["sources"]
    }
    common._same(
        sorted(result["compiled_abi_queries"]),
        sorted(str(p.relative_to(staging)) for p in selected_sources),
        "dense compiled ABI query closure",
    )
    jit_artifacts = []
    for source in sorted(texts):
        cubin = source.with_name("kernel.cubin")
        payload = qb.read_regular(cubin, 8 * 1024**2)
        entries = aot.kernel_entry_symbols(cuda, cubin)
        if len(entries) != 1:
            raise common.QkvProbeError("dense cubin must have one entry")
        row = {
            "source": aot.artifact_receipt(
                "generated_source", str(source.relative_to(staging)), staging
            ),
            "cubin": aot.artifact_receipt(
                "generated_cubin", str(cubin.relative_to(staging)), staging
            ),
            "entry_symbols": entries,
            "binary": aot.inspect_single_elf_no_ptx(cuda, cubin),
            "first_loaded_in": evidence["source_owners"][source],
            "used_by_projections": [
                name
                for name, measured in evidence["stages"].items()
                if source in measured["sources"]
            ],
        }
        if source in selected_sources:
            query = result["compiled_abi_queries"][str(source.relative_to(staging))]
            common._same(
                [
                    query[key]
                    for key in (
                        "status",
                        "api",
                        "cubin_sha256",
                        "entry",
                        "original_launch_argument_values_observed",
                        "additional_kernel_launches",
                    )
                ],
                [
                    "observed",
                    "cuFuncGetParamInfo",
                    aot.sha256(payload),
                    entries[0],
                    False,
                    0,
                ],
                "dense compiled ABI identity",
            )
            sizes = (
                [8] * 2 + [4] * 4
                if "sm120_split_k_reduce_impl<" in texts[source]
                else [8] * 7 + [4] * 6 + [128] * 5
            )
            common._same(
                [[p["ordinal"], p["size"]] for p in query["parameters"]],
                list(map(list, enumerate(sizes))),
                "dense compiled ABI arity/sizes",
            )
            end = 0
            for parameter in query["parameters"]:
                if type(parameter["offset"]) is not int or parameter["offset"] < end:
                    raise common.QkvProbeError(
                        "invalid dense compiled parameter offset"
                    )
                end = parameter["offset"] + parameter["size"]
            elf = aot._cuobjdump(cuda, "-elf", cubin)
            if not elf.strip():
                raise common.QkvProbeError("empty dense compiled ELF metadata")
            elf_path = cubin.with_name("kernel.elf.txt")
            elf_path.write_text(elf)
            row["compiled_elf_metadata"] = aot.artifact_receipt(
                "compiled_elf_metadata", str(elf_path.relative_to(staging)), staging
            )
            row["compiled_parameter_query"] = query
        jit_artifacts.append(row)
    # Keep original absolute command strings as raw evidence, but make every
    # artifact reference portable after the staging directory is renamed.
    for measured in evidence["stages"].values():
        for key in ("sources", "reused_sources"):
            measured[key] = [str(path.relative_to(staging)) for path in measured[key]]
    for phase in evidence["phases"].values():
        phase["sources"] = [str(path.relative_to(staging)) for path in phase["sources"]]
    evidence["source_owners"] = {
        str(path.relative_to(staging)): owner
        for path, owner in evidence["source_owners"].items()
    }
    result.update(
        {
            "observed_jit": evidence,
            "jit_artifacts": jit_artifacts,
            "compiler": {"version": "13.0.88", "sha256": projection._NVCC_SHA256},
            "deepgemm_revision": common._DEEPGEMM_REVISION,
            "nvcc_command_validation_scope": "same fresh cache root and exact compiler/options/includes; no claimed per-command temporary/cache mapping",
            "source_launch_abi": {
                "source": "csrc/jit_kernels/impls/sm120_fp8_fp4_gemm_1d1d.hpp",
                "sha256": actual_sources[
                    "csrc/jit_kernels/impls/sm120_fp8_fp4_gemm_1d1d.hpp"
                ],
                "gemm_argument_names": [
                    "gmem_d",
                    "gmem_c",
                    "gmem_a_ptr",
                    "gmem_b_ptr",
                    "grouped_layout",
                    "tensor_map_buffer",
                    "gmem_workspace",
                    "m",
                    "n",
                    "k",
                    "stride_cd_m",
                    "stride_cd_n",
                    "stride_cd_batch",
                    "tensor_map_a",
                    "tensor_map_b",
                    "tensor_map_sfa",
                    "tensor_map_sfb",
                    "tensor_map_cd",
                ],
                "scope": "source-declared names/order only; compiled offsets queried separately; original Driver values pending",
            },
            "log_artifacts": [
                aot.artifact_receipt("raw_log", name, staging)
                for name in ("worker.stdout.log", "worker.stderr.log")
            ],
            "measurement_completed": True,
        }
    )
    common._json(staging / "measurement.json", result)
    aot.publish_staging_directory(staging, args.output)


def produce(args):
    """One fresh child; only validated evidence is atomically published.

    Failed staging is retained for inspection. Competing publishers targeting
    the same final name must be serialized, as in the shared AOT publisher.
    """
    if args.output.exists() or args.output.is_symlink():
        raise common.QkvProbeError("output must be a fresh nonexistent directory")
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{args.output.name}.dense-ffn-", dir=args.output.parent
        )
    )
    (staging / "deepgemm-cache").mkdir()
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("DG_", "CUBLAS_LOG", "CUBLASLT_LOG"))
    }
    environment.update(
        {
            "DG_JIT_CACHE_DIR": str(staging / "deepgemm-cache"),
            "DG_JIT_DEBUG": "1",
            "DG_PRINT_CONFIGS": "1",
            "DG_JIT_USE_NVRTC": "0",
            "DG_JIT_PRINT_COMPILER_COMMAND": "1",
            "VLLM_USE_DEEP_GEMM": "1",
            "VLLM_USE_DEEP_GEMM_E8M0": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )
    command = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--worker",
        "--expected-model-root-sha256",
        args.expected_model_root_sha256,
    ]
    for name in _PATH_ARGS:
        command += [
            "--" + name.replace("_", "-"),
            str(staging if name == "output" else getattr(args, name)),
        ]
    try:
        with (
            (staging / "worker.stdout.log").open("wb") as stdout,
            (staging / "worker.stderr.log").open("wb") as stderr,
        ):
            worker = subprocess.run(
                command,
                env=environment,
                stdout=stdout,
                stderr=stderr,
                check=False,
                timeout=600,
            )
        if worker.returncode:
            raise common.QkvProbeError(
                f"dense worker failed: exit {worker.returncode}; retained {staging}"
            )
        _publish(args, staging)
    except Exception as error:
        # Preserve an explicit indeterminate-root error from the shared publisher.
        if staging.is_dir():
            (staging / "measurement.json").unlink(missing_ok=True)
            common._json(
                staging / "failure.json",
                {
                    "measurement_completed": False,
                    "native_plugin_accepted": False,
                    "error": str(error),
                },
            )
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in _PATH_ARGS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--expected-model-root-sha256", required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        common._same(
            args.expected_model_root_sha256,
            _MODEL_ROOT_SHA256,
            "fixed dense Package root SHA",
        )
        for name in _PATH_ARGS:
            path = getattr(args, name)
            if ".." in path.parts:
                raise common.QkvProbeError("parent traversal argument: " + name)
            path = path.absolute()
            if any(p.is_symlink() for p in (path, *path.parents)):
                raise common.QkvProbeError("symlink argument: " + name)
            setattr(args, name, path)
        if not args.worker and args.output.exists():
            raise common.QkvProbeError("output must be a fresh nonexistent directory")
        _bound_input(args.input_receipt, args.input_raw)
        _worker(args) if args.worker else produce(args)
        return 0
    except Exception as error:  # noqa: BLE001 -- failed observations are not acceptance
        print(json.dumps({"measurement_completed": False, "error": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
