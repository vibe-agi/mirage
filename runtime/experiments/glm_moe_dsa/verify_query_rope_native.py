"""Offline query/RoPE Driver or Resident Plugin comparison, not layer acceptance."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import query_rope_probe as capture

aot, common = capture.aot, capture.common
MODES = ("upstream_guarded", "plan_guarded", "upstream_exact", "plan_exact")
PLUGIN_MODES = (
    "instance0_guarded",
    "instance1_guarded",
    "instance0_exact",
    "instance1_exact",
)
OUTPUTS = (("query", 73728), ("index_q_fp8", 4096), ("adjusted_weights", 128))
MEASUREMENT_SHA256 = "9a38545effd1a845c7eb3e8af991dc9f6ce31c74ce886ed5869b689f96ee2620"
MEASUREMENT_HASHES = (
    MEASUREMENT_SHA256,
    "87efa281d0673adae554b6c50851ea2cf5aaa70c682383278cb2abe7dda647a1",
)
MODEL_ROOT_SHA256 = "1a28dd005b11bb32729ced6d8ecd520f3f5f9ced6a31798202fb33e44a3a3ee4"
# The measurement remains bound to its original root. This second immutable
# Package has independently verified identical Resident views/table, but its
# own Plan/root/Binding. This is not arbitrary root or shape-only admission.
_CONSUMER_MODEL_ROOTS = (
    MODEL_ROOT_SHA256,
    "53ac677ca1087e0d546ae1a762f6f49c244e6214ef6bcccef4630012e2f9d442",
)
CUBIN_SHA256 = "674f22379bf1f4117331f5aa705faddcabe7f81c18db70f04d08e0f7dbc7ddb0"
ROPE_SHA256 = "f26533b4bd8b82ac182e2ea57aa51567140d8e29499f0aa6717d3c69ffda7719"
CAPTURE_SHA256 = "97cf8939880a020804fe4406527651149eef2c4b50c82df8aaa10d50a9abdaab"
_PROFILE_IDENTITY_SHA256 = (
    "c5aac5895b146506c72240ea8a467a283fdd7be98a062806ecd370ff5a82a9d1"
)
_CALLABLES_SHA256 = "dfe5edc3f436550b90d25d001892aee96804d772a22de30142cf07fc18679c28"
PROBE_SOURCE_SHA256 = "b637f6e040314edbf054fc372826d9b6b3a04405126f7a1c15ee09f6b337b622"
PLUGIN_SOURCE_SHA256 = {
    "query_rope/tools/plugin_probe.cpp": "ef4f6544e1ab6ee56c802c820673982b4cde84677ad40be994bc61cbefd796a0",
    "query_rope/src/plugin.cpp": "365dc5e732020a2f9931a6f46a7589e6ded478c6a218f3956b6a853a45559eeb",
    "query_rope/include/mirage/backends/glm_moe_dsa_resident/query_rope_plugin.hpp": "05e971423765c3c4055617ca4d1b2ff3df6ded222f1810c143b5d5e21d1f6507",
    "query_rope/CMakeLists.txt": "ae41071b808bf0456ffe6d357755c02c045911f0b1dc52b2da1b509954066284",
    "cmake/embed_cubin.cmake": "46d7c0322740138438fcc2dc6cbedcac7099ffc04193b23eeef82c43975f5b4c",
}
_HERE = Path(__file__).resolve().parent
# Historical producer receipts remain immutable. This consumer uses only these
# explicitly reviewed reader/binding corrections; unknown source drift fails.
_CONSUMER_HELPER_TRANSITIONS = {
    "qkv_a_probe.py": (
        "3a47d51044dd835408ecdbcb90ad82b8467adda0aa589db05d8efbe4be9a8e64",
        "d2efdd27f0d6ace4aeb0d1272780b3343ec3ece17159b7ebc2943767eca08319",
    ),
    "verify_resident_operand_oracle.py": (
        "d4f34de21fc5416211dcce37cca899225a9b0e9f691f7389dcc44051109d35a9",
        "a7813b2f694539b9c32817ae3be11bef5baf90f689595aab60ec8872e60bac49",
    ),
}
_CONSUMER_PACKAGE_SOURCES = {
    "io_reader.py": "aed58d6107ef2cc52c7bf9cdab41567f36b472268ee543f3b5bcd8c8d5461749",
    "model_package.py": "fd0c9ff3e3bb29703267d0908caad7298efcb3f15623d0cd3bcab72b18a0b050",
    "package.py": "463181f808917367420dbb2f599c5daaac0c21269e23556c8aa0514265a21c69",
}
_PROBE_SOURCE = (
    _HERE.parents[1] / "backends/glm_moe_dsa_resident/query_rope/tools/native_probe.cpp"
)
sys.path.insert(0, str(_HERE.parents[2] / "src"))
import verify_resident_operand_oracle as operands

# dtype, width, shape, strides, physical storage bytes, element offset.
_LAYOUTS = {
    "q_pe": ("torch.bfloat16", 2, [1, 64, 64], [16384, 256, 1], 32768, 192),
    "ql_nope": ("torch.bfloat16", 2, [1, 64, 512], [512, 512, 1], 65536, 0),
    "index_q": ("torch.bfloat16", 2, [1, 32, 128], [4096, 128, 1], 8192, 0),
    "index_weights": ("torch.bfloat16", 2, [1, 32], [160, 1], 320, 128),
    "positions": ("torch.int64", 8, [1], [1], 8, 0),
    "q_scale": ("torch.float32", 4, [], [], 4, 0),
    "q_rope_table": ("torch.bfloat16", 2, [1048576, 64], [64, 1], 134217728, 0),
    "index_rope_table": ("torch.bfloat16", 2, [1048576, 64], [64, 1], 134217728, 0),
    "q_pe_out": ("torch.bfloat16", 2, [1, 64, 64], [4096, 64, 1], 8192, 0),
    "index_q_fp8": ("torch.float8_e4m3fn", 1, [1, 32, 128], [4096, 128, 1], 4096, 0),
    "adjusted_weights": ("torch.float32", 4, [1, 32], [160, 1], 128, 0),
    "query": ("torch.bfloat16", 2, [1, 64, 576], [36864, 576, 1], 73728, 0),
}
_LAYOUTS.update(concat_q_pe=_LAYOUTS["q_pe_out"], concat_ql_nope=_LAYOUTS["ql_nope"])
_FILES = {
    **capture.ARTIFACT_FILES,
    **{
        role + "." + form: role + "." + form + ".bin"
        for role in _LAYOUTS
        for form in ("logical", "storage")
    },
}
_same = common._same


def _regular_path(path):
    # Static non-regular/symlink refusal; not a hostile concurrent-rename claim.
    path = Path(path).absolute()
    if any(part.is_symlink() for part in (path, *path.parents)) or not path.is_file():
        raise ValueError("query input must be a regular non-symlink file")
    return path


def verify_artifacts(root, artifacts):
    """Hash the admitted complete manifest; retain only small files/table prefixes."""
    retained = {}
    for role, row in artifacts.items():
        _same(
            [row["role"], row["file"]], [role, _FILES[role]], "query artifact filename"
        )
        path = _regular_path(root / row["file"])
        _same(
            aot.artifact_receipt(role, row["file"], root),
            row,
            "query complete artifact " + role,
        )
        with path.open("rb") as stream:
            payload = stream.read(
                16384
                if role.startswith(("q_rope_table.", "index_rope_table."))
                else row["bytes"] + 1
            )
        if role.startswith(("q_rope_table.", "index_rope_table.")):
            _same(
                [len(payload), aot.sha256(payload)],
                [16384, ROPE_SHA256],
                "query RoPE prefix",
            )
        else:
            _same(
                [len(payload), aot.sha256(payload)],
                [row["bytes"], row["sha256"]],
                "query retained artifact",
            )
        retained[role] = payload
    return retained


def package_input(package, read, raw, expected_root):
    """Consume the retained Package reader, not a recalculated Resident recipe."""
    if type(expected_root) is not str or expected_root not in _CONSUMER_MODEL_ROOTS:
        raise ValueError("query unreviewed consumer Package root")
    _same(
        package["verification"]["model_index_sha256"],
        expected_root,
        "query Package root",
    )
    identity = package["verification"]["identity"]
    for key, expected in {
        "model_id": capture.layer_probe.freezer.MODEL_ID,
        "revision": capture.layer_probe.freezer.MODEL_REVISION,
        "source_layout_sha256": capture.layer_probe.freezer.SOURCE_LAYOUT_SHA256,
        "target_sm": "sm_121",
        "compute_dtype": "bf16",
        "checkpoint_storage_dtype": "fp8",
        "accumulation_dtype": "fp32",
        "kernel_plugin_abi": 1,
    }.items():
        _same(identity[key], expected, "query Package identity " + key)
    matches = [
        v for v in package["views"] if v["view_id"] == "resident.rope.cos_sin_cache"
    ]
    if len(matches) != 1:
        raise ValueError("query requires one published RoPE view")
    view = matches[0]
    for key, expected in {
        "dtype": "bf16",
        "element_bytes": 2,
        "shape": [128, 64],
        "element_strides": [64, 1],
        "bytes": 16384,
        "length": 16384,
    }.items():
        _same(view[key], expected, "query Package RoPE " + key)
    nodes = [
        n
        for n in package["plan"]["nodes"]
        if n["node_id"] == "layer.0.query_rope_quant"
    ]
    if len(nodes) != 1:
        raise ValueError("query requires one actual Package query node")
    for key, expected in {
        "kernel_id": "glm_moe_dsa.fused_query_rope_quant.v1",
        "inputs": [
            "activation.layer.0.q",
            "activation.layer.0.q_latent",
            "input.positions",
            "activation.layer.0.raw_index_query",
            "activation.layer.0.index_weights",
        ],
        "outputs": [
            "activation.layer.0.mla_query",
            "activation.layer.0.index_query_fp8",
            "activation.layer.0.index_query_weight",
        ],
        "resident_views": [view["view_id"]],
        "mutable_state": [],
        "workspace_bytes": 0,
        "workspace_alignment": 256,
    }.items():
        _same(nodes[0][key], expected, "query Package node " + key)
    rope = read(view["view_id"])
    _same(len(rope), 16384, "query retained Package RoPE extent")
    for role in ("q_rope_table", "index_rope_table"):
        for form in ("logical", "storage"):
            _same(
                rope == raw[role + "." + form],
                True,
                "query Package/capture RoPE prefix",
            )
    inputs = [rope]
    for role in ("q_pe", "ql_nope", "index_q", "index_weights", "positions"):
        value = raw[role + ".storage"]
        _same(len(value), _LAYOUTS[role][4], "query original input storage extent")
        inputs.append(value)
    if inputs[-1] != bytes(8):
        raise ValueError("query native input position must be zero")
    payload = b"".join(inputs)
    _same(len(payload), 123208, "query input protocol")
    return payload, {
        "view": dict(view),
        "query_node": dict(nodes[0]),
        "read_bytes": len(rope),
        "sha256": aot.sha256(rope),
        "view_relative_offset": 0,
    }


def measurement_contract(measured):
    """Validate semantics inside an externally SHA-bound first/repeat receipt."""
    for key, expected in {
        "measurement_completed": True,
        "worker_execution_completed": True,
        "full_layer_qualified": False,
        "parity_verified": False,
        "full_model": False,
        "aot_bundle": False,
        "unhooked_chain": False,
        "complete_uma_budget_proven": False,
        "shared_indexer_qualified": False,
        "nonzero_positions_qualified": False,
        "layer_id": 0,
        "token_id": 42,
        "position": 0,
        "max_positions": 128,
        "block_size": 64,
        "kernel_calls": 1,
        "concat_calls": 1,
        "attention_patch_qualification": "pending",
        "backend_geometry": capture._BACKEND_GEOMETRY,
        "source_extension": capture._SOURCES,
        "installed_source_extension": capture._INSTALLED_SOURCES,
        "compiler_source_sha256": capture.rope_probe._TRITON_FILES,
        "helper_source_sha256": capture.HELPERS,
        "probe_source_sha256": CAPTURE_SHA256,
        "binary": {"elf_arch": "sm_121a", "embedded_ptx": False},
    }.items():
        _same(measured.get(key), expected, "query measurement " + key)
    _same(
        measured["target"],
        {
            "model_id": capture.layer_probe.freezer.MODEL_ID,
            "revision": capture.layer_probe.freezer.MODEL_REVISION,
            "config_sha256": capture.layer_probe.freezer.CONFIG_SHA256,
            "index_sha256": capture.layer_probe.freezer.INDEX_SHA256,
        },
        "query official Target",
    )
    for key, expected in (
        ("worker_reference_profile", _PROFILE_IDENTITY_SHA256),
        ("actual_callables", _CALLABLES_SHA256),
    ):
        _same(
            aot.sha256(aot.canonical_json(measured[key])),
            expected,
            "query frozen " + key,
        )
    source = measured["backend_source_reconciliation"]
    _same(
        source,
        capture.backend_source_evidence(
            {"python_source": {"files": [source["binding_row"]]}},
            source["upstream"],
            source["installed"],
        ),
        "query source reconciliation",
    )
    _same(
        sorted(measured["captures"]), sorted(_LAYOUTS), "query fourteen tensor captures"
    )
    expected_files = dict(capture.ARTIFACT_FILES)
    for role, (dtype, width, shape, strides, size, offset) in _LAYOUTS.items():
        row = measured["captures"][role]
        _same(row["finite"], True, "query captured finite " + role)
        tensor = row["tensor"]
        _same(
            [
                tensor[key]
                for key in (
                    "dtype",
                    "element_bytes",
                    "shape",
                    "element_strides",
                    "storage_bytes",
                    "storage_offset",
                    "device",
                )
            ],
            [dtype, width, shape, strides, size, offset, "cuda:0"],
            "query layout " + role,
        )
        for form, length in (("logical", math.prod(shape) * width), ("storage", size)):
            name = role + "." + form
            expected_files[name] = name + ".bin"
            _same(row[form], name, "query capture role")
            _same(measured["artifacts"][name]["bytes"], length, "query captured extent")
    _same(sorted(measured["artifacts"]), sorted(expected_files), "query 34 artifacts")
    for role, filename in expected_files.items():
        row = measured["artifacts"][role]
        _same([row["role"], row["file"]], [role, filename], "query artifact path")
        if (
            type(row["bytes"]) is not int
            or not 0 < row["bytes"] <= 134217728
            or re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) is None
        ):
            raise common.QkvProbeError("query artifact size/hash is invalid")
    compiler = measured["compiler"]
    for key, expected in {
        "entry": "_fused_q_kernel",
        "grid": [3, 1, 32],
        "block": [32, 1, 1],
        "shared_memory_bytes": 0,
        "pdl": False,
        "packed_metadata": [1, 1, 0],
        "implicit_scratch_bytes": {"global": 0, "profile": 0},
    }.items():
        _same(compiler[key], expected, "query compiler " + key)
    params = compiler["driver_parameters"]
    _same(
        [p["name"] for p in params],
        [name for name in capture.ARGUMENT_NAMES if name not in capture._CONSTANTS]
        + ["global_scratch", "profile_scratch"],
        "query 32 Driver parameters",
    )
    for index, bits in ((26, "f304b53d"), (27, "f304353e")):
        _same(
            [
                params[index]["type"],
                params[index]["bytes"],
                params[index]["packed_little_endian_hex"],
            ],
            ["fp32", 4, bits],
            "query native FP32 weight scale",
        )
    for index in (30, 31):
        _same(
            [
                params[index]["implicit"],
                params[index]["required_bytes"],
                params[index]["value"],
            ],
            [True, 0, None],
            "query absent implicit scratch",
        )
    _same(
        [measured["artifacts"]["cubin"][key] for key in ("bytes", "sha256")],
        [34128, CUBIN_SHA256],
        "query original cubin",
    )


def check_result(
    raw: bytes, expected: dict[str, bytes], *, resident_plugin=False
) -> dict:
    if type(resident_plugin) is not bool:
        raise ValueError("query resident_plugin must be an explicit bool")
    if len(raw) != 311808:
        raise ValueError("query/RoPE result length differs")
    for role, size in OUTPUTS:
        if len(expected[role]) != size:
            raise ValueError("query/RoPE reference length differs")
    if (
        any(
            bits & 0x7F80 == 0x7F80
            for (bits,) in struct.iter_unpack("<H", expected["query"])
        )
        or any(bits & 0x7F == 0x7F for bits in expected["index_q_fp8"])
        or any(
            not math.isfinite(value)
            for (value,) in struct.iter_unpack("<f", expected["adjusted_weights"])
        )
    ):
        raise ValueError("query/RoPE reference is nonfinite")
    modes, offset = {}, 0
    for mode in PLUGIN_MODES if resident_plugin else MODES:
        pieces = {}
        for role, size in OUTPUTS:
            piece = raw[offset : offset + size]
            if piece != expected[role]:
                raise ValueError(f"query/RoPE {mode}/{role} is not byte-exact")
            pieces[role] = {
                "bytes": size,
                "sha256": aot.sha256(piece),
                "bitwise_equal": True,
            }
            offset += size
        modes[mode] = pieces
    return {
        "numerical_gate_passed": True,
        "modes": modes,
        "result_bytes": len(raw),
        "result_sha256": aot.sha256(raw),
    }


def _read(path, maximum):
    path = _regular_path(path)
    if path.stat().st_size > maximum:
        raise ValueError("query input exceeds its bounded extent")
    raw = path.read_bytes()
    if len(raw) > maximum:
        raise ValueError("query input changed length")
    return raw


def _sources(measured, *, resident_plugin=False):
    if type(resident_plugin) is not bool:
        raise ValueError("query resident_plugin must be an explicit bool")
    expected = {**capture.HELPERS, "query_rope_probe.py": CAPTURE_SHA256}
    _same(measured.get("helper_source_sha256"), capture.HELPERS,
          "query historical producer helper sources")
    for name, (producer, consumer) in _CONSUMER_HELPER_TRANSITIONS.items():
        _same(expected[name], producer, "query reviewed producer identity " + name)
        expected[name] = consumer
    actual = {
        name: aot.sha256(_read(_HERE / name, 4 * 1024 * 1024)) for name in expected
    }
    _same(actual, expected, "query reviewed consumer helper sources")
    for name, expected_hash in _CONSUMER_PACKAGE_SOURCES.items():
        actual_hash = aot.sha256(_read(_HERE.parents[2] / "src/mirage" / name,
                                     4 * 1024 * 1024))
        _same(actual_hash, expected_hash, "query reviewed Package source " + name)
        actual["mirage/" + name] = actual_hash
    actual["aot_freeze_support"] = aot.sha256(
        _read(Path(aot.__file__), 4 * 1024 * 1024)
    )
    _same(
        actual["aot_freeze_support"],
        measured["worker_reference_profile"]["sources"]["helper_source_sha256"][
            "aot_freeze_support"
        ],
        "query publisher helper",
    )
    if resident_plugin:
        plugin = {
            name: aot.sha256(_read(_PROBE_SOURCE.parents[2] / name, 4 * 1024 * 1024))
            for name in PLUGIN_SOURCE_SHA256
        }
        _same(plugin, PLUGIN_SOURCE_SHA256, "query frozen Resident Plugin sources")
        actual.update(plugin)
    else:
        actual["native_probe.cpp"] = aot.sha256(_read(_PROBE_SOURCE, 4 * 1024 * 1024))
        if PROBE_SOURCE_SHA256 is None:
            raise ValueError("query native probe source is not frozen")
        _same(
            actual["native_probe.cpp"],
            PROBE_SOURCE_SHA256,
            "query frozen native probe source",
        )
    actual["verifier"] = aot.sha256(_read(Path(__file__), 4 * 1024 * 1024))
    return actual


def _cubin_storage(binary, cubin):
    """One readonly loadable copy; DWARF const-value bytes are not loaded code."""
    offset = struct.unpack_from("<Q", binary, 40)[0]
    width, count, names_index = struct.unpack_from("<HHH", binary, 58)
    if width != 64 or count < 2 or names_index >= count or offset < 64 or offset + width * count > len(binary):
        raise ValueError("query native ELF section table is invalid")
    sections = [struct.unpack_from("<IIQQQQIIQQ", binary, offset + i * width) for i in range(count)]
    strings = sections[names_index]
    if strings[1] != 3 or strings[4] + strings[5] > len(binary):
        raise ValueError("query native ELF section names are invalid")
    names = binary[strings[4]:strings[4] + strings[5]]
    ranges = []
    for name_offset, kind, flags, _, start, size, *_ in sections:
        if kind == 8:  # SHT_NOBITS occupies memory but has no file bytes.
            continue
        end = names.find(b"\0", name_offset)
        if name_offset >= len(names) or end < 0 or start + size > len(binary):
            raise ValueError("query native ELF section extent/name differs")
        name = names[name_offset:end].decode("ascii", "strict")
        ranges.append((name, kind, flags, start, start + size))
    matches, cursor = [], 0
    while (found := binary.find(cubin, cursor)) >= 0:
        owners = [row for row in ranges if row[3] <= found and found + len(cubin) <= row[4]]
        if len(owners) != 1 or len(matches) >= 8:
            raise ValueError("query cubin has unclassified/overlapping ELF storage")
        name, kind, flags, *_ = owners[0]
        loadable = kind == 1 and bool(flags & 2) and not flags & (1 | 4)
        debug = kind == 1 and flags == 0 and name == ".debug_info"
        if not (loadable or debug):
            raise ValueError("query cubin copy is not readonly data or nonloaded DWARF")
        matches.append({"section": name, "file_offset": found, "loadable": loadable})
        cursor = found + 1
    if sum(row["loadable"] for row in matches) != 1:
        raise ValueError("query native binary must contain exactly one readonly loadable cubin")
    return matches


def _probe_evidence(probe, expected_sha, cubin, cuda_home, cubin_path):
    if (
        type(expected_sha) is not str
        or re.fullmatch(r"[0-9a-f]{64}", expected_sha) is None
    ):
        raise ValueError("query requires an external native binary SHA-256")
    binary = _read(probe, 128 * 1024 * 1024)
    _same(aot.sha256(binary), expected_sha, "query external native binary SHA")
    if (
        len(binary) < 64
        or binary[:6] != b"\x7fELF\x02\x01"
        or struct.unpack_from("<H", binary, 18)[0] != 183
    ):
        raise ValueError("query native binary must be a little-endian AArch64 ELF64")
    _same(
        [len(cubin), aot.sha256(cubin)],
        [34128, CUBIN_SHA256],
        "query embedded original cubin",
    )
    storage = _cubin_storage(binary, cubin)
    elf = aot.inspect_single_elf_no_ptx(
        cuda_home, cubin_path, expected_elf_arch="sm_121a"
    )
    _same(
        list(aot.kernel_entry_symbols(cuda_home, cubin_path)),
        ["_fused_q_kernel"],
        "query single frozen entry",
    )
    return {
        "sha256": expected_sha,
        "bytes": len(binary),
        "architecture": "aarch64",
        "embedded_cubin_sha256": CUBIN_SHA256,
        "embedded_cubin_bytes": 34128,
        "embedded_cubin_occurrences": len(storage),
        "loadable_cubin_occurrences": 1,
        "nonloaded_debug_cubin_occurrences": len(storage) - 1,
        "embedded_cubin_storage": storage,
        "cubin_binary": elf,
        "inspector_sha256": aot.file_sha256(
            (cuda_home / "bin/cuobjdump").resolve(strict=True)
        ),
        "build_command_observed": False,
    }


def execute_native(
    probe, native_input, expected, staging, *, memcheck, resident_plugin=False
):
    if type(resident_plugin) is not bool:
        raise ValueError("query resident_plugin must be an explicit bool")
    _same(len(native_input), 123208, "query native stdin bytes")
    command, sanitizer = [str(probe.absolute())], None
    if memcheck:
        executable = shutil.which("compute-sanitizer")
        if executable is None:
            raise ValueError("Compute Sanitizer is unavailable")
        tool = Path(executable).resolve(strict=True)
        sanitizer = {
            "tool": str(tool),
            "sha256": aot.sha256(_read(tool, 128 * 1024 * 1024)),
            "padding_bytes": 128,
        }
        command = [
            str(tool),
            "--tool",
            "memcheck",
            "--padding",
            "128",
            "--leak-check",
            "full",
            "--error-exitcode",
            "99",
            "--log-file",
            str(staging / "memcheck.log"),
            *command,
        ]
    try:
        child = subprocess.run(
            command,
            input=native_input,
            capture_output=True,
            timeout=300,
            check=False,
            env={**os.environ, "CUDA_DISABLE_PTX_JIT": "1", "CUDA_CACHE_DISABLE": "1"},
        )
    except subprocess.TimeoutExpired as error:
        (staging / "native.bin").write_bytes(error.stdout or b"")
        (staging / "stderr.log").write_bytes(error.stderr or b"")
        raise
    (staging / "native.bin").write_bytes(child.stdout)
    (staging / "stderr.log").write_bytes(child.stderr)
    if child.returncode:
        raise ValueError(f"query native probe failed with exit {child.returncode}")
    if memcheck:
        log = _read(staging / "memcheck.log", 64 * 1024 * 1024)
        if sorted(re.findall(rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log)) != [
            (b"ERROR", b"0 errors"),
            (b"LEAK", b"0 bytes leaked in 0 allocations"),
        ]:
            raise ValueError(
                "query device memcheck did not report zero errors and zero leaks"
            )
        sanitizer["log_sha256"] = aot.sha256(log)
    return check_result(
        child.stdout, expected, resident_plugin=resident_plugin
    ), sanitizer


def run(
    measurement,
    package_root,
    probe,
    output,
    *,
    expected_probe_sha256,
    expected_measurement_sha256=MEASUREMENT_SHA256,
    expected_model_root_sha256=MODEL_ROOT_SHA256,
    cuda_home=Path("/usr/local/cuda"),
    memcheck=False,
    resident_plugin=False,
):
    measurement, package_root, probe, output, cuda_home = map(
        Path, (measurement, package_root, probe, output, cuda_home)
    )
    output = output.absolute()
    if output.exists() or any(p.is_symlink() for p in (output, *output.parents)):
        raise ValueError("query output must be a fresh non-symlink path")
    if type(resident_plugin) is not bool:
        raise ValueError("query resident_plugin must be an explicit bool")
    if (
        type(memcheck) is not bool
        or expected_measurement_sha256 not in MEASUREMENT_HASHES
    ):
        raise ValueError("query unknown measurement or invalid memcheck flag")
    if (
        type(expected_model_root_sha256) is not str
        or expected_model_root_sha256 not in _CONSUMER_MODEL_ROOTS
    ):
        raise ValueError("query unreviewed consumer Package root")
    staging = Path(tempfile.mkdtemp(prefix=".query-rope-native-", dir=output.parent))
    try:
        encoded = _read(measurement / "measurement.json", 4 * 1024 * 1024)
        _same(
            aot.sha256(encoded),
            expected_measurement_sha256,
            "query external measurement SHA",
        )
        measured = json.loads(encoded)
        measurement_contract(measured)
        sources = _sources(measured, resident_plugin=resident_plugin)
        raw = verify_artifacts(measurement, measured["artifacts"])
        for role in _LAYOUTS:
            physical = raw[role + ".storage"]
            if role == "q_pe":
                logical = b"".join(
                    physical[384 + head * 512 : 512 + head * 512] for head in range(64)
                )
            elif role == "index_weights":
                logical = physical[256:320]
            else:
                logical = physical
            _same(
                logical == raw[role + ".logical"],
                True,
                "query logical/storage closure " + role,
            )
        for left, right in (("concat_q_pe", "q_pe_out"), ("concat_ql_nope", "ql_nope")):
            _same(
                raw[left + ".logical"] == raw[right + ".logical"],
                True,
                "query original concat input",
            )
        query = b"".join(
            raw["ql_nope.logical"][head * 1024 : (head + 1) * 1024]
            + raw["q_pe_out.logical"][head * 128 : (head + 1) * 128]
            for head in range(64)
        )
        _same(
            query == raw["query.logical"], True, "query complete original concat output"
        )
        _same(
            raw["q_scale.logical"].hex(), "0000803f", "query unused upstream scale one"
        )
        used = sorted(
            {
                int(index)
                for index in re.findall(
                    rb"ld\.param\.[^;\n]*\[_fused_q_kernel_param_(\d+)\]",
                    raw["ptx_diagnostic"],
                )
            }
        )
        _same(
            used,
            list(range(14)) + list(range(21, 30)),
            "query PTX loaded parameter indices",
        )
        binary = _probe_evidence(
            probe,
            expected_probe_sha256,
            raw["cubin"],
            cuda_home,
            measurement / "kernel.cubin",
        )
        expected = {role: raw[role + ".logical"] for role, _ in OUTPUTS}
        with operands._verified_package(package_root, expected_model_root_sha256) as (
            package,
            read,
        ):
            native_input, selected = package_input(
                package, read, raw, expected_model_root_sha256
            )
            result, sanitizer = execute_native(
                probe,
                native_input,
                expected,
                staging,
                memcheck=memcheck,
                resident_plugin=resident_plugin,
            )
        # Same-FD complete Package closure has exited successfully before publication.
        _same(
            _sources(measured, resident_plugin=resident_plugin),
            sources,
            "query unchanged verifier/source identity",
        )
        _same(
            aot.sha256(_read(probe, 128 * 1024 * 1024)),
            expected_probe_sha256,
            "query unchanged binary",
        )
        _same(
            aot.sha256(_read(measurement / "measurement.json", 4 * 1024 * 1024)),
            expected_measurement_sha256,
            "query unchanged measurement",
        )
        _same(
            {
                role: aot.sha256(value)
                for role, value in verify_artifacts(
                    measurement, measured["artifacts"]
                ).items()
            },
            {role: aot.sha256(value) for role, value in raw.items()},
            "query unchanged complete artifacts",
        )
        receipt = {
            "schema_version": 1,
            "kind": "glm-moe-dsa-query-rope-resident-plugin-probe"
            if resident_plugin
            else "glm-moe-dsa-query-rope-native-driver-probe",
            "scope": (
                "isolated layer0 token42 position0 full-indexer Resident Plugin fused_q plus concat; not complete attention or ModelRuntime"
                if resident_plugin
                else "isolated layer0 token42 position0 full-indexer fused_q plus concat; not complete attention or Plugin"
            ),
            "measurement_sha256": expected_measurement_sha256,
            "package": package["verification"],
            "package_operand": selected,
            "input_bytes": len(native_input),
            "input_sha256": aot.sha256(native_input),
            "input_artifacts": measured["artifacts"],
            "expected_outputs_uploaded": False,
            "probe_binary": binary,
            "source_sha256": sources,
            "producer_helper_source_sha256": measured["helper_source_sha256"],
            "reviewed_consumer_helper_transitions": {
                name: {"producer_sha256": producer, "consumer_sha256": consumer}
                for name, (producer, consumer) in _CONSUMER_HELPER_TRANSITIONS.items()
            },
            "reference_worker_profile": measured["worker_reference_profile"],
            "backend_source_reconciliation": measured["backend_source_reconciliation"],
            "attention_patch_qualification": "pending",
            "full_layer_qualified": False,
            "model_runtime_qualified": False,
            "resident_plugin_execution": resident_plugin,
            "complete_uma_budget_proven": False,
            "aot_bundle": False,
            "native_repetitions_per_case": 2,
            "guard_bytes_each_side": 256,
            "exact_sized_modes": list((PLUGIN_MODES if resident_plugin else MODES)[2:]),
            "readonly_guard_checks": "frozen native probe checks before successful exit",
            "plan_null_parameter_indices": [14, 17, 20, 30, 31],
            "ptx_unused_parameter_indices": list(range(14, 21)) + [30, 31],
            "launch_allocation_trace": False,
            "device_memcheck": memcheck,
            "compute_sanitizer": sanitizer,
            **result,
        }
        if resident_plugin:
            receipt["resident_plugin_instances"] = 2
        common._json(staging / "receipt.json", receipt)
        aot.publish_staging_directory(staging, output)
    except BaseException as error:
        if staging.is_dir():
            common._json(
                staging / "failure.json", {"accepted": False, "reason": str(error)}
            )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("measurement", "package-root", "probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-probe-sha256", required=True)
    parser.add_argument("--expected-measurement-sha256", default=MEASUREMENT_SHA256)
    parser.add_argument("--expected-model-root-sha256", default=MODEL_ROOT_SHA256)
    parser.add_argument("--cuda-home", type=Path, default=Path("/usr/local/cuda"))
    parser.add_argument("--memcheck", action="store_true")
    parser.add_argument(
        "--resident-plugin",
        action="store_true",
        help="verify the frozen two-instance Resident Plugin harness, not ModelRuntime",
    )
    args = parser.parse_args()
    run(
        args.measurement,
        args.package_root,
        args.probe,
        args.output,
        expected_probe_sha256=args.expected_probe_sha256,
        expected_measurement_sha256=args.expected_measurement_sha256,
        expected_model_root_sha256=args.expected_model_root_sha256,
        cuda_home=args.cuda_home,
        memcheck=args.memcheck,
        resident_plugin=args.resident_plugin,
    )


if __name__ == "__main__":
    main()
