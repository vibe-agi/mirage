"""Recheck fixed Query/RoPE captures and optional retained native output; no GPU."""
import argparse
import itertools
import json
import re
import struct
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXPERIMENTS = REPO / "runtime/experiments/glm_moe_dsa"
sys.path[:0] = [str(REPO / "src"), str(EXPERIMENTS)]
from full_generation_reference import capture
from target_batch_reference import query_rope_suffix as observer

PINS = ("0bda1454d58f4419664ca7432014b7a64fc81545083c7e285b24697ac072c15d", "83a9e55ff6fff8f40dd3094e122323c58a4a57a74fb41501a98f21cc6f3245e9")
NORMS = ("df47d010cb621daca4756695a34d59d8d845bd051cf962dc7e2c11b81fca4c36", "854d71fbde6d029f5aedae40e072fbcf422e9b7dc138d18635a07aa6d98d736a")
LATENTS = ("2421f0b80cb3093863b814da6b29097a254c7a2d5b3a779e98d4f321cb81d1fb", "ea9c0a5b2093e11952be5f89c24c666448aac383bcf214069db3def1e5f36a36")
QB = {"q_b": ("c9c39ab39f39df468a645a6ff52983bacc4f0e0165b761704e0f755341913f39", "bda15c6c424e22b29a80fa2c67ecba3b0286d09d51a433f3ebc7672d090316cb"),
      "indexer_q_b": ("617da99433b39d2876fea3b78b027b22aba0f107f6c2e2e7b06fc3dac1ae0ede", "2d68934e958bfc0667e8eaed9b6d5da43251666c404c24b4de7015201a95d8b3")}
STDOUT = ("e92afa8e5c0213e5b307fbfe4dc1303747a94fbc966a68dffe5f78a79038b178", "0b019ae6f3afa51020601b3938492432b687c91e5e2b6c81df0619836039adcb")
PROFILE = "c5aac5895b146506c72240ea8a467a283fdd7be98a062806ecd370ff5a82a9d1"


def same(actual, expected, label):
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(label + " differs")


def frozen(path, digest):
    raw = capture.read_regular(path)
    same(capture.sha(raw), digest, "frozen receipt SHA")
    return capture.json_object(raw)


def stable(value):
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items() if k not in ("object_id", "device_pointer", "storage_pointer")}
    return [stable(v) for v in value] if isinstance(value, list) else value


def project(raw, view):
    shape, strides = view["shape"] or [1], view["element_strides"] or [1]
    width, offset = view["element_bytes"], view["storage_offset"]
    same((len(raw), strides[-1]), (view["storage_bytes"], 1), "input storage/last stride")
    starts = [offset + sum(i * s for i, s in zip(index, strides))
              for index in itertools.product(*(range(n) for n in shape[:-1]))]
    same(all(0 <= start and (start + shape[-1]) * width <= len(raw) for start in starts), True, "input view bounds")
    return b"".join(raw[start * width:(start + shape[-1]) * width] for start in starts)


def check_ptx(raw, compiler):
    text = raw.decode()
    for key, expected in (("target", "sm_121a"), ("address_size", "64"), ("reqntid", "32")):
        same(re.findall(rf"(?m)^\s*\.{key}\s+([^\r\n]+)", text), [expected], "PTX " + key)
    entries = re.findall(r"\.visible\s+\.entry\s+(\w+)\s*\((.*?)\)", text, re.S)
    same(len(entries), 1, "PTX single entry")
    same(entries[0][0], compiler["entry"], "PTX entry")
    same([part.split() for part in entries[0][1].split(",")],
         [row["ptx_declaration"].split() for row in compiler["driver_parameters"]], "PTX full ordered ABI")


def source_bindings(document):
    implementation, source = document["implementation"], document["extra_observation"]["sources"]
    paths = {EXPERIMENTS / name: digest for name, digest in source["helpers"].items()}
    paths[Path(capture.__file__)] = "996652f989c7281dd77f7c74081808cea7cc537a0d552ab36c85962208dd5465"
    paths[REPO / "src/mirage/io_reader.py"] = "aed58d6107ef2cc52c7bf9cdab41567f36b472268ee543f3b5bcd8c8d5461749"
    paths[EXPERIMENTS / source["observer"]["path"]] = source["observer"]["sha256"]
    paths[EXPERIMENTS / "target_batch_reference/norm_rope_suffix.py"] = implementation["runner_sha256"]
    for name, digest in implementation["helper_source_sha256"].items():
        paths[EXPERIMENTS / (("target_batch_reference/" if name in ("boundary", "capture") else "") + name + ".py")] = digest
    profile_paths = {"norm_oracle_pins": EXPERIMENTS / "norm_oracle/oracle.py",
                     "capture_official": EXPERIMENTS / "bridge_fixture/capture_official.py",
                     "aot_freeze_support": REPO / "runtime/backends/deepgemm_aot/tools/aot_freeze_support.py"}
    for name, digest in implementation["worker_reference_profile"]["sources"]["helper_source_sha256"].items():
        paths[profile_paths.get(name, EXPERIMENTS / (name + ".py"))] = digest
    for path, digest in paths.items():
        same(capture.sha(capture.read_regular(path)), digest, "current source " + str(path.relative_to(REPO)))
    return {str(path.relative_to(REPO)): digest for path, digest in paths.items()}


def check(base):
    documents = [frozen(base / tag / "receipt.json", pin) for tag, pin in zip("ab", PINS)]
    a, b = documents
    same(a["artifacts"], b["artifacts"], "A/B raw descriptors")
    same(a["physical_views"], b["physical_views"], "A/B physical views")
    same(stable(a["extra_observation"]), stable(b["extra_observation"]), "A/B observation except addresses")
    same(len(a["artifacts"]), 45, "raw inventory")
    payloads = {}
    for role, row in a["artifacts"].items():
        payloads[role] = capture.load_raw(base / "a", row)
        same(payloads[role], capture.load_raw(base / "b", b["artifacts"][role]), "A/B actual raw " + role)
    sources, runs = {}, {}
    for index, (tag, document) in enumerate(zip("ab", documents)):
        same(capture.read_regular(base / (tag + ".exit-status")), b"0\n", "process exit")
        same(capture.read_regular(base / (tag + ".stderr.log")), b"", "process stderr")
        same(capture.sha(capture.read_regular(base / (tag + ".stdout.log"))), STDOUT[index], "process stdout")
        old = frozen(HERE / "latent-measurement" / ("reference-" + tag + ".json"), NORMS[index])
        for key in ("schema_version", "kind", "status", "scope", "target", "fixture", "load", "whole_suffix_comparison", "memory_ceiling_bytes"):
            same(document[key], old[key], "frozen full-suffix " + key)
        same(document["implementation"], dict(old["implementation"], runner_sha256=document["implementation"]["runner_sha256"]), "frozen implementation")
        same(capture.sha(json.dumps(document["implementation"]["worker_reference_profile"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()), PROFILE, "complete Worker profile")
        sources = source_bindings(document)
        latent_root = HERE / "latent-measurement" / tag
        latent = frozen(latent_root / "receipt.json", LATENTS[index])
        for role in old["artifacts"]:
            same(document["artifacts"][role], old["artifacts"][role], "historical Norm descriptor")
            same(document["physical_views"][role], old["physical_views"][role], "historical Norm view")
            same(payloads[role], capture.load_raw(latent_root, latent["artifacts"][role]), "historical 16 Norm raw")
        for left, right in (("query_q_latent_storage", "bmm_q_output_storage"), ("query_q_pe_storage", "bmm_q_input_storage")):
            same(payloads[left], capture.load_raw(latent_root, latent["artifacts"][right]), "latent producer " + left)
        for case, role, output in (("q_b", "query_q_pe_storage", "q_output"), ("indexer_q_b", "query_index_q_storage", "index_q")):
            root = HERE / "q-b-measurement" / (case + "-" + tag)
            qb = frozen(root / "measurement.json", QB[case][index])
            for target, name in ((role, output), ("normalized_q_c", "normalized_q_c")):
                row = qb["raw_artifacts"][name]
                raw = capture.read_regular(root / row["file"])
                same((len(raw), capture.sha(raw)), (row["bytes"], row["sha256"]), "q_b raw binding")
                same(payloads[target], raw, "q_b producer " + target)
        compiler = document["extra_observation"]["compiler"]
        check_ptx(payloads["query_artifact_kernel_ptx"], compiler)
        tensors = {row["name"]: row["tensor"] for row in compiler["ordered_signature"] if "tensor" in row}
        for role, (name, _, _) in {**observer._TENSOR_ARGUMENTS, **observer._KERNEL_OUTPUTS}.items():
            view = document["physical_views"][role + ("_logical_part0" if role in observer._ROPE_ROLES else "_logical")]
            same(stable(tensors[name]), view.get("source_view", view), "actual argument/view " + name)
            tensor = tensors[name]
            same(tensor["device_pointer"], tensor["storage_pointer"] + tensor["storage_offset"] * tensor["element_bytes"], "argument pointer offset")
        same(tensors["q_pe_out_ptr"], tensors["mqa_q_fp8_ptr"], "unused output alias")
        same(all(type(v) is int and 0 < v <= document["memory_ceiling_bytes"] for v in document["memory"].values()), True, "memory ceiling")
        runs[tag] = {"receipt_sha256": PINS[index], "raw_files": 45, "raw_bytes": sum(map(len, payloads.values())), "memory": document["memory"]}
    for role in observer._TENSOR_ARGUMENTS.keys() - observer._ROPE_ROLES:
        same(payloads[role + "_logical"], project(payloads[role + "_storage"], a["physical_views"][role + "_logical"]), "logical/full storage " + role)
    rope = payloads["query_q_rope_table_storage_part0"] + payloads["query_q_rope_table_storage_part1"]
    for role, form, part in itertools.product(observer._ROPE_ROLES, ("logical", "storage"), range(2)):
        key = f"{role}_{form}_part{part}"
        view = a["physical_views"][key]
        same((view["part_index"], view["byte_offset"], view["total_bytes"], view["complete_sha256"]), (part, part * 67108864, len(rope), capture.sha(rope)), "complete RoPE parts")
        same(payloads[key], rope[part * 67108864:(part + 1) * 67108864], "RoPE part bytes/order")
    same(payloads["query_positions_logical"], payloads["positions"], "actual suffix positions")
    for role in ("kpe_rope_rows", "index_rope_rows"):
        same(rope[2048 * 128:2050 * 128], payloads[role], "consumed RoPE rows")
    query = payloads["query_mla_query_logical"]
    for role, fmt, exponent in (("query_mla_query", "<H", 0x7f80), ("query_index_q_fp8", "<B", 0x7f), ("query_adjusted_weights", "<I", 0x7f800000)):
        same(all(word & exponent != exponent for (word,) in struct.iter_unpack(fmt, payloads[role + "_logical"])), True, "finite full output " + role)
    same(b"".join(query[i:i + 1024] for i in range(0, len(query), 1152)), payloads["query_q_latent_logical"], "unchanged concat latent prefix")
    for role, old in (("query_mla_query_logical", "mqa_query"), ("query_index_weights_storage", "indexer_wk")):
        same((len(payloads[role]), capture.sha(payloads[role])), (a["whole_suffix_comparison"][old]["bytes"], a["whole_suffix_comparison"][old]["sha256"]), "retained full-suffix output " + old)
    m1 = frozen(HERE.parent / "glm53-753b-plan-review/query-rope-measurement.json", "87efa281d0673adae554b6c50851ea2cf5aaa70c682383278cb2abe7dda647a1")
    for role, old in (("kernel_cubin", "cubin"), ("kernel_ptx", "ptx_diagnostic"), ("kernel_source", "upstream_kernel_source"), ("backend_diff", "backend_source_diff"), ("vllm_license", "vllm_license"), ("triton_license", "triton_license")):
        raw = payloads["query_artifact_" + role]
        same((len(raw), capture.sha(raw)), (m1["artifacts"][old]["bytes"], m1["artifacts"][old]["sha256"]), "historical artifact " + role)
        if role == "kernel_cubin":
            same((raw[:6], struct.unpack_from("<H", raw, 18)[0]), (b"\x7fELF\x02\x01", 190), "ELF64 little-endian CUDA header")
    return {"status": "fixed-query-measurement-rechecked", "runs": runs, "all_45_raw_byte_equal": True,
            "source_sha256": sources, "worker_profile_sha256": PROFILE, "compiler": {k: compiler[k] for k in ("entry", "grid", "block", "shared_memory_bytes", "implicit_scratch_bytes")},
            "driver_parameters": len(compiler["driver_parameters"]), "all_outputs_finite": True, "cubin_sha256": capture.sha(payloads["query_artifact_kernel_cubin"]),
            "complete_rope_sha256": capture.sha(rope), "outputs": {role: a["artifacts"][role + "_logical"] for role in a["extra_observation"]["outputs"]},
            "producer_raw_links": ["16 historical Norm", "q_b", "indexer_q_b", "latent Q BMM", "concat latent prefix"],
            "limits": "Fixed receipt authenticates metadata/image and producer whole-suffix checks; external image files not reopened. No AOT, native Plugin, full-layer or performance gate."}


def self_test(base):
    def rejects(label, action):
        try:
            action()
        except (RuntimeError, ValueError) as error:
            same(label in str(error), True, "negative reached intended guard")
        else:
            raise ValueError("negative falsely accepted: " + label)
    rejects("frozen receipt SHA", lambda: frozen(base / "a/receipt.json", "0" * 64))
    with tempfile.TemporaryDirectory(prefix="mirage-query-recheck-") as temporary:
        root = Path(temporary).resolve()
        row = capture.save_raw(root, "sample", b"ab", "U8", [2], [1])
        (root / row["file"]).write_bytes(b"ac")
        rejects("raw bytes/hash", lambda: capture.load_raw(root, row))
    document = frozen(base / "a/receipt.json", PINS[0])
    ptx = capture.load_raw(base / "a", document["artifacts"]["query_artifact_kernel_ptx"])
    rejects("PTX target", lambda: check_ptx(ptx.replace(b".target sm_121a", b".target sm_120a"), document["extra_observation"]["compiler"]))


def check_native(base):
    pins = {
        "c1-t1-release": "128158ec029900bae3be2c1dd58b9537252216b3b21b34afeca168329f37cb39",
        "c1-t1-sanitized": "bbbfa4bf3f981be80f600096c5ba67d1e7584bbb1f23da358d10494b8494a29d",
        "c1-t1-memcheck": "2af1259560bd15ae6d0ad1a770dd65b9020bdae52f9d0ff4b5ce8bbc47f19738",
        "c2-t2-release": "4a38a287ff95193332799fa80ce8ed7b5342a5c1c3ab350552c3b5452d78d633",
        "c2-t2-sanitized": "7ad795e608a0244f54e2b232d462fd0f2b067286470bd9894f6b5b5b302cd62e",
        "c2-t2-memcheck": "d4116698f63c5bc59b0eb2acee7c2e8cb713595d8375e66b6c4dbfc2667218a9",
        "c2-t1-release": "e76bb9186bd022752035605b9a3714eaab0732afd6f6e182138cb29f3b498377",
        "c2-t1-sanitized": "084dc309e0ec2ee38783d65e2ed082159beaa7228443c394a429d38152dd177f",
        "c2-t1-memcheck": "ea0ccedc54e10c65647203b91e2007a8a8e429e435b95dc91b46b83f5f244bec",
    }
    binaries = {"release": "91c0d5d31483e4338d19afbb27ecdeb6553d63434c84a40093af486f73a667de",
                "sanitized": "d92d15d65cc875aa06f9ecc4da9f3f3dcb7b810fa168eaf92cf3fb247f9fc765"}
    old = frozen(HERE.parent / "glm53-753b-plan-review/query-rope-measurement.json",
                 "87efa281d0673adae554b6c50851ea2cf5aaa70c682383278cb2abe7dda647a1")
    measured = frozen(HERE / "query-measurement/a/receipt.json", PINS[0])
    outputs = (("query", "query_mla_query", 73728), ("index_q_fp8", "query_index_q_fp8", 4096),
               ("adjusted_weights", "query_adjusted_weights", 128))
    rows = {}
    for case, pin in pins.items():
        receipt = frozen(base / case / "receipt.json", pin)
        same((receipt["status"], receipt["returncode"], receipt["timed_out"], receipt["numerical_gate_passed"]),
             ("accepted", 0, False, True), "native process success")
        same((receipt["expected_outputs_uploaded"], receipt["package_qualified"], receipt["model_runtime_qualified"]),
             (False, False, False), "bounded native scope")
        same(capture.read_regular(base / (case + ".exit-status")), b"0\n", "container exit")
        same(capture.read_regular(base / case / "stderr.log"), b"", "native stderr")
        for path, digest in receipt["source_sha256"].items():
            same(capture.sha(capture.read_regular(REPO / path)), digest, "native current source")
        variant = "sanitized" if case.endswith("sanitized") else "release"
        same(receipt["native_sha256"], binaries[variant], "external ELF pin")
        same(capture.sha(capture.read_regular(base / variant / "mirage_glm_moe_dsa_query_rope_plugin_probe")), binaries[variant], "actual ELF bytes")
        raw = capture.read_regular(base / case / "native.bin")
        capacity, tokens = receipt["capacity"], receipt["tokens"]
        same((len(raw), capture.sha(raw)), (receipt["stdout"]["bytes"], receipt["stdout"]["sha256"]), "complete native stdout")
        same(len(raw), 4 * capacity * 77952, "four-mode wire extent")
        offset = 0
        for _ in range(4):
            for role, m2_role, size in outputs:
                active = raw[offset:offset + tokens * size]
                expected = measured["artifacts"][m2_role + "_logical"] if tokens == 2 else old["artifacts"][role + ".logical"]
                same((len(active), capture.sha(active)), (expected["bytes"], expected["sha256"]), "independent official output " + role)
                same(raw[offset + tokens * size:offset + capacity * size], b"\xa5" * ((capacity - tokens) * size), "complete inactive tail")
                offset += capacity * size
        if case.endswith("memcheck"):
            same(capture.sha(capture.read_regular(base / case / "memcheck.log")),
                 "be43266a7d902f3876c503fc344bb7ca8b0dc750da7ca06ce64389b6b8a019db", "clean device-memory log")
            same(receipt["compute_sanitizer"]["sha256"], "7a7fcdefb67042731daf021478176f4919e1843d0b10cb697af28a7d8a3d108b", "sanitizer ELF pin")
        rows[case] = {"receipt_sha256": pin, "output_sha256": capture.sha(raw), "output_bytes": len(raw)}
    return {"cases": rows, "plugin_launches": 72, "all_outputs_match_official_hashes": True,
            "inactive_tails_exact": True, "clean_memcheck_cases": 3,
            "limits": "M1 raw verified against immutable original output hashes; 2 streams alternate synchronously. No overlap/performance, PackageRuntime or complete-layer claim."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HERE / "query-measurement")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--native", action="store_true", help="also check the retained nine native cases")
    args = parser.parse_args()
    if args.self_test:
        self_test(args.directory)
    result = check(args.directory)
    if args.native:
        result["native"] = check_native(HERE / "query-native-build")
    result["self_test_negative_guards"] = ["receipt SHA", "raw hash", "PTX target"] if args.self_test else []
    print(json.dumps(result, indent=2, sort_keys=True))
