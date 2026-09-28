"""Offline admission of unchanged original native selector binaries, not a JIT."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "runtime/experiments/glm_moe_dsa"))
from indexer_topk_probe import support as source

PINS = {
    "schedule": (
        "2f7000390dd1eb165228c90106bb6b6fc23d17158134a29a2b964df5f3566aae",
        "_ZN9deep_gemm5sched31sm120_paged_mqa_logits_metadataILj32ELj128ELj48ELb0EEEvjjbjPKjS3_Pj",
    ),
    "logits": (
        "0eae50c0e7d59df82f0663141bd0e6792c1c7308dfa02a5160aea27a2a4c63a1",
        "_ZN9deep_gemm26sm120_fp8_paged_mqa_logitsILj1ELj32ELj128ELj64ELb1ELb0ELj2ELj3ELj128ELj128ELj256EfEEvjjjPKjPT10_S2_S2_S2_14CUtensorMap_stS5_S5_S5_",
    ),
    "topk": (
        "2dc6f4ac1e4371f3ac505691f9d1d5e627b034563c2452bd142c58772ec2af2c",
        "_ZN4vllm10persistent22persistent_topk_kernelILi2048ELj4EEEvNS0_20PersistentTopKParamsE",
    ),
    "logits_m2": (
        "1dbd0b968dc261c61ada4e6451826edf5682eed168e0160d2675d6f0e94a2c9b",
        "_ZN9deep_gemm26sm120_fp8_paged_mqa_logitsILj2ELj32ELj128ELj64ELb1ELb0ELj2ELj3ELj128ELj128ELj256EfEEvjjjPKjPT10_S2_S2_S2_14CUtensorMap_stS5_S5_S5_",
    ),
    "metadata": ("e6b0630a663366075a1c2d88f28fd7757fd519c792724bcb20ad05ead61c96f7",
                 "mirage_indexer_metadata"),
}
METADATA_SOURCE_SHA = "699e40079dbf09d280fb623229009d65b1bd263a78a5f5fd74dfa7f9aba7b236"
M2_REFERENCE_SHA = "54c493e1339b1fa45432d3152373b38877a09ddbc9497c90d3516a0659279ea8"


def admit(args):
    source.verify_shared_sources()
    for path in (args.output, args.header):
        source.require(
            ".." not in path.parts
            and not any(part.is_symlink() for part in (path, *path.parents)),
            "unsafe output path",
        )
        source.require(not path.exists() or path.is_file(), "nonregular output")
    source.require(
        args.output.parent == args.header.parent and args.output != args.header,
        "header and receipt require distinct files in one build directory",
    )
    raw = source.read_regular(args.cubin, 4 * 1024 * 1024)
    digest, entry = PINS[args.role]
    source.same(source.digest(raw), digest, "selected cubin identity")
    local_source = None
    reference_sha = source.MEASUREMENT_SHA256
    if args.role == "metadata":
        local_source = source.read_regular(
            Path(__file__).parent.parent / "cuda/metadata.cu", 64 * 1024)
        source.same(source.digest(local_source), METADATA_SOURCE_SHA, "local metadata source")
    if args.role == "logits_m2":
        measured = source.read_regular(REPO / "reports/glm53-753b-layer0-m2-prefix"
            / "deepgemm-attention-measurement/a/receipt.json", 1024 * 1024)
        source.same(source.digest(measured), M2_REFERENCE_SHA, "original M2 observation")
        reference_sha = M2_REFERENCE_SHA
    cuda = args.cuda_root.resolve(strict=True)
    # All external inspection sees this owned snapshot; embedding consumes the
    # same in-memory bytes. Never reopen the untrusted original path in CMake.
    with tempfile.TemporaryDirectory(
        prefix=".selector-admit-", dir=args.output.parent
    ) as directory:
        staging = Path(directory)
        snapshot = staging / "module.cubin"
        with snapshot.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        binary = source.aot.inspect_single_elf_no_ptx(cuda, snapshot)
        source.same(
            binary,
            {"elf_arch": "sm_120", "embedded_ptx": False},
            "original selector SASS-only module",
        )
        entries = sorted(source.aot.kernel_entry_symbols(cuda, snapshot))
        source.require(
            source.read_regular(snapshot, 4 * 1024 * 1024) == raw,
            "owned inspected image changed",
        )
        source.require(entry in entries, "original selected entry is absent")
        if args.role == "metadata":
            source.same(entries, ["mirage_indexer_canonicalize", entry], "local metadata entries")
        elif args.role != "topk":
            source.same(entries, [entry], "selected DeepGEMM entry set")
        license_names = (
            ("LICENSE.vllm.txt",) if args.role == "topk" else
            () if args.role == "metadata" else ("LICENSE.deepgemm.txt",)
        )
        licenses = {}
        expected_licenses = {
            "LICENSE.vllm.txt": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
            "LICENSE.deepgemm.txt": "6c73a30c14a2938abaa6afe98ebb19e6d81dac5bd4ace0cb05c61c20afa37b85",
        }
        for name in license_names:
            value = source.read_regular(
                REPO / "third_party/native-kernels" / name, 1024 * 1024
            )
            source.same(
                source.digest(value), expected_licenses[name], "upstream root license"
            )
            licenses[name] = {"bytes": len(value), "sha256": source.digest(value)}
        # This is binary import, not a new compiler claim. In particular keep
        # the entire original TopK module, including its other entry points.
        report = {
            "schema_version": 1,
            "kind": "local-selector-cubin-admission" if local_source else "original-selector-cubin-admission",
            "role": args.role,
            "cubin_sha256": digest,
            "cubin_bytes": len(raw),
            "binary": binary,
            "selected_entry": entry,
            "all_entry_symbols": entries,
            "source_reference_sha256": reference_sha,
            "upstream_revision": (
                None if local_source else (
                "487ecf187d3dfe74d2cf6119a92881dba403c219"
                if args.role == "topk"
                else "8b1392b978f5a03c828dd1711090d7fb50958b8a")
            ),
            "origin_dso_sha256": source.DSO_SHA256 if args.role == "topk" else None,
            "root_licenses": licenses,
            "transitive_license_audit_complete": False,
            "elf_bytes_modified": False,
            "compiled_here": False,
            "numerical_acceptance": False,
            "compiler_dependency_closure_claimed": False,
            "observer_runtime_module_association_claimed": False,
            "admitter_sha256": source.digest(
                source.read_regular(Path(__file__), 1024 * 1024)
            ),
        }
        if local_source:
            report.update(local_source_sha256=METADATA_SOURCE_SHA,
                local_source_license="Apache-2.0", local_source_authorship="Mirage",
                build_command=["nvcc", "metadata.cu", "-cubin", "-std=c++20", "-O3", "-arch=sm_120"],
                source_to_binary_binding_proven_here=False)
        name = "selector_" + args.role
        header = (
            "#pragma once\nnamespace mirage::backends::glm_moe_dsa_resident::embedded {\n"
            "alignas(16) inline constexpr unsigned char "
            + name
            + "_cubin[]{"
            + "".join(f"0x{byte:02x}," for byte in raw)
            + "};\n"
            "inline constexpr char " + name + '_cubin_sha256[] = "' + digest + '";\n}\n'
        ).encode()
        report["header_sha256"] = source.digest(header)
        report["inspection_and_embedding_share_verified_bytes"] = True
        for filename, value in (
            ("header", header),
            ("receipt", source.aot.canonical_json(report) + b"\n"),
        ):
            with (staging / filename).open("xb") as stream:
                stream.write(value)
                stream.flush()
                os.fsync(stream.fileno())
        (staging / "header").replace(args.header)
        parent_fd = os.open(args.output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent_fd)
            (staging / "receipt").replace(args.output)
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=PINS, required=True)
    for name in ("cubin", "cuda-root", "output", "header"):
        parser.add_argument("--" + name, type=Path, required=True)
    try:
        admit(parser.parse_args())
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
