"""Five explicit offline affine tile variants; never a runtime tuner.

Only owned Build data and an addressing/scheduler prefix are transformed.
The admitted reference receipts, source installation, weights, and complete
consumer/MMA/epilogue suffix are not modified. CUDA and Oracle admission remain
the caller's independent obligations.
"""
from __future__ import annotations

import hashlib

AFFINE_SOURCE_SHA256 = "8dc8a5c36175c06009892e179388ffc3f3903f3b21463e47ab1e79d39e5e90f6"
CONSUMER_SUFFIX_SHA256 = "88c84134725bc5c64b290930bb5fed23684c0dc2a74e2bde9c0e10dc01c1723d"
_MARKER = b"    // CONSUMER WARP GROUPS (math warps, 232 regs)\n"

_GEOMETRIES = {
    # BM, BN, stages, math threads, epilogue M, raw/allocated shared bytes,
    # geometry changed, scheduler modified, full output clear required.
    "retained": (64, 128, 3, 256, 64, 92464, 92672, False, False, False),
    "m32n128s3": (32, 128, 3, 128, 32, 71600, 71680, True, True, True),
    "m32n256s2": (32, 256, 2, 128, 32, 92448, 92672, True, True, True),
    # Source layout: 16384 D + 81920 A/B + 2560 scales + 32 barriers.
    # The device's actual opt-in shared-memory limit must admit101120 bytes.
    "m64n256s2e32": (64, 256, 2, 256, 32, 100896, 101120, True, False, False),
    # Last bounded tile point: 12288 D + 65536 A/B + 2048 scales + 32 barriers.
    # Keep real N2048 descriptor bounds: W2's third tail store is out of bounds.
    "m64n192s2e32": (64, 192, 2, 256, 32, 79904, 80128, True, False, False),
}


def tile_config(name: str) -> dict:
    """Return fresh, JSON-compatible bounded Build data; no implicit choice."""
    if type(name) is not str or name not in _GEOMETRIES:
        raise ValueError("unknown explicit resident tile variant")
    bm, bn, stages, math_threads, epi, raw, allocated, geometry, scheduler, full_clear = _GEOMETRIES[name]
    return dict(name=name, bm=bm, bn=bn, bk=128, stages=stages,
                tma_threads=128, math_threads=math_threads, threads=128+math_threads,
                epi_sub_m=epi, raw_smem_bytes=raw, smem_bytes=allocated,
                physical_rows=512, slot_stride=64, virtual_rows=256 if scheduler else 512,
                split_k_factor=1, multicast=1, geometry_changed=geometry,
                scheduler_modified=scheduler, full_clear_required=full_clear)


def _projection(original) -> tuple[int, int, int]:
    if not isinstance(original, (list, tuple)) or len(original) != 27 or any(type(x) is not str for x in original):
        raise ValueError("tile input must be the exact 27-field retained template")
    for n, k, packs in ((1536, 2048, 4), (2048, 768, 2)):
        expected = ["0", str(n), str(k), "128", "128", "128", "64", "128", "128", "128", "128", "128",
                    "3", "128", "256", "48", "GemmType::MGroupedContiguous", "false", "cutlass::bfloat16_t",
                    "epilogue::transform::EpilogueIdentity", "false", "false", "false", "true", "false", "64", "1"]
        if list(original) == expected:
            return n, k, packs
    raise ValueError("tile input differs from the retained MGrouped/F1 projection template")


def specialize_template(original_template, name: str) -> list[str]:
    """Copy a retained Oracle template into one candidate; never edit its receipt."""
    config = tile_config(name)
    _projection(original_template)
    result = list(original_template)
    for index, key in ((6, "bm"), (7, "bn"), (8, "bk"), (12, "stages"),
                       (13, "tma_threads"), (14, "math_threads"), (25, "epi_sub_m")):
        result[index] = str(config[key])
    return result


def specialize_tma(original_template, original_recipes, name: str) -> list[tuple]:
    """Copy the five embed.capture recipes, changing only their traversal boxes.

    Input/output order is A, B, SFA, SFB, CD. Dimensions and byte strides remain
    the retained independent-Block recipe; resident/build.py still performs its
    existing 512-row A/SFA/CD extent conversion. Native affine B/SFB maps append
    the same third expert dimension/box1 and actual admitted Block stride.
    """
    config = tile_config(name)
    n, k, packs = _projection(original_template)
    if not isinstance(original_recipes, (list, tuple)) or len(original_recipes) != 5:
        raise ValueError("tile requires all five retained TMA recipes")
    normalized = []
    for row in original_recipes:
        if not isinstance(row, (list, tuple)) or len(row) != 5:
            raise ValueError("malformed retained TMA recipe")
        dims, box, stride, element, swizzle = row
        if (not isinstance(dims, (list, tuple)) or not isinstance(box, (list, tuple)) or
                len(dims) != 2 or len(box) != 2 or
                any(type(x) is not int for x in (*dims, *box, stride, element, swizzle))):
            raise ValueError("retained TMA recipe fields must be exact integer pairs/scalars")
        normalized.append((tuple(dims), tuple(box), stride, element, swizzle))
    expected = [((k, 64), (128, 64), k, 1, 128), ((k, n), (128, 128), k, 1, 128),
                ((64, packs), (64, 1), 256, 4, 0), ((n, packs), (128, 1), 4*n, 4, 0),
                ((n, 64), (64, 64), 2*n, 2, 128)]
    if normalized != expected:
        raise ValueError("tile input differs from the retained five TMA recipes")
    boxes = ((config["bk"], config["bm"]), (config["bk"], config["bn"]), (config["bm"], 1),
             (config["bn"], 1), (64, config["epi_sub_m"]))
    return [(row[0], box, *row[2:]) for row, box in zip(normalized, boxes)]


_GUARD = '''    DG_STATIC_ASSERT(kGranKA == 128 and kGranKB == 128 and BLOCK_M == 64 and BLOCK_N == 128 and BLOCK_K == 128
                     and kSwizzleAMode == 128 and kSwizzleBMode == 128 and kSwizzleCDMode == 128
                     and kNumStages == 3 and kNumTMAThreads == 128 and kNumMathThreads == 256 and kNumSMs == 48
                     and not kWithAccumulation and not kIsFP4 and not kBIsFP4 and not kAIsFP4 and kBKMajor
                     and not kKGroupedConstantStride and kEpiSubM == 64 and kSplitKFactor == 1,
                     "Mirage indirect template geometry differs");'''
_SCHEDULER = '''    auto scheduler = sched::Scheduler<kGemmType, BLOCK_M, BLOCK_N, kNumGroups, 1, false, kNumSMs,
        false, 128u, kSFKAlignment, sched::get_num_1d_blocks_per_group<kGemmType, BLOCK_M, BLOCK_N, kNumSMs, false>(), kSplitKFactor>(
        shape_m, shape_n, shape_k, grouped_layout);'''
_COMPACT_SCHEDULER = '''    using MirageTileBaseScheduler = sched::Scheduler<kGemmType, BLOCK_M, BLOCK_N, kNumGroups, 1, false, kNumSMs,
        false, 128u, kSFKAlignment, sched::get_num_1d_blocks_per_group<kGemmType, BLOCK_M, BLOCK_N, kNumSMs, false>(), kSplitKFactor>;
    auto scheduler = MirageTileScheduler<MirageTileBaseScheduler>(
        shape_m, shape_n, shape_k, grouped_layout);'''
_WRAPPER = '''
// Mirage private BM32 decode adapter. The caller-admitted launch remains
// physical_m=512 with eight64-row slots; only Base's scheduling M is virtual.
// Upstream Scheduler bytes are unchanged. This wrapper is not a generic
// Masked/Psum/KGrouped/Batched/multicast/split-K scheduler.
template <class Base>
struct MirageTileScheduler : Base {
    CUTLASS_DEVICE explicit MirageTileScheduler(const uint32_t& physical_m,
                                                const uint32_t& shape_n,
                                                const uint32_t& shape_k,
                                                int* grouped_layout)
        : Base(physical_m / 2, shape_n, shape_k, grouped_layout) {}

    CUTLASS_DEVICE bool get_next_block(uint32_t& m_block_idx, uint32_t& n_block_idx) {
        if (!Base::get_next_block(m_block_idx, n_block_idx)) return false;
        m_block_idx *= 2;
        return true;
    }
};
'''


def transform(affine_source: bytes, name: str, *, physical_rows: int = 512,
              slot_stride: int = 64) -> tuple[bytes, dict]:
    """Transform the exact admitted affine output, never the upstream install.

    No CUDA execution, compiler observations or Oracle results are synthesized.
    Runtime shape_m and every physical TMA dimension remain512; only the
    private Base constructor sees256 logical rows for the two BM32 variants.
    """
    config = tile_config(name)
    if type(physical_rows) is not int or type(slot_stride) is not int or (physical_rows, slot_stride) != (512, 64):
        raise ValueError("resident tile requires exactly512 physical rows and64-row slots")
    if type(affine_source) is not bytes or len(affine_source) > 2*1024*1024 or hashlib.sha256(affine_source).hexdigest() != AFFINE_SOURCE_SHA256:
        raise ValueError("admitted affine source SHA differs")
    if affine_source.count(_MARKER) != 1:
        raise ValueError("affine consumer marker differs")
    prefix, consumer = affine_source.split(_MARKER, 1)
    if hashlib.sha256(consumer).hexdigest() != CONSUMER_SUFFIX_SHA256:
        raise ValueError("affine consumer/MMA/epilogue suffix differs")
    text = prefix.decode()
    guard = _GUARD
    def replace(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError("tile source prefix anchor differs")
        text = text.replace(old, new, 1)
    if config["geometry_changed"]:
        # Change only the selected exact geometry, never its family/F1/FP8/
        # accumulation/swizzle/epilogue constraints or the N/K admission guard.
        retained = tile_config("retained")
        for symbol, key in (("BLOCK_M", "bm"), ("BLOCK_N", "bn"), ("BLOCK_K", "bk"),
                            ("kNumStages", "stages"), ("kNumTMAThreads", "tma_threads"),
                            ("kNumMathThreads", "math_threads"), ("kEpiSubM", "epi_sub_m")):
            guard = guard.replace(f"{symbol} == {retained[key]}", f"{symbol} == {config[key]}")
        replace(_GUARD, guard)
    if config["scheduler_modified"]:
        replace("namespace deep_gemm {\n", "namespace deep_gemm {\n"+_WRAPPER)
        replace(_SCHEDULER, _COMPACT_SCHEDULER)
    result = text.encode()+_MARKER+consumer
    if result.split(_MARKER, 1)[1] != consumer:
        raise ValueError("tile changed the consumer/MMA/epilogue suffix")
    digest = lambda value: hashlib.sha256(value).hexdigest()
    metadata = dict(schema_version=1, kind="qwen3-private-affine-tile-transform", tile=name,
                    config=config, affine_source_sha256=AFFINE_SOURCE_SHA256,
                    overlay_sha256=digest(result), consumer_suffix_sha256=digest(consumer),
                    geometry_changed=config["geometry_changed"], geometry_guard_changed=config["geometry_changed"],
                    geometry_guard_before_sha256=digest(_GUARD.encode()), geometry_guard_after_sha256=digest(guard.encode()),
                    scheduler_modified=config["scheduler_modified"],
                    upstream_scheduler_source_modified=False,
                    scheduler_wrapper="Base M/2, returned block M*2" if config["scheduler_modified"] else None,
                    consumer_unchanged=True, full_clear_required=config["full_clear_required"],
                    smem_bytes_kind="conservative ceil256 source-layout bound; not a compiler measurement",
                    cuda_compiled=False, native_numeric_passed=False)
    return result, metadata


def main() -> None:
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile", choices=tuple(_GEOMETRIES), required=True)
    parser.add_argument("--source", type=Path, required=True, help="exact admitted affine_overlay output")
    parser.add_argument("--output", type=Path, required=True, help="new candidate source; never overwritten")
    args = parser.parse_args()
    # Reuse the existing FD-bound ordinary-file reader and exclusive writer.
    # Imported only for CLI I/O; the four public transforms remain pure.
    import affine_overlay
    io = affine_overlay.base
    try:
        original = io.regular(args.source, 2*1024*1024)
        result, metadata = transform(original, args.tile)
        if io.regular(args.source, 2*1024*1024) != original:
            raise ValueError("affine source changed during tile transformation")
        io.write_new(args.output, result)
        print(json.dumps(metadata, sort_keys=True))
    except (OSError, ValueError, io.MirageError) as error:
        parser.exit(1, f"resident tile variant rejected: {error}\n")


if __name__ == "__main__":
    main()
