#!/usr/bin/env python3
"""Derive BF16 attention weights and hard-link untouched RED-SNOW shards."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file


DERIVED_NAME = "model-attention-bf16.safetensors"
_FP8_DTYPES = {"F8_E4M3", "F8_E4M3FN"}
_IGNORE_PATTERNS = (
    "model.layers.*.self_attn.*",
    "model.language_model.layers.*.self_attn.*",
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _selected_weights(
    source: Path,
    weight_map: dict[str, str],
    handles: dict[str, Any],
) -> list[tuple[str, int]]:
    selected: list[tuple[str, int]] = []
    for name, filename in sorted(weight_map.items()):
        if ".self_attn." not in name or not name.endswith(".weight"):
            continue
        tensor_slice = handles[filename].get_slice(name)
        if str(tensor_slice.get_dtype()) not in _FP8_DTYPES:
            continue
        numel = 1
        for dim in tensor_slice.get_shape():
            numel *= dim
        selected.append((name, numel))
    return selected


def _derived_config(source: Path) -> dict[str, Any]:
    config = _load_json(source / "config.json")
    quant = config.setdefault("quantization_config", {})
    ignore_key = "ignore" if "ignore" in quant or "exclude_modules" not in quant else "exclude_modules"
    ignore = list(quant.get(ignore_key, []))
    quant[ignore_key] = list(dict.fromkeys([*ignore, *_IGNORE_PATTERNS]))
    config["_red_snow_attention_bf16"] = True
    return config


def _prepare_destination(
    source: Path,
    dest: Path,
    index: dict[str, Any],
    selected: list[tuple[str, int]],
    handles: dict[str, Any],
) -> None:
    if dest.exists():
        raise FileExistsError(f"destination already exists: {dest}")
    dest.mkdir(parents=True)
    weight_map = index["weight_map"]
    for name, _ in selected:
        weight_map[name] = DERIVED_NAME

    # Whole-file loaders visit every tensor in a referenced shard. A mixed
    # shard must no longer physically contain the FP8 copies moved above.
    retained: dict[str, set[str]] = {}
    for name, filename in weight_map.items():
        if filename != DERIVED_NAME:
            retained.setdefault(filename, set()).add(name)
    for item in source.iterdir():
        if not item.is_file() or item.name in {"config.json", "model.safetensors.index.json", DERIVED_NAME}:
            continue
        if item.suffix == ".safetensors":
            names = retained.get(item.name)
            if not names:
                continue
            handle = handles[item.name]
            if names != set(handle.keys()):
                save_file({n: handle.get_tensor(n) for n in sorted(names)}, dest / item.name,
                          metadata=handle.metadata())
                continue
        os.link(item, dest / item.name)
    metadata = index.setdefault("metadata", {})
    if isinstance(metadata.get("total_size"), int):
        metadata["total_size"] += sum(numel for _, numel in selected)

    (dest / "config.json").write_text(
        json.dumps(_derived_config(source), indent=2, ensure_ascii=False) + "\n"
    )
    (dest / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False) + "\n"
    )


def derive_model(source: Path, dest: Path, *, convert: bool) -> dict[str, Any]:
    source = source.resolve()
    dest = dest.resolve()
    index = _load_json(source / "model.safetensors.index.json")
    weight_map: dict[str, str] = dict(index["weight_map"])
    filenames = sorted(set(weight_map.values()))

    with ExitStack() as stack:
        handles = {
            filename: stack.enter_context(
                safe_open(source / filename, framework="pt", device="cpu")
            )
            for filename in filenames
        }
        selected = _selected_weights(source, weight_map, handles)
        if not selected:
            raise RuntimeError("no FP8 self-attention weights found")
        _prepare_destination(source, dest, index, selected, handles)

        derived_bytes = 2 * sum(numel for _, numel in selected)
        if convert:
            tensors: dict[str, torch.Tensor] = {}
            for position, (name, _) in enumerate(selected, start=1):
                scale_name = name.removesuffix(".weight") + ".weight_scale"
                scale_file = weight_map.get(scale_name)
                if scale_file is None:
                    raise KeyError(f"missing ModelOpt weight scale: {scale_name}")
                weight = handles[weight_map[name]].get_tensor(name)
                scale = handles[scale_file].get_tensor(scale_name)
                if scale.numel() != 1:
                    raise ValueError(
                        f"expected scalar ModelOpt scale for {name}, got {tuple(scale.shape)}"
                    )
                restored = (weight.float() * scale.float().reshape(())).to(
                    torch.bfloat16
                )
                if not torch.isfinite(restored).all():
                    raise ValueError(f"non-finite restored tensor: {name}")
                tensors[name] = restored.contiguous()
                if position % 25 == 0 or position == len(selected):
                    print(
                        f"restored {position}/{len(selected)} "
                        f"{sum(t.numel() * t.element_size() for t in tensors.values()) / 1e9:.2f} GB",
                        flush=True,
                    )
            save_file(
                tensors,
                dest / DERIVED_NAME,
                metadata={
                    "format": "pt",
                    "derivation": "ModelOpt per-tensor FP8 self_attn to BF16",
                },
            )

    return {
        "source": str(source),
        "dest": str(dest),
        "selected_tensors": len(selected),
        "derived_bf16_bytes": derived_bytes,
        "converted": convert,
    }


def refresh_config(source: Path, dest: Path) -> None:
    if not dest.is_dir():
        raise FileNotFoundError(f"derived destination does not exist: {dest}")
    (dest / "config.json").write_text(
        json.dumps(_derived_config(source), indent=2, ensure_ascii=False) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--refresh-config", action="store_true")
    args = parser.parse_args()
    if args.refresh_config:
        refresh_config(args.source, args.dest)
        print(json.dumps({"refreshed_config": str(args.dest / "config.json")}, indent=2))
        return
    result = derive_model(args.source, args.dest, convert=not args.prepare_only)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
