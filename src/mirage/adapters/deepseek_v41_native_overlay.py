"""The pinned drowzeys wo_b overlay over two official native TP2 packages.

Portable weight identity is shared across ranks. Local input identities and tuned
activation policy are separately pinned in the resident build/provenance contract.
This adapter proves package bytes; it makes no GPU or model-quality claim.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import stat
import shutil
import struct
import tempfile
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from mirage.adapters.deepseek_v41_nvfp4 import MODEL_ID as NVFP4_MODEL, REVISION as NVFP4_REVISION
from mirage.adapters.deepseek_v41_resident import DeepseekV41ResidentCompiler
from mirage.model_composition import ARCHITECTURE_PROFILE, CompositionLock
from mirage.adapters.deepseek_v41_composition_profile import NATIVE_1017_PROFILE
from mirage.errors import MirageError
from mirage.inspection import DTypeSummary, ModelInspection, TensorCategorySummary, TensorRecord
from mirage.io_reader import BufferedPreadReader, LocalFileIdentity
from mirage.model_package import validate_model_plan, verify_model_package, verify_resident_package
from mirage.resident_build import (
    ResidentBuildContract, ResidentBuildRecipe, _build_identity,
    _canonical_sha256, _fsync_directory, _write_json_atomic, compile_resident_package,
)
from mirage.rule_h import validate_memory_budget

BASE_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
BASE_REVISION = "dba1be0a40aa45a94ad051997016db3960a90277"
OVERLAY_MODEL = "drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed"
OVERLAY_REVISION = "87bb9850e6f49fd20ad9c8516b7817215cbbf5fc"
PATCH_NAME = "wo_b_l10_35.safetensors"
PATCH_SHA256 = "5a777976d86d03b681fde951c08908bc49e3b243007e8cfed3c1934bcb07a2c5"
_NATIVE_DTYPES = {"int32": "I32", "int64": "I64", "fp32": "F32", "bf16": "BF16", "fp8_e4m3": "F8_E4M3", "uint8": "U8"}
_CHUNK = 8 * 1024**2


@dataclass(frozen=True)
class _SourceContract:
    model_id: str
    revision: str
    nvfp4: bool = False
    composition: CompositionLock | None = None


_LEGACY_SOURCE = _SourceContract(BASE_MODEL, BASE_REVISION)
_NVFP4_SOURCE = _SourceContract(NVFP4_MODEL, NVFP4_REVISION, True)
_NVFP4_FILES = ("config.json", "hf_quant_config.json", "model.safetensors.index.json",
                "kernel-layout.json", "package-identity.json")


@dataclass(frozen=True)
class _Closure:
    # Only private CPU fixtures may replace these production facts.
    layers: tuple[int, ...] = tuple(range(10, 36))
    weight_shape: tuple[int, int] = (5120, 8192)
    scale_shape: tuple[int, int] = (160, 256)
    prefix_bytes: int | None = 5280
    patch_bytes: int | None = 1_091_589_280
    patch_sha256: str | None = PATCH_SHA256
    views: int = 1219
    pack_bytes: int = 6_473_715_712
    changed_bytes: int = 545_792_000

    def tensors(self):
        return {f"layers.{layer}.attn.wo_b.{kind}": (dtype, shape)
                for layer in self.layers
                for kind, dtype, shape in (("weight", "F8_E4M3", self.weight_shape),
                                          ("scale", "F8_E8M0", self.scale_shape))}


_PRODUCTION = _Closure()


@dataclass(frozen=True)
class _InputPin:
    path: Path
    file: LocalFileIdentity
    sha256: str

    def to_dict(self):
        return {"path": str(self.path), "file": asdict(self.file), "sha256": self.sha256}


@dataclass(frozen=True)
class OverlayDefinition:
    base_stage: Path
    patch: Path
    tp_rank: int
    manifest: dict
    manifest_sha256: str
    plan: dict
    inspection: ModelInspection
    recipes: tuple[ResidentBuildRecipe, ...]
    contract: ResidentBuildContract
    expected_source_hashes: tuple[tuple[str, str], ...]
    affected_ranges: tuple[tuple[int, int, str], ...]
    input_pins: tuple[_InputPin, ...]
    local_metadata: dict
    base_metadata: dict
    source_contract: _SourceContract = _LEGACY_SOURCE


def _require(condition, message):
    if not condition:
        raise MirageError("Native overlay " + message)


def _json(path):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            _require(key not in value, "duplicate JSON field: " + key)
            value[key] = item
        return value
    try:
        return json.loads(path.read_bytes(), object_pairs_hook=unique)
    except (OSError, ValueError) as exc:
        raise MirageError(f"Native overlay cannot read JSON {path}: {exc}") from exc


def _relative(root, name):
    path = Path(name)
    _require(not path.is_absolute() and '..' not in path.parts and path != Path('.'),
             "unsafe metadata path")
    return root / path


def _hash_range(reader, offset, length):
    digest = hashlib.sha256()
    for start in range(0, length, _CHUNK):
        digest.update(reader.read_exact(offset + start, min(_CHUNK, length - start), "overlay hash"))
    return digest.hexdigest()


def _pin(path, expected=None):
    path = path.absolute()
    with closing(BufferedPreadReader(path)) as reader:
        digest = _hash_range(reader, 0, reader.identity.size)
        reader.verify_unchanged()
        _require(LocalFileIdentity.from_stat(path.stat()) == reader.identity,
                 "input path changed while hashing")
        _require(expected is None or digest == expected, "input SHA-256 differs: " + str(path))
        return _InputPin(path, reader.identity, digest)


def _check_pins(pins):
    for pin in pins:
        _require(LocalFileIdentity.from_stat(pin.path.stat()) == pin.file,
                 "input identity changed: " + str(pin.path))


def _validate_header(header, prefix, total, closure):
    expected = closure.tensors()
    _require(isinstance(header, dict) and set(header) == set(expected), "tensor name closure differs")
    _require(closure.prefix_bytes is None or prefix == closure.prefix_bytes, "patch prefix differs")
    _require(closure.patch_bytes is None or total == closure.patch_bytes, "patch size differs")
    ranges = []
    for name, (dtype, shape) in expected.items():
        row = header[name]
        _require(isinstance(row, dict) and set(row) == {'dtype', 'shape', 'data_offsets'} and
                 row['dtype'] == dtype and row['shape'] == list(shape), "tensor dtype/shape differs: " + name)
        offsets = row['data_offsets']
        _require(isinstance(offsets, list) and len(offsets) == 2 and
                 all(type(item) is int and item >= 0 for item in offsets), "tensor range is invalid")
        begin, end = offsets
        _require(end - begin == math.prod(shape), "tensor range length differs: " + name)
        ranges.append((begin, end, name))
    cursor = 0
    for begin, end, _ in sorted(ranges):
        _require(begin == cursor, "payload ranges overlap or contain gaps")
        cursor = end
    _require(prefix + cursor == total, "payload is truncated or has trailing bytes")


def _patch_inventory(patch, closure, *, composition=None):
    pin = _pin(patch, closure.patch_sha256)
    with closing(BufferedPreadReader(patch)) as reader:
        _require(reader.identity == pin.file, 'patch FD identity differs from hash pin')
        size = struct.unpack('<Q', reader.read_exact(0, 8, "safetensors prefix"))[0]
        _require(0 < size <= 1024**2, "patch header length is invalid")
        # Use the same duplicate-field rejection as metadata JSON.
        raw = reader.read_exact(8, size, "safetensors header")
        def unique(pairs):
            out = {}
            for key, value in pairs:
                _require(key not in out, "duplicate tensor/header field")
                out[key] = value
            return out
        try:
            header = json.loads(raw, object_pairs_hook=unique)
        except ValueError as exc:
            raise MirageError("Native overlay patch header JSON is invalid") from exc
        prefix = 8 + size
        _validate_header(header, prefix, reader.identity.size, closure)
        tensors = []
        for name in sorted(header):
            row = header[name]
            offset = prefix + row['data_offsets'][0]
            length = row['data_offsets'][1] - row['data_offsets'][0]
            rows, columns = row['shape']
            halves = [hashlib.sha256(), hashlib.sha256()]
            # Independent row slices; this does not call the compiler transform.
            for start in range(0, rows, max(1, _CHUNK // columns)):
                count = min(rows - start, max(1, _CHUNK // columns))
                payload = reader.read_exact(offset + start * columns, count * columns, name)
                for index in range(count):
                    for rank in (0, 1):
                        begin = index * columns + rank * (columns // 2)
                        halves[rank].update(payload[begin:begin + columns // 2])
            tensors.append({"name": name, "dtype": row['dtype'], "shape": row['shape'],
                            "offset": offset, "length": length,
                            "sha256": _hash_range(reader, offset, length),
                            "rank_sha256": [item.hexdigest() for item in halves]})
        reader.verify_unchanged()
    _check_pins((pin,))
    if composition is not None:
        locked = composition.replacement
        _require(locked.header_sha256 == hashlib.sha256(raw).hexdigest() and
                 [t.to_dict() for t in locked.tensors] == [{k: row[k] for k in ("name", "dtype", "shape", "offset", "length")} for row in tensors],
                 "locked replacement inventory differs")
    selected = composition.recipe.overlay if composition is not None else None
    return {"repository": selected.model_id if selected else OVERLAY_MODEL, "revision": selected.revision if selected else OVERLAY_REVISION, "filename": selected.filename if selected else PATCH_NAME,
            "bytes": pin.file.size, "sha256": pin.sha256, "prefix_bytes": prefix,
            "header_sha256": hashlib.sha256(raw).hexdigest(), "tensors": tensors}, pin


def _base_metadata(stage, rank, closure, *, source_contract=_LEGACY_SOURCE):
    package = stage / 'model'
    root = _json(package / 'model.index.json')
    identity = root['identity']
    _require(identity['model_id'] == source_contract.model_id and identity['revision'] == source_contract.revision,
             "base is not the pinned official model")
    _require(identity['graph_variant'].endswith(f'tp2-rank{rank}'), "wrong rank graph")
    documents = {'model/model.index.json': root}
    for child in [root['plan'], root['resident'], *root['experts']]:
        path = _relative(package, child['relative_path'])
        pin = _pin(path, child['index_sha256'])
        documents[str(path.relative_to(stage))] = _json(path)
        _check_pins((pin,))
    plan = documents['model/plan.json']
    resident = documents['model/resident/index.json']
    _require(plan['identity'] == resident['identity'] == identity, "base identity joins differ")
    validate_model_plan(plan)
    _require(resident['plan_sha256'] == root['plan']['index_sha256'], "base Plan pin differs")
    _require(resident['alignment'] == 4096 and len(resident['views']) == closure.views and
             resident['pack_bytes'] == closure.pack_bytes, "base resident closure differs")
    _require(resident['pack_relative_path'] == 'resident.pack', "unexpected resident pack path")
    cursor = 0
    affected = []
    expected = closure.tensors()
    # Replacement inventory controls changed bytes, never base geometry. Validate
    # every native wo_b descriptor, including layers outside the historic patch.
    geometry = (replace(_PRODUCTION, layers=tuple(range(40))).tensors()
                if source_contract.composition is not None else expected)
    required_geometry = (set(_PRODUCTION.tensors()) | set(expected)
                         if source_contract.composition is not None else set(expected))
    observed_geometry = set()
    for operand, view in zip(plan['resident_operands'], resident['views']):
        _require(view['view_id'] == operand['view_id'] and view['offset'] == cursor and
                 view['alignment'] == 4096, "base placement/order differs")
        for field in ('dtype', 'element_bytes', 'shape', 'element_strides', 'bytes'):
            _require(operand[field] == view['length' if field == 'bytes' else field],
                     "base operand descriptor differs")
        name = view['view_id'].removeprefix('resident.').removesuffix(f'.rank{rank}')
        if name in geometry:
            dtype, shape = geometry[name]
            _require(view['view_id'] == f'resident.{name}.rank{rank}' and
                     view['dtype'] == ('fp8_e4m3' if dtype == 'F8_E4M3' else 'uint8') and
                     view['element_bytes'] == 1 and view['shape'] == [shape[0], shape[1] // 2] and
                     view['element_strides'] == [shape[1] // 2, 1], "affected native descriptor differs")
            observed_geometry.add(name)
        if name in expected:
            affected.append(name)
        cursor = (cursor + view['length'] + 4095) // 4096 * 4096
    _require(len(plan['resident_operands']) == len(resident['views']) and cursor == closure.pack_bytes and
             required_geometry <= observed_geometry and
             set(affected) == set(expected) and len(affected) == len(expected) and
             sum(math.prod(shape) // 2 for _, shape in expected.values()) == closure.changed_bytes,
             "affected/pack byte closure differs")
    artifacts = root.get('artifacts', [])
    _require(len(artifacts) == (4 if rank == 0 else 0), "rank artifact closure differs")
    for artifact in artifacts:
        if artifact['role'] == 'random-access-index':
            path = _relative(package, artifact['relative_path'])
            _pin(path, artifact['sha256'])
            documents[str(path.relative_to(stage))] = _json(path)
    _require(len(root['experts']) == 1, "rank Expert package count differs")
    expert = documents['model/' + root['experts'][0]['relative_path']]
    for key in ('model_id', 'revision', 'source_layout_sha256'):
        _require(expert[key] == identity[key], "base Expert identity differs")
    verify_model_package(package, payload_hashes=False)
    if source_contract.composition is not None and not source_contract.nvfp4:
        from runtime.experiments.deepseek_v41.nvfp4.prepare import _native_overlay_documents
        documents.update(_native_overlay_documents(stage, rank, documents, composition=source_contract.composition))
    if source_contract.nvfp4:
        documents.update(_nvfp4_base_provenance(stage, rank, documents, composition=source_contract.composition))
    return documents


def _nvfp4_base_provenance(stage, rank, documents, *, composition=None):
    """Explicit NVIDIA source/ABI extension, independent of legacy admission."""
    from mirage.adapters import deepseek_v41_nvfp4 as source
    from mirage.adapters.deepseek_v41_nvfp4_pack import load_nvfp4_kernel_layout, QUANTIZATION_ID
    pins = {
        "config.json": "6f53b8f185a587f8e4b9ebd859c158ba92459cc119d11243e0c8291a02a0e265",
        "hf_quant_config.json": "332cc3241d36aa7b1facb166638237a2e0a8075b92c5f60d4578cf178c103947",
        "model.safetensors.index.json": source.ORIGINAL_INDEX_SHA256,
    }
    selected = composition.source if composition is not None else None
    if selected is not None:
        if (stage / "composition-lock.json").exists():
            _require(_json(stage / "composition-lock.json") == composition.to_dict(), "rank composition lock differs")
        _require(_json(stage / "source-lock.json") == selected.to_dict(), "selected source lock differs")
        pins = {f.path: f.sha256 for f in selected.files if f.path in pins}
        _require(len(pins) == 3, "selected source metadata closure differs")
    for name, digest in pins.items():
        _pin(stage / name, digest)
    config, quant = _json(stage / "config.json"), _json(stage / "hf_quant_config.json")
    if selected is not None:
        source.validate_nvfp4_profile(config, quant)
    config_sha = selected.config_sha256 if selected else source.CONFIG_CANONICAL_SHA256
    quant_sha = selected.quantization_metadata_sha256 if selected else source.QUANTIZATION_METADATA_SHA256
    _require(_canonical_sha256(config) == config_sha and
             _canonical_sha256(quant) == quant_sha,
             "NVFP4 source metadata provenance differs")
    layout = load_nvfp4_kernel_layout(stage / "kernel-layout.json")
    provenance = _json(stage / "package-identity.json")
    identity = documents["model/model.index.json"]["identity"]
    source_layout = source._normalized_layout(source.SOURCE_LAYOUT_SHA256, source.NORMALIZED_INDEX_SHA256)
    expected = {
        "schema_version": 1, "kind": "deepseek-v41-nvfp4-rank-package",
        "model_id": source.MODEL_ID, "revision": source.REVISION, "tp_rank": rank,
        "config_sha256": source.CONFIG_CANONICAL_SHA256,
        "quantization_metadata_sha256": source.QUANTIZATION_METADATA_SHA256,
        "original_index_sha256": source.ORIGINAL_INDEX_SHA256,
        "normalized_index_sha256": source.NORMALIZED_INDEX_SHA256,
        "source_inventory_sha256": source.SOURCE_INVENTORY_SHA256,
        "source_layout_sha256": source_layout,
        "kernel_layout_sha256": layout.layout_sha256,
        # The stage layout selects EP2 whole experts or the colsplit2 halves.
        "kernel_id": layout.kernel_id, "quantization_id": QUANTIZATION_ID,
        "target_sm": "sm_121", "code_arch": "sm_121a",
        "tokenizer_sha256": identity["tokenizer_sha256"],
    }
    if selected is not None:
        source_layout = selected.normalized_layout_sha256
        expected.update(model_id=selected.model_id, revision=selected.revision,
            config_sha256=config_sha, quantization_metadata_sha256=quant_sha,
            original_index_sha256=selected.audit.original_index_sha256,
            normalized_index_sha256=selected.audit.normalized_index_sha256,
            source_inventory_sha256=selected.audit.inspection_inventory_sha256,
            source_layout_sha256=source_layout, tokenizer_sha256=selected.tokenizer_sha256,
            source_lock_sha256=selected.source_sha256, source_authority="adopted-local-bytes",
            authority_sha256=selected.source_sha256, gate_sha256=None)
        _require(identity["tokenizer_sha256"] == selected.tokenizer_sha256, "composition tokenizer differs")
    _require(all(provenance.get(key) == value for key, value in expected.items()),
             "NVFP4 package provenance differs from pinned source/kernel")
    is_base = ((identity["model_id"], identity["revision"]) == (selected.model_id, selected.revision)
               if selected else identity["model_id"] == source.MODEL_ID)
    if is_base:
        _require(identity["source_layout_sha256"] == source_layout, "NVFP4 pinned source layout differs")
    root = documents["model/model.index.json"]
    expert = documents["model/" + root["experts"][0]["relative_path"]]
    _require(expert["kernel_id"] == layout.kernel_id and expert["quantization_id"] == QUANTIZATION_ID
             and expert["config_sha256"] == config_sha
             and expert["arena_slot_bytes"] == layout.slot_bytes
             and expert["workspace"] == {"bytes_per_token": layout.scratch_bytes, "max_tokens": 1},
             "NVFP4 expert slot/scratch/kernel geometry differs")
    _require(identity["target_sm"] == "sm_121" and identity["kernel_plugin_abi"] == 1,
             "NVFP4 runtime target/ABI differs")
    return {"config.json": config, "hf_quant_config.json": quant,
            "model.safetensors.index.json": None,
            "kernel-layout.json": layout.raw, "package-identity.json": provenance,
            **({"source-lock.json": selected.to_dict()} if selected else {})}


def _content_pins(stage, documents):
    return {name: {'sha256': _pin(stage / name).sha256, 'bytes': (stage / name).stat().st_size}
            for name in sorted(documents)}


def _make_overlay_manifest(rank_metadata, patch, closure, *, source_contract=_LEGACY_SOURCE):
    _require(set(rank_metadata) == {0, 1} and all(type(rank) is int for rank in rank_metadata), "requires both ranks")
    inventory, _ = _patch_inventory(patch, closure, composition=source_contract.composition)
    ranks = []
    for rank in (0, 1):
        stage = rank_metadata[rank].absolute()
        documents = _base_metadata(stage, rank, closure, source_contract=source_contract)
        ranks.append({'tp_rank': rank, 'content': _content_pins(stage, documents),
                      'resident_pack_sha256': documents['model/resident/index.json']['pack_sha256']})
    identities = [_json(rank_metadata[rank] / 'model/model.index.json')['identity'] for rank in (0, 1)]
    _require(all(identities[0][key] == identities[1][key] for key in identities[0]
                 if key not in ('graph_sha256', 'graph_variant')), "rank base identities differ")
    return {'schema_version': 1, 'kind': 'deepseek-v41-native-overlay-content',
            'base_identity': {key: value for key, value in identities[0].items()
                              if key not in ('graph_sha256', 'graph_variant')},
            'ranks': ranks, 'patch': inventory,
            'transform': {'id': 'tp2-rowwise-column-halves-v1', 'world_size': 2,
                          'affected_tensors': sorted(closure.tensors())}}


def make_overlay_manifest(rank_metadata: dict[int, Path], patch: Path) -> dict:
    """Hash a verified patch and both exported native metadata trees (no packs)."""
    return _make_overlay_manifest(rank_metadata, patch, _PRODUCTION)


def _normalize_nvfp4_mounts(mounts, base_stage):
    """Resolve local sources against their owning stage before publication."""
    normalized = copy.deepcopy(mounts)
    for row in normalized.get("mounts", []):
        source = row.get("source")
        _require(isinstance(source, str) and bool(source), "NVFP4 mount source is malformed")
        path = Path(source).expanduser()
        if not path.is_absolute():
            path = Path(base_stage) / path
        row["source"] = str(path.resolve())
    return normalized


def _validate_mounts(mount, documents):
    expected_mounts = {}
    root = documents['model/model.index.json']
    for child in root['experts']:
        expert = documents['model/' + child['relative_path']]
        target = 'model/' + str(Path(child['relative_path']).parent / 'experts.pack')
        expected_mounts[target] = (expert['pack_bytes'], expert['pack_sha256'])
    for artifact in root.get('artifacts', []):
        if artifact['role'] == 'random-access-store':
            expected_mounts['model/' + artifact['relative_path']] = (artifact['bytes'], artifact['sha256'])
    rows = mount.get('mounts', [])
    _require(len(rows) == len(expected_mounts) and
             {row['target']: (row['bytes'], row['sha256']) for row in rows} == expected_mounts and
             all(isinstance(row['source'], str) and row['source'] for row in rows),
             'local mount content closure differs')


def _with_local_metadata(definition, *, activation, memory_budget, mounts, base_binding=None, profile_root=None):
    activation, memory_budget, mounts = map(Path, (activation, memory_budget, mounts))
    base_binding = Path(base_binding) if base_binding is not None else definition.base_stage / 'binding.json'
    pins = [_pin(path) for path in (activation, memory_budget, mounts, base_binding)]
    act, budget, mount = map(_json, (activation, memory_budget, mounts))
    if definition.source_contract.nvfp4 or definition.source_contract.composition is not None:
        mount = _normalize_nvfp4_mounts(mount, definition.base_stage)
    root_sha = definition.manifest['ranks'][definition.tp_rank]['content']['model/model.index.json']['sha256']
    plan_sha = definition.manifest['ranks'][definition.tp_rank]['content']['model/plan.json']['sha256']
    _require(act['target'] == definition.base_metadata['model/model.index.json']['identity'] and
             act['model_index_sha256'] == budget['model_index_sha256'] == mount['model_index_sha256'] == root_sha and
             budget['plan_sha256'] == plan_sha and budget['tp_rank'] == definition.tp_rank,
             "local activation/budget/mount joins differ")
    validate_memory_budget(budget)
    if definition.source_contract.nvfp4:
        from mirage.adapters.deepseek_v41_budget import deepseek_v41_nvfp4_prefill_workspace_bytes
        from mirage.adapters.deepseek_v41_nvfp4_pack import load_nvfp4_kernel_layout
        layout = load_nvfp4_kernel_layout(definition.base_stage / "kernel-layout.json")
        expected_workspace = deepseek_v41_nvfp4_prefill_workspace_bytes(layout)["workspace_bytes"]
        terms = {row["name"]: row["bytes"] for row in budget["terms"]}
        pools = act["expert_pools"]
        _require(budget["slot_bytes"] == layout.slot_bytes,
                 "NVFP4 base budget slot geometry differs")
        _require(terms.get("prefill_workspace") == expected_workspace,
                 "NVFP4 base budget scratch/workspace differs")
        _require(len(pools) == 1 and
                 budget["minimum_slots"] <= pools[0]["slots"] <= budget["maximum_slots"] - budget["stream_slots"] and
                 pools[0].get("stream_slots", 0) == budget["stream_slots"] and
                 act["io"]["queue_depth"] == pools[0]["slots"] + budget["stream_slots"] and
                 act["limits"]["positions"] == 1_048_576 and act["limits"]["sessions"] == 1,
                 "NVFP4 base activation slot/context geometry differs")
        profile_path = definition.base_stage / "nvfp4-profile.json"
        if profile_path.exists():
            from runtime.experiments.deepseek_v41.nvfp4.prepare import validate_nvfp4_profile_document
            profile = validate_nvfp4_profile_document(_json(profile_path), layout=layout)
            _require(profile["memory_budget"] == budget and profile["activation"] == act,
                     "NVFP4 base activation/budget differ from derived profile slots")
            pins.append(_pin(profile_path))
    native_selected = (definition.source_contract.composition is not None and
        definition.source_contract.composition.recipe.architecture_profile == NATIVE_1017_PROFILE)
    if definition.source_contract.composition is None and not definition.source_contract.nvfp4 and len(definition.plan['resident_operands']) == _PRODUCTION.views:
        pools = act['expert_pools']
        expected_slots = (4141, 4188)[definition.tp_rank]
        terms = {row['name']: row['bytes'] for row in budget['terms']}
        _require(definition.plan['limits']['max_positions'] == 1_048_576 and
                 act['limits']['positions'] == 1_048_576 and act['limits']['sessions'] == 1 and
                 len(pools) == 1 and pools[0]['slots'] == expected_slots and
                 pools[0].get('stream_slots') == budget['stream_slots'] == 192 and
                 act['io']['queue_depth'] == expected_slots + 192 and
                 terms.get('runtime_state_bank') == 13_515_721_979 and
                 terms.get('runtime_state_bank_alignment') == 3060,
                 'production 1M/four-state admitted capacity differs')
    if native_selected:
        from mirage.adapters.deepseek_v41_native_promotion import validate_native_profile_document
        profile_path = definition.base_stage / 'runtime-profile.json'
        profile = validate_native_profile_document(_json(profile_path))
        _require(profile['activation'] == act and profile['memory_budget'] == budget,
            'native base activation/budget differs')
        pins.append(_pin(profile_path))
    from mirage.model_binding import ModelLocalBindingReceipt
    binding = ModelLocalBindingReceipt.from_dict(_json(base_binding))
    _require(binding.content_verified and binding.model_index_sha256 == root_sha,
             'original binding is unverified or belongs to another root')
    _validate_mounts(mount, definition.base_metadata)
    profiles = {}
    for pool in act['expert_pools']:
        if 'prewarm_profile' in pool:
            path = _relative(Path(profile_root) if profile_root is not None else definition.base_stage, pool['prewarm_profile'])
            profile = _json(path)
            _require(profile['model_id'] == definition.source_contract.model_id and profile['revision'] == definition.source_contract.revision,
                     "profile identity differs")
            profiles[pool['prewarm_profile']] = profile
            pins.append(_pin(path))
    local = {'activation': act, 'memory_budget': budget, 'mounts': mount, 'profiles': profiles,
             'origin': [pin.to_dict() for pin in pins]}
    all_pins = definition.input_pins + tuple(pins)
    transform = {**definition.contract.transform_contract, 'local_inputs': [p.to_dict() for p in all_pins]}
    return replace(definition, input_pins=all_pins, local_metadata=local,
                   contract=replace(definition.contract, transform_contract=transform))


def _base_resident_shard(patch_filename):
    # A selected safe filename may equal the historic internal source alias.
    return "base-resident-1.pack" if patch_filename == "base-resident.pack" else "base-resident.pack"


def _inspect_native_overlay(base_stage, patch, manifest, tp_rank, closure, *, source_contract=_LEGACY_SOURCE):
    _require(type(tp_rank) is int and tp_rank in (0, 1), "rank must be 0 or 1")
    base_stage, patch = Path(base_stage).absolute(), Path(patch).absolute()
    _require(set(manifest) == {'schema_version', 'kind', 'base_identity', 'ranks', 'patch', 'transform'} and
             all(set(row) == {'tp_rank', 'content', 'resident_pack_sha256'} for row in manifest.get('ranks', [])) and
             manifest.get('schema_version') == 1 and manifest.get('kind') == 'deepseek-v41-native-overlay-content' and
             [row.get('tp_rank') for row in manifest.get('ranks', [])] == [0, 1], "common manifest differs")
    inventory, patch_pin = _patch_inventory(patch, closure, composition=source_contract.composition)
    _require(inventory == manifest['patch'] and manifest['transform'] == {
        'id': 'tp2-rowwise-column-halves-v1', 'world_size': 2,
        'affected_tensors': sorted(closure.tensors())}, "patch/transform manifest differs")
    documents = _base_metadata(base_stage, tp_rank, closure, source_contract=source_contract)
    content = _content_pins(base_stage, documents)
    _require(content == manifest['ranks'][tp_rank]['content'], "base content manifest differs")
    root = documents['model/model.index.json']
    _require({k: v for k, v in root['identity'].items() if k not in ('graph_sha256', 'graph_variant')} ==
             manifest['base_identity'], "common base identity differs")
    resident = documents['model/resident/index.json']
    _require(resident['pack_sha256'] == manifest['ranks'][tp_rank]['resident_pack_sha256'], "base pack manifest differs")
    pack = base_stage / 'model/resident/resident.pack'
    pack_pin = _pin(pack, resident['pack_sha256'])
    verify_resident_package(pack.parent)
    with closing(BufferedPreadReader(pack)) as reader:
        _require(reader.identity == pack_pin.file, 'base FD identity differs from hash pin')
        for view in resident['views']:
            end = view['offset'] + view['length']
            padding = (-end) % 4096
            if padding:
                _require(not any(reader.read_exact(end, padding, 'base padding')), "base padding is nonzero")
        reader.verify_unchanged()
    pins = tuple(_pin(base_stage / name, row['sha256']) for name, row in content.items()) + (pack_pin, patch_pin)
    digest = _canonical_sha256(manifest)
    plan = copy.deepcopy(documents['model/plan.json'])
    plan['identity'].update(model_id=inventory['repository'], revision=f"{inventory['revision']}+native.{digest}",
                            source_layout_sha256=_canonical_sha256({'base_layout': manifest['base_identity']['source_layout_sha256'],
                                                                   'patch': inventory, 'transform': manifest['transform']}))
    validate_model_plan(plan)
    patch_tensors = {row['name']: row for row in inventory['tensors']}
    records, recipes, hashes, ranges = [], [], [], []
    for view in resident['views']:
        name = view['view_id'].removeprefix('resident.').removesuffix(f'.rank{tp_rank}')
        row = patch_tensors.get(name)
        if row:
            record = TensorRecord(name, inventory["filename"], row['offset'], row['length'], row['dtype'], tuple(row['shape']), 'other', None)
            transform, expected = f'tp2-rank{tp_rank}-columns', row['sha256']
            ranges.append((view['offset'], view['length'], row['rank_sha256'][tp_rank]))
        else:
            record = TensorRecord(view['view_id'], _base_resident_shard(inventory['filename']), view['offset'], view['length'],
                                  _NATIVE_DTYPES[view['dtype']], tuple(view['shape']), 'other', None)
            transform, expected = 'identity', view['sha256']
        records.append(record)
        recipes.append(ResidentBuildRecipe(view['view_id'], transform, (view['view_id'],), (record,)))
        hashes.append((record.name, expected))
    total = sum(record.storage_bytes for record in records)
    counts = Counter(record.dtype for record in records)
    dtypes = tuple(DTypeSummary(dtype, count, sum(r.storage_bytes for r in records if r.dtype == dtype))
                   for dtype, count in sorted(counts.items()))
    inspection = ModelInspection(1, 'derived-native-overlay', plan['identity']['model_id'], plan['identity']['revision'], (),
        'deepseek_v41_native_resident_overlay', 'derived-native-resident', 'resident', 40, 384, 6,
        len(records), total, total, plan['identity']['source_layout_sha256'],
        _canonical_sha256([{'view_id': v['view_id'], 'sha256': v['sha256']} for v in resident['views']
                           if 'router' in v['view_id'] or '.gate.' in v['view_id']]),
        (TensorCategorySummary('other', len(records), total, dtypes),), {},
        {_base_resident_shard(inventory['filename']): resident['pack_bytes'], inventory['filename']: inventory['bytes']}, tuple(records), ())
    expert = documents['model/' + root['experts'][0]['relative_path']]
    contract = ResidentBuildContract('mirage.deepseek_v41.native_overlay.v1', expert['config_sha256'],
        {'manifest_sha256': digest, 'tp_rank': tp_rank, 'local_inputs': [p.to_dict() for p in pins],
         'expected_source_hashes': dict(hashes)})
    _check_pins(pins)
    return OverlayDefinition(base_stage, patch, tp_rank, copy.deepcopy(manifest), digest, plan, inspection,
                             tuple(recipes), contract, tuple(hashes), tuple(ranges), pins, {}, documents, source_contract)


def inspect_native_overlay(base_stage: Path, patch: Path, manifest: dict, tp_rank: int) -> OverlayDefinition:
    definition = _inspect_native_overlay(base_stage, patch, manifest, tp_rank, _PRODUCTION)
    return _with_local_metadata(definition, activation=base_stage / 'activation.json',
                                memory_budget=base_stage / 'memory-budget.json', mounts=base_stage / 'mounts.json')


def _composition_source(composition):
    if composition is None:
        return _NVFP4_SOURCE
    _require(composition.recipe.architecture_profile in (ARCHITECTURE_PROFILE, NATIVE_1017_PROFILE), "unsupported composition architecture profile")
    _require(composition.recipe.base.model_id == composition.source.model_id and
             composition.recipe.base.revision == composition.source.revision,
             "recipe/source disagreement")
    return _SourceContract(composition.source.model_id, composition.source.revision,
        composition.recipe.architecture_profile == ARCHITECTURE_PROFILE, composition)


def _composition_closure(composition, patch=None):
    if composition is None:
        return _PRODUCTION
    selected, replacement = composition.recipe.overlay, composition.replacement
    _require((selected is None) == (replacement is None), "recipe/replacement disagreement")
    if replacement is None:
        _require(patch is None, "base-only composition forbids patch")
        return replace(_PRODUCTION, layers=(), changed_bytes=0)
    _require(selected.kind == "tensor-replace" and replacement.transform == "tp2-rowwise-column-halves-v1" and
             selected.filename == replacement.file.path and selected.sha256 == replacement.file.sha256,
             "recipe/replacement disagreement")
    if patch is not None:
        _require(Path(patch).name == selected.filename, "selected patch filename differs")
    names = [t.name for t in replacement.tensors]
    matches = [re.fullmatch(r"layers\.(0|[1-9][0-9]*)\.attn\.wo_b\.(weight|scale)", n) for n in names]
    _require(bool(names) and all(m is not None and int(m[1]) < 40 for m in matches), "unsupported replacement tensor")
    layers = tuple(sorted({int(m[1]) for m in matches}))
    closure = replace(_PRODUCTION, layers=layers, prefix_bytes=None, patch_bytes=replacement.file.bytes,
                      patch_sha256=replacement.file.sha256,
                      changed_bytes=sum(t.length // 2 for t in replacement.tensors))
    expected = closure.tensors()
    _require(names == sorted(expected) and all((t.dtype, t.shape) == expected[t.name] and
             t.length == math.prod(t.shape) for t in replacement.tensors), "replacement tensor pair/dtype/shape differs")
    return closure


def make_nvfp4_overlay_manifest(rank_metadata: dict[int, Path], patch: Path, *, composition: CompositionLock | None = None) -> dict:
    """Manifest for verified native stages and the selected replacement bytes."""
    _require(composition is None or composition.recipe.architecture_profile == ARCHITECTURE_PROFILE, "NVFP4 wrapper requires NVFP4 composition")
    return _make_overlay_manifest(rank_metadata, patch, _composition_closure(composition, patch), source_contract=_composition_source(composition))


def _inspect_nvfp4_native_overlay(base_stage, patch, manifest, tp_rank, closure, *, composition=None):
    if not (Path(base_stage) / "model/model.index.json").is_file():
        raise MirageError("NVFP4 overlay requires a complete native stage; Task 3 expert-only packages need a resident model/binding/activation publication first")
    definition = _inspect_native_overlay(base_stage, patch, manifest, tp_rank, closure,
                                         source_contract=_composition_source(composition))
    # Hash the actual mounted expert payload, including every scalar. A binding
    # receipt alone does not establish that an external pack remains unchanged.
    mounts = _normalize_nvfp4_mounts(_json(Path(base_stage) / "mounts.json"), definition.base_stage)
    root = definition.base_metadata["model/model.index.json"]
    for child in root["experts"]:
        expert = definition.base_metadata["model/" + child["relative_path"]]
        target = "model/" + str(Path(child["relative_path"]).parent / "experts.pack")
        rows = [row for row in mounts.get("mounts", []) if row.get("target") == target]
        _require(len(rows) == 1, "NVFP4 expert mount closure differs")
        path = Path(rows[0]["source"])
        pin = _pin(path, expert["pack_sha256"])
        _require(pin.file.size == expert["pack_bytes"], "NVFP4 expert payload bytes differ")
        definition = replace(definition, input_pins=definition.input_pins + (pin,))
    return _with_local_metadata(definition, activation=Path(base_stage) / "activation.json",
                                memory_budget=Path(base_stage) / "memory-budget.json",
                                mounts=Path(base_stage) / "mounts.json")


def inspect_nvfp4_native_overlay(base_stage: Path, patch: Path, manifest: dict, tp_rank: int, *, composition: CompositionLock | None = None) -> OverlayDefinition:
    """Admit a selected composition, or retain the legacy pinned source/patch."""
    _require(composition is None or composition.recipe.architecture_profile == ARCHITECTURE_PROFILE, "NVFP4 wrapper requires NVFP4 composition")
    return _inspect_nvfp4_native_overlay(base_stage, patch, manifest, tp_rank, _composition_closure(composition, patch), composition=composition)


def _preserved_provenance_files(definition):
    if definition.source_contract.nvfp4:
        return (*_NVFP4_FILES, *(("source-lock.json",) if definition.source_contract.composition else ()))
    if definition.source_contract.composition is not None:
        return ('config.json', 'kernel-layout.json', 'model.safetensors.index.json',
            'package-identity.json', 'source-lock.json', 'source-verification.json',
            'literal-provenance.json', 'literal-inputs/rope-generation-receipt.json',
            'literal-inputs/engram-hash-receipt.json', 'byte-audit.json', 'stage-provenance.json')
    return ()


def _preserve_nvfp4_provenance(definition, output):
    for name in _preserved_provenance_files(definition):
        source, destination = definition.base_stage / name, output / name
        if destination.exists():
            _require(_pin(destination).sha256 == _pin(source).sha256, "NVFP4 raw provenance changed")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copyfile(source, temporary)
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
            temporary.replace(destination)
            _fsync_directory(output)
        finally:
            temporary.unlink(missing_ok=True)


def _output_path(definition, output_stage):
    output = Path(output_stage).absolute()
    _require('..' not in output.parts and all(not p.is_symlink() for p in (output, *output.parents)),
             "output directory is not ordinary")
    base = definition.base_stage.resolve()
    resolved = output.resolve()
    _require(not resolved.is_relative_to(base) and not base.is_relative_to(resolved) and
             not definition.patch.resolve().is_relative_to(resolved), "output aliases original input")
    if output.exists():
        identities = {(p.file.device, p.file.inode) for p in definition.input_pins}
        for path in output.rglob('*'):
            _require(not path.is_symlink(), "output contains a symlink")
            st = path.stat()
            _require(stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode),
                     'output contains a nonregular file')
            _require((st.st_dev, st.st_ino) not in identities, "output aliases an input inode")
    return output


def _put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        _require(_json(path) == value, "existing output metadata differs: " + str(path))
    else:
        _write_json_atomic(path, value)


def _metadata_outputs(definition, output):
    _require(definition.local_metadata, "explicit local activation/budget/mount inputs are required")
    local = definition.local_metadata
    package = output / 'model'
    identity = definition.plan['identity']
    root = copy.deepcopy(definition.base_metadata['model/model.index.json'])
    root['identity'] = identity
    root['compiler_id'] = 'mirage.deepseek_v41.native_overlay.v1'
    root['plan']['index_sha256'] = _pin(package / 'plan.json').sha256
    root['resident']['index_sha256'] = _pin(package / 'resident/index.json').sha256
    documents = {}
    for child in root['experts']:
        name = 'model/' + child['relative_path']
        expert = copy.deepcopy(definition.base_metadata[name])
        expert.update({key: identity[key] for key in ('model_id', 'revision', 'source_layout_sha256')})
        documents[name] = expert
        # This is the exact encoding written by _write_json_atomic.
        child['index_sha256'] = hashlib.sha256((json.dumps(expert, allow_nan=False, indent=2, sort_keys=True) + '\n').encode()).hexdigest()
    documents['model/model.index.json'] = root
    root_sha = hashlib.sha256((json.dumps(root, allow_nan=False, indent=2, sort_keys=True) + '\n').encode()).hexdigest()
    for name, profile in local['profiles'].items():
        profile = copy.deepcopy(profile)
        profile.update(model_id=identity['model_id'], revision=identity['revision'])
        documents[name] = profile
    budget = copy.deepcopy(local['memory_budget'])
    budget.update(model_index_sha256=root_sha, plan_sha256=root['plan']['index_sha256'])
    validate_memory_budget(budget)
    documents['memory-budget.json'] = budget
    mounts = copy.deepcopy(local['mounts'])
    mounts['model_index_sha256'] = root_sha
    documents['mounts.json'] = mounts
    activation = copy.deepcopy(local['activation'])
    activation.update(target=identity, model_index_sha256=root_sha, model_package_dir='model', binding_receipt='binding.json')
    documents['activation.json'] = activation
    documents['overlay-manifest.json'] = definition.manifest
    documents['overlay-provenance.json'] = {
        'schema_version': 1, 'manifest_sha256': definition.manifest_sha256, 'tp_rank': definition.tp_rank,
        'input_pins': [pin.to_dict() for pin in definition.input_pins], 'local_origin': local['origin'],
        'profile_origin': {name: {'canonical_content_sha256': _canonical_sha256(value), 'source': value.get('source')}
                           for name, value in local['profiles'].items()}}
    return documents


def convert_native_overlay(definition: OverlayDefinition, output_stage: Path) -> dict:
    _check_composition_namespace(definition.base_stage, definition.source_contract.composition)
    output = _output_path(definition, output_stage)
    _check_composition_namespace(output, definition.source_contract.composition)
    _check_pins(definition.input_pins)
    output.mkdir(parents=True, exist_ok=True)
    _put(output / 'model/plan.json', definition.plan)
    expected = dict(definition.expected_source_hashes)
    delegate = DeepseekV41ResidentCompiler({r.recipe_id: r for r in definition.recipes})
    def compiler(recipe, sources):
        _check_pins(definition.input_pins)
        _require(len(sources) == len(recipe.sources) and all(
            source.identity.sha256 == expected[record.name] for record, source in zip(recipe.sources, sources)),
            "externally pinned source hash differs")
        return delegate(recipe, sources)
    # Retain independent descriptors for the entire conversion and close both
    # their FD and original path identities; source-reader follows these links.
    with closing(BufferedPreadReader(definition.base_stage / 'model/resident/resident.pack')) as base_reader, \
            closing(BufferedPreadReader(definition.patch)) as patch_reader, tempfile.TemporaryDirectory(prefix='v41-native-source-') as temporary:
        source = Path(temporary)
        pinned = {pin.path: pin.file for pin in definition.input_pins}
        _require(base_reader.identity == pinned[base_reader.path.absolute()] and
                 patch_reader.identity == pinned[patch_reader.path.absolute()],
                 'retained conversion FD identity differs')
        (source / _base_resident_shard(definition.manifest['patch']['filename'])).symlink_to(base_reader.path)
        (source / definition.manifest['patch']['filename']).symlink_to(patch_reader.path)
        compile_resident_package(output / 'model/plan.json', definition.inspection, source, output / 'model/resident',
            contract=definition.contract, recipes=definition.recipes, compile_recipe=compiler, checkpoint_recipes=8)
        base_reader.verify_unchanged()
        patch_reader.verify_unchanged()
        _check_pins(definition.input_pins)
    documents = _metadata_outputs(definition, output)
    for name, value in documents.items():
        _put(output / name, value)
    root = documents['model/model.index.json']
    for artifact in root.get('artifacts', []):
        path = _relative(output / 'model', artifact['relative_path'])
        if artifact['role'] == 'random-access-index':
            path.parent.mkdir(parents=True, exist_ok=True)
            original = _relative(definition.base_stage / 'model', artifact['relative_path']).read_bytes()
            if path.exists():
                _require(path.read_bytes() == original, "Engram descriptor changed")
            else:
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    try:
                        stream.write(original)
                        stream.flush()
                        os.fsync(stream.fileno())
                        temporary.replace(path)
                        _fsync_directory(path.parent)
                    finally:
                        temporary.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.touch()
    for child in root['experts']:
        path = _relative(output / 'model', child['relative_path']).parent / 'experts.pack'
        if not path.exists():
            path.touch()
    _preserve_nvfp4_provenance(definition, output)
    return verify_native_overlay(definition.base_stage, output, definition)


def verify_native_overlay(base_stage: Path, output_stage: Path, definition: OverlayDefinition) -> dict:
    _require(Path(base_stage).resolve() == definition.base_stage.resolve(), "verification base differs")
    _check_composition_namespace(definition.base_stage, definition.source_contract.composition)
    output = _output_path(definition, output_stage)
    _check_composition_namespace(output, definition.source_contract.composition)
    _check_pins(definition.input_pins)
    _require(_json(output / 'model/plan.json') == definition.plan, "derived Plan changed")
    resident = _json(output / 'model/resident/index.json')
    expected_contract = _build_identity(_pin(output / 'model/plan.json').sha256, definition.inspection,
                                        definition.contract, definition.recipes)
    _require(resident['build_contract_sha256'] == expected_contract and
             resident['compiler_id'] == definition.contract.compiler_id, "resident build contract differs")
    source_hashes = dict(definition.expected_source_hashes)
    original = definition.base_metadata['model/resident/index.json']
    _require(len(resident['views']) == len(original['views']), "output view closure differs")
    for view, old, recipe in zip(resident['views'], original['views'], definition.recipes):
        for field in ('view_id', 'offset', 'length', 'dtype', 'element_bytes', 'shape', 'element_strides', 'alignment'):
            _require(view[field] == old[field], "output placement/descriptor changed")
        record = recipe.sources[0]
        sources = [{'name': record.name, 'shard': record.shard, 'offset': record.offset,
                    'length': record.storage_bytes, 'sha256': source_hashes[record.name]}]
        _require(view['sources'] == sources and view['source_set_sha256'] == _canonical_sha256(sources),
                 "resident source provenance differs")
    expected_documents = _metadata_outputs(definition, output)
    for name, value in expected_documents.items():
        _require(_json(output / name) == value, "output metadata differs: " + name)
    verify_model_package(output / 'model', payload_hashes=False)
    for artifact in definition.base_metadata['model/model.index.json'].get('artifacts', []):
        if artifact['role'] == 'random-access-index':
            pin = _pin(_relative(output / 'model', artifact['relative_path']), artifact['sha256'])
            _require(pin.file.size == artifact['bytes'], 'Engram descriptor byte length differs')
    for name in _preserved_provenance_files(definition):
        _pin(output / name, _pin(definition.base_stage / name).sha256)
    complement = 0
    with closing(BufferedPreadReader(definition.base_stage / 'model/resident/resident.pack')) as base, \
            closing(BufferedPreadReader(output / 'model/resident/resident.pack')) as changed:
        _require(changed.identity.size == original['pack_bytes'], "output pack size differs")
        cursor = 0
        for offset, length, expected in definition.affected_ranges:
            for start in range(cursor, offset, _CHUNK):
                count = min(_CHUNK, offset - start)
                _require(base.read_exact(start, count, 'base complement') == changed.read_exact(start, count, 'output complement'),
                         "unchanged complement bytes differ")
                complement += count
            _require(_hash_range(changed, offset, length) == expected, "changed view bytes differ")
            cursor = offset + length
        for start in range(cursor, original['pack_bytes'], _CHUNK):
            count = min(_CHUNK, original['pack_bytes'] - start)
            _require(base.read_exact(start, count, 'base complement') == changed.read_exact(start, count, 'output complement'),
                     "unchanged complement bytes differ")
            complement += count
        full_sha = _hash_range(changed, 0, changed.identity.size)
        _require(full_sha == resident['pack_sha256'], "output full pack hash differs")
        base.verify_unchanged()
        changed.verify_unchanged()
        _require(LocalFileIdentity.from_stat(changed.path.stat()) == changed.identity, "output path changed during verification")
    verified = verify_resident_package(output / 'model/resident')
    _check_pins(definition.input_pins)
    receipt = {'schema_version': 1, 'kind': 'deepseek-v41-native-overlay-verification',
               'manifest_sha256': definition.manifest_sha256, 'tp_rank': definition.tp_rank,
               'model_index_sha256': _pin(output / 'model/model.index.json').sha256,
               'pack_sha256': full_sha, 'pack_bytes': verified.pack_bytes,
               'changed_views': len(definition.affected_ranges),
               'changed_bytes': sum(length for _, length, _ in definition.affected_ranges),
               'complement_bytes': complement, 'payload_verified': True,
               'model_executed': False, 'model_quality_verified': False}
    _check_composition_namespace(definition.base_stage, definition.source_contract.composition)
    _check_composition_namespace(output, definition.source_contract.composition)
    _write_json_atomic(output / 'overlay-verification.json', receipt)
    return receipt


_COMPOSITION_FILES = ('source-lock.json', 'package-identity.json', 'config.json',
    'hf_quant_config.json', 'model.safetensors.index.json', 'kernel-layout.json',
    'model/model.index.json', 'binding.json', 'mounts.json', 'activation.json', 'memory-budget.json', 'nvfp4-profile.json')
_OVERLAY_FILES = ('overlay-manifest.json', 'overlay-provenance.json', 'overlay-verification.json')


def _composition_receipt_facts(stage, rank, composition):
    """Verify actual package bytes and local binding before deriving portable joins."""
    from mirage.model_binding import ModelLocalBindingReceipt, validate_model_binding
    _require(type(rank) is int and rank in (0, 1), 'composition rank differs')
    stage = Path(stage)
    _require(_json(stage/'composition-lock.json') == composition.to_dict(), 'rank composition lock differs')
    native = composition.recipe.architecture_profile == NATIVE_1017_PROFILE
    if native:
        from mirage.adapters.deepseek_v41_native_promotion import native_composition_files
        native_pins = tuple(_pin(stage/name) for name in native_composition_files(patched=composition.replacement is not None))
        _check_composition_namespace(stage, composition)
    closure = _composition_closure(composition)
    contract = _composition_source(composition)
    replacement = None
    if composition.replacement is not None:
        manifest = _json(stage/'overlay-manifest.json')
        selected = composition.recipe.overlay
        inventory = manifest.get('patch',{})
        locked = composition.replacement
        _require({key:inventory.get(key) for key in ('repository','revision','filename','bytes','sha256','header_sha256')} == {
            'repository':selected.model_id,'revision':selected.revision,'filename':selected.filename,
            'bytes':locked.file.bytes,'sha256':locked.file.sha256,'header_sha256':locked.header_sha256},
            'composition replacement identity differs')
        _require([{k:r.get(k) for k in ('name','dtype','shape','offset','length')} for r in inventory.get('tensors',[])] ==
                 [t.to_dict() for t in locked.tensors] and manifest.get('transform') == {
                     'id':locked.transform,'world_size':2,'affected_tensors':sorted(closure.tensors())},
                 'composition replacement inventory/transform differs')
        base = manifest.get('base_identity',{})
        _require(base.get('model_id') == composition.source.model_id and
                 base.get('revision') == composition.source.revision and
                 base.get('source_layout_sha256') == composition.source.normalized_layout_sha256 and
                 base.get('tokenizer_sha256') == composition.source.tokenizer_sha256,
                 'composition replacement base differs')
        manifest_sha = _canonical_sha256(manifest)
        contract = _SourceContract(selected.model_id, f'{selected.revision}+native.{manifest_sha}',
            composition.recipe.architecture_profile == ARCHITECTURE_PROFILE, composition)
        identity = _json(stage/'model/model.index.json')['identity']
        _require(identity['source_layout_sha256'] == _canonical_sha256({
            'base_layout':base['source_layout_sha256'],'patch':inventory,'transform':manifest['transform']}),
            'composition transformed layout differs')
        provenance = _json(stage/'overlay-provenance.json')
        verification = _json(stage/'overlay-verification.json')
        _require(provenance.get('tp_rank') == rank and provenance.get('manifest_sha256') == manifest_sha and
                 verification.get('tp_rank') == rank and verification.get('manifest_sha256') == manifest_sha,
                 'composition replacement provenance differs')
        resident = _json(stage/'model/resident/index.json')
        views = {v['view_id']:v for v in resident['views']}
        for tensor in inventory['tensors']:
            view = views.get(f"resident.{tensor['name']}.rank{rank}")
            _require(view is not None and view['sha256'] == tensor['rank_sha256'][rank] and
                     view['sources'] == [{'name':tensor['name'],'shard':selected.filename,
                         'offset':tensor['offset'],'length':tensor['length'],'sha256':tensor['sha256']}],
                     'composition replacement rank bytes/source differ')
        replacement = {'sha256':locked.file.sha256,'transform':locked.transform,'manifest_sha256':manifest_sha}
    else:
        _require(not any((stage/name).exists() or (stage/name).is_symlink() for name in _OVERLAY_FILES), 'base-only composition has overlay documents')
    documents = _base_metadata(stage,rank,closure,source_contract=contract)
    mounts = _json(stage/'mounts.json')
    _validate_mounts(mounts,documents)
    root_sha = _pin(stage/'model/model.index.json').sha256
    _require(mounts.get('model_index_sha256') == root_sha, 'composition mounts package differs')
    if replacement is not None:
        _require(verification.get('model_index_sha256') == root_sha and
                 verification.get('pack_sha256') == resident['pack_sha256'] and
                 verification.get('pack_bytes') == resident['pack_bytes'] and
                 verification.get('changed_views') == len(locked.tensors) and
                 verification.get('changed_bytes') == closure.changed_bytes and
                 verification.get('complement_bytes') == resident['pack_bytes'] - closure.changed_bytes and
                 verification.get('payload_verified') is True, 'composition replacement verification differs')
    verify_model_package(stage/'model',payload_hashes=True)
    validate_model_binding(stage/'model',ModelLocalBindingReceipt.from_dict(_json(stage/'binding.json')),
                           expected_model_index_sha256=root_sha)
    native = composition.recipe.architecture_profile == NATIVE_1017_PROFILE
    if native:
        from mirage.adapters.deepseek_v41_native_promotion import native_composition_files
        names = native_composition_files(patched=replacement is not None)
        from runtime.experiments.deepseek_v41.nvfp4.prepare import validate_composition_profile
        validate_composition_profile(stage, _json(stage/'runtime-profile.json'), composition=composition)
    else:
        names = (*_COMPOSITION_FILES, *(_OVERLAY_FILES if replacement else ()))
    files = {name:_pin(stage/name).sha256 for name in sorted(names)}
    _require(_json(stage/'activation.json').get('model_index_sha256') == root_sha and
             _json(stage/'memory-budget.json').get('model_index_sha256') == root_sha,
             'composition activation/budget package differs')
    if native:
        _check_pins(native_pins)
    _check_composition_namespace(stage, composition)
    return {'schema_version':1,'kind':'mirage.v41-composition-receipt' if native else 'mirage.nvfp4-composition-receipt',
        'composition_sha256':composition.composition_sha256,'source_lock_sha256':composition.source.source_sha256,
        'tp_rank':rank,'model_index_sha256':root_sha,'files':files,'replacement':replacement}


def write_nvfp4_composition_receipt(stage: Path, *, rank: int, composition: CompositionLock) -> dict:
    """Publish a receipt only after actual payload/binding and selected-lock checks."""
    _require(composition.recipe.architecture_profile == ARCHITECTURE_PROFILE, "NVFP4 wrapper requires NVFP4 composition")
    facts = _composition_receipt_facts(stage,rank,composition)
    _put(Path(stage)/'composition-receipt.json',facts)
    return facts


def verify_nvfp4_composition_receipt(stage: Path, *, rank: int, composition: CompositionLock | None = None) -> dict:
    """Installable consumer API: rehash packages/binding and require the exact receipt."""
    from mirage.model_composition import load_composition_lock
    stage = Path(stage)
    if composition is None:
        composition = load_composition_lock(stage/'composition-lock.json')
    _require(composition.recipe.architecture_profile == ARCHITECTURE_PROFILE, "NVFP4 wrapper requires NVFP4 composition")
    expected = _composition_receipt_facts(stage,rank,composition)
    _require(_json(stage/'composition-receipt.json') == expected, 'composition receipt differs')
    return expected


def _check_composition_namespace(stage, composition):
    if composition is not None and composition.recipe.architecture_profile == NATIVE_1017_PROFILE:
        from mirage.adapters.deepseek_v41_native_source import _check_native_exclusions
        _check_native_exclusions(Path(stage))
        for name in ('nvfp4-profile.json', 'colsplit-provenance.json'):
            path = Path(stage)/name
            _require(not path.exists() and not path.is_symlink(), 'native stage must not contain '+name)


def make_composition_overlay_manifest(rank_metadata, patch, *, composition):
    _require(composition.recipe.architecture_profile == NATIVE_1017_PROFILE, 'native composition required')
    _require(composition.replacement is not None and patch is not None, 'patched composition requires patch')
    result = _make_overlay_manifest(rank_metadata, Path(patch), _composition_closure(composition, patch),
        source_contract=_composition_source(composition))
    for root in rank_metadata.values():
        _check_composition_namespace(root, composition)
    return result


def inspect_composition_overlay(base_stage, patch, manifest, tp_rank, *, composition):
    _require(composition.recipe.architecture_profile == NATIVE_1017_PROFILE, 'native composition required')
    result = _inspect_nvfp4_native_overlay(base_stage, patch, manifest, tp_rank,
        _composition_closure(composition, patch), composition=composition)
    _check_composition_namespace(base_stage, composition)
    return result


def _native_receipt_input_pins(stage, composition):
    """Retain consumed files across public receipt admission without rehashing packs."""
    from mirage.adapters.deepseek_v41_native_promotion import native_composition_files
    stage = Path(stage)
    paths = {stage/name for name in native_composition_files(patched=composition.replacement is not None)}
    paths.add(stage/'composition-lock.json')
    paths.update(path for path in (stage/'model').rglob('*') if path.is_file())
    return tuple(_InputPin(path.absolute(), LocalFileIdentity.from_stat(path.stat()), '')
        for path in sorted(paths))


def write_composition_receipt(stage, *, rank, composition):
    _require(composition.recipe.architecture_profile == NATIVE_1017_PROFILE, 'native composition required')
    pins = _native_receipt_input_pins(stage, composition)
    facts = _composition_receipt_facts(stage, rank, composition)
    _put(Path(stage)/'composition-receipt.json', facts)
    _check_pins(pins)
    _check_composition_namespace(stage, composition)
    return facts


def verify_composition_receipt(stage, *, rank, composition=None):
    from mirage.model_composition import load_composition_lock
    stage = Path(stage)
    if composition is None:
        composition = load_composition_lock(stage/'composition-lock.json')
    _require(composition.recipe.architecture_profile == NATIVE_1017_PROFILE, 'native composition required')
    pins = (_native_receipt_input_pins(stage, composition) +
        tuple(_pin(stage/name) for name in ('composition-receipt.json', 'composition-lock.json')))
    expected = _composition_receipt_facts(stage, rank, composition)
    _require(_canonical_sha256(_json(stage/'composition-receipt.json')) == _canonical_sha256(expected), 'composition receipt differs')
    _check_pins(pins)
    _check_composition_namespace(stage, composition)
    return expected
