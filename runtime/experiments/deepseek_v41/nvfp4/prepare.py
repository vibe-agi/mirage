"""Offline immutable NVFP4 overlay/profile publication; never starts a service.

Input must be a complete native stage. Task 3's expert-only package is not a
resident model stage: its producer needs the separate resident/binding bridge.
Use a directory containing rank0 and rank1 for paired publication. --rank
selects the profile returned to the caller; both ranks retain separate budgets.
"""
from __future__ import annotations

import argparse
import copy
import errno
import ctypes
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from mirage.adapters.deepseek_v41_budget import (
    EXTERNAL_BASELINE_BYTES, deepseek_v41_memory_budget, deepseek_v41_nvfp4_prefill_workspace_bytes,
    validate_nvfp4_layout,
)
from mirage.adapters.deepseek_v41_native_overlay import (
    _PRODUCTION, _NVFP4_SOURCE, _SourceContract, _base_metadata, _check_pins,
    _canonical_sha256, _json, _pin, _put, _require, OVERLAY_MODEL,
    OVERLAY_REVISION, PATCH_SHA256, inspect_nvfp4_native_overlay,
    make_nvfp4_overlay_manifest, convert_native_overlay,
    _composition_source, _composition_closure, _normalize_nvfp4_mounts, _validate_mounts,
    write_nvfp4_composition_receipt, verify_nvfp4_composition_receipt,
)
from mirage.adapters.deepseek_v41_nvfp4 import MODEL_ID, REVISION
from mirage.adapters.deepseek_v41_nvfp4_pack import (
    KERNEL_ID, QUANTIZATION_ID, Nvfp4KernelLayout, load_nvfp4_kernel_layout,
)
from mirage.errors import MirageError
from mirage.model_binding import (
    ModelLocalBindingReceipt, bind_model_package, validate_model_binding,
)
from mirage.model_composition import CompositionLock, load_composition_lock, write_composition_lock
from mirage.model_package import validate_model_plan, verify_model_package
from mirage.resident_build import _fsync_directory
from mirage.rule_h import OS_FLOOR_BYTES, derive_rule_h, read_mem_total

POSITIONS = 1_048_576
KIND = 'deepseek-v41-nvfp4-resident-profile'
SCHEDULING = {'joint_decode':0, 'speculation':False, 'lookahead':False,
              'prefill_overlap':False, 'prefill_mode':'fixed', 'quantum':4096, 'duty_percent':50}


def _digest(value):
    return _canonical_sha256(value)


def _projection_scratch(layout):
    """space(512,N,K) from native nvfp4_projection.cu.

    The normalized kernel reports the full maximum; gate/up/down launches
    reuse it. CUTLASS scratch is the remainder after the explicit packing,
    padded dynamic-scale, FP32 accumulator and 256-byte status regions.
    """
    facts = {}
    for name, n, k in (('w1', 2304, 5120), ('w2', 5120, 2304), ('w3', 2304, 5120)):
        packed, scales, accumulator = 512 * k // 2, layout.scale_bytes(512, k), 512 * n * 4
        explicit = packed + scales + accumulator + 256
        # The pinned kernel's admitted gate/up workspace is 6,193,408 B;
        # the down projection owns the admitted maximum of 11,149,568 B.
        measured = 6_193_408 if name != 'w2' else layout.scratch_bytes
        if explicit > measured:
            raise MirageError('NVFP4 projection scratch cannot hold packing/scales/accumulator')
        facts[name] = {'max_rows':512, 'm_padding':128, 'alignment':256,
            'packed_activation_bytes':packed, 'dynamic_scale_bytes':scales,
            'accumulator_bytes':accumulator, 'status_bytes':256,
            'cutlass_workspace_bytes':measured-explicit, 'workspace_bytes':measured}
    return facts


def _derive_profile(*, plan, rank, model_index_sha256, plan_sha256,
                    resident_pack_bytes, expert_block_count, activation,
                    deployment, resident_states, mem_total_bytes, layout,
                    additional_host_reserve_bytes=0):
    layout = validate_nvfp4_layout(layout)
    if type(rank) is not int or rank not in (0,1):
        raise MirageError('NVFP4 rank must be 0 or 1')
    if type(resident_states) is not int or not 1 <= resident_states <= 8:
        raise MirageError('NVFP4 resident states must be an integer from 1 through 8')
    if type(additional_host_reserve_bytes) is not int or additional_host_reserve_bytes < 0:
        raise MirageError('NVFP4 additional host reserve must be a nonnegative integer')
    admitted = validate_model_plan(plan)
    if admitted.max_positions != POSITIONS or admitted.max_sessions != 1:
        raise MirageError('NVFP4 profiles require one physical lane with full 1048576-position banks')
    routed = [node for node in plan['nodes'] if node['node_kind'] == 'routed-expert']
    # The layout selects the expert kernel: EP2 whole experts or the TP2
    # column-split (colsplit2) halves; the plan and activation must agree.
    if not routed or any(node['kernel_id'] != layout.kernel_id or node['workspace_bytes'] != layout.scratch_bytes for node in routed):
        raise MirageError('NVFP4 routed node scratch/kernel differs from layout')
    if (activation.get('target') != plan['identity'] or activation.get('model_index_sha256') != model_index_sha256
            or len(activation.get('expert_pools', [])) != 1):
        raise MirageError('NVFP4 activation target/package joins differ')
    pool = activation['expert_pools'][0]
    if pool.get('kernel_id') != layout.kernel_id or pool.get('quantization_id') != QUANTIZATION_ID:
        raise MirageError('NVFP4 activation pool kernel/quantization differs')
    prefill = deepseek_v41_nvfp4_prefill_workspace_bytes(layout)
    budget = deepseek_v41_memory_budget(plan, tp_rank=rank,
        model_index_sha256=model_index_sha256, plan_sha256=plan_sha256,
        resident_pack_bytes=resident_pack_bytes, expert_block_count=expert_block_count,
        slot_bytes=layout.slot_bytes, resident_states=resident_states, side_slots=0,
        prefill_workspace=prefill, layer_blocks=layout.layer_blocks)
    # Reserve external host use before assigning the remaining memory to cache.
    budget['external_baseline_bytes'] += additional_host_reserve_bytes
    rule_h = derive_rule_h(budget, mem_total_bytes=mem_total_bytes)
    act = copy.deepcopy(activation)
    act['expert_pools'][0].update(slots=rule_h['expert_slots'], stream_slots=rule_h['stream_slots'])
    act['io']['queue_depth'] = rule_h['expert_slots'] + rule_h['stream_slots']
    if act['io']['queue_depth'] > 32768:
        raise MirageError('NVFP4 arena demand wave exceeds the io_uring queue limit')
    act['limits'].update(positions=POSITIONS, sessions=1,
                        cuda_uma_ceiling_bytes=rule_h['cuda_uma_ceiling_bytes'])
    terms = {term['name']:term['bytes'] for term in budget['terms']}
    scratch = {'prefill':prefill, 'projections':_projection_scratch(layout),
        'projection_workspace_bytes':layout.scratch_bytes,
        'projection_workspace_shared':True,
        'history_bank_bytes':terms['runtime_state_bank'],
        'history_alignment_bytes':terms['runtime_state_bank_alignment'],
        'checkpoints_bytes':terms['checkpoints'],
        'expert_store_scratch_bytes':terms['expert_store_scratch'],
        'streaming_ring_bytes':rule_h['stream_slots'] * layout.slot_bytes,
        'plan_maximum_node_workspace_bytes':admitted.maximum_workspace_bytes,
        'node_workspace_copies':2, 'native_metadata_reserve_bytes':16*1024**2}
    profile = {'schema_version':1, 'kind':KIND, 'rank':rank,
        'resident_states':resident_states, 'positions':[POSITIONS]*resident_states,
        'active_limit':resident_states, 'mem_total_bytes':mem_total_bytes,
        'kernel_id':layout.kernel_id, 'quantization_id':QUANTIZATION_ID,
        'kernel_layout_sha256':layout.layout_sha256, 'target_sm':'sm_121',
        'code_arch':'sm_121a', 'kernel_plugin_abi':1,
        'slot_bytes':layout.slot_bytes, 'slot_count':rule_h['expert_slots'],
        'stream_slots':rule_h['stream_slots'],
        # Rule H's historical headroom is the remainder AFTER protecting the
        # OS floor. Public host headroom includes that protected floor.
        'protected_floor_bytes':OS_FLOOR_BYTES,
        'headroom_bytes':OS_FLOOR_BYTES + rule_h['headroom_bytes'],
        'scratch':scratch, 'memory_budget':budget, 'rule_h':rule_h,
        'memory_budget_sha256':_digest(budget), 'activation':act,
        'activation_sha256':_digest(act), 'deployment':copy.deepcopy(deployment),
        'scheduling':dict(SCHEDULING)}
    if additional_host_reserve_bytes:
        profile['additional_host_reserve_bytes'] = additional_host_reserve_bytes
    profile['deployment_sha256'] = _digest({
        'source':profile['deployment'], 'activation_sha256':profile['activation_sha256'],
        'memory_budget_sha256':profile['memory_budget_sha256'],
        'kernel_layout_sha256':layout.layout_sha256, 'rank':rank,
        'positions':profile['positions'], 'scratch':scratch,
        'scheduling':profile['scheduling']})
    profile['profile_sha256'] = _digest(profile)
    return profile


def validate_nvfp4_profile_document(profile: dict, *, layout: Nvfp4KernelLayout) -> dict:
    """Startup-facing identity/geometry check; stage-aware check below also rederives banks."""
    layout = validate_nvfp4_layout(layout)
    try:
        supplied = dict(profile); digest = supplied.pop('profile_sha256')
        count = profile['resident_states']
        reserve = profile.get('additional_host_reserve_bytes', 0)
        if (type(count) is not int or not 1 <= count <= 8 or
                type(reserve) is not int or reserve < 0 or
                profile['schema_version'] != 1 or profile['kind'] != KIND or
                type(profile['active_limit']) is not int or not 1 <= profile['active_limit'] <= count or
                profile['positions'] != [POSITIONS]*count or
                profile['kernel_layout_sha256'] != layout.layout_sha256 or
                profile['slot_bytes'] != layout.slot_bytes or
                profile['protected_floor_bytes'] != OS_FLOOR_BYTES or
                profile['kernel_id'] != layout.kernel_id or profile['quantization_id'] != QUANTIZATION_ID or
                profile['target_sm'] != 'sm_121' or profile['code_arch'] != 'sm_121a' or
                profile['kernel_plugin_abi'] != 1 or profile['scheduling'] != SCHEDULING or
                profile['scratch']['prefill'] != deepseek_v41_nvfp4_prefill_workspace_bytes(layout) or
                profile['scratch']['projections'] != _projection_scratch(layout) or
                _digest(supplied) != digest):
            raise MirageError('NVFP4 profile identity/scratch/positions differ')
        budget = profile['memory_budget']
        derived = derive_rule_h(budget, mem_total_bytes=profile['mem_total_bytes'])
        act = profile['activation']
        ring = layout.layer_blocks  # one whole layer: 192 EP2, 384 column split
        terms = {row['name']:row['bytes'] for row in budget['terms']}
        scratch = profile['scratch']
        expected_deployment = _digest({'source':profile['deployment'],
            'activation_sha256':profile['activation_sha256'],
            'memory_budget_sha256':profile['memory_budget_sha256'],
            'kernel_layout_sha256':layout.layout_sha256, 'rank':profile['rank'],
            'positions':profile['positions'],'scratch':scratch,'scheduling':SCHEDULING})
        if (budget['slot_bytes'] != layout.slot_bytes or budget['tp_rank'] != profile['rank'] or
                budget['external_baseline_bytes'] != EXTERNAL_BASELINE_BYTES[profile['rank']] + reserve or
                budget['os_floor_bytes'] != OS_FLOOR_BYTES or budget['stream_slots'] != ring or
                budget['minimum_slots'] != ring or
                profile['deployment_sha256'] != expected_deployment or
                scratch['history_bank_bytes'] != terms['runtime_state_bank'] or
                scratch['history_alignment_bytes'] != terms['runtime_state_bank_alignment'] or
                scratch['checkpoints_bytes'] != terms['checkpoints'] or
                terms['prefill_workspace'] != scratch['prefill']['workspace_bytes'] or
                scratch['projection_workspace_bytes'] != layout.scratch_bytes or
                scratch['streaming_ring_bytes'] != ring * layout.slot_bytes or
                derived != profile['rule_h'] or derived['expert_slots'] != profile['slot_count'] or
                profile['headroom_bytes'] != OS_FLOOR_BYTES + derived['headroom_bytes'] or
                _digest(budget) != profile['memory_budget_sha256'] or
                _digest(act) != profile['activation_sha256'] or
                act['expert_pools'][0]['slots'] != profile['slot_count'] or
                act['expert_pools'][0]['stream_slots'] != ring or
                act['expert_pools'][0]['kernel_id'] != layout.kernel_id or
                act['limits']['positions'] != POSITIONS or
                act['limits']['cuda_uma_ceiling_bytes'] != derived['cuda_uma_ceiling_bytes'] or
                act['io']['queue_depth'] != profile['slot_count'] + ring):
            raise MirageError('NVFP4 profile budget/activation/slot derivation differs')
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise MirageError('NVFP4 profile is malformed') from exc
    return profile


def _stage_documents(stage, rank, *, composition=None):
    stage = Path(stage).expanduser().resolve()
    if not (stage/'model/model.index.json').is_file():
        raise MirageError('NVFP4 profile requires a complete native stage; Task 3 expert-only packages need resident model/binding/activation publication first')
    identity = _json(stage/'model/model.index.json')['identity']
    contract = _composition_source(composition)
    closure = _PRODUCTION if composition is None else _composition_closure(composition)
    if composition is not None:
        lock_path = stage/'composition-lock.json'
        if lock_path.exists():
            _require(_json(lock_path) == composition.to_dict(), 'rank composition lock differs')
        base = composition.recipe.base
        selected = composition.recipe.overlay
        if identity.get('model_id') != base.model_id or identity.get('revision') != base.revision:
            _require(selected is not None, 'base-only composition identity differs')
            manifest = _json(stage/'overlay-manifest.json')
            _require(manifest.get('base_identity',{}).get('model_id') == base.model_id and
                     manifest['base_identity'].get('revision') == base.revision and
                     manifest['base_identity'].get('source_layout_sha256') == composition.source.normalized_layout_sha256 and
                     manifest.get('patch',{}).get('sha256') == selected.sha256 and
                     manifest['patch'].get('repository') == selected.model_id and
                     manifest['patch'].get('revision') == selected.revision and
                     manifest['patch'].get('filename') == selected.filename and
                     identity.get('model_id') == selected.model_id and
                     identity.get('revision') == f'{selected.revision}+native.{_digest(manifest)}' and
                     identity.get('source_layout_sha256') == _digest({
                         'base_layout':manifest['base_identity']['source_layout_sha256'],
                         'patch':manifest['patch'],'transform':manifest['transform']}),
                     'composition overlay identity differs')
            contract = _SourceContract(selected.model_id, identity['revision'], True, composition)
        elif any((stage/name).exists() for name in ('overlay-manifest.json','overlay-provenance.json','overlay-verification.json')):
            raise MirageError('base composition has unexpected overlay documents')
    elif identity.get('model_id') == OVERLAY_MODEL:
        manifest = _json(stage/'overlay-manifest.json')
        digest = _digest(manifest)
        _require(manifest.get('base_identity',{}).get('model_id') == MODEL_ID and
                 manifest['base_identity'].get('revision') == REVISION and
                 manifest.get('patch',{}).get('sha256') == PATCH_SHA256 and
                 identity.get('revision') == f'{OVERLAY_REVISION}+native.{digest}' and
                 identity.get('source_layout_sha256') == _digest({
                     'base_layout':manifest['base_identity']['source_layout_sha256'],
                     'patch':manifest['patch'],'transform':manifest['transform']}),
                 'NVFP4 overlay source/patch/target provenance differs')
        contract = _SourceContract(OVERLAY_MODEL, identity['revision'], True)
    documents = _base_metadata(stage, rank, closure, source_contract=contract)
    return stage, documents


def prepare_nvfp4_profile(stage: Path, *, rank: int, resident_states: int,
                          mem_total_bytes: int, layout: Nvfp4KernelLayout,
                          additional_host_reserve_bytes: int = 0, composition: CompositionLock | None = None) -> dict:
    """Derive without mutation or context clamping from a complete verified native stage."""
    layout = validate_nvfp4_layout(layout)
    stage, documents = _stage_documents(stage, rank, **({"composition":composition} if composition is not None else {}))
    if documents['kernel-layout.json'] != layout.raw:
        raise MirageError('NVFP4 stage layout differs from supplied normalized layout')
    root = documents['model/model.index.json']; root_sha = _pin(stage/'model/model.index.json').sha256
    plan = documents['model/plan.json']; plan_sha = _pin(stage/'model/plan.json').sha256
    if composition is not None:
        mounts = _json(stage/'mounts.json')
        _require(mounts.get('model_index_sha256') == root_sha, 'composition mounts package differs')
        _validate_mounts(mounts, documents)
    binding = ModelLocalBindingReceipt.from_dict(_json(stage/'binding.json'))
    validate_model_binding(stage/'model', binding, expected_model_index_sha256=root_sha)
    expert = documents['model/'+root['experts'][0]['relative_path']]
    deployment = {name:_pin(stage/name).sha256 for name in (
        'package-identity.json','config.json','hf_quant_config.json',
        'model.safetensors.index.json','kernel-layout.json','binding.json')}
    deployment.update(model_index_sha256=root_sha, plan_sha256=plan_sha,
        resident_pack_sha256=documents['model/resident/index.json']['pack_sha256'],
        expert_pack_sha256=expert['pack_sha256'], tokenizer_sha256=plan['identity']['tokenizer_sha256'])
    for name in ('overlay-manifest.json','overlay-provenance.json','overlay-verification.json','source-lock.json','composition-lock.json',
                 'colsplit-provenance.json'):
        if (stage/name).exists(): deployment[name] = _pin(stage/name).sha256
    return _derive_profile(plan=plan, rank=rank, model_index_sha256=root_sha,
        plan_sha256=plan_sha, resident_pack_bytes=root['totals']['resident_pack_bytes'],
        expert_block_count=len(expert['blocks']), activation=_json(stage/'activation.json'),
        deployment=deployment, resident_states=resident_states,
        mem_total_bytes=mem_total_bytes, layout=layout,
        additional_host_reserve_bytes=additional_host_reserve_bytes)


def validate_nvfp4_profile(stage: Path, profile: dict, *, layout: Nvfp4KernelLayout, composition: CompositionLock | None = None) -> dict:
    """Native startup can call this before allocation to reject stale slots/scratch."""
    validate_nvfp4_profile_document(profile, layout=layout)
    stage = Path(stage).expanduser().resolve()
    consumed_pins = tuple(_pin(stage/name) for name in ('activation.json','memory-budget.json'))
    activation, budget = _json(stage/'activation.json'), _json(stage/'memory-budget.json')
    # Preparation intentionally derives new allocation documents. Startup must
    # validate the exact documents the runtime will consume, before rederiving.
    # Profile v1 identities use canonical JSON, independently of file formatting.
    if (activation != profile['activation'] or budget != profile['memory_budget'] or
            _digest(activation) != profile['activation_sha256'] or
            _digest(budget) != profile['memory_budget_sha256']):
        raise MirageError('NVFP4 startup stage activation/budget differ from profile identities')
    expected = prepare_nvfp4_profile(stage, rank=profile['rank'],
        resident_states=profile['resident_states'], mem_total_bytes=profile['mem_total_bytes'], layout=layout,
        additional_host_reserve_bytes=profile.get('additional_host_reserve_bytes', 0),
        **({'composition':composition} if composition is not None else {}))
    _check_pins(consumed_pins)
    # Admission concurrency is independent of the number of allocated banks.
    # The document validator admits 1 <= active_limit <= N; preparation defaults
    # to N, while startup honors a smaller configured limit without resizing banks.
    expected['active_limit'] = profile['active_limit']
    expected.pop('profile_sha256')
    expected['profile_sha256'] = _digest(expected)
    if profile != expected:
        raise MirageError('NVFP4 startup profile differs from actual stage facts')
    return profile


def _materialize_mounts(stage):
    """Place existing verified files in the candidate, with no invented payloads."""
    mounts = _json(stage/'mounts.json')
    for row in mounts['mounts']:
        source = Path(row['source']).expanduser()
        if not source.is_absolute():
            raise MirageError('NVFP4 materialization requires stage-normalized absolute mount sources')
        source = source.resolve()
        destination = stage / row['target']
        if source == destination.resolve(): continue
        pin = _pin(source,row['sha256'])
        if pin.file.size != row['bytes']: raise MirageError('NVFP4 mount byte count differs')
        destination.unlink(missing_ok=True)
        # Hard links alter the source inode's ctime, invalidating its binding,
        # and couple future writes. Independent copies preserve the old package.
        if shutil.disk_usage(stage).free < row['bytes']:
            raise MirageError('NVFP4 immutable candidate lacks disk space for independent payload copy')
        shutil.copyfile(source,destination)
        _pin(destination,row['sha256'])


def _publish_immutable(output, build):
    """Publish a fully checked candidate using Linux atomic no-replace rename."""
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise MirageError('NVFP4 refuses to overwrite an existing output')
    if any(parent.is_symlink() for parent in output.parents):
        raise MirageError('NVFP4 output parent must be ordinary')
    output.parent.mkdir(parents=True,exist_ok=True)
    candidate = Path(tempfile.mkdtemp(prefix=f'.{output.name}.',dir=output.parent))
    try:
        receipt = build(candidate)
        for path in candidate.rglob('*'):
            if path.is_file():
                with path.open('rb') as stream: os.fsync(stream.fileno())
        for path in sorted((p for p in candidate.rglob('*') if p.is_dir()),
                           key=lambda p:len(p.parts),reverse=True):
            _fsync_directory(path)
        _fsync_directory(candidate)
        libc = ctypes.CDLL(None,use_errno=True)
        rename = getattr(libc,'renameat2',None)
        if rename is None:
            raise MirageError('NVFP4 atomic immutable publication requires Linux renameat2')
        rename.argtypes = [ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
        rename.restype = ctypes.c_int
        if rename(-100,os.fsencode(candidate),-100,os.fsencode(output),1) != 0:
            reason = ctypes.get_errno()
            if reason == errno.EEXIST:
                raise MirageError('NVFP4 output appeared during publication; existing output preserved')
            raise OSError(reason,os.strerror(reason),str(output))
        _fsync_directory(output.parent)
        return receipt
    except BaseException:
        shutil.rmtree(candidate,ignore_errors=True); raise


def _rank_mem_totals(mem_total_bytes, rank_mem_total_bytes):
    """Select explicit host observations without equating distinct rank totals."""
    if rank_mem_total_bytes is not None:
        if mem_total_bytes is not None:
            raise MirageError('single and per-rank MemTotal arguments are ambiguous')
        if (not isinstance(rank_mem_total_bytes, dict) or
                set(rank_mem_total_bytes) != {0,1} or
                any(type(rank) is not int for rank in rank_mem_total_bytes) or
                any(type(total) is not int or total <= 0 for total in rank_mem_total_bytes.values())):
            raise MirageError('per-rank MemTotal requires positive integer observations for both ranks 0 and 1')
        return dict(rank_mem_total_bytes)
    total = read_mem_total() if mem_total_bytes is None else mem_total_bytes
    if type(total) is not int or total <= 0:
        raise MirageError('MemTotal must be a positive integer')
    return {0:total,1:total}


def publish_nvfp4_profiles(stage: Path, patch: Path | None, *, rank: int, resident_states: int,
                           output: Path, mem_total_bytes: int | None = None,
                           rank_mem_total_bytes: dict[int, int] | None = None,
                           composition: CompositionLock | None = None) -> dict:
    """Publish both rank overlays, budgets and hashes into a new directory atomically."""
    totals = _rank_mem_totals(mem_total_bytes, rank_mem_total_bytes)
    selected = {'composition':composition} if composition is not None else {}
    if composition is None or composition.recipe.overlay is not None:
        _require(patch is not None, 'patched publication requires patch')
    else:
        _require(patch is None, 'base-only composition forbids patch')
    if composition is not None:
        _composition_closure(composition, patch)
    output = Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise MirageError('NVFP4 refuses to overwrite an existing output')
    if any(parent.is_symlink() for parent in output.parents):
        raise MirageError('NVFP4 output parent must be ordinary')
    stage = Path(stage).expanduser().resolve()
    ranks = {i:stage/f'rank{i}' for i in (0,1)}
    if not all((path/'model/model.index.json').is_file() for path in ranks.values()):
        raise MirageError('NVFP4 paired publication requires complete native stages at --stage/rank0 and rank1; Task 3 expert-only packages require the resident bridge')
    if type(rank) is not int or rank not in (0,1): raise MirageError('NVFP4 rank must be 0 or 1')
    if type(resident_states) is not int or not 1 <= resident_states <= 8:
        raise MirageError('NVFP4 resident states must be 1 through 8')
    if output.resolve().is_relative_to(stage) or stage.is_relative_to(output.resolve()):
        raise MirageError('NVFP4 output aliases original input')
    manifest = make_nvfp4_overlay_manifest(ranks,Path(patch),**selected) if patch is not None else None
    base_profiles, base_pins = {}, {}
    definitions, layouts = {}, {}
    for i in (0,1):
        layouts[i] = load_nvfp4_kernel_layout(ranks[i]/'kernel-layout.json')
        base_profile = prepare_nvfp4_profile(ranks[i], rank=i, resident_states=resident_states,
                                             mem_total_bytes=totals[i],layout=layouts[i],**selected)
        base_profiles[i] = base_profile
        if patch is None:
            verify_model_package(ranks[i]/'model',payload_hashes=True)
            base_pins[i] = tuple(_pin(p) for p in ranks[i].rglob('*') if p.is_file())
            continue
        definition = inspect_nvfp4_native_overlay(ranks[i],Path(patch),manifest,i,**selected)
        local = dict(definition.local_metadata, activation=base_profile['activation'],
                     memory_budget=base_profile['memory_budget'])
        definitions[i] = replace(definition,local_metadata=local)
    if layouts[0].layout_sha256 != layouts[1].layout_sha256:
        raise MirageError('NVFP4 rank layouts differ')
    # One new resident image per rank plus the resident compiler's temporary
    # pack, and independent mounted payload copies. Count actual file sizes.
    output.parent.mkdir(parents=True,exist_ok=True)
    resident_sizes = [d.base_metadata['model/resident/index.json']['pack_bytes'] for d in definitions.values()]
    required = sum(resident_sizes) + max(resident_sizes, default=0)
    if patch is None:
        required = sum(pin.file.size for pins in base_pins.values() for pin in pins)
    required += sum(Path(row['source']).stat().st_size for d in definitions.values()
                    for row in d.local_metadata['mounts']['mounts'])
    if shutil.disk_usage(output.parent).free < required:
        raise MirageError(f'NVFP4 immutable publication needs {required} bytes of free disk space')
    def build(candidate):
        profiles = {}
        for i in (0,1):
            target = candidate/f'rank{i}'
            if patch is not None:
                convert_native_overlay(definitions[i],target)
            else:
                _check_pins(base_pins[i])
                shutil.copytree(ranks[i],target)
                for name in ('binding.json','activation.json','memory-budget.json','nvfp4-profile.json',
                             'publication.json','composition-receipt.json','composition-lock.json'):
                    (target/name).unlink(missing_ok=True)
                _put(target/'activation.json',base_profiles[i]['activation'])
                _put(target/'memory-budget.json',base_profiles[i]['memory_budget'])
                mounts = _normalize_nvfp4_mounts(_json(ranks[i]/'mounts.json'),ranks[i])
                (target/'mounts.json').unlink()
                _put(target/'mounts.json',mounts)
                _check_pins(base_pins[i])
            if composition is not None:
                write_composition_lock(target/'composition-lock.json',composition)
            _materialize_mounts(target)
            root_sha = _pin(target/'model/model.index.json').sha256
            bind_model_package(target/'model',target/'binding.json',expected_model_index_sha256=root_sha)
            profile = prepare_nvfp4_profile(target,rank=i,resident_states=resident_states,
                mem_total_bytes=totals[i],layout=layouts[i],**selected)
            _put(target/'nvfp4-profile.json',profile)
            validate_nvfp4_profile(target,profile,layout=layouts[i],**selected)
            if composition is not None:
                write_nvfp4_composition_receipt(target,rank=i,composition=composition)
            profiles[str(i)] = {'mem_total_bytes':totals[i], 'profile_sha256':profile['profile_sha256'],
                'activation_sha256':profile['activation_sha256'],
                'memory_budget_sha256':profile['memory_budget_sha256'],
                'deployment_sha256':profile['deployment_sha256']}
        receipt = {'schema_version':1,'kind':'deepseek-v41-nvfp4-paired-publication',
            'selected_rank':rank,'resident_states':resident_states,
            'positions':[POSITIONS]*resident_states,'ranks':profiles,
            'rank_mem_total_bytes':{str(i):totals[i] for i in (0,1)},
            'required_free_disk_bytes':required,'model_executed':False}
        if composition is not None:
            write_composition_lock(candidate/'composition-lock.json',composition)
            receipt['composition_sha256'] = composition.composition_sha256
            receipt['composition_receipts'] = {str(i):_pin(candidate/f'rank{i}/composition-receipt.json').sha256 for i in (0,1)}
        receipt['deployment_sha256'] = _digest(receipt)
        _put(candidate/'publication.json',receipt)
        if composition is not None:
            verify_nvfp4_composition_publication(candidate,composition=composition)
        return receipt
    return _publish_immutable(output,build)


def verify_nvfp4_composition_publication(stage: Path, *, composition: CompositionLock | None = None) -> dict:
    """Reopen both rank packages, bindings, profiles and selected lock joins."""
    stage = Path(stage).resolve()
    if composition is None:
        composition = load_composition_lock(stage/'composition-lock.json')
    _require(_json(stage/'composition-lock.json') == composition.to_dict(), 'common composition lock differs')
    receipt = _json(stage/'publication.json')
    unsigned = dict(receipt); claimed = unsigned.pop('deployment_sha256',None)
    _require(claimed == _digest(unsigned) and receipt.get('kind') == 'deepseek-v41-nvfp4-paired-publication' and
             receipt.get('composition_sha256') == composition.composition_sha256,
             'composition publication identity differs')
    common_identity = None
    manifest = None
    for rank in (0,1):
        target = stage/f'rank{rank}'
        identity = _json(target/'model/model.index.json')['identity']
        common = {k:v for k,v in identity.items() if k not in ('graph_sha256','graph_variant')}
        _require(common_identity is None or common_identity == common, 'paired composition package identities differ')
        common_identity = common
        if composition.replacement is not None:
            current = _json(target/'overlay-manifest.json')
            _require(manifest is None or manifest == current, 'paired composition overlay manifests differ')
            manifest = current
        verify_nvfp4_composition_receipt(target,rank=rank,composition=composition)
        _require(receipt.get('composition_receipts',{}).get(str(rank)) == _pin(target/'composition-receipt.json').sha256,
                 'composition rank receipt differs')
        profile = _json(target/'nvfp4-profile.json')
        validate_nvfp4_profile(target,profile,layout=load_nvfp4_kernel_layout(target/'kernel-layout.json'),composition=composition)
        expected = {name:profile[name] for name in ('mem_total_bytes','profile_sha256','activation_sha256','memory_budget_sha256','deployment_sha256')}
        _require(receipt.get('ranks',{}).get(str(rank)) == expected and
                 receipt.get('resident_states') == profile['resident_states'] and
                 receipt.get('positions') == profile['positions'] and
                 receipt.get('rank_mem_total_bytes',{}).get(str(rank)) == profile['mem_total_bytes'],
                 'composition publication/profile joins differ')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',type=Path,required=True)
    parser.add_argument('--patch',type=Path)
    parser.add_argument('--composition-lock',type=Path)
    parser.add_argument('--rank',type=int,choices=(0,1),required=True)
    parser.add_argument('--resident-states',type=int,choices=range(1,9),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mem-total-bytes',type=int)
    parser.add_argument('--rank0-mem-total-bytes',type=int)
    parser.add_argument('--rank1-mem-total-bytes',type=int)
    args = parser.parse_args()
    try:
        observed = {rank:total for rank,total in enumerate((args.rank0_mem_total_bytes,args.rank1_mem_total_bytes))
                    if total is not None}
        result = publish_nvfp4_profiles(args.stage,args.patch,rank=args.rank,
            resident_states=args.resident_states,output=args.output,mem_total_bytes=args.mem_total_bytes,
            rank_mem_total_bytes=observed if observed else None,
            composition=load_composition_lock(args.composition_lock) if args.composition_lock else None)
    except MirageError as exc:
        parser.exit(1,f'{exc}\n')
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__ == '__main__': main()
