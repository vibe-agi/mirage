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
    _PRODUCTION, _NVFP4_SOURCE, _SourceContract, _InputPin, _base_metadata, _check_pins,
    _canonical_sha256, _json, _pin, _put, _require, OVERLAY_MODEL,
    OVERLAY_REVISION, PATCH_SHA256, inspect_nvfp4_native_overlay,
    make_nvfp4_overlay_manifest, convert_native_overlay,
    _composition_source, _composition_closure, _normalize_nvfp4_mounts, _validate_mounts,
    write_nvfp4_composition_receipt, verify_nvfp4_composition_receipt,
    make_composition_overlay_manifest, inspect_composition_overlay,
    write_composition_receipt, verify_composition_receipt,
)
from mirage.adapters.deepseek_v41_nvfp4 import MODEL_ID, REVISION
from mirage.adapters.deepseek_v41_nvfp4_pack import (
    KERNEL_ID, QUANTIZATION_ID, Nvfp4KernelLayout, load_nvfp4_kernel_layout,
)
from mirage.adapters.deepseek_v41_native_promotion import (
    derive_native_profile, validate_native_profile_document, native_composition_context_identity,
)
from mirage.adapters.deepseek_v41_native_source import _check_native_exclusions
from mirage.adapters.deepseek_v41_composition_profile import load_native_expert_layout
from mirage.errors import MirageError
from mirage.io_reader import LocalFileIdentity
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
    _require(composition is None or composition.recipe.architecture_profile == 'deepseek-v41-flash-nvfp4-sm121a-v1', 'NVFP4 wrapper requires NVFP4 composition')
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


def _check_native_stage_namespace(stage):
    _check_native_exclusions(stage)
    for name in ('nvfp4-profile.json', 'colsplit-provenance.json'):
        path = stage/name
        _require(not path.exists() and not path.is_symlink(), f'native stage must not contain {name}')


def _native_package_provenance(stage, rank, documents, *, composition, composition_context=None):
    try:
        return _native_package_provenance_checked(stage, rank, documents, composition=composition, composition_context=composition_context)
    except MirageError:
        raise
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise MirageError('native retained package provenance is malformed') from exc


def _native_package_provenance_checked(stage, rank, documents, *, composition, composition_context=None):
    """Admit retained source/producer/literal joins without reopening raw shards."""
    from ..native_package import native_build_identity, _LITERAL_SOURCE_SHA256, _ROPE_BYTES, _ROPE_SHA256
    from mirage.model_composition import source_receipt_bytes, source_receipt, parse_composition_lock
    from mirage.adapters.deepseek_v41_plan import deepseek_v41_graph_sha256, deepseek_v41_provider_contract
    from mirage.adapters.deepseek_v41_composition_profile import validate_native_profile
    from .stage import _native_profile
    composition = parse_composition_lock(composition.to_dict())
    selected = composition.source
    profile = _native_profile(composition)
    layout = load_native_expert_layout(stage/'kernel-layout.json')
    _require(_json(stage/'source-lock.json') == selected.to_dict(), 'native source lock differs')
    for name in profile.metadata_filenames:
        row = next((f for f in selected.files if f.path == name), None)
        _require(row is not None, 'native source metadata absent from lock')
        pin = _pin(stage/name, row.sha256)
        _require(pin.file.size == row.bytes, 'native source metadata size differs')
    validate_native_profile(documents['config.json'])
    root, plan = documents['model/model.index.json'], documents['model/plan.json']
    resident = documents['model/resident/index.json']
    expert = documents['model/' + root['experts'][0]['relative_path']]
    identity = root['identity']
    expected_identity = dict(model_id=selected.model_id, revision=selected.revision,
        source_layout_sha256=selected.normalized_layout_sha256)
    original_plan_sha = _pin(stage/'model/plan.json').sha256
    if composition_context is not None:
        context_composition, expected_identity = native_composition_context_identity(composition_context)
        _require(context_composition.to_dict() == composition.to_dict() and
            composition_context['overlay_manifest'] == _json(stage/'overlay-manifest.json'),
            'native stage composition context differs from selected authority')
        original_plan = copy.deepcopy(plan)
        original_plan['identity'].update(model_id=selected.model_id, revision=selected.revision,
            source_layout_sha256=selected.normalized_layout_sha256)
        original_plan_sha = hashlib.sha256((json.dumps(original_plan, allow_nan=False, indent=2, sort_keys=True)+'\n').encode()).hexdigest()
        _require(original_plan_sha == composition_context['overlay_manifest']['ranks'][rank]['content']['model/plan.json']['sha256'],
            'native transformed plan original-base pin differs')
    _require(all(identity.get(k) == v for k,v in expected_identity.items()) and
        identity['tokenizer_sha256'] == selected.tokenizer_sha256 and
        identity['graph_variant'] == f'deepseek-v41-flash-1017-text-decode-tp2-rank{rank}' and
        root['compiler_id'] == ('mirage.deepseek_v41.native_overlay.v1' if composition_context else 'mirage.deepseek_v41.rank_local_text.v1') and
        resident['compiler_id'] == ('mirage.deepseek_v41.native_overlay.v1' if composition_context else 'mirage.deepseek_v41.rank_resident.v1') and
        len(resident['views']) == 1219 and resident['pack_bytes'] == 6473715712,
        'native model/resident source/geometry differs')
    _require(identity['graph_sha256'] == deepseek_v41_graph_sha256(plan,
        config_canonical_sha256=selected.config_sha256,
        provider_contract=deepseek_v41_provider_contract(rank, attention_profile=profile.attention_profile)),
        'native plan graph/source digest differs')
    producer = documents['package-identity.json']
    expected = dict(schema_version=1, kind='deepseek-v41-native-rank-package',
        model_id=selected.model_id, revision=selected.revision, tp_rank=rank,
        architecture_profile=profile.profile_id, attention_profile=profile.attention_profile,
        target_sm=layout.target_sm, code_arch=layout.code_arch,
        kernel_id=layout.kernel_id, quantization_id=layout.quantization_id,
        layout_sha256=layout.layout_sha256, kernel_layout_sha256=layout.layout_sha256,
        source_layout_sha256=selected.normalized_layout_sha256, config_sha256=selected.config_sha256,
        index_sha256=selected.audit.original_index_sha256,
        original_index_sha256=selected.audit.original_index_sha256,
        normalized_index_sha256=selected.audit.normalized_index_sha256,
        source_inventory_sha256=selected.audit.inspection_inventory_sha256,
        plan_sha256=original_plan_sha, tokenizer_sha256=selected.tokenizer_sha256,
        source_receipt_sha256=hashlib.sha256(source_receipt_bytes(selected)).hexdigest(),
        source_lock_sha256=selected.source_sha256, source_authority='adopted-local-bytes',
        authority_sha256=selected.source_sha256, build_identity_sha256=_digest(native_build_identity(layout)))
    producer_fields = set(expected) | {'source_operand_manifest_sha256', 'physical_manifest_sha256', 'resident_inputs_sha256'}
    _require(set(producer) == producer_fields and
        _digest({k: producer.get(k) for k in expected}) == _digest(expected),
        'native producer source/build identity differs')
    _require(producer['resident_inputs_sha256'] == _digest({
        'schema_version': 1, 'kind': 'deepseek-v41-rank-resident-inputs',
        'model_id': selected.model_id, 'revision': selected.revision, 'tp_rank': rank,
        'source_layout_sha256': selected.normalized_layout_sha256,
        'kernel_layout_sha256': layout.layout_sha256, 'index_sha256': selected.audit.original_index_sha256,
        'operands': plan['resident_operands']}), 'native producer resident-input joins differ')
    _require(expert['compiler_id'] == 'mirage.deepseek_v41.fp4_direct.v1' and
        expert['kernel_id'] == layout.kernel_id and expert['quantization_id'] == layout.quantization_id and
        expert['config_sha256'] == selected.config_sha256 and
        expert['target_sm'] == layout.target_sm and expert['kernel_plugin_abi'] == 1 and
        expert['alignment'] == layout.alignment and expert['pack_gap_bytes'] == 0 and
        expert['pack_bytes'] == expert['data_bytes'] == 7680*layout.block_bytes and
        expert['padding_bytes'] == 0 and
        all(expert.get(k) == expected_identity[k] for k in ('model_id','revision','source_layout_sha256')) and
        expert['quantization'] == {'method': 'fp4', 'weight': 'e2m1-packed', 'scale': 'e8m0',
            'group_size': 32, 'online_repack': False, 'layout_sha256': layout.layout_sha256,
            'source_layout_sha256': selected.normalized_layout_sha256} and
        expert['arena_slot_bytes'] == layout.block_bytes and
        expert['workspace'] == {'bytes_per_token': layout.workspace_bytes_per_token, 'max_tokens': 1} and
        len(expert['blocks']) == 7680 and expert['owner'] == f'rank{rank}',
        'native expert ABI/owner geometry differs')
    owned = {(l, e) for l in range(40) for e in range(rank*192, (rank+1)*192)}
    _require({(b['layer_id'], b['expert_id']) for b in expert['blocks']} == owned,
        'native expert owner closure differs')
    for block in expert['blocks']:
        views = {v['role']: v for v in block['tensors']}
        _require(len(block['tensors']) == len(views) == len(layout.views) and
            set(views) == {v.role for v in layout.views} and block['stored_bytes'] == block['useful_bytes'] == layout.block_bytes and block['padding_bytes'] == 0,
            'native expert view closure differs')
        for v in layout.views:
            _require(all(views[v.role][key] == value for key, value in v.to_dict().items()),
                'native expert registered view differs')
    provenance = documents['stage-provenance.json']
    source = documents['source-verification.json']
    _require(type(source.get('schema_version')) is int and source['schema_version'] == 1 and
        source.get('kind') == 'deepseek-v41-native-source-verification' and
        source.get('model_id') == selected.model_id and source.get('revision') == selected.revision and
        source.get('source_lock_sha256') == selected.source_sha256 and
        source.get('source_authority') == 'adopted-local-bytes' and
        source.get('acquisition_sha256') == hashlib.sha256(source_receipt_bytes(selected)).hexdigest() and
        source.get('audit') == selected.audit.to_dict() and
        source.get('normalized_source_layout_sha256') == selected.normalized_layout_sha256 and
        source.get('files') == {f['path']: f for f in source_receipt(selected)['files']} and
        source.get('model_executed') is False, 'native retained source provenance differs')
    literal = documents['literal-provenance.json']
    expected_literal = dict(schema_version=1, kind='deepseek-v41-native-literal-verification',
        architecture_profile=profile.profile_id, attention_profile=profile.attention_profile,
        model_id=selected.model_id, revision=selected.revision, source_lock_sha256=selected.source_sha256,
        config_sha256=selected.config_sha256, source_code_sha256=_LITERAL_SOURCE_SHA256,
        kernel_layout_sha256=layout.layout_sha256,
        rope_inputs=dict(positions=1048576, rope_head_dim=64, compress_rope_theta=160000,
            rope_factor=16, rope_original_seq_len=65536, rope_beta_fast=32, rope_beta_slow=1),
        engram_inputs=dict(layer_ids=[1,14], max_ngram_size=4, heads=8,
            num_embeddings=[384006168,384016682], vocab_size=129280, pad_id=2, compressed_vocab_size=99092),
        mode='verified-existing-literal-bytes', generator_executed=False)
    _require(_digest({k: literal.get(k) for k in expected_literal}) == _digest(expected_literal),
        'native retained literal source/semantics differs')
    for name in ('rope-generation-receipt.json', 'engram-hash-receipt.json'):
        _pin(stage/'literal-inputs'/name, literal['original_receipt_sha256'][name])
    rope = documents['literal-inputs/rope-generation-receipt.json']
    hash_receipt = documents['literal-inputs/engram-hash-receipt.json']
    _require(rope.get('kind') == 'deepseek-v41-compressed-rope-literal' and
        rope.get('positions') == POSITIONS and rope.get('row_bytes') == 256 and
        rope.get('bytes') == _ROPE_BYTES and rope.get('sha256') == _ROPE_SHA256 and
        literal['original_generator_provenance']['rope_receipt'] == rope and
        hash_receipt.get('engram_source_sha256') == _LITERAL_SOURCE_SHA256['inference/engram.py'] and
        hash_receipt.get('tokenizer_json_sha256') == selected.tokenizer_sha256,
        'native original literal receipt bindings differ')
    hc = hash_receipt.get('contract', {})
    _require(all(hc.get('pad_compressed_id' if k == 'pad_id' else k) == v
        for k, v in expected_literal['engram_inputs'].items()
        if k in ('layer_ids', 'max_ngram_size', 'heads', 'compressed_vocab_size', 'pad_id')),
        'native original Engram receipt semantics differ')
    views = {v['view_id']: v for v in resident['views']}
    from .stage import HASH_LITERALS, HASH_RECEIPT_SHA
    _pin(stage/'literal-inputs/engram-hash-receipt.json', HASH_RECEIPT_SHA)
    _require(set(literal['literal_sha256']) == set(HASH_LITERALS) | {'resident.rope.compressed'} and all(name in views and views[name]['sha256'] == digest
        for name, digest in literal['literal_sha256'].items()), 'native resident literal bindings differ')
    rope_view = views['resident.rope.compressed']
    _require(rope_view['sha256'] == _ROPE_SHA256 and rope_view['length'] == _ROPE_BYTES,
        'native resident RoPE literal differs from authenticated identity')
    for view_id, filename in HASH_LITERALS.items():
        artifact = hash_receipt.get('artifacts', {}).get(filename.rsplit('.', 1)[0], {})
        view = views[view_id]
        _require(artifact.get('artifact') == filename and
            artifact.get('bytes') == view['length'] and artifact.get('sha256') == view['sha256'],
            'native resident Engram literal differs from authenticated receipt: ' + filename)
    transform = provenance['transform_contract']
    _require(all(transform.get(k) == v for k, v in literal.items()) and
        transform.get('plan_sha256') == producer['plan_sha256'] and
        transform.get('source_layout_sha256') == selected.normalized_layout_sha256 and
        transform.get('kernel_layout_sha256') == layout.layout_sha256 and
        transform.get('source_audit') == selected.audit.to_dict() and
        transform.get('tokenizer_sha256') == selected.tokenizer_sha256 and
        transform.get('tp_rank') == rank, 'native retained transform joins differ')


def _native_overlay_context(stage, composition):
    path = Path(stage)/'overlay-manifest.json'
    if not path.exists() and not path.is_symlink():
        return None
    pin = _pin(path)
    context = dict(composition_lock=composition.to_dict(), overlay_manifest=_json(path))
    native_composition_context_identity(context)
    _check_pins((pin,))
    return context


def _validate_native_overlay_origin(stage, rank, composition, context):
    """Original stage receipts prove the base, never the transformed output root."""
    from .stage import _native_profile
    profile = _native_profile(composition)
    manifest = context['overlay_manifest']
    content = manifest['ranks'][rank]['content']
    provenance = _json(stage/'stage-provenance.json')
    _require(provenance.get('kind') == 'deepseek-v41-native-stage' and
        provenance.get('tp_rank') == rank and provenance.get('state') == 'incomplete-unbound' and
        provenance.get('model_executed') is False and provenance.get('architecture_profile') == profile.profile_id and
        provenance.get('attention_profile') == profile.attention_profile and
        provenance.get('source_lock_sha256') == composition.source.source_sha256,
        'native original stage identity differs')
    changed = {'model/model.index.json', 'model/plan.json', 'model/resident/index.json', 'mounts.json'}
    root = _json(stage/'model/model.index.json')
    changed.update('model/'+child['relative_path'] for child in root['experts'])
    files = provenance.get('stage_files')
    _require(isinstance(files,dict) and bool(files), 'native original stage files absent')
    for name, digest in files.items():
        _require(name in content and content[name]['sha256'] == digest, 'native original stage manifest pin differs')
        if name not in changed:
            _pin(stage/name, digest)
    for name in ('stage-provenance.json', 'byte-audit.json', 'package-identity.json',
            'source-verification.json', 'literal-provenance.json',
            'literal-inputs/rope-generation-receipt.json', 'literal-inputs/engram-hash-receipt.json'):
        _pin(stage/name, content[name]['sha256'])
    _require(provenance['model_index_sha256'] == content['model/model.index.json']['sha256'] and
        provenance['resident_pack_sha256'] == manifest['ranks'][rank]['resident_pack_sha256'] and
        provenance['expert_pack_sha256'] == _json(stage/'model'/root['experts'][0]['relative_path'])['pack_sha256'],
        'native original stage payload/root joins differ')
    for name, field in (('source-verification.json','source_verification_sha256'),
            ('literal-provenance.json','literal_provenance_sha256'),
            ('package-identity.json','expert_producer_identity_sha256')):
        _require(_pin(stage/name).sha256 == provenance.get(field), 'native original stage retained receipt differs')
    _check_native_stage_namespace(stage)


def _native_overlay_documents(stage, rank, documents, *, composition):
    """Native source authority for converter and installable receipt dispatch."""
    from .stage import _validate_stage_provenance
    stage = Path(stage)
    _check_native_stage_namespace(stage)
    names = ('config.json', 'kernel-layout.json', 'model.safetensors.index.json',
        'package-identity.json', 'source-lock.json', 'source-verification.json', 'literal-provenance.json',
        'literal-inputs/rope-generation-receipt.json', 'literal-inputs/engram-hash-receipt.json',
        'byte-audit.json', 'stage-provenance.json', 'mounts.json')
    pins = tuple(_pin(stage/name) for name in names)
    retained = {name:_json(stage/name) for name in names}
    context = _native_overlay_context(stage, composition)
    if context is None:
        _validate_stage_provenance(stage, rank, composition=composition)
    else:
        _validate_native_overlay_origin(stage, rank, composition, context)
    _native_package_provenance(stage, rank, dict(documents, **retained), composition=composition,
        **({'composition_context':context} if context else {}))
    _check_pins(pins)
    _check_native_stage_namespace(stage)
    return retained


def _native_stage_documents(stage, rank, *, composition):
    """Reusable native admission seam; the base remains composition independent."""
    from .stage import _native_profile, _validate_stage_provenance
    _native_profile(composition)
    context = _native_overlay_context(Path(stage), composition)
    if context is None:
        _validate_stage_provenance(Path(stage), rank, composition=composition)
    else:
        _validate_native_overlay_origin(Path(stage), rank, composition, context)
    stage = Path(stage).expanduser().resolve()
    _check_native_stage_namespace(stage)
    verify_model_package(stage/'model', payload_hashes=False)
    root = _json(stage/'model/model.index.json')
    _require(len(root['experts']) == 1, 'native stage requires one expert pool')
    names = {'model/model.index.json', 'stage-provenance.json', 'config.json', 'kernel-layout.json',
        'model.safetensors.index.json', 'package-identity.json', 'source-verification.json',
        'literal-provenance.json', 'literal-inputs/rope-generation-receipt.json',
        'literal-inputs/engram-hash-receipt.json', 'source-lock.json', 'mounts.json', 'byte-audit.json'}
    names.update('model/'+child['relative_path'] for child in [root['plan'], root['resident'], *root['experts']])
    names.update(name for name in ('overlay-manifest.json','overlay-provenance.json','overlay-verification.json')
        if (stage/name).exists() or (stage/name).is_symlink())
    pins = tuple(_pin(stage/name) for name in names)
    documents = {name: _json(stage/name) for name in names}
    _native_package_provenance(stage, rank, documents, composition=composition, **({'composition_context':context} if context else {}))
    _require(documents['mounts.json'].get('model_index_sha256') == _pin(stage/'model/model.index.json').sha256,
        'native mounts package differs')
    _validate_mounts(documents['mounts.json'], documents)
    _check_pins(pins)
    _check_native_stage_namespace(stage)
    return stage, documents


def prepare_composition_profile(stage, *, composition, rank, resident_states,
        mem_total_bytes, additional_host_reserve_bytes, scheduling) -> dict:
    stage, documents = _native_stage_documents(stage, rank, composition=composition)
    names = tuple(documents) + ('binding.json',)
    pins = tuple(_pin(stage/name) for name in names)
    root_sha = _pin(stage/'model/model.index.json').sha256
    binding = ModelLocalBindingReceipt.from_dict(_json(stage/'binding.json'))
    validate_model_binding(stage/'model', binding, expected_model_index_sha256=root_sha)
    root = documents['model/model.index.json']
    plan = documents['model/plan.json']
    expert = documents['model/' + root['experts'][0]['relative_path']]
    deployment = {name: _pin(stage/name).sha256 for name in names}
    deployment.update(model_index_sha256=root_sha, plan_sha256=_pin(stage/'model/plan.json').sha256,
        resident_pack_sha256=documents['model/resident/index.json']['pack_sha256'],
        expert_pack_sha256=expert['pack_sha256'], tokenizer_sha256=plan['identity']['tokenizer_sha256'])
    result = derive_native_profile(plan=plan, rank=rank, model_index_sha256=root_sha,
        plan_sha256=_pin(stage/'model/plan.json').sha256,
        resident_pack_bytes=root['totals']['resident_pack_bytes'], expert_block_count=len(expert['blocks']),
        activation=_json(stage/'activation.json'), deployment=deployment, resident_states=resident_states,
        mem_total_bytes=mem_total_bytes, source_lock_sha256=composition.source.source_sha256,
        additional_host_reserve_bytes=additional_host_reserve_bytes, scheduling=scheduling,
        **({'composition_context':_native_overlay_context(stage, composition)} if (stage/'overlay-manifest.json').exists() else {}))
    _check_pins(pins)
    _check_native_stage_namespace(stage)
    return result


def validate_composition_profile(stage, profile, *, composition) -> dict:
    validate_native_profile_document(profile)
    stage = Path(stage).expanduser().resolve()
    pins = tuple(_pin(stage/name) for name in ('activation.json', 'memory-budget.json', 'runtime-profile.json'))
    _require(_json(stage/'activation.json') == profile['activation'] and
        _json(stage/'memory-budget.json') == profile['memory_budget'] and
        _json(stage/'runtime-profile.json') == profile,
        'native startup stage allocation/profile differs')
    expected = prepare_composition_profile(stage, composition=composition, rank=profile['rank'],
        resident_states=profile['resident_states'], mem_total_bytes=profile['mem_total_bytes'],
        additional_host_reserve_bytes=profile['additional_host_reserve_bytes'], scheduling=profile['scheduling'])
    _require(_digest(profile) == _digest(expected), 'native startup profile differs from actual admitted stage facts')
    _check_pins(pins)
    _check_native_stage_namespace(stage)
    return profile


def _materialize_mounts(stage, *, check_boundary=None):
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
        if check_boundary is not None: check_boundary()
        if pin.file.size != row['bytes']: raise MirageError('NVFP4 mount byte count differs')
        destination.unlink(missing_ok=True)
        # Hard links alter the source inode's ctime, invalidating its binding,
        # and couple future writes. Independent copies preserve the old package.
        if shutil.disk_usage(stage).free < row['bytes']:
            raise MirageError('NVFP4 immutable candidate lacks disk space for independent payload copy')
        shutil.copyfile(source,destination)
        if check_boundary is not None: check_boundary()
        _pin(destination,row['sha256'])
        if check_boundary is not None: check_boundary()


def _publish_immutable(output, build, *, final_check=None):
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
        if final_check is not None:
            final_check(candidate)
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
    _require(composition is None or composition.recipe.architecture_profile == 'deepseek-v41-flash-nvfp4-sm121a-v1', 'NVFP4 wrapper requires NVFP4 composition')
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
    _require(composition.recipe.architecture_profile == 'deepseek-v41-flash-nvfp4-sm121a-v1', 'NVFP4 wrapper requires NVFP4 composition')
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


def _native_base_completion(stage, rank, profile, composition):
    expected = {'schema_version':1, 'kind':'deepseek-v41-native-stage-completion', 'tp_rank':rank,
        'architecture_profile':composition.recipe.architecture_profile, 'attention_profile':'flash_1017_v1',
        'source_lock_sha256':composition.source.source_sha256,
        'model_index_sha256':_pin(stage/'model/model.index.json').sha256,
        'stage_provenance_sha256':_pin(stage/'stage-provenance.json').sha256,
        'binding_sha256':_pin(stage/'binding.json').sha256, 'model_executed':False}
    expected.update({k:profile[k] for k in ('profile_sha256','activation_sha256','memory_budget_sha256',
        'resident_states','positions','mem_total_bytes','slot_count','stream_slots','slot_bytes')})
    _require(_digest(_json(stage/'publication.json')) == _digest(expected), 'native bound base completion differs')
    return expected


def publish_composition_profiles(stage, patch, *, composition, output, resident_states,
        rank_mem_total_bytes, additional_host_reserve_bytes, scheduling) -> dict:
    """Publish an independent, freshly bound native pair under a selected lock."""
    from .stage import _native_profile
    from mirage.adapters.deepseek_v41_native_promotion import validate_native_scheduling, ADDITIONAL_HOST_RESERVE_BYTES
    _native_profile(composition)
    validate_native_scheduling(scheduling)
    _require(type(resident_states) is int and resident_states == 4 and
        type(additional_host_reserve_bytes) is int and additional_host_reserve_bytes == ADDITIONAL_HOST_RESERVE_BYTES,
        'native publication requires four states and 8GiB reserve')
    _require(rank_mem_total_bytes is not None, 'native publication requires both rank MemTotal observations')
    totals = _rank_mem_totals(None, rank_mem_total_bytes)
    _require((patch is None) == (composition.replacement is None), 'optional patch differs from composition')
    _composition_closure(composition, patch)
    stage = Path(stage).expanduser().resolve()
    output = Path(output).expanduser().absolute()
    _require(not output.resolve().is_relative_to(stage) and not stage.is_relative_to(output.resolve()),
        'native output aliases original input')
    ranks = {rank:stage/f'rank{rank}' for rank in (0,1)}
    base_pins, definitions, mounted_pins = {}, {}, []
    for rank, root in ranks.items():
        _check_native_stage_namespace(root)
        _require(not any((root/name).exists() or (root/name).is_symlink() for name in
            ('composition-lock.json','composition-receipt.json','overlay-manifest.json','overlay-provenance.json','overlay-verification.json')),
            'native publication requires uncomposed official bases')
        # Admission below hashes/validates the actual payloads. Retain path
        # identities across it instead of rehashing the entire base afterward.
        base_pins[rank] = tuple(_InputPin(p.absolute(), LocalFileIdentity.from_stat(p.stat()), '')
            for p in root.rglob('*') if p.is_file())
        profile = _json(root/'runtime-profile.json')
        validate_composition_profile(root, profile, composition=composition)
        _require(profile['rank'] == rank and profile['mem_total_bytes'] == totals[rank] and
            profile['scheduling'] == scheduling and profile['resident_states'] == resident_states and
            profile['additional_host_reserve_bytes'] == additional_host_reserve_bytes,
            'native base profile differs from observed memory/policy')
        _native_base_completion(root, rank, profile, composition)
        verify_model_package(root/'model', payload_hashes=True)
        for row in _normalize_nvfp4_mounts(_json(root/'mounts.json'), root)['mounts']:
            source = Path(row['source'])
            mounted_pins.append(_InputPin(source, LocalFileIdentity.from_stat(source.stat()), row['sha256']))
            _check_native_exclusions(source.parent)
        _check_pins(base_pins[rank])
        _check_native_stage_namespace(root)
    manifest = make_composition_overlay_manifest(ranks, Path(patch), composition=composition) if patch is not None else None
    if manifest is not None:
        definitions = {rank:inspect_composition_overlay(root, Path(patch), manifest, rank, composition=composition)
            for rank,root in ranks.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    required = sum(pin.file.size for pins in base_pins.values() for pin in pins)
    if definitions:
        required += max(d.base_metadata['model/resident/index.json']['pack_bytes'] for d in definitions.values())
    required += sum(row['bytes'] for rank in (0,1) for row in _json(ranks[rank]/'mounts.json')['mounts'])
    _require(shutil.disk_usage(output.parent).free >= required, 'native publication lacks space for independent copies')
    output_pins = []
    def boundary(candidate=None):
        _check_pins(mounted_pins)
        for pin in mounted_pins:
            _check_native_exclusions(pin.path.parent)
        _check_pins(output_pins)
        for rank in (0,1):
            _check_pins(base_pins[rank])
            _check_native_stage_namespace(ranks[rank])
            if candidate is not None:
                _check_native_stage_namespace(candidate/f'rank{rank}')
    def build(candidate):
        profiles = {}
        for rank in (0,1):
            target = candidate/f'rank{rank}'
            boundary()
            if patch is not None:
                convert_native_overlay(definitions[rank], target)
            else:
                shutil.copytree(ranks[rank], target)
                for name in ('binding.json','runtime-profile.json','publication.json'):
                    (target/name).unlink()
                mounts = _normalize_nvfp4_mounts(_json(target/'mounts.json'), ranks[rank])
                (target/'mounts.json').unlink()
                _put(target/'mounts.json', mounts)
            _check_native_stage_namespace(target)
            def copy_boundary():
                boundary()
                _check_native_stage_namespace(target)
            _materialize_mounts(target, check_boundary=copy_boundary)
            boundary()
            root_sha = _pin(target/'model/model.index.json').sha256
            bind_model_package(target/'model', target/'binding.json', expected_model_index_sha256=root_sha)
            profile = prepare_composition_profile(target, composition=composition, rank=rank,
                resident_states=resident_states, mem_total_bytes=totals[rank],
                additional_host_reserve_bytes=additional_host_reserve_bytes, scheduling=scheduling)
            from mirage.resident_build import _write_json_atomic
            _write_json_atomic(target/'activation.json', profile['activation'])
            _write_json_atomic(target/'memory-budget.json', profile['memory_budget'])
            _put(target/'runtime-profile.json', profile)
            write_composition_lock(target/'composition-lock.json', composition)
            validate_composition_profile(target, profile, composition=composition)
            write_composition_receipt(target, rank=rank, composition=composition)
            profiles[str(rank)] = {k:profile[k] for k in ('mem_total_bytes','profile_sha256',
                'activation_sha256','memory_budget_sha256','deployment_sha256')}
            boundary()
        write_composition_lock(candidate/'composition-lock.json', composition)
        receipt = dict(schema_version=1, kind='deepseek-v41-native-paired-publication', selected_rank=0,
            architecture_profile=composition.recipe.architecture_profile, attention_profile='flash_1017_v1',
            source_lock_sha256=composition.source.source_sha256, composition_sha256=composition.composition_sha256,
            resident_states=resident_states, positions=[POSITIONS]*resident_states, ranks=profiles,
            rank_mem_total_bytes={str(i):totals[i] for i in (0,1)}, required_free_disk_bytes=required,
            composition_receipts={str(i):_pin(candidate/f'rank{i}/composition-receipt.json').sha256 for i in (0,1)},
            model_executed=False)
        receipt['deployment_sha256'] = _digest(receipt)
        _put(candidate/'publication.json', receipt)
        # Pair admission below hashes the payloads. Retain ordinary-file
        # identities across verification and fsync without an extra full hash.
        output_pins.extend(_InputPin(p.absolute(), LocalFileIdentity.from_stat(p.stat()), '')
            for p in candidate.rglob('*') if p.is_file())
        verify_composition_publication(candidate, composition=composition)
        boundary(candidate)
        return receipt
    return _publish_immutable(output, build, final_check=boundary)


def verify_composition_publication(stage, *, composition=None) -> dict:
    """Re-admit current native bytes, exact receipts, profiles and pair joins."""
    from .stage import _native_profile
    stage = Path(stage).resolve()
    if composition is None:
        composition = load_composition_lock(stage/'composition-lock.json')
    _native_profile(composition)
    pins = tuple(_pin(stage/name) for name in ('composition-lock.json','publication.json'))
    _require(_json(stage/'composition-lock.json') == composition.to_dict(), 'common composition lock differs')
    receipt = _json(stage/'publication.json')
    unsigned = dict(receipt); claimed = unsigned.pop('deployment_sha256',None)
    _require(set(receipt) == {'schema_version','kind','selected_rank','architecture_profile','attention_profile',
        'source_lock_sha256','composition_sha256','resident_states','positions','ranks','rank_mem_total_bytes',
        'required_free_disk_bytes','composition_receipts','model_executed','deployment_sha256'} and
        type(receipt.get('schema_version')) is int and receipt['schema_version'] == 1 and
        type(receipt.get('selected_rank')) is int and receipt['selected_rank'] == 0 and
        type(receipt.get('required_free_disk_bytes')) is int and receipt['required_free_disk_bytes'] > 0 and
        claimed == _digest(unsigned) and receipt.get('kind') == 'deepseek-v41-native-paired-publication' and
        receipt.get('architecture_profile') == composition.recipe.architecture_profile and
        receipt.get('attention_profile') == 'flash_1017_v1' and
        receipt.get('source_lock_sha256') == composition.source.source_sha256 and
        receipt.get('composition_sha256') == composition.composition_sha256 and
        receipt.get('model_executed') is False and set(receipt.get('ranks',{})) == {'0','1'} and
        set(receipt.get('rank_mem_total_bytes',{})) == {'0','1'} and
        set(receipt.get('composition_receipts',{})) == {'0','1'}, 'native paired publication identity differs')
    pair_pins = tuple(_InputPin(p.absolute(), LocalFileIdentity.from_stat(p.stat()), '')
        for rank in (0,1) for p in (stage/f'rank{rank}').rglob('*') if p.is_file())
    common_identity = manifest = None
    for rank in (0,1):
        target = stage/f'rank{rank}'
        _check_native_stage_namespace(target)
        rank_pins = tuple(_pin(target/name) for name in ('runtime-profile.json','composition-receipt.json','composition-lock.json'))
        identity = _json(target/'model/model.index.json')['identity']
        common = {k:v for k,v in identity.items() if k not in ('graph_sha256','graph_variant')}
        _require(common_identity is None or common_identity == common, 'native paired package identities differ')
        common_identity = common
        if composition.replacement is not None:
            current = _json(target/'overlay-manifest.json')
            _require(manifest is None or manifest == current, 'native paired overlay manifests differ')
            manifest = current
        verify_composition_receipt(target, rank=rank, composition=composition)
        _require(receipt['composition_receipts'][str(rank)] == _pin(target/'composition-receipt.json').sha256,
            'native pair rank receipt differs')
        profile = _json(target/'runtime-profile.json')
        validate_composition_profile(target, profile, composition=composition)
        expected = {k:profile[k] for k in ('mem_total_bytes','profile_sha256','activation_sha256',
            'memory_budget_sha256','deployment_sha256')}
        _require(profile['rank'] == rank and receipt['ranks'][str(rank)] == expected and
            receipt['resident_states'] == profile['resident_states'] and receipt['positions'] == profile['positions'] and
            receipt['rank_mem_total_bytes'][str(rank)] == profile['mem_total_bytes'], 'native pair profile joins differ')
        _check_pins(rank_pins)
        _check_native_stage_namespace(target)
    _check_pins(pins)
    _check_pins(pair_pins)
    for rank in (0,1):
        _check_native_stage_namespace(stage/f'rank{rank}')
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
