"""Portable native 1017 candidate policy and pure runtime-profile arithmetic."""
from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import json
import re

from mirage.errors import MirageError
from mirage.model_package import validate_model_plan
from mirage.rule_h import OS_FLOOR_BYTES, derive_rule_h
from .deepseek_v41_plan import deepseek_v41_graph_sha256, deepseek_v41_provider_contract
from .deepseek_v41_budget import deepseek_v41_memory_budget, deepseek_v41_prefill_workspace_bytes
from .deepseek_v41_composition_profile import (
    NATIVE_1017_PROFILE, NATIVE_MODEL_ID, NATIVE_REVISION, NATIVE_LAYOUT_SHA256, NATIVE_CONFIG_SHA256,
)

POSITIONS = 1_048_576
ADDITIONAL_HOST_RESERVE_BYTES = 8 * 1024**3
PROFILE_FILENAME = 'runtime-profile.json'
PROFILE_KIND = 'deepseek-v41-native-runtime-profile'
COMPLETION_KIND = 'deepseek-v41-native-stage-completion'
COMPOSITION_RECEIPT_KIND = 'mirage.v41-composition-receipt'
LOCAL_BUILD_KIND = 'mirage.v41.native.local-build'
LOCAL_BUILD_DOMAIN = 'mirage.v41.native.local-build.v1'
ARTIFACT_BUNDLE_DOMAIN = 'mirage.v41.native.artifact-bundle.v1'
PAIR_RELEASE_KIND = 'mirage.v41.native.pair-release'
PAIR_RELEASE_DOMAIN = 'mirage.v41.native.ordered-pair-release.v1'


@dataclass(frozen=True)
class _NativeGeometry:
    # Pure policy facts, not an artifact-verification receipt. Runtime admission
    # independently verifies the registered layout and joins these exact facts.
    kernel_id: str = 'deepseek_v41.fp4_routed_expert.v1'
    quantization_id: str = 'fp4-e2m1-ue8m0-group32-v1'
    target_sm: str = 'sm_121'
    code_arch: str = 'sm_121a'
    block_bytes: int = 18800640
    workspace_bytes_per_token: int = 52480
    layer_blocks: int = 192
    layout_sha256: str = NATIVE_LAYOUT_SHA256


_NATIVE_GEOMETRY = _NativeGeometry()


def _digest(value):
    try:
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
            allow_nan=False).encode()).hexdigest()
    except (TypeError, ValueError) as exc:
        raise MirageError('native runtime profile must be finite JSON') from exc


def native_scheduling(*, prefill_overlap: bool) -> dict:
    if type(prefill_overlap) is not bool:
        raise MirageError('native prefill_overlap requires an explicit boolean')
    return {'joint_decode': 0, 'speculation': False, 'lookahead': False,
        'prefill_overlap': prefill_overlap, 'prefill_mode': 'fixed', 'quantum': 16384,
        'duty_percent': 75, 'paired_gathered_quant': False}


def validate_native_scheduling(value: dict) -> dict:
    if not isinstance(value, dict):
        raise MirageError('native scheduling must be an object')
    expected = native_scheduling(prefill_overlap=value.get('prefill_overlap'))
    if set(value) != set(expected) or any(type(value[k]) is not type(v) or value[k] != v
                                         for k, v in expected.items()):
        raise MirageError('native scheduling differs from candidate policy')
    return dict(value)


def native_composition_files(*, patched: bool) -> tuple[str, ...]:
    if type(patched) is not bool:
        raise MirageError('native patched requires a boolean')
    names = ('activation.json', 'binding.json', 'config.json', 'kernel-layout.json',
        'memory-budget.json', 'model.safetensors.index.json', 'model/model.index.json',
        'mounts.json', PROFILE_FILENAME, 'package-identity.json', 'source-lock.json',
        'source-verification.json', 'literal-provenance.json',
        'literal-inputs/rope-generation-receipt.json', 'literal-inputs/engram-hash-receipt.json',
        'byte-audit.json', 'stage-provenance.json')
    return names + (('overlay-manifest.json', 'overlay-provenance.json', 'overlay-verification.json')
                    if patched else ())


def _validate_activation(act, layout):
    """The candidate uses the existing neutral activation shape, with fixed policy."""
    expected = {'schema_version': 1, 'runtime_abi': 'mirage-model-runtime-v1',
        'target': act['target'], 'model_package_dir': 'model', 'binding_receipt': 'binding.json',
        'model_index_sha256': act['model_index_sha256'],
        'limits': {'sessions': 1, 'positions': POSITIONS,
            'cuda_uma_ceiling_bytes': act['limits']['cuda_uma_ceiling_bytes']},
        'expert_pools': [{'pool_id': 'text-routed', 'kernel_id': layout.kernel_id,
            'quantization_id': layout.quantization_id, 'slots': act['expert_pools'][0]['slots'],
            'stream_slots': act['expert_pools'][0]['stream_slots'], 'demand_slots': 1, 'prewarm_blocks': 0}],
        'io': {'mode': 'io-uring-direct', 'queue_depth': act['io']['queue_depth'],
            'register_files': True, 'register_buffers': 'disabled'},
        'integrity': {'activation': 'verified-model-binding', 'fault': 'retained-fd'}}
    if _digest(act) != _digest(expected):
        raise MirageError('native activation schema/policy differs')


def derive_native_profile(*, plan, rank, model_index_sha256, plan_sha256,
        resident_pack_bytes, expert_block_count, activation, deployment, resident_states,
        mem_total_bytes, source_lock_sha256, scheduling, additional_host_reserve_bytes) -> dict:
    """Derive from admitted factual inputs without reading a model or source tree."""
    layout = _NATIVE_GEOMETRY
    scheduling = validate_native_scheduling(scheduling)
    if type(rank) is not int or rank not in (0, 1):
        raise MirageError('native rank must be 0 or 1')
    if type(resident_states) is not int or resident_states != 4:
        raise MirageError('native candidate requires four resident states')
    if type(additional_host_reserve_bytes) is not int or additional_host_reserve_bytes != ADDITIONAL_HOST_RESERVE_BYTES:
        raise MirageError('native candidate requires exactly 8GiB additional host reserve')
    if not isinstance(source_lock_sha256, str) or re.fullmatch('[0-9a-f]{64}', source_lock_sha256) is None:
        raise MirageError('native source-lock identity must be a SHA256')
    if (type(resident_pack_bytes) is not int or resident_pack_bytes != 6473715712 or
            type(expert_block_count) is not int or expert_block_count != 7680):
        raise MirageError('native profile resident/expert geometry differs')
    admitted = validate_model_plan(plan)
    if admitted.max_positions != POSITIONS or admitted.max_sessions != 1:
        raise MirageError('native profile requires one lane with full 1048576-position banks')
    identity = plan['identity']
    if (identity['model_id'] != NATIVE_MODEL_ID or identity['revision'] != NATIVE_REVISION or
            identity['target_sm'] != layout.target_sm or identity['graph_variant'] !=
            f'deepseek-v41-flash-1017-text-decode-tp2-rank{rank}'):
        raise MirageError('native profile rank/graph/source identity differs')
    routed = [node for node in plan['nodes'] if node['node_kind'] == 'routed-expert']
    if len(routed) != 40 or any(node['kernel_id'] != layout.kernel_id or
            node['workspace_bytes'] != layout.workspace_bytes_per_token for node in routed):
        raise MirageError('native routed node scratch/kernel differs from layout')
    if identity['graph_sha256'] != deepseek_v41_graph_sha256(plan,
            config_canonical_sha256=NATIVE_CONFIG_SHA256,
            provider_contract=deepseek_v41_provider_contract(rank, attention_profile='flash_1017_v1')):
        raise MirageError('native profile graph digest differs')
    domains = plan['routed_domains']
    if (len(domains) != 40 or {d['layer_id'] for d in domains} != set(range(40)) or
            any(d['expert_count'] != 384 or d['owned_expert_start'] != rank*192 or
                d['owned_expert_count'] != 192 or d['expert_kernel_id'] != layout.kernel_id or
                d['quantization_id'] != layout.quantization_id for d in domains)):
        raise MirageError('native profile expert ownership geometry differs')
    if (_digest(activation.get('target')) != _digest(plan['identity']) or
            activation.get('model_index_sha256') != model_index_sha256 or
            len(activation.get('expert_pools', [])) != 1):
        raise MirageError('native activation target/package joins differ')
    pool = activation['expert_pools'][0]
    if pool.get('kernel_id') != layout.kernel_id or pool.get('quantization_id') != layout.quantization_id:
        raise MirageError('native activation pool kernel/quantization differs')
    prefill = deepseek_v41_prefill_workspace_bytes()
    budget = deepseek_v41_memory_budget(plan, tp_rank=rank,
        model_index_sha256=model_index_sha256, plan_sha256=plan_sha256,
        resident_pack_bytes=resident_pack_bytes, expert_block_count=expert_block_count,
        slot_bytes=layout.block_bytes, resident_states=resident_states, side_slots=0,
        prefill_workspace=prefill, layer_blocks=layout.layer_blocks)
    budget['external_baseline_bytes'] += additional_host_reserve_bytes
    rule = derive_rule_h(budget, mem_total_bytes=mem_total_bytes)
    act = copy.deepcopy(activation)
    act['expert_pools'][0].update(slots=rule['expert_slots'], stream_slots=rule['stream_slots'])
    act['io']['queue_depth'] = rule['expert_slots'] + rule['stream_slots']
    if act['io']['queue_depth'] > 32768:
        raise MirageError('native arena demand wave exceeds the io_uring queue limit')
    act['limits'].update(positions=POSITIONS, sessions=1,
        cuda_uma_ceiling_bytes=rule['cuda_uma_ceiling_bytes'])
    _validate_activation(act, layout)
    terms = {term['name']: term['bytes'] for term in budget['terms']}
    scratch = {'prefill': prefill, 'projection_workspace_bytes': layout.workspace_bytes_per_token,
        'projection_workspace_shared': True, 'history_bank_bytes': terms['runtime_state_bank'],
        'history_alignment_bytes': terms['runtime_state_bank_alignment'],
        'checkpoints_bytes': terms['checkpoints'],
        'expert_store_scratch_bytes': terms['expert_store_scratch'],
        'streaming_ring_bytes': rule['stream_slots'] * layout.block_bytes,
        'plan_maximum_node_workspace_bytes': admitted.maximum_workspace_bytes,
        'node_workspace_copies': 2, 'native_metadata_reserve_bytes': 16*1024**2}
    profile = {'schema_version': 1, 'kind': PROFILE_KIND, 'rank': rank,
        'architecture_profile': NATIVE_1017_PROFILE, 'attention_profile': 'flash_1017_v1',
        'source_lock_sha256': source_lock_sha256, 'resident_states': 4,
        'positions': [POSITIONS]*4, 'active_limit': 4, 'mem_total_bytes': mem_total_bytes,
        'additional_host_reserve_bytes': additional_host_reserve_bytes,
        'kernel_id': layout.kernel_id, 'quantization_id': layout.quantization_id,
        'kernel_layout_sha256': layout.layout_sha256, 'target_sm': layout.target_sm,
        'code_arch': layout.code_arch, 'kernel_plugin_abi': 1,
        'slot_bytes': layout.block_bytes, 'slot_count': rule['expert_slots'],
        'stream_slots': rule['stream_slots'], 'protected_floor_bytes': OS_FLOOR_BYTES,
        'headroom_bytes': OS_FLOOR_BYTES + rule['headroom_bytes'],
        'scratch': scratch, 'memory_budget': budget, 'rule_h': rule,
        'memory_budget_sha256': _digest(budget), 'activation': act,
        'activation_sha256': _digest(act), 'deployment': copy.deepcopy(deployment),
        'scheduling': scheduling,
        # Retain the non-allocation inputs so portable document validation can
        # reconstruct every budget term instead of trusting a signed subtotal.
        'derivation_inputs': {'plan': copy.deepcopy(plan), 'resident_pack_bytes': resident_pack_bytes,
            'expert_block_count': expert_block_count}}
    profile['deployment_sha256'] = _digest({'source': profile['deployment'],
        'activation_sha256': profile['activation_sha256'], 'memory_budget_sha256': profile['memory_budget_sha256'],
        'architecture_profile': NATIVE_1017_PROFILE, 'source_lock_sha256': source_lock_sha256,
        'kernel_layout_sha256': layout.layout_sha256, 'rank': rank,
        'positions': profile['positions'], 'scratch': scratch, 'scheduling': scheduling})
    profile['profile_sha256'] = _digest(profile)
    return profile


def validate_native_profile_document(profile: dict) -> dict:
    """Reconstruct the entire document, including the full Rule H ledger."""
    try:
        facts = profile['derivation_inputs']
        if type(facts) is not dict or set(facts) != {'plan', 'resident_pack_bytes', 'expert_block_count'}:
            raise MirageError('native derivation input fields differ')
        expected = derive_native_profile(plan=facts['plan'], rank=profile['rank'],
            model_index_sha256=profile['memory_budget']['model_index_sha256'],
            plan_sha256=profile['memory_budget']['plan_sha256'],
            resident_pack_bytes=facts['resident_pack_bytes'], expert_block_count=facts['expert_block_count'],
            activation=profile['activation'], deployment=profile['deployment'],
            resident_states=profile['resident_states'], mem_total_bytes=profile['mem_total_bytes'],
            source_lock_sha256=profile['source_lock_sha256'], scheduling=profile['scheduling'],
            additional_host_reserve_bytes=profile['additional_host_reserve_bytes'])
        if _digest(profile) != _digest(expected):
            raise MirageError('native runtime profile differs from full budget/activation derivation')
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise MirageError('native runtime profile is malformed') from exc
    return profile
