"""Pure metadata-only TP2×PP2 ledgers; no model payload admission authority."""
from __future__ import annotations

import copy
from dataclasses import asdict
import re

from mirage.errors import MirageError
from mirage.model_package import validate_model_plan
from mirage.rule_h import OS_FLOOR_BYTES, budget_term, derive_rule_h
from .deepseek_v41_budget import deepseek_v41_memory_budget, deepseek_v41_prefill_workspace_bytes
from .deepseek_v41_composition_profile import NATIVE_1017_PROFILE, NATIVE_CONFIG_SHA256, NATIVE_LAYOUT_SHA256
from .deepseek_v41_native_promotion import (
    ADDITIONAL_HOST_RESERVE_BYTES, POSITIONS, _NATIVE_GEOMETRY, _digest,
    _validate_activation, native_scheduling,
)
from .deepseek_v41_pipeline import (
    StageSpec, PIPELINE_EXECUTION_PROFILE, _validate_stage_spec, stage_provider_contract,
)
from .deepseek_v41_plan import deepseek_v41_graph_sha256

PROFILE_KIND = 'deepseek-v41-native-pipeline-stage-profile'
BOUNDARY_ROW_BYTES = 40976
BOUNDARY_MAX_ROWS = 256
PIPELINE_DESCRIPTOR_BYTES = 96
EXPERT_TRANSPORT_HEADER_BYTES = 168
BOUNDARY_STAGING_BYTES = ((BOUNDARY_ROW_BYTES * BOUNDARY_MAX_ROWS +
    PIPELINE_DESCRIPTOR_BYTES + EXPERT_TRANSPORT_HEADER_BYTES + 255) // 256 * 256)
# Optional profile field: preload every owned Expert Block when Rule H gives
# the cache all 3840 slots (the Arena is already pinned, so it costs no memory);
# otherwise keep bounded on-demand caching. Absent: on-demand (prewarm 0).
EXPERT_PREWARM_ADAPTIVE_FULL = 'adaptive-full-v1'


def _require(ok, reason):
    if not ok:
        raise MirageError(reason)


def _uint(value, name):
    _require(type(value) is int and 0 <= value < 2**64, 'pipeline unsigned integer required: '+name)
    return value


def _sha(value):
    _require(type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None,
             'pipeline SHA256 required')
    return value


def validate_pipeline_scheduling(value: dict) -> dict:
    """Closed pipeline candidates; legacy pair scheduling remains unchanged."""
    _require(type(value) is dict, 'pipeline scheduling must be an object')
    quantum, duty = value.get('quantum'), value.get('duty_percent')
    _require(type(quantum) is int and type(duty) is int and
             (quantum, duty) in ((16384, 75), (32768, 100)),
             'pipeline scheduling differs from fixed candidate policies')
    expected = native_scheduling(prefill_overlap=value.get('prefill_overlap'))
    expected.update(quantum=quantum, duty_percent=duty)
    _require(set(value) == set(expected) and all(type(value[k]) is type(v) and value[k] == v
             for k, v in expected.items()), 'pipeline scheduling differs from fixed candidate policies')
    return dict(value)


def _transport(deployment, transport_bytes):
    _require(type(deployment) is dict and set(deployment) == {'transport_links', 'transport_allocations'},
             'pipeline deployment fields differ')
    links = deployment['transport_links']
    _require(type(links) is dict and set(links) == {'tp', 'pipeline'}, 'pipeline transport links differ')
    for link in links.values():
        _require(type(link) is dict and link.get('transport') in ('tcp', 'rdma'), 'pipeline transport differs')
        fields = {'local_address', 'peer_address', 'port', 'transport'}
        if link['transport'] == 'rdma':
            fields |= {'hca', 'gid_index'}
        _require(set(link) == fields and all(type(link[k]) is str and 0 < len(link[k]) <= 256
            for k in fields - {'port', 'gid_index'}) and type(link['port']) is int and
            0 < link['port'] <= 65535, 'pipeline transport record differs')
        if 'gid_index' in link:
            _uint(link['gid_index'], 'gid_index')
    allocations = deployment['transport_allocations']
    _require(type(allocations) is dict and set(allocations) == {'boundary_staging_bytes', 'registered_bytes'},
             'pipeline transport allocations differ')
    staging = _uint(allocations['boundary_staging_bytes'], 'boundary_staging_bytes')
    registered = _uint(allocations['registered_bytes'], 'registered_bytes')
    _require(staging == BOUNDARY_STAGING_BYTES and _uint(transport_bytes, 'transport_bytes') == staging + registered,
             'pipeline transport allocation total/bounded staging differs')
    _require(not any(link['transport'] == 'rdma' for link in links.values()) or registered > 0,
             'RDMA requires declared registered transport buffers')
    return allocations


def _subset(plan, spec, receipt, resident_pack_bytes):
    _require(type(receipt) is dict and set(receipt) == {'schema_version', 'kind', 'execution_profile',
        'stage_spec', 'kernel_layout_sha256', 'historical_parent', 'extents', 'destination', 'payload_validation'},
        'pipeline subset receipt fields differ')
    _require(type(receipt['schema_version']) is int and receipt['schema_version'] == 1 and
        receipt['kind'] == 'mirage.v41.pipeline-subset-receipt' and
        receipt['execution_profile'] == PIPELINE_EXECUTION_PROFILE and _digest(receipt['stage_spec']) == _digest(asdict(spec)) and
        receipt['kernel_layout_sha256'] == NATIVE_LAYOUT_SHA256 and
        receipt['payload_validation'] == 'inherited-hash-copy-and-new-destination-pass', 'pipeline subset identity differs')
    history = receipt['historical_parent']
    _require(type(history) is dict and set(history) == {'acceptance', 'documents', 'historical_document_pins',
        'composition_sha256', 'source_lock_sha256', 'overlay_manifest_sha256', 'runtime_binding'} and
        history['runtime_binding'] == 'historical-only-not-admitted', 'pipeline historical parent fields differ')
    for key in ('composition_sha256', 'source_lock_sha256', 'overlay_manifest_sha256'):
        _sha(history[key])
    destination = receipt['destination']
    _require(type(destination) is dict and set(destination) == {'documents', 'payloads'}, 'pipeline destination fields differ')
    for pins in (destination['documents'], destination['payloads'], history['documents'], history['historical_document_pins']):
        _require(type(pins) is dict, 'pipeline pins require object')
        for pin in pins.values():
            _require(type(pin) is dict and set(pin) == {'bytes', 'sha256'}, 'pipeline pin fields differ')
            _uint(pin['bytes'], 'pin bytes'); _sha(pin['sha256'])
    _require(type(history['acceptance']) is dict and set(history['acceptance']) == {'bytes', 'sha256'}, 'pipeline acceptance pin differs')
    _uint(history['acceptance']['bytes'], 'acceptance bytes'); _sha(history['acceptance']['sha256'])
    resident_path = 'model/resident/resident.pack'
    expert_path = f'model/experts/rank{spec.tp_rank}/experts.pack'
    payloads = destination['payloads']
    _require(resident_path in payloads and expert_path in payloads and
        payloads[resident_path]['bytes'] == _uint(resident_pack_bytes, 'resident_pack_bytes') and
        payloads[expert_path]['bytes'] == 3840 * _NATIVE_GEOMETRY.block_bytes, 'pipeline selected pack sizes differ')
    extents = receipt['extents']
    _require(type(extents) is list, 'pipeline subset extents require array')
    views = {v['view_id']: v for v in plan['resident_operands']}
    seen_views, seen_experts, cursors = set(), set(), {}
    for e in extents:
        common = {'kind','parent_path','parent_offset','destination_path','destination_offset','length','sha256'}
        extra = {'resident': {'view_id'}, 'expert': {'layer_id','expert_id'}, 'artifact': {'artifact_id'}}
        _require(type(e) is dict and e.get('kind') in extra and set(e) == common | extra[e['kind']],
                 'pipeline extent fields differ')
        _sha(e['sha256'])
        length = _uint(e['length'], 'extent length')
        _require(length > 0, 'pipeline extent cannot be empty')
        _uint(e['parent_offset'], 'parent offset'); _uint(e['destination_offset'], 'destination offset')
        path = e['destination_path']
        _require(type(path) is str and path == e['parent_path'] and path in payloads and
            e['destination_offset'] == cursors.get(path, 0), 'pipeline extent path/order differs')
        if e['kind'] == 'resident':
            name = e['view_id']
            _require(path == resident_path and name in views and name not in seen_views and
                length == views[name]['bytes'] and e['parent_offset'] % 4096 == 0, 'pipeline resident extent differs')
            seen_views.add(name)
            cursors[path] = (e['destination_offset'] + length + 4095)//4096*4096
        elif e['kind'] == 'expert':
            coordinate = (_uint(e['layer_id'], 'layer'), _uint(e['expert_id'], 'expert'))
            _require(path == expert_path and coordinate == (spec.layer_begin + len(seen_experts)//192,
                spec.tp_rank*192 + len(seen_experts)%192) and coordinate not in seen_experts and
                length == _NATIVE_GEOMETRY.block_bytes and e['parent_offset'] % 4096 == 0,
                'pipeline expert coordinate/block differs')
            seen_experts.add(coordinate); cursors[path] = e['destination_offset'] + length
        else:
            _require(spec.stage == spec.tp_rank == 0 and e['destination_offset'] == e['parent_offset'] == 0,
                     'pipeline artifact ownership differs')
            cursors[path] = length
    _require(seen_views == set(views) and len(seen_experts) == 3840 and
        cursors == {p: pin['bytes'] for p, pin in payloads.items()}, 'pipeline extent coverage differs')
    return history, destination


def derive_pipeline_stage_profile(*, plan: dict, spec: StageSpec, subset_receipt: dict,
        resident_pack_bytes: int, activation: dict, deployment: dict,
        mem_total_bytes: int, transport_bytes: int, scheduling: dict,
        expert_prewarm: str | None = None) -> dict:
    """Reconstruct stage geometry and allocation ledger without touching files."""
    try:
        _require(expert_prewarm in (None, EXPERT_PREWARM_ADAPTIVE_FULL), 'pipeline expert prewarm policy differs')
        _validate_stage_spec(spec)
        admitted = validate_model_plan(plan)
        _require(all(plan['identity'].get(k) == v for k, v in {
            'target_sm': 'sm_121', 'kernel_plugin_abi': 1, 'compute_dtype': 'bf16',
            'accumulation_dtype': 'fp32', 'router_scoring_dtype': 'fp32',
            'checkpoint_storage_dtype': 'fp8-fp4-mixed'}.items()), 'pipeline native arithmetic identity differs')
        _require(plan['schema_version'] == 2 and admitted.max_positions == POSITIONS and admitted.max_sessions == 1,
                 'pipeline requires schema2 one lane and full 1M banks')
        _require(plan['identity']['graph_variant'] == f'deepseek-v41-flash-1017-text-decode-tp2-pp2-stage{spec.stage}-rank{spec.tp_rank}' and
            plan['identity']['graph_sha256'] == deepseek_v41_graph_sha256(plan,
                config_canonical_sha256=NATIVE_CONFIG_SHA256, provider_contract=stage_provider_contract(spec)),
                'pipeline stage graph/provider identity differs')
        domains = plan['routed_domains']
        _require([d['layer_id'] for d in domains] == list(range(spec.layer_begin, spec.layer_end)) and
            all(d['expert_count'] == 384 and d['expert_id_start'] == 0 and d['top_k'] == 6 and
                d['owned_expert_start'] == 192*spec.tp_rank and d['owned_expert_count'] == 192 and
                d['expert_kernel_id'] == _NATIVE_GEOMETRY.kernel_id and d['expert_kernel_plugin_abi'] == 1 and
                d['quantization_id'] == _NATIVE_GEOMETRY.quantization_id for d in domains), 'pipeline domains differ')
        routed = [n for n in plan['nodes'] if n['node_kind'] == 'routed-expert']
        _require(len(routed) == 20 and all(n['kernel_id'] == _NATIVE_GEOMETRY.kernel_id and
            n['workspace_bytes'] == 52480 for n in routed), 'pipeline routed node arithmetic differs')
        history, destination = _subset(plan, spec, subset_receipt, resident_pack_bytes)
        allocations = _transport(deployment, transport_bytes)
        scheduling = validate_pipeline_scheduling(scheduling)
        _require(activation.get('target') == plan['identity'] and
            activation.get('model_index_sha256') == destination['documents']['model/model.index.json']['sha256'],
            'pipeline activation package/identity differs')
        prefill = deepseek_v41_prefill_workspace_bytes()
        budget = deepseek_v41_memory_budget(plan, tp_rank=spec.tp_rank,
            model_index_sha256=destination['documents']['model/model.index.json']['sha256'],
            plan_sha256=destination['documents']['model/plan.json']['sha256'], resident_pack_bytes=resident_pack_bytes,
            expert_block_count=3840, slot_bytes=_NATIVE_GEOMETRY.block_bytes, resident_states=4,
            side_slots=0, prefill_workspace=prefill, layer_blocks=192)
        # Rule H maximum counts physical arena slots, unlike logical expert count.
        budget['maximum_slots'] = 3840 + 192
        budget['external_baseline_bytes'] = (3_000_000_000 if spec.stage == spec.tp_rank == 0 else 2_000_000_000) + ADDITIONAL_HOST_RESERVE_BYTES
        for term in budget['terms']:
            if term['name'] == 'engram_row_cache' and spec.stage == 1:
                term.update(bytes=0, note='no Engram row service in pipeline stage 1')
        budget['terms'] += [budget_term('pipeline_boundary_staging', allocations['boundary_staging_bytes'],
            source='declared', loader_ledger=False), budget_term('pipeline_registered_transport',
            allocations['registered_bytes'], source='declared', loader_ledger=False)]
        rule = derive_rule_h(budget, mem_total_bytes=mem_total_bytes)
        act = copy.deepcopy(activation)
        full = rule['expert_slots'] == 3840
        if expert_prewarm is not None:
            act['expert_pools'][0]['prewarm_blocks'] = 0  # derived below
        act['expert_pools'][0].update(slots=rule['expert_slots'], stream_slots=192)
        act['io']['queue_depth'] = rule['expert_slots']+192
        act['limits'].update(positions=POSITIONS, sessions=1, cuda_uma_ceiling_bytes=rule['cuda_uma_ceiling_bytes'])
        _require(all(type(act.get(k)) is str and bool(act[k]) for k in
            ('model_package_dir', 'binding_receipt')), 'pipeline activation paths differ')
        neutral = copy.deepcopy(act)
        neutral.update(model_package_dir='model', binding_receipt='binding.json')
        _validate_activation(neutral, _NATIVE_GEOMETRY)
        if expert_prewarm is not None and full:
            act['expert_pools'][0]['prewarm_blocks'] = 3840
        result = dict(schema_version=1, kind=PROFILE_KIND, architecture_profile=NATIVE_1017_PROFILE,
            execution_profile=PIPELINE_EXECUTION_PROFILE, attention_profile='flash_1017_v1',
            stage_spec=asdict(spec), global_rank=2*spec.stage+spec.tp_rank,
            composition_sha256=history['composition_sha256'], source_lock_sha256=history['source_lock_sha256'],
            overlay_manifest_sha256=history['overlay_manifest_sha256'], kernel_layout_sha256=NATIVE_LAYOUT_SHA256,
            resident_states=4, positions=[POSITIONS]*4, active_compute_lanes=1,
            mem_total_bytes=mem_total_bytes, additional_host_reserve_bytes=ADDITIONAL_HOST_RESERVE_BYTES,
            expert_block_count=3840, slot_bytes=_NATIVE_GEOMETRY.block_bytes, slot_count=rule['expert_slots'],
            stream_slots=192, full_expert_residency=full,
            memory_budget=budget, rule_h=rule, memory_budget_sha256=_digest(budget), activation=act,
            activation_sha256=_digest(act), deployment=copy.deepcopy(deployment), scheduling=scheduling,
            derivation_inputs=dict(plan=copy.deepcopy(plan), subset_receipt=copy.deepcopy(subset_receipt),
                resident_pack_bytes=resident_pack_bytes, transport_bytes=transport_bytes))
        if expert_prewarm is not None:
            result['expert_prewarm'] = expert_prewarm
        result['profile_sha256'] = _digest(result)
        return result
    except MirageError:
        raise
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        raise MirageError('pipeline profile input is malformed') from exc


def validate_pipeline_stage_profile(profile: dict) -> dict:
    """Rebuild all terms; a recomputed outer digest grants no metadata authority."""
    try:
        facts = profile['derivation_inputs']
        _require(type(facts) is dict and set(facts) == {'plan','subset_receipt','resident_pack_bytes','transport_bytes'},
                 'pipeline derivation input fields differ')
        expected = derive_pipeline_stage_profile(**facts, spec=StageSpec(**profile['stage_spec']),
            activation=profile['activation'], deployment=profile['deployment'], mem_total_bytes=profile['mem_total_bytes'],
            scheduling=profile['scheduling'], expert_prewarm=profile.get('expert_prewarm'))
        _require(_digest(profile) == _digest(expected), 'pipeline profile differs from complete derivation')
    except MirageError:
        raise
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise MirageError('pipeline profile is malformed') from exc
    return profile
