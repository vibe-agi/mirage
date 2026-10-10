from __future__ import annotations

import copy
import hashlib
import json
import os
import struct
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from test_model_package import _build_package, _write_activation, _write_json
from mirage.adapters import deepseek_v41_native_overlay as overlay
from mirage.errors import MirageError
from mirage.model_binding import bind_model_package
from mirage.resident_build import _canonical_sha256
from mirage.rule_h import MEMORY_BUDGET_KIND_V1, OS_FLOOR_BYTES, budget_term


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def synthetic_patch(path, *, layers=(10,), shapes=((2, 6), (1, 4)), mutate=None):
    header, values, payload = {}, {}, bytearray()
    # Deliberately put scale first, unlike the Plan order.
    for layer in layers:
        for kind, dtype, shape in (('scale', 'F8_E8M0', shapes[1]), ('weight', 'F8_E4M3', shapes[0])):
            name = f'layers.{layer}.attn.wo_b.{kind}'
            value = bytes((n + layer + len(payload)) % 256 for n in range(shape[0] * shape[1]))
            begin = len(payload)
            payload.extend(value)
            header[name] = {'dtype': dtype, 'shape': list(shape), 'data_offsets': [begin, len(payload)]}
            values[name] = value
    if mutate:
        mutate(header)
    raw = json.dumps(header, separators=(',', ':')).encode()
    path.write_bytes(struct.pack('<Q', len(raw)) + raw + payload)
    return header, values


def stage_fixture(stage, rank, *, aligned_embedding=False, aligned_scale=False):
    stage.mkdir()
    package = stage / 'model'
    built = _build_package(package)
    identity = dict(built['plan']['identity'], model_id=overlay.BASE_MODEL,
                    revision=overlay.BASE_REVISION, graph_variant=f'fixture-tp2-rank{rank}',
                    graph_sha256=str(rank + 1) * 64)
    plan, resident, root, expert = (built[name] for name in ('plan', 'resident', 'model', 'expert'))
    for document in (plan, resident, root):
        document['identity'] = identity
    expert.update({key: identity[key] for key in ('model_id', 'revision', 'source_layout_sha256')})
    expert['kernel_id'] = 'deepseek_v41.fp4_routed_expert.v1'
    expert['quantization_id'] = 'fp4-e2m1-ue8m0-group32-v1'
    for domain in plan['routed_domains']:
        domain.update(expert_kernel_id=expert['kernel_id'], quantization_id=expert['quantization_id'],
                      owned_expert_start=0, owned_expert_count=2)
    for node in plan['nodes']:
        if node['node_kind'] == 'routed-expert':
            node['kernel_id'] = expert['kernel_id']
    names = ['resident.embedding', f'resident.layers.10.attn.wo_b.weight.rank{rank}',
             'resident.router', f'resident.layers.10.attn.wo_b.scale.rank{rank}']
    replacements = dict(zip((o['view_id'] for o in plan['resident_operands']), names))
    dimensions = [('bf16', 2, [2], [1], 4), ('fp8_e4m3', 1, [2, 3], [3, 1], 6),
                  ('bf16', 2, [2], [1], 4), ('uint8', 1, [1, 2], [2, 1], 2)]
    values = [b'EMBD', b'old' * 2, b'ROUT', b'OS']
    if aligned_embedding:
        dimensions[0] = ('bf16', 2, [2048], [1], 4096)
        values[0] = b'EMBD' * 1024
    if aligned_scale:
        dimensions[-1] = ('uint8', 1, [1, 4096], [4096, 1], 4096)
        values[-1] = b'OS' * 2048
    pack, views = bytearray(), []
    for name, (dtype, width, shape, strides, length), value in zip(names, dimensions, values):
        offset = len(pack)
        pack.extend(value)
        pack.extend(bytes((-len(pack)) % 4096))
        sources = [{'name': name, 'shard': 'official.bin', 'offset': offset, 'length': length, 'sha256': sha(value)}]
        views.append({'view_id': name, 'offset': offset, 'length': length, 'dtype': dtype,
                      'element_bytes': width, 'shape': shape, 'element_strides': strides, 'alignment': 4096,
                      'sha256': sha(value), 'sources': sources, 'source_set_sha256': _canonical_sha256(sources)})
    for operand, view in zip(plan['resident_operands'], views):
        operand.update({key: view[key] for key in ('view_id', 'dtype', 'element_bytes', 'shape', 'element_strides')}, bytes=view['length'])
    for node in plan['nodes']:
        node['resident_views'] = [replacements[name] for name in node['resident_views']]
    resident.update(views=views, alignment=4096, pack_bytes=len(pack), pack_sha256=sha(pack),
                    data_bytes=sum(map(len, values)), padding_bytes=len(pack) - sum(map(len, values)))
    (package / 'resident/resident.pack').write_bytes(pack)
    resident['plan_sha256'] = _write_json(package / 'plan.json', plan)
    root['plan']['index_sha256'] = resident['plan_sha256']
    root['resident']['index_sha256'] = _write_json(package / 'resident/index.json', resident)
    root['experts'][0]['index_sha256'] = _write_json(package / 'experts/node-a/index.json', expert)
    root['totals']['resident_pack_bytes'] = len(pack)
    mounts = [{'target': 'model/experts/node-a/experts.pack', 'source': str(package / 'experts/node-a/experts.pack'),
               'bytes': expert['pack_bytes'], 'sha256': expert['pack_sha256']}]
    if rank == 0:
        artifacts = []
        for layer in (1, 14):
            descriptor = {'model_id': overlay.BASE_MODEL, 'revision': overlay.BASE_REVISION, 'layer': layer}
            descriptor_path = package / f'artifacts/engram-layer{layer}.json'
            digest = _write_json(descriptor_path, descriptor)
            artifacts.append({'artifact_id': f'engram.{layer}.descriptor', 'relative_path': f'artifacts/engram-layer{layer}.json',
                              'role': 'random-access-index', 'bytes': descriptor_path.stat().st_size, 'sha256': digest})
            value = bytes([layer]) * 24
            shard = package / f'artifacts/layer{layer}.bin'
            shard.write_bytes(value)
            artifacts.append({'artifact_id': f'engram.{layer}.shard', 'relative_path': f'artifacts/layer{layer}.bin',
                              'role': 'random-access-store', 'bytes': len(value), 'sha256': sha(value)})
            mounts.append({'target': str(shard.relative_to(stage)), 'source': str(shard), 'bytes': len(value), 'sha256': sha(value)})
        root['artifacts'] = artifacts
    root_sha = _write_json(package / 'model.index.json', root)
    bind_model_package(package, stage / 'binding.json', expected_model_index_sha256=root_sha)
    activation = _write_activation(stage, package, stage / 'binding.json', root_sha)
    act = json.loads(activation.read_bytes())
    act['target'] = identity
    act['expert_pools'][0].update(kernel_id=expert['kernel_id'], quantization_id=expert['quantization_id'])
    act['expert_pools'][0]['prewarm_profile'] = 'profile.json'
    _write_json(stage / 'activation.json', act)
    _write_json(stage / 'profile.json', {'schema': 'fixture-profile', 'model_id': overlay.BASE_MODEL,
                'revision': overlay.BASE_REVISION, 'source': {'measured': 'official'}, 'owners': {'node-a': {'order': [1, 0], 'weight': [2, 1]}}})
    budget = {'schema_version': 1, 'kind': MEMORY_BUDGET_KIND_V1, 'model_index_sha256': root_sha,
              'plan_sha256': resident['plan_sha256'], 'tp_rank': rank, 'slot_bytes': 8,
              'minimum_slots': 1, 'maximum_slots': 2, 'stream_slots': 0, 'external_baseline_bytes': 1000,
              'os_floor_bytes': OS_FLOOR_BYTES,
              'terms': [budget_term('runtime_state_bank', 13_515_721_979, source='plan', loader_ledger=True),
                        budget_term('fixed', 24, source='package', loader_ledger=True)]}
    _write_json(stage / 'memory-budget.json', budget)
    _write_json(stage / 'mounts.json', {'schema_version': 1, 'kind': 'deepseek-v41-rank-package-mounts',
                                      'model_index_sha256': root_sha, 'mounts': mounts})
    return built


@pytest.fixture
def inputs(tmp_path):
    stages = {rank: tmp_path / f'base{rank}' for rank in (0, 1)}
    for rank in stages:
        stage_fixture(stages[rank], rank)
    patch_path = tmp_path / overlay.PATCH_NAME
    header, values = synthetic_patch(patch_path)
    closure = overlay._Closure(layers=(10,), weight_shape=(2, 6), scale_shape=(1, 4),
                               prefix_bytes=None, patch_bytes=None, patch_sha256=sha(patch_path.read_bytes()),
                               views=4, pack_bytes=16384, changed_bytes=8)
    manifest = overlay._make_overlay_manifest(stages, patch_path, closure)
    definitions = {}
    for rank in (0, 1):
        definition = overlay._inspect_native_overlay(stages[rank], patch_path, manifest, rank, closure)
        definitions[rank] = overlay._with_local_metadata(definition, activation=stages[rank] / 'activation.json',
            memory_budget=stages[rank] / 'memory-budget.json', mounts=stages[rank] / 'mounts.json')
    return stages, patch_path, closure, manifest, definitions, values


def test_requires_both_ranks(tmp_path):
    with pytest.raises(MirageError, match='both ranks'):
        overlay.make_overlay_manifest({0: tmp_path}, tmp_path / 'patch')


def test_rank_halves_reassembly_and_metadata(inputs, tmp_path):
    stages, _, _, manifest, definitions, values = inputs
    outputs = {rank: tmp_path / f'output{rank}' for rank in (0, 1)}
    for rank in (0, 1):
        definition = definitions[rank]
        result = overlay.convert_native_overlay(definition, outputs[rank])
        assert result['changed_views'] == 2
        assert result['changed_bytes'] == 8
        assert result['complement_bytes'] == 16376
        assert result['model_executed'] is False
        assert overlay.convert_native_overlay(definition, outputs[rank]) == result
        index = overlay._json(outputs[rank] / 'model/resident/index.json')
        assert [v['view_id'] for v in index['views']] == [v['view_id'] for v in definition.base_metadata['model/resident/index.json']['views']]
        source = index['views'][1]['sources'][0]
        tensor = next(t for t in manifest['patch']['tensors'] if t['name'].endswith('weight'))
        assert source == {'name': tensor['name'], 'shard': overlay.PATCH_NAME, 'offset': tensor['offset'],
                          'length': tensor['length'], 'sha256': tensor['sha256']}
        root = overlay._json(outputs[rank] / 'model/model.index.json')
        assert root['identity'] == definition.plan['identity']
        assert root['identity']['graph_sha256'] == str(rank + 1) * 64
        assert len(root.get('artifacts', [])) == (4 if rank == 0 else 0)
        expert = overlay._json(outputs[rank] / 'model/experts/node-a/index.json')
        expected = copy.deepcopy(definition.base_metadata['model/experts/node-a/index.json'])
        expected.update({k: root['identity'][k] for k in ('model_id', 'revision', 'source_layout_sha256')})
        assert expert == expected
        before = overlay._json(stages[rank] / 'memory-budget.json')
        after = overlay._json(outputs[rank] / 'memory-budget.json')
        for key in before.keys() - {'model_index_sha256', 'plan_sha256'}:
            assert after[key] == before[key]
        original_act = overlay._json(stages[rank] / 'activation.json')
        act = overlay._json(outputs[rank] / 'activation.json')
        assert act['limits'] == original_act['limits'] and act['io'] == original_act['io']
        assert act['expert_pools'] == original_act['expert_pools']
        profile = overlay._json(outputs[rank] / 'profile.json')
        assert profile['revision'] == root['identity']['revision']
        assert profile['owners'] == overlay._json(stages[rank] / 'profile.json')['owners']
        assert profile['source'] == {'measured': 'official'}
        for artifact in root.get('artifacts', []):
            if artifact['role'] == 'random-access-index':
                assert (outputs[rank] / 'model' / artifact['relative_path']).read_bytes() == (stages[rank] / 'model' / artifact['relative_path']).read_bytes()
    assert definitions[0].plan['identity']['revision'] == definitions[1].plan['identity']['revision']
    assert definitions[0].plan['identity']['source_layout_sha256'] == definitions[1].plan['identity']['source_layout_sha256']
    for name, value in values.items():
        halves = []
        for rank in (0, 1):
            resident = overlay._json(outputs[rank] / 'model/resident/index.json')
            view = next(v for v in resident['views'] if v['view_id'] == f'resident.{name}.rank{rank}')
            payload = (outputs[rank] / 'model/resident/resident.pack').read_bytes()
            halves.append(payload[view['offset']:view['offset'] + view['length']])
        columns = 6 if name.endswith('weight') else 4
        half = columns // 2
        assert b''.join(halves[0][start:start + half] + halves[1][start:start + half]
                        for start in range(0, len(halves[0]), half)) == value


@pytest.mark.parametrize('where', [0, 9, 8192])
def test_independent_complement_rejects_updated_hashes(inputs, tmp_path, where):
    definition = inputs[4][0]
    output = tmp_path / 'output'
    overlay.convert_native_overlay(definition, output)
    pack_path = output / 'model/resident/resident.pack'
    data = bytearray(pack_path.read_bytes())
    data[where] ^= 1
    pack_path.write_bytes(data)
    index = overlay._json(output / 'model/resident/index.json')
    index['pack_sha256'] = sha(data)
    for view in index['views']:
        view['sha256'] = sha(data[view['offset']:view['offset'] + view['length']])
    _write_json(output / 'model/resident/index.json', index)
    root = overlay._json(output / 'model/model.index.json')
    root['resident']['index_sha256'] = sha((output / 'model/resident/index.json').read_bytes())
    root_sha = _write_json(output / 'model/model.index.json', root)
    # Also update joined activation, budget, mounts so rejection is byte proof.
    for name in ('activation.json', 'memory-budget.json', 'mounts.json'):
        document = overlay._json(output / name)
        document['model_index_sha256'] = root_sha
        _write_json(output / name, document)
    with pytest.raises(MirageError, match='complement'):
        overlay.verify_native_overlay(definition.base_stage, output, definition)


@pytest.mark.parametrize('mutation,match', [
    (lambda h: h.pop(next(iter(h))), 'name closure'),
    (lambda h: h.update(extra=next(iter(h.values()))), 'name closure'),
    (lambda h: h[next(iter(h))].update(dtype='U8'), 'dtype/shape'),
    (lambda h: h[next(iter(h))].update(shape=[2, 2]), 'dtype/shape'),
    (lambda h: h['layers.10.attn.wo_b.weight'].update(data_offsets=[0, 12]), 'overlap'),
    (lambda h: h['layers.10.attn.wo_b.weight'].update(data_offsets=[4, 17]), 'length'),
])
def test_bad_tensor_inventory(tmp_path, mutation, match):
    path = tmp_path / 'bad'
    synthetic_patch(path, mutate=mutation)
    closure = overlay._Closure(layers=(10,), weight_shape=(2, 6), scale_shape=(1, 4), prefix_bytes=None,
                               patch_bytes=None, patch_sha256=None)
    with pytest.raises(MirageError, match=match):
        overlay._patch_inventory(path, closure)


def test_wrong_digest_and_truncation(inputs, tmp_path):
    _, path, closure, _, _, _ = inputs
    with pytest.raises(MirageError, match='SHA-256'):
        overlay._patch_inventory(path, replace(closure, patch_sha256='0' * 64))
    bad = tmp_path / 'truncated'
    bad.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(MirageError, match='truncated'):
        overlay._patch_inventory(bad, replace(closure, patch_sha256=None))


def test_production_header_closure_is_exact():
    production = overlay._PRODUCTION
    header, cursor = {}, 0
    for name, (dtype, shape) in production.tensors().items():
        size = shape[0] * shape[1]
        header[name] = {'dtype': dtype, 'shape': list(shape), 'data_offsets': [cursor, cursor + size]}
        cursor += size
    assert len(header) == 52
    overlay._validate_header(header, 5280, 1_091_589_280, production)
    header['layers.9.attn.wo_b.weight'] = header.pop('layers.10.attn.wo_b.weight')
    with pytest.raises(MirageError, match='name closure'):
        overlay._validate_header(header, 5280, 1_091_589_280, production)


def test_wrong_rank_and_changed_input_and_alias(inputs, tmp_path):
    stages, path, closure, manifest, definitions, _ = inputs
    with pytest.raises(MirageError, match='wrong rank'):
        overlay._inspect_native_overlay(stages[0], path, manifest, 1, closure)
    with pytest.raises(MirageError, match='aliases'):
        overlay.convert_native_overlay(definitions[0], stages[0] / 'output')
    output = tmp_path / 'symlink-output'
    output.mkdir()
    (output / 'linked').symlink_to(path)
    with pytest.raises(MirageError, match='symlink'):
        overlay.convert_native_overlay(definitions[0], output)
    output = tmp_path / 'hardlink-output'
    output.mkdir()
    os.link(path, output / 'linked')
    with pytest.raises(MirageError, match='aliases an input inode'):
        overlay.convert_native_overlay(definitions[0], output)
    path.write_bytes(path.read_bytes())
    with pytest.raises(MirageError, match='identity changed'):
        overlay.convert_native_overlay(definitions[0], tmp_path / 'fresh')


def test_external_hash_wrapper_and_adapter_resume(inputs, tmp_path):
    definition = inputs[4][0]
    output = tmp_path / 'output'
    delegate = overlay.DeepseekV41ResidentCompiler.__call__
    calls = 0
    def interrupt(self, recipe, sources):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError('interrupted')
        return delegate(self, recipe, sources)
    with patch.object(overlay.DeepseekV41ResidentCompiler, '__call__', interrupt):
        with pytest.raises(RuntimeError, match='interrupted'):
            overlay.convert_native_overlay(definition, output)
    changed = replace(definition, contract=replace(definition.contract, transform_contract={'changed': True}))
    with pytest.raises(MirageError, match='contract'):
        overlay.convert_native_overlay(changed, output)
    overlay.convert_native_overlay(definition, output)
    bad = replace(definition, expected_source_hashes=tuple((name, '0' * 64) for name, _ in definition.expected_source_hashes))
    with pytest.raises(MirageError, match='externally pinned'):
        overlay.convert_native_overlay(bad, tmp_path / 'bad-source-hash')


def test_stale_metadata_and_profile_rejected(inputs, tmp_path):
    definition = inputs[4][0]
    output = tmp_path / 'output'
    overlay.convert_native_overlay(definition, output)
    profile = overlay._json(output / 'profile.json')
    profile['revision'] = overlay.BASE_REVISION
    _write_json(output / 'profile.json', profile)
    with pytest.raises(MirageError, match='profile.json'):
        overlay.verify_native_overlay(definition.base_stage, output, definition)


def test_binding_inheritance_rejects_stale_and_unverified(inputs, tmp_path):
    from runtime.experiments.deepseek_v41.full_target_build import build_package as builder
    definition = inputs[4][0]
    output = tmp_path / 'output'
    overlay.convert_native_overlay(definition, output)
    prior = definition.base_stage / 'binding.json'
    # Test inherited payloads on their original exact inode; no links or copies.
    base_package = definition.base_stage / 'model'
    root_sha = sha((base_package / 'model.index.json').read_bytes())
    known = builder._prior_records([prior])
    with patch.object(builder, 'SMALL_FILE_BYTES', 8):
        builder.bind_with_inheritance(base_package, tmp_path / 'new-binding.json', root_sha, known)
        expert = base_package / 'experts/node-a/experts.pack'
        before = expert.stat()
        os.utime(expert, ns=(before.st_atime_ns, before.st_mtime_ns + 1))
        with pytest.raises(ValueError, match='previously verified inode'):
            builder.bind_with_inheritance(base_package, tmp_path / 'stale.json', root_sha, known)
    receipt = overlay._json(prior)
    receipt['content_verified'] = False
    _write_json(tmp_path / 'unverified.json', receipt)
    with pytest.raises(ValueError, match='did not verify content'):
        builder._prior_records([tmp_path / 'unverified.json'])


def test_cli_explicit_active_inputs_and_publication(inputs, tmp_path):
    from argparse import Namespace
    from runtime.experiments.deepseek_v41.full_target_build import build_native_overlay as cli
    stages, patch_path, closure, manifest, _, _ = inputs
    active = tmp_path / 'active-policy'
    active.mkdir()
    act = overlay._json(stages[0] / 'activation.json')
    act['limits']['cuda_uma_ceiling_bytes'] = 1_000_000
    _write_json(active / 'activation-native.json', act)
    budget = overlay._json(stages[0] / 'memory-budget.json')
    budget['external_baseline_bytes'] = 2000
    _write_json(active / 'budget.json', budget)
    manifest_path = tmp_path / 'manifest.json'
    _write_json(manifest_path, manifest)
    args = Namespace(base=stages[0], patch=patch_path, manifest=manifest_path, rank=0,
                     output=tmp_path / 'output', activation=active / 'activation-native.json',
                     memory_budget=active / 'budget.json', mounts=stages[0] / 'mounts.json',
                     base_binding=stages[0] / 'binding.json', profile_root=stages[0],
                     prior_binding=[stages[0] / 'binding.json'],
                     mem_total=OS_FLOOR_BYTES + 2000 + 13_515_721_979 + 24 + 16 + 1_000_000)
    with patch.object(cli, '_PRODUCTION', closure):
        definition = cli.definition_from_args(args)
    assert definition.local_metadata['activation']['limits']['cuda_uma_ceiling_bytes'] == 1_000_000
    assert definition.local_metadata['memory_budget']['external_baseline_bytes'] == 2000
    overlay.convert_native_overlay(definition, args.output)
    original_inodes = {}
    # Small CPU fixture stands in for applied readonly mounts. Exact large-inode
    # inheritance and stale refusal are independently exercised above.
    for mount in overlay._json(args.output / 'mounts.json')['mounts']:
        source = Path(mount['source'])
        original_inodes[str(source)] = source.stat()
        (args.output / mount['target']).write_bytes(source.read_bytes())
    result = cli.publish(args, definition)
    assert result['binding_content_verified'] is True
    assert result['manifest_sha256'] == _canonical_sha256(manifest)
    assert result['model_quality_verified'] is False
    for key, filename in (('binding_sha256', 'binding.json'), ('activation_sha256', 'activation.json'),
                          ('model_index_sha256', 'model/model.index.json')):
        assert result[key] == sha((args.output / filename).read_bytes())
    for name, before in original_inodes.items():
        after = Path(name).stat()
        assert (before.st_ino, before.st_ctime_ns, before.st_mtime_ns) == (after.st_ino, after.st_ctime_ns, after.st_mtime_ns)
    assert cli.publish(args, definition)['binding_content_verified'] is True


def test_base_nonzero_padding_rejected(inputs):
    stages, path, closure, manifest, _, _ = inputs
    resident_path = stages[0] / 'model/resident/index.json'
    pack = stages[0] / 'model/resident/resident.pack'
    value = bytearray(pack.read_bytes())
    value[10] = 1
    pack.write_bytes(value)
    resident = overlay._json(resident_path)
    resident['pack_sha256'] = sha(value)
    resident_sha = _write_json(resident_path, resident)
    root_path = stages[0] / 'model/model.index.json'
    root = overlay._json(root_path)
    root['resident']['index_sha256'] = resident_sha
    _write_json(root_path, root)
    # Recreate portable pins to ensure padding rejection is independent of old hashes.
    manifest = overlay._make_overlay_manifest(stages, path, closure)
    with pytest.raises(MirageError, match='padding is nonzero'):
        overlay._inspect_native_overlay(stages[0], path, manifest, 0, closure)


def test_changed_projection_corruption(inputs, tmp_path):
    definition = inputs[4][1]
    output = tmp_path / 'output'
    overlay.convert_native_overlay(definition, output)
    pack_path = output / 'model/resident/resident.pack'
    value = bytearray(pack_path.read_bytes())
    value[4096] ^= 1
    pack_path.write_bytes(value)
    with pytest.raises(MirageError, match='changed view'):
        overlay.verify_native_overlay(definition.base_stage, output, definition)


def test_reopened_changed_input_cannot_resume(inputs, tmp_path):
    stages, path, closure, manifest, definitions, _ = inputs
    output = tmp_path / 'interrupted'
    with patch.object(overlay.DeepseekV41ResidentCompiler, '__call__', side_effect=RuntimeError('stop')):
        with pytest.raises(RuntimeError):
            overlay.convert_native_overlay(definitions[0], output)
    # Identical bytes, different ctime/mtime: manifest stays portable and equal,
    # but local build identity changes and must reject the old recovery receipt.
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1))
    new = overlay._inspect_native_overlay(stages[0], path, manifest, 0, closure)
    new = overlay._with_local_metadata(new, activation=stages[0] / 'activation.json',
                                      memory_budget=stages[0] / 'memory-budget.json', mounts=stages[0] / 'mounts.json')
    assert new.manifest_sha256 == definitions[0].manifest_sha256
    with pytest.raises(MirageError, match='contract'):
        overlay.convert_native_overlay(new, output)


def test_portable_manifest_excludes_local_policy(inputs):
    stages, path, closure, manifest, _, _ = inputs
    budget = overlay._json(stages[0] / 'memory-budget.json')
    budget['external_baseline_bytes'] += 1
    _write_json(stages[0] / 'memory-budget.json', budget)
    profile = overlay._json(stages[0] / 'profile.json')
    profile['source'] = 'another measurement'
    _write_json(stages[0] / 'profile.json', profile)
    assert overlay._make_overlay_manifest(stages, path, closure) == manifest
    raw = json.dumps(manifest)
    assert str(stages[0]) not in raw and 'inode' not in raw and 'mtime' not in raw


def test_input_changed_during_recipe_fails_closed(inputs, tmp_path):
    definition = inputs[4][0]
    delegate = overlay.DeepseekV41ResidentCompiler.__call__
    def changed(self, recipe, sources):
        result = delegate(self, recipe, sources)
        st = definition.patch.stat()
        os.utime(definition.patch, ns=(st.st_atime_ns, st.st_mtime_ns + 1))
        return result
    with patch.object(overlay.DeepseekV41ResidentCompiler, '__call__', changed):
        with pytest.raises(MirageError, match='identity changed'):
            overlay.convert_native_overlay(definition, tmp_path / 'output')
    assert not (tmp_path / 'output/publication.json').exists()


def test_descriptor_corruption_is_not_metadata_only_success(inputs, tmp_path):
    definition = inputs[4][0]
    output = tmp_path / 'output'
    overlay.convert_native_overlay(definition, output)
    descriptor = output / 'model/artifacts/engram-layer1.json'
    document = overlay._json(descriptor)
    document['revision'] = 'invented variant provenance'
    _write_json(descriptor, document)
    with pytest.raises(MirageError, match='SHA-256'):
        overlay.verify_native_overlay(definition.base_stage, output, definition)


def test_output_fifo_rejected_before_open(inputs, tmp_path):
    output = tmp_path / 'output'
    output.mkdir()
    os.mkfifo(output / 'activation.json')
    with pytest.raises(MirageError, match='nonregular'):
        overlay.convert_native_overlay(inputs[4][0], output)


@pytest.mark.parametrize('rank', [0, 1])
@pytest.mark.parametrize('aligned_embedding,aligned_scale', [(True, False), (False, True), (True, True)])
def test_zero_padding_aligned_views_and_end_of_pack(tmp_path, rank, aligned_embedding, aligned_scale):
    stages = {r: tmp_path / f'base{r}' for r in (0, 1)}
    for r, stage in stages.items():
        stage_fixture(stage, r, aligned_embedding=aligned_embedding, aligned_scale=aligned_scale)
    scale_shape = (1, 8192) if aligned_scale else (1, 4)
    patch_path = tmp_path / overlay.PATCH_NAME
    synthetic_patch(patch_path, shapes=((2, 6), scale_shape))
    closure = overlay._Closure(layers=(10,), weight_shape=(2, 6), scale_shape=scale_shape,
                               prefix_bytes=None, patch_bytes=None, patch_sha256=sha(patch_path.read_bytes()),
                               views=4, pack_bytes=16384, changed_bytes=6 + scale_shape[1] // 2)
    manifest = overlay._make_overlay_manifest(stages, patch_path, closure)
    padding_reads = []
    read_exact = overlay.BufferedPreadReader.read_exact
    def record_padding(self, offset, length, name):
        if name == 'base padding':
            padding_reads.append((offset, length))
        return read_exact(self, offset, length, name)
    with patch.object(overlay.BufferedPreadReader, 'read_exact', record_padding):
        definition = overlay._inspect_native_overlay(stages[rank], patch_path, manifest, rank, closure)
    views = definition.base_metadata['model/resident/index.json']['views']
    expected_padding = [(v['offset'] + v['length'], (-(v['offset'] + v['length'])) % 4096)
                        for v in views if (v['offset'] + v['length']) % 4096]
    assert padding_reads == expected_padding
    assert all(length > 0 for _, length in padding_reads)
    if aligned_scale:
        assert views[-1]['offset'] + views[-1]['length'] == closure.pack_bytes
    definition = overlay._with_local_metadata(definition, activation=stages[rank] / 'activation.json',
        memory_budget=stages[rank] / 'memory-budget.json', mounts=stages[rank] / 'mounts.json')
    receipt = overlay.convert_native_overlay(definition, tmp_path / 'output')
    assert receipt['payload_verified'] is True
    assert receipt['changed_bytes'] == closure.changed_bytes
    assert receipt['complement_bytes'] == closure.pack_bytes - closure.changed_bytes

    # A preceding aligned view must not exempt real padding from verification,
    # even when metadata hashes are updated to describe the corrupt pack.
    pack_path = stages[rank] / 'model/resident/resident.pack'
    payload = bytearray(pack_path.read_bytes())
    payload[expected_padding[0][0]] = 1
    pack_path.write_bytes(payload)
    resident_path = stages[rank] / 'model/resident/index.json'
    resident = overlay._json(resident_path)
    resident['pack_sha256'] = sha(payload)
    resident_sha = _write_json(resident_path, resident)
    root_path = stages[rank] / 'model/model.index.json'
    root = overlay._json(root_path)
    root['resident']['index_sha256'] = resident_sha
    _write_json(root_path, root)
    corrupt_manifest = overlay._make_overlay_manifest(stages, patch_path, closure)
    with pytest.raises(MirageError, match='base padding is nonzero'):
        overlay._inspect_native_overlay(stages[rank], patch_path, corrupt_manifest, rank, closure)


def test_legacy_public_api_retains_pinned_identity(inputs,monkeypatch):
    stages,patch,closure,*_=inputs
    monkeypatch.setattr(overlay,'_PRODUCTION',closure)
    manifest=overlay.make_overlay_manifest(stages,patch)
    assert manifest['patch']['filename']==overlay.PATCH_NAME
    assert manifest['patch']['repository']==overlay.OVERLAY_MODEL
    assert manifest['patch']['revision']==overlay.OVERLAY_REVISION
    assert manifest==inputs[3]
    assert inputs[4][0].source_contract.composition is None
