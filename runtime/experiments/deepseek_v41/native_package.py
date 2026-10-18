"""Frozen identities for source-only native 1017 artifacts."""

KERNEL_ID = 'deepseek_v41.fp4_routed_expert.v1'
QUANTIZATION_ID = 'fp4-e2m1-ue8m0-group32-v1'
COMPILER_ID = 'mirage.deepseek_v41.fp4_direct.v1'
HARDWARE_SM = 'sm_121'
CODE_ARCH = 'sm_121a'


def native_build_identity(layout):
    return {
        'compiler_id': COMPILER_ID,
        'package_schema_version': 1,
        'target_sm': HARDWARE_SM,
        'kernel_id': KERNEL_ID,
        'quantization_id': QUANTIZATION_ID,
        'kernel_layout_sha256': layout.layout_sha256,
        'scratch_bytes': layout.workspace_bytes_per_token,
        'alignment': layout.alignment,
    }


def native_execution_contract(verified, layout):
    from mirage.execution_build import ExecutionBuildContract
    return ExecutionBuildContract(
        COMPILER_ID, 'mirage-expert-execution-package', 'routed-experts',
        verified.contract.config_canonical_sha256, HARDWARE_SM, KERNEL_ID, 1,
        QUANTIZATION_ID,
        {'method': 'fp4', 'weight': 'e2m1-packed', 'scale': 'e8m0',
         'group_size': 32, 'online_repack': False,
         'layout_sha256': layout.layout_sha256,
         'source_layout_sha256': verified.inspection.layout_sha256},
        {'bytes_per_token': layout.workspace_bytes_per_token, 'max_tokens': 1},
        alignment=layout.alignment)


def _resident_inputs(verified, rank, plan, layout):
    return {'schema_version': 1, 'kind': 'deepseek-v41-rank-resident-inputs',
        'model_id': verified.inspection.model_id, 'revision': verified.inspection.revision,
        'tp_rank': rank, 'source_layout_sha256': verified.inspection.layout_sha256,
        'kernel_layout_sha256': layout.layout_sha256,
        'index_sha256': verified.audit.original_index_sha256,
        'operands': plan['resident_operands']}


def native_producer_identity(verified, inputs, rank, physical, plan, layout, *, composition):
    import hashlib
    from mirage.model_composition import source_receipt_bytes
    from .nvfp4.build_package import _sha, _sha_value, _source_operand_sha256
    from .nvfp4.stage import _native_profile, _require
    profile = _native_profile(composition)
    _require(verified.source_lock == composition.source,
             'native producer source differs from composition source')
    return {
        'schema_version': 1, 'kind': 'deepseek-v41-native-rank-package',
        'model_id': verified.inspection.model_id, 'revision': verified.inspection.revision,
        'tp_rank': rank, 'architecture_profile': profile.profile_id,
        'attention_profile': profile.attention_profile,
        'target_sm': HARDWARE_SM, 'code_arch': CODE_ARCH,
        'kernel_id': KERNEL_ID, 'quantization_id': QUANTIZATION_ID,
        'layout_sha256': layout.layout_sha256,
        'source_layout_sha256': verified.inspection.layout_sha256,
        'kernel_layout_sha256': layout.layout_sha256,
        'config_sha256': verified.contract.config_canonical_sha256,
        'index_sha256': verified.audit.original_index_sha256,
        'original_index_sha256': verified.audit.original_index_sha256,
        'normalized_index_sha256': verified.audit.normalized_index_sha256,
        'source_inventory_sha256': verified.audit.inspection_inventory_sha256,
        'source_operand_manifest_sha256': _source_operand_sha256(physical),
        'plan_sha256': _sha(inputs / f'rank{rank}/plan.json'),
        'physical_manifest_sha256': _sha(inputs / 'physical-manifest.json'),
        'resident_inputs_sha256': _sha_value(_resident_inputs(verified, rank, plan, layout)),
        'tokenizer_sha256': composition.source.tokenizer_sha256,
        'source_receipt_sha256': hashlib.sha256(source_receipt_bytes(composition.source)).hexdigest(),
        'source_lock_sha256': composition.source.source_sha256,
        'source_authority': 'adopted-local-bytes',
        'authority_sha256': composition.source.source_sha256,
        'build_identity_sha256': _sha_value(native_build_identity(layout)),
    }


def verify_native_expert_views(source, index, physical, layout, pack):
    """Join all six registered ABI views to actual, bounded-read source bytes."""
    import hashlib
    from contextlib import ExitStack
    from pathlib import Path
    from mirage.adapters.deepseek_v41_composition_profile import load_native_expert_layout
    from mirage.errors import MirageError
    from mirage.io_reader import BufferedPreadReader
    from .nvfp4.stage import _identity, _require, _sha_value
    _require(layout == load_native_expert_layout(), 'native expert layout is not registered')
    templates = layout.to_dict()['views']
    blocks = {(b.expert.layer_id, b.expert.expert_id): b for b in physical.experts}
    _require(len(blocks) == len(physical.experts), 'native source block coordinates repeat')
    source = Path(source)
    try:
        with ExitStack() as stack:
            def open_reader(path):
                identity = _identity(path)
                reader = BufferedPreadReader(path)
                stack.callback(reader.close)
                _require(reader.identity == identity, 'native operand changed before opening')
                return reader
            packed = open_reader(pack)
            readers = {}
            seen = set()
            for block in index['blocks']:
                key = (block['layer_id'], block['expert_id'])
                admitted = blocks.get(key)
                _require(admitted is not None and key not in seen and
                         block['owner'] == admitted.owner,
                         'native expert source block coordinates/owner differ')
                seen.add(key)
                _require(block['useful_bytes'] == block['stored_bytes'] == layout.block_bytes and
                         block['padding_bytes'] == 0 and admitted.resident_bytes == layout.block_bytes,
                         'native expert block geometry differs')
                records = {t.name: t for t in admitted.tensors}
                views = {v['role']: v for v in block['tensors']}
                _require(len(records) == len(admitted.tensors) == len(views) == len(block['tensors']) == 6 and
                         set(views) == {v['role'] for v in templates},
                         'native expert source/view closure differs')
                expected_names = set()
                for template in templates:
                    view = views[template['role']]
                    _require(_sha_value({k: view[k] for k in template}) == _sha_value(template),
                             'native expert view differs from registered ABI')
                    projection, kind, _ = template['role'].split('_')
                    name = f'layers.{key[0]}.ffn.experts.{key[1]}.{projection}.{"weight" if kind == "weight" else "scale"}'
                    expected_names.add(name)
                    record = records.get(name)
                    shape = list(template['shape'])
                    if kind == 'weight': shape[1] //= 2
                    _require(record is not None and record.expert == admitted.expert and
                             record.dtype == ('I8' if kind == 'weight' else 'F8_E8M0') and
                             list(record.shape) == shape and record.storage_bytes == template['length'],
                             'native source operand shape/dtype/extent differs')
                    _require(len(view['sources']) == 1,
                             'native expert source operand must be singular')
                    row = view['sources'][0]
                    _require(set(row) == {'name', 'shard', 'offset', 'length', 'sha256'} and
                             (row['name'], row['shard'], row['offset'], row['length']) ==
                             (record.name, record.shard, record.offset, record.storage_bytes),
                             'native expert source operand coordinates differ')
                    shard = Path(record.shard)
                    _require(not shard.is_absolute() and '..' not in shard.parts,
                             'native expert source shard is not relative')
                    if record.shard not in readers:
                        readers[record.shard] = open_reader(source / shard)
                    source_digest, packed_digest = hashlib.sha256(), hashlib.sha256()
                    for offset in range(0, record.storage_bytes, 8 * 1024 * 1024):
                        size = min(8 * 1024 * 1024, record.storage_bytes - offset)
                        source_digest.update(readers[record.shard].read_exact(
                            record.offset + offset, size, record.name))
                        packed_digest.update(packed.read_exact(
                            block['pack_offset'] + view['block_offset'] + offset, size, view['role']))
                    _require(source_digest.hexdigest() == packed_digest.hexdigest() ==
                             row['sha256'] == view['sha256'],
                             'native expert packed view differs from actual source operand bytes')
                _require(set(records) == expected_names, 'native expert source operand names differ')
            packed.verify_unchanged()
            _require(_identity(pack) == packed.identity, 'native expert pack changed during verification')
            for reader in readers.values():
                reader.verify_unchanged()
                _require(_identity(reader.path) == reader.identity,
                         'native source operand changed during verification')
    except MirageError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise MirageError('native expert source/view descriptors are malformed') from exc


def _admit_native_experts(verified, inputs, package, rank, physical, plan, layout, *, composition):
    from dataclasses import asdict
    from mirage.model_composition import source_receipt_bytes
    from mirage.package import verify_execution_package
    from mirage.adapters.deepseek_v41_native_source import _check_native_exclusions
    from .nvfp4.stage import _observe, _check_files, _require, _json, _sha_value, _encoded
    names = ['package-identity.json', 'publication.json', 'source-receipt.json',
             'plan.json', 'inputs/physical-manifest.json', 'inputs/resident-inputs.json',
             'memory-receipt.json', 'experts/index.json', 'experts/experts.pack']
    identities = _observe(package, names)
    identity = native_producer_identity(verified, inputs, rank, physical, plan, layout,
                                        composition=composition)
    _require(_sha_value(_json(package / 'package-identity.json', 'native producer identity')) == _sha_value(identity),
             'native expert producer identity joins differ')
    _require((package / 'plan.json').read_bytes() == (inputs / f'rank{rank}/plan.json').read_bytes() and
             (package / 'inputs/physical-manifest.json').read_bytes() == (inputs / 'physical-manifest.json').read_bytes() and
             (package / 'inputs/resident-inputs.json').read_bytes() == _encoded(_resident_inputs(verified, rank, plan, layout)) and
             (package / 'source-receipt.json').read_bytes() == source_receipt_bytes(composition.source),
             'native expert source/plan/resident input joins differ')
    _require(_sha_value(_json(package / 'publication.json', 'native publication')) == _sha_value({
        'atomic': True, 'identity_sha256': _sha_value(identity), 'experts': 7680}),
        'native expert publication differs')
    index = _json(package / 'experts/index.json', 'native expert index')
    contract = asdict(native_execution_contract(verified, layout))
    contract.pop('pack_gap_bytes')
    portable = physical.to_dict(); portable.pop('source')
    expected = dict(contract, schema_version=1, model_id=verified.inspection.model_id,
        revision=verified.inspection.revision, source_layout_sha256=verified.inspection.layout_sha256,
        source_manifest_sha256=_sha_value(portable), owner=f'rank{rank}', pack_gap_bytes=0,
        arena_slot_bytes=layout.block_bytes, data_bytes=7680 * layout.block_bytes,
        pack_bytes=7680 * layout.block_bytes, padding_bytes=0)
    _require(_sha_value({k: index.get(k) for k in expected}) == _sha_value(expected),
             'native expert index source/compiler/kernel geometry differs')
    raw_blocks = index.get('blocks')
    _require(isinstance(raw_blocks, list) and all(isinstance(b, dict) and
             type(b.get('layer_id')) is int and type(b.get('expert_id')) is int
             for b in raw_blocks), 'native expert block coordinates are malformed')
    keys = [(b['layer_id'], b['expert_id']) for b in raw_blocks]
    owned = {(l, e) for l in range(40) for e in range(rank * 192, (rank + 1) * 192)}
    _require(len(keys) == len(set(keys)) == 7680 and set(keys) == owned,
             'native expert pool differs from exact rank owner closure')
    memory = {'logical_source_bytes': sum(f.bytes for f in composition.source.files),
        'stored_block_bytes': index['pack_bytes'], 'useful_block_bytes': index['data_bytes'],
        'arena_slot_bytes': layout.block_bytes, 'layout_slot_bytes': layout.block_bytes,
        'scratch_bytes': layout.workspace_bytes_per_token, 'padding_bytes': 0}
    _require(_sha_value(_json(package / 'memory-receipt.json', 'native memory receipt')) == _sha_value(memory),
             'native expert observed memory receipt differs')
    verify_native_expert_views(verified.root, index, physical, layout, package / 'experts/experts.pack')
    verify_execution_package(package / 'experts')
    _check_files(package, identities)
    _check_native_exclusions(verified.root)
    _check_files(verified.root, verified.identities)
    return index, identities
