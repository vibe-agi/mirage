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


_ROPE_BYTES = 268_435_456
_ROPE_SHA256 = '05106ae8c428f59e11ea3e53aeda4e5fa8e31b554d2b30c652e0f03e074cd1e8'
_LITERAL_SOURCE_SHA256 = {
    'inference/kernel.py': '1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455',
    'inference/engram.py': '11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897',
    'inference/config.json': '2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809',
}


def _literal_identities(verified, evidence, rope_literal):
    from .nvfp4.stage import _observe, HASH_LITERALS
    from .full_target_build.build_package import ROPE_PREFIXES
    return [(verified.root, _observe(verified.root, _LITERAL_SOURCE_SHA256)),
        (evidence, _observe(evidence, ['native-engram-hash/oracle/receipt.json',
            *[f'native-engram-hash/oracle/{name}' for name in HASH_LITERALS.values()],
            *[row[0] for row in ROPE_PREFIXES]])),
        (rope_literal.parent, _observe(rope_literal.parent,
            [rope_literal.name, rope_literal.name + '.json']))]


def verify_native_literal_inputs(verified, source_lock, *, evidence, rope_literal, receipt_sha256):
    """Verify retained deterministic metadata without executing its generators."""
    import hashlib
    import re
    from pathlib import Path
    from mirage.errors import MirageError
    from mirage.adapters.deepseek_v41_composition_profile import NATIVE_1017_PROFILE, load_native_expert_layout
    from .nvfp4 import stage
    evidence, rope_literal = Path(evidence), Path(rope_literal)
    stage._require(isinstance(receipt_sha256, str) and
        re.fullmatch('[0-9a-f]{64}', receipt_sha256) is not None,
        'original RoPE receipt requires an explicit lowercase SHA256 pin')
    identities = _literal_identities(verified, evidence, rope_literal)
    receipt_path = rope_literal.with_name(rope_literal.name + '.json')
    receipt_raw = receipt_path.read_bytes()
    stage._require(hashlib.sha256(receipt_raw).hexdigest() == receipt_sha256,
                   'original RoPE receipt raw SHA256 differs')
    source_hashes = {name: stage._sha(verified.root / name) for name in _LITERAL_SOURCE_SHA256}
    stage._require(source_hashes == _LITERAL_SOURCE_SHA256, 'literal source code/config SHA256 differs')
    cfg = stage._json(verified.root / 'inference/config.json', 'literal inference config')
    contract = verified.contract
    stage._require(source_lock.config_sha256 == contract.config_canonical_sha256,
                   'native literal source-lock/config join differs')
    rope = {'positions': stage.POSITIONS, **{name: getattr(contract, name) for name in (
        'rope_head_dim', 'compress_rope_theta', 'rope_factor', 'rope_original_seq_len',
        'rope_beta_fast', 'rope_beta_slow')}}
    expected_rope = dict(positions=1048576, rope_head_dim=64, compress_rope_theta=160000,
        rope_factor=16, rope_original_seq_len=65536, rope_beta_fast=32, rope_beta_slow=1)
    inference_rope = {name: cfg.get({'rope_original_seq_len': 'original_seq_len',
        'rope_beta_fast': 'beta_fast', 'rope_beta_slow': 'beta_slow'}.get(name, name))
        for name in expected_rope if name != 'positions'}
    stage._require(stage._sha_value(rope) == stage._sha_value(expected_rope) and
        stage._sha_value(inference_rope) == stage._sha_value({k: v for k, v in expected_rope.items()
            if k != 'positions'}), 'native RoPE semantic inputs differ')
    engram = dict(layer_ids=list(contract.engram_layer_ids),
        max_ngram_size=contract.engram_max_ngram_size, heads=contract.engram_n_heads,
        num_embeddings=list(contract.engram_num_embeddings), vocab_size=contract.vocab_size,
        pad_id=cfg.get('engram_pad_id'), compressed_vocab_size=cfg.get('engram_compressed_vocab_size'))
    expected_engram = dict(layer_ids=[1, 14], max_ngram_size=4, heads=8,
        num_embeddings=[384006168, 384016682], vocab_size=129280, pad_id=2,
        compressed_vocab_size=99092)
    inference_engram = {name: cfg.get({'layer_ids': 'engram_layer_ids',
        'max_ngram_size': 'engram_max_ngram_size', 'heads': 'engram_n_heads',
        'num_embeddings': 'engram_num_embeddings', 'pad_id': 'engram_pad_id',
        'compressed_vocab_size': 'engram_compressed_vocab_size'}.get(name, name))
        for name in expected_engram}
    stage._require(stage._sha_value(engram) == stage._sha_value(expected_engram) and
        stage._sha_value(inference_engram) == stage._sha_value(expected_engram),
        'native Engram semantic inputs differ')
    hash_path = evidence / 'native-engram-hash/oracle/receipt.json'
    hash_raw = hash_path.read_bytes()
    hash_receipt = stage._json(hash_path, 'Engram hash receipt')
    hash_contract = hash_receipt.get('contract', {})
    compared_hash = {name: hash_contract.get('pad_compressed_id' if name == 'pad_id' else name)
        for name in ('layer_ids', 'max_ngram_size', 'heads', 'compressed_vocab_size', 'pad_id')}
    stage._require(stage._sha_value(compared_hash) == stage._sha_value({k: expected_engram[k]
        for k in compared_hash}) and hash_receipt.get('engram_source_sha256') ==
        source_hashes['inference/engram.py'] and hash_receipt.get('tokenizer_json_sha256') ==
        source_lock.tokenizer_sha256 == stage.TOKENIZER_SHA256,
        'original Engram receipt source/tokenizer/semantic inputs differ')
    stage._require(rope_literal.stat().st_size == _ROPE_BYTES and
        stage._sha(rope_literal) == _ROPE_SHA256, 'full retained RoPE bytes differ')
    try:
        literals, original = stage._load_literals(evidence, rope_literal)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise MirageError('invalid retained native literal inputs') from exc
    provenance = dict(schema_version=1, kind='deepseek-v41-native-literal-verification',
        architecture_profile=NATIVE_1017_PROFILE, attention_profile='flash_1017_v1',
        model_id=source_lock.model_id, revision=source_lock.revision,
        source_lock_sha256=source_lock.source_sha256,
        config_sha256=source_lock.config_sha256, source_code_sha256=source_hashes,
        kernel_layout_sha256=load_native_expert_layout().layout_sha256,
        rope_inputs=rope, engram_inputs=engram,
        original_receipt_sha256={'rope-generation-receipt.json': receipt_sha256,
            'engram-hash-receipt.json': hashlib.sha256(hash_raw).hexdigest()},
        literal_sha256={name: hashlib.sha256(value).hexdigest() for name, value in literals.items()},
        mode='verified-existing-literal-bytes', generator_executed=False,
        original_generator_provenance=original)
    for root, observed in identities:
        stage._check_files(root, observed)
    return literals, provenance, {'literal-inputs/rope-generation-receipt.json': receipt_raw,
        'literal-inputs/engram-hash-receipt.json': hash_raw}
