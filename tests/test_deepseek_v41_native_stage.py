"""Private full-inventory metadata fixtures for native 1017 stage plans.

These fixtures describe geometry only and cannot pass public source admission.
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from frozen_metadata import read_frozen
from test_deepseek_v41_fp4 import official_inspection

from mirage.adapters.deepseek_v41 import inspect_deepseek_v41
from mirage.adapters.deepseek_v41_nvfp4 import DeepseekV41Nvfp4ExpertContract
from mirage.adapters.deepseek_v41_plan import (
    compile_deepseek_v41_rank_plan,
    deepseek_v41_graph_sha256,
    deepseek_v41_provider_contract,
    deepseek_v41_rank_graph_variant,
)
from mirage.errors import MirageError


MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
TOKENIZER = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
EVIDENCE = "deepseek-v41-flash-admission-20260919"


@pytest.fixture(scope="module")
def september_metadata():
    inspection = official_inspection(json.loads(read_frozen(f"{EVIDENCE}/inspection.json")))
    config = json.loads(read_frozen(f"{EVIDENCE}/bounded-inputs/reference/config.json"))
    return SimpleNamespace(inspection=inspection, contract=inspect_deepseek_v41(config, inspection))


@pytest.fixture(scope="module")
def native_metadata(september_metadata):
    old = september_metadata.inspection
    # official_inspection intentionally exposes an aggregate extent to old tests.
    sizes = {}
    for tensor in old.tensor_records:
        sizes[tensor.shard] = max(sizes.get(tensor.shard, 0), tensor.offset + tensor.storage_bytes)
    inspection = replace(old, model_id=MODEL, revision=REVISION,
                         shard_file_bytes=sizes, warnings=())
    profile = Path(__file__).resolve().parents[1] / (
        "src/mirage/adapters/profiles/deepseek_v41_flash_1017_native_config.json")
    config = json.loads(profile.read_bytes())
    return SimpleNamespace(inspection=inspection, contract=inspect_deepseek_v41(config, inspection))


def _plan_kwargs(rank):
    return dict(tp_rank=rank, model_id=MODEL, revision=REVISION,
                tokenizer_sha256=TOKENIZER, max_positions=1_048_576)


@pytest.mark.parametrize("rank", (0, 1))
def test_native_plan_binds_attention_profile(native_metadata, rank):
    contract = native_metadata.contract
    old = compile_deepseek_v41_rank_plan(contract, **_plan_kwargs(rank))
    new = compile_deepseek_v41_rank_plan(
        contract, attention_profile="flash_1017_v1", **_plan_kwargs(rank))
    assert new["identity"]["graph_variant"] == (
        f"deepseek-v41-flash-1017-text-decode-tp2-rank{rank}")
    assert deepseek_v41_rank_graph_variant(rank, attention_profile="flash_1017_v1") == (
        new["identity"]["graph_variant"])
    for key in ("buffers", "resident_operands", "nodes", "routed_domains"):
        assert new[key] == old[key]
    provider = deepseek_v41_provider_contract(rank, attention_profile="flash_1017_v1")
    assert provider == {**deepseek_v41_provider_contract(rank),
                        "attention_profile": "flash_1017_v1"}
    assert new["identity"]["graph_sha256"] == deepseek_v41_graph_sha256(
        new, config_canonical_sha256=contract.config_canonical_sha256,
        provider_contract=provider)
    assert new["identity"]["graph_sha256"] != old["identity"]["graph_sha256"]


@pytest.mark.parametrize("rank,expected", (
    (0, "f52d21036bd8bb47e1e3c541817a230f6d300d1aed568eadd1965ecdabb2caa0"),
    (1, "7bae75035a1c3866806622c029d919c00dab82a4fc9a5f76c74f1527f7f4ad12"),
))
def test_legacy_plan_file_bytes_are_unchanged(september_metadata, rank, expected):
    kwargs = dict(_plan_kwargs(rank), model_id="deepseek-ai/DeepSeek-V4.1-Flash",
                  revision="dba1be0a40aa45a94ad051997016db3960a90277")
    plan = compile_deepseek_v41_rank_plan(september_metadata.contract, **kwargs)
    raw = (json.dumps(plan, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    assert hashlib.sha256(raw).hexdigest() == expected
    assert compile_deepseek_v41_rank_plan(
        september_metadata.contract, attention_profile="september_v1", **kwargs) == plan


@pytest.mark.parametrize("profile", ("unknown", "", "FLASH_1017_V1", None, 1))
def test_plan_rejects_unknown_attention_profile(native_metadata, profile):
    with pytest.raises(MirageError, match="unsupported V4.1 attention profile"):
        compile_deepseek_v41_rank_plan(
            native_metadata.contract, attention_profile=profile, **_plan_kwargs(0))
    for helper in (deepseek_v41_rank_graph_variant, deepseek_v41_provider_contract):
        with pytest.raises(MirageError, match="unsupported V4.1 attention profile"):
            helper(0, attention_profile=profile)


@pytest.mark.parametrize("helper", (
    deepseek_v41_rank_graph_variant, deepseek_v41_provider_contract,
))
def test_native_plan_profile_rejects_column_split(helper):
    with pytest.raises(MirageError, match="1017 native attention requires EP2"):
        helper(0, column_split=True, attention_profile="flash_1017_v1")


def test_native_plan_profile_rejects_nvfp4_contract(native_metadata):
    contract = native_metadata.contract
    expert = DeepseekV41Nvfp4ExpertContract(
        5120, 2304, 40, 384, 6, 10.0, (), contract.config_canonical_sha256,
        contract.source_layout_sha256, "c" * 64)
    with pytest.raises(MirageError, match="1017 native attention requires native FP4"):
        compile_deepseek_v41_rank_plan(
            replace(contract, expert=expert), attention_profile="flash_1017_v1", **_plan_kwargs(0))

# The private source below combines full metadata geometry with tiny ordinary
# files. Only the source-verifier result is substituted; publication, hashing,
# ownership, plan compilation and input admission use production code.
import sys
from dataclasses import asdict

from mirage import model_composition as mc
from mirage.adapters.deepseek_v41_composition_profile import (
    NATIVE_1017_PROFILE, load_native_expert_layout,
)
from mirage.adapters.deepseek_v41_native_source import VerifiedNativeSource
from runtime.experiments.deepseek_v41.nvfp4 import stage
from runtime.experiments.deepseek_v41.nvfp4.build_package import _validate_rank_plan


@pytest.fixture
def native_inputs_context(tmp_path, monkeypatch, native_metadata):
    source = tmp_path / 'source'
    source.mkdir()
    for name, raw in {'config.json': b'private config',
                      'model.safetensors.index.json': b'private index',
                      'model.safetensors': b'private payload'}.items():
        (source / name).write_bytes(raw)
    tokenizer = tmp_path / 'tokenizer.json'
    tokenizer.write_bytes(b'private native tokenizer')
    monkeypatch.setattr(stage, 'TOKENIZER_SHA256', stage._sha(tokenizer))
    monkeypatch.setattr(mc, 'TOKENIZER_SHA256', stage._sha(tokenizer))
    audit = mc.SourceAudit(MODEL, REVISION, '1' * 64, '1' * 64,
        native_metadata.inspection.layout_sha256, 15, 15,
        {'model.safetensors': '2' * 64}, '3' * 64)
    source_lock = mc.NativeSourceLock(MODEL, REVISION, audit,
        tuple(mc.FileLock(p.name, p.stat().st_size, stage._sha(p))
              for p in sorted(source.iterdir())),
        native_metadata.contract.config_canonical_sha256, stage.TOKENIZER_SHA256)
    recipe = mc.CompositionRecipe(NATIVE_1017_PROFILE, 'deepseek-v4.1-flash',
                                 mc.BaseIdentity(MODEL, REVISION), None)
    composition = mc.CompositionLock(recipe, source_lock, None)
    receipt = mc.source_receipt(source_lock)
    identities = stage._observe(source, [f.path for f in source_lock.files])
    verified = object.__new__(VerifiedNativeSource)
    values = dict(source_lock=source_lock, root=source,
        inspection=native_metadata.inspection, contract=native_metadata.contract,
        audit=audit, receipt=receipt, identities=identities,
        files={row['path']: row for row in receipt['files']},
        provenance=dict(schema_version=1, kind='deepseek-v41-native-source-verification',
            source_lock_sha256=source_lock.source_sha256, audit=audit.to_dict(),
            observed_file_identities={k: asdict(v) for k, v in identities.items()},
            model_executed=False))
    for key, value in values.items():
        object.__setattr__(verified, key, value)
    monkeypatch.setattr(stage, 'load_composition_source', lambda source, *, composition: verified,
                        raising=False)
    return SimpleNamespace(verified=verified, composition=composition, tokenizer=tokenizer)


def _freeze_private_native_inputs(context, inputs):
    layout = load_native_expert_layout()
    physical, plans = stage._compile_plans(context.verified, layout,
                                          composition=context.composition)
    values = {'source-lock.json': context.composition.source.to_dict(),
              'source-verification.json': context.verified.provenance,
              'physical-manifest.json': physical.to_dict(),
              'kernel-layout.json': layout.to_dict(),
              **{f'rank{rank}/plan.json': plan for rank, plan in plans.items()}}
    for name, value in values.items():
        stage._put(inputs / name, value)
    (inputs / 'tokenizer.json').write_bytes(context.tokenizer.read_bytes())
    manifest = dict(schema_version=1, kind='deepseek-v41-native-stage-inputs',
        source=str(context.verified.root), architecture_profile=NATIVE_1017_PROFILE,
        attention_profile='flash_1017_v1',
        source_lock_sha256=context.composition.source.source_sha256,
        positions=1048576, owners=['rank0', 'rank1'], model_executed=False,
        files={str(p.relative_to(inputs)): stage._sha(p)
               for p in inputs.rglob('*') if p.is_file()})
    stage._put(inputs / 'build-inputs.json', manifest)
    return manifest


def test_native_inputs_compile_full_grid_ownership(native_inputs_context):
    context = native_inputs_context
    layout = load_native_expert_layout()
    physical, plans = stage._compile_plans(context.verified, layout,
                                          composition=context.composition)
    assert len(physical.experts) == 15360
    for rank, plan in plans.items():
        owned = [b for b in physical.experts if b.owner == f'rank{rank}']
        assert len(owned) == 7680
        assert all(b.expert.expert_id // 192 == rank for b in owned)
        assert len(plan['routed_domains']) == 40
        assert plan['limits']['max_positions'] == 1048576
        assert plan['limits']['max_sessions'] == 1
        assert plan['identity']['graph_variant'] == f'deepseek-v41-flash-1017-text-decode-tp2-rank{rank}'
        routed = [n for n in plan['nodes'] if n['node_kind'] == 'routed-expert']
        assert len(routed) == 40
        assert all(n['kernel_id'] == 'deepseek_v41.fp4_routed_expert.v1' and
                   n['workspace_bytes'] == 52480 for n in routed)
    with pytest.raises(MirageError):
        _validate_rank_plan(plans[0], 0, context.verified.inspection.layout_sha256,
                            layout.layout_sha256, physical,
                            source_lock=context.composition.source)
    with pytest.raises(MirageError):
        _validate_rank_plan(plans[1], 0, context.verified.inspection.layout_sha256,
                            layout.layout_sha256, physical,
                            source_lock=context.composition.source,
                            architecture_profile=NATIVE_1017_PROFILE)


def test_native_inputs_build_identity():
    from runtime.experiments.deepseek_v41.native_package import native_build_identity
    assert native_build_identity(load_native_expert_layout()) == {
        'compiler_id': 'mirage.deepseek_v41.fp4_direct.v1',
        'package_schema_version': 1, 'target_sm': 'sm_121',
        'kernel_id': 'deepseek_v41.fp4_routed_expert.v1',
        'quantization_id': 'fp4-e2m1-ue8m0-group32-v1',
        'kernel_layout_sha256': 'adf2142788fc99e43023cc1f76d5ef1f73bce8b39969d61352f59d29297026ad',
        'scratch_bytes': 52480, 'alignment': 4096,
    }


@pytest.mark.skipif(sys.platform != 'linux', reason='immutable publication requires Linux renameat2')
def test_native_inputs_closed_publication_and_patch_independence(native_inputs_context, tmp_path):
    context = native_inputs_context
    original = dict(context.verified.identities)
    outputs = []
    patched_recipe = mc.load_composition_recipe(Path(__file__).resolve().parents[1] /
        'configs/models/deepseek-v41-1017-native-drowzeys.json')
    tensors = (
        mc.ReplacementTensor('layers.10.attn.wo_b.scale', 'F8_E8M0', (160, 256), 4096, 40960),
        mc.ReplacementTensor('layers.10.attn.wo_b.weight', 'F8_E4M3', (5120, 8192), 45056, 41943040),
    )
    patched = replace(context.composition, recipe=patched_recipe,
        replacement=mc.ReplacementLock(mc.FileLock(patched_recipe.overlay.filename,
            41988096, patched_recipe.overlay.sha256), 'b' * 64, tensors))
    assert mc.parse_composition_lock(patched.to_dict()) == patched
    for name, composition in (('base', context.composition), ('patched', patched)):
        output = tmp_path / name
        manifest = stage.plan_composition_inputs(context.verified.root,
            composition=composition, tokenizer=context.tokenizer, output=output)
        assert set(manifest) == {'schema_version', 'kind', 'source', 'architecture_profile',
            'attention_profile', 'source_lock_sha256', 'positions', 'owners', 'files', 'model_executed'}
        assert set(manifest['files']) == {'source-lock.json', 'source-verification.json',
            'physical-manifest.json', 'kernel-layout.json', 'tokenizer.json',
            'rank0/plan.json', 'rank1/plan.json'}
        assert manifest['kind'] == 'deepseek-v41-native-stage-inputs'
        assert manifest['source_lock_sha256'] == context.composition.source.source_sha256
        assert manifest['attention_profile'] == 'flash_1017_v1'
        assert manifest['model_executed'] is False
        assert 'composition_sha256' not in manifest
        physical, plans, layout, identities = stage._load_inputs(
            context.verified, output, composition=composition)
        assert len(physical.experts) == 15360 and len(plans) == 2
        assert layout.block_bytes == 18800640 and len(identities) == 8
        outputs.append({str(p.relative_to(output)): p.read_bytes()
                        for p in output.rglob('*') if p.is_file()})
    assert outputs[0] == outputs[1]
    stage._check_files(context.verified.root, original)


@pytest.mark.parametrize('fault', ('rank0/plan.json', 'physical-manifest.json',
    'source-verification.json', 'source-lock.json', 'kernel-layout.json',
    'tokenizer.json', 'swapped-plan', 'extra-listed', 'extra-unlisted', 'symlink',
    'manifest-symlink', 'profile', 'source-lock-digest', 'composition-digest', 'schema-bool'))
def test_native_inputs_reject_rehashed_forgery(native_inputs_context, tmp_path, fault):
    context = native_inputs_context
    inputs = tmp_path / 'inputs'
    manifest = _freeze_private_native_inputs(context, inputs)
    if fault in ('profile', 'source-lock-digest', 'composition-digest', 'schema-bool'):
        key, value = {'profile': ('attention_profile', 'september_v1'),
                      'source-lock-digest': ('source_lock_sha256', 'a' * 64),
                      'composition-digest': ('composition_sha256', 'a' * 64),
                      'schema-bool': ('schema_version', True)}[fault]
        manifest[key] = value
    elif fault in ('extra-listed', 'extra-unlisted'):
        (inputs / 'unexpected.json').write_bytes(b'{}')
        if fault == 'extra-listed':
            manifest['files']['unexpected.json'] = stage._sha(inputs / 'unexpected.json')
    elif fault in ('symlink', 'manifest-symlink'):
        name = 'tokenizer.json' if fault == 'symlink' else 'build-inputs.json'
        path = inputs / name
        target = tmp_path / 'aliased-input'
        path.replace(target)
        path.symlink_to(target)
    else:
        name = 'rank0/plan.json' if fault == 'swapped-plan' else fault
        path = inputs / name
        if fault == 'swapped-plan':
            path.write_bytes((inputs / 'rank1/plan.json').read_bytes())
        elif fault == 'tokenizer.json':
            path.write_bytes(b'wrong tokenizer')
        elif fault == 'source-lock.json':
            path.write_bytes(path.read_bytes() + b' ')
        else:
            value = json.loads(path.read_bytes())
            value['tampered'] = True
            stage._put(path, value)
        manifest['files'][name] = stage._sha(path)
    if fault != 'manifest-symlink':
        stage._put(inputs / 'build-inputs.json', manifest)
    with pytest.raises(MirageError):
        stage._load_inputs(context.verified, inputs, composition=context.composition)


def test_native_inputs_revalidate_real_frozen_files(native_inputs_context, tmp_path):
    context = native_inputs_context
    inputs = tmp_path / 'inputs'
    _freeze_private_native_inputs(context, inputs)
    physical, plans, layout, identities = stage._load_inputs(
        context.verified, inputs, composition=context.composition)
    assert len(physical.experts) == 15360 and set(plans) == {0, 1}
    assert layout.workspace_bytes_per_token == 52480 and len(identities) == 8


@pytest.mark.parametrize('spelling', ('same', 'nested', 'ancestor', 'output_alias', 'input_alias', 'dotdot'))
def test_native_inputs_overlap_rejected_before_admission(tmp_path, monkeypatch, spelling):
    source = tmp_path / 'source'
    source.mkdir()
    payload = source / 'immutable.bin'
    payload.write_bytes(b'private immutable bytes')
    before = (stage._identity(payload), payload.read_bytes())
    if spelling == 'same': output = source
    elif spelling == 'ancestor': output = tmp_path
    elif spelling == 'output_alias':
        alias = tmp_path / 'alias'; alias.symlink_to(source, target_is_directory=True)
        output = alias / 'uncreated/output'
    elif spelling == 'input_alias':
        alias = tmp_path / 'alias'; alias.symlink_to(source, target_is_directory=True)
        source = alias; output = tmp_path / 'source/uncreated/output'
    elif spelling == 'dotdot':
        detour = tmp_path / 'detour'; detour.mkdir()
        output = detour / '../source/uncreated/output'
    else: output = source / 'uncreated/output'
    def forbidden(*args, **kwargs):
        pytest.fail('overlap reached expensive source admission')
    monkeypatch.setattr(stage, 'load_composition_source', forbidden, raising=False)
    with pytest.raises(MirageError, match='output.*overlap'):
        stage.plan_composition_inputs(source, composition=None,
            tokenizer=tmp_path / 'tokenizer', output=output)
    assert (stage._identity(payload), payload.read_bytes()) == before
    assert not (source / 'uncreated').exists()


@pytest.mark.parametrize('fault', ('hf_quant_config.json', 'headers', 'selected-source', 'tokenizer'))
def test_native_inputs_recheck_source_after_writes(native_inputs_context, tmp_path, monkeypatch, fault):
    context = native_inputs_context
    original_put = stage._put
    def mutate(path, value):
        original_put(path, value)
        if path.name == 'build-inputs.json':
            if fault in ('hf_quant_config.json', 'headers'):
                (context.verified.root / fault).symlink_to('missing-forbidden-target')
            elif fault == 'selected-source':
                (context.verified.root / 'model.safetensors').write_bytes(b'changed source')
            else:
                context.tokenizer.write_bytes(b'changed tokenizer')
    monkeypatch.setattr(stage, '_put', mutate)
    output = tmp_path / 'output'
    with pytest.raises(MirageError, match='native source must not contain|changed'):
        stage.plan_composition_inputs(context.verified.root, composition=context.composition,
                                      tokenizer=context.tokenizer, output=output)
    assert not output.exists()
    assert not list(tmp_path.glob('.output.*'))


def test_nvfp4_inputs_entry_rejects_native_lock(native_inputs_context, tmp_path):
    context = native_inputs_context
    with pytest.raises(MirageError, match='Nvfp4SourceLock'):
        stage.plan_nvfp4_stage_inputs(context.verified.root,
            layout=tmp_path / 'absent-layout', tokenizer=context.tokenizer,
            source_lock=context.composition.source, output=tmp_path / 'nv-inputs')
    assert not (tmp_path / 'nv-inputs').exists()

# Task 3 exercises real direct bytes independently of public source admission.
def test_native_compiler_preserves_six_actual_source_operands(tmp_path):
    from test_deepseek_v41_fp4 import fixture
    from mirage.adapters.deepseek_v41_fp4 import DeepseekV41Fp4ExpertBlockCompiler
    from mirage.source_reader import SourceTensorReader
    source = tmp_path / 'source'
    _, _, contract, physical, tensors = fixture(source)
    block = physical.experts[0]
    with SourceTensorReader.for_expert_blocks(source, physical, (block,)) as reader:
        result = DeepseekV41Fp4ExpertBlockCompiler(contract)(block, reader)
    names = [f'layers.0.ffn.experts.0.w{p}.{k}'
             for p in (1, 2, 3) for k in ('weight', 'scale')]
    assert result.payload == b''.join(tensors[n][2] for n in names)
    assert len(result.tensors) == 6
    assert all(v.sha256 == v.sources[0].sha256 for v in result.tensors)


@pytest.fixture
def native_direct_expert(tmp_path):
    import struct
    from test_deepseek_v41_fp4 import fixture
    from mirage.inspection import inspect_model
    from mirage.adapters.deepseek_v41_fp4 import (
        inspect_deepseek_v41_fp4_experts, DeepseekV41Fp4ExpertBlockCompiler)
    from mirage.ownership import plan_expert_ownership
    from mirage.physical import build_physical_manifest
    from mirage.execution_build import compile_execution_package
    from runtime.experiments.deepseek_v41 import native_package as native
    config, *_ = fixture(tmp_path / 'tiny')
    config['text_config'].update(hidden_size=5120, moe_intermediate_size=2304,
        n_routed_experts=1, num_experts_per_tok=1)
    source = tmp_path / 'direct-source'; source.mkdir()
    layout = load_native_expert_layout()
    header, payload = {}, bytearray()
    for i, view in enumerate(layout.views):
        projection, kind, _ = view.role.split('_')
        name = f'layers.0.ffn.experts.0.{projection}.{"weight" if kind == "weight" else "scale"}'
        shape = list(view.shape)
        if kind == 'weight': shape[1] //= 2
        header[name] = dict(dtype='I8' if kind == 'weight' else 'F8_E8M0',
            shape=shape, data_offsets=[len(payload), len(payload) + view.length])
        payload.extend(bytes([17 + i]) * view.length)
    raw = json.dumps(header, separators=(',', ':')).encode(); raw += b' ' * (-len(raw) % 8)
    (source / 'model.safetensors').write_bytes(struct.pack('<Q', len(raw)) + raw + payload)
    stage._put(source / 'config.json', config)
    stage._put(source / 'model.safetensors.index.json', dict(
        metadata={'total_size': len(payload)}, weight_map={n: 'model.safetensors' for n in header}))
    inspection = inspect_model(source, hash_router=False)
    expert = inspect_deepseek_v41_fp4_experts(config, inspection)
    physical = build_physical_manifest(inspection, plan_expert_ownership(inspection, ('rank0',)))
    verified = SimpleNamespace(inspection=inspection, contract=SimpleNamespace(
        expert=expert, config_canonical_sha256=expert.config_canonical_sha256))
    output = tmp_path / 'direct-experts'
    result = compile_execution_package(physical, source, output, owner='rank0',
        experts=(physical.experts[0].expert,), contract=native.native_execution_contract(verified, layout),
        compile_block=DeepseekV41Fp4ExpertBlockCompiler(expert))
    return SimpleNamespace(source=source, physical=physical, layout=layout,
        output=output, index=result.to_dict(), verified=verified)


def test_native_production_shaped_compiler_matches_registered_views(native_direct_expert):
    from runtime.experiments.deepseek_v41 import native_package as native
    from mirage.package import verify_execution_package
    c = native_direct_expert
    block = c.index['blocks'][0]
    assert [{k: v for k, v in view.items() if k not in ('sha256', 'sources')}
            for view in block['tensors']] == c.layout.to_dict()['views']
    assert block['useful_bytes'] == block['stored_bytes'] == 18_800_640
    assert block['padding_bytes'] == 0
    native.verify_native_expert_views(c.source, c.index, c.physical, c.layout,
                                     c.output / 'experts.pack')
    assert verify_execution_package(c.output).verified_tensor_views == 6


@pytest.mark.parametrize('role', range(6))
@pytest.mark.parametrize('fault', ('coordinate', 'resealed-payload', 'source-hash', 'shape', 'stride', 'abi-float'))
def test_native_expert_rejects_source_view_substitution(native_direct_expert, role, fault):
    from runtime.experiments.deepseek_v41 import native_package as native
    from mirage.package import verify_execution_package
    c = native_direct_expert
    block = c.index['blocks'][0]; view = block['tensors'][role]
    if fault == 'coordinate': view['sources'][0]['offset'] += 1
    elif fault == 'source-hash': view['sources'][0]['sha256'] = 'a' * 64
    elif fault == 'shape': view['shape'][0] += 1
    elif fault == 'stride': view['element_strides'][0] += 1
    elif fault == 'abi-float': view['shape'][0] = float(view['shape'][0])
    else:
        path = c.output / 'experts.pack'; raw = bytearray(path.read_bytes())
        raw[view['block_offset']] ^= 1; path.write_bytes(raw)
        digest = hashlib.sha256(raw[view['block_offset']:view['block_offset']+view['length']]).hexdigest()
        view['sha256'] = view['sources'][0]['sha256'] = digest
        block['sha256'] = c.index['pack_sha256'] = hashlib.sha256(raw).hexdigest()
        stage._put(c.output / 'index.json', c.index)
        # Generic integrity alone accepts this internally consistent forgery.
        assert verify_execution_package(c.output).verified_tensor_views == 6
    with pytest.raises(MirageError):
        native.verify_native_expert_views(c.source, c.index, c.physical, c.layout,
                                         c.output / 'experts.pack')


@pytest.mark.parametrize('rank', (0, 1))
def test_native_producer_identity_at_real_compiler_boundary(native_inputs_context, tmp_path, monkeypatch, rank):
    from mirage.adapters.deepseek_v41_fp4 import DeepseekV41Fp4ExpertBlockCompiler
    from runtime.experiments.deepseek_v41.nvfp4 import build_package as producer
    c = native_inputs_context; inputs = tmp_path / 'inputs'
    _freeze_private_native_inputs(c, inputs)
    observed = stage._observe(c.verified.root, [f.path for f in c.composition.source.files])
    def boundary(physical, source, output, **kwargs):
        identity = stage._json(output.parent / 'package-identity.json', 'identity')
        assert identity['kind'] == 'deepseek-v41-native-rank-package'
        assert identity['architecture_profile'] == NATIVE_1017_PROFILE
        assert identity['attention_profile'] == 'flash_1017_v1'
        assert identity['source_lock_sha256'] == c.composition.source.source_sha256
        assert identity['plan_sha256'] == stage._sha(inputs / f'rank{rank}/plan.json')
        assert identity['physical_manifest_sha256'] == stage._sha(inputs / 'physical-manifest.json')
        assert identity['source_receipt_sha256'] == hashlib.sha256(mc.source_receipt_bytes(c.composition.source)).hexdigest()
        assert identity['build_identity_sha256'] == stage._sha_value({
            'compiler_id': 'mirage.deepseek_v41.fp4_direct.v1', 'package_schema_version': 1,
            'target_sm': 'sm_121', 'kernel_id': 'deepseek_v41.fp4_routed_expert.v1',
            'quantization_id': 'fp4-e2m1-ue8m0-group32-v1',
            'kernel_layout_sha256': 'adf2142788fc99e43023cc1f76d5ef1f73bce8b39969d61352f59d29297026ad',
            'scratch_bytes': 52480, 'alignment': 4096})
        assert not ({'gate_sha256', 'quantization_metadata_sha256', 'toolchain_sha256',
            'cutlass_sha256', 'cutlass_revision', 'controller_provenance_sha256',
            'controller_source_receipt_sha256', 'source_tree_sha256', 'source_metadata_sha256'} & identity.keys())
        assert len(kwargs['experts']) == 7680
        assert all(e.expert_id // 192 == rank for e in kwargs['experts'])
        assert isinstance(kwargs['compile_block'], DeepseekV41Fp4ExpertBlockCompiler)
        build = kwargs['contract']
        assert build.compiler_id == 'mirage.deepseek_v41.fp4_direct.v1'
        assert build.quantization == {'method': 'fp4', 'weight': 'e2m1-packed', 'scale': 'e8m0',
            'group_size': 32, 'online_repack': False, 'layout_sha256': c_layout.layout_sha256,
            'source_layout_sha256': c.verified.inspection.layout_sha256}
        assert build.workspace == {'bytes_per_token': 52480, 'max_tokens': 1}
        raise MirageError('private native compiler sentinel')
    c_layout = load_native_expert_layout()
    monkeypatch.setattr(producer, 'compile_execution_package', boundary)
    output = tmp_path / 'native-package'
    with pytest.raises(MirageError, match='private native compiler sentinel'):
        producer.build_composition_experts(c.verified.root, inputs=inputs,
            composition=c.composition, rank=rank, output=output)
    assert not output.exists() and not list(tmp_path.glob('.native-package.*'))
    stage._check_files(c.verified.root, observed)


@pytest.mark.parametrize('protected', ('source', 'inputs'))
def test_native_expert_output_overlap_rejected_before_admission(tmp_path, monkeypatch, protected):
    from runtime.experiments.deepseek_v41.nvfp4 import build_package as producer
    def forbidden(*args, **kwargs): pytest.fail('overlap reached source admission')
    monkeypatch.setattr(stage, 'load_composition_source', forbidden)
    source, inputs = tmp_path / 'source', tmp_path / 'inputs'
    with pytest.raises(MirageError, match='output.*overlap'):
        producer.build_composition_experts(source, inputs=inputs, composition=None,
            rank=0, output=(source if protected == 'source' else inputs) / 'out')


@pytest.fixture
def native_admission_metadata(native_inputs_context, tmp_path):
    """Full rank metadata only; the byte-verifier sentinel forbids payload use."""
    from dataclasses import asdict
    from runtime.experiments.deepseek_v41 import native_package as native
    c = native_inputs_context
    inputs = tmp_path / 'inputs'; _freeze_private_native_inputs(c, inputs)
    physical, plans, layout, _ = stage._load_inputs(c.verified, inputs, composition=c.composition)
    package = tmp_path / 'package'
    identity = native.native_producer_identity(c.verified, inputs, 0, physical,
        plans[0], layout, composition=c.composition)
    for name, value in {
        'package-identity.json': identity,
        'inputs/resident-inputs.json': native._resident_inputs(c.verified, 0, plans[0], layout),
        'publication.json': {'atomic': True, 'identity_sha256': stage._sha_value(identity), 'experts': 7680},
        'memory-receipt.json': {'logical_source_bytes': sum(f.bytes for f in c.composition.source.files),
            'stored_block_bytes': 144388915200, 'useful_block_bytes': 144388915200,
            'arena_slot_bytes': 18800640, 'layout_slot_bytes': 18800640,
            'scratch_bytes': 52480, 'padding_bytes': 0},
    }.items(): stage._put(package / name, value)
    (package / 'source-receipt.json').write_bytes(mc.source_receipt_bytes(c.composition.source))
    (package / 'plan.json').write_bytes((inputs / 'rank0/plan.json').read_bytes())
    (package / 'inputs/physical-manifest.json').write_bytes((inputs / 'physical-manifest.json').read_bytes())
    portable = physical.to_dict(); portable.pop('source')
    index = dict(asdict(native.native_execution_contract(c.verified, layout)),
        schema_version=1, model_id=MODEL, revision=REVISION,
        source_layout_sha256=c.verified.inspection.layout_sha256,
        source_manifest_sha256=stage._sha_value(portable), owner='rank0',
        arena_slot_bytes=18800640, data_bytes=144388915200,
        pack_bytes=144388915200, padding_bytes=0,
        blocks=[{'layer_id': l, 'expert_id': e} for l in range(40) for e in range(192)])
    stage._put(package / 'experts/index.json', index)
    (package / 'experts/experts.pack').write_bytes(b'private metadata sentinel; not a real rank pack')
    return SimpleNamespace(context=c, inputs=inputs, physical=physical, plan=plans[0],
                           layout=layout, package=package, index=index)


@pytest.mark.parametrize('fault', ('none', 'compiler_id', 'kernel_id', 'workspace',
    'quantization', 'source_manifest_sha256', 'alignment', 'owner', 'missing-block',
    'wrong-rank-block', 'duplicate-block', 'receipt-bytes', 'identity-extra',
    'publication', 'memory-receipt', 'identity-schema-bool', 'quantization-float'))
def test_native_expert_admission_rejects_resealed_metadata(native_admission_metadata, monkeypatch, fault):
    from runtime.experiments.deepseek_v41 import native_package as native
    c = native_admission_metadata
    if fault in ('compiler_id', 'kernel_id', 'source_manifest_sha256', 'alignment', 'owner'):
        c.index[fault] = {'compiler_id': 'mirage.deepseek_v41.nvfp4.v1', 'kernel_id': 'wrong',
            'source_manifest_sha256': 'a' * 64, 'alignment': 8192, 'owner': 'rank1'}[fault]
    elif fault == 'workspace': c.index['workspace']['bytes_per_token'] = 1
    elif fault == 'quantization-float': c.index['quantization']['group_size'] = 32.0
    elif fault == 'quantization': c.index['quantization']['online_repack'] = True
    elif fault == 'missing-block': c.index['blocks'].pop()
    elif fault == 'wrong-rank-block': c.index['blocks'][0]['expert_id'] = 192
    elif fault == 'duplicate-block': c.index['blocks'][0] = c.index['blocks'][1]
    elif fault == 'receipt-bytes':
        path = c.package / 'source-receipt.json'; path.write_bytes(path.read_bytes() + b' ')
    elif fault == 'identity-schema-bool':
        path = c.package / 'package-identity.json'; value = stage._json(path, 'identity')
        value['schema_version'] = True; stage._put(path, value)
    elif fault == 'identity-extra':
        path = c.package / 'package-identity.json'; value = stage._json(path, 'identity')
        value['gate_sha256'] = None; stage._put(path, value)
        stage._put(c.package / 'publication.json', {'atomic': True,
            'identity_sha256': stage._sha_value(value), 'experts': 7680})
    elif fault == 'publication':
        stage._put(c.package / 'publication.json', {'atomic': True, 'experts': 7680})
    elif fault == 'memory-receipt':
        path = c.package / 'memory-receipt.json'; value = stage._json(path, 'memory')
        value['host_headroom_bytes'] = 1; stage._put(path, value)
    stage._put(c.package / 'experts/index.json', c.index)
    def sentinel(*args): raise MirageError('private full-rank byte verifier sentinel')
    monkeypatch.setattr(native, 'verify_native_expert_views', sentinel)
    with pytest.raises(MirageError) as exc:
        stage._expert_admission(c.context.verified, c.inputs, c.package, 0, c.physical,
            c.plan, c.layout, composition=c.context.composition)
    assert ('private full-rank byte verifier sentinel' in str(exc.value)) == (fault == 'none')


def test_native_expert_writer_preserves_raw_receipt_bytes(native_direct_expert, tmp_path):
    from mirage.adapters.deepseek_v41_fp4 import DeepseekV41Fp4ExpertBlockCompiler
    from runtime.experiments.deepseek_v41.nvfp4 import build_package as producer
    from runtime.experiments.deepseek_v41 import native_package as native
    c = native_direct_expert; candidate = tmp_path / 'candidate'; candidate.mkdir()
    physical_path, plan_path = tmp_path / 'physical.json', tmp_path / 'plan.json'
    stage._put(physical_path, c.physical.to_dict()); plan_path.write_bytes(b'{"private":true}\n')
    raw_receipt = b'{ "private_raw_receipt" : true }\n\n'
    before = stage._observe(c.source, [p.name for p in c.source.iterdir()])
    producer._emit_candidate(candidate, source=c.source, physical=c.physical,
        physical_path=physical_path, plan_path=plan_path, rank=0,
        requested=(c.physical.experts[0].expert,), identity={'private': True}, resident_inputs={},
        build=native.native_execution_contract(c.verified, c.layout),
        compiler=DeepseekV41Fp4ExpertBlockCompiler(c.verified.contract.expert),
        layout_slot_bytes=c.layout.block_bytes, scratch_bytes=c.layout.workspace_bytes_per_token,
        logical_source_bytes=18800640, receipt_bytes=raw_receipt, native=True)
    assert (candidate / 'source-receipt.json').read_bytes() == raw_receipt
    assert (candidate / 'plan.json').read_bytes() == plan_path.read_bytes()
    assert (candidate / 'experts/experts.pack').read_bytes() == (c.output / 'experts.pack').read_bytes()
    assert stage._json(candidate / 'memory-receipt.json', 'memory') == {
        'logical_source_bytes': 18800640, 'stored_block_bytes': 18800640,
        'useful_block_bytes': 18800640, 'arena_slot_bytes': 18800640,
        'layout_slot_bytes': 18800640, 'scratch_bytes': 52480, 'padding_bytes': 0}
    stage._check_files(c.source, before)


@pytest.mark.parametrize('fault', ('hf_quant_config.json', 'headers', 'source', 'input'))
def test_native_expert_rechecks_after_long_work(native_inputs_context, tmp_path, monkeypatch, fault):
    from runtime.experiments.deepseek_v41.nvfp4 import build_package as producer
    c = native_inputs_context; inputs = tmp_path / 'inputs'
    _freeze_private_native_inputs(c, inputs)
    def emit(candidate, **kwargs):
        (candidate / 'private').write_bytes(b'candidate before final checks')
        if fault in ('hf_quant_config.json', 'headers'):
            (c.verified.root / fault).symlink_to('missing-forbidden-target')
        elif fault == 'source': (c.verified.root / 'model.safetensors').write_bytes(b'changed source')
        else: (inputs / 'tokenizer.json').write_bytes(b'changed input')
    # No 144GB payload is emitted by this private post-compile boundary test.
    monkeypatch.setattr(producer, '_emit_candidate', emit)
    monkeypatch.setattr(stage, '_expert_admission', lambda *a, **k: None)
    output = tmp_path / 'output'
    with pytest.raises(MirageError, match='native source must not contain|changed'):
        producer.build_composition_experts(c.verified.root, inputs=inputs,
            composition=c.composition, rank=0, output=output)
    assert not output.exists() and not list(tmp_path.glob('.output.*'))


@pytest.mark.parametrize('race', (False, True))
def test_native_expert_atomic_publisher_boundary(native_inputs_context, tmp_path, monkeypatch, race):
    from runtime.experiments.deepseek_v41.nvfp4 import build_package as producer
    c = native_inputs_context; inputs = tmp_path / 'inputs'
    _freeze_private_native_inputs(c, inputs)
    output = tmp_path / 'output'
    source_before = dict(c.verified.identities)
    input_before = stage._observe(inputs, [str(p.relative_to(inputs)) for p in inputs.rglob('*') if p.is_file()])
    def emit(candidate, **kwargs):
        (candidate / 'private').write_bytes(b'fully built private publisher fixture')
        if race:
            output.mkdir(); (output / 'sentinel').write_bytes(b'concurrent owner')
    monkeypatch.setattr(producer, '_emit_candidate', emit)
    monkeypatch.setattr(stage, '_expert_admission', lambda *a, **k: None)
    if sys.platform == 'linux' and not race:
        identity = producer.build_composition_experts(c.verified.root, inputs=inputs,
            composition=c.composition, rank=0, output=output)
        assert identity['kind'] == 'deepseek-v41-native-rank-package'
        assert (output / 'private').read_bytes() == b'fully built private publisher fixture'
    else:
        with pytest.raises(MirageError, match='appeared during publication|requires Linux renameat2'):
            producer.build_composition_experts(c.verified.root, inputs=inputs,
                composition=c.composition, rank=0, output=output)
        if race:
            assert {p.name for p in output.iterdir()} == {'sentinel'}
            assert (output / 'sentinel').read_bytes() == b'concurrent owner'
        else: assert not output.exists()
    assert not list(tmp_path.glob('.output.*'))
    stage._check_files(c.verified.root, source_before); stage._check_files(inputs, input_before)


def test_nvfp4_expert_entry_rejects_native_lock(native_inputs_context, tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import build_package as producer
    c = native_inputs_context
    with pytest.raises(MirageError, match='Nvfp4SourceLock'):
        producer.build_package(c.verified.root, tmp_path / 'absent-layout', 0, tmp_path / 'out',
                               source_lock=c.composition.source)


@pytest.mark.parametrize('mutation', ('same-bytes-replacement', 'in-place-change'))
def test_native_expert_retains_source_file_identity(native_direct_expert, tmp_path, monkeypatch, mutation):
    from mirage.io_reader import BufferedPreadReader
    from runtime.experiments.deepseek_v41 import native_package as native
    c = native_direct_expert; original = BufferedPreadReader.read_exact
    last = c.physical.experts[0].tensors[-1]
    def mutate(reader, offset, length, name):
        raw = original(reader, offset, length, name)
        assert length <= 8 * 1024 * 1024
        if reader.path == c.source / last.shard and offset == last.offset:
            if mutation == 'same-bytes-replacement':
                replacement = tmp_path / 'replacement'; replacement.write_bytes(reader.path.read_bytes())
                replacement.replace(reader.path)
            else:
                with reader.path.open('r+b') as stream:
                    stream.seek(last.offset); stream.write(b'changed')
        return raw
    monkeypatch.setattr(BufferedPreadReader, 'read_exact', mutate)
    with pytest.raises(MirageError, match='changed'):
        native.verify_native_expert_views(c.source, c.index, c.physical, c.layout,
                                         c.output / 'experts.pack')


def test_common_expert_writer_preserves_legacy_document_bytes(tmp_path):
    from test_deepseek_v41_fp4 import fixture
    from mirage.adapters.deepseek_v41_fp4 import DeepseekV41Fp4ExpertBlockCompiler
    from mirage.execution_build import ExecutionBuildContract
    from runtime.experiments.deepseek_v41.nvfp4 import build_package as producer
    source = tmp_path / 'source'
    from mirage.physical import build_physical_manifest
    from mirage.ownership import plan_expert_ownership
    _, inspection, contract, _, _ = fixture(source)
    physical = build_physical_manifest(inspection, plan_expert_ownership(inspection, ('rank0',)))
    physical_path, plan_path = tmp_path / 'physical.json', tmp_path / 'plan.json'
    stage._put(physical_path, physical.to_dict()); plan_path.write_bytes(b'{"plan":"original"}\n')
    candidate = tmp_path / 'candidate'; candidate.mkdir()
    build = ExecutionBuildContract('legacy-fixture', 'fixture', 'experts',
        contract.config_canonical_sha256, 'sm_121', 'fixture.kernel.v1', 1,
        'fp4-e2m1-ue8m0-group32-v1', {}, {'bytes_per_token': 1536, 'max_tokens': 1})
    producer._emit_candidate(candidate, source=source, physical=physical,
        physical_path=physical_path, plan_path=plan_path, rank=0,
        requested=(physical.experts[0].expert,), identity={'legacy': True},
        resident_inputs={'kind': 'deepseek-v41-rank-resident-inputs'}, build=build,
        compiler=DeepseekV41Fp4ExpertBlockCompiler(contract), layout_slot_bytes=4096,
        scratch_bytes=1536, logical_source_bytes=3264, receipt_bytes=b'original raw receipt\n')
    assert (candidate / 'memory-receipt.json').read_bytes() == (
        b'{\n  "arena_slot_bytes": 4096,\n  "host_headroom_bytes": 8589934592,\n'
        b'  "layout_slot_bytes": 4096,\n  "logical_source_bytes": 3264,\n'
        b'  "padding_bytes": 832,\n  "scratch_bytes": 1536,\n'
        b'  "stored_block_bytes": 4096,\n  "useful_block_bytes": 3264\n}\n')
    assert (candidate / 'package-identity.json').read_bytes() == b'{\n  "legacy": true\n}\n'
    assert (candidate / 'inputs/resident-inputs.json').read_bytes() == (
        b'{\n  "kind": "deepseek-v41-rank-resident-inputs"\n}\n')
    assert (candidate / 'source-receipt.json').read_bytes() == b'original raw receipt\n'
    assert (candidate / 'plan.json').read_bytes() == b'{"plan":"original"}\n'


def test_native_expert_identity_ignores_optional_patch(native_admission_metadata):
    from runtime.experiments.deepseek_v41 import native_package as native
    c = native_admission_metadata
    recipe = mc.load_composition_recipe(Path(__file__).resolve().parents[1] /
        'configs/models/deepseek-v41-1017-native-drowzeys.json')
    patched = replace(c.context.composition, recipe=recipe,
        replacement=mc.ReplacementLock(mc.FileLock(recipe.overlay.filename,
            41988096, recipe.overlay.sha256), 'b' * 64, (
                mc.ReplacementTensor('layers.10.attn.wo_b.scale', 'F8_E8M0', (160, 256), 4096, 40960),
                mc.ReplacementTensor('layers.10.attn.wo_b.weight', 'F8_E4M3', (5120, 8192), 45056, 41943040))))
    assert mc.parse_composition_lock(patched.to_dict()) == patched
    identity = native.native_producer_identity(c.context.verified, c.inputs, 0,
        c.physical, c.plan, c.layout, composition=patched)
    assert identity == stage._json(c.package / 'package-identity.json', 'base identity')
    assert not ({'composition_sha256', 'overlay_sha256', 'replacement_sha256'} & identity.keys())


# Private literal bytes retain all ordinary-file and hash-reader checks.
from runtime.experiments.deepseek_v41 import native_package as native
from runtime.experiments.deepseek_v41.nvfp4 import stage, literals
from runtime.experiments.deepseek_v41.full_target_build import build_package as legacy_literals
from mirage.errors import MirageError

@pytest.fixture
def literal_files(tmp_path, monkeypatch, native_metadata):
    source = tmp_path/'literal-source'
    inference = source/'inference'
    inference.mkdir(parents=True)
    cfg = {
        'rope_head_dim':64, 'compress_rope_theta':160000, 'rope_factor':16,
        'original_seq_len':65536, 'beta_fast':32, 'beta_slow':1,
        'engram_layer_ids':[1,14], 'engram_max_ngram_size':4, 'engram_n_heads':8,
        'engram_num_embeddings':[384006168,384016682], 'vocab_size':129280,
        'engram_pad_id':2, 'engram_compressed_vocab_size':99092,
    }
    payloads = {'inference/config.json': json.dumps(cfg).encode(),
                'inference/kernel.py': b'# private inert kernel source\n',
                'inference/engram.py': b'# private inert engram source\n'}
    for name, raw in payloads.items():
        (source/name).write_bytes(raw)
    monkeypatch.setattr(native, '_LITERAL_SOURCE_SHA256',
        {name:hashlib.sha256(raw).hexdigest() for name,raw in payloads.items()})
    evidence = tmp_path/'evidence'
    literals.prepare_fixtures(evidence)
    # Keep the real small literal payloads, with a distinctly private pinned
    # receipt matching the inert private source above. Production pins stay fixed.
    hash_receipt = evidence/'native-engram-hash/oracle/receipt.json'
    hash_doc = json.loads(hash_receipt.read_bytes())
    hash_doc['engram_source_sha256'] = hashlib.sha256(payloads['inference/engram.py']).hexdigest()
    hash_raw = (json.dumps(hash_doc,sort_keys=True)+'\n').encode()
    hash_receipt.write_bytes(hash_raw)
    hash_pin = hashlib.sha256(hash_raw).hexdigest()
    monkeypatch.setattr(legacy_literals, 'HASH_RECEIPT_SHA', hash_pin)
    monkeypatch.setattr(stage, 'HASH_RECEIPT_SHA', hash_pin)
    rope = tmp_path/'rope.bin'
    rope.write_bytes(b'private finite rope bytes')
    monkeypatch.setattr(native, '_ROPE_BYTES', rope.stat().st_size)
    monkeypatch.setattr(native, '_ROPE_SHA256', hashlib.sha256(rope.read_bytes()).hexdigest())
    receipt = {'schema_version':1, 'kind':'deepseek-v41-compressed-rope-literal',
               'positions':1048576, 'row_bytes':256, 'bytes':rope.stat().st_size,
               'sha256':hashlib.sha256(rope.read_bytes()).hexdigest(),
               'device':'private fixture', 'torch':'private fixture', 'cuda':'private fixture',
               'source':'retained-original-generator'}
    receipt_path = rope.with_name(rope.name+'.json')
    receipt_raw = (json.dumps(receipt,sort_keys=True)+'\n').encode()
    receipt_path.write_bytes(receipt_raw)
    def read_private(e, r):
        data = stage._hash_literals(e)
        data['resident.rope.compressed'] = r.read_bytes()
        return data, {'rope_receipt':json.loads(receipt_path.read_bytes())}
    monkeypatch.setattr(stage, '_load_literals', read_private)
    lock = SimpleNamespace(source_sha256='a'*64, config_sha256=native_metadata.contract.config_canonical_sha256,
                           model_id=MODEL, revision=REVISION, tokenizer_sha256=TOKENIZER)
    verified = SimpleNamespace(root=source, contract=native_metadata.contract)
    return SimpleNamespace(source=source, evidence=evidence, rope=rope, receipt_path=receipt_path,
        receipt_raw=receipt_raw, receipt_sha=hashlib.sha256(receipt_raw).hexdigest(),
        verified=verified, lock=lock)

@pytest.mark.parametrize('fault', (
    'receipt_raw_sha', 'rope_full_sha', 'kernel_source_sha',
    'engram_source_sha', 'inference_config_sha', 'tokenizer_sha',
    'rope_semantics', 'engram_semantics', 'hash_literal_bytes', 'source_lock_config',
))
def test_literal_reuse_rejects_changed_authority(literal_files, fault):
    f = literal_files
    files = {'receipt_raw_sha': f.receipt_path, 'rope_full_sha': f.rope,
             'kernel_source_sha': f.source/'inference/kernel.py',
             'engram_source_sha': f.source/'inference/engram.py',
             'inference_config_sha': f.source/'inference/config.json',
             'hash_literal_bytes': f.evidence/'native-engram-hash/oracle/token_map.i32'}
    if fault in files:
        path = files[fault]
        path.write_bytes(path.read_bytes()+b'!')
    elif fault == 'tokenizer_sha':
        f.lock.tokenizer_sha256 = '0'*64
    elif fault == 'source_lock_config':
        f.lock.config_sha256 = '0' * 64
    elif fault == 'rope_semantics':
        f.verified.contract = replace(f.verified.contract, rope_factor=15)
    else:
        f.verified.contract = replace(f.verified.contract, engram_max_ngram_size=3)
    with pytest.raises(MirageError):
        native.verify_native_literal_inputs(f.verified, f.lock, evidence=f.evidence,
            rope_literal=f.rope, receipt_sha256=f.receipt_sha)

def test_literal_reuse_preserves_original_receipt_bytes(literal_files):
    f = literal_files
    _, provenance, originals = native.verify_native_literal_inputs(
        f.verified, f.lock, evidence=f.evidence, rope_literal=f.rope,
        receipt_sha256=f.receipt_sha)
    assert originals['literal-inputs/rope-generation-receipt.json'] == f.receipt_raw
    assert provenance['generator_executed'] is False
    assert provenance['source_lock_sha256'] == f.lock.source_sha256
    assert provenance['config_sha256'] == f.lock.config_sha256
    assert provenance['kernel_layout_sha256'] == load_native_expert_layout().layout_sha256
    assert provenance['original_generator_provenance']['rope_receipt'] == json.loads(f.receipt_raw)


def test_native_literal_metadata_matches_registered_config_and_original_hash(native_metadata):
    cfg = json.loads((Path(__file__).resolve().parents[1] /
        'src/mirage/adapters/profiles/deepseek_v41_flash_1017_native_config.json').read_bytes())['text_config']
    c = native_metadata.contract
    receipt = json.loads((Path(__file__).parent / 'fixtures/deepseek_v41_engram_hash/receipt.json').read_bytes())
    assert (c.rope_head_dim, c.compress_rope_theta, c.rope_factor,
        c.rope_original_seq_len, c.rope_beta_fast, c.rope_beta_slow) == (
        cfg['qk_rope_head_dim'], cfg['compress_rope_theta'], cfg['rope_scaling']['factor'],
        cfg['rope_scaling']['original_max_position_embeddings'],
        cfg['rope_scaling']['beta_fast'], cfg['rope_scaling']['beta_slow']) == (64, 160000, 16, 65536, 32, 1)
    assert list(c.engram_layer_ids) == cfg['engram_layer_ids'] == receipt['contract']['layer_ids']
    assert list(c.engram_num_embeddings) == cfg['engram_num_embeddings'] == [384006168, 384016682]
    assert c.engram_n_heads == cfg['engram_n_heads'] == receipt['contract']['heads'] == 8
    assert c.engram_max_ngram_size == cfg['engram_max_ngram_size'] == receipt['contract']['max_ngram_size'] == 4
    assert c.vocab_size == cfg['vocab_size'] == receipt['artifacts']['token_map']['shape'][0] == 129280
    assert cfg['engram_pad_token_id'] == receipt['contract']['pad_compressed_id'] == 2
    assert cfg['engram_compressed_vocab_size'] == receipt['contract']['compressed_vocab_size'] == 99092


@pytest.fixture
def native_private_stage(tmp_path, monkeypatch, literal_files, native_inputs_context):
    import shutil
    from test_deepseek_v41_nvfp4_stage import private_fixture
    verified, plans, producers, _, closure, values = private_fixture(tmp_path / 'resident-fixture')
    f = literal_files; c = native_inputs_context
    shutil.copytree(f.source / 'inference', verified.root / 'inference')
    # Explicit private metadata replacement: public full-source admission cannot
    # accept this tiny closure. Real source reads, TP transforms and assembly run.
    records = tuple(replace(r, dtype='I8') if r.category == 'routed_expert' else r
                    for r in verified.inspection.tensor_records)
    verified.inspection = replace(verified.inspection, model_id=MODEL, revision=REVISION,
                                  tensor_records=records)
    verified.contract = SimpleNamespace(**vars(verified.contract),
        **{k: getattr(f.verified.contract, k) for k in ('rope_head_dim', 'compress_rope_theta',
            'rope_factor', 'rope_original_seq_len', 'rope_beta_fast', 'rope_beta_slow',
            'engram_layer_ids', 'engram_num_embeddings', 'engram_max_ngram_size',
            'engram_n_heads', 'vocab_size')})
    verified.contract.config_canonical_sha256 = c.composition.source.config_sha256
    verified.identities = stage._observe(verified.root, [p.name for p in verified.root.iterdir() if p.is_file()])
    verified.provenance = {'kind': 'private-native-source-verification'}
    verified.audit.to_dict = lambda: {'private': True}
    for name in ('config.json', 'model.safetensors.index.json'):
        (verified.root / name).write_bytes(b'private native source metadata')
    verified.identities = stage._observe(verified.root, [p.name for p in verified.root.iterdir() if p.is_file()])
    c.composition = replace(c.composition, source=replace(c.composition.source,
        tokenizer_sha256=TOKENIZER))
    monkeypatch.setattr(stage, 'TOKENIZER_SHA256', TOKENIZER)
    inputs = tmp_path / 'native-private-inputs'
    stage._put(inputs / 'source-lock.json', c.composition.source.to_dict())
    stage._put(inputs / 'source-verification.json', verified.provenance)
    stage._put(inputs / 'build-inputs.json', {'private': True})
    stage._put(inputs / 'kernel-layout.json', load_native_expert_layout().to_dict())
    for rank, plan in plans.items():
        plan['identity'].update(model_id=MODEL, revision=REVISION,
            graph_variant=f'deepseek-v41-flash-1017-text-decode-tp2-rank{rank}')
        for node in plan['nodes']:
            if node['node_kind'] == 'routed-expert': node['kernel_id'] = native.KERNEL_ID
        for domain in plan['routed_domains']:
            domain.update(expert_kernel_id=native.KERNEL_ID, quantization_id=native.QUANTIZATION_ID)
        stage._put(inputs / f'rank{rank}/plan.json', plan)
        index = stage._json(producers[rank] / 'experts/index.json', 'private expert')
        index.update(model_id=MODEL, revision=REVISION, compiler_id=native.COMPILER_ID,
            kernel_id=native.KERNEL_ID, quantization_id=native.QUANTIZATION_ID)
        stage._put(producers[rank] / 'experts/index.json', index)
        stage._put(producers[rank] / 'package-identity.json', {'kind': 'private-native-producer'})
    monkeypatch.setattr(stage, 'load_composition_source', lambda *a, **kw: verified)
    monkeypatch.setattr(stage, '_load_inputs', lambda *a, **kw: (
        None, plans, load_native_expert_layout(), stage._observe(inputs,
            [str(p.relative_to(inputs)) for p in inputs.rglob('*') if p.is_file()])))
    def expert_admission(v, i, package, rank, *args, **kwargs):
        return stage._json(package / 'experts/index.json', 'private expert'), stage._observe(package,
            ['experts/index.json', 'experts/experts.pack', 'package-identity.json'])
    monkeypatch.setattr(stage, '_expert_admission', expert_admission)
    assemble = stage._assemble_model
    def small_assembly(*args, **kwargs):
        assert kwargs['resident_compiler_id'] == 'mirage.deepseek_v41.rank_resident.v1'
        assert kwargs['model_compiler_id'] == 'mirage.deepseek_v41.rank_local_text.v1'
        kwargs.update(resident_views=closure.views, resident_pack_bytes=closure.pack_bytes)
        return assemble(*args, **kwargs)
    monkeypatch.setattr(stage, '_assemble_model', small_assembly)
    return SimpleNamespace(verified=verified, composition=c.composition, inputs=inputs,
        producers=producers, literals=f, values=values)


def _assemble_private_native(c, rank, output):
    return stage.assemble_composition_stage(c.verified.root, inputs=c.inputs,
        composition=c.composition, rank=rank, expert_package=c.producers[rank],
        literal_evidence=c.literals.evidence, rope_literal=c.literals.rope,
        rope_receipt_sha256=c.literals.receipt_sha, output=output)


@pytest.mark.parametrize('rank', (0, 1))
def test_native_stage_real_assembly_is_unbound(native_private_stage, tmp_path, monkeypatch, rank):
    c = native_private_stage; output = tmp_path / f'output{rank}'
    # Inspect the completed candidate on every host; immutable publication is
    # separately integrated on Linux and must still fail closed on macOS.
    captured = {}
    def inspect_candidate(path, build):
        path.mkdir(); captured.update(build(path)); return captured
    monkeypatch.setattr(stage, '_publish', inspect_candidate)
    provenance = _assemble_private_native(c, rank, output)
    assert provenance['kind'] == 'deepseek-v41-native-stage'
    assert provenance['state'] == 'incomplete-unbound'
    assert provenance['model_executed'] is False
    assert provenance['source_lock_sha256'] == c.composition.source.source_sha256
    assert stage._json(output / 'literal-provenance.json', 'literal')['generator_executed'] is False
    assert (output / 'literal-inputs/rope-generation-receipt.json').read_bytes() == c.literals.receipt_raw
    for name in ('binding.json', 'activation.json', 'memory-budget.json', 'nvfp4-profile.json',
        'runtime-profile.json', 'publication.json', 'composition-lock.json',
        'composition-receipt.json', 'overlay-manifest.json', 'hf_quant_config.json'):
        assert not (output / name).exists()
    root = stage._json(output / 'model/model.index.json', 'model')
    assert root['compiler_id'] == 'mirage.deepseek_v41.rank_local_text.v1'
    index = stage._json(output / 'model/resident/index.json', 'resident')
    assert index['compiler_id'] == 'mirage.deepseek_v41.rank_resident.v1'
    pack = (output / 'model/resident/resident.pack').read_bytes()
    for view in index['views']:
        name = view['view_id'].removeprefix('resident.').removesuffix(f'.rank{rank}')
        value = c.values[name]
        if name == 'embed.weight': expected = value[rank*4:(rank+1)*4]
        elif '.attn.wo_b.' in name:
            cols = 6 if name.endswith('weight') else 4
            expected = b''.join(value[p+rank*cols//2:p+(rank+1)*cols//2] for p in range(0,len(value),cols))
        else: expected = value
        assert pack[view['offset']:view['offset'] + view['length']] == expected
    mounts = stage._json(output / 'mounts.json', 'mounts')['mounts']
    assert len(mounts) == (3 if rank == 0 else 1)
    for mount in mounts:
        assert (output / mount['target']).stat().st_size == 0
        assert stage._sha(Path(mount['source'])) == mount['sha256']
    assert len(root.get('artifacts', [])) == (4 if rank == 0 else 0)
    audit = stage._json(output / 'byte-audit.json', 'audit')
    assert audit['byte_exact'] is True and 'nvfp4_partition' not in audit
    assert audit['package_resident_bytes'] == index['data_bytes']
    assert provenance['stage_files'] == {str(p.relative_to(output)): stage._sha(p)
        for p in output.rglob('*') if p.is_file() and p.stat().st_size
        and p.name not in ('resident.pack', 'stage-provenance.json')}


@pytest.mark.parametrize('rank', (0, 1))
def test_native_full_metadata_resident_recipes_and_geometry(native_metadata, rank):
    from mirage.adapters.deepseek_v41_resident import compile_deepseek_v41_rank_resident_recipes
    from mirage.adapters.deepseek_v41_rank_audit import audit_rank_resident
    plan = compile_deepseek_v41_rank_plan(native_metadata.contract,
        attention_profile='flash_1017_v1', **_plan_kwargs(rank))
    recipes = compile_deepseek_v41_rank_resident_recipes(native_metadata.contract, plan, rank)
    assert len({v for recipe in recipes for v in recipe.view_ids}) == 1219
    audit = audit_rank_resident([(r.name, r.dtype, r.shape) for r in native_metadata.inspection.tensor_records],
        plan['resident_operands'], tp_rank=rank, compress_ratios=native_metadata.contract.compress_ratios)
    assert audit['package_resident_bytes'] == 6_472_161_536
    assert sum((v['bytes'] + 4095) // 4096 * 4096 for v in plan['resident_operands']) == 6_473_715_712
    assert len(plan['resident_operands']) == 1219
    old = compile_deepseek_v41_rank_plan(native_metadata.contract, **_plan_kwargs(rank))
    assert compile_deepseek_v41_rank_resident_recipes(native_metadata.contract, old, rank) == recipes
    for bad in (f'deepseek-v41-flash-1017-text-decode-tp2-rank{1-rank}',
                f'deepseek-v41-flash-unknown-text-decode-tp2-rank{rank}'):
        import copy
        broken = copy.deepcopy(plan); broken['identity']['graph_variant'] = bad
        with pytest.raises(MirageError, match='Resident Plan identity differs'):
            compile_deepseek_v41_rank_resident_recipes(native_metadata.contract, broken, rank)


@pytest.mark.parametrize('protected', ('source', 'inputs', 'producer', 'evidence', 'rope', 'receipt'))
def test_native_stage_output_overlap_precedes_admission(tmp_path, monkeypatch, protected):
    source, inputs, producer, evidence, rope = (tmp_path / n for n in ('source', 'inputs', 'producer', 'evidence', 'rope'))
    roots = dict(source=source, inputs=inputs, producer=producer, evidence=evidence,
                 rope=rope, receipt=rope.with_name(rope.name + '.json'))
    def forbidden(*a, **kw): pytest.fail('overlap reached expensive admission/publication')
    monkeypatch.setattr(stage, 'load_composition_source', forbidden)
    monkeypatch.setattr(stage, '_publish', forbidden)
    with pytest.raises(MirageError, match='output.*overlap'):
        stage.assemble_composition_stage(source, inputs=inputs, composition=None, rank=0,
            expert_package=producer, literal_evidence=evidence, rope_literal=rope,
            rope_receipt_sha256='a' * 64, output=roots[protected])


@pytest.mark.parametrize('fault', ('source', 'producer', 'input', 'literal', 'receipt',
                                  'kernel', 'headers', 'hf_quant_config.json', 'missing-metadata'))
def test_native_stage_rechecks_files_after_long_writes(native_private_stage, tmp_path, monkeypatch, fault):
    c = native_private_stage; output = tmp_path / 'output'
    original_put = stage._put
    def mutate(path, value):
        original_put(path, value)
        if path.name == 'stage-provenance.json':
            if fault in ('headers', 'hf_quant_config.json'):
                (c.verified.root / fault).symlink_to('missing-forbidden-entry')
            else:
                selected = {'source': c.verified.root / 'resident.safetensors',
                    'producer': c.producers[0] / 'experts/experts.pack',
                    'input': c.inputs / 'rank0/plan.json', 'literal': c.literals.rope,
                    'receipt': c.literals.receipt_path,
                    'kernel': c.verified.root / 'inference/kernel.py',
                    'missing-metadata': c.verified.root / 'config.json'}[fault]
                if fault == 'missing-metadata': selected.unlink()
                else: selected.write_bytes(selected.read_bytes() + b'!')
    monkeypatch.setattr(stage, '_put', mutate)
    with pytest.raises(MirageError, match='changed|must not contain|missing'):
        _assemble_private_native(c, 0, output)
    assert not output.exists() and not list(tmp_path.glob('.output.*'))


def test_native_stage_stale_literal_aborts_before_candidate(native_private_stage, tmp_path, monkeypatch):
    c = native_private_stage
    c.literals.receipt_path.write_bytes(c.literals.receipt_raw + b' ')
    def forbidden(*a, **kw): pytest.fail('stale receipt reached candidate creation')
    monkeypatch.setattr(stage, '_publish', forbidden)
    with pytest.raises(MirageError, match='receipt raw SHA256'):
        _assemble_private_native(c, 0, tmp_path / 'output')


def test_native_stage_wrong_producer_aborts_before_literals(native_admission_metadata, tmp_path):
    c = native_admission_metadata
    identity = stage._json(c.package / 'package-identity.json', 'producer')
    identity['tp_rank'] = 1; stage._put(c.package / 'package-identity.json', identity)
    with pytest.raises(MirageError, match='producer identity joins differ'):
        stage.assemble_composition_stage(c.context.verified.root, inputs=c.inputs,
            composition=c.context.composition, rank=0, expert_package=c.package,
            literal_evidence=tmp_path / 'missing-literals', rope_literal=tmp_path / 'missing-rope',
            rope_receipt_sha256='a' * 64, output=tmp_path / 'output')
    assert not (tmp_path / 'output').exists()


@pytest.mark.parametrize('pin', ('', None, 'A' * 64, 'a' * 63, 'g' * 64))
def test_native_literal_requires_explicit_raw_receipt_pin(tmp_path, pin):
    with pytest.raises(MirageError, match='explicit lowercase SHA256'):
        native.verify_native_literal_inputs(None, None, evidence=tmp_path,
            rope_literal=tmp_path / 'absent', receipt_sha256=pin)


@pytest.mark.parametrize('fault', ('missing-payload', 'symlink-payload', 'missing-receipt', 'symlink-rope'))
def test_native_literal_rejects_missing_or_nonordinary_files(literal_files, fault):
    f = literal_files
    path = f.evidence / 'native-engram-hash/oracle/token_map.i32'
    if fault == 'missing-receipt': path = f.receipt_path
    elif fault == 'symlink-rope': path = f.rope
    if fault.startswith('symlink'):
        target = path.with_name(path.name + '.target'); path.rename(target); path.symlink_to(target)
    else: path.unlink()
    with pytest.raises(MirageError, match='missing|ordinary'):
        native.verify_native_literal_inputs(f.verified, f.lock, evidence=f.evidence,
            rope_literal=f.rope, receipt_sha256=f.receipt_sha)


def test_native_stage_preserves_rope_ordinary_file_requirement(native_private_stage, tmp_path, monkeypatch):
    c = native_private_stage
    rope = c.literals.rope; target = rope.with_name('original-rope'); rope.rename(target); rope.symlink_to(target)
    target.with_name(target.name + '.json').write_bytes(c.literals.receipt_raw)
    def forbidden(*a, **kw): pytest.fail('nonordinary rope reached candidate')
    monkeypatch.setattr(stage, '_publish', forbidden)
    with pytest.raises(MirageError, match='ordinary'):
        _assemble_private_native(c, 0, tmp_path / 'output')


def test_native_tp_halves_reconstruct_source_and_patch_is_ignored(native_private_stage, tmp_path, monkeypatch):
    c = native_private_stage
    def inspect_candidate(path, build): path.mkdir(); return build(path)
    monkeypatch.setattr(stage, '_publish', inspect_candidate)
    outputs = {rank: tmp_path / f'base-rank{rank}' for rank in (0, 1)}
    chunks = {}
    for rank, output in outputs.items():
        _assemble_private_native(c, rank, output)
        index = stage._json(output / 'model/resident/index.json', 'resident')
        payload = (output / 'model/resident/resident.pack').read_bytes()
        for view in index['views']:
            name = view['view_id'].removeprefix('resident.').removesuffix(f'.rank{rank}')
            chunks[name, rank] = payload[view['offset']:view['offset'] + view['length']]
    for name, value in c.values.items():
        first, second = chunks[name, 0], chunks[name, 1]
        if name == 'embed.weight': assert first + second == value
        elif '.attn.wo_b.' in name:
            width = 3 if name.endswith('weight') else 2
            assert b''.join(first[p:p+width] + second[p:p+width]
                for p in range(0, len(first), width)) == value
        else: assert first == second == value
    recipe = mc.load_composition_recipe(Path(__file__).resolve().parents[1] /
        'configs/models/deepseek-v41-1017-native-drowzeys.json')
    c.composition = replace(c.composition, recipe=recipe,
        replacement=mc.ReplacementLock(mc.FileLock(recipe.overlay.filename,
            41988096, recipe.overlay.sha256), 'b' * 64, (
                mc.ReplacementTensor('layers.10.attn.wo_b.scale', 'F8_E8M0', (160, 256), 4096, 40960),
                mc.ReplacementTensor('layers.10.attn.wo_b.weight', 'F8_E4M3', (5120, 8192), 45056, 41943040))))
    patched = tmp_path / 'patched-rank0'
    _assemble_private_native(c, 0, patched)
    def tree(root):
        return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    assert tree(patched) == tree(outputs[0])
    assert not any(key in json.dumps(stage._json(patched / 'stage-provenance.json', 'provenance'))
        for key in ('composition_sha256', 'overlay_sha256', 'replacement_sha256'))


def _native_cli_args(tmp_path, command, rank=0):
    args = [command, '--source', str(tmp_path / 'source'),
            '--composition-lock', str(tmp_path / 'lock.json'),
            '--output', str(tmp_path / 'out')]
    if command == 'inputs':
        return args + ['--tokenizer', str(tmp_path / 'tokenizer.json')]
    args += ['--inputs', str(tmp_path / 'inputs'), '--rank', str(rank)]
    if command == 'assemble':
        args += ['--expert-package', str(tmp_path / 'experts'),
                 '--literal-evidence', str(tmp_path / 'literals'),
                 '--rope-literal', str(tmp_path / 'rope'),
                 '--rope-receipt-sha256', 'a' * 64]
    return args


def test_native_cli_reexports_original_functions_and_signatures():
    import inspect
    from runtime.experiments.deepseek_v41 import composition_stage as cli
    from runtime.experiments.deepseek_v41.nvfp4 import build_package
    expected = (
        ('plan_composition_inputs', stage.plan_composition_inputs,
         ('source', 'composition', 'tokenizer', 'output')),
        ('build_composition_experts', build_package.build_composition_experts,
         ('source', 'inputs', 'composition', 'rank', 'output')),
        ('assemble_composition_stage', stage.assemble_composition_stage,
         ('source', 'inputs', 'composition', 'rank', 'expert_package',
          'literal_evidence', 'rope_literal', 'rope_receipt_sha256', 'output')),
    )
    for name, implementation, names in expected:
        exported = getattr(cli, name)
        assert exported is implementation
        parameters = inspect.signature(exported).parameters
        assert tuple(parameters) == names
        assert parameters['source'].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert all(parameters[name].kind is inspect.Parameter.KEYWORD_ONLY for name in names[1:])
        assert all(parameter.default is inspect.Parameter.empty for parameter in parameters.values())
    signature = inspect.signature(cli.main)
    assert tuple(signature.parameters) == ('argv',)
    assert signature.parameters['argv'].default is None
    assert signature.parameters['argv'].annotation == 'list[str] | None'
    assert signature.return_annotation == 'int'


@pytest.mark.parametrize('command,rank', [('inputs', 0), ('experts', 0), ('experts', 1),
                                          ('assemble', 0), ('assemble', 1)])
@pytest.mark.parametrize('patched', (False, True))
def test_native_cli_routes_exact_paths_rank_and_lock(
        native_inputs_context, tmp_path, monkeypatch, capsys, command, rank, patched):
    from runtime.experiments.deepseek_v41 import composition_stage as cli
    composition = native_inputs_context.composition
    if patched:
        recipe = mc.load_composition_recipe(Path(__file__).resolve().parents[1] /
            'configs/models/deepseek-v41-1017-native-drowzeys.json')
        composition = replace(composition, recipe=recipe,
            replacement=mc.ReplacementLock(mc.FileLock(recipe.overlay.filename,
                41988096, recipe.overlay.sha256), 'b' * 64, (
                    mc.ReplacementTensor('layers.10.attn.wo_b.scale', 'F8_E8M0',
                                         (160, 256), 4096, 40960),
                    mc.ReplacementTensor('layers.10.attn.wo_b.weight', 'F8_E4M3',
                                         (5120, 8192), 45056, 41943040))))
        assert not (tmp_path / recipe.overlay.filename).exists()
    mc.write_composition_lock(tmp_path / 'lock.json', composition)
    expected = dict(composition=composition, output=tmp_path / 'out')
    if command == 'inputs':
        expected['tokenizer'] = tmp_path / 'tokenizer.json'
    else:
        expected.update(inputs=tmp_path / 'inputs', rank=rank)
    if command == 'assemble':
        expected.update(expert_package=tmp_path / 'experts',
            literal_evidence=tmp_path / 'literals', rope_literal=tmp_path / 'rope',
            rope_receipt_sha256='a' * 64)
    calls = []
    def selected(source, **kwargs):
        assert source == tmp_path / 'source'
        assert isinstance(source, Path)
        assert kwargs == expected
        assert all(isinstance(value, Path) for key, value in kwargs.items()
                   if key not in ('composition', 'rank', 'rope_receipt_sha256'))
        calls.append(command)
        return {'z': rank, 'a': command}
    def forbidden(*args, **kwargs):
        pytest.fail('unselected producer or artifact I/O')
    functions = {'inputs': 'plan_composition_inputs', 'experts': 'build_composition_experts',
                 'assemble': 'assemble_composition_stage'}
    for name in functions.values():
        monkeypatch.setattr(cli, name, forbidden)
    monkeypatch.setattr(cli, functions[command], selected)
    original_read = Path.read_bytes
    def read_only_lock(path):
        assert path == tmp_path / 'lock.json', f'unexpected artifact read: {path}'
        return original_read(path)
    monkeypatch.setattr(Path, 'read_bytes', read_only_lock)
    # Permit the lock loader's one ordinary file open only.
    original_open = __import__('io').open
    def open_only_lock(path, *args, **kwargs):
        assert path == tmp_path / 'lock.json', f'unexpected artifact open: {path}'
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', open_only_lock)
    assert cli.main(_native_cli_args(tmp_path, command, rank)) == 0
    assert calls == [command]
    assert capsys.readouterr().out == json.dumps({'a': command, 'z': rank}, sort_keys=True, indent=2) + '\n'
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('command,missing', [
    ('inputs', '--source'), ('inputs', '--composition-lock'), ('inputs', '--output'),
    ('inputs', '--tokenizer'), ('experts', '--inputs'), ('experts', '--rank'),
    ('assemble', '--inputs'), ('assemble', '--rank'), ('assemble', '--expert-package'),
    ('assemble', '--literal-evidence'), ('assemble', '--rope-literal'),
    ('assemble', '--rope-receipt-sha256')])
def test_native_cli_requires_fields_before_io(tmp_path, monkeypatch, command, missing):
    from runtime.experiments.deepseek_v41 import composition_stage as cli
    def forbidden(*args, **kwargs):
        pytest.fail('invalid arguments reached I/O')
    monkeypatch.setattr(cli, 'load_composition_lock', forbidden)
    monkeypatch.setattr(Path, 'open', forbidden)
    args = _native_cli_args(tmp_path, command)
    index = args.index(missing)
    del args[index:index + 2]
    with pytest.raises(SystemExit) as caught:
        cli.main(args)
    assert caught.value.code == 2
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('command', ('experts', 'assemble'))
@pytest.mark.parametrize('rank', ('-1', '2', 'invalid'))
def test_native_cli_rejects_rank_before_io(tmp_path, monkeypatch, command, rank):
    from runtime.experiments.deepseek_v41 import composition_stage as cli
    def forbidden(*args, **kwargs):
        pytest.fail('invalid rank reached I/O')
    monkeypatch.setattr(cli, 'load_composition_lock', forbidden)
    monkeypatch.setattr(Path, 'open', forbidden)
    with pytest.raises(SystemExit) as caught:
        cli.main(_native_cli_args(tmp_path, command, rank))
    assert caught.value.code == 2
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('option', ('--patch', '--overlay', '--layout', '--positions',
                                    '--resident-states', '--allow-publication', '--rope-receipt'))
def test_native_cli_rejects_extra_options_before_io(tmp_path, monkeypatch, option):
    from runtime.experiments.deepseek_v41 import composition_stage as cli
    def forbidden(*args, **kwargs):
        pytest.fail('unknown option reached I/O')
    monkeypatch.setattr(cli, 'load_composition_lock', forbidden)
    with pytest.raises(SystemExit) as caught:
        cli.main(_native_cli_args(tmp_path, 'assemble') + [option, 'unused'])
    assert caught.value.code == 2
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('command', ('bind', 'check-pair', 'plan'))
def test_native_cli_rejects_other_commands(tmp_path, monkeypatch, command):
    from runtime.experiments.deepseek_v41 import composition_stage as cli
    def forbidden(*args, **kwargs):
        pytest.fail('unknown command reached I/O')
    monkeypatch.setattr(cli, 'load_composition_lock', forbidden)
    with pytest.raises(SystemExit) as caught:
        cli.main([command])
    assert caught.value.code == 2


@pytest.mark.parametrize('failure', (MirageError('invalid native input'), OSError('unreadable input')))
@pytest.mark.parametrize('where', ('lock', 'producer'))
def test_native_cli_reports_input_errors(tmp_path, monkeypatch, capsys, failure, where):
    from runtime.experiments.deepseek_v41 import composition_stage as cli
    def fail(*args, **kwargs):
        raise failure
    monkeypatch.setattr(cli, 'load_composition_lock', fail if where == 'lock' else lambda path: object())
    monkeypatch.setattr(cli, 'plan_composition_inputs', fail)
    with pytest.raises(SystemExit) as caught:
        cli.main(_native_cli_args(tmp_path, 'inputs'))
    assert caught.value.code == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert str(failure) in captured.err
    assert 'Traceback' not in captured.err


def test_native_cli_import_has_no_artifact_or_execution_side_effects():
    import subprocess
    code = '''
from pathlib import Path
import sys
def forbidden(*args, **kwargs):
    raise AssertionError('import performed artifact I/O or execution')
for name in ('open', 'read_bytes', 'read_text', 'write_bytes', 'write_text', 'mkdir', 'iterdir', 'glob', 'rglob'):
    setattr(Path, name, forbidden)
def audit(event, args):
    if event in ('socket.__new__', 'subprocess.Popen', 'os.system', 'os.posix_spawn'):
        forbidden()
sys.addaudithook(audit)
import runtime.experiments.deepseek_v41.composition_stage
assert 'torch' not in sys.modules
'''
    result = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert not result.stdout
