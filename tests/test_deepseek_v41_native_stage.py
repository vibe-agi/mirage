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
