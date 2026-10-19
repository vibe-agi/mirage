"""Offline verified NVIDIA source -> immutable inputs -> unbound stage -> binding.

No acquisition, GPU compilation, mounting, service start or model execution occurs
here. Assembly emits placeholders; binding hashes the actual materialized files.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from mirage.adapters import deepseek_v41_nvfp4 as nv
from mirage.adapters.deepseek_v41_nvfp4_colsplit import KERNEL_ID as COLSPLIT_KERNEL_ID
from mirage.adapters.deepseek_v41_nvfp4_pack import (
    CODE_ARCH, HARDWARE_SM, KERNEL_ID, QUANTIZATION_ID, _scalar,
    load_nvfp4_kernel_layout,
)
from mirage.adapters.deepseek_v41_plan import compile_deepseek_v41_rank_plan
from mirage.adapters.deepseek_v41_resident import (
    DeepseekV41ResidentCompiler, compile_deepseek_v41_rank_resident_recipes,
)
from mirage.adapters.deepseek_v41_rank_audit import audit_rank_resident
from mirage.errors import MirageError
from mirage.io_reader import BufferedPreadReader, LocalFileIdentity
from mirage.model import ExpertKey
from mirage.model_activation import parse_model_activation_manifest, validate_model_activation
from mirage.model_binding import bind_model_package, validate_model_binding
from mirage.model_package import describe_model_runtime_package, verify_model_package
from mirage.ownership import plan_expert_ownership
from mirage.package import verify_execution_package
from mirage.physical import build_physical_manifest
from mirage.resident_build import ResidentBuildContract, compile_resident_package, _fsync_directory
from runtime.experiments.deepseek_v41.full_target_build.build_package import (
    HASH_RECEIPT_SHA, HASH_LITERALS, ROPE_POSITIONS, ROPE_ROW_BYTES,
    _hash_literals, _rope_prefix,
)
from .build_package import (
    _json, _sha, _sha_value, _source_operand_sha256, _validate_rank_plan,
    _validate_source,
)
from mirage.model_composition import (
    Nvfp4SourceLock, NativeSourceLock, CompositionLock, load_composition_source,
    write_composition_lock,
)
from mirage.adapters.deepseek_v41_composition_profile import (
    resolve_v41_composition_profile, load_native_expert_layout,
)
from mirage.adapters.deepseek_v41_native_source import _check_native_exclusions
from mirage.adapters.deepseek_v41_nvfp4_source import (
    VerifiedNvfp4Source, load_locked_nvfp4_source, METADATA_WARNING,
    _identity, _observe, _check_files, _verify_scalar_operands,
)
from .prepare import (prepare_nvfp4_profile, validate_nvfp4_profile, _derive_profile, _publish_immutable,
    prepare_composition_profile, validate_composition_profile, _native_stage_documents,
    _check_native_stage_namespace)
from mirage.adapters.deepseek_v41_native_promotion import derive_native_profile

TOKENIZER_SHA256 = 'c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b'
POSITIONS = 1_048_576
RESIDENT_VIEWS = 1219
RESIDENT_PACK_BYTES = 6_473_715_712


def _require(value, reason):
    if not value:
        raise MirageError(reason)


def _encoded(value):
    try:
        return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    except (TypeError, ValueError) as exc:
        raise MirageError('stage metadata must be finite JSON') from exc


def _put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_encoded(value))


def _publish(output, build):
    return _publish_immutable(Path(output).expanduser(), build)


def _check_output_roots(output, *protected):
    """Reject resolved input/output overlap before publication creates paths."""
    resolved = Path(output).expanduser().resolve()
    for path in protected:
        root = Path(path).expanduser().resolve()
        _require(not (resolved.is_relative_to(root) or root.is_relative_to(resolved)),
                 f'output overlaps immutable input tree: {root}')


def load_verified_nvfp4_source(source: Path, *, source_lock: Nvfp4SourceLock | None = None) -> VerifiedNvfp4Source:
    """Fully authenticate payloads, exact family inventory and all 92,160 scalars.

    Only the pinned index-total correction and the metadata-only unverified
    warning can be resolved. Generic Resident Build admission remains strict.
    """
    root = Path(source).expanduser().resolve()
    if source_lock is not None:
        _require(type(source_lock) is Nvfp4SourceLock, 'NVFP4 source requires Nvfp4SourceLock')
        return load_locked_nvfp4_source(root, source_lock=source_lock)
    _require(not (root / 'headers').exists(), 'metadata-only headers evidence cannot be a build source')
    names = ['config.json', 'hf_quant_config.json', 'model.safetensors.index.json',
             'acquisition.json', 'task2-gate.json']
    names += [f'model-{i:05d}-of-00048.safetensors' for i in range(1, 49)]
    before = _observe(root, names)
    try:
        receipt, gate = _validate_source(root)  # Full authenticated LFS hashes and headers.
    except MirageError:
        raise
    except (ValueError,OSError) as exc:
        raise MirageError(f'invalid authenticated source metadata/files: {exc}') from exc
    _check_files(root, before)
    original = nv._metadata_inspection(root, model_id=nv.MODEL_ID, revision=nv.REVISION)
    audit = nv.audit_nvfp4_index(root, model_id=nv.MODEL_ID, revision=nv.REVISION)
    _require(original.warnings == (METADATA_WARNING,), 'unexplained NVFP4 metadata warning')
    normalized = nv.normalized_nvfp4_inspection(original, audit)
    _require(nv._known_correction(audit) and len(normalized.warnings) == 2,
             'unexplained NVFP4 index correction/warnings')
    contract = nv.inspect_deepseek_v41_nvfp4(
        _json(root / 'config.json', 'config'), normalized,
        hf_quant_config=_json(root / 'hf_quant_config.json', 'quantization metadata'))
    scalar_count = _verify_scalar_operands(root, contract)
    _check_files(root, before)
    # This transition is reached only after full source, inventory and scalar
    # verification; it does not assert kernel or model execution.
    inspection = replace(normalized, warnings=())
    files = {row['path']: dict(row) for row in receipt['files']}
    provenance = {
        'schema_version': 1, 'kind': 'deepseek-v41-nvfp4-source-verification',
        'model_id': nv.MODEL_ID, 'revision': nv.REVISION,
        'acquisition_sha256': _sha(root / 'acquisition.json'),
        'gate_sha256': _sha(root / 'task2-gate.json'),
        'audit': asdict(audit), 'original_warnings': list(normalized.warnings),
        'resolved_warnings': ['authenticated full payload hashes and exact inventory',
                              'all source expert F32 scalars finite and positive',
                              'pinned index total_size discrepancy only'],
        'scalar_operands_verified': scalar_count,
        'normalized_source_layout_sha256': inspection.layout_sha256,
        'files': files, 'observed_file_identities': {k: asdict(v) for k, v in before.items()},
        'model_executed': False,
    }
    verified = object.__new__(VerifiedNvfp4Source)
    for name, value in dict(source_lock=None, root=root, inspection=inspection, contract=contract,
                            original_inspection=original, audit=audit, receipt=receipt,
                            gate=gate, files=files, identities=before, provenance=provenance).items():
        object.__setattr__(verified, name, value)
    _check_files(root, before)
    return verified



def _rank(rank):
    _require(type(rank) is int and rank in (0, 1), 'rank must be 0 or 1')


def _native_profile(composition):
    _require(type(composition) is CompositionLock and type(composition.source) is NativeSourceLock,
             'native stage requires an explicit native CompositionLock')
    profile = resolve_v41_composition_profile(composition.recipe.architecture_profile)
    _require(profile.source_format == 'mxfp4', 'native stage requires the native architecture profile')
    return profile


def _compile_plans(verified, layout, *, composition=None):
    selected = {}
    validation = {}
    if composition is not None:
        profile = _native_profile(composition)
        _require(verified.source_lock == composition.source,
                 'verified source differs from selected source lock')
        _require(layout == load_native_expert_layout(), 'native layout differs from registered definition')
        selected = {'attention_profile': profile.attention_profile}
        validation = {'architecture_profile': profile.profile_id}
    physical = build_physical_manifest(verified.inspection,
        plan_expert_ownership(verified.inspection, ('rank0', 'rank1')))
    _require(len(physical.experts) == 40 * 384 and
             {b.expert for b in physical.experts} == {ExpertKey(l,e) for l in range(40) for e in range(384)} and
             all(b.owner == f'rank{b.expert.expert_id // 192}' for b in physical.experts),
             'physical ownership differs from the exact contiguous 40x384 grid')
    plans = {}
    for rank in (0, 1):
        plan = compile_deepseek_v41_rank_plan(verified.contract, tp_rank=rank,
            model_id=verified.inspection.model_id, revision=verified.inspection.revision, tokenizer_sha256=TOKENIZER_SHA256,
            max_positions=POSITIONS, **selected)
        _validate_rank_plan(plan, rank, verified.inspection.layout_sha256, layout.layout_sha256, physical,
                            source_lock=verified.source_lock, **validation)
        _require(plan['limits']['max_positions'] == POSITIONS and plan['limits']['max_sessions'] == 1,
                 'rank plan must use a full 1M lane')
        plans[rank] = plan
    return physical, plans


def plan_nvfp4_stage_inputs(source: Path, *, layout: Path, tokenizer: Path, output: Path, source_lock: Nvfp4SourceLock | None = None) -> dict:
    _check_output_roots(output, source)
    verified = load_verified_nvfp4_source(source, source_lock=source_lock)
    observed = _observe(layout.parent, [layout.name])
    tokenizer_identity = _identity(tokenizer)
    _require(_sha(tokenizer) == TOKENIZER_SHA256, 'tokenizer bytes differ from the pinned contract')
    loaded = load_nvfp4_kernel_layout(layout)
    physical, plans = _compile_plans(verified, loaded)
    return _publish(output, _stage_inputs_writer(verified, loaded, physical, plans,
        tokenizer, tokenizer_identity, layout_path=layout, layout_identities=observed))


def plan_composition_inputs(source: Path, *, composition: CompositionLock,
                            tokenizer: Path, output: Path) -> dict:
    """Freeze authenticated native base inputs without consuming an overlay."""
    _check_output_roots(output, source, tokenizer)
    _native_profile(composition)
    verified = load_composition_source(source, composition=composition)
    tokenizer = Path(tokenizer)
    tokenizer_identity = _identity(tokenizer)
    _require(_sha(tokenizer) == TOKENIZER_SHA256 == composition.source.tokenizer_sha256,
             'tokenizer bytes differ from the pinned contract')
    layout = load_native_expert_layout()
    physical, plans = _compile_plans(verified, layout, composition=composition)
    return _publish(output, _stage_inputs_writer(verified, layout, physical, plans,
        tokenizer, tokenizer_identity, composition=composition))


def _stage_inputs_writer(verified, layout, physical, plans, tokenizer, tokenizer_identity, *,
                         layout_path=None, layout_identities=None, composition=None):
    """Share candidate emission while retaining each format's frozen documents."""
    profile = _native_profile(composition) if composition is not None else None
    def build(candidate):
        _put(candidate / 'physical-manifest.json', physical.to_dict())
        _put(candidate / 'source-verification.json', verified.provenance)
        if profile is None:
            shutil.copyfile(layout_path, candidate / 'kernel-layout.json')
        else:
            _put(candidate / 'source-lock.json', composition.source.to_dict())
            _put(candidate / 'kernel-layout.json', layout.to_dict())
        shutil.copyfile(tokenizer, candidate / 'tokenizer.json')
        for rank, plan in plans.items():
            _put(candidate / f'rank{rank}/plan.json', plan)
        files = {str(p.relative_to(candidate)): _sha(p) for p in candidate.rglob('*') if p.is_file()}
        manifest = {'schema_version': 1, 'kind': 'deepseek-v41-nvfp4-stage-inputs',
                    'source': str(verified.root), 'files': files, 'positions': POSITIONS,
                    'owners': ['rank0', 'rank1'], 'model_executed': False}
        if profile is not None:
            manifest.update(kind='deepseek-v41-native-stage-inputs',
                architecture_profile=profile.profile_id, attention_profile=profile.attention_profile,
                source_lock_sha256=composition.source.source_sha256)
        _put(candidate / 'build-inputs.json', manifest)
        if profile is not None:
            _check_native_exclusions(verified.root)
        _check_files(verified.root, verified.identities)
        if layout_path is not None:
            _check_files(layout_path.parent, layout_identities)
        _require(_identity(tokenizer) == tokenizer_identity and _sha(candidate/'tokenizer.json') == TOKENIZER_SHA256,
                 'tokenizer changed during planning')
        return manifest
    return build


def _load_inputs(verified, inputs, *, composition=None):
    profile = _native_profile(composition) if composition is not None else None
    if profile is not None:
        manifest_identity = _identity(inputs / 'build-inputs.json')
    manifest = _json(inputs / 'build-inputs.json', 'build input manifest')
    expected_names = {'physical-manifest.json','source-verification.json','kernel-layout.json',
                      'tokenizer.json','rank0/plan.json','rank1/plan.json'}
    kind = 'deepseek-v41-nvfp4-stage-inputs'
    if profile is not None:
        kind = 'deepseek-v41-native-stage-inputs'
        expected_names.add('source-lock.json')
        _require(type(manifest.get('schema_version')) is int and
                 set(manifest) == {'schema_version','kind','source','positions','owners','files',
                                  'architecture_profile','attention_profile','source_lock_sha256','model_executed'} and
                 manifest.get('architecture_profile') == profile.profile_id and
                 manifest.get('attention_profile') == profile.attention_profile and
                 manifest.get('source_lock_sha256') == composition.source.source_sha256 and
                 manifest.get('model_executed') is False,
                 'frozen native build input manifest differs')
        paths = list(inputs.rglob('*'))
        _require(not any(p.is_symlink() for p in paths) and
                 {str(p.relative_to(inputs)) for p in paths if not p.is_dir()} ==
                 expected_names | {'build-inputs.json'}, 'frozen native input file closure differs')
    _require(manifest.get('schema_version') == 1 and manifest.get('kind') == kind and
             manifest.get('source') == str(verified.root) and manifest.get('positions') == POSITIONS and
             manifest.get('owners') == ['rank0','rank1'] and isinstance(manifest.get('files'),dict) and
             set(manifest['files']) == expected_names,
             'frozen build input manifest differs')
    identities = _observe(inputs, expected_names | {'build-inputs.json'})
    if profile is not None:
        _require(identities['build-inputs.json'] == manifest_identity,
                 'input manifest changed during verification')
    _require(all(_sha(inputs/name) == digest for name,digest in manifest['files'].items()), 'frozen input hash differs')
    _require(_sha(inputs/'tokenizer.json') == TOKENIZER_SHA256, 'tokenizer bytes differ from pinned contract')
    if profile is None:
        layout = load_nvfp4_kernel_layout(inputs/'kernel-layout.json')
        physical, plans = _compile_plans(verified, layout)
    else:
        layout = load_native_expert_layout(inputs/'kernel-layout.json')
        physical, plans = _compile_plans(verified, layout, composition=composition)
    # Recompute from authenticated source. A caller cannot bless modified input
    # metadata by updating its manifest's untrusted JSON hashes.
    expected = {'physical-manifest.json': physical.to_dict(),
                'source-verification.json': verified.provenance,
                **{f'rank{r}/plan.json': p for r,p in plans.items()}}
    if profile is not None:
        expected.update({'source-lock.json': composition.source.to_dict(),
                         'kernel-layout.json': layout.to_dict()})
    _require(all((inputs/name).read_bytes() == _encoded(value) for name,value in expected.items()),
             'frozen input differs from verified source or recompiled plan')
    _check_files(inputs, identities)
    if profile is not None:
        _check_native_exclusions(verified.root)
        _check_files(verified.root, verified.identities)
    return physical, plans, layout, identities


def _verify_native_expert_views(source, index, physical, layout, pack):
    """Join exact native views and packed scalars to admitted source operands.

    Non-scalar transform correctness remains the producer compiler's contract;
    this verifies its physical ABI and reads every source/packed scalar pair.
    """
    templates = layout.views
    spans = {max(int(v['offset'])+int(v['bytes']) for v in template.values())
             for template in templates.values()}
    _require(len(spans) == 1, 'native projection spans differ')
    span = next(iter(spans))
    kinds = {'weight':('weight','weight_fp4'),
             'weight_scale':('block_scale','scale_e4m3'),
             'weight_scale_2':('weight_scale_2','weight_scale_2'),
             'input_scale':('input_scale','input_scale')}
    blocks = {(b.expert.layer_id,b.expert.expert_id):b for b in physical.experts}
    with ExitStack() as stack:
        packed = BufferedPreadReader(pack)
        stack.callback(packed.close)
        readers = {}
        for block in index['blocks']:
            admitted = blocks.get((block['layer_id'],block['expert_id']))
            _require(admitted is not None, 'native expert source block differs')
            records = {'.'.join(t.name.rsplit('.',2)[-2:]):t for t in admitted.tensors}
            expected_roles = {f'{p}.{k}' for p in ('w1','w2','w3') for k in kinds}
            _require(len(records) == len(admitted.tensors) == 12 and set(records) == expected_roles,
                     'native source operand closure differs')
            views = {v['role']:v for v in block['tensors']}
            expected_views = {f'{p}_{suffix}' for p in ('w1','w2','w3')
                              for _,suffix in kinds.values()}
            _require(len(views) == len(block['tensors']) == 12 and set(views) == expected_views and
                     block['useful_bytes'] == span*3 and block['stored_bytes'] == layout.slot_bytes and
                     block['padding_bytes'] == layout.slot_bytes-span*3,
                     'native expert view closure/slot geometry differs')
            for projection_index,projection in enumerate(('w1','w2','w3')):
                for kind,(template_name,suffix) in kinds.items():
                    record = records[f'{projection}.{kind}']
                    view = views[f'{projection}_{suffix}']
                    template = templates[projection][template_name]
                    _require(view['dtype'] == template['dtype'] and
                             view['shape'] == template['shape'] and
                             view['element_strides'] == template['strides'] and
                             view['length'] == template['bytes'] and
                             view['block_offset'] == projection_index*span+template['offset'],
                             'native expert physical view differs from kernel layout')
                    _require(len(view['sources']) == 1, 'native expert operand source must be singular')
                    row = view['sources'][0]
                    _require((row['name'],row['shard'],row['offset'],row['length']) ==
                             (record.name,record.shard,record.offset,record.storage_bytes),
                             'native expert source operand descriptors differ')
                    if kind in {'weight_scale_2','input_scale'}:
                        _require(record.dtype == 'F32' and record.shape == () and record.storage_bytes == 4,
                                 'native scalar source descriptor differs')
                        if record.shard not in readers:
                            reader = BufferedPreadReader(source/record.shard)
                            stack.callback(reader.close)
                            readers[record.shard] = reader
                        raw = readers[record.shard].read_exact(record.offset,4,record.name)
                        value = packed.read_exact(block['pack_offset']+view['block_offset'],4,view['role'])
                        _scalar(raw,record.name)
                        _scalar(value,view['role'])
                        digest = hashlib.sha256(raw).hexdigest()
                        _require(raw == value and row['sha256'] == view['sha256'] == digest,
                                 'native packed scalar differs from authenticated source operand')
                    elif kind == 'weight':
                        _require(row['sha256'] == view['sha256'], 'native copied weight operand digest differs')
        packed.verify_unchanged()
        for reader in readers.values():
            reader.verify_unchanged()


def _expert_admission(verified, inputs, package, rank, physical, plan, layout, *, composition=None):
    if composition is not None:
        from ..native_package import _admit_native_experts
        return _admit_native_experts(verified, inputs, package, rank, physical, plan, layout,
                                     composition=composition)
    identity = _json(package/'package-identity.json', 'expert producer identity')
    names = ['package-identity.json','publication.json','source-receipt.json',
             'plan.json','inputs/physical-manifest.json','inputs/resident-inputs.json',
             'experts/index.json','experts/experts.pack']
    identities = _observe(package, names)
    resident_inputs = {'schema_version':1,'kind':'deepseek-v41-rank-resident-inputs',
        'model_id':verified.inspection.model_id,'revision':verified.inspection.revision,'tp_rank':rank,
        'source_layout_sha256':verified.inspection.layout_sha256,
        'kernel_layout_sha256':layout.layout_sha256,'index_sha256':verified.audit.original_index_sha256,
        'operands':plan['resident_operands']}
    authority_keys = ('controller_provenance_sha256','controller_source_receipt_sha256',
                      'source_tree_sha256','source_metadata_sha256')
    expected = {'schema_version':1,'kind':'deepseek-v41-nvfp4-rank-package',
        'model_id':verified.inspection.model_id,'revision':verified.inspection.revision,'tp_rank':rank,
        'target_sm':HARDWARE_SM,'code_arch':CODE_ARCH,'kernel_id':KERNEL_ID,'quantization_id':QUANTIZATION_ID,
        'layout_sha256':layout.layout_sha256,'source_layout_sha256':verified.inspection.layout_sha256,
        'kernel_layout_sha256':layout.layout_sha256,'config_sha256':verified.contract.config_canonical_sha256,
        'quantization_metadata_sha256':verified.contract.expert.quantization_metadata_sha256,
        'index_sha256':verified.audit.original_index_sha256,'original_index_sha256':verified.audit.original_index_sha256,
        'normalized_index_sha256':verified.audit.normalized_index_sha256,'source_inventory_sha256':verified.audit.inspection_inventory_sha256,
        'source_operand_manifest_sha256':_source_operand_sha256(physical),
        'plan_sha256':_sha(inputs/f'rank{rank}/plan.json'),
        'physical_manifest_sha256':_sha(inputs/'physical-manifest.json'),
        'resident_inputs_sha256':_sha_value(resident_inputs),'tokenizer_sha256':TOKENIZER_SHA256,
        'source_receipt_sha256':verified.provenance['acquisition_sha256'],
        'gate_sha256':verified.provenance['gate_sha256'],
        **({key:verified.receipt[key] for key in authority_keys} if verified.source_lock is None else {})}
    if verified.source_lock is None:
        expected['authority_sha256'] = _sha_value({key:expected[key] for key in authority_keys})
    else:
        expected.update(source_authority='adopted-local-bytes',source_lock_sha256=verified.source_lock.source_sha256,
                        authority_sha256=verified.source_lock.source_sha256)

    expected['toolchain_sha256'] = _sha_value({'code_arch':layout.code_arch,
        'hardware_compute_capability':layout.hardware_compute_capability,'cutlass_revision':layout.cutlass_revision,
        'kernel_id':KERNEL_ID})
    expected['cutlass_revision'] = layout.cutlass_revision
    expected['cutlass_sha256'] = hashlib.sha256(layout.cutlass_revision.encode()).hexdigest()
    expected['build_identity_sha256'] = _sha_value({'compiler_id':'mirage.deepseek_v41.nvfp4.v1',
        'package_schema_version':1,'target_sm':HARDWARE_SM,'kernel_id':KERNEL_ID,'quantization_id':QUANTIZATION_ID,
        'kernel_layout_sha256':layout.layout_sha256,'scratch_bytes':layout.scratch_bytes,'alignment':layout.alignment})
    _require(identity == expected, 'expert producer identity joins differ')
    _require((package/'plan.json').read_bytes() == (inputs/f'rank{rank}/plan.json').read_bytes() and
             (package/'inputs/physical-manifest.json').read_bytes() == (inputs/'physical-manifest.json').read_bytes() and
             _json(package/'inputs/resident-inputs.json','resident inputs') == resident_inputs and
             (_json(package/'source-receipt.json','source receipt') == verified.receipt if verified.source_lock is not None else (package/'source-receipt.json').read_bytes() == (verified.root/'acquisition.json').read_bytes()),
             'expert source/plan/operand/resident input joins differ')
    publication = _json(package/'publication.json', 'expert publication')
    _require(publication == {'atomic':True,'identity_sha256':_sha_value(identity),'experts':40*192},
             'expert producer publication differs')
    index = _json(package/'experts/index.json', 'expert index')
    owned = {(d['layer_id'],e) for d in plan['routed_domains']
             for e in range(d['owned_expert_start'],d['owned_expert_start']+d['owned_expert_count'])}
    keys = [(b['layer_id'],b['expert_id']) for b in index.get('blocks',[])]
    _require(index.get('owner') == f'rank{rank}' and len(keys) == len(set(keys)) and set(keys) == owned,
             'expert pool differs from rank owner closure')
    _require(index.get('model_id') == verified.inspection.model_id and index.get('revision') == verified.inspection.revision and
             index.get('source_layout_sha256') == verified.inspection.layout_sha256 and
             index.get('config_sha256') == verified.contract.config_canonical_sha256 and
             index.get('kernel_id') == KERNEL_ID and index.get('quantization_id') == QUANTIZATION_ID and
             index.get('arena_slot_bytes') == layout.slot_bytes and
             index.get('workspace') == {'bytes_per_token':layout.scratch_bytes,'max_tokens':1},
             'expert index source/kernel geometry differs')
    _verify_native_expert_views(verified.root,index,physical,layout,package/'experts/experts.pack')
    verify_execution_package(package/'experts')
    _check_files(package, identities)
    return index, identities


def _load_literals(evidence, rope_literal):
    try:
        literals = _hash_literals(evidence)
        rope, receipt_sha = _rope_prefix(evidence, rope_literal, POSITIONS)
    except ValueError as exc:
        raise MirageError(str(exc)) from exc
    receipt = _json(rope_literal.with_name(rope_literal.name+'.json'), 'RoPE receipt')
    _require(len(rope) == ROPE_POSITIONS * ROPE_ROW_BYTES and receipt.get('row_bytes') == ROPE_ROW_BYTES and
             all(isinstance(receipt.get(k),str) and receipt[k] for k in ('device','torch','cuda')),
             'full 1M CUDA-policy RoPE geometry/toolchain receipt required')
    literals['resident.rope.compressed'] = rope
    provenance = {'engram_hash_receipt_sha256':HASH_RECEIPT_SHA,
        'rope_literal_receipt_sha256':receipt_sha, 'rope_receipt':receipt,
        'literal_sha256':{name:hashlib.sha256(value).hexdigest() for name,value in literals.items()},
        'declared_generator':'mirage.adapters.deepseek_v41_resident.compile_deepseek_v41_rope_literal',
        'generator_execution_independently_authenticated':False,
        'positions':POSITIONS,'row_bytes':ROPE_ROW_BYTES}
    return literals, provenance


def _engram_descriptors(verified):
    tables = {}
    for source in verified.contract.source_tensors:
        if source.role in {'engram.embed.weight','engram.embed.scale'}:
            table = tables.setdefault(source.layer_id,{})
            _require(source.role not in table, 'duplicate Engram operand')
            table[source.role] = source.tensor
    _require(set(tables) == {1,14}, 'Engram table closure differs')
    result = {}
    for table_index,layer in enumerate(sorted(tables)):
        operands = tables[layer]
        _require(set(operands) == {'engram.embed.weight','engram.embed.scale'}, 'Engram operand closure differs')
        weight,scale = operands['engram.embed.weight'],operands['engram.embed.scale']
        _require(weight.shard == scale.shard and weight.shard in verified.files and
                 len(weight.shape) == len(scale.shape) == 2 and weight.shape[0] == scale.shape[0] and
                 weight.dtype == 'F8_E4M3' and scale.dtype == 'F8_E8M0', 'Engram dtype/shard/shape differs')
        shard = verified.files[weight.shard]
        for record in (weight,scale):
            _require(record.offset >= 8 and record.storage_bytes == record.shape[0]*record.shape[1] and
                     record.offset+record.storage_bytes <= shard['bytes'], 'Engram offset/extent differs')
        _require(weight.offset+weight.storage_bytes <= scale.offset or scale.offset+scale.storage_bytes <= weight.offset,
                 'Engram operands overlap')
        result[layer] = {'schema_version':1,'kind':'deepseek-v41-engram-shard-store',
            'model_id':verified.inspection.model_id,'revision':verified.inspection.revision,'source_layout_sha256':verified.inspection.layout_sha256,
            'table':{'table_index':table_index,'layer_id':layer,'rows':weight.shape[0],
                'artifact_id':f'engram.layer{layer}.rows.shard',
                **{kind:{'offset':record.offset,'bytes':record.storage_bytes,
                         'row_bytes':record.shape[1],'dtype':record.dtype}
                   for kind,record in (('weight',weight),('scale',scale))}}}
    return result, tables



def _audit_nvfp4_resident(verified, result, rank):
    """Audit resident headers with exact NV routed-byte exclusion accounting."""
    records = verified.inspection.tensor_records
    by_name = {t.name:t for t in records}
    expert = {s.tensor.name:s.tensor for s in verified.contract.expert.source_tensors}
    family = {s.tensor.name:s.tensor for s in verified.contract.source_tensors}
    _require(len(by_name) == len(records) and len(expert) == len(verified.contract.expert.source_tensors) and
             len(family) == len(verified.contract.source_tensors) and family == by_name and
             all(family.get(name) == record for name,record in expert.items()),
             'NV source-family audit partition is incomplete/duplicated')
    routed = [t for t in records if t.category == 'routed_expert']
    _require({t.name:t for t in routed} == expert, 'NV routed audit partition differs from authenticated expert contract')
    non_routed = [t for t in records if t.name not in expert]
    _require(len(routed)+len(non_routed) == len(records) and
             sum(t.storage_bytes for t in records) == verified.inspection.observed_storage_bytes,
             'NV source audit total differs')
    audit = audit_rank_resident([(t.name,t.dtype,t.shape) for t in non_routed], result['views'],
                               tp_rank=rank,compress_ratios=verified.contract.compress_ratios)
    _require(audit['excluded_bytes']['routed_experts'] == 0, 'non-routed audit unexpectedly excluded experts')
    audit['excluded_bytes']['routed_experts'] = sum(t.storage_bytes for t in routed)
    audit['nvfp4_partition'] = {'routed_records':len(routed),'non_routed_records':len(non_routed),
        'source_tensor_bytes':verified.inspection.observed_storage_bytes,
        'source_inventory_sha256':verified.audit.inspection_inventory_sha256,
        'routed_source_operands_sha256':_sha_value([t.to_dict() for t in routed])}
    _require(audit['package_resident_bytes'] == result['data_bytes'], 'computed resident data byte audit differs')
    return audit


def _assemble_model(verified, candidate, rank, plan, expert_package, expert, recipes,
                    literals, transform, *, resident_views, resident_pack_bytes, byte_audit,
                    resident_compiler_id='mirage.deepseek_v41.nvfp4.rank_resident.v1',
                    model_compiler_id='mirage.deepseek_v41.nvfp4.rank_local_text.v1'):
    """Internal assembly core; tests supply tiny private closure and real files."""
    package = candidate/'model'
    _put(package/'plan.json',plan)
    result = compile_resident_package(package/'plan.json',verified.inspection,verified.root,
        package/'resident',contract=ResidentBuildContract(
            resident_compiler_id,verified.contract.config_canonical_sha256,transform),
        recipes=recipes,compile_recipe=DeepseekV41ResidentCompiler({r.recipe_id:r for r in recipes},literals),
        checkpoint_recipes=8)
    _require(len(result['views']) == resident_views and result['pack_bytes'] == resident_pack_bytes,
             'computed resident pack/view closure differs from consumer admission')
    audit = byte_audit(result)
    _put(candidate/'byte-audit.json',audit)
    owner = f'rank{rank}'
    destination = package/f'experts/{owner}'
    destination.mkdir(parents=True)
    shutil.copyfile(expert_package/'experts/index.json',destination/'index.json')
    (destination/'experts.pack').touch(exist_ok=False)
    mounts = [{'target':f'model/experts/{owner}/experts.pack',
               'source':str((expert_package/'experts/experts.pack').resolve()),
               'bytes':expert['pack_bytes'],'sha256':expert['pack_sha256']}]
    artifacts = []
    if rank == 0:
        descriptors,tables = _engram_descriptors(verified)
        for layer,descriptor in descriptors.items():
            name = tables[layer]['engram.embed.weight'].shard
            row = verified.files[name]
            path = package/f'artifacts/engram-layer{layer}.json'
            _put(path,descriptor)
            shard_path = package/f'artifacts/engram-layer{layer}.safetensors'
            shard_path.touch(exist_ok=False)
            mounts.append({'target':str(shard_path.relative_to(candidate)),
                           'source':str(verified.root/name),'bytes':row['bytes'],'sha256':row['sha256']})
            artifacts += [
                {'artifact_id':f'engram.layer{layer}.rows.descriptor','role':'random-access-index',
                 'relative_path':str(path.relative_to(package)),'bytes':path.stat().st_size,'sha256':_sha(path)},
                {'artifact_id':f'engram.layer{layer}.rows.shard','role':'random-access-store',
                 'relative_path':str(shard_path.relative_to(package)),'bytes':row['bytes'],'sha256':row['sha256']}]
    root = {'schema_version':1,'package_kind':'mirage-model-execution-package',
        'compiler_id':model_compiler_id,'identity':plan['identity'],
        'plan':{'relative_path':'plan.json','index_sha256':_sha(package/'plan.json')},
        'resident':{'relative_path':'resident/index.json','index_sha256':_sha(package/'resident/index.json')},
        'experts':[{'owner':owner,'relative_path':f'experts/{owner}/index.json','index_sha256':_sha(destination/'index.json')}],
        **({'artifacts':artifacts} if artifacts else {}),
        'totals':{'resident_pack_bytes':result['pack_bytes'],'expert_pack_bytes':expert['pack_bytes'],
                  'expert_blocks':len(expert['blocks']),'expert_packages':1}}
    _put(package/'model.index.json',root)
    verify_model_package(package,payload_hashes=False)
    root_sha = _sha(package/'model.index.json')
    _put(candidate/'mounts.json',{'schema_version':1,'kind':'deepseek-v41-rank-package-mounts',
        'model_index_sha256':root_sha,'mounts':mounts})
    return root_sha, result


def assemble_nvfp4_stage(source: Path, *, inputs: Path, rank: int, expert_package: Path,
                         literal_evidence: Path, rope_literal: Path, output: Path,
                         source_lock: Nvfp4SourceLock | None = None) -> dict:
    _rank(rank)
    _check_output_roots(output, source, inputs, expert_package)
    verified = load_verified_nvfp4_source(source, source_lock=source_lock)
    inputs,expert_package = Path(inputs).resolve(),Path(expert_package).resolve()
    physical,plans,layout,input_identities = _load_inputs(verified,inputs)
    plan = plans[rank]
    expert,expert_identities = _expert_admission(verified,inputs,expert_package,rank,physical,plan,layout)
    literal_evidence,rope_literal = Path(literal_evidence).resolve(),Path(rope_literal).resolve()
    evidence_names = ['native-engram-hash/oracle/receipt.json',
        *[f'native-engram-hash/oracle/{name}' for name in HASH_LITERALS.values()],
        'native-layer2-full/oracle/rope_positions0_1_fp32.bin',
        'native-layer24-full/oracle/rope_positions0_512_fp32.bin']
    evidence_identities = _observe(literal_evidence,evidence_names)
    rope_identities = _observe(rope_literal.parent,[rope_literal.name,rope_literal.name+'.json'])
    literals,literal_provenance = _load_literals(literal_evidence,rope_literal)
    recipes = compile_deepseek_v41_rank_resident_recipes(verified.contract,plan,rank)
    transform = {'source_verification_sha256':_sha(inputs/'source-verification.json'),
        'source_audit':asdict(verified.audit),'source_layout_sha256':verified.inspection.layout_sha256,
        'kernel_layout_sha256':layout.layout_sha256,'tp_rank':rank,'transform':f'official-tp2-rank{rank}-shard-v2',
        'plan_sha256':_sha(inputs/f'rank{rank}/plan.json'),'build_inputs_sha256':_sha(inputs/'build-inputs.json'),
        'tokenizer_sha256':TOKENIZER_SHA256,**literal_provenance}
    def build(candidate):
        def audit(result):
            return _audit_nvfp4_resident(verified,result,rank)
        root_sha,result = _assemble_model(verified,candidate,rank,plan,expert_package,expert,recipes,literals,transform,
            resident_views=RESIDENT_VIEWS,resident_pack_bytes=RESIDENT_PACK_BYTES,byte_audit=audit)
        for name in ('config.json','hf_quant_config.json','model.safetensors.index.json'):
            shutil.copyfile(verified.root/name,candidate/name)
        shutil.copyfile(inputs/'kernel-layout.json',candidate/'kernel-layout.json')
        shutil.copyfile(expert_package/'package-identity.json',candidate/'package-identity.json')
        _put(candidate/'source-verification.json',verified.provenance)
        if source_lock is not None: _put(candidate/'source-lock.json',source_lock.to_dict())
        _put(candidate/'literal-provenance.json',literal_provenance)
        provenance = {'schema_version':1,'kind':'deepseek-v41-nvfp4-native-stage',
            'tp_rank':rank,'state':'incomplete-unbound','model_executed':False,
            'model_index_sha256':root_sha,'expert_producer_identity_sha256':_sha(candidate/'package-identity.json'),
            'transform_contract':transform,'resident_pack_sha256':result['pack_sha256'],
            'source_verification_sha256':_sha(candidate/'source-verification.json'),
            'literal_provenance_sha256':_sha(candidate/'literal-provenance.json')}
        provenance['stage_files'] = {str(p.relative_to(candidate)):_sha(p) for p in candidate.rglob('*')
            if p.is_file() and p.stat().st_size and p.name != 'resident.pack'}
        _put(candidate/'stage-provenance.json',provenance)
        _check_files(verified.root,verified.identities)
        _check_files(inputs,input_identities)
        _check_files(expert_package,expert_identities)
        _check_files(literal_evidence,evidence_identities)
        _check_files(rope_literal.parent,rope_identities)
        return provenance
    return _publish(output,build)


def assemble_composition_stage(source: Path, *, inputs: Path, composition: CompositionLock,
                               rank: int, expert_package: Path, literal_evidence: Path,
                               rope_literal: Path, rope_receipt_sha256: str, output: Path) -> dict:
    """Assemble source-only native bytes and external placeholders, still unbound."""
    from ..native_package import verify_native_literal_inputs, _literal_identities
    _rank(rank)
    rope_path = Path(rope_literal).expanduser()
    _check_output_roots(output, source, inputs, expert_package, literal_evidence,
                        rope_path, rope_path.with_name(rope_path.name + '.json'))
    profile = _native_profile(composition)
    verified = load_composition_source(source, composition=composition)
    inputs, expert_package = Path(inputs).resolve(), Path(expert_package).resolve()
    physical, plans, layout, input_identities = _load_inputs(verified, inputs, composition=composition)
    plan = plans[rank]
    expert, expert_identities = _expert_admission(verified, inputs, expert_package, rank,
        physical, plan, layout, composition=composition)
    literal_evidence, rope_literal = Path(literal_evidence).resolve(), rope_path.absolute()
    literal_identities = _literal_identities(verified, literal_evidence, rope_literal)
    literals, literal_provenance, original_receipts = verify_native_literal_inputs(
        verified, composition.source, evidence=literal_evidence, rope_literal=rope_literal,
        receipt_sha256=rope_receipt_sha256)
    recipes = compile_deepseek_v41_rank_resident_recipes(verified.contract, plan, rank)
    transform = {'architecture_profile': profile.profile_id, 'attention_profile': profile.attention_profile,
        'source_lock_sha256': composition.source.source_sha256,
        'source_verification_sha256': _sha(inputs / 'source-verification.json'),
        'source_audit': verified.audit.to_dict(), 'source_layout_sha256': verified.inspection.layout_sha256,
        'kernel_layout_sha256': layout.layout_sha256, 'tp_rank': rank,
        'transform': f'official-tp2-rank{rank}-shard-v2',
        'plan_sha256': _sha(inputs / f'rank{rank}/plan.json'),
        'build_inputs_sha256': _sha(inputs / 'build-inputs.json'),
        'tokenizer_sha256': composition.source.tokenizer_sha256, **literal_provenance}
    def build(candidate):
        def audit(result):
            value = audit_rank_resident([(t.name, t.dtype, t.shape)
                for t in verified.inspection.tensor_records], result['views'], tp_rank=rank,
                compress_ratios=verified.contract.compress_ratios)
            _require(value['package_resident_bytes'] == result['data_bytes'],
                     'computed native resident data byte audit differs')
            return value
        root_sha, result = _assemble_model(verified, candidate, rank, plan, expert_package,
            expert, recipes, literals, transform, resident_views=RESIDENT_VIEWS,
            resident_pack_bytes=RESIDENT_PACK_BYTES, byte_audit=audit,
            resident_compiler_id='mirage.deepseek_v41.rank_resident.v1',
            model_compiler_id='mirage.deepseek_v41.rank_local_text.v1')
        for name in profile.metadata_filenames:
            shutil.copyfile(verified.root / name, candidate / name)
        for name in ('kernel-layout.json', 'source-lock.json'):
            shutil.copyfile(inputs / name, candidate / name)
        shutil.copyfile(expert_package / 'package-identity.json', candidate / 'package-identity.json')
        for name, raw in original_receipts.items():
            path = candidate / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        _put(candidate / 'source-verification.json', verified.provenance)
        _put(candidate / 'literal-provenance.json', literal_provenance)
        provenance = {'schema_version': 1, 'kind': 'deepseek-v41-native-stage',
            'tp_rank': rank, 'state': 'incomplete-unbound', 'model_executed': False,
            'architecture_profile': profile.profile_id, 'attention_profile': profile.attention_profile,
            'source_lock_sha256': composition.source.source_sha256,
            'model_index_sha256': root_sha, 'resident_pack_sha256': result['pack_sha256'],
            'expert_pack_sha256': expert['pack_sha256'],
            'expert_producer_identity_sha256': _sha(candidate / 'package-identity.json'),
            'transform_contract': transform,
            'source_verification_sha256': _sha(candidate / 'source-verification.json'),
            'literal_provenance_sha256': _sha(candidate / 'literal-provenance.json')}
        provenance['stage_files'] = {str(p.relative_to(candidate)): _sha(p)
            for p in candidate.rglob('*') if p.is_file() and p.stat().st_size and p.name != 'resident.pack'}
        _put(candidate / 'stage-provenance.json', provenance)
        _check_files(verified.root, verified.identities)
        _check_files(inputs, input_identities)
        _check_files(expert_package, expert_identities)
        for root, observed in literal_identities:
            _check_files(root, observed)
        _check_native_exclusions(verified.root)
        return provenance
    return _publish(output, build)


def _validate_stage_provenance(stage, rank, *, composition=None):
    provenance = _json(stage/'stage-provenance.json','stage provenance')
    expected_kind = 'deepseek-v41-nvfp4-native-stage' if composition is None else 'deepseek-v41-native-stage'
    _require(provenance.get('kind') == expected_kind and
             provenance.get('tp_rank') == rank and provenance.get('state') == 'incomplete-unbound' and
             provenance.get('model_executed') is False, 'stage assembly provenance differs')
    files = provenance.get('stage_files')
    _require(isinstance(files,dict) and files and all(
        isinstance(name,str) and not Path(name).is_absolute() and '..' not in Path(name).parts for name in files),
        'stage file provenance is malformed')
    identities = _observe(stage,set(files)|{'stage-provenance.json'})
    _require(all(_sha(stage/name) == digest for name,digest in files.items()), 'assembled stage metadata changed')
    _require(_sha(stage/'model/model.index.json') == provenance['model_index_sha256'], 'stage root differs')
    if composition is not None:
        profile = _native_profile(composition)
        _check_native_stage_namespace(stage)
        transform = provenance.get('transform_contract', {})
        _require(provenance.get('architecture_profile') == profile.profile_id and
            provenance.get('attention_profile') == profile.attention_profile and
            provenance.get('source_lock_sha256') == composition.source.source_sha256 and
            transform.get('source_lock_sha256') == composition.source.source_sha256,
            'native stage source/profile differs')
        root = _json(stage/'model/model.index.json', 'native root')
        resident = _json(stage/'model/resident/index.json', 'native resident')
        expert = _json(stage/'model'/root['experts'][0]['relative_path'], 'native expert')
        _require(provenance.get('resident_pack_sha256') == resident['pack_sha256'] and
            provenance.get('expert_pack_sha256') == expert['pack_sha256'], 'native stage payload provenance differs')
        for name, field in (('source-verification.json', 'source_verification_sha256'),
                ('literal-provenance.json', 'literal_provenance_sha256'),
                ('package-identity.json', 'expert_producer_identity_sha256')):
            _require(_sha(stage/name) == provenance.get(field), 'native stage retained provenance differs')
        literal = _json(stage/'literal-provenance.json', 'native literal')
        _require(all(_sha(stage/'literal-inputs'/name) == literal['original_receipt_sha256'][name]
            for name in ('rope-generation-receipt.json', 'engram-hash-receipt.json')),
            'native stage original literal receipts differ')
    return provenance,identities


def _bind_nvfp4_stage(stage: Path, *, rank: int, resident_states: int, mem_total_bytes: int, composition: CompositionLock | None = None) -> dict:
    _rank(rank)
    stage = Path(stage).expanduser().resolve()
    _require(not (stage/'publication.json').exists(), 'refusing to overwrite an existing sealed stage')
    _require(type(resident_states) is int and 1 <= resident_states <= 8, 'resident states must be 1 through 8')
    provenance,identities = _validate_stage_provenance(stage,rank)
    selected = {'composition':composition} if composition is not None else {}
    if composition is not None:
        from .prepare import _stage_documents
        _stage_documents(stage,rank,composition=composition)
    root_sha = provenance['model_index_sha256']
    model = stage/'model'
    verify_model_package(model,payload_hashes=True)
    runtime = describe_model_runtime_package(model)
    _require(len(runtime.expert_pools) == 1, 'stage must contain one expert pool')
    plan = _json(model/'plan.json','model plan')
    _require(plan['identity']['graph_variant'].endswith(f'tp2-rank{rank}'), 'wrong rank stage plan')
    layout = load_nvfp4_kernel_layout(stage/'kernel-layout.json')
    pool = runtime.expert_pools[0]
    activation = {'schema_version':1,'runtime_abi':'mirage-model-runtime-v1','target':plan['identity'],
        'model_package_dir':'model','binding_receipt':'binding.json','model_index_sha256':root_sha,
        'limits':{'sessions':1,'positions':POSITIONS,'cuda_uma_ceiling_bytes':mem_total_bytes},
        'expert_pools':[{'pool_id':'text-routed','kernel_id':pool.kernel_id,'quantization_id':pool.quantization_id,
                         'slots':1,'stream_slots':0,'demand_slots':1,'prewarm_blocks':0}],
        'io':{'mode':'io-uring-direct','queue_depth':1,'register_files':True,'register_buffers':'disabled'},
        'integrity':{'activation':'verified-model-binding','fault':'retained-fd'}}
    # Derive the actual NV budget/slots before exposing binding or activation.
    derived = _derive_profile(plan=plan,rank=rank,model_index_sha256=root_sha,
        plan_sha256=_sha(model/'plan.json'),resident_pack_bytes=runtime.resident_pack_bytes,
        expert_block_count=runtime.expert_block_count,activation=activation,deployment={},
        resident_states=resident_states,mem_total_bytes=mem_total_bytes,layout=layout)
    generated = ('binding.json','activation.json','memory-budget.json','nvfp4-profile.json')
    if composition is not None:
        generated += ('composition-lock.json',)
    _require(not any((stage/name).exists() for name in generated), 'partial binding exists; use a new stage')
    try:
        if composition is not None:
            write_composition_lock(stage/'composition-lock.json',composition)
        binding = bind_model_package(model,stage/'binding.json',expected_model_index_sha256=root_sha)
        validate_model_binding(model,binding,expected_model_index_sha256=root_sha)
        _put(stage/'activation.json',derived['activation'])
        _put(stage/'memory-budget.json',derived['memory_budget'])
        profile = prepare_nvfp4_profile(stage,rank=rank,resident_states=resident_states,
            mem_total_bytes=mem_total_bytes,layout=layout,**selected)
        _put(stage/'nvfp4-profile.json',profile)
        validate_nvfp4_profile(stage,profile,layout=layout,**selected)
        validate_model_activation(parse_model_activation_manifest(profile['activation'],base=stage))
        _check_files(stage,identities)
        validate_model_binding(model,binding,expected_model_index_sha256=root_sha)
        completion = {'schema_version':1,'kind':'deepseek-v41-nvfp4-native-stage-completion',
            'tp_rank':rank,'model_index_sha256':root_sha,'stage_provenance_sha256':_sha(stage/'stage-provenance.json'),
            'binding_sha256':_sha(stage/'binding.json'),'profile_sha256':profile['profile_sha256'],
            'activation_sha256':profile['activation_sha256'],'memory_budget_sha256':profile['memory_budget_sha256'],
            'resident_states':resident_states,'positions':[POSITIONS]*resident_states,
            'mem_total_bytes':mem_total_bytes,'model_executed':False}
        if composition is not None:
            completion['composition_sha256'] = composition.composition_sha256
        for name in generated:
            with (stage/name).open('rb') as stream:
                os.fsync(stream.fileno())
        _fsync_directory(stage)
        # Final marker only after all actual payload/profile/activation checks.
        temporary = stage/'.publication.json.tmp'
        _put(temporary,completion)
        with temporary.open('rb') as stream:
            os.fsync(stream.fileno())
        temporary.replace(stage/'publication.json')
        _fsync_directory(stage)
        return completion
    except BaseException:
        for name in (*generated,'.publication.json.tmp','publication.json'):
            (stage/name).unlink(missing_ok=True)
        raise


def bind_nvfp4_stage(stage: Path, *, rank: int, resident_states: int, mem_total_bytes: int, composition: CompositionLock | None = None) -> dict:
    stage = Path(stage).expanduser().resolve()
    _require(stage.is_dir(), 'bind requires an existing assembled stage')
    lock = stage/'.bind.lock'
    try:
        descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise MirageError('stage bind is already in progress (exclusive .bind.lock)') from exc
    try:
        os.close(descriptor)
        return _bind_nvfp4_stage(stage, rank=rank, resident_states=resident_states, mem_total_bytes=mem_total_bytes,composition=composition)
    finally:
        lock.unlink(missing_ok=True)


def _unlink_native_owned(path, descriptor):
    """Only unlink a path still naming the inode held open by this transaction."""
    try:
        current = path.lstat()
    except FileNotFoundError:
        return False
    owned = os.fstat(descriptor)
    if (current.st_dev, current.st_ino) != (owned.st_dev, owned.st_ino):
        return False
    path.unlink()
    return True


class _NativeBindOutputs:
    """Exclusive native metadata writes with retained inode ownership for rollback."""
    def __init__(self, root):
        self.root = root
        self.descriptors = {}
        self.identities = {}
        self.hashes = {}

    def create(self, name, value):
        payload = _encoded(value)
        descriptor = os.open(self.root/name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
        self.descriptors[name] = descriptor
        with os.fdopen(os.dup(descriptor), 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        self.identities[name] = LocalFileIdentity.from_stat(os.fstat(descriptor))
        self.hashes[name] = hashlib.sha256(payload).hexdigest()

    def check(self):
        _check_files(self.root, self.identities)
        _require(all(_sha(self.root/name) == digest for name, digest in self.hashes.items()),
            'native binding output bytes changed')
        _check_files(self.root, self.identities)

    def publish_completion(self):
        temporary, final = '.publication.json.tmp', 'publication.json'
        self.check()
        before = self.identities[temporary]
        self.descriptors[final] = os.dup(self.descriptors[temporary])
        try:
            os.link(self.root/temporary, self.root/final)
        except FileExistsError:
            # A colliding name was not created by this transaction, even if
            # another writer linked it to our temporary inode.
            os.close(self.descriptors.pop(final))
            raise
        self.hashes[final] = self.hashes[temporary]
        _require(_unlink_native_owned(self.root/temporary, self.descriptors[temporary]),
            'native completion temporary inode changed')
        os.close(self.descriptors.pop(temporary))
        del self.identities[temporary]
        del self.hashes[temporary]
        after = LocalFileIdentity.from_stat(os.fstat(self.descriptors[final]))
        # Link/unlink changes ctime, but cannot change the original bytes,
        # size, mtime or held inode. Capture the final identity before fsync.
        _require((before.device, before.inode, before.size, before.mtime_ns) ==
            (after.device, after.inode, after.size, after.mtime_ns),
            'native completion inode/bytes changed during publication')
        self.identities[final] = after
        self.check()

    def rollback(self):
        for name, descriptor in self.descriptors.items():
            _unlink_native_owned(self.root/name, descriptor)

    def close(self):
        for descriptor in self.descriptors.values():
            os.close(descriptor)


def _bind_composition_stage(stage, *, composition, rank, resident_states, mem_total_bytes,
        additional_host_reserve_bytes, scheduling):
    _rank(rank)
    _native_profile(composition)
    _check_native_stage_namespace(stage)
    _require(not (stage/'publication.json').exists() and not (stage/'publication.json').is_symlink(),
        'refusing to overwrite an existing sealed stage')
    generated = ('binding.json', 'activation.json', 'memory-budget.json', 'runtime-profile.json')
    forbidden = ('composition-lock.json', 'composition-receipt.json', 'overlay-manifest.json',
        'overlay-provenance.json', 'overlay-verification.json', '.publication.json.tmp')
    _require(not any((stage/name).exists() or (stage/name).is_symlink()
        for name in (*generated, *forbidden)), 'partial binding or composition exists; use a new base stage')
    provenance, identities = _validate_stage_provenance(stage, rank, composition=composition)
    _native_stage_documents(stage, rank, composition=composition)
    root_sha = provenance['model_index_sha256']
    model = stage/'model'
    # Payload ownership stays with the caller: verify, never copy or mount.
    verify_model_package(model, payload_hashes=True)
    runtime = describe_model_runtime_package(model)
    _require(len(runtime.expert_pools) == 1, 'native stage requires one expert pool')
    plan = _json(model/'plan.json', 'native plan')
    pool = runtime.expert_pools[0]
    activation = {'schema_version': 1, 'runtime_abi': 'mirage-model-runtime-v1',
        'target': plan['identity'], 'model_package_dir': 'model', 'binding_receipt': 'binding.json',
        'model_index_sha256': root_sha,
        'limits': {'sessions': 1, 'positions': POSITIONS, 'cuda_uma_ceiling_bytes': mem_total_bytes},
        'expert_pools': [{'pool_id': 'text-routed', 'kernel_id': pool.kernel_id,
            'quantization_id': pool.quantization_id, 'slots': 1, 'stream_slots': 0,
            'demand_slots': 1, 'prewarm_blocks': 0}],
        'io': {'mode': 'io-uring-direct', 'queue_depth': 1, 'register_files': True,
            'register_buffers': 'disabled'},
        'integrity': {'activation': 'verified-model-binding', 'fault': 'retained-fd'}}
    derived = derive_native_profile(plan=plan, rank=rank, model_index_sha256=root_sha,
        plan_sha256=_sha(model/'plan.json'), resident_pack_bytes=runtime.resident_pack_bytes,
        expert_block_count=runtime.expert_block_count, activation=activation, deployment={},
        resident_states=resident_states, mem_total_bytes=mem_total_bytes,
        source_lock_sha256=composition.source.source_sha256, scheduling=scheduling,
        additional_host_reserve_bytes=additional_host_reserve_bytes)
    mounts = _json(stage/'mounts.json', 'native mounts')['mounts']
    # Only the small mounted-file set is retained here; no repeated full source
    # rehash is needed for a namespace recheck at the publication boundary.
    source_pins = []
    for row in mounts:
        path = Path(row['source']).expanduser().absolute()
        if path.exists() or path.is_symlink():
            source_pins.append((path, _identity(path)))
    outputs = _NativeBindOutputs(stage)
    def check_boundary():
        _check_files(stage, identities)
        outputs.check()
        _check_native_stage_namespace(stage)
        for path, identity in source_pins:
            _require(_identity(path) == identity, 'native mounted source changed during binding')
            _check_native_exclusions(path.parent)
    check_boundary()
    try:
        # The generic binding writer replaces its receipt path. Confine that
        # behavior to a private directory, then exclusively create the public file.
        with tempfile.TemporaryDirectory(prefix='.native-bind.', dir=stage) as directory:
            binding = bind_model_package(model, Path(directory)/'binding.json',
                expected_model_index_sha256=root_sha)
        outputs.create('binding.json', binding.to_dict())
        validate_model_binding(model, binding, expected_model_index_sha256=root_sha)
        outputs.create('activation.json', derived['activation'])
        outputs.create('memory-budget.json', derived['memory_budget'])
        profile = prepare_composition_profile(stage, composition=composition, rank=rank,
            resident_states=resident_states, mem_total_bytes=mem_total_bytes,
            additional_host_reserve_bytes=additional_host_reserve_bytes, scheduling=scheduling)
        outputs.create('runtime-profile.json', profile)
        validate_composition_profile(stage, profile, composition=composition)
        validate_model_activation(parse_model_activation_manifest(profile['activation'], base=stage))
        check_boundary()
        validate_model_binding(model, binding, expected_model_index_sha256=root_sha)
        completion = {'schema_version': 1, 'kind': 'deepseek-v41-native-stage-completion',
            'tp_rank': rank, 'architecture_profile': composition.recipe.architecture_profile,
            'attention_profile': 'flash_1017_v1', 'source_lock_sha256': composition.source.source_sha256,
            'model_index_sha256': root_sha, 'stage_provenance_sha256': _sha(stage/'stage-provenance.json'),
            'binding_sha256': _sha(stage/'binding.json'), 'profile_sha256': profile['profile_sha256'],
            'activation_sha256': profile['activation_sha256'],
            'memory_budget_sha256': profile['memory_budget_sha256'], 'resident_states': resident_states,
            'positions': profile['positions'], 'mem_total_bytes': mem_total_bytes,
            'slot_count': profile['slot_count'], 'stream_slots': profile['stream_slots'],
            'slot_bytes': profile['slot_bytes'], 'model_executed': False}
        for name in generated:
            with (stage/name).open('rb') as stream: os.fsync(stream.fileno())
        _fsync_directory(stage)
        outputs.create('.publication.json.tmp', completion)
        check_boundary()
        validate_model_binding(model, binding, expected_model_index_sha256=root_sha)
        outputs.publish_completion()
        _fsync_directory(stage)
        check_boundary()
        validate_model_binding(model, binding, expected_model_index_sha256=root_sha)
        outputs.check()
        return completion
    except BaseException:
        outputs.rollback()
        raise
    finally:
        outputs.close()


def bind_composition_stage(stage, *, composition, rank, resident_states,
        mem_total_bytes, additional_host_reserve_bytes, scheduling) -> dict:
    stage = Path(stage).expanduser().resolve()
    _require(stage.is_dir(), 'bind requires an existing assembled stage')
    lock = stage/'.bind.lock'
    try:
        descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise MirageError('stage bind is already in progress (exclusive .bind.lock)') from exc
    try:
        return _bind_composition_stage(stage, composition=composition, rank=rank,
            resident_states=resident_states, mem_total_bytes=mem_total_bytes,
            additional_host_reserve_bytes=additional_host_reserve_bytes, scheduling=scheduling)
    finally:
        try:
            _unlink_native_owned(lock, descriptor)
        finally:
            os.close(descriptor)


def _check_pair_facts(rank0: Path, rank1: Path) -> dict:
    provenances = [_validate_stage_provenance(Path(path),rank)[0]
                   for rank,path in enumerate((rank0,rank1))]
    for name in ('source_verification_sha256','literal_provenance_sha256'):
        _require(all(isinstance(p.get(name),str) and len(p[name]) == 64 for p in provenances) and
                 provenances[0][name] == provenances[1][name], f'paired stage source/literal identity differs: {name}')
    for name in ('source_layout_sha256','kernel_layout_sha256','tokenizer_sha256'):
        values = [p.get('transform_contract',{}).get(name) for p in provenances]
        _require(values[0] is not None and values[0] == values[1], f'paired stage transform identity differs: {name}')
    for path,provenance in zip((rank0,rank1),provenances):
        for name,field in (('source-verification.json','source_verification_sha256'),
                           ('literal-provenance.json','literal_provenance_sha256')):
            _require(_sha(Path(path)/name) == provenance[field], 'paired source/literal document digest differs')
    plans = [_json(Path(path)/'model/plan.json','paired plan') for path in (rank0,rank1)]
    for rank,(path,plan,provenance) in enumerate(zip((rank0,rank1),plans,provenances)):
        transform = provenance['transform_contract']
        _require(plan['identity']['source_layout_sha256'] == transform['source_layout_sha256'] and
                 plan['identity']['tokenizer_sha256'] == transform['tokenizer_sha256'] and
                 load_nvfp4_kernel_layout(Path(path)/'kernel-layout.json').layout_sha256 == transform['kernel_layout_sha256'] and
                 plan['identity']['graph_variant'].endswith(f'tp2-rank{rank}'), 'paired frozen transform/plan joins differ')
    common = lambda plan: {k:v for k,v in plan['identity'].items() if k not in ('graph_sha256','graph_variant')}
    _require(common(plans[0]) == common(plans[1]), 'paired model/source/tokenizer identities differ')
    domains = [{d['layer_id']:d for d in plan['routed_domains']} for plan in plans]
    _require(set(domains[0]) == set(domains[1]) and all(len(d) == len(p['routed_domains'])
             for d,p in zip(domains,plans)), 'paired routed domain closure differs')
    split = [all(d.get('expert_kernel_id') == COLSPLIT_KERNEL_ID for d in plan['routed_domains']) and
             bool(plan['routed_domains']) for plan in plans]
    _require(split[0] == split[1], 'paired routed expert topologies differ')
    for layer in domains[0]:
        first,second = domains[0][layer],domains[1][layer]
        if split[0]:
            # TP2 column split: each rank holds the column half of every Expert.
            _require(first == second and first['expert_id_start'] == 0 and first['expert_count'] % 2 == 0 and
                     first['owned_expert_start'] == 0 and first['owned_expert_count'] == first['expert_count'],
                     'paired column-split Expert ranges differ')
            continue
        owned = {'owned_expert_start','owned_expert_count'}
        _require({k:v for k,v in first.items() if k not in owned} ==
                 {k:v for k,v in second.items() if k not in owned} and
                 first['expert_count'] % 2 == 0 and first['expert_id_start'] == 0 and
                 first['owned_expert_start'] == 0 and
                 first['owned_expert_count'] == second['owned_expert_count'] == first['expert_count']//2 and
                 second['owned_expert_start'] == first['owned_expert_count'],
                 'paired expert owner ranges are not complementary')
    return {'owners':['rank0','rank1'],'model_executed':False,
            'source_verification_sha256':provenances[0]['source_verification_sha256'],
            'literal_provenance_sha256':provenances[0]['literal_provenance_sha256']}


def validate_nvfp4_stage_pair(stage: Path, *, composition: CompositionLock | None = None) -> dict:
    """Final local handoff check; both stages and real bindings are required."""
    stage = Path(stage).expanduser().resolve()
    selected = {'composition':composition} if composition is not None else {}
    if composition is not None:
        for rank in (0,1):
            _require(_json(stage/f'rank{rank}/composition-lock.json','composition') == composition.to_dict(), 'paired composition lock differs')
    else:
        _require(not any((stage/f'rank{rank}/composition-lock.json').exists() for rank in (0,1)), 'paired composition requires explicit selection')
    facts = _check_pair_facts(stage/'rank0',stage/'rank1')
    ranks = {}
    for rank in (0,1):
        target = stage/f'rank{rank}'
        completion = _json(target/'publication.json','stage completion')
        profile = _json(target/'nvfp4-profile.json','NVFP4 profile')
        _require(completion.get('kind') == 'deepseek-v41-nvfp4-native-stage-completion' and
                 completion.get('tp_rank') == rank and completion.get('model_executed') is False and
                 completion.get('model_index_sha256') == _sha(target/'model/model.index.json') and
                 completion.get('stage_provenance_sha256') == _sha(target/'stage-provenance.json') and
                 completion.get('binding_sha256') == _sha(target/'binding.json') and
                 completion.get('profile_sha256') == profile.get('profile_sha256') and
                 completion.get('activation_sha256') == profile.get('activation_sha256') and
                 completion.get('memory_budget_sha256') == profile.get('memory_budget_sha256') and
                 completion.get('mem_total_bytes') == profile.get('mem_total_bytes') and
                 completion.get('resident_states') == profile.get('resident_states') and
                 completion.get('positions') == profile.get('positions'), 'paired completion/profile joins differ')
        if composition is not None:
            _require(completion.get('composition_sha256') == composition.composition_sha256,'paired completion composition differs')
        layout = load_nvfp4_kernel_layout(target/'kernel-layout.json')
        validate_nvfp4_profile(target,profile,layout=layout,**selected)
        validate_model_activation(parse_model_activation_manifest(profile['activation'],base=target))
        ranks[str(rank)] = completion
    _require(ranks['0']['resident_states'] == ranks['1']['resident_states'], 'paired allocated history counts differ')
    return {'schema_version':1,'kind':'deepseek-v41-nvfp4-stage-pair-validation',**facts,'ranks':ranks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    plan = commands.add_parser('plan')
    for flag in ('source','layout','tokenizer','output'):
        plan.add_argument('--'+flag,type=Path,required=True)
    assemble = commands.add_parser('assemble')
    for flag in ('source','inputs','expert-package','literal-evidence','rope-literal','output'):
        assemble.add_argument('--'+flag,type=Path,required=True)
    plan.add_argument('--composition-lock',type=Path)
    assemble.add_argument('--composition-lock',type=Path)
    assemble.add_argument('--rank',type=int,choices=(0,1),required=True)
    bind = commands.add_parser('bind')
    bind.add_argument('--composition-lock',type=Path)
    bind.add_argument('--stage',type=Path,required=True)
    bind.add_argument('--rank',type=int,choices=(0,1),required=True)
    bind.add_argument('--resident-states',type=int,choices=range(1,9),required=True)
    bind.add_argument('--mem-total-bytes',type=int,required=True)
    pair = commands.add_parser('check-pair')
    pair.add_argument('--composition-lock',type=Path)
    pair.add_argument('--stage',type=Path,required=True)
    args = vars(parser.parse_args())
    command = args.pop('command')
    lock_path = args.pop('composition_lock',None)
    if lock_path is not None:
        from mirage.model_composition import load_composition_lock
        composition = load_composition_lock(lock_path)
        args['source_lock' if command in ('plan','assemble') else 'composition'] = composition.source if command in ('plan','assemble') else composition
    try:
        result = {'plan':plan_nvfp4_stage_inputs,'assemble':assemble_nvfp4_stage,'bind':bind_nvfp4_stage,'check-pair':validate_nvfp4_stage_pair}[command](**args)
    except (MirageError,OSError) as exc:
        parser.exit(1,f'{exc}\n')
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__ == '__main__':
    main()
