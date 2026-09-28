"""Main-only bounded official prefix0..3 build, never a full-model build.

Model behavior and physical transforms belong to the existing Adapter/builders.
Separate phases retain durable builder checkpoints across interruption. No
expected activation, known Top-K trace or reference output selects the Experts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'runtime/backends/deepgemm_aot/tools')]

from freeze_graph import derive_prefix_graph

from mirage.adapters.glm_moe_dsa import GlmMoeDsaCompilerAdapter
from mirage.compiler import ModelPlanCompileRequest
from mirage.io_reader import read_file_bytes
from mirage.model_package import validate_model_plan

GRAPH_SHA = '9e44e039587301fcb4f07961b4eb39e586e09d486be4a066aa5b5c560c1c7404'
TOKENIZER_SHA = '19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d'
PLAN_SHA = '256540f4ca3a6285445f76d41824431927509cdfd15c381e0d2707b5fd13e810'
ROPE_SHA = '8cb5e2de77b2965e66121706f1ec7235c375b90f3e2b66b8321f26361bb90133'


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def derive_plan(raw):
    require(sha(raw) == GRAPH_SHA, 'official full graph identity differs')
    graph = derive_prefix_graph(raw, GRAPH_SHA, layer_count=4)
    target = graph['target']
    plan = GlmMoeDsaCompilerAdapter().compile_model_plan(ModelPlanCompileRequest(
        graph=graph, graph_sha256=sha(encoded(graph)), model_id=target['model_id'],
        revision=target['revision'], source_layout_sha256=target['layout_sha256'],
        tokenizer_sha256=TOKENIZER_SHA, checkpoint_storage_dtype='fp8', target_sm='sm_121',
        max_sessions=2, max_positions=128))
    validate_model_plan(plan)
    require(sha(encoded(plan)) == PLAN_SHA, 'bounded Plan changed; review before building')
    require((len(plan['nodes']),len(plan['resident_operands'])) == (60,85), 'bounded graph scope differs')
    require([(d['layer_id'],d['expert_count'],d['top_k']) for d in plan['routed_domains']] == [(3,256,8)],
            'complete routed domain scope differs')
    return graph, plan


def activation_manifest(plan, model_index_sha, kernel_id, quantization_id):
    from mirage.model_activation import ACTIVATION_INTEGRITY_V1

    sessions = plan['limits']['max_sessions']
    slots = sessions * max(domain['top_k'] for domain in plan['routed_domains'])
    return {'schema_version':1,'runtime_abi':'mirage-model-runtime-v1','target':plan['identity'],
            'model_package_dir':'model','binding_receipt':'binding.json','model_index_sha256':model_index_sha,
            'limits':{'sessions':sessions,'positions':plan['limits']['max_positions'],
                      'cuda_uma_ceiling_bytes':96*1024**3},
            'expert_pools':[{'pool_id':'main','kernel_id':kernel_id,'quantization_id':quantization_id,
                             'slots':slots,'demand_slots':slots,'prewarm_blocks':0}],
            'io':{'mode':'direct-pread','queue_depth':slots,'register_files':False,'register_buffers':'disabled'},
            'integrity':{'activation':ACTIVATION_INTEGRITY_V1,'fault':'sha256'}}


def validate_stage_tree(stage):
    """Static refusal before writes to this Main-owned, single-writer stage.

    Existing builders use pathnames; this is not an adversarial concurrent
    rename sandbox. The experimental stage is never shared with other writers.
    """
    require('..' not in stage.parts and not any(p.is_symlink() for p in (stage,*stage.parents)),
            'symlink/traversal staging path rejected')
    if not stage.exists():
        return
    require(stage.is_dir(), 'stage must be a directory')
    pending = [stage]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                require(not entry.is_symlink(), 'symlink inside staging tree rejected')
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
                else:
                    require(entry.is_file(follow_symlinks=False), 'nonregular staging artifact rejected')


def source_snapshot(root):
    return {str(p.relative_to(root)): sha(read_file_bytes(p))
            for folder in ('src/mirage','runtime/experiments/glm_moe_dsa','runtime/backends/deepgemm_aot/tools')
            for p in sorted((root/folder).rglob('*.py')) if '__pycache__' not in p.parts}


def require_source_snapshot(root, expected):
    require(source_snapshot(root) == expected, 'source snapshot changed during build')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--graph', type=Path, required=True)
    parser.add_argument('--rope', type=Path, required=True)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--phase', choices=('preflight','resident','experts','publish'), required=True)
    parser.add_argument('--publish-to', type=Path)
    args = parser.parse_args()
    require((args.publish_to is not None) == (args.phase == 'publish'), 'publish requires a fresh destination')
    from mirage.inspection import inspect_model
    from mirage.resident_build import _write_json_atomic

    graph, plan = derive_plan(read_file_bytes(args.graph))
    inspection = inspect_model(args.source)
    target = graph['target']
    require(not inspection.warnings and inspection.hidden_layers == 78 and
            (inspection.model_id, inspection.revision, inspection.layout_sha256) ==
            (target['model_id'],target['revision'],target['layout_sha256']), 'official full inventory differs')
    require(sha(read_file_bytes(args.source/'tokenizer.json')) == TOKENIZER_SHA, 'tokenizer differs')
    # Refuse stale metadata from the old Flash experiment even if it has similar
    # family names; physical ownership is re-derived from this actual inventory.
    require(inspection.model_id == 'zai-org/GLM-5.3' and
            inspection.revision == '187fb9fff6319062325ff825627ef6db084d9bc6', 'wrong Target')
    from mirage.adapters.glm_moe_dsa_resident import _derive_recipes, _load_config
    recipes = _derive_recipes(plan, inspection, _load_config(args.source))
    require([v for r in recipes for v in r.view_ids] ==
            [v['view_id'] for v in plan['resident_operands']], 'Resident source closure differs')

    stage = args.stage.absolute()
    validate_stage_tree(stage)
    require(stage.parent.is_dir() and stage.name.startswith('prefix3-'), 'explicit prefix3 staging directory required')
    resident_bound = sum(v['bytes'] for v in plan['resident_operands']) + 4096*len(plan['resident_operands'])
    expert_bound = 9739173888
    fs = os.statvfs(stage.parent)
    reserve = (fs.f_blocks*fs.f_frsize*15+99)//100
    require(fs.f_bavail*fs.f_frsize >= 2*(resident_bound+expert_bound)+2*1024**3+reserve and
            fs.f_favail >= 300, 'bounded Build disk/inode reserve failed')
    sources = source_snapshot(REPO)
    package = stage/'model'
    if args.phase == 'preflight':
        require(not stage.exists(), 'preflight stage must be fresh')
        package.mkdir(parents=True)
        _write_json_atomic(stage/'prefix.graph.json',graph)
        _write_json_atomic(package/'plan.json',plan)
        require_source_snapshot(REPO,sources)
        _write_json_atomic(stage/'preflight.json',{
            'schema_version':1, 'kind':'bounded-prefix3-build-preflight',
            'plan_sha256':PLAN_SHA, 'source_sha256':sources, 'target':plan['identity'],
            'nodes':60,'resident_views':85,'resident_data_bytes':resident_bound-4096*85,
            'resident_recipes':len(recipes),'routed_experts':256,'expert_pack_bound':expert_bound,
            'available_bytes':fs.f_bavail*fs.f_frsize,'reserve_bytes':reserve,
            'cuda_uma_ceiling_bytes':96*1024**3,'native_execution':False,'full_model':False})
        print('PREFLIGHT',stage,PLAN_SHA,flush=True)
        return
    preflight = json.loads(read_file_bytes(stage/'preflight.json'))
    require(preflight['source_sha256'] == sources and preflight['plan_sha256'] == PLAN_SHA,
            'source/Plan changed since preflight; do not reuse recovery state')
    require(read_file_bytes(package/'plan.json') == encoded(plan), 'staged Plan mutated')
    if args.phase == 'resident':
        from mirage.adapters.glm_moe_dsa_resident import (
            compile_glm_moe_dsa_fp8_resident_package,
        )
        result = compile_glm_moe_dsa_fp8_resident_package(
            inspection,package/'plan.json',args.source,package/'resident',checkpoint_recipes=1,
            rope_table_dir=args.rope,rope_table_sha256=ROPE_SHA)
        require(len(result['views']) == 85, 'Resident view count differs')
        require_source_snapshot(REPO,sources)
        print('RESIDENT',result['pack_bytes'],result['pack_sha256'],flush=True)
    elif args.phase == 'experts':
        from mirage.adapters.glm_moe_dsa_compiler import (
            compile_glm_moe_dsa_fp8_expert_package,
        )
        from mirage.model import ExpertKey
        from mirage.ownership import plan_expert_ownership
        from mirage.physical import build_physical_manifest
        ownership = plan_expert_ownership(inspection,('node-a',))
        manifest = build_physical_manifest(inspection,ownership)
        keys = tuple(ExpertKey(domain['layer_id'], expert) for domain in plan['routed_domains']
                     for expert in range(domain['expert_id_start'],domain['expert_id_start']+domain['expert_count']))
        require(len(keys) == 256, 'incomplete Expert domain')
        result = compile_glm_moe_dsa_fp8_expert_package(
            manifest,args.source,package/'experts/node-a',owner='node-a',experts=keys,
            target_sm='sm_121',checkpoint_blocks=1)
        require(result.pack_bytes == expert_bound and len(result.blocks) == 256, 'Expert pack extent differs')
        require_source_snapshot(REPO,sources)
        print('EXPERTS',result.pack_bytes,result.pack_sha256,flush=True)
    else:
        from aot_freeze_support import publish_staging_directory

        from mirage.model_activation import (
            load_model_activation_manifest,
            validate_model_activation,
        )
        from mirage.model_binding import bind_model_package
        from mirage.model_package import verify_model_package
        from mirage.package import (
            load_execution_package_manifest,
            verify_execution_package,
        )
        from mirage.resident_build import verify_resident_package
        destination = args.publish_to.absolute()
        require(not destination.exists() and not any(p.is_symlink() for p in (destination,*destination.parents)),
                'publish destination must be fresh, non-symlink')
        resident = verify_resident_package(package/'resident')
        expert = verify_execution_package(package/'experts/node-a')
        manifest = load_execution_package_manifest(package/'experts/node-a')
        model = {'schema_version':1,'package_kind':'mirage-model-execution-package',
                 'compiler_id':'mirage-official-prefix-experiment-v1','identity':plan['identity'],
                 'plan':{'relative_path':'plan.json','index_sha256':PLAN_SHA},
                 'resident':{'relative_path':'resident/index.json','index_sha256':sha(read_file_bytes(package/'resident/index.json'))},
                 'experts':[{'owner':'node-a','relative_path':'experts/node-a/index.json',
                             'index_sha256':sha(read_file_bytes(package/'experts/node-a/index.json'))}],
                 'totals':{'resident_pack_bytes':resident.pack_bytes,'expert_pack_bytes':expert.pack_bytes,
                           'expert_blocks':256,'expert_packages':1}}
        require(resident.verified_views == 85 and len(manifest.blocks) == 256 and expert.pack_bytes == expert_bound,
                'complete Package scope differs')
        _write_json_atomic(package/'model.index.json',model)
        verified = verify_model_package(package)
        bind_model_package(package,stage/'binding.json',expected_model_index_sha256=verified.model_index_sha256)
        activation = activation_manifest(plan,verified.model_index_sha256,manifest.kernel_id,manifest.quantization_id)
        _write_json_atomic(stage/'activation.json',activation)
        admission = validate_model_activation(load_model_activation_manifest(stage/'activation.json'))
        _write_json_atomic(stage/'publication.json',{'schema_version':1,'verification':verified.to_dict(),
                           'activation':admission.to_dict(),'native_execution':False,'numerical_oracle':False,'full_model':False})
        require_source_snapshot(REPO,sources)
        validate_stage_tree(stage)
        publish_staging_directory(stage,destination)
        print('PUBLISHED',destination,verified.model_index_sha256,flush=True)


if __name__ == '__main__':
    main()
