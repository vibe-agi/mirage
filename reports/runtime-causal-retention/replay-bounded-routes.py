"""Main fixed-capacity sensitivity on ONE supplied-token four-layer capture.

No weights/storage/timing/online prefetch or full-model performance is measured.
The grid and decay are fixed before replay; this is not train/test evaluation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2])
parser.add_argument('--manifest',type=Path,default=Path(__file__).resolve().parent/'source-manifest.json')
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
REPO=args.repo.resolve(strict=True)
sys.path.insert(0,str(REPO/'src'))
from mirage.causal_replay import replay_retention
from mirage.io_reader import read_file_bytes
from mirage.trace_io import load_manifest, load_trace

ROOT=args.manifest.resolve(strict=True).parent
OUTPUT=args.output.absolute()
sha=lambda value:hashlib.sha256(value).hexdigest()
def require(ok,message):
    if not ok: raise RuntimeError(message)
require(not OUTPUT.exists(),'fresh replay output required')
require(sha(read_file_bytes(REPO/'src/mirage/causal_replay.py'))=='15b30309e5b22ef752e11bda99b13312a953e1df5fbaf78c5fd43d5c1b41c343','replayer source identity')
manifest_raw=read_file_bytes(args.manifest.resolve(strict=True))
require(sha(manifest_raw)=='71e284692d9e52a110280d248987544b8ff9f107bac4d2ebe48b26d23bfd610b','export manifest identity')
manifest=json.loads(manifest_raw)
require(manifest['phase']=='supplied_tokens' and manifest['cannot_extrapolate_75_layers'] is True,'scope mismatch')
for artifact in manifest['artifacts']:
    name=artifact['file']; require(Path(name).name==name,'artifact path')
    payload=read_file_bytes(ROOT/name)
    require(len(payload)==artifact['bytes'] and sha(payload)==artifact['sha256'],'export artifact identity')
events=load_trace(ROOT/'events.jsonl',role='target')
layout=load_manifest(ROOT/'layout.json')
require(len(events)==260 and len(layout.resident_bytes)==1024,'partial capture extent')
require(set(layout.resident_bytes.values())=={38043648},'final Block geometry')
OUTPUT.mkdir()
rows=[]
for blocks in (8,16,32,64,96,128,192,256):
    paired={}
    for policy in ('lru','decayed_frequency'):
        report=replay_retention(events,layout,capacity_bytes=blocks*38043648,
            policy=policy,decay=.99,initial_resident=(),reset_cache_between_requests=True,
            trace_scope='one official supplied-token prefix0..6 capture, 4 routed layers only; not full-model locality')
        require(report['native_execution'] is False and report['timing_model'] is None,'false execution/timing claim')
        total=report['totals']
        require(total['demand_experts']==2080 and total['demand_bytes']==2080*38043648,'demand ledger')
        require(total['demand_bytes']==total['hit_bytes']+total['modeled_read_bytes'],'read-byte ledger')
        encoded=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
        filename=f'{blocks}-blocks-{policy}.json'
        (OUTPUT/filename).write_bytes(encoded)
        row={'capacity_blocks':blocks,'capacity_bytes':blocks*38043648,'policy':policy,'decay':.99,
             'modeled_read_bytes':total['modeled_read_bytes'],'modeled_missing_experts':total['miss_experts'],
             'hit_experts':total['hit_experts'],'full_hit_events':total['full_hit_events'],
             'evicted_experts':total['evicted_experts'],'peak_resident_bytes':total['peak_resident_bytes'],
             'report_file':filename,'report_sha256':sha(encoded)}
        rows.append(row); paired[policy]=row
    baseline=paired['lru']['modeled_read_bytes']; candidate=paired['decayed_frequency']['modeled_read_bytes']
    print(json.dumps({'capacity_blocks':blocks,'lru_misses':paired['lru']['modeled_missing_experts'],
                     'decayed_misses':paired['decayed_frequency']['modeled_missing_experts'],
                     'modeled_read_reduction_percent':100*(baseline-candidate)/baseline}),flush=True)
summary={'schema_version':1,'kind':'bounded-official-retention-sensitivity','analysis_completed':True,
    'source_manifest_sha256':sha(manifest_raw),'source_phase':'supplied_tokens','independent_requests':1,
    'moe_layers':[3,4,5,6],'positions':65,'events':260,'expert_demands':2080,'unique_expert_keys':538,
    'full_observed_domain_bytes':38956695552,'initial_cache':'empty','capacity_is_for_this_partial_trace_only':True,
    'cannot_extrapolate_75_layers':True,'native_execution':False,'timing_model':None,'prediction_model_trained':False,
    'policy_selected_for_native_runtime':False,'hyperparameters_tuned_on_this_capture':False,
    'scope':'diagnostic four-layer cache sensitivity only; no bandwidth, deadline, decode or token/s inference',
    'source_sha256':sha(read_file_bytes(REPO/'src/mirage/causal_replay.py')),
    'runner_sha256':sha(read_file_bytes(Path(__file__))),'rows':rows}
(OUTPUT/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2,allow_nan=False)+'\n')
