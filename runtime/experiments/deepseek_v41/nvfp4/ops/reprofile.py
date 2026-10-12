"""reprofile.py STAGE RANK MEM_TOTAL: re-derive a colsplit2 stage's activation, memory budget and
NVFP4 profile with production's 8 GiB additional host reserve (the EP2 stages' value), keeping
active_limit; validated exactly as startup and stage acceptance validate them."""
import json, os, stat, sys
from pathlib import Path
from runtime.experiments.deepseek_v41.nvfp4 import prepare
from mirage.adapters.deepseek_v41_nvfp4_pack import load_nvfp4_kernel_layout
from mirage.model_activation import parse_model_activation_manifest, validate_model_activation
stage, rank, mem = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
RESERVE = 8 * 2**30
layout = load_nvfp4_kernel_layout(stage / 'kernel-layout.json')
old = json.loads((stage / 'nvfp4-profile.json').read_text())
assert old['rank'] == rank and old['mem_total_bytes'] == mem and old.get('additional_host_reserve_bytes', 0) == 0
profile = prepare.prepare_nvfp4_profile(stage, rank=rank, resident_states=old['resident_states'],
                                        mem_total_bytes=mem, layout=layout, additional_host_reserve_bytes=RESERVE)
profile['active_limit'] = old['active_limit']
profile.pop('profile_sha256')
profile['profile_sha256'] = prepare._digest(profile)
for name, value in (('activation.json', profile['activation']), ('memory-budget.json', profile['memory_budget']),
                    ('nvfp4-profile.json', profile)):
    path = stage / name
    mode = stat.S_IMODE(path.stat().st_mode)
    os.chmod(path, mode | stat.S_IWUSR)
    tmp = path.with_name(name + '.reprofile')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.chmod(tmp, mode)
    os.replace(tmp, path)
prepare.validate_nvfp4_profile(stage, profile, layout=layout)
validate_model_activation(parse_model_activation_manifest(profile['activation'], base=stage))
pool = profile['activation']['expert_pools'][0]
print(json.dumps({'rank': rank, 'slots': [old['slot_count'], profile['slot_count']], 'stream_slots': pool['stream_slots'],
                  'queue_depth': profile['activation']['io']['queue_depth'],
                  'arena_bytes': (profile['slot_count'] + pool['stream_slots']) * layout.slot_bytes,
                  'external_baseline_bytes': profile['memory_budget']['external_baseline_bytes']}))
