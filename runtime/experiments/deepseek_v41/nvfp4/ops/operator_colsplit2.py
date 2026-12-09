"""Operator diagnostic startup: no component or performance qualification claim.

Uses the already published release, local bindings and unchanged lifecycle owner.
This task-local script deliberately does not call qualified candidate admission.
"""
import json
import os
from pathlib import Path
import sys
import subprocess
import threading
import time

from mirage_prefill_policy import apply_prefill_policy

from runtime.experiments.deepseek_v41.nvfp4 import build, deploy as d, guard as g

BASE = Path('/home/mirage/mirage-nvfp4-20261008')
SCRIPT = BASE/'llc2-7f43478ed55f-operator.py'


def diagnostic_rebuild(manifest, release):
    """Record real rebuilt bytes explicitly; retain the original pair release."""
    if not (BASE/'latest-7f43478ed55f-rank0/diagnostic-build.json').exists():
        return release
    original = release['build_id']
    receipts = []
    code = '''import json,hashlib,sys
from pathlib import Path
p=Path(sys.argv[1]); old=json.loads(Path(sys.argv[2]).read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(1<<20),b''):h.update(c)
 return h.hexdigest()
def pin(p):return {'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}
receipt=json.loads((p/'diagnostic-build.json').read_text()); assert receipt['exit_code']==0
aot=json.loads((p/'native/resident-aot/artifacts.json').read_text())
aot_pins={str(p/'native/resident-aot/artifacts.json'):pin(p/'native/resident-aot/artifacts.json')}
for a in aot['artifacts']:
 actual=pin(p/'native/resident-aot'/a['relative_path'])
 assert actual['sha256']==a['cubin_sha256'] and actual['bytes']==a['bytes']
 aot_pins[actual['path']]=actual
for row in old['files']:
 actual=pin(p/row['path'])
 changed = {receipt[key]['path']:receipt[key] for key in ('native','frontend','nvfp4_ffn_test','fp8_gemv_test','target_manifest_test','session_backend_service_test') if key in receipt}
 changed.update(aot_pins)
 if str(p/row['path']) in changed:
  assert actual==changed[str(p/row['path'])]; row.update(bytes=actual['bytes'],sha256=actual['sha256'])
 else: assert actual['bytes']==row['bytes'] and actual['sha256']==row['sha256'],row['path']
target=p/'diagnostic-artifact-inventory.json'
target.write_text(json.dumps(old,sort_keys=True,indent=2)+'\\n')
print(json.dumps({'receipt':receipt,'receipt_pin':pin(p/'diagnostic-build.json'),'inventory':old,'inventory_pin':pin(target),'aot':aot}))
'''
    for host, assigned in zip(manifest['hosts'], release['identity']['hosts']):
        root = BASE/f"latest-7f43478ed55f-rank{host['rank']}"
        observed = d.ADAPTER.command(host, [host['python'],'-c',code,str(root),
                    host['build_host']['artifact_bundle']['inventory']['path']], seconds=60)
        receipt = observed['receipt']; receipts.append(receipt)
        host['artifact_root'] = str(root)
        host['native'] = receipt['native']['path']
        host['frontend'] = str(root/'target/release/mirage-model-server')
        host['build_host'].update(local_receipt=observed['receipt_pin'],
              artifact_bundle={'root':str(root),'inventory':observed['inventory_pin']})
        assigned['aot']['artifact_set_id'] = observed['aot']['artifact_set_id']
        assigned['aot']['receipt'] = next(dict(row) for row in observed['inventory']['files'] if row['path'] == 'native/resident-aot/artifacts.json')
        assigned['aot']['cubins'] = [dict(path='native/resident-aot/'+a['relative_path'],bytes=a['bytes'],sha256=a['cubin_sha256']) for a in observed['aot']['artifacts']]
        native = next(r for r in assigned['artifacts'] if r['name']=='mirage_deepseek_v41_serve')
        native.update(bytes=receipt['native']['bytes'],sha256=receipt['native']['sha256'])
        frontend = next(r for r in assigned['artifacts'] if r['name']=='mirage-model-server')
        frontend.update(bytes=receipt['frontend']['bytes'],sha256=receipt['frontend']['sha256'])
        test = next((r for r in assigned['artifacts'] if r['name']=='mirage_deepseek_v41_nvfp4_ffn_test'), None)
        if test is not None and 'nvfp4_ffn_test' in receipt:
            test.update(bytes=receipt['nvfp4_ffn_test']['bytes'],sha256=receipt['nvfp4_ffn_test']['sha256'])
        gemv = next((r for r in assigned['artifacts'] if r['name']=='mirage_deepseek_v41_fp8_gemv_test'), None)
        if gemv is not None and 'fp8_gemv_test' in receipt:
            gemv.update(bytes=receipt['fp8_gemv_test']['bytes'],sha256=receipt['fp8_gemv_test']['sha256'])
        for key, name in (('target_manifest_test','mirage_deepseek_v41_target_manifest_test'),
                          ('session_backend_service_test','mirage_session_backend_service_test')):
            row = next((r for r in assigned['artifacts'] if r['name']==name), None)
            if row is not None and key in receipt:
                row.update(bytes=receipt[key]['bytes'],sha256=receipt[key]['sha256'])
        assigned['base_local_build_id'] = assigned['local_build_id']
        assigned['local_build_id'] = build.canonical_digest(receipt,'mirage.v41.nvfp4.diagnostic-native-build.v1')
        assigned['identity_receipt_id'] = observed['receipt_pin']['sha256']
        assigned['artifact_bundle'] = {'inventory':{k:v for k,v in observed['inventory_pin'].items() if k!='path'},
           'bundle_id':build.canonical_digest(observed['inventory']['files'],'mirage.v41.nvfp4.artifact-bundle.v1')}
    release['identity']['comparison'] = {'state':'unqualified diagnostic rebuild', 'base_release_build_id':original}
    release['identity']['diagnostic_incremental_builds'] = receipts
    release.update(state='diagnostic_unqualified', qualification=None, execution_receipt_sha256=None)
    release['build_id'] = build.canonical_digest(release['identity'],'mirage.v41.nvfp4.ordered-pair-release.v1')
    path = BASE/'latest-7f43478ed55f-release-v2.json'
    if path.exists():
        assert g.get(path)==release
    else:
        d.publish_json(path,release)
    manifest['release'] = d.descriptor(path)
    return release


def prepare_host(payload):
    host, manifest, release = (payload[k] for k in ('host', 'manifest', 'release'))
    config = dict(host['finalization'], rank=host['rank'], stage=host['stage'],
                  resident_states=manifest['resident_states'], active_limit=manifest['active_limit'],
                  common=release['identity']['common'])
    acceptance = d._rank_acceptance(Path(host['stage']), config, release['identity']['packages'][host['rank']])
    owner = d._install_guard(host)
    d._frontend_runtime(host, release['identity']['hosts'][host['rank']], install=True)
    return dict(acceptance=acceptance, boot_id=g.boot(), guard_program=owner,
                guard_sha256=g.sha(owner), seccomp_policy=d._seccomp_policy(host, install=True))


def start():
    manifest = g.get(BASE/'colsplit2-ea69a7b-inputs/generation-draft-unresolved.json')
    manifest.update(kind=d.DOMAIN, generation_id=os.urandom(32).hex(), connection_id=os.urandom(32).hex())
    manifest['release'] = d.descriptor(BASE/'colsplit2-ea69a7b-ordered-pair/release.json')
    manifest['purpose'] = 'diagnostic'
    manifest['session_policy'] = {'side_slots':0,'side_positions':0,'checkpoints':8,'aux_checkpoints':4,'checkpoint_interval':8192}
    manifest['scheduling']['prefill_mode'] = 'adaptive'
    manifest['scheduling']['duty_percent'] = 100
    manifest['scheduling']['quantum'] = 32768
    manifest['scheduling']['contended_quantum'] = 8192
    manifest['scheduling']['prefill_overlap'] = True
    manifest['scheduling']['joint_decode'] = 4
    prefill_policy = apply_prefill_policy(manifest, BASE/'prefill-policy.json')
    manifest['bounds'].update(request_seconds=3600, ready_seconds=600, qualification_seconds=None)
    manifest['request'] = {'prompt':'Say OK.', 'max_tokens':16}
    release = d._release(manifest)
    for host in manifest['hosts']:
        host['state_root'] = str(BASE/'first-model-perf-owners-v3')
        host['source_root'] = str(BASE/'latest-7f43478ed55f-source')
        host['network_env']['NCCL_IB_DISABLE'] = '0'
    worker = manifest['hosts'][1]
    manifest['hosts'][0]['server_addr'] = '0.0.0.0:18971'
    worker['stage'] = worker['finalization']['source_stage']
    worker['finalization']['reuse_same_path'] = True
    known = BASE/'first-model-smoke-known-hosts'
    line = next(x for x in Path(worker['transport']['known_hosts']).read_text().splitlines()
                if x.startswith('192.0.2.11 '))
    known.write_text('198.51.100.21 '+line.split(' ',1)[1]+'\n')
    known.chmod(0o600)
    worker['transport'].update(destination='mirage@198.51.100.21', known_hosts=str(known))
    release = diagnostic_rebuild(manifest, release)
    for host in manifest['hosts']:
        print(json.dumps({'phase':'prepare_runtime_metadata','rank':host['rank']}), flush=True)
        argv = ['env', 'PYTHONPATH='+host['source_root']+'/src:'+host['source_root'], host['python'], str(SCRIPT), 'host']
        host.update(d.ADAPTER.command(host, argv, payload={'host':host, 'manifest':manifest, 'release':release}, seconds=60))
    target = dict(manifest['target'])
    target['activation_sha256'] = [h['acceptance']['documents']['activation.json']['sha256'] for h in manifest['hosts']]
    manifest['target'] = build.derive_target(target, release['build_id'])
    manifest['generation_sha256'] = d.digest(manifest)
    d._shape(manifest)
    d._target(manifest, release)
    state = g.protect_directory(BASE/('first-model-perf-'+manifest['generation_id'][:12]), create=True)
    g.put(state/'manifest.json', manifest)
    if prefill_policy is not None:
        g.put(state/'prefill-policy.json', prefill_policy)
    g.put(state/'diagnostic-scope.json', {'scope':'latest source 7f43478ed55f; grouped NVFP4 projection, batched owner, guard stop fixes, NCCL LL+2ch; sticky finite flag; TP2 column-split shared expert, 256 MB shm; lease sequence window; tolerant renewals; TP2 routed-expert column split (colsplit2); 20 s telemetry grace; 1M four resident slots',
          'component_tests':'both-host latest native checkpoint/session CPU tests and frontend tests; actual generation smoke recorded separately', 'quality_performance_stability':'not qualified',
          'authorization':'user explicitly requested latest implementation deployed for direct access', 'started_at':time.time()})
    d._transition(state, 'diagnostic_prepared')
    controller_id = os.urandom(32).hex()
    owners = [{k:h[k] for k in ('rank','host_id','transport','python','state_root','guard_program','boot_id')} for h in manifest['hosts']]
    for owner in owners:
        owner['controller_id'] = controller_id
    g.put(state/'ownership.json', {'generation_id':manifest['generation_id'], 'hosts':owners})
    g.put(state/'controller-intent.json', {'controller_id':controller_id, 'boot_id':g.boot(),
          'started_at':g.boottime(), 'qualification_deadline':d._qualification_deadline(manifest)})
    fd = os.open(state/'lease.key', os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
    with os.fdopen(fd,'wb') as stream:
        stream.write(os.urandom(32)); stream.flush(); os.fsync(stream.fileno())
    g.put(BASE/'first-model-smoke-current.json', {'state':str(state),'generation_id':manifest['generation_id']})
    log = os.open(state/'controller.log', os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
    try:
        child = subprocess.Popen([sys.executable, str(SCRIPT), 'controller', str(state)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
            env={'PATH':'/usr/bin:/bin','HOME':str(Path.home()),'LANG':'C',
                 'PYTHONPATH':os.pathsep.join(sys.path)})
    finally:
        os.close(log)
    g.put(state/'controller.json', g.process_identity(child.pid))
    print(json.dumps({'phase':'controller_started','state':str(state),'generation_id':manifest['generation_id']}), flush=True)


class SmokeAdapter(d.LinuxAdapter):
    """A mapped-library scan must not starve the independent 30 s owner lease."""
    def __init__(self, state):
        self.state = state
        self.halt = threading.Event()
        self.locks = [threading.Lock(), threading.Lock()]
        self.sequences = [0, 0]

    def command(self, host, argv, **kwargs):
        try:
            return super().command(host, argv, **kwargs)
        except BaseException as exc:
            # argv is secret-free; payloads and environments are never recorded.
            print(json.dumps({'operation_failed':argv, 'rank':host['rank'],
                              'error':type(exc).__name__, 'seconds':kwargs.get('seconds')}), flush=True)
            raise

    def renew(self, host, manifest, controller_id, sequence, secret):
        rank = host['rank']
        with self.locks[rank]:
            self.sequences[rank] += 1
            return super().renew(host, manifest, controller_id, self.sequences[rank], secret)

    def source(self, host, operation, payload, **kwargs):
        if operation == 'initialize':
            argv = ['env', 'PYTHONPATH='+host['source_root']+'/src:'+host['source_root'],
                    host['python'], str(SCRIPT), 'perf-initialize']
            return self.command(host, argv, payload=payload, **kwargs)
        return super().source(host, operation, payload, **kwargs)

    def initialize(self, host, manifest, controller_id, secret):
        result = super().initialize(host, manifest, controller_id, secret)
        def heartbeat():
            # Retries a failed renewal (the guard accepts skipped sequences);
            # gives up after half the 30 s lease of consecutive failures.
            failing_since = None
            while not self.halt.is_set():
                try:
                    self.renew(host, manifest, controller_id, 0, secret)
                    failing_since = None
                except BaseException as exc:
                    now = time.monotonic()
                    failing_since = now if failing_since is None else failing_since
                    if now - failing_since >= g.LEASE_SECONDS / 2:
                        print(json.dumps({'heartbeat_failed':host['rank'], 'error':type(exc).__name__}), flush=True)
                        return
                    print(json.dumps({'heartbeat_retry':host['rank'], 'error':type(exc).__name__}), flush=True)
                self.halt.wait(2)
        threading.Thread(target=heartbeat, daemon=True).start()
        return result

    def status(self, host, generation_id):
        return self.guard(host, 'status', generation_id, seconds=20)


if sys.argv[1] == 'perf-initialize':
    original = d.runtime_commands
    def instrumented(manifest, host, state):
        argv, env, frontend = original(manifest, host, state)
        env['MIRAGE_V41_RESIDENT_METRICS_DIR'] = '/dev/shm'
        env['MIRAGE_V41_NVFP4_PROFILE'] = '0'
        env['MIRAGE_V41_NVFP4_BATCHED_OWNER'] = '1'
        env['MIRAGE_V41_SHARED_SPLIT'] = '1'
        env['MIRAGE_V41_NVFP4_STAGE_W2'] = '1'
        env['MIRAGE_V41_NVFP4_SMALL_MMA_PREFETCH'] = '0'
        env['MIRAGE_V41_RESIDENT_DEVICE_COPY'] = '1'
        env['NCCL_PROTO'] = '^LL128'
        env['NCCL_MAX_NCHANNELS'] = '2'
        rdma = BASE/'perf-rdma-closure-v1'
        env['LD_LIBRARY_PATH'] = str(rdma)+':'+env.get('LD_LIBRARY_PATH','')
        env.update(NCCL_NET='IB', NCCL_IB_HCA='=rocep1s0f0:1', NCCL_IB_ADDR_FAMILY='AF_INET',
                   NCCL_IB_ADDR_RANGE='198.51.100.0/24', NCCL_DEBUG='INFO',
                   NCCL_DEBUG_SUBSYS='INIT,NET', NCCL_DEBUG_FILE='/dev/shm/nccl.%h.%p.log',
                   IBV_DRIVERS='mlx5')
        return argv, env, frontend
    d.runtime_commands = instrumented
    initialize = g.initialize
    def with_rdma(state, specification):
        import stat
        intent = specification['intent']
        rdma = BASE/'perf-rdma-closure-v1'
        providers = '/usr/lib/aarch64-linux-gnu/libibverbs'
        mounts = [dict(source=str(rdma),target=str(rdma),readonly=True),
                  dict(source=str(rdma/'providers'),target=providers,readonly=True)]
        pins = []
        for row in g.get(rdma/'inventory.json'):
            runtime_path = row['path'] if '/providers/' not in row['path'] else providers+'/'+Path(row['path']).name
            pins.append(dict(path=runtime_path,bytes=row['bytes'],sha256=row['sha256']))
        nodes = []
        for path in [Path('/dev/infiniband/rdma_cm'),*sorted(Path('/dev/infiniband').glob('uverbs*'))]:
            assert stat.S_ISCHR(path.stat().st_mode)
            nodes.append(dict(PathOnHost=str(path),PathInContainer=str(path),CgroupPermissions='rw'))
        assert len(nodes)==5
        intent['container_security']['device_nodes']=nodes
        intent['container_security']['ulimits']=[{'Name':'memlock','Hard':-1,'Soft':-1}]
        intent['verify_files'].extend(pins)
        intent['mounts'].extend(mounts)
        argv=intent['create_argv']; at=argv.index(intent['image']); extra=['--ulimit','memlock=-1:-1']
        for row in mounts:
            extra += ['--mount','type=bind,src='+row['source']+',dst='+row['target']+',readonly']
        for row in nodes:
            extra += ['--device',row['PathOnHost']+':'+row['PathInContainer']+':rw']
        argv[at:at]=extra
        intent['diagnostic_transport']={'kind':'NCCL IB same-model performance experiment',
            'hca':'rocep1s0f0:1','interface':'enp1s0f0np0','libraries':pins,'devices':nodes,
            'qualified':False,'host_system_mutation':False}
        return initialize(state,specification)
    g.initialize = with_rdma
    try:
        print(json.dumps(d._initialize_local(json.load(sys.stdin))))
    except (d.DeployError, g.GuardError) as exc:  # static messages only; never payload or env
        import traceback
        Path('/home/mirage/claude-perf-20261011/init-error.txt').write_text(
            type(exc).__name__ + ': ' + str(exc) + '\n' + ''.join(traceback.format_tb(exc.__traceback__)[-3:]))
        raise
elif sys.argv[1] == 'host':
    print(json.dumps(prepare_host(json.load(sys.stdin))))
elif sys.argv[1] == 'controller':
    d.ADAPTER = SmokeAdapter(Path(sys.argv[2]))
    original_require = d.require
    def observed_require(value, message):
        if not value:
            print(json.dumps({'diagnostic_requirement_failed': message}), flush=True)
        return original_require(value, message)
    d.require = observed_require
    try:
        d.controller(Path(sys.argv[2]))
    finally:
        d.ADAPTER.halt.set()
else:
    start()
