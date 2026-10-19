"""Native candidate controls and byte-authenticated admission, CPU only."""
import copy
import json
from pathlib import Path

import pytest

from runtime.experiments.deepseek_v41.nvfp4 import build, deploy
from mirage.adapters.deepseek_v41_composition_profile import NATIVE_1017_PROFILE
from mirage.adapters.deepseek_v41_native_promotion import native_scheduling
from test_deepseek_v41_nvfp4_deploy import _generation_fixture, _json_file, _desc

NATIVE_DOMAIN = 'mirage.v41.native.generation.v1'


def native_manifest(tmp_path, monkeypatch):
    manifest, fake = _generation_fixture(tmp_path, monkeypatch)
    manifest['kind'] = NATIVE_DOMAIN
    manifest['target']['architecture_profile'] = NATIVE_1017_PROFILE
    manifest['scheduling'] = native_scheduling(prefill_overlap=True)
    manifest['hosts'][0]['server_addr'] = '100.64.0.9:18971'
    for host in manifest['hosts']:
        host['acceptance']['kind']='mirage.v41.native.destination-acceptance'
        host['finalization'] = {'additional_host_reserve_bytes':8*1024**3,
            'scheduling':manifest['scheduling'], 'resident_states':4}
    manifest.pop('generation_sha256')
    manifest['generation_sha256'] = deploy.digest(manifest)
    return manifest, fake


def test_native_generation_domain_and_runtime_controls(tmp_path, monkeypatch):
    m, _ = native_manifest(tmp_path, monkeypatch)
    body = {k:v for k,v in m.items() if k != 'generation_sha256'}
    assert deploy.digest(body) == build.canonical_digest(body, NATIVE_DOMAIN)
    deploy._shape(m)
    argv, env, frontend = deploy.runtime_commands(m, m['hosts'][0], Path('/owned'))
    assert env['MIRAGE_V41_EXPERT_BACKEND'] == 'mxfp4'
    assert env['MIRAGE_V41_NVFP4_PAIRED_GATHERED_QUANT'] == '0'
    assert env['MIRAGE_TARGET_MANIFEST'] == frontend['MIRAGE_TARGET_MANIFEST'] == '/owned/target.json'
    assert env['MIRAGE_V41_SPECULATE'] == env['MIRAGE_V41_LOOKAHEAD'] == env['MIRAGE_V41_JOINT_ROWS'] == '0'
    assert frontend['MIRAGE_FRONTEND'] == 'deepseek-v4.1'
    assert frontend['MIRAGE_CURSOR_QUANTUM'] == '16384'
    assert frontend['MIRAGE_CURSOR_PREFILL_DUTY_PERCENT'] == '75'
    assert frontend['MIRAGE_CURSOR_MAX_ACTIVE'] == env['MIRAGE_SESSION_RESIDENT_STATES'] == '4'
    assert frontend['SERVER_ADDR'] == '100.64.0.9:18971'
    health = {'status':'ok','model':m['target']['served_model'],'provenance':m['target'],
        'resident':{'slot_count':4,'active_limit':4,'capacity':1048576,'quantum':16384,
            'prefill_duty_percent':75,'prefill_scheduling':'fixed'}}
    deploy._check_health(health,m)
    health['resident']['quantum'] = 4096
    with pytest.raises(deploy.DeployError): deploy._check_health(health,m)


def _reseal(manifest):
    manifest.pop('generation_sha256', None)
    manifest['generation_sha256'] = deploy.digest(manifest)
    return manifest


def test_native_socket_default_stays_admitted(tmp_path, monkeypatch):
    m, _ = native_manifest(tmp_path, monkeypatch)
    deploy._shape(m)
    _, env, _ = deploy.runtime_commands(m, m['hosts'][0], Path('/owned'))
    assert env['NCCL_IB_DISABLE'] == '1'
    assert 'NCCL_PROTO' not in env
    assert deploy._nccl_transport(m['hosts'][0]['network_env']) == 'socket'


def test_native_sealed_rdma_profile_is_admitted_without_diagnostic(tmp_path, monkeypatch):
    m, _ = native_manifest(tmp_path, monkeypatch)
    rdma = {'NCCL_IB_DISABLE':'0','NCCL_PROTO':'^LL128','NCCL_RUNTIME_CONNECT':'0','NCCL_MAX_NCHANNELS':'2'}
    for host in m['hosts']:
        host['network_env'] = dict(rdma)
    _reseal(m)
    deploy._shape(m)
    _, env, _ = deploy.runtime_commands(m, m['hosts'][1], Path('/owned'))
    assert env['MIRAGE_V41_EXPERT_BACKEND'] == 'mxfp4'
    assert env['NCCL_PROTO'] == '^LL128' and env['NCCL_MAX_NCHANNELS'] == '2'
    assert env['NCCL_IB_DISABLE'] == '0' and env['NCCL_RUNTIME_CONNECT'] == '0'


@pytest.mark.parametrize('env', [
    {'NCCL_IB_DISABLE':'0'},
    {'NCCL_IB_DISABLE':'0','NCCL_PROTO':'Simple','NCCL_RUNTIME_CONNECT':'0','NCCL_MAX_NCHANNELS':'16'},
    {'NCCL_IB_DISABLE':'0','NCCL_PROTO':'^LL128','NCCL_RUNTIME_CONNECT':'0','NCCL_MAX_NCHANNELS':'16'},
    {'NCCL_IB_DISABLE':'1','NCCL_PROTO':'^LL128','NCCL_RUNTIME_CONNECT':'0','NCCL_MAX_NCHANNELS':'2'},
    {'NCCL_IB_DISABLE':'0','NCCL_PROTO':'^LL128','NCCL_RUNTIME_CONNECT':'1','NCCL_MAX_NCHANNELS':'2'},
])
def test_native_partial_rdma_is_rejected(tmp_path, monkeypatch, env):
    m, _ = native_manifest(tmp_path, monkeypatch)
    for host in m['hosts']:
        host['network_env'] = dict(env)
    _reseal(m)
    with pytest.raises(deploy.DeployError):
        deploy._shape(m)


def test_native_socket_ifname_may_differ_by_rank(tmp_path, monkeypatch):
    m, _ = native_manifest(tmp_path, monkeypatch)
    m['hosts'][0]['network_env']['NCCL_SOCKET_IFNAME'] = 'enp1s0f0np0'
    m['hosts'][1]['network_env']['NCCL_SOCKET_IFNAME'] = 'enp1s0f1np1'
    _reseal(m)
    deploy._shape(m)


def test_native_rdma_ranks_must_match(tmp_path, monkeypatch):
    m, _ = native_manifest(tmp_path, monkeypatch)
    m['hosts'][0]['network_env'] = {'NCCL_IB_DISABLE':'0','NCCL_PROTO':'^LL128',
        'NCCL_RUNTIME_CONNECT':'0','NCCL_MAX_NCHANNELS':'2'}
    m['hosts'][1]['network_env'] = {'NCCL_IB_DISABLE':'1'}
    _reseal(m)
    with pytest.raises(deploy.DeployError):
        deploy._shape(m)


def test_non_native_candidate_still_rejects_rdma(tmp_path, monkeypatch):
    m, _ = _generation_fixture(tmp_path, monkeypatch)
    for host in m['hosts']:
        host['network_env'] = {'NCCL_IB_DISABLE':'0','NCCL_PROTO':'^LL128',
            'NCCL_RUNTIME_CONNECT':'0','NCCL_MAX_NCHANNELS':'2'}
    _reseal(m)
    with pytest.raises(deploy.DeployError):
        deploy._shape(m)


@pytest.mark.parametrize('field,value', [('quantum',True), ('duty_percent',75.0),
    ('joint_decode',False), ('prefill_overlap',1), ('paired_gathered_quant',True)])
def test_native_policy_rejects_json_type_substitution(tmp_path,monkeypatch,field,value):
    m,_ = native_manifest(tmp_path,monkeypatch)
    m['scheduling'][field] = value
    m.pop('generation_sha256'); m['generation_sha256'] = deploy.digest(m)
    with pytest.raises(deploy.DeployError): deploy._shape(m)


@pytest.mark.parametrize('fault',['alias','reserve','scheduling','kind','promoted','port'])
def test_native_policy_rejects_conflicts(tmp_path,monkeypatch,fault):
    m,_ = native_manifest(tmp_path,monkeypatch)
    if fault == 'alias': m['target']['served_model'] = 'foreign'
    if fault == 'reserve': m['hosts'][1]['finalization']['additional_host_reserve_bytes'] -= 1
    if fault == 'scheduling': m['hosts'][1]['finalization']['scheduling'] = native_scheduling(prefill_overlap=False)
    if fault == 'kind': m['kind'] = deploy.DOMAIN
    if fault == 'promoted': m['purpose'] = 'promoted'
    if fault == 'port': m['hosts'][0]['server_addr'] = '100.64.0.9:18972'
    m.pop('generation_sha256'); m['generation_sha256'] = deploy.digest(m)
    with pytest.raises(deploy.DeployError): deploy._shape(m)


def test_exclusivity_rejects_overlapping_independent_gpu_jobs():
    jobs = [{'job_id':'a','hosts':['h0'],'started_at':12,'ended_at':30},
            {'job_id':'b','hosts':['h1'],'started_at':30,'ended_at':40}]
    deploy._validate_native_job_intervals(jobs)
    jobs[1]['started_at'] = 20
    with pytest.raises(deploy.DeployError): deploy._validate_native_job_intervals(jobs)


@pytest.mark.parametrize('fault',['duplicate','empty','repeat-host','reverse','nan','incomplete','bool'])
def test_native_intervals_reject_malformed(fault):
    jobs = [{'job_id':'a','hosts':['h0','h1'],'started_at':12,'ended_at':30}]
    if fault == 'duplicate': jobs.append(dict(jobs[0],started_at=30,ended_at=40))
    if fault == 'empty': jobs[0]['hosts'] = []
    if fault == 'repeat-host': jobs[0]['hosts'] = ['h0','h0']
    if fault == 'reverse': jobs[0]['ended_at'] = 10
    if fault == 'nan': jobs[0]['ended_at'] = float('nan')
    if fault == 'incomplete': jobs[0].pop('ended_at')
    if fault == 'bool': jobs[0]['started_at'] = True
    with pytest.raises(deploy.DeployError): deploy._validate_native_job_intervals(jobs)


def test_native_cli_is_thin_facade(tmp_path, monkeypatch):
    from runtime.experiments.deepseek_v41 import composition_promote as cli
    from runtime.experiments.deepseek_v41.nvfp4 import prepare, stage
    calls = []
    lock, scheduling = tmp_path/'lock.json', tmp_path/'schedule.json'
    lock.write_text('{}'); scheduling.write_text(json.dumps(native_scheduling(prefill_overlap=True)))
    monkeypatch.setattr(cli,'load_composition_lock',lambda path:'parsed-lock')
    monkeypatch.setattr(stage,'bind_composition_stage',lambda *a,**kw:calls.append(('bind',a,kw)) or {})
    monkeypatch.setattr(prepare,'publish_composition_profiles',lambda *a,**kw:calls.append(('publish',a,kw)) or {})
    monkeypatch.setattr(prepare,'verify_composition_publication',lambda *a,**kw:calls.append(('verify',a,kw)) or {})
    monkeypatch.setattr(build,'build_composition_release',lambda *a,**kw:calls.append(('build',a,kw)) or {})
    common = ['--lock',str(lock),'--reserve',str(8*1024**3),'--states','4','--scheduling',str(scheduling)]
    cli.main(['bind','--stage',str(tmp_path/'stage'),'--rank','1','--mem-total','140000000000',*common])
    assert calls[-1][0] == 'bind' and calls[-1][2]['composition'] == 'parsed-lock'
    assert calls[-1][2]['mem_total_bytes'] == 140000000000
    cli.main(['publish','--stage',str(tmp_path/'pair'),'--output',str(tmp_path/'out'),
        '--rank0-mem-total','140000000000','--rank1-mem-total','141000000000',*common])
    assert calls[-1][0] == 'publish' and calls[-1][1][1] is None
    assert calls[-1][2]['rank_mem_total_bytes'] == {0:140000000000,1:141000000000}
    cli.main(['verify-publication','--stage',str(tmp_path/'out'),'--lock',str(lock)])
    assert calls[-1][0] == 'verify'
    config=tmp_path/'build.json';config.write_text('{"mode":"pair"}')
    cli.main(['build','--config',str(config),'--output',str(tmp_path/'release')])
    assert calls[-1][0] == 'build' and calls[-1][1][0] == {'mode':'pair'}


def test_native_prefill_gate_records_requested_sizes():
    source=Path('runtime/backends/deepseek_v41_ffn/tests/v41_prefill_ffn_test.cu').read_text()
    assert 'native_prefill_coverage rows=%d rounds=%d ordered_arrival=1 subset=1' in source
    assert 'for (const int gate_rows : gate_sizes)' in source


def native_stdout(name):
    if name == 'native-fp4':
        return ('admitted cubins: SHA-256 pins verified (built-in)\ntwin cubin SHA-256 '+'a'*64+'\n'
            'owner-subset cases by route count 0..6: 2 2 2 2 2 2 2 (x2 owners, capacity 1 and 16)\n'
            '[source] negative control (one activation scale +1 ulp for the twin): mismatched=1 (must be > 0)\n'
            'cases=14 failed_cases=0 values=100 mismatched=0\nV4.1 fp4_gemv_m1 bit-exact gate passed\n')
    if name == 'native-prefill-ffn':
        return ''.join(f'native_prefill_coverage rows={n} rounds=1 ordered_arrival=1 subset=1 mismatches=0\n'
            for n in (1,16,256,16384))+'GATE 1 round(s), 1.0 s:\n  TOTAL values 100 mismatches 0\nPASS\n'
    if name == 'attention-1017-quant':
        return 'attention profiles (N512 oracle, complete BF16 bytes + scratch guards): bit-identical\ndecode twins: 12 cases, 0 failing\n'
    return ''.join(f'PASS wo profile=1 rows={r} alias_partial={a} {check}: 0 / 1 bytes differ\n'
        for r in (1,2,4,8,16,33) for a in (0,1) for check in ('attended','grouped WO-A','reused o_fp8',
        'WO-B','attended tail','invalid WO profile','invalid WO leaves attended'))+'v41_prefill_attention_test: 84 passed, 0 failed\n'


@pytest.mark.parametrize('name,args',[
    ('native-fp4',['--rounds=1']),
    ('native-prefill-ffn',['--rounds=1','--sizes=1,16,256,16384','--wave-pairs=4096']),
    ('attention-1017-quant',[]),('attention-1017-wo',['--components'])])
def test_native_numerical_parsers_require_actual_coverage(name,args):
    assigned={'aot':{'cubins':[{'path':'native/resident-aot/fp4_gemv.cubin','sha256':'a'*64}]}}
    stdout=native_stdout(name)
    deploy._validate_native_numerical(name,['/bin/test',*args],stdout,assigned)
    with pytest.raises(deploy.DeployError): deploy._validate_native_numerical(name,['/bin/test',*args,'--bench-only'],stdout,assigned)
    with pytest.raises(deploy.DeployError): deploy._validate_native_numerical(name,['/bin/test',*args],'PASS\n',assigned)
    if name == 'native-fp4':
        with pytest.raises(deploy.DeployError): deploy._validate_native_numerical(name,['/bin/test',*args],stdout.replace('mismatched=1','mismatched=0'),assigned)
    if name == 'native-prefill-ffn':
        with pytest.raises(deploy.DeployError): deploy._validate_native_numerical(name,['/bin/test',*args],stdout.replace('rows=16384','rows=4096'),assigned)
    if name == 'attention-1017-wo':
        with pytest.raises(deploy.DeployError): deploy._validate_native_numerical(name,['/bin/test',*args],stdout.replace('PASS wo profile=1 rows=33','FAIL wo profile=1 rows=33'),assigned)


def native_evidence_files(tmp_path):
    from test_deepseek_v41_nvfp4_deploy import _component_fixture_cpu_fake, _guard_sample, _file
    path,release = _component_fixture_cpu_fake(tmp_path)
    evidence=json.loads(path.read_text())
    release['kind']='mirage.v41.native.pair-release'
    evidence['kind']='mirage.v41.native.component-admission'
    hosts=[{'rank':r,'host_id':f'host{r}','boot_id':f'boot-{r}'} for r in (0,1)]
    def save(name,value):
        target=tmp_path/name;_json_file(target,value);return _desc(target)
    ownership={'generation_id':'9'*64,'hosts':copy.deepcopy(hosts)}
    stops=[dict(generation_id='9'*64,rank=r,boot_id=f'boot-{r}',confirmed_stopped=True,
                pending_launch=False,frontend_pending=False,errors=[]) for r in (0,1)]
    aggregate={'generation_id':'9'*64,'state':'stopped','confirmed_stopped':True,
               'hosts':[{'ok':True,'value':s} for s in stops]}
    receipt={'schema_version':1,'kind':'mirage.v41.native.exclusivity','reservation_id':'8'*64,
        'controller':{'host_id':'controller','boot_id':'control-boot'},'hosts':hosts,
        'started_at':100,'ended_at':400,'prior':{'ownership':save('ownership.json',ownership),
        'stop':save('old-stop.json',aggregate),'host_stops':[save(f'old-stop{r}.json',s) for r,s in enumerate(stops)]},'jobs':[]}
    prior_pins=copy.deepcopy(receipt['prior'])
    receipt['prior']['observation']=save('prior-observation.json',{'schema_version':1,
        'kind':'mirage.v41.native.prior-stop-observation','reservation_id':receipt['reservation_id'],
        'controller':receipt['controller'],'hosts':hosts,'observed_at':105,
        'records_sha256':build.canonical_digest(prior_pins,'mirage.v41.native.prior-stop-records.v1')})
    for rank,host in enumerate(evidence['hosts']):
        old=host['gates'];host['gates']={}
        assigned=release['identity']['hosts'][rank]
        assigned['aot']['cubins'].append({'path':'native/resident-aot/fp4_gemv.cubin','sha256':'a'*64})
        for index,(name,(binary,exit_code)) in enumerate(deploy.NATIVE_COMPONENT_GATES.items()):
            job_id=f'r{rank}-{name}'; local=1000*rank+10+index*20
            raw=copy.deepcopy(old['engram' if name=='engram-positive' else name if name in old else 'descriptor'])
            raw['job_id']=job_id
            executable=tmp_path/f'{rank}/{binary}'
            if not executable.exists(): _file(executable,b'new-native-'+binary.encode())
            raw['executable']=_desc(executable)
            if not any(a['name']==binary for a in assigned['artifacts']):
                assigned['artifacts'].append({'name':binary,**{k:v for k,v in raw['executable'].items() if k!='path'}})
            launch=json.loads(Path(raw['launch']['path']).read_text())
            argv=[str(executable)]
            if name=='fp8': argv+=['--cubins=/assigned/cubins','--repeats=1','--plugin-cases=3']
            elif name.startswith('engram'):
                argv+=['--fixture=/original/fixtures','--summary='+raw['summary']['path']]
                if name.endswith('negative'): argv+=['--negative']
            elif name=='native-fp4': argv+=['--rounds=1']
            elif name=='native-prefill-ffn': argv+=['--rounds=1','--sizes=1,16,256,16384','--wave-pairs=4096']
            elif name=='attention-1017-wo': argv+=['--components']
            launch.update(argv=argv,executable_sha256=raw['executable']['sha256'],
                boot_id=hosts[rank]['boot_id'],started_at=local,cid=f'{rank+1:x}'*64)
            raw['launch']=save(job_id+'-launch.json',launch)
            raw['completion']=save(job_id+'-completion.json',dict(container_exit_code=exit_code,
                oom_killed=False,container_stopped=True,executed=True,ended_at=local+1))
            raw['guard']=save(job_id+'-guard.json',dict(exit_code=exit_code,child_stopped=True,stop_reason=None,timeout=False))
            raw['stop']=save(job_id+'-stop.json',dict(confirmed_stopped=True,cid=launch['cid'],boot_id=launch['boot_id']))
            telemetry=tmp_path/(job_id+'-telemetry.jsonl')
            telemetry.write_text(''.join(json.dumps(dict(_guard_sample(now=t,observed_at=t),boot_id=launch['boot_id'],expected_boot_id=launch['boot_id']))+'\n' for t in (local,local+1)))
            raw['telemetry']=_desc(telemetry)
            if not name.startswith('engram') and name!='fp8':
                stdout=tmp_path/(job_id+'-stdout.log');stdout.write_text(native_stdout(name));raw['stdout']=_desc(stdout);raw['summary']=None
            host['gates'][name]=raw
            records=[dict(rank=rank,**{k:raw[k] for k in ('launch','completion','guard','telemetry','stop')})]
            start=110+(rank*7+index)*10
            observation={'schema_version':1,'kind':'mirage.v41.native.job-observation',
                'reservation_id':receipt['reservation_id'],'job_id':job_id,'controller':receipt['controller'],
                'hosts':[hosts[rank]['host_id']],'started_at':start,'ended_at':start+5,
                'records_sha256':build.canonical_digest(records,'mirage.v41.native.job-records.v1')}
            receipt['jobs'].append(dict(job_id=job_id,hosts=observation['hosts'],started_at=start,ended_at=start+5,
                observation=save(job_id+'-observation.json',observation),records=records))
    evidence['exclusivity']=save('exclusivity.json',receipt)
    _json_file(path,evidence)
    return path,release


@pytest.mark.parametrize('fault',[None,'old-stop','claim','reverse','incomplete','boot','job-id','overlap',
    'telemetry-gap','oom','reserve','negative','binary','raw-swap','record-join','observation-digest','extra-job'])
def test_native_component_byte_pins_and_exclusivity(tmp_path,fault):
    path,release=native_evidence_files(tmp_path)
    evidence=json.loads(path.read_text())
    assert deploy.validate_component_evidence(_desc(path),release)['kind']=='mirage.v41.native.component-admission'
    if fault is None: return
    receipt=json.loads(Path(evidence['exclusivity']['path']).read_text())
    gate=evidence['hosts'][0]['gates']['native-fp4']
    def replace(desc,updates):
        target=Path(desc['path']);value=json.loads(target.read_text());value.update(updates);_json_file(target,value);return _desc(target)
    if fault=='old-stop': receipt['prior']['host_stops'][0]=replace(receipt['prior']['host_stops'][0],{'confirmed_stopped':False})
    if fault=='claim': receipt={'exclusive':True}
    if fault=='reverse': receipt['jobs'][0]['ended_at']=100
    if fault=='incomplete': receipt['jobs'][0].pop('ended_at')
    if fault=='boot': receipt['hosts'][0]['boot_id']='wrong'
    if fault=='job-id': receipt['jobs'][0]['job_id']='wrong'
    if fault=='overlap': receipt['jobs'][1]['started_at']=111
    if fault=='telemetry-gap':
        target=Path(gate['telemetry']['path']);samples=[json.loads(s) for s in target.read_text().splitlines()];samples[1]['observed_at']+=10;target.write_text('\n'.join(map(json.dumps,samples)));gate['telemetry']=_desc(target)
    if fault=='oom': gate['completion']=replace(gate['completion'],{'oom_killed':True})
    if fault=='reserve': gate['guard']=replace(gate['guard'],{'stop_reason':'host_reserve'})
    if fault=='negative': evidence['hosts'][1]['gates'].pop('engram-negative')
    if fault=='binary': next(a for a in release['identity']['hosts'][0]['artifacts'] if a['name']=='mirage_deepseek_v41_fp4_gemv_test')['sha256']='0'*64
    if fault=='raw-swap': Path(gate['stdout']['path']).write_text('PASS')
    if fault=='record-join': gate['stop']=evidence['hosts'][0]['gates']['fp8']['stop']
    if fault=='observation-digest': receipt['jobs'][0]['observation']=replace(receipt['jobs'][0]['observation'],{'records_sha256':'0'*64})
    if fault=='extra-job': receipt['jobs'].append(copy.deepcopy(receipt['jobs'][0]))
    _json_file(Path(evidence['exclusivity']['path']),receipt);evidence['exclusivity']=_desc(Path(evidence['exclusivity']['path']))
    _json_file(path,evidence)
    with pytest.raises(deploy.DeployError): deploy.validate_component_evidence(_desc(path),release)


@pytest.mark.parametrize('field,value',[('schema_version',True),('physical_lanes',True),('positions',[1048576.0]*4)])
def test_native_generation_rejects_integer_type_substitutions(tmp_path,monkeypatch,field,value):
    m,_=native_manifest(tmp_path,monkeypatch);deploy._shape(m)
    m[field]=value;m.pop('generation_sha256');m['generation_sha256']=deploy.digest(m)
    with pytest.raises(deploy.DeployError): deploy._shape(m)


def test_native_guard_prerequisite_kind_and_entry_dispatch(tmp_path,monkeypatch):
    import ctypes,os,platform,signal,sys
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    class FakeSyscall:
        restype=None
        def __call__(self,number,*args): return 333 if number==425 else 0
    fake=type('Libc',(),{'syscall':FakeSyscall()})()
    with monkeypatch.context() as patch:
        patch.setattr(ctypes,'CDLL',lambda *a,**k:fake)
        patch.setattr(platform,'machine',lambda:'aarch64');patch.setattr(sys,'platform','linux')
        patch.setattr(os,'open',lambda *a,**k:444);patch.setattr(os,'close',lambda *a:None)
        patch.setattr(signal,'setitimer',lambda *a:None);patch.setattr(signal,'signal',lambda *a:None)
        assert guard.io_uring_probe(native=True)['kind']=='mirage.v41.native.io-uring-prerequisite'
        assert guard.io_uring_probe()['kind']=='mirage.v41.nvfp4.io-uring-prerequisite'
    calls=[]
    guard.put(tmp_path/'intent.json',{'verify_files':[],'native_argv':['fake'],
        'native_env':{'MIRAGE_V41_EXPERT_BACKEND':'mxfp4'}})
    monkeypatch.setattr(guard,'authority',lambda *a:None)
    monkeypatch.setattr(guard,'io_uring_probe',lambda **kw:calls.append(kw))
    monkeypatch.setattr(os,'execve',lambda *a:None)
    guard.entry(tmp_path)
    assert calls==[{'native':True}]

from test_deepseek_v41_native_promotion import native_retained_metadata, native_plans, literal_files, native_metadata, september_metadata


def native_joined_generation(tmp_path,monkeypatch,lock):
    from test_deepseek_v41_native_release import native_target
    m,fake=native_manifest(tmp_path,monkeypatch)
    release=json.loads(Path(m['release']['path']).read_text())
    release['kind']='mirage.v41.native.pair-release'
    identity=release['identity'];identity['composition']=lock.to_dict()
    identity['common']={'composition':{'bytes':1,'sha256':'c'*64}}
    base=native_target(lock)
    base.update(package_sha256=['1'*64,'2'*64],activation_sha256=['3'*64,'4'*64])
    for host,package,observation in zip(m['hosts'],identity['packages'],fake.observations):
        package['build_id']=base['build_id'];host['acceptance']['package']=package
        host['acceptance']['kind']='mirage.v41.native.destination-acceptance'
        host['acceptance']['documents']['composition-lock.json']=identity['common']['composition']
        host['acceptance']['plan'].update(composition_sha256=lock.composition_sha256,
            source_lock_sha256=lock.source.source_sha256)
    release['build_id']=build.canonical_digest(identity,'mirage.v41.native.ordered-pair-release.v1')
    _json_file(Path(m['release']['path']),release);m['release']=_desc(Path(m['release']['path']))
    m['target']=build.derive_target(base,release['build_id'],composition=lock)
    m.pop('generation_sha256');m['generation_sha256']=deploy.digest(m)
    return m,fake,release


def test_native_generation_joins_real_lock_target_and_fake_transport(tmp_path,monkeypatch,native_retained_metadata):
    _,lock,_=native_retained_metadata
    m,fake,release=native_joined_generation(tmp_path,monkeypatch,lock)
    assert deploy.validate_generation(m)['valid']
    bad=copy.deepcopy(m);bad['hosts'][0]['acceptance']['kind']='mirage.v41.nvfp4.destination-acceptance'
    bad.pop('generation_sha256');bad['generation_sha256']=deploy.digest(bad)
    with pytest.raises(deploy.DeployError): deploy.validate_generation(bad)
    draft=copy.deepcopy(m);draft['kind']='mirage.v41.native.generation-draft'
    for field in ('generation_sha256','generation_id','connection_id'): draft.pop(field)
    for host in draft['hosts']:
        host['finalization'].update(source_stage=host['stage'],mem_total_bytes=host['acceptance']['mem_total_bytes'])
    fake.prepare=lambda host,config,**kwargs:{k:host[k] for k in ('acceptance','boot_id','guard_program','guard_sha256','seccomp_policy')}
    for host in draft['hosts']: host['guard_sha256']='d'*64
    sealed=deploy.prepare_generation(draft,tmp_path/'prepare-state',tmp_path/'sealed.json')
    assert sealed['kind']==NATIVE_DOMAIN and sealed['purpose']=='candidate'
    assert sealed['target']==m['target'] and deploy.validate_generation(sealed)['valid']
    with pytest.raises(deploy.DeployError): deploy._draft_shape(dict(draft,kind='mirage.v41.nvfp4.generation-draft'))


def decoded_exclusivity(evidence):
    receipt=json.loads(Path(evidence['exclusivity']['path']).read_text())
    prior=receipt['prior']
    prior['record_pins']={k:copy.deepcopy(prior[k]) for k in ('ownership','stop','host_stops')}
    prior['observation']=json.loads(Path(prior['observation']['path']).read_text())
    prior['ownership']=json.loads(Path(prior['ownership']['path']).read_text())
    prior['stop']=json.loads(Path(prior['stop']['path']).read_text())
    prior['host_stops']=[json.loads(Path(p['path']).read_text()) for p in prior['host_stops']]
    for job in receipt['jobs']:
        job['record_pins']=copy.deepcopy(job['records'])
        job['observation']=json.loads(Path(job['observation']['path']).read_text())
        job['records']=[dict(rank=p['rank'],**{k:([json.loads(line) for line in Path(p[k]['path']).read_text().splitlines()]
            if k=='telemetry' else json.loads(Path(p[k]['path']).read_text())) for k in deploy.NATIVE_RECORD_FIELDS}) for p in job['records']]
    return receipt


def test_native_pure_exclusivity_is_io_free_and_joins_observed_intervals(tmp_path,monkeypatch):
    path,_=native_evidence_files(tmp_path)
    receipt=decoded_exclusivity(json.loads(path.read_text()))
    intervals=[{k:j[k] for k in ('job_id','hosts','started_at','ended_at')} for j in receipt['jobs']]
    monkeypatch.setattr(deploy,'verify',lambda *a:pytest.fail('pure validation must perform no IO'))
    deploy.validate_native_exclusivity(receipt,intervals)
    for fault in ('overlap','controller','prior-stop','boot','bool','records','intervals'):
        bad=copy.deepcopy(receipt);gates=copy.deepcopy(intervals)
        if fault=='overlap':
            bad['jobs'][1]['started_at']=111;bad['jobs'][1]['observation']['started_at']=111;gates[1]['started_at']=111
        if fault=='controller': bad['jobs'][0]['observation']['controller']['boot_id']='wrong'
        if fault=='prior-stop':
            stop=bad['prior']['host_stops'][0];stop['confirmed_stopped']=False
            bad['prior']['stop']['hosts'][0]['value']=copy.deepcopy(stop)
        if fault=='boot': bad['jobs'][0]['records'][0]['launch']['boot_id']='wrong'
        if fault=='bool': bad['jobs'][0]['records'][0]['completion']['container_exit_code']=False
        if fault=='records': bad['jobs'][0]['record_pins'][0]['launch']['sha256']='0'*64
        if fault=='intervals': gates[0]['ended_at']+=1
        with pytest.raises(deploy.DeployError): deploy.validate_native_exclusivity(bad,gates)


@pytest.mark.parametrize('gate_name,extra',[('fp8','--only=up'),('engram-positive','--skip'),('engram-negative','--bench')])
def test_native_existing_gate_commands_are_closed(tmp_path,gate_name,extra):
    path,release=native_evidence_files(tmp_path);evidence=json.loads(path.read_text())
    deploy.validate_component_evidence(_desc(path),release)
    gate=evidence['hosts'][0]['gates'][gate_name];pin=gate['launch']
    launch=json.loads(Path(pin['path']).read_text());launch['argv'].append(extra)
    _json_file(Path(pin['path']),launch);gate['launch']=_desc(Path(pin['path']))
    # Join the changed bytes through the whole envelope to isolate command admission.
    receipt=json.loads(Path(evidence['exclusivity']['path']).read_text())
    job=next(j for j in receipt['jobs'] if j['job_id']==gate['job_id']);job['records'][0]['launch']=gate['launch']
    observation=json.loads(Path(job['observation']['path']).read_text())
    observation['records_sha256']=build.canonical_digest(job['records'],'mirage.v41.native.job-records.v1')
    _json_file(Path(job['observation']['path']),observation);job['observation']=_desc(Path(job['observation']['path']))
    _json_file(Path(evidence['exclusivity']['path']),receipt);evidence['exclusivity']=_desc(Path(evidence['exclusivity']['path']))
    _json_file(path,evidence)
    with pytest.raises(deploy.DeployError):deploy.validate_component_evidence(_desc(path),release)


def test_native_health_rejects_float_policy_fields(tmp_path,monkeypatch):
    m,_=native_manifest(tmp_path,monkeypatch)
    health={'status':'ok','model':m['target']['served_model'],'provenance':m['target'],
        'resident':{'slot_count':4,'active_limit':4,'capacity':1048576,'quantum':16384,
            'prefill_duty_percent':75,'prefill_scheduling':'fixed'}}
    deploy._check_health(health,m)
    for field in ('slot_count','active_limit','capacity','quantum','prefill_duty_percent'):
        bad=copy.deepcopy(health);bad['resident'][field]=float(bad['resident'][field])
        with pytest.raises(deploy.DeployError):deploy._check_health(bad,m)


def test_native_runtime_rejects_environment_and_host_conflicts(tmp_path,monkeypatch):
    m,_=native_manifest(tmp_path,monkeypatch)
    deploy.runtime_commands(m,m['hosts'][0],Path('/owned'))
    changed=copy.deepcopy(m['hosts'][0]);changed['network_env']['MIRAGE_V41_EXPERT_BACKEND']='nvfp4'
    with pytest.raises(deploy.DeployError):deploy.runtime_commands(m,changed,Path('/owned'))
    m['hosts'][0]['network_env']['MIRAGE_FRONTEND']='old'
    with pytest.raises(deploy.DeployError):deploy.runtime_commands(m,m['hosts'][0],Path('/owned'))


@pytest.mark.parametrize('native',[False,True])
def test_host_prepare_cli_selects_local_build_from_acceptance(tmp_path,monkeypatch,native):
    import io,sys
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    host={'build_host':{'opaque':'host-build'}}
    monkeypatch.setattr(sys,'argv',['deploy','host','--operation','prepare'])
    monkeypatch.setattr(sys,'stdin',io.StringIO(json.dumps({'host':host})))
    monkeypatch.setattr(deploy,'finalize_rank',lambda payload:{'kind':f'mirage.v41.{"native" if native else "nvfp4"}.destination-acceptance'})
    monkeypatch.setattr(deploy,'_install_guard',lambda host:'/fake/guard.py')
    calls=[]
    monkeypatch.setattr(build,'_pair_host',lambda row,**kw:calls.append((row,kw)) or ({},None))
    monkeypatch.setattr(deploy,'_frontend_runtime',lambda *a,**kw:None)
    monkeypatch.setattr(deploy,'_seccomp_policy',lambda *a,**kw:{})
    monkeypatch.setattr(guard,'boot',lambda:'boot-fake');monkeypatch.setattr(guard,'sha',lambda *a:'a'*64)
    deploy.main()
    assert calls==[(host['build_host'],{'profile_id':NATIVE_1017_PROFILE} if native else {})]


def test_native_evidence_parses_authenticated_bytes_without_reopening(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    path,release=native_evidence_files(tmp_path)
    deploy.validate_component_evidence(_desc(path),release)
    monkeypatch.setattr(guard,'get',lambda *a:pytest.fail('native evidence must parse the authenticated byte snapshot'))
    deploy.validate_component_evidence(_desc(path),release)


@pytest.mark.parametrize('changed',['stdout','outer','prior','completion'])
def test_native_evidence_rechecks_all_file_identities_at_return(tmp_path,monkeypatch,changed):
    path,release=native_evidence_files(tmp_path);evidence=json.loads(path.read_text())
    deploy.validate_component_evidence(_desc(path),release)
    receipt=json.loads(Path(evidence['exclusivity']['path']).read_text())
    target={'stdout':Path(evidence['hosts'][0]['gates']['native-fp4']['stdout']['path']),
        'outer':path,'prior':Path(receipt['prior']['host_stops'][0]['path']),
        'completion':Path(evidence['hosts'][0]['gates']['fp8']['completion']['path'])}[changed]
    original=deploy.validate_native_exclusivity
    def replace_after_validation(*args):
        original(*args)
        data=target.read_bytes();target.unlink();target.write_bytes(data)
    monkeypatch.setattr(deploy,'validate_native_exclusivity',replace_after_validation)
    with pytest.raises((deploy.DeployError,ValueError)):
        deploy.validate_component_evidence(_desc(path),release)


def test_native_prior_stop_observation_precedes_all_gpu_jobs(tmp_path):
    path,release=native_evidence_files(tmp_path)
    deploy.validate_component_evidence(_desc(path),release)
    evidence=json.loads(path.read_text());receipt=json.loads(Path(evidence['exclusivity']['path']).read_text())
    pin=receipt['prior']['observation'];observation=json.loads(Path(pin['path']).read_text())
    observation['observed_at']=receipt['jobs'][0]['started_at']+1
    _json_file(Path(pin['path']),observation);receipt['prior']['observation']=_desc(Path(pin['path']))
    _json_file(Path(evidence['exclusivity']['path']),receipt);evidence['exclusivity']=_desc(Path(evidence['exclusivity']['path']))
    _json_file(path,evidence)
    with pytest.raises(deploy.DeployError):deploy.validate_component_evidence(_desc(path),release)


def test_native_generation_retains_release_identity_through_host_admission(tmp_path,monkeypatch,native_retained_metadata):
    _,lock,_=native_retained_metadata
    manifest,fake,_=native_joined_generation(tmp_path,monkeypatch,lock)
    deploy.validate_generation(manifest)
    observe=fake.observe
    def replace_after_observation(*args):
        result=observe(*args)
        path=Path(manifest['release']['path']);raw=path.read_bytes();path.unlink();path.write_bytes(raw)
        return result
    fake.observe=replace_after_observation
    with pytest.raises(deploy.DeployError):deploy.validate_generation(manifest)


def test_native_prefill_subset_wave_capacity_matches_backend_minimum():
    """Inspect actual caller construction and evaluate its scalar CPU boundaries.

    This cannot establish CUDA correctness. It prevents the exact admitted
    sizes from passing an impossible workspace capacity before any kernel runs.
    """
    import re
    source=Path('runtime/backends/deepseek_v41_ffn/tests/v41_prefill_ffn_test.cu').read_text()
    backend=Path('runtime/backends/deepseek_v41_ffn/cuda/prefill_ffn_v41.cu').read_text()
    minimum=int(re.search(r'max_wave_pairs < (\d+)',backend).group(1))
    loop=source.split('for (const int gate_rows : gate_sizes)',1)[1]
    call=re.search(r'layer_round\([^;]+subset_rows, seed \+ 7, false,\s*([^,]+), round % 2 \? 0 : 128, totals\);',loop)
    assert call
    expression=re.search(r'int subset_wave_pairs = ([^;]+);',loop)
    conditional,yes,no=map(str.strip,re.split(r'[?:]',expression.group(1) if expression else call.group(1)))
    clamp=re.search(r'if \(explicit_sizes\) subset_wave_pairs = std::max\((\d+), subset_wave_pairs\);',loop)
    for explicit in (False,True):
        for round_index in (0,1):
            for size in (1,16,256,16384):
                facts={'round':round_index,'wave_pairs':4096,'gate_rows':size}
                raw=eval(yes if eval(conditional,{'__builtins__':{}},facts) else no,{'__builtins__':{}},facts)
                passed=max(int(clamp.group(1)),raw) if explicit and clamp else raw
                if explicit:
                    assert passed >= minimum
                    if round_index == 0 and size in (1,16): assert passed == minimum
                else:
                    assert passed == (4096 if round_index % 2 else 6*size)

    assert expression and call.group(1).strip() == 'subset_wave_pairs'
    assert clamp and int(clamp.group(1)) == minimum


def test_native_status_adapter_has_finite_eight_second_budget_and_legacy_four():
    import subprocess
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    budgets=[]
    class Adapter(deploy.LinuxAdapter):
        def command(self,host,argv,**kwargs):
            assert argv[2]=='status'
            budgets.append(kwargs['seconds'])
            assert not kwargs.get('owned',False)
            if kwargs['seconds']<6:raise subprocess.TimeoutExpired('status-hash',kwargs['seconds'])
            return {'artifacts_verified':True}
    host={'python':'python','guard_program':'guard','state_root':'/owned','transport':{'kind':'local'}}
    adapter=Adapter()
    with pytest.raises(subprocess.TimeoutExpired):adapter.status(host,'generation')
    assert adapter.status(host,'generation',native=True)['artifacts_verified']
    assert budgets==[4,8]
    assert guard.LEASE_SECONDS==30


@pytest.mark.parametrize('fault',[None,'timeout','stale','mutation','late'])
def test_native_controller_renews_both_then_parallel_status_and_stops_on_fault(tmp_path,monkeypatch,fault):
    import subprocess
    import threading
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    from test_deepseek_v41_nvfp4_deploy import _guard_sample
    manifest,fake=native_manifest(tmp_path,monkeypatch)
    state=tmp_path/'controller';guard.protect_directory(state,create=True)
    guard.put(state/'manifest.json',manifest)
    guard.put(state/'controller-intent.json',{'controller_id':'b'*64,'boot_id':'boot-a','qualification_deadline':170.0})
    guard.put(state/'ownership.json',{'generation_id':manifest['generation_id'],'hosts':manifest['hosts']})
    (state/'lease.key').write_bytes(b'a'*32)
    clock=[100.0];events=[];renewals=[[],[]]
    monkeypatch.setattr(guard,'boottime',lambda:clock[0])
    monkeypatch.setattr(guard,'boot',lambda:'boot-a')
    monkeypatch.setattr(deploy.time,'sleep',lambda seconds:clock.__setitem__(0,clock[0]+seconds))
    fake.initialize=lambda *a:None;fake.launch=lambda *a:None
    def renew(host,*args):
        rank=host['rank'];renewals[rank].append(clock[0]);events.append(('renew',rank));clock[0]+=8
    fake.renew=renew
    barrier=threading.Barrier(2)
    def status(host,generation,*,native=False):
        assert native is True
        rank=host['rank'];events.append(('status',rank))
        # Both real worker threads must enter before either finishes.
        barrier.wait(timeout=1)
        if rank==1 and fault=='timeout':raise subprocess.TimeoutExpired('status',8)
        if rank==1 and fault=='mutation':raise guard.GuardError('running mapped executable/library outside pinned closure')
        return {'owned_running':True,'artifacts_verified':True,
                'telemetry':_guard_sample(now=clock[0]+8,observed_at=clock[0]+8-(21 if fault=='stale' else 0))}
    fake.status=status
    parallel=deploy._parallel_calls;phase_budgets=[]
    def timed_phase(calls,deadline):
        if deadline-clock[0]==8:
            phase_budgets.append(deadline-clock[0])
            result=parallel(calls,deadline)
            clock[0]+=8.01 if fault=='late' else 8  # elapsed whole shared phase, after both workers finish
            return result
        return parallel(calls,deadline)
    monkeypatch.setattr(deploy,'_parallel_calls',timed_phase)
    def health(*args):
        clock[0]+=4
        return None
    fake.health=health
    deploy.controller(state)
    assert phase_budgets and all(seconds==8 for seconds in phase_budgets)
    assert events[:2]==[('renew',0),('renew',1)]
    assert sorted(events[2:4])==[('status',0),('status',1)]
    assert guard.get(state/'stop.json')['confirmed_stopped']
    assert sorted(row[0] for row in fake.stops)==[0,1]
    if fault is None:
        assert not (state/'controller-failure.json').exists()
        assert all(b-a<=29<guard.LEASE_SECONDS for series in renewals for a,b in zip(series,series[1:]))
    else:
        assert (state/'controller-failure.json').exists()


@pytest.mark.parametrize('refresh',[True,False,'mutation'])
def test_guard_status_reloads_owner_telemetry_after_full_mapped_hashes(tmp_path,monkeypatch,refresh):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    from test_deepseek_v41_nvfp4_deploy import _guard_sample
    state=guard.protect_directory(tmp_path/'guard',create=True)
    original={'pid':123,'exe_sha256':'native'}
    for name,value in {
        'container':{'cid':'owned'},'container-process':original,
        'lease':{'boot_id':'boot-a','received_at':95},
        'telemetry':_guard_sample(observed_at=100),
        'intent':{'target_file_sha256':'target','rank':1,'native_sha256':'native',
                  'verify_files':[{'sha256':'mapped'}],'release_build_id':'release','generation_id':'generation'}
    }.items():guard.put(state/(name+'.json'),value)
    clock=[100.0];hashed=[]
    monkeypatch.setattr(guard,'boottime',lambda:clock[0]);monkeypatch.setattr(guard,'boot',lambda:'boot-a')
    monkeypatch.setattr(guard,'inspect_container',lambda *a,**k:{'running':True,'pid':123})
    monkeypatch.setattr(guard,'check_container',lambda *a:None)
    monkeypatch.setattr(guard,'process_identity',lambda pid:original)
    read_text=Path.read_text
    def maps(path,*a,**kw):
        if str(path)=='/proc/123/maps':return '0-1 r-xp 0 0 0 /native-library\n'
        return read_text(path,*a,**kw)
    monkeypatch.setattr(Path,'read_text',maps)
    def sha(path):
        if path==state/'target.json':return 'target'
        hashed.append(str(path));clock[0]=122.0
        if refresh:guard.put(state/'telemetry.json',_guard_sample(observed_at=121))
        return 'foreign-mapped-bytes' if refresh=='mutation' else 'mapped'
    monkeypatch.setattr(guard,'sha',sha)
    if refresh=='mutation':
        with pytest.raises(guard.GuardError,match='outside pinned closure'):guard.observe_status(state)
        assert hashed==['/proc/123/root/native-library']
        return
    observed=guard.observe_status(state)
    assert observed['artifacts_verified'] and hashed==['/proc/123/root/native-library']
    assert observed['telemetry']['now']==122
    assert observed['telemetry']['observed_at']==(121 if refresh else 100)
    assert guard.qualification_stop_reason(observed['telemetry'],None)==(None if refresh else 'telemetry_stale')


def test_native_generation_status_deadline_cannot_publish_late_ready(tmp_path,monkeypatch):
    import threading
    import time
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    manifest,fake=native_manifest(tmp_path,monkeypatch)
    state=guard.protect_directory(tmp_path/'status',create=True)
    guard.put(state/'manifest.json',manifest)
    guard.put(state/'ownership.json',{'generation_id':manifest['generation_id'],'hosts':manifest['hosts']})
    guard.put(state/'status.json',{'ready':True})
    release=threading.Event();started=[];finished=[]
    def status(host,generation,*,native=False):
        assert native is True
        started.append(host['rank'])
        release.wait(timeout=1)
        finished.append(host['rank'])
        return {'owned_running':True,'artifacts_verified':True}
    fake.status=status
    monotonic=time.monotonic;monkeypatch.setattr(guard,'boottime',monotonic)
    parallel=deploy._parallel_calls
    def shortened(calls,deadline):
        assert 7.9<deadline-monotonic()<=8
        return parallel(calls,monotonic()+.03)
    monkeypatch.setattr(deploy,'_parallel_calls',shortened)
    try:
        observed=deploy.generation_status(state)
        assert sorted(started)==[0,1] and not finished
        assert observed['ready'] is False
        assert all(not row['ok'] for row in observed['host_status'])
    finally:release.set()
    # A late worker only fills the abandoned worker result slot, never this snapshot.
    assert observed['ready'] is False


def test_native_status_rejects_completed_results_after_shared_deadline(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    manifest,_=native_manifest(tmp_path,monkeypatch)
    state=guard.protect_directory(tmp_path/'late-status',create=True)
    guard.put(state/'manifest.json',manifest)
    guard.put(state/'ownership.json',{'generation_id':manifest['generation_id'],'hosts':manifest['hosts']})
    guard.put(state/'status.json',{'ready':True})
    clock=[100.0];monkeypatch.setattr(guard,'boottime',lambda:clock[0])
    def late(calls,deadline):
        assert deadline==108
        clock[0]=108.01
        return [{'ok':True,'value':{'owned_running':True}} for _ in calls]
    monkeypatch.setattr(deploy,'_parallel_calls',late)
    assert deploy.generation_status(state)['ready'] is False
