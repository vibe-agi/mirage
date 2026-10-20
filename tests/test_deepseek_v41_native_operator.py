"""Native operator byte pins and CPU-only lifecycle seams."""
import copy
import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from runtime.experiments.deepseek_v41.nvfp4 import build, deploy, guard
from mirage.adapters.deepseek_v41_composition_profile import NATIVE_1017_PROFILE
from test_deepseek_v41_native_deploy import native_manifest


def pin(path, value):
    path.write_text(json.dumps(value, sort_keys=True) + '\n')
    return deploy.descriptor(path)


@pytest.fixture
def operator_case(tmp_path, monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4.ops import native_operator as op
    tmp_path = tmp_path.resolve()
    m, fake = native_manifest(tmp_path, monkeypatch)
    revision = '012345abcdef' + '0' * 28
    source = tmp_path / ('latest-' + revision[:12] + '-source')
    source.mkdir(); (source/'entry.py').write_text('pass\n')
    monkeypatch.setattr(op,'runtime_source_roots',lambda:{source},raising=False)
    monkeypatch.setenv('PYTHONPATH',f'{source}/src:{source}')
    monkeypatch.setenv('PYTHONDONTWRITEBYTECODE','1')
    inventory = pin(tmp_path/'source-inventory.json', {'schema_version':1,'files':[
        dict(path='entry.py',bytes=5,sha256=hashlib.sha256(b'pass\n').hexdigest())]})
    _, source_identity = build._tree({'root':str(source),'inventory':inventory}, 'source')
    for host in m['hosts']:
        host['source_root'] = str(source)
        host['finalization'].update(source_stage=host['stage'],mem_total_bytes=140000000000,reuse_same_path=True,
            source_verification=pin(tmp_path/f"source-verification{host['rank']}.json",{'source':True}),
            package={'inventory':pin(tmp_path/f"package-inventory{host['rank']}.json",{'files':[]})})
        host['build_host'] = {'local_receipt':pin(tmp_path/f"local{host['rank']}.json",
            {'identity':{'inputs':{'source':dict(source_identity,revision=revision)}}})}
    m['kind'] = deploy.NATIVE_DRAFT
    for name in ('generation_id','connection_id','generation_sha256'): m.pop(name, None)
    from mirage import model_composition as mc
    from mirage.adapters.deepseek_v41_composition_profile import NATIVE_MODEL_ID,NATIVE_REVISION,NATIVE_CONFIG_SHA256
    from test_deepseek_v41_native_release import native_target
    audit=mc.SourceAudit(NATIVE_MODEL_ID,NATIVE_REVISION,'1'*64,'2'*64,'3'*64,15,15,
                         {'model.safetensors':'4'*64},'5'*64)
    lock=mc.CompositionLock(mc.CompositionRecipe(NATIVE_1017_PROFILE,'deepseek-v4.1-flash',
        mc.BaseIdentity(NATIVE_MODEL_ID,NATIVE_REVISION),None),
        mc.NativeSourceLock(NATIVE_MODEL_ID,NATIVE_REVISION,audit,
            tuple(mc.FileLock(n,1,'6'*64) for n in ('config.json','model.safetensors','model.safetensors.index.json')),
            NATIVE_CONFIG_SHA256,deploy.TOKENIZER_SHA),None)
    identity={'architecture_profile':NATIVE_1017_PROFILE,'composition':lock.to_dict(),
        'common':{'composition':{'sha256':'7'*64}},'hosts':[
            {'rank':h['rank'],'identity_receipt_id':build.canonical_digest(
                guard.get(h['build_host']['local_receipt']['path'])['identity'],
                'mirage.v41.native.local-identity-receipt.v1')} for h in m['hosts']]}
    release = {'schema_version':1,'kind':'mirage.v41.native.pair-release',
        'build_id':build.canonical_digest(identity,'mirage.v41.native.ordered-pair-release.v1'),'identity':identity}
    m['target']=build.derive_target(native_target(lock),release['build_id'],composition=lock)
    identity['packages']=[h['acceptance']['package'] for h in m['hosts']]
    release['build_id']=build.canonical_digest(identity,'mirage.v41.native.ordered-pair-release.v1')
    m['target']['release_build_id']=release['build_id']
    for host in m['hosts']:
        a=host['acceptance'];a.update(schema_version=1,rank=host['rank'],mem_total_bytes=host['finalization']['mem_total_bytes'])
        a['documents']['model/model.index.json']['sha256']=m['target']['package_sha256'][host['rank']]
        a['documents']['activation.json']['sha256']=m['target']['activation_sha256'][host['rank']]
        host['finalization']['approved_acceptance']=pin(tmp_path/f"approved{host['rank']}.json",a)
    m['release'] = pin(tmp_path/'native-release.json', release)
    recipe = pin(tmp_path/'recipe.json',m)
    c = dict(schema_version=1,kind='mirage.v41.native.operator',recipe=recipe,release=m['release'],
        architecture_profile=NATIVE_1017_PROFILE,source_revision=revision,source_root=str(source),
        source_inventory=inventory,base=str(tmp_path),state_root=str(tmp_path/'generations'),
        release_build_id=release['build_id'],served_model='deepseek-v4.1-flash',policy_sha256=op.policy_sha256(m),
        rollback_operator=pin(tmp_path/'rollback.py',{'legacy':True}),
        rollback_config=pin(tmp_path/'rollback.json',{'operator':'old.py'}))
    return SimpleNamespace(op=op,config=c,draft=m,base=tmp_path,fake=fake)


def test_generator_import_is_side_effect_free(monkeypatch):
    original = Path.read_text
    def read(path, *args, **kwargs):
        assert 'operator_colsplit2' not in path.name and path.name != 'make_operator.py'
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',read)
    module = importlib.import_module('runtime.experiments.deepseek_v41.nvfp4.ops.make_native_operator')
    importlib.reload(module)
    assert callable(module.write_native_operator)


def test_runtime_source_validation_includes_performance_authority(tmp_path, monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4.ops import native_operator as op
    from runtime.experiments.deepseek_v41.nvfp4 import native_performance
    config = dict(source_root=str(Path(op.__file__).resolve().parents[5]))
    op.validate_runtime_source(config)
    monkeypatch.setattr(native_performance, '__file__', str(tmp_path/'foreign'/'runtime'/'experiments'/
                        'deepseek_v41'/'nvfp4'/'native_performance.py'))
    with pytest.raises(deploy.DeployError, match='runtime source differs'): op.validate_runtime_source(config)


def test_generator_pins_raw_config_and_keeps_filename_mapping(operator_case):
    from runtime.experiments.deepseek_v41.nvfp4.ops.make_native_operator import write_native_operator
    c = operator_case
    result = write_native_operator(c.config,c.base/'generated')
    script = Path(result['operator']['path']); config = Path(result['operator_config']['path'])
    assert script.name == 'llc2-012345abcdef-operator.py'
    assert config.name == 'llc2-012345abcdef-operator.json'
    text = script.read_text(); compile(text,str(script),'exec')
    assert result['operator_config']['sha256'] in text
    assert 'operator_colsplit2' not in text and 'diagnostic_rebuild' not in text
    assert '/home/' not in text and str(config) not in text  # relocatable sibling config
    assert json.loads(config.read_bytes()) == c.config
    with pytest.raises(FileExistsError): write_native_operator(c.config,c.base/'generated')
    assert deploy.descriptor(script) == result['operator']


@pytest.mark.parametrize('fault',['profile','release','alias','policy','revision','source','recipe-bytes','rollback-bytes'])
def test_admission_rejects_before_any_deploy_call(operator_case,monkeypatch,fault):
    c = operator_case; bad = copy.deepcopy(c.config)
    if fault == 'profile': bad['architecture_profile']='old'
    if fault == 'release': bad['release_build_id']='b'*64
    if fault == 'alias': bad['served_model']='wrong'
    if fault == 'policy': bad['policy_sha256']='b'*64
    if fault == 'revision': bad['source_revision']='b'*40
    if fault == 'source': (Path(bad['source_root'])/'entry.py').write_text('evil\n')
    if fault == 'recipe-bytes': Path(bad['recipe']['path']).write_text('{}')
    if fault == 'rollback-bytes': Path(bad['rollback_operator']['path']).write_text('changed')
    desc=pin(c.base/'operator.json',bad)
    prepare=Mock(); start=Mock()
    monkeypatch.setattr(deploy,'prepare_generation',prepare); monkeypatch.setattr(deploy,'start_generation',start)
    with pytest.raises(ValueError): c.op.main(Path(desc['path']),desc['sha256'],['start'])
    prepare.assert_not_called(); start.assert_not_called()
    assert not (c.base/'generations').exists()


def test_actual_config_bytes_are_admitted_before_decode(operator_case):
    c=operator_case; desc=pin(c.base/'operator.json',c.config)
    Path(desc['path']).write_text('{"kind":"changed"}')
    with pytest.raises(ValueError,match='config'):
        c.op.main(Path(desc['path']),desc['sha256'],['start'])


def test_native_start_announces_owned_state_and_repeats_with_fresh_nonces(operator_case,monkeypatch,capsys):
    c=operator_case; desc=pin(c.base/'operator.json',c.config); observed=[]
    def prepare(draft,state,output):
        assert draft == c.draft
        assert not Path(state).exists()
        m=copy.deepcopy(draft);m.update(generation_id=__import__('os').urandom(32).hex(),
            connection_id=__import__('os').urandom(32).hex())
        return m
    def start(m,state,*,on_controller_started):
        assert not Path(state).exists(); Path(state).mkdir(mode=0o700)
        guard.put(Path(state)/'ownership.json',{'generation_id':m['generation_id']})
        on_controller_started(Path(state),m)
        assert json.loads((c.base/'first-model-smoke-current.json').read_text()) == {
            'state':str(state),'generation_id':m['generation_id']}
        observed.append(m)
        return {'state':'ready','ready':True}
    monkeypatch.setattr(deploy,'prepare_generation',prepare);monkeypatch.setattr(deploy,'start_generation',start)
    for _ in range(2): assert c.op.main(Path(desc['path']),desc['sha256'],['start']) == 0
    assert observed[0]['generation_id'] != observed[1]['generation_id']
    assert observed[0]['connection_id'] != observed[1]['connection_id']
    assert observed[0]['target'] == observed[1]['target'] == c.draft['target']
    lines=[json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert [x.get('phase',x.get('state')) for x in lines] == ['controller_started','ready']*2


@pytest.mark.parametrize('callback_fails',[False,True])
def test_controller_callback_follows_durable_identity_and_failure_cleans_owned_guards(tmp_path,monkeypatch,callback_fails):
    """A complete fake guard avoids simulating Linux /proc or its clock semantics."""
    state=tmp_path/'controller-state'; events=[]; records={}; now=[10.0]
    class FakeGuard:
        def protect_directory(self,path,create=False):
            path=Path(path)
            if create:path.mkdir()
            return path
        def put(self,path,value): records[str(path)]=copy.deepcopy(value)
        def get(self,path): return copy.deepcopy(records[str(path)])
        def boot(self): return 'fake-boot'
        def boottime(self): return now[0]
        def process_identity(self,pid): return {'pid':pid,'start':'fake-identity'}
    fake=FakeGuard()
    manifest={'generation_id':'a'*64,'bounds':{'ready_seconds':30,'request_seconds':10},
        'hosts':[dict(rank=r,host_id=f'h{r}',transport={},python='/python',state_root='/state',
                      guard_program='/guard',boot_id='fake-boot') for r in (0,1)]}
    def spawn(path):
        assert str(state/'ownership.json') in records
        fake.put(state/'controller.json',fake.process_identity(42));events.append('spawn')
    def callback(path,m):
        assert records[str(state/'ownership.json')]['generation_id'] == m['generation_id']
        assert records[str(state/'controller.json')] == fake.process_identity(42)
        events.append('callback')
        if callback_fails: raise ValueError('notification failed')
    monkeypatch.setattr(deploy,'guard',fake)
    monkeypatch.setattr(deploy,'validate_generation',lambda m:{'valid':True})
    monkeypatch.setattr(deploy,'_qualification_deadline',lambda m:60)
    monkeypatch.setattr(deploy,'_transition',lambda *a,**kw:events.append('validated'))
    monkeypatch.setattr(deploy,'ADAPTER',SimpleNamespace(spawn_controller=spawn))
    monkeypatch.setattr(deploy,'generation_status',lambda path:events.append('real-ready') or {'ready':True})
    stops=[]
    def stop(path,reason):
        owners=records[str(path/'ownership.json')]
        stops.extend((h['rank'],owners['generation_id'],h['controller_id']) for h in owners['hosts'])
    monkeypatch.setattr(deploy,'stop_generation',stop)
    if callback_fails:
        with pytest.raises(ValueError,match='notification failed'):
            deploy.start_generation(manifest,state,on_controller_started=callback)
        assert events == ['validated','spawn','callback']
        assert [(r,g) for r,g,_ in stops] == [(0,'a'*64),(1,'a'*64)]
        assert stops[0][2] == stops[1][2]
    else:
        assert deploy.start_generation(manifest,state,on_controller_started=callback) == {'ready':True}
        assert events == ['validated','spawn','callback','real-ready']
        assert not stops


def install_case(c,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import supervisor as s
    from runtime.experiments.deepseek_v41.nvfp4.ops.make_native_operator import write_native_operator
    generated=write_native_operator(c.config,c.base/'generated')
    for key in ('operator','operator_config'):
        path=Path(generated[key]['path']); (c.base/path.name).write_bytes(path.read_bytes())
    script=c.base/Path(generated['operator']['path']).name
    selected={'operator':script.name,'native':c.op.supervisor_pins(c.config,script,script.with_suffix('.json'))}
    home=c.base/'supervisor';home.mkdir(exist_ok=True)
    pin(home/'config.json',selected)
    monkeypatch.setattr(s,'BASE',c.base);monkeypatch.setattr(s,'HOME',home)
    return s,selected


def sealed(c):
    m=copy.deepcopy(c.draft);m.update(kind=deploy.NATIVE_DOMAIN,generation_id='1'*64,connection_id='2'*64)
    m['generation_sha256']=deploy.digest(m)
    return m


def install_current(c):
    m=sealed(c);state=c.base/'generations'/'owned';state.mkdir(parents=True,mode=0o700)
    guard.put(state/'manifest.json',m)
    owners=[{k:h[k] for k in ('rank','host_id','transport','python','state_root','guard_program','boot_id')}
            for h in m['hosts']]
    for row in owners:row['controller_id']='controller'
    guard.put(state/'ownership.json',{'generation_id':m['generation_id'],'hosts':owners})
    guard.put(state/'controller-intent.json',{'started_at':100,'controller_id':'controller','boot_id':'boot'})
    guard.put(state/'controller.json',{'pid':42,'identity':'fake'})
    current={'state':str(state),'generation_id':m['generation_id']}
    guard.put(c.base/'first-model-smoke-current.json',current)
    return m,state,current


@pytest.mark.parametrize('fault', ['same','performance','rdma-pin','device','hca','library-path'])
def test_current_generation_requires_exact_runtime_and_transport_policy(operator_case, monkeypatch, fault):
    from test_deepseek_v41_native_performance import PERFORMANCE, admit_rdma
    c = operator_case
    c.draft['performance'] = dict(PERFORMANCE)
    admit_rdma(c.draft, c.base)
    c.draft.pop('generation_sha256', None)
    c.config['recipe'] = pin(c.base/'recipe.json', c.draft)
    c.config['policy_sha256'] = c.op.policy_sha256(c.draft)
    m, state, current = install_current(c)
    assert c.op.current_manifest(c.config, current) == m
    argv, env, frontend = deploy.runtime_commands(m, m['hosts'][0], state)
    restored = json.loads(json.dumps(m))
    assert deploy.runtime_commands(restored, restored['hosts'][0], state) == (argv, env, frontend)
    if fault == 'same': return
    if fault == 'performance': m['performance']['lookahead_k'] = 4
    if fault == 'rdma-pin': m['hosts'][0]['rdma']['files'][0]['host_file']['sha256'] = 'f'*64
    if fault == 'device': m['hosts'][1]['rdma']['devices'][0]['minor'] += 1
    if fault == 'hca': m['hosts'][0]['rdma']['hca'] = 'mlx5_1'
    if fault == 'library-path': m['hosts'][0]['rdma']['files'][0]['host_file']['path'] += '-substitute'
    m.pop('generation_sha256'); m['generation_sha256'] = deploy.digest(m)
    guard.put(state/'manifest.json', m)
    with pytest.raises(deploy.DeployError, match='current generation differs'):
        c.op.current_manifest(c.config, current)


@pytest.mark.parametrize('fault',['none','null','extra','script','config','profile','revision','source','release','alias','policy'])
def test_native_supervisor_config_admits_closed_pins(operator_case,monkeypatch,fault):
    c=operator_case;s,selected=install_case(c,monkeypatch)
    assert s.config() == selected
    if fault == 'none': return
    if fault == 'null': selected['native']=None
    elif fault == 'extra': selected['native']['extra']=True
    elif fault in ('script','config'):
        path=c.base/selected['operator']
        if fault=='config':path=path.with_suffix('.json')
        path.write_bytes(path.read_bytes()+b'\n')
    else:
        key={'profile':'architecture_profile','revision':'source_revision','source':'source_root',
             'release':'release_build_id','alias':'served_model','policy':'policy_sha256'}[fault]
        selected['native'][key]='wrong'
    pin(s.HOME/'config.json',selected)
    with pytest.raises(ValueError):s.config()


@pytest.mark.parametrize('fault',['old-ok','source','overlay','release','profile','alias','quantum','duty','banks','backend','none'])
def test_native_health_requires_current_target_and_policy(operator_case,monkeypatch,fault):
    c=operator_case;s,_=install_case(c,monkeypatch);m,_,_=install_current(c)
    health={'status':'ok','model':m['target']['served_model'],'provenance':copy.deepcopy(m['target']),
        'resident':{'slot_count':4,'active_limit':4,'capacity':1048576,'quantum':16384,
                    'prefill_duty_percent':75,'prefill_scheduling':'fixed'}}
    if fault=='old-ok':health={'status':'ok'}
    if fault in ('source','overlay','release','profile'):
        key={'source':'source_revision','overlay':'overlay_sha256','release':'release_build_id',
             'profile':'architecture_profile'}[fault];health['provenance'][key]='old'
    if fault=='alias':health['model']='old'
    if fault in ('quantum','duty','banks'):
        health['resident'][{'quantum':'quantum','duty':'prefill_duty_percent','banks':'slot_count'}[fault]]=1
    if fault=='backend':health['backend_failure']='failed'
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self,*args):return json.dumps(health).encode()
    monkeypatch.setattr(s.urllib.request,'build_opener',lambda *a:SimpleNamespace(open=lambda *a,**kw:Response()))
    assert s.healthy() is (fault=='none')


@pytest.mark.parametrize('fault',['none','expired','dead','wrong-controller','wrong-generation','wrong-boot','cancelled','future'])
def test_native_validated_start_requires_live_matching_owner_and_finite_bound(operator_case,monkeypatch,fault):
    c=operator_case;s,_=install_case(c,monkeypatch);m,state,current=install_current(c)
    class FakeGuard:
        get=staticmethod(guard.get)
        regular=staticmethod(guard.regular)
        sha=staticmethod(guard.sha)
        def boottime(self):return 251 if fault=='expired' else (99 if fault=='future' else 101)
        def boot(self):return 'other' if fault=='wrong-boot' else 'boot'
        def process_identity(self,pid):return None if fault=='dead' else {'pid':42,'identity':'fake'}
    monkeypatch.setattr(deploy,'guard',FakeGuard())
    if fault=='wrong-controller':
        intent=guard.get(state/'controller-intent.json');intent['controller_id']='other';guard.put(state/'controller-intent.json',intent)
    if fault=='wrong-generation':current['generation_id']='f'*64
    if fault=='cancelled':(state/'cancel.json').touch()
    assert s.native_starting(current) is (fault=='none')


@pytest.mark.parametrize('artifact',['recipe','release','config','source','rollback','source-new','source-verification','package-inventory'])
def test_start_rechecks_admitted_file_identities_after_preparation(operator_case,monkeypatch,artifact):
    c=operator_case; desc=pin(c.base/'operator.json',c.config)
    target={'recipe':Path(c.config['recipe']['path']),'release':Path(c.config['release']['path']),
        'config':Path(desc['path']),'source':Path(c.config['source_root'])/'entry.py',
        'rollback':Path(c.config['rollback_operator']['path']),
        'source-new':Path(c.config['source_root'])/'new.py',
        'source-verification':Path(c.draft['hosts'][0]['finalization']['source_verification']['path']),
        'package-inventory':Path(c.draft['hosts'][1]['finalization']['package']['inventory']['path'])}[artifact]
    def prepare(*args):
        # Byte-identical replacement is still a different ordinary-file identity.
        if artifact=='source-new':target.write_text('pass\n')
        else:
            replacement=target.with_suffix('.replacement');replacement.write_bytes(target.read_bytes());replacement.replace(target)
        return sealed(c)
    start=Mock(return_value={'ready':True})
    monkeypatch.setattr(deploy,'prepare_generation',prepare);monkeypatch.setattr(deploy,'start_generation',start)
    with pytest.raises(ValueError,match='identity|changed'):
        c.op.main(Path(desc['path']),desc['sha256'],['start'])
    start.assert_not_called()


# Reuse the historical complete supervisor rig without changing its expectations.
from test_deepseek_v41_nvfp4_supervisor import rig
from runtime.experiments.deepseek_v41.nvfp4 import supervisor as supervisor_module
_REAL_CONFIG = supervisor_module.config
_REAL_START = supervisor_module.start


@pytest.mark.parametrize('failed_recovery',[False,True])
@pytest.mark.parametrize('runtime_policy',['legacy','explicit'])
def test_valid_start_then_supervisor_recovery_preserves_native_identity(rig,operator_case,monkeypatch,capsys,failed_recovery,runtime_policy):
    import contextlib
    import io
    import os
    c=operator_case
    if runtime_policy == 'explicit':
        from test_deepseek_v41_native_performance import PERFORMANCE, admit_rdma
        c.draft['performance'] = dict(PERFORMANCE, prefill_mode='adaptive', quantum=32768,
                                    duty_percent=100, contended_quantum=8192)
        admit_rdma(c.draft, c.base); c.draft.pop('generation_sha256', None)
        c.config['recipe'] = pin(c.base/'recipe.json', c.draft)
        c.config['policy_sha256'] = c.op.policy_sha256(c.draft)
    s,selected=install_case(c,monkeypatch)
    monkeypatch.setattr(s,'config',_REAL_CONFIG)
    monkeypatch.setattr(s,'native_gpus_idle',Mock(return_value=True))
    observed=[]
    def prepare(draft,state,output):
        if observed:rig.clock[0] += 1000  # preparation exceeds legacy900, within native2205
        m=sealed(c);m['generation_id']=os.urandom(32).hex();m['connection_id']=os.urandom(32).hex()
        m.pop('generation_sha256');m['generation_sha256']=deploy.digest(m)
        return m
    def start(m,state,*,on_controller_started):
        state.mkdir(mode=0o700)
        guard.put(state/'manifest.json',m)
        guard.put(state/'ownership.json',{'generation_id':m['generation_id']})
        on_controller_started(state,m)
        observed.append(m)
        if failed_recovery and len(observed)==2:
            # The fake complete deployment boundary publishes its terminal cleanup
            # evidence after a real controller-start notification, then fails.
            guard.put(state/'stop.json',{'confirmed_stopped':True,'reason':'start_failed'})
            guard.put(state/'status.json',{'state':'stopped','ready':False})
            raise deploy.DeployError('fake controller readiness failure')
        guard.put(state/'status.json',{'state':'ready','ready':True})
        return {'state':'ready','ready':True}
    monkeypatch.setattr(deploy,'prepare_generation',prepare);monkeypatch.setattr(deploy,'start_generation',start)
    config_path=(c.base/selected['operator']).with_suffix('.json')
    sha=selected['native']['operator_config_sha256']
    assert c.op.main(config_path,sha,['start']) == 0
    initial=guard.get(c.base/'first-model-smoke-current.json')
    s.current_state.return_value=initial
    # A failed service is fully stopped before the fake launch; no active model or
    # unrelated GPU work may be declared stopped by the supervisor's guards.
    s.host_stop_confirmed.return_value=False
    for _ in range(3):rig.tick()
    assert rig.status()['state']=='stop-unconfirmed-not-restarting'
    assert len(observed)==1
    s.host_stop_confirmed.return_value=True
    s.peers_ready.return_value=False;rig.tick(60)
    assert rig.status()['state']=='waiting-for-peers'
    assert len(observed)==1
    s.peers_ready.return_value=True
    s.PAUSE.touch();rig.tick(3600)
    assert rig.status()['state']=='paused' and len(observed)==1
    s.PAUSE.unlink()
    rig.cool()
    def subprocess(argv,**kwargs):
        assert argv==['python3',selected['operator'],'start']
        assert kwargs['env']['PYTHONPATH']==f"{c.config['source_root']}/src:{c.config['source_root']}"
        out=io.StringIO()
        with contextlib.redirect_stdout(out), monkeypatch.context() as child_env:
            child_env.setenv('MIRAGE_NATIVE_START_ATTEMPT',kwargs['env']['MIRAGE_NATIVE_START_ATTEMPT'])
            assert kwargs['seconds'] > 1000
            try: rc=c.op.main(config_path,sha,['start'])
            except deploy.DeployError: rc=1
        s.status_of.return_value=('stopped' if rc else 'ready',rig.clock[0])
        s.healthy.return_value=not rc
        s.current_state.return_value=guard.get(c.base/'first-model-smoke-current.json')
        return SimpleNamespace(stdout=out.getvalue(),returncode=rc)
    from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle as life
    monkeypatch.setattr(life,'run_owned',subprocess);monkeypatch.setattr(s,'start',_REAL_START)
    monkeypatch.setattr(deploy,'stop_generation',lambda state,reason:guard.get(Path(state)/'stop.json'))
    rig.tick(60)
    assert rig.status()['state']==('start-failed' if failed_recovery else 'healthy')
    assert len(observed)==2
    if failed_recovery:
        failed=guard.get(c.base/'first-model-smoke-current.json')
        assert guard.get(Path(failed['state'])/'stop.json')['reason']=='start_failed'
        assert guard.get(Path(failed['state'])/'manifest.json')['target']==c.draft['target']
    assert observed[0]['generation_id']!=observed[1]['generation_id']
    assert observed[0]['connection_id']!=observed[1]['connection_id']
    for m in observed:
        assert m['target']==c.draft['target']
        assert m['release']==c.config['release']
        assert m['scheduling']==c.draft['scheduling']
        assert m['scheduling']['quantum']==16384 and m['scheduling']['duty_percent']==75
        assert m['resident_states']==m['active_limit']==4
        assert all(h['finalization']['additional_host_reserve_bytes']==8*1024**3 for h in m['hosts'])
        assert m['hosts'][0]['source_root']==c.config['source_root']
        assert c.op.policy_sha256(m) == c.config['policy_sha256']
        if runtime_policy == 'explicit':
            assert m['performance'] == c.draft['performance']
            assert [h['rdma'] for h in m['hosts']] == [h['rdma'] for h in c.draft['hosts']]
            _, env, frontend = deploy.runtime_commands(m, m['hosts'][0], Path('/owned'))
            assert env['MIRAGE_V41_RESIDENT_DEVICE_COPY'] == env['MIRAGE_V41_SHARED_SPLIT'] == env['MIRAGE_V41_LOOKAHEAD'] == '1'
            assert frontend['MIRAGE_CURSOR_QUANTUM'] == '32768'
            assert frontend['MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM'] == '8192'
    assert s.config()==selected
    assert guard.get(c.config['rollback_config']['path'])=={'operator':'old.py'}
    assert (c.base/'first-model-smoke-current.json').is_file()


def test_legacy_validated_state_does_not_gain_native_start_immunity(rig):
    supervisor_module.status_of.return_value=('validated',rig.clock[0])
    for _ in range(3):rig.tick()
    assert rig.status()['state']=='cooling'
    supervisor_module.stop.assert_called_once()


@pytest.mark.parametrize('fault',['source_revision','overlay_sha256','kernel_id','layout_sha256','build_id','composition_sha256'])
def test_resealed_recipe_target_fails_before_preparation(operator_case,monkeypatch,fault):
    c=operator_case;bad=copy.deepcopy(c.config);draft=copy.deepcopy(c.draft)
    draft['target'][fault]='f'*64
    bad['recipe']=pin(c.base/'bad-recipe.json',draft)
    desc=pin(c.base/'operator.json',bad);prepare=Mock()
    monkeypatch.setattr(deploy,'prepare_generation',prepare)
    monkeypatch.setattr(deploy,'start_generation',Mock(return_value={'ready':True}))
    with pytest.raises(ValueError):c.op.main(Path(desc['path']),desc['sha256'],['start'])
    prepare.assert_not_called()


def test_resealed_local_receipt_cannot_substitute_release_source(operator_case,monkeypatch):
    c=operator_case;bad=copy.deepcopy(c.config);draft=copy.deepcopy(c.draft)
    local=guard.get(draft['hosts'][0]['build_host']['local_receipt']['path'])
    local['identity']['unadmitted_source']='other receipt'
    draft['hosts'][0]['build_host']['local_receipt']=pin(c.base/'other-local.json',local)
    bad['recipe']=pin(c.base/'bad-recipe.json',draft);desc=pin(c.base/'operator.json',bad)
    prepare=Mock();monkeypatch.setattr(deploy,'prepare_generation',prepare)
    monkeypatch.setattr(deploy,'start_generation',Mock(return_value={'ready':True}))
    with pytest.raises(ValueError):c.op.main(Path(desc['path']),desc['sha256'],['start'])
    prepare.assert_not_called()


@pytest.mark.parametrize('command',['status','stop'])
def test_operator_status_and_stop_reuse_only_admitted_current_state(operator_case,monkeypatch,capsys,command):
    c=operator_case;_,state,_=install_current(c);desc=pin(c.base/'operator.json',c.config)
    status=Mock(return_value={'state':'ready','ready':True})
    stop=Mock(return_value={'state':'stopped','confirmed_stopped':True})
    monkeypatch.setattr(deploy,'generation_status',status);monkeypatch.setattr(deploy,'stop_generation',stop)
    assert c.op.main(Path(desc['path']),desc['sha256'],[command])==0
    if command=='status':status.assert_called_once_with(state);stop.assert_not_called()
    else:stop.assert_called_once_with(state,'operator_stop');status.assert_not_called()


def test_validated_native_progress_can_become_ready_or_expire(rig,monkeypatch):
    s=supervisor_module;s.status_of.return_value=('validated',rig.clock[0])
    live=Mock(return_value=True);monkeypatch.setattr(s,'native_starting',live)
    for _ in range(3):rig.tick()
    assert rig.status()['state']=='starting'
    s.stop.assert_not_called()
    s.healthy.return_value=True;rig.tick()
    assert rig.status()['state']=='healthy'
    s.healthy.return_value=False;live.return_value=False
    for _ in range(3):rig.tick()
    assert rig.status()['state']=='cooling'
    s.stop.assert_called_once()


def test_supervisor_rejects_valid_filename_with_other_source_tag(operator_case,monkeypatch):
    c=operator_case;s,selected=install_case(c,monkeypatch)
    original=c.base/selected['operator'];renamed=c.base/'llc2-fedcba654321-operator.py'
    renamed.write_bytes(original.read_bytes())
    renamed.with_suffix('.json').write_bytes(original.with_suffix('.json').read_bytes())
    selected['operator']=renamed.name
    monkeypatch.setenv('PYTHONPATH',s.source_env(renamed.name)['PYTHONPATH'])
    pin(s.HOME/'config.json',selected)
    with pytest.raises(ValueError,match='source|identity'):s.config()


@pytest.mark.parametrize('fault',['active','unknown','second-probe'])
def test_native_recovery_waits_for_idle_gpus_without_killing_unrelated_jobs(rig,operator_case,monkeypatch,fault):
    c=operator_case;s,selected=install_case(c,monkeypatch)
    monkeypatch.setattr(s,'config',_REAL_CONFIG)
    idle=Mock(return_value=True)
    monkeypatch.setattr(s,'native_gpus_idle',idle,raising=False)
    if fault in ('active','unknown'):idle.return_value=False
    else:idle.side_effect=[True,True,False]
    for _ in range(3):rig.tick()
    if fault=='second-probe':rig.tick(60)
    assert rig.status()['state']=='waiting-for-gpu-idle'
    assert rig.supervisor.cool_since is None
    s.start.assert_not_called();s.stop.assert_not_called()


@pytest.mark.parametrize('output,rc,expected',[('',0,True),('1234\n',0,False),('',1,False),('N/A\n',0,False)])
def test_native_gpu_probe_uses_both_configured_hosts(operator_case,monkeypatch,output,rc,expected):
    c=operator_case;s,selected=install_case(c,monkeypatch)
    calls=[]
    def run(argv,**kw):calls.append(argv);return SimpleNamespace(stdout=output,returncode=rc)
    monkeypatch.setattr(s.subprocess,'run',run)
    assert s.native_gpus_idle(selected['operator']) is expected
    assert calls
    assert all(argv[0]=='nvidia-smi' and '--query-compute-apps=pid' in argv for argv in calls)
    if expected:assert len(calls)==2


@pytest.mark.parametrize('fault',['missing-pythonpath','wrong-pythonpath','missing-no-bytecode','wrong-import'])
def test_native_installed_supervisor_requires_pinned_environment_and_runtime_source(operator_case,monkeypatch,fault):
    c=operator_case;s,_=install_case(c,monkeypatch)
    if fault=='missing-pythonpath':monkeypatch.delenv('PYTHONPATH')
    if fault=='wrong-pythonpath':monkeypatch.setenv('PYTHONPATH','/other/src:/other')
    if fault=='missing-no-bytecode':monkeypatch.delenv('PYTHONDONTWRITEBYTECODE')
    if fault=='wrong-import':monkeypatch.setattr(c.op,'runtime_source_roots',lambda:{c.base/'wrong'})
    with pytest.raises(ValueError,match='environment|source'):s.config()
    assert not list(Path(c.config['source_root']).rglob('__pycache__'))


def test_operator_rejects_wrong_imported_runtime_before_mutation(operator_case,monkeypatch):
    c=operator_case;desc=pin(c.base/'operator.json',c.config)
    monkeypatch.setattr(c.op,'runtime_source_roots',lambda:{c.base/'wrong'})
    prepare=Mock();monkeypatch.setattr(deploy,'prepare_generation',prepare)
    with pytest.raises(ValueError,match='source'):c.op.main(Path(desc['path']),desc['sha256'],['start'])
    prepare.assert_not_called()


def test_native_gpu_probe_timeout_is_unknown(operator_case,monkeypatch):
    import subprocess
    c=operator_case;s,selected=install_case(c,monkeypatch)
    monkeypatch.setattr(s.subprocess,'run',Mock(side_effect=subprocess.TimeoutExpired('probe',15)))
    assert s.native_gpus_idle(selected['operator']) is False


def test_native_gpu_probe_uses_admitted_ssh_destination_and_known_hosts(operator_case,monkeypatch):
    c=operator_case;draft=copy.deepcopy(c.draft)
    draft['hosts'][1]['transport']={'kind':'ssh','destination':'worker@192.0.2.4','known_hosts':str(c.base/'native-known-hosts')}
    c.config['recipe']=pin(c.base/'recipe-ssh.json',draft)
    s,selected=install_case(c,monkeypatch);calls=[]
    monkeypatch.setattr(s.subprocess,'run',lambda argv,**kw:calls.append(argv) or SimpleNamespace(returncode=0,stdout=''))
    assert s.native_gpus_idle(selected['operator']) is True
    assert calls[0][0]=='nvidia-smi' and calls[1][0]=='ssh'
    assert calls[1][-2]=='worker@192.0.2.4'
    assert f'UserKnownHostsFile={c.base}/native-known-hosts' in calls[1]


def test_generated_script_disables_bytecode_before_import(operator_case):
    from runtime.experiments.deepseek_v41.nvfp4.ops.make_native_operator import write_native_operator
    c=operator_case;result=write_native_operator(c.config,c.base/'no-bytecode')
    script=Path(result['operator']['path']).read_text()
    assert script.index('sys.dont_write_bytecode = True') < script.index('from runtime.')
    assert not list(Path(c.config['source_root']).rglob('__pycache__'))


@pytest.mark.parametrize('fault',['missing','false','integer','copy','source-pin','inventory-pin'])
def test_operator_requires_recovery_ready_same_path_evidence(operator_case,monkeypatch,fault):
    c=operator_case;draft=copy.deepcopy(c.draft)
    f=draft['hosts'][1]['finalization']
    if fault=='missing':f.pop('reuse_same_path')
    if fault=='false':f['reuse_same_path']=False
    if fault=='integer':f['reuse_same_path']=1
    if fault=='copy':f['source_stage']=str(c.base/'incoming')
    if fault=='source-pin':f['source_verification']['sha256']='f'*64
    if fault=='inventory-pin':f['package']['inventory']['sha256']='f'*64
    bad=copy.deepcopy(c.config);bad['recipe']=pin(c.base/'unrestartable-recipe.json',draft)
    desc=pin(c.base/'operator.json',bad)
    prepare=Mock();monkeypatch.setattr(deploy,'prepare_generation',prepare)
    monkeypatch.setattr(deploy,'start_generation',Mock(return_value={'ready':True}))
    with pytest.raises(ValueError):c.op.main(Path(desc['path']),desc['sha256'],['start'])
    prepare.assert_not_called()


def inert_export(tmp_path):
    root=tmp_path/'inert-export';root.mkdir()
    for name in ('runtime','runtime/experiments','runtime/experiments/deepseek_v41','runtime/experiments/deepseek_v41/nvfp4'):
        path=root/name;path.mkdir(exist_ok=True);(path/'__init__.py').write_text('')
    package=root/'runtime/experiments/deepseek_v41/nvfp4'
    (package/'helper.py').write_text('VALUE = 7\n')
    from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle
    (package/'native_lifecycle.py').write_bytes(Path(native_lifecycle.__file__).read_bytes())
    (package/'deploy.py').write_text('''import json,sys,os
from pathlib import Path
sys.pycache_prefix = None
from .helper import VALUE
result = {'dont_write_bytecode':sys.dont_write_bytecode,'value':VALUE,
          'bytecode_environment':os.environ.get('PYTHONDONTWRITEBYTECODE'),
          'bytecode_flag':sys.flags.dont_write_bytecode}
if 'controller' in sys.argv:
    Path(sys.argv[-1],'child.json').write_text(json.dumps(result))
else:
    print(json.dumps(result))
''')
    return root


@pytest.mark.parametrize('native',[False,True])
def test_linux_adapter_source_actual_child_preserves_native_no_bytecode_only(tmp_path,monkeypatch,native):
    import sys
    source=inert_export(tmp_path);monkeypatch.chdir(tmp_path)
    before={p.relative_to(source) for p in source.rglob('*') if p.is_file()}
    host={'transport':{'kind':'local'},'source_root':str(source),'python':sys.executable,'state_root':str(tmp_path/'owners')}
    # The local environment builder must deliberately carry the opt-in; parent
    # flags do not grant authority to change legacy subprocess defaults.
    result=deploy.LinuxAdapter().source(host,'observe',{},**({'native':True} if native else {}))
    assert result=={'dont_write_bytecode':native,'value':7,
                    'bytecode_environment':'1' if native else None,'bytecode_flag':int(native)}
    after={p.relative_to(source) for p in source.rglob('*') if p.is_file()}
    if native:assert after==before
    else:assert after>before  # inert helper forced the interpreter's local cache path


@pytest.mark.parametrize('native',[False,True])
def test_linux_adapter_controller_actual_child_preserves_native_no_bytecode_only(tmp_path,monkeypatch,native):
    import sys
    source=inert_export(tmp_path);monkeypatch.chdir(tmp_path)
    state=tmp_path/'state';state.mkdir()
    guard.put(state/'manifest.json',{'target':{'architecture_profile':NATIVE_1017_PROFILE if native else 'old'}})
    before={p.relative_to(source) for p in source.rglob('*') if p.is_file()}
    monkeypatch.setattr(sys,'path',[str(source/'src'),str(source)])
    fake_guard=SimpleNamespace(get=guard.get,put=guard.put,process_identity=lambda pid:{'pid':pid,'fake':'owned'})
    monkeypatch.setattr(deploy,'guard',fake_guard)
    child=deploy.LinuxAdapter().spawn_controller(state)
    assert child.wait(timeout=10)==0
    result=json.loads((state/'child.json').read_text())
    assert result=={'dont_write_bytecode':native,'value':7,
                    'bytecode_environment':'1' if native else None,'bytecode_flag':int(native)}
    after={p.relative_to(source) for p in source.rglob('*') if p.is_file()}
    if native:assert after==before
    else:assert after>before


from test_deepseek_v41_native_release import (
    native_published, native_retained_metadata, native_plans, literal_files,
    native_metadata, september_metadata, native_composition_pair, native_inputs_context,
    destination_config, MEMORY,
)


@pytest.mark.parametrize('mutation',[None,'resealed','inode'])
def test_actual_prepare_reuses_finalized_native_destinations_twice_after_incoming_removal(native_published,tmp_path,monkeypatch,mutation):
    """Real prepare/finalize/package checks; fake transport, no runtime or GPU."""
    import shutil
    from mirage import rule_h
    from runtime.experiments.deepseek_v41.nvfp4 import prepare
    from test_deepseek_v41_native_deploy import native_joined_generation
    incoming,lock,_,common,_=native_published
    configs=[];acceptances=[]
    for rank in (0,1):
        config=destination_config(native_published,tmp_path,rank)
        monkeypatch.setattr(rule_h,'read_mem_total',lambda rank=rank:MEMORY[rank])
        acceptance=deploy.finalize_rank(config)  # separate initial copying API
        retained=tmp_path/f'approved{rank}.json'
        retained.write_bytes((Path(config['stage'])/'destination-completion.json').read_bytes())
        config.update(source_stage=config['stage'],reuse_same_path=True,approved_acceptance=deploy.descriptor(retained))
        config['package']=dict(config['package'],root=str(Path(config['stage'])/'model'))
        configs.append(config);acceptances.append(acceptance)
    # Neither source-verification nor package inventory may depend on disposable
    # incoming package trees once the finalized operator is approved.
    shutil.rmtree(incoming)
    assert all(Path(c['source_verification']['path']).is_file() and
               Path(c['package']['inventory']['path']).is_file() for c in configs)
    work=tmp_path/'joined';work.mkdir()
    m,fake,release=native_joined_generation(work,monkeypatch,lock)
    release['identity']['common']=common
    release['identity']['packages']=[c['expected_package'] for c in configs]
    release['build_id']=build.canonical_digest(release['identity'],'mirage.v41.native.ordered-pair-release.v1')
    m['release']=pin(work/'release.json',release)
    m['target']['release_build_id']=release['build_id']
    m['kind']=deploy.NATIVE_DRAFT
    for key in ('generation_sha256','generation_id','connection_id'):m.pop(key)
    calls=[]
    for rank,host in enumerate(m['hosts']):
        host.update(stage=configs[rank]['stage'],finalization=configs[rank],acceptance=acceptances[rank],guard_sha256='d'*64)
        m['target']['package_sha256'][rank]=acceptances[rank]['documents']['model/model.index.json']['sha256']
        m['target']['activation_sha256'][rank]=acceptances[rank]['documents']['activation.json']['sha256']
    def actual_prepare(host,config,*,native):
        assert native is True and config['reuse_same_path'] is True
        monkeypatch.setattr(rule_h,'read_mem_total',lambda:MEMORY[host['rank']])
        acceptance=deploy.finalize_rank(config)
        assert acceptance.pop('reuse_same_path') is True
        assert acceptance==acceptances[host['rank']]
        calls.append(host['rank'])
        return dict(acceptance=acceptance,**{k:host[k] for k in
            ('boot_id','guard_program','guard_sha256','seccomp_policy')})
    fake.prepare=actual_prepare
    # Model/build host observation is a different authority tested by the native
    # deployment suite. This regression owns the real preparation/finalization
    # boundary and pure sealed manifest validation, never a prepare stub.
    monkeypatch.setattr(deploy,'validate_generation',lambda manifest:deploy._shape(manifest) or {'valid':True})
    monkeypatch.setattr(prepare,'_publish_immutable',lambda *a,**kw:pytest.fail('restart must never publish a model destination'))
    monkeypatch.setattr(deploy,'_package_observation',lambda *a,**kw:pytest.fail('recovery must not rehash payloads'))
    if mutation:
        from mirage.adapters.deepseek_v41_native_overlay import write_composition_receipt
        root=Path(configs[0]['stage'])
        if mutation=='inode':
            from mirage.model_binding import bind_model_package
            payload=root/'model/resident/resident.pack'
            changed=payload.with_suffix('.replacement');changed.write_bytes(payload.read_bytes());changed.replace(payload)
            (root/'binding.json').unlink()
            bind_model_package(root/'model',root/'binding.json',expected_model_index_sha256=acceptances[0]['package']['package_sha256'])
        else:
            binding=root/'binding.json';binding.write_bytes(b'\n'+binding.read_bytes())
        profile=prepare.prepare_composition_profile(root,composition=lock,rank=0,
            resident_states=4,mem_total_bytes=MEMORY[0],additional_host_reserve_bytes=8*1024**3,scheduling=m['scheduling'])
        guard.put(root/'runtime-profile.json',profile)
        (root/'composition-receipt.json').unlink();write_composition_receipt(root,rank=0,composition=lock)
        start=Mock();monkeypatch.setattr(deploy,'start_generation',start)
        with pytest.raises(ValueError):
            manifest=deploy.prepare_generation(m,tmp_path/'failed-preparation',tmp_path/'failed-generation.json')
            deploy.start_generation(manifest,tmp_path/'must-not-start')
        start.assert_not_called()
        assert not (tmp_path/'failed-generation.json').exists()
        return
    payloads={Path(c['stage'])/'model'/row['path'] for c in configs
              for row in guard.get(c['package']['inventory']['path'])['files']
              if not row['path'].endswith('.json')}
    original_open=Path.open
    def metadata_only(path,*args,**kwargs):
        assert path not in payloads, 'recovery must not read model payload bytes'
        return original_open(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',metadata_only)
    generations=[deploy.prepare_generation(m,tmp_path/f'preparation{i}',tmp_path/f'generation{i}.json') for i in (0,1)]
    assert calls==[0,1,0,1]
    assert generations[0]['generation_id']!=generations[1]['generation_id']
    assert generations[0]['connection_id']!=generations[1]['connection_id']
    assert generations[0]['target']==generations[1]['target']
    assert generations[0]['scheduling']==generations[1]['scheduling']


@pytest.mark.parametrize('native',[False,True])
def test_native_no_bytecode_opt_in_follows_generation_selection_for_all_source_operations(monkeypatch,native):
    adapter=deploy.LinuxAdapter();calls=[]
    monkeypatch.setattr(adapter,'source',lambda *a,**kw:calls.append((a,kw)))
    monkeypatch.setattr(deploy,'_release',lambda manifest:{'release':'pinned'})
    manifest={'target':{'architecture_profile':NATIVE_1017_PROFILE if native else 'old'},
              'bounds':{'request_seconds':5}}
    host={}
    adapter.observe(host,manifest,{})
    adapter.initialize(host,manifest,'controller',b'secret')
    adapter.request(host,manifest)
    adapter.health(host,manifest)
    adapter.prepare(host,{},**({'native':True} if native else {}))
    assert [a[1] for a,_ in calls]==['observe','initialize','request','health','prepare']
    for _,kw in calls:
        if native:assert kw['native'] is True
        else:assert 'native' not in kw


@pytest.mark.parametrize('owned',[False,True])
def test_native_supervisor_expiry_closes_attempt_before_retry(operator_case,monkeypatch,owned):
    from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle as life
    import subprocess
    c=operator_case;s,selected=install_case(c,monkeypatch)
    events=[]
    def expired(argv,**kw):
        attempt=guard.get(life.attempt_path(c.config))
        assert kw['seconds']==life.budgets(c.draft)['start_seconds']
        assert kw['grace']==150
        if owned:
            state=Path(attempt['state']);state.mkdir(parents=True)
            guard.put(state/'ownership.json',{'owned':True})
        events.append('operator-reaped')
        raise subprocess.TimeoutExpired(argv,kw['seconds'])
    def stop(state,reason):
        assert events[-1]=='operator-reaped'
        events.append('controller-closed')
        return {'confirmed_stopped':True}
    monkeypatch.setattr(life,'run_owned',expired)
    monkeypatch.setattr(deploy,'stop_generation',stop)
    state,outcome=s.start(selected['operator'])
    assert outcome=='start-failed'
    assert guard.get(life.attempt_path(c.config))['closed'] is True
    assert events==(['operator-reaped','controller-closed'] if owned else ['operator-reaped'])
    assert life.begin(c.config)['state']!=state


def test_prepare_cannot_replace_approved_acceptance(operator_case,tmp_path,monkeypatch):
    c=operator_case
    def replacement(host,config,**kw):
        a=copy.deepcopy(host['acceptance']);a['rank']=bool(a['rank'])
        return {'acceptance':a}
    c.fake.prepare=replacement
    with pytest.raises(ValueError,match='replaced approved'):
        deploy.prepare_generation(c.draft,tmp_path/'prep',tmp_path/'generation.json')


@pytest.mark.parametrize('fault',['missing','changed-bytes','host-replacement','rank','mem-total','package','target'])
def test_operator_rejects_unapproved_acceptance_before_preparation(operator_case,monkeypatch,fault):
    c=operator_case;draft=copy.deepcopy(c.draft);host=draft['hosts'][0]
    if fault=='missing':host['finalization'].pop('approved_acceptance')
    if fault=='changed-bytes':Path(host['finalization']['approved_acceptance']['path']).write_text('{}')
    if fault=='host-replacement':host['acceptance']['rank']=False
    if fault in ('rank','mem-total','package'):
        a=copy.deepcopy(host['acceptance'])
        if fault=='rank':a['rank']=False
        if fault=='mem-total':a['mem_total_bytes']+=4096
        if fault=='package':a['package']={'unapproved':True}
        host['acceptance']=a
        host['finalization']['approved_acceptance']=pin(c.base/'altered-approval.json',a)
    if fault=='target':draft['target']['activation_sha256'][0]='f'*64
    config=copy.deepcopy(c.config);config['recipe']=pin(c.base/'altered-recipe.json',draft)
    desc=pin(c.base/'operator.json',config)
    prepare=Mock();start=Mock()
    monkeypatch.setattr(deploy,'prepare_generation',prepare);monkeypatch.setattr(deploy,'start_generation',start)
    with pytest.raises(ValueError):c.op.main(Path(desc['path']),desc['sha256'],['start'])
    prepare.assert_not_called();start.assert_not_called()


def test_native_unreaped_operator_group_blocks_retry_until_absent(operator_case,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle as life
    c=operator_case;s,selected=install_case(c,monkeypatch)
    calls=[]
    def unclosed(*a,**kw):
        calls.append('spawned')
        raise life.ClosureUnconfirmed(123456)
    monkeypatch.setattr(life,'run_owned',unclosed)
    monkeypatch.setattr(life.os,'killpg',lambda *a:None)
    state,outcome=s.start(selected['operator'])
    assert outcome=='closure-unconfirmed'
    with pytest.raises(ValueError,match='closure'):s.start(selected['operator'])
    assert calls==['spawned']
    def absent(*a):raise ProcessLookupError()
    monkeypatch.setattr(life.os,'killpg',absent)
    attempt=guard.get(life.attempt_path(c.config))
    assert life.reconcile(c.config,attempt,deploy.ADAPTER) is True
    assert life.begin(c.config)['state']!=state


def test_native_preparation_alarm_cancels_before_controller(operator_case,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle as life
    import time
    c=operator_case;desc=pin(c.base/'operator.json',c.config)
    monkeypatch.setattr(life,'budgets',lambda draft:{'metadata_seconds':300,'preparation_seconds':.05,'start_seconds':1})
    monkeypatch.setattr(deploy,'prepare_generation',lambda *a:time.sleep(10))
    start=Mock();monkeypatch.setattr(deploy,'start_generation',start)
    with pytest.raises(InterruptedError):c.op.main(Path(desc['path']),desc['sha256'],['start'])
    start.assert_not_called()
    old=guard.get(life.attempt_path(c.config))
    assert old['closed'] is True
    assert life.begin(c.config)['id'] != old['id']
