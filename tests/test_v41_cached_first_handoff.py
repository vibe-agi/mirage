"""CPU-only handoff failures: no SSH, GPU, model request, or service signal."""
import copy
import contextlib
import io
import errno
import subprocess
import importlib.util
import json
import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location('handoff', Path(__file__).resolve().parents[1] / 'runtime/experiments/deepseek_v41/cached_first/handoff.py')
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def sample():
    return dict(boot_id='boot', temperature_c=40, mem_available=100*2**30,
                links={'a':'1','b':'1'}, monotonic=1.0, thermal={
                    'hw_thermal_slowdown':'Not Active','sw_thermal_slowdown':'Not Active',
                    'hw_thermal_counter':'0 us','sw_thermal_counter':'0 us'})


def health():
    return dict(status='ok', backend_failure=None, max_positions=1048576,
                output_window_policy='reserve_full_budget', side_window_policy='none',
                side_window=None, rollback='exact', fork=True,
                resident=dict(namespace=m.CASE, capacity=1048576, slot_count=4,
                              quantum=4096, prefill_duty_percent=50, active=0,queued=0,cancelling=0),
                slots=[{'capacity':1048576} for _ in range(4)])


def row(rank):
    return dict(rank=rank, container_id='c'+str(rank), boot_id='boot', image='image',
                identity_sha256='identity', config_sha256='config', capture_sha256='capture', running=True,
                native={'pid':10+rank,'ticks':'123','sha256':'native'}, sample=sample(),
                frontend={'pid':20,'ticks':'456','sha256':m.FRONTEND,'boot_id':'boot'} if rank==0 else None,
                frontend_alive=rank==0, health_http=200,health=health(), files={})


class FakeMonitor:
    def __init__(self):
        self.identity={'pid':1,'ticks':'1','boot_id':'local','source_sha256':'source'}
        self.state='S'; self.signals=[]; self.progress=True
    def check(self, expected=None, paused=None):
        if expected is not None: m.require(expected==self.identity,'guard identity changed')
        if paused is not None: m.require((self.state=='T')==paused,'guard pause state')
        return copy.deepcopy(self.identity)
    def send(self, expected, sig):
        self.check(expected)
        self.signals.append(sig)
        self.state='T' if sig==signal.SIGSTOP else 'S'
    def quiescent(self, expected, paused=None):
        self.check(expected,paused)
        return {'elf_machine':183,'syscall':72,'single_task':True,'no_children':True,'serving':True}
    def suspend(self, expected, already_paused=False):
        if not already_paused:self.send(expected,signal.SIGSTOP)
        return {'after':self.quiescent(expected,paused=True)}
    def cursor(self, rows=None): return 10
    def advanced(self, cursor): return self.progress


class FakeExternal:
    def __init__(self):
        self.rows={i:row(i) for i in (0,1)}; self.calls=[]; self.fail_rank=None; self.ready_fail=None
    def call(self, rank, action):
        self.calls.append((rank,action))
        if action=='ready' and rank==self.ready_fail: raise RuntimeError('test rank running')
        if action=='restore':
            if rank==self.fail_rank: raise RuntimeError('lost SSH reply')
            self.rows[rank]['running']=True
            if rank==0:
                self.rows[rank]['frontend_alive']=True
                self.rows[rank]['frontend']['pid']=21
                self.rows[rank]['frontend']['ticks']='457'
        return copy.deepcopy(self.rows[rank])


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.monitor=FakeMonitor(); self.ext=FakeExternal()
        self.h=m.Handoff(self.root,self.ext,self.monitor,sleep=lambda _:None)
    def capture_pause(self): self.h.capture();self.h.pause()
    def test_capture_private_and_immutable(self):
        self.h.capture()
        self.assertEqual((self.root/'capture.json').stat().st_mode&0o777,0o600)
        self.assertEqual(self.root.stat().st_mode&0o777,0o700)
        with self.assertRaises(FileExistsError):self.h.capture()
    def test_stale_guard_blocks_pause(self):
        self.h.capture(); self.monitor.identity['ticks']='reused'
        with self.assertRaisesRegex(RuntimeError,'guard'): self.h.pause()
        self.assertFalse(self.monitor.signals)
    def test_stale_boot_blocks_pause(self):
        self.h.capture();self.ext.rows[1]['sample']['boot_id']='new'
        with self.assertRaisesRegex(RuntimeError,'boot'):self.h.pause()
        self.assertFalse(self.monitor.signals)
    def test_changing_current_service_blocks_pause(self):
        self.h.capture(); self.ext.rows[0]['frontend']['ticks']='changed'
        with self.assertRaises(RuntimeError):self.h.pause()
    def test_missing_current_service_blocks_capture(self):
        self.ext.rows[0]['frontend_alive']=False
        with self.assertRaises(RuntimeError):self.h.capture()
    def test_active_queued_cancelling_each_block_pause(self):
        self.h.capture()
        for field in ('active','queued','cancelling'):
            with self.subTest(field=field):
                self.ext.rows[0]['health']['resident'][field]=1
                with self.assertRaisesRegex(RuntimeError,'idle'):self.h.pause()
                self.ext.rows[0]['health']['resident'][field]=0
        self.assertFalse(self.monitor.signals)
    def test_pause_confirms_stopped_state(self):
        self.h.capture()
        self.monitor.send=lambda *args:None
        with self.assertRaisesRegex(RuntimeError,'pause'):self.h.pause()
        self.assertFalse((self.root/'pause.json').exists())
    def test_pause_resamples_after_signal(self):
        self.h.capture();original=self.monitor.send
        def send(*args):
            original(*args);self.ext.rows[0]['health']['resident']['active']=1
        self.monitor.send=send
        with self.assertRaisesRegex(RuntimeError,'idle'):self.h.pause()
        self.assertEqual(self.monitor.state,'T')
        self.assertTrue((self.root/'pause.json').exists())
    def test_pause_retry_does_not_signal_twice(self):
        self.capture_pause();self.h.pause()
        self.assertEqual(self.monitor.signals,[signal.SIGSTOP])
    def test_failed_boundary_intent_retries_without_pause_authority(self):
        self.h.capture();original=self.monitor.suspend
        self.monitor.suspend=lambda *args,**kwargs: (_ for _ in ()).throw(RuntimeError('boundary unavailable'))
        with self.assertRaisesRegex(RuntimeError,'boundary'):self.h.pause()
        self.assertTrue((self.root/'pause-intent.json').exists())
        self.assertFalse((self.root/'pause.json').exists())
        self.monitor.suspend=original;self.h.pause()
        self.assertIn('boundary',m.read(self.root/'pause.json'))
    def test_partial_pause_intent_recovered_only_with_current_boundary(self):
        self.h.capture()
        m.save(self.root/'pause-intent.json',{'capture_sha256':m.digest(self.root/'capture.json'),'guard':self.monitor.identity,'paused':True})
        self.monitor.state='T';self.h.pause()
        self.assertFalse(self.monitor.signals)
        self.assertIn('boundary',m.read(self.root/'pause.json'))
    def test_restore_requires_paused_controller(self):
        self.h.capture()
        with self.assertRaises(Exception):self.h.restore()
        self.assertNotIn((1,'restore'),self.ext.calls)
    def test_all_test_ranks_checked_before_any_restore(self):
        self.capture_pause();self.ext.ready_fail=0
        with self.assertRaisesRegex(RuntimeError,'test rank running'):self.h.restore()
        self.assertFalse(any(action=='restore' for _,action in self.ext.calls))
    def test_partial_restore_retry_is_safe(self):
        self.capture_pause();self.ext.fail_rank=0
        with self.assertRaisesRegex(RuntimeError,'SSH'):self.h.restore()
        self.assertFalse((self.root/'restored.json').exists())
        self.ext.fail_rank=None;self.h.restore();self.h.resume()
        self.assertEqual(self.monitor.state,'S')
    def test_restore_failed_health_and_new_thermal_block_resume(self):
        self.capture_pause()
        self.ext.rows[0]['health']['max_positions']=32768
        with self.assertRaises(RuntimeError):self.h.restore()
        self.ext.rows[0]['health']=health();self.h.restore()
        self.ext.rows[1]['sample']['thermal']['hw_thermal_counter']='1 us'
        with self.assertRaisesRegex(RuntimeError,'thermal'):self.h.resume()
        self.assertEqual(self.monitor.state,'T')
    def test_resume_requires_receipts_and_actual_identity(self):
        self.capture_pause()
        with self.assertRaises(Exception):self.h.resume()
        self.h.restore();self.ext.rows[0]['frontend']['ticks']='different'
        with self.assertRaises(RuntimeError):self.h.resume()
        self.assertEqual(self.monitor.state,'T')
    def test_resume_requires_fresh_monitor_sample(self):
        self.capture_pause();self.h.restore();self.monitor.progress=False
        with self.assertRaisesRegex(RuntimeError,'telemetry'):self.h.resume()
        self.assertEqual(self.monitor.state,'T')
    def test_tampered_capture_blocks_action(self):
        self.capture_pause();(self.root/'capture.json').write_text('{}')
        with self.assertRaises(RuntimeError):self.h.restore()


class RemoteTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.br=self.root/'br';self.br.mkdir()
        self.remote=m.Remote(self.root,0,business_root=self.br)
        self.remote.boot=lambda:'boot'
        self.epochs={case:{'deployment':'d','connection':'c'} for case in m.CASES}
        (self.root/'gate-epochs.json').write_text(json.dumps(self.epochs))
        self.remote.running_ids=lambda:[]
        self.remote.inspect=lambda name, absent=False:None
    def test_exact_case_set_required(self):
        self.epochs['unknown']={};(self.root/'gate-epochs.json').write_text(json.dumps(self.epochs))
        with self.assertRaises(RuntimeError):self.remote.tests_stopped('baseline')
    def test_absent_cases_are_safe(self):self.remote.tests_stopped('baseline')
    def test_unknown_running_container_blocks(self):
        self.remote.running_ids=lambda:['unknown']
        with self.assertRaisesRegex(RuntimeError,'unknown'):self.remote.tests_stopped('baseline')
    def test_live_case_blocks(self):
        work=self.root/('gate-'+m.CASES[0]);work.mkdir()
        identity={'id':'test','boot_id':'boot','rank':0,'case':m.CASES[0],'image':m.IMAGE}
        (work/'identity.json').write_text(json.dumps(identity))
        self.remote.inspect=lambda *args,**kwargs:{'Id':'test','Image':m.IMAGE,'Name':'/mirage-http-'+m.CASES[0]+'-r0', 'State':{'Running':True},'Config':{'Labels':{'mirage.qual':m.TEST_LABEL},'Cmd':['d','c']}}
        with self.assertRaisesRegex(RuntimeError,'running'):self.remote.tests_stopped('baseline')
    def test_missing_identity_and_intent_blocks(self):
        (self.root/('gate-'+m.CASES[0])).mkdir()
        with self.assertRaisesRegex(RuntimeError,'ownership'):self.remote.tests_stopped('baseline')
    def test_missing_identity_for_retained_test_blocks(self):
        work=self.root/('gate-'+m.CASES[0]);work.mkdir()
        identity={'id':'test','boot_id':'boot','rank':0,'case':m.CASES[0],'image':m.IMAGE}
        (work/'identity.json').write_text(json.dumps(identity))
        with self.assertRaisesRegex(RuntimeError,'missing'):self.remote.tests_stopped('baseline')
    def test_private_write_and_atomic_replace_preserve_old(self):
        path=self.root/'live.json';old={'pid':1};new={'pid':2}
        m.save(path,old);m.save(self.root/'old.json',old);m.atomic_save(path,new)
        self.assertEqual(json.loads(path.read_text()),new)
        self.assertEqual(json.loads((self.root/'old.json').read_text()),old)
        self.assertEqual(path.stat().st_mode&0o777,0o600)
    def test_pid_source_and_boot_revalidated_before_signal(self):
        monitor=m.Monitor(self.root)
        with mock.patch.object(monitor,'check',side_effect=RuntimeError('source changed')), mock.patch.object(m.os,'pidfd_open') as op, mock.patch.object(m.signal,'pidfd_send_signal') as send:
            with self.assertRaisesRegex(RuntimeError,'source'):monitor.send({},signal.SIGSTOP)
            send.assert_not_called()
    def test_import_has_no_process_effects(self):
        with mock.patch('subprocess.run',side_effect=AssertionError('effect')), mock.patch('os.kill',side_effect=AssertionError('signal')):
            SPEC.loader.exec_module(m)


class DockerAbsenceTests(unittest.TestCase):
    name = 'mirage-http-http4-cached-a1-r0'

    def inspect_result(self, stderr, stdout='[]\n', returncode=1, absent=True):
        run = mock.Mock(return_value=subprocess.CompletedProcess([],returncode,stdout,stderr))
        remote = m.Remote('/unused',0,run=run)
        result = remote.inspect(self.name,absent=absent)
        run.assert_called_once_with(['docker','inspect',self.name],capture_output=True,text=True,timeout=5)
        return result

    def test_exact_observed_and_legacy_missing_object_errors(self):
        for prefix in ('error: no such object: ','Error: No such object: ','No such object: '):
            for stdout in ('','[]\n'):
                with self.subTest(prefix=prefix,stdout=stdout):
                    self.assertIsNone(self.inspect_result(prefix+self.name+'\n',stdout))

    def test_other_names_and_unknown_or_mixed_errors_fail_closed(self):
        for error in ('', 'permission denied', 'Cannot connect to the Docker daemon',
                      'error: no such object: other-object',
                      'error: no such object: '+self.name+'-other',
                      'Error: No such object: '+self.name+'-other',
                      'error: no such object: '+self.name.upper(),
                      'error: no such object: '+self.name+'\npermission denied',
                      'permission denied: No such object: '+self.name):
            with self.subTest(error=error), self.assertRaisesRegex(RuntimeError,'container inspect failed'):
                self.inspect_result(error)

    def test_missing_error_cannot_hide_output_or_unexpected_exit(self):
        for stdout,code in (('[{"Id":"other"}]',1),('unknown',1),('[]',2),('[]',-9)):
            with self.subTest(stdout=stdout,code=code), self.assertRaisesRegex(RuntimeError,'container inspect failed'):
                self.inspect_result('error: no such object: '+self.name,stdout,code)

    def test_required_container_still_rejects_absence(self):
        with self.assertRaisesRegex(RuntimeError,'container inspect failed'):
            self.inspect_result('error: no such object: '+self.name,absent=False)

    def test_success_still_returns_inspected_object(self):
        self.assertEqual(self.inspect_result('', '[{"Id":"retained"}]',0),{'Id':'retained'})

    def test_all_six_uncreated_cases_allow_restore_with_actual_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            m.save(root/'gate-epochs.json',{case:{} for case in m.CASES})
            for rank in (0,1):
                def run(argv,**kwargs):
                    return subprocess.CompletedProcess(argv,1,'[]\n','error: no such object: '+argv[-1]+'\n')
                remote=m.Remote(root,rank,run=run)
                remote.running_ids=lambda:[]
                remote.tests_stopped('retained-baseline')


class RemoteRestoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.br=self.root/'br';self.br.mkdir()
        self.remote=m.Remote(self.root,0,business_root=self.br,sleep=lambda _:None)
        self.remote.cap.mkdir();self.remote.work.mkdir()
        self.current=row(0);self.current['running']=False;self.current['frontend_alive']=False
        self.value={'row':row(0),'files':{},'source_sha256':m.digest(m.__file__)}
        m.save(self.remote.cap/'capture.json',self.value)
        m.save(self.remote.cap/'old-frontend-identity.json',self.current['frontend'])
        m.save(self.remote.work/'frontend-identity.json',self.current['frontend'])
        m.save(self.remote.cap/'frontend-cwd.json',{'cwd':str(self.br)})
        m.save_bytes(self.remote.cap/'frontend-environ',b'SECRET=keep-private\0')
        m.save_bytes(self.remote.cap/'frontend-cmdline',os.fsencode(self.br/'service-target/release/mirage-model-server')+b'\0')
        self.remote.load=lambda:self.value
        self.remote.ready=lambda:copy.deepcopy(self.current)
        self.remote.check=lambda:copy.deepcopy(self.current)
        self.remote.boot=lambda:'boot'
        self.remote.alive=lambda meta:meta['pid']==30
        self.commands=[];self.remote.command=lambda args,timeout=10:self.commands.append(args)
        self.launches=[]
        def launch(args,**kwargs):
            self.launches.append((args,kwargs));self.current['running']=True
            self.current['frontend_alive']=True
            self.current['frontend']={'pid':30,'ticks':'999','sha256':m.FRONTEND,'boot_id':'boot'}
            return mock.Mock(pid=30,poll=lambda:None)
        self.remote.popen=launch
        self.proc=mock.patch.object(m,'proc_identity',return_value={'pid':30,'ticks':'999','sha256':m.FRONTEND,'state':'S'})
        self.proc.start();self.addCleanup(self.proc.stop)
    def test_partial_head_stop_never_launches(self):
        self.current['running']=True
        with self.assertRaisesRegex(RuntimeError,'partial baseline stop'):self.remote.restore()
        self.assertFalse(self.launches)
    def test_restore_launches_captured_env_appends_and_retries_without_duplicate(self):
        (self.remote.work/'frontend.log').write_text('previous evidence\n')
        result=self.remote.restore();self.assertEqual(result['frontend']['pid'],30)
        self.assertEqual(self.launches[0][1]['env'],{'SECRET':'keep-private'})
        self.assertEqual((self.remote.work/'frontend.log').read_text(),'previous evidence\n')
        self.assertEqual(m.read(self.remote.cap/'old-frontend-identity.json')['pid'],20)
        self.assertEqual(m.read(self.remote.work/'frontend-identity.json')['pid'],30)
        self.remote.restore();self.assertEqual(len(self.launches),1)
    def test_unknown_launch_intent_never_relaunches(self):
        m.save(self.remote.cap/'restore-intent.json',{'attempted':True})
        with self.assertRaisesRegex(RuntimeError,'outcome unknown'):self.remote.restore()
        self.assertFalse(self.launches)
    def test_saved_new_identity_recovers_atomic_publication_gap(self):
        meta={'pid':30,'ticks':'999','sha256':m.FRONTEND,'boot_id':'boot'}
        m.save(self.remote.cap/'new-frontend-identity.json',meta)
        def check():
            self.current['frontend_alive']=True;self.current['running']=True;self.current['frontend']=meta
            return copy.deepcopy(self.current)
        self.remote.check=check
        self.remote.restore()
        self.assertFalse(self.launches)
        self.assertEqual(m.read(self.remote.work/'frontend-identity.json'),meta)
    def test_new_thermal_or_hot_restore_never_launches(self):
        self.current['sample']['temperature_c']=70
        with self.assertRaisesRegex(RuntimeError,'cooldown'):self.remote.restore()
        self.assertFalse(self.launches)
    def test_worker_retry_starts_same_container_once(self):
        self.remote.rank=1
        self.remote.restore()
        self.assertEqual(self.commands,[['docker','start','c0']])
        self.current['running']=True;self.remote.restore()
        self.assertEqual(len(self.commands),1)



class GuardIdentityTests(unittest.TestCase):
    def setUp(self):
        self.monitor=m.Monitor(Path('/fixture'))
        self.proc={'pid':1300259,'ticks':'32633515','sha256':'python','state':'S'}
        self.record={'pid':1300259,'startticks':'32633515','source_sha256':m.GUARD_SHA}
        patches=[mock.patch.object(m,'proc_identity',side_effect=lambda _:copy.deepcopy(self.proc)),
                 mock.patch.object(m,'read',return_value=self.record),
                 mock.patch.object(m,'digest',side_effect=lambda p:m.GUARD_SHA if p.name=='run-business-service.py' else m.ACTIVATION_SHA),
                 mock.patch.object(m.Path,'read_bytes',return_value=os.fsencode(m.LOCAL_BUSINESS/'run-business-service.py')+b'\0'),
                 mock.patch.object(m.Path,'read_text',return_value='local-boot'),
                 mock.patch.object(m.os,'pidfd_open',return_value=42),mock.patch.object(m.os,'close')]
        for patch in patches:patch.start();self.addCleanup(patch.stop)
    def test_stale_pid_is_rejected(self):
        self.proc['ticks']='reused'
        with self.assertRaisesRegex(RuntimeError,'PID'):self.monitor.check()
    def test_stale_source_is_rejected(self):
        with mock.patch.object(m,'digest',return_value='edited'):
            with self.assertRaisesRegex(RuntimeError,'source'):self.monitor.check()
    def test_stale_local_boot_is_rejected(self):
        identity=self.monitor.check();identity['boot_id']='previous-boot'
        with self.assertRaisesRegex(RuntimeError,'identity'):self.monitor.check(identity)
    def test_revalidates_after_open_before_signal(self):
        identity=self.monitor.check()
        with mock.patch.object(self.monitor,'check',side_effect=[identity,RuntimeError('guard changed')]), mock.patch.object(m.signal,'pidfd_send_signal') as send:
            with self.assertRaisesRegex(RuntimeError,'changed'):self.monitor.send(identity,signal.SIGSTOP)
            send.assert_not_called()


class CaptureSecrecyTests(unittest.TestCase):
    def test_remote_capture_keeps_raw_container_environment_private(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);remote=m.Remote(root,1,business_root=root/'br')
            remote.work.mkdir(parents=True)
            raw={'id':'c1','boot_id':'boot','native_environment':{'SECRET':'private-value'}}
            m.save(remote.work/'identity.json',raw)
            remote.snapshot=lambda:row(1)
            remote.running_ids=lambda:['c1']
            remote.inspect=lambda _: {'Config':{'Env':['API_KEY=private-value']}}
            remote.boot=lambda:'boot'
            result=remote.capture()
            self.assertNotIn('private-value',json.dumps(result))
            for path in remote.cap.iterdir():self.assertEqual(path.stat().st_mode&0o777,0o600)
            self.assertEqual(remote.cap.stat().st_mode&0o777,0o700)
            self.assertIn('private-value',(remote.cap/'original-container.json').read_text())




class SuspensionBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.monitor=m.Monitor(Path(self.tmp.name),sleep=lambda _:None)
        self.identity={'pid':1};self.state='S';self.signals=[]
        self.good={'elf_class':2,'elf_endian':1,'elf_machine':183,'tasks':['1'],
                   'children':[], 'syscall':[72,0,0,0,0,123,0,456,789],
                   'serving':True,'incident':False,
                   'frame':{'python_sha256':'a2f33a6e006989270f4340528eb61f8f97366e00a5d1b602ac8672ea44fc56ae',
                            'bytecode_sha256':'57f7af970e4669fc8f38ddd071f173078151106bf403fcecacc7019491fa8287',
                            'bytecode_bytes':958,'lasti':428,'single_interpreter':True,'single_thread':True}}
        self.current=copy.deepcopy(self.good)
        def check(expected=None,paused=None):
            if paused is not None:m.require((self.state=='T')==paused,'guard pause state')
            return self.identity
        self.monitor.check=check
        self.monitor.observe_boundary=lambda _:copy.deepcopy(self.current)
        def send(expected,sig):
            self.signals.append(sig);self.state='T' if sig==signal.SIGSTOP else 'S'
        self.monitor.send=send
    def test_stopped_kernel_register_loss_requires_exact_python_frame(self):
        self.state='T';self.current['syscall']=[-1,456,789]
        self.monitor.quiescent(self.identity,paused=True)
        self.current['frame']['lasti']=427
        with self.assertRaises(RuntimeError):self.monitor.quiescent(self.identity,paused=True)
    def test_wrong_python_frame_hash_rejected_even_during_sleep(self):
        self.current['frame']['bytecode_sha256']='wrong'
        with self.assertRaises(RuntimeError):self.monitor.quiescent(self.identity)
    def test_parent_sleep_proof_rejects_child_drain_with_unfinished_executor(self):
        self.current['tasks']=['1','2'];self.current['children']=[]
        with self.assertRaisesRegex(RuntimeError,'quiescent'):self.monitor.quiescent(self.identity)
    def test_unknown_abi_and_non_sleep_syscall_rejected(self):
        for change in ({'elf_machine':62},{'syscall':[-1]}, {'syscall':[72,4,1,0,0,123,0,456,789]}, {'incident':True}):
            with self.subTest(change=change):
                self.current={**self.good,**change}
                with self.assertRaises(RuntimeError):self.monitor.quiescent(self.identity)
    def test_delayed_ssh_and_elapsed_timeout_are_not_suspended(self):
        # Child finished but parent executor still owns timeout deadline: still unsafe.
        observations=[{**self.good,'tasks':['1','2'],'children':['9']},
                      {**self.good,'tasks':['1','2'],'children':[]},self.good]
        self.monitor.observe_boundary=lambda _:copy.deepcopy(observations.pop(0) if len(observations)>1 else observations[0])
        receipt=self.monitor.suspend(self.identity)
        self.assertEqual(self.signals,[signal.SIGSTOP])
        self.assertTrue(receipt['after']['single_task'])
        # A maintenance-length delay has no subprocess deadline/frame left to expire.
        self.monitor.quiescent(self.identity,paused=True)
        self.monitor.send(self.identity,signal.SIGCONT)
        self.assertEqual(self.state,'S')
    def test_post_stop_race_resumes_then_retries_before_authority(self):
        observations=[self.good,{**self.good,'tasks':['1','2'],'children':['9']},self.good,self.good]
        self.monitor.observe_boundary=lambda _:copy.deepcopy(observations.pop(0))
        self.monitor.suspend(self.identity)
        self.assertEqual(self.signals,[signal.SIGSTOP,signal.SIGCONT,signal.SIGSTOP])
    def test_partial_intent_stopped_at_unsafe_boundary_is_continued(self):
        self.state='T'
        observations=[{**self.good,'tasks':['1','2']},self.good,self.good]
        self.monitor.observe_boundary=lambda _:copy.deepcopy(observations.pop(0))
        self.monitor.suspend(self.identity,already_paused=True)
        self.assertEqual(self.signals,[signal.SIGCONT,signal.SIGSTOP])
    def test_unobservable_boundary_never_authorizes_stop(self):
        self.monitor.observe_boundary=lambda _: (_ for _ in ()).throw(PermissionError('proc unavailable'))
        with self.assertRaises(RuntimeError):self.monitor.suspend(self.identity)
        self.assertFalse(self.signals)



class MonitorTelemetryTests(unittest.TestCase):
    def test_receipt_timestamp_cannot_make_old_remote_sample_fresh(self):
        with tempfile.TemporaryDirectory() as td:
            br=Path(td);out=br/'business-service-controller';out.mkdir()
            monitor=m.Monitor(br,business_root=br)
            path=out/'telemetry.jsonl';path.write_text('')
            cursor=monitor.cursor({'0':{'sample':{'monotonic':100}},'1':{'sample':{'monotonic':200}}})
            old=[{'received':cursor[2]+1,'rank':r,'sample':{'monotonic':v}} for r,v in ((0,99),(1,199))]
            path.write_text(''.join(json.dumps(row)+'\n' for row in old))
            self.assertFalse(monitor.advanced(cursor))
            fresh=[{'received':cursor[2]+2,'rank':r,'sample':{'monotonic':v}} for r,v in ((0,101),(1,201))]
            with path.open('a') as f:f.write(''.join(json.dumps(row)+'\n' for row in fresh))
            self.assertTrue(monitor.advanced(cursor))


class MaintenanceDeadlineTests(unittest.TestCase):
    setUp = SuspensionBoundaryTests.setUp
    def test_elapsed_subprocess_deadline_after_child_drain_never_allows_pause(self):
        # The SSH child may be gone while its Python executor retains an expired
        # subprocess.communicate(timeout=8) frame. The parent cannot be paused here.
        self.current['children']=[];self.current['tasks']=['1','2']
        elapsed=1500;subprocess_deadline=8
        self.assertGreater(elapsed,subprocess_deadline)
        with self.assertRaisesRegex(RuntimeError,'quiescent pause'):
            self.monitor.suspend(self.identity)
        self.assertFalse(self.signals)
    def test_unchecked_delayed_result_cannot_cross_maintenance(self):
        # Executor has joined but the main thread has not checked its saved row.
        self.current['children']=[];self.current['tasks']=['1'];self.current['syscall']=[-1]
        with self.assertRaisesRegex(RuntimeError,'quiescent pause'):
            self.monitor.suspend(self.identity)
        self.assertFalse(self.signals)



class NativePidfdFallbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.expected={'pid':7,'ticks':'77','sha256':'a'*64}
        self.run=mock.Mock()
        self.monitor=m.Monitor(self.root)
        self.monitor.run=self.run
        for patch in [mock.patch.object(m.os,'pidfd_open',side_effect=OSError(errno.ENOSYS,'emulated syscall unavailable')),
                      mock.patch.object(m,'proc_identity',return_value={**self.expected,'state':'S'})]:
            patch.start();self.addCleanup(patch.stop)
    def install_fixture(self):
        source=Path(m.__file__).with_name('pidfd_linux_arm64.go')
        (self.root/source.name).write_bytes(source.read_bytes())
        binary=self.root/'pidfd-signal-arm64'
        binary.write_bytes(b'\x7fELF'+bytes([2,1])+bytes(12)+(183).to_bytes(2,'little'))
        binary.chmod(0o700)
        manifest={'source_sha256':m.digest(source),'binary_sha256':m.digest(binary),
                  'goos':'linux','goarch':'arm64','cgo_enabled':0,'go_version':'go fixture'}
        m.save(self.root/'pidfd-helper.json',manifest)
        self.run.return_value=subprocess.CompletedProcess([],0,json.dumps({**self.expected,'action':'STOP','pidfd':True}),'')
    def test_missing_native_helper_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError,'native pidfd'):
            self.monitor.pidfd_action(self.expected,signal.SIGSTOP)
        self.run.assert_not_called()
    def test_enosys_uses_verified_native_helper(self):
        self.install_fixture()
        self.monitor.pidfd_action(self.expected,signal.SIGSTOP)
        argv=self.run.call_args.args[0]
        self.assertEqual(argv[0],str(self.root/'pidfd-signal-arm64'))
        self.assertEqual(argv[-2:],['--action','STOP'])
    def test_mismatched_native_source_or_binary_never_executes(self):
        self.install_fixture()
        for name in ('pidfd_linux_arm64.go','pidfd-signal-arm64'):
            with self.subTest(name=name):
                path=self.root/name;old=path.read_bytes();path.write_bytes(b'edited')
                with self.assertRaisesRegex(RuntimeError,'native pidfd'):
                    self.monitor.pidfd_action(self.expected,signal.SIGSTOP)
                path.write_bytes(old)
        self.run.assert_not_called()
    def test_native_syscall_failure_and_wrong_receipt_fail_closed(self):
        self.install_fixture();self.run.return_value=subprocess.CompletedProcess([],1,'','ENOSYS')
        with self.assertRaisesRegex(RuntimeError,'native pidfd'):self.monitor.pidfd_action(self.expected,signal.SIGSTOP)
        self.run.return_value=subprocess.CompletedProcess([],0,json.dumps({**self.expected,'ticks':'reused','action':'STOP','pidfd':True}),'')
        with self.assertRaisesRegex(RuntimeError,'receipt'):self.monitor.pidfd_action(self.expected,signal.SIGSTOP)
    def test_other_pidfd_errors_do_not_use_fallback(self):
        with mock.patch.object(m.os,'pidfd_open',side_effect=PermissionError(errno.EPERM,'denied')):
            with self.assertRaises(PermissionError):self.monitor.pidfd_action(self.expected,signal.SIGSTOP)
        self.run.assert_not_called()



class PythonFrameReaderTests(unittest.TestCase):
    def test_bounded_metadata_reader_and_linked_thread_refusal(self):
        base=100;interp=1000;thread=2000;frame=3000;code=4000;bytecode=5000
        memory={}
        def number(address,value,size=8):memory[address]=value.to_bytes(size,'little',signed=False)
        number(base+0x5aab20+32,interp);number(interp,0);number(interp+8,thread)
        number(thread+8,0);number(thread+24,frame);number(frame+32,code)
        number(frame+96,428,4);number(code+48,bytecode);number(bytecode+16,4)
        memory[bytecode+32]=b'code'
        def read_at(address,size):
            data=memory[address];self.assertEqual(len(data),size);return data
        value=m.python_frame_from_memory(base,read_at)
        self.assertEqual(value['lasti'],428)
        self.assertEqual(value['bytecode_sha256'],m.hashlib.sha256(b'code').hexdigest())
        number(thread+8,99)
        with self.assertRaisesRegex(RuntimeError,'thread'):m.python_frame_from_memory(base,read_at)
        number(thread+8,0);number(bytecode+16,99999999)
        with self.assertRaisesRegex(RuntimeError,'bytecode'):m.python_frame_from_memory(base,read_at)



class NativeContainerIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name)
        self.remote=m.Remote(root,1,business_root=root/'br')
        self.remote.work.mkdir(parents=True)
        m.save(self.remote.work/'identity.json',{'rank':1,'case':m.CASE,'boot_id':'boot','id':'retained'})
        self.remote.boot=lambda:'boot'
        self.info={'Id':'retained','Image':m.IMAGE,'HostConfig':{'AutoRemove':False},'Mounts':[],
                   'Config':{'Labels':{'mirage.qual':'prefill-duty-20261005'}},
                   'State':{'Running':True,'Pid':4008047,'StartedAt':'original-start'}}
        self.after=copy.deepcopy(self.info)
        calls=[0]
        def inspect(cid):
            calls[0]+=1
            return copy.deepcopy(self.info if calls[0]==1 else self.after)
        self.remote.inspect=inspect
        self.remote.status=lambda:{'state':copy.deepcopy(self.info['State']),'sample':sample()}
        self.raw=json.dumps({'pid':1,'state':'S','ticks':'54321','sha256':'a'*64})
        self.commands=[]
        def command(argv,timeout=10):
            self.commands.append((argv,timeout));return self.raw
        self.remote.command=command
        patch=mock.patch.object(m,'proc_identity',side_effect=PermissionError('host root native exe inaccessible'))
        patch.start();self.addCleanup(patch.stop)
    def test_denied_host_proc_uses_bounded_verified_container_pid1(self):
        result=self.remote.snapshot()
        self.assertEqual(result['native'],{'pid':4008047,'ticks':'54321','sha256':'a'*64})
        argv,timeout=self.commands[0]
        self.assertEqual(argv[:7],['docker','exec','--user','0','retained','python3','-c'])
        self.assertLessEqual(timeout,10)
        self.assertEqual(len(self.commands),1)
    def test_exec_payload_parses_actual_pid1_stat_and_executable_bytes(self):
        fields=['S']+['0']*18+['54321']+['0']*8
        stat='1 (native ) worker) '+' '.join(fields)
        def command(argv,timeout):
            with mock.patch.object(Path,'read_text',return_value=stat), \
                 mock.patch.object(Path,'read_bytes',return_value=b'native executable'), \
                 contextlib.redirect_stdout(io.StringIO()) as out:
                exec(compile(argv[-1],'<container-identity>','exec'),{})
            return out.getvalue()
        self.remote.command=command
        native=self.remote.snapshot()['native']
        self.assertEqual(native,{'pid':4008047,'ticks':'54321','sha256':m.hashlib.sha256(b'native executable').hexdigest()})
    def test_container_pid_restart_or_identity_race_is_rejected(self):
        for change in ({'Pid':4008048},{'Running':False},{'StartedAt':'restarted'}):
            with self.subTest(change=change):
                self.after=copy.deepcopy(self.info);self.after['State'].update(change)
                # Every snapshot must begin from the same verified original observation.
                values=iter([copy.deepcopy(self.info),self.after])
                self.remote.inspect=lambda _:next(values)
                with self.assertRaisesRegex(RuntimeError,'native changed'):self.remote.snapshot()
        self.after=copy.deepcopy(self.info);self.after['Id']='different'
        values=iter([copy.deepcopy(self.info),self.after]);self.remote.inspect=lambda _:next(values)
        with self.assertRaisesRegex(RuntimeError,'native changed'):self.remote.snapshot()
    def test_malformed_dead_or_noninit_identity_is_rejected(self):
        good=self.raw
        for bad in ('bad output',good.replace('\"pid\": 1','\"pid\": 2'),good.replace('\"S\"','\"Z\"'),good.replace('a'*64,'badsha')):
            with self.subTest(kind=bad[:20]):
                self.raw=bad;self.remote.inspect=lambda _:copy.deepcopy(self.info)
                with self.assertRaisesRegex(RuntimeError,'native identity'):self.remote.snapshot()
    def test_stopped_native_does_not_exec(self):
        self.info['State']['Running']=False
        result=self.remote.snapshot()
        self.assertIsNone(result['native']);self.assertFalse(self.commands)
    def test_exec_timeout_is_not_treated_as_identity(self):
        self.remote.command=lambda *args,**kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired('docker exec',5))
        with self.assertRaises(subprocess.TimeoutExpired):self.remote.snapshot()



class ContainerConfigFingerprintTests(unittest.TestCase):
    def setUp(self):
        NativeContainerIdentityTests.setUp(self)
        self.remote.inspect=lambda _:copy.deepcopy(self.info)
        self.info['Config'].update({'Cmd':['first','second'],'Env':['A=1','B=2']})
        self.info['HostConfig'].update({'Binds':['one','two'],'Memory':112})
        self.info['Mounts']=[{'Type':'bind','Source':'/source/a','Destination':'/a','RW':False,
                              'Propagation':'rprivate','Options':['ro','private']},
                             {'Type':'bind','Source':'/source/b','Destination':'/b','RW':True,
                              'Propagation':'rprivate','Options':['rw','private']}]
        self.baseline=self.remote.snapshot()
        self.remote.cap.mkdir();m.save(self.remote.cap/'capture.json',{'fixture':True})
        self.remote.load=lambda:{'row':self.baseline,'files':{}}
    def test_shuffled_mounts_preserve_digest_and_pass_identity_check(self):
        self.info['Mounts'].reverse();original=copy.deepcopy(self.info)
        self.assertEqual(self.remote.check()['config_sha256'],self.baseline['config_sha256'])
        self.assertEqual(self.info,original)
    def test_changed_mount_field_or_option_is_rejected(self):
        original=copy.deepcopy(self.info['Mounts'])
        for field,value in [('Source','/changed'),('Destination','/changed'),('RW',True),
                            ('Propagation','shared'),('Options',['private','ro']),('NewField','kept')]:
            with self.subTest(field=field):
                self.info['Mounts']=copy.deepcopy(original)
                self.info['Mounts'][0][field]=value
                with self.assertRaisesRegex(RuntimeError,'captured baseline changed'):self.remote.check()
    def test_duplicate_mount_is_preserved_in_fingerprint(self):
        self.info['Mounts'].append(copy.deepcopy(self.info['Mounts'][0]))
        with self.assertRaisesRegex(RuntimeError,'captured baseline changed'):self.remote.check()
        duplicate_digest=self.remote.snapshot()['config_sha256']
        self.info['Mounts'].reverse()
        self.assertEqual(self.remote.snapshot()['config_sha256'],duplicate_digest)
    def test_meaningful_config_and_order_sensitive_arrays_still_rejected(self):
        original=copy.deepcopy(self.info)
        for key,field,value in [('Config','Cmd',['second','first']),('Config','Env',['B=2','A=1']),
                                ('Config','NewField',True),('HostConfig','Binds',['two','one']),
                                ('HostConfig','Memory',113)]:
            with self.subTest(key=key,field=field):
                self.info=copy.deepcopy(original);self.info[key][field]=value
                with self.assertRaisesRegex(RuntimeError,'captured baseline changed'):self.remote.check()
    def test_mount_object_key_order_is_immaterial(self):
        self.info['Mounts']=[dict(reversed(list(mount.items()))) for mount in reversed(self.info['Mounts'])]
        self.assertEqual(self.remote.check()['config_sha256'],self.baseline['config_sha256'])

if __name__=='__main__':unittest.main()
