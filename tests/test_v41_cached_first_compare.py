"""CPU receipts prove joins/coverage, never a hardware speed claim."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('cached_first_compare', Path(__file__).resolve().parents[1] / 'runtime/experiments/deepseek_v41/cached_first/compare.py')
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)
LABELS = ['seed-short', 'isolated-short', 'isolated-long', 'flush-long', 'rewarm-short', 'mixed-long', 'mixed-short', 'cancel-peer', 'survivor']

def save(path, value):
    path.write_text(json.dumps(value))

def jsonl(path, rows):
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))

def fixture(path, variant='A', repetition=1, ttft=1., elapsed=10., flush_budget=16, flush_output=None, cancel_tokens=2):
    path.mkdir()
    (path/'fixtures').mkdir();(path/'helpers').mkdir()
    body_defs={}
    for key in ('short','long','flush_long','cancel_short'):
        data=json.dumps({'stream':True,'max_tokens':4096 if key=='cancel_short' else (flush_budget if key=='flush_long' else 128),'messages':[{'role':'user','content':'short' if key=='cancel_short' else key}]}).encode()
        (path/'fixtures'/(key+'.json')).write_bytes(data)
        body_defs[key]={'file':'fixtures/'+key+'.json','sha256':hashlib.sha256(data).hexdigest(),'prompt_tokens':16053 if key=='long' else (21 if key=='flush_long' else 237)}
    helper_defs={}
    for name in ('measure-http-cursors.py','observe-cursor-stdout.py'):
        (path/'helpers'/name).write_text('fixture helper')
        helper_defs[name]=hashlib.sha256(b'fixture helper').hexdigest()
    requests=[]; native=[]; services=[]
    for i,label in enumerate(LABELS):
        prompt=16053 if label in ('isolated-long','mixed-long') else (21 if label=='flush-long' else 237)
        body='long' if prompt==16053 else ('flush_long' if label=='flush-long' else ('cancel_short' if label=='cancel-peer' else 'short'))
        start=(i+1)*10_000_000_000
        if label=='mixed-long': start=60_000_000_000
        if label=='mixed-short': start=60_500_000_000
        first=start+int(ttft*1e9); end=start+int(elapsed*1e9)
        mid='msg_'+str(i); cancelled=label=='cancel-peer'
        if cancelled: first=80_100_000_000; end=91_500_000_000
        if label=='survivor': first=90_100_000_000;end=100_000_000_000
        reused=236 if label in ('isolated-short','rewarm-short','mixed-short','survivor') else 0
        output=cancel_tokens if cancelled else ((flush_budget if flush_output is None else flush_output) if label=='flush-long' else 128)
        usage={'input_tokens':prompt-reused,'cache_read_input_tokens':reused,'cache_creation_input_tokens':0,'output_tokens':output}
        rows=[{'monotonic_ns':start+1,'event':{'type':'message_start','message':{'id':mid,'usage':{k:v for k,v in usage.items() if k!='output_tokens'}}}}]
        chunks=cancel_tokens if cancelled else 2
        for n in range(chunks):rows.append({'monotonic_ns':first+n*10_000_000,'event':{'type':'content_block_delta','index':0,'delta':{'type':'text_delta','text':'x'}}})
        if not cancelled:
            rows += [{'monotonic_ns':end-1,'event':{'type':'message_delta','delta':{'stop_reason':'max_tokens'},'usage':{'output_tokens':output}}},{'monotonic_ns':end,'event':{'type':'message_stop'}}]
        content={'0:text':'x'*chunks}
        r={'label':label,'body_key':body,'body_sha256':body_defs[body]['sha256'],'message_id':mid,'http':200,'errors':[],'passed':not cancelled,'started_ns':start,'ended_ns':end,'terminal_ns':None if cancelled else end,'content':content,'content_sha256':hashlib.sha256(json.dumps(content,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),'usage':usage,'stop_reason':'max_tokens','chunk_times_ns':[first+n*10_000_000 for n in range(chunks)],'elapsed_s':(end-start)/1e9,'first_content_sse_s':(first-start)/1e9,'cancelled_intentionally':cancelled}
        requests.append(r); save(path/(label+'.json'),r);jsonl(path/(label+'.sse.jsonl'),rows)
        def event(t,kind,**kw):return {'monotonic_ns':t,'event':{'schema_version':3,'event':kind,'request_id':mid,'sequence':t,'slot':i%4,**kw}}
        native.append(event(start+2,'accepted'))
        if label=='mixed-long':native.append(event(60_100_000_000,'yield',position=4096,digest='partial'))
        native.append(event(first-2,'prefilled',position=prompt,reused=reused))
        for n in range(output):native.append(event(first-1+n,'token',token=n))
        native.append(event(end-2,'done',position=prompt+output-1,digest='digest-'+body,stop='cancelled' if cancelled else 'max_new_tokens',completion_tokens=output,reused=reused))
        services.append(f'[mirage] {mid} anthropic model=deepseek-v4.1-flash prompt={prompt} cached={reused} generated={output} '+('cancelled: client disconnected' if cancelled else 'ok'))
    jsonl(path/'native.jsonl',sorted(native,key=lambda r:r['monotonic_ns']))
    (path/'frontend.log').write_text('\n'.join(services)+'\n')
    health={'status':'ok','backend_failure':None,'max_positions':1048576,'resident':{'capacity':1048576,'slot_count':4,'quantum':4096,'prefill_duty_percent':50,'active':0,'queued':0,'cancelling':0},'stats':{'requests':0,'completed':0,'cancelled':0,'failed':0,'desyncs':0,'sampling_mismatches':0}}
    after=copy.deepcopy(health);after['stats'].update(requests=9,completed=9,cancelled=1)
    during=copy.deepcopy(health);during['resident']['active']=2
    result={'schema_version':1,'case':variant+str(repetition),'variant':variant,'repetition':repetition,'identity':{'frontend_sha256':'f'*64,'frontend_build':{'source_commit':'2f6d9d6' if variant=='A' else '3c5ca10'},'states':4,'positions_per_state':1048576,'quantum':4096,'duty':50,'native_manifest':{'source_runtime_commit':'ff1a019'},'native_environment':{'MIRAGE_V41_SPECULATE':'0','MIRAGE_V41_PREFILL_OVERLAP':'0','MIRAGE_V41_PREFILL_LOOKAHEAD':'0'}},'fixtures':body_defs,'helper_sha256':helper_defs,'requests':requests,'native_trace':'native.jsonl','frontend_log':'frontend.log','initial_health':health,'final_health':after,'both_active_health':during,'trigger':{'long_message_id':'msg_5','yield_ns':60_100_000_000,'position':4096,'submitted_ns':60_500_000_000},'cancellation':{'close_started_ns':91_000_000_000,'closed_ns':91_100_000_000,'retired_ns':91_600_000_000},'failures':[]}
    save(path/'result.json',result)
    save(path/'identity.json',result['identity'])
    save(path/'cancellation-health-polls.json',[{'monotonic_ns':91_600_000_000,'health':after}])
    return result

class AssessmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'run';self.result=fixture(self.path)
    def mutate_native(self, edit):
        rows=[json.loads(x) for x in (self.path/'native.jsonl').read_text().splitlines()]; edit(rows);jsonl(self.path/'native.jsonl',rows)
    def assess(self):return m.assess_run(self.path)
    def test_valid_warm_admission(self):self.assertTrue(self.assess()['passed'])
    def test_flush_budget_16_saved_evidence(self):
        out=self.assess();self.assertTrue(out['passed'],out['errors'])
        self.assertEqual(out['requests']['flush-long']['public']['usage']['output_tokens'],16)
        self.assertEqual(out['requests']['flush-long']['native']['terminal']['completion_tokens'],16)
    def test_flush_budget_128_rejected(self):
        path=Path(self.tmp.name)/'wrong-budget';fixture(path,flush_budget=128)
        out=m.assess_run(path);self.assertFalse(out['passed'])
        self.assertIn('flush_long: saved frozen stream/output budget',out['errors'])
    def test_flush_output_128_rejected_with_16_budget(self):
        path=Path(self.tmp.name)/'wrong-output';fixture(path,flush_output=128)
        out=m.assess_run(path);self.assertFalse(out['passed'])
        self.assertIn('flush-long: output count/stop mismatch',out['errors'])
    def test_cache_wrong_or_missing(self):
        for value in (0,None):
            with self.subTest(value=value):
                self.mutate_native(lambda rows:[r['event'].update(reused=value) for r in rows if r['event']['request_id']=='msg_6' and r['event']['event']=='prefilled'])
                self.assertFalse(self.assess()['passed'])
    def test_replay_before_token(self):
        self.mutate_native(lambda rows:rows.append({'monotonic_ns':60_600_000_000,'event':{'schema_version':3,'event':'yield','request_id':'msg_6','sequence':9,'position':236}}));self.assertFalse(self.assess()['passed'])
    def test_late_admission(self):
        self.mutate_native(lambda rows:[r.update(monotonic_ns=80_000_000_000) for r in rows if r['event']['request_id']=='msg_6' and r['event']['event']=='accepted']);self.assertFalse(self.assess()['passed'])
    def test_missing_partial_yield(self):
        self.mutate_native(lambda rows:rows.__setitem__(slice(None),[r for r in rows if r['event']['event']!='yield']));self.assertFalse(self.assess()['passed'])
    def test_sse_error(self):
        with (self.path/'mixed-short.sse.jsonl').open('a') as f:f.write(json.dumps({'monotonic_ns':71_000_000_000,'event':{'type':'error','error':{'message':'bad'}}})+'\n')
        self.assertFalse(self.assess()['passed'])
    def test_missing_duplicate_native_join(self):
        for duplicate in (False,True):
            with self.subTest(duplicate=duplicate):
                rows=[json.loads(x) for x in (self.path/'native.jsonl').read_text().splitlines()]
                accepted=next(r for r in rows if r['event']['request_id']=='msg_6' and r['event']['event']=='accepted') if not duplicate else None
                if not duplicate:rows.remove(accepted);self.saved=accepted
                else:rows.extend([self.saved,self.saved])
                jsonl(self.path/'native.jsonl',rows);self.assertFalse(self.assess()['passed'])
    def test_duplicate_service_join(self):
        with (self.path/'frontend.log').open('a') as f:f.write('[mirage] msg_6 anthropic prompt=237 cached=236 generated=128 ok\n')
        self.assertFalse(self.assess()['passed'])
    def test_output_token_position_digest_mismatch(self):
        for field,value in [('token',999),('position',999),('digest','wrong')]:
            with self.subTest(field=field):
                rows=[json.loads(x) for x in (self.path/'native.jsonl').read_text().splitlines()]
                target=next(r for r in rows if r['event']['request_id']=='msg_6' and r['event']['event']==('token' if field=='token' else 'done'))
                old=target['event'][field];target['event'][field]=value;jsonl(self.path/'native.jsonl',rows);self.assertFalse(self.assess()['passed']);target['event'][field]=old;jsonl(self.path/'native.jsonl',rows)
    def test_public_content_mismatch(self):
        rows=[json.loads(x) for x in (self.path/'mixed-short.sse.jsonl').read_text().splitlines()];rows[1]['event']['delta']['text']='different';jsonl(self.path/'mixed-short.sse.jsonl',rows);self.assertFalse(self.assess()['passed'])
    def test_completed_includes_cancel(self):
        self.assertTrue(self.assess()['passed']);self.result['final_health']['stats']['completed']=8;save(self.path/'result.json',self.result);self.assertFalse(self.assess()['passed'])
    def test_cancellation_requires_native_cancel(self):
        self.mutate_native(lambda rows:[r['event'].update(stop='max_new_tokens') for r in rows if r['event']['request_id']=='msg_7' and r['event']['event']=='done']);self.assertFalse(self.assess()['passed'])
    def test_missing_operating_evidence_prevents_win(self):
        self.assertFalse(self.assess()['operating_checks_passed'])
    def test_six_repetitions_and_thresholds(self):
        runs=[]
        for variant,rep in [('A',1),('B',1),('B',2),('A',2),('A',3),('B',3)]:
            p=Path(self.tmp.name)/(variant+str(rep));fixture(p,variant,rep,.79 if variant=='B' else 1.,10.9 if variant=='B' else 10.);runs.append(p)
            operating_fixture(p,variant+str(rep))
        out=m.compare_runs(runs);self.assertTrue(out['performance_thresholds_passed']);self.assertTrue(out['performance_win']);self.assertFalse(m.compare_runs(runs[:-1])['passed'])
        self.assertAlmostEqual(out['median_warm_ttft_improvement'],.21)
    def test_cancellation_preparation_must_match_across_runs(self):
        runs=[]
        for variant,rep in [('A',1),('B',1),('B',2),('A',2),('A',3),('B',3)]:
            p=Path(self.tmp.name)/(variant+str(rep));fixture(p,variant,rep,.79 if variant=='B' else 1.,10.9 if variant=='B' else 10.)
            operating_fixture(p,variant+str(rep));runs.append(p)
            if variant=='B':
                native=[json.loads(x) for x in (p/'native.jsonl').read_text().splitlines()]
                for row in native:
                    if row['event']['request_id']=='msg_7' and row['event']['event'] in ('prefilled','done'):
                        row['event']['reused']=236
                jsonl(p/'native.jsonl',native)
                public=[json.loads(x) for x in (p/'cancel-peer.sse.jsonl').read_text().splitlines()]
                public[0]['event']['message']['usage'].update(input_tokens=1,cache_read_input_tokens=236)
                jsonl(p/'cancel-peer.sse.jsonl',public)
                service=(p/'frontend.log').read_text().replace('msg_7 anthropic model=deepseek-v4.1-flash prompt=237 cached=0',
                                                                        'msg_7 anthropic model=deepseek-v4.1-flash prompt=237 cached=236')
                (p/'frontend.log').write_text(service)
            self.assertTrue(m.assess_run(p)['passed'])
        out=m.compare_runs(runs)
        self.assertFalse(out['passed']);self.assertFalse(out['performance_win'])
        self.assertTrue(any('cancel-peer' in e for e in out['errors']),out['errors'])
    def test_cancellation_frozen_body_and_public_cache_profile_must_match(self):
        for mismatch in ('body','cache_creation'):
            with self.subTest(mismatch=mismatch):
                runs=[]
                for variant,rep in [('A',1),('B',1),('B',2),('A',2),('A',3),('B',3)]:
                    p=Path(self.tmp.name)/(mismatch+variant+str(rep));result=fixture(p,variant,rep);runs.append(p)
                    if (variant,rep)==('B',1):
                        if mismatch=='body':
                            body=p/'fixtures/cancel_short.json';body.write_bytes(body.read_bytes()+b' ')
                            sha=hashlib.sha256(body.read_bytes()).hexdigest();result['fixtures']['cancel_short']['sha256']=sha
                            peer=next(r for r in result['requests'] if r['label']=='cancel-peer');peer['body_sha256']=sha
                            save(p/'cancel-peer.json',peer);save(p/'result.json',result)
                        else:
                            public=[json.loads(x) for x in (p/'cancel-peer.sse.jsonl').read_text().splitlines()]
                            public[0]['event']['message']['usage'].update(input_tokens=236,cache_creation_input_tokens=1)
                            jsonl(p/'cancel-peer.sse.jsonl',public)
                    self.assertTrue(m.assess_run(p)['passed'])
                out=m.compare_runs(runs);self.assertFalse(out['passed'])
                self.assertIn('B1/cancel-peer: across-run preparation mismatch',out['errors'])
    def test_cancellation_output_prefix_and_count_may_vary(self):
        runs=[]
        for i,(variant,rep) in enumerate([('A',1),('B',1),('B',2),('A',2),('A',3),('B',3)]):
            p=Path(self.tmp.name)/(variant+str(rep));fixture(p,variant,rep,.79 if variant=='B' else 1.,10.9 if variant=='B' else 10.,cancel_tokens=2+i)
            operating_fixture(p,variant+str(rep));runs.append(p)
        out=m.compare_runs(runs);self.assertTrue(out['passed'],out['errors']);self.assertTrue(out['performance_win'])
        self.assertEqual([len(r['requests']['cancel-peer']['native']['tokens']) for r in out['runs']],[2,3,4,5,6,7])
    def test_malformed_cancellation_assessment_fails_closed(self):
        for cancellation in ({'retired_ns':0},{'close_started_ns':'bad','closed_ns':0,'retired_ns':0},
                             {'close_started_ns':float('nan'),'closed_ns':0,'retired_ns':0},None):
            with self.subTest(cancellation=cancellation):
                self.result['cancellation']=cancellation;save(self.path/'result.json',self.result)
                out=self.assess()
                self.assertFalse(out['passed']);self.assertIsNone(out['cancellation_retirement_s'])
    def test_malformed_cancellation_comparison_fails_closed(self):
        runs=[]
        for variant,rep in [('A',1),('B',1),('B',2),('A',2),('A',3),('B',3)]:
            p=Path(self.tmp.name)/(variant+str(rep));result=fixture(p,variant,rep);runs.append(p)
            if (variant,rep)==('B',2):
                result['cancellation']={'retired_ns':0};save(p/'result.json',result)
        out=m.compare_runs(runs)
        self.assertFalse(out['passed']);self.assertFalse(out['performance_win'])
        self.assertFalse(out['runs'][2]['passed']);self.assertIsNone(out['runs'][2]['cancellation_retirement_s'])
    def test_uncovered_native_configuration(self):
        self.result['identity']['native_manifest']['source_runtime_commit']='wrong'
        save(self.path/'result.json',self.result);save(self.path/'identity.json',self.result['identity']);self.assertFalse(self.assess()['passed'])
    def test_partial_yield_must_precede_long_first_token(self):
        self.mutate_native(lambda rows:[r.update(monotonic_ns=61_500_000_000) for r in rows if r['event']['event']=='yield'])
        self.result['trigger']['yield_ns']=61_500_000_000;save(self.path/'result.json',self.result)
        self.assertFalse(self.assess()['passed'])
    def test_cancellation_poll_must_prove_retirement(self):
        polls=json.loads((self.path/'cancellation-health-polls.json').read_text());polls[0]['health']['stats']['cancelled']=0;save(self.path/'cancellation-health-polls.json',polls)
        self.assertFalse(self.assess()['passed'])
    def test_bad_request_role_and_frozen_prompt(self):
        self.result['fixtures']['short']['prompt_tokens']=238;save(self.path/'result.json',self.result)
        self.assertFalse(self.assess()['passed'])
    def test_negative_performance_results_remain_valid(self):
        for ttft,elapsed in [(.81,10.),(.79,11.01)]:
            with self.subTest(ttft=ttft,elapsed=elapsed):
                runs=[]
                for i,(variant,rep) in enumerate([('A',1),('B',1),('B',2),('A',2),('A',3),('B',3)]):
                    p=Path(self.tmp.name)/(str(ttft)+'-'+str(i));fixture(p,variant,rep,ttft if variant=='B' else 1.,elapsed if variant=='B' else 10.);operating_fixture(p,variant+str(rep));runs.append(p)
                out=m.compare_runs(runs);self.assertTrue(out['passed'],out['errors']);self.assertFalse(out['performance_thresholds_passed']);self.assertFalse(out['performance_win'])


def operating_fixture(path, case):
    folder=path/'operating';folder.mkdir(exist_ok=True)
    baseline={'boot_id':'boot','temperature_c':50,'sm_mhz':2405,'mem_available':16*2**30,'links':{'link':'1'},'thermal':{'hw_thermal_counter':'0 us','sw_thermal_counter':'0 us'},'monotonic':1,'collection_s':.01}
    refs={}
    values={}
    for rank in (0,1):
        values[f'prepare-rank{rank}.json']={'baseline':copy.deepcopy(baseline)}
        values[f'result-rank{rank}.json']={'state':{'Running':False,'OOMKilled':False,'ExitCode':0},'stderr_tail':'closed: proof=11 successful_steps=12 failed_steps=0'}
    values['run-summary.json']={'run_error':None,'both_ranks_stopped':True,'phases':{'cached-first':0}}
    values['ready-health.json']=load_result(path)['initial_health']
    for name,value in values.items():save(folder/name,value)
    jsonl_telemetry=[{'rank':rank,'sample':copy.deepcopy(baseline)} for rank in (0,1)]
    (folder/'telemetry.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in jsonl_telemetry))
    for file in folder.iterdir():refs[file.name]={'file':'operating/'+file.name,'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
    save(path/'operating.json',{'schema_version':1,'hardware':True,'case':case,'artifacts':refs})


def load_result(path):return json.loads((path/'result.json').read_text())


class OperatingTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'run';fixture(self.path);operating_fixture(self.path,'A1')
    def rewrite(self,name,edit):
        p=self.path/'operating'/name
        if name=='telemetry.jsonl':
            value=[json.loads(x) for x in p.read_text().splitlines()];edit(value);p.write_text(''.join(json.dumps(x)+'\n' for x in value))
        else:
            value=json.loads(p.read_text());edit(value);save(p,value)
        op=json.loads((self.path/'operating.json').read_text());op['artifacts'][name]['sha256']=hashlib.sha256(p.read_bytes()).hexdigest();save(self.path/'operating.json',op)
    def test_valid_raw_operating_proof(self):
        self.assertTrue(m.assess_run(self.path)['operating_checks_passed'])
    def test_hash_corruption(self):
        with (self.path/'operating/result-rank0.json').open('a') as f:f.write(' ')
        self.assertFalse(m.assess_run(self.path)['operating_checks_passed'])
    def test_paired_shutdown_failure(self):
        self.rewrite('result-rank1.json',lambda v:v.update(stderr_tail='closed: proof=99 successful_steps=12 failed_steps=0'))
        self.assertFalse(m.assess_run(self.path)['operating_checks_passed'])
    def test_thermal_boot_links_memory_temperature(self):
        for key,value in [('boot_id','other'),('mem_available',1),('temperature_c',85),('links',{'link':'0'}),('thermal',{'hw_thermal_counter':'1 us','sw_thermal_counter':'0 us'})]:
            with self.subTest(key=key):
                old=(self.path/'operating/telemetry.jsonl').read_text()
                self.rewrite('telemetry.jsonl',lambda v:v[0]['sample'].update({key:value}))
                self.assertFalse(m.assess_run(self.path)['operating_checks_passed'])
                (self.path/'operating/telemetry.jsonl').write_text(old)
                op=json.loads((self.path/'operating.json').read_text());op['artifacts']['telemetry.jsonl']['sha256']=hashlib.sha256(old.encode()).hexdigest();save(self.path/'operating.json',op)


class RunnerTests(unittest.TestCase):
    """A local HTTP server supplies synthetic schema3 proof, never model calls."""
    def setUp(self):
        import http.server
        import unittest.mock
        import threading
        import time
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.gate=self.root/'gate-fake';self.gate.mkdir()
        self.trace=self.gate/'native-trace.jsonl';self.trace.touch();(self.gate/'frontend.log').touch()
        bodies={};fdir=self.root/'cached-first-fixtures';fdir.mkdir()
        for key,count in [('short',237),('long',16053),('flush_long',21),('cancel_short',237)]:
            value={'stream':True,'max_tokens':4096 if key=='cancel_short' else (16 if key=='flush_long' else 128),'messages':[{'role':'user','content':'short' if key=='cancel_short' else key}]}
            data=json.dumps(value).encode();(fdir/(key+'.json')).write_bytes(data);bodies[key]={'file':key+'.json','sha256':hashlib.sha256(data).hexdigest(),'prompt_tokens':count}
        helpers={}
        for name in ('measure-http-cursors.py','observe-cursor-stdout.py'):
            (self.root/name).write_text('synthetic immutable helper contract fixture\n')
            helpers[name]=hashlib.sha256((self.root/name).read_bytes()).hexdigest()
        patch=unittest.mock.patch.object(m,'import_helper',return_value=FakeMeasurement())
        patch.start();self.addCleanup(patch.stop)
        save(fdir/'manifest.json',{'schema_version':1,'bodies':bodies,'helper_sha256':helpers,'cases':{'fake':{'variant':'A','repetition':1}}})
        save(self.gate/'identity.json',{'frontend_sha256':'f'*64,'frontend_build':{'source_commit':'2f6d9d6'},'states':4,'positions_per_state':1048576,'quantum':4096,'prefill_duty_percent':50,'native_manifest':{'source_runtime_commit':'ff1a019'},'native_environment':{'MIRAGE_V41_SPECULATE':'0','MIRAGE_V41_PREFILL_OVERLAP':'0','MIRAGE_V41_PREFILL_LOOKAHEAD':'0'}})
        self.lock=threading.Lock();self.stats={'requests':0,'completed':0,'cancelled':0,'failed':0,'desyncs':0,'sampling_mismatches':0}
        self.active=0;self.owners={};self.native_events=[];self.stall=False;self.omit_yield=False;self.public_error=False
        outer=self
        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version='HTTP/1.1'
            def log_message(self,*args):pass
            def do_GET(self):
                with outer.lock:
                    h={'status':'ok','backend_failure':None,'max_positions':1048576,'resident':{'capacity':1048576,'slot_count':4,'quantum':4096,'prefill_duty_percent':50,'active':outer.active,'queued':0,'cancelling':0},'stats':dict(outer.stats)}
                data=json.dumps(h).encode();self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));kind=body['messages'][0]['content'];prompt={'short':237,'long':16053,'flush_long':21}[kind]
                owner=self.headers['x-claude-code-session-id'];cancelled=body['max_tokens']==4096
                with outer.lock:
                    outer.stats['requests']+=1;mid='msg_fake_'+str(outer.stats['requests']);outer.active+=1
                    reused=prompt-1 if outer.owners.get(owner)==kind else 0;outer.owners[owner]=kind
                def native(event,**kw):
                    stamp=time.monotonic_ns();row={'monotonic_ns':stamp,'wall_ns':time.time_ns(),'event':{'event':event,'schema_version':3,'sequence':stamp,'request_id':mid,'slot':0,**kw}}
                    with outer.lock:
                        outer.native_events.append(row)
                        with outer.trace.open('a') as f:f.write(json.dumps(row)+'\n')
                def send(event):
                    self.wfile.write(b'data: '+json.dumps(event).encode()+b'\n\n');self.wfile.flush()
                tokens=0
                self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Connection','close');self.end_headers();self.close_connection=True
                native('accepted')
                try:
                    usage={'input_tokens':prompt-reused,'cache_read_input_tokens':reused,'cache_creation_input_tokens':0}
                    if kind!='long':send({'type':'message_start','message':{'id':mid,'usage':usage}})
                    if outer.stall:
                        time.sleep(.4);return
                    if kind=='long':
                        if not outer.omit_yield:native('yield',position=4096,digest='partial')
                        time.sleep(.15)
                    native('prefilled',position=prompt,reused=reused)
                    if kind=='long':send({'type':'message_start','message':{'id':mid,'usage':usage}})
                    for n in range(body['max_tokens']):
                        native('token',token=n);tokens+=1
                        send({'type':'content_block_delta','index':0,'delta':{'type':'text_delta','text':'x'}})
                        time.sleep(.003 if cancelled else .0005)
                    if outer.public_error:send({'type':'error','error':{'message':'synthetic'}})
                    native('done',position=prompt+tokens-1,digest='digest-'+kind,stop='max_new_tokens',completion_tokens=tokens,reused=reused)
                    send({'type':'message_delta','usage':{'output_tokens':tokens},'delta':{'stop_reason':'max_tokens'}});send({'type':'message_stop'})
                except (BrokenPipeError,ConnectionResetError):
                    native('done',position=prompt+tokens-1,digest='cancelled',stop='cancelled',completion_tokens=tokens,reused=reused)
                finally:
                    with outer.lock:
                        outer.active-=1;outer.stats['completed']+=1
                        if cancelled:outer.stats['cancelled']+=1
                        with (outer.gate/'frontend.log').open('a') as f:f.write(f'[mirage] {mid} anthropic prompt={prompt} cached={reused} generated={tokens} '+('cancelled: client disconnected' if cancelled else 'ok')+'\n')
        self.server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler);self.server.daemon_threads=True
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.addCleanup(self.server.server_close);self.addCleanup(self.server.shutdown)
        self.base='http://127.0.0.1:'+str(self.server.server_port)
    def test_flush_budget_16_fake_http_yield_and_cancellation(self):
        assessment=m.run(self.root,'fake',5.,self.base)
        self.assertTrue(assessment['passed'],assessment['errors'])
        self.assertFalse(assessment['operating_checks_passed'])
        result=load_result(self.gate/'cached-first');self.assertEqual(len(result['requests']),9)
        self.assertLess(result['trigger']['yield_ns'],result['trigger']['submitted_ns'])
        prefilled=next(r for r in self.native_events if r['event']['request_id']==result['trigger']['long_message_id'] and r['event']['event']=='prefilled')
        self.assertLess(result['trigger']['submitted_ns'],prefilled['monotonic_ns'])
        self.assertEqual(result['final_health']['stats']['completed'],9)
        flush=next(r for r in result['requests'] if r['label']=='flush-long')
        self.assertEqual(flush['usage']['output_tokens'],16)
        with self.assertRaises(FileExistsError):m.run(self.root,'fake',5.,self.base)
    def test_flush_budget_128_rejected_before_http(self):
        path=self.root/'cached-first-fixtures/flush_long.json';body=json.loads(path.read_text());body['max_tokens']=128
        save(path,body)
        manifest_path=self.root/'cached-first-fixtures/manifest.json';manifest=json.loads(manifest_path.read_text())
        manifest['bodies']['flush_long']['sha256']=hashlib.sha256(path.read_bytes()).hexdigest();save(manifest_path,manifest)
        assessment=m.run(self.root,'fake',1.,self.base)
        self.assertFalse(assessment['passed']);self.assertEqual(self.stats['requests'],0)
        self.assertEqual(load_result(self.gate/'cached-first')['failures'][0]['message'],'flush_long: frozen output/stream budget')
    def test_absent_yield_preserves_failure(self):
        self.omit_yield=True;assessment=m.run(self.root,'fake',3.,self.base)
        self.assertFalse(assessment['passed']);self.assertTrue((self.gate/'cached-first/failure.json').exists())
        self.assertEqual(len(load_result(self.gate/'cached-first')['requests']),6)
    def test_stalled_http_deadline_and_partial_receipt(self):
        import time
        self.stall=True;started=time.monotonic();assessment=m.run(self.root,'fake',.15,self.base)
        self.assertLess(time.monotonic()-started,.5)
        self.assertFalse(assessment['passed']);self.assertTrue((self.gate/'cached-first/seed-short.sse.jsonl').exists())
        self.assertTrue(load_result(self.gate/'cached-first')['failures'])
    def test_fixture_hash_rejected_before_http(self):
        with (self.root/'cached-first-fixtures/short.json').open('a') as f:f.write(' ')
        self.assertFalse(m.run(self.root,'fake',1.,self.base)['passed']);self.assertEqual(self.stats['requests'],0)


class FakeMeasurement:
    """Independent HTTP helper contract double; no machine-local helper dependency."""
    def __init__(self):
        import http.client
        self.http=http
    def measure(self,case,base,out,timeout,barrier):
        import time
        from urllib.parse import urlsplit
        endpoint=urlsplit(base);c=self.http.client.HTTPConnection(endpoint.hostname,endpoint.port,timeout=timeout)
        barrier.wait(timeout=timeout);started=time.monotonic_ns();raw=[];errors=[];status=None;data=[]
        try:
            c.request('POST','/v1/messages',case['body_bytes'],{'Content-Type':'application/json','x-claude-code-session-id':case['affinity']})
            response=c.getresponse();status=response.status
            with (out/(case['label']+'.sse.jsonl')).open('x') as f:
                while True:
                    line=response.readline(1024*1024+1)
                    if not line:break
                    if line.startswith(b'data:'):data.append(line[5:].strip())
                    elif line in (b'\n',b'\r\n') and data:
                        e=json.loads(b'\n'.join(data));data=[];row={'monotonic_ns':time.monotonic_ns(),'event':e};raw.append(row)
                        f.write(json.dumps(row)+'\n');f.flush()
        except Exception as exc:errors.append({'client':str(exc)})
        finally:c.close()
        ended=time.monotonic_ns()
        try:receipt=m.public_receipt(raw)
        except ValueError:receipt={'message_id':None,'content':{},'content_sha256':'','usage':{},'chunk_times_ns':[],'stop_reason':None,'terminal_ns':None}
        result={'label':case['label'],'body_sha256':hashlib.sha256(case['body_bytes']).hexdigest(),'http':status,'errors':errors,'started_ns':started,'ended_ns':ended,
                **{k:v for k,v in receipt.items() if k not in ('starts','stops','deltas')}}
        result['passed']=status==200 and not errors and receipt.get('stops')==1
        result['elapsed_s']=(ended-started)/1e9
        result['first_content_sse_s']=(result['chunk_times_ns'][0]-started)/1e9 if result['chunk_times_ns'] else None
        save(out/(case['label']+'.json'),result)
        return result


if __name__=='__main__':unittest.main()
