"""Bounded short cached-first qualification; never deployment authorization.

run --root ROOT --case CASE reads immutable helpers/fixtures and gate-CASE's
schema3 native observer and frontend log on loopback18972. assess RUN... --out
FILE uses saved receipts only. Root may add operating.json after paired shutdown;
missing hardware/telemetry/shutdown proof prevents a measured performance win.
All timings are actual monotonic receipts, not CPU performance surrogates.
"""
import argparse
import concurrent.futures as cf
import hashlib
import http.client
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import socket
import statistics
import threading
import time

BODY_LIMIT = 32 * 1024 * 1024
FRAME_LIMIT = 1024 * 1024
TRACE_LIMIT = 128 * 1024 * 1024
RESPONSE_LIMIT = 16 * 1024 * 1024
JSON_LIMIT = 4 * 1024 * 1024
LABELS = ('seed-short', 'isolated-short', 'isolated-long', 'flush-long',
          'rewarm-short', 'mixed-long', 'mixed-short', 'cancel-peer', 'survivor')
WARM = ('isolated-short', 'rewarm-short', 'mixed-short', 'survivor')
OUTPUT_BUDGETS = {'short':128, 'long':128, 'flush_long':16, 'cancel_short':4096}
SOURCES = {'A': '2f6d9d6', 'B': '3c5ca10'}
BASE = 'http://127.0.0.1:18972'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_bytes(path, limit):
    with Path(path).open('rb') as stream:
        data = stream.read(limit + 1)
    require(len(data) <= limit, f'{Path(path).name}: size bound')
    return data


def load(path):
    return json.loads(read_bytes(path, JSON_LIMIT))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        os.chmod(path, 0o600)
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def relative_path(root, name):
    require(isinstance(name, str) and name and not Path(name).is_absolute(), 'relative artifact path required')
    path = (root / name).resolve()
    require(path.is_relative_to(root.resolve()) and '..' not in Path(name).parts, 'artifact path escapes root')
    return path


def rows(path, limit=TRACE_LIMIT, partial=False):
    """Bound lines and total bytes; only live-tail polling tolerates a partial EOF."""
    used = 0
    with Path(path).open('rb') as stream:
        while True:
            line = stream.readline(FRAME_LIMIT + 1)
            if not line:
                return
            used += len(line)
            require(used <= limit and len(line) <= FRAME_LIMIT, 'trace size/frame bound')
            if not line.endswith(b'\n'):
                require(partial, 'partial trace frame')
                return
            row = json.loads(line)
            require(isinstance(row, dict) and isinstance(row.get('event'), dict), 'invalid trace wrapper')
            require(isinstance(row.get('monotonic_ns'), int), 'missing monotonic receipt')
            yield row


def public_receipt(raw):
    """Derive authoritative public content/usage/stop from saved SSE frames."""
    kinds = []; usage = {}; content = {}; chunks = []; ids = []; stop = None
    for row in raw:
        e = row['event']; kind = e.get('type'); kinds.append(kind)
        require('message_stop' not in kinds[:-1], 'public event after stop')
        require(kind != 'error', 'SSE error')
        if kind == 'message_start':
            ids.append(e['message']['id']); usage.update(e['message'].get('usage', {}))
        elif kind == 'message_delta':
            usage.update(e.get('usage', {})); stop = e.get('delta', {}).get('stop_reason')
        elif kind == 'content_block_delta':
            delta = e.get('delta', {})
            field = {'text_delta':'text', 'thinking_delta':'thinking', 'input_json_delta':'partial_json'}.get(delta.get('type'))
            if field and delta.get(field):
                key = str(e.get('index')) + ':' + field
                content[key] = content.get(key, '') + delta[field]; chunks.append(row['monotonic_ns'])
    require(len(ids) == 1 and chunks, 'missing/duplicate public join or content')
    return {'message_id':ids[0], 'usage':usage, 'content':content, 'content_sha256':digest(json.dumps(content, sort_keys=True, ensure_ascii=False).encode()),
            'chunk_times_ns':chunks, 'stop_reason':stop, 'terminal_ns':raw[-1]['monotonic_ns'] if kinds[-1] == 'message_stop' else None,
            'starts':kinds.count('message_start'), 'stops':kinds.count('message_stop'), 'deltas':kinds.count('message_delta')}


def native_receipt(raw, mid):
    selected = [r for r in raw if r['event'].get('request_id') == mid]
    require(selected, mid + ': missing native join')
    for row in selected:
        require(row['event'].get('schema_version') == 3, 'native schema mismatch')
    groups = {k:[r for r in selected if r['event']['event'] == k] for k in ('accepted','prefilled','token','yield','done','rejected','progress')}
    require(len(groups['accepted']) == len(groups['done']) == 1 and not groups['rejected'], mid + ': missing/duplicate native join')
    require(len(groups['prefilled']) == 1 and groups['token'], mid + ': missing/duplicate prefill or tokens')
    accepted = groups['accepted'][0]; terminal = groups['done'][0]
    require(all(accepted['monotonic_ns'] <= r['monotonic_ns'] <= terminal['monotonic_ns'] for r in selected), mid + ': native event outside lifetime')
    tokens = [r['event']['token'] for r in groups['token']]
    require(terminal['event']['completion_tokens'] == len(tokens), mid + ': native token count')
    require(terminal['event'].get('reused') == groups['prefilled'][0]['event'].get('reused'), mid + ': native reuse disagreement')
    return {'tokens':tokens,'terminal':terminal['event'], 'accepted_ns':accepted['monotonic_ns'], 'terminal_ns':terminal['monotonic_ns'],
            'first_token_ns':groups['token'][0]['monotonic_ns'], 'prefilled_ns':groups['prefilled'][0]['monotonic_ns'], 'prefilled':groups['prefilled'][0]['event'], 'yields':groups['yield'],
            'token_times_ns':[r['monotonic_ns'] for r in groups['token']], 'progress':groups['progress']}


def health_valid(h, idle=False):
    r = h['resident']
    require(h['status'] == 'ok' and h['backend_failure'] is None, 'unhealthy endpoint')
    require(h['max_positions'] == r['capacity'] == 1048576 and r['slot_count'] == 4 and r['quantum'] == 4096 and r['prefill_duty_percent'] == 50, 'health configuration mismatch')
    if idle:
        require(all(r[k] == 0 for k in ('active','queued','cancelling')), 'endpoint not idle')


def operating_assessment(path, case):
    errors = []; metrics = []
    try:
        op = load(path / 'operating.json')
        require(op['schema_version'] == 1 and op['hardware'] is True and op['case'] == case, 'operating manifest identity')
        names = ('prepare-rank0.json','prepare-rank1.json','result-rank0.json','result-rank1.json','ready-health.json','run-summary.json','telemetry.jsonl')
        files = {}
        for name in names:
            ref = op['artifacts'][name]; source = relative_path(path,ref['file'])
            data = read_bytes(source, TRACE_LIMIT if name == 'telemetry.jsonl' else JSON_LIMIT)
            require(digest(data) == ref['sha256'], name + ': operating digest mismatch')
            files[name] = data
        run = json.loads(files['run-summary.json'])
        require(run['run_error'] is None and run['both_ranks_stopped'] is True and run['phases'] == {'cached-first':0}, 'operating run/phase failure')
        health_valid(json.loads(files['ready-health.json']))
        shutdown = []
        telemetry = []
        for line in files['telemetry.jsonl'].splitlines():
            require(len(line) <= FRAME_LIMIT, 'telemetry frame bound')
            telemetry.append(json.loads(line))
        for rank in (0,1):
            d = json.loads(files[f'result-rank{rank}.json']); state = d['state']
            require(state['Running'] is False and state['OOMKilled'] is False and state['ExitCode'] == 0, 'unclean native shutdown')
            matches = re.findall(r'closed: proof=(\d+) successful_steps=(\d+) failed_steps=(\d+)', d['stderr_tail'])
            require(len(matches) == 1 and matches[0][2] == '0', 'missing/duplicate/failed closed proof')
            shutdown.append(matches[0])
            base = json.loads(files[f'prepare-rank{rank}.json'])['baseline']
            samples = [r['sample'] for r in telemetry if r['rank'] == rank]
            require(samples, 'missing rank telemetry')
            for sample in [base]+samples:
                require(sample['boot_id'] == base['boot_id'], 'telemetry boot changed')
                require(sample['links'] and all(v == '1' for v in sample['links'].values()), 'telemetry link down')
                require(all(isinstance(sample[k],(int,float)) and math.isfinite(sample[k]) for k in ('temperature_c','sm_mhz','mem_available')), 'invalid telemetry metrics')
                require(0 < sample['temperature_c'] < 85 and sample['sm_mhz'] > 0 and sample['mem_available'] >= 8*2**30, 'temperature/frequency/memory limits')
                for key in ('hw_thermal_counter','sw_thermal_counter'):
                    require(int(sample['thermal'][key].split()[0]) == int(base['thermal'][key].split()[0]), 'thermal counter changed')
            metrics.append({'rank':rank,'samples':len(samples),'max_temperature_c':max(s['temperature_c'] for s in samples),
                            'min_sm_mhz':min(s['sm_mhz'] for s in samples),'min_mem_available':min(s['mem_available'] for s in samples)})
        require(shutdown[0] == shutdown[1], 'paired closed proofs differ')
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        errors.append(str(exc))
    return not errors, errors, metrics


def assess_run(path: Path) -> dict:
    """Pure, fail-closed assessment: saved raw evidence, no network or mutation."""
    path = Path(path); errors = []; details = {}; result = {}; cancellation_retirement = None
    try:
        result = load(path / 'result.json')
        require(result['schema_version'] == 1 and result['variant'] in SOURCES and result['repetition'] in (1,2,3), 'case metadata')
        identity = result['identity']
        require(identity['frontend_build']['source_commit'].startswith(SOURCES[result['variant']]), 'frontend source mismatch')
        require(re.fullmatch('[0-9a-f]{64}', identity['frontend_sha256']) is not None, 'frontend hash missing')
        require(identity['positions_per_state'] == 1048576 and identity['native_manifest']['source_runtime_commit'].startswith('ff1a019'), 'native source/capacity mismatch')
        require(all(identity['native_environment'][key] == '0' for key in ('MIRAGE_V41_SPECULATE','MIRAGE_V41_PREFILL_OVERLAP','MIRAGE_V41_PREFILL_LOOKAHEAD')), 'speculation/overlap/lookahead enabled or unproved')
        require(identity['states'] == 4 and identity['quantum'] == 4096 and identity.get('prefill_duty_percent',identity.get('duty')) == 50, 'identity configuration mismatch')
        require(not result.get('failures'), 'runner preserved failures')
        require(load(path/'identity.json') == identity, 'saved raw identity mismatch')
        for key in ('short','long','flush_long','cancel_short'):
            item=result['fixtures'][key];body=read_bytes(relative_path(path,item['file']),BODY_LIMIT)
            require(digest(body) == item['sha256'], key+': saved frozen body digest')
            j=json.loads(body);require(j.get('stream') is True and j['max_tokens'] == OUTPUT_BUDGETS[key], key+': saved frozen stream/output budget')
            require(item['prompt_tokens'] == {'short':237,'long':16053,'flush_long':21,'cancel_short':237}[key], key+': saved frozen prompt count')
        a=json.loads(read_bytes(relative_path(path,result['fixtures']['cancel_short']['file']),BODY_LIMIT));a['max_tokens']=128
        require(a == json.loads(read_bytes(relative_path(path,result['fixtures']['short']['file']),BODY_LIMIT)), 'saved cancellation body differs beyond budget')
        for name in ('measure-http-cursors.py','observe-cursor-stdout.py'):
            require(digest(read_bytes(path/'helpers'/name,BODY_LIMIT)) == result['helper_sha256'][name], name+': saved helper hash mismatch')
        reqs = result['requests']; require(len(reqs) == len(LABELS) and {r['label'] for r in reqs} == set(LABELS), 'incomplete phases')
        require(len({r['message_id'] for r in reqs}) == len(reqs), 'duplicate public/native request identity')
        native = list(rows(relative_path(path,result['native_trace'])))
        service = read_bytes(relative_path(path,result['frontend_log']), TRACE_LIMIT).decode('utf-8')
        for r in reqs:
            label = r['label']; mid = r['message_id']; cancelled = label == 'cancel-peer'
            require(load(path/(label+'.json')) == r, label + ': phase result disagreement')
            p = public_receipt(list(rows(path/(label+'.sse.jsonl'), RESPONSE_LIMIT)))
            n = native_receipt(native,mid)
            for key in ('message_id','content','content_sha256','chunk_times_ns','terminal_ns'):
                require(p[key] == r[key], label + ': raw public '+key+' mismatch')
            require(r['http'] == 200 and not r['errors'], label + ': HTTP/client failure')
            require(r['started_ns'] <= p['chunk_times_ns'][0] <= r['ended_ns'], label + ': receipt timeline')
            require(math.isclose(r['elapsed_s'], (r['ended_ns']-r['started_ns'])/1e9, abs_tol=1e-9) and math.isclose(r['first_content_sse_s'], (p['chunk_times_ns'][0]-r['started_ns'])/1e9, abs_tol=1e-9), label + ': timing summary mismatch')
            expected_key = 'long' if label in ('isolated-long','mixed-long') else ('flush_long' if label=='flush-long' else ('cancel_short' if label=='cancel-peer' else 'short'))
            require(r['body_key'] == expected_key, label+': body role mismatch')
            fixture = result['fixtures'][r['body_key']]; prompt = fixture['prompt_tokens']
            require(r['body_sha256'] == fixture['sha256'], label + ': fixture digest')
            require(p['usage'].get('input_tokens',0) + p['usage'].get('cache_read_input_tokens',0) + p['usage'].get('cache_creation_input_tokens',0) == prompt, label + ': prompt count')
            require(n['prefilled']['position'] == prompt, label + ': native prompt count')
            reused = n['prefilled'].get('reused')
            require(isinstance(reused,int) and 0 <= reused < prompt and reused == p['usage'].get('cache_read_input_tokens',0), label + ': reuse mismatch')
            if label in WARM:
                require(reused == prompt - 1, label + ': missing/wrong warm reuse')
            if cancelled:
                require(r.get('cancelled_intentionally') is True and p['stops'] == p['deltas'] == 0 and n['terminal']['stop'] == 'cancelled', 'intentional cancellation completion invalid')
            else:
                require(r['passed'] is True and p['stops'] == p['deltas'] == 1 and p['usage'] == r['usage'] and p['stop_reason'] == r['stop_reason'], label + ': public completion invalid')
                require(p['usage']['output_tokens'] == len(n['tokens']) == OUTPUT_BUDGETS[expected_key] and n['terminal']['stop'] in ('max_new_tokens','eos'), label + ': output count/stop mismatch')
                require((p['stop_reason'], n['terminal']['stop']) in (('max_tokens','max_new_tokens'),('end_turn','eos')), label + ': stop disagreement')
            require(n['terminal'].get('position') == prompt + len(n['tokens']) - (1 if n['terminal']['stop']=='max_new_tokens' else 0) if not cancelled else isinstance(n['terminal'].get('position'),int), label + ': native terminal position')
            require(isinstance(n['terminal'].get('digest'),str) and bool(n['terminal']['digest']), label + ': native terminal digest')
            summaries = [line for line in service.splitlines() if re.match(r'\[mirage\] '+re.escape(mid)+r' anthropic ',line)]
            require(len(summaries) == 1, label + ': missing/duplicate service join')
            fields = dict(re.findall(r'(\w+)=([^ ]+)', summaries[0]))
            generated = int(fields['generated'])
            require(int(fields['prompt']) == prompt and int(fields['cached']) == reused and (0 <= generated <= len(n['tokens']) if cancelled else generated == len(n['tokens'])), label + ': service count mismatch')
            require(summaries[0].endswith('cancelled: client disconnected' if cancelled else 'ok'), label + ': service outcome')
            times = n['token_times_ns']; gaps = [(b-a)/1e9 for a,b in zip(times,times[1:])]
            details[label] = {'public':p,'native':n,'body_sha256':r['body_sha256'],'elapsed_s':r['elapsed_s'],'warm_ttft_s':r['first_content_sse_s'],
                              'native_accepted_to_first_token_s':(times[0]-n['accepted_ns'])/1e9,'native_gap_max_s':max(gaps,default=None), 'native_gap_p50_s':statistics.median(gaps) if gaps else None}
        for left,right in (('isolated-short','mixed-short'),('isolated-short','survivor'),('isolated-long','mixed-long')):
            a = details[left]; b = details[right]
            require(all(a['public'][k] == b['public'][k] for k in ('content','stop_reason')) and a['public']['usage']['output_tokens'] == b['public']['usage']['output_tokens'], right + ': isolated public output mismatch')
            require(a['native']['tokens'] == b['native']['tokens'] and all(a['native']['terminal'][k] == b['native']['terminal'][k] for k in ('position','digest','stop','completion_tokens')), right + ': isolated native output mismatch')
        short = details['mixed-short']['native']; long = details['mixed-long']['native']; trigger = result['trigger']
        partial = [r for r in long['yields'] if 0 < r['event']['position'] < result['fixtures']['long']['prompt_tokens'] and r['monotonic_ns'] < long['first_token_ns']]
        require(partial and trigger['long_message_id'] == next(r['message_id'] for r in reqs if r['label']=='mixed-long'), 'missing genuine partial-prefill Yield')
        first = partial[0]
        require(first['monotonic_ns'] == trigger['yield_ns'] and first['event']['position'] == trigger['position'], 'trigger not first partial Yield')
        require(trigger['submitted_ns'] == next(r['started_ns'] for r in reqs if r['label']=='mixed-short'), 'trigger submission receipt mismatch')
        require(trigger['submitted_ns'] < long['prefilled_ns'], 'warm submission missed partial-prefill coverage')
        require(trigger['yield_ns'] <= trigger['submitted_ns'] <= short['accepted_ns'] < long['terminal_ns'], 'warm admission not during long request')
        require(not any(y['monotonic_ns'] < short['first_token_ns'] for y in short['yields']), 'short replay Yield before first token')
        require(long['prefilled']['reused'] < result['fixtures']['long']['prompt_tokens'] - 1, 'long not cold/partial at mixed start')
        c = result['cancellation']; peer = details['cancel-peer']; survivor = details['survivor']
        require(isinstance(c,dict) and all(type(c[key]) is int and c[key] >= 0 for key in ('close_started_ns','closed_ns','retired_ns')), 'invalid cancellation receipts')
        require(c['close_started_ns'] <= c['closed_ns'] <= c['retired_ns'] and c['close_started_ns'] <= peer['native']['terminal_ns'] <= c['retired_ns'], 'cancellation timeline')
        polls = load(path/'cancellation-health-polls.json')
        require(polls and polls[-1]['monotonic_ns'] == c['retired_ns'] and all(c['closed_ns'] <= r['monotonic_ns'] for r in polls), 'cancellation raw retirement receipt')
        health_valid(polls[-1]['health'])
        require(polls[-1]['health']['resident']['cancelling'] == 0 and polls[-1]['health']['stats']['cancelled'] == result['initial_health']['stats']['cancelled']+1, 'cancellation health retirement unproved')
        require(all(sum(t < c['close_started_ns'] for t in d['public']['chunk_times_ns']) >= 2 for d in (peer,survivor)) and survivor['public']['terminal_ns'] > c['closed_ns'], 'two active streams not progressing at cancellation')
        health_valid(result['both_active_health']); require(result['both_active_health']['resident']['active'] >= 2, 'two active requests unproved')
        health_valid(result['initial_health'],True); health_valid(result['final_health'],True)
        delta = {k:result['final_health']['stats'][k]-result['initial_health']['stats'][k] for k in ('requests','completed','cancelled','failed','desyncs','sampling_mismatches')}
        require(delta['requests'] == delta['completed'] == len(reqs) and delta['cancelled'] == 1 and all(delta[k] == 0 for k in ('failed','desyncs','sampling_mismatches')), 'completed includes cancellation; invalid retirement accounting')
        cancellation_retirement = (c['retired_ns']-c['close_started_ns'])/1e9
    except (ValueError, KeyError, TypeError, IndexError, OSError, OverflowError) as exc:
        errors.append(str(exc))
    operating, op_errors, op_metrics = operating_assessment(path,result.get('case'))
    return {'passed':not errors,'correctness_passed':not errors,'errors':errors,'operating_checks_passed':operating,'operating_errors':op_errors,'operating_metrics':op_metrics,
            'variant':result.get('variant'),'repetition':result.get('repetition'),'identity':result.get('identity'), 'requests':details,
            'cancellation_retirement_s':cancellation_retirement,
            'deployment_accepted':False,'scope':'short saved-evidence correctness; CPU fixtures do not prove hardware performance'}


def compare_runs(paths: list[Path]) -> dict:
    assessed = [assess_run(p) for p in paths]; errors = []
    expected = [('A',1),('B',1),('B',2),('A',2),('A',3),('B',3)]
    if [(a['variant'],a['repetition']) for a in assessed] != expected:
        errors.append('need all six repetitions in predeclared A1,B1,B2,A2,A3,B3 order')
    if not all(a['passed'] for a in assessed):
        errors.append('one or more runs failed correctness/coverage')
    if not errors:
        reference = assessed[0]['requests']
        for a in assessed[1:]:
            for label in LABELS:
                x,y = reference[label],a['requests'][label]
                if label == 'cancel-peer':
                    if (x['body_sha256'] != y['body_sha256']
                        or any(x['public']['usage'].get(k,0) != y['public']['usage'].get(k,0) for k in ('input_tokens','cache_read_input_tokens','cache_creation_input_tokens'))
                        or any(x['native']['prefilled'][k] != y['native']['prefilled'][k] for k in ('position','reused'))):
                        errors.append(f'{a["variant"]}{a["repetition"]}/{label}: across-run preparation mismatch')
                    continue
                if (x['body_sha256'] != y['body_sha256'] or any(x['public'][k] != y['public'][k] for k in ('content','usage','stop_reason'))
                    or x['native']['tokens'] != y['native']['tokens'] or any(x['native']['terminal'][k] != y['native']['terminal'][k] for k in ('position','digest','stop','completion_tokens','reused'))):
                    errors.append(f'{a["variant"]}{a["repetition"]}/{label}: across-run public/native mismatch')
    samples = {v:{'warm_ttft_s':[],'long_elapsed_s':[],'native_accepted_to_first_token_s':[],'cancellation_retirement_s':[]} for v in SOURCES}
    for a in assessed:
        if a['passed']:
            v = samples[a['variant']]; v['warm_ttft_s'].append(a['requests']['mixed-short']['warm_ttft_s']);v['long_elapsed_s'].append(a['requests']['mixed-long']['elapsed_s'])
            v['native_accepted_to_first_token_s'].append(a['requests']['mixed-short']['native_accepted_to_first_token_s']);v['cancellation_retirement_s'].append(a['cancellation_retirement_s'])
    improvement = regression = None; thresholds = False
    if not errors:
        improvement = 1-statistics.median(samples['B']['warm_ttft_s'])/statistics.median(samples['A']['warm_ttft_s'])
        regression = statistics.median(samples['B']['long_elapsed_s'])/statistics.median(samples['A']['long_elapsed_s'])-1
        thresholds = improvement >= .20-1e-12 and regression <= .10+1e-12 and all(t <= 1. for s in samples.values() for t in s['cancellation_retirement_s'])
    operating = len(assessed) == 6 and all(a['operating_checks_passed'] for a in assessed)
    return {'passed':not errors,'correctness_passed':not errors,'errors':errors,'samples':samples,'runs':assessed,
            'median_warm_ttft_improvement':improvement,'median_long_elapsed_regression':regression,'performance_thresholds_passed':thresholds,
            'operating_checks_passed':operating,'performance_win':not errors and thresholds and operating,'deployment_accepted':False,
            'thresholds':{'warm_ttft_improvement_min':.20,'long_elapsed_regression_max':.10,'cancellation_retirement_max_s':1.}}


def import_helper(path):
    spec = importlib.util.spec_from_file_location('cached_first_frozen_measurement', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DeadlineConnections:
    """A watchdog interrupts stalled frozen-helper readline at the case deadline."""
    def __init__(self, deadline):
        self.deadline = deadline; self.connections = []; self.lock = threading.Lock()
        self.sockets = []
        self.stop = threading.Event(); self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def add(self, connection):
        with self.lock:
            self.connections.append(connection)

    def add_response(self, response):
        sock = getattr(getattr(getattr(response,'fp',None),'raw',None),'_sock',None)
        if sock:
            with self.lock:
                self.sockets.append(sock)

    def close_all(self):
        with self.lock:
            for sock in self.sockets:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            for c in self.connections:
                if c.sock:
                    try:
                        c.sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                c.close()

    def watch(self):
        if not self.stop.wait(max(0,self.deadline-time.monotonic())):
            self.close_all()

    def finish(self):
        self.stop.set(); self.close_all(); self.thread.join(timeout=1)


def remaining(deadline):
    value = deadline-time.monotonic()
    require(value > 0, 'total case deadline')
    return value


def health(base, deadline):
    # BASE is fixed in the public CLI; tests inject a local fake server internally.
    from urllib.parse import urlsplit
    endpoint = urlsplit(base)
    c = http.client.HTTPConnection(endpoint.hostname, endpoint.port, timeout=min(3,remaining(deadline)))
    try:
        c.request('GET','/healthz'); response = c.getresponse()
        require(response.status == 200, 'health HTTP status')
        data = response.read(JSON_LIMIT+1);require(len(data) <= JSON_LIMIT, 'health response bound')
        return json.loads(data)
    finally:
        c.close()


def wait_for(predicate, deadline, message):
    while remaining(deadline):
        value = predicate()
        if value:
            return value
        time.sleep(min(.02,remaining(deadline)))
    raise TimeoutError(message)


def live_public(path):
    if not path.exists():
        return None
    raw = list(rows(path, RESPONSE_LIMIT, partial=True))
    if not raw:
        return None
    # Partial observations before first content are expected while preparing.
    if not any(r['event'].get('type') == 'content_block_delta' for r in raw):
        return {'message_id':next((r['event']['message']['id'] for r in raw if r['event'].get('type')=='message_start'),None), 'chunk_times_ns':[], 'terminal_ns':None}
    return public_receipt(raw)


def cancel_capture(case, base, out, deadline, close_signal, connections):
    """Bounded two-chunk prefix, continuing to drain until coordinator disconnects."""
    from urllib.parse import urlsplit
    endpoint = urlsplit(base)
    c = http.client.HTTPConnection(endpoint.hostname,endpoint.port,timeout=remaining(deadline));connections.add(c)
    result = {'label':case['label'],'body_sha256':digest(case['body_bytes']),'body_key':'cancel_short','http':None,'errors':[],
              'started_ns':time.monotonic_ns(),'cancelled_intentionally':True,'passed':False}
    response = None; raw = []; data = []; total = frame = 0
    closed = threading.Event()
    def closer():
        close_signal.wait(max(0,deadline-time.monotonic()))
        result['close_started_ns'] = time.monotonic_ns()
        sock = c.sock or getattr(getattr(getattr(response,'fp',None),'raw',None),'_sock',None)
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        c.close();result['closed_ns'] = time.monotonic_ns();closed.set()
    closer_thread = threading.Thread(target=closer,daemon=True)
    try:
        headers = {'Content-Type':'application/json','Accept':'text/event-stream','x-claude-code-session-id':case['affinity'],'x-claude-code-request-class':'main'}
        key = os.environ.get('MIRAGE_QUALIFICATION_API_KEY')
        if key:
            headers['x-api-key'] = key
        c.request('POST','/v1/messages',case['body_bytes'],headers);response=c.getresponse();result['http']=response.status;connections.add_response(response)
        require(response.status == 200 and response.getheader('Content-Type','').startswith('text/event-stream'), 'cancellation response invalid')
        closer_thread.start()
        with (out/(case['label']+'.sse.jsonl')).open('x') as trace:
            os.chmod(trace.name,0o600)
            while not closed.is_set():
                remaining(deadline);line=response.readline(FRAME_LIMIT+1)
                if not line:
                    require(close_signal.is_set(), 'cancel stream ended before close');break
                total += len(line);frame += len(line)
                require(len(line)<=FRAME_LIMIT and frame<=FRAME_LIMIT and total<=RESPONSE_LIMIT, 'cancel SSE bound')
                if line in (b'\n',b'\r\n'):
                    frame=0
                    if not data:
                        continue
                    e=json.loads(b'\n'.join(data));data=[]
                    row={'monotonic_ns':time.monotonic_ns(),'wall_ns':time.time_ns(),'event':e}
                    raw.append(row);trace.write(json.dumps(row)+'\n');trace.flush()
                    require(e.get('type') not in ('error','message_stop'), 'cancel stream errored/completed before close')
                elif line.startswith(b'data:'):
                    data.append(line[5:].lstrip(b' ').rstrip(b'\r\n'))
        require(close_signal.is_set(), 'unrequested disconnect')
    except Exception as exc:
        if not close_signal.is_set():
            result['errors'].append({'client':type(exc).__name__,'message':str(exc)})
    finally:
        close_signal.set()
        if closer_thread.ident:
            closer_thread.join(timeout=max(.01,deadline-time.monotonic()))
        if response:
            response.close()
        c.close();result.setdefault('closed_ns',time.monotonic_ns());result.setdefault('close_started_ns',result['closed_ns'])
        result['ended_ns']=time.monotonic_ns()
        try:
            receipt=public_receipt(raw);result.update({k:v for k,v in receipt.items() if k not in ('starts','stops','deltas')})
        except (ValueError,KeyError,IndexError) as exc:
            result['errors'].append({'client':str(exc)})
        result['elapsed_s']=(result['ended_ns']-result['started_ns'])/1e9
        result['first_content_sse_s']=(result['chunk_times_ns'][0]-result['started_ns'])/1e9 if result.get('chunk_times_ns') else None
        save(out/(case['label']+'.json'),result)
    return result


def run(root: Path, case_name: str, case_timeout=180., base=BASE) -> dict:
    """9 requests, fresh owned gate, fixed public endpoint, all partial evidence kept."""
    root = Path(root).resolve()
    require(re.fullmatch(r'[a-zA-Z0-9_-]{1,80}',case_name), 'safe case filename required')
    require(0 < case_timeout <= 240, 'case timeout must be in (0,240]')
    gate = root/('gate-'+case_name);out=gate/'cached-first';out.mkdir(mode=0o700)
    deadline=time.monotonic()+case_timeout;connections=DeadlineConnections(deadline)
    result={'schema_version':1,'case':case_name,'requests':[],'failures':[],'started_wall_ns':time.time_ns(), 'native_trace':'native.jsonl','frontend_log':'frontend.log'}
    close_signal=threading.Event();pool=cf.ThreadPoolExecutor(max_workers=2)
    try:
        fixture_dir=root/'cached-first-fixtures';manifest=load(fixture_dir/'manifest.json')
        require(manifest['schema_version']==1, 'fixture schema')
        result.update(manifest['cases'][case_name]);result['fixtures']={k:dict(v) for k,v in manifest['bodies'].items()};result['helper_sha256']={}
        (out/'helpers').mkdir(mode=0o700);(out/'fixtures').mkdir(mode=0o700)
        for name in ('measure-http-cursors.py','observe-cursor-stdout.py'):
            data=read_bytes(root/name,BODY_LIMIT)
            require(digest(data)==manifest['helper_sha256'][name],name+': frozen helper hash mismatch')
            result['helper_sha256'][name]=digest(data)
            (out/'helpers'/name).write_bytes(data)
        result['identity']=load(gate/'identity.json')
        save(out/'identity.json',result['identity'])
        ident=result['identity'];require(ident['frontend_build']['source_commit'].startswith(SOURCES[result['variant']]), 'wrong frontend source')
        bodies={}
        for key in ('short','long','flush_long','cancel_short'):
            entry=manifest['bodies'][key];data=read_bytes(relative_path(fixture_dir,entry['file']),BODY_LIMIT)
            require(digest(data)==entry['sha256'],key+': fixture hash mismatch')
            body=json.loads(data);require(body.get('stream') is True and body['max_tokens']==OUTPUT_BUDGETS[key],key+': frozen output/stream budget')
            bodies[key]=data
            (out/'fixtures'/(key+'.json')).write_bytes(data);result['fixtures'][key]['file']='fixtures/'+key+'.json'
        require(manifest['bodies']['short']['prompt_tokens']==237 and manifest['bodies']['long']['prompt_tokens']==16053 and manifest['bodies']['cancel_short']['prompt_tokens']==237, 'frozen prompt counts')
        cancelled=json.loads(bodies['cancel_short']);cancelled['max_tokens']=128
        require(cancelled==json.loads(bodies['short']), 'cancel body changed beyond output budget')
        measurement=import_helper(root/'measure-http-cursors.py')
        # Give only this private imported module a tracked connection constructor.
        class TrackedHTTPConnection(http.client.HTTPConnection):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs);connections.add(self)
            def getresponse(self):
                response=super().getresponse();connections.add_response(response);return response
        class HTTPProxy:
            HTTPConnection=TrackedHTTPConnection
        class Proxy:
            client=HTTPProxy
        measurement.http=Proxy
        result['initial_health']=health(base,deadline);health_valid(result['initial_health'],True)
        owners={key:'cached-first-'+case_name+'-'+key for key in ('short','long','cancel')}
        def submit(label,key,owner):
            c={'label':label,'body_bytes':bodies[key],'affinity':owners[owner],'class':'main'}
            def measured():
                r=measurement.measure(c,base,out,remaining(deadline),threading.Barrier(1));r['body_key']=key;r['affinity']=owners[owner]
                # Frozen helper writes its raw result; enrich with body role once done.
                (out/(label+'.json')).write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n')
                return r
            return pool.submit(measured)
        for label,key,owner in (('seed-short','short','short'),('isolated-short','short','short'),('isolated-long','long','long'),('flush-long','flush_long','long'),('rewarm-short','short','short')):
            r=submit(label,key,owner).result(timeout=remaining(deadline));result['requests'].append(r)
            require(r['passed'],label+': public request failed')
            if label in WARM:
                require(r['usage'].get('cache_read_input_tokens')==manifest['bodies']['short']['prompt_tokens']-1,label+': cache not warm')
        health_valid(health(base,deadline),True)
        watermark = list(rows(gate/'native-trace.jsonl',partial=True))
        previous_ids = {row['event'].get('request_id') for row in watermark}
        long_future=submit('mixed-long','long','long')
        def partial_yield():
            observed=list(rows(gate/'native-trace.jsonl',partial=True))
            accepted=[row for row in observed if row['event'].get('event')=='accepted' and row['event'].get('request_id') not in previous_ids]
            require(len(accepted)<=1, 'ambiguous new native admission after idle watermark')
            if not accepted:
                require(not long_future.done(),'long ended without native admission');return None
            mid=accepted[0]['event']['request_id']
            owned=[row for row in observed if row['event'].get('request_id')==mid]
            partial=[row for row in owned if row['event'].get('event')=='yield' and 0<row['event'].get('position',0)<manifest['bodies']['long']['prompt_tokens']]
            if partial:
                require(not any(row['event'].get('event') in ('token','prefilled','done','rejected') for row in owned), 'long prefill ended before warm submission')
                require(not long_future.done(),'long completed before warm submission')
                row=partial[0]
                return {'long_message_id':mid,'yield_ns':row['monotonic_ns'],'position':row['event']['position']}
            require(not long_future.done(),'long completed without partial Yield');return None
        result['trigger']=wait_for(partial_yield,deadline,'no native partial Yield')
        short_future=submit('mixed-short','short','short')
        short=short_future.result(timeout=remaining(deadline));result['trigger']['submitted_ns']=short['started_ns'];result['requests'].append(short)
        result['requests'].append(long_future.result(timeout=remaining(deadline)))
        peer_case={'label':'cancel-peer','body_bytes':bodies['cancel_short'],'affinity':owners['cancel']}
        peer_future=pool.submit(cancel_capture,peer_case,base,out,deadline,close_signal,connections)
        def peer_started():
            p=live_public(out/'cancel-peer.sse.jsonl')
            require(not peer_future.done(),'peer ended before cancellation coverage')
            return p and len(p['chunk_times_ns'])>=2
        wait_for(peer_started,deadline,'peer no two chunks')
        survivor_future=submit('survivor','short','short')
        def both_progress():
            p=live_public(out/'survivor.sse.jsonl')
            require(not peer_future.done() and not survivor_future.done(),'stream completed before two-active cancellation')
            if p and len(p['chunk_times_ns'])>=2:
                h=health(base,deadline);health_valid(h)
                if h['resident']['active']>=2:
                    return h
            return None
        result['both_active_health']=wait_for(both_progress,deadline,'no two active content streams')
        close_signal.set();peer=peer_future.result(timeout=remaining(deadline));result['requests'].append(peer)
        polls=[]
        def retirement():
            h=health(base,deadline);stamp=time.monotonic_ns();polls.append({'monotonic_ns':stamp,'health':h})
            return stamp if h['stats']['cancelled']==result['initial_health']['stats']['cancelled']+1 and h['resident']['cancelling']==0 else None
        retired=wait_for(retirement,deadline,'cancellation retirement timeout')
        save(out/'cancellation-health-polls.json',polls)
        result['cancellation']={k:peer[k] for k in ('close_started_ns','closed_ns')};result['cancellation']['retired_ns']=retired
        result['requests'].append(survivor_future.result(timeout=remaining(deadline)))
        result['final_health']=health(base,deadline)
    except Exception as exc:
        result['failures'].append({'type':type(exc).__name__,'message':str(exc)})
        save(out/'failure.json',result['failures'][-1])
    finally:
        close_signal.set();connections.close_all();pool.shutdown(wait=True,cancel_futures=True);connections.finish()
        # Observer/service logs are owned by root. Snapshot bounded raw evidence.
        for source,name in ((gate/'native-trace.jsonl','native.jsonl'),(gate/'frontend.log','frontend.log')):
            try:
                data=read_bytes(source,TRACE_LIMIT)
                with (out/name).open('xb') as stream:
                    os.chmod(stream.name,0o600);stream.write(data)
            except (ValueError,OSError) as exc:
                result['failures'].append({'snapshot':name,'message':str(exc)})
        # Preserve any completed worker receipts omitted by an interrupted phase.
        known={r['label'] for r in result['requests']}
        for label in LABELS:
            if label not in known and (out/(label+'.json')).exists():
                result['requests'].append(load(out/(label+'.json')))
        result['ended_wall_ns']=time.time_ns();save(out/'result.json',result)
    assessment=assess_run(out);save(out/'request-assessment.json',assessment)
    return assessment


def main():
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    runner=commands.add_parser('run');runner.add_argument('--root',type=Path,required=True);runner.add_argument('--case',required=True)
    runner.add_argument('--case-timeout',type=float,default=180)
    assessor=commands.add_parser('assess');assessor.add_argument('runs',type=Path,nargs='+');assessor.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='run':
        result=run(args.root,args.case,args.case_timeout)
    else:
        result=assess_run(args.runs[0]) if len(args.runs)==1 else compare_runs(args.runs);save(args.out,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('requests','runs')},indent=2))
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
