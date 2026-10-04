"""Small real-pipe schema3 fixture; never used by production."""
import json
import os
import subprocess
import sys
import time

mode = sys.argv[1]
if mode == 'no_ready':
    time.sleep(5)
    sys.exit()
if mode == 'exit_held':
    subprocess.Popen(['python3', '-c', 'import time;time.sleep(.5)'])
    sys.exit(7)
if mode == 'partial':
    sys.stdout.write('{')
    sys.stdout.flush()
    sys.exit()
if mode == 'eof':
    sys.exit()
caps = dict(model='cpu', vocab_size=100, slots=[dict(max_positions=64)] * 2,
            rollback='exact', prefill_chunk=4, sampling=True, rollback_points=True,
            fork=True, cursor_protocol=1, max_active=2, max_advance_tokens=32768,
            command_bytes=16777216, event_bytes=65536, event_count=8)
def emit(e):
    wire = json.dumps(e, separators=(',', ':')) + '\n'
    # Real fragmented pipe writes, including handshake and terminals.
    for offset in range(0, len(wire), 13):
        sys.stdout.write(wire[offset:offset+13])
        sys.stdout.flush()
emit(dict(schema_version=3, event='backend_ready', capabilities=caps))
hello = json.loads(sys.stdin.readline())
assert hello == dict(schema_version=3, op='hello', sequence=1, capabilities=caps)
if mode == 'no_ack': time.sleep(5)
emit(dict(schema_version=3, event='hello_ack', sequence=2 if mode == 'bad_ack' else 1))
live = {}
sequence = 1
for line in sys.stdin:
    c = json.loads(line)
    sequence += 1
    assert c['sequence'] == sequence
    if mode == 'stall':
        time.sleep(5)
    if mode == 'slow':
        time.sleep(.05)
    if mode == 'exit_operation_held':
        subprocess.Popen(['python3', '-c', 'import time;time.sleep(.5)'])
        sys.exit(9)
    if mode == 'eof_operation': sys.exit()
    if mode == 'partial_operation':
        sys.stdout.write('{')
        sys.stdout.flush()
        sys.exit()
    rid = c['request_id']
    if c['op'] == 'begin':
        assert rid not in live
        live[rid] = c['slot']
    e = dict(schema_version=3, sequence=sequence, request_id=rid, slot=live[rid])
    if c['op'] == 'begin':
        e['event'] = 'accepted'
        if mode == 'wrong_id': e['request_id'] = 'bad'
        if mode == 'wrong_slot': e['slot'] = 1
        if mode == 'wrong_sequence': e['sequence'] += 1
        if mode == 'unknown': e['unknown'] = 1
        if mode == 'duplicate':
            sys.stdout.write(json.dumps(e)[:-1] + ',"slot":0}\n')
            sys.stdout.flush()
            continue
        if mode == 'oversize':
            for _ in range(66000): sys.stdout.write('x')
            sys.stdout.flush()
            continue
        if mode == 'nine':
            for _ in range(8): emit(dict(e, event='progress', position=0))
            emit(e)
            continue
        if mode == 'token_first':
            emit(dict(e, event='token', token=7))
            continue
        emit(e)
        if mode == 'duplicate_terminal': emit(e)
    elif c['op'] == 'advance':
        emit(dict(e, event='prefilled', reused=0, position=1))
        emit(dict(e, event='token', token=7))
        emit(dict(e, event='yield', position=1, digest='cbf29ce484222325',
                  **({'request_id': 'wrong'} if mode == 'invalid_boundary' else {})))
    else:
        emit(dict(e, event='done', stop='cancelled', position=1, reused=0,
                  digest='cbf29ce484222325', sampling=dict(temperature=0., top_p=1., top_k=0, seed=0),
                  forward_steps=1, completion_tokens=1))
        del live[rid]
