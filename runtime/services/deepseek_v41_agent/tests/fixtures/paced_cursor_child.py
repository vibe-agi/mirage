"""Controlled CPU stdio child: one valid partial prefill, then long pacing idle."""
import json
import os
import sys
import time

trace = sys.argv[1]
with open(trace + '.pid', 'w') as out:
    out.write(str(os.getpid()))
caps = dict(model='paced-cpu-fixture', vocab_size=1024,
            slots=[dict(max_positions=1048576)] * 2, rollback='exact',
            prefill_chunk=1, sampling=True, rollback_points=True, fork=True,
            cursor_protocol=1, max_active=2, max_advance_tokens=32768,
            command_bytes=16777216, event_bytes=65536, event_count=8)

def emit(event):
    print(json.dumps(event, separators=(',', ':')), flush=True)

def record(value):
    with open(trace, 'a') as out:
        out.write(value + '\n')

emit(dict(schema_version=3, event='backend_ready', capabilities=caps))
hello = json.loads(sys.stdin.readline())
assert hello == dict(schema_version=3, op='hello', sequence=1, capabilities=caps)
emit(dict(schema_version=3, event='hello_ack', sequence=1))
sequence = 1
live = {}
for line in sys.stdin:
    command = json.loads(line)
    sequence += 1
    assert command['sequence'] == sequence
    record(command['op'])
    rid = command['request_id']
    if command['op'] == 'begin':
        assert command['keep'] == 0 and command.get('fork_from') is None
        live[rid] = command
        emit(dict(schema_version=3, sequence=sequence, request_id=rid,
                  slot=command['slot'], event='accepted'))
    elif command['op'] == 'advance':
        request = live[rid]
        count = command['max_input_tokens']
        assert count < len(request['append']), 'regression must remain prefill-class'
        time.sleep(2)  # duty1 establishes at least a 198-second gap
        digest = 0xcbf29ce484222325
        for token in request['append'][:count]:
            for byte in token.to_bytes(4, 'little'):
                digest = ((digest ^ byte) * 0x100000001b3) & ((1 << 64) - 1)
        common = dict(schema_version=3, sequence=sequence, request_id=rid, slot=request['slot'])
        emit(dict(common, event='progress', position=count))
        emit(dict(common, event='yield', position=count, digest=f'{digest:016x}'))
        record('yield')
    else:
        raise AssertionError('no control operation may follow known failure/shutdown')
