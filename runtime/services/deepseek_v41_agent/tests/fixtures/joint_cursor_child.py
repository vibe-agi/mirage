"""Bounded schema4 response faults over real pipes; never used by production."""
import json
import os
import sys

EVENT_BYTES = 65536
JOINT_EVENT_COUNT = 65
JOINT_EVENT_BYTES = EVENT_BYTES * JOINT_EVENT_COUNT
DIGEST = 'cbf29ce484222325'
mode = sys.argv[1]
caps = dict(model='cpu', vocab_size=100, slots=[dict(max_positions=64)] * 3,
            rollback='exact', prefill_chunk=4, sampling=True, rollback_points=True,
            fork=True, cursor_protocol=2, max_active=3, max_advance_tokens=32768,
            command_bytes=16777216, event_bytes=EVENT_BYTES, event_count=8,
            joint_max_rows=3, joint_inputs_per_row=1, joint_event_count=JOINT_EVENT_COUNT)


def emit(event):
    wire = json.dumps(event, separators=(',', ':')) + '\n'
    # Exercise fragmented reads, including the valid early result row.
    for offset in range(0, len(wire), 13):
        sys.stdout.write(wire[offset:offset + 13])
        sys.stdout.flush()


def hold(eof=False):
    if eof:
        # Keep the process alive so EOF, rather than child.wait(), wins.
        sys.stdout.flush()
        os.close(sys.stdout.fileno())
    sys.stdin.read()  # Transport owns the timeout, kill and reap.
    sys.exit()


emit(dict(schema_version=4, event='backend_ready', capabilities=caps))
assert json.loads(sys.stdin.readline()) == dict(
    schema_version=4, op='hello', sequence=1, capabilities=caps)
emit(dict(schema_version=4, event='hello_ack', sequence=1))
live = {}
sequence = 1
try:
    for line in sys.stdin:
        command = json.loads(line)
        sequence += 1
        assert command['sequence'] == sequence and command['schema_version'] == 4
        if command['op'] == 'begin':
            rid = command['request_id']
            assert rid not in live
            live[rid] = dict(slot=command['slot'], revision=1, generation=1,
                             position=0, digest=DIGEST)
            emit(dict(schema_version=4, event='accepted', sequence=sequence,
                      request_id=rid, slot=live[rid]['slot']))
        elif command['op'] == 'advance':
            assert command['yield_before_draw'] is True
            rid = command['request_id']
            live[rid]['revision'] += 1
            authority = {key: value for key, value in live[rid].items() if key != 'slot'}
            emit(dict(schema_version=4, event='yield', sequence=sequence,
                      request_id=rid, slot=live[rid]['slot'], position=0,
                      digest=DIGEST, joint_authority=authority))
        else:
            assert command['op'] == 'advance_joint'
            rows = command['rows']
            assert [row['request_id'] for row in rows] == ['a', 'b', 'c']
            for row in rows:
                state = live[row['request_id']]
                assert row['authority'] == {key: value for key, value in state.items()
                                            if key != 'slot'}

            def result(row, boundary=True):
                rid = row['request_id']
                state = live[rid]
                base = dict(schema_version=4, sequence=sequence, request_id=rid,
                            slot=state['slot'])
                if state['position'] == 0:
                    emit(dict(base, event='prefilled', reused=0, position=1))
                emit(dict(base, event='token', token=7 + state['slot']))
                if boundary:
                    state['revision'] += 1
                    state['position'] += 1
                    authority = {key: value for key, value in state.items() if key != 'slot'}
                    emit(dict(base, event='yield', position=state['position'],
                              digest=DIGEST, joint_authority=authority))

            result(rows[0])  # Every negative mode follows a complete valid early row.
            if mode == 'duplicate_row':
                result(rows[0])
                hold()
            if mode == 'reordered_row':
                result(rows[2])
                hold()
            if mode == 'oversized_frame':
                sys.stdout.write(' ' * (EVENT_BYTES + 1) + '\n')
                sys.stdout.flush()
                hold()
            if mode in ('excess_events', 'excess_payload'):
                event = dict(schema_version=4, event='progress', sequence=sequence,
                             request_id='b', slot=live['b']['slot'], position=0)
                wire = json.dumps(event, separators=(',', ':'))
                if mode == 'excess_payload':
                    wire += ' ' * (EVENT_BYTES - len(wire))
                # Finite attack input exceeds 65 frames, and in the padded case
                # 4,259,840 payload bytes. Earlier per-row guards may reject it.
                for _ in range(JOINT_EVENT_COUNT + 1):
                    sys.stdout.write(wire + '\n')
                    sys.stdout.flush()
                hold()
            result(rows[1])
            if mode.startswith('missing_boundary_'):
                result(rows[2], boundary=False)
                hold(eof=mode.endswith('_eof'))
            result(rows[2])
            if mode.startswith('missing_complete_'):
                hold(eof=mode.endswith('_eof'))
            complete = dict(schema_version=4, event='joint_complete', sequence=sequence,
                            request_ids=['a', 'b', 'c'])
            if mode == 'complete_reordered':
                complete['request_ids'] = ['a', 'c', 'b']
            elif mode == 'complete_duplicate':
                complete['request_ids'] = ['a', 'b', 'b']
            elif mode == 'complete_missing_member':
                complete['request_ids'] = ['a', 'b']
            elif mode == 'complete_sequence':
                complete['sequence'] += 1
            elif mode == 'complete_unknown_field':
                complete['extra'] = 0
            elif mode == 'complete_malformed_json':
                sys.stdout.write('{\n')
                sys.stdout.flush()
                hold()
            emit(complete)
            if mode != 'normal':
                hold()
except BrokenPipeError:
    # A guard can reject an oversized finite stream before its writer finishes.
    os._exit(0)
