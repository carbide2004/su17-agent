"""Check that both demo tasks produced independent, traceable SITL evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


def verify(path, exchange, tool):
    events = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not events:
        raise ValueError(f'{path.name}: empty audit')
    task_id = events[0]['task_id']
    if any(e['task_id'] != task_id or e['seq'] != i for i, e in enumerate(events, 1)):
        raise ValueError(f'{path.name}: invalid event ordering')
    start, end = events[0], events[-1]
    if start['event'] != 'task_started' or end['event'] != 'task_result':
        raise ValueError(f'{path.name}: task did not reach a result')
    first = next(e['context'] for e in events if e['event'] == 'model_request')
    if first['memory'] != {'observations': [], 'evidence': []} or first['attachment_frame_id'] is not None:
        raise ValueError(f'{path.name}: task did not start with empty memory')
    final = end['result']
    if final['status'] != 'completed' or not final['body'] or not final['body']['position_hold_confirmed']:
        raise ValueError(f'{path.name}: task not completed in confirmed position hold')
    refs = set(final['evidence_ids'])
    requests = {e['call_id']: e for e in events if e['event'] == 'tool_requested'}
    results = [e['result'] for e in events if e['event'] == 'tool_result' and e['result']['status'] == 'succeeded']
    captures = {r['evidence_id']: r for r in results if r['tool'] == 'observe'}
    for ident, record in captures.items():
        if re.fullmatch(r'[a-f0-9]{32}', ident) is None:
            raise ValueError('invalid SITL frame ID')
        meta = record['frame']
        raw = exchange / 'frames' / ident
        h = hashlib.sha256((raw / 'rgb.jpg').read_bytes()).hexdigest()
        if record.get('jpeg_sha256') != h:
            raise ValueError(f'{ident}: archived JPEG does not match the audit')
        if (raw / 'depth.f32le').stat().st_size != meta['width'] * meta['height'] * 4:
            raise ValueError(f'{ident}: depth shape does not match captured RGB')
        request_context = [e['context'] for e in events if e['event'] == 'model_request'
                           and e['context']['attachment_frame_id'] == ident]
        if not request_context:
            raise ValueError(f'{ident}: capture was not sent to the model')
        record['rgb_sha256'] = h
    if tool == 'measure':
        proof = next((r for r in results if r['tool'] == 'measure' and r['evidence_id'] in refs and r['frame_id'] in refs), None)
        if proof is None or proof['frame_id'] not in captures:
            raise ValueError(f'{path.name}: result lacks a cited measurement and its source frame')
        result = dict(measurement=proof, frame=captures[proof['frame_id']])
    else:
        actions = {r['action_id']: r for r in results if r['tool'] == 'look' and r.get('settled')}
        if len(actions) != 1 or not any(abs(a['actual_yaw_delta_deg'] + 20) <= 3 for a in actions.values()):
            raise ValueError(f'{path.name}: expected one confirmed turn of approximately -20 degrees')
        proof = next(((capture, actions[action]) for ident, capture in captures.items()
                      if ident in refs and (action := requests[capture['call_id']]['arguments'].get('after_action_id'))
                      in actions and capture['frame']['stamp_ns'] > actions[action]['finished_ns']), None)
        if proof is None:
            raise ValueError(f'{path.name}: result lacks a cited capture after the confirmed turn')
        result = dict(frame=proof[0], action=proof[1])
    return dict(task_id=task_id, user_instruction=start['instruction'], summary=final['summary'],
                flight_state=final['body'], **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    ex = args.run / 'mailbox'
    search = verify(args.run / 'search.jsonl', ex, 'measure')
    turn = verify(args.run / 'turn.jsonl', ex, 'look')
    if search['task_id'] == turn['task_id']:
        raise ValueError('the two tasks must have distinct task IDs')
    report = dict(passed=True, scope='simulator task and evidence linkage; semantic review is separate',
                  search=search, turn=turn)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')
    print('Verified two complete tasks, image evidence, measurement and post-turn capture.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
