"""Send fixed actions to a running SITL without a model, and print each receipt as JSON.

Example: drive_sitl.py MAILBOX look climb:0.4 climb:-0.4 turn:90 forward:0.3
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from su17_agent.sitl import SitlBody
from su17_agent.tools import Rejected, UnverifiedMotion


def parse(step):
    name, _, value = step.partition(':')
    if name in ('look', 'stop') and not value:
        return name, None
    if name in ('climb', 'forward', 'turn') and value:
        return name, float(value)
    raise argparse.ArgumentTypeError(f'invalid step: {step}')


async def act(body, name, value, number):
    if name == 'look':
        state = await body.state()
        frame = await body.observe(after_ns=state.stamp_ns, pose_epoch=state.pose_epoch)
        return frame.metadata()
    if name == 'stop':
        return asdict(await body.stop())
    action = f'd{number}'
    if name == 'climb':
        receipt = await body.climb(action_id=action, up_m=value)
    elif name == 'forward':
        receipt = await body.move(action_id=action, front_m=value)
    else:
        receipt = await body.turn(action_id=action, yaw_delta_deg=value)
    return asdict(receipt)


async def run(body, steps, ready_seconds, output, *, strict=False):
    state = await body.wait_ready(ready_seconds)
    print(json.dumps(dict(step='ready', state=asdict(state))), file=output, flush=True)
    for number, (name, value) in enumerate(steps):
        record = dict(step=name, value=value)
        try:
            record['result'] = await act(body, name, value, number)
        except (Rejected, UnverifiedMotion, TimeoutError) as exc:
            record.update(error=type(exc).__name__, detail=str(exc))
        state = await body.state()
        record['state'] = asdict(state)
        print(json.dumps(record), file=output, flush=True)
        if strict and ('error' in record or record['result'].get('stopped_reason')):
            return 1
        # A rejection leaves a confirmed hold. Anything less certain ends the sequence.
        if record.get('error') not in (None, 'Rejected', '_BridgeRejection') or not state.position_hold_confirmed:
            return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mailbox', type=Path)
    parser.add_argument('steps', nargs='+', type=parse)
    parser.add_argument('--wait-ready', type=float, default=300.)
    parser.add_argument('--strict', action='store_true', help='Stop the route on a rejected or interrupted move')
    args = parser.parse_args()
    return asyncio.run(run(SitlBody(args.mailbox), args.steps, args.wait_ready, sys.stdout, strict=args.strict))


if __name__ == '__main__':
    raise SystemExit(main())
