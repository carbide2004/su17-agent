"""Exercise actual SITL observation, turn, and post-turn timestamp ordering."""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
import math
from pathlib import Path

from iris_agent.sitl import SitlBody


async def verify(exchange, yaw_delta):
    body = SitlBody(exchange)
    initial = await body.wait_ready(150.)
    if initial.heading_deg is None or initial.position_m is None or not initial.position_hold_confirmed:
        raise RuntimeError('initial position hold not confirmed')
    first = await asyncio.wait_for(body.observe(after_ns=initial.stamp_ns, pose_epoch=initial.pose_epoch), 30.)
    before = await body.state()
    try:
        receipt = await asyncio.wait_for(body.look(action_id='preflight', yaw_delta_deg=yaw_delta), 35.)
        final = await body.state()
        second = await asyncio.wait_for(body.observe(after_ns=max(final.stamp_ns, receipt.finished_ns),
                                                      pose_epoch=initial.pose_epoch), 30.)
    except BaseException:
        latest = await body.state()
        if latest.pose_valid and latest.action_authorized:
            await asyncio.wait_for(body.hold(), 10.)
        raise
    if before.heading_deg is None or final.position_m is None:
        raise RuntimeError('missing position or heading after turn')
    error = (receipt.heading_deg - before.heading_deg - yaw_delta + 180.) % 360. - 180.
    drift = math.dist(initial.position_m, final.position_m)
    report = dict(passed=(receipt.settled and final.position_hold_confirmed and first.id != second.id
                          and first.stamp_ns < receipt.finished_ns < second.stamp_ns
                          and abs(error) <= 5. and drift <= .25), before=asdict(initial), after=asdict(final),
                  yaw=asdict(receipt), yaw_error_deg=error, drift_m=drift,
                  frames=[first.metadata(), second.metadata()])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exchange', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--yaw-delta', type=float, default=-20.)
    args = parser.parse_args()
    if not 5. <= abs(args.yaw_delta) <= 45.:
        parser.error('choose a simulated turn between 5 and 45 degrees')
    with args.report.open('x', encoding='utf-8') as stream:
        data = asyncio.run(verify(args.exchange, args.yaw_delta))
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({k: data[k] for k in ('passed', 'yaw_error_deg', 'drift_m')}))
    return 0 if data['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
