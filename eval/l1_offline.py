"""L1 offline fast visual, ranging, and dialogue regression runner using historical SITL RGB-D frames.

Usage:
  # Verify dataset integrity & ground-truth depth buffers locally (no GPU/model needed):
  python -B eval/l1_offline.py --exports ../exports --dry-run

  # Run full L1 suite against a running Qwen/vLLM server (minutes, no Isaac Sim needed):
  python -B eval/l1_offline.py --exports ../exports --endpoint http://127.0.0.1:18031/v1 --model su17-qwen
"""
from __future__ import annotations

import argparse
from array import array
import asyncio
from dataclasses import replace
from io import StringIO
import json
import os
from pathlib import Path
import sys
import time

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from su17_agent.observation import Frame, measure
from su17_agent.qwen import QwenClient
from su17_agent.runtime import ActionReceipt, Agent, BodyState, Limits
from su17_agent.tools import move_target


def load_run_frame_index(run_dir: Path) -> dict[str, dict]:
    """Read frame_ref -> frame metadata from demo.jsonl (or conversation.jsonl)."""
    audit = run_dir / 'demo.jsonl'
    if not audit.is_file():
        audit = run_dir / 'conversation.jsonl'
    events = [json.loads(line) for line in audit.read_text(encoding='utf-8').splitlines() if line.strip()]
    ref_to_id = {}
    meta_by_id = {}
    for e in events:
        if e.get('event') == 'frame_saved':
            ref_to_id[e['frame_ref']] = e['frame_id']
        elif e.get('event') == 'tool_result':
            r = e.get('result') or {}
            if 'frame' in r and isinstance(r['frame'], dict):
                f = r['frame']
                meta_by_id[f['frame_id']] = f
    out = {}
    for ref, fid in ref_to_id.items():
        if fid in meta_by_id:
            out[ref] = dict(meta_by_id[fid], frame_ref=ref)
    return out


def load_frame(run_dir: Path, meta: dict, stamp_ns: int, pose_epoch: str = 'l1') -> Frame:
    fdir = run_dir / 'frames' / meta['frame_id']
    if not fdir.is_dir():
        fdir = run_dir / 'mailbox/frames' / meta['frame_id']
    rgb = (fdir / 'rgb.jpg').read_bytes()
    with Image.open(fdir / 'rgb.jpg') as im:
        w, h = im.size
    depth = array('f')
    depth.frombytes((fdir / 'depth.f32le').read_bytes())
    if sys.byteorder != 'little':
        depth.byteswap()
    intr = meta['intrinsics']
    transform = tuple(tuple(float(x) for x in row) for row in meta['camera_to_local'])
    return Frame(
        id=f'{meta["frame_id"]}_{stamp_ns}',
        stamp_ns=stamp_ns,
        pose_epoch=pose_epoch,
        width=w,
        height=h,
        image_jpeg=rgb,
        depth_m=tuple(depth),
        fx=float(intr['fx']),
        fy=float(intr['fy']),
        cx=float(intr['cx']),
        cy=float(intr['cy']),
        camera_to_local=transform,
    )


class ReplayBody:
    """Deterministic body backed by saved RGB-D frames from a real SITL run."""

    def __init__(self, run_dir: Path, metas: list[dict]):
        self.run_dir = run_dir
        self.metas = metas
        self.idx = 0
        self.current = BodyState('airborne_hold', True, 'l1', 1000, 0., (0., 0., -1.85), True, True, True, True)
        self.turns = []

    async def state(self):
        return self.current

    async def observe(self, *, after_ns, pose_epoch):
        meta = self.metas[min(self.idx, len(self.metas) - 1)]
        self.idx += 1
        self.current = replace(self.current, stamp_ns=after_ns + 2)
        return load_frame(self.run_dir, meta, after_ns + 1, pose_epoch)

    async def turn(self, *, action_id, yaw_delta_deg):
        old = self.current
        self.turns.append(yaw_delta_deg)
        self.current = replace(old, heading_deg=old.heading_deg + yaw_delta_deg, stamp_ns=old.stamp_ns + 10)
        s = self.current
        return ActionReceipt(action_id, s.stamp_ns, s.heading_deg, True, s.position_m, s.pose_epoch,
                             f'req-{action_id}', 'turn', old.position_m, s.position_m, old.heading_deg, s.heading_deg)

    async def move(self, *, action_id, front_m):
        old = self.current
        target = move_target(old.position_m, old.heading_deg, front_m)
        self.current = replace(old, position_m=target, stamp_ns=old.stamp_ns + 10)
        s = self.current
        return ActionReceipt(action_id, s.stamp_ns, old.heading_deg, True, s.position_m, s.pose_epoch,
                             f'req-{action_id}', 'move', old.position_m, target, old.heading_deg, old.heading_deg)

    async def climb(self, *, action_id, up_m):
        old = self.current
        n, e, d = old.position_m
        target = (n, e, d - up_m)
        self.current = replace(old, position_m=target, stamp_ns=old.stamp_ns + 10)
        s = self.current
        return ActionReceipt(action_id, s.stamp_ns, old.heading_deg, True, target, s.pose_epoch,
                             f'req-{action_id}', 'climb', old.position_m, target, old.heading_deg, old.heading_deg)

    async def stop(self):
        old = self.current
        self.current = replace(old, stamp_ns=old.stamp_ns + 10)
        return ActionReceipt('stop', self.current.stamp_ns, old.heading_deg, True, old.position_m, old.pose_epoch,
                             'req-stop', 'stop', old.position_m, old.position_m, old.heading_deg, old.heading_deg)


def evaluate_case(case: dict, events: list[dict], result: dict, reports: list[dict]) -> tuple[bool, list[str]]:
    checks = case.get('checks', {})
    reasons = []
    tid = result['task_id']
    tevs = [e for e in events if e.get('task_id') == tid]
    calls = sum(1 for e in tevs if e.get('event') == 'model_reply')
    tool_events = [e for e in tevs if e.get('event') == 'tool_result']
    tools_succeeded = {e['tool'] for e in tool_events if (e.get('result') or {}).get('status') == 'succeeded'}
    summary = result.get('summary') or ''
    combined_text = ' '.join([*(r.get('summary', '') for r in reports), summary])

    if result.get('status') != 'spoken':
        reasons.append(f'status={result.get("status")} ({result.get("reason")})')
    for req in checks.get('require_tools', []):
        if req not in tools_succeeded:
            reasons.append(f'missing tool {req}')
    if 'max_calls' in checks and calls > checks['max_calls']:
        reasons.append(f'calls={calls} > {checks["max_calls"]}')
    if 'max_zoom_calls' in checks:
        z = sum(1 for e in tool_events if e['tool'] == 'zoom')
        if z > checks['max_zoom_calls']:
            reasons.append(f'zoom_calls={z} > {checks["max_zoom_calls"]}')
    if 'range_target_m' in checks:
        vals = [e['result']['range_m'] for e in tool_events
                if e['tool'] == 'range' and (e.get('result') or {}).get('status') == 'succeeded']
        tol = checks.get('range_tol_m', 1.0)
        if not vals or all(abs(v - checks['range_target_m']) > tol for v in vals):
            reasons.append(f'range={vals} not within {checks["range_target_m"]}±{tol}m')
    any_kw = checks.get('summary_must_mention_any') or []
    if any_kw and not any(k in combined_text for k in any_kw):
        reasons.append(f'summary missing any of {any_kw}')
    for bad in checks.get('summary_must_not_mention') or []:
        if bad in combined_text:
            reasons.append(f'summary hallucinated {bad!r}')
    return len(reasons) == 0, reasons


async def run_suite(args):
    cases_data = json.loads(args.cases.read_text(encoding='utf-8'))
    cases = cases_data['cases']
    if args.only:
        cases = [c for c in cases if c['id'] in args.only]

    index_cache = {}
    for c in cases:
        run_dir = args.exports / c['run']
        if c['run'] not in index_cache:
            index_cache[c['run']] = load_run_frame_index(run_dir)
        idx = index_cache[c['run']]
        for ref in c['frames']:
            if ref not in idx:
                raise SystemExit(f'Frame {ref} missing in {run_dir}')
            frame = load_frame(run_dir, idx[ref], 1001)
            if args.dry_run:
                # Smoke-check depth array matches resolution
                assert len(frame.depth_m) == frame.width * frame.height

    if args.dry_run:
        # Also verify known range ground-truth ROIs decode cleanly
        f6 = load_frame(args.exports / 'su17-agent-a800-rich-demo',
                        index_cache['su17-agent-a800-rich-demo']['f6'], 1002)
        m = measure(f6, [0.08, 0.1, 0.16, 0.25])
        print(f'DRY_RUN_OK cases={len(cases)} sample_range_f6={m["range_m"]:.2f}m bearing={m["bearing_deg"]:.1f}deg')
        return 0

    api_key = args.api_key or os.environ.get('SU17_QWEN_API_KEY')
    client = QwenClient(args.endpoint, args.model, api_key=api_key, context_tokens=args.context_tokens)
    results = []
    passed = 0
    t0 = time.monotonic()

    for c in cases:
        run_dir = args.exports / c['run']
        metas = [index_cache[c['run']][ref] for ref in c['frames']]
        body = ReplayBody(run_dir, metas)
        audit = StringIO()
        reports = []
        agent = Agent(client, body, Limits(model_calls=c['checks'].get('max_calls', 12) + 2),
                      motion_allowed=c.get('motion_allowed', False), audit=audit,
                      on_report=lambda m: reports.append(m))
        cs = time.monotonic()
        if c.get('prime_instruction'):
            await agent.run(c['prime_instruction'], input_source='proxy')
            reports.clear()
        res = await agent.run(c['instruction'], input_source='proxy')
        dt = time.monotonic() - cs
        events = [json.loads(line) for line in audit.getvalue().splitlines() if line.strip()]
        ok, reasons = evaluate_case(c, events, res, reports)
        passed += int(ok)
        rec = dict(id=c['id'], category=c['category'], passed=ok, seconds=round(dt, 2),
                   reports=[r['summary'] for r in reports], summary=res.get('summary', ''), reasons=reasons)
        results.append(rec)
        tag = 'PASS' if ok else 'FAIL'
        print(f'[{tag}] {c["id"]:38s} ({dt:4.1f}s) reports={len(reports)} | {"; ".join(reasons) if reasons else res.get("summary","")[:70]}')

    total_s = time.monotonic() - t0
    print(f'\nL1 Summary: {passed}/{len(cases)} passed ({100.0 * passed / max(1, len(cases)):.1f}%) in {total_s:.1f}s')
    if args.output:
        args.output.write_text(json.dumps(dict(passed=passed, total=len(cases), seconds=round(total_s, 2),
                                               results=results), ensure_ascii=False, indent=2), encoding='utf-8')
    return 0 if passed == len(cases) else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', type=Path, default=Path(__file__).with_name('l1_cases.json'))
    p.add_argument('--exports', type=Path, required=True, help='Path to workspace exports/ directory')
    p.add_argument('--endpoint', default='http://127.0.0.1:18031/v1')
    p.add_argument('--model', default='su17-qwen')
    p.add_argument('--api-key', default=None)
    p.add_argument('--context-tokens', type=int, default=32768)
    p.add_argument('--only', nargs='*', help='Run only specified case IDs')
    p.add_argument('--dry-run', action='store_true', help='Verify all case frames & depth buffers without calling model')
    p.add_argument('--output', type=Path, help='Optional JSON report output path')
    raise SystemExit(asyncio.run(run_suite(p.parse_args())))


if __name__ == '__main__':
    main()
