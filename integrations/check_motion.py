"""Check body-relative PX4 motion with an operator-approved SITL startup box."""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
import math
from pathlib import Path

from su17_agent.sitl import SitlBody
from su17_agent.tools import (MOVE_AXES, Rejected, UnverifiedMotion, angle, body_displacement,
                              can_move_or_turn, confirmed_receipt, move_target)


BOX_MARGIN_M = .15
OVERSHOOT_QUALITY_M = .05
# Opposing side and vertical requests limit the distance from the original hover.
MOVES = (('left', (0., -.22, 0.)), ('right_long', (0., .30, 0.)),
         ('up', (0., 0., .13)), ('down', (0., 0., -.18)))
BACK_MOVES = (('back_long', (-.22, 0., 0.)), ('back_short', (-.16, 0., 0.)))


class CheckFailed(RuntimeError):
    pass


def log(event, **values):
    print(json.dumps(dict(event=event, **values), ensure_ascii=False, allow_nan=False), flush=True)


def require(condition, message):
    if not condition:
        raise CheckFailed(message)


def box_clearance(point, box):
    return min(min(p - lo, hi - p) for p, lo, hi in zip(point, box['min'], box['max']))


async def settled_state(body):
    state = await body.state()
    require(can_move_or_turn(state) and state.translation_authorized, 'no confirmed PX4 hold with an authorized startup box')
    return state


async def turn_and_capture(body, case, degrees):
    receipt = await body.turn(action_id=case, yaw_delta_deg=degrees)
    state = await settled_state(body)
    actual = angle(receipt.heading_deg - receipt.start_heading_deg)
    log('turn_completed', case=case, requested_yaw_delta_deg=degrees, actual_yaw_delta_deg=actual,
        receipt=asdict(receipt))
    require(confirmed_receipt(receipt, state, 'turn') and abs(angle(actual - degrees)) <= 5.
            and receipt.metrics['peak_yaw_overshoot_deg'] <= 7., f'{case}: turn evidence outside limits')
    frame = await body.observe(after_ns=max(state.stamp_ns, receipt.finished_ns), pose_epoch=receipt.pose_epoch)
    log('post_turn_frame', case=case, frame=frame.metadata(),
        delay_sim_s=(frame.stamp_ns - receipt.finished_ns) / 1e9)
    require(frame.pose_epoch == receipt.pose_epoch and frame.stamp_ns > receipt.finished_ns,
            f'{case}: post-turn frame does not follow the verified turn')


async def checked_move(body, case, vector):
    start = await settled_state(body)
    requested = dict(zip(MOVE_AXES, vector))
    projected_target = move_target(start.position_m, start.heading_deg, *vector)
    clearance = box_clearance(projected_target, start.startup_box_m)
    log('move_requested', case=case, requested_body_m=requested, start_feedback=asdict(start),
        projected_target_ned_m=projected_target, projected_clearance_m=clearance)
    require(clearance >= BOX_MARGIN_M + .025, f'{case}: target too close to startup box margin; not sent')
    try:
        receipt = await body.move(action_id=case, **requested)
    except (Rejected, UnverifiedMotion) as exc:
        log('move_rejected', case=case, reason=str(exc))
        raise
    final = await body.state()
    actual = body_displacement(receipt.start_position_m, receipt.position_m, receipt.start_heading_deg)
    along = sum(actual[name] * requested[name] for name in MOVE_AXES) / math.hypot(*vector)
    error = math.dist(receipt.target_position_m, receipt.position_m)
    quality_met = receipt.metrics['peak_overshoot_m'] <= OVERSHOOT_QUALITY_M
    log('move_completed', case=case, requested_body_m=requested, actual_body_m=actual,
        measured_along_request_m=along, endpoint_error_m=error, overshoot_quality_target_m=OVERSHOOT_QUALITY_M,
        overshoot_quality_met=quality_met, receipt=asdict(receipt), confirmed_state=asdict(final))
    limit = min(.04, math.hypot(*vector) / 2.) + 1e-6
    require(confirmed_receipt(receipt, final, 'move') and along > 0. and error <= limit,
            f'{case}: PX4 did not confirm the measured endpoint within {limit:.3f} m')
    require(receipt.metrics['peak_speed_mps'] <= .42 and receipt.metrics['peak_overshoot_m'] <= .15
            and receipt.metrics['peak_cross_track_m'] <= .16 and receipt.metrics['peak_yaw_overshoot_deg'] <= 7.,
            f'{case}: PX4 feedback exceeded a speed or tracking limit')
    return receipt


async def check_boundary(body):
    state = await settled_state(body)
    # Send a target inside the raw box but inside its guard margin to exercise the bridge.
    up = state.position_m[2] - state.startup_box_m['min'][2] - .06
    require(.02 <= up <= .50, 'use an upper box extent of approximately 0.40 m')
    try:
        receipt = await body.move(action_id='upper_boundary', front_m=0., right_m=0., up_m=up)
    except Rejected as exc:
        after = await settled_state(body)
        log('upper_boundary_rejected', reason=str(exc), requested_up_m=up, state=asdict(after))
        require('margin' in str(exc).lower() and after.pose_epoch == state.pose_epoch,
                'the bridge did not confirm refusal at its box margin')
    else:
        log('upper_boundary_unexpectedly_completed', receipt=asdict(receipt))
        raise CheckFailed('the bridge accepted a target inside its box margin')


async def check_stop(body):
    start = await settled_state(body)
    vector = (0., -.42, 0.)
    target = move_target(start.position_m, start.heading_deg, *vector)
    require(box_clearance(target, start.startup_box_m) >= BOX_MARGIN_M + .025,
            'stop check target is too close to startup box margin; not sent')
    requested = dict(zip(MOVE_AXES, vector))
    log('move_requested', case='left_then_stop', requested_body_m=requested,
        start_feedback=asdict(start), projected_target_ned_m=target)
    pending = asyncio.create_task(body.move(action_id='left_then_stop', **requested))

    async def wait_for_motion():
        while not pending.done():
            state = await body.state()
            if state.mode == 'moving' and state.position_m is not None and math.dist(start.position_m, state.position_m) >= .06:
                return state
            await asyncio.sleep(.035)
        log('move_completed_before_stop', receipt=asdict(await pending))
        raise RuntimeError('the move completed before stop was sent')

    try:
        trigger = await asyncio.wait_for(wait_for_motion(), timeout=25.)
        log('mid_move', state=asdict(trigger))
    finally:
        try:
            # The transport must preempt the running request, not wait for it to finish.
            stopped = await asyncio.wait_for(body.stop(), timeout=30.)
        except (Rejected, UnverifiedMotion, TimeoutError, asyncio.TimeoutError) as exc:
            log('stop_unconfirmed', reason=str(exc))
            raise
        finally:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        final = await body.state()
        log('stop_confirmed', receipt=asdict(stopped), state=asdict(final))
    travel = math.dist(start.position_m, stopped.position_m)
    brake_distance = math.dist(stopped.start_position_m, stopped.position_m)
    lock_error = math.dist(stopped.target_position_m, stopped.position_m)
    remaining = math.dist(stopped.position_m, target)
    log('stopped_travel', meters=travel, brake_distance_m=brake_distance,
        trigger_to_end_m=math.dist(trigger.position_m, stopped.position_m), lock_error_m=lock_error,
        interrupted_projected_target_ned_m=target, distance_to_interrupted_target_m=remaining)
    require(.04 <= travel < .35 and remaining > .07 and lock_error <= .08
            and confirmed_receipt(stopped, final, 'stop'),
            'stop did not confirm hold near the actual braking position before the interrupted target')


async def try_forward(body):
    original = (await settled_state(body)).heading_deg
    # These relative views are scene-independent and only used after a clear depth refusal.
    for attempt, offset in enumerate((0., -40., -80., 40., 80.), 1):
        if offset:
            for step in range(4):
                current = (await settled_state(body)).heading_deg
                delta = angle(original + offset - current)
                if abs(delta) <= 3.:
                    break
                await turn_and_capture(body, f'forward_view_{attempt}_{step + 1}', max(-45., min(delta, 45.)))
        state = await settled_state(body)
        log('forward_view', attempt=attempt, offset_deg=offset, measured_heading_deg=state.heading_deg)
        require(abs(angle(original + offset - state.heading_deg)) <= 3., 'did not settle at the intended forward view')
        target = move_target(state.position_m, state.heading_deg, .20, 0., 0.)
        if box_clearance(target, state.startup_box_m) < BOX_MARGIN_M + .025:
            log('forward_attempt_not_sent', attempt=attempt, reason='projected target too close to startup box margin')
            # A new view is not a workaround for a box failure.
            break
        try:
            receipt = await checked_move(body, f'forward_{attempt}', (.20, 0., 0.))
        except Rejected as exc:
            if str(exc) != 'forward depth is blocked or unknown':
                raise
            await settled_state(body)
            log('forward_rejected', attempt=attempt, reason=str(exc))
        else:
            log('forward_completed', attempt=attempt, request_id=receipt.request_id,
                actual_end_ned_m=receipt.position_m)
            return True
    return False


async def check(body, *, forward):
    initial = await settled_state(body)
    log('initial', state=asdict(initial))
    failures = []

    async def attempt(case, fn, *args):
        try:
            result = await fn(body, *args)
            require(result is not False, 'no verified forward move through the current depth guard')
        except (CheckFailed, Rejected) as exc:
            failures.append(case)
            log('case_failed', case=case, reason=str(exc))
            state = await settled_state(body)
            require(state.pose_epoch == initial.pose_epoch, 'PX4 pose epoch changed; stop remaining checks')
            return False
        return True

    await attempt('left_turn', turn_and_capture, 'left_turn', -15.)
    await attempt('right_short', checked_move, 'right_short', (0., .24, 0.))
    await attempt('upper_boundary', check_boundary)
    await attempt('left_then_stop', check_stop)
    for case, vector in MOVES:
        await attempt(case, checked_move, case, vector)
    forward_verified = forward and await attempt('forward', try_forward)
    for case, vector in BACK_MOVES:
        await attempt(case, checked_move, case, vector)
    if failures:
        log('manual_motion_check_incomplete', failed_cases=failures, forward_verified=forward_verified)
        return 2
    log('manual_motion_check_passed', forward_verified=forward_verified)
    return 0


async def run(args):
    body = SitlBody(args.exchange)
    await body.wait_ready(args.ready_timeout)
    try:
        return await asyncio.wait_for(check(body, forward=args.try_forward), timeout=args.motion_timeout)
    except (UnverifiedMotion, TimeoutError, asyncio.TimeoutError):
        # Recover a pending stop, without obscuring the original error.
        try:
            log('recovery_stop_confirmed', receipt=asdict(await asyncio.wait_for(body.stop(), timeout=30.)))
        except (Rejected, UnverifiedMotion, TimeoutError, asyncio.TimeoutError) as exc:
            log('recovery_stop_unconfirmed', reason=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exchange', type=Path)
    parser.add_argument('--try-forward', action='store_true',
                        help='require one verified forward move; change view only after a depth refusal')
    parser.add_argument('--ready-timeout', type=float, default=600., help='wall-clock seconds allowed for cold SITL startup')
    parser.add_argument('--motion-timeout', type=float, default=420., help='wall-clock ceiling for the checks after SITL is ready')
    args = parser.parse_args()
    if not all(math.isfinite(n) and n > 0 for n in (args.ready_timeout, args.motion_timeout)):
        parser.error('timeouts must be finite and positive')
    return asyncio.run(run(args))


if __name__ == '__main__':
    raise SystemExit(main())
