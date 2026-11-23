"""Local file transport between the task runtime and the simulated body."""
from __future__ import annotations

from array import array
import asyncio
import json
import math
import os
from pathlib import Path
import stat
import sys
import time
from uuid import uuid4

from .observation import Frame, FrameHeading, MAX_HEADING_AGE_NS
from .tools import (MOTION_METRICS, ActionReceipt, BodyState, Rejected, UnverifiedMotion, angle,
                    can_move_or_turn, confirmed_receipt, endpoint_tolerance, finite_number, in_startup_box,
                    heading_step, move_target, parse_call, valid_position)

_SECOND = 1_000_000_000
# Leave time for the bridge's motion deadline followed by measured braking/hold.
_SIM_TIMEOUT_NS = {'capture': 5 * _SECOND, 'yaw': 11 * _SECOND,
                   'move_body': 12 * _SECOND, 'stop': 6 * _SECOND}


class _BridgeRejection(Rejected):
    def __init__(self, reason, safe_hold):
        super().__init__(reason)
        self.safe_hold = safe_hold


class SitlBody:
    def __init__(self, exchange: Path, *, poll_seconds=.035, stale_seconds=3., stall_seconds=5.):
        self.root = Path(exchange).absolute()
        if self.root.resolve(strict=True) != self.root:
            raise ValueError('use an absolute exchange directory without symbolic links')
        info = self.root.stat()
        if (not stat.S_ISDIR(info.st_mode)
                or (hasattr(os, 'getuid') and (info.st_uid != os.getuid() or info.st_mode & 0o077))):
            raise ValueError('exchange must be a private directory owned by the current user')
        if (not all(finite_number(n) and 0 < n <= 60 for n in (poll_seconds, stale_seconds, stall_seconds))
                or poll_seconds > min(stale_seconds, stall_seconds)):
            raise ValueError('invalid polling, freshness, or wall stall interval')
        self.poll, self.stale, self.stall = poll_seconds, stale_seconds, stall_seconds
        self._serial = asyncio.Lock()
        self._stop_generation = 0
        self._pending_stop = None

    async def wait_ready(self, timeout):
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            data = self._status()
            if data is not None:
                if data.get('ready') is True:
                    return self._decode(data)
                if data.get('mode') in ('stopped', 'failsafe'):
                    raise Rejected('SITL stopped before it was ready')
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError('SITL did not become ready')
            await asyncio.sleep(self.poll)

    def _read(self, path, limit):
        if path.resolve(strict=True) != path:
            raise Rejected('symbolic links are not allowed in the exchange')
        meta = path.stat()
        if not stat.S_ISREG(meta.st_mode) or meta.st_size > limit:
            raise Rejected('invalid exchange file')
        with path.open('rb') as f:
            data = f.read(limit + 1)
        if len(data) > limit:
            raise Rejected('oversized exchange file')
        return data

    def _status(self):
        path = self.root / 'status.json'
        try:
            # If a snapshot is stale, retain no flight authority from it.
            if not 0 <= time.time() - path.stat().st_mtime <= self.stale:
                return None
            result = json.loads(self._read(path, 65536))
            if isinstance(result, dict):
                return result
        except FileNotFoundError:
            return None
        except (ValueError, RecursionError):
            raise Rejected('invalid SITL status') from None
        raise Rejected('invalid SITL status')

    @staticmethod
    def _decode(data):
        if data is None:
            return BodyState('unavailable', False, 'unknown', 0)
        try:
            stamp, epoch = data['stamp_ns'], data['pose_epoch']
            mode, heading, pos = data['mode'], data['yaw_deg'], data['position_m']
            if (type(stamp) is not int or stamp < 0 or not isinstance(epoch, str) or not epoch
                    or not isinstance(mode, str) or not mode or len(mode) > 96):
                raise ValueError
            if heading is not None and not finite_number(heading):
                raise ValueError
            if pos is not None and not valid_position(pos):
                raise ValueError
            box = data.get('startup_box_m')
            if box is not None and (not isinstance(box, dict) or not in_startup_box(box.get('min'), box)):
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError):
            raise Rejected('invalid SITL state fields') from None
        valid = data.get('pose_valid') is True
        authorized = data.get('ready') is True and valid and data.get('action_authorized') is True
        return BodyState(mode, valid, epoch, stamp, heading, tuple(pos) if pos is not None else None,
                         valid and data.get('position_hold_confirmed') is True, authorized, simulation=True,
                         translation_authorized=authorized and data.get('move_enabled') is True and box is not None,
                         startup_box_m=box)

    async def state(self):
        return self._decode(self._status())

    def _send(self, operation, **arguments):
        identifier = uuid4().hex
        payload = json.dumps(dict(id=identifier, op=operation, **arguments), allow_nan=False)
        pending = self.root / f'.request-{identifier}.tmp'
        try:
            with pending.open('x', encoding='utf-8') as f:
                f.write(payload)
            os.replace(pending, self.root / 'request.json')
        finally:
            pending.unlink(missing_ok=True)
        return identifier

    async def _wait_response(self, identifier, operation, current, generation):
        loop = asyncio.get_running_loop()
        last_stamp = current.stamp_ns
        last_progress = loop.time()
        sim_deadline = current.stamp_ns + _SIM_TIMEOUT_NS[operation] if current.mode != 'unavailable' else None
        while True:
            if generation != self._stop_generation:
                raise Rejected('request preempted by stop')
            data = self._status()
            if data is not None:
                state = self._decode(data)
                if data.get('request_id') == identifier and data.get('state') == 'error':
                    reason = data.get('error')
                    safe = (can_move_or_turn(state) and state.pose_epoch == current.pose_epoch
                            and state.stamp_ns >= last_stamp)
                    raise _BridgeRejection(reason[:240] if isinstance(reason, str) else 'SITL rejected the request', safe)
                if current.mode != 'unavailable' and (state.pose_epoch != current.pose_epoch or state.stamp_ns < last_stamp):
                    raise Rejected('SITL clock or position origin changed')
                if state.mode in ('stopped', 'failsafe'):
                    raise Rejected('SITL stopped without confirming the request')
                if sim_deadline is None:
                    sim_deadline = state.stamp_ns + _SIM_TIMEOUT_NS[operation]
                if state.stamp_ns > sim_deadline:
                    raise TimeoutError(f'SITL {operation} exceeded its simulation deadline')
                if data.get('request_id') == identifier and data.get('state') == 'ok':
                    return data
                if state.stamp_ns > last_stamp:
                    last_stamp, last_progress = state.stamp_ns, loop.time()
            if loop.time() - last_progress >= self.stall:
                raise TimeoutError(f'SITL {operation} clock stalled or status expired')
            await asyncio.sleep(self.poll)

    def _require_no_stop(self):
        if self._pending_stop is not None:
            raise Rejected('waiting for PX4 stop confirmation')

    async def observe(self, *, after_ns, pose_epoch):
        generation = self._stop_generation
        async with self._serial:
            self._require_no_stop()
            if generation != self._stop_generation:
                raise Rejected('capture preempted by stop')
            current = await self.state()
            if not current.pose_valid or current.pose_epoch != pose_epoch:
                raise Rejected('SITL pose not ready for capture')
            identifier = self._send('capture', after_ns=after_ns, pose_epoch=pose_epoch)
            response = await self._wait_response(identifier, 'capture', current, generation)
        try:
            meta = response['frame']
            w, h = meta['width'], meta['height']
            if (meta['id'] != identifier or type(w) is not int or type(h) is not int
                    or not (0 < w <= 4096 and 0 < h <= 4096 and w*h <= 1920*1080)
                    or meta['pose_epoch'] != pose_epoch or type(meta['stamp_ns']) is not int
                    or not after_ns < meta['stamp_ns'] <= response['stamp_ns']):
                raise ValueError
            path = self.root / 'frames' / identifier
            depth = array('f')
            if depth.itemsize != 4:
                raise RuntimeError('float32 is not available')
            depth.frombytes(self._read(path / 'depth.f32le', w*h*4))
            if sys.byteorder != 'little':
                depth.byteswap()
            image = self._read(path / 'rgb.jpg', 16*1024*1024)
            if not image.startswith(b'\xff\xd8\xff') or not image.endswith(b'\xff\xd9'):
                raise ValueError
            transform = tuple(tuple(row) for row in meta['camera_to_local'])
            return Frame(identifier, meta['stamp_ns'], meta['pose_epoch'], w, h, image,
                         tuple(depth), meta['fx'], meta['fy'], meta['cx'], meta['cy'], transform,
                         px4_heading=self._frame_heading(meta))
        except (KeyError, FileNotFoundError, ValueError, TypeError):
            raise Rejected('incomplete or invalid capture') from None

    @staticmethod
    def _frame_heading(meta):
        sample = meta.get('px4_heading')
        if not isinstance(sample, dict):
            return None
        try:
            heading = FrameHeading(sample['heading_deg'], sample['attitude_received_ns'],
                                   sample['camera_yaw_offset_deg'])
        except (KeyError, ValueError):
            return None
        # Missing or stale telemetry should not discard an otherwise valid RGB-D frame.
        return heading if 0 <= meta['stamp_ns'] - heading.attitude_received_ns <= MAX_HEADING_AGE_NS else None

    def _receipt(self, action_id, identifier, operation, current, data):
        state = self._decode(data)
        try:
            finished = data['finished_ns']
            motion = data['motion']
            start, target, end = (motion[f'{phase}_position_m'] for phase in ('start', 'target', 'end'))
            start_yaw, target_yaw, end_yaw = (motion[f'{phase}_yaw_deg'] for phase in ('start', 'target', 'end'))
            if (not all(valid_position(pos) for pos in (start, target, end))
                    or not all(finite_number(yaw) for yaw in (start_yaw, target_yaw, end_yaw))):
                raise ValueError
            metrics = {key: motion[key] for key in MOTION_METRICS}
            if not all(finite_number(value) and value >= 0. for value in metrics.values()):
                raise ValueError
            receipt = ActionReceipt(action_id, finished, end_yaw, True, tuple(end), state.pose_epoch, identifier,
                                    operation, tuple(start), tuple(target), start_yaw, target_yaw, metrics)
            if (not confirmed_receipt(receipt, state, operation) or finished <= current.stamp_ns
                    or math.dist(end, target) > endpoint_tolerance(operation, start, target)
                    or abs(angle(end_yaw - target_yaw)) > 5.):
                raise ValueError
            return receipt
        except (KeyError, TypeError, ValueError):
            raise Rejected(f'PX4 has not confirmed actual {operation} and hold') from None

    async def _motion(self, operation, action_id, **args):
        absolute_turn = operation == 'turn' and 'target_heading_deg' in args
        try:
            parse_call(dict(name=operation, arguments=args), {operation}, absolute_turn=absolute_turn)
        except ValueError as exc:
            raise Rejected(str(exc)) from None
        generation = self._stop_generation
        async with self._serial:
            self._require_no_stop()
            if generation != self._stop_generation:
                raise Rejected('motion preempted by stop')
            current = await self.state()
            if not can_move_or_turn(current):
                raise Rejected('SITL position hold is not confirmed')
            if operation == 'turn':
                op = 'yaw'
                target = (heading_step(current.heading_deg, args['target_heading_deg']) if absolute_turn
                          else angle(current.heading_deg + args['yaw_delta_deg']))
                payload = dict(yaw_deg=target)
            else:
                op = 'move_body'
                if not current.translation_authorized:
                    raise Rejected('SITL translation is disabled')
                target = move_target(current.position_m, current.heading_deg, args['front_m'], args['right_m'], args['up_m'])
                if not all(in_startup_box(pos, current.startup_box_m) for pos in (current.position_m, target)):
                    raise Rejected('SITL move target is outside the startup box')
                payload = args
            identifier = self._send(op, pose_epoch=current.pose_epoch, **payload)
            try:
                data = await self._wait_response(identifier, op, current, generation)
                receipt = self._receipt(action_id, identifier, operation, current, data)
                if operation == 'turn':
                    matches = (abs(angle(receipt.target_heading_deg - payload['yaw_deg'])) <= .001
                               and math.dist(receipt.start_position_m, receipt.target_position_m) <= .25)
                else:
                    expected = move_target(receipt.start_position_m, receipt.start_heading_deg,
                                           args['front_m'], args['right_m'], args['up_m'])
                    matches = (math.dist(expected, receipt.target_position_m) <= .001
                               and abs(angle(receipt.target_heading_deg - receipt.start_heading_deg)) <= .001
                               and in_startup_box(receipt.target_position_m, current.startup_box_m)
                               and in_startup_box(receipt.position_m, current.startup_box_m))
                if not matches:
                    raise Rejected('receipt target does not match the submitted SITL motion')
                return receipt
            except (Exception, asyncio.CancelledError) as exc:
                # A matched rejection with confirmed hold means the bridge either never moved
                # or already braked. Other failures cannot establish what PX4 is doing.
                if isinstance(exc, _BridgeRejection) and exc.safe_hold:
                    raise
                if generation != self._stop_generation:
                    raise
                try:
                    self._begin_stop()
                except OSError as stop_error:
                    raise UnverifiedMotion('could not write emergency stop to SITL mailbox') from stop_error
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise UnverifiedMotion(str(exc)) from exc

    async def turn(self, *, action_id, yaw_delta_deg=None, target_heading_deg=None):
        args = {}
        if yaw_delta_deg is not None:
            args['yaw_delta_deg'] = yaw_delta_deg
        if target_heading_deg is not None:
            args['target_heading_deg'] = target_heading_deg
        return await self._motion('turn', action_id, **args)

    async def move(self, *, action_id, front_m, right_m, up_m):
        return await self._motion('move', action_id, front_m=front_m, right_m=right_m, up_m=up_m)

    def _begin_stop(self):
        if self._pending_stop is None:
            try:
                current = self._decode(self._status())
            except (Rejected, OSError):
                current = self._decode(None)
            identifier = self._send('stop')
            self._stop_generation += 1
            self._pending_stop = identifier, current, self._stop_generation
        return self._pending_stop

    async def stop(self):
        # A stop may replace any pending request, including one not yet read by the bridge.
        # Do not wait for the motion/capture lock or require a fresh authorized state to send it.
        pending = self._begin_stop()
        identifier, current, generation = pending
        try:
            data = await self._wait_response(identifier, 'stop', current, generation)
            receipt = self._receipt(identifier, identifier, 'stop', current, data)
        except asyncio.CancelledError:
            # Retain the in-flight stop for the next waiter; never restore the preempted target.
            raise
        except Exception:
            if self._pending_stop is pending:
                self._pending_stop = None
            raise
        if self._pending_stop is pending:
            self._pending_stop = None
        return receipt

    async def hold(self):
        receipt = await self.stop()
        state = await self.state()
        if not confirmed_receipt(receipt, state, 'stop'):
            raise Rejected('PX4 position hold no longer confirmed')
        return state
