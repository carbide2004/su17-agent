"""Model tool contracts and evidence checks for the simulated body."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
import re
from typing import Protocol

from .observation import Frame, MeasurementError, crop_jpeg, measure

ID = {"type": "string", "minLength": 1, "maxLength": 96}
BOX = {"type": "array", "minItems": 4, "maxItems": 4,
       "items": {"type": "number", "minimum": 0, "maximum": 1}}
MOVE_LIMIT_M = .50
MOVE_MIN_M = .02
TURN_LIMIT_DEG = 45.
MOTION_METRICS = ('peak_overshoot_m', 'peak_speed_mps', 'peak_cross_track_m', 'peak_yaw_overshoot_deg')


class Rejected(RuntimeError):
    """A body adapter could not safely carry out a tool request."""


class UnverifiedMotion(RuntimeError):
    """An issued motion request has no trustworthy completion evidence."""


@dataclass(frozen=True)
class BodyState:
    mode: str
    pose_valid: bool
    pose_epoch: str
    stamp_ns: int
    heading_deg: float | None = None
    position_m: tuple[float, float, float] | None = None
    position_hold_confirmed: bool = False
    action_authorized: bool = False
    simulation: bool = True
    translation_authorized: bool = False
    startup_box_m: dict | None = None


@dataclass(frozen=True)
class ActionReceipt:
    action_id: str
    finished_ns: int
    heading_deg: float
    settled: bool
    position_m: tuple[float, float, float] | None = None
    pose_epoch: str | None = None
    request_id: str | None = None
    operation: str | None = None
    start_position_m: tuple[float, float, float] | None = None
    target_position_m: tuple[float, float, float] | None = None
    start_heading_deg: float | None = None
    target_heading_deg: float | None = None
    metrics: dict[str, float] | None = None


class Body(Protocol):
    """Simulation only. State, frames, and receipts share the simulation clock."""

    async def state(self) -> BodyState: ...
    async def observe(self, *, after_ns: int, pose_epoch: str) -> Frame: ...
    async def turn(self, *, action_id: str, yaw_delta_deg: float) -> ActionReceipt: ...
    async def move(self, *, action_id: str, front_m: float, up_m: float) -> ActionReceipt: ...
    async def stop(self) -> ActionReceipt: ...


def _tool(name, description, properties=None, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {},
                       "required": list(required), "additionalProperties": False}}}


TOOLS = (
    _tool("look", "拍一张当前朝向的新图。"),
    _tool("zoom", "放大已有原图的一块区域，不重拍，也不增加细节。roi 为左上原点归一化 [x1,y1,x2,y2]；填 [0,0,1,1] 可重看整张旧图。",
          {"frame_id": ID, "roi": BOX}, ("frame_id", "roi")),
    _tool("range", "用深度测量 roi 内可见表面的斜距；框住连续实心表面，避开边缘和背景。",
          {"frame_id": ID, "roi": BOX}, ("frame_id", "roi")),
    _tool("turn", "原地转向，单位为度，右转为正，单次 ±45 以内。完成后自动拍新图。",
          {"yaw_delta_deg": {"type": "number", "minimum": -TURN_LIMIT_DEG, "maximum": TURN_LIMIT_DEG}},
          ("yaw_delta_deg",)),
    _tool("forward", "沿当前航向水平前进，单位为米，单次 0.02–0.50。前方深度不明或有障碍时会被拒绝。完成后自动拍新图。",
          {"distance_m": {"type": "number", "minimum": MOVE_MIN_M, "maximum": MOVE_LIMIT_M}}, ("distance_m",)),
    _tool("climb", "垂直升降，单位为米，上升为正、下降为负，单次幅度 0.02–0.50。完成后自动拍新图。",
          {"up_m": {"type": "number", "minimum": -MOVE_LIMIT_M, "maximum": MOVE_LIMIT_M}}, ("up_m",)),
    _tool("hover", "停止运动，等飞控确认在当前位置悬停；不降落。"),
)
TRANSLATIONS = ('forward', 'climb')
MOTIONS = ('turn', *TRANSLATIONS)
TOOL_NAMES = frozenset(t['function']['name'] for t in TOOLS)


def schemas(allowed, *, frame_ids=()):
    output = deepcopy([t for t in TOOLS if t["function"]["name"] in allowed])
    for tool in output:
        props = tool['function']['parameters']['properties']
        if 'frame_id' in props and frame_ids:
            props['frame_id']['enum'] = list(frame_ids)
        for spec in props.values():
            # A range in the decoding grammar silently turns an intended 90 into 9.
            # Let parse_call reject it, so the model is told.
            if spec['type'] == 'number':
                del spec['minimum'], spec['maximum']
    return output


def finite_number(value):
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def valid_position(position):
    return (isinstance(position, (tuple, list)) and len(position) == 3
            and all(finite_number(v) for v in position))


def in_startup_box(position, box):
    return (valid_position(position) and isinstance(box, dict) and set(box) == {'min', 'max'}
            and valid_position(box['min']) and valid_position(box['max'])
            and all(lo <= axis <= hi and lo < hi for lo, axis, hi in zip(box['min'], position, box['max'])))


def move_target(position, heading_deg, front_m, up_m):
    """Resolve heading-relative forward and up to PX4 north/east/down meters."""
    n, e, d = position
    yaw = math.radians(heading_deg)
    return n + math.cos(yaw) * front_m, e + math.sin(yaw) * front_m, d - up_m


def body_displacement(start, end, heading_deg):
    n, e, d = (b - a for a, b in zip(start, end))
    yaw = math.radians(heading_deg)
    return dict(front_m=math.cos(yaw) * n + math.sin(yaw) * e, up_m=-d)


def angle(deg):
    return (deg + 180.) % 360. - 180.


def _validate(value, schema):
    kind = schema['type']
    if kind == 'string':
        return (isinstance(value, str) and bool(value.strip())
                and schema['minLength'] <= len(value) <= schema['maxLength'])
    if kind == 'number':
        return finite_number(value) and schema['minimum'] <= value <= schema['maximum']
    return (isinstance(value, list) and schema['minItems'] <= len(value) <= schema['maxItems']
            and all(_validate(v, schema['items']) for v in value))


def parse_call(call, allowed):
    name, args = call['name'], call['arguments']
    if not isinstance(name, str) or name not in allowed:
        raise ValueError('tool not enabled')
    schema = next(t['function']['parameters'] for t in TOOLS if t['function']['name'] == name)
    if not schema['required']:
        args = {}  # Qwen tends to fill something in. These tools have nothing to set.
    if not isinstance(args, dict) or set(args) != set(schema['required']):
        raise ValueError(f'{name} takes exactly: ' + (', '.join(schema['required']) or 'no arguments')
                         + f', got: {args!r}'[:200])
    for k, v in args.items():
        if not _validate(v, schema['properties'][k]):
            raise ValueError(f'invalid argument: {k}={v!r}, expected {schema["properties"][k]}')
    if 'roi' in args and not (args['roi'][0] < args['roi'][2] and args['roi'][1] < args['roi'][3]):
        raise ValueError('ROI must have positive width and height')
    if name == 'climb' and abs(args['up_m']) < MOVE_MIN_M:
        raise ValueError('up_m must be at least 0.02 meters in magnitude')
    if name == 'turn' and args['yaw_delta_deg'] == 0:
        raise ValueError('yaw_delta_deg must be nonzero')
    return name, args


def can_move_or_turn(state):
    return (state.simulation and state.action_authorized and state.pose_valid
            and state.position_hold_confirmed and state.mode == 'airborne_hold'
            and finite_number(state.heading_deg) and valid_position(state.position_m))


def endpoint_tolerance(operation, start, target):
    if operation == 'move':
        return min(.04, math.dist(start, target) / 2.) + 1e-6
    return .08 + 1e-6 if operation == 'stop' else .25


def confirmed_receipt(receipt, state, operation):
    return (isinstance(receipt, ActionReceipt) and receipt.operation == operation and receipt.settled is True
            and isinstance(receipt.request_id, str) and bool(receipt.request_id)
            and isinstance(receipt.pose_epoch, str) and bool(receipt.pose_epoch)
            and type(receipt.finished_ns) is int and 0 < receipt.finished_ns <= state.stamp_ns
            and receipt.pose_epoch == state.pose_epoch and can_move_or_turn(state)
            and finite_number(receipt.heading_deg) and valid_position(receipt.position_m)
            and math.dist(state.position_m, receipt.position_m) <= .25
            and abs(angle(state.heading_deg - receipt.heading_deg)) <= 5.)


class ToolExecutor:
    """Run one validated call. `session` holds frames, frame_number and last_action."""

    def __init__(self, body: Body):
        self.body = body

    @staticmethod
    def state_dict(state):
        return dict(mode=state.mode, pose_valid=state.pose_valid, pose_epoch=state.pose_epoch,
                    stamp_ns=state.stamp_ns, heading_deg=state.heading_deg, position_m=state.position_m,
                    position_axes=['north', 'east', 'down'], position_hold_confirmed=state.position_hold_confirmed,
                    action_authorized=state.action_authorized, translation_authorized=state.translation_authorized,
                    startup_box_m=deepcopy(state.startup_box_m), simulation=state.simulation)

    @staticmethod
    def brief(result):
        """The part of a result the model needs. The audit keeps all of it."""
        keys = ('status', 'reason', 'hint', 'frame_id', 'photo', 'heading_deg', 'after_action_id', 'range_m',
                'bearing_deg', 'actual_yaw_delta_deg', 'actual_body_displacement_m', 'position_m', 'roi')

        def rounded(value):
            if isinstance(value, float):
                return round(value, 2)
            if isinstance(value, dict):
                return {k: rounded(v) for k, v in value.items()}
            return [rounded(v) for v in value] if isinstance(value, (list, tuple)) else value
        return {key: rounded(result[key]) for key in keys if key in result}

    @staticmethod
    def unavailable(frames, state, *, motion_allowed=False, motion_unconfirmed=False):
        reasons = {}
        if not state.simulation or not state.pose_valid:
            reason = '仅支持仿真。' if not state.simulation else '仿真定位无效。'
            reasons.update(look=reason, hover=reason)
        elif not state.action_authorized:
            reasons['hover'] = '飞控未授权动作。'
        if not frames:
            reasons.update(zoom='还没有图。', range='还没有图。')
        if motion_unconfirmed:
            reasons.update(dict.fromkeys(MOTIONS, '上次停止未确认。'))
        elif not can_move_or_turn(state):
            reasons.update(dict.fromkeys(MOTIONS, reasons.get('hover', '尚未确认飞控定点保持。')))
        elif motion_allowed is not True:
            reasons.update(dict.fromkeys(TRANSLATIONS, '操作者未允许移动。'))
        elif not state.translation_authorized:
            reasons.update(dict.fromkeys(TRANSLATIONS, '仿真机体未授权移动。'))
        elif not in_startup_box(state.position_m, state.startup_box_m):
            reasons.update(dict.fromkeys(TRANSLATIONS, '当前位置不在有效活动盒内。'))
        return reasons

    async def execute(self, session, call_id, name, args, *, run, emit, motion_allowed=False):
        """Return the full result and an optional JPEG for the model to see."""
        if name == 'look':
            return await self._look(session, call_id, run, emit)
        if name in ('zoom', 'range'):
            frame = session.frames.get(args['frame_id'])
            if frame is None:
                raise Rejected('这张图已不在缓存里，请重新拍。')
            if name == 'zoom':
                try:
                    image, geometry = crop_jpeg(frame, args['roi'])
                except ValueError as exc:
                    raise Rejected(str(exc)) from None
                return dict(status='succeeded', frame_id=args['frame_id'], **geometry), image
            try:
                return dict(measure(frame, args['roi']), status='succeeded', frame_id=args['frame_id']), None
            except MeasurementError as exc:
                return dict(status='not_confirmed', reason=str(exc), frame_id=args['frame_id'],
                            hint='缩小框，只保留一小块深度连续的实心表面。'), None
        if name in MOTIONS:
            result = await self._motion(session, call_id, name, args, run, emit, motion_allowed)
            try:
                photo, image = await self._look(session, call_id, run, emit)
            except Rejected as exc:
                return dict(result, photo=f'未拍到新图：{exc}'), None
            return dict(result, frame_id=photo['frame_id'], frame=photo['frame']), image
        if name == 'hover':
            try:
                receipt = await run(self.body.stop)
                current = await run(self.body.state)
            except Rejected as exc:
                raise UnverifiedMotion(str(exc)) from exc
            if not confirmed_receipt(receipt, current, 'stop'):
                raise UnverifiedMotion('PX4 did not confirm actual stop and hold')
            session.last_action = 'a' + call_id[1:], receipt
            return dict(status='succeeded', action_id=session.last_action[0], request_id=receipt.request_id,
                        finished_ns=receipt.finished_ns, position_m=receipt.position_m,
                        heading_deg=receipt.heading_deg, metrics=deepcopy(receipt.metrics)), None
        raise AssertionError(name)

    async def _look(self, session, call_id, run, emit):
        s = await run(self.body.state)
        if not s.simulation or not s.pose_valid:
            raise Rejected('position not valid in simulation')
        after, action_id = s.stamp_ns, None
        if session.last_action is not None and session.last_action[1].pose_epoch == s.pose_epoch:
            action_id, receipt = session.last_action
            after = max(after, receipt.finished_ns)
        frame = await run(lambda: self.body.observe(after_ns=after, pose_epoch=s.pose_epoch))
        verify = await run(self.body.state)
        if (not verify.simulation or not verify.pose_valid or verify.pose_epoch != s.pose_epoch
                or frame.pose_epoch != s.pose_epoch or not after < frame.stamp_ns <= verify.stamp_ns
                or not re.fullmatch(r'[A-Za-z0-9_-]{1,96}', frame.id)
                or any(frame.id == previous.id for previous in session.frames.values())):
            raise Rejected('observation is stale, duplicated, or from a different pose epoch')
        session.frame_number += 1
        ref = f'f{session.frame_number}'
        emit('frame_saved', call_id=call_id, frame_ref=ref, frame_id=frame.id, stamp_ns=frame.stamp_ns,
             after_ns=after, after_action_id=action_id)
        session.frames[ref] = frame
        return dict(status='succeeded', frame_id=ref, heading_deg=verify.heading_deg, position_m=verify.position_m,
                    after_action_id=action_id, frame=frame.metadata()), frame.image_jpeg

    async def _motion(self, session, call_id, name, args, run, emit, motion_allowed):
        s = await run(self.body.state)
        reason = self.unavailable(session.frames, s, motion_allowed=motion_allowed).get(name)
        if reason is not None:
            raise Rejected(reason)
        move = name in TRANSLATIONS
        operation = 'move' if move else 'turn'
        displacement = dict(front_m=args.get('distance_m', 0.), up_m=args.get('up_m', 0.)) if move else {}
        if move and not in_startup_box(move_target(s.position_m, s.heading_deg, **displacement), s.startup_box_m):
            raise Rejected('move target is outside the startup box')
        action = 'a' + call_id[1:]
        emit('action_requested', call_id=call_id, action_id=action, operation=name)
        receipt = await run(lambda: getattr(self.body, operation)(action_id=action, **(displacement or args)))
        current = await run(self.body.state)
        if (not confirmed_receipt(receipt, current, operation) or receipt.action_id != action
                or receipt.pose_epoch != s.pose_epoch or receipt.finished_ns <= s.stamp_ns
                or not valid_position(receipt.start_position_m) or not valid_position(receipt.target_position_m)
                or not finite_number(receipt.start_heading_deg) or not finite_number(receipt.target_heading_deg)
                or math.dist(s.position_m, receipt.start_position_m) > .25
                or abs(angle(s.heading_deg - receipt.start_heading_deg)) > 5.
                or math.dist(receipt.position_m, receipt.target_position_m) > endpoint_tolerance(
                    operation, receipt.start_position_m, receipt.target_position_m)
                or abs(angle(receipt.heading_deg - receipt.target_heading_deg)) > 5.):
            raise UnverifiedMotion(f'PX4 did not confirm actual {name} completion')
        if move:
            expected = move_target(receipt.start_position_m, receipt.start_heading_deg, **displacement)
            target_matches = (math.dist(expected, receipt.target_position_m) <= .001
                              and abs(angle(receipt.target_heading_deg - receipt.start_heading_deg)) <= .001
                              and in_startup_box(receipt.position_m, s.startup_box_m)
                              and in_startup_box(receipt.target_position_m, s.startup_box_m))
        else:
            target_matches = (abs(angle(receipt.target_heading_deg - s.heading_deg - args['yaw_delta_deg'])) <= 5.
                              and math.dist(receipt.start_position_m, receipt.target_position_m) <= .25)
        if not target_matches:
            raise UnverifiedMotion(f'PX4 {name} receipt does not match the requested target')
        session.last_action = action, receipt
        result = dict(status='succeeded', action_id=action, request_id=receipt.request_id,
                      finished_ns=receipt.finished_ns, pose_epoch=receipt.pose_epoch, operation=name,
                      initial_heading_deg=receipt.start_heading_deg, heading_deg=receipt.heading_deg,
                      target_heading_deg=receipt.target_heading_deg, initial_position_m=receipt.start_position_m,
                      target_position_m=receipt.target_position_m, position_m=receipt.position_m,
                      metrics=deepcopy(receipt.metrics))
        if move:
            result.update(requested_body_displacement_m=displacement, actual_body_displacement_m=body_displacement(
                receipt.start_position_m, receipt.position_m, receipt.start_heading_deg))
        else:
            result.update(requested_yaw_delta_deg=args['yaw_delta_deg'],
                          actual_yaw_delta_deg=angle(receipt.heading_deg - receipt.start_heading_deg))
        return result
