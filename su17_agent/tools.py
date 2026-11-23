"""Model tool contracts and evidence checks for the simulated body."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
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
MOVE_AXES = ("front_m", "right_m", "up_m")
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
    async def turn(self, *, action_id: str, yaw_delta_deg: float | None = None,
                   target_heading_deg: float | None = None) -> ActionReceipt: ...
    async def move(self, *, action_id: str, front_m: float, right_m: float, up_m: float) -> ActionReceipt: ...
    async def stop(self) -> ActionReceipt: ...
    async def hold(self) -> BodyState: ...


def _tool(name, description, properties=None, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {},
                       "required": list(required), "additionalProperties": False}}}


TOOLS = (
    _tool("look", "用空参数拍摄新的前视 RGB-D，不移动也不转向。程序检查拍摄晚于同一定位参考系中最近确认完成的动作。"),
    _tool("zoom", "裁切并放大指定原图的一块区域，不移动、不重拍，也不增加细节。ROI 为原图左上原点归一化坐标 [x1,y1,x2,y2]。",
          {"frame_id": ID, "roi": BOX}, ("frame_id", "roi")),
    _tool("range", "在原始 RGB-D 帧中测可见表面斜距。ROI 为原图的归一化坐标；框住连续实心表面，避开边缘和背景。可用第二个框估计两处可见表面的水平间距。",
          {"frame_id": ID, "roi": BOX, "reference_roi": BOX}, ("frame_id", "roi")),
    _tool("review", "查看已保存的观测和证据；给 frame_id 可重新查看指定原图，不重拍。", {"frame_id": ID}),
    _tool("read_status", "刷新当前仿真飞控状态，不移动。"),
    _tool("turn", "原地转向，单位为度，右转为正。PX4 确认稳定后才算完成。",
          {"yaw_delta_deg": {"type": "number", "minimum": -TURN_LIMIT_DEG, "maximum": TURN_LIMIT_DEG}},
          ("yaw_delta_deg",)),
    _tool("move", "按当前航向相对移动：水平向前、水平向右、垂直向上，单位为米，反方向为负，未使用的方向填 0。单次位移长度为 0.02–0.50 米。仅在操作者允许且目标位于仿真限制范围内时执行。",
          {axis: {"type": "number", "minimum": -MOVE_LIMIT_M, "maximum": MOVE_LIMIT_M} for axis in MOVE_AXES},
          MOVE_AXES),
    _tool("stop", "停止任务运动，并等 PX4 确认已在当前位置保持；不降落。"),
)


TOOL_NAMES = frozenset(t['function']['name'] for t in TOOLS)
_ABSOLUTE_TURN = _tool('turn', '原地转向到 PX4 航向 target_heading_deg（0–360°，顺时针增加，0 与 360 相同）。'
                       '走最短方向，每次最多 45°；超出时只走一步，回执区分本步目标和最终目标。',
                       {'target_heading_deg': {'type': 'number', 'minimum': 0., 'maximum': 360.}},
                       ('target_heading_deg',))


def _definitions(absolute_turn):
    return (_ABSOLUTE_TURN if absolute_turn and tool['function']['name'] == 'turn' else tool for tool in TOOLS)


def schemas(allowed, *, frame_ids=None, absolute_turn=False):
    output = deepcopy([t for t in _definitions(absolute_turn) if t['function']['name'] in allowed])
    for tool in output:
        function = tool['function']
        p = function['parameters']
        props = p['properties']
        if 'frame_id' in props and frame_ids is not None:
            if frame_ids:
                props['frame_id']['enum'] = list(frame_ids)
            elif 'frame_id' not in p['required']:
                del props['frame_id']
        for name, spec in props.items():
            if name not in p['required']:
                props[name] = {'anyOf': [spec, {'type': 'null'}], 'default': None}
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


def move_target(position, heading_deg, front_m, right_m, up_m):
    """Resolve heading-relative front/right/up to PX4 north/east/down meters."""
    n, e, d = position
    yaw = math.radians(heading_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    return n + c * front_m - s * right_m, e + s * front_m + c * right_m, d - up_m


def body_displacement(start, end, heading_deg):
    n, e, d = (b - a for a, b in zip(start, end))
    yaw = math.radians(heading_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    return dict(zip(MOVE_AXES, (c * n + s * e, -s * n + c * e, -d)))


def angle(deg):
    return (deg + 180.) % 360. - 180.


def heading_step(current_deg, target_deg):
    # At exactly 180° either way is equally short; angle() chooses left.
    delta = angle(target_deg - current_deg)
    return angle(current_deg + max(-TURN_LIMIT_DEG, min(TURN_LIMIT_DEG, delta)))


def _validate(value, schema):
    kind = schema['type']
    if kind == 'string':
        return (isinstance(value, str) and bool(value.strip())
                and schema.get('minLength', 0) <= len(value) <= schema.get('maxLength', 3000)
                and ('enum' not in schema or value in schema['enum']))
    if kind == 'number':
        return finite_number(value) and schema['minimum'] <= value <= schema['maximum']
    if kind == 'array':
        return (isinstance(value, list) and schema.get('minItems', 0) <= len(value) <= schema['maxItems']
                and all(_validate(v, schema['items']) for v in value))
    raise ValueError(f'unsupported schema: {kind}')


def parse_call(call, allowed, *, absolute_turn=False):
    if not isinstance(call, dict) or set(call) != {'name', 'arguments'}:
        raise ValueError('expected one tool call')
    name, args = call['name'], call['arguments']
    if not isinstance(name, str) or name not in allowed:
        raise ValueError('tool not enabled')
    schema = next((t['function']['parameters'] for t in _definitions(absolute_turn)
                   if t['function']['name'] == name), None)
    if schema is None:
        raise ValueError('unknown tool')
    if not isinstance(args, dict) or not set(args) <= set(schema['properties']):
        raise ValueError('tool arguments contain unrecognized fields')
    # Some tool decoders emit null for omitted optional arguments.
    args = {k: v for k, v in args.items() if v is not None or k in schema['required']}
    missing = set(schema['required']) - set(args)
    if missing:
        raise ValueError('missing argument: ' + ', '.join(sorted(missing)))
    for k, v in args.items():
        if not _validate(v, schema['properties'][k]):
            raise ValueError(f'invalid argument: {k}')
    if any(k in args and not (args[k][0] < args[k][2] and args[k][1] < args[k][3])
           for k in ('roi', 'reference_roi')):
        raise ValueError('ROI must have positive width and height')
    if name == 'move' and not MOVE_MIN_M <= math.hypot(*(args[axis] for axis in MOVE_AXES)) <= MOVE_LIMIT_M:
        raise ValueError('move vector length must be between 0.02 and 0.50 meters')
    if name == 'turn' and not absolute_turn and args['yaw_delta_deg'] == 0:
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
    def __init__(self, body: Body, *, absolute_turn=False):
        self.body = body
        self.absolute_turn = absolute_turn

    @staticmethod
    def state_dict(state):
        return dict(mode=state.mode, pose_valid=state.pose_valid, pose_epoch=state.pose_epoch,
                    stamp_ns=state.stamp_ns, heading_deg=state.heading_deg, position_m=state.position_m,
                    position_axes=['north', 'east', 'down'], position_hold_confirmed=state.position_hold_confirmed,
                    action_authorized=state.action_authorized, translation_authorized=state.translation_authorized,
                    startup_box_m=deepcopy(state.startup_box_m), simulation=state.simulation)

    @staticmethod
    def unavailable(task, state, *, motion_allowed=False, motion_unconfirmed=False):
        reasons = {}
        if not state.simulation or not state.pose_valid:
            reason = '仅支持仿真。' if not state.simulation else '仿真定位无效。'
            reasons.update(look=reason, stop=reason)
        elif not state.action_authorized:
            reasons['stop'] = '飞控未授权动作。'
        if not task.frames:
            reasons.update(zoom='没有可用原图；先拍摄。', range='没有可用原图；先拍摄。')
        if motion_unconfirmed:
            reasons.update(turn='上次停止未确认。', move='上次停止未确认。')
        elif not can_move_or_turn(state):
            reason = reasons.get('stop')
            if reason is None:
                reason = ('尚未确认飞控定点保持。' if state.mode != 'airborne_hold'
                          or not state.position_hold_confirmed else '位姿数据无效。')
            reasons.update(turn=reason, move=reason)
        elif motion_allowed is not True:
            reasons['move'] = '操作者未允许平移。'
        elif not state.translation_authorized:
            reasons['move'] = '仿真机体未授权平移。'
        elif not in_startup_box(state.position_m, state.startup_box_m):
            reasons['move'] = '当前位置不在有效活动盒内。'
        return reasons

    @staticmethod
    def allowed(task, state, **permissions):
        return TOOL_NAMES - ToolExecutor.unavailable(task, state, **permissions).keys()

    async def execute(self, task, call_id, name, args, *, run, emit, motion_allowed=False):
        try:
            _, args = parse_call(dict(name=name, arguments=args), {name}, absolute_turn=self.absolute_turn)
        except ValueError as exc:
            raise Rejected(str(exc)) from None
        if name == 'read_status':
            s = await run(self.body.state)
            result = dict(status='succeeded', body=self.state_dict(s), evidence_id=call_id)
        elif name == 'look':
            return await self._look(task, call_id, run, emit)
        elif name in ('zoom', 'range'):
            ref = args['frame_id']
            frame = task.frames[ref]
            if name == 'zoom':
                try:
                    image, geometry = crop_jpeg(frame, args['roi'])
                except ValueError as exc:
                    raise Rejected(str(exc)) from None
                task.image_frame, task.image_jpeg = ref, image
                result = dict(status='succeeded', evidence_id=call_id, frame_id=ref,
                              source_jpeg_sha256=task.facts[ref]['jpeg_sha256'],
                              crop_jpeg_sha256=hashlib.sha256(image).hexdigest(), **geometry)
            else:
                try:
                    measurement = measure(frame, args['roi'], args.get('reference_roi'))
                except MeasurementError as exc:
                    task.image_frame, task.image_jpeg = ref, None
                    return dict(status='not_confirmed', reason=str(exc), roi=args['roi'], frame_id=ref,
                                hint='缩小框，只保留物体上深度连续的一小块实心表面。不要重复同一框。')
                measurement['frame_id'] = ref
                result = dict(status='succeeded', evidence_id=call_id, **measurement)
        elif name == 'review':
            if 'frame_id' in args:
                ref = args['frame_id']
                if ref not in task.frames:
                    raise Rejected('unknown frame_id')
                task.image_frame, task.image_jpeg = ref, None
                return dict(status='succeeded', evidence_id=ref, **task.facts[ref])
            return await self._review(task, run)
        elif name in ('turn', 'move'):
            return await self._motion(task, call_id, name, args, run, emit, motion_allowed)
        elif name == 'stop':
            s = await run(self.body.state)
            if not s.simulation:
                raise Rejected('stop requires simulation')
            try:
                receipt = await run(self.body.stop)
                current = await run(self.body.state)
            except Rejected as exc:
                raise UnverifiedMotion(str(exc)) from exc
            if not confirmed_receipt(receipt, current, 'stop'):
                raise UnverifiedMotion('PX4 did not confirm actual stop and hold')
            action = 'a' + call_id[1:]
            task.last_action = action, receipt
            result = dict(status='succeeded', evidence_id=call_id, action_id=action, operation='stop',
                          body=self.state_dict(current), request_id=receipt.request_id,
                          finished_ns=receipt.finished_ns, settled=True,
                          position_m=receipt.position_m, heading_deg=receipt.heading_deg, pose_epoch=receipt.pose_epoch,
                          metrics=deepcopy(receipt.metrics))
        else:
            raise AssertionError(name)
        task.facts[call_id] = result
        return result

    async def _review(self, task, run):
        state = await run(self.body.state)
        historical = task.historical_evidence
        observations = [dict(frame_id=ref, stamp_ns=frame.stamp_ns, pose_epoch=frame.pose_epoch,
                             heading_deg=frame.px4_heading.heading_deg if frame.px4_heading else None,
                             camera_hfov_deg=round(frame.camera_hfov_deg, 2), historical=ref in historical,
                             current_epoch=(state.simulation and state.pose_valid and frame.pose_epoch == state.pose_epoch
                                             and frame.stamp_ns <= state.stamp_ns))
                        for ref, frame in task.frames.items()]
        fields = ('frame_id', 'stamp_ns', 'pose_epoch', 'range_m', 'bearing_deg', 'ground_separation_m',
                  'requested_heading_deg', 'requested_heading_reached', 'target_heading_deg',
                  'operation', 'status', 'finished_ns', 'heading_deg', 'position_m', 'actual_yaw_delta_deg',
                  'requested_body_displacement_m', 'actual_body_displacement_m', 'settled', 'metrics')
        evidence = []
        for evidence_id, fact in list(task.facts.items())[-12:]:
            if evidence_id not in task.frames:
                summary = {key: deepcopy(fact[key]) for key in fields if key in fact}
                epoch = fact.get('pose_epoch')
                summary.update(evidence_id=evidence_id, historical=evidence_id in historical,
                               current_epoch=epoch == state.pose_epoch if epoch is not None else None)
                evidence.append(summary)
        return dict(status='succeeded', observations=observations, evidence=evidence)

    async def _look(self, task, call_id, run, emit):
        s = await run(self.body.state)
        if not s.simulation or not s.pose_valid:
            raise Rejected('position not valid in simulation')
        after, action_id = s.stamp_ns, None
        if task.last_action is not None:
            ident, receipt = task.last_action
            if receipt.pose_epoch == s.pose_epoch:
                after, action_id = max(after, receipt.finished_ns), ident
        frame = await run(lambda: self.body.observe(after_ns=after, pose_epoch=s.pose_epoch))
        verify = await run(self.body.state)
        if (not verify.simulation or not verify.pose_valid or verify.pose_epoch != s.pose_epoch
                or frame.pose_epoch != s.pose_epoch or not after < frame.stamp_ns <= verify.stamp_ns
                or not re.fullmatch(r'[A-Za-z0-9_-]{1,96}', frame.id)
                or any(frame.id == previous.id for previous in task.frames.values())):
            raise Rejected('observation is stale, duplicated, or from a different pose epoch')
        if (action_id is not None and frame.px4_heading is not None
                and frame.px4_heading.attitude_received_ns < receipt.finished_ns):
            # The photo is new, but this attitude message predates the confirmed action.
            frame = replace(frame, px4_heading=None)
        task.frame_number += 1
        ref = f'f{task.frame_number}'
        emit('frame_saved', call_id=call_id, evidence_id=ref, frame_id=frame.id, stamp_ns=frame.stamp_ns,
             after_ns=after, after_action_id=action_id)
        task.frames[ref] = frame
        task.image_frame, task.image_jpeg = ref, None
        evidence = dict(frame=dict(frame.metadata(), frame_id=ref),
                        jpeg_sha256=hashlib.sha256(frame.image_jpeg).hexdigest())
        if action_id is not None:
            evidence['after_action_id'] = action_id
        task.facts[ref] = evidence
        return dict(status='succeeded', evidence_id=ref, **evidence)

    async def _motion(self, task, call_id, name, args, run, emit, motion_allowed):
        s = await run(self.body.state)
        reason = self.unavailable(task, s, motion_allowed=motion_allowed).get(name)
        if reason is not None:
            raise Rejected(reason)
        if task.pose_epoch is not None and s.pose_epoch != task.pose_epoch:
            raise Rejected('position origin changed')
        displacement = tuple(args[axis] for axis in MOVE_AXES) if name == 'move' else None
        if name == 'move' and not in_startup_box(move_target(s.position_m, s.heading_deg, *displacement), s.startup_box_m):
            raise Rejected('move target is outside the startup box')
        task.pose_epoch = s.pose_epoch
        task.attempted_action = True
        task.active_action = action = 'a' + call_id[1:]
        emit('action_requested', call_id=call_id, action_id=action, operation=name)
        try:
            receipt = await run(lambda: getattr(self.body, name)(action_id=action, **args))
        finally:
            task.active_action = None
        current = await run(self.body.state)
        if (not confirmed_receipt(receipt, current, name) or receipt.action_id != action
                or receipt.pose_epoch != s.pose_epoch or receipt.finished_ns <= s.stamp_ns
                or not valid_position(receipt.start_position_m) or not valid_position(receipt.target_position_m)
                or not finite_number(receipt.start_heading_deg) or not finite_number(receipt.target_heading_deg)
                or math.dist(s.position_m, receipt.start_position_m) > .25
                or abs(angle(s.heading_deg - receipt.start_heading_deg)) > 5.
                or math.dist(receipt.position_m, receipt.target_position_m) > endpoint_tolerance(
                    name, receipt.start_position_m, receipt.target_position_m)
                or abs(angle(receipt.heading_deg - receipt.target_heading_deg)) > 5.):
            raise UnverifiedMotion(f'PX4 did not confirm actual {name} completion')
        if name == 'move':
            expected = move_target(receipt.start_position_m, receipt.start_heading_deg, *displacement)
            target_matches = (math.dist(expected, receipt.target_position_m) <= .001
                              and abs(angle(receipt.target_heading_deg - receipt.start_heading_deg)) <= .001
                              and in_startup_box(receipt.position_m, s.startup_box_m)
                              and in_startup_box(receipt.target_position_m, s.startup_box_m))
        else:
            if self.absolute_turn:
                target = args['target_heading_deg']
                expected_yaw = heading_step(s.heading_deg, target)
                # Two samples around the antipode can legitimately choose opposite shortest turns.
                opposite = 2. * s.heading_deg - expected_yaw
                yaw_matches = (abs(angle(receipt.target_heading_deg - expected_yaw)) <= 5.
                               or (abs(angle(target - s.heading_deg)) >= 175.
                                   and abs(angle(receipt.target_heading_deg - opposite)) <= 5.))
            else:
                yaw_matches = abs(angle(receipt.target_heading_deg - s.heading_deg - args['yaw_delta_deg'])) <= 5.
            target_matches = (yaw_matches
                              and math.dist(receipt.start_position_m, receipt.target_position_m) <= .25)
        if not target_matches:
            raise UnverifiedMotion(f'PX4 {name} receipt does not match the requested target')
        task.last_action = action, receipt
        result = dict(status='succeeded', action_id=action, evidence_id=action, request_id=receipt.request_id,
                      finished_ns=receipt.finished_ns, pose_epoch=receipt.pose_epoch, operation=name,
                      initial_heading_deg=receipt.start_heading_deg, heading_deg=receipt.heading_deg,
                      target_heading_deg=receipt.target_heading_deg, initial_position_m=receipt.start_position_m,
                      target_position_m=receipt.target_position_m, position_m=receipt.position_m, settled=True,
                      metrics=deepcopy(receipt.metrics))
        if name == 'turn':
            result['actual_yaw_delta_deg'] = angle(receipt.heading_deg - receipt.start_heading_deg)
            if self.absolute_turn:
                target = args['target_heading_deg'] % 360.
                result.update(requested_heading_deg=target,
                              requested_heading_reached=abs(angle(receipt.heading_deg - target)) <= 3.)
            else:
                result['requested_yaw_delta_deg'] = args['yaw_delta_deg']
        else:
            result.update(requested_body_displacement_m=args.copy(), actual_body_displacement_m=body_displacement(
                receipt.start_position_m, receipt.position_m, receipt.start_heading_deg))
        task.facts[action] = result
        return result
