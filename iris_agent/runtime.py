"""Run one task at a time, keeping flight operations outside model decisions."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import math
import re
import threading
import time
from typing import Protocol
from uuid import uuid4

from .observation import Frame, MeasurementError, measure
from .tools import TOOLS, parse_call, schemas


class Rejected(RuntimeError):
    """A body adapter could not safely carry out a tool request."""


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


@dataclass(frozen=True)
class ActionReceipt:
    action_id: str
    finished_ns: int
    heading_deg: float
    settled: bool


class Body(Protocol):
    """Adapter owns the control loop, validity/authority checks and hold-on-interrupt.

    State stamps, frame stamps and action completion share one simulation clock.
    Cancellation of an operation must stop issuing its targets; hold() must also
    be usable while an interrupted command is unwinding. No hardware adapters.
    """
    async def state(self) -> BodyState: ...
    async def observe(self, *, after_ns: int, pose_epoch: str) -> Frame: ...
    async def look(self, *, action_id: str, yaw_delta_deg: float) -> ActionReceipt: ...
    async def hold(self) -> BodyState: ...


class Model(Protocol):
    def decide(self, context: dict, *, tools: list[dict], image: bytes | None,
               timeout: float) -> dict: ...


@dataclass(frozen=True)
class Limits:
    model_calls: int = 8
    observations: int = 3
    turns: int = 2
    task_seconds: float = 90.
    model_seconds: float = 15.
    body_seconds: float = 8.

    def __post_init__(self):
        for name in ('model_calls', 'observations', 'turns'):
            if type(getattr(self, name)) is not int or not 0 <= getattr(self, name) <= 50:
                raise ValueError(f'invalid {name}')
        for name in ('task_seconds', 'model_seconds', 'body_seconds'):
            n = getattr(self, name)
            if type(n) not in (int, float) or not 0 < n <= 900 or not math.isfinite(n):
                raise ValueError(f'invalid {name}')


@dataclass
class _Task:
    id: str
    instruction: str
    deadline: float
    limits: Limits
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    frames: dict[str, Frame] = field(default_factory=dict)
    facts: dict[str, dict] = field(default_factory=dict)
    actions: dict[str, ActionReceipt] = field(default_factory=dict)
    frame_headings: dict[str, float | None] = field(default_factory=dict)
    uses: dict[str, int] = field(default_factory=lambda: dict(model_calls=0, observations=0, turns=0))
    answers: list[str] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    last: dict | None = None
    image_frame: str | None = None
    pose_epoch: str | None = None
    status: str = 'running'
    active_action: str | None = None
    attempted_action: bool = False


class _Stop(Exception):
    pass


class _UnverifiedMotion(Exception):
    pass


def _text(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 2000:
        raise ValueError('enter 1–2000 characters')
    return value.strip()


class Agent:
    def __init__(self, model: Model, body: Body, limits: Limits | None = None):
        self.model, self.body = model, body
        self.limits = limits or Limits()
        self._task: _Task | None = None
        self._driving = False
        # A timed-out synchronous HTTP call may still be returning on its thread.
        # Never accumulate unbounded requests or allow a late response to act.
        self._model_slot = threading.Lock()

    @property
    def task_id(self):
        return self._task.id if self._task else None

    def history(self):
        return deepcopy(self._task.events if self._task else [])

    async def cancel(self, task_id):
        task = self._task
        if task is None or task.id != task_id or task.status not in ('running', 'waiting'):
            return False
        self._log(task, 'stop_requested')
        task.stop.set()
        if not self._driving:
            self._driving = True
            try:
                await self._done(task, 'cancelled', '任务已取消。', reason='user_stop', hold=task.attempted_action)
            finally:
                self._driving = False
        return True

    async def run(self, instruction):
        if self._driving or (self._task and self._task.status == 'waiting'):
            raise RuntimeError('finish or cancel the current task first')
        instruction = _text(instruction)
        now = asyncio.get_running_loop().time()
        task = _Task(uuid4().hex, instruction, now + self.limits.task_seconds, self.limits)
        self._task = task
        self._log(task, 'task_started', instruction=instruction)
        return await self._drive(task)

    async def resume(self, task_id, answer):
        task = self._task
        if self._driving or task is None or task.id != task_id or task.status != 'waiting' or task.stop.is_set():
            raise RuntimeError('no matching task is waiting')
        task.answers.append(_text(answer))
        self._log(task, 'user_answer', answer=task.answers[-1])
        task.status = 'running'
        return await self._drive(task)

    def _log(self, task, event, **data):
        task.events.append(dict(seq=len(task.events)+1, task_id=task.id, event=event,
                                wall_monotonic_ns=time.monotonic_ns(), **deepcopy(data)))

    async def _race(self, task, operation, limit):
        if task.stop.is_set():
            raise _Stop
        remaining = min(limit, task.deadline - asyncio.get_running_loop().time())
        if remaining <= 0:
            raise TimeoutError
        work = asyncio.ensure_future(operation())
        stop = asyncio.create_task(task.stop.wait())
        try:
            done, _ = await asyncio.wait((work, stop), timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
            if task.stop.is_set():
                raise _Stop
            if work not in done:
                raise TimeoutError
            return work.result()
        finally:
            for pending in (work, stop):
                if not pending.done():
                    pending.cancel()
                pending.add_done_callback(lambda f: None if f.cancelled() else f.exception())

    async def _body(self, task, operation):
        return await self._race(task, operation, task.limits.body_seconds)

    async def _model(self, task, context, definitions, image):
        if not self._model_slot.acquire(blocking=False):
            raise Rejected('previous model request is still closing')
        loop = asyncio.get_running_loop()
        reply = loop.create_future()
        deadline = min(task.limits.model_seconds, task.deadline - loop.time())

        def deliver(success, value):
            if not reply.done():
                (reply.set_result if success else reply.set_exception)(value)

        def worker():
            try:
                value = self.model.decide(context, tools=definitions, image=image, timeout=max(.001, deadline))
                result = True, value
            except Exception as exc:
                result = False, exc
            finally:
                self._model_slot.release()
            try:
                loop.call_soon_threadsafe(deliver, *result)
            except RuntimeError:
                pass  # The task already ended and its event loop has closed.

        try:
            threading.Thread(target=worker, name='iris-model', daemon=True).start()
        except BaseException:
            self._model_slot.release()
            raise
        return await reply

    @staticmethod
    def _state_dict(body):
        return dict(mode=body.mode, pose_valid=body.pose_valid, pose_epoch=body.pose_epoch,
                    stamp_ns=body.stamp_ns, heading_deg=body.heading_deg, position_m=body.position_m,
                    position_hold_confirmed=body.position_hold_confirmed,
                    action_authorized=body.action_authorized, simulation=body.simulation)

    def _snapshot(self, task, body):
        known = [{'frame_id': f.id, 'stamp_ns': f.stamp_ns, 'pose_epoch': f.pose_epoch,
                  'heading_deg': task.frame_headings[f.id], 'horizontal_fov_deg': math.degrees(
                      math.atan2(f.width - .5 - f.cx, f.fx) + math.atan2(f.cx + .5, f.fx)),
                  'current_epoch': f.pose_epoch == body.pose_epoch}
                 for f in task.frames.values()]
        measurements = [{k: deepcopy(v) for k, v in fact.items()
                         if k in ('evidence_id', 'frame_id', 'pose_epoch', 'range_m', 'bearing_deg',
                                  'ground_separation_m', 'valid_depth_ratio')}
                        for fact in task.facts.values() if 'range_m' in fact]
        memory = dict(observations=known, evidence=list(task.facts))
        if measurements:
            memory['measurements'] = measurements
        if task.actions:
            memory['settled_actions'] = [deepcopy(task.facts[a]) for a in task.actions]
        return dict(task_id=task.id, user_instruction=task.instruction, user_answers=task.answers[:],
                    state=self._state_dict(body), active_action=task.active_action,
                    memory=memory, last_tool=deepcopy(task.last),
                    attachment_frame_id=task.image_frame,
                    budget={k: getattr(task.limits, k) - v for k, v in task.uses.items()})

    async def _done(self, task, status, summary, evidence=(), reason=None, hold=False):
        task.status = status
        try:
            if hold:
                latest = await asyncio.wait_for(self.body.state(), timeout=min(1., task.limits.body_seconds))
                if latest.simulation and latest.pose_valid and latest.action_authorized:
                    await asyncio.wait_for(self.body.hold(), timeout=min(2., task.limits.body_seconds))
            latest = await asyncio.wait_for(self.body.state(), timeout=min(1., task.limits.body_seconds))
            body = self._state_dict(latest)
        except Exception:
            body = None
        result = dict(task_id=task.id, status=status, summary=summary, evidence_ids=list(evidence),
                      reason=reason, body=body)
        self._log(task, 'task_result', result=result)
        return result

    async def _drive(self, task):
        self._driving = True
        phase = 'body'
        try:
            while task.uses['model_calls'] < task.limits.model_calls:
                phase = 'body'
                state = await self._body(task, self.body.state)
                if not state.simulation:
                    return await self._done(task, 'failed', '该执行器只支持仿真。', reason='not_simulation')
                if task.attempted_action and (not state.pose_valid or not state.action_authorized
                                              or state.pose_epoch != task.pose_epoch
                                              or not state.position_hold_confirmed):
                    return await self._done(task, 'failed', '飞控状态已变化，任务停止。', reason='control_lost')
                allowed = {item['function']['name'] for item in TOOLS}
                if not (state.action_authorized and state.pose_valid and state.mode == 'airborne_hold'
                        and state.position_hold_confirmed and state.heading_deg is not None):
                    allowed.discard('look')
                if not state.action_authorized or not state.pose_valid:
                    allowed.discard('hold')
                if task.uses['turns'] >= task.limits.turns:
                    allowed.discard('look')
                if task.uses['observations'] >= task.limits.observations:
                    allowed.discard('observe')
                if not task.frames:
                    allowed.difference_update(('measure', 'recall', 'list_observations'))
                context = self._snapshot(task, state)
                frame = task.frames.get(task.image_frame)
                task.image_frame = None
                definitions = schemas(allowed, settled_actions=tuple(task.actions),
                                      evidence_ids=(*task.frames, *(x for x in task.facts if x not in task.frames)))
                task.uses['model_calls'] += 1
                self._log(task, 'model_request', context=context, enabled=sorted(allowed))
                phase = 'model'
                answer = await self._race(task, lambda: self._model(task, context, definitions,
                                                                    frame.image_jpeg if frame else None),
                                          task.limits.model_seconds)
                call_id = f"c{task.uses['model_calls']}"
                try:
                    name, args = parse_call(answer, allowed)
                except ValueError as exc:
                    candidate = answer.get('name') if isinstance(answer, dict) else None
                    tool = candidate if isinstance(candidate, str) and candidate in allowed else None
                    task.last = dict(call_id=call_id, status='rejected', reason=str(exc), tool=tool)
                    if tool is not None and isinstance(answer.get('arguments'), dict):
                        self._log(task, 'tool_requested', tool=tool, call_id=call_id, arguments=answer['arguments'])
                    self._log(task, 'tool_result', result=task.last)
                    continue
                phase = 'body'
                if task.stop.is_set():
                    raise _Stop
                self._log(task, 'tool_requested', tool=name, call_id=call_id, arguments=args)
                if name == 'ask_user':
                    task.last = dict(call_id=call_id, tool=name, status='waiting', question=args['question'])
                    return await self._done(task, 'waiting', args['question'])
                if name == 'finish':
                    refs = list(dict.fromkeys(args['evidence_ids']))
                    if set(refs) <= task.facts.keys() and (refs or args['status'] not in ('completed', 'partial')):
                        # A cited action can carry the image explicitly captured after it.
                        followed_by = [k for k in task.frames if task.facts[k].get('after_action_id') in refs]
                        refs = list(dict.fromkeys([*refs, *followed_by]))
                        task.last = dict(call_id=call_id, tool=name, status='accepted', evidence_ids=refs)
                        self._log(task, 'tool_result', result=task.last)
                        return await self._done(task, args['status'], args['summary'], refs)
                    task.last = dict(call_id=call_id, tool=name, status='rejected', reason='missing or unknown evidence')
                else:
                    try:
                        tool_result = await self._execute(task, call_id, name, args)
                    except MeasurementError as exc:
                        # Let the model revise its box while it can see the same source image.
                        task.image_frame = args['frame_id']
                        tool_result = dict(status='not_confirmed', reason=str(exc),
                                           roi=args['roi'], frame_id=args['frame_id'],
                                           hint='缩小框，只保留物体上深度连续的一小块实心表面。不要重复同一框；再测不到就如实交付图像和不确定性。')
                    except (Rejected, KeyError) as exc:
                        tool_result = dict(status='rejected', reason=str(exc))
                    task.last = dict(call_id=call_id, tool=name, **tool_result)
                self._log(task, 'tool_result', result=task.last)
            return await self._done(task, 'not_confirmed', '任务预算已用完。', reason='budget', hold=task.attempted_action)
        except _Stop:
            return await self._done(task, 'cancelled', '任务已取消。', reason='user_stop', hold=task.attempted_action)
        except asyncio.CancelledError:
            task.stop.set()
            await self._done(task, 'cancelled', '任务已取消。', reason='caller_cancelled', hold=task.attempted_action)
            raise
        except _UnverifiedMotion:
            return await self._done(task, 'failed', '未能验证转向完成。', reason='turn_unverified', hold=True)
        except TimeoutError:
            return await self._done(task, 'failed', '任务超时。', reason=f'{phase}_timeout', hold=task.attempted_action)
        except Exception as exc:
            self._log(task, 'runtime_error', phase=phase, error_type=type(exc).__name__)
            return await self._done(task, 'failed', '任务接口出错。', reason=f'{phase}_error', hold=task.attempted_action)
        finally:
            self._driving = False

    async def _execute(self, task, call_id, name, args):
        if name == 'get_state':
            s = await self._body(task, self.body.state)
            result = dict(status='succeeded', body=self._state_dict(s), evidence_id=call_id)
            task.facts[call_id] = result
            return result
        if name == 'observe':
            task.uses['observations'] += 1
            s = await self._body(task, self.body.state)
            if not s.simulation or not s.pose_valid:
                raise Rejected('position not valid in simulation')
            after = s.stamp_ns
            if 'after_action_id' in args:
                a = task.actions.get(args['after_action_id'])
                if a is None or not a.settled or task.pose_epoch != s.pose_epoch:
                    raise Rejected('matching settled action is unavailable')
                after = max(after, a.finished_ns)
            frame = await self._body(task, lambda: self.body.observe(after_ns=after, pose_epoch=s.pose_epoch))
            verify = await self._body(task, self.body.state)
            if (not verify.simulation or not verify.pose_valid or verify.pose_epoch != s.pose_epoch
                    or frame.pose_epoch != s.pose_epoch or not after < frame.stamp_ns <= verify.stamp_ns
                    or not re.fullmatch(r'[A-Za-z0-9_-]{1,96}', frame.id)
                    or frame.id in task.frames or re.fullmatch(r'[ca][0-9]+', frame.id)):
                raise Rejected('observation is stale, duplicated, or from a different pose epoch')
            task.frames[frame.id] = frame
            task.frame_headings[frame.id] = math.degrees(math.atan2(frame.camera_to_local[1][2],
                                                                    frame.camera_to_local[0][2]))
            task.image_frame = frame.id
            metadata = frame.metadata()
            digest = hashlib.sha256(frame.image_jpeg).hexdigest()
            evidence = dict(frame=metadata, jpeg_sha256=digest)
            if 'after_action_id' in args:
                evidence['after_action_id'] = args['after_action_id']
            task.facts[frame.id] = evidence
            return dict(status='succeeded', evidence_id=frame.id, **evidence)
        if name == 'measure':
            frame = task.frames[args['frame_id']]
            result = dict(status='succeeded', evidence_id=call_id,
                          **measure(frame, args['roi'], args.get('reference_roi')))
            task.facts[call_id] = result
            return result
        if name == 'list_observations':
            s = await self._body(task, self.body.state)
            result = dict(status='succeeded', observations=self._snapshot(task, s)['memory']['observations'],
                          evidence_id=call_id)
            task.facts[call_id] = result
            return result
        if name == 'recall':
            frame = task.frames[args['frame_id']]
            task.image_frame = frame.id
            return dict(status='succeeded', frame=frame.metadata(), evidence_id=frame.id)
        if name == 'look':
            s = await self._body(task, self.body.state)
            if not (s.simulation and s.action_authorized and s.pose_valid and s.mode == 'airborne_hold'
                    and s.position_hold_confirmed and s.heading_deg is not None):
                raise Rejected('turn requires authorized simulated position hold')
            if task.pose_epoch is not None and s.pose_epoch != task.pose_epoch:
                raise Rejected('position origin changed')
            task.uses['turns'] += 1
            task.pose_epoch = s.pose_epoch
            task.attempted_action = True
            task.active_action = action = 'a' + call_id[1:]
            self._log(task, 'action_requested', call_id=call_id, action_id=action)
            try:
                receipt = await self._body(task, lambda: self.body.look(action_id=action,
                                                                       yaw_delta_deg=args['yaw_delta_deg']))
            finally:
                task.active_action = None
            current = await self._body(task, self.body.state)
            expected = s.heading_deg + args['yaw_delta_deg']
            error = abs((receipt.heading_deg - expected + 180.) % 360. - 180.)
            if (receipt.action_id != action or not receipt.settled or not math.isfinite(error) or error > 5.
                    or not s.stamp_ns < receipt.finished_ns <= current.stamp_ns
                    or not current.simulation or not current.action_authorized or not current.pose_valid
                    or current.pose_epoch != s.pose_epoch or not current.position_hold_confirmed
                    or current.mode != 'airborne_hold' or current.heading_deg is None
                    or not math.isfinite(current.heading_deg)
                    or abs((current.heading_deg - receipt.heading_deg + 180.) % 360. - 180.) > 5.):
                raise _UnverifiedMotion
            task.actions[action] = receipt
            result = dict(status='succeeded', action_id=action, evidence_id=action,
                          finished_ns=receipt.finished_ns, initial_heading_deg=s.heading_deg,
                          heading_deg=receipt.heading_deg, requested_yaw_delta_deg=args['yaw_delta_deg'],
                          actual_yaw_delta_deg=(receipt.heading_deg - s.heading_deg + 180.) % 360. - 180.,
                          settled=True)
            task.facts[action] = result
            return result
        if name == 'hold':
            s = await self._body(task, self.body.state)
            if not (s.simulation and s.pose_valid and s.action_authorized):
                raise Rejected('hold not authorized or current pose invalid')
            s = await self._body(task, self.body.hold)
            if not (s.pose_valid and s.position_hold_confirmed):
                raise Rejected('position hold not confirmed')
            result = dict(status='succeeded', body=self._state_dict(s), evidence_id=call_id)
            task.facts[call_id] = result
            return result
        raise AssertionError(name)

    def write_audit(self, stream):
        for event in self.history():
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
