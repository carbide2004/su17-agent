"""Run a conversation without letting a model reply outlive its user turn."""
from __future__ import annotations

import asyncio
from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import math
import threading
import time
from typing import Protocol, TextIO
from uuid import uuid4

from .observation import Frame
from .qwen import OBSERVATION_LENGTH, QwenError, parse_speech
from .tools import (TOOL_NAMES, ActionReceipt, Body, BodyState, Rejected, ToolExecutor,
                    TURN_LIMIT_DEG, UnverifiedMotion, confirmed_receipt, parse_call, schemas)


class Model(Protocol):
    def decide(self, context: dict, *, tools: list[dict], image: bytes | None,
               timeout: float) -> dict: ...


@dataclass(frozen=True)
class Limits:
    model_calls: int = 36
    task_seconds: float = 900.
    model_seconds: float = 15.
    body_seconds: float = 8.
    action_seconds: float = 45.

    def __post_init__(self):
        if type(self.model_calls) is not int or not 0 <= self.model_calls <= 50:
            raise ValueError('invalid model_calls')
        for name in ('task_seconds', 'model_seconds', 'body_seconds', 'action_seconds'):
            n = getattr(self, name)
            if type(n) not in (int, float) or not 0 < n <= 900 or not math.isfinite(n):
                raise ValueError(f'invalid {name}')


@dataclass
class _Turn:
    id: str
    instruction: str
    deadline: float
    limits: Limits
    input_source: str
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    frames: dict[str, Frame] = field(default_factory=dict)
    frame_number: int = 0
    facts: dict[str, dict] = field(default_factory=dict)
    last_action: tuple[str, ActionReceipt] | None = None
    last_move_finished_ns: int | None = None
    model_calls: int = 0
    stop_call_id: str | None = None
    steps: deque = field(default_factory=lambda: deque(maxlen=16))
    historical_evidence: set[str] = field(default_factory=set)
    image_frame: str | None = None
    image_jpeg: bytes | None = None
    image_notes: dict = field(default_factory=dict)
    pose_epoch: str | None = None
    active_action: str | None = None
    attempted_action: bool = False
    state: BodyState | None = None
    last: dict | None = None
    result: dict | None = None


class _Stop(Exception):
    pass


class _AuditError(RuntimeError):
    pass


def _text(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 2000:
        raise ValueError('enter 1–2000 characters')
    return value.strip()


def _consume(future):
    if not future.cancelled():
        future.exception()


def _view_intervals(heading, left, right):
    start = (heading + left) % 360.
    end = start + right - left
    return [(start, min(end, 360.))] + ([(0., end - 360.)] if end > 360. else [])


def _heading_intervals(frames):
    intervals, without_heading = [], 0
    for frame in frames:
        heading = frame.px4_heading
        if heading is None:
            without_heading += 1
            continue
        left, right = frame.horizontal_fov_offsets_deg()
        center = (heading.heading_deg + heading.camera_yaw_offset_deg) % 360.
        intervals.extend(_view_intervals(center, left, right))

    observed = []
    for start, stop in sorted(intervals):
        start, stop = round(start, 2), round(stop, 2)
        if start >= stop:
            continue
        if observed and start <= observed[-1][1]:
            observed[-1][1] = max(observed[-1][1], stop)
        else:
            observed.append([start, stop])
    unobserved, end = [], 0.
    for start, stop in observed:
        if end < start:
            unobserved.append([end, start])
        end = stop
    if end < 360.:
        unobserved.append([end, 360.])
    return dict(observed_deg=observed, unobserved_deg=unobserved, frames_without_heading=without_heading)


def _new_view_degrees(frame, heading, gaps):
    left, right = frame.horizontal_fov_offsets_deg()
    center = heading + frame.px4_heading.camera_yaw_offset_deg
    return round(sum(max(0., min(end, hi) - max(start, lo))
                     for start, end in _view_intervals(center, left, right) for lo, hi in gaps), 1)


class Agent:
    """One live user turn at a time. A spoken response always yields to the user."""

    def __init__(self, model: Model, body: Body, limits: Limits | None = None, *,
                 motion_allowed: bool = False, audit: TextIO | None = None):
        self.model, self.body = model, body
        self.limits = limits or Limits()
        self.motion_allowed = motion_allowed is True
        self.executor = ToolExecutor(body)
        self.session_id = uuid4().hex
        self._turn: _Turn | None = None
        self._events: deque = deque(maxlen=256)
        self._seq = 0
        self._call_number = 0
        self._audit = audit
        self._audit_failed = False
        self._dialogue: deque = deque(maxlen=12)
        self._historical_steps: deque = deque(maxlen=4)
        self._frames: dict[str, Frame] = {}
        self._frame_number = 0
        self._facts: dict[str, dict] = {}
        self._last_action: tuple[str, ActionReceipt] | None = None
        self._idle_stop: asyncio.Task | None = None
        self._motion_unconfirmed = False
        # HTTP is synchronous. A timed-out request cannot act and cannot spawn a pile of workers.
        self._model_slot = threading.Lock()

    @property
    def task_id(self):
        return self._turn.id if self._turn else None

    def history(self):
        """Recent audit records. The live audit stream has the full conversation."""
        return deepcopy(list(self._events))

    def _log(self, turn, event, **data):
        self._seq += 1
        record = dict(seq=self._seq, session_id=self.session_id, task_id=turn.id if turn else None,
                      event=event, wall_monotonic_ns=time.monotonic_ns(), **deepcopy(data))
        self._events.append(record)
        if self._audit_failed:
            raise _AuditError('audit stream is unavailable')
        if self._audit is not None:
            try:
                self._audit.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                self._audit.flush()
            except (OSError, TypeError, ValueError) as exc:
                self._audit_failed = True
                raise _AuditError('audit stream is unavailable') from exc

    def _safe_log(self, turn, event, **data):
        try:
            self._log(turn, event, **data)
        except _AuditError:
            pass  # An unavailable stream must never prevent stopping the body.

    def _next_call_id(self):
        self._call_number += 1
        return f'c{self._call_number}'

    async def run(self, instruction, *, input_source='operator'):
        if self._turn is not None or self._idle_stop is not None:
            raise RuntimeError('finish or stop the current turn first')
        instruction = _text(instruction)
        if input_source not in ('operator', 'proxy'):
            raise ValueError('invalid input source')
        now = asyncio.get_running_loop().time()
        turn = _Turn(uuid4().hex, instruction, now + self.limits.task_seconds, self.limits, input_source,
                     frames=dict(self._frames), frame_number=self._frame_number, facts=dict(self._facts),
                     historical_evidence=set(self._facts),
                     last_action=self._last_action)
        self._turn = turn
        try:
            return await self._drive(turn)
        finally:
            self._turn = None
            turn.finished.set()

    def _request_stop(self, turn, source):
        if not turn.stop.is_set():
            turn.stop.set()
            turn.stop_call_id = self._next_call_id()
            self._safe_log(turn, 'stop_requested', input_source=source, call_id=turn.stop_call_id)

    async def cancel(self, task_id):
        turn = self._turn
        if turn is None or turn.id != task_id:
            return False
        self._request_stop(turn, 'operator')
        return True

    async def stop(self, *, input_source='operator'):
        """Stop directly, without asking the model, and report only verified hold."""
        if input_source not in ('operator', 'proxy'):
            raise ValueError('invalid input source')
        turn = self._turn
        if turn is not None:
            self._request_stop(turn, input_source)
            await turn.finished.wait()
            return turn.result
        if self._idle_stop is None:
            self._idle_stop = asyncio.create_task(self._stop_idle(input_source))
        return await asyncio.shield(self._idle_stop)

    async def _stop_idle(self, source):
        try:
            call_id = self._next_call_id()
            self._safe_log(None, 'stop_requested', input_source=source, call_id=call_id)
            stop = await self._verified_stop(None, call_id=call_id)
            return dict(session_id=self.session_id, task_id=None, status='stopped' if stop['verified'] else 'failed',
                        reason=None if stop['verified'] else 'stop_unverified',
                        summary='已确认保持当前位置。' if stop['verified'] else '未能确认已停止并保持位置。',
                        body=stop.get('body'), evidence_ids=[], stop=stop)
        finally:
            self._idle_stop = None

    def _check_live(self, turn):
        if self._turn is not turn or turn.stop.is_set():
            raise _Stop
        if asyncio.get_running_loop().time() >= turn.deadline:
            raise TimeoutError

    async def _race(self, turn, operation, limit):
        self._check_live(turn)
        remaining = min(limit, turn.deadline - asyncio.get_running_loop().time())
        work = asyncio.ensure_future(operation())
        stop = asyncio.create_task(turn.stop.wait())
        try:
            done, _ = await asyncio.wait((work, stop), timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
            self._check_live(turn)
            if work not in done:
                raise TimeoutError
            return work.result()
        finally:
            for future in (work, stop):
                if not future.done():
                    future.cancel()
                future.add_done_callback(_consume)

    async def _body(self, turn, operation, *, action=False):
        return await self._race(turn, operation, turn.limits.action_seconds if action else turn.limits.body_seconds)

    async def _model(self, turn, context, definitions, image):
        loop = asyncio.get_running_loop()
        deadline = min(loop.time() + turn.limits.model_seconds, turn.deadline)
        while not self._model_slot.acquire(blocking=False):
            await asyncio.sleep(.02)
        if turn.stop.is_set() or loop.time() >= deadline:
            self._model_slot.release()
            self._check_live(turn)
            raise TimeoutError
        reply = loop.create_future()
        timeout = deadline - loop.time()

        def deliver(success, value):
            if not reply.done() and self._turn is turn and not turn.stop.is_set():
                (reply.set_result if success else reply.set_exception)(value)

        def worker():
            try:
                value = self.model.decide(context, tools=definitions, image=image, timeout=max(.001, timeout))
                result = True, value
            except Exception as exc:
                result = False, exc
            finally:
                self._model_slot.release()
            try:
                loop.call_soon_threadsafe(deliver, *result)
            except RuntimeError:
                pass  # The turn already ended and its event loop has closed.

        try:
            threading.Thread(target=worker, name='su17-model', daemon=True).start()
        except BaseException:
            self._model_slot.release()
            raise
        return await reply

    def _snapshot(self, turn, state, unavailable):
        valid_pose = state.simulation and state.pose_valid
        observations = [dict(frame_id=ref, stamp_ns=f.stamp_ns, pose_epoch=f.pose_epoch,
                             heading_deg=f.px4_heading.heading_deg if f.px4_heading else None,
                             camera_hfov_deg=round(f.camera_hfov_deg, 2),
                             after_action_id=turn.facts[ref].get('after_action_id'),
                             current_epoch=(valid_pose and f.pose_epoch == state.pose_epoch
                                             and f.stamp_ns <= state.stamp_ns),
                             historical=ref in turn.historical_evidence)
                        for ref, f in turn.frames.items()]
        current_frames, historical_frames = [], []
        for observation, frame in zip(observations, turn.frames.values()):
            if observation['current_epoch']:
                (historical_frames if observation['historical'] else current_frames).append(frame)
        coverage = dict(pose_epoch=state.pose_epoch if valid_pose else None,
                        convention='PX4 NED 方位角：0° 为北，右转递增，区间按 [0, 360] 展开。',
                        basis='由前视相机水平视场和曝光前邻近接收的 PX4 实测航向估算，并非同帧。'
                              '仅记录角度，拍摄位置可能不同；未覆盖指所列照片未确认覆盖该角度。',
                        current_turn=_heading_intervals(current_frames) if valid_pose else None,
                        historical_cached=_heading_intervals(historical_frames) if valid_pose else None)
        view_progress = None
        if valid_pose:
            # Do not let photos before a translation stand in for the current viewpoint.
            nearby_views = [frame for frame in current_frames if turn.last_move_finished_ns is None
                            or frame.stamp_ns > turn.last_move_finished_ns]
            gaps = _heading_intervals(nearby_views)['unobserved_deg']
            view_progress = dict(unphotographed_deg=gaps)
            calibrated = next((frame for frame in reversed(historical_frames + current_frames)
                               if frame.px4_heading is not None), None)
            if calibrated is not None and state.heading_deg is not None:
                view_progress['look_adds_deg'] = _new_view_degrees(calibrated, state.heading_deg, gaps)
                if 'turn' not in unavailable:
                    view_progress['after_turn_look_adds_deg'] = [
                        dict(yaw_delta_deg=delta, adds_deg=_new_view_degrees(calibrated, state.heading_deg + delta, gaps))
                        for delta in (-TURN_LIMIT_DEG, TURN_LIMIT_DEG)]
        calls_left = turn.limits.model_calls - turn.model_calls
        seconds_left = max(0., turn.deadline - asyncio.get_running_loop().time())
        final_call = calls_left == 1
        budget = dict(model_calls_left=calls_left, seconds_left=round(seconds_left, 1), speak_only=final_call)
        if final_call:
            budget['hint'] = '这是最后一次模型请求。用 speak 汇报已确认结果和未完成项。'
        elif calls_left <= 3 or seconds_left <= turn.limits.model_seconds * 2:
            budget['hint'] = '接近本轮上限；用 speak 汇报已确认结果和未完成项。'
        latest = None
        if turn.last_action is not None:
            action, receipt = turn.last_action
            if receipt.pose_epoch == state.pose_epoch:
                latest = dict(action_id=action, operation=receipt.operation, finished_ns=receipt.finished_ns,
                              historical=action in turn.historical_evidence or action not in turn.facts)
        return dict(session_id=self.session_id, task_id=turn.id, user_instruction=turn.instruction,
                    state=self.executor.state_dict(state), active_action=turn.active_action,
                    latest_confirmed_action=latest, unavailable_tools=unavailable,
                    heading_coverage=coverage, current_viewpoint=view_progress,
                    memory=dict(observations=observations, evidence=list(turn.facts)),
                    attachment_frame_id=turn.image_frame,
                    attachment_historical=turn.image_frame in turn.historical_evidence,
                    conversation=deepcopy(list(self._dialogue)),
                    **({'earlier_image_notes': list(turn.image_notes.values())} if turn.image_notes else {}),
                    tool_steps=deepcopy([*self._historical_steps, *turn.steps]), budget=budget)

    async def _bounded_stop_call(self, operation, limit):
        # Unlike wait_for(), this does not wait indefinitely for a cancelled adapter to unwind.
        work = asyncio.ensure_future(operation())
        try:
            done, _ = await asyncio.wait((work,), timeout=limit)
            if work not in done:
                raise TimeoutError
            return work.result()
        finally:
            if not work.done():
                work.cancel()
            work.add_done_callback(_consume)

    async def _verified_stop(self, turn, *, call_id=None):
        call_id = call_id or (turn.stop_call_id if turn else None) or self._next_call_id()
        # Shield stop even when cancellation arrives during an earlier failure's cleanup.
        cleanup = asyncio.create_task(self._stop_and_check(turn, call_id))
        try:
            return await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    continue
            raise

    async def _stop_and_check(self, turn, call_id):
        self._motion_unconfirmed = True
        result = dict(verified=False, call_id=call_id)
        try:
            receipt = await self._bounded_stop_call(self.body.stop, self.limits.action_seconds)
            state = await self._bounded_stop_call(self.body.state, self.limits.body_seconds)
            result['body'] = self.executor.state_dict(state)
            if turn is not None:
                turn.state = state
            if not confirmed_receipt(receipt, state, 'stop'):
                if isinstance(receipt, ActionReceipt):
                    result['receipt'] = asdict(receipt)
                raise UnverifiedMotion('stop receipt does not confirm hold')
            action = 'a' + call_id[1:]
            result.update(verified=True, action_id=action, receipt=asdict(receipt))
            self._last_action = action, receipt
            if turn is not None:
                turn.last_action = self._last_action
            self._motion_unconfirmed = False
        except Exception as exc:
            result['error_type'] = type(exc).__name__
            if isinstance(exc, (Rejected, UnverifiedMotion)):
                result['detail'] = str(exc)[:500]
        self._safe_log(turn, 'stop_result', result=result)
        return result

    def _done(self, turn, status, summary, *, evidence=(), reason=None, stop=None):
        result = dict(session_id=self.session_id, task_id=turn.id, status=status, summary=summary,
                      evidence_ids=list(evidence), reason=reason,
                      body=self.executor.state_dict(turn.state) if turn.state else None)
        if stop is not None:
            result['stop'] = stop
        self._safe_log(turn, 'task_result', result=result)
        if self._audit_failed and status == 'spoken':
            result.update(status='failed', reason='audit_error', summary='审计记录不可写。', evidence_ids=[])
        turn.result = result
        self._dialogue.append(dict(user=turn.instruction, assistant=dict(text=result['summary'],
                                  status=result['status'], evidence_ids=result['evidence_ids']),
                                  input_source=turn.input_source, historical=True))
        self._historical_steps.extend(dict(step, historical=True) for step in turn.steps)
        # Keep the capture freshness bound independently of the frame and evidence caches.
        self._last_action = turn.last_action
        self._frame_number = turn.frame_number
        self._frames = dict(list(turn.frames.items())[-4:])
        nonframes = [(k, v) for k, v in turn.facts.items() if k not in turn.frames and 'frame' not in v]
        self._facts = dict(nonframes[-12:])
        self._facts.update((k, turn.facts[k]) for k in self._frames)
        return result

    def _tool_result(self, turn, call_id, name, arguments, result):
        turn.last = dict(call_id=call_id, tool=name, **result)
        self._log(turn, 'tool_result', result=turn.last)
        turn.steps.append(dict(tool_call=dict(call_id=call_id, name=name, arguments=arguments),
                               tool_result=deepcopy(turn.last)))

    async def _drive(self, turn):
        phase = 'body'
        model_stop_pending = False
        try:
            self._log(turn, 'task_started', instruction=turn.instruction, input_source=turn.input_source,
                      motion_allowed=self.motion_allowed)
            while turn.model_calls < turn.limits.model_calls:
                phase = 'body'
                state = turn.state = await self._body(turn, self.body.state)
                if turn.attempted_action and (not state.pose_valid or not state.action_authorized
                                              or state.pose_epoch != turn.pose_epoch
                                              or not state.position_hold_confirmed):
                    return self._done(turn, 'failed', '飞控状态已变化。', reason='control_lost',
                                      stop=await self._verified_stop(turn))
                unavailable = self.executor.unavailable(turn, state, motion_allowed=self.motion_allowed,
                                                        motion_unconfirmed=self._motion_unconfirmed)
                allowed = TOOL_NAMES - unavailable.keys()
                # Do not spend the last model request on a tool whose result it cannot use.
                if turn.limits.model_calls - turn.model_calls == 1:
                    allowed = set()
                context = self._snapshot(turn, state, unavailable)
                frame = turn.frames.get(turn.image_frame)
                image = turn.image_jpeg if turn.image_jpeg is not None else frame.image_jpeg if frame else None
                source_frame = turn.image_frame
                crop = turn.last.get('source_normalized_bounds') if turn.image_jpeg is not None else None
                turn.image_frame = turn.image_jpeg = None
                definitions = schemas(allowed, frame_ids=tuple(turn.frames))
                turn.model_calls += 1
                call_id = self._next_call_id()
                self._log(turn, 'model_request', call_id=call_id, context=context, enabled=sorted(allowed | {'speak'}))
                phase = 'model'
                answer = await self._race(turn, lambda: self._model(turn, context, definitions, image),
                                          turn.limits.model_seconds)
                self._check_live(turn)
                self._log(turn, 'model_reply', call_id=call_id, reply=answer)
                if isinstance(answer, dict) and 'observation' in answer:
                    answer = dict(answer)
                    note = answer.pop('observation')
                    if (source_frame is not None and isinstance(note, str) and note.strip()
                            and len(note) <= OBSERVATION_LENGTH):
                        # Keep visual notes separate from evidence and never let a crop replace the whole view.
                        key = source_frame, crop is not None
                        turn.image_notes.pop(key, None)
                        turn.image_notes[key] = dict(frame_id=source_frame, crop=crop,
                                                     historical=source_frame in turn.historical_evidence,
                                                     text=note.strip())
                        if len(turn.image_notes) > 8:
                            del turn.image_notes[next(iter(turn.image_notes))]
                candidate = answer.get('name') if isinstance(answer, dict) else None
                candidate = candidate if isinstance(candidate, str) else None
                if candidate == 'speak':
                    try:
                        speech = parse_speech(answer)
                        if not set(speech['evidence_ids']) <= turn.facts.keys():
                            raise ValueError('unknown evidence')
                    except ValueError as exc:
                        self._tool_result(turn, call_id, candidate, {}, dict(status='rejected', reason=str(exc)))
                        continue
                    self._check_live(turn)
                    return self._done(turn, 'spoken', speech['text'], evidence=speech['evidence_ids'])
                try:
                    name, args = parse_call(answer, allowed)
                except ValueError as exc:
                    reason = unavailable.get(candidate, str(exc))
                    self._tool_result(turn, call_id, candidate, {}, dict(status='rejected', reason=reason))
                    continue
                phase = 'body'
                self._check_live(turn)
                self._log(turn, 'tool_requested', tool=name, call_id=call_id, arguments=args)
                model_stop_pending = name == 'hover'
                try:
                    tool_result = await self.executor.execute(
                        turn, call_id, name, args,
                        run=lambda operation: self._body(turn, operation, action=name in ('turn', 'forward', 'climb', 'hover')),
                        emit=lambda event, **data: self._log(turn, event, **data), motion_allowed=self.motion_allowed)
                except (Rejected, KeyError) as exc:
                    tool_result = dict(status='rejected', reason=str(exc))
                self._check_live(turn)
                if tool_result.get('status') == 'succeeded':
                    if name in ('forward', 'climb'):
                        turn.last_move_finished_ns = tool_result['finished_ns']
                    elif model_stop_pending:
                        self._motion_unconfirmed = False
                model_stop_pending = False
                self._tool_result(turn, call_id, name, args, tool_result)
            return self._done(turn, 'not_confirmed', '本轮操作次数已用完。', reason='budget')
        except _Stop:
            return self._done(turn, 'cancelled', '本轮已取消。', reason='user_stop', stop=await self._verified_stop(turn))
        except asyncio.CancelledError:
            self._request_stop(turn, 'caller_cancelled')
            cleanup = asyncio.create_task(self._verified_stop(turn))
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    continue  # A repeated interrupt must not also cancel the physical stop.
            self._done(turn, 'cancelled', '本轮已取消。', reason='caller_cancelled', stop=cleanup.result())
            raise
        except UnverifiedMotion as exc:
            self._safe_log(turn, 'runtime_error', phase=phase, error_type=type(exc).__name__, detail=str(exc)[:500])
            return self._done(turn, 'failed', '未能验证动作完成。', reason='motion_unverified',
                              stop=await self._verified_stop(turn))
        except TimeoutError:
            self._safe_log(turn, 'runtime_error', phase=phase, error_type='TimeoutError')
            stop = await self._verified_stop(turn) if turn.attempted_action or model_stop_pending else None
            return self._done(turn, 'failed', '本轮操作超时。', reason=f'{phase}_timeout', stop=stop)
        except Exception as exc:
            details = {'detail': str(exc)[:500]} if isinstance(exc, QwenError) else {}
            self._safe_log(turn, 'runtime_error', phase=phase, error_type=type(exc).__name__, **details)
            stop = await self._verified_stop(turn) if turn.attempted_action or model_stop_pending else None
            reason = 'audit_error' if isinstance(exc, _AuditError) else f'{phase}_error'
            summary = '模型未能回复；仍可继续对话。' if phase == 'model' else '本轮接口出错。'
            return self._done(turn, 'failed', summary, reason=reason, stop=stop)

    def write_audit(self, stream):
        """Write recent records; use the constructor's audit stream for a full live audit."""
        for event in self.history():
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
