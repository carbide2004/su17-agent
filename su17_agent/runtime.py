"""Run one conversation between a user, a model and a simulated body."""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
import json
import math
import threading
import time
from typing import Callable, Protocol, TextIO
from uuid import uuid4

from .memory import SpatialMemory, compass_label
from .observation import Frame
from .qwen import BadReply, QwenError, select_kept_image_indices
from .tools import (MOTIONS, TOOL_NAMES, ActionReceipt, Body, BodyState, Rejected, ToolExecutor,
                    UnverifiedMotion, compass, confirmed_receipt, parse_call, schemas)

BAD_REPLY_LIMIT = 3
KEPT_FRAMES = 12


class Model(Protocol):
    def decide(self, messages: list[dict], *, tools: list[dict], timeout: float) -> dict: ...


@dataclass(frozen=True)
class Limits:
    model_calls: int = 36
    task_seconds: float = 900.
    model_seconds: float = 120.
    body_seconds: float = 20.
    action_seconds: float = 60.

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
    input_source: str
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    model_calls: int = 0
    bad_replies: int = 0
    stop_call_id: str | None = None
    pose_epoch: str | None = None
    attempted_action: bool = False
    last_tool: str | None = None
    on_report: Callable[[dict], None] | None = None
    start_position_m: tuple[float, float, float] | None = None
    cum_forward_m: float = 0.
    cum_up_m: float = 0.
    cum_yaw_deg: float = 0.
    state: BodyState | None = None
    result: dict | None = None


class _Stop(Exception):
    pass


class _AuditError(Exception):
    pass


def _text(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 2000:
        raise ValueError('enter 1–2000 characters')
    return value.strip()


def _consume(future):
    if not future.cancelled():
        future.exception()


def _compact(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


class Agent:
    """One live user turn at a time. Speaking always yields to the user."""

    def __init__(self, model: Model, body: Body, limits: Limits | None = None, *,
                 motion_allowed: bool = False, audit: TextIO | None = None,
                 on_report: Callable[[dict], None] | None = None,
                 memory_history: bool = True):
        self.model, self.body = model, body
        self.limits = limits or Limits()
        self.motion_allowed = motion_allowed is True
        self.executor = ToolExecutor(body)
        self.session_id = uuid4().hex
        # The whole conversation: what the user said, what the model said and did, and what came back.
        # Roles are user, assistant and tool. A tool result may carry one 'image' with its 'frame_id'.
        self.messages: list[dict] = []
        self.frames: dict[str, Frame] = {}
        self.memory = SpatialMemory()
        self.memory_history = memory_history
        self.frame_number = 0
        self.capture_state: BodyState | None = None
        self.last_action: tuple[str, ActionReceipt] | None = None
        self._turn: _Turn | None = None
        self._seq = 0
        self._call_number = 0
        self._audit = audit
        self._audit_failed = False
        self._on_report = on_report
        self._idle_stop: asyncio.Task | None = None
        self._motion_unconfirmed = False
        # HTTP is synchronous. A timed-out request cannot act and cannot spawn a pile of workers.
        self._model_slot = threading.Lock()

    @property
    def task_id(self):
        return self._turn.id if self._turn else None

    def _log(self, turn, event, **data):
        self._seq += 1
        if self._audit_failed:
            raise _AuditError('audit stream is unavailable')
        if self._audit is not None:
            record = dict(seq=self._seq, session_id=self.session_id, task_id=turn.id if turn else None,
                          event=event, wall_monotonic_ns=time.monotonic_ns(), **data)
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

    def active_zoom_keys(self):
        """Exact (frame_id, source_pixel_bounds) crops currently still visible in the image window."""
        return {m['zoom_key'] for m in self._active_images() if 'zoom_key' in m}

    def _active_images(self):
        images = [m for m in self.messages if 'image' in m]
        return [images[i] for i in select_kept_image_indices(images)]

    def _trim_frames(self):
        if len(self.frames) <= KEPT_FRAMES:
            return
        pinned = {m['frame_id'] for m in self._active_images()}
        while len(self.frames) > KEPT_FRAMES:
            expired = next(ref for ref in self.frames if ref not in pinned)
            del self.frames[expired]
            for msg in self.messages:
                if msg.get('frame_id') == expired and 'image' in msg:
                    del msg['image']
                    msg['text'] += f'\n（图 {expired} 已过期，需要重新拍摄。）'

    def _tell(self, text, *, frame_id=None, image=None, zoom_key=None, image_kind=None, heading_bucket=None):
        """Add to what the model reads next: the result of its call, or a note on the latest message."""
        last = self.messages[-1]
        if 'call' in last:
            self.messages.append(dict(role='tool', call_id=last['call']['id'], text=text))
        elif last['role'] == 'assistant':
            return  # The model already finished speaking; the next turn starts with the user.
        else:
            last['text'] += '\n' + text
        if image is not None:
            self.messages[-1].update(image=image, frame_id=frame_id)
            if image_kind is not None:
                self.messages[-1]['image_kind'] = image_kind
            if heading_bucket is not None:
                self.messages[-1]['heading_bucket'] = heading_bucket
        if zoom_key is not None:
            self.messages[-1]['zoom_key'] = zoom_key

    async def run(self, instruction, *, input_source='operator', on_report: Callable[[dict], None] | None = None):
        if self._turn is not None or self._idle_stop is not None:
            raise RuntimeError('finish or stop the current turn first')
        instruction = _text(instruction)
        if input_source not in ('operator', 'proxy'):
            raise ValueError('invalid input source')
        now = asyncio.get_running_loop().time()
        turn = self._turn = _Turn(uuid4().hex, instruction, now + self.limits.task_seconds, input_source,
                                  on_report=on_report if on_report is not None else self._on_report)
        if self.memory_history:
            self.memory.begin_turn(turn.id, instruction, input_source)
        self.messages.append(dict(role='user', text=instruction, instruction=True))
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
                        body=stop.get('body'), stop=stop)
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

    async def _ask(self, turn, messages, definitions):
        loop = asyncio.get_running_loop()
        deadline = min(loop.time() + self.limits.model_seconds, turn.deadline)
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
                result = True, self.model.decide(messages, tools=definitions, timeout=max(.001, timeout))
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

    def _status(self, turn, state, unavailable):
        def short(values):
            return [round(v, 2) for v in values] if values is not None else None
        calls = self.limits.model_calls - turn.model_calls
        seconds = max(0, round(turn.deadline - asyncio.get_running_loop().time()))
        status = dict(mode=state.mode, heading_deg=compass(state.heading_deg) if state.heading_deg is not None else None,
                      position_ned_m=short(state.position_m), hold_confirmed=state.position_hold_confirmed)
        facing = self.memory.facing_summary(state.heading_deg)
        if facing:
            status['facing'] = facing
        scan = self.memory.scan_summary(state.heading_deg, state.position_m,
                                        available_frame_ids=self.frames,
                                        history_query=self.memory.history_query(turn.instruction) if self.memory_history else '')
        if scan:
            status['scan'] = scan
        if self.memory_history and self.memory.task_summary() is not None:
            status['memory_task'] = self.memory.task_summary()
        if unavailable:
            status['unavailable'] = unavailable
        if turn.cum_forward_m or turn.cum_up_m or turn.cum_yaw_deg:
            moved = dict(forward_m=round(turn.cum_forward_m, 2), up_m=round(turn.cum_up_m, 2),
                         yaw_deg=round(turn.cum_yaw_deg, 1))
            if turn.start_position_m is not None and state.position_m is not None:
                p0, p1 = turn.start_position_m, state.position_m
                moved['net_horizontal_m'] = round(math.hypot(p1[0] - p0[0], p1[1] - p0[1]), 2)
                moved['net_up_m'] = round(p0[2] - p1[2], 2)
            status['turn_moved'] = moved
        status['left'] = f'{calls} 步, {seconds} 秒'
        if calls == 1:
            status['left'] += '；这一步只能说话，不能再用工具'
        return '[状态] ' + _compact(status)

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
            self.last_action = action, receipt
            self._motion_unconfirmed = False
        except Exception as exc:
            result['error_type'] = type(exc).__name__
            if isinstance(exc, (Rejected, UnverifiedMotion)):
                result['detail'] = str(exc)[:500]
        self._safe_log(turn, 'stop_result', result=result)
        return result

    def _done(self, turn, status, summary, *, reason=None, stop=None):
        result = dict(session_id=self.session_id, task_id=turn.id, status=status, summary=summary, reason=reason,
                      body=self.executor.state_dict(turn.state) if turn.state else None)
        if stop is not None:
            result['stop'] = stop
        self._safe_log(turn, 'task_result', result=result)
        if self._audit_failed and status == 'spoken':
            result.update(status='failed', reason='audit_error', summary='审计记录不可写。')
        turn.result = result
        if status != 'spoken':
            self._tell(f'[系统] 本轮未完成（{reason}）。{summary}')
        return result

    async def _drive(self, turn):
        phase = 'body'
        motion_pending = False
        try:
            self._log(turn, 'task_started', instruction=turn.instruction, input_source=turn.input_source,
                      motion_allowed=self.motion_allowed)
            while turn.model_calls < self.limits.model_calls:
                phase = 'body'
                state = turn.state = await self._race(turn, self.body.state, self.limits.body_seconds)
                if self.memory_history:
                    self.memory.synchronize_pose_epoch(state.pose_epoch)
                self.memory.anchor(state.heading_deg, state.position_m)
                if turn.start_position_m is None and state.position_m is not None:
                    turn.start_position_m = state.position_m
                if turn.attempted_action and (not state.pose_valid or not state.action_authorized
                                              or state.pose_epoch != turn.pose_epoch
                                              or not state.position_hold_confirmed):
                    return self._done(turn, 'failed', '飞控状态已变化。', reason='control_lost',
                                      stop=await self._verified_stop(turn))
                unavailable = self.executor.unavailable(self.frames, state, motion_allowed=self.motion_allowed,
                                                        motion_unconfirmed=self._motion_unconfirmed)
                if turn.last_tool == 'report':
                    unavailable['report'] = '刚播报过，请直接执行下一步动作，或用 speak 结束本轮。'
                # Do not spend the last model request on a tool whose result it cannot use.
                last = self.limits.model_calls - turn.model_calls == 1
                allowed = set() if last else TOOL_NAMES - unavailable.keys()
                self._tell(self._status(turn, state, unavailable))
                definitions = schemas(allowed, frame_ids=tuple(self.frames))
                turn.model_calls += 1
                call_id = self._next_call_id()
                message = self.messages[-1]
                self._log(turn, 'model_request', call_id=call_id, text=message['text'],
                          frame_id=message.get('frame_id'), enabled=sorted(allowed))
                phase = 'model'
                messages = [dict(m) for m in self.messages]
                try:
                    answer = await self._race(turn, lambda: self._ask(turn, messages, definitions),
                                              self.limits.model_seconds)
                    call = answer['call']
                    if call is not None:
                        name, args = parse_call(call, allowed)
                except (BadReply, ValueError) as exc:
                    self._check_live(turn)
                    self._log(turn, 'bad_reply', call_id=call_id, detail=str(exc)[:500])
                    turn.bad_replies += 1
                    if turn.bad_replies >= BAD_REPLY_LIMIT:
                        raise QwenError('Qwen kept returning invalid actions') from None
                    self._tell(f'[系统] 上次回复无效（{str(exc)[:200]}），没有执行。请重新回复。')
                    continue
                turn.bad_replies = 0
                self._check_live(turn)
                self._log(turn, 'model_reply', call_id=call_id, reply=answer)
                if answer.get('seen') and message.get('image'):
                    self.memory.record_seen(answer['seen'], message['frame_id'], call_id=call_id)
                entry = dict(role='assistant', text=answer['text'])
                if call is None and answer.get('stop_reason'):
                    entry['stop_reason'] = answer['stop_reason']
                self.messages.append(entry)
                if call is None:
                    result = self._done(turn, 'spoken', answer['text'])
                    if self.memory_history and result['status'] == 'spoken' and answer.get('stop_reason') == 'need_user_choice':
                        self.memory.record_question(turn.id, turn.instruction, answer['text'])
                    return result
                self.messages[-1]['call'] = dict(call, id=call_id)
                phase = 'body'
                motion_pending = name == 'hover'
                limit = self.limits.action_seconds if name in (*MOTIONS, 'hover') else self.limits.body_seconds
                image = None

                def emit(event, **data):
                    self._log(turn, event, **data)
                    if event == 'action_requested':
                        turn.attempted_action, turn.pose_epoch = True, state.pose_epoch
                    elif event == 'progress_reported' and turn.on_report is not None:
                        turn.on_report(dict(session_id=self.session_id, task_id=turn.id, status='progress',
                                            summary=data['text'], body=self.executor.state_dict(state)))

                try:
                    result, image = await self.executor.execute(
                        self, call_id, name, args, run=lambda operation: self._race(turn, operation, limit),
                        emit=emit, motion_allowed=self.motion_allowed)
                    if name == 'hover':
                        self._motion_unconfirmed = False
                except Rejected as exc:
                    result = dict(status='rejected', reason=str(exc))
                motion_pending = False
                self._check_live(turn)
                if name == 'forward' and isinstance(result.get('actual_forward_m'), (int, float)):
                    turn.cum_forward_m += float(result['actual_forward_m'])
                    result['turn_forward_m'] = turn.cum_forward_m
                elif name == 'climb' and isinstance(result.get('actual_up_m'), (int, float)):
                    turn.cum_up_m += float(result['actual_up_m'])
                    result['turn_up_m'] = turn.cum_up_m
                elif name == 'turn' and isinstance(result.get('actual_yaw_delta_deg'), (int, float)):
                    turn.cum_yaw_deg += float(result['actual_yaw_delta_deg'])
                    result['turn_yaw_deg'] = turn.cum_yaw_deg
                turn.last_tool = name if result.get('status') == 'succeeded' else None
                self._log(turn, 'tool_result', call_id=call_id, tool=name, result=result)
                frame_id = result.get('frame_id')
                image_kind = None
                heading_bucket = None
                if name in ('look', *MOTIONS) and frame_id:
                    cap_hdg = result.get('heading_deg', state.heading_deg)
                    self.memory.record_capture(frame_id, cap_hdg, result.get('position_m', state.position_m),
                                               call_id=call_id)
                    image_kind = 'keyframe'
                    if cap_hdg is not None:
                        heading_bucket = compass_label(cap_hdg)
                elif name == 'zoom' and result.get('status') == 'succeeded':
                    image_kind = 'zoom'
                elif name == 'range' and result.get('status') == 'succeeded':
                    self.memory.record_range(
                        frame_id,
                        result['range_m'],
                        result.get('bearing_deg', 0.0),
                        result.get('point_local_m'), roi=args['roi'],
                    )
                zoom_key = ((frame_id, tuple(result['source_pixel_bounds']))
                            if name == 'zoom' and result.get('status') == 'succeeded'
                            and 'source_pixel_bounds' in result else None)
                self._tell(_compact(self.executor.brief(result)), frame_id=frame_id, image=image,
                           zoom_key=zoom_key, image_kind=image_kind, heading_bucket=heading_bucket)
                self._trim_frames()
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
        except Exception as exc:
            timeout = isinstance(exc, TimeoutError)
            details = {'detail': str(exc)[:500]} if isinstance(exc, QwenError) else {}
            self._safe_log(turn, 'runtime_error', phase=phase, error_type=type(exc).__name__, **details)
            stop = await self._verified_stop(turn) if turn.attempted_action or motion_pending else None
            if timeout:
                return self._done(turn, 'failed', '本轮操作超时。', reason=f'{phase}_timeout', stop=stop)
            reason = 'audit_error' if isinstance(exc, _AuditError) else f'{phase}_error'
            summary = '模型未能回复；仍可继续对话。' if phase == 'model' else '本轮接口出错。'
            return self._done(turn, 'failed', summary, reason=reason, stop=stop)
