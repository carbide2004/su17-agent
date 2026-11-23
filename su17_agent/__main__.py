"""Talk to SU17 Agent using a private SITL exchange directory."""
from __future__ import annotations

import argparse
import asyncio
from collections import deque
import json
import os
from pathlib import Path
import sys
import threading

from .qwen import QwenClient
from .runtime import Agent, Limits
from .sitl import SitlBody


def _print(result, output):
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=output, flush=True)


def _read_input(stream, loop, lines):
    """A blocked stdin read must not keep the process alive after an interrupt."""
    def deliver(value):
        operation = lines.put(value)
        try:
            asyncio.run_coroutine_threadsafe(operation, loop).result()
            return True
        except RuntimeError:
            operation.close()
            return False
        except Exception:
            return False

    try:
        while line := stream.readline(2002):
            if not deliver(line if len(line.rstrip('\r\n')) <= 2000 else ValueError('enter 1–2000 characters')):
                return
            if not line.endswith('\n') and len(line) == 2002:
                while chunk := stream.readline(2002):
                    if chunk.endswith('\n'):
                        break
    except (OSError, UnicodeError) as exc:
        deliver(ValueError(type(exc).__name__))
    finally:
        deliver(None)


async def interact(runner, stream, output, *, input_source='operator', supersede=False):
    """Consume stdin while a turn runs, so /stop doesn't wait for the model."""
    lines = asyncio.Queue(maxsize=16)
    loop = asyncio.get_running_loop()
    threading.Thread(target=_read_input, args=(stream, loop, lines), name='su17-input', daemon=True).start()
    pending = deque()
    read = asyncio.create_task(lines.get())
    active = None
    try:
        while read is not None or active is not None or pending:
            if (active is None and pending
                    and not (supersede and read is not None and (read.done() or not lines.empty()))):
                active = asyncio.create_task(runner.run(pending.popleft(), input_source=input_source))
            done, _ = await asyncio.wait([t for t in (read, active) if t is not None],
                                         return_when=asyncio.FIRST_COMPLETED)
            if active in done:
                try:
                    _print(active.result(), output)
                except ValueError as exc:
                    _print(dict(status='invalid_input', summary=str(exc)), output)
                active = None
            if read not in done:
                continue
            line = read.result()
            if line is None:
                read = None  # EOF drains already submitted turns. It does not cancel them.
                continue
            read = asyncio.create_task(lines.get())
            if isinstance(line, ValueError):
                _print(dict(status='invalid_input', summary=str(line)), output)
                continue
            line = line.strip()
            if line in ('/stop', '/quit'):
                # Previously queued instructions must not cause motion after a stop.
                pending.clear()
                if active is not None:
                    result = await runner.stop(input_source=input_source)
                    await active
                    active = None
                    _print(result, output)
                elif line != '/quit':
                    _print(await runner.stop(input_source=input_source), output)
                if line == '/quit':
                    break
            elif line:
                if supersede:
                    pending.clear()
                    if active is not None:
                        result = await runner.stop(input_source=input_source)
                        await active
                        active = None
                        _print(result, output)
                if len(pending) >= 32:
                    _print(dict(status='invalid_input', summary='待处理输入过多。'), output)
                else:
                    pending.append(line)
    finally:
        if read is not None:
            read.cancel()
        if active is not None:
            active.cancel()
            await asyncio.gather(active, return_exceptions=True)


async def run(args):
    body = SitlBody(args.exchange)
    model = QwenClient(args.endpoint, args.model, api_key=os.environ.get('SU17_QWEN_API_KEY'),
                       enable_thinking=False if args.no_thinking or args.action_reasoning else None,
                       action_reasoning=args.action_reasoning, image_notes=args.image_notes,
                       context_tokens=args.context_tokens)
    limits = Limits(task_seconds=args.task_timeout, model_seconds=args.model_timeout,
                    body_seconds=args.body_timeout, action_seconds=args.action_timeout,
                    model_calls=args.model_calls)
    # Reserve the audit filename before sending the first body request.
    with args.audit.open('x', encoding='utf-8') as output:
        runner = Agent(model, body, limits, audit=output, motion_allowed=args.allow_motion)
        if args.wait_ready > 0:
            await body.wait_ready(args.wait_ready)
        if args.task is not None:
            result = await runner.run(args.task, input_source=args.input_source)
            _print(result, sys.stdout)
            return 0 if result['status'] == 'spoken' else 2
        terminal = sys.stdin.isatty()
        if terminal:
            print('输入一行开始对话；/stop 停止，/quit 退出。', file=sys.stderr, flush=True)
        await interact(runner, sys.stdin, sys.stdout, input_source=args.input_source, supersede=terminal)
        return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exchange', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True, help='Write and flush events to a new JSONL file')
    p.add_argument('--endpoint', default='http://127.0.0.1:8000/v1')
    p.add_argument('--model', default='su17-qwen')
    p.add_argument('--no-thinking', action='store_true', help='Use the Qwen chat template without thinking')
    p.add_argument('--action-reasoning', action='store_true', help='Request a private note before each constrained action')
    p.add_argument('--image-notes', action='store_true', help='Carry brief model observations of attached images within a turn')
    p.add_argument('--context-tokens', type=int, choices=(8192, 12288, 16384), default=8192,
                   help='Match the context length configured on the model server')
    p.add_argument('--constrained-json', action='store_true', help='Use vLLM JSON Schema (already enabled)')
    p.add_argument('--task', help='Send one message instead of reading lines from stdin')
    p.add_argument('--input-source', choices=('operator', 'proxy'), default='operator',
                   help='Use proxy to mark input entered on the operator’s behalf in the audit')
    p.add_argument('--allow-motion', action='store_true', help='Enable the move tool when the simulator also authorizes it')
    defaults = Limits()
    p.add_argument('--task-timeout', type=float, default=defaults.task_seconds, help='Total wall-clock seconds per turn')
    p.add_argument('--model-timeout', type=float, default=60.)
    p.add_argument('--body-timeout', type=float, default=20.)
    p.add_argument('--action-timeout', type=float, default=45.)
    p.add_argument('--model-calls', type=int, default=defaults.model_calls, help='Total model requests per turn')
    p.add_argument('--wait-ready', type=float, default=0., metavar='SECONDS',
                   help='Wait for SITL to confirm it is ready before sending the first message')
    try:
        return asyncio.run(run(p.parse_args()))
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
