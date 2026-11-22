"""Run a natural-language task against a private SITL exchange directory."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from .qwen import QwenClient
from .runtime import Agent, Limits
from .sitl import SitlBody


async def run(args):
    body = SitlBody(args.exchange)
    model = QwenClient(args.endpoint, args.model, api_key=os.environ.get('IRIS_QWEN_API_KEY'),
                       enable_thinking=False if args.no_thinking else None,
                       constrained_json=args.constrained_json)
    runner = Agent(model, body, Limits(task_seconds=args.task_timeout, model_seconds=args.model_timeout,
                                       body_seconds=args.body_timeout, model_calls=args.model_calls,
                                       observations=args.observations, turns=args.turns))
    # Reserve the audit filename before sending the first body request.
    with args.audit.open('x', encoding='utf-8') as output:
        try:
            if args.wait_ready > 0:
                await body.wait_ready(args.wait_ready)
            result = await runner.run(args.task)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
            return 0 if result['status'] == 'completed' else 2
        finally:
            runner.write_audit(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exchange', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--endpoint', default='http://127.0.0.1:8000/v1')
    p.add_argument('--model', default='iris-qwen')
    p.add_argument('--no-thinking', action='store_true', help='Use the Qwen chat template without thinking')
    p.add_argument('--constrained-json', action='store_true', help='Constrain tool output using vLLM JSON Schema')
    p.add_argument('--task', required=True)
    p.add_argument('--task-timeout', type=float, default=90.)
    p.add_argument('--model-timeout', type=float, default=15.)
    p.add_argument('--body-timeout', type=float, default=8.)
    p.add_argument('--model-calls', type=int, default=8)
    p.add_argument('--observations', type=int, default=3)
    p.add_argument('--turns', type=int, default=2)
    p.add_argument('--wait-ready', type=float, default=0., metavar='SECONDS',
                   help='Wait for SITL to confirm it is ready before sending the task')
    return asyncio.run(run(p.parse_args()))


if __name__ == '__main__':
    raise SystemExit(main())
