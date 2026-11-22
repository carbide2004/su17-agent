"""Check the local Qwen server accepts one image and returns an enabled tool."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from iris_agent.qwen import QwenClient
from iris_agent.tools import parse_call, schemas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--endpoint', default='http://127.0.0.1:18089/v1')
    parser.add_argument('--timeout', type=float, default=90.)
    args = parser.parse_args()
    if not 0 < args.image.stat().st_size <= 4 * 1024 * 1024:
        parser.error('provide one captured JPEG or PNG, at most 4 MiB')
    rgb = args.image.read_bytes()
    model = QwenClient(args.endpoint, 'iris-qwen', api_key=os.environ.get('IRIS_QWEN_API_KEY'),
                       enable_thinking=False)
    # This is a model-only check with observation evidence, not a task flight.
    allowed = {'finish'}
    request = dict(user_instruction='描述图片里一个清晰可见的物体并调用 finish。证据 ID 是 f-smoke。',
                   task_id='image-smoke', attachment_frame_id='f-smoke',
                   memory=dict(observations=[{'frame_id': 'f-smoke'}], evidence=['f-smoke']))
    started = time.monotonic()
    _, result = parse_call(model.decide(request, tools=schemas(allowed), image=rgb, timeout=args.timeout), allowed)
    report = dict(visual_tool_returned=True, wall_seconds=time.monotonic()-started, result=result,
                  image_sha256=hashlib.sha256(rgb).hexdigest(), format='Qwen image + function tool')
    with args.report.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
