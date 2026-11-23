"""Check that the local Qwen server accepts one image and returns constrained speech."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from su17_agent.qwen import QwenClient, parse_speech
from su17_agent.tools import schemas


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
    model = QwenClient(args.endpoint, 'su17-qwen', api_key=os.environ.get('SU17_QWEN_API_KEY'),
                       enable_thinking=False, constrained_json=True)
    request = dict(user_instruction='请用一句话描述当前图片里一个清晰可见的物体，直接回答我，引用 f-smoke。',
                   attachment_frame_id='f-smoke',
                   memory=dict(observations=[{'frame_id': 'f-smoke'}], evidence=['f-smoke']))
    started = time.monotonic()
    result = parse_speech(model.decide(request, tools=schemas({'review'}), image=rgb, timeout=args.timeout))
    if result is None or result['evidence_ids'] != ['f-smoke']:
        raise ValueError(f'expected speech citing the supplied image, received {result!r}')
    report = dict(speech_returned=True, wall_seconds=time.monotonic()-started, result=result,
                  image_sha256=hashlib.sha256(rgb).hexdigest(), format='Qwen image + constrained JSON')
    with args.report.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
