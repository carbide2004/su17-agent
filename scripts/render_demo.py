r"""Render two terminal Agent audit files and their archived SITL JPEGs for the README.

Example (from iris-agent; use an installed CJK font, e.g. Windows msyh.ttc):
  python scripts/render_demo.py --run search.jsonl search-mailbox \
      --run turn.jsonl turn-mailbox --font /path/to/NotoSansCJK-Regular.ttc \
      --output demo.mp4 --preview demo.png

Each MAILBOX must contain frames/<frame_id>/rgb.jpg. This offline script reads
only the supplied files; Pillow and ffmpeg (with libx264) are rendering tools,
not Agent runtime dependencies. Playback condenses events, not simulator time.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from uuid import uuid4

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = ImageDraw = ImageFont = None


SIZE = (1280, 720)
FPS = 24
BG, PANEL, INK, MUTED = '#0b1320', '#152335', '#f4f8ff', '#b0c1d6'
BLUE, GREEN, GOLD = '#76bafe', '#78e9c2', '#ffd285'
FRAME_ID = re.compile(r'[A-Za-z0-9_-]{1,96}')


class DemoError(ValueError):
    pass


@dataclass
class Shot:
    seq: int
    label: str
    lines: tuple[str, ...] = ()
    duration: float = 1.4
    frame_id: str | None = None
    boxes: tuple = ()
    timeline: tuple = ()
    state: dict | None = None
    state_seq: int | None = None


@dataclass
class Task:
    task_id: str
    instruction: str
    shots: list[Shot] = field(default_factory=list)
    frames: dict = field(default_factory=dict)
    result: dict = field(default_factory=dict)
    # Evidence, associated shot, and whether a capture followed a verified turn.
    previews: list[tuple[str, Shot, bool]] = field(default_factory=list)

    def preview(self):
        refs = self.result['evidence_ids']
        return max(self.previews, key=lambda row: (
            row[0] in refs or row[1].frame_id in refs, bool(row[1].boxes), row[2], row[1].seq))[1]


def number(n):
    return type(n) in (float, int) and math.isfinite(n)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def timestamp(value):
    return type(value) is int and value >= 0


def require(condition, message):
    if not condition:
        raise DemoError(message)


def archive_image(mailbox, metadata):
    require(isinstance(metadata, dict), 'successful observation has no frame metadata')
    frame_id = metadata.get('frame_id')
    require(isinstance(frame_id, str) and FRAME_ID.fullmatch(frame_id), f'invalid frame_id: {frame_id!r}')
    require(timestamp(metadata.get('stamp_ns')), f'{frame_id}: invalid frame timestamp')
    size = (metadata.get('width'), metadata.get('height'))
    require(all(type(side) is int and 0 < side <= 4096 for side in size) and size[0] * size[1] <= 1920 * 1080,
            f'{frame_id}: invalid frame dimensions')
    path = mailbox / 'frames' / frame_id / 'rgb.jpg'
    try:
        with Image.open(path) as original:
            require(original.format == 'JPEG', f'{path}: expected a JPEG')
            require(original.size == size, f'{path}: image size {original.size} does not match audit {size}')
            return original.convert('RGB')
    except FileNotFoundError:
        raise DemoError(f'missing archived JPEG for frame {frame_id}: {path}') from None
    except (OSError, Image.DecompressionBombError) as exc:
        raise DemoError(f'cannot decode archived JPEG {path}: {exc}') from exc


def checked_roi(roi):
    require(isinstance(roi, list) and len(roi) == 4 and all(number(v) for v in roi)
            and 0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1, 'invalid measurement ROI')
    return roi


def measurement(result):
    keys = ('range_m', 'bearing_deg', 'valid_depth_ratio')
    require(all(number(result.get(key)) for key in keys), 'successful measurement is missing numeric evidence')
    boxes = [checked_roi(result.get('roi'))]
    lines = (f"距离 {result['range_m']:.2f} m　方位 {result['bearing_deg']:+.1f}°（右为正）",
             f"有效深度 {result['valid_depth_ratio']:.1%}　证据 {result['evidence_id']}")
    if 'ground_separation_m' in result:
        reference = result.get('reference')
        require(number(result['ground_separation_m']) and isinstance(reference, dict), 'invalid ground separation')
        boxes.append(checked_roi(reference.get('roi')))
        lines += (f"地面投影间距 {result['ground_separation_m']:.2f} m",)
    return lines, tuple(boxes)


def load_task(audit, mailbox):
    """Replay only logged events; use frame IDs to join a task to its own archive."""
    task = None
    seq, wall = 0, -1
    frame_id, state, state_seq = None, None, None
    captures, actions, requests, evidence = {}, {}, {}, set()
    timeline = []
    model_seen = False

    def add(label, lines=(), duration=1.4, boxes=()):
        shot = Shot(seq, label, lines, duration, frame_id, boxes, tuple(timeline[-3:]), state, state_seq)
        task.shots.append(shot)
        return shot

    try:
        with audit.open(encoding='utf-8') as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                    require(isinstance(event, dict), 'expected a JSON object')
                    seq += 1
                    stamp = event.get('wall_monotonic_ns')
                    require(type(event.get('seq')) is int and event['seq'] == seq
                            and timestamp(stamp) and stamp >= wall, 'expected consecutive seq and ordered wall_monotonic_ns')
                    wall = stamp
                    kind, task_id = event.get('event'), event.get('task_id')
                    require(text(task_id) and text(kind), 'missing task_id or event')
                    if task is None:
                        require(kind == 'task_started' and text(event.get('instruction')), 'expected task_started with an instruction')
                        task = Task(task_id, event['instruction'])
                        add('任务开始', ('已收到用户任务。成功观测后才显示机载图像。',), 1.8)
                        continue
                    require(task_id == task.task_id and kind != 'task_started', 'expected one Agent task per audit file')
                    require(not task.result, 'unexpected event after terminal task_result')
                    if kind == 'model_request':
                        context = event['context']
                        state = context['state']
                        require(isinstance(state, dict), 'missing model_request SITL state')
                        state_seq = seq
                        if not model_seen:
                            model_seen = True
                            memory = context.get('memory', {})
                            if isinstance(memory, dict) and memory.get('observations') == [] and memory.get('evidence') == []:
                                add('首次模型请求', ('审计记录：尚无观测或证据。',), 1.4)
                    elif kind == 'tool_requested':
                        tool, call_id, args = event['tool'], event['call_id'], event['arguments']
                        require(text(tool) and text(call_id) and isinstance(args, dict) and call_id not in requests,
                                'invalid or duplicate tool request')
                        requests[call_id] = (tool, args, len(timeline))
                        timeline.append(f'{call_id}  {tool} · 请求')
                        if tool == 'look':
                            require(number(args.get('yaw_delta_deg')), 'missing requested yaw delta')
                            add('请求原地转向', (f"请求角度 {args['yaw_delta_deg']:+.1f}°（右为正）", '等待飞控确认。'))
                    elif kind == 'tool_result':
                        result = event['result']
                        call_id, status, tool = result['call_id'], result['status'], result.get('tool')
                        require(text(call_id) and text(status), 'invalid tool result')
                        requested_tool, args, index = requests.pop(call_id, (None, {}, None))
                        require(tool == requested_tool, f'{call_id}: tool_result does not match tool_requested')
                        entry = f"{call_id}  {tool or '工具调用'} · {status}"
                        if index is None:
                            timeline.append(entry)
                        else:
                            timeline[index] = entry
                        if status != 'succeeded':
                            add(f'{tool or "工具调用"} · {status}', (str(result.get('reason', '')),))
                            continue
                        evidence_id = result.get('evidence_id')
                        require(text(evidence_id), 'successful tool is missing evidence_id')
                        evidence.add(evidence_id)
                        if tool == 'observe':
                            meta = result['frame']
                            image = archive_image(mailbox, meta)
                            frame_id = meta['frame_id']
                            require(frame_id == evidence_id and frame_id not in captures, 'observation evidence_id mismatch or duplicate frame')
                            captures[frame_id] = meta
                            task.frames[frame_id] = image
                            notes = (f"采集仿真时间 {meta['stamp_ns']} ns",)
                            after = args.get('after_action_id')
                            if after is not None:
                                require(after in actions and meta['stamp_ns'] > actions[after],
                                        f'{frame_id}: capture does not follow settled action {after!r}')
                                notes += (f'在 {after} 确认完成后取帧',)
                            shot = add('机载观测', notes, 2.2)
                            task.previews.append((evidence_id, shot, after is not None))
                        elif tool == 'recall':
                            frame_id = result['frame']['frame_id']
                            require(frame_id in captures and frame_id == evidence_id, 'recall refers to an unobserved frame')
                            add('回看已有观测', (f"原采集时间 {captures[frame_id]['stamp_ns']} ns",))
                        elif tool == 'measure':
                            frame_id = result.get('frame_id')
                            require(frame_id in captures and frame_id == args.get('frame_id'), 'measurement refers to an unobserved or different frame')
                            lines, boxes = measurement(result)
                            shot = add('深度测量 · 可见表面', lines, 3.0, boxes)
                            task.previews.append((evidence_id, shot, False))
                        elif tool == 'look':
                            action, finished = result.get('action_id'), result.get('finished_ns')
                            require(text(action) and action == evidence_id and timestamp(finished)
                                    and result.get('settled') is True and number(result.get('heading_deg')),
                                    'successful look is missing a settled flight receipt')
                            actions[action] = finished
                            add('飞控确认转向完成', (f"{action}　机头朝向 {result['heading_deg']:+.1f}°",
                                                  f'完成仿真时间 {finished} ns'), 2.0)
                        else:
                            if 'body' in result:
                                state, state_seq = result['body'], seq
                                require(isinstance(state, dict), 'invalid tool SITL state')
                            add(f'{tool} · {status}', (f'证据 {evidence_id}',))
                    elif kind == 'task_result':
                        result = event['result']
                        status, summary, refs = result['status'], result['summary'], result['evidence_ids']
                        require(result['task_id'] == task_id and text(status) and text(summary)
                                and isinstance(refs, list) and all(text(ref) and ref in evidence for ref in refs),
                                'invalid task result or unknown evidence_id')
                        state, state_seq = result['body'], seq
                        require(state is None or isinstance(state, dict), 'invalid task_result SITL state')
                        if status != 'waiting':
                            task.result = result
                        lines = (summary, '证据：' + (' / '.join(refs) if refs else '未引用'))
                        if text(result.get('reason')):
                            lines += (f"原因：{result['reason']}",)
                        add(f'任务结果 · {status}', lines, 4.0 if task.result else 2.2)
                    elif kind == 'user_answer':
                        add('用户补充', (event['answer'],), 2.0)
                    elif kind == 'stop_requested':
                        add('用户请求停止')
                except (DemoError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
                    raise DemoError(f'{audit}:{line_no}: {exc}') from exc
    except (OSError, UnicodeError) as exc:
        raise DemoError(f'cannot read audit {audit}: {exc}') from exc
    require(task is not None and task.result, f'{audit}: missing terminal task_result in Agent audit')
    require(task.frames, f'{audit}: no successful observe result with an archived JPEG')
    return task


class Layout:
    def __init__(self, path, index):
        try:
            self.fonts = {size: ImageFont.truetype(str(path), size, index=index) for size in (15, 18, 20, 24, 30, 36)}
        except (OSError, ValueError) as exc:
            raise DemoError(f'cannot load --font {path} (index {index}): {exc}') from exc
        font = self.fonts[24]
        missing = bytes(font.getmask('\U0010ffff'))
        require(all(bytes(font.getmask(char)) != missing for char in '任务观测'),
                f'--font {path} (index {index}) does not cover Chinese; use an installed CJK font')

    def canvas(self):
        image = Image.new('RGB', SIZE, BG)
        return image, ImageDraw.Draw(image)

    def label(self, draw, x, y, value, size, color=INK):
        draw.text((x, y), value, fill=color, font=self.fonts[size], anchor='lt')

    def wrap(self, draw, x, y, value, width, size, rows, color=INK, step=None):
        font = self.fonts[size]
        chunks, current = [], ''
        tail = len(value)
        for i, char in enumerate(value):
            if char == '\n' or (current and draw.textlength(current + char, font=font) > width):
                chunks.append(current)
                current = ''
                if len(chunks) == rows:
                    tail = i + (char == '\n')
                    break
            if char != '\n':
                current += char
        else:
            if current and len(chunks) < rows:
                chunks.append(current)
        if tail < len(value):
            while chunks[-1] and draw.textlength(chunks[-1] + '…', font=font) > width:
                chunks[-1] = chunks[-1][:-1]
            chunks[-1] += '…'
        for line in chunks:
            self.label(draw, x, y, line, size, color)
            y += step or size + 5
        return y

    @staticmethod
    def panel(draw, box):
        draw.rounded_rectangle(box, radius=12, fill=PANEL)

    def photo(self, image, draw, task, shot, x, y, w, h):
        draw.rectangle((x, y, x + w - 1, y + h - 1), fill='#060b13')
        if shot.frame_id is None:
            self.label(draw, x + 24, y + h // 2 - 11, '尚无成功观测', 24, MUTED)
            return
        photo = task.frames[shot.frame_id]
        scale = min(w / photo.width, h / photo.height)
        sw, sh = max(1, round(photo.width * scale)), max(1, round(photo.height * scale))
        left, top = x + (w - sw) // 2, y + (h - sh) // 2
        image.paste(photo.resize((sw, sh), Image.Resampling.LANCZOS), (left, top))
        for i, (x1, y1, x2, y2) in enumerate(shot.boxes):
            coords = (left + min(sw - 1, round(x1 * sw)), top + min(sh - 1, round(y1 * sh)),
                      left + min(sw - 1, round(x2 * sw)), top + min(sh - 1, round(y2 * sh)))
            draw.rectangle(coords, outline='#101820', width=6)
            draw.rectangle(coords, outline=(GREEN, GOLD)[i], width=3)

    def footer(self, draw):
        self.label(draw, 32, 688, '按审计事件剪辑 · 非实时播放 · 机载画面为归档观测帧，不是连续视频', 18, MUTED)

    def shot(self, task, shot, index):
        image, draw = self.canvas()
        self.label(draw, 32, 22, 'IRIS / AGENT', 36)
        self.label(draw, 882, 30, '默认仓库 SITL  /  审计回放', 24, BLUE)
        self.panel(draw, (32, 76, 1248, 172))
        self.label(draw, 48, 88, f'用户任务  {index}/2', 18, BLUE)
        self.wrap(draw, 48, 113, task.instruction, 1184, 24, 2)

        self.panel(draw, (32, 186, 784, 672))
        self.label(draw, 48, 200, '机载前视 RGB · 归档观测', 20, BLUE)
        self.photo(image, draw, task, shot, 48, 231, 720, 380)
        if shot.frame_id is not None:
            self.wrap(draw, 48, 618, f'帧  {shot.frame_id}', 720, 15, 2)
        if shot.boxes:
            self.label(draw, 48, 650, '绿色：模型测量框', 15, GREEN)
            if len(shot.boxes) == 2:
                self.label(draw, 207, 650, '黄色：模型参考框', 15, GOLD)

        self.panel(draw, (798, 186, 1248, 308))
        self.label(draw, 814, 200, f'工具时间线 · AUDIT #{shot.seq}', 18, BLUE)
        for i, line in enumerate(shot.timeline):
            self.wrap(draw, 814, 225 + i * 23, line, 418, 18, 1)
        if not shot.timeline:
            self.label(draw, 814, 228, '尚无工具调用', 18, MUTED)

        self.panel(draw, (798, 320, 1248, 518))
        self.wrap(draw, 814, 335, shot.label, 418, 24, 1, GREEN)
        y = 372
        for i, line in enumerate(shot.lines):
            # Leave room for evidence IDs and failure reasons even if the summary is long.
            rows = 4 if i == 0 and len(shot.lines) < 3 else 3 if i == 0 else 1
            y = self.wrap(draw, 814, y, line, 418, 18, rows, step=23)

        self.panel(draw, (798, 530, 1248, 672))
        source = f' · AUDIT #{shot.state_seq}' if shot.state_seq is not None else ''
        self.label(draw, 814, 544, 'SITL  飞控状态' + source, 18, BLUE)
        if shot.state is None:
            self.label(draw, 814, 575, '未获取飞控状态', 18, MUTED)
        else:
            state = shot.state
            heading = state.get('heading_deg')
            mode = state.get('mode') or '未记录'
            heading = f'{heading:+.1f}°' if number(heading) else '未记录'
            hold = state.get('position_hold_confirmed')
            hold = '已确认' if hold is True else '未确认' if hold is False else '未记录'
            pose = state.get('pose_valid')
            pose = '有效' if pose is True else '无效' if pose is False else '未记录'
            self.wrap(draw, 814, 573, f'{mode}　朝向 {heading}', 418, 18, 1)
            self.label(draw, 814, 599, f'定位 {pose}　位置保持 {hold}', 18)
            if timestamp(state.get('stamp_ns')):
                self.label(draw, 814, 625, f"仿真时间 {state['stamp_ns']} ns", 15, MUTED)
        self.footer(draw)
        return image

    def preview(self, tasks):
        image, draw = self.canvas()
        self.label(draw, 32, 25, 'IRIS / AGENT', 36)
        self.label(draw, 516, 33, '默认仓库 SITL  /  两项任务的机载观测', 24, BLUE)
        for i, task in enumerate(tasks):
            shot = task.preview()
            x = 32 + i * 616
            self.panel(draw, (x, 89, x + 600, 672))
            self.wrap(draw, x + 16, 107, f"用户任务 {i + 1}/2  ·  {task.result['status']}", 568, 20, 1, BLUE)
            self.wrap(draw, x + 16, 139, task.instruction, 568, 24, 2)
            self.photo(image, draw, task, shot, x + 16, 207, 568, 343)
            self.wrap(draw, x + 16, 561, f'帧  {shot.frame_id}', 568, 15, 2, MUTED)
            y = 601
            for line in shot.lines:
                y = self.wrap(draw, x + 16, y, line, 568, 18, 1, GREEN, step=22)
        self.footer(draw)
        return image


def render(tasks, layout, ffmpeg, output, preview):
    root = output.parent.resolve() / f'.iris-demo-{uuid4().hex}'
    # On Windows, inherit the output directory's permissions; mode 0700 uses a separate ACL.
    root.mkdir(mode=0o777 if os.name == 'nt' else 0o700)
    try:
        manifest, frames = [], 0
        for index, task in enumerate(tasks, 1):
            for shot in task.shots:
                name = f'{len(manifest) // 2:04}.png'
                layout.shot(task, shot, index).save(root / name)
                count = round(shot.duration * FPS)
                frames += count
                # A 24 Hz time base preserves the rounded per-card duration.
                manifest += [f"file '{name}'\noption framerate {FPS}", f'duration {count / FPS:.8f}']
        manifest.append(f"file '{name}'\noption framerate {FPS}")
        (root / 'events.txt').write_text('\n'.join(manifest) + '\n', encoding='ascii')
        staged_mp4 = root / 'video.mp4'
        staged_preview = root / f'preview{preview.suffix.lower()}'
        layout.preview(tasks).save(staged_preview, **({'quality': 94} if preview.suffix.lower() != '.png' else {}))
        try:
            subprocess.run([ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-f', 'concat',
                            '-safe', '0', '-i', 'events.txt', '-an', '-r', str(FPS), '-frames:v', str(frames),
                            '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                            str(staged_mp4)], cwd=root, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise DemoError(f'ffmpeg could not encode the MP4 (requires libx264): {exc}') from exc
        for source, dest in ((staged_mp4, output), (staged_preview, preview)):
            with source.open('rb') as src, dest.open('xb') as dst:
                shutil.copyfileobj(src, dst)
    finally:
        shutil.rmtree(root)
    return frames / FPS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--run', nargs=2, metavar=('AUDIT', 'MAILBOX'), action='append', required=True,
                        help='pass twice, in playback order; MAILBOX contains frames/<frame_id>/rgb.jpg')
    parser.add_argument('--font', type=Path, required=True, help='path to an installed CJK .ttf, .otf, or .ttc font')
    parser.add_argument('--font-index', type=int, default=0, help='face index for a .ttc collection (default: 0)')
    parser.add_argument('--output', type=Path, required=True, help='new .mp4 path')
    parser.add_argument('--preview', type=Path, required=True, help='new .png, .jpg, or .jpeg path')
    parser.add_argument('--ffmpeg', default='ffmpeg', help='ffmpeg executable path or name on PATH')
    args = parser.parse_args(argv)
    try:
        require(len(args.run) == 2, 'pass exactly two --run AUDIT MAILBOX pairs')
        require(Image is not None, 'Pillow is required to render; install it in the rendering environment')
        require(args.font.is_file(), f'missing --font file: {args.font}')
        require(args.font_index >= 0, '--font-index must be nonnegative')
        require(args.output.suffix.lower() == '.mp4', '--output must end in .mp4')
        require(args.preview.suffix.lower() in ('.png', '.jpg', '.jpeg'), '--preview must end in .png, .jpg or .jpeg')
        for path in (args.output, args.preview):
            require(path.parent.is_dir(), f'output directory does not exist: {path.parent}')
            require(not path.exists() and not path.is_symlink(), f'refusing to overwrite: {path}')
        tasks = [load_task(Path(audit), Path(mailbox)) for audit, mailbox in args.run]
        require(tasks[0].task_id != tasks[1].task_id, 'provide audits of two different tasks')
        require(any(shot.boxes for task in tasks for shot in task.shots), 'no successful measure result in either audit')
        layout = Layout(args.font, args.font_index)
        encoder = shutil.which(args.ffmpeg)
        require(encoder, f'ffmpeg not found: {args.ffmpeg}; install it or pass --ffmpeg PATH')
        duration = render(tasks, layout, str(Path(encoder).resolve()), args.output, args.preview)
    except (DemoError, OSError) as exc:
        parser.exit(1, f'render_demo: {exc}\n')
    print(f'{args.output} ({duration:.1f} s, condensed) and {args.preview}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
