"""Compose a demo video from rendered footage, the audit log and the onboard frames. Run on the server.

compose_demo.py RUN FOOTAGE OUT.mp4   (RUN holds demo.jsonl and mailbox/frames; FOOTAGE holds frames.csv, chase, onboard)
Every caption comes from the audit log. Footage is paused, never reordered, where a caption needs reading time.
"""
from __future__ import annotations

from bisect import bisect_left
import csv
import json
from pathlib import Path
import subprocess
import sys

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

FPS = 30
W, H = 1920, 1080
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-{}.ttc'
BG, PANEL, INK, DIM = '#0e1216', '#171d24', '#eef2f5', '#8b98a5'
USER, AGENT, REPORT, OK, BAD = '#ffc24b', '#62c6ff', '#5ce1e6', '#6fdc8c', '#ff7d6e'
MOVE_SPEED, IDLE_SPEED, TAKEOFF_SPEED, WAIT_SPEED = 2., 1., 4., 10.
NAMES = dict(look='拍照', zoom='放大', range='测距', turn='转向', forward='前进', climb='升降', hover='悬停',
             report='播报')


def font(size, bold=False):
    return ImageFont.truetype(FONT.format('Bold' if bold else 'Regular'), size, index=2)


F = {(s, b): font(s, b) for s in (22, 26, 30, 34, 60) for b in (False, True)}


def wrap(text, face, width):
    lines, line = [], ''
    for ch in text:
        if ch == '\n' or face.getlength(line + ch) > width:
            lines.append(line)
            line = '' if ch == '\n' else ch
        else:
            line += ch
    return lines + [line] if line else lines


def call_text(call):
    if not call:
        return ''
    a = call['arguments']
    value = dict(turn=lambda: f'{a["yaw_delta_deg"]:+g}°', forward=lambda: f'{a["distance_m"]:g} m',
                 climb=lambda: f'{a["up_m"]:+g} m', zoom=lambda: a['frame_id'], range=lambda: a['frame_id'])
    return f'{NAMES[call["name"]]} {value[call["name"]]()}' if call['name'] in value else NAMES[call['name']]


def result_text(r, tool):
    if r['status'] == 'succeeded':
        extra = {'turn': lambda: f'实测 {r["actual_yaw_delta_deg"]:+.1f}°' if 'actual_yaw_delta_deg' in r else '到位',
                 'range': lambda: f'{r["range_m"]:.2f} m，方位 {r["bearing_deg"]:+.0f}°',
                 'report': lambda: '已播报'}
        if tool in ('forward', 'climb') and 'position_m' in r and 'initial_position_m' in r:
            p, q = r['initial_position_m'], r['position_m']
            return (f'实测 {((q[0]-p[0])**2 + (q[1]-p[1])**2)**.5:.2f} m' if tool == 'forward'
                    else f'实测 {p[2]-q[2]:+.2f} m')
        return extra[tool]() if tool in extra else '完成'
    return {'not_confirmed': '没量准', 'rejected': '被拒绝', 'stopped_early': '遇障刹停',
            'not_settled': '未完全稳住'}.get(r['status'], r['status'])


def main():
    run, footage, out = map(Path, sys.argv[1:4])
    rows = list(csv.DictReader((footage / 'frames.csv').open()))
    wall = [int(r['wall_monotonic_ns']) for r in rows]
    sims = [float(r['sim_s']) for r in rows]
    src_hz = (len(rows) - 1) / (sims[-1] - sims[0]) if len(rows) > 1 and sims[-1] > sims[0] else 30.
    audit_path = Path(sys.argv[4]) if len(sys.argv) >= 5 else (
        run / 'demo.jsonl' if (run / 'demo.jsonl').is_file() else run / 'conversation.jsonl'
    )
    events = [json.loads(line) for line in audit_path.open(encoding='utf-8')]
    frames = {e['frame_ref']: e['frame_id'] for e in events if e['event'] == 'frame_saved'}

    def onboard(ref):
        return Image.open(run / 'mailbox/frames' / frames[ref] / 'rgb.jpg').convert('RGB')

    first_task = next(e['wall_monotonic_ns'] for e in events if e['event'] == 'task_started')
    state = dict(user='', thought='', report='', answer='', log=[], still=None, still_name='',
                 moving=False, waiting=False, over=False)
    cards = {}

    def panel_bottom():
        key = ('bottom', state['user'], state['thought'], state['report'], state['answer'])
        if key not in cards:
            im = Image.new('RGB', (1280, 360), PANEL)
            d = ImageDraw.Draw(im)
            y = 16
            if state['user']:
                d.text((28, y), '用户', font=F[30, True], fill=USER)
                for line in wrap(state['user'], F[30, True], 1120):
                    d.text((120, y), line, font=F[30, True], fill=INK)
                    y += 42
                y += 10
            if state['answer']:
                text, title, color = state['answer'], '回答', OK
            elif state['report']:
                text, title, color = state['report'], '播报', REPORT
            else:
                text, title, color = state['thought'], '思考', AGENT
            if text:
                d.text((28, y), title, font=F[30, True], fill=color)
                face = F[30, False] if len(text) < 150 else F[26, False]
                step = 42 if face is F[30, False] else 37
                for line in wrap(text, face, 1120):
                    d.text((120, y), line, font=face, fill=INK)
                    y += step
            cards.clear()
            cards[key] = im
        return cards[key]

    def compose(i, speed, note):
        im = Image.new('RGB', (W, H), BG)
        im.paste(Image.open(footage / 'chase' / f'{i:06d}.jpg'), (0, 0))
        im.paste(Image.open(footage / 'onboard' / f'{i:06d}.jpg').resize((640, 360)), (1280, 0))
        if state['still'] is not None:
            im.paste(state['still'], (1280, 360))
        im.paste(panel_bottom(), (0, 720))
        d = ImageDraw.Draw(im)

        def tag(x, y, text, face=F[22, True], fill=INK):
            w = face.getlength(text)
            d.rectangle((x, y, x + w + 20, y + 36), fill='#000000')
            d.text((x + 10, y + 3), text, font=face, fill=fill)

        tag(12, 12, '跟拍视角')
        tag(1292, 12, '机载相机')
        if state['still'] is not None:
            tag(1292, 372, '模型看到的：' + state['still_name'], fill=AGENT)
        if note:
            tag(12, 672, note, fill=USER)
        d.rectangle((1280, 720, W, H), fill=PANEL)
        d.line((1280, 720, 1280, H), fill=BG, width=4)
        r = rows[i]
        heading = (90 - float(r['yaw_deg'])) % 360
        d.text((1304, 734), f'高度 {float(r["z_m"]):.2f} m', font=F[30, True], fill=INK)
        d.text((1520, 734), f'航向 {heading:.0f}°', font=F[30, True], fill=INK)
        d.text((1700, 734), f'{sims[i]:.1f} s', font=F[30, False], fill=DIM)
        y = 790
        for name, result, good in state['log'][-6:]:
            d.text((1304, y), name, font=F[26, False], fill=INK)
            d.text((1510, y), result, font=F[26, False], fill=DIM if good is None else OK if good else BAD)
            y += 44
        return im

    writer = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt',
                               'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '24',
                               '-preset', 'medium', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)],
                              stdin=subprocess.PIPE)
    count = 0

    def put(im, seconds=None):
        nonlocal count
        data = im.tobytes()
        for _ in range(1 if seconds is None else round(seconds * FPS)):
            writer.stdin.write(data)
            count += 1

    def card(lines, seconds):
        im = Image.new('RGB', (W, H), BG)
        d = ImageDraw.Draw(im)
        y = 540 - sum(90 if big else 56 for _, big in lines) / 2
        for text, big in lines:
            face = F[60, True] if big else F[34, False]
            d.text(((W - face.getlength(text)) / 2, y), text, font=face, fill=INK if big else DIM)
            y += 90 if big else 56
        put(im, seconds)

    def play(until):
        """Advance footage to a wall time."""
        nonlocal at
        stop = min(bisect_left(wall, until), len(rows) - 1)
        while at < stop:
            early = wall[int(at)] < first_task
            speed = (TAKEOFF_SPEED if early or state['over'] else WAIT_SPEED if state['waiting']
                     else MOVE_SPEED if state['moving'] else IDLE_SPEED)
            note = (('降落' if state['over'] else '起飞') + f'  ×{speed:g}' if early or state['over']
                    else f'等待用户  ×{speed:g}' if state['waiting'] else f'×{speed:g}' if state['moving'] else '')
            put(compose(int(at), speed, note))
            at += speed * src_hz / FPS

    def hold(seconds):
        i = min(int(at), len(rows) - 1)
        put(compose(i, 0, '画面暂停，便于阅读' if seconds > 2.5 else ''), seconds)

    at = 0.
    card([('SU17 Agent：对话式无人机', True), ('仓库仿真 · Pegasus Iris · PX4 · Basalt 视觉惯性定位', False),
          ('Qwen3.8-27B 自主选择工具并读取飞控回执', False),
          ('画面按飞行记录的位姿离线重渲染；文字全部来自本次对话日志', False)], 4)
    pending = ''
    for e in events:
        kind = e['event']
        if kind not in ('task_started', 'model_reply', 'frame_saved', 'progress_reported',
                        'tool_result', 'task_result', 'action_requested', 'bad_reply'):
            continue
        play(e['wall_monotonic_ns'])
        if kind == 'task_started':
            state.update(user=e['instruction'], thought='', report='', answer='', waiting=False)
            hold(2.4)
        elif kind == 'model_reply':
            call = e['reply']['call']
            if call:
                state.update(thought=e['reply']['text'], report='', answer='')
                pending = call_text(call)
                state['log'].append((pending, '…', None))
                hold(max(1.2, min(3.5, len(e['reply']['text']) / 22)))
                if call['name'] == 'range':
                    pic = onboard(call['arguments']['frame_id'])
                    x1, y1, x2, y2 = call['arguments']['roi']
                    ImageDraw.Draw(pic).rectangle((x1*1280, y1*720, x2*1280, y2*720), outline='#ff4d4d', width=6)
                    state.update(still=pic.resize((640, 360)), still_name=f'{call["arguments"]["frame_id"]} 测距框')
                    hold(1.)
        elif kind == 'progress_reported':
            state.update(report=e['text'], answer='')
            hold(max(3., min(9., len(state['report']) / 14)))
        elif kind == 'action_requested':
            state['moving'] = True
        elif kind == 'bad_reply' and state['log']:
            state['log'].append(('参数超限', '已退回重选', False))
        elif kind == 'frame_saved':
            state.update(still=onboard(e['frame_ref']).resize((640, 360)), still_name=e['frame_ref'])
        elif kind == 'tool_result':
            state['moving'] = False
            r = e['result']
            good = r['status'] == 'succeeded'
            if state['log']:
                state['log'][-1] = (state['log'][-1][0], result_text(r, e['tool']), good)
            if e['tool'] == 'zoom' and good:
                pic = onboard(r['frame_id']).crop(r['source_pixel_bounds'])
                scale = min(640 / pic.width, 360 / pic.height)
                pic = pic.resize((round(pic.width * scale), round(pic.height * scale)))
                canvas = Image.new('RGB', (640, 360), '#000000')
                canvas.paste(pic, ((640 - pic.width) // 2, (360 - pic.height) // 2))
                state.update(still=canvas, still_name=f'{r["frame_id"]} 放大')
                hold(1.6)
            elif e['tool'] == 'range':
                hold(1.2)
        elif kind == 'task_result':
            state.update(report='', answer=e['result']['summary'])
            hold(max(4., min(13., len(state['answer']) / 12)))
            state['waiting'] = True
    state['over'] = True
    play(wall[-1])
    report = json.loads((run / 'test/report.json').read_text())
    tools = [e for e in events if e['event'] == 'tool_result']
    moves = [e for e in tools if e['tool'] in ('turn', 'forward', 'climb')]
    good = sum(e['result']['status'] == 'succeeded' for e in moves)
    card([('降落并解除武装' if report['disarmed_at_end'] and report['land_exit'] == 0 else '未确认降落', True),
          (f'{sum(e["event"] == "task_started" for e in events)} 轮对话 · {len(tools)} 次工具调用 · '
           f'{good}/{len(moves)} 次飞行动作经飞控确认到位', False)], 4)
    writer.stdin.close()
    if writer.wait():
        raise SystemExit('ffmpeg failed')
    print(f'{out}: {count / FPS:.1f} s')


if __name__ == '__main__':
    main()
