import asyncio
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch
from uuid import uuid4

from su17_agent.runtime import Agent
from scripts import render_demo as demo
from test_runtime import FakeBody, ScriptedModel, call


class ArchivedBody(FakeBody):
    def __init__(self, mailbox, color):
        super().__init__()
        self.mailbox = mailbox
        self.color = color

    async def observe(self, **kwargs):
        frame = await super().observe(**kwargs)
        directory = self.mailbox / 'frames' / frame.id
        directory.mkdir(parents=True)
        buffer = io.BytesIO()
        demo.Image.new('RGB', (frame.width, frame.height), self.color).save(buffer, 'JPEG')
        jpeg = buffer.getvalue()
        (directory / 'rgb.jpg').write_bytes(jpeg)
        return replace(frame, image_jpeg=jpeg)


@unittest.skipIf(demo.Image is None, 'Pillow is an optional rendering dependency')
class TestDemoRender(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parent / f'.demo-test-{uuid4().hex}'
        self.root.mkdir(mode=0o777 if os.name == 'nt' else 0o700)
        self.addCleanup(shutil.rmtree, self.root)
        self.mailboxes = [self.root / 'archive A', self.root / 'archive B']
        self.audits = [self.root / 'task A.jsonl', self.root / 'task B.jsonl']
        self.colors = [(80, 120, 170), (123, 171, 96)]
        tasks = (
            ('找货架旁的叉车，量一下距离',
             [call('observe'), call('measure', frame_id='f1', roi=[.15, .2, .45, .55],
                                    reference_roi=[.55, .2, .85, .55]),
              call('finish', status='partial', summary='只测量了看见的两个区域。', evidence_ids=['c2', 'f1'])]),
            ('左转三十度，然后拍一张照片',
             [call('look', yaw_delta_deg=-30), call('observe', after_action_id='a1'),
              call('finish', status='completed', summary='转向后拍了一张。', evidence_ids=['a1', 'f1'])]),
        )
        for i, (instruction, decisions) in enumerate(tasks):
            body = ArchivedBody(self.mailboxes[i], self.colors[i])
            agent = Agent(ScriptedModel(*decisions), body)
            asyncio.run(agent.run(instruction))
            with self.audits[i].open('w', encoding='utf-8') as fp:
                agent.write_audit(fp)

    def load(self):
        return [demo.load_task(audit, mailbox) for audit, mailbox in zip(self.audits, self.mailboxes)]

    def font(self):
        explicit = os.environ.get('SU17_DEMO_TEST_FONT')
        candidates = [Path(explicit)] if explicit else [
            Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts' / 'msyh.ttc',
            Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
        ]
        for path in candidates:
            if path.is_file():
                return path
        self.skipTest('no installed CJK font; set SU17_DEMO_TEST_FONT')

    def test_audit_to_shots_uses_task_local_jpegs_and_real_measurement(self):
        search, turn = self.load()
        self.assertNotEqual(search.task_id, turn.task_id)
        self.assertEqual(search.instruction, '找货架旁的叉车，量一下距离')
        self.assertIsNone(search.shots[0].frame_id)
        measurement = search.preview()
        self.assertEqual(measurement.frame_id, 'f1')
        self.assertEqual(len(measurement.boxes), 2)
        self.assertIn('证据 c2', measurement.lines[1])
        self.assertIn('地面投影间距', measurement.lines[2])
        self.assertEqual(search.result['status'], 'partial')
        self.assertIn('只测量了看见的两个区域。', search.shots[-1].lines)
        receipt = next(shot for shot in turn.shots if shot.label == '飞控确认转向完成')
        self.assertIn('-30.0°', receipt.lines[0])
        self.assertLess(receipt.seq, turn.preview().seq)
        self.assertIn('在 a1 确认完成后取帧', turn.preview().lines)
        self.assertEqual(turn.shots[-1].state['heading_deg'], -30.0)
        self.assertTrue(turn.shots[-1].state['position_hold_confirmed'])
        self.assertNotEqual(search.frames['f1'].getpixel((0, 0)), turn.frames['f1'].getpixel((0, 0)))

    def test_missing_and_wrong_jpeg_fail_with_input_path(self):
        path = self.mailboxes[0] / 'frames' / 'f1' / 'rgb.jpg'
        path.unlink()
        with self.assertRaisesRegex(demo.DemoError, r'missing archived JPEG for frame f1: .*rgb\.jpg'):
            self.load()
        demo.Image.new('RGB', (8, 8)).save(path)
        with self.assertRaisesRegex(demo.DemoError, r'rgb\.jpg: image size .* does not match audit'):
            self.load()

    def test_missing_terminal_result_and_unverified_capture_fail(self):
        lines = self.audits[1].read_text(encoding='utf-8').splitlines()
        self.audits[1].write_text('\n'.join(lines[:-1]), encoding='utf-8')
        with self.assertRaisesRegex(demo.DemoError, 'missing terminal task_result'):
            self.load()
        records = [json.loads(line) for line in lines]
        for row in records:
            frame = row.get('result', {}).get('frame')
            if frame:
                frame['stamp_ns'] = 100
        self.audits[1].write_text('\n'.join(map(json.dumps, records)), encoding='utf-8')
        with self.assertRaisesRegex(demo.DemoError, "capture does not follow settled action 'a1'"):
            self.load()

    def test_pillow_preview_preserves_both_views_and_ffmpeg_gets_condensed_timing(self):
        tasks = self.load()
        font = self.font()
        output, preview = self.root / 'test.mp4', self.root / 'test.jpeg'
        with patch.object(demo.subprocess, 'run') as run:
            def fake_encoder(command, *, cwd, check):
                self.assertEqual(command[0], 'ffmpeg')
                self.assertEqual(command[command.index('-c:v') + 1], 'libx264')
                self.assertEqual(command[command.index('-pix_fmt') + 1], 'yuv420p')
                self.assertIn('+faststart', command)
                self.assertTrue(check)
                manifest = (cwd / 'events.txt').read_text(encoding='ascii')
                count = sum(round(shot.duration * demo.FPS) for task in tasks for shot in task.shots)
                self.assertEqual(command[command.index('-frames:v') + 1], str(count))
                self.assertEqual(manifest.count('duration '), sum(len(task.shots) for task in tasks))
                self.assertEqual(manifest.count("file '"), manifest.count('duration ') + 1)
                self.assertNotIn('option ', manifest)  # Ubuntu's ffmpeg 4.4 rejects concat options.
                Path(command[-1]).write_bytes(b'test only: mocked ffmpeg output')
            run.side_effect = fake_encoder
            duration = demo.render(tasks, demo.Layout(font, 0), 'ffmpeg', output, preview)
        self.assertGreater(duration, 10)
        self.assertLess(duration, 40)
        with demo.Image.open(preview) as image:
            self.assertEqual(image.format, 'JPEG')
            self.assertEqual(image.size, (1280, 720))
            for i, x in enumerate((332, 948)):
                for actual, expected in zip(image.getpixel((x, 375)), self.colors[i]):
                    self.assertAlmostEqual(actual, expected, delta=8)

    @unittest.skipUnless(shutil.which('ffmpeg'), 'ffmpeg is not installed')
    def test_encode_real_mp4_with_ffmpeg(self):
        cli = Path(demo.__file__).resolve()
        output, preview = self.root / 'test.mp4', self.root / 'test.png'
        cmd = [sys.executable, str(cli), '--font', str(self.font()), '--output', str(output), '--preview', str(preview)]
        for audit, mailbox in zip(self.audits, self.mailboxes):
            cmd += ['--run', str(audit), str(mailbox)]
        subprocess.run(cmd, check=True)
        self.assertIn(b'ftyp', output.read_bytes()[:32])
        self.assertGreater(output.stat().st_size, 1024)
        with demo.Image.open(preview) as image:
            self.assertEqual(image.format, 'PNG')


if __name__ == '__main__':
    unittest.main()
