import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import render_demo as demo


def write_v02_audits(audits, mailboxes, colors):
    # The renderer reads archived v0.2 audits, not the live conversation log.
    roi, reference_roi = [.15, .2, .45, .55], [.55, .2, .85, .55]
    for index, (audit, mailbox, color) in enumerate(zip(audits, mailboxes, colors)):
        rows = []
        task_id = f'archived-{index}'
        turn = index == 1
        instruction = '左转三十度，然后拍一张照片' if turn else '找货架旁的叉车，量一下距离'
        heading = -30. if turn else 0.
        body = dict(heading_deg=heading, position_hold_confirmed=True)
        summary = '转向后拍了一张。' if turn else '只测量了看见的两个区域。'
        frame = dict(frame_id='f1', stamp_ns=200, width=16, height=16)
        directory = mailbox / 'frames' / 'f1'
        directory.mkdir(parents=True)
        demo.Image.new('RGB', (16, 16), color).save(directory / 'rgb.jpg')

        def event(kind, **values):
            seq = len(rows) + 1
            rows.append(dict(event=kind, task_id=task_id, seq=seq, wall_monotonic_ns=seq, **values))

        def tool(name, call_id, args, **result):
            event('tool_requested', tool=name, call_id=call_id, arguments=args)
            event('tool_result', result=dict(tool=name, call_id=call_id, status='succeeded', **result))

        event('task_started', instruction=instruction)
        event('model_request', context=dict(state=body, memory=dict(observations=[], evidence=[])))
        if turn:
            tool('look', 'c1', dict(yaw_delta_deg=-30), evidence_id='a1', action_id='a1',
                 settled=True, heading_deg=heading, finished_ns=150)
        tool('observe', 'c2' if turn else 'c1', dict(after_action_id='a1') if turn else {},
             evidence_id='f1', frame=frame)
        if not turn:
            tool('measure', 'c2', dict(frame_id='f1', roi=roi, reference_roi=reference_roi), evidence_id='c2',
                 frame_id='f1', roi=roi, range_m=4., bearing_deg=0., valid_depth_ratio=1.,
                 reference=dict(roi=reference_roi), ground_separation_m=1.)
        event('task_result', result=dict(task_id=task_id, status='completed' if turn else 'partial',
                                        summary=summary, evidence_ids=['a1' if turn else 'c2', 'f1'], body=body))
        audit.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')


@unittest.skipIf(demo.Image is None, 'Pillow is an optional rendering dependency')
class TestDemoRender(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.mailboxes = [self.root / 'archive A', self.root / 'archive B']
        self.audits = [self.root / 'task A.jsonl', self.root / 'task B.jsonl']
        self.colors = [(80, 120, 170), (123, 171, 96)]
        write_v02_audits(self.audits, self.mailboxes, self.colors)

    def load(self):
        return [demo.load_task(audit, mailbox) for audit, mailbox in zip(self.audits, self.mailboxes)]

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

if __name__ == '__main__':
    unittest.main()
