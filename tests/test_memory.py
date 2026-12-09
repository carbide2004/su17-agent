import asyncio
import unittest

from su17_agent.memory import SpatialMemory, compass_label, relative_label
from su17_agent.runtime import Agent
from tests.test_runtime import FakeBody, ScriptedModel, call, speech


class SpatialMemoryTests(unittest.TestCase):
    def test_compass_and_relative_labels(self):
        self.assertEqual(compass_label(0.0), '北')
        self.assertEqual(compass_label(90.0), '东')
        self.assertEqual(compass_label(180.0), '南')
        self.assertEqual(compass_label(270.0), '西')
        self.assertEqual(compass_label(-90.0), '西')
        self.assertEqual(relative_label(0.0), '正前')
        self.assertEqual(relative_label(90.0), '右侧')
        self.assertEqual(relative_label(-90.0), '左侧')
        self.assertEqual(relative_label(179.0), '正后')

    def test_scan_coverage_detects_coarse_gaps_and_full_360(self):
        mem = SpatialMemory()
        mem.anchor(90.0, (0.0, 0.0, -1.85))
        self.assertEqual(mem.facing_summary(90.0), '东(90°,相对初始正前)')
        self.assertEqual(mem.facing_summary(180.0), '南(180°,相对初始右侧+90°)')
        self.assertEqual(mem.facing_summary(270.0), '西(270°,相对初始正后-180°)')
        self.assertIsNone(mem.scan_summary())

        # Coarse 120-degree jumps (90, 210, 330) leave gaps at 东北(45), 东南(135), and 西(270).
        mem.record_capture('f1', 90.0)
        mem.record_capture('f2', 210.0)
        mem.record_capture('f3', 330.0)
        scan = mem.scan_summary()
        self.assertIn('东北', scan['uncovered'])
        self.assertIn('东南', scan['uncovered'])
        self.assertIn('西', scan['uncovered'])

        # 60-degree scan fills all 8 compass octants.
        for idx, deg in enumerate((0.0, 60.0, 120.0, 180.0, 240.0, 300.0), start=4):
            mem.record_capture(f'f{idx}', deg)
        scan_full = mem.scan_summary()
        self.assertEqual(scan_full['covered'], '8/8')
        self.assertNotIn('uncovered', scan_full)

    def test_runtime_injects_facing_and_scan_into_status(self):
        async def run():
            body = FakeBody()
            body.current = body.current.__class__(
                'airborne_hold', True, 'p1', 100, 90.0, (0.0, 0.0, -1.85), True, True
            )
            model = ScriptedModel(
                call('look'),
                call('turn', yaw_delta_deg=90.0),
                call('zoom', frame_id='f2', roi=[0.2, 0.2, 0.8, 0.8]),
                speech('完成。'),
            )
            agent = Agent(model, body)
            res = await agent.run('环视一下')
            self.assertEqual(res['status'], 'spoken')
            # First step has facing but no scan yet.
            s0 = model.said(0)
            self.assertIn('东(90°,相对初始正前)', s0)
            self.assertNotIn('"scan":', s0)
            # After look + turn, facing is South (+90 relative) and scan lists f1 & f2 (not zoom duplicate).
            s2 = model.said(2)
            self.assertIn('南(180°,相对初始右侧+90°)', s2)
            self.assertIn('f1:东90°(正前)', s2)
            self.assertIn('f2:南180°(右侧)', s2)
            self.assertIn('"uncovered":', s2)
        asyncio.run(run())
