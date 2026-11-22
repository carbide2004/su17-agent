"""Host-side contract tests; no Isaac, PX4, running network service, or GPU."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
import json
import math
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import unittest
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from isaac_px4_sitl import add_hooks
from sitl_mailbox import Feedback, SECOND, SitlMailbox, atomic_json
from sitl_yaw_link import make_link


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from iris_agent.sitl import SitlBody


TICK = 40_000_000


class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        work = Path(__file__).resolve().parent / ('.test-sitl-' + uuid4().hex)
        work.mkdir()
        self.stack.callback(shutil.rmtree, work)
        self.root = work / 'mailbox'
        self.bridge = SitlMailbox(self.root)
        self.stack.callback(self.bridge.close)
        self.stamp = SECOND
        self.xyz = (1.4, -.6, -1.2)
        self.yaw = 170.
        self.basalt_offset = -70.
        self.advance(35)
        self.assertEqual(self.bridge.mode, 'airborne_hold')
        self.assertTrue(self.bridge.ready)

    def estimate(self, stamp, xyz=(.1, .2, -.3)):
        x, y, z, w = Rotation.from_euler('z', self.yaw+self.basalt_offset, degrees=True).as_quat()
        self.bridge.observe_estimate(stamp, xyz, (w, x, y, z))

    def advance(self, n, *, rate=0., offboard=True, repeat=False):
        for _ in range(n):
            self.stamp += TICK
            self.estimate(self.stamp-4_000_000)
            sample = self.stamp if not repeat else self.stamp - _*TICK
            self.bridge.update(stamp=self.stamp, feedback=Feedback(self.xyz, (0., 0., 0.), self.yaw, rate, sample, sample),
                               offboard=offboard, origin=self.xyz, target_yaw=170.)

    def request(self, op, **kw):
        identity = uuid4().hex
        atomic_json(self.root/'request.json', dict(id=identity, op=op, **kw))
        return identity

    def status(self):
        return json.loads((self.root/'status.json').read_text(encoding='utf-8'))

    def test_turn_needs_new_quiet_attitude_and_keeps_hold_origin(self):
        ident = self.request('yaw', yaw_deg=-168.)
        self.advance(1)
        self.assertEqual(self.status()['mode'], 'turning')
        self.assertEqual(self.bridge.setpoint(), 170.)
        self.advance(1)
        self.assertAlmostEqual(self.bridge.setpoint(), 171.8)
        self.assertEqual(self.status()['position_m'], list(self.xyz))
        self.yaw = -168.
        self.advance(15, rate=25.)
        self.assertEqual(self.status()['state'], 'pending')
        self.advance(15, repeat=True)
        self.assertEqual(self.status()['state'], 'pending')
        resumed = self.stamp
        self.advance(10)
        result = self.status()
        self.assertEqual(result['request_id'], ident)
        self.assertEqual(result['state'], 'ok')
        self.assertEqual(result['yaw_deg'], -168.)
        self.assertLessEqual(result['finished_ns'], result['stamp_ns'])
        self.assertGreaterEqual(result['finished_ns'], resumed + 350_000_000)
        self.assertTrue(result['position_hold_confirmed'])

    def test_hold_overrides_pending_turn(self):
        turn = self.request('yaw', yaw_deg=-169.)
        self.advance(1)
        self.assertEqual(self.status()['request_id'], turn)
        self.yaw = 178.
        hold = self.request('hold')
        self.advance(1)
        self.assertEqual(self.bridge.setpoint(), 178.)
        self.advance(12)
        self.assertEqual(self.status()['state'], 'ok')
        self.assertEqual(self.status()['request_id'], hold)
        self.assertEqual(self.status()['mode'], 'airborne_hold')

    def test_timeout_revokes_control_and_changes_pose_epoch(self):
        prior = self.bridge.epoch
        ident = self.request('yaw', yaw_deg=-155.)
        self.advance(1)
        # A malformed replacement must not erase the original yaw deadline.
        self.request('hold', extra=True)
        self.advance(125)
        result = self.status()
        self.assertEqual(result['mode'], 'failsafe')
        self.assertEqual(result['request_id'], ident)
        self.assertEqual(result['state'], 'error')
        self.assertFalse(result['action_authorized'])
        self.assertNotEqual(result['pose_epoch'], prior)

    def test_offboard_loss_revokes_control(self):
        self.advance(1, offboard=False)
        self.assertEqual(self.status()['mode'], 'failsafe')
        self.assertFalse(self.status()['ready'])
        self.assertFalse(self.status()['pose_valid'])

    def test_capture_joins_exact_time_and_runtime_reads_assets(self):
        async def exercise():
            client = SitlBody(self.root, poll_seconds=.001)
            before, epoch = self.status()['stamp_ns'], self.bridge.epoch
            pending = asyncio.create_task(client.observe(after_ns=before, pose_epoch=epoch))
            await asyncio.sleep(0)
            self.advance(1)
            self.assertEqual(self.status()['state'], 'pending')
            self.assertFalse(self.bridge.wants_exposure(before))
            self.assertTrue(self.bridge.wants_exposure(self.stamp))
            exposure = self.stamp
            body_from_camera = np.array([[0., 0., 1., .03], [1., 0., 0., .04],
                                         [0., 1., 0., -.19], [0., 0., 0., 1.]])
            self.bridge.expose(exposure, np.zeros((2, 3, 3), dtype=np.uint8),
                               np.full((2, 3), 2., dtype='<f4'),
                               dict(width=3, height=2, fx=2., fy=2., cx=1., cy=.5), body_from_camera)
            self.estimate(exposure - 1)
            self.assertIsNone(self.bridge.encoding)
            self.estimate(exposure)
            self.bridge.encoding[0].result(timeout=1.)
            self.advance(1)
            frame = await asyncio.wait_for(pending, timeout=1.)
            px4_body = np.eye(4)
            px4_body[:3, :3] = Rotation.from_euler('z', self.yaw, degrees=True).as_matrix()
            px4_body[:3, 3] = self.xyz
            np.testing.assert_allclose(frame.camera_to_local, px4_body @ body_from_camera, atol=1e-12)
            self.assertEqual(frame.stamp_ns, exposure)
            self.assertEqual(frame.depth_m, (2.,)*6)
        asyncio.run(exercise())

    def test_yaw_setpoint_wire_layout(self):
        class Base:
            def __init__(self, cleanup, dialect, instance):
                self.dialect, self.sysid = dialect, instance+1
        link = make_link(Base)(None, SimpleNamespace(MAV_FRAME_LOCAL_NED=1), 31, self.bridge)
        link.origin = self.xyz
        packets = []
        link.tx = SimpleNamespace(set_position_target_local_ned_send=lambda *args: packets.append(args))
        link.send_hold(4_000_000, -30.)
        self.assertEqual(packets[0][:8], (4000, 32, 1, 1, 0x09F8, *self.xyz))
        self.assertEqual(packets[0][-2], math.radians(-30.))


class LegacyTest(unittest.TestCase):
    def test_hooked_run_reuses_stereo_scheduler(self):
        tools = Path(__file__).resolve().parents[2] / 'tools'
        sys.path.insert(0, str(tools))
        self.addCleanup(sys.path.remove, str(tools))
        import vio_sitl_static as legacy
        hooked = add_hooks(legacy, object(), object())
        self.assertIsNot(hooked, legacy.run)
        self.assertIs(hooked.__globals__['camera_due'], legacy.camera_due)
        hz, frame_hz, seconds = legacy.HZ, legacy.CAM_HZ, 120
        self.assertEqual(frame_hz, 30)
        self.assertEqual([i for i in range(seconds*hz+1) if legacy.camera_due(i)],
                         [(j*hz+frame_hz-1)//frame_hz for j in range(seconds*frame_hz+1)])


if __name__ == '__main__':
    unittest.main()
