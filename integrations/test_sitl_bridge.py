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
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from isaac_px4_sitl import add_hooks, landing_trigger
from sitl_mailbox import Feedback, SECOND, SitlMailbox, atomic_json
from sitl_mid360 import ELEVATION_MAX_DEG, ELEVATION_MIN_DEG, Mid360, overhead_clear, scan_directions
from sitl_motion import _path_mask, advance_move_setpoint, forward_clear
from sitl_yaw_link import make_link


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sitl_mailbox
import sitl_motion
from su17_agent import tools
from su17_agent.sitl import SitlBody


TICK = 40_000_000


class BridgeFixture:
    move_enabled = False

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        work = Path(__file__).resolve().parent / ('.test-sitl-' + uuid4().hex)
        work.mkdir()
        self.stack.callback(shutil.rmtree, work)
        self.root = work / 'mailbox'
        self.bridge = SitlMailbox(self.root, move_enabled=self.move_enabled)
        self.stack.callback(self.bridge.close)
        self.stamp = SECOND
        self.origin = self.xyz = (1.4, -.6, -1.2)
        self.yaw = 170.
        self.basalt_offset = -70.
        self.advance(35)
        self.assertEqual(self.bridge.mode, 'airborne_hold')
        self.assertTrue(self.bridge.ready)

    def estimate(self, stamp):
        x, y, z, w = Rotation.from_euler('z', self.yaw+self.basalt_offset, degrees=True).as_quat()
        offset = Rotation.from_euler('z', self.basalt_offset, degrees=True).apply(np.subtract(self.xyz, self.origin))
        self.bridge.observe_estimate(stamp, offset + (.1, .2, -.3), (w, x, y, z))

    def advance(self, n, *, rate=0., velocity=(0., 0., 0.), offboard=True, repeat=False):
        for i in range(n):
            self.stamp += TICK
            self.estimate(self.stamp-4_000_000)
            sample = self.stamp if not repeat else self.stamp - i*TICK
            self.bridge.update(stamp=self.stamp, feedback=Feedback(self.xyz, velocity, self.yaw, rate, sample, sample),
                               offboard=offboard, origin=self.origin, target_yaw=170.)
            if self.bridge.yaw_target is not None and self.bridge.mode != 'failsafe':
                self.last_setpoint = self.bridge.setpoint()

    def request(self, op, **kw):
        identity = uuid4().hex
        atomic_json(self.root/'request.json', dict(id=identity, op=op, **kw))
        return identity

    def status(self):
        return json.loads((self.root/'status.json').read_text(encoding='utf-8'))


class BridgeTest(BridgeFixture, unittest.TestCase):
    def test_turn_needs_new_quiet_attitude_and_keeps_hold_origin(self):
        ident = self.request('yaw', yaw_deg=-168., pose_epoch=self.bridge.epoch)
        self.advance(1)
        self.assertEqual(self.status()['mode'], 'turning')
        self.assertAlmostEqual(self.last_setpoint[1], 171.8)
        self.advance(1)
        self.assertAlmostEqual(self.last_setpoint[1], 173.6)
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

    def test_large_turn_goes_the_asked_way_and_gets_more_time(self):
        self.request('yaw', yaw_deg=-20., pose_epoch=self.bridge.epoch)  # 170 degrees to the right, across 180.
        self.advance(1)
        self.assertAlmostEqual(self.last_setpoint[1], 171.8)
        self.advance(140)
        self.assertEqual(self.status()['mode'], 'turning')
        self.yaw = -20.
        self.advance(20)
        self.assertEqual(self.status()['state'], 'ok')

    def test_stop_overrides_pending_turn(self):
        turn = self.request('yaw', yaw_deg=-169., pose_epoch=self.bridge.epoch)
        self.advance(1)
        self.assertEqual(self.status()['request_id'], turn)
        self.yaw = 178.
        hold = self.request('stop')
        self.advance(1)
        self.assertEqual(self.last_setpoint, (None, 178.))
        self.advance(16)
        self.assertEqual(self.status()['state'], 'ok')
        self.assertEqual(self.status()['request_id'], hold)
        self.assertEqual(self.status()['mode'], 'airborne_hold')

    def test_timeout_brakes_and_confirms_actual_hold(self):
        prior = self.bridge.epoch
        ident = self.request('yaw', yaw_deg=-155., pose_epoch=self.bridge.epoch)
        self.advance(1)
        self.request('stop', extra=True)  # Must not erase the original yaw deadline.
        self.advance(130)
        self.assertEqual(self.status()['mode'], 'stopping')
        self.assertIsNone(self.last_setpoint[0])
        self.advance(16)
        result = self.status()
        self.assertEqual(result['mode'], 'airborne_hold')
        self.assertEqual(result['request_id'], ident)
        self.assertEqual(result['state'], 'error')
        self.assertTrue(result['position_hold_confirmed'])
        self.assertEqual(result['pose_epoch'], prior)

    def test_wall_stall_revokes_authority(self):
        prior = self.bridge.epoch
        with patch('sitl_mailbox.monotonic_ns', return_value=self.bridge.last_tick_wall_ns + 6 * SECOND):
            self.advance(1)
        result = self.status()
        self.assertEqual(result['mode'], 'failsafe')
        self.assertFalse(result['action_authorized'])
        self.assertNotEqual(result['pose_epoch'], prior)

    def test_translation_disabled_by_default(self):
        ident = self.request('move_body', front_m=.2, pose_epoch=self.bridge.epoch)
        self.advance(1)
        result = self.status()
        self.assertEqual(result['request_id'], ident)
        self.assertEqual(result['state'], 'error')
        self.assertFalse(result['move_enabled'])
        self.assertTrue(result['position_hold_confirmed'])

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

    def test_startup_raises_only_the_takeoff_altitude(self):
        class Base:
            device = '/dev/pts/9'

            def __init__(self, cleanup, dialect, instance):
                pass
        link = make_link(Base)(None, None, 31, self.bridge)
        stream = 'mavlink stream -d /dev/pts/9 -s LOCAL_POSITION_NED -r 20\n'
        old = 'param set MIS_TAKEOFF_ALT 1.2\nparam set NAV_MC_ALT_RAD 0.15'
        script = link.startup(lambda source, **kw: source, stream + old)
        self.assertTrue(script.endswith('param set MIS_TAKEOFF_ALT 2.0\nparam set NAV_MC_ALT_RAD 0.15'))
        with self.assertRaisesRegex(RuntimeError, 'takeoff altitude'):
            link.startup(lambda source, **kw: source, stream)

    def test_yaw_setpoint_wire_layout(self):
        class Base:
            def __init__(self, cleanup, dialect, instance):
                self.dialect, self.sysid = dialect, instance+1
        link = make_link(Base)(None, SimpleNamespace(MAV_FRAME_LOCAL_NED=1), 31, self.bridge)
        packets = []
        link.tx = SimpleNamespace(set_position_target_local_ned_send=lambda *args: packets.append(args))
        link.send_setpoint(4_000_000, self.xyz, -30.)
        self.assertEqual(packets[0][:8], (4000, 32, 1, 1, 0x09F8, *self.xyz))
        self.assertEqual(packets[0][-2], math.radians(-30.))
        link.send_setpoint(4_040_000, None, -25.)
        self.assertEqual(packets[1][:11], (4040, 32, 1, 1, 0x09C7, 0., 0., 0., 0., 0., 0.))


class MotionTest(BridgeFixture, unittest.TestCase):
    move_enabled = True
    clear_ahead = False

    def move(self, front, epoch=None):
        return self.request('move_body', front_m=front,
                            pose_epoch=self.bridge.epoch if epoch is None else epoch)

    def ahead(self, distance):
        yaw = math.radians(170.)
        return self.xyz[0] + distance*math.cos(yaw), self.xyz[1] + distance*math.sin(yaw), self.xyz[2]

    def estimate(self, stamp):
        if self.clear_ahead:
            self.depth(4., stamp)
        super().estimate(stamp)

    def depth(self, value, stamp=None):
        stamp = self.stamp if stamp is None else stamp
        body_from_camera = np.array([[0., 0., 1., .01], [1., 0., 0., -.03],
                                     [0., 1., 0., -.19], [0., 0., 0., 1.]])
        self.bridge.observe_depth(stamp, np.full((72, 128), value, dtype='<f4'),
                                  dict(fx=93., fy=93., cx=63.5, cy=35.5), body_from_camera)

    def test_rejects_anything_but_forward(self):
        for fields in (dict(front_m=-.2), dict(front_m=.01), dict(front_m=.2, up_m=.2), dict(front_m=.2, right_m=.2)):
            with self.subTest(fields=fields):
                self.request('move_body', pose_epoch=self.bridge.epoch, **fields)
                self.advance(1)
                self.assertEqual(self.status()['state'], 'error')
                self.assertEqual(self.status()['mode'], 'airborne_hold')

    def test_forward_target_follows_px4_heading(self):
        self.move(.3)
        self.advance(1)
        yaw = math.radians(170.)
        np.testing.assert_allclose(self.bridge.motion.target_position,
                                   np.add(self.xyz, (.3*math.cos(yaw), .3*math.sin(yaw), 0.)))

    def test_forward_move_waits_for_measured_endpoint(self):
        before = self.xyz
        self.clear_ahead = True
        ident = self.move(.27)
        self.advance(2)
        self.assertEqual(self.status()['mode'], 'moving')
        self.assertLessEqual(math.dist(self.last_setpoint[0], before), .010001)
        expected = self.ahead(.27)
        np.testing.assert_allclose(self.bridge.motion.target_position, expected)
        # PX4 barely moved while the old reference ran ahead to the target.
        self.advance(24)
        self.assertAlmostEqual(math.dist(self.last_setpoint[0], before), .16)
        prior_setpoint = self.last_setpoint[0]
        self.advance(1)
        self.assertAlmostEqual(math.dist(self.last_setpoint[0], prior_setpoint), 0.)

        # The previous run reported success at 5.7 cm past target. It must
        # remain pending there even after the reference has reached the target.
        self.xyz = tuple(q + .057 * (q - p) / math.dist(before, expected) for p, q in zip(before, expected))
        self.advance(45)
        self.assertEqual(self.last_setpoint[0], self.bridge.motion.target_position)
        self.assertEqual(self.status()['state'], 'pending')
        self.xyz = (expected[0]+.01, *expected[1:])
        self.advance(15, velocity=(.04, 0., 0.))
        self.assertEqual(self.status()['state'], 'pending')
        self.advance(12)
        self.assertEqual(self.status()['state'], 'pending')
        self.advance(2)
        result = self.status()
        self.assertEqual(result['request_id'], ident)
        self.assertEqual(result['state'], 'ok')
        self.assertTrue(result['position_hold_confirmed'])
        self.assertEqual(result['motion']['end_position_m'], list(self.xyz))
        np.testing.assert_allclose(result['motion']['target_position_m'], expected)
        # At the same measured position, the command advances less near the endpoint.
        edge = (0., .01, 0.)
        closed = advance_move_setpoint((0., 0., 0.), edge, (0., 0., 0.), .04)
        self.assertGreater(closed[1], 0.)
        self.assertLess(closed[1], .005)

    def test_short_move_does_not_complete_at_original_position(self):
        self.clear_ahead = True
        self.move(.03)
        self.advance(25)
        self.assertEqual(self.status()['mode'], 'moving')
        self.assertEqual(self.status()['state'], 'pending')

    def test_stop_preempts_and_holds_actual_stopped_position(self):
        self.clear_ahead = True
        ident = self.move(.4)
        self.advance(8)
        self.xyz = self.ahead(.1)
        self.clear_ahead = False
        stop = self.request('stop')
        self.advance(4, velocity=(-.25, 0., 0.))
        self.assertEqual(self.status()['mode'], 'stopping')
        self.assertIsNone(self.last_setpoint[0])
        self.xyz = self.ahead(.09)
        self.advance(20)
        result = self.status()
        self.assertEqual(result['request_id'], stop)
        self.assertEqual(result['interrupted_request_id'], ident)
        self.assertEqual(result['state'], 'ok')
        self.assertEqual(result['hold_position_m'], list(self.xyz))
        self.assertEqual(result['motion']['end_position_m'], list(self.xyz))
        self.assertEqual(self.last_setpoint[0], self.xyz)
        self.assertNotEqual(self.last_setpoint[0], self.origin)

    def test_rejects_stale_epoch(self):
        ident = self.move(.1, epoch='stale')
        self.advance(1)
        self.assertEqual(self.status()['request_id'], ident)
        self.assertIn('pose epoch', self.status()['error'])

    def test_forward_returns_to_the_first_hover_height_and_stops_if_far_from_it(self):
        self.xyz = (*self.xyz[:2], self.origin[2]+.05)
        self.bridge.position_target = self.bridge.position_setpoint = self.xyz
        self.move(.2)
        self.advance(1)
        self.assertEqual(self.bridge.motion.target_position[2], self.origin[2])
        self.xyz = (*self.xyz[:2], self.origin[2]+.36)
        self.bridge.position_target = self.bridge.position_setpoint = self.xyz
        self.advance(1)
        self.assertEqual(self.status()['mode'], 'failsafe')
        self.assertIn('cruise height', self.status()['fault'])

    def test_elevated_camera_fits_entire_band_without_ignoring_unknown_or_near_depth(self):
        depth = np.full((720, 1280), 4., dtype='<f4')
        transform = np.eye(4)
        intrinsics = dict(fx=931., fy=931., cx=639.5, cy=359.5)
        position, target = (0., .32, -.03), (0., .32, .3)

        def check():
            return forward_clear(depth, intrinsics, transform, position, target,
                                 exposure_position=(0., .20, -.03))

        clear, details = check()
        self.assertTrue(clear)
        self.assertGreater(details['scan_z_m'], 1.25)
        x0, y0, x1, y1 = details['bounds_px']
        self.assertLess(y1, 719)
        # The original visible band must still include the clipped last row.
        depth[337:720, 401:x0] = np.nan
        missing = (720 - 337) * (x0 - 401)
        clear, details = check()
        self.assertFalse(clear)
        self.assertEqual(details['band'], 'original_visible')
        self.assertEqual(details['unknown_pixels'], missing)
        original = details['bands']['original_visible']
        self.assertEqual(original['bounds_px'], [401, 337, 878, 719])
        self.assertEqual(original['total_pixels'], (878 - 401 + 1) * (719 - 337 + 1))
        self.assertEqual(original['first_unknown_px'], [401, 337])
        self.assertFalse(original['first_unknown_on_image_edge'])
        self.assertTrue(original['first_unknown_on_band_edge'])
        self.assertEqual(details['bands']['fit']['unknown_pixels'], 0)

        # Keep separate counts for the whole frame and each potentially overlapping band.
        depth[0, :] = np.nan
        depth[y0:y0 + 10, x0:x1 + 1] = 0.
        depth[y0 + 10:y0 + 20, x0:x1 + 1] = np.inf
        in_fit = 20 * (x1 - x0 + 1)
        clear, details = check()
        self.assertFalse(clear)
        self.assertEqual(details['band'], 'fit')
        self.assertEqual(details['unknown_pixels'], in_fit)
        self.assertEqual(details['image_unknown_pixels'], 1280 + missing + in_fit)
        self.assertEqual(details['image_total_pixels'], depth.size)
        self.assertEqual(details['bands']['original_visible']['unknown_pixels'], missing + in_fit)
        fit = details['bands']['fit']
        self.assertEqual(fit['total_pixels'], (x1 - x0 + 1) * (y1 - y0 + 1))
        self.assertEqual(fit['first_unknown_px'], [x0, y0])
        self.assertFalse(fit['first_unknown_on_image_edge'])
        self.assertTrue(fit['first_unknown_on_band_edge'])

        # Up to 0.1% of a band may be unknown, but a measured near return still counts.
        depth.fill(4.)
        depth[y0, x0:x0 + 100] = 0.
        self.assertTrue(check()[0])
        depth[y0 + 30, x0 + 30] = 1.
        clear, details = check()
        self.assertFalse(clear)
        self.assertEqual((details['reason'], details['nearest_m']), ('near return in forward band', 1.))
        depth.fill(4.)
        depth[719, x0 - 10] = 1.
        clear, details = check()
        self.assertFalse(clear)
        self.assertEqual(details['band'], 'original_visible')
        self.assertEqual(details['reason'], 'near return in forward band')

    def test_forward_limits_unknown_pixels_outside_both_bands_that_can_hide_near_return(self):
        depth = np.full((720, 1280), 4., dtype='<f4')
        intrinsics = dict(fx=931., fy=931., cx=639.5, cy=359.5)
        position, target = (0., .32, -.03), (0., .32, .3)
        transform = np.eye(4)

        def check():
            return forward_clear(depth, intrinsics, transform, position, target,
                                 exposure_position=(0., .20, -.03))

        # This near return lies outside both bands but inside the physical path.
        depth[719, 250] = .55
        clear, details = check()
        self.assertFalse(clear)
        self.assertEqual(details['reason'], 'near return intersects forward path')

        # With the camera inside the path's cross-section, every ray can reach the path.
        for value in (np.nan, 0., np.inf):
            with self.subTest(value=value):
                depth.fill(4.)
                depth[:28] = value
                clear, details = check()
                self.assertTrue(clear)
                depth[28] = value
                clear, details = check()
                self.assertFalse(clear)
                self.assertEqual(details['reason'], 'unknown pixels intersect forward path')
                self.assertEqual(details['outside'], dict(
                    unknown_pixels=29 * 1280, total_pixels=depth.size - (878 - 401 + 1) * (719 - 337 + 1),
                    first_unknown_px=[0, 0]))
                self.assertTrue(all(band['unknown_pixels'] == 0 for band in details['bands'].values()))

    def test_forward_only_counts_outside_unknown_pixels_that_can_reach_path(self):
        depth = np.full((720, 1280), 4., dtype='<f4')
        intrinsics = dict(fx=931., fy=931., cx=639.5, cy=359.5)
        # Camera faces east and sits above and left of the body path.
        transform = np.array([[-1., 0., 0., .10], [0., 0., 1., .20],
                              [0., 1., 0., -.19], [0., 0., 0., 1.]])
        position, target = (-.25, .17, .08), (-.25, .50, .08)
        depth[390, 1279] = np.nan  # X and Y fit separately, but their Z intervals do not overlap.
        depth[380, 670] = np.nan   # The ray reaches the path only past the scan distance.
        depth[359, 1279] = np.nan  # The pixel footprint never reaches positive optical Y.
        clear, details = forward_clear(depth, intrinsics, transform, position, target, exposure_position=position)
        self.assertTrue(clear)
        self.assertEqual(details['image_unknown_pixels'], 3)
        self.assertNotIn('outside', details)
        depth[420, 1279] = np.nan
        clear, details = forward_clear(depth, intrinsics, transform, position, target, exposure_position=position)
        self.assertTrue(clear)
        self.assertEqual(details['outside']['first_unknown_px'], [1279, 420])
        self.assertEqual(details['outside']['unknown_pixels'], 1)
        self.assertLess(details['outside']['total_pixels'], depth.size / 2)

    def test_forward_requires_exact_timely_depth_and_brakes_when_stale(self):
        ident = self.move(.3)
        self.advance(1)
        self.assertEqual(self.status()['mode'], 'checking_clearance')
        self.assertEqual(self.last_setpoint[0], self.origin)
        self.depth(4.)
        self.estimate(self.stamp-1)
        self.assertIsNone(self.bridge.depth_stamp)
        self.estimate(self.stamp)
        self.advance(1)
        self.assertEqual(self.status()['mode'], 'moving')
        self.advance(6)
        self.assertEqual(self.status()['mode'], 'stopping')
        self.advance(16)
        result = self.status()
        self.assertEqual(result['request_id'], ident)
        self.assertIn('outside freshness window', result['error'])
        self.assertGreater(result['depth_check']['age_ns'], 220_000_000)
        self.assertTrue(result['motion']['commanded'])
        self.assertTrue(result['position_hold_confirmed'])

    def test_client_reports_where_a_blocked_forward_stopped(self):
        async def exercise():
            client = SitlBody(self.root, poll_seconds=.001)
            before = self.xyz
            self.clear_ahead = True
            pending = asyncio.create_task(client.move(action_id='a1', front_m=.5))
            await asyncio.sleep(0)
            self.advance(8)
            self.clear_ahead = False
            self.xyz = self.ahead(.25)
            self.depth(.6)
            self.estimate(self.stamp)
            self.advance(20)
            return before, await asyncio.wait_for(pending, timeout=2.)
        before, receipt = asyncio.run(exercise())
        self.assertIn('near return', receipt.stopped_reason)
        self.assertTrue(receipt.commanded)
        self.assertAlmostEqual(math.dist(before, receipt.position_m), .25)
        self.assertAlmostEqual(receipt.depth_check['nearest_m'], .6, places=5)

    def test_client_reports_a_forward_that_was_never_commanded(self):
        async def exercise():
            client = SitlBody(self.root, poll_seconds=.001)
            pending = asyncio.create_task(client.move(action_id='a1', front_m=.5))
            await asyncio.sleep(0)
            self.advance(1)
            self.depth(.6)
            self.estimate(self.stamp)
            self.advance(20)
            return await asyncio.wait_for(pending, timeout=2.)
        receipt = asyncio.run(exercise())
        self.assertFalse(receipt.commanded)
        self.assertEqual(receipt.position_m, self.origin)

    def test_unknown_or_obstructed_depth_never_commands_translation(self):
        for value in (np.nan, .6):
            with self.subTest(value=value):
                self.move(.3)
                self.advance(1)
                self.depth(value)
                self.estimate(self.stamp)
                self.advance(1)
                self.assertEqual(self.status()['mode'], 'stopping')
                self.assertIsNone(self.last_setpoint[0])
                self.advance(16)
                self.assertEqual(self.status()['state'], 'error')
                self.assertEqual(self.last_setpoint[0], self.origin)

    def test_measured_overshoot_aborts_and_preserves_peak(self):
        self.clear_ahead = True
        self.move(.2)
        self.advance(2)
        self.clear_ahead = False
        self.xyz = self.ahead(.37)
        self.advance(1)
        self.assertEqual(self.status()['mode'], 'stopping')
        self.advance(16)
        result = self.status()
        self.assertIn('path limits', result['error'])
        self.assertAlmostEqual(result['motion']['peak_overshoot_m'], .17)
        self.assertEqual(result['hold_position_m'], list(self.xyz))


class ClimbTest(BridgeFixture, unittest.TestCase):
    move_enabled = True
    overhead = None
    WALLS = np.tile([3., 0., .5], (50, 1))
    BOARD = np.concatenate((WALLS, [[.4, 0., .5]]))

    def estimate(self, stamp):
        if self.overhead is not None:
            self.bridge.observe_lidar(stamp, self.overhead, 100, np.diag([1., -1., -1., 1.]))
        super().estimate(stamp)

    def up(self, meters):
        return self.request('climb', up_m=meters, pose_epoch=self.bridge.epoch)

    def arrive(self, meters):
        x, y, z = self.xyz
        self.advance(40)
        self.xyz = x, y, z - meters
        self.advance(70)

    def test_climb_needs_lidar_then_holds_the_new_height(self):
        self.up(.4)
        self.advance(1)
        self.assertEqual(self.status()['mode'], 'checking_clearance')
        self.assertTrue(self.bridge.wants_lidar(self.stamp))
        self.assertFalse(self.bridge.wants_depth(self.stamp))
        self.overhead = self.WALLS
        self.arrive(.4)
        result = self.status()
        self.assertEqual((result['state'], result['mode']), ('ok', 'airborne_hold'))
        self.assertAlmostEqual(self.bridge.cruise_down_m, self.origin[2] - .4)
        # A later forward keeps the new height.
        self.request('move_body', front_m=.2, pose_epoch=self.bridge.epoch)
        self.advance(1)
        self.assertAlmostEqual(self.bridge.motion.target_position[2], self.origin[2] - .4)

    def test_climb_without_lidar_or_with_an_overhead_return_does_not_move(self):
        for points, reason in ((None, 'no measurement'), (self.BOARD, 'lidar return in climb path'),
                               (self.WALLS[:5], 'too few')):
            with self.subTest(reason=reason):
                self.overhead = points
                self.up(.4)
                self.advance(50)
                result = self.status()
                self.assertEqual(result['state'], 'error')
                self.assertIn(reason, result['error'])
                self.assertFalse(result['motion']['commanded'])
                self.assertEqual(result['hold_position_m'], list(self.origin))

    def test_return_during_climb_brakes_and_holds_the_measured_height(self):
        self.overhead = self.WALLS
        self.up(.5)
        self.advance(20)
        x, y, z = self.xyz
        self.xyz = x, y, z - .2
        self.overhead = self.BOARD
        self.advance(40)
        result = self.status()
        self.assertEqual((result['state'], result['mode']), ('error', 'airborne_hold'))
        self.assertTrue(result['motion']['commanded'])
        self.assertAlmostEqual(self.bridge.cruise_down_m, z - .2)
        self.advance(10)
        self.assertEqual(self.status()['mode'], 'airborne_hold')

    def test_descends_only_where_this_flight_has_been(self):
        self.up(-.3)
        self.advance(1)
        self.assertIn('not been that low', self.status()['error'])
        self.overhead = self.WALLS
        self.up(.4)
        self.arrive(.4)
        self.overhead = None  # A descent back down the same column needs no sensor.
        self.up(-.3)
        self.arrive(-.3)
        self.assertEqual(self.status()['state'], 'ok')
        self.up(-.3)
        self.advance(1)
        self.assertIn('not been that low', self.status()['error'])
        # Elsewhere, the column below has not been flown.
        x, y, z = self.xyz
        self.xyz = x + .3, y, z - .3
        self.bridge.position_target = self.bridge.position_setpoint = self.xyz
        self.bridge.cruise_down_m = self.xyz[2]
        self.advance(15)
        self.up(-.2)
        self.advance(1)
        self.assertIn('not been that low', self.status()['error'])

    def test_height_ceiling_and_invalid_steps(self):
        for value in (0., .01, .6, -.6, True, None):
            with self.subTest(value=value):
                self.up(value)
                self.advance(1)
                self.assertEqual(self.status()['state'], 'error')
        with patch('sitl_mailbox.MAX_HEIGHT_M', 1.5):
            self.up(.4)
            self.advance(1)
        self.assertIn('above takeoff', self.status()['error'])

    def test_client_climb_and_check_log(self):
        rows = []
        self.bridge.check_log = SimpleNamespace(writerow=rows.append)

        async def exercise():
            client = SitlBody(self.root, poll_seconds=.001)
            self.overhead = self.WALLS
            pending = asyncio.create_task(client.climb(action_id='a1', up_m=.4))
            await asyncio.sleep(0)
            self.arrive(.4)
            return await asyncio.wait_for(pending, timeout=2.)
        receipt = asyncio.run(exercise())
        self.assertEqual(receipt.operation, 'climb')
        self.assertIsNone(receipt.stopped_reason)
        self.assertAlmostEqual(receipt.position_m[2], self.origin[2] - .4)
        self.assertGreater(len(rows), 5)
        self.assertEqual({len(row) for row in rows}, {17})
        self.assertEqual({row[4] for row in rows}, {'mid360'})


class Mid360Test(unittest.TestCase):
    def test_pattern_stays_in_the_field_of_view_and_does_not_repeat(self):
        first, second = scan_directions(4000, 0), scan_directions(4000, 1)
        np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1.)
        elevation = np.degrees(np.arcsin(first[:, 2]))
        self.assertGreaterEqual(elevation.min(), ELEVATION_MIN_DEG)
        self.assertLessEqual(elevation.max(), ELEVATION_MAX_DEG)
        counts, _ = np.histogram(np.arctan2(first[:, 1], first[:, 0]), bins=36, range=(-math.pi, math.pi))
        self.assertLess(counts.max() - counts.min(), 15)
        self.assertGreater(np.abs(first - second).max(), .1)

    def test_scan_uses_the_tilted_mount_and_masks_the_aircraft(self):
        def floor(origin, direction, distance):
            origins.append(origin)
            if direction[2] >= 0.:
                return dict(hit=direction[0] > 0., distance=5., rigidBody='/World/Iris/body')
            return dict(hit=True, distance=origin[2] / -direction[2], rigidBody='')
        origins = []
        lidar = Mid360(None, '/World/Iris/body', cast=floor, rays=2000)
        attitude = Rotation.from_euler('xyz', [5., -4., 70.], degrees=True)
        points = lidar.scan((1., 2., 1.), attitude.as_quat())
        np.testing.assert_allclose(origins[0], (1., 2., 1.) + attitude.apply(lidar.offset))
        world = attitude.apply(points) + origins[0]
        self.assertGreater(len(points), 100)
        self.assertLess(np.abs(world[:, 2]).max(), .1)  # Every return lies on the floor: none is the aircraft.
        # The FRD extrinsic describes the same point as the FLU mount.
        np.testing.assert_allclose(lidar.body_frd_from_sensor[:3, 3], lidar.offset * (1., -1., -1.))

    def test_flat_surface_overhead_is_seen_around_the_blind_cone(self):
        directions = scan_directions(4000, 0)
        up = directions[:, 2] > .02
        for height, clear in ((.3, False), (.7, False), (.84, False), (1.2, True)):
            with self.subTest(height=height):
                points = directions[up] * (height / directions[up, 2])[:, None]
                self.assertEqual(overhead_clear(points, 4000, .5)[0], clear)

    def test_path_mask_matches_the_per_pixel_definition(self):
        random = np.random.default_rng(1)
        for _ in range(30):
            low = random.uniform(-.8, .5, 2)
            high = low + random.uniform(.2, 1., 2)
            focal, center, scan_z = (40., 41.), (31.5, 17.5), 1.5
            mask = _path_mask((36, 64), focal, center, low, high, scan_z)
            depth = np.linspace(1e-4, scan_z, 4000)
            for v, u in ((0, 0), (35, 63), (18, 32), (5, 50), (30, 10), (17, 0)):
                inside = np.ones(depth.size, dtype=bool)
                for pixel, f, c, lo, hi in zip((u, v), focal, center, low, high):
                    inside &= ((pixel - c - .5) / f * depth <= hi) & ((pixel - c + .5) / f * depth >= lo)
                # Sampling can miss a sliver, so a sampled hit must be in the mask, not the reverse.
                self.assertLessEqual(inside.any(), mask[v, u])


class LimitsTest(unittest.TestCase):
    def test_agent_and_bridge_limits_agree(self):
        # The two sides run in separate interpreters, so each keeps its own copy.
        self.assertEqual(tools.MOVE_LIMIT_M, sitl_motion.MOVE_LIMIT_M)
        self.assertEqual(tools.HEIGHT_LIMIT_M, sitl_mailbox.HEIGHT_LIMIT_M)
        self.assertGreater(sitl_mailbox.YAW_LIMIT_DEG, tools.TURN_LIMIT_DEG)
        far = (0., 0., 0.), (.5, 0., 0.)
        self.assertAlmostEqual(tools.endpoint_tolerance('move', *far), sitl_mailbox.MOVE_POSITION_TOL_M, places=5)
        self.assertAlmostEqual(tools.endpoint_tolerance('stop', *far), sitl_mailbox.STOP_POSITION_TOL_M, places=5)


class LegacyTest(unittest.TestCase):
    def test_landing_starts_before_the_simulation_limit_or_at_the_wall_limit(self):
        with patch('isaac_px4_sitl.monotonic_ns', return_value=99):
            self.assertIsNone(landing_trigger(111 * 250, 250, 120 * 250, 100, False))
            self.assertEqual(landing_trigger(112 * 250, 250, 120 * 250, 100, False), 'simulation time limit')
            self.assertEqual(landing_trigger(0, 250, 120 * 250, 99, False), 'wall clock limit')
            self.assertEqual(landing_trigger(0, 250, 120 * 250, None, True), 'operator request')

    def test_hooked_run_reuses_stereo_scheduler(self):
        checkout = Path(__file__).resolve().parents[1]
        tools = checkout / 'tools'
        if not (tools / 'vio_sitl_static.py').is_file():
            tools = checkout.parent / 'tools'
        sys.path.insert(0, str(tools))
        self.addCleanup(sys.path.remove, str(tools))
        import vio_sitl_static as legacy
        hooked = add_hooks(legacy, object(), object())
        self.assertIsNot(hooked, legacy.run)
        self.assertIs(hooked.__globals__['camera_due'], legacy.camera_due)
        self.assertNotIn('Iris left the simulated test volume', hooked.__code__.co_consts)
        hz, frame_hz, seconds = legacy.HZ, legacy.CAM_HZ, 120
        self.assertEqual(frame_hz, 30)
        self.assertEqual([i for i in range(seconds*hz+1) if legacy.camera_due(i)],
                         [(j*hz+frame_hz-1)//frame_hz for j in range(seconds*frame_hz+1)])


if __name__ == '__main__':
    unittest.main()
