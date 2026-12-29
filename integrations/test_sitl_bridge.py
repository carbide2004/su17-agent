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
from sitl_local_map import LocalMap
from sitl_motion import advance_move_setpoint
from sitl_rangefinder import AXIS_IN_BODY, MARGIN_M, ORIGIN_IN_BODY_M, Rangefinder, vertical_clear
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

    def test_landing_interrupts_translation_and_locks_out_later_commands(self):
        self.clear_ahead = True
        self.move(.3)
        self.advance(3)
        self.assertEqual(self.bridge.mode, 'moving')
        self.bridge.begin_landing_hold()
        self.assertFalse(self.bridge.confirmed)
        self.assertEqual(self.bridge.mode, 'stopping')
        self.move(.2)
        self.advance(20)
        self.assertEqual(self.bridge.mode, 'airborne_hold')
        self.assertTrue(self.bridge.confirmed)
        self.assertTrue(self.bridge.landing_pending)
        self.assertEqual(self.last_setpoint[0], self.xyz)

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
        self.assertIn('mapped obstacle', receipt.stopped_reason)
        self.assertTrue(receipt.commanded)
        self.assertAlmostEqual(math.dist(before, receipt.position_m), .25)
        self.assertAlmostEqual(receipt.depth_check['nearest_m'], .85, delta=.11)  # From the last feedback, .25 m back.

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

    def estimate(self, stamp):
        if self.overhead is not None:
            self.bridge.observe_range(stamp, self.overhead)
        super().estimate(stamp)

    def up(self, meters):
        return self.request('climb', up_m=meters, pose_epoch=self.bridge.epoch)

    def arrive(self, meters):
        x, y, z = self.xyz
        self.advance(40)
        self.xyz = x, y, z - meters
        self.advance(70)

    def test_climb_needs_a_range_reading_then_holds_the_new_height(self):
        self.up(.4)
        self.advance(1)
        self.assertEqual(self.status()['mode'], 'checking_clearance')
        self.assertTrue(self.bridge.wants_range(self.stamp))
        self.assertFalse(self.bridge.wants_depth(self.stamp))
        self.overhead = 5.
        self.arrive(.4)
        result = self.status()
        self.assertEqual((result['state'], result['mode']), ('ok', 'airborne_hold'))
        self.assertAlmostEqual(self.bridge.cruise_down_m, self.origin[2] - .4)
        # A later forward keeps the new height.
        self.request('move_body', front_m=.2, pose_epoch=self.bridge.epoch)
        self.advance(1)
        self.assertAlmostEqual(self.bridge.motion.target_position[2], self.origin[2] - .4)

    def test_climb_without_a_reading_or_with_a_surface_overhead_does_not_move(self):
        for distance, reason in ((None, 'no measurement'), (.8, 'surface too close above'),
                                 (math.nan, 'no upward range reading')):
            with self.subTest(reason=reason):
                self.overhead = distance
                self.up(.4)
                self.advance(50)
                result = self.status()
                self.assertEqual(result['state'], 'error')
                self.assertIn(reason, result['error'])
                self.assertFalse(result['motion']['commanded'])
                self.assertEqual(result['hold_position_m'], list(self.origin))

    def test_surface_during_climb_brakes_and_holds_the_measured_height(self):
        self.overhead = 5.
        self.up(.5)
        self.advance(20)
        x, y, z = self.xyz
        self.xyz = x, y, z - .2
        self.overhead = .5
        self.advance(40)
        result = self.status()
        self.assertEqual((result['state'], result['mode']), ('error', 'airborne_hold'))
        self.assertTrue(result['motion']['commanded'])
        self.assertAlmostEqual(self.bridge.cruise_down_m, z - .2)
        self.advance(10)
        self.assertEqual(self.status()['mode'], 'airborne_hold')

    def test_descent_uses_the_downward_reading_and_holds_the_new_height(self):
        for distance, reason in ((None, 'no measurement'), (.8, 'surface too close below'),
                                 (math.nan, 'no downward range reading')):
            with self.subTest(reason=reason):
                self.overhead = distance
                self.up(-.3)
                self.advance(50)
                self.assertIn(reason, self.status()['error'])
                self.assertFalse(self.status()['motion']['commanded'])
        self.overhead = 1.2
        self.up(-.3)
        self.advance(1)
        self.assertEqual(self.bridge.motion.needs_range, 'down')
        self.arrive(-.3)
        self.assertEqual(self.status()['state'], 'ok')
        self.assertAlmostEqual(self.bridge.cruise_down_m, self.origin[2] + .3)

    def test_surface_during_descent_brakes(self):
        self.overhead = 2.
        self.up(-.5)
        self.advance(20)
        x, y, z = self.xyz
        self.xyz = x, y, z + .2
        self.overhead = .6
        self.advance(40)
        self.assertEqual((self.status()['state'], self.status()['mode']), ('error', 'airborne_hold'))
        self.assertIn('surface too close below', self.status()['error'])
        self.assertAlmostEqual(self.bridge.cruise_down_m, z + .2)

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
            self.overhead = 5.
            pending = asyncio.create_task(client.climb(action_id='a1', up_m=.4))
            await asyncio.sleep(0)
            self.arrive(.4)
            return await asyncio.wait_for(pending, timeout=2.)
        receipt = asyncio.run(exercise())
        self.assertEqual(receipt.operation, 'climb')
        self.assertIsNone(receipt.stopped_reason)
        self.assertAlmostEqual(receipt.position_m[2], self.origin[2] - .4)
        self.assertGreater(len(rows), 5)
        self.assertEqual({len(row) for row in rows}, {16})
        self.assertEqual({row[4] for row in rows}, {'up_rangefinder'})


class RangefinderTest(unittest.TestCase):
    def test_landing_needs_a_level_floor_across_the_pad_at_takeoff_datum(self):
        def check(surface):
            def cast(origin, axis, limit):
                z = surface(*origin[:2])
                return dict(hit=z is not None, distance=origin[2] - (z or 0.))
            sensor = Rangefinder('/World/Iris/body', 'down', cast=cast)
            return sensor.landing_check((0., 0., 1.9), (0., 0., 0., 1.), 1.85)

        self.assertTrue(check(lambda x, y: 0.)['clear'])
        self.assertFalse(check(lambda x, y: .5)['clear'])
        self.assertFalse(check(lambda x, y: None if x > .3 else 0.)['clear'])
        # Q08: the top of the cart is 0.3774 m above the warehouse floor.
        self.assertFalse(check(lambda x, y: .3774 if x < -.15 and y > .10 else 0.)['clear'])

    def test_beam_follows_the_tilted_body_and_ignores_the_aircraft(self):
        attitude = Rotation.from_euler('xyz', [5., -4., 70.], degrees=True)
        for side in ('up', 'down'):
            with self.subTest(side=side):
                calls = []
                answer = dict(hit=True, distance=3., rigidBody='')
                sensor = Rangefinder('/World/Iris/body', side, cast=lambda *args: calls.append(args) or answer)
                self.assertAlmostEqual(sensor.measure((1., 2., 1.), attitude.as_quat()), 3., delta=.15)
                self.assertEqual(len(calls), len(sensor.origins_in_body))
                self.assertGreaterEqual(len(calls), 9)
                np.testing.assert_allclose(calls[0][0], (1., 2., 1.) + attitude.apply(ORIGIN_IN_BODY_M[side]))
                np.testing.assert_allclose(calls[0][1], attitude.apply(AXIS_IN_BODY[side]))
                for change in (dict(hit=False), dict(rigidBody='/World/Iris/body'), dict(distance=.0)):
                    answer = dict(hit=True, distance=3., rigidBody='') | change
                    self.assertTrue(math.isnan(sensor.measure((1., 2., 1.), attitude.as_quat())))

    def test_footprint_catches_overhanging_beam_and_ignores_single_self_hit(self):
        """Regression for base-v030 Q10: beam at x >= -3.00 must be caught even when drone hovers at x = -3.07."""
        # Facing East (+X): body +X is world +X, body +Z is world +Z.
        attitude = Rotation.from_euler('z', 0., degrees=True)
        def cast_beam(origin, axis, max_dist):
            # Overhead beam occupies x >= -3.00 at height z = 2.95 (0.87 m above up sensor at z = 2.085).
            if origin[0] >= -3.00:
                return dict(hit=True, distance=.87, rigidBody='/World/Su17EnrichedScene/Item_obs_overhead_beam')
            return dict(hit=True, distance=6.84, rigidBody='/World/Ceiling')
        up = Rangefinder('/World/Iris/body', 'up', cast=cast_beam)
        reading = up.measure((-3.07, -5.05, 1.87), attitude.as_quat())
        self.assertAlmostEqual(reading, .87, delta=.12)
        self.assertFalse(vertical_clear('up', reading, 1., .5)[0])

        # Single self-occluded ray (e.g. landing skid) must not blind valid perimeter rays,
        # whereas any external obstacle inside RANGE_MIN_M must fail closed immediately.
        ray_idx = {'n': 0}
        def cast_partial_self(origin, axis, max_dist):
            ray_idx['n'] += 1
            if ray_idx['n'] == 2:
                return dict(hit=True, distance=.04, rigidBody='/World/Iris/leg')
            return dict(hit=True, distance=1.75, rigidBody='/World/Floor')
        down = Rangefinder('/World/Iris/body', 'down', cast=cast_partial_self)
        self.assertAlmostEqual(down.measure((0., 0., 1.85), attitude.as_quat()), 1.75, delta=.12)

        ray_idx['n'] = 0
        def cast_deadband_external(origin, axis, max_dist):
            ray_idx['n'] += 1
            if ray_idx['n'] == 5:
                return dict(hit=True, distance=.05, rigidBody='/World/Obstacle')
            return dict(hit=True, distance=5.0, rigidBody='/World/Ceiling')
        up_close = Rangefinder('/World/Iris/body', 'up', cast=cast_deadband_external)
        self.assertTrue(math.isnan(up_close.measure((0., 0., 1.85), attitude.as_quat())))

    def test_clearance_allows_for_tilt_and_margin(self):
        for side in ('up', 'down'):
            edge = .5 + MARGIN_M[side]
            for distance, upright, clear in ((edge + .01, 1., True), (edge - .01, 1., False),
                                             (edge + .01, .95, False), (math.nan, 1., False)):
                with self.subTest(side=side, distance=distance, upright=upright):
                    self.assertEqual(vertical_clear(side, distance, upright, .5)[0], clear)


class LocalMapTest(unittest.TestCase):
    intrinsics = dict(fx=931., fy=931., cx=639.5, cy=359.5)
    start, target = (0., 0., -1.9), (.5, 0., -1.9)

    def look(self, north=0., east=0., depth=None):
        """Camera facing north, .16 m above the body."""
        if depth is None:
            depth = np.full((720, 1280), 6., dtype='<f4')
        pose = np.array([[0., 0., 1., north], [1., 0., 0., east], [0., 1., 0., -2.06], [0., 0., 0., 1.]])
        self.map.integrate(depth, self.intrinsics, pose, (north, east, -1.9))

    def post(self, north, east, camera_north):
        """Depth of a thin vertical post, seen from a camera at `camera_north` looking north."""
        depth = np.full((720, 1280), 6., dtype='<f4')
        z = north - camera_north
        left, right = (round(639.5 + 931. * (east + side) / z) for side in (-.03, .03))
        depth[:, max(0, left):max(0, right)] = z
        return depth

    def setUp(self):
        self.map = LocalMap()

    def check(self, north=0.):
        position = (north, 0., -1.9)
        return self.map.forward_clear(position, position, (north + .5, 0., -1.9))

    def test_needs_a_fresh_look(self):
        self.assertFalse(self.map.forward_clear(self.start, self.start, self.target)[0])
        self.look()
        self.assertTrue(self.check()[0])
        # Memory of free space does not stand in for a blind image.
        self.look(depth=np.full((720, 1280), np.nan, dtype='<f4'))
        clear, check = self.check()
        self.assertFalse(clear)
        self.assertIn('not confirmed', check['reason'])

    def test_sparse_or_one_sided_coverage_is_not_a_clear_corridor(self):
        self.look()
        inside, _, side = self.map.path(self.start, self.start, self.target)
        self.map.visible[side < -.1] = False
        self.map.score[side < -.1] = 0
        self.assertFalse(self.check()[0])
        self.map.visible.fill(False)
        self.map.score.fill(0)
        one = tuple(np.argwhere(inside)[0])
        self.map.visible[one] = self.map.through[one] = True
        self.map.score[one] = -1
        clear, check = self.check()
        self.assertFalse(clear)
        self.assertEqual(check['unseen'], check['total'] - 1)

    def test_remembers_a_post_that_left_the_view(self):
        self.look(depth=self.post(1.3, -.35, 0.))
        self.look(.9, depth=self.post(1.3, -.35, .9))
        clear, check = self.check(.9)
        self.assertFalse(clear)
        self.assertIn('left', check['reason'])
        self.look(1.05)  # At .25 m the post is outside the 69 degree view.
        clear, check = self.check(1.05)
        self.assertFalse(clear)
        self.assertAlmostEqual(check['nearest_m'], .25, delta=.1)

    def test_reports_the_box_of_the_nearest_obstacle(self):
        self.look(depth=self.post(.9, .1, 0.))
        clear, check = self.check()
        self.assertFalse(clear)
        (n0, e0, d0), (n1, e1, d1) = check['obstacle_box_m']
        self.assertTrue(n0 <= .9 <= n1 and n1 - n0 <= .5)
        self.assertTrue(e0 <= .1 <= e1)
        self.assertTrue(d0 < -1.9 < d1)

    def test_forgets_an_obstacle_seen_to_be_gone(self):
        self.look(depth=self.post(.9, 0., 0.))
        self.assertFalse(self.check()[0])
        for _ in range(5):
            self.look()
        self.assertTrue(self.check()[0])

    def test_rolls_with_the_aircraft(self):
        for north in np.arange(0., 8., .5):
            self.look(north)
            self.assertTrue(self.check(north)[0])
        self.look(8., depth=self.post(8.8, .2, 8.))
        self.assertIn('right', self.check(8.)[1]['reason'])

    def test_direction_holds_past_the_target(self):
        self.look(.6)
        self.assertTrue(self.map.forward_clear((.52, 0., -1.9), self.start, self.target)[0])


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
        if not (tools / 'vio_sitl_static.py').is_file():
            self.skipTest('vio_sitl_static.py is outside this standalone repo checkout')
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
